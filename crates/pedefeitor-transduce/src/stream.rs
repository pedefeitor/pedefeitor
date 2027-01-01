//! Fused `L1StreamRing` + `StreamingTokenCursor` -> `PrimitiveInstance` Zero-IR content transducer,
//! plus 3-pass algebraic `q`/`Q` parallel prefix-sum transduction for monolithic CAD streams.

use pedefeitor_codec::L1InflateStream;
use pedefeitor_core::{
    Affine2D, Affine2DF64, Atom, PageAlignedSlab, PaintShadingRecord, PdfBlendMode, PdfError,
    PrimitiveInstance, RectF32, RenderLimits, Result, ScissorRect, lookup_static_atom, paint_kind,
};
use pedefeitor_glyph::BandCurveAtlas;
#[cfg(not(target_arch = "wasm32"))]
use pedefeitor_parse::SliceTokenCursor;
use pedefeitor_parse::arena::{decode_hex_string, decode_lit_string};
use pedefeitor_parse::{ChunkToken, StreamingTokenCursor, TokenStep, is_pdf_ws};
use smallvec::SmallVec;

use crate::color::{ColorSpace, srgb_f32_to_u8};
use crate::path_emit::{
    TransducePathBuilder, compute_subpixel_dash_duty, elements_to_device_path,
    normalize_and_hash_path, transduce_fill_path, transduce_stroke_path,
};
use crate::scene::{TransducedImage, TransducedPage};
#[cfg(not(target_arch = "wasm32"))]
use crate::state::dirty;
use crate::state::{
    ActivePattern, GraphicsState, LineCap, LineJoin, StateDelta, initial_color_for_cs,
    is_none_color_space,
};

/// Accumulator for text-clipping rendering modes (`Tr` 4, 5, 6, 7) during `BT ... ET`
/// (ISO 32000-1 §9.3.6 — union of all glyph outlines in the text object applied as a clip at `ET`).
#[derive(Debug, Default, Clone)]
pub struct TextClipAccum {
    pub active: bool,
    pub verbs: Vec<u8>,
    pub coords: Vec<f32>,
    pub bbox: RectF32,
}

impl TextClipAccum {
    #[inline]
    pub fn clear(&mut self) {
        self.active = false;
        self.verbs.clear();
        self.coords.clear();
        self.bbox = RectF32::EMPTY;
    }

    pub fn append_glyph_outline(&mut self, verbs: &[u8], coords: &[f32], fwd: Affine2DF64) {
        let mut ci = 0usize;
        let push_pt = |x: f32, y: f32, out: &mut Vec<f32>, bb: &mut RectF32| {
            let (dx, dy) = fwd.transform_point(x as f64, y as f64);
            let fx = dx as f32;
            let fy = dy as f32;
            if fx.is_finite() && fy.is_finite() {
                bb.x0 = bb.x0.min(fx);
                bb.y0 = bb.y0.min(fy);
                bb.x1 = bb.x1.max(fx);
                bb.y1 = bb.y1.max(fy);
                out.push(fx);
                out.push(fy);
            } else {
                out.push(0.0);
                out.push(0.0);
            }
        };
        for &v in verbs {
            match v {
                0 if ci + 1 < coords.len() => {
                    self.verbs.push(0);
                    push_pt(coords[ci], coords[ci + 1], &mut self.coords, &mut self.bbox);
                    ci += 2;
                }
                1 if ci + 1 < coords.len() => {
                    self.verbs.push(1);
                    push_pt(coords[ci], coords[ci + 1], &mut self.coords, &mut self.bbox);
                    ci += 2;
                }
                2 if ci + 3 < coords.len() => {
                    self.verbs.push(2);
                    push_pt(coords[ci], coords[ci + 1], &mut self.coords, &mut self.bbox);
                    push_pt(
                        coords[ci + 2],
                        coords[ci + 3],
                        &mut self.coords,
                        &mut self.bbox,
                    );
                    ci += 4;
                }
                3 if ci + 5 < coords.len() => {
                    self.verbs.push(3);
                    push_pt(coords[ci], coords[ci + 1], &mut self.coords, &mut self.bbox);
                    push_pt(
                        coords[ci + 2],
                        coords[ci + 3],
                        &mut self.coords,
                        &mut self.bbox,
                    );
                    push_pt(
                        coords[ci + 4],
                        coords[ci + 5],
                        &mut self.coords,
                        &mut self.bbox,
                    );
                    ci += 6;
                }
                4 => self.verbs.push(4),
                _ => {}
            }
        }
    }
}

/// Minimum uncompressed stream size for 3-pass parallel `q`/`Q` prefix-sum chunk transduction.
pub const PARALLEL_TRANSDUCE_THRESHOLD: usize = 65_536;
/// Minimum byte size per parallel prefix-sum chunk.
pub const MIN_TRANSDUCE_CHUNK_BYTES: usize = 32_768;

/// Lightweight self-contained operand popped from the streaming PDF operator stack
/// (owned inline via `SmallVec` so `L1StreamRing` can compact & refill freely between tokens!).
#[derive(Debug, Clone)]
pub enum TransduceOperand {
    Num(f64),
    Name(SmallVec<[u8; 24]>),
    Str(SmallVec<[u8; 64]>),
    HexStr(SmallVec<[u8; 64]>),
    Array(Vec<TransduceOperand>),
    /// Zero-allocation slice `(start, len)` into `StreamTransduceState::array_pool`.
    ArraySpan(u32, u32),
    Dict(Vec<(SmallVec<[u8; 16]>, TransduceOperand)>),
}

impl TransduceOperand {
    #[inline]
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::Num(v) => Some(v),
            _ => None,
        }
    }

    #[inline]
    pub fn as_f32(&self) -> Option<f32> {
        self.as_f64().map(|v| v as f32)
    }

    #[inline]
    pub fn as_name(&self) -> Option<&[u8]> {
        match self {
            Self::Name(n) => Some(n.as_slice()),
            _ => None,
        }
    }

    /// Decode PDF string operand (`(...)` or `<...>`) into raw character-code bytes.
    pub fn decode_pdf_bytes(&self) -> Option<Vec<u8>> {
        match self {
            Self::Str(raw) => Some(decode_lit_string(raw)),
            Self::HexStr(raw) => Some(decode_hex_string(raw)),
            _ => None,
        }
    }

    /// Zero-allocation stack-first PDF string decode into a `SmallVec<[u8; 64]>` buffer.
    pub fn decode_pdf_bytes_into(&self, out: &mut SmallVec<[u8; 64]>) -> bool {
        out.clear();
        match self {
            Self::Str(raw) => {
                // Fast zero-alloc path when no backslash escapes or CR exist
                if !raw.contains(&b'\\') && !raw.contains(&b'\r') {
                    out.extend_from_slice(raw);
                } else {
                    let dec = decode_lit_string(raw);
                    out.extend_from_slice(&dec);
                }
                true
            }
            Self::HexStr(raw) => {
                let mut hi: Option<u8> = None;
                for &b in raw.as_slice() {
                    let nib = match b {
                        b'0'..=b'9' => b - b'0',
                        b'a'..=b'f' => b - b'a' + 10,
                        b'A'..=b'F' => b - b'A' + 10,
                        _ => continue,
                    };
                    if let Some(h) = hi.take() {
                        out.push((h << 4) | nib);
                    } else {
                        hi = Some(nib);
                    }
                }
                if let Some(h) = hi {
                    out.push(h << 4);
                }
                true
            }
            _ => false,
        }
    }
}

/// Resource callback interface implemented by `PageTransducerCtx` in `page.rs`.
pub trait TransduceResources {
    fn resolve_ext_gstate(
        &self,
        _name: &[u8],
        _gs: &mut GraphicsState,
        _atlas: &BandCurveAtlas,
        _page: &mut TransducedPage,
    ) -> Result<()> {
        Ok(())
    }

    fn resolve_color_space(&self, name: &[u8]) -> Option<ColorSpace> {
        match name {
            b"DeviceGray" | b"G" => Some(ColorSpace::DeviceGray),
            b"DeviceRGB" | b"RGB" => Some(ColorSpace::DeviceRGB),
            b"DeviceCMYK" | b"CMYK" => Some(ColorSpace::DeviceCMYK),
            b"Pattern" => Some(ColorSpace::Pattern(None)),
            _ => None,
        }
    }

    /// Resolve ISO 32000-1 §8.6.5.6 `/DefaultGray` (0), `/DefaultRGB` (1), or `/DefaultCMYK` (2)
    /// from the current `/Resources /ColorSpace` dictionary, if defined.
    fn resolve_default_device_cs(&self, _slot: u8) -> Option<ColorSpace> {
        None
    }

    fn is_oc_visible(&self, _prop_name: &[u8]) -> bool {
        true
    }

    fn resolve_font(&self, _name: &[u8]) -> Option<u32> {
        None
    }

    fn is_font_vertical(&self, _font_id: u32) -> bool {
        false
    }

    /// Emit `SlugShape` (or Type 3) instances directly for a decoded PDF string under `gs.text`,
    /// advancing `gs.text.tm` in place! When `oc_hidden` is true, glyph emission is suppressed
    /// while `gs.text.tm` still advances (ISO 32000-1 §8.11.3.2 / `capa_texto`).
    #[allow(clippy::too_many_arguments)]
    fn emit_text_bytes(
        &self,
        _font_id: u32,
        _decoded_bytes: &[u8],
        _gs: &mut GraphicsState,
        _oc_hidden: bool,
        _text_clip: &mut TextClipAccum,
        _atlas: &BandCurveAtlas,
        _page: &mut TransducedPage,
    ) -> Result<()> {
        Ok(())
    }

    fn draw_xobject(
        &self,
        _name: &[u8],
        _gs: &GraphicsState,
        _atlas: &BandCurveAtlas,
        _page: &mut TransducedPage,
    ) -> Result<()> {
        Ok(())
    }

    fn draw_shading(
        &self,
        _name: &[u8],
        _gs: &GraphicsState,
        _page: &mut TransducedPage,
    ) -> Result<()> {
        Ok(())
    }

    fn resolve_pattern(
        &self,
        _name: &[u8],
        _is_stroke: bool,
        _gs: &GraphicsState,
        _page: &mut TransducedPage,
    ) -> Option<ActivePattern> {
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn paint_tiling_pattern(
        &self,
        _pat_obj_id: u32,
        _pat_base_ctm: Affine2DF64,
        _path: &TransducePathBuilder,
        _even_odd: bool,
        _gs: &GraphicsState,
        _atlas: &BandCurveAtlas,
        _page: &mut TransducedPage,
    ) -> Result<()> {
        Ok(())
    }

    fn draw_inline_image(
        &self,
        _dict: &[(SmallVec<[u8; 16]>, TransduceOperand)],
        _img_bytes: &[u8],
        _gs: &GraphicsState,
        _page: &mut TransducedPage,
    ) -> Result<()> {
        Ok(())
    }

    /// Snapshot already-resolved standard (non-Type3) fonts into a lock-free `Send + Sync`
    /// resource resolver for parallel multi-chunk transduction (returning `None` if any resolved
    /// font is Type 3 or needs mutable resource callbacks).
    fn snapshot_parallel_text(&self) -> Option<Box<dyn TransduceResources + Send + Sync>> {
        None
    }
}

/// No-op resource resolver for pure vector tests and benchmarks.
#[derive(Debug, Copy, Clone, Default)]
pub struct NoTransduceResources;
impl TransduceResources for NoTransduceResources {}

/// Read-only, `Sync` snapshot of ISO 32000-1 §8.6.5.6 `/DefaultGray`, `/DefaultRGB`, and
/// `/DefaultCMYK` color spaces for safe concurrent chunk transduction with zero interior mutability.
#[cfg(not(target_arch = "wasm32"))]
struct DefaultCsResources([Option<ColorSpace>; 3]);

#[cfg(not(target_arch = "wasm32"))]
impl DefaultCsResources {
    #[inline]
    fn has_any(&self) -> bool {
        self.0.iter().any(Option::is_some)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl TransduceResources for DefaultCsResources {
    fn resolve_default_device_cs(&self, slot: u8) -> Option<ColorSpace> {
        self.0.get(slot as usize).and_then(Clone::clone)
    }
}

/// One straight sub-pixel-dashed stroke ribbon in a mutually disjoint parallel family.
#[derive(Clone, Copy)]
struct DisjointRibbon {
    p0: f32,
    p1: f32,
    t0: f32,
    t1: f32,
    duty: f32,
}

/// Coalesces consecutive mutually disjoint parallel sub-pixel-dashed strokes of the same solid
/// color and opacity into a single analytical additive coverage image (`TransducedImage::Rgba16Straight`),
/// eliminating Porter-Duff alpha-conflation seams at abutting ribbon boundaries.
struct DisjointRibbonLayer {
    rgb: [u8; 3],
    rgb_f32: [f32; 3],
    stroke_alpha: f32,
    scissor: ScissorRect,
    group_slot: u8,
    dx: f32,
    dy: f32,
    nx: f32,
    ny: f32,
    intervals: Vec<(f32, f32)>,
    ribbons: Vec<DisjointRibbon>,
    bbox: [f32; 4],
}

impl DisjointRibbonLayer {
    fn try_insert(&mut self, r: DisjointRibbon, corners: [(f32, f32); 4]) -> bool {
        const EPS: f32 = 0.05;
        let idx = self.intervals.partition_point(|&(a, _)| a < r.p0);
        if idx > 0 && self.intervals[idx - 1].1 > r.p0 + EPS {
            return false;
        }
        if idx < self.intervals.len() && self.intervals[idx].0 < r.p1 - EPS {
            return false;
        }
        self.intervals.insert(idx, (r.p0, r.p1));
        self.ribbons.push(r);
        for (x, y) in corners {
            self.bbox[0] = self.bbox[0].min(x);
            self.bbox[1] = self.bbox[1].min(y);
            self.bbox[2] = self.bbox[2].max(x);
            self.bbox[3] = self.bbox[3].max(y);
        }
        true
    }

    fn emit_direct_ribbons(&self, page: &mut TransducedPage) {
        for &r in &self.ribbons {
            let p0 = (
                r.t0 * self.dx + r.p0 * self.nx,
                r.t0 * self.dy + r.p0 * self.ny,
            );
            let p1 = (
                r.t1 * self.dx + r.p0 * self.nx,
                r.t1 * self.dy + r.p0 * self.ny,
            );
            let p2 = (
                r.t1 * self.dx + r.p1 * self.nx,
                r.t1 * self.dy + r.p1 * self.ny,
            );
            let p3 = (
                r.t0 * self.dx + r.p1 * self.nx,
                r.t0 * self.dy + r.p1 * self.ny,
            );
            let rx0 = p0.0.min(p1.0).min(p2.0).min(p3.0);
            let ry0 = p0.1.min(p1.1).min(p2.1).min(p3.1);
            let rx1 = p0.0.max(p1.0).max(p2.0).max(p3.0);
            let ry1 = p0.1.max(p1.1).max(p2.1).max(p3.1);
            let verbs = vec![0u8, 1, 1, 1, 4];
            let coords = vec![p0.0, p0.1, p1.0, p1.1, p2.0, p2.1, p3.0, p3.1];
            let dev_box = RectF32::new(rx0, ry0, rx1, ry1);
            let eff_a = (self.stroke_alpha * r.duty).clamp(0.0, 1.0);
            let a8 = (eff_a * 255.0 + 0.5) as u8;
            let color =
                PrimitiveInstance::pack_straight_rgba8(self.rgb[0], self.rgb[1], self.rgb[2], a8);
            page.emit_direct_path(
                verbs,
                coords,
                dev_box,
                self.scissor,
                PdfBlendMode::Normal,
                self.group_slot,
                color,
                false,
                eff_a,
            );
        }
    }

    fn flush(mut self, page: &mut TransducedPage) {
        if self.ribbons.is_empty() {
            return;
        }
        if self.ribbons.len() == 1 {
            self.emit_direct_ribbons(page);
            return;
        }

        let pw = page.page_width_px() as i32;
        let ph = page.page_height_px() as i32;
        let bx0 = (self.bbox[0].floor() as i32)
            .max(self.scissor.x0 as i32)
            .clamp(0, pw);
        let by0 = (self.bbox[1].floor() as i32)
            .max(self.scissor.y0 as i32)
            .clamp(0, ph);
        let bx1 = (self.bbox[2].ceil() as i32)
            .min(self.scissor.x1 as i32)
            .clamp(0, pw);
        let by1 = (self.bbox[3].ceil() as i32)
            .min(self.scissor.y1 as i32)
            .clamp(0, ph);
        if bx1 <= bx0 || by1 <= by0 {
            return;
        }
        let bw = (bx1 - bx0) as usize;
        let bh = (by1 - by0) as usize;
        // Keep coalesced analytical ribbon buffer within a 32 MiB (4M-pixel) ceiling;
        // larger spans fall back cleanly to individual direct paths.
        if bw.saturating_mul(bh) > 4_194_304 {
            self.emit_direct_ribbons(page);
            return;
        }

        self.ribbons.sort_unstable_by(|a, b| a.p0.total_cmp(&b.p0));
        let ribbons = &self.ribbons;
        let nx = self.nx;
        let ny = self.ny;
        let dx = self.dx;
        let dy = self.dy;
        let p_half = 0.5 * (nx.abs() + ny.abs());
        let t_half = 0.5 * (dx.abs() + dy.abs());
        let r16 = (self.rgb_f32[0].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
        let g16 = (self.rgb_f32[1].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
        let b16 = (self.rgb_f32[2].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
        let sa_scale = self.stroke_alpha * 65535.0;

        let mut slab = PageAlignedSlab::<u16>::for_overwrite(bw * bh * 4);
        slab.as_mut_slice().fill(0);
        let eval_row = |ry: usize, dst_row: &mut [u16]| {
            let py = (by0 as usize + ry) as f32;
            let py_c = py + 0.5;
            for rx in 0..bw {
                let px = (bx0 as usize + rx) as f32;
                let px_c = px + 0.5;
                let pc = px_c * nx + py_c * ny;
                let p_lo = pc - p_half;
                let p_hi = pc + p_half;
                let idx = ribbons.partition_point(|r| r.p1 <= p_lo);
                if idx >= ribbons.len() || ribbons[idx].p0 >= p_hi {
                    continue;
                }
                let tc = px_c * dx + py_c * dy;
                let t_lo = tc - t_half;
                let t_hi = tc + t_half;
                let r0 = ribbons[idx];
                let cov = if r0.p0 <= p_lo && r0.p1 >= p_hi && r0.t0 <= t_lo && r0.t1 >= t_hi {
                    r0.duty
                } else {
                    let mut end = idx + 1;
                    while end < ribbons.len() && ribbons[end].p0 < p_hi {
                        end += 1;
                    }
                    let slice = &ribbons[idx..end];
                    let mut acc = 0.0f32;
                    for sy in 0..8 {
                        let y = py + (sy as f32 + 0.5) * 0.125;
                        let p_base = y * ny;
                        let t_base = y * dy;
                        for sx in 0..8 {
                            let x = px + (sx as f32 + 0.5) * 0.125;
                            let p = x * nx + p_base;
                            let t = x * dx + t_base;
                            for r in slice {
                                if p >= r.p0 && p < r.p1 && t >= r.t0 && t <= r.t1 {
                                    acc += r.duty;
                                    break;
                                }
                            }
                        }
                    }
                    (acc * (1.0 / 64.0)).clamp(0.0, 1.0)
                };
                let a = (cov * sa_scale + 0.5).clamp(0.0, 65535.0) as u16;
                if a == 0 {
                    continue;
                }
                let d = rx * 4;
                dst_row[d] = r16;
                dst_row[d + 1] = g16;
                dst_row[d + 2] = b16;
                dst_row[d + 3] = a;
            }
        };

        #[cfg(not(target_arch = "wasm32"))]
        if bw * bh >= 16_384 {
            use rayon::prelude::*;
            pedefeitor_core::EnginePools::global().install_primary(|| {
                slab.as_mut_slice()
                    .par_chunks_exact_mut(bw * 4)
                    .enumerate()
                    .for_each(|(ry, row)| eval_row(ry, row));
            });
        } else {
            for (ry, row) in slab.as_mut_slice().chunks_exact_mut(bw * 4).enumerate() {
                eval_row(ry, row);
            }
        }
        #[cfg(target_arch = "wasm32")]
        for (ry, row) in slab.as_mut_slice().chunks_exact_mut(bw * 4).enumerate() {
            eval_row(ry, row);
        }

        let img_idx = page.push_image(TransducedImage::rgba16_straight(bw as u32, bh as u32, slab));
        let paint_idx = page.push_paint(PaintShadingRecord {
            header: [paint_kind::IMAGE, img_idx, 0, 3],
            params0: [0.0, 0.0, 1.0, 1.0],
            params1: [bw as f32, bh as f32, 0.0, 0.0],
            params2: [self.rgb_f32[0], self.rgb_f32[1], self.rgb_f32[2], 1.0],
        });
        let fwd = Affine2D::new(
            bw as f32,
            0.0,
            0.0,
            -(bh as f32),
            bx0 as f32,
            (by0 + bh as i32) as f32,
        );
        page.emit_image_quad(
            img_idx,
            paint_idx,
            fwd,
            self.scissor,
            PdfBlendMode::Normal,
            self.group_slot,
            false,
            false,
            1.0,
        );
    }
}

#[inline]
fn flush_opt_ribbon(layer_opt: &mut Option<DisjointRibbonLayer>, page: &mut TransducedPage) {
    if let Some(layer) = layer_opt.take() {
        layer.flush(page);
    }
}

/// Active implicit non-isolated knockout group opened lazily for a `BT..ET` text object
/// when `/TK true` (ISO 32000-1 §9.3.8 & §11.7.4.3) and text uses transparency or non-Normal blend.
struct TextKnockoutGroup {
    gbbox: [u16; 4],
    gm_idx: u32,
    push_inst_idx: usize,
    next_slot: u8,
    parent_slot: u8,
    saved_in_knockout: bool,
    saved_smask_idx: Option<u16>,
    saved_soft_mask: Option<(u32, bool)>,
    saved_page_smask: Option<u16>,
    stack_depth: usize,
}

/// Execution state carried across chained `/Contents` streams on a single PDF page.
pub struct StreamTransduceState {
    pub gs: GraphicsState,
    pub stack: Vec<GraphicsState>,
    pub path: TransducePathBuilder,
    pub pending_clip: Option<bool>,
    pub operands: Vec<TransduceOperand>,
    /// Reusable flat arena for zero-allocation `[...]` operand arrays (`TJ`, `d`).
    pub array_pool: Vec<TransduceOperand>,
    pub oc_hidden_depth: u32,
    pub bdc_stack: SmallVec<[bool; 16]>,
    pub active_clip_depth: u16,
    pub ops_executed: usize,
    pub text_clip: TextClipAccum,
    pub used_hairline_stroke: bool,
    active_ribbon_layer: Option<DisjointRibbonLayer>,
    text_ko_group: Option<TextKnockoutGroup>,
    text_obj_start_inst: Option<(usize, u8, usize)>,
}

impl StreamTransduceState {
    pub fn new(initial_gs: GraphicsState) -> Self {
        Self {
            gs: initial_gs,
            stack: Vec::with_capacity(16),
            path: TransducePathBuilder::default(),
            pending_clip: None,
            operands: Vec::with_capacity(16),
            array_pool: Vec::with_capacity(64),
            oc_hidden_depth: 0,
            bdc_stack: SmallVec::new(),
            active_clip_depth: 0,
            ops_executed: 0,
            text_clip: TextClipAccum::default(),
            used_hairline_stroke: false,
            active_ribbon_layer: None,
            text_ko_group: None,
            text_obj_start_inst: None,
        }
    }

    #[inline]
    fn ensure_text_knockout_group(&mut self, hidden: bool, page: &mut TransducedPage) {
        if self.text_ko_group.is_some()
            || hidden
            || !self.gs.text_knockout
            || self.gs.text.render_mode == 3
        {
            return;
        }
        let needs_ko = self.gs.fill_alpha < 0.9999
            || self.gs.stroke_alpha < 0.9999
            || self.gs.blend_mode != PdfBlendMode::Normal
            || self.gs.smask_idx.is_some();
        if !needs_ko {
            return;
        }
        self.flush_ribbon_layer(page);
        let parent_slot = self.gs.group_slot;
        let next_slot = parent_slot.saturating_add(1);
        let sc_rect = RectF32::new(
            self.gs.scissor.x0 as f32,
            self.gs.scissor.y0 as f32,
            self.gs.scissor.x1 as f32,
            self.gs.scissor.y1 as f32,
        );
        let wrap_start = if self.gs.smask_idx.is_none() {
            self.text_obj_start_inst
                .filter(|&(_, slot, _)| slot == parent_slot)
                .map_or(page.instances.len(), |(idx, _, _)| idx)
        } else {
            page.instances.len()
        };
        if let Some((gbbox, gm_idx, push_inst_idx)) = page.insert_group_push_before(
            wrap_start,
            sc_rect,
            self.gs.scissor,
            next_slot,
            parent_slot,
            false,
            true,
            self.gs.alpha_is_shape,
            self.gs.smask_idx,
            self.gs.soft_mask.is_some_and(|(_, l)| l),
        ) {
            let saved_in_knockout = self.gs.in_knockout_group;
            let saved_smask_idx = self.gs.smask_idx;
            let saved_soft_mask = self.gs.soft_mask;
            let saved_page_smask = page.active_smask_idx;
            self.gs.group_slot = next_slot;
            self.gs.in_knockout_group = true;
            self.gs.smask_idx = None;
            self.gs.soft_mask = None;
            page.active_smask_idx = None;
            self.text_ko_group = Some(TextKnockoutGroup {
                gbbox,
                gm_idx,
                push_inst_idx,
                next_slot,
                parent_slot,
                saved_in_knockout,
                saved_smask_idx,
                saved_soft_mask,
                saved_page_smask,
                stack_depth: self.stack.len(),
            });
        }
    }

    #[inline]
    fn close_text_knockout_group(&mut self, page: &mut TransducedPage) {
        self.text_obj_start_inst = None;
        if let Some(ko) = self.text_ko_group.take() {
            self.flush_ribbon_layer(page);
            self.gs.group_slot = ko.parent_slot;
            self.gs.in_knockout_group = ko.saved_in_knockout;
            self.gs.smask_idx = ko.saved_smask_idx;
            self.gs.soft_mask = ko.saved_soft_mask;
            page.active_smask_idx = ko.saved_page_smask;
            let tight_bbox = page.tighten_group_bbox(ko.push_inst_idx, ko.gbbox);
            page.emit_group_pop_with_meta(
                tight_bbox,
                ko.next_slot,
                ko.parent_slot,
                PdfBlendMode::Normal,
                1.0,
                ko.gm_idx,
                ko.saved_smask_idx.is_some(),
                ko.saved_soft_mask.is_some_and(|(_, l)| l),
            );
        }
    }

    #[inline]
    fn flush_ribbon_layer(&mut self, page: &mut TransducedPage) {
        if let Some(layer) = self.active_ribbon_layer.take() {
            layer.flush(page);
        }
    }

    /// Try to coalesce a single straight sub-pixel-dashed stroke into `active_ribbon_layer`.
    /// Returns `true` if handled (either merged or started a new ribbon layer or zero duty).
    fn try_stroke_disjoint_ribbon(&mut self, page: &mut TransducedPage) -> bool {
        let gs = &self.gs;
        if self.path.is_empty()
            || (gs.stroke_alpha <= 0.0 && !gs.in_knockout_group)
            || gs.scissor.is_empty()
            || (gs.stroke_pattern.is_none() && is_none_color_space(&gs.stroke_cs))
        {
            return false;
        }
        if let [kurbo::PathEl::MoveTo(p0), kurbo::PathEl::LineTo(p1)] = self.path.els.as_slice()
            && !gs.dash_array.is_empty()
            && gs.stroke_pattern.is_none()
            && gs.smask_idx.is_none()
            && gs.blend_mode == PdfBlendMode::Normal
            && !gs.in_knockout_group
            && gs.ctm.is_isotropic()
            && matches!(gs.line_cap, LineCap::Butt | LineCap::Square)
        {
            let scale = gs.ctm.isotropic_scale();
            let dev_width = if gs.line_width <= 0.0 {
                1.0
            } else {
                gs.line_width as f64 * scale
            };
            if dev_width.is_finite() && (0.5..=2048.0).contains(&dev_width) {
                let d0 = gs.ctm.transform_point(p0.x, p0.y);
                let d1 = gs.ctm.transform_point(p1.x, p1.y);
                let vx = d1.0 - d0.0;
                let vy = d1.1 - d0.1;
                let seg_len = vx.hypot(vy);
                if seg_len > 1.0
                    && seg_len.is_finite()
                    && let Some(duty) = compute_subpixel_dash_duty(
                        &gs.dash_array,
                        scale as f32,
                        seg_len,
                        gs.line_cap,
                        dev_width,
                    )
                {
                    if duty <= 1e-4 {
                        return true;
                    }
                    let mut dx = (vx / seg_len) as f32;
                    let mut dy = (vy / seg_len) as f32;
                    if dx < -1e-6 || (dx.abs() <= 1e-6 && dy < 0.0) {
                        dx = -dx;
                        dy = -dy;
                    }
                    let nx = -dy;
                    let ny = dx;
                    let hw = (0.5 * dev_width) as f32;
                    let cap_ext = if gs.line_cap == LineCap::Square {
                        hw
                    } else {
                        0.0
                    };
                    let ta = (d0.0 as f32) * dx + (d0.1 as f32) * dy;
                    let tb = (d1.0 as f32) * dx + (d1.1 as f32) * dy;
                    let t0 = ta.min(tb) - cap_ext;
                    let t1 = ta.max(tb) + cap_ext;
                    let pc = (d0.0 as f32) * nx + (d0.1 as f32) * ny;
                    let ribbon = DisjointRibbon {
                        p0: pc - hw,
                        p1: pc + hw,
                        t0,
                        t1,
                        duty,
                    };
                    let corners = [
                        (t0 * dx + ribbon.p0 * nx, t0 * dy + ribbon.p0 * ny),
                        (t1 * dx + ribbon.p0 * nx, t1 * dy + ribbon.p0 * ny),
                        (t1 * dx + ribbon.p1 * nx, t1 * dy + ribbon.p1 * ny),
                        (t0 * dx + ribbon.p1 * nx, t0 * dy + ribbon.p1 * ny),
                    ];
                    let [sr, sg, sb, _] = srgb_f32_to_u8(gs.stroke_rgb, 1.0);
                    let rgb = [sr, sg, sb];
                    let rgb_f32 = gs.stroke_rgb;
                    let stroke_alpha = gs.stroke_alpha;
                    let scissor = gs.scissor;
                    let group_slot = gs.group_slot;

                    let merged = if let Some(ref mut layer) = self.active_ribbon_layer {
                        if layer.rgb == rgb
                            && (layer.stroke_alpha - stroke_alpha).abs() <= 1e-4
                            && layer.scissor == scissor
                            && layer.group_slot == group_slot
                            && (layer.nx * nx + layer.ny * ny).abs() > 0.9999
                        {
                            layer.try_insert(ribbon, corners)
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if merged {
                        return true;
                    }
                    self.flush_ribbon_layer(page);
                    let mut layer = DisjointRibbonLayer {
                        rgb,
                        rgb_f32,
                        stroke_alpha,
                        scissor,
                        group_slot,
                        dx,
                        dy,
                        nx,
                        ny,
                        intervals: Vec::with_capacity(64),
                        ribbons: Vec::with_capacity(64),
                        bbox: [
                            f32::INFINITY,
                            f32::INFINITY,
                            f32::NEG_INFINITY,
                            f32::NEG_INFINITY,
                        ],
                    };
                    layer.try_insert(ribbon, corners);
                    self.active_ribbon_layer = Some(layer);
                    return true;
                }
            }
        }
        false
    }

    /// Reset execution state for a new page while retaining all heap capacities (0 steady-state allocs).
    pub fn reset_retaining_capacity(&mut self, initial_gs: GraphicsState) {
        self.gs = initial_gs;
        self.stack.clear();
        self.path.clear();
        self.pending_clip = None;
        self.operands.clear();
        self.array_pool.clear();
        self.oc_hidden_depth = 0;
        self.bdc_stack.clear();
        self.active_clip_depth = 0;
        self.ops_executed = 0;
        self.text_clip.clear();
        self.active_ribbon_layer = None;
        self.text_ko_group = None;
        self.text_obj_start_inst = None;
    }

    /// Pop any unclosed `q` frames and non-rectilinear clips cleanly at end of stream.
    /// Flush any deferred ribbon layers or open text knockout groups without unwinding the
    /// graphics state stack.
    #[inline]
    pub fn flush_deferred(&mut self, page: &mut TransducedPage) {
        self.close_text_knockout_group(page);
        self.flush_ribbon_layer(page);
    }

    pub fn finish(&mut self, page: &mut TransducedPage) {
        self.close_text_knockout_group(page);
        self.flush_ribbon_layer(page);
        while self.gs.clip_pushes_in_frame > 0 {
            self.gs.clip_pushes_in_frame -= 1;
            page.emit_clip_pop(self.gs.scissor, self.active_clip_depth);
            self.active_clip_depth = self.active_clip_depth.saturating_sub(1);
        }
        while let Some(prev) = self.stack.pop() {
            self.gs = prev;
            while self.gs.clip_pushes_in_frame > 0 {
                self.gs.clip_pushes_in_frame -= 1;
                page.emit_clip_pop(self.gs.scissor, self.active_clip_depth);
                self.active_clip_depth = self.active_clip_depth.saturating_sub(1);
            }
        }
    }
}

/// Pull the next complete `ChunkToken` from an `L1InflateStream` (`64 KiB` L1d ring buffer),
/// compacting & refilling seamlessly with zero full-stream buffer allocations.
enum PulledToken {
    Num(f64),
    Name(SmallVec<[u8; 24]>),
    Str(SmallVec<[u8; 64]>),
    HexStr(SmallVec<[u8; 64]>),
    ArrayStart,
    ArrayEnd,
    DictStart,
    DictEnd,
    Operator(SmallVec<[u8; 16]>),
    Eof,
}

fn decode_pdf_name_into(raw: &[u8]) -> SmallVec<[u8; 24]> {
    if !raw.contains(&b'#') {
        return SmallVec::from_slice(raw);
    }
    let hex_val = |b: u8| -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    };
    let mut out = SmallVec::with_capacity(raw.len());
    let mut i = 0usize;
    while i < raw.len() {
        if raw[i] == b'#'
            && i + 2 < raw.len()
            && let (Some(h), Some(l)) = (hex_val(raw[i + 1]), hex_val(raw[i + 2]))
        {
            out.push((h << 4) | l);
            i += 3;
            continue;
        }
        out.push(raw[i]);
        i += 1;
    }
    out
}

fn pull_next_token(
    stream: &mut L1InflateStream<'_>,
    cursor: &mut StreamingTokenCursor,
) -> Result<PulledToken> {
    loop {
        let _ = stream.ensure_filled()?;
        let eof = stream.is_eof();
        let win = stream.available();
        match cursor.next_in_window(win, eof) {
            TokenStep::Token { token, consumed } => {
                let owned = match token {
                    ChunkToken::Number(v) => PulledToken::Num(v),
                    ChunkToken::Name(b) => PulledToken::Name(decode_pdf_name_into(b)),
                    ChunkToken::LitString(b) => PulledToken::Str(SmallVec::from_slice(b)),
                    ChunkToken::HexString(b) => PulledToken::HexStr(SmallVec::from_slice(b)),
                    ChunkToken::ArrayStart => PulledToken::ArrayStart,
                    ChunkToken::ArrayEnd => PulledToken::ArrayEnd,
                    ChunkToken::DictStart => PulledToken::DictStart,
                    ChunkToken::DictEnd => PulledToken::DictEnd,
                    ChunkToken::Operator(b) => PulledToken::Operator(SmallVec::from_slice(b)),
                };
                stream.consume(consumed);
                return Ok(owned);
            }
            TokenStep::NeedRefill { consumed } => {
                stream.consume(consumed);
                let produced = stream.force_refill()?;
                if produced == 0 && stream.is_eof() {
                    // One final pass with eof == true to flush any trailing token
                    continue;
                }
                if produced == 0 && !stream.is_eof() {
                    // Single token exceeded the entire 64 KiB ring (e.g. a 100 MB hostile string):
                    // drain it in full-window chunks (bounded to 4 MiB) instead of dropping 1 byte
                    // per 64 KiB rescan (`O(N * 64 KiB)`).
                    let first = stream.available().first().copied();
                    let mut skipped = 0usize;
                    const MAX_OVERSIZED_TOKEN: usize = 4 * 1024 * 1024;
                    if first == Some(b'(') {
                        stream.consume(1);
                        let mut depth = 1u32;
                        let mut esc = false;
                        while depth > 0 {
                            let _ = stream.ensure_filled()?;
                            let win = stream.available();
                            if win.is_empty() {
                                break;
                            }
                            let mut idx = 0usize;
                            while idx < win.len() && depth > 0 {
                                let b = win[idx];
                                idx += 1;
                                if esc {
                                    esc = false;
                                } else if b == b'\\' {
                                    esc = true;
                                } else if b == b'(' {
                                    depth = depth.saturating_add(1);
                                } else if b == b')' {
                                    depth -= 1;
                                }
                            }
                            stream.consume(idx);
                            skipped = skipped.saturating_add(idx);
                            if skipped > MAX_OVERSIZED_TOKEN {
                                return Err(PdfError::LimitExceeded("oversized_content_token"));
                            }
                        }
                        return Ok(PulledToken::Str(SmallVec::new()));
                    } else if first == Some(b'<') {
                        stream.consume(1);
                        loop {
                            let _ = stream.ensure_filled()?;
                            let win = stream.available();
                            if win.is_empty() {
                                break;
                            }
                            if let Some(pos) = win.iter().position(|&b| b == b'>') {
                                stream.consume(pos + 1);
                                break;
                            }
                            let n = win.len();
                            stream.consume(n);
                            skipped = skipped.saturating_add(n);
                            if skipped > MAX_OVERSIZED_TOKEN {
                                return Err(PdfError::LimitExceeded("oversized_content_token"));
                            }
                        }
                        return Ok(PulledToken::HexStr(SmallVec::new()));
                    } else if !stream.available().is_empty() {
                        let n = stream.available().len();
                        stream.consume(n);
                    } else {
                        return Ok(PulledToken::Eof);
                    }
                }
            }
            TokenStep::Eof { consumed } => {
                stream.consume(consumed);
                return Ok(PulledToken::Eof);
            }
        }
    }
}

fn pull_array_into_pool(
    stream: &mut L1InflateStream<'_>,
    cursor: &mut StreamingTokenCursor,
    pool: &mut Vec<TransduceOperand>,
) -> Result<TransduceOperand> {
    let start = pool.len() as u32;
    let mut count = 0u32;
    loop {
        match pull_next_token(stream, cursor)? {
            PulledToken::ArrayEnd | PulledToken::Eof => break,
            PulledToken::Num(v) => {
                pool.push(TransduceOperand::Num(v));
                count += 1;
            }
            PulledToken::Name(n) => {
                pool.push(TransduceOperand::Name(n));
                count += 1;
            }
            PulledToken::Str(s) => {
                pool.push(TransduceOperand::Str(s));
                count += 1;
            }
            PulledToken::HexStr(h) => {
                pool.push(TransduceOperand::HexStr(h));
                count += 1;
            }
            PulledToken::ArrayStart => {
                let nested = pull_array(stream, cursor, 1)?;
                pool.push(TransduceOperand::Array(nested));
                count += 1;
            }
            PulledToken::DictStart => {
                let d = pull_dict(stream, cursor, 1)?;
                pool.push(TransduceOperand::Dict(d));
                count += 1;
            }
            PulledToken::DictEnd | PulledToken::Operator(_) => {}
        }
        if count > 16_384 {
            break;
        }
    }
    Ok(TransduceOperand::ArraySpan(start, count))
}

fn pull_array(
    stream: &mut L1InflateStream<'_>,
    cursor: &mut StreamingTokenCursor,
    depth: u32,
) -> Result<Vec<TransduceOperand>> {
    let mut items = Vec::new();
    if depth > 16 {
        return Ok(items);
    }
    loop {
        match pull_next_token(stream, cursor)? {
            PulledToken::ArrayEnd | PulledToken::Eof => break,
            PulledToken::Num(v) => items.push(TransduceOperand::Num(v)),
            PulledToken::Name(n) => items.push(TransduceOperand::Name(n)),
            PulledToken::Str(s) => items.push(TransduceOperand::Str(s)),
            PulledToken::HexStr(h) => items.push(TransduceOperand::HexStr(h)),
            PulledToken::ArrayStart => {
                items.push(TransduceOperand::Array(pull_array(
                    stream,
                    cursor,
                    depth + 1,
                )?));
            }
            PulledToken::DictStart => {
                items.push(TransduceOperand::Dict(pull_dict(
                    stream,
                    cursor,
                    depth + 1,
                )?));
            }
            PulledToken::DictEnd | PulledToken::Operator(_) => {}
        }
        if items.len() > 16_384 {
            break;
        }
    }
    Ok(items)
}

fn pull_dict(
    stream: &mut L1InflateStream<'_>,
    cursor: &mut StreamingTokenCursor,
    depth: u32,
) -> Result<Vec<(SmallVec<[u8; 16]>, TransduceOperand)>> {
    let mut pairs = Vec::new();
    if depth > 16 {
        return Ok(pairs);
    }
    loop {
        let key = match pull_next_token(stream, cursor)? {
            PulledToken::DictEnd | PulledToken::Eof => break,
            PulledToken::Name(n) => SmallVec::from_slice(&n),
            _ => continue,
        };
        let val = match pull_next_token(stream, cursor)? {
            PulledToken::DictEnd | PulledToken::Eof => break,
            PulledToken::Num(v) => TransduceOperand::Num(v),
            PulledToken::Name(n) => TransduceOperand::Name(n),
            PulledToken::Str(s) => TransduceOperand::Str(s),
            PulledToken::HexStr(h) => TransduceOperand::HexStr(h),
            PulledToken::ArrayStart => {
                TransduceOperand::Array(pull_array(stream, cursor, depth + 1)?)
            }
            PulledToken::DictStart => TransduceOperand::Dict(pull_dict(stream, cursor, depth + 1)?),
            PulledToken::Operator(op) => TransduceOperand::Name(SmallVec::from_slice(&op)),
            PulledToken::ArrayEnd => continue,
        };
        pairs.push((key, val));
        if pairs.len() > 256 {
            break;
        }
    }
    Ok(pairs)
}

type InlineImagePayload = (Vec<(SmallVec<[u8; 16]>, TransduceOperand)>, Vec<u8>);

fn pull_inline_image(
    stream: &mut L1InflateStream<'_>,
    cursor: &mut StreamingTokenCursor,
) -> Result<InlineImagePayload> {
    let mut dict = Vec::new();
    loop {
        match pull_next_token(stream, cursor)? {
            PulledToken::Eof => return Ok((dict, Vec::new())),
            PulledToken::Operator(op) if op.as_slice() == b"ID" => break,
            PulledToken::Name(k) => {
                let val = match pull_next_token(stream, cursor)? {
                    PulledToken::Num(v) => TransduceOperand::Num(v),
                    PulledToken::Name(n) => TransduceOperand::Name(n),
                    PulledToken::Str(s) => TransduceOperand::Str(s),
                    PulledToken::HexStr(h) => TransduceOperand::HexStr(h),
                    PulledToken::ArrayStart => {
                        TransduceOperand::Array(pull_array(stream, cursor, 1)?)
                    }
                    PulledToken::DictStart => TransduceOperand::Dict(pull_dict(stream, cursor, 1)?),
                    PulledToken::Operator(op) if op.as_slice() == b"ID" => break,
                    PulledToken::Operator(op) => TransduceOperand::Name(SmallVec::from_slice(&op)),
                    PulledToken::Eof => return Ok((dict, Vec::new())),
                    PulledToken::ArrayEnd | PulledToken::DictEnd => continue,
                };
                dict.push((SmallVec::from_slice(&k), val));
            }
            _ => {}
        }
    }

    // Consume single mandatory whitespace byte immediately following `ID` (ISO 32000-1 §8.9.7).
    let win = stream.ensure_filled()?;
    if !win.is_empty() && is_pdf_ws(win[0]) {
        let skip = if win.len() >= 2 && win[0] == b'\r' && win[1] == b'\n' {
            2
        } else {
            1
        };
        stream.consume(skip);
    }

    // Estimate minimum raw byte length for uncompressed inline images so binary `EI` sequences
    // inside pixel data cannot prematurely terminate the inline image payload.
    let get_d = |k1: &[u8], k2: &[u8]| -> Option<&TransduceOperand> {
        dict.iter()
            .find(|(k, _)| k.as_slice() == k1 || k.as_slice() == k2)
            .map(|(_, v)| v)
    };
    let has_filter = get_d(b"F", b"Filter").is_some();
    let is_flate = match get_d(b"F", b"Filter") {
        Some(TransduceOperand::Name(n)) => matches!(n.as_slice(), b"Fl" | b"FlateDecode"),
        Some(TransduceOperand::Array(arr)) => arr
            .first()
            .and_then(TransduceOperand::as_name)
            .is_some_and(|n| matches!(n, b"Fl" | b"FlateDecode")),
        _ => false,
    };
    let expected_raw_min: usize = if !has_filter {
        let w = get_d(b"W", b"Width")
            .and_then(TransduceOperand::as_f64)
            .unwrap_or(0.0)
            .max(0.0) as usize;
        let h = get_d(b"H", b"Height")
            .and_then(TransduceOperand::as_f64)
            .unwrap_or(0.0)
            .max(0.0) as usize;
        let is_mask = get_d(b"IM", b"ImageMask")
            .and_then(TransduceOperand::as_name)
            .is_some_and(|n| n == b"true");
        let bpc = if is_mask {
            1usize
        } else {
            get_d(b"BPC", b"BitsPerComponent")
                .and_then(TransduceOperand::as_f64)
                .map(|v| (v as usize).clamp(1, 16))
                .unwrap_or(8)
        };
        let nc = if is_mask {
            1usize
        } else {
            match get_d(b"CS", b"ColorSpace") {
                Some(TransduceOperand::Name(n)) => match n.as_slice() {
                    b"G" | b"DeviceGray" => 1,
                    b"CMYK" | b"DeviceCMYK" => 4,
                    _ => 3,
                },
                Some(TransduceOperand::Array(arr)) => {
                    match arr.first().and_then(TransduceOperand::as_name) {
                        Some(b"I" | b"Indexed") => 1,
                        Some(b"CMYK" | b"DeviceCMYK") => 4,
                        Some(b"G" | b"DeviceGray") => 1,
                        _ => 3,
                    }
                }
                _ => 3,
            }
        };
        let row_bytes = (w.saturating_mul(nc).saturating_mul(bpc)).div_ceil(8);
        row_bytes.saturating_mul(h)
    } else {
        0
    };

    // Incremental O(N) DEFLATE StreamEnd tracker for Flate-compressed inline images so literal
    // ` EI ` sequences inside uncompressed stored blocks never prematurely terminate the image
    // AND millions of false `EI` sequences never cause O(N^2) re-decompression.
    struct IncrementalFlateProbe {
        dec: flate2::Decompress,
        zlib_mode: bool,
        fed_total: usize,
        out_total: usize,
        done: bool,
    }
    impl IncrementalFlateProbe {
        fn new() -> Self {
            Self {
                dec: flate2::Decompress::new(true),
                zlib_mode: true,
                fed_total: 0,
                out_total: 0,
                done: false,
            }
        }
        fn feed_slice(&mut self, mut slice: &[u8]) -> core::result::Result<(), ()> {
            let mut scratch = [0u8; 4096];
            while !slice.is_empty() && !self.done {
                let prev_in = self.dec.total_in();
                let prev_out = self.dec.total_out();
                match self
                    .dec
                    .decompress(slice, &mut scratch, flate2::FlushDecompress::None)
                {
                    Ok(flate2::Status::StreamEnd) => {
                        let consumed = (self.dec.total_in() - prev_in) as usize;
                        self.fed_total += consumed;
                        self.done = true;
                        return Ok(());
                    }
                    Ok(flate2::Status::Ok) | Ok(flate2::Status::BufError) => {
                        let consumed = (self.dec.total_in() - prev_in) as usize;
                        let produced = (self.dec.total_out() - prev_out) as usize;
                        slice = &slice[consumed..];
                        self.fed_total += consumed;
                        self.out_total += produced;
                        if self.out_total > 64 * 1024 * 1024 {
                            self.done = true;
                            return Ok(());
                        }
                        if consumed == 0 && produced == 0 {
                            break;
                        }
                    }
                    Err(_) => return Err(()),
                }
            }
            Ok(())
        }
        fn is_complete(&mut self, prefix: &[u8], suffix: &[u8]) -> bool {
            if self.done {
                return true;
            }
            for _attempt in 0..2 {
                let mut err = false;
                if self.fed_total < prefix.len()
                    && self.feed_slice(&prefix[self.fed_total..]).is_err()
                {
                    err = true;
                }
                if !err && !self.done {
                    let suf_off = self.fed_total.saturating_sub(prefix.len());
                    if suf_off < suffix.len() && self.feed_slice(&suffix[suf_off..]).is_err() {
                        err = true;
                    }
                }
                if !err {
                    return self.done;
                }
                if self.zlib_mode {
                    // Retry once as raw DEFLATE (no 2-byte zlib header).
                    self.dec = flate2::Decompress::new(false);
                    self.zlib_mode = false;
                    self.fed_total = 0;
                    self.out_total = 0;
                } else {
                    self.done = true;
                    return true;
                }
            }
            self.done = true;
            true
        }
    }
    let mut flate_probe = if is_flate {
        Some(IncrementalFlateProbe::new())
    } else {
        None
    };

    // Read raw inline image payload up to `<ws>EI<ws|eof>` bounded to 16 MiB.
    let mut img_bytes = Vec::new();
    let mut discarded = false;
    const MAX_INLINE_IMG: usize = 16 * 1024 * 1024;
    loop {
        let _ = stream.ensure_filled()?;
        let eof = stream.is_eof();
        let win = stream.available();
        if win.is_empty() {
            break;
        }
        // Scan for `EI` bounded by whitespace (and past `expected_raw_min` / Flate StreamEnd)
        let mut found: Option<(usize, usize)> = None;
        for i in 0..win.len().saturating_sub(1) {
            if win[i] == b'E' && win[i + 1] == b'I' {
                let prev_ws = if i > 0 {
                    is_pdf_ws(win[i - 1])
                } else {
                    discarded || img_bytes.last().is_none_or(|&b| is_pdf_ws(b))
                };
                let next_ws = if i + 2 < win.len() {
                    is_pdf_ws(win[i + 2])
                } else {
                    eof
                };
                if prev_ws && next_ws {
                    let trim_end = if i > 0 && is_pdf_ws(win[i - 1]) {
                        i - 1
                    } else {
                        i
                    };
                    if discarded
                        || (img_bytes.len() + trim_end >= expected_raw_min
                            && flate_probe
                                .as_mut()
                                .is_none_or(|p| p.is_complete(&img_bytes, &win[..trim_end])))
                    {
                        found = Some((trim_end, i + 2));
                        break;
                    }
                }
            }
        }
        if let Some((payload_end, consume_end)) = found {
            if !discarded {
                img_bytes.extend_from_slice(&win[..payload_end]);
            }
            stream.consume(consume_end);
            break;
        }
        // Keep 3-byte overlap in case `EI` straddles a refill boundary
        if eof {
            if !discarded {
                // Lenient fallback for non-conforming PDFs omitting whitespace before `EI` at stream tail.
                let mut tail_end = win.len();
                while tail_end > 0 && is_pdf_ws(win[tail_end - 1]) {
                    tail_end -= 1;
                }
                if tail_end >= 2 && win[tail_end - 2] == b'E' && win[tail_end - 1] == b'I' {
                    img_bytes.extend_from_slice(&win[..tail_end - 2]);
                } else {
                    img_bytes.extend_from_slice(win);
                }
            }
            let n = win.len();
            stream.consume(n);
            break;
        }
        let take = win.len().saturating_sub(3);
        if take > 0 {
            if !discarded {
                if img_bytes.len() + take > MAX_INLINE_IMG {
                    img_bytes.clear();
                    discarded = true;
                } else {
                    img_bytes.extend_from_slice(&win[..take]);
                }
            }
            stream.consume(take);
        } else if stream.force_refill()? == 0 {
            let n = stream.available().len();
            if !discarded {
                img_bytes.extend_from_slice(stream.available());
            }
            stream.consume(n);
            break;
        }
    }
    Ok((dict, img_bytes))
}

/// Fused streaming PDF content-stream transducer driving `L1InflateStream` (`64 KiB` L1d ring)
/// directly into `TransducedPage` (`PageAlignedSlab<PrimitiveInstance>`) with **zero intermediate
/// IR** and **0 full-stream `Vec<u8>` allocation**!
pub fn transduce_l1_stream(
    stream: &mut L1InflateStream<'_>,
    state: &mut StreamTransduceState,
    res: &dyn TransduceResources,
    atlas: &BandCurveAtlas,
    page: &mut TransducedPage,
    limits: &RenderLimits,
) -> Result<()> {
    let mut cursor = StreamingTokenCursor::new();
    let max_ops = limits.max_content_ops.max(500_000);

    loop {
        match pull_next_token(stream, &mut cursor)? {
            PulledToken::Eof => break,
            PulledToken::Num(v) => {
                if state.operands.len() < 256 {
                    state.operands.push(TransduceOperand::Num(v));
                }
            }
            PulledToken::Name(n) => {
                if state.operands.len() < 256 {
                    state.operands.push(TransduceOperand::Name(n));
                }
            }
            PulledToken::Str(s) => {
                if state.operands.len() < 256 {
                    state.operands.push(TransduceOperand::Str(s));
                }
            }
            PulledToken::HexStr(h) => {
                if state.operands.len() < 256 {
                    state.operands.push(TransduceOperand::HexStr(h));
                }
            }
            PulledToken::ArrayStart => {
                let span = pull_array_into_pool(stream, &mut cursor, &mut state.array_pool)?;
                if state.operands.len() < 256 {
                    state.operands.push(span);
                }
            }
            PulledToken::DictStart => {
                let d = pull_dict(stream, &mut cursor, 0)?;
                if state.operands.len() < 256 {
                    state.operands.push(TransduceOperand::Dict(d));
                }
            }
            PulledToken::ArrayEnd | PulledToken::DictEnd => {}
            PulledToken::Operator(op) => {
                state.ops_executed += 1;
                if state.ops_executed > max_ops {
                    return Err(PdfError::LimitExceeded("max_ops_per_page"));
                }
                if (state.ops_executed & 1023) == 0 {
                    page.check_scene_budget(0)?;
                }
                if op.as_slice() == b"BI" {
                    state.flush_ribbon_layer(page);
                    let (dict, img_bytes) = pull_inline_image(stream, &mut cursor)?;
                    if state.oc_hidden_depth == 0 && !img_bytes.is_empty() {
                        let _ = res.draw_inline_image(&dict, &img_bytes, &state.gs, page);
                    }
                    state.operands.clear();
                    state.array_pool.clear();
                    continue;
                }
                execute_operator(op.as_slice(), state, res, atlas, page)?;
                state.operands.clear();
                state.array_pool.clear();
            }
        }
    }
    Ok(())
}

/// Apply any pending `W` / `W*` clip path to `state.gs` (rectilinear axis-aligned fast path narrows
/// `gs.scissor` with ZERO GPU instances; curved/rotated clips emit `PrimKind::ClipPush`!).
fn apply_pending_clip(
    state: &mut StreamTransduceState,
    atlas: &BandCurveAtlas,
    page: &mut TransducedPage,
) -> Result<()> {
    let Some(even_odd) = state.pending_clip.take() else {
        return Ok(());
    };
    state.flush_ribbon_layer(page);
    if state.path.is_empty() {
        return Ok(());
    }
    if state.path.els.len() > 4_000_000 {
        return Err(PdfError::LimitExceeded("max_clip_segments"));
    }

    // Rectilinear Scissor Fast Path (`x y w h re W n` under axis-aligned CTM -> 0 GPU instances!)
    if state.gs.ctm.is_axis_aligned()
        && let Some([x, y, w, h]) = state.path.try_single_rect()
    {
        let p0 = state.gs.ctm.transform_point(x, y);
        let p1 = state.gs.ctm.transform_point(x + w, y + h);
        let r = RectF32::new(
            p0.0.min(p1.0) as f32,
            p0.1.min(p1.1) as f32,
            p0.0.max(p1.0) as f32,
            p0.1.max(p1.1) as f32,
        );
        let b = r.to_device_bbox(page.page_width_px(), page.page_height_px());
        state.gs.scissor = state.gs.scissor.intersect(ScissorRect {
            x0: b[0],
            y0: b[1],
            x1: b[2],
            y1: b[3],
        });
        return Ok(());
    }

    // Arbitrary / rotated clip -> compile into `BandCurveAtlas` and emit `PrimKind::ClipPush`,
    // routing dense paths (`> 512` elements) or band overflows straight to `ClipDirectPath`.
    // When a clip was already pushed in the current `q` frame (`clip_pushes_in_frame > 0`),
    // emit `CLIP_INTERSECT` in-place so deep chained `W n` sequences stay at depth 1.
    let intersect_in_place = state.gs.clip_pushes_in_frame > 0 && state.active_clip_depth > 0;
    let clip_depth_arg = if intersect_in_place {
        state.active_clip_depth
    } else {
        state.active_clip_depth.saturating_add(1)
    };

    // Fast exact `f32` device-space clip path for chained `CLIP_INTERSECT` sequences and compact
    // large clips (`<= 64` path elements): avoids `f16` quantization and `BandCurveAtlas` churn.
    if state.path.els.len() <= 64 && (intersect_in_place || state.path.has_curves) {
        let mut segs = smallvec::SmallVec::<[crate::scene::ClipSegF32; 64]>::new();
        if let Some(dev_box) =
            crate::path_emit::elements_to_clip_segs_f32(&state.path.els, state.gs.ctm, &mut segs)
            && (intersect_in_place || dev_box.width().max(dev_box.height()) > 256.0)
        {
            let ok = page.emit_clip_f32(
                &segs,
                dev_box,
                state.gs.scissor,
                even_odd,
                clip_depth_arg,
                intersect_in_place,
            );
            if ok {
                if !intersect_in_place {
                    state.active_clip_depth = clip_depth_arg;
                    state.gs.clip_pushes_in_frame = state.gs.clip_pushes_in_frame.saturating_add(1);
                }
                let b = dev_box.to_device_bbox(page.page_width_px(), page.page_height_px());
                state.gs.scissor = state.gs.scissor.intersect(ScissorRect {
                    x0: b[0],
                    y0: b[1],
                    x1: b[2],
                    y1: b[3],
                });
                return Ok(());
            } else {
                state.gs.scissor = ScissorRect {
                    x0: 0,
                    y0: 0,
                    x1: 0,
                    y1: 0,
                };
                return Ok(());
            }
        }
    }

    if state.path.els.len() <= 512
        && let Some((origin, verbs, coords, h)) = normalize_and_hash_path(&state.path.els)
        && let Some((header_idx, bbox_em)) = atlas.get_or_insert_outline(h, &verbs, &coords)
    {
        let fwd = state
            .gs
            .ctm
            .pre_concat(Affine2DF64::translate(origin[0] as f64, origin[1] as f64))
            .to_f32();
        let dev_box =
            fwd.transform_rect(RectF32::new(bbox_em[0], bbox_em[1], bbox_em[2], bbox_em[3]));
        // Route large or complex standalone curved clips to exact `f32` `ClipDirectPath`.
        let max_side = dev_box.width().max(dev_box.height());
        let force_direct = !intersect_in_place
            && state.path.has_curves
            && (max_side > 768.0 || (state.path.els.len() >= 64 && max_side > 256.0));
        if !force_direct {
            let ok = if intersect_in_place {
                page.emit_clip_intersect(
                    header_idx,
                    bbox_em,
                    fwd,
                    state.gs.scissor,
                    even_odd,
                    clip_depth_arg,
                )
            } else {
                page.emit_clip_push(
                    header_idx,
                    bbox_em,
                    fwd,
                    state.gs.scissor,
                    even_odd,
                    clip_depth_arg,
                )
            };
            if ok {
                if !intersect_in_place {
                    state.active_clip_depth = clip_depth_arg;
                    state.gs.clip_pushes_in_frame = state.gs.clip_pushes_in_frame.saturating_add(1);
                }
                let b = dev_box.to_device_bbox(page.page_width_px(), page.page_height_px());
                state.gs.scissor = state.gs.scissor.intersect(ScissorRect {
                    x0: b[0],
                    y0: b[1],
                    x1: b[2],
                    y1: b[3],
                });
                return Ok(());
            } else {
                state.gs.scissor = ScissorRect {
                    x0: 0,
                    y0: 0,
                    x1: 0,
                    y1: 0,
                };
                return Ok(());
            }
        }
    }
    if let Some((d_verbs, d_coords, dev_box)) =
        elements_to_device_path(&state.path.els, state.gs.ctm)
    {
        let ok = if intersect_in_place {
            page.emit_clip_direct_path_intersect(
                d_verbs,
                d_coords,
                dev_box,
                state.gs.scissor,
                even_odd,
                clip_depth_arg,
            )
        } else {
            page.emit_clip_direct_path(
                d_verbs,
                d_coords,
                dev_box,
                state.gs.scissor,
                even_odd,
                clip_depth_arg,
            )
        };
        if ok {
            if !intersect_in_place {
                state.active_clip_depth = clip_depth_arg;
                state.gs.clip_pushes_in_frame = state.gs.clip_pushes_in_frame.saturating_add(1);
            }
            let b = dev_box.to_device_bbox(page.page_width_px(), page.page_height_px());
            state.gs.scissor = state.gs.scissor.intersect(ScissorRect {
                x0: b[0],
                y0: b[1],
                x1: b[2],
                y1: b[3],
            });
        } else {
            state.gs.scissor = ScissorRect {
                x0: 0,
                y0: 0,
                x1: 0,
                y1: 0,
            };
        }
    } else {
        // Non-empty path with zero area (e.g. degenerate `x y m W n`):
        // clipping to a zero-area path yields an empty clip region.
        state.gs.scissor = ScissorRect {
            x0: 0,
            y0: 0,
            x1: 0,
            y1: 0,
        };
    }
    Ok(())
}

/// Paint a stroked path using either a Type 1 Tiling Pattern (expanded to its filled stroke
/// outline) or the standard stroke transducer.
fn paint_stroke_with_resources(
    path: &TransducePathBuilder,
    gs: &GraphicsState,
    res: &dyn TransduceResources,
    atlas: &BandCurveAtlas,
    page: &mut TransducedPage,
) -> Result<()> {
    if let Some(ActivePattern::Tiling { obj_id, base_ctm }) = gs.stroke_pattern {
        if let Some((expanded, post_fwd, alpha_mul)) =
            crate::path_emit::expand_stroke_to_fill_path(path, gs, true)
        {
            let mut fill_gs = gs.clone();
            fill_gs.ctm = post_fwd;
            fill_gs.fill_rgb = gs.stroke_rgb;
            fill_gs.fill_alpha = (gs.stroke_alpha * alpha_mul).clamp(0.0, 1.0);
            fill_gs.fill_pattern = gs.stroke_pattern;
            res.paint_tiling_pattern(obj_id, base_ctm, &expanded, false, &fill_gs, atlas, page)?;
        }
        return Ok(());
    }
    transduce_stroke_path(path, gs, atlas, page);
    Ok(())
}

/// Paint combined fill + stroke (`B`, `B*`, `b`, `b*`). Per ISO 32000-1 §11.7.4.4, when the stroke
/// is translucent (`CA < 1`) or uses a non-Normal blend mode, the fill and stroke execute inside an
/// implicit non-isolated knockout transparency group so the stroke knocks out the fill underneath!
fn paint_fill_and_stroke(
    state: &StreamTransduceState,
    res: &dyn TransduceResources,
    even_odd: bool,
    atlas: &BandCurveAtlas,
    page: &mut TransducedPage,
) -> Result<()> {
    let needs_ko = state.gs.stroke_alpha < 0.9999
        || state.gs.blend_mode != pedefeitor_core::PdfBlendMode::Normal;
    if !needs_ko {
        if let Some(ActivePattern::Tiling { obj_id, base_ctm }) = state.gs.fill_pattern {
            res.paint_tiling_pattern(
                obj_id,
                base_ctm,
                &state.path,
                even_odd,
                &state.gs,
                atlas,
                page,
            )?;
        } else {
            transduce_fill_path(&state.path, even_odd, &state.gs, atlas, page);
        }
        paint_stroke_with_resources(&state.path, &state.gs, res, atlas, page)?;
        return Ok(());
    }
    let parent_slot = state.gs.group_slot;
    let next_slot = parent_slot.saturating_add(1);
    let sc_rect = RectF32::new(
        state.gs.scissor.x0 as f32,
        state.gs.scissor.y0 as f32,
        state.gs.scissor.x1 as f32,
        state.gs.scissor.y1 as f32,
    );
    let pushed = page.emit_group_push_with_meta(
        sc_rect,
        state.gs.scissor,
        next_slot,
        parent_slot,
        false,
        true,
        state.gs.alpha_is_shape,
        state.gs.smask_idx,
        state.gs.soft_mask.is_some_and(|(_, l)| l),
    );
    if let Some((gbbox, gm_idx)) = pushed {
        let mut inner_gs = state.gs.clone();
        inner_gs.group_slot = next_slot;
        inner_gs.in_knockout_group = true;
        inner_gs.smask_idx = None;
        inner_gs.soft_mask = None;
        let saved_sm = page.active_smask_idx;
        page.active_smask_idx = None;
        if let Some(ActivePattern::Tiling { obj_id, base_ctm }) = inner_gs.fill_pattern {
            res.paint_tiling_pattern(
                obj_id,
                base_ctm,
                &state.path,
                even_odd,
                &inner_gs,
                atlas,
                page,
            )?;
        } else {
            transduce_fill_path(&state.path, even_odd, &inner_gs, atlas, page);
        }
        paint_stroke_with_resources(&state.path, &inner_gs, res, atlas, page)?;
        page.active_smask_idx = saved_sm;
        page.emit_group_pop_with_meta(
            gbbox,
            next_slot,
            parent_slot,
            pedefeitor_core::PdfBlendMode::Normal,
            1.0,
            gm_idx,
            state.gs.smask_idx.is_some(),
            state.gs.soft_mask.is_some_and(|(_, l)| l),
        );
    }
    Ok(())
}

/// Dispatch one PDF content-stream operator directly into `state` and `page`.
fn execute_operator(
    op: &[u8],
    state: &mut StreamTransduceState,
    res: &dyn TransduceResources,
    atlas: &BandCurveAtlas,
    page: &mut TransducedPage,
) -> Result<()> {
    let ops = &state.operands;
    let hidden = state.oc_hidden_depth > 0;

    match op {
        // ---- Graphics State Stack ----
        b"q" => {
            if state.stack.len() < 128 {
                let mut saved = state.gs.clone();
                saved.clip_pushes_in_frame = 0;
                state.stack.push(state.gs.clone());
                state.gs.clip_pushes_in_frame = 0;
                let _ = saved;
            }
        }
        b"Q" => {
            if state
                .text_ko_group
                .as_ref()
                .is_some_and(|ko| ko.stack_depth >= state.stack.len())
            {
                state.close_text_knockout_group(page);
            }
            if state
                .text_obj_start_inst
                .is_some_and(|(_, _, depth)| depth >= state.stack.len())
            {
                state.text_obj_start_inst = None;
            }
            let need_flush = state.gs.clip_pushes_in_frame > 0
                || state.stack.last().is_some_and(|p| {
                    p.scissor != state.gs.scissor || p.group_slot != state.gs.group_slot
                });
            if need_flush {
                state.flush_ribbon_layer(page);
            }
            while state.gs.clip_pushes_in_frame > 0 {
                state.gs.clip_pushes_in_frame -= 1;
                page.emit_clip_pop(state.gs.scissor, state.active_clip_depth);
                state.active_clip_depth = state.active_clip_depth.saturating_sub(1);
            }
            if let Some(prev) = state.stack.pop() {
                state.gs = prev;
                page.active_smask_idx = state.gs.smask_idx;
            }
        }
        b"cm" if ops.len() >= 6 => {
            let n = ops.len();
            if let (Some(a), Some(b), Some(c), Some(d), Some(e), Some(f)) = (
                ops[n - 6].as_f64(),
                ops[n - 5].as_f64(),
                ops[n - 4].as_f64(),
                ops[n - 3].as_f64(),
                ops[n - 2].as_f64(),
                ops[n - 1].as_f64(),
            ) {
                state.gs.ctm = state.gs.ctm.pre_concat(Affine2DF64::new(a, b, c, d, e, f));
            }
        }
        b"w" => {
            if let Some(w) = ops.last().and_then(TransduceOperand::as_f32) {
                state.gs.line_width = w.max(0.0);
            }
        }
        b"J" => {
            if let Some(c) = ops.last().and_then(TransduceOperand::as_f32) {
                state.gs.line_cap = match c as i32 {
                    1 => LineCap::Round,
                    2 => LineCap::Square,
                    _ => LineCap::Butt,
                };
            }
        }
        b"j" => {
            if let Some(j) = ops.last().and_then(TransduceOperand::as_f32) {
                state.gs.line_join = match j as i32 {
                    1 => LineJoin::Round,
                    2 => LineJoin::Bevel,
                    _ => LineJoin::Miter,
                };
            }
        }
        b"M" => {
            if let Some(m) = ops.last().and_then(TransduceOperand::as_f32) {
                state.gs.miter_limit = m.max(1.0);
            }
        }
        b"d" if ops.len() >= 2 => {
            let n = ops.len();
            state.gs.dash_array.clear();
            let arr_slice: &[TransduceOperand] = match &ops[n - 2] {
                TransduceOperand::Array(arr) => arr.as_slice(),
                &TransduceOperand::ArraySpan(s, len) => {
                    let s = s as usize;
                    let e = (s + len as usize).min(state.array_pool.len());
                    &state.array_pool[s..e]
                }
                _ => &[],
            };
            for item in arr_slice {
                if let Some(v) = item.as_f32() {
                    state.gs.dash_array.push(v.max(0.0));
                }
            }
            state.gs.dash_phase = ops[n - 1].as_f32().unwrap_or(0.0).max(0.0);
        }
        b"gs" => {
            if let Some(name) = ops.last().and_then(TransduceOperand::as_name) {
                flush_opt_ribbon(&mut state.active_ribbon_layer, page);
                res.resolve_ext_gstate(name, &mut state.gs, atlas, page)?;
            }
        }

        // ---- Optional Content Marked Content ----
        b"BMC" => {
            state.bdc_stack.push(false);
        }
        b"BDC" => {
            let mut hid = false;
            if ops.len() >= 2
                && ops[ops.len() - 2].as_name() == Some(b"OC")
                && let Some(prop) = ops[ops.len() - 1].as_name()
                && !res.is_oc_visible(prop)
            {
                hid = true;
                state.oc_hidden_depth += 1;
            }
            state.bdc_stack.push(hid);
        }
        b"EMC" => {
            if let Some(was_hidden) = state.bdc_stack.pop()
                && was_hidden
            {
                state.oc_hidden_depth = state.oc_hidden_depth.saturating_sub(1);
            }
        }

        // ---- Type 3 Glyph Widths ----
        b"d0" => {
            state.gs.ignore_color_ops = false;
        }
        b"d1" => {
            state.gs.ignore_color_ops = true;
        }

        // ---- Path Construction ----
        b"m" if ops.len() >= 2 => {
            if state.path.els.len() >= 10_000_000 {
                return Err(PdfError::LimitExceeded("max_path_segments"));
            }
            let n = ops.len();
            if let (Some(x), Some(y)) = (ops[n - 2].as_f64(), ops[n - 1].as_f64()) {
                state.path.move_to(x, y);
            }
        }
        b"l" if ops.len() >= 2 => {
            if state.path.els.len() >= 10_000_000 {
                return Err(PdfError::LimitExceeded("max_path_segments"));
            }
            let n = ops.len();
            if let (Some(x), Some(y)) = (ops[n - 2].as_f64(), ops[n - 1].as_f64()) {
                state.path.line_to(x, y);
            }
        }
        b"c" if ops.len() >= 6 => {
            if state.path.els.len() >= 10_000_000 {
                return Err(PdfError::LimitExceeded("max_path_segments"));
            }
            let n = ops.len();
            if let (Some(x1), Some(y1), Some(x2), Some(y2), Some(x3), Some(y3)) = (
                ops[n - 6].as_f64(),
                ops[n - 5].as_f64(),
                ops[n - 4].as_f64(),
                ops[n - 3].as_f64(),
                ops[n - 2].as_f64(),
                ops[n - 1].as_f64(),
            ) {
                state.path.curve_to(x1, y1, x2, y2, x3, y3);
            }
        }
        b"v" if ops.len() >= 4 => {
            if state.path.els.len() >= 10_000_000 {
                return Err(PdfError::LimitExceeded("max_path_segments"));
            }
            let n = ops.len();
            if let (Some(x2), Some(y2), Some(x3), Some(y3)) = (
                ops[n - 4].as_f64(),
                ops[n - 3].as_f64(),
                ops[n - 2].as_f64(),
                ops[n - 1].as_f64(),
            ) {
                let (cx, cy) = state.path.cur;
                state.path.curve_to(cx, cy, x2, y2, x3, y3);
            }
        }
        b"y" if ops.len() >= 4 => {
            if state.path.els.len() >= 10_000_000 {
                return Err(PdfError::LimitExceeded("max_path_segments"));
            }
            let n = ops.len();
            if let (Some(x1), Some(y1), Some(x3), Some(y3)) = (
                ops[n - 4].as_f64(),
                ops[n - 3].as_f64(),
                ops[n - 2].as_f64(),
                ops[n - 1].as_f64(),
            ) {
                state.path.curve_to(x1, y1, x3, y3, x3, y3);
            }
        }
        b"h" => state.path.close(),
        b"re" if ops.len() >= 4 => {
            if state.path.els.len() >= 10_000_000 {
                return Err(PdfError::LimitExceeded("max_path_segments"));
            }
            let n = ops.len();
            if let (Some(x), Some(y), Some(w), Some(h)) = (
                ops[n - 4].as_f64(),
                ops[n - 3].as_f64(),
                ops[n - 2].as_f64(),
                ops[n - 1].as_f64(),
            ) {
                state.path.rect(x, y, w, h);
            }
        }

        // ---- Clipping Operators ----
        // ISO 32000-1 §8.5.4: `W`/`W*` modifies the pending clipping path flag applied at the
        // next path-painting operator (`n`, `f`, `S`, ...), even when `W` precedes path ops.
        b"W" => state.pending_clip = Some(false),
        b"W*" => state.pending_clip = Some(true),

        // ---- Path Painting Operators ----
        b"n" => {
            apply_pending_clip(state, atlas, page)?;
            state.path.clear();
        }
        b"S" => {
            if !hidden {
                if state.gs.line_width <= 0.0 {
                    state.used_hairline_stroke = true;
                }
                if !state.try_stroke_disjoint_ribbon(page) {
                    state.flush_ribbon_layer(page);
                    paint_stroke_with_resources(&state.path, &state.gs, res, atlas, page)?;
                }
            }
            apply_pending_clip(state, atlas, page)?;
            state.path.clear();
        }
        b"s" => {
            state.path.close();
            if !hidden {
                if state.gs.line_width <= 0.0 {
                    state.used_hairline_stroke = true;
                }
                if !state.try_stroke_disjoint_ribbon(page) {
                    state.flush_ribbon_layer(page);
                    paint_stroke_with_resources(&state.path, &state.gs, res, atlas, page)?;
                }
            }
            apply_pending_clip(state, atlas, page)?;
            state.path.clear();
        }
        b"f" | b"F" => {
            state.flush_ribbon_layer(page);
            if !hidden {
                if let Some(ActivePattern::Tiling { obj_id, base_ctm }) = state.gs.fill_pattern {
                    res.paint_tiling_pattern(
                        obj_id,
                        base_ctm,
                        &state.path,
                        false,
                        &state.gs,
                        atlas,
                        page,
                    )?;
                } else {
                    transduce_fill_path(&state.path, false, &state.gs, atlas, page);
                }
            }
            apply_pending_clip(state, atlas, page)?;
            state.path.clear();
        }
        b"f*" => {
            state.flush_ribbon_layer(page);
            if !hidden {
                if let Some(ActivePattern::Tiling { obj_id, base_ctm }) = state.gs.fill_pattern {
                    res.paint_tiling_pattern(
                        obj_id,
                        base_ctm,
                        &state.path,
                        true,
                        &state.gs,
                        atlas,
                        page,
                    )?;
                } else {
                    transduce_fill_path(&state.path, true, &state.gs, atlas, page);
                }
            }
            apply_pending_clip(state, atlas, page)?;
            state.path.clear();
        }
        b"B" => {
            state.flush_ribbon_layer(page);
            if !hidden {
                if state.gs.line_width <= 0.0 {
                    state.used_hairline_stroke = true;
                }
                paint_fill_and_stroke(state, res, false, atlas, page)?;
            }
            apply_pending_clip(state, atlas, page)?;
            state.path.clear();
        }
        b"B*" => {
            state.flush_ribbon_layer(page);
            if !hidden {
                if state.gs.line_width <= 0.0 {
                    state.used_hairline_stroke = true;
                }
                paint_fill_and_stroke(state, res, true, atlas, page)?;
            }
            apply_pending_clip(state, atlas, page)?;
            state.path.clear();
        }
        b"b" => {
            state.flush_ribbon_layer(page);
            state.path.close();
            if !hidden {
                if state.gs.line_width <= 0.0 {
                    state.used_hairline_stroke = true;
                }
                paint_fill_and_stroke(state, res, false, atlas, page)?;
            }
            apply_pending_clip(state, atlas, page)?;
            state.path.clear();
        }
        b"b*" => {
            state.flush_ribbon_layer(page);
            state.path.close();
            if !hidden {
                if state.gs.line_width <= 0.0 {
                    state.used_hairline_stroke = true;
                }
                paint_fill_and_stroke(state, res, true, atlas, page)?;
            }
            apply_pending_clip(state, atlas, page)?;
            state.path.clear();
        }

        // ---- Color Spaces & Colors (ISO 32000-1 §8.6.5.6 DefaultGray / DefaultRGB / DefaultCMYK) ----
        b"g" if !state.gs.ignore_color_ops => {
            if let Some(v) = ops.last().and_then(TransduceOperand::as_f32) {
                let g = v.clamp(0.0, 1.0);
                if let Some(def_cs) = res.resolve_default_device_cs(0) {
                    state.gs.fill_rgb = def_cs.to_srgb(&[g], 4096);
                    state.gs.fill_cs = def_cs;
                } else {
                    state.gs.fill_cs = ColorSpace::DeviceGray;
                    state.gs.fill_rgb = [g, g, g];
                }
                state.gs.fill_pattern = None;
            }
        }
        b"G" if !state.gs.ignore_color_ops => {
            if let Some(v) = ops.last().and_then(TransduceOperand::as_f32) {
                let g = v.clamp(0.0, 1.0);
                if let Some(def_cs) = res.resolve_default_device_cs(0) {
                    state.gs.stroke_rgb = def_cs.to_srgb(&[g], 4096);
                    state.gs.stroke_cs = def_cs;
                } else {
                    state.gs.stroke_cs = ColorSpace::DeviceGray;
                    state.gs.stroke_rgb = [g, g, g];
                }
                state.gs.stroke_pattern = None;
            }
        }
        b"rg" if !state.gs.ignore_color_ops && ops.len() >= 3 => {
            let n = ops.len();
            if let (Some(r), Some(g), Some(b)) = (
                ops[n - 3].as_f32(),
                ops[n - 2].as_f32(),
                ops[n - 1].as_f32(),
            ) {
                let rgb = [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)];
                if let Some(def_cs) = res.resolve_default_device_cs(1) {
                    state.gs.fill_rgb = def_cs.to_srgb(&rgb, 4096);
                    state.gs.fill_cs = def_cs;
                } else {
                    state.gs.fill_cs = ColorSpace::DeviceRGB;
                    state.gs.fill_rgb = rgb;
                }
                state.gs.fill_pattern = None;
            }
        }
        b"RG" if !state.gs.ignore_color_ops && ops.len() >= 3 => {
            let n = ops.len();
            if let (Some(r), Some(g), Some(b)) = (
                ops[n - 3].as_f32(),
                ops[n - 2].as_f32(),
                ops[n - 1].as_f32(),
            ) {
                let rgb = [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)];
                if let Some(def_cs) = res.resolve_default_device_cs(1) {
                    state.gs.stroke_rgb = def_cs.to_srgb(&rgb, 4096);
                    state.gs.stroke_cs = def_cs;
                } else {
                    state.gs.stroke_cs = ColorSpace::DeviceRGB;
                    state.gs.stroke_rgb = rgb;
                }
                state.gs.stroke_pattern = None;
            }
        }
        b"k" if !state.gs.ignore_color_ops && ops.len() >= 4 => {
            let n = ops.len();
            if let (Some(c), Some(m), Some(y), Some(k)) = (
                ops[n - 4].as_f32(),
                ops[n - 3].as_f32(),
                ops[n - 2].as_f32(),
                ops[n - 1].as_f32(),
            ) {
                if let Some(def_cs) = res.resolve_default_device_cs(2) {
                    state.gs.fill_rgb = def_cs.to_srgb(&[c, m, y, k], 4096);
                    state.gs.fill_cs = def_cs;
                } else {
                    state.gs.fill_cs = ColorSpace::DeviceCMYK;
                    state.gs.fill_rgb = crate::color::cmyk_to_srgb(c, m, y, k);
                }
                state.gs.fill_pattern = None;
            }
        }
        b"K" if !state.gs.ignore_color_ops && ops.len() >= 4 => {
            let n = ops.len();
            if let (Some(c), Some(m), Some(y), Some(k)) = (
                ops[n - 4].as_f32(),
                ops[n - 3].as_f32(),
                ops[n - 2].as_f32(),
                ops[n - 1].as_f32(),
            ) {
                if let Some(def_cs) = res.resolve_default_device_cs(2) {
                    state.gs.stroke_rgb = def_cs.to_srgb(&[c, m, y, k], 4096);
                    state.gs.stroke_cs = def_cs;
                } else {
                    state.gs.stroke_cs = ColorSpace::DeviceCMYK;
                    state.gs.stroke_rgb = crate::color::cmyk_to_srgb(c, m, y, k);
                }
                state.gs.stroke_pattern = None;
            }
        }
        b"cs" if !state.gs.ignore_color_ops => {
            if let Some(name) = ops.last().and_then(TransduceOperand::as_name)
                && let Some(cs) = res.resolve_color_space(name)
            {
                state.gs.fill_rgb = initial_color_for_cs(&cs);
                state.gs.fill_cs = cs;
                state.gs.fill_pattern = None;
            }
        }
        b"CS" if !state.gs.ignore_color_ops => {
            if let Some(name) = ops.last().and_then(TransduceOperand::as_name)
                && let Some(cs) = res.resolve_color_space(name)
            {
                state.gs.stroke_rgb = initial_color_for_cs(&cs);
                state.gs.stroke_cs = cs;
                state.gs.stroke_pattern = None;
            }
        }
        b"sc" | b"scn" if !state.gs.ignore_color_ops => {
            let pat_name = ops.last().and_then(TransduceOperand::as_name);
            let comps: SmallVec<[f32; 8]> =
                ops.iter().filter_map(TransduceOperand::as_f32).collect();
            if let Some(pname) = pat_name {
                if !comps.is_empty()
                    && let ColorSpace::Pattern(Some(base)) = &state.gs.fill_cs
                {
                    state.gs.fill_rgb = base.to_srgb(&comps, 4096);
                }
                state.gs.fill_pattern = res.resolve_pattern(pname, false, &state.gs, page);
            } else if !comps.is_empty() {
                state.gs.fill_rgb = state.gs.fill_cs.to_srgb(&comps, 4096);
                state.gs.fill_pattern = None;
            }
        }
        b"SC" | b"SCN" if !state.gs.ignore_color_ops => {
            let pat_name = ops.last().and_then(TransduceOperand::as_name);
            let comps: SmallVec<[f32; 8]> =
                ops.iter().filter_map(TransduceOperand::as_f32).collect();
            if let Some(pname) = pat_name {
                if !comps.is_empty()
                    && let ColorSpace::Pattern(Some(base)) = &state.gs.stroke_cs
                {
                    state.gs.stroke_rgb = base.to_srgb(&comps, 4096);
                }
                state.gs.stroke_pattern = res.resolve_pattern(pname, true, &state.gs, page);
            } else if !comps.is_empty() {
                state.gs.stroke_rgb = state.gs.stroke_cs.to_srgb(&comps, 4096);
                state.gs.stroke_pattern = None;
            }
        }

        // ---- Text Objects & Text State ----
        b"BT" => {
            state.close_text_knockout_group(page);
            state.flush_ribbon_layer(page);
            state.gs.text.tm = Affine2DF64::IDENTITY;
            state.gs.text.tlm = Affine2DF64::IDENTITY;
            state.text_clip.clear();
            if state.gs.text_knockout {
                state.text_obj_start_inst =
                    Some((page.instances.len(), state.gs.group_slot, state.stack.len()));
            }
        }
        b"ET" => {
            state.close_text_knockout_group(page);
            if state.text_clip.active {
                state.flush_ribbon_layer(page);
                if !state.text_clip.verbs.is_empty() && !state.text_clip.bbox.is_empty() {
                    let next_depth = state.active_clip_depth.saturating_add(1);
                    let verbs = std::mem::take(&mut state.text_clip.verbs);
                    let coords = std::mem::take(&mut state.text_clip.coords);
                    let dev_box = state.text_clip.bbox;
                    if page.emit_clip_direct_path(
                        verbs,
                        coords,
                        dev_box,
                        state.gs.scissor,
                        false,
                        next_depth,
                    ) {
                        state.active_clip_depth = next_depth;
                        state.gs.clip_pushes_in_frame =
                            state.gs.clip_pushes_in_frame.saturating_add(1);
                        let b = dev_box.to_device_bbox(page.page_width_px(), page.page_height_px());
                        state.gs.scissor = state.gs.scissor.intersect(ScissorRect {
                            x0: b[0],
                            y0: b[1],
                            x1: b[2],
                            y1: b[3],
                        });
                    } else {
                        state.gs.scissor = ScissorRect {
                            x0: 0,
                            y0: 0,
                            x1: 0,
                            y1: 0,
                        };
                    }
                } else {
                    state.gs.scissor = ScissorRect {
                        x0: 0,
                        y0: 0,
                        x1: 0,
                        y1: 0,
                    };
                }
                state.text_clip.clear();
            }
        }
        b"Tc" => {
            if let Some(v) = ops.last().and_then(TransduceOperand::as_f32) {
                state.gs.text.char_spacing = v;
            }
        }
        b"Tw" => {
            if let Some(v) = ops.last().and_then(TransduceOperand::as_f32) {
                state.gs.text.word_spacing = v;
            }
        }
        b"Tz" => {
            if let Some(v) = ops.last().and_then(TransduceOperand::as_f32) {
                state.gs.text.horiz_scale = v * 0.01;
            }
        }
        b"TL" => {
            if let Some(v) = ops.last().and_then(TransduceOperand::as_f32) {
                state.gs.text.leading = v;
            }
        }
        b"Tf" if ops.len() >= 2 => {
            let n = ops.len();
            if let (Some(name), Some(sz)) = (ops[n - 2].as_name(), ops[n - 1].as_f32()) {
                state.gs.text.font_name = lookup_static_atom(name).unwrap_or(Atom::UNKNOWN);
                state.gs.text.font_size = sz;
                state.gs.text.font_id = res.resolve_font(name);
            }
        }
        b"Tr" => {
            if let Some(v) = ops.last().and_then(TransduceOperand::as_f32) {
                state.gs.text.render_mode = (v as i32).clamp(0, 7) as u8;
            }
        }
        b"Ts" => {
            if let Some(v) = ops.last().and_then(TransduceOperand::as_f32) {
                state.gs.text.rise = v;
            }
        }
        b"Td" if ops.len() >= 2 => {
            let n = ops.len();
            if let (Some(tx), Some(ty)) = (ops[n - 2].as_f64(), ops[n - 1].as_f64()) {
                state.gs.text.tlm = state.gs.text.tlm.pre_concat(Affine2DF64::translate(tx, ty));
                state.gs.text.tm = state.gs.text.tlm;
            }
        }
        b"TD" if ops.len() >= 2 => {
            let n = ops.len();
            if let (Some(tx), Some(ty)) = (ops[n - 2].as_f64(), ops[n - 1].as_f64()) {
                state.gs.text.leading = -ty as f32;
                state.gs.text.tlm = state.gs.text.tlm.pre_concat(Affine2DF64::translate(tx, ty));
                state.gs.text.tm = state.gs.text.tlm;
            }
        }
        b"Tm" if ops.len() >= 6 => {
            let n = ops.len();
            if let (Some(a), Some(b), Some(c), Some(d), Some(e), Some(f)) = (
                ops[n - 6].as_f64(),
                ops[n - 5].as_f64(),
                ops[n - 4].as_f64(),
                ops[n - 3].as_f64(),
                ops[n - 2].as_f64(),
                ops[n - 1].as_f64(),
            ) {
                let m = Affine2DF64::new(a, b, c, d, e, f);
                state.gs.text.tm = m;
                state.gs.text.tlm = m;
            }
        }
        b"T*" => {
            let dy = -(state.gs.text.leading as f64);
            state.gs.text.tlm = state
                .gs
                .text
                .tlm
                .pre_concat(Affine2DF64::translate(0.0, dy));
            state.gs.text.tm = state.gs.text.tlm;
        }
        b"Tj" => {
            flush_opt_ribbon(&mut state.active_ribbon_layer, page);
            if let Some(font_id) = state.gs.text.font_id {
                let mut dec_buf = SmallVec::<[u8; 64]>::new();
                if ops
                    .last()
                    .is_some_and(|op| op.decode_pdf_bytes_into(&mut dec_buf))
                {
                    state.ensure_text_knockout_group(hidden, page);
                    res.emit_text_bytes(
                        font_id,
                        &dec_buf,
                        &mut state.gs,
                        hidden,
                        &mut state.text_clip,
                        atlas,
                        page,
                    )?;
                }
            }
        }
        b"'" => {
            flush_opt_ribbon(&mut state.active_ribbon_layer, page);
            let dy = -(state.gs.text.leading as f64);
            state.gs.text.tlm = state
                .gs
                .text
                .tlm
                .pre_concat(Affine2DF64::translate(0.0, dy));
            state.gs.text.tm = state.gs.text.tlm;
            if let Some(font_id) = state.gs.text.font_id {
                let mut dec_buf = SmallVec::<[u8; 64]>::new();
                if ops
                    .last()
                    .is_some_and(|op| op.decode_pdf_bytes_into(&mut dec_buf))
                {
                    state.ensure_text_knockout_group(hidden, page);
                    res.emit_text_bytes(
                        font_id,
                        &dec_buf,
                        &mut state.gs,
                        hidden,
                        &mut state.text_clip,
                        atlas,
                        page,
                    )?;
                }
            }
        }
        b"\"" if ops.len() >= 3 => {
            flush_opt_ribbon(&mut state.active_ribbon_layer, page);
            let n = ops.len();
            if let Some(aw) = ops[n - 3].as_f32() {
                state.gs.text.word_spacing = aw;
            }
            if let Some(ac) = ops[n - 2].as_f32() {
                state.gs.text.char_spacing = ac;
            }
            let dy = -(state.gs.text.leading as f64);
            state.gs.text.tlm = state
                .gs
                .text
                .tlm
                .pre_concat(Affine2DF64::translate(0.0, dy));
            state.gs.text.tm = state.gs.text.tlm;
            if let Some(font_id) = state.gs.text.font_id {
                let mut dec_buf = SmallVec::<[u8; 64]>::new();
                if ops[n - 1].decode_pdf_bytes_into(&mut dec_buf) {
                    state.ensure_text_knockout_group(hidden, page);
                    res.emit_text_bytes(
                        font_id,
                        &dec_buf,
                        &mut state.gs,
                        hidden,
                        &mut state.text_clip,
                        atlas,
                        page,
                    )?;
                }
            }
        }
        b"TJ" => {
            flush_opt_ribbon(&mut state.active_ribbon_layer, page);
            if let Some(font_id) = state.gs.text.font_id {
                state.ensure_text_knockout_group(hidden, page);
                let hscale = state.gs.text.horiz_scale as f64;
                let fsize = state.gs.text.font_size as f64;
                let is_vert = res.is_font_vertical(font_id);
                let mut dec_buf = SmallVec::<[u8; 64]>::new();
                let items: &[TransduceOperand] = match state.operands.last() {
                    Some(TransduceOperand::Array(v)) => v.as_slice(),
                    Some(&TransduceOperand::ArraySpan(start, len)) => {
                        let s = start as usize;
                        let e = (s + len as usize).min(state.array_pool.len());
                        &state.array_pool[s..e]
                    }
                    _ => &[],
                };
                for item in items {
                    match item {
                        TransduceOperand::Num(adj) => {
                            if is_vert {
                                let ty = (-adj / 1000.0) * fsize;
                                state.gs.text.tm =
                                    state.gs.text.tm.pre_concat(Affine2DF64::translate(0.0, ty));
                            } else {
                                let tx = (-adj / 1000.0) * fsize * hscale;
                                state.gs.text.tm =
                                    state.gs.text.tm.pre_concat(Affine2DF64::translate(tx, 0.0));
                            }
                        }
                        TransduceOperand::Str(_) | TransduceOperand::HexStr(_)
                            if item.decode_pdf_bytes_into(&mut dec_buf) =>
                        {
                            res.emit_text_bytes(
                                font_id,
                                &dec_buf,
                                &mut state.gs,
                                hidden,
                                &mut state.text_clip,
                                atlas,
                                page,
                            )?;
                        }
                        _ => {}
                    }
                }
            }
        }

        // ---- XObjects & Shadings ----
        b"Do" => {
            flush_opt_ribbon(&mut state.active_ribbon_layer, page);
            if !hidden && let Some(name) = ops.last().and_then(TransduceOperand::as_name) {
                res.draw_xobject(name, &state.gs, atlas, page)?;
            }
        }
        b"sh" => {
            flush_opt_ribbon(&mut state.active_ribbon_layer, page);
            if !hidden && let Some(name) = ops.last().and_then(TransduceOperand::as_name) {
                res.draw_shading(name, &state.gs, page)?;
            }
        }

        _ => {}
    }

    Ok(())
}

/// Chunk summary produced in Pass 1 of the 3-pass algebraic `q`/`Q` parallel prefix-sum compiler.
#[derive(Debug, Clone)]
pub struct TransduceChunkSummary {
    pub start: usize,
    pub end: usize,
    pub min_rel_depth: i32,
    pub net_depth_delta: i32,
    pub surviving_frames: Vec<StateDelta>,
    pub has_barrier: bool,
}

#[cfg(not(target_arch = "wasm32"))]
fn summarize_chunk(data: &[u8], start: usize, end: usize) -> TransduceChunkSummary {
    let mut cur = SliceTokenCursor::new(&data[start..end]);
    let mut rel_depth: i32 = 0;
    let mut min_rel_depth: i32 = 0;
    let mut frames: Vec<StateDelta> = vec![StateDelta::default()];
    let mut nums: SmallVec<[f64; 8]> = SmallVec::new();
    let mut has_barrier = false;

    while let Some(tok) = cur.next_token() {
        match tok {
            ChunkToken::Number(v) => {
                if nums.len() < 8 {
                    nums.push(v);
                }
            }
            ChunkToken::Operator(op) => {
                match op {
                    b"q" => {
                        rel_depth += 1;
                        frames.push(StateDelta::default());
                    }
                    b"Q" => {
                        rel_depth -= 1;
                        if rel_depth < min_rel_depth {
                            min_rel_depth = rel_depth;
                            frames.clear();
                            frames.push(StateDelta::default());
                        } else if frames.len() > 1 {
                            frames.pop();
                        }
                    }
                    b"cm" if nums.len() >= 6 => {
                        let n = nums.len();
                        let m = Affine2DF64::new(
                            nums[n - 6],
                            nums[n - 5],
                            nums[n - 4],
                            nums[n - 3],
                            nums[n - 2],
                            nums[n - 1],
                        );
                        if let Some(f) = frames.last_mut() {
                            f.dirty_mask |= dirty::CTM;
                            f.ctm_delta = f.ctm_delta.pre_concat(m);
                        }
                    }
                    b"g" if !nums.is_empty() => {
                        let v = nums[nums.len() - 1].clamp(0.0, 1.0) as f32;
                        if let Some(f) = frames.last_mut() {
                            f.dirty_mask |= dirty::FILL_RGB | dirty::FILL_CS;
                            f.fill_cs = ColorSpace::DeviceGray;
                            f.fill_rgb = [v, v, v];
                        }
                    }
                    b"G" if !nums.is_empty() => {
                        let v = nums[nums.len() - 1].clamp(0.0, 1.0) as f32;
                        if let Some(f) = frames.last_mut() {
                            f.dirty_mask |= dirty::STROKE_RGB | dirty::STROKE_CS;
                            f.stroke_cs = ColorSpace::DeviceGray;
                            f.stroke_rgb = [v, v, v];
                        }
                    }
                    b"rg" if nums.len() >= 3 => {
                        let n = nums.len();
                        if let Some(f) = frames.last_mut() {
                            f.dirty_mask |= dirty::FILL_RGB | dirty::FILL_CS;
                            f.fill_cs = ColorSpace::DeviceRGB;
                            f.fill_rgb = [
                                nums[n - 3].clamp(0.0, 1.0) as f32,
                                nums[n - 2].clamp(0.0, 1.0) as f32,
                                nums[n - 1].clamp(0.0, 1.0) as f32,
                            ];
                        }
                    }
                    b"RG" if nums.len() >= 3 => {
                        let n = nums.len();
                        if let Some(f) = frames.last_mut() {
                            f.dirty_mask |= dirty::STROKE_RGB | dirty::STROKE_CS;
                            f.stroke_cs = ColorSpace::DeviceRGB;
                            f.stroke_rgb = [
                                nums[n - 3].clamp(0.0, 1.0) as f32,
                                nums[n - 2].clamp(0.0, 1.0) as f32,
                                nums[n - 1].clamp(0.0, 1.0) as f32,
                            ];
                        }
                    }
                    b"k" if nums.len() >= 4 => {
                        let n = nums.len();
                        if let Some(f) = frames.last_mut() {
                            f.dirty_mask |= dirty::FILL_RGB | dirty::FILL_CS;
                            f.fill_cs = ColorSpace::DeviceCMYK;
                            f.fill_rgb = crate::color::cmyk_to_srgb(
                                nums[n - 4] as f32,
                                nums[n - 3] as f32,
                                nums[n - 2] as f32,
                                nums[n - 1] as f32,
                            );
                        }
                    }
                    b"K" if nums.len() >= 4 => {
                        let n = nums.len();
                        if let Some(f) = frames.last_mut() {
                            f.dirty_mask |= dirty::STROKE_RGB | dirty::STROKE_CS;
                            f.stroke_cs = ColorSpace::DeviceCMYK;
                            f.stroke_rgb = crate::color::cmyk_to_srgb(
                                nums[n - 4] as f32,
                                nums[n - 3] as f32,
                                nums[n - 2] as f32,
                                nums[n - 1] as f32,
                            );
                        }
                    }
                    b"w" if !nums.is_empty() => {
                        if let Some(f) = frames.last_mut() {
                            f.dirty_mask |= dirty::LINE_WIDTH;
                            f.line_width = (nums[nums.len() - 1] as f32).max(0.0);
                        }
                    }
                    b"J" if !nums.is_empty() => {
                        if let Some(f) = frames.last_mut() {
                            f.dirty_mask |= dirty::LINE_CAP;
                            f.line_cap = match nums[nums.len() - 1] as i32 {
                                1 => LineCap::Round,
                                2 => LineCap::Square,
                                _ => LineCap::Butt,
                            };
                        }
                    }
                    b"j" if !nums.is_empty() => {
                        if let Some(f) = frames.last_mut() {
                            f.dirty_mask |= dirty::LINE_JOIN;
                            f.line_join = match nums[nums.len() - 1] as i32 {
                                1 => LineJoin::Round,
                                2 => LineJoin::Bevel,
                                _ => LineJoin::Miter,
                            };
                        }
                    }
                    b"M" if !nums.is_empty() => {
                        if let Some(f) = frames.last_mut() {
                            f.dirty_mask |= dirty::MITER_LIMIT;
                            f.miter_limit = (nums[nums.len() - 1] as f32).max(1.0);
                        }
                    }
                    b"gs" | b"BT" | b"ET" | b"W" | b"W*" | b"BI" | b"BDC" | b"BMC" | b"EMC"
                    | b"cs" | b"CS" | b"sc" | b"SC" | b"scn" | b"SCN" | b"Do" | b"sh" | b"d"
                    | b"d0" | b"d1" | b"Tj" | b"TJ" | b"'" | b"\"" => {
                        has_barrier = true;
                    }
                    _ => {}
                }
                nums.clear();
            }
            _ => {}
        }
    }

    TransduceChunkSummary {
        start,
        end,
        min_rel_depth,
        net_depth_delta: rel_depth,
        surviving_frames: frames,
        has_barrier,
    }
}

/// Snap a byte offset forward to the next safe operator boundary (outside strings/comments/paths).
#[cfg(not(target_arch = "wasm32"))]
fn snap_chunk_boundary(data: &[u8], approx: usize) -> usize {
    let mut i = approx.min(data.len());
    while i < data.len() {
        if data[i] == b'\n' || data[i] == b'\r' {
            let next = i + 1;
            // Verify previous token is a standalone 1-byte path-terminating/state operator (`f`, `S`, `n`, `Q`, `q`)
            // (and NOT a 2-byte operator like `gs` or `cs`!).
            if let Some(p) = data[..i].iter().rposition(|&b| !is_pdf_ws(b)) {
                let prev = data[p];
                let prev_is_standalone = p == 0 || is_pdf_ws(data[p - 1]);
                if prev_is_standalone
                    && matches!(
                        prev,
                        b'f' | b'F' | b'S' | b's' | b'B' | b'b' | b'n' | b'Q' | b'q'
                    )
                {
                    return next;
                }
            }
        }
        i += 1;
    }
    data.len()
}

/// Transduce an uncompressed slice directly into `TransducedPage`, automatically engaging the
/// 3-pass algebraic `q`/`Q` parallel prefix-sum transducer on `p_core_pool` for monolithic
/// `>= 64 KiB` streams (and `L1InflateStream::new_raw` for smaller streams).
pub fn transduce_content_slice(
    data: &[u8],
    initial_gs: GraphicsState,
    res: &dyn TransduceResources,
    atlas: &BandCurveAtlas,
    page: &mut TransducedPage,
    limits: &RenderLimits,
) -> Result<()> {
    #[cfg(not(target_arch = "wasm32"))]
    if data.len() >= PARALLEL_TRANSDUCE_THRESHOLD {
        // Support streams with a small stateful preamble (`q / re W* n / gs / cm` at the start)
        // followed by a large barrier-free vector body: run the small preamble sequentially to
        // establish `(cur_gs, cur_stack)`, then run all remaining chunks in parallel.
        let mut parallel_start = 0usize;
        let mut run_preamble = false;
        let preamble_probe = summarize_chunk(data, 0, data.len().min(8192));
        if preamble_probe.has_barrier {
            let snap = snap_chunk_boundary(data, data.len().min(8192));
            if snap > 0 && data.len().saturating_sub(snap) >= PARALLEL_TRANSDUCE_THRESHOLD {
                parallel_start = snap;
                run_preamble = true;
            }
        }

        let tail_len = data.len() - parallel_start;
        let num_chunks = (tail_len / MIN_TRANSDUCE_CHUNK_BYTES).clamp(2, 16);
        let mut bounds = Vec::with_capacity(num_chunks + 1);
        bounds.push(parallel_start);
        for c in 1..num_chunks {
            let target = parallel_start + (tail_len * c) / num_chunks;
            let snapped = snap_chunk_boundary(data, target);
            if snapped > *bounds.last().unwrap() && snapped < data.len() {
                bounds.push(snapped);
            }
        }
        bounds.push(data.len());

        if bounds.len() >= 3 {
            let ranges: Vec<(usize, usize)> = bounds.windows(2).map(|w| (w[0], w[1])).collect();

            // Pass 1 (Parallel on p_core_pool): algebraic `q`/`Q` summary per chunk
            let summaries: Vec<TransduceChunkSummary> =
                pedefeitor_core::pools::install_p_cores(|| {
                    use rayon::prelude::*;
                    ranges
                        .par_iter()
                        .map(|&(s, e)| summarize_chunk(data, s, e))
                        .collect()
                });

            let default_cs = DefaultCsResources([
                res.resolve_default_device_cs(0),
                res.resolve_default_device_cs(1),
                res.resolve_default_device_cs(2),
            ]);

            if !default_cs.has_any() && summaries.iter().all(|s| !s.has_barrier) {
                let mut cur_gs = initial_gs.clone();
                let mut cur_stack: Vec<GraphicsState> = Vec::new();
                if run_preamble {
                    let mut st_pre = StreamTransduceState::new(cur_gs);
                    let mut ring_pre = L1InflateStream::new_raw(&data[..parallel_start]);
                    transduce_l1_stream(&mut ring_pre, &mut st_pre, res, atlas, page, limits)?;
                    if st_pre.active_clip_depth == 0
                        && st_pre.path.is_empty()
                        && st_pre.pending_clip.is_none()
                        && st_pre.oc_hidden_depth == 0
                        && st_pre.active_ribbon_layer.is_none()
                    {
                        cur_gs = st_pre.gs;
                        cur_stack = st_pre.stack;
                    } else {
                        // Preamble left an open non-rectilinear clip/path: finish tail sequentially
                        let mut ring_tail = L1InflateStream::new_raw(&data[parallel_start..]);
                        transduce_l1_stream(&mut ring_tail, &mut st_pre, res, atlas, page, limits)?;
                        st_pre.finish(page);
                        return Ok(());
                    }
                }
                {
                    // Pass 2 (Sequential < 5 us): prefix-resolve exact entry GraphicsState stack per chunk
                    let mut entry_states: Vec<(GraphicsState, Vec<GraphicsState>)> =
                        Vec::with_capacity(summaries.len());

                    for sum in &summaries {
                        entry_states.push((cur_gs.clone(), cur_stack.clone()));
                        let pops = (-sum.min_rel_depth) as usize;
                        for _ in 0..pops {
                            if let Some(p) = cur_stack.pop() {
                                cur_gs = p;
                            }
                        }
                        if let Some(first) = sum.surviving_frames.first() {
                            first.apply_to(
                                &mut cur_gs,
                                page.page_width_px(),
                                page.page_height_px(),
                            );
                        }
                        for delta in sum.surviving_frames.iter().skip(1) {
                            cur_stack.push(cur_gs.clone());
                            delta.apply_to(
                                &mut cur_gs,
                                page.page_width_px(),
                                page.page_height_px(),
                            );
                        }
                    }

                    // Pass 3 (Parallel on p_core_pool): transduce all K chunks into local pages!
                    let page_w = page.page_width_px();
                    let page_h = page.page_height_px();
                    let active_smask = page.active_smask_idx;
                    let prefer_cpu_dp = page.prefer_cpu_direct_paths;
                    let chunk_pages: Result<Vec<TransducedPage>> =
                        pedefeitor_core::pools::install_p_cores(|| {
                            use rayon::prelude::*;
                            summaries
                                .par_iter()
                                .zip(entry_states.into_par_iter())
                                .map(|(sum, (gs_in, stack_in))| {
                                    let mut local_page = TransducedPage::new(page_w, page_h);
                                    local_page.active_smask_idx = active_smask;
                                    local_page.prefer_cpu_direct_paths = prefer_cpu_dp;
                                    let mut st = StreamTransduceState::new(gs_in);
                                    st.stack = stack_in;
                                    let mut ring =
                                        L1InflateStream::new_raw(&data[sum.start..sum.end]);
                                    transduce_l1_stream(
                                        &mut ring,
                                        &mut st,
                                        &default_cs,
                                        atlas,
                                        &mut local_page,
                                        limits,
                                    )?;
                                    st.finish(&mut local_page);
                                    Ok(local_page)
                                })
                                .collect()
                        });

                    let chunk_pages = chunk_pages?;
                    // Pre-reserve exact output capacities once and concatenate chunk slabs deterministically!
                    let total_xforms: usize =
                        chunk_pages.iter().map(|cp| cp.transforms.len()).sum();
                    let total_insts: usize = chunk_pages.iter().map(|cp| cp.instances.len()).sum();
                    page.transforms.reserve(total_xforms);
                    page.instances.reserve(total_insts);
                    for cp in chunk_pages {
                        let inst_base = page.instances.len() as u32;
                        let xform_base = page.transforms.len() as u32;
                        let paint_base = page.paints.len() as u32;
                        let dp_base = page.direct_paths.len() as u32;
                        page.transforms.extend_from_slice(cp.transforms.as_slice());
                        page.paints.extend_from_slice(cp.paints.as_slice());
                        page.direct_paths.extend(cp.direct_paths);
                        for (k, ex) in cp.instance_extras {
                            let remapped = match ex {
                                crate::scene::InstanceExtra::DirectPath(d) => {
                                    crate::scene::InstanceExtra::DirectPath(d + dp_base)
                                }
                                crate::scene::InstanceExtra::ClipDirectPath(d) => {
                                    crate::scene::InstanceExtra::ClipDirectPath(d + dp_base)
                                }
                                other => other,
                            };
                            page.instance_extras.insert(k + inst_base, remapped);
                        }
                        for mut inst in cp.instances.as_slice().iter().copied() {
                            inst.inv_ctm_idx = inst.inv_ctm_idx.saturating_add(xform_base);
                            if (inst.flags() & pedefeitor_core::prim_flags::PAINT_INDIRECT) != 0 {
                                inst.paint_or_color =
                                    inst.paint_or_color.saturating_add(paint_base);
                            }
                            page.push_instance(inst);
                        }
                        page.max_concurrent_group_depth = page
                            .max_concurrent_group_depth
                            .max(cp.max_concurrent_group_depth);
                        page.max_clip_depth = page.max_clip_depth.max(cp.max_clip_depth);
                    }
                    return Ok(());
                }
            }
        }
    }

    // Streaming fast path through 64 KiB L1StreamRing!
    let mut ring = L1InflateStream::new_raw(data);
    let mut st = StreamTransduceState::new(initial_gs);
    transduce_l1_stream(&mut ring, &mut st, res, atlas, page, limits)?;
    st.finish(page);
    Ok(())
}
