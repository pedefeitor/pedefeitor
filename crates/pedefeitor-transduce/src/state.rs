//! PDF Graphics State, Text State, and algebraic state deltas for parallel `q`/`Q` prefix-sum
//! transduction in `pedefeitor-transduce` (Zero-IR streaming).

use pedefeitor_core::{Affine2DF64, Atom, PdfBlendMode, RectF32, ScissorRect};
use smallvec::SmallVec;

use crate::color::ColorSpace;

/// PDF stroke line cap style (`J` operator).
#[repr(u8)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub enum LineCap {
    #[default]
    Butt = 0,
    Round = 1,
    Square = 2,
}

/// PDF stroke line join style (`j` operator).
#[repr(u8)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub enum LineJoin {
    #[default]
    Miter = 0,
    Round = 1,
    Bevel = 2,
}

/// PDF text state parameters (maintained across `q`/`Q`, with `Tm`/`Tlm` reset on `BT`).
#[derive(Debug, Clone, PartialEq)]
pub struct TextState {
    pub font_name: Atom,
    pub font_id: Option<u32>,
    pub font_size: f32,
    pub char_spacing: f32,
    pub word_spacing: f32,
    pub horiz_scale: f32,
    pub leading: f32,
    pub render_mode: u8,
    pub rise: f32,
    pub tm: Affine2DF64,
    pub tlm: Affine2DF64,
}

impl Default for TextState {
    fn default() -> Self {
        Self {
            font_name: Atom::UNKNOWN,
            font_id: None,
            font_size: 12.0,
            char_spacing: 0.0,
            word_spacing: 0.0,
            horiz_scale: 1.0,
            leading: 0.0,
            render_mode: 0,
            rise: 0.0,
            tm: Affine2DF64::IDENTITY,
            tlm: Affine2DF64::IDENTITY,
        }
    }
}

/// Active pattern selected by `scn`/`SCN`.
#[derive(Debug, Copy, Clone, PartialEq)]
pub enum ActivePattern {
    /// Type 2 Shading Pattern pointing to a shading paint record index in `TransducedPage::paints`.
    Shading {
        paint_idx: u32,
        shading_ctm_idx: u32,
        sh_bbox: Option<[f32; 4]>,
    },
    /// Type 1 Tiling Pattern object id (`ObjId`) and the enclosing content stream's initial CTM
    /// captured when the pattern was selected (ISO 32000-1 §8.7.3.1).
    Tiling { obj_id: u32, base_ctm: Affine2DF64 },
    /// Solid pre-averaged color for ultra-fine sub-pixel tiling patterns.
    SolidAvg([u8; 4]),
    /// Valid pattern that produces no marks (e.g., degenerate shading or empty tiling BBox).
    Empty,
}

/// Complete PDF Graphics State pushed/popped by `q`/`Q`.
#[derive(Debug, Clone, PartialEq)]
pub struct GraphicsState {
    pub ctm: Affine2DF64,
    pub fill_cs: ColorSpace,
    pub stroke_cs: ColorSpace,
    pub fill_rgb: [f32; 3],
    pub stroke_rgb: [f32; 3],
    pub fill_pattern: Option<ActivePattern>,
    pub stroke_pattern: Option<ActivePattern>,
    pub fill_alpha: f32,
    pub stroke_alpha: f32,
    pub alpha_is_shape: bool,
    pub text_knockout: bool,
    pub blend_mode: PdfBlendMode,
    pub line_width: f32,
    pub line_cap: LineCap,
    pub line_join: LineJoin,
    pub miter_limit: f32,
    pub dash_array: SmallVec<[f32; 8]>,
    pub dash_phase: f32,
    pub scissor: ScissorRect,
    /// Number of non-rectilinear GPU `ClipPush` instances emitted inside this `q` frame.
    pub clip_pushes_in_frame: u16,
    /// Active soft-mask metadata (`(smask_obj_id, is_luminosity)`), if set via `/ExtGState /SMask`.
    pub soft_mask: Option<(u32, bool)>,
    /// Pre-rendered `SoftMaskBuffer` index inside `TransducedPage::soft_masks`, if active.
    pub smask_idx: Option<u16>,
    /// Current active transparency group slot (`0 = root`, `1..=2 = on-chip Apple7 memoryless`, `>2 = spill`).
    pub group_slot: u8,
    pub in_knockout_group: bool,
    pub ignore_color_ops: bool,
    /// ISO 32000-2 §8.6.5.9 `/UseBlackPtComp`: `0 = Default`, `1 = OFF`, `2 = ON`.
    pub use_black_pt_comp: u8,
    /// ISO 32000-2 Table 57 `/HTOrigin` halftone origin `[x, y]` in user space.
    pub ht_origin: [f32; 2],
    pub text: TextState,
}

/// ISO 32000-1 §8.6.8 initial color when a color space is selected via `cs`/`CS`.
pub fn initial_color_for_cs(cs: &ColorSpace) -> [f32; 3] {
    match cs {
        ColorSpace::DeviceGray | ColorSpace::DeviceRGB | ColorSpace::DeviceCMYK => [0.0, 0.0, 0.0],
        ColorSpace::CalGray { .. } | ColorSpace::CalRGB { .. } => [0.0, 0.0, 0.0],
        ColorSpace::Lab { .. } => cs.to_srgb(&[0.0, 0.0, 0.0], 4096),
        ColorSpace::IccBased(icc) => {
            if icc.n == 4 {
                cs.to_srgb(&[0.0, 0.0, 0.0, 1.0], 4096)
            } else {
                let comps = [0.0f32; 4];
                cs.to_srgb(&comps[..(icc.n as usize).clamp(1, 4)], 4096)
            }
        }
        ColorSpace::Indexed { .. } => cs.to_srgb(&[0.0], 4096),
        ColorSpace::Separation { .. } => cs.to_srgb(&[1.0], 4096),
        ColorSpace::DeviceN { n, .. } => {
            let comps = [1.0f32; 32];
            cs.to_srgb(&comps[..(*n as usize).clamp(1, 32)], 4096)
        }
        ColorSpace::Pattern(Some(base)) => initial_color_for_cs(base),
        ColorSpace::Pattern(None) => [0.0, 0.0, 0.0],
    }
}

/// True if `cs` is a `/Separation /None` or all-`/None` `/DeviceN` color space that produces no marks
/// per ISO 32000-1 §8.6.6.4.
#[inline]
pub fn is_none_color_space(cs: &ColorSpace) -> bool {
    matches!(
        cs,
        ColorSpace::Separation { is_none: true, .. } | ColorSpace::DeviceN { all_none: true, .. }
    )
}

impl GraphicsState {
    pub fn initial(ctm: Affine2DF64, page_w: u32, page_h: u32) -> Self {
        Self {
            ctm,
            fill_cs: ColorSpace::DeviceGray,
            stroke_cs: ColorSpace::DeviceGray,
            fill_rgb: [0.0, 0.0, 0.0],
            stroke_rgb: [0.0, 0.0, 0.0],
            fill_pattern: None,
            stroke_pattern: None,
            fill_alpha: 1.0,
            stroke_alpha: 1.0,
            alpha_is_shape: false,
            text_knockout: true,
            blend_mode: PdfBlendMode::Normal,
            line_width: 1.0,
            line_cap: LineCap::Butt,
            line_join: LineJoin::Miter,
            miter_limit: 10.0,
            dash_array: SmallVec::new(),
            dash_phase: 0.0,
            scissor: ScissorRect::full(page_w, page_h),
            clip_pushes_in_frame: 0,
            soft_mask: None,
            smask_idx: None,
            group_slot: 0,
            in_knockout_group: false,
            ignore_color_ops: false,
            use_black_pt_comp: 0,
            ht_origin: [0.0, 0.0],
            text: TextState::default(),
        }
    }
}

/// Bitmask tracking which `GraphicsState` slots were overwritten in Pass 1 of parallel prefix-sum.
pub mod dirty {
    pub const CTM: u32 = 1 << 0;
    pub const FILL_RGB: u32 = 1 << 1;
    pub const STROKE_RGB: u32 = 1 << 2;
    pub const FILL_CS: u32 = 1 << 3;
    pub const STROKE_CS: u32 = 1 << 4;
    pub const LINE_WIDTH: u32 = 1 << 5;
    pub const LINE_CAP: u32 = 1 << 6;
    pub const LINE_JOIN: u32 = 1 << 7;
    pub const MITER_LIMIT: u32 = 1 << 8;
    pub const DASH: u32 = 1 << 9;
    pub const FILL_ALPHA: u32 = 1 << 10;
    pub const STROKE_ALPHA: u32 = 1 << 11;
    pub const BLEND_MODE: u32 = 1 << 12;
    pub const TEXT_FONT: u32 = 1 << 13;
    pub const TEXT_CHAR_SP: u32 = 1 << 14;
    pub const TEXT_WORD_SP: u32 = 1 << 15;
    pub const TEXT_HSCALE: u32 = 1 << 16;
    pub const TEXT_LEADING: u32 = 1 << 17;
    pub const TEXT_RENDER_MODE: u32 = 1 << 18;
    pub const TEXT_RISE: u32 = 1 << 19;
    pub const SCISSOR_RECT_LOCAL: u32 = 1 << 20;
    pub const BARRIER: u32 = 1 << 31;
}

/// Algebraic state transition for a single surviving frame in Pass 1 of parallel `q`/`Q` prefix-sum.
#[derive(Debug, Clone)]
pub struct StateDelta {
    pub dirty_mask: u32,
    pub ctm_delta: Affine2DF64,
    pub fill_rgb: [f32; 3],
    pub stroke_rgb: [f32; 3],
    pub fill_cs: ColorSpace,
    pub stroke_cs: ColorSpace,
    pub line_width: f32,
    pub line_cap: LineCap,
    pub line_join: LineJoin,
    pub miter_limit: f32,
    pub dash_array: SmallVec<[f32; 8]>,
    pub dash_phase: f32,
    pub fill_alpha: f32,
    pub stroke_alpha: f32,
    pub blend_mode: PdfBlendMode,
    pub font_name: Atom,
    pub font_name_raw: SmallVec<[u8; 16]>,
    pub font_size: f32,
    pub char_spacing: f32,
    pub word_spacing: f32,
    pub horiz_scale: f32,
    pub leading: f32,
    pub render_mode: u8,
    pub rise: f32,
    pub local_rect_clips: SmallVec<[(Affine2DF64, [f64; 4]); 4]>,
}

impl Default for StateDelta {
    fn default() -> Self {
        Self {
            dirty_mask: 0,
            ctm_delta: Affine2DF64::IDENTITY,
            fill_rgb: [0.0; 3],
            stroke_rgb: [0.0; 3],
            fill_cs: ColorSpace::DeviceGray,
            stroke_cs: ColorSpace::DeviceGray,
            line_width: 1.0,
            line_cap: LineCap::Butt,
            line_join: LineJoin::Miter,
            miter_limit: 10.0,
            dash_array: SmallVec::new(),
            dash_phase: 0.0,
            fill_alpha: 1.0,
            stroke_alpha: 1.0,
            blend_mode: PdfBlendMode::Normal,
            font_name: Atom::UNKNOWN,
            font_name_raw: SmallVec::new(),
            font_size: 12.0,
            char_spacing: 0.0,
            word_spacing: 0.0,
            horiz_scale: 1.0,
            leading: 0.0,
            render_mode: 0,
            rise: 0.0,
            local_rect_clips: SmallVec::new(),
        }
    }
}

impl StateDelta {
    pub fn apply_to(&self, gs: &mut GraphicsState, page_w: u32, page_h: u32) {
        let base_ctm = gs.ctm;
        if (self.dirty_mask & dirty::SCISSOR_RECT_LOCAL) != 0 {
            for &(local_ctm, [x, y, w, h]) in &self.local_rect_clips {
                let eff_ctm = base_ctm.pre_concat(local_ctm);
                if eff_ctm.is_axis_aligned() {
                    let p0 = eff_ctm.transform_point(x, y);
                    let p1 = eff_ctm.transform_point(x + w, y + h);
                    let r = RectF32::new(
                        p0.0.min(p1.0) as f32,
                        p0.1.min(p1.1) as f32,
                        p0.0.max(p1.0) as f32,
                        p0.1.max(p1.1) as f32,
                    );
                    let b = r.to_device_bbox(page_w, page_h);
                    gs.scissor = gs.scissor.intersect(ScissorRect {
                        x0: b[0],
                        y0: b[1],
                        x1: b[2],
                        y1: b[3],
                    });
                }
            }
        }
        if (self.dirty_mask & dirty::CTM) != 0 {
            gs.ctm = base_ctm.pre_concat(self.ctm_delta);
        }
        if (self.dirty_mask & dirty::FILL_CS) != 0 {
            gs.fill_cs = self.fill_cs.clone();
            gs.fill_pattern = None;
        }
        if (self.dirty_mask & dirty::STROKE_CS) != 0 {
            gs.stroke_cs = self.stroke_cs.clone();
            gs.stroke_pattern = None;
        }
        if (self.dirty_mask & dirty::FILL_RGB) != 0 {
            gs.fill_rgb = self.fill_rgb;
            gs.fill_pattern = None;
        }
        if (self.dirty_mask & dirty::STROKE_RGB) != 0 {
            gs.stroke_rgb = self.stroke_rgb;
            gs.stroke_pattern = None;
        }
        if (self.dirty_mask & dirty::LINE_WIDTH) != 0 {
            gs.line_width = self.line_width;
        }
        if (self.dirty_mask & dirty::LINE_CAP) != 0 {
            gs.line_cap = self.line_cap;
        }
        if (self.dirty_mask & dirty::LINE_JOIN) != 0 {
            gs.line_join = self.line_join;
        }
        if (self.dirty_mask & dirty::MITER_LIMIT) != 0 {
            gs.miter_limit = self.miter_limit;
        }
        if (self.dirty_mask & dirty::DASH) != 0 {
            gs.dash_array = self.dash_array.clone();
            gs.dash_phase = self.dash_phase;
        }
        if (self.dirty_mask & dirty::FILL_ALPHA) != 0 {
            gs.fill_alpha = self.fill_alpha;
        }
        if (self.dirty_mask & dirty::STROKE_ALPHA) != 0 {
            gs.stroke_alpha = self.stroke_alpha;
        }
        if (self.dirty_mask & dirty::BLEND_MODE) != 0 {
            gs.blend_mode = self.blend_mode;
        }
        if (self.dirty_mask & dirty::TEXT_FONT) != 0 {
            gs.text.font_name = self.font_name;
            gs.text.font_size = self.font_size;
        }
        if (self.dirty_mask & dirty::TEXT_CHAR_SP) != 0 {
            gs.text.char_spacing = self.char_spacing;
        }
        if (self.dirty_mask & dirty::TEXT_WORD_SP) != 0 {
            gs.text.word_spacing = self.word_spacing;
        }
        if (self.dirty_mask & dirty::TEXT_HSCALE) != 0 {
            gs.text.horiz_scale = self.horiz_scale;
        }
        if (self.dirty_mask & dirty::TEXT_LEADING) != 0 {
            gs.text.leading = self.leading;
        }
        if (self.dirty_mask & dirty::TEXT_RENDER_MODE) != 0 {
            gs.text.render_mode = self.render_mode;
        }
        if (self.dirty_mask & dirty::TEXT_RISE) != 0 {
            gs.text.rise = self.rise;
        }
    }
}

/// Map a PDF `/BM` atom to `PdfBlendMode`.
#[inline]
pub fn blend_mode_from_atom(atom: Atom) -> Option<PdfBlendMode> {
    match atom {
        Atom::NORMAL | Atom::COMPATIBLE => Some(PdfBlendMode::Normal),
        Atom::MULTIPLY => Some(PdfBlendMode::Multiply),
        Atom::SCREEN => Some(PdfBlendMode::Screen),
        Atom::OVERLAY => Some(PdfBlendMode::Overlay),
        Atom::DARKEN => Some(PdfBlendMode::Darken),
        Atom::LIGHTEN => Some(PdfBlendMode::Lighten),
        Atom::COLOR_DODGE => Some(PdfBlendMode::ColorDodge),
        Atom::COLOR_BURN => Some(PdfBlendMode::ColorBurn),
        Atom::HARD_LIGHT => Some(PdfBlendMode::HardLight),
        Atom::SOFT_LIGHT => Some(PdfBlendMode::SoftLight),
        Atom::DIFFERENCE => Some(PdfBlendMode::Difference),
        Atom::EXCLUSION => Some(PdfBlendMode::Exclusion),
        Atom::HUE => Some(PdfBlendMode::Hue),
        Atom::SATURATION => Some(PdfBlendMode::Saturation),
        Atom::COLOR => Some(PdfBlendMode::Color),
        Atom::LUMINOSITY => Some(PdfBlendMode::Luminosity),
        _ => None,
    }
}
