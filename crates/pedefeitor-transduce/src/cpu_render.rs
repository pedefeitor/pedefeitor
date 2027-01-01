//! High-throughput, multi-threaded, L1d-resident analytical CPU renderer (`cpu_render`) directly
//! consuming v2 `TransducedPage` + `SlugAtlasSnapshot`.
//!
//! Used automatically on CPU-only / software-Vulkan (`llvmpipe`) Linux/Windows hosts and `wasm32`,
//! while hardware GPUs route to `pedefeitor-metal` (`Apple7` TBDR) or `pedefeitor-vulkan`.
//!
//! Key architectural properties:
//! - **16×16 L1d Macro-Tiles (`rayon` parallel on native, single-threaded on `wasm32`):**
//!   Empty background tiles fill `out_rgba` directly without touching float buffers.
//! - **Exact `u64` 8×8 Subpixel Clip Stack:** 64 subpixel samples per pixel (`2 KiB` per clip depth)
//!   with 1-instruction `clip &= mask` boolean intersection (zero alpha-darkening bias on stacked clips).
//! - **Exact ISO 32000-1 §11.4.3–11.4.6 Transparency Groups:** Full isolated, non-isolated
//!   (backdrop removal), knockout, and nested-knockout compositing + `/ExtGState /SMask`.
//! - **Zero-Flattening Analytical Primitives:** `SdfRect`, `SdfLineCapsule` (including round-cap
//!   zero-length discs), Lengyel `SlugShape` (`BandCurveAtlas`), `ImageQuad` (nearest/bilinear +
//!   area box-filter downsampling + 1-bpp bitplane box filter), `ShadingQuad` (Axial/Radial LUT),
//!   periodic `TilingPattern`, and exact scanline-interval `DirectPath` for mega-paths (`> 65535` curves).

use half::f16;
use pedefeitor_core::{
    PaintShadingRecord, PdfBlendMode, PrimKind, ShadingColorEntry, TransformEntry, paint_kind,
    prim_flags,
};
use pedefeitor_glyph::{
    SlugAtlasSnapshot, classify_slug_box, eval_slug_coverage_rgss,
    eval_slug_pixel_mask_8x8_intersect_fast, rasterize_slug_rect_scanline,
};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use smallvec::SmallVec;

use crate::scene::{
    ClipSegF32, ClipShapeF32, DirectPathData, InstanceExtra, SoftMaskBuffer, TilingPatternData,
    TransducedImage, TransducedPage,
};

const TILE_SHIFT: usize = 4;
const TILE_SIZE: usize = 1 << TILE_SHIFT; // 16
const TILE_PIXELS: usize = TILE_SIZE * TILE_SIZE; // 256

/// Pre-binned straight edge segment in device coordinates `(x0, y0) -> (x1, y1)` with `y0 < y1`,
/// winding direction `dir` (`+1` downward, `-1` upward), and strip-clipped `min_x` for early exit.
#[derive(Copy, Clone)]
struct ScanEdge {
    x0: f32,
    y0: f32,
    dx_dy: f32,
    y1: f32,
    min_x: f32,
    dir: i8,
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum TileCov {
    Empty,
    Full,
    Mixed,
}

enum TileCovU8<'a> {
    Empty,
    Full,
    MixedU8(&'a [u8]),
    MixedF32,
}

/// Tight-bbox sparse 16×16 tile coverage cache built in one O(edges + span_px) parallel
/// banded scanline sweep: `0` = Empty (0B), `1` = Full (0B), `2+k` = Mixed (`256` `u8`s).
/// Eliminates per-tile edge rescanning on large multi-path pages.
struct SparseTileCov {
    tx0: usize,
    ty0: usize,
    span_tx: usize,
    span_ty: usize,
    states: Vec<u32>,
    blocks: Vec<u8>,
}

/// Tight-bbox sparse 16×16 tile 8×8-subpixel clip mask cache (`0` = Empty, `1` = Full `u64::MAX`,
/// `2+k` = Mixed `[u64; 256]` only for boundary tiles).
struct SparseClipCov {
    tx0: usize,
    ty0: usize,
    span_tx: usize,
    span_ty: usize,
    states: Vec<u32>,
    blocks: Vec<u64>,
}

/// Per-`DirectPathData` 2D tile-binned edge index, upgraded to `SparseTileCov`/`SparseClipCov`
/// for unit-view pages (`<= 4096px`) and to a 32-subrow `u16` bitmap for `>= 16_384`-edge clouds.
struct PreparedDirectPath {
    even_odd: bool,
    tiles_x: usize,
    tiles_y: usize,
    /// Full-height strip edges strictly left of tile `(tx, ty)`: `O(1)` uniform tile accept/reject!
    prefix_full_wind: Vec<i16>,
    /// Per-tile CSR offsets (`tiles_y * tiles_x + 1`) into `tile_edges` (full-height crossing edges).
    tile_edge_offsets: Vec<u32>,
    tile_edges: Vec<ScanEdge>,
    /// Per-strip CSR offsets (`tiles_y + 1`) into `partial_edges` (partial-height or >16-tile edges, sorted by `min_x`).
    partial_offsets: Vec<u32>,
    partial_edges: Vec<ScanEdge>,
    pre_cov: Option<(usize, usize, Vec<u16>)>,
    sparse_cov: Option<SparseTileCov>,
    sparse_clip: Option<SparseClipCov>,
}

impl PreparedDirectPath {
    #[allow(clippy::too_many_arguments)]
    fn build(
        dp: &DirectPathData,
        tiles_y: usize,
        page_w: usize,
        page_h: usize,
        is_clip: bool,
        unit_view: bool,
        zoom: [f32; 2],
        pan: [f32; 2],
    ) -> Self {
        let tiles_x = page_w.div_ceil(TILE_SIZE).max(1);
        let page_h_f = page_h as f32;
        let map_pt = |x: f32, y: f32| -> (f32, f32) {
            if unit_view {
                (x, y)
            } else {
                (x * zoom[0] + pan[0], y * zoom[1] + pan[1])
            }
        };
        let mut raw_edges: Vec<ScanEdge> = Vec::with_capacity(dp.verbs.len());
        let mut push_seg = |ax: f32, ay: f32, bx: f32, by: f32| {
            if !ax.is_finite() || !ay.is_finite() || !bx.is_finite() || !by.is_finite() {
                return;
            }
            let dy = by - ay;
            if dy.abs() < 1e-6 {
                return;
            }
            let (x0, y0, x1, y1, dir) = if dy > 0.0 {
                (ax, ay, bx, by, 1i8)
            } else {
                (bx, by, ax, ay, -1i8)
            };
            if y1 <= 0.0 || y0 >= page_h_f {
                return;
            }
            raw_edges.push(ScanEdge {
                x0,
                y0,
                dx_dy: (x1 - x0) / (y1 - y0),
                y1,
                min_x: x0.min(x1),
                dir,
            });
        };

        let mut ci = 0usize;
        let mut cur = (0.0f32, 0.0f32);
        let mut start = (0.0f32, 0.0f32);
        let mut has_cur = false;
        let coords = &dp.coords;

        for &v in &dp.verbs {
            match v {
                0 if ci + 1 < coords.len() => {
                    if has_cur && (cur.0 != start.0 || cur.1 != start.1) {
                        push_seg(cur.0, cur.1, start.0, start.1);
                    }
                    cur = map_pt(coords[ci], coords[ci + 1]);
                    start = cur;
                    has_cur = true;
                    ci += 2;
                }
                1 if ci + 1 < coords.len() => {
                    let next = map_pt(coords[ci], coords[ci + 1]);
                    if has_cur {
                        push_seg(cur.0, cur.1, next.0, next.1);
                    } else {
                        start = next;
                        has_cur = true;
                    }
                    cur = next;
                    ci += 2;
                }
                2 if ci + 3 < coords.len() => {
                    let p0 = cur;
                    let p1 = map_pt(coords[ci], coords[ci + 1]);
                    let p2 = map_pt(coords[ci + 2], coords[ci + 3]);
                    ci += 4;
                    if !has_cur {
                        cur = p2;
                        start = p2;
                        has_cur = true;
                        continue;
                    }
                    let err = ((p0.0 - 2.0 * p1.0 + p2.0).abs() + (p0.1 - 2.0 * p1.1 + p2.1).abs())
                        * 0.25;
                    let steps = (err / 0.15).sqrt().ceil().clamp(1.0, 32.0) as usize;
                    let mut prev = p0;
                    for s in 1..=steps {
                        let t = s as f32 / steps as f32;
                        let mt = 1.0 - t;
                        let nx = mt * mt * p0.0 + 2.0 * mt * t * p1.0 + t * t * p2.0;
                        let ny = mt * mt * p0.1 + 2.0 * mt * t * p1.1 + t * t * p2.1;
                        push_seg(prev.0, prev.1, nx, ny);
                        prev = (nx, ny);
                    }
                    cur = p2;
                }
                3 if ci + 5 < coords.len() => {
                    let p0 = cur;
                    let p1 = map_pt(coords[ci], coords[ci + 1]);
                    let p2 = map_pt(coords[ci + 2], coords[ci + 3]);
                    let p3 = map_pt(coords[ci + 4], coords[ci + 5]);
                    ci += 6;
                    if !has_cur {
                        cur = p3;
                        start = p3;
                        has_cur = true;
                        continue;
                    }
                    let e0 = (p0.0 - 2.0 * p1.0 + p2.0).abs() + (p0.1 - 2.0 * p1.1 + p2.1).abs();
                    let e1 = (p1.0 - 2.0 * p2.0 + p3.0).abs() + (p1.1 - 2.0 * p2.1 + p3.1).abs();
                    let steps = (0.75 * e0.max(e1) / 0.15).sqrt().ceil().clamp(1.0, 48.0) as usize;
                    let mut prev = p0;
                    for s in 1..=steps {
                        let t = s as f32 / steps as f32;
                        let mt = 1.0 - t;
                        let mt2 = mt * mt;
                        let t2 = t * t;
                        let nx = mt2 * mt * p0.0
                            + 3.0 * mt2 * t * p1.0
                            + 3.0 * mt * t2 * p2.0
                            + t2 * t * p3.0;
                        let ny = mt2 * mt * p0.1
                            + 3.0 * mt2 * t * p1.1
                            + 3.0 * mt * t2 * p2.1
                            + t2 * t * p3.1;
                        push_seg(prev.0, prev.1, nx, ny);
                        prev = (nx, ny);
                    }
                    cur = p3;
                }
                4 => {
                    if has_cur && (cur.0 != start.0 || cur.1 != start.1) {
                        push_seg(cur.0, cur.1, start.0, start.1);
                    }
                    cur = start;
                    has_cur = false;
                }
                _ => {}
            }
        }
        if has_cur && (cur.0 != start.0 || cur.1 != start.1) {
            push_seg(cur.0, cur.1, start.0, start.1);
        }

        // Massive self-intersecting vector clouds (`>= 16_384` edges):
        // build row CSR once and pre-rasterize in parallel across all cores.
        if !is_clip
            && unit_view
            && raw_edges.len() >= 16_384
            && page_w > 0
            && page_h > 0
            && page_w <= 4096
            && page_h <= 4096
        {
            let mut counts = vec![0u32; tiles_y];
            for e in &raw_edges {
                let r0 =
                    (e.y0.floor().max(0.0) as usize >> TILE_SHIFT).min(tiles_y.saturating_sub(1));
                let r1 = ((e.y1.ceil().max(0.0) as usize).saturating_sub(1) >> TILE_SHIFT)
                    .min(tiles_y.saturating_sub(1));
                for c in &mut counts[r0..=r1] {
                    *c += 1;
                }
            }
            let mut row_offsets = vec![0u32; tiles_y + 1];
            let mut sum = 0u32;
            for (i, &c) in counts.iter().enumerate() {
                row_offsets[i] = sum;
                sum += c;
            }
            row_offsets[tiles_y] = sum;
            let mut cursors = row_offsets[..tiles_y].to_vec();
            let mut edges = vec![
                ScanEdge {
                    x0: 0.0,
                    y0: 0.0,
                    dx_dy: 0.0,
                    y1: 0.0,
                    min_x: 0.0,
                    dir: 0,
                };
                sum as usize
            ];
            for e in &raw_edges {
                let r0 =
                    (e.y0.floor().max(0.0) as usize >> TILE_SHIFT).min(tiles_y.saturating_sub(1));
                let r1 = ((e.y1.ceil().max(0.0) as usize).saturating_sub(1) >> TILE_SHIFT)
                    .min(tiles_y.saturating_sub(1));
                for r in r0..=r1 {
                    edges[cursors[r] as usize] = *e;
                    cursors[r] += 1;
                }
            }
            let cov =
                rasterize_edges_banded_parallel(&edges, &row_offsets, dp.even_odd, page_w, page_h);
            return Self {
                even_odd: dp.even_odd,
                tiles_x,
                tiles_y,
                prefix_full_wind: Vec::new(),
                tile_edge_offsets: Vec::new(),
                tile_edges: Vec::new(),
                partial_offsets: Vec::new(),
                partial_edges: Vec::new(),
                pre_cov: Some((page_w, page_h, cov)),
                sparse_cov: None,
                sparse_clip: None,
            };
        }

        // Tight-bbox sparse 16×16 tile banded sweep (`unit_view`, `<= 4096 px`):
        // O(1) lookup for Empty/Full/Mixed tiles in both fills and 8×8 clip masks.
        if unit_view && page_w > 0 && page_h > 0 && page_w <= 4096 && page_h <= 4096 {
            if raw_edges.is_empty() {
                let empty_cov = (!is_clip).then(|| SparseTileCov {
                    tx0: 0,
                    ty0: 0,
                    span_tx: 0,
                    span_ty: 0,
                    states: Vec::new(),
                    blocks: Vec::new(),
                });
                let empty_clip = is_clip.then(|| SparseClipCov {
                    tx0: 0,
                    ty0: 0,
                    span_tx: 0,
                    span_ty: 0,
                    states: Vec::new(),
                    blocks: Vec::new(),
                });
                return Self {
                    even_odd: dp.even_odd,
                    tiles_x,
                    tiles_y,
                    prefix_full_wind: Vec::new(),
                    tile_edge_offsets: Vec::new(),
                    tile_edges: Vec::new(),
                    partial_offsets: Vec::new(),
                    partial_edges: Vec::new(),
                    pre_cov: None,
                    sparse_cov: empty_cov,
                    sparse_clip: empty_clip,
                };
            }
            let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
            let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
            for e in &raw_edges {
                let x1 = e.x0 + (e.y1 - e.y0) * e.dx_dy;
                min_x = min_x.min(e.min_x);
                max_x = max_x.max(e.x0.max(x1));
                min_y = min_y.min(e.y0);
                max_y = max_y.max(e.y1);
            }
            let tx0 = if min_x <= 0.0 {
                0
            } else {
                ((min_x.floor() as usize) >> TILE_SHIFT).min(tiles_x)
            };
            let tx1 = if max_x <= 0.0 {
                0
            } else {
                (max_x.ceil() as usize).div_ceil(TILE_SIZE).min(tiles_x)
            };
            let ty0 = if min_y <= 0.0 {
                0
            } else {
                ((min_y.floor() as usize) >> TILE_SHIFT).min(tiles_y)
            };
            let ty1 = if max_y <= 0.0 {
                0
            } else {
                (max_y.ceil() as usize).div_ceil(TILE_SIZE).min(tiles_y)
            };
            if tx0 >= tx1 || ty0 >= ty1 {
                let empty_cov = (!is_clip).then(|| SparseTileCov {
                    tx0: 0,
                    ty0: 0,
                    span_tx: 0,
                    span_ty: 0,
                    states: Vec::new(),
                    blocks: Vec::new(),
                });
                let empty_clip = is_clip.then(|| SparseClipCov {
                    tx0: 0,
                    ty0: 0,
                    span_tx: 0,
                    span_ty: 0,
                    states: Vec::new(),
                    blocks: Vec::new(),
                });
                return Self {
                    even_odd: dp.even_odd,
                    tiles_x,
                    tiles_y,
                    prefix_full_wind: Vec::new(),
                    tile_edge_offsets: Vec::new(),
                    tile_edges: Vec::new(),
                    partial_offsets: Vec::new(),
                    partial_edges: Vec::new(),
                    pre_cov: None,
                    sparse_cov: empty_cov,
                    sparse_clip: empty_clip,
                };
            }
            let span_tx = tx1 - tx0;
            let span_ty = ty1 - ty0;
            let mut s_counts = vec![0u32; span_ty];
            for e in &raw_edges {
                let r0 = (e.y0.floor().max(0.0) as usize >> TILE_SHIFT).clamp(ty0, ty1 - 1) - ty0;
                let r1 = ((e.y1.ceil().max(0.0) as usize).saturating_sub(1) >> TILE_SHIFT)
                    .clamp(ty0, ty1 - 1)
                    - ty0;
                for c in &mut s_counts[r0..=r1] {
                    *c += 1;
                }
            }
            let mut s_offsets = vec![0u32; span_ty + 1];
            let mut s_sum = 0u32;
            for (i, &c) in s_counts.iter().enumerate() {
                s_offsets[i] = s_sum;
                s_sum += c;
            }
            s_offsets[span_ty] = s_sum;
            let mut s_cursors = s_offsets[..span_ty].to_vec();
            let zero_edge = ScanEdge {
                x0: 0.0,
                y0: 0.0,
                dx_dy: 0.0,
                y1: 0.0,
                min_x: 0.0,
                dir: 0,
            };
            let mut s_edges = vec![zero_edge; s_sum as usize];
            for e in &raw_edges {
                let r0 = (e.y0.floor().max(0.0) as usize >> TILE_SHIFT).clamp(ty0, ty1 - 1) - ty0;
                let r1 = ((e.y1.ceil().max(0.0) as usize).saturating_sub(1) >> TILE_SHIFT)
                    .clamp(ty0, ty1 - 1)
                    - ty0;
                for cur in &mut s_cursors[r0..=r1] {
                    let pos = *cur as usize;
                    s_edges[pos] = *e;
                    *cur = (pos + 1) as u32;
                }
            }
            let x_base = tx0 << TILE_SHIFT;
            let span_px = (tx1 << TILE_SHIFT).min(page_w).saturating_sub(x_base);
            let x_base_f = x_base as f32;
            let x_end_f = (x_base + span_px) as f32;
            let even_odd = dp.even_odd;

            if !is_clip {
                let build_strip = |scratch: &mut (Vec<f32>, Vec<ScanEdge>, Vec<(f32, i8)>),
                                   s: usize|
                 -> (Vec<u32>, Vec<u8>) {
                    let e0 = s_offsets[s] as usize;
                    let e1 = s_offsets[s + 1] as usize;
                    let mut st = vec![0u32; span_tx];
                    if e0 >= e1 || span_px == 0 {
                        return (st, Vec::new());
                    }
                    let band_edges = &s_edges[e0..e1];
                    let y_base = (ty0 + s) << TILE_SHIFT;
                    let sh = (page_h - y_base).min(TILE_SIZE);
                    let (ref mut strip_cov, ref mut row_edges, ref mut crossings) = *scratch;
                    let need = sh * span_px;
                    if strip_cov.len() < need {
                        strip_cov.resize(need, 0.0);
                    }
                    strip_cov[..need].fill(0.0);
                    let subrows: usize = if band_edges.len() >= 256 { 8 } else { 4 };
                    let inv_subrows: f32 = 1.0 / subrows as f32;
                    for ly in 0..sh {
                        let py_top = (y_base + ly) as f32;
                        let py_bot = py_top + 1.0;
                        row_edges.clear();
                        for &e in band_edges {
                            if e.y1 > py_top && e.y0 < py_bot {
                                row_edges.push(e);
                            }
                        }
                        if row_edges.is_empty() {
                            continue;
                        }
                        let row_slice = &mut strip_cov[ly * span_px..(ly + 1) * span_px];
                        for sr in 0..subrows {
                            let y = py_top + (sr as f32 + 0.5) * inv_subrows;
                            crossings.clear();
                            let mut left_wind = 0i32;
                            for e in row_edges.iter() {
                                if y >= e.y0 && y < e.y1 {
                                    let x = e.x0 + (y - e.y0) * e.dx_dy;
                                    if x <= x_base_f {
                                        left_wind += e.dir as i32;
                                    } else if x < x_end_f {
                                        crossings.push((x - x_base_f, e.dir));
                                    }
                                }
                            }
                            if crossings.is_empty() {
                                let inside = if even_odd {
                                    (left_wind & 1) != 0
                                } else {
                                    left_wind != 0
                                };
                                if inside {
                                    for c in row_slice.iter_mut() {
                                        *c += inv_subrows;
                                    }
                                }
                                continue;
                            }
                            crossings.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                            let mut wind = left_wind;
                            let mut prev_x = 0.0f32;
                            for &(cx, dir) in crossings.iter() {
                                let inside = if even_odd { (wind & 1) != 0 } else { wind != 0 };
                                if inside && cx > prev_x {
                                    add_interval_cov(row_slice, prev_x, cx, inv_subrows);
                                }
                                wind += dir as i32;
                                prev_x = cx;
                            }
                            let inside = if even_odd { (wind & 1) != 0 } else { wind != 0 };
                            if inside && prev_x < span_px as f32 {
                                add_interval_cov(row_slice, prev_x, span_px as f32, inv_subrows);
                            }
                        }
                    }
                    let mut blks: Vec<u8> = Vec::new();
                    for (lt, slot) in st.iter_mut().enumerate() {
                        let ox = lt << TILE_SHIFT;
                        let tw = (span_px - ox).min(TILE_SIZE);
                        let mut all_zero = true;
                        let mut all_one = true;
                        'chk: for ly in 0..sh {
                            let r = &strip_cov[ly * span_px + ox..ly * span_px + ox + tw];
                            for &c in r {
                                if c > 0.0 {
                                    all_zero = false;
                                }
                                if c < 0.9999 {
                                    all_one = false;
                                }
                                if !all_zero && !all_one {
                                    break 'chk;
                                }
                            }
                        }
                        if all_zero {
                            *slot = 0;
                        } else if all_one {
                            *slot = 1;
                        } else {
                            let blk_id = (blks.len() / TILE_PIXELS) as u32;
                            let base = blks.len();
                            blks.resize(base + TILE_PIXELS, 0);
                            for ly in 0..sh {
                                let r = &strip_cov[ly * span_px + ox..ly * span_px + ox + tw];
                                let dst =
                                    &mut blks[base + ly * TILE_SIZE..base + ly * TILE_SIZE + tw];
                                for (d, &c) in dst.iter_mut().zip(r.iter()) {
                                    if c > 0.0 {
                                        *d = (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                    }
                                }
                            }
                            *slot = 2 + blk_id;
                        }
                    }
                    (st, blks)
                };

                #[cfg(not(target_arch = "wasm32"))]
                let strip_res: Vec<(Vec<u32>, Vec<u8>)> = if span_ty >= 16
                    && raw_edges.len() >= 128
                    && (!pedefeitor_core::EnginePools::is_initialized()
                        || pedefeitor_core::EnginePools::global()
                            .primary()
                            .current_thread_index()
                            .is_none())
                {
                    pedefeitor_core::EnginePools::global().install_primary(|| {
                        (0..span_ty)
                            .into_par_iter()
                            .map_init(
                                || {
                                    (
                                        vec![0.0f32; TILE_SIZE * span_px],
                                        Vec::with_capacity(64),
                                        Vec::with_capacity(64),
                                    )
                                },
                                |sc, s| build_strip(sc, s),
                            )
                            .collect()
                    })
                } else {
                    let mut sc = (
                        vec![0.0f32; TILE_SIZE * span_px],
                        Vec::with_capacity(64),
                        Vec::with_capacity(64),
                    );
                    (0..span_ty).map(|s| build_strip(&mut sc, s)).collect()
                };
                #[cfg(target_arch = "wasm32")]
                let strip_res: Vec<(Vec<u32>, Vec<u8>)> = {
                    let mut sc = (
                        vec![0.0f32; TILE_SIZE * span_px],
                        Vec::with_capacity(64),
                        Vec::with_capacity(64),
                    );
                    (0..span_ty).map(|s| build_strip(&mut sc, s)).collect()
                };

                let total_blk_bytes: usize = strip_res.iter().map(|(_, b)| b.len()).sum();
                if total_blk_bytes <= 16 * 1024 * 1024 {
                    let mut states = Vec::with_capacity(span_ty * span_tx);
                    let mut blocks = Vec::with_capacity(total_blk_bytes);
                    for (st, blks) in strip_res {
                        let blk_base = (blocks.len() / TILE_PIXELS) as u32;
                        for v in st {
                            states.push(if v >= 2 { v + blk_base } else { v });
                        }
                        blocks.extend_from_slice(&blks);
                    }
                    return Self {
                        even_odd: dp.even_odd,
                        tiles_x,
                        tiles_y,
                        prefix_full_wind: Vec::new(),
                        tile_edge_offsets: Vec::new(),
                        tile_edges: Vec::new(),
                        partial_offsets: Vec::new(),
                        partial_edges: Vec::new(),
                        pre_cov: None,
                        sparse_cov: Some(SparseTileCov {
                            tx0,
                            ty0,
                            span_tx,
                            span_ty,
                            states,
                            blocks,
                        }),
                        sparse_clip: None,
                    };
                }
            } else {
                // Sparse 8×8 subpixel clip mask builder.
                let build_clip_strip = |scratch: &mut (Vec<u64>, Vec<ScanEdge>, Vec<(f32, i8)>),
                                        s: usize|
                 -> (Vec<u32>, Vec<u64>) {
                    let e0 = s_offsets[s] as usize;
                    let e1 = s_offsets[s + 1] as usize;
                    let mut st = vec![0u32; span_tx];
                    if e0 >= e1 || span_px == 0 {
                        return (st, Vec::new());
                    }
                    let band_edges = &s_edges[e0..e1];
                    let y_base = (ty0 + s) << TILE_SHIFT;
                    let sh = (page_h - y_base).min(TILE_SIZE);
                    let (ref mut strip_mask, ref mut row_edges, ref mut crossings) = *scratch;
                    let need = sh * span_px;
                    if strip_mask.len() < need {
                        strip_mask.resize(need, 0);
                    }
                    strip_mask[..need].fill(0);
                    for ly in 0..sh {
                        let py_top = (y_base + ly) as f32;
                        let py_bot = py_top + 1.0;
                        row_edges.clear();
                        for &e in band_edges {
                            if e.y1 > py_top && e.y0 < py_bot {
                                row_edges.push(e);
                            }
                        }
                        if row_edges.is_empty() {
                            continue;
                        }
                        let row_slice = &mut strip_mask[ly * span_px..(ly + 1) * span_px];
                        for sr in 0..8usize {
                            let y = py_top + (sr as f32 + 0.5) * 0.125;
                            let row_shift = sr * 8;
                            crossings.clear();
                            let mut left_wind = 0i32;
                            for e in row_edges.iter() {
                                if y >= e.y0 && y < e.y1 {
                                    let x = e.x0 + (y - e.y0) * e.dx_dy;
                                    if x <= x_base_f {
                                        left_wind += e.dir as i32;
                                    } else if x < x_end_f {
                                        crossings.push((x - x_base_f, e.dir));
                                    }
                                }
                            }
                            if crossings.is_empty() {
                                let inside = if even_odd {
                                    (left_wind & 1) != 0
                                } else {
                                    left_wind != 0
                                };
                                if inside {
                                    let bits = 0xFFu64 << row_shift;
                                    for m in row_slice.iter_mut() {
                                        *m |= bits;
                                    }
                                }
                                continue;
                            }
                            crossings.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                            let mut wind = left_wind;
                            let mut prev_x = 0.0f32;
                            for &(cx, dir) in crossings.iter() {
                                let inside = if even_odd { (wind & 1) != 0 } else { wind != 0 };
                                if inside && cx > prev_x {
                                    set_interval_bits_8(row_slice, prev_x, cx, row_shift);
                                }
                                wind += dir as i32;
                                prev_x = cx;
                            }
                            let inside = if even_odd { (wind & 1) != 0 } else { wind != 0 };
                            if inside && prev_x < span_px as f32 {
                                set_interval_bits_8(row_slice, prev_x, span_px as f32, row_shift);
                            }
                        }
                    }
                    let mut blks: Vec<u64> = Vec::new();
                    for (lt, slot) in st.iter_mut().enumerate() {
                        let ox = lt << TILE_SHIFT;
                        let tw = (span_px - ox).min(TILE_SIZE);
                        let mut all_zero = true;
                        let mut all_one = true;
                        'chk: for ly in 0..sh {
                            let r = &strip_mask[ly * span_px + ox..ly * span_px + ox + tw];
                            for &m in r {
                                if m != 0 {
                                    all_zero = false;
                                }
                                if m != u64::MAX {
                                    all_one = false;
                                }
                                if !all_zero && !all_one {
                                    break 'chk;
                                }
                            }
                        }
                        if all_zero {
                            *slot = 0;
                        } else if all_one {
                            *slot = 1;
                        } else {
                            let blk_id = (blks.len() / TILE_PIXELS) as u32;
                            let base = blks.len();
                            blks.resize(base + TILE_PIXELS, 0);
                            for ly in 0..sh {
                                let r = &strip_mask[ly * span_px + ox..ly * span_px + ox + tw];
                                blks[base + ly * TILE_SIZE..base + ly * TILE_SIZE + tw]
                                    .copy_from_slice(r);
                            }
                            *slot = 2 + blk_id;
                        }
                    }
                    (st, blks)
                };

                #[cfg(not(target_arch = "wasm32"))]
                let strip_res: Vec<(Vec<u32>, Vec<u64>)> = if span_ty >= 8 && raw_edges.len() >= 64
                {
                    pedefeitor_core::EnginePools::global().install_primary(|| {
                        (0..span_ty)
                            .into_par_iter()
                            .map_init(
                                || {
                                    (
                                        vec![0u64; TILE_SIZE * span_px],
                                        Vec::with_capacity(64),
                                        Vec::with_capacity(64),
                                    )
                                },
                                |sc, s| build_clip_strip(sc, s),
                            )
                            .collect()
                    })
                } else {
                    let mut sc = (
                        vec![0u64; TILE_SIZE * span_px],
                        Vec::with_capacity(64),
                        Vec::with_capacity(64),
                    );
                    (0..span_ty).map(|s| build_clip_strip(&mut sc, s)).collect()
                };
                #[cfg(target_arch = "wasm32")]
                let strip_res: Vec<(Vec<u32>, Vec<u64>)> = {
                    let mut sc = (
                        vec![0u64; TILE_SIZE * span_px],
                        Vec::with_capacity(64),
                        Vec::with_capacity(64),
                    );
                    (0..span_ty).map(|s| build_clip_strip(&mut sc, s)).collect()
                };

                let total_u64s: usize = strip_res.iter().map(|(_, b)| b.len()).sum();
                if total_u64s <= 16_384 * TILE_PIXELS {
                    let mut states = Vec::with_capacity(span_ty * span_tx);
                    let mut blocks = Vec::with_capacity(total_u64s);
                    for (st, blks) in strip_res {
                        let blk_base = (blocks.len() / TILE_PIXELS) as u32;
                        for v in st {
                            states.push(if v >= 2 { v + blk_base } else { v });
                        }
                        blocks.extend_from_slice(&blks);
                    }
                    return Self {
                        even_odd: dp.even_odd,
                        tiles_x,
                        tiles_y,
                        prefix_full_wind: Vec::new(),
                        tile_edge_offsets: Vec::new(),
                        tile_edges: Vec::new(),
                        partial_offsets: Vec::new(),
                        partial_edges: Vec::new(),
                        pre_cov: None,
                        sparse_cov: None,
                        sparse_clip: Some(SparseClipCov {
                            tx0,
                            ty0,
                            span_tx,
                            span_ty,
                            states,
                            blocks,
                        }),
                    };
                }
            }
        }

        // 2D Tile-Binned CSR (`prefix_full_wind` + per-tile crossing edges + sparse partial strip edges):
        // eliminates O(tiles_x^2 * edges) rescanning of left-of-tile edges on high-res pages.
        let total_tiles = tiles_y * tiles_x;
        let mut wind_diff = vec![0i32; total_tiles];
        let mut tile_counts = vec![0u32; total_tiles];
        let mut partial_counts = vec![0u32; tiles_y];
        const MAX_TILE_SPAN_FULL: usize = 16;

        // Pass 1: count per-tile crossing edges, per-row partial edges, and full-height left-wind diffs
        for e in &raw_edges {
            let r0 = (e.y0.floor().max(0.0) as usize >> TILE_SHIFT).min(tiles_y.saturating_sub(1));
            let r1 = ((e.y1.ceil().max(0.0) as usize).saturating_sub(1) >> TILE_SHIFT)
                .min(tiles_y.saturating_sub(1));
            for r in r0..=r1 {
                let strip_y0 = (r << TILE_SHIFT) as f32;
                let strip_y1 = ((r + 1) << TILE_SHIFT) as f32;
                let sy0 = e.y0.max(strip_y0);
                let sy1 = e.y1.min(strip_y1);
                let sx0 = e.x0 + (sy0 - e.y0) * e.dx_dy;
                let sx1 = e.x0 + (sy1 - e.y0) * e.dx_dy;
                let ex_min = sx0.min(sx1);
                let ex_max = sx0.max(sx1);
                if e.y0 <= strip_y0 && e.y1 >= strip_y1 {
                    let t_hi =
                        ((ex_max.max(0.0) * (1.0 / TILE_SIZE as f32)).ceil() as usize).min(tiles_x);
                    let t_lo = if ex_min <= 0.0 {
                        0
                    } else {
                        ((ex_min.floor() as usize) >> TILE_SHIFT).min(tiles_x)
                    };
                    if t_hi.saturating_sub(t_lo) <= MAX_TILE_SPAN_FULL {
                        if t_hi < tiles_x {
                            wind_diff[r * tiles_x + t_hi] += e.dir as i32;
                        }
                        if t_lo < t_hi {
                            let row_base = r * tiles_x;
                            for tx in t_lo..t_hi {
                                tile_counts[row_base + tx] += 1;
                            }
                        }
                    } else {
                        partial_counts[r] += 1;
                    }
                } else {
                    partial_counts[r] += 1;
                }
            }
        }

        // Prefix-sum `wind_diff` along each row to produce O(1) `prefix_full_wind[ty * tiles_x + tx]`
        let mut prefix_full_wind = vec![0i16; total_tiles];
        for r in 0..tiles_y {
            let rb = r * tiles_x;
            let mut acc = 0i32;
            for tx in 0..tiles_x {
                acc += wind_diff[rb + tx];
                prefix_full_wind[rb + tx] = acc.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            }
        }

        let mut tile_edge_offsets = vec![0u32; total_tiles + 1];
        let mut t_sum = 0u32;
        for (i, &c) in tile_counts.iter().enumerate() {
            tile_edge_offsets[i] = t_sum;
            t_sum += c;
        }
        tile_edge_offsets[total_tiles] = t_sum;
        let mut tile_cursors = tile_edge_offsets[..total_tiles].to_vec();
        let zero_edge = ScanEdge {
            x0: 0.0,
            y0: 0.0,
            dx_dy: 0.0,
            y1: 0.0,
            min_x: 0.0,
            dir: 0,
        };
        let mut tile_edges = vec![zero_edge; t_sum as usize];

        let mut partial_offsets = vec![0u32; tiles_y + 1];
        let mut p_sum = 0u32;
        for (i, &c) in partial_counts.iter().enumerate() {
            partial_offsets[i] = p_sum;
            p_sum += c;
        }
        partial_offsets[tiles_y] = p_sum;
        let mut partial_cursors = partial_offsets[..tiles_y].to_vec();
        let mut partial_edges = vec![zero_edge; p_sum as usize];

        // Pass 2: scatter edges into per-tile buckets and per-row partial buckets
        for e in &raw_edges {
            let r0 = (e.y0.floor().max(0.0) as usize >> TILE_SHIFT).min(tiles_y.saturating_sub(1));
            let r1 = ((e.y1.ceil().max(0.0) as usize).saturating_sub(1) >> TILE_SHIFT)
                .min(tiles_y.saturating_sub(1));
            for (r, pcur) in partial_cursors.iter_mut().enumerate().take(r1 + 1).skip(r0) {
                let strip_y0 = (r << TILE_SHIFT) as f32;
                let strip_y1 = ((r + 1) << TILE_SHIFT) as f32;
                let sy0 = e.y0.max(strip_y0);
                let sy1 = e.y1.min(strip_y1);
                let sx0 = e.x0 + (sy0 - e.y0) * e.dx_dy;
                let sx1 = e.x0 + (sy1 - e.y0) * e.dx_dy;
                let ex_min = sx0.min(sx1);
                let ex_max = sx0.max(sx1);
                let mut se = *e;
                se.min_x = ex_min;
                if e.y0 <= strip_y0 && e.y1 >= strip_y1 {
                    let t_hi =
                        ((ex_max.max(0.0) * (1.0 / TILE_SIZE as f32)).ceil() as usize).min(tiles_x);
                    let t_lo = if ex_min <= 0.0 {
                        0
                    } else {
                        ((ex_min.floor() as usize) >> TILE_SHIFT).min(tiles_x)
                    };
                    if t_hi.saturating_sub(t_lo) <= MAX_TILE_SPAN_FULL {
                        if t_lo < t_hi {
                            let row_base = r * tiles_x;
                            for tx in t_lo..t_hi {
                                let tid = row_base + tx;
                                let pos = tile_cursors[tid] as usize;
                                tile_edges[pos] = se;
                                tile_cursors[tid] = (pos + 1) as u32;
                            }
                        }
                        continue;
                    }
                }
                let pos = *pcur as usize;
                partial_edges[pos] = se;
                *pcur = (pos + 1) as u32;
            }
        }

        // Sort each row's partial edges by `min_x` for immediate `e.min_x >= tile_x1` early break!
        for r in 0..tiles_y {
            let s0 = partial_offsets[r] as usize;
            let s1 = partial_offsets[r + 1] as usize;
            if s1 > s0 + 1 {
                partial_edges[s0..s1].sort_unstable_by(|a, b| a.min_x.total_cmp(&b.min_x));
            }
        }

        Self {
            even_odd: dp.even_odd,
            tiles_x,
            tiles_y,
            prefix_full_wind,
            tile_edge_offsets,
            tile_edges,
            partial_offsets,
            partial_edges,
            pre_cov: None,
            sparse_cov: None,
            sparse_clip: None,
        }
    }

    /// Zero-conversion `u8` fast lookup for `eval_single_tile_u8`: returns `TileCovU8::MixedU8`
    /// directly referencing the 256-byte `SparseTileCov` block without touching `out_cov: [f32; 256]`!
    #[inline]
    fn eval_tile_coverage_u8<'a>(
        &'a self,
        tx: usize,
        ty: usize,
        tile_w: usize,
        tile_h: usize,
        out_cov: &mut [f32; TILE_PIXELS],
        crossings: &mut Vec<(f32, i8)>,
    ) -> TileCovU8<'a> {
        if let Some(ref sc) = self.sparse_cov {
            if tx < sc.tx0 || ty < sc.ty0 || tx >= sc.tx0 + sc.span_tx || ty >= sc.ty0 + sc.span_ty
            {
                return TileCovU8::Empty;
            }
            let st = sc.states[(ty - sc.ty0) * sc.span_tx + (tx - sc.tx0)];
            return match st {
                0 => TileCovU8::Empty,
                1 => TileCovU8::Full,
                k => {
                    let off = (k - 2) as usize * TILE_PIXELS;
                    TileCovU8::MixedU8(&sc.blocks[off..off + TILE_PIXELS])
                }
            };
        }
        match self.eval_tile_coverage(tx, ty, tile_w, tile_h, out_cov, crossings) {
            TileCov::Empty => TileCovU8::Empty,
            TileCov::Full => TileCovU8::Full,
            TileCov::Mixed => TileCovU8::MixedF32,
        }
    }

    /// Evaluate exact analytical horizontal-interval coverage (`[0.0..=1.0]`) for all
    /// `TILE_PIXELS` pixels inside tile `(tx, ty)`, returning `TileCov::{Empty, Full, Mixed}`
    /// in **O(1)** for interior/exterior tiles!
    fn eval_tile_coverage(
        &self,
        tx: usize,
        ty: usize,
        tile_w: usize,
        tile_h: usize,
        out_cov: &mut [f32; TILE_PIXELS],
        crossings: &mut Vec<(f32, i8)>,
    ) -> TileCov {
        if let Some(ref sc) = self.sparse_cov {
            if tx < sc.tx0 || ty < sc.ty0 || tx >= sc.tx0 + sc.span_tx || ty >= sc.ty0 + sc.span_ty
            {
                return TileCov::Empty;
            }
            let st = sc.states[(ty - sc.ty0) * sc.span_tx + (tx - sc.tx0)];
            return match st {
                0 => TileCov::Empty,
                1 => TileCov::Full,
                k => {
                    let off = (k - 2) as usize * TILE_PIXELS;
                    const INV255: f32 = 1.0 / 255.0;
                    for (d, &b) in out_cov.iter_mut().zip(&sc.blocks[off..off + TILE_PIXELS]) {
                        *d = b as f32 * INV255;
                    }
                    TileCov::Mixed
                }
            };
        }
        if let Some((pw, ph, ref cov)) = self.pre_cov {
            out_cov.fill(0.0);
            let x0 = tx << TILE_SHIFT;
            let y0 = ty << TILE_SHIFT;
            let copy_w = tile_w.min(pw.saturating_sub(x0));
            let copy_h = tile_h.min(ph.saturating_sub(y0));
            const INV65535: f32 = 1.0 / 65535.0;
            let mut any_nz = false;
            for ly in 0..copy_h {
                let src_row = &cov[(y0 + ly) * pw + x0..(y0 + ly) * pw + x0 + copy_w];
                let dst_row = &mut out_cov[ly * TILE_SIZE..ly * TILE_SIZE + copy_w];
                for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
                    if s != 0 {
                        *d = s as f32 * INV65535;
                        any_nz = true;
                    }
                }
            }
            return if any_nz {
                TileCov::Mixed
            } else {
                TileCov::Empty
            };
        }
        if ty >= self.tiles_y || tx >= self.tiles_x {
            return TileCov::Empty;
        }
        let tid = ty * self.tiles_x + tx;
        let base_wind = self.prefix_full_wind[tid] as i32;
        let to0 = self.tile_edge_offsets[tid] as usize;
        let to1 = self.tile_edge_offsets[tid + 1] as usize;
        let t_edges = &self.tile_edges[to0..to1];
        let po0 = self.partial_offsets[ty] as usize;
        let po1 = self.partial_offsets[ty + 1] as usize;
        let p_all = &self.partial_edges[po0..po1];

        let tile_x0 = (tx << TILE_SHIFT) as f32;
        let tile_x1 = tile_x0 + tile_w as f32;
        let tile_y0 = (ty << TILE_SHIFT) as f32;
        let tile_y1 = tile_y0 + tile_h as f32;

        // O(1) instant interior / exterior return when no local crossing or partial edges reach `tile_x1`!
        if t_edges.is_empty() && (p_all.is_empty() || p_all[0].min_x >= tile_x1) {
            let inside = if self.even_odd {
                (base_wind & 1) != 0
            } else {
                base_wind != 0
            };
            return if inside {
                TileCov::Full
            } else {
                TileCov::Empty
            };
        }

        // Filter partial edges to only those with `min_x < tile_x1` (and check uniform fast path!)
        let mut p_end = p_all.len();
        let mut uniform = t_edges.is_empty();
        let mut extra_left_wind = base_wind;
        for (ei, e) in p_all.iter().enumerate() {
            if e.min_x >= tile_x1 {
                p_end = ei;
                break;
            }
            if uniform {
                if e.y1 <= tile_y0 || e.y0 >= tile_y1 {
                    continue;
                }
                let y_lo = e.y0.max(tile_y0);
                let y_hi = e.y1.min(tile_y1);
                let x_lo = e.x0 + (y_lo - e.y0) * e.dx_dy;
                let x_hi = e.x0 + (y_hi - e.y0) * e.dx_dy;
                if x_lo.max(x_hi) <= tile_x0 && e.y0 <= tile_y0 && e.y1 >= tile_y1 {
                    extra_left_wind += e.dir as i32;
                } else {
                    uniform = false;
                }
            }
        }
        if uniform {
            let inside = if self.even_odd {
                (extra_left_wind & 1) != 0
            } else {
                extra_left_wind != 0
            };
            return if inside {
                TileCov::Full
            } else {
                TileCov::Empty
            };
        }

        let p_active = &p_all[..p_end];
        out_cov.fill(0.0);
        let subrows: usize = if t_edges.len() + p_active.len() >= 256 {
            8
        } else {
            4
        };
        let inv_subrows: f32 = 1.0 / subrows as f32;

        for ly in 0..tile_h {
            let py = tile_y0 + ly as f32;
            let row_base = ly * TILE_SIZE;
            for sr in 0..subrows {
                let y = py + (sr as f32 + 0.5) * inv_subrows;
                crossings.clear();
                let mut left_wind = base_wind;
                for e in t_edges {
                    let x = e.x0 + (y - e.y0) * e.dx_dy;
                    if x <= tile_x0 {
                        left_wind += e.dir as i32;
                    } else if x < tile_x1 {
                        crossings.push((x - tile_x0, e.dir));
                    }
                }
                for e in p_active {
                    if y >= e.y0 && y < e.y1 {
                        let x = e.x0 + (y - e.y0) * e.dx_dy;
                        if x <= tile_x0 {
                            left_wind += e.dir as i32;
                        } else if x < tile_x1 {
                            crossings.push((x - tile_x0, e.dir));
                        }
                    }
                }
                if crossings.is_empty() {
                    let inside = if self.even_odd {
                        (left_wind & 1) != 0
                    } else {
                        left_wind != 0
                    };
                    if inside {
                        for lx in 0..tile_w {
                            out_cov[row_base + lx] += inv_subrows;
                        }
                    }
                    continue;
                }
                crossings.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                let mut wind = left_wind;
                let mut prev_x = 0.0f32;
                for &(cx, dir) in crossings.iter() {
                    let inside = if self.even_odd {
                        (wind & 1) != 0
                    } else {
                        wind != 0
                    };
                    if inside && cx > prev_x {
                        add_interval_cov(
                            &mut out_cov[row_base..row_base + tile_w],
                            prev_x,
                            cx,
                            inv_subrows,
                        );
                    }
                    wind += dir as i32;
                    prev_x = cx;
                }
                let inside = if self.even_odd {
                    (wind & 1) != 0
                } else {
                    wind != 0
                };
                if inside && prev_x < tile_w as f32 {
                    add_interval_cov(
                        &mut out_cov[row_base..row_base + tile_w],
                        prev_x,
                        tile_w as f32,
                        inv_subrows,
                    );
                }
            }
        }
        TileCov::Mixed
    }

    /// Evaluate exact 8×8 subpixel `u64` clip bitmask for all pixels inside tile `(tx, ty)`.
    fn eval_tile_clip_mask_8x8(
        &self,
        tx: usize,
        ty: usize,
        tile_w: usize,
        tile_h: usize,
        out_mask: &mut [u64; TILE_PIXELS],
        crossings: &mut Vec<(f32, i8)>,
    ) {
        if let Some(ref sc) = self.sparse_clip {
            if tx < sc.tx0 || ty < sc.ty0 || tx >= sc.tx0 + sc.span_tx || ty >= sc.ty0 + sc.span_ty
            {
                out_mask.fill(0);
                return;
            }
            let st = sc.states[(ty - sc.ty0) * sc.span_tx + (tx - sc.tx0)];
            match st {
                0 => out_mask.fill(0),
                1 => {
                    if tile_w == TILE_SIZE && tile_h == TILE_SIZE {
                        out_mask.fill(u64::MAX);
                    } else {
                        out_mask.fill(0);
                        for ly in 0..tile_h {
                            let rb = ly * TILE_SIZE;
                            out_mask[rb..rb + tile_w].fill(u64::MAX);
                        }
                    }
                }
                k => {
                    let off = (k - 2) as usize * TILE_PIXELS;
                    out_mask.copy_from_slice(&sc.blocks[off..off + TILE_PIXELS]);
                }
            }
            return;
        }
        out_mask.fill(0);
        if ty >= self.tiles_y || tx >= self.tiles_x {
            return;
        }
        let tid = ty * self.tiles_x + tx;
        let base_wind = self.prefix_full_wind[tid] as i32;
        let to0 = self.tile_edge_offsets[tid] as usize;
        let to1 = self.tile_edge_offsets[tid + 1] as usize;
        let t_edges = &self.tile_edges[to0..to1];
        let po0 = self.partial_offsets[ty] as usize;
        let po1 = self.partial_offsets[ty + 1] as usize;
        let p_all = &self.partial_edges[po0..po1];

        let tile_x0 = (tx << TILE_SHIFT) as f32;
        let tile_x1 = tile_x0 + tile_w as f32;
        let tile_y0 = (ty << TILE_SHIFT) as f32;
        let tile_y1 = tile_y0 + tile_h as f32;

        // O(1) instant interior / exterior clip mask return!
        if t_edges.is_empty() && (p_all.is_empty() || p_all[0].min_x >= tile_x1) {
            let inside = if self.even_odd {
                (base_wind & 1) != 0
            } else {
                base_wind != 0
            };
            if inside {
                for ly in 0..tile_h {
                    let row_base = ly * TILE_SIZE;
                    out_mask[row_base..row_base + tile_w].fill(u64::MAX);
                }
            }
            return;
        }

        let mut p_end = p_all.len();
        let mut uniform = t_edges.is_empty();
        let mut extra_left_wind = base_wind;
        for (ei, e) in p_all.iter().enumerate() {
            if e.min_x >= tile_x1 {
                p_end = ei;
                break;
            }
            if uniform {
                if e.y1 <= tile_y0 || e.y0 >= tile_y1 {
                    continue;
                }
                let y_lo = e.y0.max(tile_y0);
                let y_hi = e.y1.min(tile_y1);
                let x_lo = e.x0 + (y_lo - e.y0) * e.dx_dy;
                let x_hi = e.x0 + (y_hi - e.y0) * e.dx_dy;
                if x_lo.max(x_hi) <= tile_x0 && e.y0 <= tile_y0 && e.y1 >= tile_y1 {
                    extra_left_wind += e.dir as i32;
                } else {
                    uniform = false;
                }
            }
        }
        if uniform {
            let inside = if self.even_odd {
                (extra_left_wind & 1) != 0
            } else {
                extra_left_wind != 0
            };
            if inside {
                for ly in 0..tile_h {
                    let row_base = ly * TILE_SIZE;
                    out_mask[row_base..row_base + tile_w].fill(u64::MAX);
                }
            }
            return;
        }

        let p_active = &p_all[..p_end];
        for ly in 0..tile_h {
            let py = tile_y0 + ly as f32;
            let row_base = ly * TILE_SIZE;
            for sr in 0..8usize {
                let y = py + (sr as f32 + 0.5) * 0.125;
                let row_shift = sr * 8;
                crossings.clear();
                let mut left_wind = base_wind;
                for e in t_edges {
                    let x = e.x0 + (y - e.y0) * e.dx_dy;
                    if x <= tile_x0 {
                        left_wind += e.dir as i32;
                    } else if x < tile_x1 {
                        crossings.push((x - tile_x0, e.dir));
                    }
                }
                for e in p_active {
                    if y >= e.y0 && y < e.y1 {
                        let x = e.x0 + (y - e.y0) * e.dx_dy;
                        if x <= tile_x0 {
                            left_wind += e.dir as i32;
                        } else if x < tile_x1 {
                            crossings.push((x - tile_x0, e.dir));
                        }
                    }
                }
                if crossings.is_empty() {
                    let inside = if self.even_odd {
                        (left_wind & 1) != 0
                    } else {
                        left_wind != 0
                    };
                    if inside {
                        let bits = 0xFFu64 << row_shift;
                        for lx in 0..tile_w {
                            out_mask[row_base + lx] |= bits;
                        }
                    }
                    continue;
                }
                crossings.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                let mut wind = left_wind;
                let mut prev_x = 0.0f32;
                for &(cx, dir) in crossings.iter() {
                    let inside = if self.even_odd {
                        (wind & 1) != 0
                    } else {
                        wind != 0
                    };
                    if inside && cx > prev_x {
                        set_interval_bits_8(
                            &mut out_mask[row_base..row_base + tile_w],
                            prev_x,
                            cx,
                            row_shift,
                        );
                    }
                    wind += dir as i32;
                    prev_x = cx;
                }
                let inside = if self.even_odd {
                    (wind & 1) != 0
                } else {
                    wind != 0
                };
                if inside && prev_x < tile_w as f32 {
                    set_interval_bits_8(
                        &mut out_mask[row_base..row_base + tile_w],
                        prev_x,
                        tile_w as f32,
                        row_shift,
                    );
                }
            }
        }
    }
}

/// Parallel exact continuous-X per-pixel bucketed scanline interval union over CSR 16-px
/// horizontal bands (`SUB_Y = 32` stratified-jittered scanlines/px, 16-bit `u16` output).
/// Eliminates discrete X-bin quantization, periodic Moiré beats, and `u8` double-quantization!
fn rasterize_edges_banded_parallel(
    edges: &[ScanEdge],
    row_offsets: &[u32],
    even_odd: bool,
    page_w: usize,
    page_h: usize,
) -> Vec<u16> {
    const SUB_Y: usize = 32;
    const INV_SUB_Y: f32 = 1.0 / SUB_Y as f32;
    let pw_f = page_w as f32;

    let mut out = vec![0u16; page_w * page_h];
    let band_bytes = TILE_SIZE * page_w;

    #[inline]
    fn jitter_01(row: u32, sr: u32) -> f32 {
        let mut h = row.wrapping_mul(0x9E37_79B9) ^ sr.wrapping_mul(0x85EB_CA6B);
        h ^= h >> 16;
        h = h.wrapping_mul(0x7FEB_352D);
        h ^= h >> 15;
        ((h & 0xFFFF) as f32 + 0.5) * (1.0 / 65536.0)
    }

    struct ScanScratch {
        raw: Vec<(f32, i8)>,
        counts: Vec<u32>,
        offsets: Vec<u32>,
        cursors: Vec<u32>,
        buckets: Vec<(f32, i8)>,
        row_cov: Vec<f32>,
        full_edges: Vec<(f32, f32, i8)>,
        partial_edges: Vec<ScanEdge>,
    }

    let raster_band = |ty: usize, band_out: &mut [u16], sc: &mut ScanScratch| {
        if ty + 1 >= row_offsets.len() {
            return;
        }
        let s0 = row_offsets[ty] as usize;
        let s1 = row_offsets[ty + 1] as usize;
        if s0 >= s1 {
            return;
        }
        let band_edges = &edges[s0..s1];
        let y_start = ty << TILE_SHIFT;
        let band_h = (band_out.len() / page_w).min(page_h.saturating_sub(y_start));

        for ly in 0..band_h {
            let row_idx = (y_start + ly) as u32;
            let py_top = row_idx as f32;
            let py_bot = py_top + 1.0;
            let mut y_subs = [0.0f32; SUB_Y];
            for (sr, ys) in y_subs.iter_mut().enumerate() {
                *ys = py_top + (sr as f32 + jitter_01(row_idx, sr as u32)) * INV_SUB_Y;
            }
            let y_sub0 = y_subs[0];
            sc.full_edges.clear();
            sc.partial_edges.clear();
            for &e in band_edges {
                if e.y1 > py_top && e.y0 < py_bot {
                    if e.y0 <= py_top && e.y1 >= py_bot {
                        let x0_s = e.x0 + (y_sub0 - e.y0) * e.dx_dy;
                        sc.full_edges.push((x0_s, e.dx_dy, e.dir));
                    } else {
                        sc.partial_edges.push(e);
                    }
                }
            }
            if sc.full_edges.is_empty() && sc.partial_edges.is_empty() {
                continue;
            }
            sc.row_cov.fill(0.0);

            for sr in 0..SUB_Y {
                let y = y_subs[sr];
                let dy_next = if sr + 1 < SUB_Y {
                    y_subs[sr + 1] - y
                } else {
                    0.0
                };
                sc.raw.clear();
                sc.counts.fill(0);
                let mut left_w = 0i32;

                for fe in &mut sc.full_edges {
                    let x = fe.0;
                    fe.0 = x + fe.1 * dy_next;
                    if x <= 0.0 {
                        left_w += fe.2 as i32;
                    } else if x < pw_f {
                        let b = (x as usize).min(page_w - 1);
                        sc.counts[b] += 1;
                        sc.raw.push((x, fe.2));
                    }
                }
                for &e in &sc.partial_edges {
                    if y >= e.y0 && y < e.y1 {
                        let x = e.x0 + (y - e.y0) * e.dx_dy;
                        if x <= 0.0 {
                            left_w += e.dir as i32;
                        } else if x < pw_f {
                            let b = (x as usize).min(page_w - 1);
                            sc.counts[b] += 1;
                            sc.raw.push((x, e.dir));
                        }
                    }
                }

                if sc.raw.is_empty() {
                    let inside = if even_odd {
                        (left_w & 1) != 0
                    } else {
                        left_w != 0
                    };
                    if inside {
                        for c in &mut sc.row_cov {
                            *c += INV_SUB_Y;
                        }
                    }
                    continue;
                }

                let mut sum = 0u32;
                for i in 0..page_w {
                    sc.offsets[i] = sum;
                    sc.cursors[i] = sum;
                    sum += sc.counts[i];
                }
                sc.offsets[page_w] = sum;
                if sc.buckets.len() < sum as usize {
                    sc.buckets.resize(sum as usize, (0.0, 0));
                }
                for &(x, dir) in &sc.raw {
                    let b = (x as usize).min(page_w - 1);
                    let pos = sc.cursors[b] as usize;
                    sc.buckets[pos] = (x, dir);
                    sc.cursors[b] = (pos + 1) as u32;
                }

                let mut wind = left_w;
                for px in 0..page_w {
                    let b0 = sc.offsets[px] as usize;
                    let b1 = sc.offsets[px + 1] as usize;
                    if b0 == b1 {
                        let inside = if even_odd { (wind & 1) != 0 } else { wind != 0 };
                        if inside {
                            sc.row_cov[px] += INV_SUB_Y;
                        }
                        continue;
                    }
                    let slice = &mut sc.buckets[b0..b1];
                    if slice.len() > 1 {
                        slice.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                    }
                    let mut prev_x = px as f32;
                    let x_end = (px + 1) as f32;
                    let mut cov_x = 0.0f32;
                    for &(cx, dir) in slice.iter() {
                        let inside = if even_odd { (wind & 1) != 0 } else { wind != 0 };
                        if inside && cx > prev_x {
                            cov_x += cx - prev_x;
                        }
                        wind += dir as i32;
                        prev_x = cx;
                    }
                    let inside = if even_odd { (wind & 1) != 0 } else { wind != 0 };
                    if inside && x_end > prev_x {
                        cov_x += x_end - prev_x;
                    }
                    sc.row_cov[px] += cov_x * INV_SUB_Y;
                }
            }

            let out_row = &mut band_out[ly * page_w..(ly + 1) * page_w];
            for (dst, &cov) in out_row.iter_mut().zip(sc.row_cov.iter()) {
                *dst = (cov.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
            }
        }
    };

    let make_scratch = || ScanScratch {
        raw: Vec::with_capacity(4096),
        counts: vec![0u32; page_w],
        offsets: vec![0u32; page_w + 1],
        cursors: vec![0u32; page_w],
        buckets: Vec::with_capacity(4096),
        row_cov: vec![0.0f32; page_w],
        full_edges: Vec::with_capacity(4096),
        partial_edges: Vec::with_capacity(512),
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        out.par_chunks_mut(band_bytes).enumerate().for_each_init(
            make_scratch,
            |sc, (ty, band_out)| {
                raster_band(ty, band_out, sc);
            },
        );
    }
    #[cfg(target_arch = "wasm32")]
    {
        let mut sc = make_scratch();
        for (ty, band_out) in out.chunks_mut(band_bytes).enumerate() {
            raster_band(ty, band_out, &mut sc);
        }
    }
    out
}

/// Rasterize a hyper-dense `DirectPathData` into a tight-bbox `RGBA8` alpha mask (`[a, a, a, a]`)
/// using the exact parallel 32-subrow banded analytical scanline rasterizer.
///
/// Returns `Some((bx0, by0, bw, bh, slab))` for non-empty visible coverage, or `None` when the
/// path has zero visible coverage inside `[0, page_w) x [0, page_h)`.
pub(crate) fn rasterize_direct_path_cov_rgba8(
    dp: &DirectPathData,
    page_w: usize,
    page_h: usize,
) -> Option<(u32, u32, u32, u32, pedefeitor_core::PageAlignedSlab<u8>)> {
    if page_w == 0 || page_h == 0 || dp.verbs.is_empty() {
        return None;
    }
    let page_h_f = page_h as f32;
    let tiles_y = page_h.div_ceil(TILE_SIZE).max(1);

    let mut raw_edges: Vec<ScanEdge> = Vec::with_capacity(dp.verbs.len());
    let mut push_seg = |ax: f32, ay: f32, bx: f32, by: f32| {
        if !ax.is_finite() || !ay.is_finite() || !bx.is_finite() || !by.is_finite() {
            return;
        }
        let dy = by - ay;
        if dy.abs() < 1e-6 {
            return;
        }
        let (x0, y0, x1, y1, dir) = if dy > 0.0 {
            (ax, ay, bx, by, 1i8)
        } else {
            (bx, by, ax, ay, -1i8)
        };
        if y1 <= 0.0 || y0 >= page_h_f {
            return;
        }
        raw_edges.push(ScanEdge {
            x0,
            y0,
            dx_dy: (x1 - x0) / (y1 - y0),
            y1,
            min_x: x0.min(x1),
            dir,
        });
    };

    let mut ci = 0usize;
    let mut cur = (0.0f32, 0.0f32);
    let mut start = (0.0f32, 0.0f32);
    let mut has_cur = false;
    let coords = &dp.coords;
    for &v in &dp.verbs {
        match v {
            0 if ci + 1 < coords.len() => {
                if has_cur && (cur.0 != start.0 || cur.1 != start.1) {
                    push_seg(cur.0, cur.1, start.0, start.1);
                }
                cur = (coords[ci], coords[ci + 1]);
                start = cur;
                has_cur = true;
                ci += 2;
            }
            1 if ci + 1 < coords.len() => {
                let next = (coords[ci], coords[ci + 1]);
                if has_cur {
                    push_seg(cur.0, cur.1, next.0, next.1);
                } else {
                    start = next;
                    has_cur = true;
                }
                cur = next;
                ci += 2;
            }
            2 if ci + 3 < coords.len() => {
                let p0 = cur;
                let p1 = (coords[ci], coords[ci + 1]);
                let p2 = (coords[ci + 2], coords[ci + 3]);
                ci += 4;
                if !has_cur {
                    cur = p2;
                    start = p2;
                    has_cur = true;
                    continue;
                }
                let err =
                    ((p0.0 - 2.0 * p1.0 + p2.0).abs() + (p0.1 - 2.0 * p1.1 + p2.1).abs()) * 0.25;
                let steps = (err / 0.15).sqrt().ceil().clamp(1.0, 32.0) as usize;
                let mut prev = p0;
                for s in 1..=steps {
                    let t = s as f32 / steps as f32;
                    let mt = 1.0 - t;
                    let nx = mt * mt * p0.0 + 2.0 * mt * t * p1.0 + t * t * p2.0;
                    let ny = mt * mt * p0.1 + 2.0 * mt * t * p1.1 + t * t * p2.1;
                    push_seg(prev.0, prev.1, nx, ny);
                    prev = (nx, ny);
                }
                cur = p2;
            }
            3 if ci + 5 < coords.len() => {
                let p0 = cur;
                let p1 = (coords[ci], coords[ci + 1]);
                let p2 = (coords[ci + 2], coords[ci + 3]);
                let p3 = (coords[ci + 4], coords[ci + 5]);
                ci += 6;
                if !has_cur {
                    cur = p3;
                    start = p3;
                    has_cur = true;
                    continue;
                }
                let e0 = (p0.0 - 2.0 * p1.0 + p2.0).abs() + (p0.1 - 2.0 * p1.1 + p2.1).abs();
                let e1 = (p1.0 - 2.0 * p2.0 + p3.0).abs() + (p1.1 - 2.0 * p2.1 + p3.1).abs();
                let steps = (0.75 * e0.max(e1) / 0.15).sqrt().ceil().clamp(1.0, 48.0) as usize;
                let mut prev = p0;
                for s in 1..=steps {
                    let t = s as f32 / steps as f32;
                    let mt = 1.0 - t;
                    let mt2 = mt * mt;
                    let t2 = t * t;
                    let nx = mt2 * mt * p0.0
                        + 3.0 * mt2 * t * p1.0
                        + 3.0 * mt * t2 * p2.0
                        + t2 * t * p3.0;
                    let ny = mt2 * mt * p0.1
                        + 3.0 * mt2 * t * p1.1
                        + 3.0 * mt * t2 * p2.1
                        + t2 * t * p3.1;
                    push_seg(prev.0, prev.1, nx, ny);
                    prev = (nx, ny);
                }
                cur = p3;
            }
            4 => {
                if has_cur && (cur.0 != start.0 || cur.1 != start.1) {
                    push_seg(cur.0, cur.1, start.0, start.1);
                }
                cur = start;
                has_cur = false;
            }
            _ => {}
        }
    }
    if has_cur && (cur.0 != start.0 || cur.1 != start.1) {
        push_seg(cur.0, cur.1, start.0, start.1);
    }
    if raw_edges.is_empty() {
        return None;
    }

    let mut counts = vec![0u32; tiles_y];
    for e in &raw_edges {
        let r0 = (e.y0.floor().max(0.0) as usize >> TILE_SHIFT).min(tiles_y.saturating_sub(1));
        let r1 = ((e.y1.ceil().max(0.0) as usize).saturating_sub(1) >> TILE_SHIFT)
            .min(tiles_y.saturating_sub(1));
        for c in &mut counts[r0..=r1] {
            *c += 1;
        }
    }
    let mut row_offsets = vec![0u32; tiles_y + 1];
    let mut sum = 0u32;
    for (i, &c) in counts.iter().enumerate() {
        row_offsets[i] = sum;
        sum += c;
    }
    row_offsets[tiles_y] = sum;
    let mut cursors = row_offsets[..tiles_y].to_vec();
    let mut edges = vec![
        ScanEdge {
            x0: 0.0,
            y0: 0.0,
            dx_dy: 0.0,
            y1: 0.0,
            min_x: 0.0,
            dir: 0,
        };
        sum as usize
    ];
    for e in &raw_edges {
        let r0 = (e.y0.floor().max(0.0) as usize >> TILE_SHIFT).min(tiles_y.saturating_sub(1));
        let r1 = ((e.y1.ceil().max(0.0) as usize).saturating_sub(1) >> TILE_SHIFT)
            .min(tiles_y.saturating_sub(1));
        for r in r0..=r1 {
            edges[cursors[r] as usize] = *e;
            cursors[r] += 1;
        }
    }

    let cov = rasterize_edges_banded_parallel(&edges, &row_offsets, dp.even_odd, page_w, page_h);
    let mut bx0 = page_w;
    let mut by0 = page_h;
    let mut bx1 = 0usize;
    let mut by1 = 0usize;
    for y in 0..page_h {
        let row = &cov[y * page_w..(y + 1) * page_w];
        for (x, &v) in row.iter().enumerate() {
            if v != 0 {
                if x < bx0 {
                    bx0 = x;
                }
                if x + 1 > bx1 {
                    bx1 = x + 1;
                }
                if y < by0 {
                    by0 = y;
                }
                if y + 1 > by1 {
                    by1 = y + 1;
                }
            }
        }
    }
    if bx0 >= bx1 || by0 >= by1 {
        return None;
    }
    let bw = bx1 - bx0;
    let bh = by1 - by0;
    let mut slab = pedefeitor_core::PageAlignedSlab::<u8>::zeroed(bw * bh * 4);
    let dst = slab.as_mut_slice();
    for dy in 0..bh {
        let src_row = &cov[(by0 + dy) * page_w + bx0..(by0 + dy) * page_w + bx1];
        let dst_row = &mut dst[dy * bw * 4..(dy + 1) * bw * 4];
        for (dx, &v) in src_row.iter().enumerate() {
            let a = ((v as u32 * 255 + 32767) / 65535) as u8;
            let o = dx * 4;
            dst_row[o] = a;
            dst_row[o + 1] = a;
            dst_row[o + 2] = a;
            dst_row[o + 3] = a;
        }
    }
    Some((bx0 as u32, by0 as u32, bw as u32, bh as u32, slab))
}

#[inline]
fn add_interval_cov(row: &mut [f32], x0: f32, x1: f32, weight: f32) {
    let i0 = (x0.floor() as isize).max(0) as usize;
    let i1 = (x1.ceil() as isize).min(row.len() as isize) as usize;
    if i0 >= i1 {
        return;
    }
    if i0 + 1 == i1 {
        let len = (x1.min((i0 + 1) as f32) - x0.max(i0 as f32)).max(0.0);
        row[i0] += len * weight;
        return;
    }
    // Left partial pixel
    let left_len = ((i0 + 1) as f32 - x0).clamp(0.0, 1.0);
    row[i0] += left_len * weight;
    // Full interior pixels
    for v in &mut row[i0 + 1..i1 - 1] {
        *v += weight;
    }
    // Right partial pixel
    let right_len = (x1 - (i1 - 1) as f32).clamp(0.0, 1.0);
    row[i1 - 1] += right_len * weight;
}

#[inline]
fn set_interval_bits_8(row: &mut [u64], x0: f32, x1: f32, row_shift: usize) {
    let s0 = ((x0 * 8.0 - 0.5).ceil() as isize).max(0) as usize;
    let s1 = ((x1 * 8.0 - 0.5).floor() as isize + 1).min((row.len() * 8) as isize) as usize;
    if s0 >= s1 {
        return;
    }
    let p0 = s0 >> 3;
    let p1 = (s1 - 1) >> 3;
    if p0 == p1 {
        let b0 = s0 & 7;
        let b1 = (s1 - 1) & 7;
        let mask = (((1u16 << (b1 - b0 + 1)) - 1) << b0) as u64;
        row[p0] |= mask << row_shift;
        return;
    }
    let b0 = s0 & 7;
    let first_mask = (0xFFu64 & !((1u64 << b0) - 1)) << row_shift;
    row[p0] |= first_mask;
    let full = 0xFFu64 << row_shift;
    for m in &mut row[p0 + 1..p1] {
        *m |= full;
    }
    let b1 = (s1 - 1) & 7;
    let last_mask = (((1u16 << (b1 + 1)) - 1) as u64) << row_shift;
    row[p1] |= last_mask;
}

/// Exact ISO 32000-1 §11.4 transparency group frame stored in tile-local memory.
#[derive(Clone)]
struct TileGroupLayer {
    isolated: bool,
    knockout: bool,
    smask_idx: Option<u16>,
    entry_clip_depth: usize,
    /// Straight RGB `[0..1]` + alpha `[0..1]` of the accumulated group state.
    c: [[f32; 3]; TILE_PIXELS],
    a: [f32; TILE_PIXELS],
    /// Initial group backdrop `(C_0, α_0)` (zeros when `isolated == true`).
    c0: [[f32; 3]; TILE_PIXELS],
    a0: [f32; TILE_PIXELS],
    /// Accumulated group shape `f_g` and group alpha `α_g` (for knockout & backdrop removal).
    f_g: [f32; TILE_PIXELS],
    a_g: [f32; TILE_PIXELS],
}

impl TileGroupLayer {
    fn new_root(bg_rgba: [f32; 4]) -> Self {
        let a = bg_rgba[3];
        let c = if a > 1e-6 {
            [bg_rgba[0] / a, bg_rgba[1] / a, bg_rgba[2] / a]
        } else {
            [0.0; 3]
        };
        Self {
            isolated: true,
            knockout: false,
            smask_idx: None,
            entry_clip_depth: 0,
            c: [c; TILE_PIXELS],
            a: [a; TILE_PIXELS],
            c0: [[0.0; 3]; TILE_PIXELS],
            a0: [0.0; TILE_PIXELS],
            f_g: [0.0; TILE_PIXELS],
            a_g: [0.0; TILE_PIXELS],
        }
    }

    fn reset_root(&mut self, bg_rgba: [f32; 4]) {
        let a = bg_rgba[3];
        let c = if a > 1e-6 {
            [bg_rgba[0] / a, bg_rgba[1] / a, bg_rgba[2] / a]
        } else {
            [0.0; 3]
        };
        self.isolated = true;
        self.knockout = false;
        self.smask_idx = None;
        self.entry_clip_depth = 0;
        self.c.fill(c);
        self.a.fill(a);
        self.f_g.fill(0.0);
        self.a_g.fill(0.0);
    }

    fn init_child_from_parent(
        &mut self,
        parent: &TileGroupLayer,
        isolated: bool,
        knockout: bool,
        smask_idx: Option<u16>,
        entry_clip_depth: usize,
    ) {
        self.isolated = isolated;
        self.knockout = knockout;
        self.smask_idx = smask_idx;
        self.entry_clip_depth = entry_clip_depth;
        if isolated {
            self.c0.fill([0.0; 3]);
            self.a0.fill(0.0);
            self.c.fill([0.0; 3]);
            self.a.fill(0.0);
        } else if parent.knockout {
            // ISO 32000-1 §11.4.6: non-isolated group nested inside a knockout group inherits
            // the enclosing knockout group's INITIAL backdrop `(C_0, α_0)`!
            self.c0 = parent.c0;
            self.a0 = parent.a0;
            self.c = parent.c0;
            self.a = parent.a0;
        } else {
            self.c0 = parent.c;
            self.a0 = parent.a;
            self.c = parent.c;
            self.a = parent.a;
        }
        self.f_g.fill(0.0);
        self.a_g.fill(0.0);
    }

    /// Composite one element `(cs, shape f_j, opacity q_j, blend)` at pixel `idx` using the
    /// exact ISO 32000-1 §11.4.4 (normal) or §11.4.6 (knockout) equation.
    #[inline]
    fn composite_pixel(
        &mut self,
        idx: usize,
        cs: [f32; 3],
        shape_f: f32,
        opacity_q: f32,
        mode: PdfBlendMode,
    ) {
        if shape_f <= 0.0 {
            return;
        }
        if !self.knockout {
            let alpha = shape_f * opacity_q;
            if alpha <= 0.0 {
                return;
            }
            let cb = self.c[idx];
            let ab = self.a[idx];
            let ar = ab + alpha - ab * alpha;
            if ar > 1e-6 {
                let cr = if mode == PdfBlendMode::Normal || ab <= 0.0 {
                    let k_b = (1.0 - alpha) * ab;
                    let inv = 1.0 / ar;
                    [
                        ((k_b * cb[0] + alpha * cs[0]) * inv).clamp(0.0, 1.0),
                        ((k_b * cb[1] + alpha * cs[1]) * inv).clamp(0.0, 1.0),
                        ((k_b * cb[2] + alpha * cs[2]) * inv).clamp(0.0, 1.0),
                    ]
                } else {
                    let b = pdf_blend_rgb(cb, cs, mode);
                    let k_b = (1.0 - alpha) * ab;
                    let k_s = (1.0 - ab) * alpha;
                    let k_m = ab * alpha;
                    let inv = 1.0 / ar;
                    [
                        ((k_b * cb[0] + k_s * cs[0] + k_m * b[0]) * inv).clamp(0.0, 1.0),
                        ((k_b * cb[1] + k_s * cs[1] + k_m * b[1]) * inv).clamp(0.0, 1.0),
                        ((k_b * cb[2] + k_s * cs[2] + k_m * b[2]) * inv).clamp(0.0, 1.0),
                    ]
                };
                self.c[idx] = cr;
                self.a[idx] = ar.clamp(0.0, 1.0);
            }
            self.f_g[idx] = self.f_g[idx] + shape_f - self.f_g[idx] * shape_f;
            self.a_g[idx] = self.a_g[idx] + alpha - self.a_g[idx] * alpha;
        } else {
            // Exact ISO 32000-1 §11.4.6 Knockout Group!
            let c0 = self.c0[idx];
            let a0 = self.a0[idx];
            let b = if mode == PdfBlendMode::Normal || a0 <= 0.0 {
                cs
            } else {
                pdf_blend_rgb(c0, cs, mode)
            };
            let ak = a0 + opacity_q - a0 * opacity_q;
            let k_0 = (1.0 - opacity_q) * a0;
            let k_s = (1.0 - a0) * opacity_q;
            let k_m = a0 * opacity_q;
            let pk = [
                k_0 * c0[0] + k_s * cs[0] + k_m * b[0],
                k_0 * c0[1] + k_s * cs[1] + k_m * b[1],
                k_0 * c0[2] + k_s * cs[2] + k_m * b[2],
            ];
            let keep = 1.0 - shape_f;
            let a_prev = self.a[idx];
            let c_prev = self.c[idx];
            let p_new = [
                keep * (c_prev[0] * a_prev) + shape_f * pk[0],
                keep * (c_prev[1] * a_prev) + shape_f * pk[1],
                keep * (c_prev[2] * a_prev) + shape_f * pk[2],
            ];
            let a_new = (keep * a_prev + shape_f * ak).clamp(0.0, 1.0);
            self.a[idx] = a_new;
            if a_new > 1e-6 {
                let inv = 1.0 / a_new;
                self.c[idx] = [
                    (p_new[0] * inv).clamp(0.0, 1.0),
                    (p_new[1] * inv).clamp(0.0, 1.0),
                    (p_new[2] * inv).clamp(0.0, 1.0),
                ];
            } else {
                self.c[idx] = [0.0; 3];
            }
            self.f_g[idx] = keep * self.f_g[idx] + shape_f;
            self.a_g[idx] = (keep * self.a_g[idx] + shape_f * opacity_q).clamp(0.0, 1.0);
        }
    }
}

/// Thread-local / per-worker reusable L1d tile scratch buffers (zero heap allocations per tile!).
struct TileScratch {
    groups: Vec<TileGroupLayer>,
    group_depth: usize,
    clips: Vec<[u64; TILE_PIXELS]>,
    clip_depth: usize,
    /// Non-zero when the clip mask at depth `clip_dead_depth` became all-zeros (`0` = alive).
    clip_dead_depth: usize,
    cov_buf: [f32; TILE_PIXELS],
    mask_buf: [u64; TILE_PIXELS],
    crossings: Vec<(f32, i8)>,
}

impl TileScratch {
    fn new(bg: [f32; 4]) -> Self {
        Self {
            groups: vec![TileGroupLayer::new_root(bg)],
            group_depth: 1,
            clips: Vec::new(),
            clip_depth: 0,
            clip_dead_depth: 0,
            cov_buf: [0.0; TILE_PIXELS],
            mask_buf: [0u64; TILE_PIXELS],
            crossings: Vec::with_capacity(64),
        }
    }

    #[inline]
    fn reset(&mut self, bg: [f32; 4]) {
        self.groups[0].reset_root(bg);
        self.group_depth = 1;
        self.clip_depth = 0;
        self.clip_dead_depth = 0;
    }
}

#[inline]
fn interval_cov_1d(center: f32, lo: f32, hi: f32) -> f32 {
    ((center + 0.5).min(hi) - (center - 0.5).max(lo)).max(0.0)
}

#[inline]
fn unpack_premul_rgba8(packed: u32) -> [f32; 4] {
    let [r, g, b, a] = packed.to_le_bytes();
    [
        r as f32 * (1.0 / 255.0),
        g as f32 * (1.0 / 255.0),
        b as f32 * (1.0 / 255.0),
        a as f32 * (1.0 / 255.0),
    ]
}

#[inline]
fn premul_to_straight(p: [f32; 4]) -> ([f32; 3], f32) {
    let a = p[3].clamp(0.0, 1.0);
    if a > 1e-6 {
        let inv = 1.0 / a;
        (
            [
                (p[0] * inv).clamp(0.0, 1.0),
                (p[1] * inv).clamp(0.0, 1.0),
                (p[2] * inv).clamp(0.0, 1.0),
            ],
            a,
        )
    } else {
        ([0.0; 3], 0.0)
    }
}

#[inline]
fn pdf_lum(c: [f32; 3]) -> f32 {
    0.30 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}

#[inline]
fn pdf_clip_color(mut c: [f32; 3]) -> [f32; 3] {
    let l = pdf_lum(c);
    let n = c[0].min(c[1]).min(c[2]);
    let x = c[0].max(c[1]).max(c[2]);
    if n < 0.0 {
        let den = (l - n).max(1e-5);
        for v in &mut c {
            *v = l + ((*v - l) * l) / den;
        }
    }
    if x > 1.0 {
        let den = (x - l).max(1e-5);
        for v in &mut c {
            *v = l + ((*v - l) * (1.0 - l)) / den;
        }
    }
    [
        c[0].clamp(0.0, 1.0),
        c[1].clamp(0.0, 1.0),
        c[2].clamp(0.0, 1.0),
    ]
}

#[inline]
fn pdf_set_lum(c: [f32; 3], l: f32) -> [f32; 3] {
    let d = l - pdf_lum(c);
    pdf_clip_color([c[0] + d, c[1] + d, c[2] + d])
}

#[inline]
fn pdf_sat(c: [f32; 3]) -> f32 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

#[inline]
fn pdf_set_sat(c: [f32; 3], s: f32) -> [f32; 3] {
    let mn = c[0].min(c[1]).min(c[2]);
    let mx = c[0].max(c[1]).max(c[2]);
    if mx <= mn {
        return [0.0; 3];
    }
    let scale = s / (mx - mn);
    [
        ((c[0] - mn) * scale).clamp(0.0, 1.0),
        ((c[1] - mn) * scale).clamp(0.0, 1.0),
        ((c[2] - mn) * scale).clamp(0.0, 1.0),
    ]
}

#[inline]
fn pdf_blend_chan(cb: f32, cs: f32, mode: PdfBlendMode) -> f32 {
    match mode {
        PdfBlendMode::Multiply => cb * cs,
        PdfBlendMode::Screen => cb + cs - cb * cs,
        PdfBlendMode::Overlay => {
            if cb <= 0.5 {
                2.0 * cb * cs
            } else {
                1.0 - 2.0 * (1.0 - cb) * (1.0 - cs)
            }
        }
        PdfBlendMode::Darken => cb.min(cs),
        PdfBlendMode::Lighten => cb.max(cs),
        PdfBlendMode::ColorDodge => {
            if cb <= 0.0 {
                0.0
            } else if cs >= 1.0 {
                1.0
            } else {
                (cb / (1.0 - cs).max(1e-5)).min(1.0)
            }
        }
        PdfBlendMode::ColorBurn => {
            if cb >= 1.0 {
                1.0
            } else if cs <= 0.0 {
                0.0
            } else {
                1.0 - ((1.0 - cb) / cs.max(1e-5)).min(1.0)
            }
        }
        PdfBlendMode::HardLight => {
            if cs <= 0.5 {
                2.0 * cb * cs
            } else {
                1.0 - 2.0 * (1.0 - cb) * (1.0 - cs)
            }
        }
        PdfBlendMode::SoftLight => {
            if cs <= 0.5 {
                cb - (1.0 - 2.0 * cs) * cb * (1.0 - cb)
            } else {
                let d = if cb <= 0.25 {
                    ((16.0 * cb - 12.0) * cb + 4.0) * cb
                } else {
                    cb.max(0.0).sqrt()
                };
                cb + (2.0 * cs - 1.0) * (d - cb)
            }
        }
        PdfBlendMode::Difference => (cb - cs).abs(),
        PdfBlendMode::Exclusion => cb + cs - 2.0 * cb * cs,
        _ => cs,
    }
}

#[inline]
fn pdf_blend_rgb(cb: [f32; 3], cs: [f32; 3], mode: PdfBlendMode) -> [f32; 3] {
    match mode {
        PdfBlendMode::Hue => pdf_set_lum(pdf_set_sat(cs, pdf_sat(cb)), pdf_lum(cb)),
        PdfBlendMode::Saturation => pdf_set_lum(pdf_set_sat(cb, pdf_sat(cs)), pdf_lum(cb)),
        PdfBlendMode::Color => pdf_set_lum(cs, pdf_lum(cb)),
        PdfBlendMode::Luminosity => pdf_set_lum(cb, pdf_lum(cs)),
        other => [
            pdf_blend_chan(cb[0], cs[0], other),
            pdf_blend_chan(cb[1], cs[1], other),
            pdf_blend_chan(cb[2], cs[2], other),
        ],
    }
}

#[inline]
fn eval_sdf_rect(
    page_px: [f32; 2],
    zoom: [f32; 2],
    tr: &TransformEntry,
    stroke_half_w_px: f32,
    is_stroked: bool,
) -> f32 {
    let lx = tr.m[0] * page_px[0] + tr.m[2] * page_px[1] + tr.m[4];
    let ly = tr.m[1] * page_px[0] + tr.m[3] * page_px[1] + tr.m[5];
    let sx = (tr.px_scale[0] / zoom[0].max(1e-4)).max(1e-6);
    let sy = (tr.px_scale[1] / zoom[1].max(1e-4)).max(1e-6);
    let w_out = 1.0 / sx;
    let h_out = 1.0 / sy;
    let x_out = lx * w_out;
    let y_out = ly * h_out;

    if !is_stroked {
        return (interval_cov_1d(x_out, 0.0, w_out) * interval_cov_1d(y_out, 0.0, h_out))
            .clamp(0.0, 1.0);
    }

    let z_iso = (zoom[0] * zoom[1]).max(1e-6).sqrt();
    let hw = (stroke_half_w_px * z_iso).max(0.0);
    let outer = interval_cov_1d(x_out, -hw, w_out + hw) * interval_cov_1d(y_out, -hw, h_out + hw);
    let inner = if w_out > 2.0 * hw && h_out > 2.0 * hw {
        interval_cov_1d(x_out, hw, w_out - hw) * interval_cov_1d(y_out, hw, h_out - hw)
    } else {
        0.0
    };
    (outer - inner).clamp(0.0, 1.0)
}

#[inline]
fn eval_sdf_line_capsule(
    page_px: [f32; 2],
    zoom: [f32; 2],
    tr: &TransformEntry,
    cap_style: u32,
) -> f32 {
    let z_iso = (zoom[0] * zoom[1]).max(1e-6).sqrt();
    let lx = (tr.m[0] * page_px[0] + tr.m[2] * page_px[1] + tr.m[4]) * z_iso;
    let ly = (tr.m[1] * page_px[0] + tr.m[3] * page_px[1] + tr.m[5]) * z_iso;
    let len_out = tr.px_scale[0] * z_iso;
    let hw = (tr.px_scale[1] * z_iso).max(0.0);

    match cap_style {
        0 => (interval_cov_1d(lx, 0.0, len_out) * interval_cov_1d(ly, -hw, hw)).clamp(0.0, 1.0),
        2 => {
            (interval_cov_1d(lx, -hw, len_out + hw) * interval_cov_1d(ly, -hw, hw)).clamp(0.0, 1.0)
        }
        _ => {
            if len_out < 0.05 && hw < 2.0 {
                // Exact 4×4 analytical circle area coverage for sub-2px round-cap discs.
                if lx.abs() > hw + 0.5 || ly.abs() > hw + 0.5 {
                    return 0.0;
                }
                let r2 = hw * hw;
                let mut hits = 0u32;
                const OFF: [f32; 4] = [-0.375, -0.125, 0.125, 0.375];
                for &oy in &OFF {
                    let dy = ly + oy;
                    let dy2 = dy * dy;
                    for &ox in &OFF {
                        let dx = lx + ox;
                        if dx * dx + dy2 <= r2 {
                            hits += 1;
                        }
                    }
                }
                return hits as f32 * (1.0 / 16.0);
            }
            let cx = lx.clamp(0.0, len_out);
            let d = (lx - cx).hypot(ly);
            let mut cov = (hw + 0.5 - d).clamp(0.0, 1.0);
            if hw < 0.5 {
                cov *= (2.0 * hw).clamp(0.0, 1.0);
            }
            cov
        }
    }
}

#[inline]
fn eval_shading(
    page_px: [f32; 2],
    tr: &TransformEntry,
    rec: &PaintShadingRecord,
    lut: &[ShadingColorEntry],
) -> [f32; 4] {
    let sx = tr.m[0] * page_px[0] + tr.m[2] * page_px[1] + tr.m[4];
    let sy = tr.m[1] * page_px[0] + tr.m[3] * page_px[1] + tr.m[5];
    let kind = rec.header[0];
    let offset = rec.header[1] as usize;
    let count = rec.header[2] as usize;
    let ext0 = (rec.header[3] & 1) != 0;
    let ext1 = (rec.header[3] & 2) != 0;

    let mut u = 0.0f32;
    let mut valid = false;

    if kind == paint_kind::AXIAL {
        let dx = rec.params0[2] - rec.params0[0];
        let dy = rec.params0[3] - rec.params0[1];
        let denom = dx * dx + dy * dy;
        if denom > 1e-9 {
            u = ((sx - rec.params0[0]) * dx + (sy - rec.params0[1]) * dy) / denom;
            valid = true;
        }
    } else if kind == paint_kind::RADIAL {
        let (x0, y0, r0) = (rec.params0[0], rec.params0[1], rec.params0[2]);
        let (x1, y1, r1) = (rec.params0[3], rec.params1[0], rec.params1[1]);
        let (dcx, dcy, dr) = (x1 - x0, y1 - y0, r1 - r0);
        let (dpx, dpy) = (sx - x0, sy - y0);
        let a = dcx * dcx + dcy * dcy - dr * dr;
        let b = -2.0 * (dpx * dcx + dpy * dcy + r0 * dr);
        let c = dpx * dpx + dpy * dpy - r0 * r0;
        if a.abs() < 1e-7 {
            if b.abs() > 1e-7 {
                let s = -c / b;
                if r0 + s * dr >= 0.0 {
                    u = s;
                    valid = true;
                }
            }
        } else {
            let disc = b * b - 4.0 * a * c;
            if disc >= 0.0 {
                let sq = disc.sqrt();
                let s0 = (-b - sq) / (2.0 * a);
                let s1 = (-b + sq) / (2.0 * a);
                let (lo, hi) = (s0.min(s1), s0.max(s1));
                if r0 + hi * dr >= 0.0 && (hi >= 0.0 || ext0) && (hi <= 1.0 || ext1) {
                    u = hi;
                    valid = true;
                } else if r0 + lo * dr >= 0.0 && (lo >= 0.0 || ext0) && (lo <= 1.0 || ext1) {
                    u = lo;
                    valid = true;
                }
            }
        }
    }

    if !valid || (u < 0.0 && !ext0) || (u > 1.0 && !ext1) || count == 0 {
        return rec.params2;
    }
    let f = u.clamp(0.0, 1.0) * (count - 1) as f32;
    let i0 = f.floor() as usize;
    let i1 = (i0 + 1).min(count - 1);
    let frac = f - i0 as f32;
    let c0 = lut.get(offset + i0).map(|e| e.rgba).unwrap_or([0.0; 4]);
    let c1 = lut.get(offset + i1).map(|e| e.rgba).unwrap_or([0.0; 4]);
    [
        c0[0] + (c1[0] - c0[0]) * frac,
        c0[1] + (c1[1] - c0[1]) * frac,
        c0[2] + (c1[2] - c0[2]) * frac,
        c0[3] + (c1[3] - c0[3]) * frac,
    ]
}

/// A center-tested image owns only pixels whose centers lie inside it. When
/// the next center lies outside, include the remaining texels in this pixel's
/// box. Otherwise up to half a footprint (e.g. a thin border) goes unsampled.
/// Masks integrate fractional coverage separately and keep the original box.
#[inline]
fn image_box_span(center: f32, extent: f32, step: f32, fit_edges: bool) -> (f32, f32) {
    let pos = center * extent;
    let fit = fit_edges && step > 1.0;
    let start = if fit && pos < step {
        0.0
    } else {
        (pos - 0.5 * step).max(0.0)
    };
    let end = if fit && pos + step > extent {
        extent
    } else {
        (pos + 0.5 * step).min(extent)
    };
    (start, end)
}

#[test]
fn image_boxes_partition_fractional_minified_extent() {
    // At 4 texels/pixel the two centers fall at 3 and 7. Both outer
    // texels must contribute, and no part of the interior is counted twice.
    assert_eq!(image_box_span(0.3, 10.0, 4.0, true), (0.0, 5.0));
    assert_eq!(image_box_span(0.7, 10.0, 4.0, true), (5.0, 10.0));
    assert_eq!(image_box_span(0.7, 10.0, 4.0, false), (5.0, 9.0));
    assert_eq!(image_box_span(0.5, 6.0, 4.0, true), (0.0, 6.0));
}

/// Sample an `RGBA8` image with exact area box-filter downsampling when downscaling (`footprint > 1.5`)
/// or clean nearest/bilinear lookup otherwise.
#[inline]
#[allow(clippy::too_many_arguments)]
fn sample_rgba8_image(
    sl: &[u8],
    iw: usize,
    ih: usize,
    u: f32,
    v: f32,
    du_px: f32,
    dv_px: f32,
    fit_edges: bool,
) -> [f32; 4] {
    let fw = iw as f32;
    let fh = ih as f32;
    let footprint_x = du_px * fw;
    let footprint_y = dv_px * fh;

    if footprint_x > 1.05 || footprint_y > 1.05 {
        // Exact fractional area box filter over `[fx0..fx1] x [fy0..fy1]` (clamped to <= 16x16 taps).
        let (fx0, fx1) = image_box_span(u, fw, footprint_x, fit_edges);
        let (fy0, fy1) = image_box_span(v, fh, footprint_y, fit_edges);
        let ix0 = (fx0.floor() as usize).min(iw - 1);
        let ix1 = (fx1.ceil() as usize).clamp(ix0 + 1, iw);
        let iy0 = (fy0.floor() as usize).min(ih - 1);
        let iy1 = (fy1.ceil() as usize).clamp(iy0 + 1, ih);
        let step_x = ((ix1 - ix0) / 12).max(1);
        let step_y = ((iy1 - iy0) / 12).max(1);
        let mut acc = [0.0f32; 4];
        let mut wsum = 0.0f32;
        let mut sy = iy0;
        while sy < iy1 {
            let wy = if step_y == 1 {
                ((sy + 1) as f32).min(fy1) - (sy as f32).max(fy0)
            } else {
                1.0
            };
            let row_off = sy * iw;
            let mut sx = ix0;
            while sx < ix1 {
                let wx = if step_x == 1 {
                    ((sx + 1) as f32).min(fx1) - (sx as f32).max(fx0)
                } else {
                    1.0
                };
                let w = wx * wy;
                let o = (row_off + sx) * 4;
                if o + 3 < sl.len() {
                    acc[0] += sl[o] as f32 * w;
                    acc[1] += sl[o + 1] as f32 * w;
                    acc[2] += sl[o + 2] as f32 * w;
                    acc[3] += sl[o + 3] as f32 * w;
                    wsum += w;
                }
                sx += step_x;
            }
            sy += step_y;
        }
        if wsum > 1e-6 {
            let inv = 1.0 / (wsum * 255.0);
            return [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv];
        }
    }

    let sx = ((u * fw).floor() as usize).min(iw - 1);
    let sy = ((v * fh).floor() as usize).min(ih - 1);
    let o = (sy * iw + sx) * 4;
    if o + 3 < sl.len() {
        const INV255: f32 = 1.0 / 255.0;
        [
            sl[o] as f32 * INV255,
            sl[o + 1] as f32 * INV255,
            sl[o + 2] as f32 * INV255,
            sl[o + 3] as f32 * INV255,
        ]
    } else {
        [0.0; 4]
    }
}

/// Sample a packed 1-bpp bi-level bitplane with area box filtering when downscaling.
#[inline]
#[allow(clippy::too_many_arguments)]
fn sample_bilevel_1bpp(
    sl: &[u8],
    iw: usize,
    ih: usize,
    row_stride: usize,
    black_is_1: bool,
    u: f32,
    v: f32,
    du_px: f32,
    dv_px: f32,
) -> f32 {
    let fw = iw as f32;
    let fh = ih as f32;
    let footprint_x = du_px * fw;
    let footprint_y = dv_px * fh;

    let read_ink = |sx: usize, sy: usize| -> f32 {
        let byte = sl.get(sy * row_stride + (sx >> 3)).copied().unwrap_or(0);
        let bit = (byte >> (7 - (sx & 7))) & 1;
        if (bit == 1) == black_is_1 { 1.0 } else { 0.0 }
    };

    if footprint_x > 1.05 || footprint_y > 1.05 {
        let ix0 = ((u * fw - 0.5 * footprint_x + 1e-4).floor().max(0.0) as usize).min(iw - 1);
        let ix1 = ((u * fw + 0.5 * footprint_x - 1e-4).ceil() as usize).clamp(ix0 + 1, iw);
        let iy0 = ((v * fh - 0.5 * footprint_y + 1e-4).floor().max(0.0) as usize).min(ih - 1);
        let iy1 = ((v * fh + 0.5 * footprint_y - 1e-4).ceil() as usize).clamp(iy0 + 1, ih);
        let n_cols = ix1 - ix0;
        let n_rows = iy1 - iy0;
        let step_y = if n_rows > 64 { (n_rows / 32).max(1) } else { 1 };
        let mut ones = 0u64;
        let mut total = 0u64;
        let mut sy = iy0;
        while sy < iy1 {
            let row_off = sy * row_stride;
            if row_off + row_stride <= sl.len() {
                let row = &sl[row_off..row_off + row_stride];
                let mut x = ix0;
                while x < ix1 && (x & 7) != 0 {
                    ones += ((row[x >> 3] >> (7 - (x & 7))) & 1) as u64;
                    x += 1;
                }
                let b0 = x >> 3;
                let b1 = ix1 >> 3;
                if b1 > b0 {
                    for &byte in &row[b0..b1] {
                        ones += byte.count_ones() as u64;
                    }
                    x = b1 << 3;
                }
                while x < ix1 {
                    ones += ((row[x >> 3] >> (7 - (x & 7))) & 1) as u64;
                    x += 1;
                }
                total += n_cols as u64;
            }
            sy += step_y;
        }
        if total > 0 {
            let frac_ones = ones as f32 / total as f32;
            return if black_is_1 {
                frac_ones
            } else {
                1.0 - frac_ones
            };
        }
    }
    let sx = ((u * fw).floor() as usize).min(iw - 1);
    let sy = ((v * fh).floor() as usize).min(ih - 1);
    read_ink(sx, sy)
}

/// Sample a periodic `TilingPatternData` at device pixel center `(page_x, page_y)` using exact
/// `4×4` subpixel rotated point-sampling in pattern space whenever supersampled or rotated.
#[inline]
fn sample_tiling_pattern(pat: &TilingPatternData, page_x: f64, page_y: f64) -> [f32; 4] {
    if (pat.cell_px_x < 0.5 && pat.cell_px_y < 0.5) || pat.tile_w == 0 || pat.tile_h == 0 {
        return pat.avg_rgba;
    }
    let m = pat.dev_to_pat;
    let tw = pat.tile_w as usize;
    let th = pat.tile_h as usize;
    let tw_f = tw as f64;
    let th_f = th as f64;
    let inv_xs = 1.0 / pat.x_step;
    let inv_ys = 1.0 / pat.y_step;
    let sl = pat.tile_rgba.as_slice();
    let texels_per_px_x = tw as f32 / pat.cell_px_x.max(0.5);
    let texels_per_px_y = th as f32 / pat.cell_px_y.max(0.5);
    let is_rotated = m[1].abs() > 1e-6 || m[2].abs() > 1e-6;

    if texels_per_px_x >= 14.0 || texels_per_px_y >= 14.0 {
        const OFF16: [f64; 16] = [
            -15.0 / 32.0,
            -13.0 / 32.0,
            -11.0 / 32.0,
            -9.0 / 32.0,
            -7.0 / 32.0,
            -5.0 / 32.0,
            -3.0 / 32.0,
            -1.0 / 32.0,
            1.0 / 32.0,
            3.0 / 32.0,
            5.0 / 32.0,
            7.0 / 32.0,
            9.0 / 32.0,
            11.0 / 32.0,
            13.0 / 32.0,
            15.0 / 32.0,
        ];
        let mut acc = [0.0f32; 4];
        for &oy in &OFF16 {
            let py = page_y + oy;
            let b_x = m[2] * py + m[4];
            let b_y = m[3] * py + m[5];
            for &ox in &OFF16 {
                let px = page_x + ox;
                let u = (m[0] * px + b_x).rem_euclid(pat.x_step) * inv_xs;
                let v = (m[1] * px + b_y).rem_euclid(pat.y_step) * inv_ys;
                let wx = ((u * tw_f).floor() as usize).min(tw - 1);
                let wy = (((1.0 - v) * th_f).floor() as usize).min(th - 1);
                let o = (wy * tw + wx) * 4;
                if o + 3 < sl.len() {
                    acc[0] += sl[o] as f32;
                    acc[1] += sl[o + 1] as f32;
                    acc[2] += sl[o + 2] as f32;
                    acc[3] += sl[o + 3] as f32;
                }
            }
        }
        const INV_256_255: f32 = 1.0 / (256.0 * 255.0);
        return [
            acc[0] * INV_256_255,
            acc[1] * INV_256_255,
            acc[2] * INV_256_255,
            acc[3] * INV_256_255,
        ];
    }

    if texels_per_px_x >= 10.0 || texels_per_px_y >= 10.0 {
        const OFF12: [f64; 12] = [
            -11.0 / 24.0,
            -9.0 / 24.0,
            -7.0 / 24.0,
            -5.0 / 24.0,
            -3.0 / 24.0,
            -1.0 / 24.0,
            1.0 / 24.0,
            3.0 / 24.0,
            5.0 / 24.0,
            7.0 / 24.0,
            9.0 / 24.0,
            11.0 / 24.0,
        ];
        let mut acc = [0.0f32; 4];
        for &oy in &OFF12 {
            let py = page_y + oy;
            let b_x = m[2] * py + m[4];
            let b_y = m[3] * py + m[5];
            for &ox in &OFF12 {
                let px = page_x + ox;
                let u = (m[0] * px + b_x).rem_euclid(pat.x_step) * inv_xs;
                let v = (m[1] * px + b_y).rem_euclid(pat.y_step) * inv_ys;
                let wx = ((u * tw_f).floor() as usize).min(tw - 1);
                let wy = (((1.0 - v) * th_f).floor() as usize).min(th - 1);
                let o = (wy * tw + wx) * 4;
                if o + 3 < sl.len() {
                    acc[0] += sl[o] as f32;
                    acc[1] += sl[o + 1] as f32;
                    acc[2] += sl[o + 2] as f32;
                    acc[3] += sl[o + 3] as f32;
                }
            }
        }
        const INV_144_255: f32 = 1.0 / (144.0 * 255.0);
        return [
            acc[0] * INV_144_255,
            acc[1] * INV_144_255,
            acc[2] * INV_144_255,
            acc[3] * INV_144_255,
        ];
    }

    if texels_per_px_x >= 6.0 || texels_per_px_y >= 6.0 {
        const OFF8: [f64; 8] = [
            -0.4375, -0.3125, -0.1875, -0.0625, 0.0625, 0.1875, 0.3125, 0.4375,
        ];
        let mut acc = [0.0f32; 4];
        for &oy in &OFF8 {
            let py = page_y + oy;
            let b_x = m[2] * py + m[4];
            let b_y = m[3] * py + m[5];
            for &ox in &OFF8 {
                let px = page_x + ox;
                let u = (m[0] * px + b_x).rem_euclid(pat.x_step) * inv_xs;
                let v = (m[1] * px + b_y).rem_euclid(pat.y_step) * inv_ys;
                let wx = ((u * tw_f).floor() as usize).min(tw - 1);
                let wy = (((1.0 - v) * th_f).floor() as usize).min(th - 1);
                let o = (wy * tw + wx) * 4;
                if o + 3 < sl.len() {
                    acc[0] += sl[o] as f32;
                    acc[1] += sl[o + 1] as f32;
                    acc[2] += sl[o + 2] as f32;
                    acc[3] += sl[o + 3] as f32;
                }
            }
        }
        const INV_64_255: f32 = 1.0 / (64.0 * 255.0);
        return [
            acc[0] * INV_64_255,
            acc[1] * INV_64_255,
            acc[2] * INV_64_255,
            acc[3] * INV_64_255,
        ];
    }

    if texels_per_px_x > 1.05 || texels_per_px_y > 1.05 || is_rotated {
        const OFF4: [f64; 4] = [-0.375, -0.125, 0.125, 0.375];
        let mut acc = [0.0f32; 4];
        for &oy in &OFF4 {
            let py = page_y + oy;
            let b_x = m[2] * py + m[4];
            let b_y = m[3] * py + m[5];
            for &ox in &OFF4 {
                let px = page_x + ox;
                let u = (m[0] * px + b_x).rem_euclid(pat.x_step) * inv_xs;
                let v = (m[1] * px + b_y).rem_euclid(pat.y_step) * inv_ys;
                let wx = ((u * tw_f).floor() as usize).min(tw - 1);
                let wy = (((1.0 - v) * th_f).floor() as usize).min(th - 1);
                let o = (wy * tw + wx) * 4;
                if o + 3 < sl.len() {
                    acc[0] += sl[o] as f32;
                    acc[1] += sl[o + 1] as f32;
                    acc[2] += sl[o + 2] as f32;
                    acc[3] += sl[o + 3] as f32;
                }
            }
        }
        const INV_16_255: f32 = 1.0 / (16.0 * 255.0);
        return [
            acc[0] * INV_16_255,
            acc[1] * INV_16_255,
            acc[2] * INV_16_255,
            acc[3] * INV_16_255,
        ];
    }

    let u = (m[0] * page_x + m[2] * page_y + m[4]).rem_euclid(pat.x_step) * inv_xs;
    let v = (m[1] * page_x + m[3] * page_y + m[5]).rem_euclid(pat.y_step) * inv_ys;
    let x0 = ((u * tw_f).floor() as usize).min(tw - 1);
    let y0 = (((1.0 - v) * th_f).floor() as usize).min(th - 1);
    let o = (y0 * tw + x0) * 4;
    if o + 3 < sl.len() {
        const INV255: f32 = 1.0 / 255.0;
        [
            sl[o] as f32 * INV255,
            sl[o + 1] as f32 * INV255,
            sl[o + 2] as f32 * INV255,
            sl[o + 3] as f32 * INV255,
        ]
    } else {
        [0.0; 4]
    }
}

/// Exact nearest-neighbor point lookup into an `RGBA8` slab (used for intermediate cached
/// recursive Form DAG bitmaps with `header[3] == 3` so non-linear blends avoid Jensen blur).
#[inline]
fn sample_rgba8_point(sl: &[u8], iw: usize, ih: usize, u: f32, v: f32) -> [f32; 4] {
    let sx = ((u * iw as f32).floor() as usize).min(iw - 1);
    let sy = ((v * ih as f32).floor() as usize).min(ih - 1);
    let o = (sy * iw + sx) * 4;
    if o + 3 < sl.len() {
        const INV255: f32 = 1.0 / 255.0;
        [
            sl[o] as f32 * INV255,
            sl[o + 1] as f32 * INV255,
            sl[o + 2] as f32 * INV255,
            sl[o + 3] as f32 * INV255,
        ]
    } else {
        [0.0; 4]
    }
}

/// Exact nearest-neighbor point lookup into a straight 16-bit `RGBA16` slab returning `(straight_rgb, alpha)`.
#[inline]
fn sample_rgba16_straight_point(
    sl: &[u16],
    iw: usize,
    ih: usize,
    u: f32,
    v: f32,
) -> ([f32; 3], f32) {
    let sx = ((u * iw as f32).floor() as usize).min(iw - 1);
    let sy = ((v * ih as f32).floor() as usize).min(ih - 1);
    let o = (sy * iw + sx) * 4;
    if o + 3 < sl.len() {
        const INV65535: f32 = 1.0 / 65535.0;
        (
            [
                sl[o] as f32 * INV65535,
                sl[o + 1] as f32 * INV65535,
                sl[o + 2] as f32 * INV65535,
            ],
            sl[o + 3] as f32 * INV65535,
        )
    } else {
        ([0.0; 3], 0.0)
    }
}

/// Box-filter downsample a straight 16-bit `RGBA16` slab into premultiplied `[f32; 4]`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn sample_rgba16_straight_image(
    sl: &[u16],
    iw: usize,
    ih: usize,
    u: f32,
    v: f32,
    du_px: f32,
    dv_px: f32,
    fit_edges: bool,
) -> [f32; 4] {
    let fw = iw as f32;
    let fh = ih as f32;
    let footprint_x = du_px * fw;
    let footprint_y = dv_px * fh;
    const INV65535: f32 = 1.0 / 65535.0;
    if footprint_x > 1.05 || footprint_y > 1.05 {
        let (fx0, fx1) = image_box_span(u, fw, footprint_x, fit_edges);
        let (fy0, fy1) = image_box_span(v, fh, footprint_y, fit_edges);
        let ix0 = (fx0.floor() as usize).min(iw - 1);
        let ix1 = (fx1.ceil() as usize).clamp(ix0 + 1, iw);
        let iy0 = (fy0.floor() as usize).min(ih - 1);
        let iy1 = (fy1.ceil() as usize).clamp(iy0 + 1, ih);
        let step_x = ((ix1 - ix0) / 12).max(1);
        let step_y = ((iy1 - iy0) / 12).max(1);
        let mut acc = [0.0f32; 4];
        let mut wsum = 0.0f32;
        let mut sy = iy0;
        while sy < iy1 {
            let wy = if step_y == 1 {
                ((sy + 1) as f32).min(fy1) - (sy as f32).max(fy0)
            } else {
                1.0
            };
            let row_off = sy * iw;
            let mut sx = ix0;
            while sx < ix1 {
                let wx = if step_x == 1 {
                    ((sx + 1) as f32).min(fx1) - (sx as f32).max(fx0)
                } else {
                    1.0
                };
                let w = wx * wy;
                let o = (row_off + sx) * 4;
                if o + 3 < sl.len() {
                    let a = sl[o + 3] as f32 * INV65535;
                    let wa = w * a;
                    acc[0] += sl[o] as f32 * INV65535 * wa;
                    acc[1] += sl[o + 1] as f32 * INV65535 * wa;
                    acc[2] += sl[o + 2] as f32 * INV65535 * wa;
                    acc[3] += wa;
                    wsum += w;
                }
                sx += step_x;
            }
            sy += step_y;
        }
        if wsum > 1e-6 {
            let inv = 1.0 / wsum;
            return [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv];
        }
    }
    let (cs, a) = sample_rgba16_straight_point(sl, iw, ih, u, v);
    [cs[0] * a, cs[1] * a, cs[2] * a, a]
}

/// Compute object/em-space bounding box `[min_em, max_em]` of device-space rectangle `[fx0..fx1] x [fy0..fy1]`.
#[inline]
fn map_box_to_em(inv_m: [f32; 6], fx0: f32, fy0: f32, fx1: f32, fy1: f32) -> ([f32; 2], [f32; 2]) {
    let c0 = [
        inv_m[0] * fx0 + inv_m[2] * fy0 + inv_m[4],
        inv_m[1] * fx0 + inv_m[3] * fy0 + inv_m[5],
    ];
    let c1 = [
        inv_m[0] * fx1 + inv_m[2] * fy0 + inv_m[4],
        inv_m[1] * fx1 + inv_m[3] * fy0 + inv_m[5],
    ];
    let c2 = [
        inv_m[0] * fx0 + inv_m[2] * fy1 + inv_m[4],
        inv_m[1] * fx0 + inv_m[3] * fy1 + inv_m[5],
    ];
    let c3 = [
        inv_m[0] * fx1 + inv_m[2] * fy1 + inv_m[4],
        inv_m[1] * fx1 + inv_m[3] * fy1 + inv_m[5],
    ];
    (
        [
            c0[0].min(c1[0]).min(c2[0]).min(c3[0]),
            c0[1].min(c1[1]).min(c2[1]).min(c3[1]),
        ],
        [
            c0[0].max(c1[0]).max(c2[0]).max(c3[0]),
            c0[1].max(c1[1]).max(c2[1]).max(c3[1]),
        ],
    )
}

/// Intersect an existing 8×8 subpixel mask `cur_mask` with a `SlugShape` clip at pixel `(px, py)`
/// via the single-unpack multi-column `eval_slug_pixel_mask_8x8_intersect_fast` evaluator!
#[inline]
fn eval_slug_pixel_mask_8x8_intersect(
    atlas: &SlugAtlasSnapshot,
    header_idx: u32,
    px: f32,
    py: f32,
    inv_m: [f32; 6],
    even_odd: bool,
    cur_mask: u64,
) -> u64 {
    eval_slug_pixel_mask_8x8_intersect_fast(atlas, header_idx, px, py, inv_m, even_odd, cur_mask)
}

#[inline]
fn clip_f32_root_code(y0: f32, y1: f32, y2: f32) -> u32 {
    let i0 = u32::from(y0 > 0.0);
    let i1 = u32::from(y1 > 0.0);
    let i2 = u32::from(y2 > 0.0);
    let shift = (i0 << 1) | (i1 << 2) | (i2 << 3);
    (0x2E74u32 >> shift) & 0x03
}

#[inline]
fn clip_f32_solve_quad(y0: f32, y1: f32, y2: f32) -> (f32, f32) {
    let a = y0 - 2.0 * y1 + y2;
    let b = y0 - y1;
    let c = y0;
    if a.abs() < 1e-5 {
        let t = if b.abs() > 1e-7 { c / (2.0 * b) } else { 0.0 };
        (t, t)
    } else {
        let disc = (b * b - a * c).max(0.0).sqrt();
        let inv_a = 1.0 / a;
        ((b - disc) * inv_a, (b + disc) * inv_a)
    }
}

#[inline]
fn clip_seg_hull_overlaps_box(seg: &ClipSegF32, bx0: f32, by0: f32, bx1: f32, by1: f32) -> bool {
    const EPS: f32 = 1e-3;
    let x0 = bx0 - EPS;
    let y0 = by0 - EPS;
    let x1 = bx1 + EPS;
    let y1 = by1 + EPS;
    if seg.is_line {
        let nx = seg.p2y - seg.p0y;
        let ny = -(seg.p2x - seg.p0x);
        let min_x = if nx >= 0.0 { x0 } else { x1 };
        let max_x = if nx >= 0.0 { x1 } else { x0 };
        let min_y = if ny >= 0.0 { y0 } else { y1 };
        let max_y = if ny >= 0.0 { y1 } else { y0 };
        let d_min = nx * (min_x - seg.p0x) + ny * (min_y - seg.p0y);
        let d_max = nx * (max_x - seg.p0x) + ny * (max_y - seg.p0y);
        return !(d_min > 0.0 || d_max < 0.0);
    }
    let edge_sep = |ax: f32, ay: f32, bx: f32, by: f32, tx: f32, ty: f32| -> bool {
        let nx = by - ay;
        let ny = -(bx - ax);
        let d_ref = nx * (tx - ax) + ny * (ty - ay);
        if d_ref > 1e-7 {
            let max_x = if nx >= 0.0 { x1 } else { x0 };
            let max_y = if ny >= 0.0 { y1 } else { y0 };
            nx * (max_x - ax) + ny * (max_y - ay) < 0.0
        } else if d_ref < -1e-7 {
            let min_x = if nx >= 0.0 { x0 } else { x1 };
            let min_y = if ny >= 0.0 { y0 } else { y1 };
            nx * (min_x - ax) + ny * (min_y - ay) > 0.0
        } else {
            let min_x = if nx >= 0.0 { x0 } else { x1 };
            let max_x = if nx >= 0.0 { x1 } else { x0 };
            let min_y = if ny >= 0.0 { y0 } else { y1 };
            let max_y = if ny >= 0.0 { y1 } else { y0 };
            let d_min = nx * (min_x - ax) + ny * (min_y - ay);
            let d_max = nx * (max_x - ax) + ny * (max_y - ay);
            d_min > 0.0 || d_max < 0.0
        }
    };
    !edge_sep(seg.p0x, seg.p0y, seg.p2x, seg.p2y, seg.p1x, seg.p1y)
        && !edge_sep(seg.p0x, seg.p0y, seg.p1x, seg.p1y, seg.p2x, seg.p2y)
        && !edge_sep(seg.p1x, seg.p1y, seg.p2x, seg.p2y, seg.p0x, seg.p0y)
}

/// Exact `f32` device-space convex-hull box classifier (`0` = empty, `1` = partial, `2` = full)
/// for `ClipShapeF32`: single descending-`max_x` scan, zero `f16` unpacking, zero `inv_m`!
#[inline]
fn classify_clip_f32(
    all_segs: &[ClipSegF32],
    shape: &ClipShapeF32,
    bx0: f32,
    by0: f32,
    bx1: f32,
    by1: f32,
    even_odd: bool,
) -> u8 {
    if bx1 < shape.min_x || bx0 > shape.max_x || by1 < shape.min_y || by0 > shape.max_y {
        return 0;
    }
    let s0 = shape.seg_start as usize;
    let segs = &all_segs[s0..s0 + shape.seg_len as usize];
    let cx = 0.5 * (bx0 + bx1);
    let cy = 0.5 * (by0 + by1);
    let mut wind = 0i32;

    for seg in segs {
        if seg.max_x < bx0 {
            break;
        }
        if seg.min_x <= bx1
            && seg.min_y <= by1
            && seg.max_y >= by0
            && clip_seg_hull_overlaps_box(seg, bx0, by0, bx1, by1)
        {
            return 1;
        }
        if seg.max_x >= cx && seg.min_y <= cy && seg.max_y >= cy {
            let y0 = seg.p0y - cy;
            let y1 = seg.p1y - cy;
            let y2 = seg.p2y - cy;
            let code = clip_f32_root_code(y0, y1, y2);
            if code != 0 {
                if seg.min_x > cx + 1e-3 {
                    if (code & 1) != 0 {
                        wind += 1;
                    }
                    if (code & 2) != 0 {
                        wind -= 1;
                    }
                } else if seg.is_line {
                    let dy = y0 - y2;
                    let s = if dy.abs() > 1e-7 { y0 / dy } else { 0.0 };
                    let rx = seg.p0x + s * (seg.p2x - seg.p0x);
                    if rx > cx {
                        if (code & 1) != 0 {
                            wind += 1;
                        }
                        if (code & 2) != 0 {
                            wind -= 1;
                        }
                    }
                } else {
                    let (t1, t2) = clip_f32_solve_quad(y0, y1, y2);
                    let ax = seg.p0x - 2.0 * seg.p1x + seg.p2x;
                    let bx = seg.p0x - seg.p1x;
                    if (code & 1) != 0 && ((ax * t1 - 2.0 * bx) * t1 + seg.p0x) > cx {
                        wind += 1;
                    }
                    if (code & 2) != 0 && ((ax * t2 - 2.0 * bx) * t2 + seg.p0x) > cx {
                        wind -= 1;
                    }
                }
            }
        }
    }
    let inside = if even_odd { (wind & 1) != 0 } else { wind != 0 };
    if inside { 2 } else { 0 }
}

/// Exact `f32` device-space 8×8 subpixel mask intersection for `ClipShapeF32`:
/// single pass over the 1–3 segments overlapping `[py..py+1]`, solving each curve ONCE per live
/// sub-row across all 8 sub-columns with zero `f16` quantization!
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_clip_f32_mask_8x8_intersect(
    all_segs: &[ClipSegF32],
    shape: &ClipShapeF32,
    px: f32,
    py: f32,
    inv_zx: f32,
    inv_zy: f32,
    pan: [f32; 2],
    even_odd: bool,
    cur_mask: u64,
) -> u64 {
    if cur_mask == 0 {
        return 0;
    }
    let bx0 = (px - pan[0]) * inv_zx;
    let bx1 = (px + 1.0 - pan[0]) * inv_zx;
    let by0 = (py - pan[1]) * inv_zy;
    let by1 = (py + 1.0 - pan[1]) * inv_zy;
    let x_lo = bx0.min(bx1);
    let x_hi = bx0.max(bx1);
    let y_lo = by0.min(by1);
    let y_hi = by0.max(by1);

    match classify_clip_f32(all_segs, shape, x_lo, y_lo, x_hi, y_hi, even_odd) {
        0 => return 0,
        2 => return cur_mask,
        _ => {}
    }

    let s0 = shape.seg_start as usize;
    let segs = &all_segs[s0..s0 + shape.seg_len as usize];
    let mut active: SmallVec<[&ClipSegF32; 16]> = SmallVec::new();
    for seg in segs {
        if seg.max_x < x_lo {
            break;
        }
        if seg.max_y >= y_lo && seg.min_y <= y_hi {
            active.push(seg);
        }
    }
    if active.is_empty() {
        return 0;
    }

    let dcx = 0.125 * inv_zx;
    let cx0 = (px + 0.0625 - pan[0]) * inv_zx;
    let cx_arr = [
        cx0,
        cx0 + dcx,
        cx0 + 2.0 * dcx,
        cx0 + 3.0 * dcx,
        cx0 + 4.0 * dcx,
        cx0 + 5.0 * dcx,
        cx0 + 6.0 * dcx,
        cx0 + 7.0 * dcx,
    ];
    let dcy = 0.125 * inv_zy;
    let cy0 = (py + 0.0625 - pan[1]) * inv_zy;
    let right_thresh = x_hi + 1e-3;

    let mut out = 0u64;
    for sy in 0..8usize {
        let row_mask = ((cur_mask >> (sy * 8)) & 0xFF) as u8;
        if row_mask == 0 {
            continue;
        }
        let cy = cy0 + (sy as f32) * dcy;
        let mut right_wind = 0i32;
        let mut w = [0i32; 8];
        for seg in &active {
            if cy < seg.min_y || cy > seg.max_y {
                continue;
            }
            let y0 = seg.p0y - cy;
            let y1 = seg.p1y - cy;
            let y2 = seg.p2y - cy;
            let code = clip_f32_root_code(y0, y1, y2);
            if code == 0 {
                continue;
            }
            if seg.min_x > right_thresh {
                if (code & 1) != 0 {
                    right_wind += 1;
                }
                if (code & 2) != 0 {
                    right_wind -= 1;
                }
            } else if seg.is_line {
                let dy = y0 - y2;
                let s = if dy.abs() > 1e-7 { y0 / dy } else { 0.0 };
                let rx = seg.p0x + s * (seg.p2x - seg.p0x);
                let delta = ((code & 1) as i32) - (((code >> 1) & 1) as i32);
                if delta != 0 {
                    for sx in 0..8 {
                        if rx > cx_arr[sx] {
                            w[sx] += delta;
                        }
                    }
                }
            } else {
                let (t1, t2) = clip_f32_solve_quad(y0, y1, y2);
                let ax = seg.p0x - 2.0 * seg.p1x + seg.p2x;
                let bx = seg.p0x - seg.p1x;
                if (code & 1) != 0 {
                    let rx = (ax * t1 - 2.0 * bx) * t1 + seg.p0x;
                    for sx in 0..8 {
                        if rx > cx_arr[sx] {
                            w[sx] += 1;
                        }
                    }
                }
                if (code & 2) != 0 {
                    let rx = (ax * t2 - 2.0 * bx) * t2 + seg.p0x;
                    for sx in 0..8 {
                        if rx > cx_arr[sx] {
                            w[sx] -= 1;
                        }
                    }
                }
            }
        }
        let mut row_out = 0u8;
        for (sx, &wsx) in w.iter().enumerate() {
            if (row_mask & (1u8 << sx)) != 0 {
                let tw = wsx + right_wind;
                let inside = if even_odd { (tw & 1) != 0 } else { tw != 0 };
                if inside {
                    row_out |= 1u8 << sx;
                }
            }
        }
        out |= (row_out as u64) << (sy * 8);
    }
    out
}

/// Evaluate exact 8×8 subpixel `u64` clip mask for a `SlugShape` pixel using fast `1×1` convex-hull
/// classification + 1-axis horizontal ray point tests on boundary pixels only.
#[inline]
fn eval_slug_pixel_mask_8x8(
    atlas: &SlugAtlasSnapshot,
    header_idx: u32,
    px: f32,
    py: f32,
    inv_m: [f32; 6],
    even_odd: bool,
) -> u64 {
    eval_slug_pixel_mask_8x8_intersect(atlas, header_idx, px, py, inv_m, even_odd, u64::MAX)
}

/// Compute exact floating-point scissor bounds `[bx0, by0, bx1, by1]` encoded in `bbox_q12_4`.
#[inline]
fn inst_clip_bounds(
    bbox_q12_4: [u16; 4],
    inv_sx: f32,
    inv_sy: f32,
    zoom: [f32; 2],
    pan: [f32; 2],
) -> [f32; 4] {
    [
        (bbox_q12_4[0] as f32 * inv_sx) * zoom[0] + pan[0],
        (bbox_q12_4[1] as f32 * inv_sy) * zoom[1] + pan[1],
        (bbox_q12_4[2] as f32 * inv_sx) * zoom[0] + pan[0],
        (bbox_q12_4[3] as f32 * inv_sy) * zoom[1] + pan[1],
    ]
}

/// Exact unpadded clip bounds `[bx0, by0, bx1, by1]` for a `ClipPush` instance: for `CLIP_F32`
/// uses `ClipShapeF32`'s unpadded `[min_x..max_x, min_y..max_y]` so subsequent `gs.scissor`-clipped
/// full-tile opaque `SdfRect` fills always satisfy `rx0 <= req_x0 && rx1 >= req_x1`!
#[inline]
fn clip_inst_unpadded_cb(
    page: &TransducedPage,
    inst: pedefeitor_core::PrimitiveInstance,
    inv_sx: f32,
    inv_sy: f32,
    zoom: [f32; 2],
    pan: [f32; 2],
) -> [f32; 4] {
    if (inst.flags() & prim_flags::CLIP_F32) != 0
        && let Some(cf) = page.clip_shapes_f32.get(inst.payload_a as usize)
    {
        let x0 = cf.min_x * zoom[0] + pan[0];
        let x1 = cf.max_x * zoom[0] + pan[0];
        let y0 = cf.min_y * zoom[1] + pan[1];
        let y1 = cf.max_y * zoom[1] + pan[1];
        [x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)]
    } else {
        inst_clip_bounds(inst.bbox_q12_4, inv_sx, inv_sy, zoom, pan)
    }
}

/// Compute quantized `PrimitiveInstance::bbox_q12_4` clamped to output pixel rectangle `[x0, y0, x1, y1]`.
/// Because every `emit_*` pads primitive AA bounds BEFORE intersecting with `gs.scissor`, `bbox_q12_4`
/// carries the exact post-scissor bounds (never re-expand by `±1.0` here or scissor clips bleed!).
#[inline]
fn inst_pixel_rect(
    bbox_q12_4: [u16; 4],
    inv_sx: f32,
    inv_sy: f32,
    zoom: [f32; 2],
    pan: [f32; 2],
    w: usize,
    h: usize,
) -> [usize; 4] {
    let cb = inst_clip_bounds(bbox_q12_4, inv_sx, inv_sy, zoom, pan);
    let x0 = cb[0].floor().clamp(0.0, w as f32) as usize;
    let y0 = cb[1].floor().clamp(0.0, h as f32) as usize;
    let x1 = cb[2].ceil().clamp(x0 as f32, w as f32) as usize;
    let y1 = cb[3].ceil().clamp(y0 as f32, h as f32) as usize;
    [x0, y0, x1, y1]
}

/// Zero-buffer in-register `ss × ss` supersampled point-blending compositor for root recursive
/// transparency-blend Form DAGs: supports arbitrarily nested isolated `GroupPush..GroupPop`
/// subtrees with adaptive supersampling derived from leaf texel-to-pixel density.
pub fn try_render_root_blend_dag_ss(
    page: &TransducedPage,
    out_rgba: &mut [u8],
    ss: usize,
    root_clip_quad: Option<[(f32, f32); 4]>,
) -> bool {
    try_render_blend_dag_inner(
        page,
        BlendDagOut::Rgba8Premul(out_rgba),
        ss,
        root_clip_quad,
        true,
    )
}

/// Fast `ss × ss` (e.g. `ss = 1`) point-blending `RGBA8` compositor for intermediate Form DAG
/// levels without `16×16` tile binning overhead.
pub fn try_render_blend_dag_ss_u8(
    page: &TransducedPage,
    out_rgba: &mut [u8],
    ss: usize,
    root_clip_quad: Option<[(f32, f32); 4]>,
) -> bool {
    try_render_blend_dag_inner(
        page,
        BlendDagOut::Rgba8Premul(out_rgba),
        ss,
        root_clip_quad,
        false,
    )
}

/// Straight 16-bit (`u16` `[0..=65535]`) in-register `ss × ss` point-blending compositor for
/// root recursive Form DAGs (requires >=1 non-Normal blend).
pub fn try_render_root_blend_dag_ss_u16(
    page: &TransducedPage,
    out_rgba16: &mut [u16],
    ss: usize,
    root_clip_quad: Option<[(f32, f32); 4]>,
) -> bool {
    try_render_blend_dag_inner(
        page,
        BlendDagOut::Rgba16Straight(out_rgba16),
        ss,
        root_clip_quad,
        true,
    )
}

/// Straight 16-bit (`u16` `[0..=65535]`) in-register point-blending compositor for intermediate
/// recursive Form DAG levels, preserving full 16-bit straight-color precision across deeply
/// nested transparency-blend levels without `1/alpha` quantization error.
pub fn try_render_blend_dag_ss_u16(
    page: &TransducedPage,
    out_rgba16: &mut [u16],
    ss: usize,
    root_clip_quad: Option<[(f32, f32); 4]>,
) -> bool {
    try_render_blend_dag_inner(
        page,
        BlendDagOut::Rgba16Straight(out_rgba16),
        ss,
        root_clip_quad,
        false,
    )
}

enum BlendDagOut<'a> {
    Rgba8Premul(&'a mut [u8]),
    Rgba16Straight(&'a mut [u16]),
}

fn try_render_blend_dag_inner(
    page: &TransducedPage,
    out: BlendDagOut<'_>,
    ss: usize,
    root_clip_quad: Option<[(f32, f32); 4]>,
    require_non_normal: bool,
) -> bool {
    let w = (page.viewport.viewport_size_px[0].round() as usize).max(1);
    let h = (page.viewport.viewport_size_px[1].round() as usize).max(1);
    let npix = w * h;
    let out_len_ok = match &out {
        BlendDagOut::Rgba8Premul(b) => b.len() >= npix * 4,
        BlendDagOut::Rgba16Straight(b) => b.len() >= npix * 4,
    };
    if !out_len_ok || ss == 0 {
        return false;
    }
    let instances = page.instances.as_slice();
    if instances.is_empty() || instances.len() > 2048 {
        return false;
    }
    let transforms = page.transforms.as_slice();
    let paints = page.paints.as_slice();
    let inv_sx = page.viewport.bbox_inv_scale[0];
    let inv_sy = page.viewport.bbox_inv_scale[1];

    enum LayerPixels<'a> {
        Rgba8Premul(&'a [u8]),
        Rgba16Straight(&'a [u16]),
    }

    struct Layer<'a> {
        px: LayerPixels<'a>,
        iw: usize,
        ih: usize,
        m: [f32; 6],
        bbox: [f32; 4],
        blend: PdfBlendMode,
        opacity: f32,
        smask: Option<&'a SoftMaskBuffer>,
    }

    struct IsoGroup<'a> {
        bbox: [f32; 4],
        clip_quad: Option<[(f32, f32); 4]>,
        blend: PdfBlendMode,
        opacity: f32,
        smask: Option<&'a SoftMaskBuffer>,
        children: Vec<RootNode<'a>>,
    }

    enum RootNode<'a> {
        Leaf(Layer<'a>),
        Group(IsoGroup<'a>),
    }

    impl RootNode<'_> {
        #[inline(always)]
        fn bbox(&self) -> [f32; 4] {
            match self {
                Self::Leaf(l) => l.bbox,
                Self::Group(g) => g.bbox,
            }
        }
    }

    fn parse_layer<'a>(
        page: &'a TransducedPage,
        transforms: &[TransformEntry],
        paints: &[pedefeitor_core::PaintShadingRecord],
        inv_sx: f32,
        inv_sy: f32,
        i: usize,
        inst: pedefeitor_core::PrimitiveInstance,
    ) -> Option<Layer<'a>> {
        if inst.kind() != Some(PrimKind::ImageQuad)
            || (inst.flags() & prim_flags::STROKED_OR_MASK) != 0
        {
            return None;
        }
        let mode_flag = paints
            .get(inst.paint_or_color as usize)
            .map_or(0, |r| r.header[3]);
        if mode_flag != 0 && mode_flag != 3 {
            return None;
        }
        let (iw, ih, px) = match page.images.get(inst.payload_a as usize) {
            Some(TransducedImage::Rgba8 {
                width,
                height,
                data,
                ..
            }) if *width > 0 && *height > 0 => (
                *width as usize,
                *height as usize,
                LayerPixels::Rgba8Premul(data.as_slice()),
            ),
            Some(TransducedImage::Rgba16Straight {
                width,
                height,
                data,
                ..
            }) if *width > 0 && *height > 0 => (
                *width as usize,
                *height as usize,
                LayerPixels::Rgba16Straight(data.as_slice()),
            ),
            _ => return None,
        };
        let tr = transforms
            .get(inst.inv_ctm_idx as usize)
            .copied()
            .unwrap_or(TransformEntry::IDENTITY);
        let opacity = f16::from_bits(inst.aux_f16[1]).to_f32().clamp(0.0, 1.0);
        let smask = page
            .instance_smasks
            .get(i)
            .copied()
            .filter(|&k| k != u16::MAX)
            .and_then(|k| page.soft_masks.get(k as usize))
            .map(std::sync::Arc::as_ref);
        let bbox = [
            inst.bbox_q12_4[0] as f32 * inv_sx,
            inst.bbox_q12_4[1] as f32 * inv_sy,
            inst.bbox_q12_4[2] as f32 * inv_sx,
            inst.bbox_q12_4[3] as f32 * inv_sy,
        ];
        Some(Layer {
            px,
            iw,
            ih,
            m: tr.m,
            bbox,
            blend: inst.blend_mode(),
            opacity,
            smask,
        })
    }

    fn parse_convex_quad(page: &TransducedPage, i: usize) -> Option<[(f32, f32); 4]> {
        let Some(InstanceExtra::ClipDirectPath(dp_idx)) = page.instance_extras.get(&(i as u32))
        else {
            return None;
        };
        let dp = page.direct_paths.get(*dp_idx as usize)?;
        if dp.verbs.as_slice() != [0, 1, 1, 1, 4] || dp.coords.len() != 8 {
            return None;
        }
        let mut pts = [
            (dp.coords[0], dp.coords[1]),
            (dp.coords[2], dp.coords[3]),
            (dp.coords[4], dp.coords[5]),
            (dp.coords[6], dp.coords[7]),
        ];
        let area2 = (pts[1].0 - pts[0].0) * (pts[2].1 - pts[0].1)
            - (pts[1].1 - pts[0].1) * (pts[2].0 - pts[0].0);
        if area2.abs() < 1e-6 {
            return None;
        }
        if area2 < 0.0 {
            pts.swap(1, 3);
        }
        Some(pts)
    }

    #[allow(clippy::too_many_arguments)]
    fn parse_nodes<'a>(
        page: &'a TransducedPage,
        instances: &[pedefeitor_core::PrimitiveInstance],
        transforms: &[TransformEntry],
        paints: &[pedefeitor_core::PaintShadingRecord],
        inv_sx: f32,
        inv_sy: f32,
        i: &mut usize,
        stop_at_group_pop: bool,
        depth: u8,
        any_non_normal: &mut bool,
    ) -> Option<Vec<RootNode<'a>>> {
        if depth > 4 {
            return None;
        }
        let mut out = Vec::new();
        while *i < instances.len() {
            let inst = instances[*i];
            if stop_at_group_pop && inst.kind() == Some(PrimKind::GroupPop) {
                return Some(out);
            }
            match inst.kind() {
                Some(PrimKind::ImageQuad) => {
                    let lay = parse_layer(page, transforms, paints, inv_sx, inv_sy, *i, inst)?;
                    if lay.blend != PdfBlendMode::Normal {
                        *any_non_normal = true;
                    }
                    out.push(RootNode::Leaf(lay));
                    *i += 1;
                }
                Some(PrimKind::ClipPush) | Some(PrimKind::GroupPush) => {
                    let (clip_quad, had_clip) = if inst.kind() == Some(PrimKind::ClipPush) {
                        let q = parse_convex_quad(page, *i)?;
                        *i += 1;
                        if *i >= instances.len()
                            || instances[*i].kind() != Some(PrimKind::GroupPush)
                        {
                            return None;
                        }
                        (Some(q), true)
                    } else {
                        (None, false)
                    };
                    let gp_idx = *i;
                    let gp = instances[gp_idx];
                    let (isolated, knockout, gm_smask_idx) =
                        if let Some(InstanceExtra::GroupPush(gm_idx)) =
                            page.instance_extras.get(&(gp_idx as u32))
                            && let Some(gm) = page.group_metas.get(*gm_idx as usize)
                        {
                            (gm.isolated, gm.knockout, gm.smask_idx)
                        } else {
                            let f = gp.flags();
                            (
                                (f & prim_flags::ISOLATED_GROUP) != 0,
                                (f & prim_flags::KNOCKOUT_GROUP) != 0,
                                None,
                            )
                        };
                    if !isolated || knockout {
                        return None;
                    }
                    let g_bbox = [
                        gp.bbox_q12_4[0] as f32 * inv_sx,
                        gp.bbox_q12_4[1] as f32 * inv_sy,
                        gp.bbox_q12_4[2] as f32 * inv_sx,
                        gp.bbox_q12_4[3] as f32 * inv_sy,
                    ];
                    *i += 1;
                    let children = parse_nodes(
                        page,
                        instances,
                        transforms,
                        paints,
                        inv_sx,
                        inv_sy,
                        i,
                        true,
                        depth + 1,
                        any_non_normal,
                    )?;
                    if *i >= instances.len() || instances[*i].kind() != Some(PrimKind::GroupPop) {
                        return None;
                    }
                    let pop_idx = *i;
                    let pop = instances[pop_idx];
                    let pop_blend = pop.blend_mode();
                    if pop_blend != PdfBlendMode::Normal {
                        *any_non_normal = true;
                    }
                    let pop_opacity = f16::from_bits(pop.aux_f16[1]).to_f32().clamp(0.0, 1.0);
                    let pop_smask_idx = if let Some(InstanceExtra::GroupPop(gm_idx)) =
                        page.instance_extras.get(&(pop_idx as u32))
                    {
                        page.group_metas
                            .get(*gm_idx as usize)
                            .and_then(|gm| gm.smask_idx)
                    } else {
                        gm_smask_idx
                    };
                    let smask = pop_smask_idx
                        .and_then(|k| page.soft_masks.get(k as usize))
                        .map(std::sync::Arc::as_ref);
                    *i += 1;
                    if had_clip {
                        if *i >= instances.len() || instances[*i].kind() != Some(PrimKind::ClipPop)
                        {
                            return None;
                        }
                        *i += 1;
                    }
                    if !children.is_empty() {
                        out.push(RootNode::Group(IsoGroup {
                            bbox: g_bbox,
                            clip_quad,
                            blend: pop_blend,
                            opacity: pop_opacity,
                            smask,
                            children,
                        }));
                    }
                }
                _ => return None,
            }
        }
        if stop_at_group_pop {
            return None;
        }
        Some(out)
    }

    let mut any_non_normal = false;
    let mut cursor = 0usize;
    let Some(nodes) = parse_nodes(
        page,
        instances,
        transforms,
        paints,
        inv_sx,
        inv_sy,
        &mut cursor,
        false,
        0,
        &mut any_non_normal,
    ) else {
        return false;
    };
    if nodes.is_empty() || (require_non_normal && !any_non_normal) {
        return false;
    }

    #[inline(always)]
    fn blend_into(cb: &mut [f32; 3], ab: &mut f32, cs: [f32; 3], alpha: f32, blend: PdfBlendMode) {
        if alpha <= 1e-6 {
            return;
        }
        let ab_v = *ab;
        let ar = ab_v + alpha - ab_v * alpha;
        if ar > 1e-6 {
            let inv_ar = 1.0 / ar;
            if blend == PdfBlendMode::Normal || ab_v <= 1e-6 {
                let k_b = (1.0 - alpha) * ab_v;
                *cb = [
                    ((k_b * cb[0] + alpha * cs[0]) * inv_ar).clamp(0.0, 1.0),
                    ((k_b * cb[1] + alpha * cs[1]) * inv_ar).clamp(0.0, 1.0),
                    ((k_b * cb[2] + alpha * cs[2]) * inv_ar).clamp(0.0, 1.0),
                ];
            } else {
                let b = pdf_blend_rgb(*cb, cs, blend);
                let k_b = (1.0 - alpha) * ab_v;
                let k_s = (1.0 - ab_v) * alpha;
                let k_m = ab_v * alpha;
                *cb = [
                    ((k_b * cb[0] + k_s * cs[0] + k_m * b[0]) * inv_ar).clamp(0.0, 1.0),
                    ((k_b * cb[1] + k_s * cs[1] + k_m * b[1]) * inv_ar).clamp(0.0, 1.0),
                    ((k_b * cb[2] + k_s * cs[2] + k_m * b[2]) * inv_ar).clamp(0.0, 1.0),
                ];
            }
            *ab = ar;
        }
    }

    #[inline(always)]
    fn point_in_quad(q: [(f32, f32); 4], x: f32, y: f32) -> bool {
        let c0 = (q[1].0 - q[0].0) * (y - q[0].1) - (q[1].1 - q[0].1) * (x - q[0].0);
        let c1 = (q[2].0 - q[1].0) * (y - q[1].1) - (q[2].1 - q[1].1) * (x - q[1].0);
        let c2 = (q[3].0 - q[2].0) * (y - q[2].1) - (q[3].1 - q[2].1) * (x - q[2].0);
        let c3 = (q[0].0 - q[3].0) * (y - q[3].1) - (q[0].1 - q[3].1) * (x - q[3].0);
        c0 >= 0.0 && c1 >= 0.0 && c2 >= 0.0 && c3 >= 0.0
    }

    #[inline(always)]
    fn eval_layer(
        lay: &Layer<'_>,
        x: f32,
        y: f32,
        xi: i32,
        yi: i32,
        cb: &mut [f32; 3],
        ab: &mut f32,
    ) {
        if x < lay.bbox[0] || x >= lay.bbox[2] || y < lay.bbox[1] || y >= lay.bbox[3] {
            return;
        }
        let u = lay.m[0] * x + lay.m[2] * y + lay.m[4];
        let ly_u = lay.m[1] * x + lay.m[3] * y + lay.m[5];
        let v = 1.0 - ly_u;
        if u < 0.0 || u >= 1.0 || v < 0.0 || v >= 1.0 {
            return;
        }
        let (cs, sa) = match lay.px {
            LayerPixels::Rgba8Premul(sl) => {
                let p = sample_rgba8_point(sl, lay.iw, lay.ih, u, v);
                let sa = p[3];
                if sa <= 1e-6 {
                    return;
                }
                let inv_sa = 1.0 / sa;
                (
                    [
                        (p[0] * inv_sa).clamp(0.0, 1.0),
                        (p[1] * inv_sa).clamp(0.0, 1.0),
                        (p[2] * inv_sa).clamp(0.0, 1.0),
                    ],
                    sa,
                )
            }
            LayerPixels::Rgba16Straight(sl) => {
                let (cs, sa) = sample_rgba16_straight_point(sl, lay.iw, lay.ih, u, v);
                if sa <= 1e-6 {
                    return;
                }
                (cs, sa)
            }
        };
        let sm = lay.smask.map_or(1.0, |m| m.sample(xi, yi));
        blend_into(cb, ab, cs, sa * lay.opacity * sm, lay.blend);
    }

    /// Compact per-pixel pre-pruned subtree plan (eliminates scanning non-overlapping child
    /// bboxes inside the inner supersampling loop).
    struct PrunedNode {
        idx: u16,
        /// Start index and count in `pruned_children` (`0` for leaves).
        child_start: u16,
        child_len: u16,
    }

    fn build_pruned_level(
        nodes: &[RootNode<'_>],
        px_f: f32,
        py_f: f32,
        px1_f: f32,
        py1_f: f32,
        pool: &mut SmallVec<[PrunedNode; 64]>,
    ) -> (u16, u16) {
        let start = pool.len() as u16;
        // Reserve contiguous slots for matching nodes at this level first, then fill children!
        let mut count = 0u16;
        for (ni, node) in nodes.iter().enumerate() {
            let bb = node.bbox();
            if px1_f > bb[0] && px_f < bb[2] && py1_f > bb[1] && py_f < bb[3] {
                pool.push(PrunedNode {
                    idx: ni as u16,
                    child_start: 0,
                    child_len: 0,
                });
                count += 1;
            }
        }
        for k in 0..count as usize {
            let slot = start as usize + k;
            let ni = pool[slot].idx as usize;
            if let RootNode::Group(grp) = &nodes[ni] {
                let (cs, cl) = build_pruned_level(&grp.children, px_f, py_f, px1_f, py1_f, pool);
                pool[slot].child_start = cs;
                pool[slot].child_len = cl;
            }
        }
        (start, count)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eval_pruned_slice(
        nodes: &[RootNode<'_>],
        pool: &[PrunedNode],
        start: u16,
        len: u16,
        x: f32,
        y: f32,
        xi: i32,
        yi: i32,
        cb: &mut [f32; 3],
        ab: &mut f32,
    ) {
        let s0 = start as usize;
        let s1 = s0 + len as usize;
        for pn in &pool[s0..s1] {
            match &nodes[pn.idx as usize] {
                RootNode::Leaf(lay) => eval_layer(lay, x, y, xi, yi, cb, ab),
                RootNode::Group(grp) => {
                    if pn.child_len == 0
                        || x < grp.bbox[0]
                        || x >= grp.bbox[2]
                        || y < grp.bbox[1]
                        || y >= grp.bbox[3]
                    {
                        continue;
                    }
                    if let Some(q) = grp.clip_quad
                        && !point_in_quad(q, x, y)
                    {
                        continue;
                    }
                    let mut gcb = [0.0f32; 3];
                    let mut gab = 0.0f32;
                    eval_pruned_slice(
                        &grp.children,
                        pool,
                        pn.child_start,
                        pn.child_len,
                        x,
                        y,
                        xi,
                        yi,
                        &mut gcb,
                        &mut gab,
                    );
                    if gab > 1e-6 {
                        let sm = grp.smask.map_or(1.0, |m| m.sample(xi, yi));
                        blend_into(cb, ab, gcb, gab * grp.opacity * sm, grp.blend);
                    }
                }
            }
        }
    }

    fn max_leaf_texel_density(nodes: &[RootNode<'_>]) -> f32 {
        let mut max_d = 1.0f32;
        for n in nodes {
            match n {
                RootNode::Leaf(l) => {
                    let fw = l.iw as f32;
                    let fh = l.ih as f32;
                    let tx = (l.m[0] * fw).hypot(l.m[2] * fw);
                    let ty = (l.m[1] * fh).hypot(l.m[3] * fh);
                    max_d = max_d.max(tx.max(ty));
                }
                RootNode::Group(g) => {
                    max_d = max_d.max(max_leaf_texel_density(&g.children));
                }
            }
        }
        max_d
    }
    let eff_ss = if ss <= 1 {
        1
    } else {
        (max_leaf_texel_density(&nodes).ceil() as usize).clamp(4, ss)
    };
    let inv_ss = 1.0 / eff_ss as f32;
    let inv_n = 1.0 / (eff_ss * eff_ss) as f32;
    let row_elems = w * 4;

    let eval_pixel_sample =
        |pool: &[PrunedNode], root_len: u16, x: f32, y: f32| -> ([f32; 3], f32) {
            if let Some(rq) = root_clip_quad
                && !point_in_quad(rq, x, y)
            {
                return ([0.0; 3], 0.0);
            }
            let xi = x.floor() as i32;
            let yi = y.floor() as i32;
            let mut cb = [0.0f32; 3];
            let mut ab = 0.0f32;
            eval_pruned_slice(&nodes, pool, 0, root_len, x, y, xi, yi, &mut cb, &mut ab);
            (cb, ab)
        };

    match out {
        BlendDagOut::Rgba8Premul(out_rgba) => {
            let render_row = |py: usize, dst_row: &mut [u8]| {
                let py_f = py as f32;
                let py1_f = py_f + 1.0;
                let mut pool: SmallVec<[PrunedNode; 64]> = SmallVec::new();
                for px in 0..w {
                    let px_f = px as f32;
                    let px1_f = px_f + 1.0;
                    pool.clear();
                    let (_, root_len) =
                        build_pruned_level(&nodes, px_f, py_f, px1_f, py1_f, &mut pool);
                    if root_len == 0 {
                        let d = px * 4;
                        dst_row[d..d + 4].copy_from_slice(&[0, 0, 0, 0]);
                        continue;
                    }
                    if eff_ss == 1 {
                        let (cb, ab) = eval_pixel_sample(&pool, root_len, px_f + 0.5, py_f + 0.5);
                        let d = px * 4;
                        dst_row[d] = ((cb[0] * ab).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        dst_row[d + 1] = ((cb[1] * ab).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        dst_row[d + 2] = ((cb[2] * ab).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        dst_row[d + 3] = (ab.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        continue;
                    }
                    let mut acc_r = 0.0f32;
                    let mut acc_g = 0.0f32;
                    let mut acc_b = 0.0f32;
                    let mut acc_a = 0.0f32;
                    for sy in 0..eff_ss {
                        let y = py_f + (sy as f32 + 0.5) * inv_ss;
                        for sx in 0..eff_ss {
                            let x = px_f + (sx as f32 + 0.5) * inv_ss;
                            let (cb, ab) = eval_pixel_sample(&pool, root_len, x, y);
                            acc_r += cb[0] * ab;
                            acc_g += cb[1] * ab;
                            acc_b += cb[2] * ab;
                            acc_a += ab;
                        }
                    }
                    let d = px * 4;
                    dst_row[d] = ((acc_r * inv_n).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    dst_row[d + 1] = ((acc_g * inv_n).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    dst_row[d + 2] = ((acc_b * inv_n).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    dst_row[d + 3] = ((acc_a * inv_n).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                }
            };
            #[cfg(not(target_arch = "wasm32"))]
            {
                out_rgba[..npix * 4]
                    .par_chunks_exact_mut(row_elems)
                    .enumerate()
                    .for_each(|(py, dst_row)| render_row(py, dst_row));
            }
            #[cfg(target_arch = "wasm32")]
            {
                for (py, dst_row) in out_rgba[..npix * 4].chunks_exact_mut(row_elems).enumerate() {
                    render_row(py, dst_row);
                }
            }
        }
        BlendDagOut::Rgba16Straight(out_rgba16) => {
            let render_row = |py: usize, dst_row: &mut [u16]| {
                let py_f = py as f32;
                let py1_f = py_f + 1.0;
                let mut pool: SmallVec<[PrunedNode; 64]> = SmallVec::new();
                for px in 0..w {
                    let px_f = px as f32;
                    let px1_f = px_f + 1.0;
                    pool.clear();
                    let (_, root_len) =
                        build_pruned_level(&nodes, px_f, py_f, px1_f, py1_f, &mut pool);
                    if root_len == 0 {
                        let d = px * 4;
                        dst_row[d..d + 4].copy_from_slice(&[0, 0, 0, 0]);
                        continue;
                    }
                    let (cs, a) = if eff_ss == 1 {
                        eval_pixel_sample(&pool, root_len, px_f + 0.5, py_f + 0.5)
                    } else {
                        let mut acc_r = 0.0f32;
                        let mut acc_g = 0.0f32;
                        let mut acc_b = 0.0f32;
                        let mut acc_a = 0.0f32;
                        for sy in 0..eff_ss {
                            let y = py_f + (sy as f32 + 0.5) * inv_ss;
                            for sx in 0..eff_ss {
                                let x = px_f + (sx as f32 + 0.5) * inv_ss;
                                let (cb, ab) = eval_pixel_sample(&pool, root_len, x, y);
                                acc_r += cb[0] * ab;
                                acc_g += cb[1] * ab;
                                acc_b += cb[2] * ab;
                                acc_a += ab;
                            }
                        }
                        let a_avg = acc_a * inv_n;
                        if a_avg > 1e-6 {
                            let inv_a = inv_n / a_avg;
                            ([acc_r * inv_a, acc_g * inv_a, acc_b * inv_a], a_avg)
                        } else {
                            ([0.0; 3], 0.0)
                        }
                    };
                    let d = px * 4;
                    dst_row[d] = (cs[0].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                    dst_row[d + 1] = (cs[1].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                    dst_row[d + 2] = (cs[2].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                    dst_row[d + 3] = (a.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                }
            };
            #[cfg(not(target_arch = "wasm32"))]
            {
                out_rgba16[..npix * 4]
                    .par_chunks_exact_mut(row_elems)
                    .enumerate()
                    .for_each(|(py, dst_row)| render_row(py, dst_row));
            }
            #[cfg(target_arch = "wasm32")]
            {
                for (py, dst_row) in out_rgba16[..npix * 4]
                    .chunks_exact_mut(row_elems)
                    .enumerate()
                {
                    render_row(py, dst_row);
                }
            }
        }
    }
    true
}

/// Render a v2 `TransducedPage` + `SlugAtlasSnapshot` directly into straight 16-bit `RGBA16`
/// (`w * h * 4` `u16`s, `0..=65535`) for transparent Form DAG leaves.
#[profiling::function]
pub fn render_transduced_page_cpu_u16(
    page: &TransducedPage,
    atlas: &SlugAtlasSnapshot,
    out_rgba16: &mut [u16],
) {
    let w = (page.viewport.viewport_size_px[0].round() as usize).max(1);
    let h = (page.viewport.viewport_size_px[1].round() as usize).max(1);
    let npix = w * h;
    if out_rgba16.len() < npix * 4 {
        return;
    }
    let instances = page.instances.as_slice();
    if instances.is_empty() {
        out_rgba16[..npix * 4].fill(0);
        return;
    }

    let tiles_x = w.div_ceil(TILE_SIZE);
    let tiles_y = h.div_ceil(TILE_SIZE);
    let total_tiles = tiles_x * tiles_y;
    let inv_sx = page.viewport.bbox_inv_scale[0];
    let inv_sy = page.viewport.bbox_inv_scale[1];
    let zoom = [page.viewport.zoom_pan[0], page.viewport.zoom_pan[1]];
    let pan = [page.viewport.zoom_pan[2], page.viewport.zoom_pan[3]];

    let mut dp_is_clip = vec![false; page.direct_paths.len()];
    for ex in page.instance_extras.values() {
        if let InstanceExtra::ClipDirectPath(dp_i) = ex
            && let Some(slot) = dp_is_clip.get_mut(*dp_i as usize)
        {
            *slot = true;
        }
    }
    let unit_view = (zoom[0] - 1.0).abs() < 1e-4
        && (zoom[1] - 1.0).abs() < 1e-4
        && pan[0].abs() < 1e-4
        && pan[1].abs() < 1e-4;
    let prepared_dps: Vec<PreparedDirectPath> = page
        .direct_paths
        .iter()
        .enumerate()
        .map(|(i, dp)| {
            PreparedDirectPath::build(dp, tiles_y, w, h, dp_is_clip[i], unit_view, zoom, pan)
        })
        .collect();

    let mut inst_tile_rects: Vec<[u16; 4]> = Vec::with_capacity(instances.len());
    let mut clip_rect_stack: SmallVec<[[usize; 4]; 16]> = SmallVec::new();
    let mut group_rect_stack: SmallVec<[[usize; 4]; 16]> = SmallVec::new();
    let mut tile_counts = vec![0u32; total_tiles];
    for inst in instances {
        let Some(kind) = inst.kind() else {
            inst_tile_rects.push([0, 0, 0, 0]);
            continue;
        };
        let rect = match kind {
            PrimKind::ClipPush => {
                let pr = inst_pixel_rect(inst.bbox_q12_4, inv_sx, inv_sy, zoom, pan, w, h);
                let mut tr = [
                    pr[0] >> TILE_SHIFT,
                    pr[1] >> TILE_SHIFT,
                    pr[2].div_ceil(TILE_SIZE).min(tiles_x),
                    pr[3].div_ceil(TILE_SIZE).min(tiles_y),
                ];
                if let Some(&parent) = clip_rect_stack.last() {
                    tr = [
                        tr[0].max(parent[0]),
                        tr[1].max(parent[1]),
                        tr[2].min(parent[2]),
                        tr[3].min(parent[3]),
                    ];
                }
                if tr[2] < tr[0] {
                    tr[2] = tr[0];
                }
                if tr[3] < tr[1] {
                    tr[3] = tr[1];
                }
                clip_rect_stack.push(tr);
                tr
            }
            PrimKind::ClipPop => clip_rect_stack.pop().unwrap_or([0, 0, 0, 0]),
            PrimKind::GroupPush => {
                let pr = inst_pixel_rect(inst.bbox_q12_4, inv_sx, inv_sy, zoom, pan, w, h);
                let mut tr = [
                    pr[0] >> TILE_SHIFT,
                    pr[1] >> TILE_SHIFT,
                    pr[2].div_ceil(TILE_SIZE).min(tiles_x),
                    pr[3].div_ceil(TILE_SIZE).min(tiles_y),
                ];
                if let Some(&parent) = group_rect_stack.last() {
                    tr = [
                        tr[0].max(parent[0]),
                        tr[1].max(parent[1]),
                        tr[2].min(parent[2]),
                        tr[3].min(parent[3]),
                    ];
                }
                if tr[2] < tr[0] {
                    tr[2] = tr[0];
                }
                if tr[3] < tr[1] {
                    tr[3] = tr[1];
                }
                group_rect_stack.push(tr);
                tr
            }
            PrimKind::GroupPop => group_rect_stack.pop().unwrap_or([0, 0, 0, 0]),
            _ => {
                let pr = inst_pixel_rect(inst.bbox_q12_4, inv_sx, inv_sy, zoom, pan, w, h);
                let mut tr = [
                    pr[0] >> TILE_SHIFT,
                    pr[1] >> TILE_SHIFT,
                    pr[2].div_ceil(TILE_SIZE).min(tiles_x),
                    pr[3].div_ceil(TILE_SIZE).min(tiles_y),
                ];
                if let Some(&cr) = clip_rect_stack.last() {
                    tr = [
                        tr[0].max(cr[0]),
                        tr[1].max(cr[1]),
                        tr[2].min(cr[2]),
                        tr[3].min(cr[3]),
                    ];
                }
                if let Some(&gr) = group_rect_stack.last() {
                    tr = [
                        tr[0].max(gr[0]),
                        tr[1].max(gr[1]),
                        tr[2].min(gr[2]),
                        tr[3].min(gr[3]),
                    ];
                }
                if tr[2] < tr[0] {
                    tr[2] = tr[0];
                }
                if tr[3] < tr[1] {
                    tr[3] = tr[1];
                }
                tr
            }
        };
        inst_tile_rects.push([
            rect[0] as u16,
            rect[1] as u16,
            rect[2] as u16,
            rect[3] as u16,
        ]);
        for ty in rect[1]..rect[3] {
            let row_off = ty * tiles_x;
            for tx in rect[0]..rect[2] {
                tile_counts[row_off + tx] += 1;
            }
        }
    }

    let mut tile_offsets = vec![0u32; total_tiles + 1];
    let mut total_binned = 0u32;
    for (i, &c) in tile_counts.iter().enumerate() {
        tile_offsets[i] = total_binned;
        total_binned += c;
    }
    tile_offsets[total_tiles] = total_binned;
    let mut tile_cursors = tile_offsets[..total_tiles].to_vec();
    let mut tile_ops = vec![0u32; total_binned as usize];
    for (inst_idx, r) in inst_tile_rects.iter().enumerate() {
        let idx_u32 = inst_idx as u32;
        for ty in (r[1] as usize)..(r[3] as usize) {
            let row_off = ty * tiles_x;
            for tx in (r[0] as usize)..(r[2] as usize) {
                let tid = row_off + tx;
                let pos = tile_cursors[tid] as usize;
                tile_ops[pos] = idx_u32;
                tile_cursors[tid] = (pos + 1) as u32;
            }
        }
    }

    let row_stride_elems = w * 4;
    let render_tile_row = |ty: usize, band_rgba16: &mut [u16], scratch: &mut TileScratch| {
        let y0 = ty << TILE_SHIFT;
        let tile_h = (h - y0).min(TILE_SIZE);
        for tx in 0..tiles_x {
            let x0 = tx << TILE_SHIFT;
            let tile_w = (w - x0).min(TILE_SIZE);
            let tid = ty * tiles_x + tx;
            let o0 = tile_offsets[tid] as usize;
            let o1 = tile_offsets[tid + 1] as usize;
            if o0 == o1 {
                for ly in 0..tile_h {
                    let row = &mut band_rgba16
                        [ly * row_stride_elems + x0 * 4..ly * row_stride_elems + (x0 + tile_w) * 4];
                    row.fill(0);
                }
                continue;
            }
            eval_single_tile(
                page,
                atlas,
                &prepared_dps,
                None,
                &[],
                &[],
                &tile_ops[o0..o1],
                tx,
                ty,
                x0,
                y0,
                tile_w,
                tile_h,
                w,
                h,
                inv_sx,
                inv_sy,
                [0.0; 4],
                zoom,
                pan,
                scratch,
            );
            let root = &scratch.groups[0];
            for ly in 0..tile_h {
                let src_base = ly * TILE_SIZE;
                let row = &mut band_rgba16
                    [ly * row_stride_elems + x0 * 4..ly * row_stride_elems + (x0 + tile_w) * 4];
                for (lx, dst_px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let idx = src_base + lx;
                    let a = root.a[idx].clamp(0.0, 1.0);
                    let c = root.c[idx];
                    dst_px[0] = (c[0].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                    dst_px[1] = (c[1].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                    dst_px[2] = (c[2].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                    dst_px[3] = (a * 65535.0 + 0.5) as u16;
                }
            }
        }
    };

    let strip_elems = TILE_SIZE * row_stride_elems;
    #[cfg(not(target_arch = "wasm32"))]
    if total_tiles >= 64 && (total_binned >= 64 || npix >= 256 * 256) {
        out_rgba16[..npix * 4]
            .par_chunks_mut(strip_elems)
            .enumerate()
            .for_each_init(
                || TileScratch::new([0.0; 4]),
                |scratch, (ty, band_rgba16)| {
                    render_tile_row(ty, band_rgba16, scratch);
                },
            );
        return;
    }
    let mut scratch = TileScratch::new([0.0; 4]);
    for (ty, band_rgba16) in out_rgba16[..npix * 4].chunks_mut(strip_elems).enumerate() {
        render_tile_row(ty, band_rgba16, &mut scratch);
    }
}

/// Render a v2 `TransducedPage` + `SlugAtlasSnapshot` into premultiplied `RGBA8` (`w * h * 4` bytes)
/// using our multi-threaded L1d `16×16` macro-tile analytical CPU compositor.
/// Per-page quantized `u8` alpha mask cache for repeated axis-aligned `SlugShape` glyphs
/// (`<= 240×240 px`, `>= 2` occurrences). Rasterizes each unique `(shape, scale, subpx phase)`
/// once in parallel using `4×4` `classify_slug_box` acceleration + `eval_slug_coverage_rgss`,
/// then stamps O(1) inside `eval_single_tile`.
struct GlyphMaskEntry {
    rel_x0: i32,
    rel_y0: i32,
    w: u16,
    h: u16,
    data_off: u32,
}

#[derive(Copy, Clone)]
struct InstMaskRef {
    mask_idx: u32,
    ix0: i32,
    iy0: i32,
}

impl InstMaskRef {
    const NONE: Self = Self {
        mask_idx: u32::MAX,
        ix0: 0,
        iy0: 0,
    };
}

struct GlyphMaskCache {
    entries: Vec<GlyphMaskEntry>,
    alpha: Vec<u8>,
    inst_map: Vec<InstMaskRef>,
}

#[inline]
fn quantize_f32_12(v: f32) -> u32 {
    if !v.is_finite() || v == 0.0 {
        return 0;
    }
    let b = v.to_bits();
    b.wrapping_add(1 << 10) & !0x7FFu32
}

/// Evaluate `[min_em, max_em]` for a screen box `[sx0..sx1] × [sy0..sy1]` under `inv_m`.
#[inline]
fn screen_box_to_em(
    inv_m: [f32; 6],
    sx0: f32,
    sy0: f32,
    sx1: f32,
    sy1: f32,
) -> ([f32; 2], [f32; 2]) {
    let e00x = inv_m[0] * sx0 + inv_m[2] * sy0 + inv_m[4];
    let e00y = inv_m[1] * sx0 + inv_m[3] * sy0 + inv_m[5];
    let e10x = inv_m[0] * sx1 + inv_m[2] * sy0 + inv_m[4];
    let e10y = inv_m[1] * sx1 + inv_m[3] * sy0 + inv_m[5];
    let e01x = inv_m[0] * sx0 + inv_m[2] * sy1 + inv_m[4];
    let e01y = inv_m[1] * sx0 + inv_m[3] * sy1 + inv_m[5];
    let e11x = inv_m[0] * sx1 + inv_m[2] * sy1 + inv_m[4];
    let e11y = inv_m[1] * sx1 + inv_m[3] * sy1 + inv_m[5];
    let min_x = e00x.min(e10x).min(e01x).min(e11x);
    let max_x = e00x.max(e10x).max(e01x).max(e11x);
    let min_y = e00y.min(e10y).min(e01y).min(e11y);
    let max_y = e00y.max(e10y).max(e01y).max(e11y);
    ([min_x, min_y], [max_x, max_y])
}

/// Build per-page `GlyphMaskCache` for repeated axis-aligned `SlugShape` glyphs (`count >= 2`).
fn build_page_glyph_mask_cache(
    page: &TransducedPage,
    atlas: &SlugAtlasSnapshot,
    start_inst: usize,
    zoom: [f32; 2],
    pan: [f32; 2],
) -> Option<GlyphMaskCache> {
    let instances = page.instances.as_slice();
    if instances.len().saturating_sub(start_inst) < 16 || atlas.headers.is_empty() {
        return None;
    }
    let transforms = page.transforms.as_slice();
    let headers = atlas.headers.as_slice();
    let inv_zx = 1.0 / zoom[0].max(1e-4);
    let inv_zy = 1.0 / zoom[1].max(1e-4);

    // Key: (header_idx, q_m0, q_m1, q_m2, q_m3, phase_bits) — supports upright, synthetic-italic
    // (shear `c != 0`), and affine glyph matrices.
    type Key = (u32, u32, u32, u32, u32, u8);
    struct Spec {
        header_idx: u32,
        m0: f32,
        m1: f32,
        m2: f32,
        m3: f32,
        phase_x: u8,
        phase_y: u8,
        even_odd: bool,
        rel_x0: i32,
        rel_y0: i32,
        gw: u16,
        gh: u16,
        count: u32,
    }

    let mut key_to_spec: std::collections::HashMap<Key, u32> = std::collections::HashMap::new();
    let mut specs: Vec<Spec> = Vec::new();
    let mut cand_inst: Vec<(usize, u32, i32, i32)> = Vec::new();

    for (idx, inst) in instances.iter().enumerate().skip(start_inst) {
        if inst.kind() != Some(PrimKind::SlugShape) {
            continue;
        }
        if !page.instance_extras.is_empty() && page.instance_extras.contains_key(&(idx as u32)) {
            continue;
        }
        let Some(&hdr) = headers.get(inst.payload_a as usize) else {
            continue;
        };
        let Some(tr) = transforms.get(inst.inv_ctm_idx as usize) else {
            continue;
        };
        let m0 = tr.m[0] * inv_zx;
        let m1 = tr.m[1] * inv_zx;
        let m2 = tr.m[2] * inv_zy;
        let m3 = tr.m[3] * inv_zy;
        // Skip rotated glyphs (`m1 != 0`): `2×1` Y-phase quantization would snap rotated
        // stems by up to ±0.5 px along their stroke axis. Upright (`m1=0, m2=0`) and
        // synthetic-italic (`m1=0, m2!=0`) glyphs remain cached.
        if m1.abs() > 1e-4 {
            continue;
        }
        let det = m0 * m3 - m1 * m2;
        if det.abs() <= 1e-10 || !det.is_finite() {
            continue;
        }
        let inv_det = 1.0 / det;
        let f0 = m3 * inv_det;
        let f1 = -m1 * inv_det;
        let f2 = -m2 * inv_det;
        let f3 = m0 * inv_det;
        let em_w = hdr.bbox_em[2] - hdr.bbox_em[0];
        let em_h = hdr.bbox_em[3] - hdr.bbox_em[1];
        let dx_w = f0 * em_w;
        let dy_w = f1 * em_w;
        let dx_h = f2 * em_h;
        let dy_h = f3 * em_h;
        let min_dx = 0.0f32.min(dx_w).min(dx_h).min(dx_w + dx_h);
        let max_dx = 0.0f32.max(dx_w).max(dx_h).max(dx_w + dx_h);
        let min_dy = 0.0f32.min(dy_w).min(dy_h).min(dy_w + dy_h);
        let max_dy = 0.0f32.max(dy_w).max(dy_h).max(dy_w + dy_h);
        let proj_w = max_dx - min_dx;
        let proj_h = max_dy - min_dy;
        if !(proj_w.max(proj_h) >= 2.0
            && proj_w > 0.0
            && proj_h > 0.0
            && proj_w <= 240.0
            && proj_h <= 240.0)
        {
            continue;
        }
        let tx = tr.m[4] - m0 * pan[0] - m2 * pan[1];
        let ty = tr.m[5] - m1 * pan[0] - m3 * pan[1];
        let rhs_x = hdr.bbox_em[0] - tx;
        let rhs_y = hdr.bbox_em[1] - ty;
        let orig_x = f0 * rhs_x + f2 * rhs_y;
        let orig_y = f1 * rhs_x + f3 * rhs_y;
        if !orig_x.is_finite() || !orig_y.is_finite() {
            continue;
        }
        let ix0 = orig_x.floor() as i32;
        let iy0 = orig_y.floor() as i32;
        let fx = orig_x - ix0 as f32;
        let fy = orig_y - iy0 as f32;
        // Adaptive subpixel phase quantization: 4×2 for normal text (< 48 px),
        // 2×2 for very large/zoomed text (>= 48 px) -> 2× fewer masks while keeping <= 0.25 px
        // vertical accuracy.
        let large_glyph = proj_w.max(proj_h) >= 48.0;
        let (phase_x, phase_y, qfx, qfy) = if large_glyph {
            let px_q = ((fx * 2.0) as u8).min(1);
            let py_q = ((fy * 2.0) as u8).min(1);
            (
                px_q,
                py_q,
                (px_q as f32 + 0.5) * 0.5,
                (py_q as f32 + 0.5) * 0.5,
            )
        } else {
            let px_q = ((fx * 4.0) as u8).min(3);
            let py_q = ((fy * 2.0) as u8).min(1);
            (
                px_q,
                py_q,
                (px_q as f32 + 0.5) * 0.25,
                (py_q as f32 + 0.5) * 0.5,
            )
        };
        let even_odd = (inst.flags() & prim_flags::EVEN_ODD) != 0;
        let key: Key = (
            inst.payload_a,
            quantize_f32_12(m0),
            quantize_f32_12(m1),
            quantize_f32_12(m2),
            quantize_f32_12(m3),
            phase_x | (phase_y << 2) | (u8::from(large_glyph) << 4) | (u8::from(even_odd) << 5),
        );
        let sid = if let Some(&existing) = key_to_spec.get(&key) {
            specs[existing as usize].count += 1;
            existing
        } else {
            if specs.len() >= 4096 {
                continue;
            }
            let rel_x0 = (qfx + min_dx).floor() as i32 - 1;
            let rel_x1 = (qfx + max_dx).ceil() as i32 + 1;
            let rel_y0 = (qfy + min_dy).floor() as i32 - 1;
            let rel_y1 = (qfy + max_dy).ceil() as i32 + 1;
            let gw = (rel_x1 - rel_x0).clamp(1, 256) as u16;
            let gh = (rel_y1 - rel_y0).clamp(1, 256) as u16;
            let id = specs.len() as u32;
            specs.push(Spec {
                header_idx: inst.payload_a,
                m0,
                m1,
                m2,
                m3,
                phase_x: if large_glyph { phase_x | 0x80 } else { phase_x },
                phase_y,
                even_odd,
                rel_x0,
                rel_y0,
                gw,
                gh,
                count: 1,
            });
            key_to_spec.insert(key, id);
            id
        };
        cand_inst.push((idx, sid, ix0, iy0));
    }

    // Filter to repeated masks (`count >= 2`) within a 16 MiB slab budget
    const MAX_SLAB_BYTES: usize = 16 * 1024 * 1024;
    let mut spec_to_entry = vec![u32::MAX; specs.len()];
    let mut active_specs: Vec<usize> = Vec::new();
    let mut entries: Vec<GlyphMaskEntry> = Vec::new();
    let mut total_bytes = 0usize;
    for (si, sp) in specs.iter().enumerate() {
        if sp.count < 2 {
            continue;
        }
        let sz = (sp.gw as usize) * (sp.gh as usize);
        if total_bytes + sz > MAX_SLAB_BYTES {
            break;
        }
        let eid = entries.len() as u32;
        spec_to_entry[si] = eid;
        active_specs.push(si);
        entries.push(GlyphMaskEntry {
            rel_x0: sp.rel_x0,
            rel_y0: sp.rel_y0,
            w: sp.gw,
            h: sp.gh,
            data_off: total_bytes as u32,
        });
        total_bytes += sz;
    }
    if entries.is_empty() {
        return None;
    }

    let mut inst_map = vec![InstMaskRef::NONE; instances.len()];
    for (idx, sid, ix0, iy0) in cand_inst {
        let eid = spec_to_entry[sid as usize];
        if eid != u32::MAX {
            inst_map[idx] = InstMaskRef {
                mask_idx: eid,
                ix0,
                iy0,
            };
        }
    }

    let raster_one = |si: usize| -> Vec<u8> {
        let sp = &specs[si];
        let hdr = headers[sp.header_idx as usize];
        let gw = sp.gw as usize;
        let gh = sp.gh as usize;
        let large_glyph = (sp.phase_x & 0x80) != 0;
        let px_q = sp.phase_x & 0x7F;
        let (qfx, qfy) = if large_glyph {
            ((px_q as f32 + 0.5) * 0.5, 0.5f32)
        } else {
            ((px_q as f32 + 0.5) * 0.25, (sp.phase_y as f32 + 0.5) * 0.5)
        };
        let can_tx = hdr.bbox_em[0] - (sp.m0 * qfx + sp.m2 * qfy);
        let can_ty = hdr.bbox_em[1] - (sp.m1 * qfx + sp.m3 * qfy);
        let inv_m = [sp.m0, sp.m1, sp.m2, sp.m3, can_tx, can_ty];
        let mut buf = vec![0u8; gw * gh];

        // Analytical horizontal-scanline rasterizer directly over `BandCurveAtlas` FP16 bands
        // (for axis-aligned glyphs; sheared/rotated glyphs use the 4×4 box-pruned RGSS path below):
        if sp.m1.abs() < 1e-6 && sp.m2.abs() < 1e-6 {
            let mut cov_f = vec![0.0f32; gw * gh];
            if rasterize_slug_rect_scanline(
                atlas,
                sp.header_idx,
                inv_m,
                sp.rel_x0,
                sp.rel_y0,
                gw,
                gh,
                sp.even_odd,
                &mut cov_f,
                gw,
            ) {
                for (dst_b, &c) in buf.iter_mut().zip(cov_f.iter()) {
                    if c > 0.0 {
                        *dst_b = (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    }
                }
                return buf;
            }
        }

        if gw >= 8 && gh >= 8 {
            // 4×4 sub-block `classify_slug_box` acceleration (skips empty/solid 4×4 interiors!)
            let mut by = 0usize;
            while by < gh {
                let by1 = (by + 4).min(gh);
                let sy0 = (sp.rel_y0 + by as i32) as f32 - 0.55;
                let sy1 = (sp.rel_y0 + by1 as i32) as f32 + 0.55;
                let mut bx = 0usize;
                while bx < gw {
                    let bx1 = (bx + 4).min(gw);
                    let sx0 = (sp.rel_x0 + bx as i32) as f32 - 0.55;
                    let sx1 = (sp.rel_x0 + bx1 as i32) as f32 + 0.55;
                    let (min_em, max_em) = screen_box_to_em(inv_m, sx0, sy0, sx1, sy1);
                    match classify_slug_box(atlas, sp.header_idx, min_em, max_em, sp.even_odd) {
                        0 => {}
                        2 => {
                            for my in by..by1 {
                                buf[my * gw + bx..my * gw + bx1].fill(255);
                            }
                        }
                        _ => {
                            for my in by..by1 {
                                let py = (sp.rel_y0 + my as i32) as f32 + 0.5;
                                let rb = my * gw;
                                for mx in bx..bx1 {
                                    let px = (sp.rel_x0 + mx as i32) as f32 + 0.5;
                                    let cov = eval_slug_coverage_rgss(
                                        atlas,
                                        sp.header_idx,
                                        px,
                                        py,
                                        inv_m,
                                        sp.even_odd,
                                    );
                                    if cov > 0.0 {
                                        buf[rb + mx] = (cov.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                    }
                                }
                            }
                        }
                    }
                    bx = bx1;
                }
                by = by1;
            }
        } else {
            for my in 0..gh {
                let py = (sp.rel_y0 + my as i32) as f32 + 0.5;
                let rb = my * gw;
                for mx in 0..gw {
                    let px = (sp.rel_x0 + mx as i32) as f32 + 0.5;
                    let cov =
                        eval_slug_coverage_rgss(atlas, sp.header_idx, px, py, inv_m, sp.even_odd);
                    if cov > 0.0 {
                        buf[rb + mx] = (cov.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    }
                }
            }
        }
        buf
    };

    let mut alpha = vec![0u8; total_bytes];
    #[cfg(not(target_arch = "wasm32"))]
    let masks: Vec<Vec<u8>> = if active_specs.len() >= 8 && total_bytes >= 4096 {
        pedefeitor_core::EnginePools::global()
            .install_primary(|| active_specs.par_iter().map(|&si| raster_one(si)).collect())
    } else {
        active_specs.iter().map(|&si| raster_one(si)).collect()
    };
    #[cfg(target_arch = "wasm32")]
    let masks: Vec<Vec<u8>> = active_specs.iter().map(|&si| raster_one(si)).collect();

    for (entry, m) in entries.iter().zip(masks) {
        let off = entry.data_off as usize;
        alpha[off..off + m.len()].copy_from_slice(&m);
    }

    Some(GlyphMaskCache {
        entries,
        alpha,
        inst_map,
    })
}

#[profiling::function]
pub fn render_transduced_page_cpu(
    page: &TransducedPage,
    atlas: &SlugAtlasSnapshot,
    out_rgba: &mut [u8],
) {
    let w = (page.viewport.viewport_size_px[0].round() as usize).max(1);
    let h = (page.viewport.viewport_size_px[1].round() as usize).max(1);
    let npix = w * h;
    if out_rgba.len() < npix * 4 {
        return;
    }

    let mut bg_u32 = page.viewport.bg_rgba8;
    let instances = page.instances.as_slice();

    // Instant fast path for blank pages (0 instances): parallel fill of `bg_bytes`!
    if instances.is_empty() {
        fill_rgba_solid_parallel(&mut out_rgba[..npix * 4], bg_u32.to_le_bytes());
        return;
    }

    let tiles_x = w.div_ceil(TILE_SIZE);
    let tiles_y = h.div_ceil(TILE_SIZE);
    let total_tiles = tiles_x * tiles_y;

    let inv_sx = page.viewport.bbox_inv_scale[0];
    let inv_sy = page.viewport.bbox_inv_scale[1];
    let zoom = [page.viewport.zoom_pan[0], page.viewport.zoom_pan[1]];
    let pan = [page.viewport.zoom_pan[2], page.viewport.zoom_pan[3]];

    // ISO 32000-1 §11.4.4 algebraic identity:
    // 1. An isolated (`I=true`), non-knockout (`K=false`), non-shape-alpha, no-SMask
    //    `GroupPush..GroupPop` with `Normal` blend and `opacity == 1.0` whose children all use
    //    `Normal` blend and contain no non-isolated/knockout child groups is bit-exact associative
    //    with direct compositing!
    // 2. Even when `0.0 < opacity < 1.0`, if the group contains exactly one simple `Normal`
    //    drawable primitive (e.g. a translucent background box wrapping 1 `re f`),
    //    folding `opacity` into `inst_alpha_mul[only_child]` and eliding the group is bit-exact
    //    and unlocks the 1 KiB L1d `eval_single_tile_u8` fast path.
    let mut inst_alpha_mul: Vec<f32> = Vec::new();
    let skip_noop_group: Vec<bool> = if instances
        .iter()
        .any(|i| i.kind() == Some(PrimKind::GroupPush))
    {
        struct GFrame {
            push_idx: usize,
            eligible: bool,
            has_barrier: bool,
            has_clip_child: bool,
            child_count: u32,
            only_child: usize,
        }
        let mut skip = vec![false; instances.len()];
        let mut gstack: SmallVec<[GFrame; 16]> = SmallVec::new();
        for (ii, inst) in instances.iter().enumerate() {
            let Some(kind) = inst.kind() else {
                continue;
            };
            match kind {
                PrimKind::GroupPush => {
                    let flags = inst.flags();
                    let (iso, ko, ais, sm) = if let Some(InstanceExtra::GroupPush(gm_idx)) =
                        page.instance_extras.get(&(ii as u32))
                        && let Some(gm) = page.group_metas.get(*gm_idx as usize)
                    {
                        (gm.isolated, gm.knockout, gm.alpha_is_shape, gm.smask_idx)
                    } else {
                        (
                            (flags & prim_flags::ISOLATED_GROUP) != 0,
                            (flags & prim_flags::KNOCKOUT_GROUP) != 0,
                            false,
                            None,
                        )
                    };
                    let inst_sm = page
                        .instance_smasks
                        .get(ii)
                        .copied()
                        .filter(|&m| m != u16::MAX);
                    let eligible = iso && !ko && !ais && sm.is_none() && inst_sm.is_none();
                    if let Some(parent) = gstack.last_mut() {
                        parent.child_count = parent.child_count.saturating_add(2);
                        if !iso || ko {
                            parent.has_barrier = true;
                        }
                    }
                    gstack.push(GFrame {
                        push_idx: ii,
                        eligible,
                        has_barrier: false,
                        has_clip_child: false,
                        child_count: 0,
                        only_child: 0,
                    });
                }
                PrimKind::GroupPop => {
                    if let Some(frame) = gstack.pop() {
                        let pop_op = f16::from_bits(inst.aux_f16[1]).to_f32();
                        let pop_gm_sm = if let Some(InstanceExtra::GroupPop(gm_idx)) =
                            page.instance_extras.get(&(ii as u32))
                            && let Some(gm) = page.group_metas.get(*gm_idx as usize)
                        {
                            gm.smask_idx
                        } else {
                            None
                        };
                        let pop_inst_sm = page
                            .instance_smasks
                            .get(ii)
                            .copied()
                            .filter(|&m| m != u16::MAX);
                        let base_ok = frame.eligible
                            && !frame.has_barrier
                            && inst.blend_mode() == PdfBlendMode::Normal
                            && pop_gm_sm.is_none()
                            && pop_inst_sm.is_none();
                        let can_elide_unit = base_ok && pop_op >= 0.9999;
                        let can_elide_single = !can_elide_unit
                            && base_ok
                            && !frame.has_clip_child
                            && frame.child_count == 1
                            && pop_op > 0.0
                            && pop_op < 0.9999
                            && {
                                let ci = frame.only_child;
                                let c = instances[ci];
                                matches!(
                                    c.kind(),
                                    Some(
                                        PrimKind::SdfRect
                                            | PrimKind::SdfLineCapsule
                                            | PrimKind::SlugShape
                                            | PrimKind::ImageQuad
                                            | PrimKind::ShadingQuad
                                    )
                                ) && c.blend_mode() == PdfBlendMode::Normal
                                    && (page.instance_extras.is_empty()
                                        || !page.instance_extras.contains_key(&(ci as u32)))
                                    && page.instance_smasks.get(ci).copied().unwrap_or(u16::MAX)
                                        == u16::MAX
                            };
                        if can_elide_unit {
                            skip[frame.push_idx] = true;
                            skip[ii] = true;
                        } else if can_elide_single {
                            if inst_alpha_mul.is_empty() {
                                inst_alpha_mul.resize(instances.len(), 1.0);
                            }
                            inst_alpha_mul[frame.only_child] *= pop_op;
                            skip[frame.push_idx] = true;
                            skip[ii] = true;
                        } else if inst.blend_mode() != PdfBlendMode::Normal
                            && let Some(parent) = gstack.last_mut()
                        {
                            parent.has_barrier = true;
                        }
                    }
                }
                PrimKind::ClipPush | PrimKind::ClipPop => {
                    if let Some(parent) = gstack.last_mut() {
                        parent.has_clip_child = true;
                    }
                }
                _ => {
                    if let Some(parent) = gstack.last_mut() {
                        parent.child_count = parent.child_count.saturating_add(1);
                        parent.only_child = ii;
                        if inst.blend_mode() != PdfBlendMode::Normal {
                            parent.has_barrier = true;
                        }
                    }
                }
            }
        }
        skip
    } else {
        Vec::new()
    };

    // Fold leading full-viewport opaque axis-aligned Normal `SdfRect` background fills directly
    // into `bg_u32` (on Normal-only pages without transparency groups) so empty background tiles
    // hit the zero-float-math fast clear path.
    let mut start_inst = 0usize;
    let all_normal_no_groups = instances.iter().enumerate().all(|(idx, i)| {
        if skip_noop_group.get(idx).copied().unwrap_or(false) {
            return true;
        }
        i.blend_mode() == PdfBlendMode::Normal
            && !matches!(i.kind(), Some(PrimKind::GroupPush | PrimKind::GroupPop))
    });
    if all_normal_no_groups {
        let transforms = page.transforms.as_slice();
        while start_inst < instances.len() {
            let inst = instances[start_inst];
            if inst.kind() != Some(PrimKind::SdfRect) {
                break;
            }
            let flags = inst.flags();
            if (flags & (prim_flags::STROKED_OR_MASK | prim_flags::PAINT_INDIRECT)) != 0 {
                break;
            }
            if !page.instance_extras.is_empty()
                && page.instance_extras.contains_key(&(start_inst as u32))
            {
                break;
            }
            let has_smask = page
                .instance_smasks
                .get(start_inst)
                .copied()
                .is_some_and(|m| m != u16::MAX);
            if has_smask {
                break;
            }
            let a_u8 = (inst.paint_or_color >> 24) & 0xFF;
            if a_u8 < 255 || inst_alpha_mul.get(start_inst).copied().unwrap_or(1.0) < 0.9999 {
                break;
            }
            let Some(tr) = transforms.get(inst.inv_ctm_idx as usize) else {
                break;
            };
            if tr.m[1].abs() >= 1e-6
                || tr.m[2].abs() >= 1e-6
                || tr.m[0].abs() <= 1e-9
                || tr.m[3].abs() <= 1e-9
            {
                break;
            }
            let inv_a = 1.0 / tr.m[0];
            let inv_d = 1.0 / tr.m[3];
            let px_a0 = (-tr.m[4] * inv_a) * zoom[0] + pan[0];
            let px_a1 = ((1.0 - tr.m[4]) * inv_a) * zoom[0] + pan[0];
            let py_a0 = (-tr.m[5] * inv_d) * zoom[1] + pan[1];
            let py_a1 = ((1.0 - tr.m[5]) * inv_d) * zoom[1] + pan[1];
            let cb = inst_clip_bounds(inst.bbox_q12_4, inv_sx, inv_sy, zoom, pan);
            let rx0 = px_a0.min(px_a1).max(cb[0]);
            let rx1 = px_a0.max(px_a1).min(cb[2]);
            let ry0 = py_a0.min(py_a1).max(cb[1]);
            let ry1 = py_a0.max(py_a1).min(cb[3]);
            if rx0 <= 0.5 && ry0 <= 0.5 && rx1 >= w as f32 - 0.5 && ry1 >= h as f32 - 0.5 {
                bg_u32 = inst.paint_or_color;
                start_inst += 1;
            } else {
                break;
            }
        }
        if start_inst >= instances.len() {
            fill_rgba_solid_parallel(&mut out_rgba[..npix * 4], bg_u32.to_le_bytes());
            return;
        }
    }
    let bg_bytes = bg_u32.to_le_bytes();

    // Direct-to-framebuffer fast path for single axis-aligned opaque Normal `ImageQuad` pages:
    // skips tile binning, `TileScratch`, and float-to-u8 round-trips.
    let unit_view = (zoom[0] - 1.0).abs() < 1e-4
        && (zoom[1] - 1.0).abs() < 1e-4
        && pan[0].abs() < 1e-4
        && pan[1].abs() < 1e-4;
    if unit_view
        && start_inst + 1 == instances.len()
        && page.instance_extras.is_empty()
        && instances[start_inst].kind() == Some(PrimKind::ImageQuad)
        && instances[start_inst].blend_mode() == PdfBlendMode::Normal
        && (instances[start_inst].flags() & prim_flags::STROKED_OR_MASK) == 0
        && f16::from_bits(instances[start_inst].aux_f16[1]).to_f32() >= 0.9999
        && page
            .instance_smasks
            .get(start_inst)
            .copied()
            .unwrap_or(u16::MAX)
            == u16::MAX
    {
        let inst = instances[start_inst];
        let tr = page
            .transforms
            .as_slice()
            .get(inst.inv_ctm_idx as usize)
            .copied()
            .unwrap_or(TransformEntry::IDENTITY);
        let mode_flag = page
            .paints
            .as_slice()
            .get(inst.paint_or_color as usize)
            .map_or(0, |r| r.header[3]);
        let is_upright = tr.m[1].abs() < 1e-6 && tr.m[2].abs() < 1e-6;
        let is_rot90 = !is_upright && tr.m[0].abs() < 1e-6 && tr.m[3].abs() < 1e-6;
        if (is_upright || is_rot90) && mode_flag != 2 {
            let pr = inst_pixel_rect(inst.bbox_q12_4, inv_sx, inv_sy, zoom, pan, w, h);
            let m0 = tr.m[0];
            let m1 = tr.m[1];
            let m2 = tr.m[2];
            let m3 = tr.m[3];
            let m4 = tr.m[4];
            let m5 = tr.m[5];
            let du_px = m0.hypot(m2);
            let dv_px = m1.hypot(m3);
            let row_stride = w * 4;
            match page.images.get(inst.payload_a as usize) {
                Some(TransducedImage::Bilevel1Bpp {
                    width: iw,
                    height: ih,
                    row_stride_bytes: b_stride,
                    black_is_1,
                    data,
                    ..
                }) if *iw > 0 && *ih > 0 => {
                    let sl = data.as_slice();
                    let iw_u = *iw as usize;
                    let ih_u = *ih as usize;
                    let b_stride_u = *b_stride as usize;
                    let fw = *iw as f32;
                    let fh = *ih as f32;
                    let fp_x = du_px * fw;
                    let fp_y = dv_px * fh;
                    let is_black1 = *black_is_1;
                    let fast_nn = fp_x <= 1.15 && fp_y <= 1.15;
                    let render_row = |y: usize, row_rgba: &mut [u8]| {
                        if y < pr[1] || y >= pr[3] {
                            for px in row_rgba.as_chunks_mut::<4>().0 {
                                *px = bg_bytes;
                            }
                            return;
                        }
                        let py = y as f32 + 0.5;
                        let chunks = row_rgba.as_chunks_mut::<4>().0;
                        for px in &mut chunks[..pr[0]] {
                            *px = bg_bytes;
                        }
                        for px in &mut chunks[pr[2]..] {
                            *px = bg_bytes;
                        }
                        if is_upright {
                            let v = 1.0 - (m3 * py + m5);
                            if !(0.0..=1.0).contains(&v) {
                                for px in &mut chunks[pr[0]..pr[2]] {
                                    *px = bg_bytes;
                                }
                                return;
                            }
                            if fast_nn {
                                let sy = ((v * fh).floor() as usize).min(ih_u - 1);
                                let srow = sl.get(sy * b_stride_u..).unwrap_or(&[]);
                                for (x, dst_px) in chunks[pr[0]..pr[2]].iter_mut().enumerate() {
                                    let gx = pr[0] + x;
                                    let u = m0 * (gx as f32 + 0.5) + m4;
                                    if !(0.0..=1.0).contains(&u) {
                                        *dst_px = bg_bytes;
                                        continue;
                                    }
                                    let sx = ((u * fw).floor() as usize).min(iw_u - 1);
                                    let byte = srow.get(sx >> 3).copied().unwrap_or(0);
                                    let bit = (byte >> (7 - (sx & 7))) & 1;
                                    let g = if (bit == 1) == is_black1 { 0u8 } else { 255u8 };
                                    *dst_px = [g, g, g, 255];
                                }
                            } else {
                                for (x, dst_px) in chunks[pr[0]..pr[2]].iter_mut().enumerate() {
                                    let gx = pr[0] + x;
                                    let u = m0 * (gx as f32 + 0.5) + m4;
                                    if !(0.0..=1.0).contains(&u) {
                                        *dst_px = bg_bytes;
                                        continue;
                                    }
                                    let ink = sample_bilevel_1bpp(
                                        sl, iw_u, ih_u, b_stride_u, is_black1, u, v, du_px, dv_px,
                                    );
                                    let g = ((1.0 - ink).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                    *dst_px = [g, g, g, 255];
                                }
                            }
                        } else {
                            let u = m2 * py + m4;
                            if !(0.0..=1.0).contains(&u) {
                                for px in &mut chunks[pr[0]..pr[2]] {
                                    *px = bg_bytes;
                                }
                                return;
                            }
                            for (x, dst_px) in chunks[pr[0]..pr[2]].iter_mut().enumerate() {
                                let gx = pr[0] + x;
                                let v = 1.0 - (m1 * (gx as f32 + 0.5) + m5);
                                if !(0.0..=1.0).contains(&v) {
                                    *dst_px = bg_bytes;
                                    continue;
                                }
                                let ink = sample_bilevel_1bpp(
                                    sl, iw_u, ih_u, b_stride_u, is_black1, u, v, du_px, dv_px,
                                );
                                let g = ((1.0 - ink).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                                *dst_px = [g, g, g, 255];
                            }
                        }
                    };
                    #[cfg(not(target_arch = "wasm32"))]
                    pedefeitor_core::EnginePools::global().install_primary(|| {
                        out_rgba[..npix * 4]
                            .par_chunks_mut(row_stride)
                            .enumerate()
                            .for_each(|(y, r)| render_row(y, r));
                    });
                    #[cfg(target_arch = "wasm32")]
                    for (y, r) in out_rgba[..npix * 4].chunks_mut(row_stride).enumerate() {
                        render_row(y, r);
                    }
                    return;
                }
                Some(TransducedImage::Rgba8 {
                    width: iw,
                    height: ih,
                    data,
                    ..
                }) if *iw > 0 && *ih > 0 => {
                    let sl = data.as_slice();
                    let iw_u = *iw as usize;
                    let ih_u = *ih as usize;
                    let fw = *iw as f32;
                    let fh = *ih as f32;
                    let fp_x = du_px * fw;
                    let fp_y = dv_px * fh;
                    let fast_nn = mode_flag == 3 || (fp_x <= 1.05 && fp_y <= 1.05);
                    // Precompute horizontal box-filter spans once before the parallel row loop.
                    #[derive(Copy, Clone)]
                    struct BoxSpan {
                        i0: usize,
                        i1: usize,
                        wl: f32,
                        wr: f32,
                        wsum: f32,
                        valid: bool,
                    }
                    let col_spans: Vec<BoxSpan> = if !fast_nn && pr[2] > pr[0] {
                        let span_n = pr[2] - pr[0];
                        let mut v = Vec::with_capacity(span_n);
                        if is_upright {
                            for x in 0..span_n {
                                let gx = pr[0] + x;
                                let u = m0 * (gx as f32 + 0.5) + m4;
                                if !(0.0..=1.0).contains(&u) {
                                    v.push(BoxSpan {
                                        i0: 0,
                                        i1: 0,
                                        wl: 0.0,
                                        wr: 0.0,
                                        wsum: 0.0,
                                        valid: false,
                                    });
                                    continue;
                                }
                                let (fx0, fx1) = image_box_span(u, fw, fp_x, true);
                                let i0 = (fx0.floor() as usize).min(iw_u - 1);
                                let i1 = (fx1.ceil() as usize).clamp(i0 + 1, iw_u);
                                let wsum = (fx1 - fx0).max(1e-6);
                                let wl = ((i0 + 1) as f32 - fx0).min(wsum).max(0.0);
                                let wr = if i1 > i0 + 1 {
                                    (fx1 - (i1 - 1) as f32).min(wsum).max(0.0)
                                } else {
                                    0.0
                                };
                                v.push(BoxSpan {
                                    i0,
                                    i1,
                                    wl,
                                    wr,
                                    wsum,
                                    valid: true,
                                });
                            }
                        } else {
                            for x in 0..span_n {
                                let gx = pr[0] + x;
                                let vv = 1.0 - (m1 * (gx as f32 + 0.5) + m5);
                                if !(0.0..=1.0).contains(&vv) {
                                    v.push(BoxSpan {
                                        i0: 0,
                                        i1: 0,
                                        wl: 0.0,
                                        wr: 0.0,
                                        wsum: 0.0,
                                        valid: false,
                                    });
                                    continue;
                                }
                                let (fy0, fy1) = image_box_span(vv, fh, fp_y, true);
                                let i0 = (fy0.floor() as usize).min(ih_u - 1);
                                let i1 = (fy1.ceil() as usize).clamp(i0 + 1, ih_u);
                                let wsum = (fy1 - fy0).max(1e-6);
                                let wl = ((i0 + 1) as f32 - fy0).min(wsum).max(0.0);
                                let wr = if i1 > i0 + 1 {
                                    (fy1 - (i1 - 1) as f32).min(wsum).max(0.0)
                                } else {
                                    0.0
                                };
                                v.push(BoxSpan {
                                    i0,
                                    i1,
                                    wl,
                                    wr,
                                    wsum,
                                    valid: true,
                                });
                            }
                        }
                        v
                    } else {
                        Vec::new()
                    };
                    let render_row = |y: usize, row_rgba: &mut [u8]| {
                        if y < pr[1] || y >= pr[3] {
                            for px in row_rgba.as_chunks_mut::<4>().0 {
                                *px = bg_bytes;
                            }
                            return;
                        }
                        let py = y as f32 + 0.5;
                        let chunks = row_rgba.as_chunks_mut::<4>().0;
                        for px in &mut chunks[..pr[0]] {
                            *px = bg_bytes;
                        }
                        for px in &mut chunks[pr[2]..] {
                            *px = bg_bytes;
                        }
                        if is_upright {
                            let v = 1.0 - (m3 * py + m5);
                            if !(0.0..=1.0).contains(&v) {
                                for px in &mut chunks[pr[0]..pr[2]] {
                                    *px = bg_bytes;
                                }
                                return;
                            }
                            if fast_nn {
                                let sy = ((v * fh).floor() as usize).min(ih_u - 1);
                                let srow = &sl[sy * iw_u * 4..(sy + 1) * iw_u * 4];
                                for (x, dst_px) in chunks[pr[0]..pr[2]].iter_mut().enumerate() {
                                    let gx = pr[0] + x;
                                    let u = m0 * (gx as f32 + 0.5) + m4;
                                    if !(0.0..=1.0).contains(&u) {
                                        *dst_px = bg_bytes;
                                        continue;
                                    }
                                    let sx = ((u * fw).floor() as usize).min(iw_u - 1);
                                    let o = sx * 4;
                                    let a = srow[o + 3];
                                    if a == 255 {
                                        *dst_px = [srow[o], srow[o + 1], srow[o + 2], 255];
                                    } else if a == 0 {
                                        *dst_px = bg_bytes;
                                    } else {
                                        let ia = 255u32 - a as u32;
                                        dst_px[0] = srow[o]
                                            .saturating_add(div255_round(bg_bytes[0] as u32 * ia));
                                        dst_px[1] = srow[o + 1]
                                            .saturating_add(div255_round(bg_bytes[1] as u32 * ia));
                                        dst_px[2] = srow[o + 2]
                                            .saturating_add(div255_round(bg_bytes[2] as u32 * ia));
                                        dst_px[3] = 255;
                                    }
                                }
                            } else {
                                let (fy0, fy1) = image_box_span(v, fh, fp_y, true);
                                let iy0 = (fy0.floor() as usize).min(ih_u - 1);
                                let iy1 = (fy1.ceil() as usize).clamp(iy0 + 1, ih_u);
                                let step_y = ((iy1 - iy0) / 12).max(1);
                                let mut wy_sum = 0.0f32;
                                let mut wys: SmallVec<[(usize, f32); 16]> = SmallVec::new();
                                let mut sy = iy0;
                                while sy < iy1 {
                                    let wy = if step_y == 1 {
                                        ((sy + 1) as f32).min(fy1) - (sy as f32).max(fy0)
                                    } else {
                                        1.0
                                    };
                                    wys.push((sy * iw_u * 4, wy));
                                    wy_sum += wy;
                                    sy += step_y;
                                }
                                let inv_wy = 1.0 / wy_sum.max(1e-6);
                                for (sp, dst_px) in
                                    col_spans.iter().zip(chunks[pr[0]..pr[2]].iter_mut())
                                {
                                    if !sp.valid {
                                        *dst_px = bg_bytes;
                                        continue;
                                    }
                                    let (mut ar, mut ag, mut ab, mut aa) =
                                        (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                                    let has_right = sp.i1 > sp.i0 + 1;
                                    for &(row_byte_off, wy) in &wys {
                                        let o0 = row_byte_off + sp.i0 * 4;
                                        let mut rr = sl[o0] as f32 * sp.wl;
                                        let mut rg = sl[o0 + 1] as f32 * sp.wl;
                                        let mut rb = sl[o0 + 2] as f32 * sp.wl;
                                        let mut ra = sl[o0 + 3] as f32 * sp.wl;
                                        if has_right {
                                            if sp.i1 > sp.i0 + 2 {
                                                let (mut ir, mut ig, mut ib, mut ia) =
                                                    (0u32, 0u32, 0u32, 0u32);
                                                for px in sl[row_byte_off + (sp.i0 + 1) * 4
                                                    ..row_byte_off + (sp.i1 - 1) * 4]
                                                    .as_chunks::<4>()
                                                    .0
                                                {
                                                    ir += px[0] as u32;
                                                    ig += px[1] as u32;
                                                    ib += px[2] as u32;
                                                    ia += px[3] as u32;
                                                }
                                                rr += ir as f32;
                                                rg += ig as f32;
                                                rb += ib as f32;
                                                ra += ia as f32;
                                            }
                                            let oe = row_byte_off + (sp.i1 - 1) * 4;
                                            rr += sl[oe] as f32 * sp.wr;
                                            rg += sl[oe + 1] as f32 * sp.wr;
                                            rb += sl[oe + 2] as f32 * sp.wr;
                                            ra += sl[oe + 3] as f32 * sp.wr;
                                        }
                                        ar += rr * wy;
                                        ag += rg * wy;
                                        ab += rb * wy;
                                        aa += ra * wy;
                                    }
                                    let inv = inv_wy / sp.wsum;
                                    let a = (aa * inv + 0.5).clamp(0.0, 255.0) as u8;
                                    if a == 255 {
                                        *dst_px = [
                                            (ar * inv + 0.5).clamp(0.0, 255.0) as u8,
                                            (ag * inv + 0.5).clamp(0.0, 255.0) as u8,
                                            (ab * inv + 0.5).clamp(0.0, 255.0) as u8,
                                            255,
                                        ];
                                    } else if a == 0 {
                                        *dst_px = bg_bytes;
                                    } else {
                                        let ia = 255u32 - a as u32;
                                        let r = (ar * inv + 0.5).clamp(0.0, 255.0) as u8;
                                        let g = (ag * inv + 0.5).clamp(0.0, 255.0) as u8;
                                        let b = (ab * inv + 0.5).clamp(0.0, 255.0) as u8;
                                        *dst_px = [
                                            r.saturating_add(div255_round(bg_bytes[0] as u32 * ia)),
                                            g.saturating_add(div255_round(bg_bytes[1] as u32 * ia)),
                                            b.saturating_add(div255_round(bg_bytes[2] as u32 * ia)),
                                            255,
                                        ];
                                    }
                                }
                            }
                        } else {
                            let u = m2 * py + m4;
                            if !(0.0..=1.0).contains(&u) {
                                for px in &mut chunks[pr[0]..pr[2]] {
                                    *px = bg_bytes;
                                }
                                return;
                            }
                            if fast_nn {
                                let sx = ((u * fw).floor() as usize).min(iw_u - 1);
                                for (x, dst_px) in chunks[pr[0]..pr[2]].iter_mut().enumerate() {
                                    let gx = pr[0] + x;
                                    let v = 1.0 - (m1 * (gx as f32 + 0.5) + m5);
                                    if !(0.0..=1.0).contains(&v) {
                                        *dst_px = bg_bytes;
                                        continue;
                                    }
                                    let sy = ((v * fh).floor() as usize).min(ih_u - 1);
                                    let o = (sy * iw_u + sx) * 4;
                                    let a = sl[o + 3];
                                    if a == 255 {
                                        *dst_px = [sl[o], sl[o + 1], sl[o + 2], 255];
                                    } else if a == 0 {
                                        *dst_px = bg_bytes;
                                    } else {
                                        let ia = 255u32 - a as u32;
                                        dst_px[0] = sl[o]
                                            .saturating_add(div255_round(bg_bytes[0] as u32 * ia));
                                        dst_px[1] = sl[o + 1]
                                            .saturating_add(div255_round(bg_bytes[1] as u32 * ia));
                                        dst_px[2] = sl[o + 2]
                                            .saturating_add(div255_round(bg_bytes[2] as u32 * ia));
                                        dst_px[3] = 255;
                                    }
                                }
                            } else {
                                let (fx0, fx1) = image_box_span(u, fw, fp_x, true);
                                let ix0 = (fx0.floor() as usize).min(iw_u - 1);
                                let ix1 = (fx1.ceil() as usize).clamp(ix0 + 1, iw_u);
                                let wsum_x = (fx1 - fx0).max(1e-6);
                                let wl_x = ((ix0 + 1) as f32 - fx0).min(wsum_x).max(0.0);
                                let wr_x = if ix1 > ix0 + 1 {
                                    (fx1 - (ix1 - 1) as f32).min(wsum_x).max(0.0)
                                } else {
                                    0.0
                                };
                                let has_rx = ix1 > ix0 + 1;
                                let has_mid_x = ix1 > ix0 + 2;
                                let inv_wx = 1.0 / wsum_x;
                                for (sp, dst_px) in
                                    col_spans.iter().zip(chunks[pr[0]..pr[2]].iter_mut())
                                {
                                    if !sp.valid {
                                        *dst_px = bg_bytes;
                                        continue;
                                    }
                                    let (mut ar, mut ag, mut ab, mut aa) =
                                        (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                                    let has_right = sp.i1 > sp.i0 + 1;
                                    for sy in sp.i0..sp.i1 {
                                        let wy = if sy == sp.i0 {
                                            sp.wl
                                        } else if has_right && sy == sp.i1 - 1 {
                                            sp.wr
                                        } else {
                                            1.0
                                        };
                                        let row_off = sy * iw_u * 4;
                                        let o0 = row_off + ix0 * 4;
                                        let mut rr = sl[o0] as f32 * wl_x;
                                        let mut rg = sl[o0 + 1] as f32 * wl_x;
                                        let mut rb = sl[o0 + 2] as f32 * wl_x;
                                        let mut ra = sl[o0 + 3] as f32 * wl_x;
                                        if has_rx {
                                            if has_mid_x {
                                                let (mut ir, mut ig, mut ib, mut ia) =
                                                    (0u32, 0u32, 0u32, 0u32);
                                                for px in sl[row_off + (ix0 + 1) * 4
                                                    ..row_off + (ix1 - 1) * 4]
                                                    .as_chunks::<4>()
                                                    .0
                                                {
                                                    ir += px[0] as u32;
                                                    ig += px[1] as u32;
                                                    ib += px[2] as u32;
                                                    ia += px[3] as u32;
                                                }
                                                rr += ir as f32;
                                                rg += ig as f32;
                                                rb += ib as f32;
                                                ra += ia as f32;
                                            }
                                            let oe = row_off + (ix1 - 1) * 4;
                                            rr += sl[oe] as f32 * wr_x;
                                            rg += sl[oe + 1] as f32 * wr_x;
                                            rb += sl[oe + 2] as f32 * wr_x;
                                            ra += sl[oe + 3] as f32 * wr_x;
                                        }
                                        ar += rr * wy;
                                        ag += rg * wy;
                                        ab += rb * wy;
                                        aa += ra * wy;
                                    }
                                    let inv = inv_wx / sp.wsum;
                                    let a = (aa * inv + 0.5).clamp(0.0, 255.0) as u8;
                                    if a == 255 {
                                        *dst_px = [
                                            (ar * inv + 0.5).clamp(0.0, 255.0) as u8,
                                            (ag * inv + 0.5).clamp(0.0, 255.0) as u8,
                                            (ab * inv + 0.5).clamp(0.0, 255.0) as u8,
                                            255,
                                        ];
                                    } else if a == 0 {
                                        *dst_px = bg_bytes;
                                    } else {
                                        let ia = 255u32 - a as u32;
                                        let r = (ar * inv + 0.5).clamp(0.0, 255.0) as u8;
                                        let g = (ag * inv + 0.5).clamp(0.0, 255.0) as u8;
                                        let b = (ab * inv + 0.5).clamp(0.0, 255.0) as u8;
                                        *dst_px = [
                                            r.saturating_add(div255_round(bg_bytes[0] as u32 * ia)),
                                            g.saturating_add(div255_round(bg_bytes[1] as u32 * ia)),
                                            b.saturating_add(div255_round(bg_bytes[2] as u32 * ia)),
                                            255,
                                        ];
                                    }
                                }
                            }
                        }
                    };
                    // Cache-blocked 16-row parallel `is_rot90` box-filter fast path:
                    // iterates destination `x` outer and 16 destination `y` rows inner so all 16
                    // rows read contiguous horizontal source cache lines in `u32` fixed-point math.
                    if is_rot90 && !fast_nn && pr[2] > pr[0] {
                        #[derive(Copy, Clone)]
                        struct RotSpanQ8 {
                            i0: usize,
                            i1: usize,
                            wl: u32,
                            wr: u32,
                            inv_wsum: f32,
                            valid: bool,
                        }
                        let col_q8: Vec<RotSpanQ8> = col_spans
                            .iter()
                            .map(|sp| {
                                if !sp.valid {
                                    RotSpanQ8 {
                                        i0: 0,
                                        i1: 0,
                                        wl: 0,
                                        wr: 0,
                                        inv_wsum: 0.0,
                                        valid: false,
                                    }
                                } else {
                                    let wl = (sp.wl * 256.0 + 0.5).round() as u32;
                                    let wr = (sp.wr * 256.0 + 0.5).round() as u32;
                                    let mid = sp.i1.saturating_sub(sp.i0 + 2) as u32 * 256;
                                    let wsum = (wl + mid + wr).max(1);
                                    RotSpanQ8 {
                                        i0: sp.i0,
                                        i1: sp.i1,
                                        wl,
                                        wr,
                                        inv_wsum: 1.0 / (wsum as f32),
                                        valid: true,
                                    }
                                }
                            })
                            .collect();
                        let row_q8: Vec<RotSpanQ8> = (0..h)
                            .map(|y| {
                                if y < pr[1] || y >= pr[3] {
                                    return RotSpanQ8 {
                                        i0: 0,
                                        i1: 0,
                                        wl: 0,
                                        wr: 0,
                                        inv_wsum: 0.0,
                                        valid: false,
                                    };
                                }
                                let u = m2 * (y as f32 + 0.5) + m4;
                                if !(0.0..=1.0).contains(&u) {
                                    return RotSpanQ8 {
                                        i0: 0,
                                        i1: 0,
                                        wl: 0,
                                        wr: 0,
                                        inv_wsum: 0.0,
                                        valid: false,
                                    };
                                }
                                let (fx0, fx1) = image_box_span(u, fw, fp_x, true);
                                let i0 = (fx0.floor() as usize).min(iw_u - 1);
                                let i1 = (fx1.ceil() as usize).clamp(i0 + 1, iw_u);
                                let wsum_f = (fx1 - fx0).max(1e-6);
                                let wl_f = ((i0 + 1) as f32 - fx0).min(wsum_f).max(0.0);
                                let wr_f = if i1 > i0 + 1 {
                                    (fx1 - (i1 - 1) as f32).min(wsum_f).max(0.0)
                                } else {
                                    0.0
                                };
                                let wl = (wl_f * 256.0 + 0.5).round() as u32;
                                let wr = (wr_f * 256.0 + 0.5).round() as u32;
                                let mid = i1.saturating_sub(i0 + 2) as u32 * 256;
                                let wsum = (wl + mid + wr).max(1);
                                RotSpanQ8 {
                                    i0,
                                    i1,
                                    wl,
                                    wr,
                                    inv_wsum: 1.0 / (wsum as f32),
                                    valid: true,
                                }
                            })
                            .collect();
                        let use_u32_acc = fp_x <= 12.0 && fp_y <= 12.0;
                        const BAND_H: usize = 16;
                        let render_rot_band = |bi: usize, band: &mut [u8]| {
                            let y0_b = bi * BAND_H;
                            let bh = (band.len() / row_stride).min(h - y0_b);
                            let mut any_valid_y = false;
                            for ly in 0..bh {
                                let row = &mut band[ly * row_stride..(ly + 1) * row_stride];
                                let chunks = row.as_chunks_mut::<4>().0;
                                if !row_q8[y0_b + ly].valid {
                                    chunks.fill(bg_bytes);
                                } else {
                                    any_valid_y = true;
                                    chunks[..pr[0]].fill(bg_bytes);
                                    chunks[pr[2]..].fill(bg_bytes);
                                }
                            }
                            if !any_valid_y {
                                return;
                            }
                            for (dx, csp) in col_q8.iter().enumerate() {
                                let gx = pr[0] + dx;
                                if !csp.valid {
                                    for ly in 0..bh {
                                        if row_q8[y0_b + ly].valid {
                                            let off = ly * row_stride + gx * 4;
                                            band[off..off + 4].copy_from_slice(&bg_bytes);
                                        }
                                    }
                                    continue;
                                }
                                let has_r = csp.i1 > csp.i0 + 1;
                                let inv_wy = csp.inv_wsum;
                                if use_u32_acc {
                                    let mut acc = [[0u32; 4]; BAND_H];
                                    for sy in csp.i0..csp.i1 {
                                        let wy = if sy == csp.i0 {
                                            csp.wl
                                        } else if has_r && sy == csp.i1 - 1 {
                                            csp.wr
                                        } else {
                                            256u32
                                        };
                                        let row_off = sy * iw_u * 4;
                                        for ly in 0..bh {
                                            let rsp = row_q8[y0_b + ly];
                                            if !rsp.valid {
                                                continue;
                                            }
                                            let o0 = row_off + rsp.i0 * 4;
                                            let mut rr = sl[o0] as u32 * rsp.wl;
                                            let mut rg = sl[o0 + 1] as u32 * rsp.wl;
                                            let mut rb = sl[o0 + 2] as u32 * rsp.wl;
                                            let mut ra = sl[o0 + 3] as u32 * rsp.wl;
                                            if rsp.i1 > rsp.i0 + 1 {
                                                if rsp.i1 > rsp.i0 + 2 {
                                                    let (mut ir, mut ig, mut ib, mut ia) =
                                                        (0u32, 0u32, 0u32, 0u32);
                                                    for px in sl[row_off + (rsp.i0 + 1) * 4
                                                        ..row_off + (rsp.i1 - 1) * 4]
                                                        .as_chunks::<4>()
                                                        .0
                                                    {
                                                        ir += px[0] as u32;
                                                        ig += px[1] as u32;
                                                        ib += px[2] as u32;
                                                        ia += px[3] as u32;
                                                    }
                                                    rr += ir << 8;
                                                    rg += ig << 8;
                                                    rb += ib << 8;
                                                    ra += ia << 8;
                                                }
                                                let oe = row_off + (rsp.i1 - 1) * 4;
                                                rr += sl[oe] as u32 * rsp.wr;
                                                rg += sl[oe + 1] as u32 * rsp.wr;
                                                rb += sl[oe + 2] as u32 * rsp.wr;
                                                ra += sl[oe + 3] as u32 * rsp.wr;
                                            }
                                            acc[ly][0] += rr * wy;
                                            acc[ly][1] += rg * wy;
                                            acc[ly][2] += rb * wy;
                                            acc[ly][3] += ra * wy;
                                        }
                                    }
                                    for ly in 0..bh {
                                        let rsp = row_q8[y0_b + ly];
                                        if !rsp.valid {
                                            continue;
                                        }
                                        let inv = inv_wy * rsp.inv_wsum;
                                        let a = (acc[ly][3] as f32 * inv + 0.5).min(255.0) as u8;
                                        let off = ly * row_stride + gx * 4;
                                        if a == 255 {
                                            band[off] =
                                                (acc[ly][0] as f32 * inv + 0.5).min(255.0) as u8;
                                            band[off + 1] =
                                                (acc[ly][1] as f32 * inv + 0.5).min(255.0) as u8;
                                            band[off + 2] =
                                                (acc[ly][2] as f32 * inv + 0.5).min(255.0) as u8;
                                            band[off + 3] = 255;
                                        } else if a == 0 {
                                            band[off..off + 4].copy_from_slice(&bg_bytes);
                                        } else {
                                            let ia = 255u32 - a as u32;
                                            let r =
                                                (acc[ly][0] as f32 * inv + 0.5).min(255.0) as u8;
                                            let g =
                                                (acc[ly][1] as f32 * inv + 0.5).min(255.0) as u8;
                                            let b =
                                                (acc[ly][2] as f32 * inv + 0.5).min(255.0) as u8;
                                            band[off] = r.saturating_add(div255_round(
                                                bg_bytes[0] as u32 * ia,
                                            ));
                                            band[off + 1] = g.saturating_add(div255_round(
                                                bg_bytes[1] as u32 * ia,
                                            ));
                                            band[off + 2] = b.saturating_add(div255_round(
                                                bg_bytes[2] as u32 * ia,
                                            ));
                                            band[off + 3] = 255;
                                        }
                                    }
                                } else {
                                    let mut acc = [[0u64; 4]; BAND_H];
                                    for sy in csp.i0..csp.i1 {
                                        let wy = if sy == csp.i0 {
                                            csp.wl as u64
                                        } else if has_r && sy == csp.i1 - 1 {
                                            csp.wr as u64
                                        } else {
                                            256u64
                                        };
                                        let row_off = sy * iw_u * 4;
                                        for ly in 0..bh {
                                            let rsp = row_q8[y0_b + ly];
                                            if !rsp.valid {
                                                continue;
                                            }
                                            let o0 = row_off + rsp.i0 * 4;
                                            let mut rr = sl[o0] as u32 * rsp.wl;
                                            let mut rg = sl[o0 + 1] as u32 * rsp.wl;
                                            let mut rb = sl[o0 + 2] as u32 * rsp.wl;
                                            let mut ra = sl[o0 + 3] as u32 * rsp.wl;
                                            if rsp.i1 > rsp.i0 + 1 {
                                                if rsp.i1 > rsp.i0 + 2 {
                                                    let (mut ir, mut ig, mut ib, mut ia) =
                                                        (0u32, 0u32, 0u32, 0u32);
                                                    for px in sl[row_off + (rsp.i0 + 1) * 4
                                                        ..row_off + (rsp.i1 - 1) * 4]
                                                        .as_chunks::<4>()
                                                        .0
                                                    {
                                                        ir += px[0] as u32;
                                                        ig += px[1] as u32;
                                                        ib += px[2] as u32;
                                                        ia += px[3] as u32;
                                                    }
                                                    rr += ir << 8;
                                                    rg += ig << 8;
                                                    rb += ib << 8;
                                                    ra += ia << 8;
                                                }
                                                let oe = row_off + (rsp.i1 - 1) * 4;
                                                rr += sl[oe] as u32 * rsp.wr;
                                                rg += sl[oe + 1] as u32 * rsp.wr;
                                                rb += sl[oe + 2] as u32 * rsp.wr;
                                                ra += sl[oe + 3] as u32 * rsp.wr;
                                            }
                                            acc[ly][0] += rr as u64 * wy;
                                            acc[ly][1] += rg as u64 * wy;
                                            acc[ly][2] += rb as u64 * wy;
                                            acc[ly][3] += ra as u64 * wy;
                                        }
                                    }
                                    for ly in 0..bh {
                                        let rsp = row_q8[y0_b + ly];
                                        if !rsp.valid {
                                            continue;
                                        }
                                        let inv = inv_wy * rsp.inv_wsum;
                                        let a = (acc[ly][3] as f32 * inv + 0.5).min(255.0) as u8;
                                        let off = ly * row_stride + gx * 4;
                                        if a == 255 {
                                            band[off] =
                                                (acc[ly][0] as f32 * inv + 0.5).min(255.0) as u8;
                                            band[off + 1] =
                                                (acc[ly][1] as f32 * inv + 0.5).min(255.0) as u8;
                                            band[off + 2] =
                                                (acc[ly][2] as f32 * inv + 0.5).min(255.0) as u8;
                                            band[off + 3] = 255;
                                        } else if a == 0 {
                                            band[off..off + 4].copy_from_slice(&bg_bytes);
                                        } else {
                                            let ia = 255u32 - a as u32;
                                            let r =
                                                (acc[ly][0] as f32 * inv + 0.5).min(255.0) as u8;
                                            let g =
                                                (acc[ly][1] as f32 * inv + 0.5).min(255.0) as u8;
                                            let b =
                                                (acc[ly][2] as f32 * inv + 0.5).min(255.0) as u8;
                                            band[off] = r.saturating_add(div255_round(
                                                bg_bytes[0] as u32 * ia,
                                            ));
                                            band[off + 1] = g.saturating_add(div255_round(
                                                bg_bytes[1] as u32 * ia,
                                            ));
                                            band[off + 2] = b.saturating_add(div255_round(
                                                bg_bytes[2] as u32 * ia,
                                            ));
                                            band[off + 3] = 255;
                                        }
                                    }
                                }
                            }
                        };
                        #[cfg(not(target_arch = "wasm32"))]
                        pedefeitor_core::EnginePools::global().install_primary(|| {
                            out_rgba[..npix * 4]
                                .par_chunks_mut(BAND_H * row_stride)
                                .enumerate()
                                .for_each(|(bi, b)| render_rot_band(bi, b));
                        });
                        #[cfg(target_arch = "wasm32")]
                        for (bi, b) in out_rgba[..npix * 4]
                            .chunks_mut(BAND_H * row_stride)
                            .enumerate()
                        {
                            render_rot_band(bi, b);
                        }
                        return;
                    }
                    #[cfg(not(target_arch = "wasm32"))]
                    pedefeitor_core::EnginePools::global().install_primary(|| {
                        out_rgba[..npix * 4]
                            .par_chunks_mut(row_stride)
                            .enumerate()
                            .for_each(|(y, r)| render_row(y, r));
                    });
                    #[cfg(target_arch = "wasm32")]
                    for (y, r) in out_rgba[..npix * 4].chunks_mut(row_stride).enumerate() {
                        render_row(y, r);
                    }
                    return;
                }
                _ => {}
            }
        }
    }

    // Pre-build row-strip edge buckets for any sidecar `DirectPathData` (empty on 99% of pages!).
    let mut dp_is_clip = vec![false; page.direct_paths.len()];
    for ex in page.instance_extras.values() {
        if let InstanceExtra::ClipDirectPath(dp_i) = ex
            && let Some(slot) = dp_is_clip.get_mut(*dp_i as usize)
        {
            *slot = true;
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    let prepared_dps: Vec<PreparedDirectPath> = if page.direct_paths.len() >= 4 {
        pedefeitor_core::EnginePools::global().install_primary(|| {
            page.direct_paths
                .par_iter()
                .enumerate()
                .map(|(i, dp)| {
                    PreparedDirectPath::build(
                        dp,
                        tiles_y,
                        w,
                        h,
                        dp_is_clip[i],
                        unit_view,
                        zoom,
                        pan,
                    )
                })
                .collect()
        })
    } else {
        page.direct_paths
            .iter()
            .enumerate()
            .map(|(i, dp)| {
                PreparedDirectPath::build(dp, tiles_y, w, h, dp_is_clip[i], unit_view, zoom, pan)
            })
            .collect()
    };
    #[cfg(target_arch = "wasm32")]
    let prepared_dps: Vec<PreparedDirectPath> = page
        .direct_paths
        .iter()
        .enumerate()
        .map(|(i, dp)| {
            PreparedDirectPath::build(dp, tiles_y, w, h, dp_is_clip[i], unit_view, zoom, pan)
        })
        .collect();

    let bg = unpack_premul_rgba8(bg_u32);
    let row_stride_bytes = w * 4;
    let glyph_cache = build_page_glyph_mask_cache(page, atlas, start_inst, zoom, pan);

    // Fast streaming parallel tile-row path for deep chained `W n` clip sequences (`>= 16`
    // `CLIP_INTERSECT` ops): normal pages with 1..15 nested clips stay on the fast CSR
    // tile path (`eval_single_tile` handles `CLIP_INTERSECT` natively with glyph mask caching).
    let clip_intersect_count = instances[start_inst..]
        .iter()
        .filter(|inst| {
            inst.kind() == Some(PrimKind::ClipPush)
                && (inst.flags() & prim_flags::CLIP_INTERSECT) != 0
        })
        .count();
    if clip_intersect_count >= 16 {
        render_page_with_clip_intersect(
            page,
            atlas,
            &prepared_dps,
            glyph_cache.as_ref(),
            out_rgba,
            w,
            h,
            tiles_x,
            tiles_y,
            inv_sx,
            inv_sy,
            zoom,
            pan,
            bg,
            bg_bytes,
            row_stride_bytes,
        );
        return;
    }

    // Optional sparse 1:1 cached Form `ImageQuad` non-empty tile masks (skips transparent
    // interior tiles during Pass 1 and Pass 2 binning).
    let transforms_sl = page.transforms.as_slice();
    let get_sparse_img_mask =
        |inst: &pedefeitor_core::PrimitiveInstance| -> Option<(&[u64], usize)> {
            if !unit_view || inst.kind() != Some(PrimKind::ImageQuad) {
                return None;
            }
            if (inst.flags() & prim_flags::STROKED_OR_MASK) != 0 {
                return None;
            }
            let Some(TransducedImage::Rgba8 {
                width: iw,
                height: ih,
                nonempty_tiles: Some(bits),
                ..
            }) = page.images.get(inst.payload_a as usize)
            else {
                return None;
            };
            let tr = transforms_sl.get(inst.inv_ctm_idx as usize)?;
            if tr.m[1].abs() >= 1e-6 || tr.m[2].abs() >= 1e-6 {
                return None;
            }
            // Require 1:1 upright pixel-aligned match: `u = px / iw`, `v = py / ih` (origin at `(0, 0)`).
            let fw = *iw as f32;
            let fh = *ih as f32;
            if (tr.m[0] * fw - 1.0).abs() < 1e-3
                && (tr.m[3] * fh + 1.0).abs() < 1e-3
                && tr.m[4].abs() < 1e-3
                && (tr.m[5] - 1.0).abs() < 1e-3
            {
                Some((bits.as_slice(), (*iw as usize).div_ceil(16)))
            } else {
                None
            }
        };

    // Coalesce consecutive identical root-group `Normal`-blend `SdfRect` / `SdfLineCapsule`
    // draws using the exact Porter-Duff SrcOver power law `1 - (1 - p)^k` before tile binning.
    let mut inst_repeat_count: Vec<u32> = Vec::new();
    if instances.len() >= start_inst + 16 {
        let is_coalesce_eligible = |ii: usize| -> bool {
            if skip_noop_group.get(ii).copied().unwrap_or(false) {
                return false;
            }
            let ins = instances[ii];
            matches!(
                ins.kind(),
                Some(PrimKind::SdfRect | PrimKind::SdfLineCapsule)
            ) && ins.blend_mode() == PdfBlendMode::Normal
                && ins.slot() == 0
                && (ins.flags() & prim_flags::PAINT_INDIRECT) == 0
                && (page.instance_extras.is_empty()
                    || !page.instance_extras.contains_key(&(ii as u32)))
        };
        let same_coalesce_prim = |a_idx: usize, b_idx: usize| -> bool {
            let a = instances[a_idx];
            let b = instances[b_idx];
            if a.kind_blend_meta != b.kind_blend_meta
                || a.paint_or_color != b.paint_or_color
                || a.payload_a != b.payload_a
                || a.aux_f16 != b.aux_f16
                || a.bbox_q12_4 != b.bbox_q12_4
            {
                return false;
            }
            let am_a = inst_alpha_mul.get(a_idx).copied().unwrap_or(1.0);
            let am_b = inst_alpha_mul.get(b_idx).copied().unwrap_or(1.0);
            if am_a.to_bits() != am_b.to_bits() {
                return false;
            }
            let sm_a = page.instance_smasks.get(a_idx).copied().unwrap_or(u16::MAX);
            let sm_b = page.instance_smasks.get(b_idx).copied().unwrap_or(u16::MAX);
            if sm_a != sm_b {
                return false;
            }
            let Some(ta) = transforms_sl.get(a.inv_ctm_idx as usize) else {
                return false;
            };
            let Some(tb) = transforms_sl.get(b.inv_ctm_idx as usize) else {
                return false;
            };
            ta.m.iter()
                .zip(tb.m.iter())
                .all(|(x, y)| x.to_bits() == y.to_bits())
                && ta.px_scale[0].to_bits() == tb.px_scale[0].to_bits()
                && ta.px_scale[1].to_bits() == tb.px_scale[1].to_bits()
        };
        let mut run_head: Option<usize> = None;
        for ii in start_inst..instances.len() {
            if let Some(head) = run_head
                && is_coalesce_eligible(ii)
                && same_coalesce_prim(head, ii)
            {
                if inst_repeat_count.is_empty() {
                    inst_repeat_count.resize(instances.len(), 1);
                }
                inst_repeat_count[head] = inst_repeat_count[head].saturating_add(1);
                inst_repeat_count[ii] = 0;
            } else {
                run_head = is_coalesce_eligible(ii).then_some(ii);
            }
        }
    }

    // Pass 1: Resolve balanced tile-rect bounds for every instance (guaranteeing matched
    // ClipPush/ClipPop and GroupPush/GroupPop inside every tile!) and count per-tile ops.
    let mut inst_tile_rects: Vec<[u16; 4]> = Vec::with_capacity(instances.len());
    inst_tile_rects.resize(start_inst, [0, 0, 0, 0]);
    let mut clip_rect_stack: SmallVec<[[usize; 4]; 16]> = SmallVec::new();
    let mut group_rect_stack: SmallVec<[[usize; 4]; 16]> = SmallVec::new();
    let mut tile_counts = vec![0u32; total_tiles];
    let mut has_any_sparse_img = false;
    let mut has_any_sparse_dp = false;
    let mut has_any_rect_hole = false;
    let z_iso_bin = (zoom[0] * zoom[1]).max(1e-6).sqrt();
    // Strictly zero-coverage hollow interior tile rectangle `[hx0, hy0, hx1, hy1]` of an
    // axis-aligned stroked `SdfRect` (skips empty interior tiles during Pass 1 & Pass 2 binning).
    let get_stroked_rect_hole = |inst: &pedefeitor_core::PrimitiveInstance| -> Option<[usize; 4]> {
        if inst.kind() != Some(PrimKind::SdfRect)
            || (inst.flags() & prim_flags::STROKED_OR_MASK) == 0
        {
            return None;
        }
        let tr = transforms_sl.get(inst.inv_ctm_idx as usize)?;
        if tr.m[1].abs() >= 1e-6
            || tr.m[2].abs() >= 1e-6
            || tr.m[0].abs() <= 1e-9
            || tr.m[3].abs() <= 1e-9
        {
            return None;
        }
        let inv_a = 1.0 / tr.m[0];
        let inv_d = 1.0 / tr.m[3];
        let px_a0 = (-tr.m[4] * inv_a) * zoom[0] + pan[0];
        let px_a1 = ((1.0 - tr.m[4]) * inv_a) * zoom[0] + pan[0];
        let py_a0 = (-tr.m[5] * inv_d) * zoom[1] + pan[1];
        let py_a1 = ((1.0 - tr.m[5]) * inv_d) * zoom[1] + pan[1];
        let rx0 = px_a0.min(px_a1);
        let rx1 = px_a0.max(px_a1);
        let ry0 = py_a0.min(py_a1);
        let ry1 = py_a0.max(py_a1);
        let hw = (f16::from_bits(inst.aux_f16[0]).to_f32() * z_iso_bin).max(0.0);
        let in_x0 = rx0 + hw + 1.5;
        let in_x1 = rx1 - hw - 1.5;
        let in_y0 = ry0 + hw + 1.5;
        let in_y1 = ry1 - hw - 1.5;
        if in_x1 <= in_x0 + TILE_SIZE as f32 || in_y1 <= in_y0 + TILE_SIZE as f32 {
            return None;
        }
        let hx0 = ((in_x0.ceil().max(0.0) as usize).div_ceil(TILE_SIZE)).min(tiles_x);
        let hx1 = ((in_x1.floor().max(0.0) as usize) >> TILE_SHIFT).min(tiles_x);
        let hy0 = ((in_y0.ceil().max(0.0) as usize).div_ceil(TILE_SIZE)).min(tiles_y);
        let hy1 = ((in_y1.floor().max(0.0) as usize) >> TILE_SHIFT).min(tiles_y);
        if hx0 < hx1 && hy0 < hy1 {
            Some([hx0, hy0, hx1, hy1])
        } else {
            None
        }
    };
    let get_sparse_dp = |ii: usize| -> Option<&SparseTileCov> {
        if !unit_view || page.instance_extras.is_empty() {
            return None;
        }
        if let Some(InstanceExtra::DirectPath(dp_i)) = page.instance_extras.get(&(ii as u32)) {
            prepared_dps
                .get(*dp_i as usize)
                .and_then(|p| p.sparse_cov.as_ref())
        } else {
            None
        }
    };

    for (ii, inst) in instances.iter().enumerate().skip(start_inst) {
        if skip_noop_group.get(ii).copied().unwrap_or(false)
            || inst_repeat_count.get(ii).copied().unwrap_or(1) == 0
        {
            inst_tile_rects.push([0, 0, 0, 0]);
            continue;
        }
        let Some(kind) = inst.kind() else {
            inst_tile_rects.push([0, 0, 0, 0]);
            continue;
        };
        let rect = match kind {
            PrimKind::ClipPush => {
                if (inst.flags() & prim_flags::CLIP_INTERSECT) != 0 {
                    // `CLIP_INTERSECT` refines the top clip slot in place with NO matching
                    // `ClipPop`! Bin it into the full active parent clip rect so every tile
                    // inside the parent clip evaluates the intersection cleanly (including tiles
                    // outside the new clip's bbox, which must mark `clip_dead_depth`).
                    clip_rect_stack.last().copied().unwrap_or([0, 0, 0, 0])
                } else {
                    let pr = inst_pixel_rect(inst.bbox_q12_4, inv_sx, inv_sy, zoom, pan, w, h);
                    let mut tr = [
                        pr[0] >> TILE_SHIFT,
                        pr[1] >> TILE_SHIFT,
                        pr[2].div_ceil(TILE_SIZE).min(tiles_x),
                        pr[3].div_ceil(TILE_SIZE).min(tiles_y),
                    ];
                    if let Some(&parent) = clip_rect_stack.last() {
                        tr = [
                            tr[0].max(parent[0]),
                            tr[1].max(parent[1]),
                            tr[2].min(parent[2]),
                            tr[3].min(parent[3]),
                        ];
                    }
                    if tr[2] < tr[0] {
                        tr[2] = tr[0];
                    }
                    if tr[3] < tr[1] {
                        tr[3] = tr[1];
                    }
                    clip_rect_stack.push(tr);
                    tr
                }
            }
            PrimKind::ClipPop => clip_rect_stack.pop().unwrap_or([0, 0, 0, 0]),
            PrimKind::GroupPush => {
                let pr = inst_pixel_rect(inst.bbox_q12_4, inv_sx, inv_sy, zoom, pan, w, h);
                let mut tr = [
                    pr[0] >> TILE_SHIFT,
                    pr[1] >> TILE_SHIFT,
                    pr[2].div_ceil(TILE_SIZE).min(tiles_x),
                    pr[3].div_ceil(TILE_SIZE).min(tiles_y),
                ];
                if let Some(&parent) = group_rect_stack.last() {
                    tr = [
                        tr[0].max(parent[0]),
                        tr[1].max(parent[1]),
                        tr[2].min(parent[2]),
                        tr[3].min(parent[3]),
                    ];
                }
                if tr[2] < tr[0] {
                    tr[2] = tr[0];
                }
                if tr[3] < tr[1] {
                    tr[3] = tr[1];
                }
                group_rect_stack.push(tr);
                tr
            }
            PrimKind::GroupPop => group_rect_stack.pop().unwrap_or([0, 0, 0, 0]),
            _ => {
                let pr = inst_pixel_rect(inst.bbox_q12_4, inv_sx, inv_sy, zoom, pan, w, h);
                let mut tr = [
                    pr[0] >> TILE_SHIFT,
                    pr[1] >> TILE_SHIFT,
                    pr[2].div_ceil(TILE_SIZE).min(tiles_x),
                    pr[3].div_ceil(TILE_SIZE).min(tiles_y),
                ];
                if let Some(&cr) = clip_rect_stack.last() {
                    tr = [
                        tr[0].max(cr[0]),
                        tr[1].max(cr[1]),
                        tr[2].min(cr[2]),
                        tr[3].min(cr[3]),
                    ];
                }
                if let Some(&gr) = group_rect_stack.last() {
                    tr = [
                        tr[0].max(gr[0]),
                        tr[1].max(gr[1]),
                        tr[2].min(gr[2]),
                        tr[3].min(gr[3]),
                    ];
                }
                if tr[2] < tr[0] {
                    tr[2] = tr[0];
                }
                if tr[3] < tr[1] {
                    tr[3] = tr[1];
                }
                tr
            }
        };

        inst_tile_rects.push([
            rect[0] as u16,
            rect[1] as u16,
            rect[2] as u16,
            rect[3] as u16,
        ]);
        if let Some((bits, img_tx)) = get_sparse_img_mask(inst) {
            has_any_sparse_img = true;
            for ty in rect[1]..rect[3] {
                let row_off = ty * tiles_x;
                let irow_off = ty * img_tx;
                for tx in rect[0]..rect[2] {
                    let itid = irow_off + tx;
                    if (bits[itid >> 6] >> (itid & 63)) & 1 != 0 {
                        tile_counts[row_off + tx] += 1;
                    }
                }
            }
        } else if let Some(sc) = get_sparse_dp(ii) {
            has_any_sparse_dp = true;
            let ty_lo = rect[1].max(sc.ty0);
            let ty_hi = rect[3].min(sc.ty0 + sc.span_ty);
            let tx_lo = rect[0].max(sc.tx0);
            let tx_hi = rect[2].min(sc.tx0 + sc.span_tx);
            for ty in ty_lo..ty_hi {
                let row_off = ty * tiles_x;
                let s_off = (ty - sc.ty0) * sc.span_tx;
                for tx in tx_lo..tx_hi {
                    if sc.states[s_off + (tx - sc.tx0)] != 0 {
                        tile_counts[row_off + tx] += 1;
                    }
                }
            }
        } else if let Some(h_rect) = get_stroked_rect_hole(inst) {
            has_any_rect_hole = true;
            let hx0 = h_rect[0].max(rect[0]).min(rect[2]);
            let hx1 = h_rect[2].max(hx0).min(rect[2]);
            let hy0 = h_rect[1].max(rect[1]).min(rect[3]);
            let hy1 = h_rect[3].max(hy0).min(rect[3]);
            for ty in rect[1]..rect[3] {
                let row_off = ty * tiles_x;
                if ty >= hy0 && ty < hy1 {
                    for tx in rect[0]..hx0 {
                        tile_counts[row_off + tx] += 1;
                    }
                    for tx in hx1..rect[2] {
                        tile_counts[row_off + tx] += 1;
                    }
                } else {
                    for tx in rect[0]..rect[2] {
                        tile_counts[row_off + tx] += 1;
                    }
                }
            }
        } else {
            for ty in rect[1]..rect[3] {
                let row_off = ty * tiles_x;
                for tx in rect[0]..rect[2] {
                    tile_counts[row_off + tx] += 1;
                }
            }
        }
    }

    // Pass 2: Build flat CSR tile command list.
    let mut tile_offsets = vec![0u32; total_tiles + 1];
    let mut total_binned = 0u32;
    for (i, &c) in tile_counts.iter().enumerate() {
        tile_offsets[i] = total_binned;
        total_binned += c;
    }
    tile_offsets[total_tiles] = total_binned;

    let mut tile_cursors = tile_offsets[..total_tiles].to_vec();
    let mut tile_ops = vec![0u32; total_binned as usize];
    for (inst_idx, r) in inst_tile_rects.iter().enumerate() {
        if r[0] >= r[2] || r[1] >= r[3] {
            continue;
        }
        let idx_u32 = inst_idx as u32;
        if has_any_sparse_img
            && let Some((bits, img_tx)) = get_sparse_img_mask(&instances[inst_idx])
        {
            for ty in (r[1] as usize)..(r[3] as usize) {
                let row_off = ty * tiles_x;
                let irow_off = ty * img_tx;
                for tx in (r[0] as usize)..(r[2] as usize) {
                    let itid = irow_off + tx;
                    if (bits[itid >> 6] >> (itid & 63)) & 1 != 0 {
                        let tid = row_off + tx;
                        let pos = tile_cursors[tid] as usize;
                        tile_ops[pos] = idx_u32;
                        tile_cursors[tid] = (pos + 1) as u32;
                    }
                }
            }
        } else if has_any_sparse_dp && let Some(sc) = get_sparse_dp(inst_idx) {
            let ty_lo = (r[1] as usize).max(sc.ty0);
            let ty_hi = (r[3] as usize).min(sc.ty0 + sc.span_ty);
            let tx_lo = (r[0] as usize).max(sc.tx0);
            let tx_hi = (r[2] as usize).min(sc.tx0 + sc.span_tx);
            for ty in ty_lo..ty_hi {
                let row_off = ty * tiles_x;
                let s_off = (ty - sc.ty0) * sc.span_tx;
                for tx in tx_lo..tx_hi {
                    if sc.states[s_off + (tx - sc.tx0)] != 0 {
                        let tid = row_off + tx;
                        let pos = tile_cursors[tid] as usize;
                        tile_ops[pos] = idx_u32;
                        tile_cursors[tid] = (pos + 1) as u32;
                    }
                }
            }
        } else if has_any_rect_hole
            && let Some(h_rect) = get_stroked_rect_hole(&instances[inst_idx])
        {
            let r0 = r[0] as usize;
            let r1 = r[1] as usize;
            let r2 = r[2] as usize;
            let r3 = r[3] as usize;
            let hx0 = h_rect[0].max(r0).min(r2);
            let hx1 = h_rect[2].max(hx0).min(r2);
            let hy0 = h_rect[1].max(r1).min(r3);
            let hy1 = h_rect[3].max(hy0).min(r3);
            for ty in r1..r3 {
                let row_off = ty * tiles_x;
                if ty >= hy0 && ty < hy1 {
                    for tx in r0..hx0 {
                        let tid = row_off + tx;
                        let pos = tile_cursors[tid] as usize;
                        tile_ops[pos] = idx_u32;
                        tile_cursors[tid] = (pos + 1) as u32;
                    }
                    for tx in hx1..r2 {
                        let tid = row_off + tx;
                        let pos = tile_cursors[tid] as usize;
                        tile_ops[pos] = idx_u32;
                        tile_cursors[tid] = (pos + 1) as u32;
                    }
                } else {
                    for tx in r0..r2 {
                        let tid = row_off + tx;
                        let pos = tile_cursors[tid] as usize;
                        tile_ops[pos] = idx_u32;
                        tile_cursors[tid] = (pos + 1) as u32;
                    }
                }
            }
        } else {
            for ty in (r[1] as usize)..(r[3] as usize) {
                let row_off = ty * tiles_x;
                for tx in (r[0] as usize)..(r[2] as usize) {
                    let tid = row_off + tx;
                    let pos = tile_cursors[tid] as usize;
                    tile_ops[pos] = idx_u32;
                    tile_cursors[tid] = (pos + 1) as u32;
                }
            }
        }
    }

    let bg = unpack_premul_rgba8(bg_u32);
    let row_stride_bytes = w * 4;
    // Preserve full `f32` tile compositing whenever the page carries high-precision
    // `Rgba16Straight` layers (such as coalesced analytical ribbon layers or cached recursive
    // blend-DAG Form XObjects), so 16-bit compositing is never quantized to `u8` mid-stack.
    let has_rgba16 = page
        .images
        .iter()
        .any(|im| matches!(im, TransducedImage::Rgba16Straight { .. }));
    let can_use_u8_tile = all_normal_no_groups
        && !has_rgba16
        && !page.has_smask
        && page.soft_masks.is_empty()
        && bg_bytes[3] == 255;

    let uniform_bg_byte =
        (bg_bytes[0] == bg_bytes[1] && bg_bytes[1] == bg_bytes[2] && bg_bytes[2] == bg_bytes[3])
            .then_some(bg_bytes[0]);

    let render_tile_row = |ty: usize, band_rgba: &mut [u8], scratch: &mut TileScratch| {
        let y0 = ty << TILE_SHIFT;
        let tile_h = (h - y0).min(TILE_SIZE);
        let row_tid0 = ty * tiles_x;
        // Whole-strip fast `memset` when an entire 16-px band has zero binned primitives!
        if tile_offsets[row_tid0] == tile_offsets[row_tid0 + tiles_x] {
            if let Some(b) = uniform_bg_byte {
                band_rgba.fill(b);
            } else {
                for px in band_rgba.as_chunks_mut::<4>().0 {
                    *px = bg_bytes;
                }
            }
            return;
        }
        let mut tx = 0usize;
        while tx < tiles_x {
            let tid = row_tid0 + tx;
            let o0 = tile_offsets[tid] as usize;
            let o1 = tile_offsets[tid + 1] as usize;
            if o0 == o1 {
                // Coalesce contiguous runs of empty background tiles into one `memset` per row!
                let run_start = tx;
                tx += 1;
                while tx < tiles_x && tile_offsets[row_tid0 + tx] == tile_offsets[row_tid0 + tx + 1]
                {
                    tx += 1;
                }
                let x0 = run_start << TILE_SHIFT;
                let x1 = (tx << TILE_SHIFT).min(w);
                if let Some(b) = uniform_bg_byte {
                    if run_start == 0 && tx == tiles_x {
                        band_rgba[..tile_h * row_stride_bytes].fill(b);
                    } else {
                        for ly in 0..tile_h {
                            band_rgba
                                [ly * row_stride_bytes + x0 * 4..ly * row_stride_bytes + x1 * 4]
                                .fill(b);
                        }
                    }
                } else {
                    for ly in 0..tile_h {
                        let row = &mut band_rgba
                            [ly * row_stride_bytes + x0 * 4..ly * row_stride_bytes + x1 * 4];
                        for px in row.as_chunks_mut::<4>().0 {
                            *px = bg_bytes;
                        }
                    }
                }
                continue;
            }
            let cur_tx = tx;
            let x0 = cur_tx << TILE_SHIFT;
            let tile_w = (w - x0).min(TILE_SIZE);
            tx += 1;
            // Opaque full-tile `SdfRect` occlusion culling & clip-only no-draw tile bypass
            // (skips `TileScratch` and obscured background ops on fully covered tiles):
            let tile_slice = &tile_ops[o0..o1];
            let is_opaque_full_tile_rect = |ii: usize| -> Option<[u8; 4]> {
                let inst = instances[ii];
                if inst.kind() == Some(PrimKind::SdfRect)
                    && inst.blend_mode() == PdfBlendMode::Normal
                    && (inst.flags() & (prim_flags::STROKED_OR_MASK | prim_flags::PAINT_INDIRECT))
                        == 0
                    && (inst.paint_or_color >> 24) == 255
                    && inst_alpha_mul.get(ii).copied().unwrap_or(1.0) >= 0.9999
                    && (page.instance_extras.is_empty()
                        || !page.instance_extras.contains_key(&(ii as u32)))
                    && page.instance_smasks.get(ii).copied().unwrap_or(u16::MAX) == u16::MAX
                    && let Some(tr) = transforms_sl.get(inst.inv_ctm_idx as usize)
                    && tr.m[1].abs() < 1e-6
                    && tr.m[2].abs() < 1e-6
                    && tr.m[0].abs() > 1e-9
                    && tr.m[3].abs() > 1e-9
                {
                    let inv_a = 1.0 / tr.m[0];
                    let inv_d = 1.0 / tr.m[3];
                    let px_a0 = (-tr.m[4] * inv_a) * zoom[0] + pan[0];
                    let px_a1 = ((1.0 - tr.m[4]) * inv_a) * zoom[0] + pan[0];
                    let py_a0 = (-tr.m[5] * inv_d) * zoom[1] + pan[1];
                    let py_a1 = ((1.0 - tr.m[5]) * inv_d) * zoom[1] + pan[1];
                    let cb = inst_clip_bounds(inst.bbox_q12_4, inv_sx, inv_sy, zoom, pan);
                    let rx0 = px_a0.min(px_a1).max(cb[0]);
                    let rx1 = px_a0.max(px_a1).min(cb[2]);
                    let ry0 = py_a0.min(py_a1).max(cb[1]);
                    let ry1 = py_a0.max(py_a1).min(cb[3]);
                    if rx0 <= x0 as f32
                        && ry0 <= y0 as f32
                        && rx1 >= (x0 + tile_w) as f32
                        && ry1 >= (y0 + tile_h) as f32
                    {
                        return Some(inst.paint_or_color.to_le_bytes());
                    }
                }
                None
            };
            if tile_slice.len() == 1 {
                if let Some(fill_bytes) = is_opaque_full_tile_rect(tile_slice[0] as usize) {
                    for ly in 0..tile_h {
                        let row = &mut band_rgba[ly * row_stride_bytes + x0 * 4
                            ..ly * row_stride_bytes + (x0 + tile_w) * 4];
                        for px in row.as_chunks_mut::<4>().0 {
                            *px = fill_bytes;
                        }
                    }
                    continue;
                }
            } else if tile_slice.len() <= 8
                && tile_slice.iter().all(|&op| {
                    matches!(
                        instances[op as usize].kind(),
                        Some(PrimKind::ClipPush | PrimKind::ClipPop)
                    )
                })
            {
                for ly in 0..tile_h {
                    let row = &mut band_rgba
                        [ly * row_stride_bytes + x0 * 4..ly * row_stride_bytes + (x0 + tile_w) * 4];
                    for px in row.as_chunks_mut::<4>().0 {
                        *px = bg_bytes;
                    }
                }
                continue;
            }
            let tile_can_u8 = bg_bytes[3] == 255
                && !has_rgba16
                && (can_use_u8_tile
                    || tile_slice.iter().all(|&i| {
                        let ins = instances[i as usize];
                        if ins.blend_mode() != PdfBlendMode::Normal
                            || matches!(ins.kind(), Some(PrimKind::GroupPush | PrimKind::GroupPop))
                        {
                            return false;
                        }
                        let has_sm = page
                            .instance_smasks
                            .get(i as usize)
                            .copied()
                            .unwrap_or(u16::MAX)
                            != u16::MAX;
                        if has_sm {
                            matches!(
                                ins.kind(),
                                Some(
                                    PrimKind::SdfRect
                                        | PrimKind::SdfLineCapsule
                                        | PrimKind::ImageQuad
                                        | PrimKind::ShadingQuad
                                )
                            ) && (page.instance_extras.is_empty()
                                || !page.instance_extras.contains_key(&i))
                        } else {
                            true
                        }
                    }));
            if tile_can_u8 {
                // Opaque full-tile occlusion reset: when no clips exist in this tile, scan
                // backwards for the last full-tile opaque `SdfRect` covering the entire tile!
                let mut init_bg = bg_bytes;
                let mut eff_slice = tile_slice;
                if tile_slice.len() >= 2
                    && !tile_slice.iter().any(|&op| {
                        matches!(
                            instances[op as usize].kind(),
                            Some(PrimKind::ClipPush | PrimKind::ClipPop)
                        )
                    })
                {
                    for k in (0..tile_slice.len()).rev() {
                        if let Some(fill_bytes) = is_opaque_full_tile_rect(tile_slice[k] as usize) {
                            init_bg = fill_bytes;
                            eff_slice = &tile_slice[k + 1..];
                            break;
                        }
                    }
                }
                if eff_slice.is_empty() {
                    for ly in 0..tile_h {
                        let row = &mut band_rgba[ly * row_stride_bytes + x0 * 4
                            ..ly * row_stride_bytes + (x0 + tile_w) * 4];
                        for px in row.as_chunks_mut::<4>().0 {
                            *px = init_bg;
                        }
                    }
                    continue;
                }
                let mut tile_rgba = [init_bg; TILE_PIXELS];
                eval_single_tile_u8(
                    page,
                    atlas,
                    &prepared_dps,
                    glyph_cache.as_ref(),
                    &inst_alpha_mul,
                    &inst_repeat_count,
                    eff_slice,
                    cur_tx,
                    ty,
                    x0,
                    y0,
                    tile_w,
                    tile_h,
                    w,
                    h,
                    inv_sx,
                    inv_sy,
                    zoom,
                    pan,
                    scratch,
                    &mut tile_rgba,
                );
                for ly in 0..tile_h {
                    let src_row = &tile_rgba[ly * TILE_SIZE..ly * TILE_SIZE + tile_w];
                    let dst_row = &mut band_rgba
                        [ly * row_stride_bytes + x0 * 4..ly * row_stride_bytes + (x0 + tile_w) * 4];
                    dst_row.copy_from_slice(bytemuck::cast_slice(src_row));
                }
                continue;
            }
            eval_single_tile(
                page,
                atlas,
                &prepared_dps,
                glyph_cache.as_ref(),
                &inst_alpha_mul,
                &inst_repeat_count,
                &tile_ops[o0..o1],
                cur_tx,
                ty,
                x0,
                y0,
                tile_w,
                tile_h,
                w,
                h,
                inv_sx,
                inv_sy,
                [0.0; 4],
                zoom,
                pan,
                scratch,
            );
            // Pack finished tile (`group 0`) composited onto paper backdrop `bg` (ISO 32000-1 §11.4.2):
            // Page group starts transparent so non-Normal blend modes on untouched paper blend over
            // transparent, then composites onto opaque paper `bg` once at output.
            let root = &scratch.groups[0];
            let bg_a = bg[3];
            let opaque_bg = bg_a >= 0.9999;
            let bg_c = if bg_a > 1e-6 {
                [bg[0] / bg_a, bg[1] / bg_a, bg[2] / bg_a]
            } else {
                [0.0; 3]
            };
            if opaque_bg {
                for ly in 0..tile_h {
                    let src_base = ly * TILE_SIZE;
                    let row = &mut band_rgba
                        [ly * row_stride_bytes + x0 * 4..ly * row_stride_bytes + (x0 + tile_w) * 4];
                    for (lx, dst_px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        let idx = src_base + lx;
                        let a = root.a[idx];
                        if a <= 0.0 {
                            *dst_px = bg_bytes;
                        } else if a >= 0.9999 {
                            let c = root.c[idx];
                            dst_px[0] = (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                            dst_px[1] = (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                            dst_px[2] = (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                            dst_px[3] = 255;
                        } else {
                            let c = root.c[idx];
                            let inv_a = 1.0 - a;
                            dst_px[0] =
                                ((c[0] * a + bg_c[0] * inv_a).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                            dst_px[1] =
                                ((c[1] * a + bg_c[1] * inv_a).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                            dst_px[2] =
                                ((c[2] * a + bg_c[2] * inv_a).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                            dst_px[3] = 255;
                        }
                    }
                }
            } else {
                for ly in 0..tile_h {
                    let src_base = ly * TILE_SIZE;
                    let row = &mut band_rgba
                        [ly * row_stride_bytes + x0 * 4..ly * row_stride_bytes + (x0 + tile_w) * 4];
                    for (lx, dst_px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        let idx = src_base + lx;
                        let a = root.a[idx].clamp(0.0, 1.0);
                        let c = root.c[idx];
                        let inv_a = 1.0 - a;
                        let out_a = (a + bg_a * inv_a).clamp(0.0, 1.0);
                        let out_r = (c[0] * a + bg_c[0] * bg_a * inv_a).clamp(0.0, 1.0);
                        let out_g = (c[1] * a + bg_c[1] * bg_a * inv_a).clamp(0.0, 1.0);
                        let out_b = (c[2] * a + bg_c[2] * bg_a * inv_a).clamp(0.0, 1.0);
                        dst_px[0] = (out_r * 255.0 + 0.5) as u8;
                        dst_px[1] = (out_g * 255.0 + 0.5) as u8;
                        dst_px[2] = (out_b * 255.0 + 0.5) as u8;
                        dst_px[3] = (out_a * 255.0 + 0.5) as u8;
                    }
                }
            }
        }
    };

    thread_local! {
        static TLS_TILE_SCRATCH: std::cell::RefCell<TileScratch> =
            std::cell::RefCell::new(TileScratch::new([0.0; 4]));
    }

    #[cfg(not(target_arch = "wasm32"))]
    let use_parallel = total_tiles >= 64 && (total_binned >= 64 || npix >= 256 * 256);
    #[cfg(target_arch = "wasm32")]
    let use_parallel = false;

    #[cfg(not(target_arch = "wasm32"))]
    if use_parallel {
        let strip_bytes = TILE_SIZE * row_stride_bytes;
        pedefeitor_core::EnginePools::global().install_primary(|| {
            out_rgba[..npix * 4]
                .par_chunks_mut(strip_bytes)
                .enumerate()
                .for_each(|(ty, band_rgba)| {
                    TLS_TILE_SCRATCH.with(|cell| {
                        let mut scratch = cell.borrow_mut();
                        render_tile_row(ty, band_rgba, &mut scratch);
                    });
                });
        });
    } else {
        TLS_TILE_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let strip_bytes = TILE_SIZE * row_stride_bytes;
            for (ty, band_rgba) in out_rgba[..npix * 4].chunks_mut(strip_bytes).enumerate() {
                render_tile_row(ty, band_rgba, &mut scratch);
            }
        });
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = use_parallel;
        let mut scratch = TileScratch::new(bg);
        let strip_bytes = TILE_SIZE * row_stride_bytes;
        for (ty, band_rgba) in out_rgba[..npix * 4].chunks_mut(strip_bytes).enumerate() {
            render_tile_row(ty, band_rgba, &mut scratch);
        }
    }
}

/// Parallel per-tile-row smart binner + evaluator for pages with chained `CLIP_INTERSECT`
/// sequences: classifies each `Slug` clip per `16×16` tile via `classify_slug_box`, immediately
/// kills `TILE_EMPTY` tiles, skips `TILE_FULL` no-op intersections, and performs opaque full-tile
/// `SdfRect` occlusion culling without allocating a monolithic `tile_ops` buffer.
#[allow(clippy::too_many_arguments)]
fn render_page_with_clip_intersect(
    page: &TransducedPage,
    atlas: &SlugAtlasSnapshot,
    prepared_dps: &[PreparedDirectPath],
    glyph_cache: Option<&GlyphMaskCache>,
    out_rgba: &mut [u8],
    w: usize,
    h: usize,
    tiles_x: usize,
    tiles_y: usize,
    inv_sx: f32,
    inv_sy: f32,
    zoom: [f32; 2],
    pan: [f32; 2],
    bg: [f32; 4],
    bg_bytes: [u8; 4],
    row_stride_bytes: usize,
) {
    let npix = w * h;
    let instances = page.instances.as_slice();
    let transforms = page.transforms.as_slice();
    let inv_zx = 1.0 / zoom[0].max(1e-4);
    let inv_zy = 1.0 / zoom[1].max(1e-4);

    // Precompute every instance's pixel-tile rect once so all tile rows scan a compact `[u16; 4]` slice.
    let inst_raw_rects: Vec<[u16; 4]> = instances
        .iter()
        .map(|inst| {
            let pr = inst_pixel_rect(inst.bbox_q12_4, inv_sx, inv_sy, zoom, pan, w, h);
            [
                (pr[0] >> TILE_SHIFT) as u16,
                (pr[1] >> TILE_SHIFT) as u16,
                pr[2].div_ceil(TILE_SIZE).min(tiles_x) as u16,
                pr[3].div_ceil(TILE_SIZE).min(tiles_y) as u16,
            ]
        })
        .collect();

    let bg_a = bg[3];
    let bg_c = if bg_a > 1e-6 {
        [bg[0] / bg_a, bg[1] / bg_a, bg[2] / bg_a]
    } else {
        [0.0; 3]
    };

    let process_row = |ty: usize, band_rgba: &mut [u8], scratch: &mut TileScratch| {
        let y0 = ty << TILE_SHIFT;
        let tile_h = (h - y0).min(TILE_SIZE);
        let fy0 = y0 as f32 - 1.0;
        let fy1 = (y0 + tile_h) as f32 + 1.0;

        let mut row_bins: Vec<Vec<u32>> = (0..tiles_x).map(|_| Vec::new()).collect();
        let mut row_last_struct = vec![0usize; tiles_x];
        let mut clip_dead_depth = vec![0u16; tiles_x];
        let mut clip_full_mask = vec![0u64; tiles_x];
        // (orig_tx0, orig_tx1, orig_ty0, orig_ty1, cur_tx0, cur_tx1, cur_ty0, cur_ty1)
        let mut clip_stack: SmallVec<[[usize; 8]; 16]> = SmallVec::new();
        let mut clip_cb_stack: SmallVec<[[f32; 4]; 16]> = SmallVec::new();
        let mut group_stack: SmallVec<[[usize; 4]; 16]> = SmallVec::new();
        let mut cur_clip_depth = 0u16;
        let mut cur_group_depth = 0u16;

        for (inst_idx, inst) in instances.iter().enumerate() {
            let Some(kind) = inst.kind() else {
                continue;
            };
            let rr = inst_raw_rects[inst_idx];
            let r = [
                rr[0] as usize,
                rr[1] as usize,
                rr[2] as usize,
                rr[3] as usize,
            ];
            let idx_u32 = inst_idx as u32;

            match kind {
                PrimKind::ClipPush => {
                    let flags = inst.flags();
                    let is_intersect = (flags & prim_flags::CLIP_INTERSECT) != 0;
                    let is_clip_f32 = (flags & prim_flags::CLIP_F32) != 0;
                    let even_odd = (flags & prim_flags::EVEN_ODD) != 0;
                    let is_direct = !is_clip_f32
                        && !page.instance_extras.is_empty()
                        && matches!(
                            page.instance_extras.get(&idx_u32),
                            Some(InstanceExtra::ClipDirectPath(_))
                        );

                    let classify_tile = |tx: usize, inv_m: [f32; 6]| -> u8 {
                        if is_clip_f32 {
                            let Some(cf) = page.clip_shapes_f32.get(inst.payload_a as usize) else {
                                return 0;
                            };
                            let x0 = tx << TILE_SHIFT;
                            let tile_w = (w - x0).min(TILE_SIZE);
                            let bx0 = ((x0 as f32 - 1.0) - pan[0]) * inv_zx;
                            let bx1 = (((x0 + tile_w) as f32 + 1.0) - pan[0]) * inv_zx;
                            let by0 = (fy0 - pan[1]) * inv_zy;
                            let by1 = (fy1 - pan[1]) * inv_zy;
                            return classify_clip_f32(
                                &page.clip_segs_f32,
                                cf,
                                bx0.min(bx1),
                                by0.min(by1),
                                bx0.max(bx1),
                                by0.max(by1),
                                even_odd,
                            );
                        }
                        if is_direct || (inst.payload_a as usize) >= atlas.headers.len() {
                            return 1;
                        }
                        let x0 = tx << TILE_SHIFT;
                        let tile_w = (w - x0).min(TILE_SIZE);
                        let fx0 = x0 as f32 - 1.0;
                        let fx1 = (x0 + tile_w) as f32 + 1.0;
                        let c0 = [
                            inv_m[0] * fx0 + inv_m[2] * fy0 + inv_m[4],
                            inv_m[1] * fx0 + inv_m[3] * fy0 + inv_m[5],
                        ];
                        let c1 = [
                            inv_m[0] * fx1 + inv_m[2] * fy0 + inv_m[4],
                            inv_m[1] * fx1 + inv_m[3] * fy0 + inv_m[5],
                        ];
                        let c2 = [
                            inv_m[0] * fx0 + inv_m[2] * fy1 + inv_m[4],
                            inv_m[1] * fx0 + inv_m[3] * fy1 + inv_m[5],
                        ];
                        let c3 = [
                            inv_m[0] * fx1 + inv_m[2] * fy1 + inv_m[4],
                            inv_m[1] * fx1 + inv_m[3] * fy1 + inv_m[5],
                        ];
                        let min_em = [
                            c0[0].min(c1[0]).min(c2[0]).min(c3[0]),
                            c0[1].min(c1[1]).min(c2[1]).min(c3[1]),
                        ];
                        let max_em = [
                            c0[0].max(c1[0]).max(c2[0]).max(c3[0]),
                            c0[1].max(c1[1]).max(c2[1]).max(c3[1]),
                        ];
                        classify_slug_box(atlas, inst.payload_a, min_em, max_em, even_odd)
                    };

                    if is_intersect {
                        let icb = clip_inst_unpadded_cb(page, *inst, inv_sx, inv_sy, zoom, pan);
                        if let Some(cb_top) = clip_cb_stack.last_mut() {
                            cb_top[0] = cb_top[0].max(icb[0]);
                            cb_top[1] = cb_top[1].max(icb[1]);
                            cb_top[2] = cb_top[2].min(icb[2]);
                            cb_top[3] = cb_top[3].min(icb[3]);
                        }
                        if let Some(top) = clip_stack.last_mut() {
                            let d = cur_clip_depth;
                            if ty < top[6] || ty >= top[7] || top[4] >= top[5] {
                                continue;
                            }
                            if ty < r[1] || ty >= r[3] {
                                for dd in &mut clip_dead_depth[top[4]..top[5]] {
                                    if *dd == 0 {
                                        *dd = d;
                                    }
                                }
                                top[4] = 0;
                                top[5] = 0;
                                continue;
                            }
                            let nx0 = top[4].max(r[0]);
                            let nx1 = top[5].min(r[2]).max(nx0);
                            for dd in &mut clip_dead_depth[top[4]..nx0] {
                                if *dd == 0 {
                                    *dd = d;
                                }
                            }
                            for dd in &mut clip_dead_depth[nx1..top[5]] {
                                if *dd == 0 {
                                    *dd = d;
                                }
                            }
                            top[4] = nx0;
                            top[5] = nx1;
                            if nx0 >= nx1 {
                                continue;
                            }
                            let tr = transforms
                                .get(inst.inv_ctm_idx as usize)
                                .copied()
                                .unwrap_or(TransformEntry::IDENTITY);
                            let inv_m = [
                                tr.m[0] * inv_zx,
                                tr.m[1] * inv_zx,
                                tr.m[2] * inv_zy,
                                tr.m[3] * inv_zy,
                                tr.m[4] - tr.m[0] * pan[0] * inv_zx - tr.m[2] * pan[1] * inv_zy,
                                tr.m[5] - tr.m[1] * pan[0] * inv_zx - tr.m[3] * pan[1] * inv_zy,
                            ];
                            for tx in nx0..nx1 {
                                if clip_dead_depth[tx] != 0 {
                                    continue;
                                }
                                match classify_tile(tx, inv_m) {
                                    0 => {
                                        clip_dead_depth[tx] = d;
                                        if d <= 64 {
                                            clip_full_mask[tx] &= !(1u64 << (d - 1));
                                        }
                                    }
                                    2 => {
                                        // Provably 100% inside clip -> intersecting with u64::MAX is a no-op!
                                    }
                                    _ => {
                                        if d <= 64 {
                                            clip_full_mask[tx] &= !(1u64 << (d - 1));
                                        }
                                        row_bins[tx].push(idx_u32);
                                        row_last_struct[tx] = row_bins[tx].len();
                                    }
                                }
                            }
                        }
                    } else {
                        cur_clip_depth = cur_clip_depth.saturating_add(1);
                        let d = cur_clip_depth;
                        let mut cr = r;
                        if let Some(parent) = clip_stack.last() {
                            cr = [
                                cr[0].max(parent[4]),
                                cr[1].max(parent[6]),
                                cr[2].min(parent[5]),
                                cr[3].min(parent[7]),
                            ];
                        }
                        if cr[2] < cr[0] {
                            cr[2] = cr[0];
                        }
                        if cr[3] < cr[1] {
                            cr[3] = cr[1];
                        }
                        clip_stack.push([cr[0], cr[2], cr[1], cr[3], cr[0], cr[2], cr[1], cr[3]]);
                        let mut icb = clip_inst_unpadded_cb(page, *inst, inv_sx, inv_sy, zoom, pan);
                        if let Some(pcb) = clip_cb_stack.last() {
                            icb = [
                                icb[0].max(pcb[0]),
                                icb[1].max(pcb[1]),
                                icb[2].min(pcb[2]),
                                icb[3].min(pcb[3]),
                            ];
                        }
                        clip_cb_stack.push(icb);
                        if ty >= cr[1] && ty < cr[3] && cr[0] < cr[2] {
                            let tr = transforms
                                .get(inst.inv_ctm_idx as usize)
                                .copied()
                                .unwrap_or(TransformEntry::IDENTITY);
                            let inv_m = [
                                tr.m[0] * inv_zx,
                                tr.m[1] * inv_zx,
                                tr.m[2] * inv_zy,
                                tr.m[3] * inv_zy,
                                tr.m[4] - tr.m[0] * pan[0] * inv_zx - tr.m[2] * pan[1] * inv_zy,
                                tr.m[5] - tr.m[1] * pan[0] * inv_zx - tr.m[3] * pan[1] * inv_zy,
                            ];
                            for tx in cr[0]..cr[2] {
                                row_bins[tx].push(idx_u32);
                                row_last_struct[tx] = row_bins[tx].len();
                                if clip_dead_depth[tx] == 0 {
                                    match classify_tile(tx, inv_m) {
                                        0 => {
                                            clip_dead_depth[tx] = d;
                                            if d <= 64 {
                                                clip_full_mask[tx] &= !(1u64 << (d - 1));
                                            }
                                        }
                                        2 => {
                                            if d <= 64 {
                                                clip_full_mask[tx] |= 1u64 << (d - 1);
                                            }
                                        }
                                        _ => {
                                            if d <= 64 {
                                                clip_full_mask[tx] &= !(1u64 << (d - 1));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                PrimKind::ClipPop => {
                    let popped_d = cur_clip_depth;
                    cur_clip_depth = cur_clip_depth.saturating_sub(1);
                    let _ = clip_cb_stack.pop();
                    if let Some(orig) = clip_stack.pop()
                        && ty >= orig[2]
                        && ty < orig[3]
                    {
                        for tx in orig[0]..orig[1] {
                            row_bins[tx].push(idx_u32);
                            row_last_struct[tx] = row_bins[tx].len();
                            if clip_dead_depth[tx] >= popped_d {
                                clip_dead_depth[tx] = 0;
                            }
                            if popped_d > 0 && popped_d <= 64 {
                                clip_full_mask[tx] &= !(1u64 << (popped_d - 1));
                            }
                        }
                    }
                }
                PrimKind::GroupPush => {
                    cur_group_depth = cur_group_depth.saturating_add(1);
                    let mut gr = r;
                    if let Some(&parent) = group_stack.last() {
                        gr = [
                            gr[0].max(parent[0]),
                            gr[1].max(parent[1]),
                            gr[2].min(parent[2]),
                            gr[3].min(parent[3]),
                        ];
                    }
                    if gr[2] < gr[0] {
                        gr[2] = gr[0];
                    }
                    if gr[3] < gr[1] {
                        gr[3] = gr[1];
                    }
                    group_stack.push(gr);
                    if ty >= gr[1] && ty < gr[3] {
                        for tx in gr[0]..gr[2] {
                            row_bins[tx].push(idx_u32);
                            row_last_struct[tx] = row_bins[tx].len();
                        }
                    }
                }
                PrimKind::GroupPop => {
                    cur_group_depth = cur_group_depth.saturating_sub(1);
                    if let Some(gr) = group_stack.pop()
                        && ty >= gr[1]
                        && ty < gr[3]
                    {
                        for tx in gr[0]..gr[2] {
                            row_bins[tx].push(idx_u32);
                            row_last_struct[tx] = row_bins[tx].len();
                        }
                    }
                }
                _ => {
                    let mut dr = r;
                    if let Some(cr) = clip_stack.last() {
                        dr = [
                            dr[0].max(cr[4]),
                            dr[1].max(cr[6]),
                            dr[2].min(cr[5]),
                            dr[3].min(cr[7]),
                        ];
                    }
                    if let Some(&gr) = group_stack.last() {
                        dr = [
                            dr[0].max(gr[0]),
                            dr[1].max(gr[1]),
                            dr[2].min(gr[2]),
                            dr[3].min(gr[3]),
                        ];
                    }
                    if ty < dr[1] || ty >= dr[3] || dr[0] >= dr[2] {
                        continue;
                    }

                    // Check if this is an opaque axis-aligned full-coverage `SdfRect` at the
                    // current group level so tiles with full active clips discard obscured fills.
                    let opaque_rect_box: Option<[f32; 4]> = if kind == PrimKind::SdfRect
                        && inst.blend_mode() == PdfBlendMode::Normal
                        && (inst.flags()
                            & (prim_flags::STROKED_OR_MASK | prim_flags::PAINT_INDIRECT))
                            == 0
                        && (inst.paint_or_color >> 24) == 255
                        && (page.instance_extras.is_empty()
                            || !page.instance_extras.contains_key(&idx_u32))
                        && page
                            .instance_smasks
                            .get(inst_idx)
                            .copied()
                            .unwrap_or(u16::MAX)
                            == u16::MAX
                    {
                        let tr = transforms
                            .get(inst.inv_ctm_idx as usize)
                            .copied()
                            .unwrap_or(TransformEntry::IDENTITY);
                        if tr.m[1].abs() < 1e-6
                            && tr.m[2].abs() < 1e-6
                            && tr.m[0].abs() > 1e-7
                            && tr.m[3].abs() > 1e-7
                        {
                            let cb = inst_clip_bounds(inst.bbox_q12_4, inv_sx, inv_sy, zoom, pan);
                            let px_a0 = (-tr.m[4] / tr.m[0]) * zoom[0] + pan[0];
                            let px_a1 = ((1.0 - tr.m[4]) / tr.m[0]) * zoom[0] + pan[0];
                            let py_a0 = (-tr.m[5] / tr.m[3]) * zoom[1] + pan[1];
                            let py_a1 = ((1.0 - tr.m[5]) / tr.m[3]) * zoom[1] + pan[1];
                            Some([
                                px_a0.min(px_a1).max(cb[0]),
                                py_a0.min(py_a1).max(cb[1]),
                                px_a0.max(px_a1).min(cb[2]),
                                py_a0.max(py_a1).min(cb[3]),
                            ])
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    let _ = &clip_full_mask;
                    let active_clip_cb = clip_cb_stack
                        .last()
                        .copied()
                        .unwrap_or([-1e9, -1e9, 1e9, 1e9]);
                    let req_y0 = (y0 as f32).max(active_clip_cb[1]);
                    let req_y1 = ((y0 + tile_h) as f32).min(active_clip_cb[3]);
                    for tx in dr[0]..dr[2] {
                        if clip_dead_depth[tx] != 0 {
                            continue;
                        }
                        if let Some([rx0, ry0, rx1, ry1]) = opaque_rect_box {
                            let x0 = tx << TILE_SHIFT;
                            let tile_w = (w - x0).min(TILE_SIZE);
                            let req_x0 = (x0 as f32).max(active_clip_cb[0]);
                            let req_x1 = ((x0 + tile_w) as f32).min(active_clip_cb[2]);
                            if rx0 <= req_x0 + 0.05
                                && rx1 >= req_x1 - 0.05
                                && ry0 <= req_y0 + 0.05
                                && ry1 >= req_y1 - 0.05
                            {
                                // Since `row_last_struct[tx]` marks the last clip/group change in `tx`,
                                // every prior draw in `row_bins[tx][row_last_struct[tx]..]` shares the
                                // exact same active clip mask and root group, so an opaque `SdfRect`
                                // covering all live clipped pixels of `tx` overwrites ALL of them!
                                row_bins[tx].truncate(row_last_struct[tx]);
                            }
                        }
                        row_bins[tx].push(idx_u32);
                    }
                }
            }
        }

        // Rasterize every tile in row `ty` using `eval_single_tile` (`f32`), which activates
        // `run_clip_fill_fast_path` for exact 8×8 subpixel differential partitioning of chained
        // `(CLIP_INTERSECT, opaque SdfRect)` runs.
        for (tx, ops) in row_bins.iter().enumerate().take(tiles_x) {
            let x0 = tx << TILE_SHIFT;
            let tile_w = (w - x0).min(TILE_SIZE);
            if ops.is_empty() {
                for ly in 0..tile_h {
                    let row = &mut band_rgba
                        [ly * row_stride_bytes + x0 * 4..ly * row_stride_bytes + (x0 + tile_w) * 4];
                    for px in row.as_chunks_mut::<4>().0 {
                        *px = bg_bytes;
                    }
                }
                continue;
            }
            eval_single_tile(
                page,
                atlas,
                prepared_dps,
                glyph_cache,
                &[],
                &[],
                ops,
                tx,
                ty,
                x0,
                y0,
                tile_w,
                tile_h,
                w,
                h,
                inv_sx,
                inv_sy,
                [0.0; 4],
                zoom,
                pan,
                scratch,
            );
            let root = &scratch.groups[0];
            for ly in 0..tile_h {
                let src_base = ly * TILE_SIZE;
                let row = &mut band_rgba
                    [ly * row_stride_bytes + x0 * 4..ly * row_stride_bytes + (x0 + tile_w) * 4];
                for (lx, dst_px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let idx = src_base + lx;
                    let a = root.a[idx].clamp(0.0, 1.0);
                    let c = root.c[idx];
                    let inv_a = 1.0 - a;
                    let out_a = (a + bg_a * inv_a).clamp(0.0, 1.0);
                    let out_r = (c[0] * a + bg_c[0] * bg_a * inv_a).clamp(0.0, 1.0);
                    let out_g = (c[1] * a + bg_c[1] * bg_a * inv_a).clamp(0.0, 1.0);
                    let out_b = (c[2] * a + bg_c[2] * bg_a * inv_a).clamp(0.0, 1.0);
                    dst_px[0] = (out_r * 255.0 + 0.5) as u8;
                    dst_px[1] = (out_g * 255.0 + 0.5) as u8;
                    dst_px[2] = (out_b * 255.0 + 0.5) as u8;
                    dst_px[3] = (out_a * 255.0 + 0.5) as u8;
                }
            }
        }
    };

    let strip_bytes = TILE_SIZE * row_stride_bytes;
    #[cfg(not(target_arch = "wasm32"))]
    pedefeitor_core::EnginePools::global().install_primary(|| {
        out_rgba[..npix * 4]
            .par_chunks_mut(strip_bytes)
            .enumerate()
            .for_each_init(
                || TileScratch::new(bg),
                |scratch, (ty, band_rgba)| {
                    process_row(ty, band_rgba, scratch);
                },
            );
    });
    #[cfg(target_arch = "wasm32")]
    {
        let mut scratch = TileScratch::new(bg);
        for (ty, band_rgba) in out_rgba[..npix * 4].chunks_mut(strip_bytes).enumerate() {
            process_row(ty, band_rgba, &mut scratch);
        }
    }
}

#[inline]
fn fill_rgba_solid_parallel(out_rgba: &mut [u8], bg_bytes: [u8; 4]) {
    #[cfg(not(target_arch = "wasm32"))]
    if out_rgba.len() >= 1024 * 1024 {
        pedefeitor_core::EnginePools::global().install_primary(|| {
            out_rgba.par_chunks_mut(256 * 1024).for_each(|chunk| {
                if bg_bytes[0] == bg_bytes[1]
                    && bg_bytes[1] == bg_bytes[2]
                    && bg_bytes[2] == bg_bytes[3]
                {
                    chunk.fill(bg_bytes[0]);
                } else {
                    for px in chunk.as_chunks_mut::<4>().0 {
                        *px = bg_bytes;
                    }
                }
            });
        });
        return;
    }
    if bg_bytes[0] == bg_bytes[1] && bg_bytes[1] == bg_bytes[2] && bg_bytes[2] == bg_bytes[3] {
        out_rgba.fill(bg_bytes[0]);
    } else {
        for px in out_rgba.as_chunks_mut::<4>().0 {
            *px = bg_bytes;
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn check_opaque_full_tile_rect(
    page: &TransducedPage,
    i_u32: u32,
    cur_clip_cb: [f32; 4],
    x0: usize,
    y0: usize,
    tile_w: usize,
    tile_h: usize,
    inv_sx: f32,
    inv_sy: f32,
    zoom: [f32; 2],
    pan: [f32; 2],
) -> Option<[f32; 3]> {
    let ii = i_u32 as usize;
    let ins = page.instances.as_slice()[ii];
    if ins.kind() != Some(PrimKind::SdfRect)
        || ins.blend_mode() != PdfBlendMode::Normal
        || (ins.flags() & (prim_flags::STROKED_OR_MASK | prim_flags::PAINT_INDIRECT)) != 0
        || (ins.paint_or_color >> 24) != 255
        || (!page.instance_extras.is_empty() && page.instance_extras.contains_key(&i_u32))
        || page.instance_smasks.get(ii).copied().unwrap_or(u16::MAX) != u16::MAX
    {
        return None;
    }
    let tr_r = page
        .transforms
        .as_slice()
        .get(ins.inv_ctm_idx as usize)
        .copied()
        .unwrap_or(TransformEntry::IDENTITY);
    if tr_r.m[1].abs() >= 1e-6
        || tr_r.m[2].abs() >= 1e-6
        || tr_r.m[0].abs() <= 1e-7
        || tr_r.m[3].abs() <= 1e-7
    {
        return None;
    }
    let cb = inst_clip_bounds(ins.bbox_q12_4, inv_sx, inv_sy, zoom, pan);
    let px_a0 = (-tr_r.m[4] / tr_r.m[0]) * zoom[0] + pan[0];
    let px_a1 = ((1.0 - tr_r.m[4]) / tr_r.m[0]) * zoom[0] + pan[0];
    let py_a0 = (-tr_r.m[5] / tr_r.m[3]) * zoom[1] + pan[1];
    let py_a1 = ((1.0 - tr_r.m[5]) / tr_r.m[3]) * zoom[1] + pan[1];
    let rx0 = px_a0.min(px_a1).max(cb[0]);
    let rx1 = px_a0.max(px_a1).min(cb[2]);
    let ry0 = py_a0.min(py_a1).max(cb[1]);
    let ry1 = py_a0.max(py_a1).min(cb[3]);
    let req_x0 = (x0 as f32).max(cur_clip_cb[0]);
    let req_x1 = ((x0 + tile_w) as f32).min(cur_clip_cb[2]);
    let req_y0 = (y0 as f32).max(cur_clip_cb[1]);
    let req_y1 = ((y0 + tile_h) as f32).min(cur_clip_cb[3]);
    if rx0 <= req_x0 + 0.05 && rx1 >= req_x1 - 0.05 && ry0 <= req_y0 + 0.05 && ry1 >= req_y1 - 0.05
    {
        let [r, g, b, _] = ins.paint_or_color.to_le_bytes();
        const INV255: f32 = 1.0 / 255.0;
        Some([r as f32 * INV255, g as f32 * INV255, b as f32 * INV255])
    } else {
        None
    }
}

#[inline]
fn is_fast_clip_intersect(page: &TransducedPage, atlas: &SlugAtlasSnapshot, u32_idx: u32) -> bool {
    let ins = page.instances.as_slice()[u32_idx as usize];
    let f = ins.flags();
    if ins.kind() != Some(PrimKind::ClipPush) || (f & prim_flags::CLIP_INTERSECT) == 0 {
        return false;
    }
    if (f & prim_flags::CLIP_F32) != 0 {
        (ins.payload_a as usize) < page.clip_shapes_f32.len()
    } else {
        (page.instance_extras.is_empty() || !page.instance_extras.contains_key(&u32_idx))
            && (ins.payload_a as usize) < atlas.headers.len()
    }
}

/// Fast exact 8×8 subpixel differential run evaluator for chained `(CLIP_INTERSECT, opaque SdfRect)`
/// sequences: composites `entry_mask` onto `dst` once across the entire run.
#[allow(clippy::too_many_arguments)]
fn run_clip_fill_fast_path(
    page: &TransducedPage,
    atlas: &SlugAtlasSnapshot,
    ops: &[u32],
    op_pos: &mut usize,
    x0: usize,
    y0: usize,
    tile_w: usize,
    tile_h: usize,
    inv_sx: f32,
    inv_sy: f32,
    zoom: [f32; 2],
    pan: [f32; 2],
    inv_zx: f32,
    inv_zy: f32,
    clip_cb_stack: &mut SmallVec<[[f32; 4]; 16]>,
    scratch: &mut TileScratch,
) {
    let instances = page.instances.as_slice();
    let transforms = page.transforms.as_slice();
    let slot = scratch.clip_depth - 1;
    let mut run_cb = clip_cb_stack
        .last()
        .copied()
        .unwrap_or([-1e9, -1e9, 1e9, 1e9]);
    let mut live = scratch.clips[slot];
    let mut alive_blocks = 0u16;
    for by in 0..4usize {
        let ly0 = by * 4;
        let ly1 = (ly0 + 4).min(tile_h);
        for bx in 0..4usize {
            let lx0 = bx * 4;
            let lx1 = (lx0 + 4).min(tile_w);
            let mut blk_nz = false;
            'blk_scan: for ly in ly0..ly1 {
                let rb = ly * TILE_SIZE;
                for lx in lx0..lx1 {
                    if live[rb + lx] != 0 {
                        blk_nz = true;
                        break 'blk_scan;
                    }
                }
            }
            if blk_nz {
                alive_blocks |= 1u16 << (by * 4 + bx);
            }
        }
    }

    let mut entry_mask = [0u64; TILE_PIXELS];
    let mut sub_r = [0.0f32; TILE_PIXELS];
    let mut sub_g = [0.0f32; TILE_PIXELS];
    let mut sub_b = [0.0f32; TILE_PIXELS];
    let mut has_cur_col = false;
    let mut cur_col = [0.0f32; 3];

    while *op_pos < ops.len() && alive_blocks != 0 {
        let cur_u32 = ops[*op_pos];
        if is_fast_clip_intersect(page, atlas, cur_u32) {
            let cur_inst = instances[cur_u32 as usize];
            let cur_flags = cur_inst.flags();
            let cur_is_f32 = (cur_flags & prim_flags::CLIP_F32) != 0;
            let c_cb = clip_inst_unpadded_cb(page, cur_inst, inv_sx, inv_sy, zoom, pan);
            run_cb = [
                run_cb[0].max(c_cb[0]),
                run_cb[1].max(c_cb[1]),
                run_cb[2].min(c_cb[2]),
                run_cb[3].min(c_cb[3]),
            ];
            let eo = (cur_flags & prim_flags::EVEN_ODD) != 0;
            let inv_m = if cur_is_f32 {
                [0.0; 6]
            } else {
                let tr_c = transforms
                    .get(cur_inst.inv_ctm_idx as usize)
                    .copied()
                    .unwrap_or(TransformEntry::IDENTITY);
                [
                    tr_c.m[0] * inv_zx,
                    tr_c.m[1] * inv_zx,
                    tr_c.m[2] * inv_zy,
                    tr_c.m[3] * inv_zy,
                    tr_c.m[4] - tr_c.m[0] * pan[0] * inv_zx - tr_c.m[2] * pan[1] * inv_zy,
                    tr_c.m[5] - tr_c.m[1] * pan[0] * inv_zx - tr_c.m[3] * pan[1] * inv_zy,
                ]
            };

            let mut ab = alive_blocks;
            while ab != 0 {
                let bi = ab.trailing_zeros() as usize;
                ab &= ab - 1;
                let bx = bi & 3;
                let by = bi >> 2;
                let lx0 = bx * 4;
                let lx1 = (lx0 + 4).min(tile_w);
                let ly0 = by * 4;
                let ly1 = (ly0 + 4).min(tile_h);
                let cls = if cur_is_f32 {
                    let cf = &page.clip_shapes_f32[cur_inst.payload_a as usize];
                    let bx0 = ((x0 + lx0) as f32 - pan[0]) * inv_zx;
                    let bx1 = ((x0 + lx1) as f32 - pan[0]) * inv_zx;
                    let by0 = ((y0 + ly0) as f32 - pan[1]) * inv_zy;
                    let by1 = ((y0 + ly1) as f32 - pan[1]) * inv_zy;
                    classify_clip_f32(
                        &page.clip_segs_f32,
                        cf,
                        bx0.min(bx1),
                        by0.min(by1),
                        bx0.max(bx1),
                        by0.max(by1),
                        eo,
                    )
                } else {
                    let (min_em, max_em) = map_box_to_em(
                        inv_m,
                        (x0 + lx0) as f32,
                        (y0 + ly0) as f32,
                        (x0 + lx1) as f32,
                        (y0 + ly1) as f32,
                    );
                    classify_slug_box(atlas, cur_inst.payload_a, min_em, max_em, eo)
                };
                match cls {
                    2 => {}
                    0 => {
                        alive_blocks &= !(1u16 << bi);
                        for ly in ly0..ly1 {
                            let rb = ly * TILE_SIZE;
                            for lx in lx0..lx1 {
                                let idx = rb + lx;
                                let old_m = live[idx];
                                if old_m != 0 {
                                    if has_cur_col {
                                        let cnt = old_m.count_ones() as f32;
                                        sub_r[idx] += cnt * cur_col[0];
                                        sub_g[idx] += cnt * cur_col[1];
                                        sub_b[idx] += cnt * cur_col[2];
                                    }
                                    live[idx] = 0;
                                }
                            }
                        }
                    }
                    _ => {
                        let mut blk_nz = false;
                        for ly in ly0..ly1 {
                            let py = (y0 + ly) as f32;
                            let rb = ly * TILE_SIZE;
                            for lx in lx0..lx1 {
                                let idx = rb + lx;
                                let old_m = live[idx];
                                if old_m == 0 {
                                    continue;
                                }
                                let px = (x0 + lx) as f32;
                                let new_m = if cur_is_f32 {
                                    let cf = &page.clip_shapes_f32[cur_inst.payload_a as usize];
                                    eval_clip_f32_mask_8x8_intersect(
                                        &page.clip_segs_f32,
                                        cf,
                                        px,
                                        py,
                                        inv_zx,
                                        inv_zy,
                                        pan,
                                        eo,
                                        old_m,
                                    )
                                } else {
                                    eval_slug_pixel_mask_8x8_intersect(
                                        atlas,
                                        cur_inst.payload_a,
                                        px,
                                        py,
                                        inv_m,
                                        eo,
                                        old_m,
                                    )
                                };
                                if new_m != old_m {
                                    if has_cur_col {
                                        let died = (old_m & !new_m).count_ones() as f32;
                                        sub_r[idx] += died * cur_col[0];
                                        sub_g[idx] += died * cur_col[1];
                                        sub_b[idx] += died * cur_col[2];
                                    }
                                    live[idx] = new_m;
                                }
                                blk_nz |= new_m != 0;
                            }
                        }
                        if !blk_nz {
                            alive_blocks &= !(1u16 << bi);
                        }
                    }
                }
            }
            *op_pos += 1;
        } else if let Some(rgb) = check_opaque_full_tile_rect(
            page, cur_u32, run_cb, x0, y0, tile_w, tile_h, inv_sx, inv_sy, zoom, pan,
        ) {
            if !has_cur_col {
                entry_mask = live;
                has_cur_col = true;
            }
            cur_col = rgb;
            *op_pos += 1;
        } else {
            break;
        }
    }

    if let Some(cb_top) = clip_cb_stack.last_mut() {
        *cb_top = run_cb;
    }
    scratch.clips[slot] = live;
    if alive_blocks == 0 {
        scratch.clip_dead_depth = scratch.clip_depth;
    }
    if has_cur_col {
        let dst = &mut scratch.groups[scratch.group_depth - 1];
        for ly in 0..tile_h {
            let rb = ly * TILE_SIZE;
            for lx in 0..tile_w {
                let idx = rb + lx;
                let em = entry_mask[idx];
                if em == 0 {
                    continue;
                }
                let rem = live[idx].count_ones() as f32;
                let tr_c = sub_r[idx] + rem * cur_col[0];
                let tg_c = sub_g[idx] + rem * cur_col[1];
                let tb_c = sub_b[idx] + rem * cur_col[2];
                if em == u64::MAX {
                    const INV64: f32 = 1.0 / 64.0;
                    dst.c[idx] = [tr_c * INV64, tg_c * INV64, tb_c * INV64];
                    dst.a[idx] = 1.0;
                    dst.f_g[idx] = 1.0;
                    dst.a_g[idx] = 1.0;
                } else {
                    let covered = em.count_ones() as f32;
                    let inv_cov = 1.0 / covered;
                    dst.composite_pixel(
                        idx,
                        [tr_c * inv_cov, tg_c * inv_cov, tb_c * inv_cov],
                        covered * (1.0 / 64.0),
                        1.0,
                        PdfBlendMode::Normal,
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn div255_round(x: u32) -> u8 {
    let t = x + 128;
    ((t + (t >> 8)) >> 8) as u8
}

#[inline(always)]
fn blend_straight_u8(dst: &mut [u8; 4], sr: u8, sg: u8, sb: u8, sa: u8) {
    if sa == 255 {
        *dst = [sr, sg, sb, 255];
    } else if sa != 0 {
        let a = sa as u32;
        let ia = 255 - a;
        dst[0] = div255_round(sr as u32 * a + dst[0] as u32 * ia);
        dst[1] = div255_round(sg as u32 * a + dst[1] as u32 * ia);
        dst[2] = div255_round(sb as u32 * a + dst[2] as u32 * ia);
        dst[3] = 255;
    }
}

#[inline(always)]
fn blend_premul_u8(dst: &mut [u8; 4], pr: u8, pg: u8, pb: u8, sa: u8) {
    if sa == 255 {
        *dst = [pr, pg, pb, 255];
    } else if sa != 0 {
        let ia = (255 - sa) as u32;
        dst[0] = pr.saturating_add(div255_round(dst[0] as u32 * ia));
        dst[1] = pg.saturating_add(div255_round(dst[1] as u32 * ia));
        dst[2] = pb.saturating_add(div255_round(dst[2] as u32 * ia));
        dst[3] = 255;
    }
}

/// Predicate for consecutive ultra-tiny (`< 0.25 px` on at least one axis) same-color opaque
/// axis-aligned `SdfRect` tiles that would underflow `u8` alpha or suffer 8×8 grid aliasing.
#[inline]
#[allow(clippy::too_many_arguments)]
fn is_subpixel_rect_run_op(
    page: &TransducedPage,
    transforms: &[TransformEntry],
    inst_alpha_mul: &[f32],
    idx_u32: u32,
    target_col: u32,
    zoom: [f32; 2],
    require_normal_blend: bool,
) -> bool {
    let ii = idx_u32 as usize;
    let ins = page.instances.as_slice()[ii];
    if ins.kind() != Some(PrimKind::SdfRect)
        || (ins.flags() & (prim_flags::STROKED_OR_MASK | prim_flags::PAINT_INDIRECT)) != 0
        || ins.paint_or_color != target_col
        || (ins.paint_or_color >> 24) != 255
        || (require_normal_blend && ins.blend_mode() != PdfBlendMode::Normal)
        || (!page.instance_extras.is_empty() && page.instance_extras.contains_key(&idx_u32))
        || f16::from_bits(ins.aux_f16[1]).to_f32() < 0.999
        || inst_alpha_mul.get(ii).copied().unwrap_or(1.0) < 0.999
        || page.instance_smasks.get(ii).copied().unwrap_or(u16::MAX) != u16::MAX
    {
        return false;
    }
    let tr_i = transforms
        .get(ins.inv_ctm_idx as usize)
        .copied()
        .unwrap_or(TransformEntry::IDENTITY);
    if tr_i.m[1].abs() >= 1e-6
        || tr_i.m[2].abs() >= 1e-6
        || tr_i.m[0].abs() <= 1e-9
        || tr_i.m[3].abs() <= 1e-9
    {
        return false;
    }
    let w_out = zoom[0].max(1e-4) / tr_i.px_scale[0].max(1e-6);
    let h_out = zoom[1].max(1e-4) / tr_i.px_scale[1].max(1e-6);
    w_out.min(h_out) < 0.25 && w_out.max(h_out) <= 3.0
}

/// Accumulate exact analytical area coverage for a contiguous run of ultra-tiny axis-aligned
/// same-color opaque `SdfRect`s, clamped per pixel by the bounding box of touched sub-rects
/// so disjoint subpixel grids reach exact `1.0` coverage without `u8` underflow or overlap inflation.
#[allow(clippy::too_many_arguments)]
fn rasterize_subpixel_rect_run_cov(
    page: &TransducedPage,
    transforms: &[TransformEntry],
    inst_alpha_mul: &[f32],
    ops: &[u32],
    start_pos: usize,
    run_col: u32,
    require_normal_blend: bool,
    x0: usize,
    y0: usize,
    tile_w: usize,
    tile_h: usize,
    w: usize,
    h: usize,
    inv_sx: f32,
    inv_sy: f32,
    zoom: [f32; 2],
    pan: [f32; 2],
    cov_out: &mut [f32; TILE_PIXELS],
) -> usize {
    cov_out.fill(0.0);
    let mut u_min_x = [1.0f32; TILE_PIXELS];
    let mut u_min_y = [1.0f32; TILE_PIXELS];
    let mut u_max_x = [0.0f32; TILE_PIXELS];
    let mut u_max_y = [0.0f32; TILE_PIXELS];
    let instances = page.instances.as_slice();
    let mut run_pos = start_pos;
    while run_pos < ops.len()
        && is_subpixel_rect_run_op(
            page,
            transforms,
            inst_alpha_mul,
            ops[run_pos],
            run_col,
            zoom,
            require_normal_blend,
        )
    {
        let cur_ins = instances[ops[run_pos] as usize];
        let cur_tr = transforms
            .get(cur_ins.inv_ctm_idx as usize)
            .copied()
            .unwrap_or(TransformEntry::IDENTITY);
        let cur_cb = inst_clip_bounds(cur_ins.bbox_q12_4, inv_sx, inv_sy, zoom, pan);
        let inv_a = 1.0 / cur_tr.m[0];
        let inv_d = 1.0 / cur_tr.m[3];
        let px_a0 = (-cur_tr.m[4] * inv_a) * zoom[0] + pan[0];
        let px_a1 = ((1.0 - cur_tr.m[4]) * inv_a) * zoom[0] + pan[0];
        let py_a0 = (-cur_tr.m[5] * inv_d) * zoom[1] + pan[1];
        let py_a1 = ((1.0 - cur_tr.m[5]) * inv_d) * zoom[1] + pan[1];
        let rx0 = px_a0.min(px_a1).max(cur_cb[0]);
        let rx1 = px_a0.max(px_a1).min(cur_cb[2]);
        let ry0 = py_a0.min(py_a1).max(cur_cb[1]);
        let ry1 = py_a0.max(py_a1).min(cur_cb[3]);
        if rx1 > rx0 && ry1 > ry0 {
            let pr = inst_pixel_rect(cur_ins.bbox_q12_4, inv_sx, inv_sy, zoom, pan, w, h);
            let lx0 = pr[0].saturating_sub(x0).min(tile_w);
            let lx1 = pr[2].saturating_sub(x0).min(tile_w);
            let ly0 = pr[1].saturating_sub(y0).min(tile_h);
            let ly1 = pr[3].saturating_sub(y0).min(tile_h);
            for ly in ly0..ly1 {
                let py_p = (y0 + ly) as f32;
                let cy0 = (ry0 - py_p).clamp(0.0, 1.0);
                let cy1 = (ry1 - py_p).clamp(0.0, 1.0);
                let dy = cy1 - cy0;
                if dy <= 0.0 {
                    continue;
                }
                let rb = ly * TILE_SIZE;
                for lx in lx0..lx1 {
                    let px_p = (x0 + lx) as f32;
                    let cx0 = (rx0 - px_p).clamp(0.0, 1.0);
                    let cx1 = (rx1 - px_p).clamp(0.0, 1.0);
                    let dx = cx1 - cx0;
                    if dx <= 0.0 {
                        continue;
                    }
                    let idx = rb + lx;
                    cov_out[idx] = (cov_out[idx] + dx * dy).min(1.0);
                    if cx0 < u_min_x[idx] {
                        u_min_x[idx] = cx0;
                    }
                    if cx1 > u_max_x[idx] {
                        u_max_x[idx] = cx1;
                    }
                    if cy0 < u_min_y[idx] {
                        u_min_y[idx] = cy0;
                    }
                    if cy1 > u_max_y[idx] {
                        u_max_y[idx] = cy1;
                    }
                }
            }
        }
        run_pos += 1;
    }
    for ly in 0..tile_h {
        let rb = ly * TILE_SIZE;
        for lx in 0..tile_w {
            let idx = rb + lx;
            if cov_out[idx] > 0.0 {
                let bb_area =
                    (u_max_x[idx] - u_min_x[idx]).max(0.0) * (u_max_y[idx] - u_min_y[idx]).max(0.0);
                cov_out[idx] = cov_out[idx].min(bb_area).clamp(0.0, 1.0);
            }
        }
    }
    run_pos
}

/// Shared predicate for consecutive small same-color opaque `SdfRect` / `SdfLineCapsule`
/// primitives eligible for exact 8×8 subpixel bitmask union compositing.
#[inline]
#[allow(clippy::too_many_arguments)]
fn is_micro_sdf_union_op(
    page: &TransducedPage,
    transforms: &[TransformEntry],
    inst_alpha_mul: &[f32],
    idx_u32: u32,
    target_col: u32,
    zoom: [f32; 2],
    z_iso: f32,
    require_normal_blend: bool,
) -> bool {
    let ii = idx_u32 as usize;
    let ins = page.instances.as_slice()[ii];
    if ins.paint_or_color != target_col
        || (ins.paint_or_color >> 24) != 255
        || (require_normal_blend && ins.blend_mode() != PdfBlendMode::Normal)
        || (ins.flags() & prim_flags::PAINT_INDIRECT) != 0
        || (!page.instance_extras.is_empty() && page.instance_extras.contains_key(&idx_u32))
        || f16::from_bits(ins.aux_f16[1]).to_f32() < 0.999
        || inst_alpha_mul.get(ii).copied().unwrap_or(1.0) < 0.999
        || page.instance_smasks.get(ii).copied().unwrap_or(u16::MAX) != u16::MAX
    {
        return false;
    }
    let tr_i = transforms
        .get(ins.inv_ctm_idx as usize)
        .copied()
        .unwrap_or(TransformEntry::IDENTITY);
    match ins.kind() {
        Some(PrimKind::SdfLineCapsule) => {
            let hw = tr_i.px_scale[1] * z_iso;
            let len_out = tr_i.px_scale[0] * z_iso;
            (0.08..=1.5).contains(&hw) && len_out <= 3.0
        }
        Some(PrimKind::SdfRect) => {
            if (ins.flags() & prim_flags::STROKED_OR_MASK) != 0 {
                return false;
            }
            let w_out = zoom[0].max(1e-4) / tr_i.px_scale[0].max(1e-6);
            let h_out = zoom[1].max(1e-4) / tr_i.px_scale[1].max(1e-6);
            (0.05..=3.0).contains(&w_out) && (0.05..=3.0).contains(&h_out)
        }
        _ => false,
    }
}

/// Accumulate exact 8×8 subpixel union bitmasks for a contiguous run of small same-color opaque
/// `SdfRect` / `SdfLineCapsule` primitives into `mask_buf`, eliminating `1 - (1 - cov)^N`
/// alpha-conflation inflation along abutting boundaries and skipping already-full (`u64::MAX`)
/// pixels. Returns the index of the first op after the coalesced run.
#[allow(clippy::too_many_arguments)]
fn rasterize_micro_sdf_run_mask_8x8(
    page: &TransducedPage,
    transforms: &[TransformEntry],
    inst_alpha_mul: &[f32],
    ops: &[u32],
    start_pos: usize,
    run_col: u32,
    require_normal_blend: bool,
    x0: usize,
    y0: usize,
    tile_w: usize,
    tile_h: usize,
    w: usize,
    h: usize,
    inv_sx: f32,
    inv_sy: f32,
    zoom: [f32; 2],
    pan: [f32; 2],
    inv_zx: f32,
    inv_zy: f32,
    z_iso: f32,
    mask_buf: &mut [u64; TILE_PIXELS],
) -> usize {
    const OFF8: [f32; 8] = [
        0.0625, 0.1875, 0.3125, 0.4375, 0.5625, 0.6875, 0.8125, 0.9375,
    ];
    let instances = page.instances.as_slice();
    mask_buf.fill(0);
    let mut remaining_unfilled = tile_w * tile_h;
    let mut run_pos = start_pos;
    while run_pos < ops.len()
        && is_micro_sdf_union_op(
            page,
            transforms,
            inst_alpha_mul,
            ops[run_pos],
            run_col,
            zoom,
            z_iso,
            require_normal_blend,
        )
    {
        if remaining_unfilled == 0 {
            run_pos += 1;
            continue;
        }
        let cur_ins = instances[ops[run_pos] as usize];
        let cur_tr = transforms
            .get(cur_ins.inv_ctm_idx as usize)
            .copied()
            .unwrap_or(TransformEntry::IDENTITY);
        let cur_cb = inst_clip_bounds(cur_ins.bbox_q12_4, inv_sx, inv_sy, zoom, pan);
        let pr = inst_pixel_rect(cur_ins.bbox_q12_4, inv_sx, inv_sy, zoom, pan, w, h);
        let lx0 = pr[0].saturating_sub(x0).min(tile_w);
        let lx1 = pr[2].saturating_sub(x0).min(tile_w);
        let ly0 = pr[1].saturating_sub(y0).min(tile_h);
        let ly1 = pr[3].saturating_sub(y0).min(tile_h);
        if lx0 < lx1 && ly0 < ly1 {
            match cur_ins.kind() {
                Some(PrimKind::SdfRect)
                    if cur_tr.m[1].abs() < 1e-6
                        && cur_tr.m[2].abs() < 1e-6
                        && cur_tr.m[0].abs() > 1e-9
                        && cur_tr.m[3].abs() > 1e-9 =>
                {
                    let inv_a = 1.0 / cur_tr.m[0];
                    let inv_d = 1.0 / cur_tr.m[3];
                    let px_a0 = (-cur_tr.m[4] * inv_a) * zoom[0] + pan[0];
                    let px_a1 = ((1.0 - cur_tr.m[4]) * inv_a) * zoom[0] + pan[0];
                    let py_a0 = (-cur_tr.m[5] * inv_d) * zoom[1] + pan[1];
                    let py_a1 = ((1.0 - cur_tr.m[5]) * inv_d) * zoom[1] + pan[1];
                    let rx0 = px_a0.min(px_a1).max(cur_cb[0]);
                    let rx1 = px_a0.max(px_a1).min(cur_cb[2]);
                    let ry0 = py_a0.min(py_a1).max(cur_cb[1]);
                    let ry1 = py_a0.max(py_a1).min(cur_cb[3]);
                    if rx1 > rx0 && ry1 > ry0 {
                        for ly in ly0..ly1 {
                            let py_p = (y0 + ly) as f32;
                            let sy0 = ((ry0 - py_p) * 8.0 - 0.5).ceil().clamp(0.0, 8.0) as u32;
                            let sy1 =
                                ((ry1 - py_p) * 8.0 + 0.5).floor().clamp(sy0 as f32, 8.0) as u32;
                            if sy0 >= sy1 {
                                continue;
                            }
                            let rb = ly * TILE_SIZE;
                            for lx in lx0..lx1 {
                                let idx = rb + lx;
                                if mask_buf[idx] == u64::MAX {
                                    continue;
                                }
                                let px_p = (x0 + lx) as f32;
                                let sx0 = ((rx0 - px_p) * 8.0 - 0.5).ceil().clamp(0.0, 8.0) as u32;
                                let sx1 = ((rx1 - px_p) * 8.0 + 0.5).floor().clamp(sx0 as f32, 8.0)
                                    as u32;
                                if sx0 >= sx1 {
                                    continue;
                                }
                                let xm = (((1u16 << sx1) - (1u16 << sx0)) as u8) as u64;
                                let mut m = 0u64;
                                for sy in sy0..sy1 {
                                    m |= xm << (sy * 8);
                                }
                                let next_m = mask_buf[idx] | m;
                                mask_buf[idx] = next_m;
                                if next_m == u64::MAX {
                                    remaining_unfilled -= 1;
                                }
                            }
                        }
                    }
                }
                Some(PrimKind::SdfRect) => {
                    for ly in ly0..ly1 {
                        let py_p = (y0 + ly) as f32;
                        let rb = ly * TILE_SIZE;
                        for lx in lx0..lx1 {
                            let idx = rb + lx;
                            if mask_buf[idx] == u64::MAX {
                                continue;
                            }
                            let px_p = (x0 + lx) as f32;
                            let mut m = 0u64;
                            for (sy, &oy) in OFF8.iter().enumerate() {
                                let sy_p = py_p + oy;
                                if sy_p < cur_cb[1] || sy_p > cur_cb[3] {
                                    continue;
                                }
                                let pg_y = (sy_p - pan[1]) * inv_zy;
                                let mut rm = 0u8;
                                for (sx, &ox) in OFF8.iter().enumerate() {
                                    let sx_p = px_p + ox;
                                    if sx_p < cur_cb[0] || sx_p > cur_cb[2] {
                                        continue;
                                    }
                                    let pg_x = (sx_p - pan[0]) * inv_zx;
                                    let u = cur_tr.m[0] * pg_x + cur_tr.m[2] * pg_y + cur_tr.m[4];
                                    let v = cur_tr.m[1] * pg_x + cur_tr.m[3] * pg_y + cur_tr.m[5];
                                    if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) {
                                        rm |= 1u8 << sx;
                                    }
                                }
                                m |= (rm as u64) << (sy * 8);
                            }
                            let next_m = mask_buf[idx] | m;
                            mask_buf[idx] = next_m;
                            if next_m == u64::MAX {
                                remaining_unfilled -= 1;
                            }
                        }
                    }
                }
                Some(PrimKind::SdfLineCapsule) => {
                    let cap_style = cur_ins.payload_a;
                    let len_out = cur_tr.px_scale[0] * z_iso;
                    let hw = (cur_tr.px_scale[1] * z_iso).max(0.0);
                    let r2 = hw * hw;
                    let m0 = cur_tr.m[0] * inv_zx * z_iso;
                    let m1 = cur_tr.m[1] * inv_zx * z_iso;
                    let m2 = cur_tr.m[2] * inv_zy * z_iso;
                    let m3 = cur_tr.m[3] * inv_zy * z_iso;
                    let m4 = (cur_tr.m[4]
                        - cur_tr.m[0] * pan[0] * inv_zx
                        - cur_tr.m[2] * pan[1] * inv_zy)
                        * z_iso;
                    let m5 = (cur_tr.m[5]
                        - cur_tr.m[1] * pan[0] * inv_zx
                        - cur_tr.m[3] * pan[1] * inv_zy)
                        * z_iso;
                    let x_lo_cap = if cap_style == 0 { 0.0 } else { -hw };
                    let x_hi_cap = if cap_style == 0 {
                        len_out
                    } else {
                        len_out + hw
                    };
                    for ly in ly0..ly1 {
                        let py_p = (y0 + ly) as f32;
                        let rb = ly * TILE_SIZE;
                        for lx in lx0..lx1 {
                            let idx = rb + lx;
                            if mask_buf[idx] == u64::MAX {
                                continue;
                            }
                            let px_p = (x0 + lx) as f32;
                            let mut m = 0u64;
                            for (sy, &oy) in OFF8.iter().enumerate() {
                                let sy_p = py_p + oy;
                                if sy_p < cur_cb[1] || sy_p > cur_cb[3] {
                                    continue;
                                }
                                let bx = m2 * sy_p + m4;
                                let by = m3 * sy_p + m5;
                                let mut rm = 0u8;
                                for (sx, &ox) in OFF8.iter().enumerate() {
                                    let sx_p = px_p + ox;
                                    if sx_p < cur_cb[0] || sx_p > cur_cb[2] {
                                        continue;
                                    }
                                    let lx_s = m0 * sx_p + bx;
                                    let ly_s = m1 * sx_p + by;
                                    let hit = if cap_style == 0 || cap_style == 2 {
                                        lx_s >= x_lo_cap && lx_s <= x_hi_cap && ly_s.abs() <= hw
                                    } else if len_out < 0.05 {
                                        lx_s * lx_s + ly_s * ly_s <= r2
                                    } else {
                                        let dx = lx_s - lx_s.clamp(0.0, len_out);
                                        dx * dx + ly_s * ly_s <= r2
                                    };
                                    if hit {
                                        rm |= 1u8 << sx;
                                    }
                                }
                                m |= (rm as u64) << (sy * 8);
                            }
                            let next_m = mask_buf[idx] | m;
                            mask_buf[idx] = next_m;
                            if next_m == u64::MAX {
                                remaining_unfilled -= 1;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        run_pos += 1;
    }
    run_pos
}

/// Fast 1 KiB L1d-resident direct-`RGBA8` tile compositor for the common case:
/// `BlendMode::Normal` only, no transparency groups, opaque paper background.
///
/// Eliminates the 6 KiB `TileGroupLayer` float zero/blend/pack round-trip on every macro-tile.
#[allow(clippy::too_many_arguments)]
fn eval_single_tile_u8(
    page: &TransducedPage,
    atlas: &SlugAtlasSnapshot,
    prepared_dps: &[PreparedDirectPath],
    glyph_cache: Option<&GlyphMaskCache>,
    inst_alpha_mul: &[f32],
    inst_repeat_count: &[u32],
    ops: &[u32],
    tx: usize,
    ty: usize,
    x0: usize,
    y0: usize,
    tile_w: usize,
    tile_h: usize,
    w: usize,
    h: usize,
    inv_sx: f32,
    inv_sy: f32,
    zoom: [f32; 2],
    pan: [f32; 2],
    scratch: &mut TileScratch,
    tile_rgba: &mut [[u8; 4]; TILE_PIXELS],
) {
    scratch.clip_depth = 0;
    scratch.clip_dead_depth = 0;

    let instances = page.instances.as_slice();
    let transforms = page.transforms.as_slice();
    let paints = page.paints.as_slice();
    let lut = page.shading_colors.as_slice();
    let inv_zx = 1.0 / zoom[0].max(1e-4);
    let inv_zy = 1.0 / zoom[1].max(1e-4);
    let z_iso = (zoom[0] * zoom[1]).max(1e-6).sqrt();

    let mut op_pos = 0usize;
    while op_pos < ops.len() {
        let inst_idx_u32 = ops[op_pos];
        op_pos += 1;
        let inst_idx = inst_idx_u32 as usize;
        let inst = instances[inst_idx];
        let Some(kind) = inst.kind() else {
            continue;
        };
        let extra = if page.instance_extras.is_empty() {
            None
        } else {
            page.instance_extras.get(&inst_idx_u32)
        };

        match kind {
            PrimKind::ClipPush => {
                let flags = inst.flags();
                let is_intersect = (flags & prim_flags::CLIP_INTERSECT) != 0;
                let even_odd = (flags & prim_flags::EVEN_ODD) != 0;
                if is_intersect {
                    if scratch.clip_depth == 0 || scratch.clip_dead_depth != 0 {
                        continue;
                    }
                    let slot = scratch.clip_depth - 1;
                    if (flags & prim_flags::CLIP_F32) != 0 {
                        if let Some(cf) = page.clip_shapes_f32.get(inst.payload_a as usize) {
                            let bx0 = (x0 as f32 - pan[0]) * inv_zx;
                            let bx1 = ((x0 + tile_w) as f32 - pan[0]) * inv_zx;
                            let by0 = (y0 as f32 - pan[1]) * inv_zy;
                            let by1 = ((y0 + tile_h) as f32 - pan[1]) * inv_zy;
                            match classify_clip_f32(
                                &page.clip_segs_f32,
                                cf,
                                bx0.min(bx1),
                                by0.min(by1),
                                bx0.max(bx1),
                                by0.max(by1),
                                even_odd,
                            ) {
                                2 => {}
                                0 => {
                                    scratch.clips[slot].fill(0);
                                    scratch.clip_dead_depth = scratch.clip_depth;
                                }
                                _ => {
                                    let mut any_nz = false;
                                    for ly in 0..tile_h {
                                        let py = (y0 + ly) as f32;
                                        let row_base = ly * TILE_SIZE;
                                        for lx in 0..tile_w {
                                            let idx = row_base + lx;
                                            let cur = scratch.clips[slot][idx];
                                            if cur == 0 {
                                                continue;
                                            }
                                            let m = eval_clip_f32_mask_8x8_intersect(
                                                &page.clip_segs_f32,
                                                cf,
                                                (x0 + lx) as f32,
                                                py,
                                                inv_zx,
                                                inv_zy,
                                                pan,
                                                even_odd,
                                                cur,
                                            );
                                            scratch.clips[slot][idx] = m;
                                            any_nz |= m != 0;
                                        }
                                    }
                                    if !any_nz {
                                        scratch.clip_dead_depth = scratch.clip_depth;
                                    }
                                }
                            }
                        } else {
                            scratch.clips[slot].fill(0);
                            scratch.clip_dead_depth = scratch.clip_depth;
                        }
                    } else if let Some(InstanceExtra::ClipDirectPath(dp_idx)) = extra {
                        if let Some(pdp) = prepared_dps.get(*dp_idx as usize) {
                            pdp.eval_tile_clip_mask_8x8(
                                tx,
                                ty,
                                tile_w,
                                tile_h,
                                &mut scratch.mask_buf,
                                &mut scratch.crossings,
                            );
                        } else {
                            scratch.mask_buf.fill(0);
                        }
                        let mut any_nz = false;
                        for i in 0..TILE_PIXELS {
                            let m = scratch.clips[slot][i] & scratch.mask_buf[i];
                            scratch.clips[slot][i] = m;
                            any_nz |= m != 0;
                        }
                        if !any_nz {
                            scratch.clip_dead_depth = scratch.clip_depth;
                        }
                    } else if (inst.payload_a as usize) < atlas.headers.len() {
                        let tr = transforms
                            .get(inst.inv_ctm_idx as usize)
                            .copied()
                            .unwrap_or(TransformEntry::IDENTITY);
                        let inv_m = [
                            tr.m[0] * inv_zx,
                            tr.m[1] * inv_zx,
                            tr.m[2] * inv_zy,
                            tr.m[3] * inv_zy,
                            tr.m[4] - tr.m[0] * pan[0] * inv_zx - tr.m[2] * pan[1] * inv_zy,
                            tr.m[5] - tr.m[1] * pan[0] * inv_zx - tr.m[3] * pan[1] * inv_zy,
                        ];
                        let (min_em, max_em) = screen_box_to_em(
                            inv_m,
                            x0 as f32,
                            y0 as f32,
                            (x0 + tile_w) as f32,
                            (y0 + tile_h) as f32,
                        );
                        match classify_slug_box(atlas, inst.payload_a, min_em, max_em, even_odd) {
                            2 => {}
                            0 => {
                                scratch.clips[slot].fill(0);
                                scratch.clip_dead_depth = scratch.clip_depth;
                            }
                            _ => {
                                let mut any_nz = false;
                                for ly in 0..tile_h {
                                    let py = (y0 + ly) as f32;
                                    let row_base = ly * TILE_SIZE;
                                    for lx in 0..tile_w {
                                        let idx = row_base + lx;
                                        let cur = scratch.clips[slot][idx];
                                        if cur == 0 {
                                            continue;
                                        }
                                        let m = eval_slug_pixel_mask_8x8_intersect(
                                            atlas,
                                            inst.payload_a,
                                            (x0 + lx) as f32,
                                            py,
                                            inv_m,
                                            even_odd,
                                            cur,
                                        );
                                        scratch.clips[slot][idx] = m;
                                        any_nz |= m != 0;
                                    }
                                }
                                if !any_nz {
                                    scratch.clip_dead_depth = scratch.clip_depth;
                                }
                            }
                        }
                    } else {
                        scratch.clips[slot].fill(0);
                        scratch.clip_dead_depth = scratch.clip_depth;
                    }
                    continue;
                }

                let depth = scratch.clip_depth;
                if scratch.clips.len() <= depth {
                    scratch.clips.push([0u64; TILE_PIXELS]);
                }
                scratch.clip_depth = depth + 1;
                if scratch.clip_dead_depth != 0 {
                    continue;
                }

                if (flags & prim_flags::CLIP_F32) != 0 {
                    if let Some(cf) = page.clip_shapes_f32.get(inst.payload_a as usize) {
                        let bx0 = (x0 as f32 - pan[0]) * inv_zx;
                        let bx1 = ((x0 + tile_w) as f32 - pan[0]) * inv_zx;
                        let by0 = (y0 as f32 - pan[1]) * inv_zy;
                        let by1 = ((y0 + tile_h) as f32 - pan[1]) * inv_zy;
                        match classify_clip_f32(
                            &page.clip_segs_f32,
                            cf,
                            bx0.min(bx1),
                            by0.min(by1),
                            bx0.max(bx1),
                            by0.max(by1),
                            even_odd,
                        ) {
                            0 => scratch.mask_buf.fill(0),
                            2 => scratch.mask_buf.fill(u64::MAX),
                            _ => {
                                let parent = if depth > 0 {
                                    Some(scratch.clips[depth - 1])
                                } else {
                                    None
                                };
                                scratch.mask_buf.fill(0);
                                let mut by = 0usize;
                                while by < tile_h {
                                    let by1_l = (by + 4).min(tile_h);
                                    let sby0 = ((y0 + by) as f32 - pan[1]) * inv_zy;
                                    let sby1 = ((y0 + by1_l) as f32 - pan[1]) * inv_zy;
                                    let mut bx = 0usize;
                                    while bx < tile_w {
                                        let bx1_l = (bx + 4).min(tile_w);
                                        let sbx0 = ((x0 + bx) as f32 - pan[0]) * inv_zx;
                                        let sbx1 = ((x0 + bx1_l) as f32 - pan[0]) * inv_zx;
                                        match classify_clip_f32(
                                            &page.clip_segs_f32,
                                            cf,
                                            sbx0.min(sbx1),
                                            sby0.min(sby1),
                                            sbx0.max(sbx1),
                                            sby0.max(sby1),
                                            even_odd,
                                        ) {
                                            0 => {}
                                            2 => {
                                                for ly in by..by1_l {
                                                    let rb = ly * TILE_SIZE;
                                                    scratch.mask_buf[rb + bx..rb + bx1_l]
                                                        .fill(u64::MAX);
                                                }
                                            }
                                            _ => {
                                                for ly in by..by1_l {
                                                    let py = (y0 + ly) as f32;
                                                    let rb = ly * TILE_SIZE;
                                                    for lx in bx..bx1_l {
                                                        let idx = rb + lx;
                                                        let base_m =
                                                            parent.map_or(u64::MAX, |p| p[idx]);
                                                        if base_m == 0 {
                                                            continue;
                                                        }
                                                        scratch.mask_buf[idx] =
                                                            eval_clip_f32_mask_8x8_intersect(
                                                                &page.clip_segs_f32,
                                                                cf,
                                                                (x0 + lx) as f32,
                                                                py,
                                                                inv_zx,
                                                                inv_zy,
                                                                pan,
                                                                even_odd,
                                                                base_m,
                                                            );
                                                    }
                                                }
                                            }
                                        }
                                        bx = bx1_l;
                                    }
                                    by = by1_l;
                                }
                            }
                        }
                    } else {
                        scratch.mask_buf.fill(0);
                    }
                } else if let Some(InstanceExtra::ClipDirectPath(dp_idx)) = extra {
                    if let Some(pdp) = prepared_dps.get(*dp_idx as usize) {
                        pdp.eval_tile_clip_mask_8x8(
                            tx,
                            ty,
                            tile_w,
                            tile_h,
                            &mut scratch.mask_buf,
                            &mut scratch.crossings,
                        );
                    } else {
                        scratch.mask_buf.fill(0);
                    }
                } else if (inst.payload_a as usize) < atlas.headers.len() {
                    let tr = transforms
                        .get(inst.inv_ctm_idx as usize)
                        .copied()
                        .unwrap_or(TransformEntry::IDENTITY);
                    let inv_m = [
                        tr.m[0] * inv_zx,
                        tr.m[1] * inv_zx,
                        tr.m[2] * inv_zy,
                        tr.m[3] * inv_zy,
                        tr.m[4] - tr.m[0] * pan[0] * inv_zx - tr.m[2] * pan[1] * inv_zy,
                        tr.m[5] - tr.m[1] * pan[0] * inv_zx - tr.m[3] * pan[1] * inv_zy,
                    ];
                    let (min_em, max_em) = screen_box_to_em(
                        inv_m,
                        x0 as f32,
                        y0 as f32,
                        (x0 + tile_w) as f32,
                        (y0 + tile_h) as f32,
                    );
                    match classify_slug_box(atlas, inst.payload_a, min_em, max_em, even_odd) {
                        0 => scratch.mask_buf.fill(0),
                        2 => scratch.mask_buf.fill(u64::MAX),
                        _ => {
                            let parent = if depth > 0 {
                                Some(scratch.clips[depth - 1])
                            } else {
                                None
                            };
                            scratch.mask_buf.fill(0);
                            let mut by = 0usize;
                            while by < tile_h {
                                let by1_l = (by + 4).min(tile_h);
                                let mut bx = 0usize;
                                while bx < tile_w {
                                    let bx1_l = (bx + 4).min(tile_w);
                                    let (bmin, bmax) = screen_box_to_em(
                                        inv_m,
                                        (x0 + bx) as f32,
                                        (y0 + by) as f32,
                                        (x0 + bx1_l) as f32,
                                        (y0 + by1_l) as f32,
                                    );
                                    match classify_slug_box(
                                        atlas,
                                        inst.payload_a,
                                        bmin,
                                        bmax,
                                        even_odd,
                                    ) {
                                        0 => {}
                                        2 => {
                                            for ly in by..by1_l {
                                                let rb = ly * TILE_SIZE;
                                                scratch.mask_buf[rb + bx..rb + bx1_l]
                                                    .fill(u64::MAX);
                                            }
                                        }
                                        _ => {
                                            for ly in by..by1_l {
                                                let py = (y0 + ly) as f32;
                                                let rb = ly * TILE_SIZE;
                                                for lx in bx..bx1_l {
                                                    let idx = rb + lx;
                                                    let base_m =
                                                        parent.map_or(u64::MAX, |p| p[idx]);
                                                    if base_m == 0 {
                                                        continue;
                                                    }
                                                    scratch.mask_buf[idx] =
                                                        eval_slug_pixel_mask_8x8_intersect(
                                                            atlas,
                                                            inst.payload_a,
                                                            (x0 + lx) as f32,
                                                            py,
                                                            inv_m,
                                                            even_odd,
                                                            base_m,
                                                        );
                                                }
                                            }
                                        }
                                    }
                                    bx = bx1_l;
                                }
                                by = by1_l;
                            }
                        }
                    }
                } else {
                    scratch.mask_buf.fill(0);
                }

                let mut any_nz = false;
                if depth == 0 {
                    for i in 0..TILE_PIXELS {
                        let m = scratch.mask_buf[i];
                        scratch.clips[0][i] = m;
                        any_nz |= m != 0;
                    }
                } else {
                    for i in 0..TILE_PIXELS {
                        let m = scratch.clips[depth - 1][i] & scratch.mask_buf[i];
                        scratch.clips[depth][i] = m;
                        any_nz |= m != 0;
                    }
                }
                if !any_nz {
                    scratch.clip_dead_depth = scratch.clip_depth;
                }
            }
            PrimKind::ClipPop => {
                if scratch.clip_depth > 0 {
                    if scratch.clip_dead_depth == scratch.clip_depth {
                        scratch.clip_dead_depth = 0;
                    }
                    scratch.clip_depth -= 1;
                }
            }
            _ => {
                if scratch.clip_dead_depth != 0 {
                    continue;
                }
                let flags = inst.flags();
                let amul = inst_alpha_mul.get(inst_idx).copied().unwrap_or(1.0);
                let stroke_hw = f16::from_bits(inst.aux_f16[0]).to_f32();
                let opacity = (f16::from_bits(inst.aux_f16[1]).to_f32().clamp(0.0, 1.0) * amul)
                    .clamp(0.0, 1.0);
                let smask: Option<&SoftMaskBuffer> = page
                    .instance_smasks
                    .get(inst_idx)
                    .copied()
                    .filter(|&i| i != u16::MAX)
                    .and_then(|i| page.soft_masks.get(i as usize))
                    .map(std::sync::Arc::as_ref);
                let tr = transforms
                    .get(inst.inv_ctm_idx as usize)
                    .copied()
                    .unwrap_or(TransformEntry::IDENTITY);
                let active_clip = if scratch.clip_depth > 0 {
                    Some(&scratch.clips[scratch.clip_depth - 1])
                } else {
                    None
                };

                let slug_shape_scale = if kind == PrimKind::SlugShape {
                    let s = f16::from_bits(inst.aux_f16[2]).to_f32();
                    if s > 0.0 { s } else { 1.0 }
                } else {
                    1.0
                };
                // Fast integer unpack of solid color `(sr, sg, sb, base_a_f32, is_opaque)`
                let (sr, sg, sb, base_a, opaque_solid) =
                    if (flags & prim_flags::PAINT_INDIRECT) != 0 {
                        let p = paints
                            .get(inst.paint_or_color as usize)
                            .map(|p| p.params0)
                            .unwrap_or([0.0; 4]);
                        let (cs, a0) = premul_to_straight(p);
                        let a = (a0 * amul * slug_shape_scale).clamp(0.0, 1.0);
                        (
                            (cs[0] * 255.0 + 0.5) as u8,
                            (cs[1] * 255.0 + 0.5) as u8,
                            (cs[2] * 255.0 + 0.5) as u8,
                            a,
                            a >= 0.9999,
                        )
                    } else {
                        let [r, g, b, a0] = inst.paint_or_color.to_le_bytes();
                        if a0 == 255 && amul >= 0.9999 && slug_shape_scale >= 0.9999 {
                            (r, g, b, 1.0f32, true)
                        } else if a0 == 0 || amul <= 0.0 {
                            (0, 0, 0, 0.0f32, false)
                        } else {
                            let inv = 255.0 / a0 as f32;
                            let a = (a0 as f32 * (1.0 / 255.0) * amul * slug_shape_scale)
                                .clamp(0.0, 1.0);
                            (
                                ((r as f32 * inv).min(255.0) + 0.5) as u8,
                                ((g as f32 * inv).min(255.0) + 0.5) as u8,
                                ((b as f32 * inv).min(255.0) + 0.5) as u8,
                                a,
                                a >= 0.9999,
                            )
                        }
                    };
                let solid_px = [sr, sg, sb, 255u8];

                // Sidecar Case 1: Mega-Path `DirectPathData`
                if let Some(InstanceExtra::DirectPath(dp_idx)) = extra {
                    if let Some(pdp) = prepared_dps.get(*dp_idx as usize) {
                        if base_a <= 0.0 {
                            continue;
                        }
                        let tc = pdp.eval_tile_coverage_u8(
                            tx,
                            ty,
                            tile_w,
                            tile_h,
                            &mut scratch.cov_buf,
                            &mut scratch.crossings,
                        );
                        if matches!(tc, TileCovU8::Empty) {
                            continue;
                        }
                        let pr = inst_pixel_rect(inst.bbox_q12_4, inv_sx, inv_sy, zoom, pan, w, h);
                        let lx0 = pr[0].saturating_sub(x0).min(tile_w);
                        let lx1 = pr[2].saturating_sub(x0).min(tile_w);
                        let ly0 = pr[1].saturating_sub(y0).min(tile_h);
                        let ly1 = pr[3].saturating_sub(y0).min(tile_h);
                        match tc {
                            TileCovU8::Empty => {}
                            TileCovU8::Full => {
                                if opaque_solid && active_clip.is_none() {
                                    for ly in ly0..ly1 {
                                        let rb = ly * TILE_SIZE;
                                        tile_rgba[rb + lx0..rb + lx1].fill(solid_px);
                                    }
                                } else {
                                    let base_u8 = (base_a * 255.0 + 0.5) as u8;
                                    for ly in ly0..ly1 {
                                        let rb = ly * TILE_SIZE;
                                        for lx in lx0..lx1 {
                                            let idx = rb + lx;
                                            let sa = match active_clip {
                                                Some(cm) => {
                                                    let m = cm[idx];
                                                    if m == 0 {
                                                        continue;
                                                    }
                                                    if m == u64::MAX {
                                                        base_u8
                                                    } else {
                                                        ((base_u8 as u32 * m.count_ones() + 32)
                                                            >> 6)
                                                            as u8
                                                    }
                                                }
                                                None => base_u8,
                                            };
                                            blend_straight_u8(&mut tile_rgba[idx], sr, sg, sb, sa);
                                        }
                                    }
                                }
                            }
                            TileCovU8::MixedU8(blk) => {
                                if opaque_solid && active_clip.is_none() {
                                    for ly in ly0..ly1 {
                                        let rb = ly * TILE_SIZE;
                                        for lx in lx0..lx1 {
                                            let idx = rb + lx;
                                            let a = blk[idx];
                                            if a == 255 {
                                                tile_rgba[idx] = solid_px;
                                            } else if a != 0 {
                                                blend_straight_u8(
                                                    &mut tile_rgba[idx],
                                                    sr,
                                                    sg,
                                                    sb,
                                                    a,
                                                );
                                            }
                                        }
                                    }
                                } else {
                                    let base_u32 = (base_a * 255.0 + 0.5) as u32;
                                    for ly in ly0..ly1 {
                                        let rb = ly * TILE_SIZE;
                                        for lx in lx0..lx1 {
                                            let idx = rb + lx;
                                            let a = blk[idx];
                                            if a == 0 {
                                                continue;
                                            }
                                            let sa = match active_clip {
                                                Some(cm) => {
                                                    let m = cm[idx];
                                                    if m == 0 {
                                                        continue;
                                                    }
                                                    if m == u64::MAX {
                                                        div255_round(a as u32 * base_u32)
                                                    } else {
                                                        let ca = div255_round(a as u32 * base_u32)
                                                            as u32;
                                                        ((ca * m.count_ones() + 32) >> 6) as u8
                                                    }
                                                }
                                                None => div255_round(a as u32 * base_u32),
                                            };
                                            blend_straight_u8(&mut tile_rgba[idx], sr, sg, sb, sa);
                                        }
                                    }
                                }
                            }
                            TileCovU8::MixedF32 => {
                                if opaque_solid && active_clip.is_none() {
                                    for ly in ly0..ly1 {
                                        let rb = ly * TILE_SIZE;
                                        for lx in lx0..lx1 {
                                            let idx = rb + lx;
                                            let cov = scratch.cov_buf[idx];
                                            if cov <= 0.0 {
                                                continue;
                                            }
                                            if cov >= 0.9999 {
                                                tile_rgba[idx] = solid_px;
                                            } else {
                                                blend_straight_u8(
                                                    &mut tile_rgba[idx],
                                                    sr,
                                                    sg,
                                                    sb,
                                                    (cov * 255.0 + 0.5) as u8,
                                                );
                                            }
                                        }
                                    }
                                } else {
                                    let scale_a = base_a * 255.0;
                                    for ly in ly0..ly1 {
                                        let rb = ly * TILE_SIZE;
                                        for lx in lx0..lx1 {
                                            let idx = rb + lx;
                                            let cov = scratch.cov_buf[idx];
                                            if cov <= 0.0 {
                                                continue;
                                            }
                                            let cf = match active_clip {
                                                Some(cm) => {
                                                    let m = cm[idx];
                                                    if m == 0 {
                                                        continue;
                                                    }
                                                    if m == u64::MAX {
                                                        1.0
                                                    } else {
                                                        m.count_ones() as f32 * (1.0 / 64.0)
                                                    }
                                                }
                                                None => 1.0,
                                            };
                                            let sa =
                                                (cov * cf * scale_a + 0.5).clamp(0.0, 255.0) as u8;
                                            blend_straight_u8(&mut tile_rgba[idx], sr, sg, sb, sa);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }

                // Sidecar Case 2: Periodic `TilingPatternData`
                if let Some(InstanceExtra::TilingPattern {
                    pat_idx,
                    slug_header,
                    slug_even_odd,
                    direct_path,
                }) = extra
                {
                    let Some(pat) = page.tiling_patterns.get(*pat_idx as usize) else {
                        continue;
                    };
                    if let Some(dp_idx) = *direct_path
                        && let Some(pdp) = prepared_dps.get(dp_idx as usize)
                    {
                        match pdp.eval_tile_coverage(
                            tx,
                            ty,
                            tile_w,
                            tile_h,
                            &mut scratch.cov_buf,
                            &mut scratch.crossings,
                        ) {
                            TileCov::Empty => continue,
                            TileCov::Full => scratch.cov_buf.fill(1.0),
                            TileCov::Mixed => {}
                        }
                    }
                    let inv_m = [
                        tr.m[0] * inv_zx,
                        tr.m[1] * inv_zx,
                        tr.m[2] * inv_zy,
                        tr.m[3] * inv_zy,
                        tr.m[4] - tr.m[0] * pan[0] * inv_zx - tr.m[2] * pan[1] * inv_zy,
                        tr.m[5] - tr.m[1] * pan[0] * inv_zx - tr.m[3] * pan[1] * inv_zy,
                    ];
                    let rx0 = inst.bbox_q12_4[0] as f32 * inv_sx * zoom[0] + pan[0];
                    let ry0 = inst.bbox_q12_4[1] as f32 * inv_sy * zoom[1] + pan[1];
                    let rx1 = inst.bbox_q12_4[2] as f32 * inv_sx * zoom[0] + pan[0];
                    let ry1 = inst.bbox_q12_4[3] as f32 * inv_sy * zoom[1] + pan[1];
                    let lx0 =
                        ((rx0.floor() as isize) - x0 as isize).clamp(0, tile_w as isize) as usize;
                    let lx1 = ((rx1.ceil() as isize) - x0 as isize)
                        .clamp(lx0 as isize, tile_w as isize)
                        as usize;
                    let ly0 =
                        ((ry0.floor() as isize) - y0 as isize).clamp(0, tile_h as isize) as usize;
                    let ly1 = ((ry1.ceil() as isize) - y0 as isize)
                        .clamp(ly0 as isize, tile_h as isize)
                        as usize;
                    if lx0 >= lx1 || ly0 >= ly1 {
                        continue;
                    }
                    let is_rect_only = direct_path.is_none() && slug_header.is_none();
                    for ly in ly0..ly1 {
                        let py_c = (y0 + ly) as f32 + 0.5;
                        let cy = if is_rect_only {
                            interval_cov_1d(py_c, ry0, ry1)
                        } else {
                            1.0
                        };
                        if cy <= 0.0 {
                            continue;
                        }
                        let page_y = ((y0 + ly) as f64 + 0.5 - pan[1] as f64) * inv_zy as f64;
                        let rb = ly * TILE_SIZE;
                        for lx in lx0..lx1 {
                            let idx = rb + lx;
                            let clip_f = match active_clip {
                                Some(cm) => {
                                    let m = cm[idx];
                                    if m == 0 {
                                        continue;
                                    }
                                    if m == u64::MAX {
                                        1.0
                                    } else {
                                        m.count_ones() as f32 * (1.0 / 64.0)
                                    }
                                }
                                None => 1.0,
                            };
                            let shape_cov = if direct_path.is_some() {
                                scratch.cov_buf[idx]
                            } else if let Some(hdr) = *slug_header {
                                eval_slug_coverage_rgss(
                                    atlas,
                                    hdr,
                                    (x0 + lx) as f32 + 0.5,
                                    py_c,
                                    inv_m,
                                    *slug_even_odd,
                                )
                            } else {
                                interval_cov_1d((x0 + lx) as f32 + 0.5, rx0, rx1) * cy
                            };
                            if shape_cov <= 0.0 {
                                continue;
                            }
                            let page_x = ((x0 + lx) as f64 + 0.5 - pan[0] as f64) * inv_zx as f64;
                            let sample = sample_tiling_pattern(pat, page_x, page_y);
                            let (cs, sa) = premul_to_straight(sample);
                            let eff_a = (shape_cov * clip_f * sa * opacity * 255.0 + 0.5)
                                .clamp(0.0, 255.0) as u8;
                            blend_straight_u8(
                                &mut tile_rgba[idx],
                                (cs[0] * 255.0 + 0.5) as u8,
                                (cs[1] * 255.0 + 0.5) as u8,
                                (cs[2] * 255.0 + 0.5) as u8,
                                eff_a,
                            );
                        }
                    }
                    continue;
                }

                // Exact analytical area-union accumulator for ultra-tiny (`< 0.25 px`) same-color
                // opaque axis-aligned `SdfRect` grids (eliminates `u8` alpha underflow).
                if op_pos + 2 < ops.len()
                    && is_subpixel_rect_run_op(
                        page,
                        transforms,
                        inst_alpha_mul,
                        inst_idx_u32,
                        inst.paint_or_color,
                        zoom,
                        false,
                    )
                    && is_subpixel_rect_run_op(
                        page,
                        transforms,
                        inst_alpha_mul,
                        ops[op_pos],
                        inst.paint_or_color,
                        zoom,
                        false,
                    )
                    && is_subpixel_rect_run_op(
                        page,
                        transforms,
                        inst_alpha_mul,
                        ops[op_pos + 1],
                        inst.paint_or_color,
                        zoom,
                        false,
                    )
                {
                    let run_col = inst.paint_or_color;
                    let [rr, rg, rb_c, _] = run_col.to_le_bytes();
                    let run_px = [rr, rg, rb_c, 255];
                    op_pos = rasterize_subpixel_rect_run_cov(
                        page,
                        transforms,
                        inst_alpha_mul,
                        ops,
                        op_pos - 1,
                        run_col,
                        false,
                        x0,
                        y0,
                        tile_w,
                        tile_h,
                        w,
                        h,
                        inv_sx,
                        inv_sy,
                        zoom,
                        pan,
                        &mut scratch.cov_buf,
                    );
                    for ly in 0..tile_h {
                        let rb = ly * TILE_SIZE;
                        for lx in 0..tile_w {
                            let idx = rb + lx;
                            let mut c = scratch.cov_buf[idx];
                            if c <= 0.0 {
                                continue;
                            }
                            if let Some(cm) = active_clip {
                                let m = cm[idx];
                                if m == 0 {
                                    continue;
                                }
                                if m != u64::MAX {
                                    c *= m.count_ones() as f32 * (1.0 / 64.0);
                                }
                            }
                            if c >= 0.9999 {
                                tile_rgba[idx] = run_px;
                            } else {
                                let sa = (c * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                                if sa > 0 {
                                    blend_straight_u8(&mut tile_rgba[idx], rr, rg, rb_c, sa);
                                }
                            }
                        }
                    }
                    continue;
                }

                // Fast exact 8×8 subpixel bitmask union for consecutive small same-color opaque SDF runs.
                if op_pos + 2 < ops.len()
                    && is_micro_sdf_union_op(
                        page,
                        transforms,
                        inst_alpha_mul,
                        inst_idx_u32,
                        inst.paint_or_color,
                        zoom,
                        z_iso,
                        false,
                    )
                    && is_micro_sdf_union_op(
                        page,
                        transforms,
                        inst_alpha_mul,
                        ops[op_pos],
                        inst.paint_or_color,
                        zoom,
                        z_iso,
                        false,
                    )
                    && is_micro_sdf_union_op(
                        page,
                        transforms,
                        inst_alpha_mul,
                        ops[op_pos + 1],
                        inst.paint_or_color,
                        zoom,
                        z_iso,
                        false,
                    )
                    && is_micro_sdf_union_op(
                        page,
                        transforms,
                        inst_alpha_mul,
                        ops[op_pos + 2],
                        inst.paint_or_color,
                        zoom,
                        z_iso,
                        false,
                    )
                {
                    let run_col = inst.paint_or_color;
                    let [rr, rg, rb_c, _] = run_col.to_le_bytes();
                    let run_px = [rr, rg, rb_c, 255];
                    op_pos = rasterize_micro_sdf_run_mask_8x8(
                        page,
                        transforms,
                        inst_alpha_mul,
                        ops,
                        op_pos - 1,
                        run_col,
                        false,
                        x0,
                        y0,
                        tile_w,
                        tile_h,
                        w,
                        h,
                        inv_sx,
                        inv_sy,
                        zoom,
                        pan,
                        inv_zx,
                        inv_zy,
                        z_iso,
                        &mut scratch.mask_buf,
                    );
                    for ly in 0..tile_h {
                        let rb = ly * TILE_SIZE;
                        for lx in 0..tile_w {
                            let idx = rb + lx;
                            let mut m = scratch.mask_buf[idx];
                            if m == 0 {
                                continue;
                            }
                            if let Some(cm) = active_clip {
                                m &= cm[idx];
                                if m == 0 {
                                    continue;
                                }
                            }
                            if m == u64::MAX {
                                tile_rgba[idx] = run_px;
                            } else {
                                let sa = ((m.count_ones() * 255 + 32) >> 6) as u8;
                                blend_straight_u8(&mut tile_rgba[idx], rr, rg, rb_c, sa);
                            }
                        }
                    }
                    continue;
                }

                let rep = inst_repeat_count
                    .get(inst_idx_u32 as usize)
                    .copied()
                    .unwrap_or(1);

                // Fast Path 1: Axis-aligned solid filled `SdfRect`
                if kind == PrimKind::SdfRect
                    && rep == 1
                    && smask.is_none()
                    && (flags & prim_flags::STROKED_OR_MASK) == 0
                    && tr.m[1].abs() < 1e-6
                    && tr.m[2].abs() < 1e-6
                    && tr.m[0].abs() > 1e-9
                    && tr.m[3].abs() > 1e-9
                {
                    if base_a <= 0.0 {
                        continue;
                    }
                    let inv_a = 1.0 / tr.m[0];
                    let inv_d = 1.0 / tr.m[3];
                    let px_a0 = (-tr.m[4] * inv_a) * zoom[0] + pan[0];
                    let px_a1 = ((1.0 - tr.m[4]) * inv_a) * zoom[0] + pan[0];
                    let py_a0 = (-tr.m[5] * inv_d) * zoom[1] + pan[1];
                    let py_a1 = ((1.0 - tr.m[5]) * inv_d) * zoom[1] + pan[1];
                    let cb = inst_clip_bounds(inst.bbox_q12_4, inv_sx, inv_sy, zoom, pan);
                    let rx0 = px_a0.min(px_a1).max(cb[0]);
                    let rx1 = px_a0.max(px_a1).min(cb[2]);
                    let ry0 = py_a0.min(py_a1).max(cb[1]);
                    let ry1 = py_a0.max(py_a1).min(cb[3]);
                    if rx1 <= rx0 || ry1 <= ry0 {
                        continue;
                    }
                    let lx0 =
                        ((rx0.floor() as isize) - x0 as isize).clamp(0, tile_w as isize) as usize;
                    let lx1 = ((rx1.ceil() as isize) - x0 as isize)
                        .clamp(lx0 as isize, tile_w as isize)
                        as usize;
                    let ly0 =
                        ((ry0.floor() as isize) - y0 as isize).clamp(0, tile_h as isize) as usize;
                    let ly1 = ((ry1.ceil() as isize) - y0 as isize)
                        .clamp(ly0 as isize, tile_h as isize)
                        as usize;
                    if lx0 >= lx1 || ly0 >= ly1 {
                        continue;
                    }
                    let opaque_fast = opaque_solid && active_clip.is_none();
                    let full_x0 = ((rx0.ceil() as isize) - x0 as isize)
                        .clamp(lx0 as isize, lx1 as isize)
                        as usize;
                    let full_x1 = ((rx1.floor() as isize) - x0 as isize)
                        .clamp(full_x0 as isize, lx1 as isize)
                        as usize;
                    for ly in ly0..ly1 {
                        let cy = interval_cov_1d((y0 + ly) as f32 + 0.5, ry0, ry1);
                        if cy <= 0.0 {
                            continue;
                        }
                        let rb = ly * TILE_SIZE;
                        if opaque_fast && cy >= 0.9999 {
                            for lx in lx0..full_x0 {
                                let cx = interval_cov_1d((x0 + lx) as f32 + 0.5, rx0, rx1);
                                blend_straight_u8(
                                    &mut tile_rgba[rb + lx],
                                    sr,
                                    sg,
                                    sb,
                                    (cx * 255.0 + 0.5) as u8,
                                );
                            }
                            if full_x1 > full_x0 {
                                tile_rgba[rb + full_x0..rb + full_x1].fill(solid_px);
                            }
                            for lx in full_x1..lx1 {
                                let cx = interval_cov_1d((x0 + lx) as f32 + 0.5, rx0, rx1);
                                blend_straight_u8(
                                    &mut tile_rgba[rb + lx],
                                    sr,
                                    sg,
                                    sb,
                                    (cx * 255.0 + 0.5) as u8,
                                );
                            }
                        } else {
                            let cy_a = cy * base_a * 255.0;
                            for lx in lx0..lx1 {
                                let cx = interval_cov_1d((x0 + lx) as f32 + 0.5, rx0, rx1);
                                if cx <= 0.0 {
                                    continue;
                                }
                                let idx = rb + lx;
                                let cf = match active_clip {
                                    Some(cm) => {
                                        let m = cm[idx];
                                        if m == 0 {
                                            continue;
                                        }
                                        if m == u64::MAX {
                                            1.0
                                        } else {
                                            m.count_ones() as f32 * (1.0 / 64.0)
                                        }
                                    }
                                    None => 1.0,
                                };
                                let sa = (cx * cf * cy_a + 0.5).clamp(0.0, 255.0) as u8;
                                blend_straight_u8(&mut tile_rgba[idx], sr, sg, sb, sa);
                            }
                        }
                    }
                    continue;
                }

                // General bbox clipped to tile
                let cb = inst_clip_bounds(inst.bbox_q12_4, inv_sx, inv_sy, zoom, pan);
                let pr = inst_pixel_rect(inst.bbox_q12_4, inv_sx, inv_sy, zoom, pan, w, h);
                let lx0 = pr[0].saturating_sub(x0).min(tile_w);
                let lx1 = pr[2].saturating_sub(x0).min(tile_w);
                let ly0 = pr[1].saturating_sub(y0).min(tile_h);
                let ly1 = pr[3].saturating_sub(y0).min(tile_h);
                if lx0 >= lx1 || ly0 >= ly1 {
                    continue;
                }

                // Fast Path 2: Axis-aligned horizontal / vertical `SdfLineCapsule`
                // Handles butt (`0`), square (`2`), and round (`1`, when `len_out >= 0.05`) caps.
                if kind == PrimKind::SdfLineCapsule && rep == 1 && smask.is_none() {
                    if base_a <= 0.0 {
                        continue;
                    }
                    let len_out = tr.px_scale[0] * z_iso;
                    let hw = (tr.px_scale[1] * z_iso).max(0.0);
                    let is_round = inst.payload_a != 0 && inst.payload_a != 2;
                    let is_horiz = tr.m[1].abs() < 1e-6 && tr.m[2].abs() < 1e-6;
                    let is_vert = !is_horiz && tr.m[0].abs() < 1e-6 && tr.m[3].abs() < 1e-6;
                    if is_horiz && (!is_round || len_out >= 0.05) {
                        let x_lo = if inst.payload_a == 0 { 0.0 } else { -hw };
                        let x_hi = if inst.payload_a == 0 {
                            len_out
                        } else {
                            len_out + hw
                        };
                        let m0 = tr.m[0] * inv_zx * z_iso;
                        let m3 = tr.m[3] * inv_zy * z_iso;
                        let b4 = (tr.m[4] - tr.m[0] * pan[0] * inv_zx) * z_iso;
                        let b5 = (tr.m[5] - tr.m[3] * pan[1] * inv_zy) * z_iso;
                        let thin_mul = if is_round && hw < 0.5 {
                            (2.0 * hw).clamp(0.0, 1.0)
                        } else {
                            1.0
                        };
                        // Precompute horizontal interior pixel span `[full_x0..full_x1)` where
                        // `cx == 1.0` to avoid per-pixel `interval_cov_1d`/`hypot` in line interiors.
                        let (full_x0, full_x1) = if m0.abs() > 1e-6 {
                            let (in_lo, in_hi) = if is_round {
                                (0.0f32, len_out)
                            } else {
                                (x_lo + 0.5, x_hi - 0.5)
                            };
                            if in_hi > in_lo {
                                let inv_m0 = 1.0 / m0;
                                let p_a = (in_lo - b4) * inv_m0 - 0.5;
                                let p_b = (in_hi - b4) * inv_m0 - 0.5;
                                let fx0 = (p_a.min(p_b).ceil() as isize - x0 as isize)
                                    .clamp(lx0 as isize, lx1 as isize)
                                    as usize;
                                let fx1 = (p_a.max(p_b).floor() as isize + 1 - x0 as isize)
                                    .clamp(fx0 as isize, lx1 as isize)
                                    as usize;
                                (fx0, fx1)
                            } else {
                                (lx1, lx1)
                            }
                        } else {
                            (lx1, lx1)
                        };
                        for ly in ly0..ly1 {
                            let ly_c = m3 * ((y0 + ly) as f32 + 0.5) + b5;
                            let abs_ly = ly_c.abs();
                            let cy = if is_round {
                                if abs_ly >= hw + 0.5 {
                                    continue;
                                }
                                ((hw + 0.5 - abs_ly).clamp(0.0, 1.0)) * thin_mul
                            } else {
                                let c = interval_cov_1d(ly_c, -hw, hw);
                                if c <= 0.0 {
                                    continue;
                                }
                                c
                            };
                            let rb = ly * TILE_SIZE;
                            let scale = cy * base_a * 255.0;
                            if active_clip.is_none() && full_x1 > full_x0 {
                                let cy_u8 = (scale + 0.5).clamp(0.0, 255.0) as u8;
                                if full_x0 == lx0 && full_x1 == lx1 {
                                    if cy_u8 == 255 {
                                        tile_rgba[rb + lx0..rb + lx1].fill(solid_px);
                                    } else if cy_u8 > 0 {
                                        for px in &mut tile_rgba[rb + lx0..rb + lx1] {
                                            blend_straight_u8(px, sr, sg, sb, cy_u8);
                                        }
                                    }
                                    continue;
                                }
                                // Fast interior fill + exact cap edges on `[lx0..full_x0)` & `[full_x1..lx1)`
                                if cy_u8 == 255 {
                                    tile_rgba[rb + full_x0..rb + full_x1].fill(solid_px);
                                } else if cy_u8 > 0 {
                                    for px in &mut tile_rgba[rb + full_x0..rb + full_x1] {
                                        blend_straight_u8(px, sr, sg, sb, cy_u8);
                                    }
                                }
                                for lx in (lx0..full_x0).chain(full_x1..lx1) {
                                    let lx_c = m0 * ((x0 + lx) as f32 + 0.5) + b4;
                                    let cov = if is_round {
                                        let dx = lx_c - lx_c.clamp(0.0, len_out);
                                        (hw + 0.5 - dx.hypot(abs_ly)).clamp(0.0, 1.0) * thin_mul
                                    } else {
                                        interval_cov_1d(lx_c, x_lo, x_hi) * cy
                                    };
                                    if cov > 0.0 {
                                        let sa =
                                            (cov * base_a * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                                        blend_straight_u8(&mut tile_rgba[rb + lx], sr, sg, sb, sa);
                                    }
                                }
                                continue;
                            }
                            if !is_round && active_clip.is_none() && opaque_solid && cy >= 0.9999 {
                                for lx in lx0..lx1 {
                                    let lx_c = m0 * ((x0 + lx) as f32 + 0.5) + b4;
                                    let cx = interval_cov_1d(lx_c, x_lo, x_hi);
                                    if cx >= 0.9999 {
                                        tile_rgba[rb + lx] = solid_px;
                                    } else if cx > 0.0 {
                                        blend_straight_u8(
                                            &mut tile_rgba[rb + lx],
                                            sr,
                                            sg,
                                            sb,
                                            (cx * 255.0 + 0.5) as u8,
                                        );
                                    }
                                }
                            } else {
                                for lx in lx0..lx1 {
                                    let lx_c = m0 * ((x0 + lx) as f32 + 0.5) + b4;
                                    let cov = if is_round {
                                        if lx_c >= 0.0 && lx_c <= len_out {
                                            cy
                                        } else {
                                            let dx = lx_c - lx_c.clamp(0.0, len_out);
                                            let d = dx.hypot(abs_ly);
                                            (hw + 0.5 - d).clamp(0.0, 1.0) * thin_mul
                                        }
                                    } else {
                                        interval_cov_1d(lx_c, x_lo, x_hi) * cy
                                    };
                                    if cov <= 0.0 {
                                        continue;
                                    }
                                    let idx = rb + lx;
                                    let cf = match active_clip {
                                        Some(cm) => {
                                            let m = cm[idx];
                                            if m == 0 {
                                                continue;
                                            }
                                            if m == u64::MAX {
                                                1.0
                                            } else {
                                                m.count_ones() as f32 * (1.0 / 64.0)
                                            }
                                        }
                                        None => 1.0,
                                    };
                                    let sa = if !is_round {
                                        (interval_cov_1d(lx_c, x_lo, x_hi) * cf * scale + 0.5)
                                            .clamp(0.0, 255.0)
                                            as u8
                                    } else {
                                        (cov * cf * base_a * 255.0 + 0.5).clamp(0.0, 255.0) as u8
                                    };
                                    blend_straight_u8(&mut tile_rgba[idx], sr, sg, sb, sa);
                                }
                            }
                        }
                        continue;
                    } else if is_vert && (!is_round || len_out >= 0.05) {
                        let x_lo = if inst.payload_a == 0 { 0.0 } else { -hw };
                        let x_hi = if inst.payload_a == 0 {
                            len_out
                        } else {
                            len_out + hw
                        };
                        let m1 = tr.m[1] * inv_zx * z_iso;
                        let m2 = tr.m[2] * inv_zy * z_iso;
                        let b4 = (tr.m[4] - tr.m[2] * pan[1] * inv_zy) * z_iso;
                        let b5 = (tr.m[5] - tr.m[1] * pan[0] * inv_zx) * z_iso;
                        let thin_mul = if is_round && hw < 0.5 {
                            (2.0 * hw).clamp(0.0, 1.0)
                        } else {
                            1.0
                        };
                        for ly in ly0..ly1 {
                            let lx_c = m2 * ((y0 + ly) as f32 + 0.5) + b4;
                            let dx_cap = lx_c - lx_c.clamp(0.0, len_out);
                            let cy = if is_round {
                                if dx_cap.abs() >= hw + 0.5 {
                                    continue;
                                }
                                1.0
                            } else {
                                let c = interval_cov_1d(lx_c, x_lo, x_hi);
                                if c <= 0.0 {
                                    continue;
                                }
                                c
                            };
                            let rb = ly * TILE_SIZE;
                            let scale = cy * base_a * 255.0;
                            for lx in lx0..lx1 {
                                let ly_c = m1 * ((x0 + lx) as f32 + 0.5) + b5;
                                let cov = if is_round {
                                    let abs_ly = ly_c.abs();
                                    if abs_ly >= hw + 0.5 {
                                        continue;
                                    }
                                    let d = if dx_cap == 0.0 {
                                        abs_ly
                                    } else {
                                        dx_cap.hypot(abs_ly)
                                    };
                                    (hw + 0.5 - d).clamp(0.0, 1.0) * thin_mul
                                } else {
                                    interval_cov_1d(ly_c, -hw, hw) * cy
                                };
                                if cov <= 0.0 {
                                    continue;
                                }
                                let idx = rb + lx;
                                let cf = match active_clip {
                                    Some(cm) => {
                                        let m = cm[idx];
                                        if m == 0 {
                                            continue;
                                        }
                                        if m == u64::MAX {
                                            1.0
                                        } else {
                                            m.count_ones() as f32 * (1.0 / 64.0)
                                        }
                                    }
                                    None => 1.0,
                                };
                                let sa = if !is_round {
                                    (interval_cov_1d(ly_c, -hw, hw) * cf * scale + 0.5)
                                        .clamp(0.0, 255.0) as u8
                                } else {
                                    (cov * cf * base_a * 255.0 + 0.5).clamp(0.0, 255.0) as u8
                                };
                                blend_straight_u8(&mut tile_rgba[idx], sr, sg, sb, sa);
                            }
                        }
                        continue;
                    }
                }

                let inv_m = [
                    tr.m[0] * inv_zx,
                    tr.m[1] * inv_zx,
                    tr.m[2] * inv_zy,
                    tr.m[3] * inv_zy,
                    tr.m[4] - tr.m[0] * pan[0] * inv_zx - tr.m[2] * pan[1] * inv_zy,
                    tr.m[5] - tr.m[1] * pan[0] * inv_zx - tr.m[3] * pan[1] * inv_zy,
                ];
                let du_px = (tr.m[0] * inv_zx).hypot(tr.m[2] * inv_zy);
                let dv_px = (tr.m[1] * inv_zx).hypot(tr.m[3] * inv_zy);

                // Fast Path 3: `SlugShape` (cached `GlyphMaskCache` + scanline + 4×4 box prune)
                if kind == PrimKind::SlugShape {
                    if (inst.payload_a as usize) >= atlas.headers.len() || base_a <= 0.0 {
                        continue;
                    }
                    let opaque_fast = opaque_solid && active_clip.is_none();

                    if let Some(gc) = glyph_cache
                        && let Some(&mref) = gc.inst_map.get(inst_idx)
                        && mref.mask_idx != u32::MAX
                    {
                        let ent = &gc.entries[mref.mask_idx as usize];
                        let mw = ent.w as usize;
                        let mh = ent.h as usize;
                        let ox = mref.ix0 + ent.rel_x0;
                        let oy = mref.iy0 + ent.rel_y0;
                        let mdata =
                            &gc.alpha[ent.data_off as usize..ent.data_off as usize + mw * mh];
                        let base_u32 = (base_a * 255.0 + 0.5) as u32;
                        for ly in ly0..ly1 {
                            let my = (y0 + ly) as i32 - oy;
                            if my < 0 || (my as usize) >= mh {
                                continue;
                            }
                            let mrow = &mdata[(my as usize) * mw..(my as usize + 1) * mw];
                            let rb = ly * TILE_SIZE;
                            if opaque_fast {
                                for lx in lx0..lx1 {
                                    let mx = (x0 + lx) as i32 - ox;
                                    if mx < 0 || (mx as usize) >= mw {
                                        continue;
                                    }
                                    let a = mrow[mx as usize];
                                    if a != 0 {
                                        blend_straight_u8(&mut tile_rgba[rb + lx], sr, sg, sb, a);
                                    }
                                }
                            } else {
                                for lx in lx0..lx1 {
                                    let mx = (x0 + lx) as i32 - ox;
                                    if mx < 0 || (mx as usize) >= mw {
                                        continue;
                                    }
                                    let a = mrow[mx as usize];
                                    if a == 0 {
                                        continue;
                                    }
                                    let idx = rb + lx;
                                    let sa = match active_clip {
                                        Some(cm) => {
                                            let m = cm[idx];
                                            if m == 0 {
                                                continue;
                                            }
                                            if m == u64::MAX {
                                                div255_round(a as u32 * base_u32)
                                            } else {
                                                let ca = div255_round(a as u32 * base_u32) as u32;
                                                ((ca * m.count_ones() + 32) >> 6) as u8
                                            }
                                        }
                                        None => div255_round(a as u32 * base_u32),
                                    };
                                    blend_straight_u8(&mut tile_rgba[idx], sr, sg, sb, sa);
                                }
                            }
                        }
                        continue;
                    }

                    let even_odd = (flags & prim_flags::EVEN_ODD) != 0;
                    let fill_solid_block = |tbuf: &mut [[u8; 4]; TILE_PIXELS],
                                            bx0: usize,
                                            bx1: usize,
                                            by0: usize,
                                            by1: usize| {
                        if opaque_fast {
                            for ly in by0..by1 {
                                let rb = ly * TILE_SIZE;
                                tbuf[rb + bx0..rb + bx1].fill(solid_px);
                            }
                        } else {
                            let base_u8 = (base_a * 255.0 + 0.5) as u8;
                            for ly in by0..by1 {
                                let rb = ly * TILE_SIZE;
                                for lx in bx0..bx1 {
                                    let idx = rb + lx;
                                    let sa = match active_clip {
                                        Some(cm) => {
                                            let m = cm[idx];
                                            if m == 0 {
                                                continue;
                                            }
                                            if m == u64::MAX {
                                                base_u8
                                            } else {
                                                ((base_u8 as u32 * m.count_ones() + 32) >> 6) as u8
                                            }
                                        }
                                        None => base_u8,
                                    };
                                    blend_straight_u8(&mut tbuf[idx], sr, sg, sb, sa);
                                }
                            }
                        }
                    };

                    let bw_px = lx1 - lx0;
                    let bh_px = ly1 - ly0;
                    if bw_px * bh_px >= 16 {
                        let (min_em, max_em) = screen_box_to_em(
                            inv_m,
                            (x0 + lx0) as f32 - 0.55,
                            (y0 + ly0) as f32 - 0.55,
                            (x0 + lx1) as f32 + 0.55,
                            (y0 + ly1) as f32 + 0.55,
                        );
                        match classify_slug_box(atlas, inst.payload_a, min_em, max_em, even_odd) {
                            0 => continue,
                            2 => {
                                fill_solid_block(tile_rgba, lx0, lx1, ly0, ly1);
                                continue;
                            }
                            _ => {}
                        }
                    }

                    if inv_m[1].abs() < 1e-6
                        && inv_m[2].abs() < 1e-6
                        && rasterize_slug_rect_scanline(
                            atlas,
                            inst.payload_a,
                            inv_m,
                            (x0 + lx0) as i32,
                            (y0 + ly0) as i32,
                            bw_px,
                            bh_px,
                            even_odd,
                            &mut scratch.cov_buf,
                            TILE_SIZE,
                        )
                    {
                        let scale_a = base_a * 255.0;
                        for (ry, ly) in (ly0..ly1).enumerate() {
                            let cov_row = &scratch.cov_buf[ry * TILE_SIZE..ry * TILE_SIZE + bw_px];
                            let rb = ly * TILE_SIZE;
                            if opaque_fast {
                                for (rx, &cov) in cov_row.iter().enumerate() {
                                    if cov <= 0.0 {
                                        continue;
                                    }
                                    let idx = rb + lx0 + rx;
                                    if cov >= 0.9999 {
                                        tile_rgba[idx] = solid_px;
                                    } else {
                                        blend_straight_u8(
                                            &mut tile_rgba[idx],
                                            sr,
                                            sg,
                                            sb,
                                            (cov * 255.0 + 0.5) as u8,
                                        );
                                    }
                                }
                            } else {
                                for (rx, &cov) in cov_row.iter().enumerate() {
                                    if cov <= 0.0 {
                                        continue;
                                    }
                                    let idx = rb + lx0 + rx;
                                    let cf = match active_clip {
                                        Some(cm) => {
                                            let m = cm[idx];
                                            if m == 0 {
                                                continue;
                                            }
                                            if m == u64::MAX {
                                                1.0
                                            } else {
                                                m.count_ones() as f32 * (1.0 / 64.0)
                                            }
                                        }
                                        None => 1.0,
                                    };
                                    blend_straight_u8(
                                        &mut tile_rgba[idx],
                                        sr,
                                        sg,
                                        sb,
                                        (cov * cf * scale_a + 0.5).clamp(0.0, 255.0) as u8,
                                    );
                                }
                            }
                        }
                        continue;
                    }

                    let scale_a = base_a * 255.0;
                    if bw_px >= 4 && bh_px >= 4 {
                        let mut by = ly0;
                        while by < ly1 {
                            let by1 = (by + 4).min(ly1);
                            let sy0 = (y0 + by) as f32 - 0.55;
                            let sy1 = (y0 + by1) as f32 + 0.55;
                            let mut bx = lx0;
                            while bx < lx1 {
                                let bx1 = (bx + 4).min(lx1);
                                let sx0 = (x0 + bx) as f32 - 0.55;
                                let sx1 = (x0 + bx1) as f32 + 0.55;
                                let (min_em, max_em) = screen_box_to_em(inv_m, sx0, sy0, sx1, sy1);
                                match classify_slug_box(
                                    atlas,
                                    inst.payload_a,
                                    min_em,
                                    max_em,
                                    even_odd,
                                ) {
                                    0 => {}
                                    2 => fill_solid_block(tile_rgba, bx, bx1, by, by1),
                                    _ => {
                                        for ly in by..by1 {
                                            let py = (y0 + ly) as f32 + 0.5;
                                            let rb = ly * TILE_SIZE;
                                            for lx in bx..bx1 {
                                                let idx = rb + lx;
                                                let cf = match active_clip {
                                                    Some(cm) => {
                                                        let m = cm[idx];
                                                        if m == 0 {
                                                            continue;
                                                        }
                                                        if m == u64::MAX {
                                                            1.0
                                                        } else {
                                                            m.count_ones() as f32 * (1.0 / 64.0)
                                                        }
                                                    }
                                                    None => 1.0,
                                                };
                                                let cov = eval_slug_coverage_rgss(
                                                    atlas,
                                                    inst.payload_a,
                                                    (x0 + lx) as f32 + 0.5,
                                                    py,
                                                    inv_m,
                                                    even_odd,
                                                );
                                                if cov > 0.0 {
                                                    blend_straight_u8(
                                                        &mut tile_rgba[idx],
                                                        sr,
                                                        sg,
                                                        sb,
                                                        (cov * cf * scale_a + 0.5).clamp(0.0, 255.0)
                                                            as u8,
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                                bx = bx1;
                            }
                            by = by1;
                        }
                    } else {
                        for ly in ly0..ly1 {
                            let py = (y0 + ly) as f32 + 0.5;
                            let rb = ly * TILE_SIZE;
                            for lx in lx0..lx1 {
                                let idx = rb + lx;
                                let cf = match active_clip {
                                    Some(cm) => {
                                        let m = cm[idx];
                                        if m == 0 {
                                            continue;
                                        }
                                        if m == u64::MAX {
                                            1.0
                                        } else {
                                            m.count_ones() as f32 * (1.0 / 64.0)
                                        }
                                    }
                                    None => 1.0,
                                };
                                let cov = eval_slug_coverage_rgss(
                                    atlas,
                                    inst.payload_a,
                                    (x0 + lx) as f32 + 0.5,
                                    py,
                                    inv_m,
                                    even_odd,
                                );
                                if cov > 0.0 {
                                    blend_straight_u8(
                                        &mut tile_rgba[idx],
                                        sr,
                                        sg,
                                        sb,
                                        (cov * cf * scale_a + 0.5).clamp(0.0, 255.0) as u8,
                                    );
                                }
                            }
                        }
                    }
                    continue;
                }

                // Fast Path 4: Axis-aligned `ImageQuad` `Rgba8`
                if kind == PrimKind::ImageQuad
                    && (flags & prim_flags::STROKED_OR_MASK) == 0
                    && tr.m[1].abs() < 1e-6
                    && tr.m[2].abs() < 1e-6
                    && let Some(TransducedImage::Rgba8 {
                        width: iw,
                        height: ih,
                        data,
                        ..
                    }) = page.images.get(inst.payload_a as usize)
                    && *iw > 0
                    && *ih > 0
                {
                    let paint_rec = paints.get(inst.paint_or_color as usize);
                    let mode_flag = paint_rec.map_or(0, |r| r.header[3]);
                    let fw = *iw as f32;
                    let fh = *ih as f32;
                    let fp_x = du_px * fw;
                    let fp_y = dv_px * fh;
                    if mode_flag != 2 && (mode_flag == 3 || (fp_x <= 1.05 && fp_y <= 1.05)) {
                        let sl = data.as_slice();
                        let iw_u = *iw as usize;
                        let ih_u = *ih as usize;
                        let op_u32 = (opacity * 255.0 + 0.5) as u32;
                        let fast_direct = op_u32 == 255 && active_clip.is_none() && smask.is_none();
                        let m0 = inv_m[0];
                        let m3 = inv_m[3];
                        let m4 = inv_m[4];
                        let m5 = inv_m[5];
                        for ly in ly0..ly1 {
                            let py = (y0 + ly) as f32 + 0.5;
                            let py_i = (y0 + ly) as i32;
                            let v = 1.0 - (m3 * py + m5);
                            if !(0.0..=1.0).contains(&v) {
                                continue;
                            }
                            let sy = ((v * fh).floor() as usize).min(ih_u - 1);
                            let srow = &sl[sy * iw_u * 4..(sy + 1) * iw_u * 4];
                            let rb = ly * TILE_SIZE;
                            if fast_direct {
                                for lx in lx0..lx1 {
                                    let u = m0 * ((x0 + lx) as f32 + 0.5) + m4;
                                    if !(0.0..=1.0).contains(&u) {
                                        continue;
                                    }
                                    let sx = ((u * fw).floor() as usize).min(iw_u - 1);
                                    let o = sx * 4;
                                    let a = srow[o + 3];
                                    if a == 255 {
                                        tile_rgba[rb + lx] =
                                            [srow[o], srow[o + 1], srow[o + 2], 255];
                                    } else if a != 0 {
                                        blend_premul_u8(
                                            &mut tile_rgba[rb + lx],
                                            srow[o],
                                            srow[o + 1],
                                            srow[o + 2],
                                            a,
                                        );
                                    }
                                }
                            } else {
                                for lx in lx0..lx1 {
                                    let u = m0 * ((x0 + lx) as f32 + 0.5) + m4;
                                    if !(0.0..=1.0).contains(&u) {
                                        continue;
                                    }
                                    let sx = ((u * fw).floor() as usize).min(iw_u - 1);
                                    let o = sx * 4;
                                    let a = srow[o + 3];
                                    if a == 0 {
                                        continue;
                                    }
                                    let idx = rb + lx;
                                    let mut scale_u32 = match active_clip {
                                        Some(cm) => {
                                            let m = cm[idx];
                                            if m == 0 {
                                                continue;
                                            }
                                            if m == u64::MAX {
                                                op_u32
                                            } else {
                                                (op_u32 * m.count_ones() + 32) >> 6
                                            }
                                        }
                                        None => op_u32,
                                    };
                                    if let Some(sm) = smask {
                                        let sm_u = sm.sample_u8((x0 + lx) as i32, py_i) as u32;
                                        if sm_u == 0 {
                                            continue;
                                        }
                                        scale_u32 = div255_round(scale_u32 * sm_u) as u32;
                                    }
                                    if scale_u32 == 255 {
                                        blend_premul_u8(
                                            &mut tile_rgba[idx],
                                            srow[o],
                                            srow[o + 1],
                                            srow[o + 2],
                                            a,
                                        );
                                    } else if scale_u32 != 0 {
                                        blend_premul_u8(
                                            &mut tile_rgba[idx],
                                            div255_round(srow[o] as u32 * scale_u32),
                                            div255_round(srow[o + 1] as u32 * scale_u32),
                                            div255_round(srow[o + 2] as u32 * scale_u32),
                                            div255_round(a as u32 * scale_u32),
                                        );
                                    }
                                }
                            }
                        }
                        continue;
                    } else if mode_flag != 2 {
                        // Fast Path 4B: Axis-aligned downsampled `Rgba8` box filter with stack-resident
                        // horizontal spans.
                        let sl = data.as_slice();
                        let iw_u = *iw as usize;
                        let ih_u = *ih as usize;
                        let op_u32 = (opacity * 255.0 + 0.5) as u32;
                        let fast_direct = op_u32 == 255 && active_clip.is_none() && smask.is_none();
                        let m0 = inv_m[0];
                        let m3 = inv_m[3];
                        let m4 = inv_m[4];
                        let m5 = inv_m[5];
                        #[derive(Copy, Clone, Default)]
                        struct TileBoxSpan {
                            i0: usize,
                            i1: usize,
                            wl: f32,
                            wr: f32,
                            inv_wsum: f32,
                            valid: bool,
                        }
                        let mut xspans = [TileBoxSpan::default(); TILE_SIZE];
                        for (lx, xspan) in xspans.iter_mut().enumerate().take(lx1).skip(lx0) {
                            let u = m0 * ((x0 + lx) as f32 + 0.5) + m4;
                            if (0.0..=1.0).contains(&u) {
                                let (fx0, fx1) = image_box_span(u, fw, fp_x, true);
                                let i0 = (fx0.floor() as usize).min(iw_u - 1);
                                let i1 = (fx1.ceil() as usize).clamp(i0 + 1, iw_u);
                                let wsum = (fx1 - fx0).max(1e-6);
                                let wl = ((i0 + 1) as f32 - fx0).min(wsum).max(0.0);
                                let wr = if i1 > i0 + 1 {
                                    (fx1 - (i1 - 1) as f32).min(wsum).max(0.0)
                                } else {
                                    0.0
                                };
                                *xspan = TileBoxSpan {
                                    i0,
                                    i1,
                                    wl,
                                    wr,
                                    inv_wsum: 1.0 / wsum,
                                    valid: true,
                                };
                            }
                        }
                        for ly in ly0..ly1 {
                            let py = (y0 + ly) as f32 + 0.5;
                            let py_i = (y0 + ly) as i32;
                            let v = 1.0 - (m3 * py + m5);
                            if !(0.0..=1.0).contains(&v) {
                                continue;
                            }
                            let (fy0, fy1) = image_box_span(v, fh, fp_y, true);
                            let iy0 = (fy0.floor() as usize).min(ih_u - 1);
                            let iy1 = (fy1.ceil() as usize).clamp(iy0 + 1, ih_u);
                            let step_y = ((iy1 - iy0) / 12).max(1);
                            let mut wy_sum = 0.0f32;
                            let mut wys: SmallVec<[(usize, f32); 16]> = SmallVec::new();
                            let mut sy = iy0;
                            while sy < iy1 {
                                let wy = if step_y == 1 {
                                    ((sy + 1) as f32).min(fy1) - (sy as f32).max(fy0)
                                } else {
                                    1.0
                                };
                                wys.push((sy * iw_u * 4, wy));
                                wy_sum += wy;
                                sy += step_y;
                            }
                            let inv_wy = 1.0 / wy_sum.max(1e-6);
                            let rb = ly * TILE_SIZE;
                            for (lx, &sp) in xspans.iter().enumerate().take(lx1).skip(lx0) {
                                if !sp.valid {
                                    continue;
                                }
                                let idx = rb + lx;
                                let scale_u32 = if fast_direct {
                                    255u32
                                } else {
                                    let mut sc_u = match active_clip {
                                        Some(cm) => {
                                            let m = cm[idx];
                                            if m == 0 {
                                                continue;
                                            }
                                            if m == u64::MAX {
                                                op_u32
                                            } else {
                                                (op_u32 * m.count_ones() + 32) >> 6
                                            }
                                        }
                                        None => op_u32,
                                    };
                                    if let Some(sm) = smask {
                                        let sm_u = sm.sample_u8((x0 + lx) as i32, py_i) as u32;
                                        if sm_u == 0 {
                                            continue;
                                        }
                                        sc_u = div255_round(sc_u * sm_u) as u32;
                                    }
                                    sc_u
                                };
                                if scale_u32 == 0 {
                                    continue;
                                }
                                let (mut ar, mut ag, mut ab, mut aa) =
                                    (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                                let has_r = sp.i1 > sp.i0 + 1;
                                let has_mid = sp.i1 > sp.i0 + 2;
                                for &(row_byte_off, wy) in &wys {
                                    let o0 = row_byte_off + sp.i0 * 4;
                                    let mut rr = sl[o0] as f32 * sp.wl;
                                    let mut rg = sl[o0 + 1] as f32 * sp.wl;
                                    let mut rb_c = sl[o0 + 2] as f32 * sp.wl;
                                    let mut ra = sl[o0 + 3] as f32 * sp.wl;
                                    if has_r {
                                        if has_mid {
                                            let (mut ir, mut ig, mut ib, mut ia) =
                                                (0u32, 0u32, 0u32, 0u32);
                                            for px in sl[row_byte_off + (sp.i0 + 1) * 4
                                                ..row_byte_off + (sp.i1 - 1) * 4]
                                                .as_chunks::<4>()
                                                .0
                                            {
                                                ir += px[0] as u32;
                                                ig += px[1] as u32;
                                                ib += px[2] as u32;
                                                ia += px[3] as u32;
                                            }
                                            rr += ir as f32;
                                            rg += ig as f32;
                                            rb_c += ib as f32;
                                            ra += ia as f32;
                                        }
                                        let oe = row_byte_off + (sp.i1 - 1) * 4;
                                        rr += sl[oe] as f32 * sp.wr;
                                        rg += sl[oe + 1] as f32 * sp.wr;
                                        rb_c += sl[oe + 2] as f32 * sp.wr;
                                        ra += sl[oe + 3] as f32 * sp.wr;
                                    }
                                    ar += rr * wy;
                                    ag += rg * wy;
                                    ab += rb_c * wy;
                                    aa += ra * wy;
                                }
                                let inv = inv_wy * sp.inv_wsum;
                                let a = (aa * inv + 0.5).clamp(0.0, 255.0) as u8;
                                if a == 0 {
                                    continue;
                                }
                                let r = (ar * inv + 0.5).clamp(0.0, 255.0) as u8;
                                let g = (ag * inv + 0.5).clamp(0.0, 255.0) as u8;
                                let b = (ab * inv + 0.5).clamp(0.0, 255.0) as u8;
                                if scale_u32 == 255 {
                                    if a == 255 {
                                        tile_rgba[idx] = [r, g, b, 255];
                                    } else {
                                        blend_premul_u8(&mut tile_rgba[idx], r, g, b, a);
                                    }
                                } else {
                                    blend_premul_u8(
                                        &mut tile_rgba[idx],
                                        div255_round(r as u32 * scale_u32),
                                        div255_round(g as u32 * scale_u32),
                                        div255_round(b as u32 * scale_u32),
                                        div255_round(a as u32 * scale_u32),
                                    );
                                }
                            }
                        }
                        continue;
                    }
                }

                // Fast Path 5: Linear-scan Axial `ShadingQuad`
                // Evaluates `u(px, py) = u_dx * px + u_dy * py + u_c` (1 FADD/px), with O(1)
                // constant-row `.fill(px)` whenever `|u_dx| < 1e-6` (vertical gradients).
                if kind == PrimKind::ShadingQuad
                    && let Some(rec) = paints.get(inst.paint_or_color as usize)
                    && rec.header[0] == paint_kind::AXIAL
                {
                    let dx = rec.params0[2] - rec.params0[0];
                    let dy = rec.params0[3] - rec.params0[1];
                    let denom = dx * dx + dy * dy;
                    let offset = rec.header[1] as usize;
                    let count = rec.header[2] as usize;
                    if denom > 1e-9 && count > 0 {
                        let inv_denom = 1.0 / denom;
                        let ext0 = (rec.header[3] & 1) != 0;
                        let ext1 = (rec.header[3] & 2) != 0;
                        let u_dx = (tr.m[0] * inv_zx * dx + tr.m[1] * inv_zx * dy) * inv_denom;
                        let u_dy = (tr.m[2] * inv_zy * dx + tr.m[3] * inv_zy * dy) * inv_denom;
                        let sx_c = tr.m[4]
                            - tr.m[0] * pan[0] * inv_zx
                            - tr.m[2] * pan[1] * inv_zy
                            - rec.params0[0];
                        let sy_c = tr.m[5]
                            - tr.m[1] * pan[0] * inv_zx
                            - tr.m[3] * pan[1] * inv_zy
                            - rec.params0[1];
                        let u_c = (sx_c * dx + sy_c * dy) * inv_denom;
                        let count_m1 = (count - 1) as f32;
                        let is_vert_grad = u_dx.abs() < 1e-6;
                        let full_x0 = ((cb[0] + 0.5).ceil() as isize - x0 as isize)
                            .clamp(lx0 as isize, lx1 as isize)
                            as usize;
                        let full_x1 = ((cb[2] - 0.5).floor() as isize - x0 as isize)
                            .clamp(full_x0 as isize, lx1 as isize)
                            as usize;

                        let eval_u_rgba = |u: f32| -> [f32; 4] {
                            if (u < 0.0 && !ext0) || (u > 1.0 && !ext1) {
                                return rec.params2;
                            }
                            let f = u.clamp(0.0, 1.0) * count_m1;
                            let i0 = f.floor() as usize;
                            let i1 = (i0 + 1).min(count - 1);
                            let frac = f - i0 as f32;
                            let c0 = lut.get(offset + i0).map(|e| e.rgba).unwrap_or([0.0; 4]);
                            let c1 = lut.get(offset + i1).map(|e| e.rgba).unwrap_or([0.0; 4]);
                            [
                                c0[0] + (c1[0] - c0[0]) * frac,
                                c0[1] + (c1[1] - c0[1]) * frac,
                                c0[2] + (c1[2] - c0[2]) * frac,
                                c0[3] + (c1[3] - c0[3]) * frac,
                            ]
                        };

                        for ly in ly0..ly1 {
                            let py = (y0 + ly) as f32 + 0.5;
                            let py_i = (y0 + ly) as i32;
                            let cy = interval_cov_1d(py, cb[1], cb[3]);
                            if cy <= 0.0 {
                                continue;
                            }
                            let rb = ly * TILE_SIZE;
                            let u_row0 = u_dy * py + u_c + u_dx * ((x0 + lx0) as f32 + 0.5);
                            if is_vert_grad {
                                let sh = eval_u_rgba(u_row0);
                                let sc_row = cy * opacity;
                                if active_clip.is_none()
                                    && smask.is_none()
                                    && cy >= 0.9999
                                    && full_x1 > full_x0
                                    && sh[3] * sc_row >= 0.9999
                                {
                                    let solid = [
                                        (sh[0] * sc_row * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                        (sh[1] * sc_row * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                        (sh[2] * sc_row * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                        255u8,
                                    ];
                                    for lx in lx0..full_x0 {
                                        let cx =
                                            interval_cov_1d((x0 + lx) as f32 + 0.5, cb[0], cb[2]);
                                        let sc = cx * sc_row;
                                        let sa = (sh[3] * sc * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                                        if sa > 0 {
                                            blend_premul_u8(
                                                &mut tile_rgba[rb + lx],
                                                (sh[0] * sc * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                                (sh[1] * sc * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                                (sh[2] * sc * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                                sa,
                                            );
                                        }
                                    }
                                    tile_rgba[rb + full_x0..rb + full_x1].fill(solid);
                                    for lx in full_x1..lx1 {
                                        let cx =
                                            interval_cov_1d((x0 + lx) as f32 + 0.5, cb[0], cb[2]);
                                        let sc = cx * sc_row;
                                        let sa = (sh[3] * sc * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                                        if sa > 0 {
                                            blend_premul_u8(
                                                &mut tile_rgba[rb + lx],
                                                (sh[0] * sc * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                                (sh[1] * sc * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                                (sh[2] * sc * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                                sa,
                                            );
                                        }
                                    }
                                    continue;
                                }
                                let sa_full =
                                    (sh[3] * sc_row * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                                if sa_full == 0 {
                                    continue;
                                }
                                let sr_f = (sh[0] * sc_row * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                                let sg_f = (sh[1] * sc_row * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                                let sb_f = (sh[2] * sc_row * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                                for lx in lx0..lx1 {
                                    let idx = rb + lx;
                                    let mut cf = match active_clip {
                                        Some(cm) => {
                                            let m = cm[idx];
                                            if m == 0 {
                                                continue;
                                            }
                                            if m == u64::MAX {
                                                1.0
                                            } else {
                                                m.count_ones() as f32 * (1.0 / 64.0)
                                            }
                                        }
                                        None => 1.0,
                                    };
                                    if let Some(sm) = smask {
                                        let sm_f = sm.sample((x0 + lx) as i32, py_i);
                                        if sm_f <= 0.0 {
                                            continue;
                                        }
                                        cf *= sm_f;
                                    }
                                    if lx >= full_x0 && lx < full_x1 && cf >= 0.9999 {
                                        blend_premul_u8(
                                            &mut tile_rgba[idx],
                                            sr_f,
                                            sg_f,
                                            sb_f,
                                            sa_full,
                                        );
                                    } else {
                                        let cx =
                                            interval_cov_1d((x0 + lx) as f32 + 0.5, cb[0], cb[2]);
                                        let sc = cx * cf * sc_row;
                                        let sa = (sh[3] * sc * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                                        if sa > 0 {
                                            blend_premul_u8(
                                                &mut tile_rgba[idx],
                                                (sh[0] * sc * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                                (sh[1] * sc * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                                (sh[2] * sc * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                                sa,
                                            );
                                        }
                                    }
                                }
                            } else {
                                let mut u = u_row0;
                                let sc_row = cy * opacity;
                                for lx in lx0..lx1 {
                                    let cur_u = u;
                                    u += u_dx;
                                    let idx = rb + lx;
                                    let mut cf = match active_clip {
                                        Some(cm) => {
                                            let m = cm[idx];
                                            if m == 0 {
                                                continue;
                                            }
                                            if m == u64::MAX {
                                                1.0
                                            } else {
                                                m.count_ones() as f32 * (1.0 / 64.0)
                                            }
                                        }
                                        None => 1.0,
                                    };
                                    if let Some(sm) = smask {
                                        let sm_f = sm.sample((x0 + lx) as i32, py_i);
                                        if sm_f <= 0.0 {
                                            continue;
                                        }
                                        cf *= sm_f;
                                    }
                                    let cx = if lx >= full_x0 && lx < full_x1 {
                                        1.0
                                    } else {
                                        interval_cov_1d((x0 + lx) as f32 + 0.5, cb[0], cb[2])
                                    };
                                    let sc = cx * cf * sc_row;
                                    if sc <= 0.0 {
                                        continue;
                                    }
                                    let sh = eval_u_rgba(cur_u);
                                    let sa = (sh[3] * sc * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                                    if sa == 255 {
                                        tile_rgba[idx] = [
                                            (sh[0] * sc * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                            (sh[1] * sc * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                            (sh[2] * sc * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                            255,
                                        ];
                                    } else if sa > 0 {
                                        blend_premul_u8(
                                            &mut tile_rgba[idx],
                                            (sh[0] * sc * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                            (sh[1] * sc * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                            (sh[2] * sc * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                            sa,
                                        );
                                    }
                                }
                            }
                        }
                        continue;
                    }
                }

                // Fast Path 5B: Concentric & General Radial `ShadingQuad`
                // Concentric circles (`x0==x1 && y0==y1`) simplify quadratic to 1 `sqrt` + 1 multiply/px.
                if kind == PrimKind::ShadingQuad
                    && let Some(rec) = paints.get(inst.paint_or_color as usize)
                    && rec.header[0] == paint_kind::RADIAL
                {
                    let (cx0, cy0, r0) = (rec.params0[0], rec.params0[1], rec.params0[2]);
                    let (cx1, cy1, r1) = (rec.params0[3], rec.params1[0], rec.params1[1]);
                    let (dcx, dcy, dr) = (cx1 - cx0, cy1 - cy0, r1 - r0);
                    let offset = rec.header[1] as usize;
                    let count = rec.header[2] as usize;
                    if count > 0 && dcx.abs() < 1e-6 && dcy.abs() < 1e-6 && dr.abs() > 1e-7 {
                        let inv_dr = 1.0 / dr;
                        let ext0 = (rec.header[3] & 1) != 0;
                        let ext1 = (rec.header[3] & 2) != 0;
                        let count_m1 = (count - 1) as f32;
                        let dpx_dx = tr.m[0] * inv_zx;
                        let dpy_dx = tr.m[1] * inv_zx;
                        let dpx_dy = tr.m[2] * inv_zy;
                        let dpy_dy = tr.m[3] * inv_zy;
                        let bx = tr.m[4] - dpx_dx * pan[0] - dpx_dy * pan[1] - cx0;
                        let by = tr.m[5] - dpy_dx * pan[0] - dpy_dy * pan[1] - cy0;
                        let full_x0 = ((cb[0] + 0.5).ceil() as isize - x0 as isize)
                            .clamp(lx0 as isize, lx1 as isize)
                            as usize;
                        let full_x1 = ((cb[2] - 0.5).floor() as isize - x0 as isize)
                            .clamp(full_x0 as isize, lx1 as isize)
                            as usize;
                        let fast_no_clip =
                            active_clip.is_none() && smask.is_none() && opacity >= 0.9999;

                        for ly in ly0..ly1 {
                            let py = (y0 + ly) as f32 + 0.5;
                            let py_i = (y0 + ly) as i32;
                            let cy = interval_cov_1d(py, cb[1], cb[3]);
                            if cy <= 0.0 {
                                continue;
                            }
                            let rb = ly * TILE_SIZE;
                            let px_start = (x0 + lx0) as f32 + 0.5;
                            let mut rx = dpx_dx * px_start + dpx_dy * py + bx;
                            let mut ry = dpy_dx * px_start + dpy_dy * py + by;
                            let full_row = fast_no_clip && cy >= 0.9999;
                            let sc_row = cy * opacity;
                            for lx in lx0..lx1 {
                                let dist = (rx * rx + ry * ry).sqrt();
                                rx += dpx_dx;
                                ry += dpy_dx;
                                let idx = rb + lx;
                                let sm_f = if let Some(sm) = smask {
                                    let v = sm.sample((x0 + lx) as i32, py_i);
                                    if v <= 0.0 {
                                        continue;
                                    }
                                    v
                                } else {
                                    1.0
                                };
                                let u = (dist - r0) * inv_dr;
                                let sh = if (u < 0.0 && !ext0) || (u > 1.0 && !ext1) {
                                    rec.params2
                                } else {
                                    let f = u.clamp(0.0, 1.0) * count_m1;
                                    let i0 = f as usize;
                                    let i1 = (i0 + 1).min(count - 1);
                                    let frac = f - i0 as f32;
                                    let c0 = lut[offset + i0].rgba;
                                    let c1 = lut[offset + i1].rgba;
                                    [
                                        c0[0] + (c1[0] - c0[0]) * frac,
                                        c0[1] + (c1[1] - c0[1]) * frac,
                                        c0[2] + (c1[2] - c0[2]) * frac,
                                        c0[3] + (c1[3] - c0[3]) * frac,
                                    ]
                                };
                                if full_row && lx >= full_x0 && lx < full_x1 {
                                    let sa = (sh[3] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                                    if sa == 255 {
                                        tile_rgba[idx] = [
                                            (sh[0] * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                            (sh[1] * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                            (sh[2] * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                            255,
                                        ];
                                    } else if sa > 0 {
                                        blend_premul_u8(
                                            &mut tile_rgba[idx],
                                            (sh[0] * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                            (sh[1] * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                            (sh[2] * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                            sa,
                                        );
                                    }
                                    continue;
                                }
                                let cf = match active_clip {
                                    Some(cm) => {
                                        let m = cm[idx];
                                        if m == 0 {
                                            continue;
                                        }
                                        if m == u64::MAX {
                                            1.0
                                        } else {
                                            m.count_ones() as f32 * (1.0 / 64.0)
                                        }
                                    }
                                    None => 1.0,
                                };
                                let cx = if lx >= full_x0 && lx < full_x1 {
                                    1.0
                                } else {
                                    interval_cov_1d((x0 + lx) as f32 + 0.5, cb[0], cb[2])
                                };
                                let sc = cx * cf * sc_row * sm_f;
                                let sa = (sh[3] * sc * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                                if sa > 0 {
                                    blend_premul_u8(
                                        &mut tile_rgba[idx],
                                        (sh[0] * sc * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                        (sh[1] * sc * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                        (sh[2] * sc * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                        sa,
                                    );
                                }
                            }
                        }
                        continue;
                    }
                }

                // General pixel loop (stroked/rotated SdfRect, diagonal/round SdfLineCapsule,
                // general/downsampled/masked ImageQuad, ShadingQuad)
                for ly in ly0..ly1 {
                    let py = (y0 + ly) as f32 + 0.5;
                    let py_i = (y0 + ly) as i32;
                    let page_y = (py - pan[1]) * inv_zy;
                    let rb = ly * TILE_SIZE;
                    for lx in lx0..lx1 {
                        let idx = rb + lx;
                        let mut cf = match active_clip {
                            Some(cm) => {
                                let m = cm[idx];
                                if m == 0 {
                                    continue;
                                }
                                if m == u64::MAX {
                                    1.0
                                } else {
                                    m.count_ones() as f32 * (1.0 / 64.0)
                                }
                            }
                            None => 1.0,
                        };
                        if let Some(sm) = smask {
                            let sm_f = sm.sample((x0 + lx) as i32, py_i);
                            if sm_f <= 0.0 {
                                continue;
                            }
                            cf *= sm_f;
                        }
                        let px = (x0 + lx) as f32 + 0.5;
                        let page_x = (px - pan[0]) * inv_zx;

                        match kind {
                            PrimKind::SdfRect => {
                                let cov = eval_sdf_rect(
                                    [page_x, page_y],
                                    zoom,
                                    &tr,
                                    stroke_hw,
                                    (flags & prim_flags::STROKED_OR_MASK) != 0,
                                );
                                if cov > 0.0 {
                                    let p = (cov * cf * base_a).clamp(0.0, 1.0);
                                    let eff_p = if rep > 1 {
                                        1.0 - (1.0 - p).powi(rep.min(i32::MAX as u32) as i32)
                                    } else {
                                        p
                                    };
                                    let sa = (eff_p * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                                    blend_straight_u8(&mut tile_rgba[idx], sr, sg, sb, sa);
                                }
                            }
                            PrimKind::SdfLineCapsule => {
                                let cov = eval_sdf_line_capsule(
                                    [page_x, page_y],
                                    zoom,
                                    &tr,
                                    inst.payload_a,
                                );
                                if cov > 0.0 {
                                    let p = (cov * cf * base_a).clamp(0.0, 1.0);
                                    let eff_p = if rep > 1 {
                                        1.0 - (1.0 - p).powi(rep.min(i32::MAX as u32) as i32)
                                    } else {
                                        p
                                    };
                                    let sa = (eff_p * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                                    blend_straight_u8(&mut tile_rgba[idx], sr, sg, sb, sa);
                                }
                            }
                            PrimKind::ImageQuad => {
                                let u = tr.m[0] * page_x + tr.m[2] * page_y + tr.m[4];
                                let v = 1.0 - (tr.m[1] * page_x + tr.m[3] * page_y + tr.m[5]);
                                let is_mask = (flags & prim_flags::STROKED_OR_MASK) != 0;
                                let inside_non_mask = !is_mask
                                    && (0.0..=1.0).contains(&u)
                                    && (0.0..=1.0).contains(&v);
                                if inside_non_mask || is_mask {
                                    match page.images.get(inst.payload_a as usize) {
                                        Some(TransducedImage::Rgba8 {
                                            width: iw,
                                            height: ih,
                                            data,
                                            ..
                                        }) if *iw > 0 && *ih > 0 => {
                                            let edge = if is_mask {
                                                let fw = *iw as f32;
                                                let fh = *ih as f32;
                                                let fp_x = du_px * fw;
                                                let fp_y = dv_px * fh;
                                                if fp_x > 1.05 || fp_y > 1.05 {
                                                    let x0_f = (u * fw - 0.5 * fp_x).max(0.0);
                                                    let x1_f = (u * fw + 0.5 * fp_x).min(fw);
                                                    let y0_f = (v * fh - 0.5 * fp_y).max(0.0);
                                                    let y1_f = (v * fh + 0.5 * fp_y).min(fh);
                                                    if x1_f <= x0_f || y1_f <= y0_f {
                                                        0.0
                                                    } else {
                                                        (((x1_f - x0_f) * (y1_f - y0_f))
                                                            / (fp_x * fp_y).max(1e-6))
                                                        .clamp(0.0, 1.0)
                                                    }
                                                } else if (0.0..=1.0).contains(&u)
                                                    && (0.0..=1.0).contains(&v)
                                                {
                                                    1.0
                                                } else {
                                                    0.0
                                                }
                                            } else {
                                                1.0
                                            };
                                            if edge > 0.0 {
                                                let paint_rec =
                                                    paints.get(inst.paint_or_color as usize);
                                                let mode_flag =
                                                    paint_rec.map_or(0, |r| r.header[3]);
                                                let p = if mode_flag == 3 {
                                                    sample_rgba8_point(
                                                        data.as_slice(),
                                                        *iw as usize,
                                                        *ih as usize,
                                                        u.clamp(0.0, 1.0),
                                                        v.clamp(0.0, 1.0),
                                                    )
                                                } else {
                                                    sample_rgba8_image(
                                                        data.as_slice(),
                                                        *iw as usize,
                                                        *ih as usize,
                                                        u.clamp(0.0, 1.0),
                                                        v.clamp(0.0, 1.0),
                                                        du_px,
                                                        dv_px,
                                                        !is_mask
                                                            && ((tr.m[1] == 0.0 && tr.m[2] == 0.0)
                                                                || (tr.m[0] == 0.0
                                                                    && tr.m[3] == 0.0)),
                                                    )
                                                };
                                                if mode_flag == 2
                                                    && let Some(rec) = paint_rec
                                                {
                                                    let sa = (p[3].clamp(0.0, 1.0)
                                                        * edge
                                                        * cf
                                                        * opacity
                                                        * 255.0
                                                        + 0.5)
                                                        .clamp(0.0, 255.0)
                                                        as u8;
                                                    blend_straight_u8(
                                                        &mut tile_rgba[idx],
                                                        (rec.params2[0].clamp(0.0, 1.0) * 255.0
                                                            + 0.5)
                                                            as u8,
                                                        (rec.params2[1].clamp(0.0, 1.0) * 255.0
                                                            + 0.5)
                                                            as u8,
                                                        (rec.params2[2].clamp(0.0, 1.0) * 255.0
                                                            + 0.5)
                                                            as u8,
                                                        sa,
                                                    );
                                                } else {
                                                    let sc = edge * cf * opacity;
                                                    blend_premul_u8(
                                                        &mut tile_rgba[idx],
                                                        (p[0] * sc * 255.0 + 0.5).clamp(0.0, 255.0)
                                                            as u8,
                                                        (p[1] * sc * 255.0 + 0.5).clamp(0.0, 255.0)
                                                            as u8,
                                                        (p[2] * sc * 255.0 + 0.5).clamp(0.0, 255.0)
                                                            as u8,
                                                        (p[3] * sc * 255.0 + 0.5).clamp(0.0, 255.0)
                                                            as u8,
                                                    );
                                                }
                                            }
                                        }
                                        Some(TransducedImage::Rgba16Straight {
                                            width: iw,
                                            height: ih,
                                            data,
                                            ..
                                        }) if *iw > 0
                                            && *ih > 0
                                            && (0.0..=1.0).contains(&u)
                                            && (0.0..=1.0).contains(&v) =>
                                        {
                                            let paint_rec =
                                                paints.get(inst.paint_or_color as usize);
                                            let mode_flag = paint_rec.map_or(0, |r| r.header[3]);
                                            let (cs, sa) = if mode_flag == 3 {
                                                sample_rgba16_straight_point(
                                                    data.as_slice(),
                                                    *iw as usize,
                                                    *ih as usize,
                                                    u.clamp(0.0, 1.0),
                                                    v.clamp(0.0, 1.0),
                                                )
                                            } else {
                                                let p = sample_rgba16_straight_image(
                                                    data.as_slice(),
                                                    *iw as usize,
                                                    *ih as usize,
                                                    u.clamp(0.0, 1.0),
                                                    v.clamp(0.0, 1.0),
                                                    du_px,
                                                    dv_px,
                                                    !is_mask
                                                        && ((tr.m[1] == 0.0 && tr.m[2] == 0.0)
                                                            || (tr.m[0] == 0.0 && tr.m[3] == 0.0)),
                                                );
                                                premul_to_straight(p)
                                            };
                                            let ea = (sa * cf * opacity * 255.0 + 0.5)
                                                .clamp(0.0, 255.0)
                                                as u8;
                                            blend_straight_u8(
                                                &mut tile_rgba[idx],
                                                (cs[0] * 255.0 + 0.5) as u8,
                                                (cs[1] * 255.0 + 0.5) as u8,
                                                (cs[2] * 255.0 + 0.5) as u8,
                                                ea,
                                            );
                                        }
                                        Some(TransducedImage::Bilevel1Bpp {
                                            width: iw,
                                            height: ih,
                                            row_stride_bytes,
                                            black_is_1,
                                            data,
                                            ..
                                        }) if *iw > 0 && *ih > 0 => {
                                            let edge = if is_mask {
                                                let fw = *iw as f32;
                                                let fh = *ih as f32;
                                                let fp_x = du_px * fw;
                                                let fp_y = dv_px * fh;
                                                if fp_x > 1.05 || fp_y > 1.05 {
                                                    let x0_f = (u * fw - 0.5 * fp_x).max(0.0);
                                                    let x1_f = (u * fw + 0.5 * fp_x).min(fw);
                                                    let y0_f = (v * fh - 0.5 * fp_y).max(0.0);
                                                    let y1_f = (v * fh + 0.5 * fp_y).min(fh);
                                                    if x1_f <= x0_f || y1_f <= y0_f {
                                                        0.0
                                                    } else {
                                                        (((x1_f - x0_f) * (y1_f - y0_f))
                                                            / (fp_x * fp_y).max(1e-6))
                                                        .clamp(0.0, 1.0)
                                                    }
                                                } else if (0.0..=1.0).contains(&u)
                                                    && (0.0..=1.0).contains(&v)
                                                {
                                                    1.0
                                                } else {
                                                    0.0
                                                }
                                            } else {
                                                1.0
                                            };
                                            if edge > 0.0 {
                                                let ink_f = sample_bilevel_1bpp(
                                                    data.as_slice(),
                                                    *iw as usize,
                                                    *ih as usize,
                                                    *row_stride_bytes as usize,
                                                    *black_is_1,
                                                    u.clamp(0.0, 1.0),
                                                    v.clamp(0.0, 1.0),
                                                    du_px,
                                                    dv_px,
                                                );
                                                if is_mask {
                                                    let t = paints
                                                        .get(inst.paint_or_color as usize)
                                                        .map(|p| p.params2)
                                                        .unwrap_or([0.0, 0.0, 0.0, 1.0]);
                                                    let (cs, ta) = premul_to_straight(t);
                                                    let sa = (ink_f * edge * cf * ta * 255.0 + 0.5)
                                                        .clamp(0.0, 255.0)
                                                        as u8;
                                                    blend_straight_u8(
                                                        &mut tile_rgba[idx],
                                                        (cs[0] * 255.0 + 0.5) as u8,
                                                        (cs[1] * 255.0 + 0.5) as u8,
                                                        (cs[2] * 255.0 + 0.5) as u8,
                                                        sa,
                                                    );
                                                } else {
                                                    let g = ((1.0 - ink_f).clamp(0.0, 1.0) * 255.0
                                                        + 0.5)
                                                        as u8;
                                                    let sa = (cf * opacity * 255.0 + 0.5)
                                                        .clamp(0.0, 255.0)
                                                        as u8;
                                                    blend_straight_u8(
                                                        &mut tile_rgba[idx],
                                                        g,
                                                        g,
                                                        g,
                                                        sa,
                                                    );
                                                }
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            PrimKind::ShadingQuad => {
                                let sc_cov = interval_cov_1d(px, cb[0], cb[2])
                                    * interval_cov_1d(py, cb[1], cb[3]);
                                if sc_cov > 0.0
                                    && let Some(rec) = paints.get(inst.paint_or_color as usize)
                                {
                                    let sh = eval_shading([page_x, page_y], &tr, rec, lut);
                                    let sc = sc_cov * cf * opacity;
                                    let sa = (sh[3] * sc * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                                    if sa > 0 {
                                        blend_premul_u8(
                                            &mut tile_rgba[idx],
                                            (sh[0] * sc * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                            (sh[1] * sc * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                            (sh[2] * sc * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                                            sa,
                                        );
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_single_tile(
    page: &TransducedPage,
    atlas: &SlugAtlasSnapshot,
    prepared_dps: &[PreparedDirectPath],
    glyph_cache: Option<&GlyphMaskCache>,
    inst_alpha_mul: &[f32],
    inst_repeat_count: &[u32],
    ops: &[u32],
    tx: usize,
    ty: usize,
    x0: usize,
    y0: usize,
    tile_w: usize,
    tile_h: usize,
    w: usize,
    h: usize,
    inv_sx: f32,
    inv_sy: f32,
    bg: [f32; 4],
    zoom: [f32; 2],
    pan: [f32; 2],
    scratch: &mut TileScratch,
) {
    scratch.reset(bg);

    let instances = page.instances.as_slice();
    let transforms = page.transforms.as_slice();
    let paints = page.paints.as_slice();
    let lut = page.shading_colors.as_slice();
    let inv_zx = 1.0 / zoom[0].max(1e-4);
    let inv_zy = 1.0 / zoom[1].max(1e-4);
    let mut clip_cb_stack: SmallVec<[[f32; 4]; 16]> = SmallVec::new();

    let mut op_pos = 0usize;
    while op_pos < ops.len() {
        let inst_idx_u32 = ops[op_pos];
        op_pos += 1;
        let inst_idx = inst_idx_u32 as usize;
        let inst = instances[inst_idx];
        let Some(kind) = inst.kind() else {
            continue;
        };
        let extra = if page.instance_extras.is_empty() {
            None
        } else {
            page.instance_extras.get(&inst_idx_u32)
        };
        let smask: Option<&SoftMaskBuffer> = page
            .instance_smasks
            .get(inst_idx)
            .copied()
            .filter(|&i| i != u16::MAX)
            .and_then(|i| page.soft_masks.get(i as usize))
            .map(std::sync::Arc::as_ref);

        match kind {
            PrimKind::ClipPush => {
                let flags = inst.flags();
                let is_intersect = (flags & prim_flags::CLIP_INTERSECT) != 0;
                let even_odd = (flags & prim_flags::EVEN_ODD) != 0;

                if is_intersect {
                    if scratch.clip_depth == 0 || scratch.clip_dead_depth != 0 {
                        continue;
                    }
                    let slot = scratch.clip_depth - 1;

                    // Fast exact 8×8 subpixel differential run evaluator for chained
                    // `(CLIP_INTERSECT, opaque clipped-tile SdfRect)` sequences.
                    if scratch.group_depth >= 1
                        && !scratch.groups[scratch.group_depth - 1].knockout
                        && is_fast_clip_intersect(page, atlas, inst_idx_u32)
                    {
                        op_pos -= 1;
                        run_clip_fill_fast_path(
                            page,
                            atlas,
                            ops,
                            &mut op_pos,
                            x0,
                            y0,
                            tile_w,
                            tile_h,
                            inv_sx,
                            inv_sy,
                            zoom,
                            pan,
                            inv_zx,
                            inv_zy,
                            &mut clip_cb_stack,
                            scratch,
                        );
                        continue;
                    }

                    if let Some(cb_top) = clip_cb_stack.last_mut() {
                        let icb = clip_inst_unpadded_cb(page, inst, inv_sx, inv_sy, zoom, pan);
                        cb_top[0] = cb_top[0].max(icb[0]);
                        cb_top[1] = cb_top[1].max(icb[1]);
                        cb_top[2] = cb_top[2].min(icb[2]);
                        cb_top[3] = cb_top[3].min(icb[3]);
                    }
                    if (flags & prim_flags::CLIP_F32) != 0 {
                        if let Some(cf) = page.clip_shapes_f32.get(inst.payload_a as usize) {
                            let bx0 = (x0 as f32 - pan[0]) * inv_zx;
                            let bx1 = ((x0 + tile_w) as f32 - pan[0]) * inv_zx;
                            let by0 = (y0 as f32 - pan[1]) * inv_zy;
                            let by1 = ((y0 + tile_h) as f32 - pan[1]) * inv_zy;
                            match classify_clip_f32(
                                &page.clip_segs_f32,
                                cf,
                                bx0.min(bx1),
                                by0.min(by1),
                                bx0.max(bx1),
                                by0.max(by1),
                                even_odd,
                            ) {
                                2 => {} // Whole tile strictly inside clip -> no-op intersection!
                                0 => {
                                    scratch.clips[slot].fill(0);
                                    scratch.clip_dead_depth = scratch.clip_depth;
                                }
                                _ => {
                                    let mut any_nz = false;
                                    for ly in 0..tile_h {
                                        let py = (y0 + ly) as f32;
                                        let row_base = ly * TILE_SIZE;
                                        for lx in 0..tile_w {
                                            let idx = row_base + lx;
                                            let cur = scratch.clips[slot][idx];
                                            if cur == 0 {
                                                continue;
                                            }
                                            let m = eval_clip_f32_mask_8x8_intersect(
                                                &page.clip_segs_f32,
                                                cf,
                                                (x0 + lx) as f32,
                                                py,
                                                inv_zx,
                                                inv_zy,
                                                pan,
                                                even_odd,
                                                cur,
                                            );
                                            scratch.clips[slot][idx] = m;
                                            any_nz |= m != 0;
                                        }
                                    }
                                    if !any_nz {
                                        scratch.clip_dead_depth = scratch.clip_depth;
                                    }
                                }
                            }
                        } else {
                            scratch.clips[slot].fill(0);
                            scratch.clip_dead_depth = scratch.clip_depth;
                        }
                    } else if let Some(InstanceExtra::ClipDirectPath(dp_idx)) = extra {
                        if let Some(pdp) = prepared_dps.get(*dp_idx as usize) {
                            pdp.eval_tile_clip_mask_8x8(
                                tx,
                                ty,
                                tile_w,
                                tile_h,
                                &mut scratch.mask_buf,
                                &mut scratch.crossings,
                            );
                        } else {
                            scratch.mask_buf.fill(0);
                        }
                        let mut any_nz = false;
                        for i in 0..TILE_PIXELS {
                            let m = scratch.clips[slot][i] & scratch.mask_buf[i];
                            scratch.clips[slot][i] = m;
                            any_nz |= m != 0;
                        }
                        if !any_nz {
                            scratch.clip_dead_depth = scratch.clip_depth;
                        }
                    } else if (inst.payload_a as usize) < atlas.headers.len() {
                        let tr = transforms
                            .get(inst.inv_ctm_idx as usize)
                            .copied()
                            .unwrap_or(TransformEntry::IDENTITY);
                        let inv_m = [
                            tr.m[0] * inv_zx,
                            tr.m[1] * inv_zx,
                            tr.m[2] * inv_zy,
                            tr.m[3] * inv_zy,
                            tr.m[4] - tr.m[0] * pan[0] * inv_zx - tr.m[2] * pan[1] * inv_zy,
                            tr.m[5] - tr.m[1] * pan[0] * inv_zx - tr.m[3] * pan[1] * inv_zy,
                        ];
                        let (min_em, max_em) = screen_box_to_em(
                            inv_m,
                            x0 as f32,
                            y0 as f32,
                            (x0 + tile_w) as f32,
                            (y0 + tile_h) as f32,
                        );
                        match classify_slug_box(atlas, inst.payload_a, min_em, max_em, even_odd) {
                            2 => {}
                            0 => {
                                scratch.clips[slot].fill(0);
                                scratch.clip_dead_depth = scratch.clip_depth;
                            }
                            _ => {
                                let mut any_nz = false;
                                for ly in 0..tile_h {
                                    let py = (y0 + ly) as f32;
                                    let row_base = ly * TILE_SIZE;
                                    for lx in 0..tile_w {
                                        let idx = row_base + lx;
                                        let cur = scratch.clips[slot][idx];
                                        if cur == 0 {
                                            continue;
                                        }
                                        let px = (x0 + lx) as f32;
                                        let m = eval_slug_pixel_mask_8x8_intersect(
                                            atlas,
                                            inst.payload_a,
                                            px,
                                            py,
                                            inv_m,
                                            even_odd,
                                            cur,
                                        );
                                        scratch.clips[slot][idx] = m;
                                        any_nz |= m != 0;
                                    }
                                }
                                if !any_nz {
                                    scratch.clip_dead_depth = scratch.clip_depth;
                                }
                            }
                        }
                    } else {
                        scratch.clips[slot].fill(0);
                        scratch.clip_dead_depth = scratch.clip_depth;
                    }
                    continue;
                }

                let depth = scratch.clip_depth;
                if scratch.clips.len() <= depth {
                    scratch.clips.push([0u64; TILE_PIXELS]);
                }
                scratch.clip_depth = depth + 1;
                let mut icb = clip_inst_unpadded_cb(page, inst, inv_sx, inv_sy, zoom, pan);
                if let Some(pcb) = clip_cb_stack.last() {
                    icb = [
                        icb[0].max(pcb[0]),
                        icb[1].max(pcb[1]),
                        icb[2].min(pcb[2]),
                        icb[3].min(pcb[3]),
                    ];
                }
                clip_cb_stack.push(icb);
                if scratch.clip_dead_depth != 0 {
                    continue;
                }

                if (flags & prim_flags::CLIP_F32) != 0 {
                    if let Some(cf) = page.clip_shapes_f32.get(inst.payload_a as usize) {
                        let bx0 = (x0 as f32 - pan[0]) * inv_zx;
                        let bx1 = ((x0 + tile_w) as f32 - pan[0]) * inv_zx;
                        let by0 = (y0 as f32 - pan[1]) * inv_zy;
                        let by1 = ((y0 + tile_h) as f32 - pan[1]) * inv_zy;
                        match classify_clip_f32(
                            &page.clip_segs_f32,
                            cf,
                            bx0.min(bx1),
                            by0.min(by1),
                            bx0.max(bx1),
                            by0.max(by1),
                            even_odd,
                        ) {
                            0 => {
                                scratch.mask_buf.fill(0);
                            }
                            2 => {
                                scratch.mask_buf.fill(u64::MAX);
                            }
                            _ => {
                                let parent = if depth > 0 {
                                    Some(scratch.clips[depth - 1])
                                } else {
                                    None
                                };
                                scratch.mask_buf.fill(0);
                                let mut by = 0usize;
                                while by < tile_h {
                                    let by1_l = (by + 4).min(tile_h);
                                    let sby0 = ((y0 + by) as f32 - pan[1]) * inv_zy;
                                    let sby1 = ((y0 + by1_l) as f32 - pan[1]) * inv_zy;
                                    let mut bx = 0usize;
                                    while bx < tile_w {
                                        let bx1_l = (bx + 4).min(tile_w);
                                        let sbx0 = ((x0 + bx) as f32 - pan[0]) * inv_zx;
                                        let sbx1 = ((x0 + bx1_l) as f32 - pan[0]) * inv_zx;
                                        match classify_clip_f32(
                                            &page.clip_segs_f32,
                                            cf,
                                            sbx0.min(sbx1),
                                            sby0.min(sby1),
                                            sbx0.max(sbx1),
                                            sby0.max(sby1),
                                            even_odd,
                                        ) {
                                            0 => {}
                                            2 => {
                                                for ly in by..by1_l {
                                                    let rb = ly * TILE_SIZE;
                                                    scratch.mask_buf[rb + bx..rb + bx1_l]
                                                        .fill(u64::MAX);
                                                }
                                            }
                                            _ => {
                                                for ly in by..by1_l {
                                                    let py = (y0 + ly) as f32;
                                                    let row_base = ly * TILE_SIZE;
                                                    for lx in bx..bx1_l {
                                                        let idx = row_base + lx;
                                                        let base_m =
                                                            parent.map_or(u64::MAX, |p| p[idx]);
                                                        if base_m == 0 {
                                                            continue;
                                                        }
                                                        scratch.mask_buf[idx] =
                                                            eval_clip_f32_mask_8x8_intersect(
                                                                &page.clip_segs_f32,
                                                                cf,
                                                                (x0 + lx) as f32,
                                                                py,
                                                                inv_zx,
                                                                inv_zy,
                                                                pan,
                                                                even_odd,
                                                                base_m,
                                                            );
                                                    }
                                                }
                                            }
                                        }
                                        bx = bx1_l;
                                    }
                                    by = by1_l;
                                }
                            }
                        }
                    } else {
                        scratch.mask_buf.fill(0);
                    }
                } else if let Some(InstanceExtra::ClipDirectPath(dp_idx)) = extra {
                    if let Some(pdp) = prepared_dps.get(*dp_idx as usize) {
                        pdp.eval_tile_clip_mask_8x8(
                            tx,
                            ty,
                            tile_w,
                            tile_h,
                            &mut scratch.mask_buf,
                            &mut scratch.crossings,
                        );
                    } else {
                        scratch.mask_buf.fill(0);
                    }
                } else if (inst.payload_a as usize) < atlas.headers.len() {
                    let tr = transforms
                        .get(inst.inv_ctm_idx as usize)
                        .copied()
                        .unwrap_or(TransformEntry::IDENTITY);
                    let inv_m = [
                        tr.m[0] * inv_zx,
                        tr.m[1] * inv_zx,
                        tr.m[2] * inv_zy,
                        tr.m[3] * inv_zy,
                        tr.m[4] - tr.m[0] * pan[0] * inv_zx - tr.m[2] * pan[1] * inv_zy,
                        tr.m[5] - tr.m[1] * pan[0] * inv_zx - tr.m[3] * pan[1] * inv_zy,
                    ];
                    let (min_em, max_em) = screen_box_to_em(
                        inv_m,
                        x0 as f32,
                        y0 as f32,
                        (x0 + tile_w) as f32,
                        (y0 + tile_h) as f32,
                    );
                    match classify_slug_box(atlas, inst.payload_a, min_em, max_em, even_odd) {
                        0 => {
                            scratch.mask_buf.fill(0);
                        }
                        2 => {
                            scratch.mask_buf.fill(u64::MAX);
                        }
                        _ => {
                            let parent = if depth > 0 {
                                Some(scratch.clips[depth - 1])
                            } else {
                                None
                            };
                            scratch.mask_buf.fill(0);
                            let mut by = 0usize;
                            while by < tile_h {
                                let by1_l = (by + 4).min(tile_h);
                                let mut bx = 0usize;
                                while bx < tile_w {
                                    let bx1_l = (bx + 4).min(tile_w);
                                    let (bmin, bmax) = screen_box_to_em(
                                        inv_m,
                                        (x0 + bx) as f32,
                                        (y0 + by) as f32,
                                        (x0 + bx1_l) as f32,
                                        (y0 + by1_l) as f32,
                                    );
                                    match classify_slug_box(
                                        atlas,
                                        inst.payload_a,
                                        bmin,
                                        bmax,
                                        even_odd,
                                    ) {
                                        0 => {}
                                        2 => {
                                            for ly in by..by1_l {
                                                let rb = ly * TILE_SIZE;
                                                scratch.mask_buf[rb + bx..rb + bx1_l]
                                                    .fill(u64::MAX);
                                            }
                                        }
                                        _ => {
                                            for ly in by..by1_l {
                                                let py = (y0 + ly) as f32;
                                                let row_base = ly * TILE_SIZE;
                                                for lx in bx..bx1_l {
                                                    let idx = row_base + lx;
                                                    if parent.is_some_and(|p| p[idx] == 0) {
                                                        continue;
                                                    }
                                                    let px = (x0 + lx) as f32;
                                                    scratch.mask_buf[idx] =
                                                        eval_slug_pixel_mask_8x8(
                                                            atlas,
                                                            inst.payload_a,
                                                            px,
                                                            py,
                                                            inv_m,
                                                            even_odd,
                                                        );
                                                }
                                            }
                                        }
                                    }
                                    bx = bx1_l;
                                }
                                by = by1_l;
                            }
                        }
                    }
                } else {
                    scratch.mask_buf.fill(0);
                }

                // Intersect with parent clip mask ONLY within the active transparency group!
                let base_clip_depth = scratch.groups[scratch.group_depth - 1].entry_clip_depth;
                let mut any_nz = false;
                if depth > base_clip_depth {
                    for i in 0..TILE_PIXELS {
                        let m = scratch.clips[depth - 1][i] & scratch.mask_buf[i];
                        scratch.clips[depth][i] = m;
                        any_nz |= m != 0;
                    }
                } else {
                    for i in 0..TILE_PIXELS {
                        let m = scratch.mask_buf[i];
                        scratch.clips[depth][i] = m;
                        any_nz |= m != 0;
                    }
                }
                if !any_nz {
                    scratch.clip_dead_depth = scratch.clip_depth;
                } else if scratch.group_depth == 1
                    && !scratch.groups[0].knockout
                    && op_pos + 1 < ops.len()
                    && is_fast_clip_intersect(page, atlas, ops[op_pos + 1])
                    && check_opaque_full_tile_rect(
                        page,
                        ops[op_pos],
                        clip_cb_stack
                            .last()
                            .copied()
                            .unwrap_or([-1e9, -1e9, 1e9, 1e9]),
                        x0,
                        y0,
                        tile_w,
                        tile_h,
                        inv_sx,
                        inv_sy,
                        zoom,
                        pan,
                    )
                    .is_some()
                {
                    // Immediately absorb the first opaque full-tile `SdfRect` (`fill_0`) into the
                    // chained `CLIP_INTERSECT` differential run so `entry_mask` is composited ONCE
                    // instead of double-blending (`1 - (1 - cov)^2`) along the outer clip edge!
                    run_clip_fill_fast_path(
                        page,
                        atlas,
                        ops,
                        &mut op_pos,
                        x0,
                        y0,
                        tile_w,
                        tile_h,
                        inv_sx,
                        inv_sy,
                        zoom,
                        pan,
                        inv_zx,
                        inv_zy,
                        &mut clip_cb_stack,
                        scratch,
                    );
                }
            }
            PrimKind::ClipPop => {
                if scratch.clip_dead_depth >= scratch.clip_depth {
                    scratch.clip_dead_depth = 0;
                }
                scratch.clip_depth = scratch.clip_depth.saturating_sub(1);
                let _ = clip_cb_stack.pop();
            }
            PrimKind::GroupPush => {
                let (isolated, knockout, gm_smask) = if let Some(InstanceExtra::GroupPush(gm_idx)) =
                    extra
                    && let Some(gm) = page.group_metas.get(*gm_idx as usize)
                {
                    (gm.isolated, gm.knockout, gm.smask_idx)
                } else {
                    let f = inst.flags();
                    (
                        (f & prim_flags::ISOLATED_GROUP) != 0,
                        (f & prim_flags::KNOCKOUT_GROUP) != 0,
                        None,
                    )
                };
                let cur_d = scratch.group_depth;
                if scratch.groups.len() <= cur_d {
                    scratch.groups.push(TileGroupLayer::new_root([0.0; 4]));
                }
                // Split borrow: parent is `cur_d - 1`, child is `cur_d`
                let (left, right) = scratch.groups.split_at_mut(cur_d);
                right[0].init_child_from_parent(
                    &left[cur_d - 1],
                    isolated,
                    knockout,
                    gm_smask,
                    scratch.clip_depth,
                );
                scratch.group_depth = cur_d + 1;
            }
            PrimKind::GroupPop => {
                if scratch.group_depth <= 1 {
                    continue;
                }
                if scratch.clip_dead_depth != 0 {
                    scratch.group_depth -= 1;
                    continue;
                }
                let child_idx = scratch.group_depth - 1;
                let opacity = f16::from_bits(inst.aux_f16[1]).to_f32().clamp(0.0, 1.0);
                let blend = inst.blend_mode();
                let pop_smask_idx = if let Some(InstanceExtra::GroupPop(gm_idx)) = extra {
                    page.group_metas
                        .get(*gm_idx as usize)
                        .and_then(|gm| gm.smask_idx)
                } else {
                    scratch.groups[child_idx].smask_idx
                };
                let pop_smask: Option<&SoftMaskBuffer> = pop_smask_idx
                    .and_then(|i| page.soft_masks.get(i as usize))
                    .map(std::sync::Arc::as_ref);

                let (left, right) = scratch.groups.split_at_mut(child_idx);
                let parent = &mut left[child_idx - 1];
                let child = &right[0];
                let active_clip = if scratch.clip_depth > parent.entry_clip_depth {
                    Some(&scratch.clips[scratch.clip_depth - 1])
                } else {
                    None
                };

                for ly in 0..tile_h {
                    let py_i = (y0 + ly) as i32;
                    let row_base = ly * TILE_SIZE;
                    for lx in 0..tile_w {
                        let idx = row_base + lx;
                        let clip_f = match active_clip {
                            Some(cm) => {
                                let m = cm[idx];
                                if m == 0 {
                                    continue;
                                }
                                if m == u64::MAX {
                                    1.0
                                } else {
                                    m.count_ones() as f32 * (1.0 / 64.0)
                                }
                            }
                            None => 1.0,
                        };
                        let fg = child.f_g[idx];
                        let ag = child.a_g[idx];
                        if fg <= 1e-6 && ag <= 1e-6 {
                            continue;
                        }
                        // Exact ISO 32000-1 §11.4.5 Backdrop Removal for non-isolated groups!
                        let cg = if child.isolated {
                            child.c[idx]
                        } else if ag > 1e-6 {
                            let c = child.c[idx];
                            let a = child.a[idx];
                            let c0 = child.c0[idx];
                            let a0 = child.a0[idx];
                            let keep0 = (1.0 - ag) * a0;
                            let inv_ag = 1.0 / ag;
                            [
                                ((a * c[0] - keep0 * c0[0]) * inv_ag).clamp(0.0, 1.0),
                                ((a * c[1] - keep0 * c0[1]) * inv_ag).clamp(0.0, 1.0),
                                ((a * c[2] - keep0 * c0[2]) * inv_ag).clamp(0.0, 1.0),
                            ]
                        } else {
                            [0.0; 3]
                        };

                        let sm = pop_smask
                            .map(|m| m.sample((x0 + lx) as i32, py_i))
                            .unwrap_or(1.0);
                        let eff_shape = fg * clip_f;
                        let eff_opacity = if fg > 1e-6 {
                            (ag / fg).clamp(0.0, 1.0) * opacity * sm
                        } else {
                            0.0
                        };
                        parent.composite_pixel(idx, cg, eff_shape, eff_opacity, blend);
                    }
                }
                scratch.group_depth -= 1;
            }
            _ => {
                if scratch.clip_dead_depth != 0 {
                    continue;
                }
                let flags = inst.flags();
                let amul = inst_alpha_mul.get(inst_idx).copied().unwrap_or(1.0);
                let blend = inst.blend_mode();
                let stroke_hw = f16::from_bits(inst.aux_f16[0]).to_f32();
                let opacity = (f16::from_bits(inst.aux_f16[1]).to_f32().clamp(0.0, 1.0) * amul)
                    .clamp(0.0, 1.0);
                let tr = transforms
                    .get(inst.inv_ctm_idx as usize)
                    .copied()
                    .unwrap_or(TransformEntry::IDENTITY);

                // Sidecar Case 1: Mega-Path `DirectPathData`
                if let Some(InstanceExtra::DirectPath(dp_idx)) = extra {
                    if let Some(pdp) = prepared_dps.get(*dp_idx as usize) {
                        let tc = pdp.eval_tile_coverage(
                            tx,
                            ty,
                            tile_w,
                            tile_h,
                            &mut scratch.cov_buf,
                            &mut scratch.crossings,
                        );
                        if tc == TileCov::Empty {
                            continue;
                        }
                        let solid_premul = if (flags & prim_flags::PAINT_INDIRECT) != 0 {
                            paints
                                .get(inst.paint_or_color as usize)
                                .map(|p| p.params0)
                                .unwrap_or([0.0; 4])
                        } else {
                            unpack_premul_rgba8(inst.paint_or_color)
                        };
                        let (cs, base_a) = premul_to_straight(solid_premul);
                        let shape_scale = {
                            let s = f16::from_bits(inst.aux_f16[2]).to_f32();
                            if s > 0.0 { s } else { 1.0 }
                        };
                        let active_clip = if scratch.clip_depth
                            > scratch.groups[scratch.group_depth - 1].entry_clip_depth
                        {
                            Some(&scratch.clips[scratch.clip_depth - 1])
                        } else {
                            None
                        };
                        let dst = &mut scratch.groups[scratch.group_depth - 1];
                        let pr = inst_pixel_rect(inst.bbox_q12_4, inv_sx, inv_sy, zoom, pan, w, h);
                        let lx0 = pr[0].saturating_sub(x0).min(tile_w);
                        let lx1 = pr[2].saturating_sub(x0).min(tile_w);
                        let ly0 = pr[1].saturating_sub(y0).min(tile_h);
                        let ly1 = pr[3].saturating_sub(y0).min(tile_h);
                        let opaque_fast = blend == PdfBlendMode::Normal
                            && base_a >= 0.9999
                            && shape_scale >= 0.9999
                            && active_clip.is_none()
                            && smask.is_none()
                            && !dst.knockout;
                        if tc == TileCov::Full {
                            if opaque_fast {
                                for ly in ly0..ly1 {
                                    let row_base = ly * TILE_SIZE;
                                    for lx in lx0..lx1 {
                                        let idx = row_base + lx;
                                        dst.c[idx] = cs;
                                        dst.a[idx] = 1.0;
                                        dst.f_g[idx] = 1.0;
                                        dst.a_g[idx] = 1.0;
                                    }
                                }
                            } else {
                                for ly in ly0..ly1 {
                                    let py_i = (y0 + ly) as i32;
                                    let row_base = ly * TILE_SIZE;
                                    for lx in lx0..lx1 {
                                        let idx = row_base + lx;
                                        let clip_f = match active_clip {
                                            Some(cm) => {
                                                let m = cm[idx];
                                                if m == 0 {
                                                    continue;
                                                }
                                                if m == u64::MAX {
                                                    1.0
                                                } else {
                                                    m.count_ones() as f32 * (1.0 / 64.0)
                                                }
                                            }
                                            None => 1.0,
                                        };
                                        let sm = smask
                                            .map(|m| m.sample((x0 + lx) as i32, py_i))
                                            .unwrap_or(1.0);
                                        dst.composite_pixel(
                                            idx,
                                            cs,
                                            clip_f * shape_scale,
                                            base_a * sm,
                                            blend,
                                        );
                                    }
                                }
                            }
                        } else if opaque_fast {
                            for ly in ly0..ly1 {
                                let row_base = ly * TILE_SIZE;
                                for lx in lx0..lx1 {
                                    let idx = row_base + lx;
                                    let cov = scratch.cov_buf[idx];
                                    if cov <= 0.0 {
                                        continue;
                                    }
                                    if cov >= 0.9999 {
                                        dst.c[idx] = cs;
                                        dst.a[idx] = 1.0;
                                        dst.f_g[idx] = 1.0;
                                        dst.a_g[idx] = 1.0;
                                    } else {
                                        dst.composite_pixel(
                                            idx,
                                            cs,
                                            cov,
                                            1.0,
                                            PdfBlendMode::Normal,
                                        );
                                    }
                                }
                            }
                        } else {
                            for ly in ly0..ly1 {
                                let py_i = (y0 + ly) as i32;
                                let row_base = ly * TILE_SIZE;
                                for lx in lx0..lx1 {
                                    let idx = row_base + lx;
                                    let cov = scratch.cov_buf[idx];
                                    if cov <= 0.0 {
                                        continue;
                                    }
                                    let clip_f = match active_clip {
                                        Some(cm) => {
                                            let m = cm[idx];
                                            if m == 0 {
                                                continue;
                                            }
                                            if m == u64::MAX {
                                                1.0
                                            } else {
                                                m.count_ones() as f32 * (1.0 / 64.0)
                                            }
                                        }
                                        None => 1.0,
                                    };
                                    let sm = smask
                                        .map(|m| m.sample((x0 + lx) as i32, py_i))
                                        .unwrap_or(1.0);
                                    dst.composite_pixel(
                                        idx,
                                        cs,
                                        cov * clip_f * shape_scale,
                                        base_a * sm,
                                        blend,
                                    );
                                }
                            }
                        }
                    }
                    continue;
                }

                // Sidecar Case 2: Periodic `TilingPatternData`
                if let Some(InstanceExtra::TilingPattern {
                    pat_idx,
                    slug_header,
                    slug_even_odd,
                    direct_path,
                }) = extra
                {
                    let Some(pat) = page.tiling_patterns.get(*pat_idx as usize) else {
                        continue;
                    };
                    if let Some(dp_idx) = *direct_path
                        && let Some(pdp) = prepared_dps.get(dp_idx as usize)
                    {
                        match pdp.eval_tile_coverage(
                            tx,
                            ty,
                            tile_w,
                            tile_h,
                            &mut scratch.cov_buf,
                            &mut scratch.crossings,
                        ) {
                            TileCov::Empty => continue,
                            TileCov::Full => scratch.cov_buf.fill(1.0),
                            TileCov::Mixed => {}
                        }
                    }
                    let inv_m = [
                        tr.m[0] * inv_zx,
                        tr.m[1] * inv_zx,
                        tr.m[2] * inv_zy,
                        tr.m[3] * inv_zy,
                        tr.m[4] - tr.m[0] * pan[0] * inv_zx - tr.m[2] * pan[1] * inv_zy,
                        tr.m[5] - tr.m[1] * pan[0] * inv_zx - tr.m[3] * pan[1] * inv_zy,
                    ];
                    // Strictly clip tiling loop to quantized `bbox_q12_4` (preventing axis-aligned
                    // rect tiling patterns from bleeding out to 16×16 macro-tile boundaries!)
                    let rx0 = inst.bbox_q12_4[0] as f32 * inv_sx * zoom[0] + pan[0];
                    let ry0 = inst.bbox_q12_4[1] as f32 * inv_sy * zoom[1] + pan[1];
                    let rx1 = inst.bbox_q12_4[2] as f32 * inv_sx * zoom[0] + pan[0];
                    let ry1 = inst.bbox_q12_4[3] as f32 * inv_sy * zoom[1] + pan[1];
                    let lx0 =
                        ((rx0.floor() as isize) - x0 as isize).clamp(0, tile_w as isize) as usize;
                    let lx1 = ((rx1.ceil() as isize) - x0 as isize)
                        .clamp(lx0 as isize, tile_w as isize)
                        as usize;
                    let ly0 =
                        ((ry0.floor() as isize) - y0 as isize).clamp(0, tile_h as isize) as usize;
                    let ly1 = ((ry1.ceil() as isize) - y0 as isize)
                        .clamp(ly0 as isize, tile_h as isize)
                        as usize;
                    if lx0 >= lx1 || ly0 >= ly1 {
                        continue;
                    }
                    let is_rect_only = direct_path.is_none() && slug_header.is_none();

                    let active_clip = if scratch.clip_depth
                        > scratch.groups[scratch.group_depth - 1].entry_clip_depth
                    {
                        Some(&scratch.clips[scratch.clip_depth - 1])
                    } else {
                        None
                    };
                    let dst = &mut scratch.groups[scratch.group_depth - 1];
                    for ly in ly0..ly1 {
                        let py_i = (y0 + ly) as i32;
                        let py_c = (y0 + ly) as f32 + 0.5;
                        let cy = if is_rect_only {
                            interval_cov_1d(py_c, ry0, ry1)
                        } else {
                            1.0
                        };
                        if cy <= 0.0 {
                            continue;
                        }
                        let page_y = ((y0 + ly) as f64 + 0.5 - pan[1] as f64) * inv_zy as f64;
                        let row_base = ly * TILE_SIZE;
                        for lx in lx0..lx1 {
                            let idx = row_base + lx;
                            let clip_f = match active_clip {
                                Some(cm) => {
                                    let m = cm[idx];
                                    if m == 0 {
                                        continue;
                                    }
                                    if m == u64::MAX {
                                        1.0
                                    } else {
                                        m.count_ones() as f32 * (1.0 / 64.0)
                                    }
                                }
                                None => 1.0,
                            };
                            let shape_cov = if direct_path.is_some() {
                                scratch.cov_buf[idx]
                            } else if let Some(hdr) = *slug_header {
                                eval_slug_coverage_rgss(
                                    atlas,
                                    hdr,
                                    (x0 + lx) as f32 + 0.5,
                                    py_c,
                                    inv_m,
                                    *slug_even_odd,
                                )
                            } else {
                                interval_cov_1d((x0 + lx) as f32 + 0.5, rx0, rx1) * cy
                            };
                            if shape_cov <= 0.0 {
                                continue;
                            }
                            let page_x = ((x0 + lx) as f64 + 0.5 - pan[0] as f64) * inv_zx as f64;
                            let sample = sample_tiling_pattern(pat, page_x, page_y);
                            let (cs, sa) = premul_to_straight(sample);
                            let sm = smask
                                .map(|m| m.sample((x0 + lx) as i32, py_i))
                                .unwrap_or(1.0);
                            dst.composite_pixel(
                                idx,
                                cs,
                                shape_cov * clip_f,
                                sa * opacity * sm,
                                blend,
                            );
                        }
                    }
                    continue;
                }

                // Exact analytical area-union accumulator for ultra-tiny (`< 0.25 px`) same-color
                // opaque `Normal` `SdfRect` grids in `eval_single_tile`.
                if scratch.group_depth == 1
                    && !scratch.groups[0].knockout
                    && op_pos + 2 < ops.len()
                    && is_subpixel_rect_run_op(
                        page,
                        transforms,
                        inst_alpha_mul,
                        inst_idx_u32,
                        inst.paint_or_color,
                        zoom,
                        true,
                    )
                    && is_subpixel_rect_run_op(
                        page,
                        transforms,
                        inst_alpha_mul,
                        ops[op_pos],
                        inst.paint_or_color,
                        zoom,
                        true,
                    )
                    && is_subpixel_rect_run_op(
                        page,
                        transforms,
                        inst_alpha_mul,
                        ops[op_pos + 1],
                        inst.paint_or_color,
                        zoom,
                        true,
                    )
                {
                    let run_col = inst.paint_or_color;
                    let [cr_u8, cg_u8, cb_u8, _] = run_col.to_le_bytes();
                    let run_cs = [
                        cr_u8 as f32 * (1.0 / 255.0),
                        cg_u8 as f32 * (1.0 / 255.0),
                        cb_u8 as f32 * (1.0 / 255.0),
                    ];
                    op_pos = rasterize_subpixel_rect_run_cov(
                        page,
                        transforms,
                        inst_alpha_mul,
                        ops,
                        op_pos - 1,
                        run_col,
                        true,
                        x0,
                        y0,
                        tile_w,
                        tile_h,
                        w,
                        h,
                        inv_sx,
                        inv_sy,
                        zoom,
                        pan,
                        &mut scratch.cov_buf,
                    );
                    let active_clip = if scratch.clip_depth
                        > scratch.groups[scratch.group_depth - 1].entry_clip_depth
                    {
                        Some(&scratch.clips[scratch.clip_depth - 1])
                    } else {
                        None
                    };
                    let dst = &mut scratch.groups[0];
                    for ly in 0..tile_h {
                        let rb = ly * TILE_SIZE;
                        for lx in 0..tile_w {
                            let idx = rb + lx;
                            let mut c = scratch.cov_buf[idx];
                            if c <= 0.0 {
                                continue;
                            }
                            if let Some(cm) = active_clip {
                                let m = cm[idx];
                                if m == 0 {
                                    continue;
                                }
                                if m != u64::MAX {
                                    c *= m.count_ones() as f32 * (1.0 / 64.0);
                                }
                            }
                            dst.composite_pixel(idx, run_cs, c, 1.0, PdfBlendMode::Normal);
                        }
                    }
                    continue;
                }

                // Fast exact 8×8 subpixel bitmask union for consecutive small same-color opaque
                // `Normal` `SdfRect` / `SdfLineCapsule` runs.
                let z_iso_f32 = (zoom[0] * zoom[1]).max(1e-6).sqrt();
                if scratch.group_depth == 1
                    && !scratch.groups[0].knockout
                    && op_pos + 2 < ops.len()
                    && is_micro_sdf_union_op(
                        page,
                        transforms,
                        inst_alpha_mul,
                        inst_idx_u32,
                        inst.paint_or_color,
                        zoom,
                        z_iso_f32,
                        true,
                    )
                    && is_micro_sdf_union_op(
                        page,
                        transforms,
                        inst_alpha_mul,
                        ops[op_pos],
                        inst.paint_or_color,
                        zoom,
                        z_iso_f32,
                        true,
                    )
                    && is_micro_sdf_union_op(
                        page,
                        transforms,
                        inst_alpha_mul,
                        ops[op_pos + 1],
                        inst.paint_or_color,
                        zoom,
                        z_iso_f32,
                        true,
                    )
                    && is_micro_sdf_union_op(
                        page,
                        transforms,
                        inst_alpha_mul,
                        ops[op_pos + 2],
                        inst.paint_or_color,
                        zoom,
                        z_iso_f32,
                        true,
                    )
                {
                    let run_col = inst.paint_or_color;
                    let [cr_u8, cg_u8, cb_u8, _] = run_col.to_le_bytes();
                    let run_cs = [
                        cr_u8 as f32 * (1.0 / 255.0),
                        cg_u8 as f32 * (1.0 / 255.0),
                        cb_u8 as f32 * (1.0 / 255.0),
                    ];
                    op_pos = rasterize_micro_sdf_run_mask_8x8(
                        page,
                        transforms,
                        inst_alpha_mul,
                        ops,
                        op_pos - 1,
                        run_col,
                        true,
                        x0,
                        y0,
                        tile_w,
                        tile_h,
                        w,
                        h,
                        inv_sx,
                        inv_sy,
                        zoom,
                        pan,
                        inv_zx,
                        inv_zy,
                        z_iso_f32,
                        &mut scratch.mask_buf,
                    );

                    let active_clip = if scratch.clip_depth
                        > scratch.groups[scratch.group_depth - 1].entry_clip_depth
                    {
                        Some(&scratch.clips[scratch.clip_depth - 1])
                    } else {
                        None
                    };
                    let dst = &mut scratch.groups[0];
                    for ly in 0..tile_h {
                        let rb = ly * TILE_SIZE;
                        for lx in 0..tile_w {
                            let idx = rb + lx;
                            let mut m = scratch.mask_buf[idx];
                            if m == 0 {
                                continue;
                            }
                            if let Some(cm) = active_clip {
                                m &= cm[idx];
                                if m == 0 {
                                    continue;
                                }
                            }
                            if m == u64::MAX {
                                dst.c[idx] = run_cs;
                                dst.a[idx] = 1.0;
                                dst.f_g[idx] = 1.0;
                                dst.a_g[idx] = 1.0;
                            } else {
                                dst.composite_pixel(
                                    idx,
                                    run_cs,
                                    m.count_ones() as f32 * (1.0 / 64.0),
                                    1.0,
                                    PdfBlendMode::Normal,
                                );
                            }
                        }
                    }
                    continue;
                }

                // Standard Analytical GPU Primitives (`SdfRect`, `SdfLineCapsule`, `SlugShape`, `ImageQuad`, `ShadingQuad`)
                let solid_premul = if (flags & prim_flags::PAINT_INDIRECT) != 0 {
                    paints
                        .get(inst.paint_or_color as usize)
                        .map(|p| p.params0)
                        .unwrap_or([0.0; 4])
                } else {
                    unpack_premul_rgba8(inst.paint_or_color)
                };
                let (solid_cs, solid_a0) = premul_to_straight(solid_premul);
                let solid_a = (solid_a0 * amul).clamp(0.0, 1.0);

                let rep = inst_repeat_count
                    .get(inst_idx_u32 as usize)
                    .copied()
                    .unwrap_or(1);

                // Ultra-fast axis-aligned solid filled `SdfRect` path!
                if kind == PrimKind::SdfRect
                    && rep == 1
                    && (flags & prim_flags::STROKED_OR_MASK) == 0
                    && tr.m[1].abs() < 1e-6
                    && tr.m[2].abs() < 1e-6
                    && tr.m[0].abs() > 1e-9
                    && tr.m[3].abs() > 1e-9
                {
                    let inv_a = 1.0 / tr.m[0];
                    let inv_d = 1.0 / tr.m[3];
                    let px_a0 = (-tr.m[4] * inv_a) * zoom[0] + pan[0];
                    let px_a1 = ((1.0 - tr.m[4]) * inv_a) * zoom[0] + pan[0];
                    let py_a0 = (-tr.m[5] * inv_d) * zoom[1] + pan[1];
                    let py_a1 = ((1.0 - tr.m[5]) * inv_d) * zoom[1] + pan[1];
                    let cb = inst_clip_bounds(inst.bbox_q12_4, inv_sx, inv_sy, zoom, pan);
                    let rx0 = px_a0.min(px_a1).max(cb[0]);
                    let rx1 = px_a0.max(px_a1).min(cb[2]);
                    let ry0 = py_a0.min(py_a1).max(cb[1]);
                    let ry1 = py_a0.max(py_a1).min(cb[3]);
                    if rx1 <= rx0 || ry1 <= ry0 {
                        continue;
                    }

                    let lx0 =
                        ((rx0.floor() as isize) - x0 as isize).clamp(0, tile_w as isize) as usize;
                    let lx1 = ((rx1.ceil() as isize) - x0 as isize)
                        .clamp(lx0 as isize, tile_w as isize)
                        as usize;
                    let ly0 =
                        ((ry0.floor() as isize) - y0 as isize).clamp(0, tile_h as isize) as usize;
                    let ly1 = ((ry1.ceil() as isize) - y0 as isize)
                        .clamp(ly0 as isize, tile_h as isize)
                        as usize;
                    if lx0 >= lx1 || ly0 >= ly1 {
                        continue;
                    }

                    let active_clip = if scratch.clip_depth
                        > scratch.groups[scratch.group_depth - 1].entry_clip_depth
                    {
                        Some(&scratch.clips[scratch.clip_depth - 1])
                    } else {
                        None
                    };
                    let dst = &mut scratch.groups[scratch.group_depth - 1];
                    let opaque_fast = blend == PdfBlendMode::Normal
                        && solid_a >= 0.9999
                        && active_clip.is_none()
                        && smask.is_none()
                        && !dst.knockout;

                    for ly in ly0..ly1 {
                        let py = (y0 + ly) as f32 + 0.5;
                        let cy = interval_cov_1d(py, ry0, ry1);
                        if cy <= 0.0 {
                            continue;
                        }
                        let row_base = ly * TILE_SIZE;
                        if opaque_fast && cy >= 0.9999 {
                            let full_x0 = ((rx0.ceil() as isize) - x0 as isize)
                                .clamp(lx0 as isize, lx1 as isize)
                                as usize;
                            let full_x1 = ((rx1.floor() as isize) - x0 as isize)
                                .clamp(full_x0 as isize, lx1 as isize)
                                as usize;
                            for lx in lx0..full_x0 {
                                let cx = interval_cov_1d((x0 + lx) as f32 + 0.5, rx0, rx1);
                                dst.composite_pixel(
                                    row_base + lx,
                                    solid_cs,
                                    cx,
                                    1.0,
                                    PdfBlendMode::Normal,
                                );
                            }
                            for lx in full_x0..full_x1 {
                                let idx = row_base + lx;
                                dst.c[idx] = solid_cs;
                                dst.a[idx] = 1.0;
                                dst.f_g[idx] = 1.0;
                                dst.a_g[idx] = 1.0;
                            }
                            for lx in full_x1..lx1 {
                                let cx = interval_cov_1d((x0 + lx) as f32 + 0.5, rx0, rx1);
                                dst.composite_pixel(
                                    row_base + lx,
                                    solid_cs,
                                    cx,
                                    1.0,
                                    PdfBlendMode::Normal,
                                );
                            }
                        } else {
                            let py_i = (y0 + ly) as i32;
                            for lx in lx0..lx1 {
                                let cx = interval_cov_1d((x0 + lx) as f32 + 0.5, rx0, rx1);
                                let cov = cx * cy;
                                if cov <= 0.0 {
                                    continue;
                                }
                                let idx = row_base + lx;
                                let clip_f = match active_clip {
                                    Some(cm) => {
                                        let m = cm[idx];
                                        if m == 0 {
                                            continue;
                                        }
                                        if m == u64::MAX {
                                            1.0
                                        } else {
                                            m.count_ones() as f32 * (1.0 / 64.0)
                                        }
                                    }
                                    None => 1.0,
                                };
                                let sm = smask
                                    .map(|m| m.sample((x0 + lx) as i32, py_i))
                                    .unwrap_or(1.0);
                                dst.composite_pixel(
                                    idx,
                                    solid_cs,
                                    cov * clip_f,
                                    solid_a * sm,
                                    blend,
                                );
                            }
                        }
                    }
                    continue;
                }

                // General analytical pixel loop clipped to `inst_pixel_rect ∩ tile`
                let cb = inst_clip_bounds(inst.bbox_q12_4, inv_sx, inv_sy, zoom, pan);
                let pr = inst_pixel_rect(inst.bbox_q12_4, inv_sx, inv_sy, zoom, pan, w, h);
                let lx0 = pr[0].saturating_sub(x0).min(tile_w);
                let lx1 = pr[2].saturating_sub(x0).min(tile_w);
                let ly0 = pr[1].saturating_sub(y0).min(tile_h);
                let ly1 = pr[3].saturating_sub(y0).min(tile_h);
                if lx0 >= lx1 || ly0 >= ly1 {
                    continue;
                }

                let inv_m = [
                    tr.m[0] * inv_zx,
                    tr.m[1] * inv_zx,
                    tr.m[2] * inv_zy,
                    tr.m[3] * inv_zy,
                    tr.m[4] - tr.m[0] * pan[0] * inv_zx - tr.m[2] * pan[1] * inv_zy,
                    tr.m[5] - tr.m[1] * pan[0] * inv_zx - tr.m[3] * pan[1] * inv_zy,
                ];
                let du_px = (tr.m[0] * inv_zx).hypot(tr.m[2] * inv_zy);
                let dv_px = (tr.m[1] * inv_zx).hypot(tr.m[3] * inv_zy);

                let active_clip = if scratch.clip_depth
                    > scratch.groups[scratch.group_depth - 1].entry_clip_depth
                {
                    Some(&scratch.clips[scratch.clip_depth - 1])
                } else {
                    None
                };
                let dst = &mut scratch.groups[scratch.group_depth - 1];

                // Fast Path A for `SlugShape`:
                // 1) Stamp pre-rasterized `GlyphMaskCache` `u8` alpha mask in O(1) for repeated glyphs!
                // 2) For uncached `SlugShape`s (complex outlines, large display glyphs), run
                //    `16×16` + `4×4` `classify_slug_box` block pruning (skipping empty & solid blocks).
                if kind == PrimKind::SlugShape {
                    if (inst.payload_a as usize) >= atlas.headers.len() {
                        continue;
                    }
                    let opaque_fast = blend == PdfBlendMode::Normal
                        && solid_a >= 0.9999
                        && active_clip.is_none()
                        && smask.is_none()
                        && !dst.knockout;

                    if let Some(gc) = glyph_cache
                        && let Some(&mref) = gc.inst_map.get(inst_idx)
                        && mref.mask_idx != u32::MAX
                    {
                        let ent = &gc.entries[mref.mask_idx as usize];
                        let mw = ent.w as usize;
                        let mh = ent.h as usize;
                        let ox = mref.ix0 + ent.rel_x0;
                        let oy = mref.iy0 + ent.rel_y0;
                        let mdata =
                            &gc.alpha[ent.data_off as usize..ent.data_off as usize + mw * mh];
                        const INV255: f32 = 1.0 / 255.0;
                        for ly in ly0..ly1 {
                            let py_i = (y0 + ly) as i32;
                            let my = py_i - oy;
                            if my < 0 || (my as usize) >= mh {
                                continue;
                            }
                            let mrow = &mdata[(my as usize) * mw..(my as usize + 1) * mw];
                            let row_base = ly * TILE_SIZE;
                            if opaque_fast {
                                for lx in lx0..lx1 {
                                    let mx = (x0 + lx) as i32 - ox;
                                    if mx < 0 || (mx as usize) >= mw {
                                        continue;
                                    }
                                    let a = mrow[mx as usize];
                                    if a == 0 {
                                        continue;
                                    }
                                    let idx = row_base + lx;
                                    if a == 255 {
                                        dst.c[idx] = solid_cs;
                                        dst.a[idx] = 1.0;
                                        dst.f_g[idx] = 1.0;
                                        dst.a_g[idx] = 1.0;
                                    } else {
                                        dst.composite_pixel(
                                            idx,
                                            solid_cs,
                                            a as f32 * INV255,
                                            1.0,
                                            PdfBlendMode::Normal,
                                        );
                                    }
                                }
                            } else {
                                for lx in lx0..lx1 {
                                    let mx = (x0 + lx) as i32 - ox;
                                    if mx < 0 || (mx as usize) >= mw {
                                        continue;
                                    }
                                    let a = mrow[mx as usize];
                                    if a == 0 {
                                        continue;
                                    }
                                    let idx = row_base + lx;
                                    let clip_f = match active_clip {
                                        Some(cm) => {
                                            let m = cm[idx];
                                            if m == 0 {
                                                continue;
                                            }
                                            if m == u64::MAX {
                                                1.0
                                            } else {
                                                m.count_ones() as f32 * (1.0 / 64.0)
                                            }
                                        }
                                        None => 1.0,
                                    };
                                    let sm = smask
                                        .map(|m| m.sample((x0 + lx) as i32, py_i))
                                        .unwrap_or(1.0);
                                    dst.composite_pixel(
                                        idx,
                                        solid_cs,
                                        (a as f32 * INV255) * clip_f,
                                        solid_a * sm,
                                        blend,
                                    );
                                }
                            }
                        }
                        continue;
                    }

                    let even_odd = (flags & prim_flags::EVEN_ODD) != 0;
                    let fill_solid_block = |dst: &mut TileGroupLayer,
                                            bx0: usize,
                                            bx1: usize,
                                            by0: usize,
                                            by1: usize| {
                        if opaque_fast {
                            for ly in by0..by1 {
                                let row_base = ly * TILE_SIZE;
                                for lx in bx0..bx1 {
                                    let idx = row_base + lx;
                                    dst.c[idx] = solid_cs;
                                    dst.a[idx] = 1.0;
                                    dst.f_g[idx] = 1.0;
                                    dst.a_g[idx] = 1.0;
                                }
                            }
                        } else {
                            for ly in by0..by1 {
                                let py_i = (y0 + ly) as i32;
                                let row_base = ly * TILE_SIZE;
                                for lx in bx0..bx1 {
                                    let idx = row_base + lx;
                                    let clip_f = match active_clip {
                                        Some(cm) => {
                                            let m = cm[idx];
                                            if m == 0 {
                                                continue;
                                            }
                                            if m == u64::MAX {
                                                1.0
                                            } else {
                                                m.count_ones() as f32 * (1.0 / 64.0)
                                            }
                                        }
                                        None => 1.0,
                                    };
                                    let sm = smask
                                        .map(|m| m.sample((x0 + lx) as i32, py_i))
                                        .unwrap_or(1.0);
                                    dst.composite_pixel(idx, solid_cs, clip_f, solid_a * sm, blend);
                                }
                            }
                        }
                    };

                    let bw_px = lx1 - lx0;
                    let bh_px = ly1 - ly0;
                    if bw_px * bh_px >= 16 {
                        let (min_em, max_em) = screen_box_to_em(
                            inv_m,
                            (x0 + lx0) as f32 - 0.55,
                            (y0 + ly0) as f32 - 0.55,
                            (x0 + lx1) as f32 + 0.55,
                            (y0 + ly1) as f32 + 0.55,
                        );
                        match classify_slug_box(atlas, inst.payload_a, min_em, max_em, even_odd) {
                            0 => continue,
                            2 => {
                                fill_solid_block(dst, lx0, lx1, ly0, ly1);
                                continue;
                            }
                            _ => {}
                        }
                    }

                    // Fast analytical horizontal-scanline rasterizer for axis-aligned boundary
                    // `SlugShape` tiles (complex curves & large uncached glyphs).
                    if inv_m[1].abs() < 1e-6
                        && inv_m[2].abs() < 1e-6
                        && rasterize_slug_rect_scanline(
                            atlas,
                            inst.payload_a,
                            inv_m,
                            (x0 + lx0) as i32,
                            (y0 + ly0) as i32,
                            bw_px,
                            bh_px,
                            even_odd,
                            &mut scratch.cov_buf,
                            TILE_SIZE,
                        )
                    {
                        for (ry, ly) in (ly0..ly1).enumerate() {
                            let py_i = (y0 + ly) as i32;
                            let cov_row = &scratch.cov_buf[ry * TILE_SIZE..ry * TILE_SIZE + bw_px];
                            let row_base = ly * TILE_SIZE;
                            if opaque_fast {
                                for (rx, &cov) in cov_row.iter().enumerate() {
                                    if cov <= 0.0 {
                                        continue;
                                    }
                                    let idx = row_base + lx0 + rx;
                                    if cov >= 0.9999 {
                                        dst.c[idx] = solid_cs;
                                        dst.a[idx] = 1.0;
                                        dst.f_g[idx] = 1.0;
                                        dst.a_g[idx] = 1.0;
                                    } else {
                                        dst.composite_pixel(
                                            idx,
                                            solid_cs,
                                            cov,
                                            1.0,
                                            PdfBlendMode::Normal,
                                        );
                                    }
                                }
                            } else {
                                for (rx, &cov) in cov_row.iter().enumerate() {
                                    if cov <= 0.0 {
                                        continue;
                                    }
                                    let lx = lx0 + rx;
                                    let idx = row_base + lx;
                                    let clip_f = match active_clip {
                                        Some(cm) => {
                                            let m = cm[idx];
                                            if m == 0 {
                                                continue;
                                            }
                                            if m == u64::MAX {
                                                1.0
                                            } else {
                                                m.count_ones() as f32 * (1.0 / 64.0)
                                            }
                                        }
                                        None => 1.0,
                                    };
                                    let sm = smask
                                        .map(|m| m.sample((x0 + lx) as i32, py_i))
                                        .unwrap_or(1.0);
                                    dst.composite_pixel(
                                        idx,
                                        solid_cs,
                                        cov * clip_f,
                                        solid_a * sm,
                                        blend,
                                    );
                                }
                            }
                        }
                        continue;
                    }

                    if bw_px >= 4 && bh_px >= 4 {
                        let mut by = ly0;
                        while by < ly1 {
                            let by1 = (by + 4).min(ly1);
                            let sy0 = (y0 + by) as f32 - 0.55;
                            let sy1 = (y0 + by1) as f32 + 0.55;
                            let mut bx = lx0;
                            while bx < lx1 {
                                let bx1 = (bx + 4).min(lx1);
                                let sx0 = (x0 + bx) as f32 - 0.55;
                                let sx1 = (x0 + bx1) as f32 + 0.55;
                                let (min_em, max_em) = screen_box_to_em(inv_m, sx0, sy0, sx1, sy1);
                                match classify_slug_box(
                                    atlas,
                                    inst.payload_a,
                                    min_em,
                                    max_em,
                                    even_odd,
                                ) {
                                    0 => {}
                                    2 => fill_solid_block(dst, bx, bx1, by, by1),
                                    _ => {
                                        for ly in by..by1 {
                                            let py = (y0 + ly) as f32 + 0.5;
                                            let py_i = (y0 + ly) as i32;
                                            let row_base = ly * TILE_SIZE;
                                            for lx in bx..bx1 {
                                                let idx = row_base + lx;
                                                let clip_f = match active_clip {
                                                    Some(cm) => {
                                                        let m = cm[idx];
                                                        if m == 0 {
                                                            continue;
                                                        }
                                                        if m == u64::MAX {
                                                            1.0
                                                        } else {
                                                            m.count_ones() as f32 * (1.0 / 64.0)
                                                        }
                                                    }
                                                    None => 1.0,
                                                };
                                                let px = (x0 + lx) as f32 + 0.5;
                                                let cov = eval_slug_coverage_rgss(
                                                    atlas,
                                                    inst.payload_a,
                                                    px,
                                                    py,
                                                    inv_m,
                                                    even_odd,
                                                );
                                                if cov > 0.0 {
                                                    if opaque_fast && cov >= 0.9999 {
                                                        dst.c[idx] = solid_cs;
                                                        dst.a[idx] = 1.0;
                                                        dst.f_g[idx] = 1.0;
                                                        dst.a_g[idx] = 1.0;
                                                    } else {
                                                        let sm = smask
                                                            .map(|m| {
                                                                m.sample((x0 + lx) as i32, py_i)
                                                            })
                                                            .unwrap_or(1.0);
                                                        dst.composite_pixel(
                                                            idx,
                                                            solid_cs,
                                                            cov * clip_f,
                                                            solid_a * sm,
                                                            blend,
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                bx = bx1;
                            }
                            by = by1;
                        }
                    } else {
                        for ly in ly0..ly1 {
                            let py = (y0 + ly) as f32 + 0.5;
                            let py_i = (y0 + ly) as i32;
                            let row_base = ly * TILE_SIZE;
                            for lx in lx0..lx1 {
                                let idx = row_base + lx;
                                let clip_f = match active_clip {
                                    Some(cm) => {
                                        let m = cm[idx];
                                        if m == 0 {
                                            continue;
                                        }
                                        if m == u64::MAX {
                                            1.0
                                        } else {
                                            m.count_ones() as f32 * (1.0 / 64.0)
                                        }
                                    }
                                    None => 1.0,
                                };
                                let px = (x0 + lx) as f32 + 0.5;
                                let cov = eval_slug_coverage_rgss(
                                    atlas,
                                    inst.payload_a,
                                    px,
                                    py,
                                    inv_m,
                                    even_odd,
                                );
                                if cov > 0.0 {
                                    let sm = smask
                                        .map(|m| m.sample((x0 + lx) as i32, py_i))
                                        .unwrap_or(1.0);
                                    dst.composite_pixel(
                                        idx,
                                        solid_cs,
                                        cov * clip_f,
                                        solid_a * sm,
                                        blend,
                                    );
                                }
                            }
                        }
                    }
                    continue;
                }

                // Fast Path B for axis-aligned `ImageQuad` `Rgba8` when upscaling or 1:1
                // (`footprint <= 1.05`):
                if kind == PrimKind::ImageQuad
                    && (flags & prim_flags::STROKED_OR_MASK) == 0
                    && tr.m[1].abs() < 1e-6
                    && tr.m[2].abs() < 1e-6
                    && let Some(TransducedImage::Rgba8 {
                        width: iw,
                        height: ih,
                        data,
                        ..
                    }) = page.images.get(inst.payload_a as usize)
                    && *iw > 0
                    && *ih > 0
                {
                    let paint_rec = paints.get(inst.paint_or_color as usize);
                    let mode_flag = paint_rec.map_or(0, |r| r.header[3]);
                    let fw = *iw as f32;
                    let fh = *ih as f32;
                    let fp_x = du_px * fw;
                    let fp_y = dv_px * fh;
                    if mode_flag != 2 && (mode_flag == 3 || (fp_x <= 1.05 && fp_y <= 1.05)) {
                        let sl = data.as_slice();
                        let iw_u = *iw as usize;
                        let ih_u = *ih as usize;
                        let fast_direct = blend == PdfBlendMode::Normal
                            && opacity >= 0.9999
                            && active_clip.is_none()
                            && smask.is_none()
                            && !dst.knockout;
                        const INV255: f32 = 1.0 / 255.0;
                        let m0 = inv_m[0];
                        let m3 = inv_m[3];
                        let m4 = inv_m[4];
                        let m5 = inv_m[5];
                        for ly in ly0..ly1 {
                            let py = (y0 + ly) as f32 + 0.5;
                            let v = 1.0 - (m3 * py + m5);
                            if !(0.0..=1.0).contains(&v) {
                                continue;
                            }
                            let sy = ((v * fh).floor() as usize).min(ih_u - 1);
                            let srow = &sl[sy * iw_u * 4..(sy + 1) * iw_u * 4];
                            let py_i = (y0 + ly) as i32;
                            let row_base = ly * TILE_SIZE;
                            for lx in lx0..lx1 {
                                let px = (x0 + lx) as f32 + 0.5;
                                let u = m0 * px + m4;
                                if !(0.0..=1.0).contains(&u) {
                                    continue;
                                }
                                let sx = ((u * fw).floor() as usize).min(iw_u - 1);
                                let o = sx * 4;
                                let a_u8 = srow[o + 3];
                                if a_u8 == 0 && !dst.knockout {
                                    continue;
                                }
                                let idx = row_base + lx;
                                if fast_direct && a_u8 == 255 {
                                    dst.c[idx] = [
                                        srow[o] as f32 * INV255,
                                        srow[o + 1] as f32 * INV255,
                                        srow[o + 2] as f32 * INV255,
                                    ];
                                    dst.a[idx] = 1.0;
                                    dst.f_g[idx] = 1.0;
                                    dst.a_g[idx] = 1.0;
                                    continue;
                                }
                                let clip_f = match active_clip {
                                    Some(cm) => {
                                        let m = cm[idx];
                                        if m == 0 {
                                            continue;
                                        }
                                        if m == u64::MAX {
                                            1.0
                                        } else {
                                            m.count_ones() as f32 * (1.0 / 64.0)
                                        }
                                    }
                                    None => 1.0,
                                };
                                let p = [
                                    srow[o] as f32 * INV255,
                                    srow[o + 1] as f32 * INV255,
                                    srow[o + 2] as f32 * INV255,
                                    a_u8 as f32 * INV255,
                                ];
                                let (cs, sa) = premul_to_straight(p);
                                let sm = smask
                                    .map(|m| m.sample((x0 + lx) as i32, py_i))
                                    .unwrap_or(1.0);
                                dst.composite_pixel(idx, cs, clip_f, sa * opacity * sm, blend);
                            }
                        }
                        continue;
                    }
                }

                for ly in ly0..ly1 {
                    let py = (y0 + ly) as f32 + 0.5;
                    let py_i = (y0 + ly) as i32;
                    let page_y = (py - pan[1]) * inv_zy;
                    let row_base = ly * TILE_SIZE;
                    for lx in lx0..lx1 {
                        let idx = row_base + lx;
                        let clip_f = match active_clip {
                            Some(cm) => {
                                let m = cm[idx];
                                if m == 0 {
                                    continue;
                                }
                                if m == u64::MAX {
                                    1.0
                                } else {
                                    m.count_ones() as f32 * (1.0 / 64.0)
                                }
                            }
                            None => 1.0,
                        };
                        let px = (x0 + lx) as f32 + 0.5;
                        let page_x = (px - pan[0]) * inv_zx;
                        let sm = smask
                            .map(|m| m.sample((x0 + lx) as i32, py_i))
                            .unwrap_or(1.0);

                        match kind {
                            PrimKind::SdfRect => {
                                let cov = eval_sdf_rect(
                                    [page_x, page_y],
                                    zoom,
                                    &tr,
                                    stroke_hw,
                                    (flags & prim_flags::STROKED_OR_MASK) != 0,
                                );
                                if cov > 0.0 {
                                    if rep > 1 {
                                        let p = (cov * clip_f * solid_a * sm).clamp(0.0, 1.0);
                                        let eff_a =
                                            1.0 - (1.0 - p).powi(rep.min(i32::MAX as u32) as i32);
                                        dst.composite_pixel(idx, solid_cs, eff_a, 1.0, blend);
                                    } else {
                                        dst.composite_pixel(
                                            idx,
                                            solid_cs,
                                            cov * clip_f,
                                            solid_a * sm,
                                            blend,
                                        );
                                    }
                                }
                            }
                            PrimKind::SdfLineCapsule => {
                                let cov = eval_sdf_line_capsule(
                                    [page_x, page_y],
                                    zoom,
                                    &tr,
                                    inst.payload_a,
                                );
                                if cov > 0.0 {
                                    if rep > 1 {
                                        let p = (cov * clip_f * solid_a * sm).clamp(0.0, 1.0);
                                        let eff_a =
                                            1.0 - (1.0 - p).powi(rep.min(i32::MAX as u32) as i32);
                                        dst.composite_pixel(idx, solid_cs, eff_a, 1.0, blend);
                                    } else {
                                        dst.composite_pixel(
                                            idx,
                                            solid_cs,
                                            cov * clip_f,
                                            solid_a * sm,
                                            blend,
                                        );
                                    }
                                }
                            }
                            PrimKind::SlugShape => {
                                if (inst.payload_a as usize) < atlas.headers.len() {
                                    let cov = eval_slug_coverage_rgss(
                                        atlas,
                                        inst.payload_a,
                                        px,
                                        py,
                                        inv_m,
                                        (flags & prim_flags::EVEN_ODD) != 0,
                                    );
                                    if cov > 0.0 {
                                        let shape_scale = {
                                            let s = f16::from_bits(inst.aux_f16[2]).to_f32();
                                            if s > 0.0 { s } else { 1.0 }
                                        };
                                        dst.composite_pixel(
                                            idx,
                                            solid_cs,
                                            cov * clip_f * shape_scale,
                                            solid_a * sm,
                                            blend,
                                        );
                                    }
                                }
                            }
                            PrimKind::ImageQuad => {
                                let lx_u = tr.m[0] * page_x + tr.m[2] * page_y + tr.m[4];
                                let ly_u = tr.m[1] * page_x + tr.m[3] * page_y + tr.m[5];
                                let u = lx_u;
                                let v = 1.0 - ly_u;
                                let is_mask = (flags & prim_flags::STROKED_OR_MASK) != 0;
                                let inside_non_mask = !is_mask
                                    && (0.0..=1.0).contains(&u)
                                    && (0.0..=1.0).contains(&v);
                                if inside_non_mask || is_mask {
                                    match page.images.get(inst.payload_a as usize) {
                                        Some(TransducedImage::Rgba8 {
                                            width: iw,
                                            height: ih,
                                            data,
                                            ..
                                        }) if *iw > 0 && *ih > 0 => {
                                            let edge = if is_mask {
                                                let fw = *iw as f32;
                                                let fh = *ih as f32;
                                                let fp_x = du_px * fw;
                                                let fp_y = dv_px * fh;
                                                if fp_x > 1.05 || fp_y > 1.05 {
                                                    let x0_f = (u * fw - 0.5 * fp_x).max(0.0);
                                                    let x1_f = (u * fw + 0.5 * fp_x).min(fw);
                                                    let y0_f = (v * fh - 0.5 * fp_y).max(0.0);
                                                    let y1_f = (v * fh + 0.5 * fp_y).min(fh);
                                                    if x1_f <= x0_f || y1_f <= y0_f {
                                                        0.0
                                                    } else {
                                                        (((x1_f - x0_f) * (y1_f - y0_f))
                                                            / (fp_x * fp_y).max(1e-6))
                                                        .clamp(0.0, 1.0)
                                                    }
                                                } else if (0.0..=1.0).contains(&u)
                                                    && (0.0..=1.0).contains(&v)
                                                {
                                                    1.0
                                                } else {
                                                    0.0
                                                }
                                            } else {
                                                1.0
                                            };
                                            if edge > 0.0 {
                                                let paint_rec =
                                                    paints.get(inst.paint_or_color as usize);
                                                let mode_flag =
                                                    paint_rec.map_or(0, |r| r.header[3]);
                                                let p = if mode_flag == 3 {
                                                    sample_rgba8_point(
                                                        data.as_slice(),
                                                        *iw as usize,
                                                        *ih as usize,
                                                        u.clamp(0.0, 1.0),
                                                        v.clamp(0.0, 1.0),
                                                    )
                                                } else {
                                                    sample_rgba8_image(
                                                        data.as_slice(),
                                                        *iw as usize,
                                                        *ih as usize,
                                                        u.clamp(0.0, 1.0),
                                                        v.clamp(0.0, 1.0),
                                                        du_px,
                                                        dv_px,
                                                        !is_mask
                                                            && ((tr.m[1] == 0.0 && tr.m[2] == 0.0)
                                                                || (tr.m[0] == 0.0
                                                                    && tr.m[3] == 0.0)),
                                                    )
                                                };
                                                let (cs, sa) = if mode_flag == 2
                                                    && let Some(rec) = paint_rec
                                                {
                                                    (
                                                        [
                                                            rec.params2[0],
                                                            rec.params2[1],
                                                            rec.params2[2],
                                                        ],
                                                        p[3].clamp(0.0, 1.0),
                                                    )
                                                } else {
                                                    premul_to_straight(p)
                                                };
                                                dst.composite_pixel(
                                                    idx,
                                                    cs,
                                                    edge * clip_f,
                                                    sa * opacity * sm,
                                                    blend,
                                                );
                                            }
                                        }
                                        Some(TransducedImage::Rgba16Straight {
                                            width: iw,
                                            height: ih,
                                            data,
                                            ..
                                        }) if *iw > 0
                                            && *ih > 0
                                            && (0.0..=1.0).contains(&u)
                                            && (0.0..=1.0).contains(&v) =>
                                        {
                                            let paint_rec =
                                                paints.get(inst.paint_or_color as usize);
                                            let mode_flag = paint_rec.map_or(0, |r| r.header[3]);
                                            let (cs, sa) = if mode_flag == 3 {
                                                sample_rgba16_straight_point(
                                                    data.as_slice(),
                                                    *iw as usize,
                                                    *ih as usize,
                                                    u.clamp(0.0, 1.0),
                                                    v.clamp(0.0, 1.0),
                                                )
                                            } else {
                                                let p = sample_rgba16_straight_image(
                                                    data.as_slice(),
                                                    *iw as usize,
                                                    *ih as usize,
                                                    u.clamp(0.0, 1.0),
                                                    v.clamp(0.0, 1.0),
                                                    du_px,
                                                    dv_px,
                                                    !is_mask
                                                        && ((tr.m[1] == 0.0 && tr.m[2] == 0.0)
                                                            || (tr.m[0] == 0.0 && tr.m[3] == 0.0)),
                                                );
                                                premul_to_straight(p)
                                            };
                                            dst.composite_pixel(
                                                idx,
                                                cs,
                                                clip_f,
                                                sa * opacity * sm,
                                                blend,
                                            );
                                        }
                                        Some(TransducedImage::Bilevel1Bpp {
                                            width: iw,
                                            height: ih,
                                            row_stride_bytes,
                                            black_is_1,
                                            data,
                                            ..
                                        }) if *iw > 0 && *ih > 0 => {
                                            let edge = if is_mask {
                                                let fw = *iw as f32;
                                                let fh = *ih as f32;
                                                let fp_x = du_px * fw;
                                                let fp_y = dv_px * fh;
                                                if fp_x > 1.05 || fp_y > 1.05 {
                                                    let x0_f = (u * fw - 0.5 * fp_x).max(0.0);
                                                    let x1_f = (u * fw + 0.5 * fp_x).min(fw);
                                                    let y0_f = (v * fh - 0.5 * fp_y).max(0.0);
                                                    let y1_f = (v * fh + 0.5 * fp_y).min(fh);
                                                    if x1_f <= x0_f || y1_f <= y0_f {
                                                        0.0
                                                    } else {
                                                        (((x1_f - x0_f) * (y1_f - y0_f))
                                                            / (fp_x * fp_y).max(1e-6))
                                                        .clamp(0.0, 1.0)
                                                    }
                                                } else if (0.0..=1.0).contains(&u)
                                                    && (0.0..=1.0).contains(&v)
                                                {
                                                    1.0
                                                } else {
                                                    0.0
                                                }
                                            } else {
                                                1.0
                                            };
                                            if edge > 0.0 {
                                                let ink_f = sample_bilevel_1bpp(
                                                    data.as_slice(),
                                                    *iw as usize,
                                                    *ih as usize,
                                                    *row_stride_bytes as usize,
                                                    *black_is_1,
                                                    u.clamp(0.0, 1.0),
                                                    v.clamp(0.0, 1.0),
                                                    du_px,
                                                    dv_px,
                                                );
                                                if is_mask {
                                                    let t = paints
                                                        .get(inst.paint_or_color as usize)
                                                        .map(|p| p.params2)
                                                        .unwrap_or([0.0, 0.0, 0.0, 1.0]);
                                                    let (cs, ta) = premul_to_straight(t);
                                                    dst.composite_pixel(
                                                        idx,
                                                        cs,
                                                        ink_f * edge * clip_f,
                                                        ta * sm,
                                                        blend,
                                                    );
                                                } else {
                                                    let luma = 1.0 - ink_f;
                                                    dst.composite_pixel(
                                                        idx,
                                                        [luma, luma, luma],
                                                        clip_f,
                                                        opacity * sm,
                                                        blend,
                                                    );
                                                }
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            PrimKind::ShadingQuad => {
                                let sc_cov = interval_cov_1d(px, cb[0], cb[2])
                                    * interval_cov_1d(py, cb[1], cb[3]);
                                if sc_cov > 0.0
                                    && let Some(rec) = paints.get(inst.paint_or_color as usize)
                                {
                                    let sh = eval_shading([page_x, page_y], &tr, rec, lut);
                                    let (cs, sa) = premul_to_straight(sh);
                                    if sa > 0.0 || dst.knockout {
                                        dst.composite_pixel(
                                            idx,
                                            cs,
                                            sc_cov * clip_f,
                                            sa * opacity * sm,
                                            blend,
                                        );
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }
}
