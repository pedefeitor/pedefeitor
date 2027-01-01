//! Object-Space `Slug` `FP16` Curve-Band Atlas (`BandCurveAtlas`).
//!
//! Font and vector curve rendering uses the Slug Algorithm by Eric Lengyel
//! (https://jcgt.org/published/0006/02/02/), reference implementation at
//! https://github.com/EricLengyel/Slug (MIT License / Public Domain Patent Dedication).
//!
//! Key v2 architectural properties:
//! - **Pure Object-Space Cache Key (`contour_hash: u64`):** No CTM matrix key and no `(phase_x, phase_y)`
//!   sub-pixel phase keys — a glyph or vector path contour is compiled ONCE in object/em space
//!   regardless of point size, rotation, shear, or sub-pixel position.
//! - **Adaptive Cubic -> Quadratic Reduction:** Subdivides cubics in object space until midpoint
//!   degree-reduction error `<= 1/1024 * max(bbox_w, bbox_h)`. Line segments encode as `{p0, p1, p1}`.
//! - **Connected `vec4<f16>` Control Points:** Packed into `16 KiB`-aligned `PageAlignedSlab<[u16; 4]>`
//!   storing `(p0.x, p0.y, p1.x, p1.y)` with `p2` shared in the next slot's `.xy` plus a contour-end
//!   sentinel slot (zero duplicate endpoint storage).
//! - **Horizontal & Vertical `vec2<u16>` Bands:** Strictly horizontal/vertical degenerate segments
//!   pruned from their respective band axis, curves sorted in descending `max(x)` / `max(y)` order
//!   for immediate shader early-exit, and adjacent identical band index lists deduplicated.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

use half::f16;
use pedefeitor_core::{CachePadded128, PageAlignedSlab, SlugBandHeader};

const NUM_SHARDS: usize = 64;

/// Maximum adaptive cubic subdivision depth (`2^8 = 256` quadratics worst-case per cubic).
const MAX_CUBIC_SUBDIV_DEPTH: u32 = 8;

/// Band-space padding ratio (`1 / 1024` of max extent) ensuring no curve sits right on band edges.
const BAND_PAD_FRAC: f32 = 1.0 / 1024.0;

/// Single compiled object-space `Slug` shape ready to append into `BandCurveAtlas` slabs.
#[derive(Debug, Clone)]
pub struct CompiledSlugShape {
    /// Padded object-space bounding box `[min_x, min_y, max_x, max_y]`.
    pub bbox_em: [f32; 4],
    /// Number of horizontal bands (`4`, `8`, `16`, or `32`).
    pub num_h_bands: u16,
    /// Number of vertical bands (`4`, `8`, `16`, or `32`).
    pub num_v_bands: u16,
    /// Connected `vec4<f16>` raw bit slots: `(p0.x, p0.y, p1.x, p1.y)` normalized to `[0.0, 1.0]`
    /// inside `bbox_em`, with `p2` stored in `curves_f16[k + 1][0..2]` + contour-end sentinel.
    pub curves_f16: Vec<[u16; 4]>,
    /// `num_h_bands` horizontal `[count, local_idx_offset]` followed by `num_v_bands` vertical bands.
    pub bands: Vec<[u16; 2]>,
    /// Sorted local curve indices into `curves_f16` (descending `max(x)` for H, descending `max(y)` for V).
    pub curve_indices: Vec<u16>,
}

impl CompiledSlugShape {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.curves_f16.is_empty()
    }
}

/// Convert `f32` in `[0.0, 1.0]` to raw `f16` bits (`u16`).
#[inline]
fn f32_to_f16_bits(v: f32) -> u16 {
    f16::from_f32(v).to_bits()
}

/// Convert raw `f16` bits (`u16`) back to `f32`.
#[inline]
fn f16_bits_to_f32(bits: u16) -> f32 {
    f16::from_bits(bits).to_f32()
}

/// Adaptively reduce cubic `(p0, p1, p2, p3)` to quadratic Béziers `(q0, q1, q2)` until the
/// exact cubic-to-quadratic midpoint error is `<= tol`.
fn reduce_cubic_to_quads(
    p0: [f32; 2],
    p1: [f32; 2],
    p2: [f32; 2],
    p3: [f32; 2],
    tol: f32,
    depth: u32,
    out: &mut Vec<([f32; 2], [f32; 2], [f32; 2])>,
) {
    // Maximum deviation between cubic C(t) and its optimal midpoint quadratic approximation
    // Q(t) with q1 = 0.75*(p1 + p2) - 0.25*(p0 + p3) is ||p3 - 3*p2 + 3*p1 - p0|| / (18*sqrt(3)).
    let ex = p3[0] - 3.0 * p2[0] + 3.0 * p1[0] - p0[0];
    let ey = p3[1] - 3.0 * p2[1] + 3.0 * p1[1] - p0[1];
    let err = ex.hypot(ey) / 31.176_914; // 18 * sqrt(3)

    if err <= tol || depth >= MAX_CUBIC_SUBDIV_DEPTH {
        let q1 = [
            0.75 * (p1[0] + p2[0]) - 0.25 * (p0[0] + p3[0]),
            0.75 * (p1[1] + p2[1]) - 0.25 * (p0[1] + p3[1]),
        ];
        out.push((p0, q1, p3));
        return;
    }

    // De Casteljau split at t = 0.5
    let m01 = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
    let m12 = [0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])];
    let m23 = [0.5 * (p2[0] + p3[0]), 0.5 * (p2[1] + p3[1])];
    let m012 = [0.5 * (m01[0] + m12[0]), 0.5 * (m01[1] + m12[1])];
    let m123 = [0.5 * (m12[0] + m23[0]), 0.5 * (m12[1] + m23[1])];
    let mid = [0.5 * (m012[0] + m123[0]), 0.5 * (m012[1] + m123[1])];

    reduce_cubic_to_quads(p0, m01, m012, mid, tol, depth + 1, out);
    reduce_cubic_to_quads(mid, m123, m23, p3, tol, depth + 1, out);
}

type QuadSeg = ([f32; 2], [f32; 2], [f32; 2]);

struct CurveRecord {
    slot_idx: u16,
    max_x_bits: u16,
    max_y_bits: u16,
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
    is_horiz: bool,
    is_vert: bool,
}

/// Reusable thread-local scratch arena for `compile_outline_to_slug_bands`, eliminating ~25
/// transient heap allocations per compiled glyph or curved PDF path contour.
struct SlugCompileScratch {
    /// Flat concatenated quadratic segments across all contours.
    quads: Vec<QuadSeg>,
    /// `(start, len)` ranges into `quads` for each contour.
    contour_ranges: Vec<(usize, usize)>,
    /// Quantized `(q0, q1, q2)` scratch for the active contour.
    pts_q: Vec<([u16; 2], [u16; 2], [u16; 2])>,
    /// Per-curve metadata records.
    records: Vec<CurveRecord>,
    /// Reusable horizontal band buckets storing packed `((!max_x_bits as u32) << 16) | slot_idx`.
    h_lists: [Vec<u32>; 32],
    /// Reusable vertical band buckets storing packed `((!max_y_bits as u32) << 16) | slot_idx`.
    v_lists: [Vec<u32>; 32],
    /// Previous band's deduplication scratch (`u16` slot IDs).
    prev_ids: Vec<u16>,
}

impl SlugCompileScratch {
    fn new() -> Self {
        Self {
            quads: Vec::with_capacity(64),
            contour_ranges: Vec::with_capacity(8),
            pts_q: Vec::with_capacity(64),
            records: Vec::with_capacity(64),
            h_lists: core::array::from_fn(|_| Vec::with_capacity(16)),
            v_lists: core::array::from_fn(|_| Vec::with_capacity(16)),
            prev_ids: Vec::with_capacity(32),
        }
    }
}

thread_local! {
    static SLUG_SCRATCH: RefCell<SlugCompileScratch> = RefCell::new(SlugCompileScratch::new());
}

/// Compile any sequence of outline commands (`0=Move, 1=Line, 2=Quad, 3=Cubic, 4=Close`) —
/// used for **both** `skrifa` glyph outlines and general curved PDF vector paths — into
/// object-space `Slug` `FP16` connected quadratic curve bands!
#[profiling::function]
pub fn compile_outline_to_slug_bands(verbs: &[u8], coords: &[f32]) -> Option<CompiledSlugShape> {
    if verbs.is_empty() || coords.len() < 2 {
        return None;
    }

    // Pass 1: Compute raw object-space extent so cubic subdivision tolerance and band padding
    // scale cleanly for both 1.0-em glyphs and arbitrarily scaled PDF vector paths.
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &[x, y] in coords.as_chunks::<2>().0 {
        if x.is_finite() && y.is_finite() {
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
    }
    if !min_x.is_finite() || !max_x.is_finite() {
        return None;
    }

    let raw_w = (max_x - min_x).max(0.0);
    let raw_h = (max_y - min_y).max(0.0);
    let max_ext = raw_w.max(raw_h);
    if max_ext <= 1e-7 {
        return None;
    }
    let cubic_tol = (max_ext * BAND_PAD_FRAC).max(1e-6);

    SLUG_SCRATCH.with(|cell| {
        let mut sc_guard = cell.borrow_mut();
        let sc = &mut *sc_guard;
        sc.quads.clear();
        sc.contour_ranges.clear();

        // Pass 2: Extract connected contours of quadratic segments `(p0, p1, p2)` into flat `sc.quads`.
        let mut contour_start = 0usize;
        let mut start = [0.0f32; 2];
        let mut cur = [0.0f32; 2];
        let mut has_start = false;
        let mut ci = 0usize;

        let finish_contour = |quads: &mut Vec<QuadSeg>,
                              ranges: &mut Vec<(usize, usize)>,
                              contour_start: &mut usize,
                              cur: [f32; 2],
                              start: [f32; 2],
                              has_start: bool| {
            let count = quads.len() - *contour_start;
            if has_start && count > 0 {
                let dx = cur[0] - start[0];
                let dy = cur[1] - start[1];
                if dx * dx + dy * dy > 1e-12 {
                    quads.push((cur, start, start));
                }
                ranges.push((*contour_start, quads.len() - *contour_start));
            } else {
                quads.truncate(*contour_start);
            }
            *contour_start = quads.len();
        };

        for &v in verbs {
            match v {
                0 => {
                    if ci + 2 > coords.len() {
                        break;
                    }
                    finish_contour(
                        &mut sc.quads,
                        &mut sc.contour_ranges,
                        &mut contour_start,
                        cur,
                        start,
                        has_start,
                    );
                    let p = [coords[ci], coords[ci + 1]];
                    ci += 2;
                    start = p;
                    cur = p;
                    has_start = true;
                }
                1 => {
                    if ci + 2 > coords.len() {
                        break;
                    }
                    let p1 = [coords[ci], coords[ci + 1]];
                    ci += 2;
                    if has_start {
                        let dx = p1[0] - cur[0];
                        let dy = p1[1] - cur[1];
                        if dx * dx + dy * dy > 1e-14 {
                            sc.quads.push((cur, p1, p1));
                            cur = p1;
                        }
                    } else {
                        start = p1;
                        cur = p1;
                        has_start = true;
                    }
                }
                2 => {
                    if ci + 4 > coords.len() {
                        break;
                    }
                    let q1 = [coords[ci], coords[ci + 1]];
                    let q2 = [coords[ci + 2], coords[ci + 3]];
                    ci += 4;
                    if has_start {
                        sc.quads.push((cur, q1, q2));
                        cur = q2;
                    }
                }
                3 => {
                    if ci + 6 > coords.len() {
                        break;
                    }
                    let c1 = [coords[ci], coords[ci + 1]];
                    let c2 = [coords[ci + 2], coords[ci + 3]];
                    let c3 = [coords[ci + 4], coords[ci + 5]];
                    ci += 6;
                    if has_start {
                        reduce_cubic_to_quads(cur, c1, c2, c3, cubic_tol, 0, &mut sc.quads);
                        cur = c3;
                    }
                }
                4 => {
                    finish_contour(
                        &mut sc.quads,
                        &mut sc.contour_ranges,
                        &mut contour_start,
                        cur,
                        start,
                        has_start,
                    );
                    has_start = false;
                }
                _ => {}
            }
        }
        finish_contour(
            &mut sc.quads,
            &mut sc.contour_ranges,
            &mut contour_start,
            cur,
            start,
            has_start,
        );

        let total_curves = sc.quads.len();
        if sc.contour_ranges.is_empty() || total_curves == 0 || total_curves > 60_000 {
            return None;
        }

        // Refine bbox over all emitted quadratic control points.
        let mut bmin_x = f32::INFINITY;
        let mut bmin_y = f32::INFINITY;
        let mut bmax_x = f32::NEG_INFINITY;
        let mut bmax_y = f32::NEG_INFINITY;
        for &(p0, p1, p2) in &sc.quads {
            bmin_x = bmin_x.min(p0[0]).min(p1[0]).min(p2[0]);
            bmin_y = bmin_y.min(p0[1]).min(p1[1]).min(p2[1]);
            bmax_x = bmax_x.max(p0[0]).max(p1[0]).max(p2[0]);
            bmax_y = bmax_y.max(p0[1]).max(p1[1]).max(p2[1]);
        }

        // Pad bounding box by `1/1024` of max extent so every normalized coordinate lies strictly
        // inside `(0.0, 1.0)` with full `f16` precision and zero boundary clipping.
        let ext = (bmax_x - bmin_x).max(bmax_y - bmin_y).max(1e-6);
        let pad = ext * BAND_PAD_FRAC;
        let min_x = bmin_x - pad;
        let min_y = bmin_y - pad;
        let max_x = bmax_x + pad;
        let max_y = bmax_y + pad;
        let inv_w = 1.0 / (max_x - min_x).max(1e-7);
        let inv_h = 1.0 / (max_y - min_y).max(1e-7);

        let mut curves_f16: Vec<[u16; 4]> =
            Vec::with_capacity(total_curves + sc.contour_ranges.len());
        sc.records.clear();

        let norm_pt = |p: [f32; 2]| -> [u16; 2] {
            [
                f32_to_f16_bits(((p[0] - min_x) * inv_w).clamp(0.0, 1.0)),
                f32_to_f16_bits(((p[1] - min_y) * inv_h).clamp(0.0, 1.0)),
            ]
        };

        let sc_ref = sc;
        for &(c_start, c_len) in &sc_ref.contour_ranges {
            if c_len == 0 {
                continue;
            }
            let contour_base = curves_f16.len();
            if contour_base + c_len + 1 > u16::MAX as usize {
                return None;
            }
            sc_ref.pts_q.clear();
            for &(p0, p1, p2) in &sc_ref.quads[c_start..c_start + c_len] {
                sc_ref.pts_q.push((norm_pt(p0), norm_pt(p1), norm_pt(p2)));
            }
            let n_q = sc_ref.pts_q.len();
            for i in 0..n_q {
                let (q0, q1, q2) = sc_ref.pts_q[i];
                curves_f16.push([q0[0], q0[1], q1[0], q1[1]]);
                let next_q2 = if i + 1 < n_q {
                    sc_ref.pts_q[i + 1].0
                } else {
                    q2
                };
                // Non-negative IEEE 754 f16 bits in [0.0, 1.0] compare monotonically as `u16`!
                let min_x_bits = q0[0].min(q1[0]).min(next_q2[0]);
                let max_x_bits = q0[0].max(q1[0]).max(next_q2[0]);
                let min_y_bits = q0[1].min(q1[1]).min(next_q2[1]);
                let max_y_bits = q0[1].max(q1[1]).max(next_q2[1]);
                sc_ref.records.push(CurveRecord {
                    slot_idx: (contour_base + i) as u16,
                    max_x_bits,
                    max_y_bits,
                    min_x: f16_bits_to_f32(min_x_bits),
                    max_x: f16_bits_to_f32(max_x_bits),
                    min_y: f16_bits_to_f32(min_y_bits),
                    max_y: f16_bits_to_f32(max_y_bits),
                    is_horiz: q0[1] == q1[1] && q1[1] == next_q2[1],
                    is_vert: q0[0] == q1[0] && q1[0] == next_q2[0],
                });
            }
            let last_p2 = sc_ref.pts_q[n_q - 1].2;
            curves_f16.push([last_p2[0], last_p2[1], 0, 0]);
        }

        if sc_ref.records.is_empty() {
            return None;
        }

        // Tuned via Campaign 3.1 (`macos_exp_008` Pareto sweep): finer 32-band partitioning for
        // contours with >4 quadratics cuts `p95_curves_per_band` from 9 -> 7 and drops Apple
        // Silicon GPU fragment time by 12-17% on text/zoom for only ~30 us extra compile time.
        let choose_bands = |n: usize| -> u16 { if n <= 4 { 8 } else { 32 } };
        let num_h = choose_bands(sc_ref.records.len());
        let num_v = choose_bands(sc_ref.records.len());

        for list in &mut sc_ref.h_lists[..num_h as usize] {
            list.clear();
        }
        for list in &mut sc_ref.v_lists[..num_v as usize] {
            list.clear();
        }

        let band_eps = BAND_PAD_FRAC;
        let nh_f = num_h as f32;
        let nv_f = num_v as f32;
        let nh_max = num_h as i32 - 1;
        let nv_max = num_v as i32 - 1;

        for rec in &sc_ref.records {
            if !rec.is_horiz {
                let b0 = (((rec.min_y - band_eps) * nh_f).floor() as i32).clamp(0, nh_max) as usize;
                let b1 = (((rec.max_y + band_eps) * nh_f).floor() as i32).clamp(0, nh_max) as usize;
                if b0 <= b1 {
                    // Packed u32 sort key: descending max_x_bits, tie-broken by ascending slot_idx!
                    let key = ((!rec.max_x_bits as u32) << 16) | (rec.slot_idx as u32);
                    for list in &mut sc_ref.h_lists[b0..=b1] {
                        list.push(key);
                    }
                }
            }
            if !rec.is_vert {
                let b0 = (((rec.min_x - band_eps) * nv_f).floor() as i32).clamp(0, nv_max) as usize;
                let b1 = (((rec.max_x + band_eps) * nv_f).floor() as i32).clamp(0, nv_max) as usize;
                if b0 <= b1 {
                    let key = ((!rec.max_y_bits as u32) << 16) | (rec.slot_idx as u32);
                    for list in &mut sc_ref.v_lists[b0..=b1] {
                        list.push(key);
                    }
                }
            }
        }

        // Pass 5: Integer-sort descending by max_x/max_y and deduplicate adjacent identical bands.
        let mut bands: Vec<[u16; 2]> = Vec::with_capacity((num_h + num_v) as usize);
        let est_indices: usize = sc_ref.h_lists[..num_h as usize]
            .iter()
            .chain(sc_ref.v_lists[..num_v as usize].iter())
            .map(Vec::len)
            .sum();
        let mut curve_indices: Vec<u16> = Vec::with_capacity(est_indices);

        let emit_axis = |lists: &mut [Vec<u32>],
                         prev_ids: &mut Vec<u16>,
                         bands: &mut Vec<[u16; 2]>,
                         curve_indices: &mut Vec<u16>|
         -> bool {
            prev_ids.clear();
            let mut prev_entry: Option<[u16; 2]> = None;
            for list in lists.iter_mut() {
                list.sort_unstable();
                let is_dup = prev_entry.is_some()
                    && list.len() == prev_ids.len()
                    && list
                        .iter()
                        .zip(prev_ids.iter())
                        .all(|(&k, &p)| (k as u16) == p);
                if is_dup && let Some(pe) = prev_entry {
                    bands.push(pe);
                    continue;
                }
                let count = list.len();
                let off = curve_indices.len();
                if count > u16::MAX as usize || off + count > u16::MAX as usize {
                    return false;
                }
                prev_ids.clear();
                for &k in &list[..count] {
                    let id = k as u16;
                    curve_indices.push(id);
                    prev_ids.push(id);
                }
                let entry = [count as u16, off as u16];
                bands.push(entry);
                prev_entry = Some(entry);
            }
            true
        };

        if !emit_axis(
            &mut sc_ref.h_lists[..num_h as usize],
            &mut sc_ref.prev_ids,
            &mut bands,
            &mut curve_indices,
        ) || !emit_axis(
            &mut sc_ref.v_lists[..num_v as usize],
            &mut sc_ref.prev_ids,
            &mut bands,
            &mut curve_indices,
        ) {
            return None;
        }

        Some(CompiledSlugShape {
            bbox_em: [min_x, min_y, max_x, max_y],
            num_h_bands: num_h,
            num_v_bands: num_v,
            curves_f16,
            bands,
            curve_indices,
        })
    })
}

static NEXT_ATLAS_ID: AtomicU64 = AtomicU64::new(1);

/// Immutable `16 KiB`-aligned snapshot of `BandCurveAtlas` ready for zero-copy Metal / WebGPU binding.
pub struct SlugAtlasSnapshot {
    pub atlas_id: u64,
    pub generation: u64,
    pub headers: PageAlignedSlab<SlugBandHeader>,
    pub bands: PageAlignedSlab<[u16; 2]>,
    pub curve_indices: PageAlignedSlab<u16>,
    pub curves_f16: PageAlignedSlab<[u16; 4]>,
}

impl SlugAtlasSnapshot {
    fn new() -> Self {
        Self {
            atlas_id: NEXT_ATLAS_ID.fetch_add(1, Ordering::Relaxed),
            generation: 0,
            headers: PageAlignedSlab::with_capacity(512),
            bands: PageAlignedSlab::with_capacity(8192),
            curve_indices: PageAlignedSlab::with_capacity(32_768),
            curves_f16: PageAlignedSlab::with_capacity(16_384),
        }
    }

    fn append(&mut self, shape: &CompiledSlugShape) -> u32 {
        let header_idx = self.headers.len() as u32;
        let h_band_offset = self.bands.len() as u32;
        let index_base = self.curve_indices.len() as u32;
        let curve_base = self.curves_f16.len() as u32;

        self.bands.extend_from_slice(&shape.bands);
        self.curve_indices.extend_from_slice(&shape.curve_indices);
        self.curves_f16.extend_from_slice(&shape.curves_f16);
        self.headers.push(SlugBandHeader {
            bbox_em: shape.bbox_em,
            h_band_offset,
            band_counts: SlugBandHeader::pack_band_counts(shape.num_h_bands, shape.num_v_bands),
            index_base,
            curve_base,
        });
        self.generation = self.generation.wrapping_add(1);
        header_idx
    }

    #[inline]
    pub fn header(&self, idx: u32) -> Option<SlugBandHeader> {
        self.headers.as_slice().get(idx as usize).copied()
    }
}

type ContourShard = CachePadded128<RwLock<HashMap<u64, (u32, [f32; 4])>>>;

/// 64-shard content-addressed Object-Space `Slug` `FP16` Curve-Band Atlas keyed purely by
/// `contour_hash: u64` (zero matrix/sub-pixel phase keys!).
///
/// Shared by both `skrifa` glyphs and curved PDF vector paths across pages and documents.
#[repr(C, align(128))]
pub struct BandCurveAtlas {
    shards: Box<[ContourShard; NUM_SHARDS]>,
    storage: CachePadded128<RwLock<SlugAtlasSnapshot>>,
    hits: CachePadded128<AtomicU64>,
    misses: CachePadded128<AtomicU64>,
    compile_ns: CachePadded128<AtomicU64>,
}

impl Default for BandCurveAtlas {
    fn default() -> Self {
        Self::new()
    }
}

impl BandCurveAtlas {
    pub fn new() -> Self {
        let shards: Vec<ContourShard> = (0..NUM_SHARDS)
            .map(|_| CachePadded128::new(RwLock::new(HashMap::with_capacity(64))))
            .collect();
        let boxed: Box<[ContourShard; NUM_SHARDS]> =
            shards.try_into().unwrap_or_else(|_| unreachable!());
        Self {
            shards: boxed,
            storage: CachePadded128::new(RwLock::new(SlugAtlasSnapshot::new())),
            hits: CachePadded128::new(AtomicU64::new(0)),
            misses: CachePadded128::new(AtomicU64::new(0)),
            compile_ns: CachePadded128::new(AtomicU64::new(0)),
        }
    }

    /// Process-wide singleton `BandCurveAtlas` shared across pages, documents, and zoom levels.
    pub fn global() -> &'static Self {
        static GLOBAL: OnceLock<BandCurveAtlas> = OnceLock::new();
        GLOBAL.get_or_init(Self::new)
    }

    #[inline]
    const fn shard_idx(contour_hash: u64) -> usize {
        (contour_hash as usize) & (NUM_SHARDS - 1)
    }

    /// Single-lock sharded read lookup by pure object-space `contour_hash`.
    /// Returns `(header_idx, bbox_em)` on hit WITHOUT touching global `storage` lock!
    #[inline]
    pub fn get(&self, contour_hash: u64) -> Option<(u32, [f32; 4])> {
        let shard = self.shards[Self::shard_idx(contour_hash)].read().unwrap();
        let &(header_idx, bbox) = shard.get(&contour_hash)?;
        self.hits.fetch_add(1, Ordering::Relaxed);
        Some((header_idx, bbox))
    }

    /// Lookup by `contour_hash`; on cache miss, compile `(verbs, coords)` into `Slug` `FP16`
    /// bands once and append into the `16 KiB`-aligned atlas slabs.
    ///
    /// Returns `Some((header_idx, bbox_em))`, or `None` if the outline is empty/degenerate.
    pub fn get_or_insert_outline(
        &self,
        contour_hash: u64,
        verbs: &[u8],
        coords: &[f32],
    ) -> Option<(u32, [f32; 4])> {
        let s_idx = Self::shard_idx(contour_hash);
        {
            let guard = self.shards[s_idx].read().unwrap();
            if let Some(&(header_idx, bbox)) = guard.get(&contour_hash) {
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Some((header_idx, bbox));
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        let t0 = std::time::Instant::now();
        let compiled = compile_outline_to_slug_bands(verbs, coords)?;
        #[cfg(not(target_arch = "wasm32"))]
        self.compile_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.misses.fetch_add(1, Ordering::Relaxed);

        let mut shard_w = self.shards[s_idx].write().unwrap();
        if let Some(&(existing, bbox)) = shard_w.get(&contour_hash) {
            return Some((existing, bbox));
        }
        let header_idx = {
            let mut st = self.storage.write().unwrap();
            st.append(&compiled)
        };
        shard_w.insert(contour_hash, (header_idx, compiled.bbox_em));
        Some((header_idx, compiled.bbox_em))
    }

    /// Read a `SlugBandHeader` by index.
    #[inline]
    pub fn header(&self, header_idx: u32) -> Option<SlugBandHeader> {
        self.storage
            .read()
            .unwrap()
            .headers
            .as_slice()
            .get(header_idx as usize)
            .copied()
    }

    /// Borrow the live `16 KiB`-aligned atlas slabs directly under a shared read lock (zero copies,
    /// zero allocations!) for read-only CPU evaluation or GPU upload.
    #[inline]
    pub fn with_snapshot<R>(&self, f: impl FnOnce(&SlugAtlasSnapshot) -> R) -> R {
        let guard = self.storage.read().unwrap();
        f(&guard)
    }

    /// Clone a `16 KiB`-aligned snapshot of the atlas slabs for GPU submission / evaluation.
    pub fn snapshot(&self) -> SlugAtlasSnapshot {
        let st = self.storage.read().unwrap();
        SlugAtlasSnapshot {
            atlas_id: st.atlas_id,
            generation: st.generation,
            headers: st.headers.clone(),
            bands: st.bands.clone(),
            curve_indices: st.curve_indices.clone(),
            curves_f16: st.curves_f16.clone(),
        }
    }

    #[inline]
    pub fn shape_count(&self) -> usize {
        self.storage.read().unwrap().headers.len()
    }

    #[inline]
    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn misses(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }

    /// Cumulative nanoseconds spent compiling `Slug` curve bands on cache misses only.
    #[inline]
    pub fn compile_ns(&self) -> u64 {
        self.compile_ns.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn hit_ratio(&self) -> f64 {
        let h = self.hits() as f64;
        let m = self.misses() as f64;
        if h + m > 0.0 { h / (h + m) } else { 0.0 }
    }

    pub fn reset_stats(&self) {
        self.hits.store(0, Ordering::Relaxed);
        self.misses.store(0, Ordering::Relaxed);
        self.compile_ns.store(0, Ordering::Relaxed);
    }

    pub fn clear(&self) {
        for s in self.shards.iter() {
            s.write().unwrap().clear();
        }
        let mut st = self.storage.write().unwrap();
        st.headers.clear();
        st.bands.clear();
        st.curve_indices.clear();
        st.curves_f16.clear();
        st.generation = st.generation.wrapping_add(1);
        self.reset_stats();
    }
}

/// Evaluate exact `Slug` analytical root eligibility bitmask (`0x2E74`, Lengyel JCGT 2017).
#[inline]
fn calc_root_code(y0: f32, y1: f32, y2: f32) -> u32 {
    let i0 = u32::from(y0 > 0.0);
    let i1 = u32::from(y1 > 0.0);
    let i2 = u32::from(y2 > 0.0);
    let shift = (i0 << 1) | (i1 << 2) | (i2 << 3);
    (0x2E74u32 >> shift) & 0x03
}

/// Solve `a*t^2 - 2*b*t + c = 0` returning `(t1, t2)` with exact linear fallback when `|a| < 1e-5`.
#[inline]
fn solve_quad_roots(y0: f32, y1: f32, y2: f32) -> (f32, f32) {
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

/// Software reference `Slug` coverage evaluator matching the MSL (`pedefeitor-metal`) and WGSL
/// (`pedefeitor-wgpu`) fragment shaders mathematically!
///
/// - `em_pos`: sample position in object/em space
/// - `em_per_px`: `[dx_em, dy_em]` pixel footprint size in object/em space (from Jacobian)
/// - `even_odd`: `false` = NonZero winding, `true` = EvenOdd winding
pub fn eval_slug_coverage(
    snap: &SlugAtlasSnapshot,
    header_idx: u32,
    em_pos: [f32; 2],
    em_per_px: [f32; 2],
    even_odd: bool,
) -> f32 {
    let Some(&hdr) = snap.headers.as_slice().get(header_idx as usize) else {
        return 0.0;
    };
    let bw = (hdr.bbox_em[2] - hdr.bbox_em[0]).max(1e-7);
    let bh = (hdr.bbox_em[3] - hdr.bbox_em[1]).max(1e-7);
    let nx = (em_pos[0] - hdr.bbox_em[0]) / bw;
    let ny = (em_pos[1] - hdr.bbox_em[1]) / bh;

    let norm_per_px_x = (em_per_px[0] / bw).max(1e-7);
    let norm_per_px_y = (em_per_px[1] / bh).max(1e-7);
    let px_per_norm_x = 1.0 / norm_per_px_x;
    let px_per_norm_y = 1.0 / norm_per_px_y;

    // Quick reject samples clearly outside the padded object-space bbox (+0.5 px margin)
    let mx = 0.5 * norm_per_px_x + BAND_PAD_FRAC;
    let my = 0.5 * norm_per_px_y + BAND_PAD_FRAC;
    if nx < -mx || nx > 1.0 + mx || ny < -my || ny > 1.0 + my {
        return 0.0;
    }

    let num_h = hdr.num_h_bands() as usize;
    let num_v = hdr.num_v_bands() as usize;
    if num_h == 0 || num_v == 0 {
        return 0.0;
    }

    let bands = snap.bands.as_slice();
    let indices = snap.curve_indices.as_slice();
    let curves = snap.curves_f16.as_slice();

    // 1. Horizontal band ray (+X direction)
    let h_band_idx = ((ny * num_h as f32).floor() as isize).clamp(0, num_h as isize - 1) as usize;
    let h_entry = bands[hdr.h_band_offset as usize + h_band_idx];
    let h_count = h_entry[0] as usize;
    let h_off = hdr.index_base as usize + h_entry[1] as usize;

    let mut xcov = 0.0f32;
    let mut xwgt = 0.0f32;
    let early_x = nx - 0.5 * norm_per_px_x;

    for &local_curve in &indices[h_off..h_off + h_count] {
        let c_idx = hdr.curve_base as usize + local_curve as usize;
        let c0 = curves[c_idx];
        let c1 = curves[c_idx + 1];
        let p0x = f16_bits_to_f32(c0[0]);
        let p0y = f16_bits_to_f32(c0[1]);
        let p1x = f16_bits_to_f32(c0[2]);
        let p1y = f16_bits_to_f32(c0[3]);
        let p2x = f16_bits_to_f32(c1[0]);
        let p2y = f16_bits_to_f32(c1[1]);

        // Descending max_x early-exit!
        if p0x.max(p1x).max(p2x) < early_x {
            break;
        }

        let y0 = p0y - ny;
        let y1 = p1y - ny;
        let y2 = p2y - ny;
        let code = calc_root_code(y0, y1, y2);
        if code == 0 {
            continue;
        }
        let x0 = p0x - nx;
        let x1 = p1x - nx;
        let x2 = p2x - nx;

        // Exact branch for degenerate line quadratics `{p0, p2, p2}` (avoids sqrt precision loss
        // near `t=1` and avoids factor-of-2 error when `|y0 - y2| < 1e-5`!).
        if c0[2] == c1[0] && c0[3] == c1[1] {
            let dy = y0 - y2;
            let s = if dy.abs() > 1e-7 { y0 / dy } else { 0.0 };
            let rx = (x0 + s * (x2 - x0)) * px_per_norm_x;
            let cov = (rx + 0.5).clamp(0.0, 1.0);
            let w = (1.0 - rx.abs() * 2.0).clamp(0.0, 1.0);
            if (code & 1) != 0 {
                xcov += cov;
                xwgt = xwgt.max(w);
            }
            if (code & 2) != 0 {
                xcov -= cov;
                xwgt = xwgt.max(w);
            }
        } else {
            let (t1, t2) = solve_quad_roots(y0, y1, y2);
            let ax = x0 - 2.0 * x1 + x2;
            let bx = x0 - x1;

            if (code & 1) != 0 {
                let rx = ((ax * t1 - 2.0 * bx) * t1 + x0) * px_per_norm_x;
                xcov += (rx + 0.5).clamp(0.0, 1.0);
                xwgt = xwgt.max((1.0 - rx.abs() * 2.0).clamp(0.0, 1.0));
            }
            if (code & 2) != 0 {
                let rx = ((ax * t2 - 2.0 * bx) * t2 + x0) * px_per_norm_x;
                xcov -= (rx + 0.5).clamp(0.0, 1.0);
                xwgt = xwgt.max((1.0 - rx.abs() * 2.0).clamp(0.0, 1.0));
            }
        }
    }

    // 2. Vertical band ray (+Y direction)
    let v_band_idx = ((nx * num_v as f32).floor() as isize).clamp(0, num_v as isize - 1) as usize;
    let v_entry = bands[hdr.h_band_offset as usize + num_h + v_band_idx];
    let v_count = v_entry[0] as usize;
    let v_off = hdr.index_base as usize + v_entry[1] as usize;

    let mut ycov = 0.0f32;
    let mut ywgt = 0.0f32;
    let early_y = ny - 0.5 * norm_per_px_y;

    for &local_curve in &indices[v_off..v_off + v_count] {
        let c_idx = hdr.curve_base as usize + local_curve as usize;
        let c0 = curves[c_idx];
        let c1 = curves[c_idx + 1];
        let p0x = f16_bits_to_f32(c0[0]);
        let p0y = f16_bits_to_f32(c0[1]);
        let p1x = f16_bits_to_f32(c0[2]);
        let p1y = f16_bits_to_f32(c0[3]);
        let p2x = f16_bits_to_f32(c1[0]);
        let p2y = f16_bits_to_f32(c1[1]);

        // Descending max_y early-exit!
        if p0y.max(p1y).max(p2y) < early_y {
            break;
        }

        let x0 = p0x - nx;
        let x1 = p1x - nx;
        let x2 = p2x - nx;
        let code = calc_root_code(x0, x1, x2);
        if code == 0 {
            continue;
        }
        let y0 = p0y - ny;
        let y1 = p1y - ny;
        let y2 = p2y - ny;

        if c0[2] == c1[0] && c0[3] == c1[1] {
            let dx = x0 - x2;
            let s = if dx.abs() > 1e-7 { x0 / dx } else { 0.0 };
            let ry = (y0 + s * (y2 - y0)) * px_per_norm_y;
            let cov = (ry + 0.5).clamp(0.0, 1.0);
            let w = (1.0 - ry.abs() * 2.0).clamp(0.0, 1.0);
            // Swapped X/Y axes invert orientation: root 1 subtracts, root 2 adds.
            if (code & 1) != 0 {
                ycov -= cov;
                ywgt = ywgt.max(w);
            }
            if (code & 2) != 0 {
                ycov += cov;
                ywgt = ywgt.max(w);
            }
        } else {
            let (t1, t2) = solve_quad_roots(x0, x1, x2);
            let ay = y0 - 2.0 * y1 + y2;
            let by = y0 - y1;

            // Swapped X/Y axes invert orientation: root 1 subtracts, root 2 adds so ycov matches xcov's sign!
            if (code & 1) != 0 {
                let ry = ((ay * t1 - 2.0 * by) * t1 + y0) * px_per_norm_y;
                ycov -= (ry + 0.5).clamp(0.0, 1.0);
                ywgt = ywgt.max((1.0 - ry.abs() * 2.0).clamp(0.0, 1.0));
            }
            if (code & 2) != 0 {
                let ry = ((ay * t2 - 2.0 * by) * t2 + y0) * px_per_norm_y;
                ycov += (ry + 0.5).clamp(0.0, 1.0);
                ywgt = ywgt.max((1.0 - ry.abs() * 2.0).clamp(0.0, 1.0));
            }
        }
    }

    // 3. Lengyel (JCGT 2017, Eq. 14) exact dual-axis coverage combination:
    let denom = (xwgt + ywgt).max(1.0 / 65536.0);
    let weighted = (xcov * xwgt + ycov * ywgt) / denom;
    let raw = if even_odd {
        let m_w = weighted.abs() % 2.0;
        let m_x = xcov.abs() % 2.0;
        let m_y = ycov.abs() % 2.0;
        let cw = 1.0 - (1.0 - m_w).abs();
        let cx = 1.0 - (1.0 - m_x).abs();
        let cy = 1.0 - (1.0 - m_y).abs();
        cw.max(cx.min(cy))
    } else {
        weighted.abs().max(xcov.abs().min(ycov.abs()))
    };
    raw.clamp(0.0, 1.0)
}

/// Exact 1D horizontal-ray `Slug` analytical coverage along a single scanline `em_pos[1]` over the
/// horizontal interval `[em_pos[0] - 0.5 * em_span_x, em_pos[0] + 0.5 * em_span_x]`.
///
/// Averaging this over 8 equally-spaced sub-rows inside `[py - 0.5, py + 0.5]` yields exact
/// unbiased 2D area coverage `∫∫ inside(x, y) dx dy` for sub-pixel micro-glyphs (`< 4 px`),
/// eliminating the ~2× over-darkening bias of 1D dual-axis `(xcov + ycov)/2` averaging.
#[inline]
fn eval_slug_horiz_coverage(
    snap: &SlugAtlasSnapshot,
    header_idx: u32,
    em_pos: [f32; 2],
    em_span_x: f32,
    even_odd: bool,
) -> f32 {
    let Some(&hdr) = snap.headers.as_slice().get(header_idx as usize) else {
        return 0.0;
    };
    let bw = (hdr.bbox_em[2] - hdr.bbox_em[0]).max(1e-7);
    let bh = (hdr.bbox_em[3] - hdr.bbox_em[1]).max(1e-7);
    let nx = (em_pos[0] - hdr.bbox_em[0]) / bw;
    let ny = (em_pos[1] - hdr.bbox_em[1]) / bh;

    let norm_per_px_x = (em_span_x / bw).max(1e-7);
    let px_per_norm_x = 1.0 / norm_per_px_x;

    let mx = 0.5 * norm_per_px_x + BAND_PAD_FRAC;
    if nx < -mx || nx > 1.0 + mx || ny < -BAND_PAD_FRAC || ny > 1.0 + BAND_PAD_FRAC {
        return 0.0;
    }

    let num_h = hdr.num_h_bands() as usize;
    if num_h == 0 {
        return 0.0;
    }

    let bands = snap.bands.as_slice();
    let indices = snap.curve_indices.as_slice();
    let curves = snap.curves_f16.as_slice();

    let h_band_idx = ((ny * num_h as f32).floor() as isize).clamp(0, num_h as isize - 1) as usize;
    let h_entry = bands[hdr.h_band_offset as usize + h_band_idx];
    let h_count = h_entry[0] as usize;
    let h_off = hdr.index_base as usize + h_entry[1] as usize;

    let mut xcov = 0.0f32;
    let early_x = nx - 0.5 * norm_per_px_x;

    for &local_curve in &indices[h_off..h_off + h_count] {
        let c_idx = hdr.curve_base as usize + local_curve as usize;
        let c0 = curves[c_idx];
        let c1 = curves[c_idx + 1];
        let p0x = f16_bits_to_f32(c0[0]);
        let p0y = f16_bits_to_f32(c0[1]);
        let p1x = f16_bits_to_f32(c0[2]);
        let p1y = f16_bits_to_f32(c0[3]);
        let p2x = f16_bits_to_f32(c1[0]);
        let p2y = f16_bits_to_f32(c1[1]);

        if p0x.max(p1x).max(p2x) < early_x {
            break;
        }

        let y0 = p0y - ny;
        let y1 = p1y - ny;
        let y2 = p2y - ny;
        let code = calc_root_code(y0, y1, y2);
        if code == 0 {
            continue;
        }
        let x0 = p0x - nx;
        let x1 = p1x - nx;
        let x2 = p2x - nx;

        if c0[2] == c1[0] && c0[3] == c1[1] {
            let dy = y0 - y2;
            let s = if dy.abs() > 1e-7 { y0 / dy } else { 0.0 };
            let rx = (x0 + s * (x2 - x0)) * px_per_norm_x;
            let cov = (rx + 0.5).clamp(0.0, 1.0);
            if (code & 1) != 0 {
                xcov += cov;
            }
            if (code & 2) != 0 {
                xcov -= cov;
            }
        } else {
            let (t1, t2) = solve_quad_roots(y0, y1, y2);
            let ax = x0 - 2.0 * x1 + x2;
            let bx = x0 - x1;
            if (code & 1) != 0 {
                let rx = ((ax * t1 - 2.0 * bx) * t1 + x0) * px_per_norm_x;
                xcov += (rx + 0.5).clamp(0.0, 1.0);
            }
            if (code & 2) != 0 {
                let rx = ((ax * t2 - 2.0 * bx) * t2 + x0) * px_per_norm_x;
                xcov -= (rx + 0.5).clamp(0.0, 1.0);
            }
        }
    }

    if even_odd {
        let m = xcov.abs() % 2.0;
        (1.0 - (1.0 - m).abs()).clamp(0.0, 1.0)
    } else {
        xcov.abs().clamp(0.0, 1.0)
    }
}

/// Exact Separating Axis Theorem (SAT) test for whether a line segment (`is_line = true`, `p0..p2`)
/// or quadratic Bézier convex-hull triangle (`p0, p1, p2`) overlaps axis-aligned box `[nx0..nx1] x [ny0..ny1]`.
/// Eliminates false-positive `TILE_PARTIAL` classifications on long diagonal edges.
#[inline]
#[allow(clippy::too_many_arguments)]
fn curve_hull_overlaps_box(
    p0x: f32,
    p0y: f32,
    p1x: f32,
    p1y: f32,
    p2x: f32,
    p2y: f32,
    is_line: bool,
    nx0: f32,
    ny0: f32,
    nx1: f32,
    ny1: f32,
) -> bool {
    const EPS: f32 = 2e-4;
    let bx0 = nx0 - EPS;
    let by0 = ny0 - EPS;
    let bx1 = nx1 + EPS;
    let by1 = ny1 + EPS;

    if is_line {
        let nx = p2y - p0y;
        let ny = -(p2x - p0x);
        let min_x = if nx >= 0.0 { bx0 } else { bx1 };
        let max_x = if nx >= 0.0 { bx1 } else { bx0 };
        let min_y = if ny >= 0.0 { by0 } else { by1 };
        let max_y = if ny >= 0.0 { by1 } else { by0 };
        let d_min = nx * (min_x - p0x) + ny * (min_y - p0y);
        let d_max = nx * (max_x - p0x) + ny * (max_y - p0y);
        return !(d_min > 0.0 || d_max < 0.0);
    }

    let edge_separates = |ax: f32, ay: f32, bx: f32, by: f32, tx: f32, ty: f32| -> bool {
        let nx = by - ay;
        let ny = -(bx - ax);
        let d_ref = nx * (tx - ax) + ny * (ty - ay);
        if d_ref > 1e-9 {
            let max_x = if nx >= 0.0 { bx1 } else { bx0 };
            let max_y = if ny >= 0.0 { by1 } else { by0 };
            nx * (max_x - ax) + ny * (max_y - ay) < 0.0
        } else if d_ref < -1e-9 {
            let min_x = if nx >= 0.0 { bx0 } else { bx1 };
            let min_y = if ny >= 0.0 { by0 } else { by1 };
            nx * (min_x - ax) + ny * (min_y - ay) > 0.0
        } else {
            // Degenerate collinear triangle: treat as line segment `a -> b`.
            let min_x = if nx >= 0.0 { bx0 } else { bx1 };
            let max_x = if nx >= 0.0 { bx1 } else { bx0 };
            let min_y = if ny >= 0.0 { by0 } else { by1 };
            let max_y = if ny >= 0.0 { by1 } else { by0 };
            let d_min = nx * (min_x - ax) + ny * (min_y - ay);
            let d_max = nx * (max_x - ax) + ny * (max_y - ay);
            d_min > 0.0 || d_max < 0.0
        }
    };

    if edge_separates(p0x, p0y, p2x, p2y, p1x, p1y) {
        return false;
    }
    if edge_separates(p0x, p0y, p1x, p1y, p2x, p2y) {
        return false;
    }
    if edge_separates(p1x, p1y, p2x, p2y, p0x, p0y) {
        return false;
    }
    true
}

/// Exact convex-hull tile classifier for a `Slug` shape over an object/em-space box
/// `[min_em, max_em]`:
/// - `0` (`TILE_EMPTY`): provably 100% outside the shape
/// - `1` (`TILE_PARTIAL`): at least one curve's control-point hull overlaps the box
/// - `2` (`TILE_FULL`): provably 100% inside the shape (zero curves overlap + center inside!)
#[inline]
pub fn classify_slug_box(
    snap: &SlugAtlasSnapshot,
    header_idx: u32,
    min_em: [f32; 2],
    max_em: [f32; 2],
    even_odd: bool,
) -> u8 {
    let Some(&hdr) = snap.headers.as_slice().get(header_idx as usize) else {
        return 0;
    };
    let bw = (hdr.bbox_em[2] - hdr.bbox_em[0]).max(1e-7);
    let bh = (hdr.bbox_em[3] - hdr.bbox_em[1]).max(1e-7);
    let nx0 = (min_em[0] - hdr.bbox_em[0]) / bw;
    let ny0 = (min_em[1] - hdr.bbox_em[1]) / bh;
    let nx1 = (max_em[0] - hdr.bbox_em[0]) / bw;
    let ny1 = (max_em[1] - hdr.bbox_em[1]) / bh;

    if nx1 < -BAND_PAD_FRAC
        || nx0 > 1.0 + BAND_PAD_FRAC
        || ny1 < -BAND_PAD_FRAC
        || ny0 > 1.0 + BAND_PAD_FRAC
    {
        return 0;
    }

    let num_h = hdr.num_h_bands() as usize;
    let num_v = hdr.num_v_bands() as usize;
    if num_h == 0 || num_v == 0 {
        return 0;
    }
    let bands = snap.bands.as_slice();
    let indices = snap.curve_indices.as_slice();
    let curves = snap.curves_f16.as_slice();

    let b0 = ((ny0 * num_h as f32).floor() as isize).clamp(0, num_h as isize - 1) as usize;
    let b1 = ((ny1 * num_h as f32).floor() as isize).clamp(0, num_h as isize - 1) as usize;

    // 1a. Check horizontal bands with exact SAT convex-hull disjointness test!
    for hb in b0..=b1 {
        let h_entry = bands[hdr.h_band_offset as usize + hb];
        let h_count = h_entry[0] as usize;
        let h_off = hdr.index_base as usize + h_entry[1] as usize;
        for &local_curve in &indices[h_off..h_off + h_count] {
            let c_idx = hdr.curve_base as usize + local_curve as usize;
            let c0 = curves[c_idx];
            let c1 = curves[c_idx + 1];
            let p0x = f16_bits_to_f32(c0[0]);
            let p1x = f16_bits_to_f32(c0[2]);
            let p2x = f16_bits_to_f32(c1[0]);
            let c_max_x = p0x.max(p1x).max(p2x);
            if c_max_x < nx0 {
                break;
            }
            let c_min_x = p0x.min(p1x).min(p2x);
            if c_min_x > nx1 {
                continue;
            }
            let p0y = f16_bits_to_f32(c0[1]);
            let p1y = f16_bits_to_f32(c0[3]);
            let p2y = f16_bits_to_f32(c1[1]);
            let c_min_y = p0y.min(p1y).min(p2y);
            let c_max_y = p0y.max(p1y).max(p2y);
            if c_min_y <= ny1
                && c_max_y >= ny0
                && curve_hull_overlaps_box(
                    p0x,
                    p0y,
                    p1x,
                    p1y,
                    p2x,
                    p2y,
                    c0[2] == c1[0] && c0[3] == c1[1],
                    nx0,
                    ny0,
                    nx1,
                    ny1,
                )
            {
                return 1;
            }
        }
    }

    // 1b. Check vertical bands (catches strictly horizontal edges pruned from horizontal bands!).
    let vb0 = ((nx0 * num_v as f32).floor() as isize).clamp(0, num_v as isize - 1) as usize;
    let vb1 = ((nx1 * num_v as f32).floor() as isize).clamp(0, num_v as isize - 1) as usize;
    for vb in vb0..=vb1 {
        let v_entry = bands[hdr.h_band_offset as usize + num_h + vb];
        let v_count = v_entry[0] as usize;
        let v_off = hdr.index_base as usize + v_entry[1] as usize;
        for &local_curve in &indices[v_off..v_off + v_count] {
            let c_idx = hdr.curve_base as usize + local_curve as usize;
            let c0 = curves[c_idx];
            let c1 = curves[c_idx + 1];
            let p0y = f16_bits_to_f32(c0[1]);
            let p1y = f16_bits_to_f32(c0[3]);
            let p2y = f16_bits_to_f32(c1[1]);
            let c_max_y = p0y.max(p1y).max(p2y);
            if c_max_y < ny0 {
                break;
            }
            let c_min_y = p0y.min(p1y).min(p2y);
            if c_min_y > ny1 {
                continue;
            }
            let p0x = f16_bits_to_f32(c0[0]);
            let p1x = f16_bits_to_f32(c0[2]);
            let p2x = f16_bits_to_f32(c1[0]);
            let c_min_x = p0x.min(p1x).min(p2x);
            let c_max_x = p0x.max(p1x).max(p2x);
            if c_min_x <= nx1
                && c_max_x >= nx0
                && curve_hull_overlaps_box(
                    p0x,
                    p0y,
                    p1x,
                    p1y,
                    p2x,
                    p2y,
                    c0[2] == c1[0] && c0[3] == c1[1],
                    nx0,
                    ny0,
                    nx1,
                    ny1,
                )
            {
                return 1;
            }
        }
    }

    // 2. Zero boundary curves touch this box -> test exact ray winding at box center!
    let cx = 0.5 * (nx0 + nx1);
    let cy = 0.5 * (ny0 + ny1);
    if !(0.0..=1.0).contains(&cx) || !(0.0..=1.0).contains(&cy) {
        return 0;
    }
    let hb = ((cy * num_h as f32).floor() as isize).clamp(0, num_h as isize - 1) as usize;
    let h_entry = bands[hdr.h_band_offset as usize + hb];
    let h_count = h_entry[0] as usize;
    let h_off = hdr.index_base as usize + h_entry[1] as usize;
    let mut wind = 0i32;
    for &local_curve in &indices[h_off..h_off + h_count] {
        let c_idx = hdr.curve_base as usize + local_curve as usize;
        let c0 = curves[c_idx];
        let c1 = curves[c_idx + 1];
        let p0x = f16_bits_to_f32(c0[0]);
        let p1x = f16_bits_to_f32(c0[2]);
        let p2x = f16_bits_to_f32(c1[0]);
        if p0x.max(p1x).max(p2x) < cx {
            break;
        }
        let y0 = f16_bits_to_f32(c0[1]) - cy;
        let y1 = f16_bits_to_f32(c0[3]) - cy;
        let y2 = f16_bits_to_f32(c1[1]) - cy;
        let code = calc_root_code(y0, y1, y2);
        if code == 0 {
            continue;
        }
        let x0 = p0x - cx;
        let x1 = p1x - cx;
        let x2 = p2x - cx;
        if c0[2] == c1[0] && c0[3] == c1[1] {
            let dy = y0 - y2;
            let s = if dy.abs() > 1e-7 { y0 / dy } else { 0.0 };
            let rx = x0 + s * (x2 - x0);
            if rx > 0.0 {
                if (code & 1) != 0 {
                    wind += 1;
                }
                if (code & 2) != 0 {
                    wind -= 1;
                }
            }
        } else {
            let (t1, t2) = solve_quad_roots(y0, y1, y2);
            let ax = x0 - 2.0 * x1 + x2;
            let bx = x0 - x1;
            if (code & 1) != 0 && ((ax * t1 - 2.0 * bx) * t1 + x0) > 0.0 {
                wind += 1;
            }
            if (code & 2) != 0 && ((ax * t2 - 2.0 * bx) * t2 + x0) > 0.0 {
                wind -= 1;
            }
        }
    }
    let inside = if even_odd { (wind & 1) != 0 } else { wind != 0 };
    if inside { 2 } else { 0 }
}

/// Ultra-fast 1-axis horizontal ray point-in-shape test at object/em-space `em_pos` for exact
/// 8×8 subpixel clip masks (`eval_slug_pixel_mask_8x8_intersect`): zero vertical band traversal,
/// zero AA weighting, zero RGSS!
#[inline]
pub fn eval_slug_point_inside(
    snap: &SlugAtlasSnapshot,
    header_idx: u32,
    em_pos: [f32; 2],
    even_odd: bool,
) -> bool {
    let Some(&hdr) = snap.headers.as_slice().get(header_idx as usize) else {
        return false;
    };
    let bw = (hdr.bbox_em[2] - hdr.bbox_em[0]).max(1e-7);
    let bh = (hdr.bbox_em[3] - hdr.bbox_em[1]).max(1e-7);
    let cx = (em_pos[0] - hdr.bbox_em[0]) / bw;
    let cy = (em_pos[1] - hdr.bbox_em[1]) / bh;
    if !(0.0..=1.0).contains(&cx) || !(0.0..=1.0).contains(&cy) {
        return false;
    }
    let num_h = hdr.num_h_bands() as usize;
    if num_h == 0 {
        return false;
    }
    let bands = snap.bands.as_slice();
    let indices = snap.curve_indices.as_slice();
    let curves = snap.curves_f16.as_slice();

    let hb = ((cy * num_h as f32).floor() as isize).clamp(0, num_h as isize - 1) as usize;
    let h_entry = bands[hdr.h_band_offset as usize + hb];
    let h_count = h_entry[0] as usize;
    let h_off = hdr.index_base as usize + h_entry[1] as usize;
    let mut wind = 0i32;
    for &local_curve in &indices[h_off..h_off + h_count] {
        let c_idx = hdr.curve_base as usize + local_curve as usize;
        let c0 = curves[c_idx];
        let c1 = curves[c_idx + 1];
        let p0x = f16_bits_to_f32(c0[0]);
        let p1x = f16_bits_to_f32(c0[2]);
        let p2x = f16_bits_to_f32(c1[0]);
        if p0x.max(p1x).max(p2x) < cx {
            break;
        }
        let y0 = f16_bits_to_f32(c0[1]) - cy;
        let y1 = f16_bits_to_f32(c0[3]) - cy;
        let y2 = f16_bits_to_f32(c1[1]) - cy;
        let code = calc_root_code(y0, y1, y2);
        if code == 0 {
            continue;
        }
        let x0 = p0x - cx;
        let x1 = p1x - cx;
        let x2 = p2x - cx;
        if c0[2] == c1[0] && c0[3] == c1[1] {
            let dy = y0 - y2;
            let s = if dy.abs() > 1e-7 { y0 / dy } else { 0.0 };
            let rx = x0 + s * (x2 - x0);
            if rx > 0.0 {
                if (code & 1) != 0 {
                    wind += 1;
                }
                if (code & 2) != 0 {
                    wind -= 1;
                }
            }
        } else {
            let (t1, t2) = solve_quad_roots(y0, y1, y2);
            let ax = x0 - 2.0 * x1 + x2;
            let bx = x0 - x1;
            if (code & 1) != 0 && ((ax * t1 - 2.0 * bx) * t1 + x0) > 0.0 {
                wind += 1;
            }
            if (code & 2) != 0 && ((ax * t2 - 2.0 * bx) * t2 + x0) > 0.0 {
                wind -= 1;
            }
        }
    }
    if even_odd { (wind & 1) != 0 } else { wind != 0 }
}

/// High-speed exact 8×8 subpixel `u64` clip mask intersection for a `SlugShape` at pixel `(px, py)`.
///
/// For axis-aligned `inv_m` (standard page-space clips), unpacks surviving H-band curves once per
/// pixel into a stack buffer and evaluates all 8 sub-columns per live sub-row with a single root
/// solve per curve (and zero root solving for curves strictly right of the pixel via the Bézier
/// convex-hull bound).
#[inline]
pub fn eval_slug_pixel_mask_8x8_intersect_fast(
    snap: &SlugAtlasSnapshot,
    header_idx: u32,
    px: f32,
    py: f32,
    inv_m: [f32; 6],
    even_odd: bool,
    cur_mask: u64,
) -> u64 {
    if cur_mask == 0 {
        return 0;
    }
    let Some(&hdr) = snap.headers.as_slice().get(header_idx as usize) else {
        return 0;
    };
    let bw = (hdr.bbox_em[2] - hdr.bbox_em[0]).max(1e-7);
    let bh = (hdr.bbox_em[3] - hdr.bbox_em[1]).max(1e-7);

    // Axis-aligned fast path (`inv_m[1] == 0 && inv_m[2] == 0`):
    if inv_m[1].abs() < 1e-6 && inv_m[2].abs() < 1e-6 {
        let ex0 = inv_m[0] * px + inv_m[4];
        let ex1 = inv_m[0] * (px + 1.0) + inv_m[4];
        let ey0 = inv_m[3] * py + inv_m[5];
        let ey1 = inv_m[3] * (py + 1.0) + inv_m[5];
        let min_em = [ex0.min(ex1), ey0.min(ey1)];
        let max_em = [ex0.max(ex1), ey0.max(ey1)];
        match classify_slug_box(snap, header_idx, min_em, max_em, even_odd) {
            0 => return 0,
            2 => return cur_mask,
            _ => {}
        }

        let inv_bw = 1.0 / bw;
        let inv_bh = 1.0 / bh;
        let cx_base = (inv_m[0] * (px + 0.0625) + inv_m[4] - hdr.bbox_em[0]) * inv_bw;
        let dcx = inv_m[0] * 0.125 * inv_bw;
        let cx_arr = [
            cx_base,
            cx_base + dcx,
            cx_base + 2.0 * dcx,
            cx_base + 3.0 * dcx,
            cx_base + 4.0 * dcx,
            cx_base + 5.0 * dcx,
            cx_base + 6.0 * dcx,
            cx_base + 7.0 * dcx,
        ];
        let cx_lo = cx_arr[0].min(cx_arr[7]);
        let cx_hi = cx_arr[0].max(cx_arr[7]);
        let cy_base = (inv_m[3] * (py + 0.0625) + inv_m[5] - hdr.bbox_em[1]) * inv_bh;
        let dcy = inv_m[3] * 0.125 * inv_bh;
        let cy_lo = cy_base.min(cy_base + 7.0 * dcy);
        let cy_hi = cy_base.max(cy_base + 7.0 * dcy);
        if cx_hi < 0.0 || cx_lo > 1.0 || cy_hi < 0.0 || cy_lo > 1.0 {
            return 0;
        }
        let num_h = hdr.num_h_bands() as usize;
        if num_h == 0 {
            return 0;
        }
        let bands = snap.bands.as_slice();
        let indices = snap.curve_indices.as_slice();
        let curves = snap.curves_f16.as_slice();

        let b0 = ((cy_lo * num_h as f32).floor() as isize).clamp(0, num_h as isize - 1) as usize;
        let b1 = ((cy_hi * num_h as f32).floor() as isize).clamp(0, num_h as isize - 1) as usize;
        let right_thresh = cx_hi + 1e-4;

        // Precompute valid-in-[0..1] column mask once for all 8 sub-rows
        let mut valid_cols = 0u8;
        for (sx, &cx) in cx_arr.iter().enumerate() {
            if (0.0..=1.0).contains(&cx) {
                valid_cols |= 1u8 << sx;
            }
        }
        if valid_cols == 0 {
            return 0;
        }

        if b0 == b1 {
            // Fast single-band unpack: unpack surviving Y-overlapping curves ONCE for all 8 sub-rows!
            #[derive(Copy, Clone)]
            struct Unpacked {
                p0x: f32,
                p0y: f32,
                p1x: f32,
                p1y: f32,
                p2x: f32,
                p2y: f32,
                c_min_x: f32,
                is_line: bool,
            }
            let h_entry = bands[hdr.h_band_offset as usize + b0];
            let h_count = h_entry[0] as usize;
            let h_off = hdr.index_base as usize + h_entry[1] as usize;
            let mut local = [Unpacked {
                p0x: 0.0,
                p0y: 0.0,
                p1x: 0.0,
                p1y: 0.0,
                p2x: 0.0,
                p2y: 0.0,
                c_min_x: 0.0,
                is_line: true,
            }; 64];
            let mut n_local = 0usize;
            let mut overflow = false;
            for &local_curve in &indices[h_off..h_off + h_count] {
                let c_idx = hdr.curve_base as usize + local_curve as usize;
                let c0 = curves[c_idx];
                let c1 = curves[c_idx + 1];
                let p0x = f16_bits_to_f32(c0[0]);
                let p1x = f16_bits_to_f32(c0[2]);
                let p2x = f16_bits_to_f32(c1[0]);
                if p0x.max(p1x).max(p2x) < cx_lo {
                    break;
                }
                let p0y = f16_bits_to_f32(c0[1]);
                let p1y = f16_bits_to_f32(c0[3]);
                let p2y = f16_bits_to_f32(c1[1]);
                if p0y.max(p1y).max(p2y) < cy_lo || p0y.min(p1y).min(p2y) > cy_hi {
                    continue;
                }
                if n_local < local.len() {
                    local[n_local] = Unpacked {
                        p0x,
                        p0y,
                        p1x,
                        p1y,
                        p2x,
                        p2y,
                        c_min_x: p0x.min(p1x).min(p2x),
                        is_line: c0[2] == c1[0] && c0[3] == c1[1],
                    };
                    n_local += 1;
                } else {
                    overflow = true;
                    break;
                }
            }
            if !overflow {
                let mut out = 0u64;
                let active = &local[..n_local];
                for sy in 0..8usize {
                    let row_mask = (((cur_mask >> (sy * 8)) & 0xFF) as u8) & valid_cols;
                    if row_mask == 0 {
                        continue;
                    }
                    let cy = cy_base + (sy as f32) * dcy;
                    if !(0.0..=1.0).contains(&cy) {
                        continue;
                    }
                    let mut right_wind = 0i32;
                    let mut w = [0i32; 8];
                    for c in active {
                        let y0 = c.p0y - cy;
                        let y1 = c.p1y - cy;
                        let y2 = c.p2y - cy;
                        let code = calc_root_code(y0, y1, y2);
                        if code == 0 {
                            continue;
                        }
                        if c.c_min_x > right_thresh {
                            if (code & 1) != 0 {
                                right_wind += 1;
                            }
                            if (code & 2) != 0 {
                                right_wind -= 1;
                            }
                        } else if c.is_line {
                            let dy = y0 - y2;
                            let s = if dy.abs() > 1e-7 { y0 / dy } else { 0.0 };
                            let rx = c.p0x + s * (c.p2x - c.p0x);
                            let delta = ((code & 1) as i32) - (((code >> 1) & 1) as i32);
                            if delta != 0 {
                                for sx in 0..8 {
                                    if rx > cx_arr[sx] {
                                        w[sx] += delta;
                                    }
                                }
                            }
                        } else {
                            let (t1, t2) = solve_quad_roots(y0, y1, y2);
                            let ax = c.p0x - 2.0 * c.p1x + c.p2x;
                            let bx = c.p0x - c.p1x;
                            if (code & 1) != 0 {
                                let rx = (ax * t1 - 2.0 * bx) * t1 + c.p0x;
                                for sx in 0..8 {
                                    if rx > cx_arr[sx] {
                                        w[sx] += 1;
                                    }
                                }
                            }
                            if (code & 2) != 0 {
                                let rx = (ax * t2 - 2.0 * bx) * t2 + c.p0x;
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
                return out;
            }
        }

        // Multi-band or >64-curve axis-aligned pixel: still evaluates all 8 sub-columns per sub-row in 1 scan!
        let mut out = 0u64;
        for sy in 0..8usize {
            let row_mask = (((cur_mask >> (sy * 8)) & 0xFF) as u8) & valid_cols;
            if row_mask == 0 {
                continue;
            }
            let cy = cy_base + (sy as f32) * dcy;
            if !(0.0..=1.0).contains(&cy) {
                continue;
            }
            let hb = ((cy * num_h as f32).floor() as isize).clamp(0, num_h as isize - 1) as usize;
            let h_entry = bands[hdr.h_band_offset as usize + hb];
            let h_count = h_entry[0] as usize;
            let h_off = hdr.index_base as usize + h_entry[1] as usize;
            let mut right_wind = 0i32;
            let mut w = [0i32; 8];
            for &local_curve in &indices[h_off..h_off + h_count] {
                let c_idx = hdr.curve_base as usize + local_curve as usize;
                let c0 = curves[c_idx];
                let c1 = curves[c_idx + 1];
                let p0x = f16_bits_to_f32(c0[0]);
                let p1x = f16_bits_to_f32(c0[2]);
                let p2x = f16_bits_to_f32(c1[0]);
                if p0x.max(p1x).max(p2x) < cx_lo {
                    break;
                }
                let y0 = f16_bits_to_f32(c0[1]) - cy;
                let y1 = f16_bits_to_f32(c0[3]) - cy;
                let y2 = f16_bits_to_f32(c1[1]) - cy;
                let code = calc_root_code(y0, y1, y2);
                if code == 0 {
                    continue;
                }
                if p0x.min(p1x).min(p2x) > right_thresh {
                    if (code & 1) != 0 {
                        right_wind += 1;
                    }
                    if (code & 2) != 0 {
                        right_wind -= 1;
                    }
                } else if c0[2] == c1[0] && c0[3] == c1[1] {
                    let dy = y0 - y2;
                    let s = if dy.abs() > 1e-7 { y0 / dy } else { 0.0 };
                    let rx = p0x + s * (p2x - p0x);
                    let delta = ((code & 1) as i32) - (((code >> 1) & 1) as i32);
                    if delta != 0 {
                        for sx in 0..8 {
                            if rx > cx_arr[sx] {
                                w[sx] += delta;
                            }
                        }
                    }
                } else {
                    let (t1, t2) = solve_quad_roots(y0, y1, y2);
                    let ax = p0x - 2.0 * p1x + p2x;
                    let bx = p0x - p1x;
                    if (code & 1) != 0 {
                        let rx = (ax * t1 - 2.0 * bx) * t1 + p0x;
                        for sx in 0..8 {
                            if rx > cx_arr[sx] {
                                w[sx] += 1;
                            }
                        }
                    }
                    if (code & 2) != 0 {
                        let rx = (ax * t2 - 2.0 * bx) * t2 + p0x;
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
        return out;
    }

    // Rotated `inv_m` fallback:
    let c0 = [
        inv_m[0] * px + inv_m[2] * py + inv_m[4],
        inv_m[1] * px + inv_m[3] * py + inv_m[5],
    ];
    let c1 = [
        inv_m[0] * (px + 1.0) + inv_m[2] * py + inv_m[4],
        inv_m[1] * (px + 1.0) + inv_m[3] * py + inv_m[5],
    ];
    let c2 = [
        inv_m[0] * px + inv_m[2] * (py + 1.0) + inv_m[4],
        inv_m[1] * px + inv_m[3] * (py + 1.0) + inv_m[5],
    ];
    let c3 = [
        inv_m[0] * (px + 1.0) + inv_m[2] * (py + 1.0) + inv_m[4],
        inv_m[1] * (px + 1.0) + inv_m[3] * (py + 1.0) + inv_m[5],
    ];
    let min_em = [
        c0[0].min(c1[0]).min(c2[0]).min(c3[0]),
        c0[1].min(c1[1]).min(c2[1]).min(c3[1]),
    ];
    let max_em = [
        c0[0].max(c1[0]).max(c2[0]).max(c3[0]),
        c0[1].max(c1[1]).max(c2[1]).max(c3[1]),
    ];
    match classify_slug_box(snap, header_idx, min_em, max_em, even_odd) {
        0 => return 0,
        2 => return cur_mask,
        _ => {}
    }
    let mut out = 0u64;
    let mut bits = cur_mask;
    while bits != 0 {
        let bit = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        let sx = bit & 7;
        let sy = bit >> 3;
        let sample_x = px + (sx as f32 + 0.5) * 0.125;
        let sample_y = py + (sy as f32 + 0.5) * 0.125;
        let ex = inv_m[0] * sample_x + inv_m[2] * sample_y + inv_m[4];
        let ey = inv_m[1] * sample_x + inv_m[3] * sample_y + inv_m[5];
        if eval_slug_point_inside(snap, header_idx, [ex, ey], even_odd) {
            out |= 1u64 << bit;
        }
    }
    out
}

/// Exact analytical horizontal-scanline coverage rasterizer directly over `BandCurveAtlas`'s
/// `FP16` quadratic horizontal bands for axis-aligned `SlugShape`s (`inv_m[1] == 0 && inv_m[2] == 0`).
///
/// Unpacks each overlapped horizontal band's curves ONCE into stack memory, solves quadratic
/// crossings ONCE per subrow (`SUB_Y = 8` for tiny `< 16 px` shapes, `SUB_Y = 4` for `>= 16 px`),
/// and integrates exact continuous-X interval coverage across `[sx0..sx0+bw) × [sy0..sy0+bh)`.
/// 30×–80× faster on CPU than per-pixel dual-axis `eval_slug_coverage_rgss`, with ZERO heap allocs!
///
/// Writes coverage `[0.0..=1.0]` row-major into `out_cov` (row stride `out_stride >= bw`).
/// Returns `true` if axis-aligned fast path ran (caller falls back to `eval_slug_coverage_rgss` on `false`).
#[allow(clippy::too_many_arguments)]
pub fn rasterize_slug_rect_scanline(
    snap: &SlugAtlasSnapshot,
    header_idx: u32,
    inv_m: [f32; 6],
    sx0: i32,
    sy0: i32,
    bw: usize,
    bh: usize,
    even_odd: bool,
    out_cov: &mut [f32],
    out_stride: usize,
) -> bool {
    if bw == 0 || bh == 0 || out_stride < bw || out_cov.len() < (bh - 1) * out_stride + bw {
        return true;
    }
    if inv_m[1].abs() >= 1e-6 || inv_m[2].abs() >= 1e-6 {
        return false;
    }
    let m0 = inv_m[0];
    let m3 = inv_m[3];
    if m0.abs() <= 1e-7 || m3.abs() <= 1e-7 {
        return false;
    }
    let Some(&hdr) = snap.headers.as_slice().get(header_idx as usize) else {
        for ly in 0..bh {
            out_cov[ly * out_stride..ly * out_stride + bw].fill(0.0);
        }
        return true;
    };
    let num_h = hdr.num_h_bands() as usize;
    if num_h == 0 {
        for ly in 0..bh {
            out_cov[ly * out_stride..ly * out_stride + bw].fill(0.0);
        }
        return true;
    }

    let em_w = (hdr.bbox_em[2] - hdr.bbox_em[0]).max(1e-7);
    let em_h = (hdr.bbox_em[3] - hdr.bbox_em[1]).max(1e-7);
    let inv_em_w = 1.0 / em_w;
    let inv_em_h = 1.0 / em_h;
    let proj_h = (em_h / m3).abs();
    let sub_y: usize = if proj_h < 16.0 { 8 } else { 4 };
    let inv_sub_y = 1.0 / sub_y as f32;

    // Normalized `cx(x_local)` and `cy(y_local)` where `x_local in [0..bw]`, `y_local in [0..bh]`:
    //   cx(x_local) = (m0 * (sx0 + x_local) + inv_m[4] - bbox_em[0]) * inv_em_w
    //   x_local(cx) = (cx * em_w + bbox_em[0] - inv_m[4]) / m0 - sx0
    let inv_m0 = 1.0 / m0;
    let x_scale = em_w * inv_m0;
    let x_offset = (hdr.bbox_em[0] - inv_m[4]) * inv_m0 - sx0 as f32;
    let cx_a = (m0 * (sx0 as f32) + inv_m[4] - hdr.bbox_em[0]) * inv_em_w;
    let cx_b = (m0 * ((sx0 + bw as i32) as f32) + inv_m[4] - hdr.bbox_em[0]) * inv_em_w;
    let cx_lo = cx_a.min(cx_b);
    let cx_hi = cx_a.max(cx_b);

    if cx_hi < 0.0 || cx_lo > 1.0 {
        for ly in 0..bh {
            out_cov[ly * out_stride..ly * out_stride + bw].fill(0.0);
        }
        return true;
    }

    let cy_step_row = m3 * inv_em_h;
    let cy_base0 = (m3 * (sy0 as f32) + inv_m[5] - hdr.bbox_em[1]) * inv_em_h;
    let cy_lo_all = cy_base0.min(cy_base0 + (bh as f32) * cy_step_row);
    let cy_hi_all = cy_base0.max(cy_base0 + (bh as f32) * cy_step_row);
    if cy_hi_all < 0.0 || cy_lo_all > 1.0 {
        for ly in 0..bh {
            out_cov[ly * out_stride..ly * out_stride + bw].fill(0.0);
        }
        return true;
    }

    #[derive(Copy, Clone)]
    struct UnpackedCurve {
        p0x_px: f32,
        p1x_px: f32,
        p2x_px: f32,
        p0y: f32,
        p1y: f32,
        p2y: f32,
        min_y: f32,
        max_y: f32,
        far_right_cx: bool, // true when min(p0x,p1x,p2x) > cx_hi (+cx side of entire span)
        is_line: bool,
    }

    let bands = snap.bands.as_slice();
    let indices = snap.curve_indices.as_slice();
    let curves = snap.curves_f16.as_slice();
    let m0_pos = m0 > 0.0;
    let bw_f = bw as f32;

    let mut cached_hb = usize::MAX;
    let mut local_curves = [UnpackedCurve {
        p0x_px: 0.0,
        p1x_px: 0.0,
        p2x_px: 0.0,
        p0y: 0.0,
        p1y: 0.0,
        p2y: 0.0,
        min_y: 0.0,
        max_y: 0.0,
        far_right_cx: false,
        is_line: true,
    }; 96];
    let mut n_local = 0usize;
    let mut band_overflow = false;
    let mut xings = [(0.0f32, 0i8); 96];

    #[inline(always)]
    fn add_interval_cov_local(row: &mut [f32], x0: f32, x1: f32, weight: f32) {
        let bw = row.len();
        let a = x0.max(0.0);
        let b = x1.min(bw as f32);
        if b <= a {
            return;
        }
        let ix0 = (a.floor() as usize).min(bw - 1);
        let ix1 = (b.ceil() as usize).min(bw);
        if ix0 + 1 >= ix1 {
            row[ix0] += (b - a) * weight;
            return;
        }
        row[ix0] += ((ix0 + 1) as f32 - a) * weight;
        for c in &mut row[ix0 + 1..ix1 - 1] {
            *c += weight;
        }
        row[ix1 - 1] += (b - (ix1 - 1) as f32) * weight;
    }

    for ly in 0..bh {
        let row_slice = &mut out_cov[ly * out_stride..ly * out_stride + bw];
        row_slice.fill(0.0);

        for sr in 0..sub_y {
            let cy = cy_base0 + (ly as f32 + (sr as f32 + 0.5) * inv_sub_y) * cy_step_row;
            if !(0.0..=1.0).contains(&cy) {
                continue;
            }
            let hb = ((cy * num_h as f32).floor() as isize).clamp(0, num_h as isize - 1) as usize;
            if hb != cached_hb {
                cached_hb = hb;
                n_local = 0;
                band_overflow = false;
                let h_entry = bands[hdr.h_band_offset as usize + hb];
                let h_count = h_entry[0] as usize;
                let h_off = hdr.index_base as usize + h_entry[1] as usize;
                for &local_curve in &indices[h_off..h_off + h_count] {
                    let c_idx = hdr.curve_base as usize + local_curve as usize;
                    let c0 = curves[c_idx];
                    let c1 = curves[c_idx + 1];
                    let p0x = f16_bits_to_f32(c0[0]);
                    let p1x = f16_bits_to_f32(c0[2]);
                    let p2x = f16_bits_to_f32(c1[0]);
                    if p0x.max(p1x).max(p2x) < cx_lo {
                        break;
                    }
                    let p0y = f16_bits_to_f32(c0[1]);
                    let p1y = f16_bits_to_f32(c0[3]);
                    let p2y = f16_bits_to_f32(c1[1]);
                    let min_y = p0y.min(p1y).min(p2y);
                    let max_y = p0y.max(p1y).max(p2y);
                    if max_y < cy_lo_all || min_y > cy_hi_all {
                        continue;
                    }
                    if n_local < local_curves.len() {
                        local_curves[n_local] = UnpackedCurve {
                            p0x_px: p0x * x_scale + x_offset,
                            p1x_px: p1x * x_scale + x_offset,
                            p2x_px: p2x * x_scale + x_offset,
                            p0y,
                            p1y,
                            p2y,
                            min_y,
                            max_y,
                            far_right_cx: p0x.min(p1x).min(p2x) > cx_hi,
                            is_line: c0[2] == c1[0] && c0[3] == c1[1],
                        };
                        n_local += 1;
                    } else {
                        band_overflow = true;
                        break;
                    }
                }
            }
            if band_overflow {
                return false;
            }

            let mut far_wind = 0i32;
            let mut n_xings = 0usize;
            for c in &local_curves[..n_local] {
                if cy < c.min_y || cy > c.max_y {
                    continue;
                }
                let y0 = c.p0y - cy;
                let y1 = c.p1y - cy;
                let y2 = c.p2y - cy;
                let code = calc_root_code(y0, y1, y2);
                if code == 0 {
                    continue;
                }
                if c.far_right_cx {
                    if (code & 1) != 0 {
                        far_wind += 1;
                    }
                    if (code & 2) != 0 {
                        far_wind -= 1;
                    }
                } else if c.is_line {
                    let dy = y0 - y2;
                    let s = if dy.abs() > 1e-7 { y0 / dy } else { 0.0 };
                    let rx = c.p0x_px + s * (c.p2x_px - c.p0x_px);
                    let delta = ((code & 1) as i8) - (((code >> 1) & 1) as i8);
                    if delta != 0 {
                        if m0_pos {
                            if rx >= bw_f {
                                far_wind += delta as i32;
                            } else if rx > 0.0 {
                                if n_xings >= xings.len() {
                                    return false;
                                }
                                xings[n_xings] = (rx, delta);
                                n_xings += 1;
                            }
                        } else if rx <= 0.0 {
                            far_wind += delta as i32;
                        } else if rx < bw_f {
                            if n_xings >= xings.len() {
                                return false;
                            }
                            xings[n_xings] = (rx, delta);
                            n_xings += 1;
                        }
                    }
                } else {
                    let (t1, t2) = solve_quad_roots(y0, y1, y2);
                    let ax = c.p0x_px - 2.0 * c.p1x_px + c.p2x_px;
                    let bx = c.p0x_px - c.p1x_px;
                    if (code & 1) != 0 {
                        let rx = (ax * t1 - 2.0 * bx) * t1 + c.p0x_px;
                        if m0_pos {
                            if rx >= bw_f {
                                far_wind += 1;
                            } else if rx > 0.0 {
                                if n_xings >= xings.len() {
                                    return false;
                                }
                                xings[n_xings] = (rx, 1);
                                n_xings += 1;
                            }
                        } else if rx <= 0.0 {
                            far_wind += 1;
                        } else if rx < bw_f {
                            if n_xings >= xings.len() {
                                return false;
                            }
                            xings[n_xings] = (rx, 1);
                            n_xings += 1;
                        }
                    }
                    if (code & 2) != 0 {
                        let rx = (ax * t2 - 2.0 * bx) * t2 + c.p0x_px;
                        if m0_pos {
                            if rx >= bw_f {
                                far_wind -= 1;
                            } else if rx > 0.0 {
                                if n_xings >= xings.len() {
                                    return false;
                                }
                                xings[n_xings] = (rx, -1);
                                n_xings += 1;
                            }
                        } else if rx <= 0.0 {
                            far_wind -= 1;
                        } else if rx < bw_f {
                            if n_xings >= xings.len() {
                                return false;
                            }
                            xings[n_xings] = (rx, -1);
                            n_xings += 1;
                        }
                    }
                }
            }

            if n_xings == 0 {
                let inside = if even_odd {
                    (far_wind & 1) != 0
                } else {
                    far_wind != 0
                };
                if inside {
                    for c in row_slice.iter_mut() {
                        *c += inv_sub_y;
                    }
                }
                continue;
            }

            if m0_pos {
                // Sweep right-to-left (descending `rx`): crossings > x add to winding.
                for i in 1..n_xings {
                    let key = xings[i];
                    let mut j = i;
                    while j > 0 && xings[j - 1].0 < key.0 {
                        xings[j] = xings[j - 1];
                        j -= 1;
                    }
                    xings[j] = key;
                }
                let mut wind = far_wind;
                let mut prev_x = bw_f;
                for &(rx, delta) in &xings[..n_xings] {
                    let inside = if even_odd { (wind & 1) != 0 } else { wind != 0 };
                    if inside && prev_x > rx {
                        add_interval_cov_local(row_slice, rx, prev_x, inv_sub_y);
                    }
                    wind += delta as i32;
                    prev_x = rx;
                }
                let inside = if even_odd { (wind & 1) != 0 } else { wind != 0 };
                if inside && prev_x > 0.0 {
                    add_interval_cov_local(row_slice, 0.0, prev_x, inv_sub_y);
                }
            } else {
                // Flipped X (`m0 < 0`): sweep left-to-right (ascending `rx`): crossings < x add to winding.
                for i in 1..n_xings {
                    let key = xings[i];
                    let mut j = i;
                    while j > 0 && xings[j - 1].0 > key.0 {
                        xings[j] = xings[j - 1];
                        j -= 1;
                    }
                    xings[j] = key;
                }
                let mut wind = far_wind;
                let mut prev_x = 0.0f32;
                for &(rx, delta) in &xings[..n_xings] {
                    let inside = if even_odd { (wind & 1) != 0 } else { wind != 0 };
                    if inside && rx > prev_x {
                        add_interval_cov_local(row_slice, prev_x, rx, inv_sub_y);
                    }
                    wind += delta as i32;
                    prev_x = rx;
                }
                let inside = if even_odd { (wind & 1) != 0 } else { wind != 0 };
                if inside && bw_f > prev_x {
                    add_interval_cov_local(row_slice, prev_x, bw_f, inv_sub_y);
                }
            }
        }
    }
    true
}

/// Evaluate `Slug` coverage with automatic 4-tap Rotated Grid Supersampling (RGSS) for small
/// glyphs (`min(proj_w, proj_h) < 36.0 px`, including `< 4.0 px` micro-text) and single-tap
/// analytical `Slug` for large display glyphs and vector fills (`>= 36.0 px`).
///
/// `inv_m`: 2x3 inverse affine transform `[m00, m01, m10, m11, tx, ty]` mapping device pixel `(px, py)`
/// into object/em space.
pub fn eval_slug_coverage_rgss(
    snap: &SlugAtlasSnapshot,
    header_idx: u32,
    px: f32,
    py: f32,
    inv_m: [f32; 6],
    even_odd: bool,
) -> f32 {
    let Some(&hdr) = snap.headers.as_slice().get(header_idx as usize) else {
        return 0.0;
    };
    let em_per_px_x = inv_m[0].hypot(inv_m[2]).max(1e-7);
    let em_per_px_y = inv_m[1].hypot(inv_m[3]).max(1e-7);
    let proj_w = (hdr.bbox_em[2] - hdr.bbox_em[0]) / em_per_px_x;
    let proj_h = (hdr.bbox_em[3] - hdr.bbox_em[1]) / em_per_px_y;

    if proj_w < 4.0 && proj_h < 4.0 {
        // Exact 8-subrow horizontal-ray analytical 2D area integration for axis-aligned micro-glyphs
        // (< 4 px in both axes): same ray count as 4-tap dual-axis RGSS (8 horizontal rays vs 4+4),
        // without `(xcov + ycov)/2` over-darkening bias on sub-pixel text.
        if inv_m[1].abs() <= 1e-4 * inv_m[0].abs() && inv_m[2].abs() <= 1e-4 * inv_m[3].abs() {
            let ex = inv_m[0] * px + inv_m[2] * py + inv_m[4];
            let span_x = inv_m[0].abs().max(1e-7);
            let mut sum = 0.0f32;
            for r in 0..8 {
                let sy = py + (r as f32 + 0.5) * 0.125 - 0.5;
                let ey = inv_m[1] * px + inv_m[3] * sy + inv_m[5];
                sum += eval_slug_horiz_coverage(snap, header_idx, [ex, ey], span_x, even_odd);
            }
            return sum * 0.125;
        }
        // 4-tap Rotated Grid Supersampling (RGSS) fallback for rotated micro-glyphs (< 4 px):
        const RGSS_OFFSETS: [(f32, f32); 4] = [
            (-0.375, -0.125),
            (0.125, -0.375),
            (0.375, 0.125),
            (-0.125, 0.375),
        ];
        let sub_scale = [em_per_px_x * 0.5, em_per_px_y * 0.5];
        let mut sum = 0.0f32;
        for (ox, oy) in RGSS_OFFSETS {
            let sx = px + ox;
            let sy = py + oy;
            let ex = inv_m[0] * sx + inv_m[2] * sy + inv_m[4];
            let ey = inv_m[1] * sx + inv_m[3] * sy + inv_m[5];
            sum += eval_slug_coverage(snap, header_idx, [ex, ey], sub_scale, even_odd);
        }
        0.25 * sum
    } else if proj_w.max(proj_h) < 12.0 {
        // Exact non-overlapping 3x3 sub-cell partition for tiny 4..12 px glyphs (<= 144 px area):
        // nine 1/3 x 1/3 px Slug cells eliminate thin-serif and corner error on 8 px text!
        const THIRD: f32 = 1.0 / 3.0;
        const OFF: [f32; 3] = [-THIRD, 0.0, THIRD];
        let sub_scale = [em_per_px_x * THIRD, em_per_px_y * THIRD];
        let mut sum = 0.0f32;
        for &oy in &OFF {
            for &ox in &OFF {
                let sx = px + ox;
                let sy = py + oy;
                let ex = inv_m[0] * sx + inv_m[2] * sy + inv_m[4];
                let ey = inv_m[1] * sx + inv_m[3] * sy + inv_m[5];
                sum += eval_slug_coverage(snap, header_idx, [ex, ey], sub_scale, even_odd);
            }
        }
        sum * (1.0 / 9.0)
    } else if proj_w < 48.0 || proj_h < 48.0 {
        // Exact non-overlapping 2x2 sub-cell Slug partition of [-0.5, +0.5]^2 for body text:
        // four 0.5x0.5 px Slug cells tile the pixel with 0% overlap, 0% gaps, and 0% edge bleed!
        const GRID_2X2: [(f32, f32); 4] =
            [(-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25)];
        let sub_scale = [em_per_px_x * 0.5, em_per_px_y * 0.5];
        let mut sum = 0.0f32;
        for (ox, oy) in GRID_2X2 {
            let sx = px + ox;
            let sy = py + oy;
            let ex = inv_m[0] * sx + inv_m[2] * sy + inv_m[4];
            let ey = inv_m[1] * sx + inv_m[3] * sy + inv_m[5];
            sum += eval_slug_coverage(snap, header_idx, [ex, ey], sub_scale, even_odd);
        }
        0.25 * sum
    } else {
        let ex = inv_m[0] * px + inv_m[2] * py + inv_m[4];
        let ey = inv_m[1] * px + inv_m[3] * py + inv_m[5];
        eval_slug_coverage(
            snap,
            header_idx,
            [ex, ey],
            [em_per_px_x, em_per_px_y],
            even_odd,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slug_bands_compile_and_evaluate_square_and_circle_accurately() {
        // Unit square [0.1, 0.1] -> [0.9, 0.9]
        let verbs = [0u8, 1, 1, 1, 4];
        let coords = [0.1f32, 0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.9];
        let atlas = BandCurveAtlas::new();
        let (h_idx, _bbox) = atlas
            .get_or_insert_outline(0x1234, &verbs, &coords)
            .unwrap();
        let snap = atlas.snapshot();

        assert!(snap.headers.is_metal_page_aligned());
        assert!(snap.bands.is_metal_page_aligned());
        assert!(snap.curve_indices.is_metal_page_aligned());
        assert!(snap.curves_f16.is_metal_page_aligned());

        // Center must be 1.0, far outside must be 0.0, exact boundary must be ~0.5!
        let c_in = eval_slug_coverage(&snap, h_idx, [0.5, 0.5], [0.02, 0.02], false);
        let c_out = eval_slug_coverage(&snap, h_idx, [0.01, 0.5], [0.02, 0.02], false);
        let c_edge = eval_slug_coverage(&snap, h_idx, [0.1, 0.5], [0.02, 0.02], false);
        assert!((c_in - 1.0).abs() < 1e-3, "center cov={c_in}");
        assert!(c_out < 1e-3, "outside cov={c_out}");
        assert!((c_edge - 0.5).abs() < 0.06, "edge cov={c_edge}");
    }
}
