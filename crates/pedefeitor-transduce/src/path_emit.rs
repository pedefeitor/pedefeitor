//! Zero-flattening analytical vector path & stroke transducer.
//!
//! Directly routes PDF paths without any CPU polyline flattening:
//! - Single `re` rectangles -> `PrimKind::SdfRect` (filled or isotropic stroked, 0 curve bands).
//! - Straight `m l` polylines under isotropic CTM -> `PrimKind::SdfLineCapsule` (0 curve bands).
//! - Curved paths, polygons, dashed strokes, and anisotropic strokes -> exact cubic/quadratic
//!   contours compiled once into `BandCurveAtlas` (content-addressed by `xxh3_64`!) -> `PrimKind::SlugShape`.

use kurbo::{BezPath, Cap, Join, PathEl, Point, Stroke};
use pedefeitor_core::{Affine2D, Affine2DF64, PdfBlendMode, PrimitiveInstance, RectF32};
use pedefeitor_glyph::BandCurveAtlas;

use crate::color::srgb_f32_to_u8;
use crate::scene::{ClipSegF32, TransducedPage};
use crate::state::{GraphicsState, LineCap, LineJoin, is_none_color_space};

/// Convert a compact path (`<= 64` elements) into exact `f32` device-space line & quadratic
/// segments (`<= 64` segments, sorted descending by `max_x`) for zero-quantization `ClipShapeF32`.
/// Collapses collinear/degenerate `v`/`y`/`c` straight-line cubics into single straight lines and
/// reduces real cubics adaptively to `<= 0.02 px` exact `f32` quadratics!
pub fn elements_to_clip_segs_f32(
    els: &[PathEl],
    ctm: Affine2DF64,
    out: &mut smallvec::SmallVec<[ClipSegF32; 64]>,
) -> Option<RectF32> {
    out.clear();
    if els.is_empty() || els.len() > 64 {
        return None;
    }

    const MAX_SEGS: usize = 64;
    const QUAD_TOL_PX: f32 = 0.02;

    let push_line = |ax: f32,
                     ay: f32,
                     bx: f32,
                     by: f32,
                     out: &mut smallvec::SmallVec<[ClipSegF32; 64]>|
     -> bool {
        if (bx - ax).abs() < 1e-6 && (by - ay).abs() < 1e-6 {
            return true;
        }
        if out.len() >= MAX_SEGS {
            return false;
        }
        out.push(ClipSegF32 {
            p0x: ax,
            p0y: ay,
            p1x: bx,
            p1y: by,
            p2x: bx,
            p2y: by,
            min_x: ax.min(bx),
            max_x: ax.max(bx),
            min_y: ay.min(by),
            max_y: ay.max(by),
            is_line: true,
        });
        true
    };

    let push_quad = |p0x: f32,
                     p0y: f32,
                     p1x: f32,
                     p1y: f32,
                     p2x: f32,
                     p2y: f32,
                     out: &mut smallvec::SmallVec<[ClipSegF32; 64]>|
     -> bool {
        let dx = p2x - p0x;
        let dy = p2y - p0y;
        let len = dx.hypot(dy);
        if len < 1e-6 {
            if (p1x - p0x).hypot(p1y - p0y) < 1e-3 {
                return true;
            }
        } else {
            let perp = ((p1x - p0x) * dy - (p1y - p0y) * dx).abs() / len;
            let proj = ((p1x - p0x) * dx + (p1y - p0y) * dy) / (len * len);
            if perp <= 1e-3 && (-1e-3..=1.0 + 1e-3).contains(&proj) {
                return push_line(p0x, p0y, p2x, p2y, out);
            }
        }
        if out.len() >= MAX_SEGS {
            return false;
        }
        out.push(ClipSegF32 {
            p0x,
            p0y,
            p1x,
            p1y,
            p2x,
            p2y,
            min_x: p0x.min(p1x).min(p2x),
            max_x: p0x.max(p1x).max(p2x),
            min_y: p0y.min(p1y).min(p2y),
            max_y: p0y.max(p1y).max(p2y),
            is_line: false,
        });
        true
    };

    #[allow(clippy::too_many_arguments)]
    fn reduce_cubic_f32(
        p0: (f32, f32),
        p1: (f32, f32),
        p2: (f32, f32),
        p3: (f32, f32),
        depth: u8,
        out: &mut smallvec::SmallVec<[ClipSegF32; 64]>,
        push_line: &impl Fn(f32, f32, f32, f32, &mut smallvec::SmallVec<[ClipSegF32; 64]>) -> bool,
        push_quad: &impl Fn(
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
            &mut smallvec::SmallVec<[ClipSegF32; 64]>,
        ) -> bool,
    ) -> bool {
        // Collapse degenerate straight-line cubics (`v`/`y`/`c`) to 1 exact line.
        if depth == 0 {
            let dx = p3.0 - p0.0;
            let dy = p3.1 - p0.1;
            let len = dx.hypot(dy);
            if len < 1e-6 {
                if (p1.0 - p0.0).hypot(p1.1 - p0.1) < 1e-3
                    && (p2.0 - p0.0).hypot(p2.1 - p0.1) < 1e-3
                {
                    return true;
                }
            } else {
                let inv_len = 1.0 / len;
                let inv_len2 = inv_len * inv_len;
                let d1 = ((p1.0 - p0.0) * dy - (p1.1 - p0.1) * dx).abs() * inv_len;
                let d2 = ((p2.0 - p0.0) * dy - (p2.1 - p0.1) * dx).abs() * inv_len;
                let t1 = ((p1.0 - p0.0) * dx + (p1.1 - p0.1) * dy) * inv_len2;
                let t2 = ((p2.0 - p0.0) * dx + (p2.1 - p0.1) * dy) * inv_len2;
                if d1 <= 1e-3
                    && d2 <= 1e-3
                    && (-1e-3..=1.0 + 1e-3).contains(&t1)
                    && (-1e-3..=1.0 + 1e-3).contains(&t2)
                {
                    return push_line(p0.0, p0.1, p3.0, p3.1, out);
                }
            }
        }
        // Exact degree-reduction maximum error bound: `|p3 - 3*p2 + 3*p1 - p0| / (12*sqrt(3))`.
        let ex = p3.0 - 3.0 * p2.0 + 3.0 * p1.0 - p0.0;
        let ey = p3.1 - 3.0 * p2.1 + 3.0 * p1.1 - p0.1;
        let err = ex.hypot(ey) * 0.048_112_524;
        if err <= QUAD_TOL_PX || depth >= 4 {
            let q1x = 0.25 * (3.0 * (p1.0 + p2.0) - (p0.0 + p3.0));
            let q1y = 0.25 * (3.0 * (p1.1 + p2.1) - (p0.1 + p3.1));
            return push_quad(p0.0, p0.1, q1x, q1y, p3.0, p3.1, out);
        }
        // De Casteljau midpoint split
        let m01 = (0.5 * (p0.0 + p1.0), 0.5 * (p0.1 + p1.1));
        let m12 = (0.5 * (p1.0 + p2.0), 0.5 * (p1.1 + p2.1));
        let m23 = (0.5 * (p2.0 + p3.0), 0.5 * (p2.1 + p3.1));
        let m012 = (0.5 * (m01.0 + m12.0), 0.5 * (m01.1 + m12.1));
        let m123 = (0.5 * (m12.0 + m23.0), 0.5 * (m12.1 + m23.1));
        let mid = (0.5 * (m012.0 + m123.0), 0.5 * (m012.1 + m123.1));
        reduce_cubic_f32(p0, m01, m012, mid, depth + 1, out, push_line, push_quad)
            && reduce_cubic_f32(mid, m123, m23, p3, depth + 1, out, push_line, push_quad)
    }

    let xform = |p: Point| -> Option<(f32, f32)> {
        let (dx, dy) = ctm.transform_point(p.x, p.y);
        if !dx.is_finite() || !dy.is_finite() || dx.abs() > 1e7 || dy.abs() > 1e7 {
            return None;
        }
        Some((dx as f32, dy as f32))
    };

    let mut cur = (0.0f32, 0.0f32);
    let mut start = (0.0f32, 0.0f32);
    let mut has_cur = false;

    for &el in els {
        match el {
            PathEl::MoveTo(p) => {
                if has_cur && !push_line(cur.0, cur.1, start.0, start.1, out) {
                    return None;
                }
                let pt = xform(p)?;
                cur = pt;
                start = pt;
                has_cur = true;
            }
            PathEl::LineTo(p) => {
                let pt = xform(p)?;
                if has_cur {
                    if !push_line(cur.0, cur.1, pt.0, pt.1, out) {
                        return None;
                    }
                } else {
                    start = pt;
                    has_cur = true;
                }
                cur = pt;
            }
            PathEl::QuadTo(p1, p2) => {
                let q1 = xform(p1)?;
                let q2 = xform(p2)?;
                if has_cur {
                    if !push_quad(cur.0, cur.1, q1.0, q1.1, q2.0, q2.1, out) {
                        return None;
                    }
                } else {
                    start = q2;
                    has_cur = true;
                }
                cur = q2;
            }
            PathEl::CurveTo(p1, p2, p3) => {
                let c1 = xform(p1)?;
                let c2 = xform(p2)?;
                let c3 = xform(p3)?;
                if has_cur {
                    if !reduce_cubic_f32(cur, c1, c2, c3, 0, out, &push_line, &push_quad) {
                        return None;
                    }
                } else {
                    start = c3;
                    has_cur = true;
                }
                cur = c3;
            }
            PathEl::ClosePath => {
                if has_cur && !push_line(cur.0, cur.1, start.0, start.1, out) {
                    return None;
                }
                cur = start;
                has_cur = false;
            }
        }
    }
    if has_cur && !push_line(cur.0, cur.1, start.0, start.1, out) {
        return None;
    }
    if out.is_empty() {
        return None;
    }
    let mut bb = RectF32::EMPTY;
    for s in out.iter() {
        bb.x0 = bb.x0.min(s.min_x);
        bb.y0 = bb.y0.min(s.min_y);
        bb.x1 = bb.x1.max(s.max_x);
        bb.y1 = bb.y1.max(s.max_y);
    }
    if bb.is_empty() {
        return None;
    }
    // Sort descending by `max_x` so +X ray winding & box classification break early!
    out.sort_unstable_by(|a, b| b.max_x.total_cmp(&a.max_x));
    Some(bb)
}

/// Clip a 2D `f64` polygon against axis-aligned `[x0, y0, x1, y1]` using exact Sutherland-Hodgman.
fn clip_poly_f64(mut poly: Vec<(f64, f64)>, bounds: [f64; 4]) -> Vec<(f64, f64)> {
    let [xmin, ymin, xmax, ymax] = bounds;
    let clip_edge = |pts: &[(f64, f64)],
                     inside: fn((f64, f64), f64) -> bool,
                     edge: f64,
                     is_x: bool|
     -> Vec<(f64, f64)> {
        if pts.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(pts.len() + 2);
        let mut prev = pts[pts.len() - 1];
        let mut prev_in = inside(prev, edge);
        for &cur in pts {
            let cur_in = inside(cur, edge);
            if prev_in != cur_in {
                let t = if is_x {
                    let dx = cur.0 - prev.0;
                    if dx.abs() > 1e-18 {
                        (edge - prev.0) / dx
                    } else {
                        0.0
                    }
                } else {
                    let dy = cur.1 - prev.1;
                    if dy.abs() > 1e-18 {
                        (edge - prev.1) / dy
                    } else {
                        0.0
                    }
                };
                out.push((prev.0 + t * (cur.0 - prev.0), prev.1 + t * (cur.1 - prev.1)));
            }
            if cur_in {
                out.push(cur);
            }
            prev = cur;
            prev_in = cur_in;
        }
        out
    };
    poly = clip_edge(&poly, |p, e| p.0 >= e, xmin, true);
    poly = clip_edge(&poly, |p, e| p.0 <= e, xmax, true);
    poly = clip_edge(&poly, |p, e| p.1 >= e, ymin, false);
    poly = clip_edge(&poly, |p, e| p.1 <= e, ymax, false);
    poly
}

/// Transform straight-line `kurbo::PathEl` subpaths in exact `f64`, Sutherland-Hodgman clipping
/// against `clip_bounds` BEFORE converting to `f32` (preserves exact precision at `10^15x` zoom!).
pub fn elements_to_device_path_clipped_f64(
    els: &[PathEl],
    ctm: Affine2DF64,
    clip_bounds: [f64; 4],
) -> Option<(Vec<u8>, Vec<f32>, RectF32)> {
    if els.is_empty() {
        return None;
    }
    let has_curves = els
        .iter()
        .any(|e| matches!(e, PathEl::QuadTo(..) | PathEl::CurveTo(..)));
    if has_curves {
        return elements_to_device_path(els, ctm);
    }
    let mut verbs = Vec::new();
    let mut coords = Vec::new();
    let mut bb = RectF32::EMPTY;
    let mut sub: Vec<(f64, f64)> = Vec::new();
    let flush_sub = |sub: &mut Vec<(f64, f64)>,
                     verbs: &mut Vec<u8>,
                     coords: &mut Vec<f32>,
                     bb: &mut RectF32| {
        if sub.len() < 3 {
            sub.clear();
            return;
        }
        let clipped = clip_poly_f64(std::mem::take(sub), clip_bounds);
        if clipped.len() >= 3 {
            for (i, &(x, y)) in clipped.iter().enumerate() {
                let fx = x as f32;
                let fy = y as f32;
                bb.x0 = bb.x0.min(fx);
                bb.y0 = bb.y0.min(fy);
                bb.x1 = bb.x1.max(fx);
                bb.y1 = bb.y1.max(fy);
                verbs.push(if i == 0 { 0 } else { 1 });
                coords.push(fx);
                coords.push(fy);
            }
            verbs.push(4);
        }
    };
    for &el in els {
        match el {
            PathEl::MoveTo(p) => {
                flush_sub(&mut sub, &mut verbs, &mut coords, &mut bb);
                let (x, y) = ctm.transform_point(p.x, p.y);
                if x.is_finite() && y.is_finite() {
                    sub.push((x, y));
                }
            }
            PathEl::LineTo(p) => {
                let (x, y) = ctm.transform_point(p.x, p.y);
                if x.is_finite() && y.is_finite() {
                    sub.push((x, y));
                }
            }
            PathEl::ClosePath => {
                flush_sub(&mut sub, &mut verbs, &mut coords, &mut bb);
            }
            _ => {}
        }
    }
    flush_sub(&mut sub, &mut verbs, &mut coords, &mut bb);
    if verbs.is_empty() || bb.is_empty() {
        None
    } else {
        Some((verbs, coords, bb))
    }
}

/// Transform `kurbo::PathEl` directly to flat device-space `(verbs, coords, dev_box)` for mega-paths
/// (`> 65535` curves) or direct scanline clips.
pub fn elements_to_device_path(
    els: &[PathEl],
    ctm: Affine2DF64,
) -> Option<(Vec<u8>, Vec<f32>, RectF32)> {
    if els.is_empty() {
        return None;
    }
    let mut verbs = Vec::with_capacity(els.len());
    let mut coords = Vec::with_capacity(els.len() * 4);
    let mut bb = RectF32::EMPTY;
    let mut push_pt = |p: Point, coords: &mut Vec<f32>| {
        let (dx, dy) = ctm.transform_point(p.x, p.y);
        let fx = if dx.is_finite() { dx as f32 } else { 0.0 };
        let fy = if dy.is_finite() { dy as f32 } else { 0.0 };
        bb.x0 = bb.x0.min(fx);
        bb.y0 = bb.y0.min(fy);
        bb.x1 = bb.x1.max(fx);
        bb.y1 = bb.y1.max(fy);
        coords.push(fx);
        coords.push(fy);
    };
    for &el in els {
        match el {
            PathEl::MoveTo(p) => {
                verbs.push(0);
                push_pt(p, &mut coords);
            }
            PathEl::LineTo(p) => {
                verbs.push(1);
                push_pt(p, &mut coords);
            }
            PathEl::QuadTo(p1, p2) => {
                verbs.push(2);
                push_pt(p1, &mut coords);
                push_pt(p2, &mut coords);
            }
            PathEl::CurveTo(p1, p2, p3) => {
                verbs.push(3);
                push_pt(p1, &mut coords);
                push_pt(p2, &mut coords);
                push_pt(p3, &mut coords);
            }
            PathEl::ClosePath => verbs.push(4),
        }
    }
    if verbs.is_empty() || bb.is_empty() {
        None
    } else {
        Some((verbs, coords, bb))
    }
}

/// Lightweight user-space path accumulator collecting PDF `m`, `l`, `c`, `v`, `y`, `h`, `re` ops.
#[derive(Debug, Default, Clone)]
pub struct TransducePathBuilder {
    pub els: Vec<PathEl>,
    pub cur: (f64, f64),
    pub subpath_start: (f64, f64),
    pub has_cur: bool,
    /// Set when the entire current path consists of exactly ONE `x y w h re` rectangle!
    pub single_rect: Option<[f64; 4]>,
    pub rect_count: u32,
    pub has_curves: bool,
}

impl TransducePathBuilder {
    #[inline]
    pub fn clear(&mut self) {
        self.els.clear();
        self.has_cur = false;
        self.single_rect = None;
        self.rect_count = 0;
        self.has_curves = false;
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.els.is_empty()
    }

    #[inline]
    pub fn move_to(&mut self, x: f64, y: f64) {
        self.single_rect = None;
        self.els.push(PathEl::MoveTo(Point::new(x, y)));
        self.cur = (x, y);
        self.subpath_start = (x, y);
        self.has_cur = true;
    }

    #[inline]
    pub fn line_to(&mut self, x: f64, y: f64) {
        if !self.has_cur {
            self.move_to(x, y);
            return;
        }
        self.single_rect = None;
        self.els.push(PathEl::LineTo(Point::new(x, y)));
        self.cur = (x, y);
    }

    #[inline]
    pub fn quad_to(&mut self, x1: f64, y1: f64, x2: f64, y2: f64) {
        if !self.has_cur {
            self.move_to(x1, y1);
        }
        self.single_rect = None;
        self.has_curves = true;
        self.els
            .push(PathEl::QuadTo(Point::new(x1, y1), Point::new(x2, y2)));
        self.cur = (x2, y2);
    }

    #[inline]
    pub fn curve_to(&mut self, x1: f64, y1: f64, x2: f64, y2: f64, x3: f64, y3: f64) {
        if !self.has_cur {
            self.move_to(x1, y1);
        }
        self.single_rect = None;
        self.has_curves = true;
        self.els.push(PathEl::CurveTo(
            Point::new(x1, y1),
            Point::new(x2, y2),
            Point::new(x3, y3),
        ));
        self.cur = (x3, y3);
    }

    #[inline]
    pub fn close(&mut self) {
        if self.has_cur {
            self.els.push(PathEl::ClosePath);
            self.cur = self.subpath_start;
        }
    }

    #[inline]
    pub fn rect(&mut self, x: f64, y: f64, w: f64, h: f64) {
        if self.els.is_empty() && self.rect_count == 0 {
            self.single_rect = Some([x, y, w, h]);
        } else {
            self.single_rect = None;
        }
        self.rect_count = self.rect_count.saturating_add(1);
        self.els.push(PathEl::MoveTo(Point::new(x, y)));
        self.els.push(PathEl::LineTo(Point::new(x + w, y)));
        self.els.push(PathEl::LineTo(Point::new(x + w, y + h)));
        self.els.push(PathEl::LineTo(Point::new(x, y + h)));
        self.els.push(PathEl::ClosePath);
        self.cur = (x, y);
        self.subpath_start = (x, y);
        self.has_cur = true;
    }

    /// Extract rectilinear single-rectangle bounds `[x, y, w, h]` if the path is strictly one `re`
    /// or one closed 4-vertex axis-aligned box in user space (tolerating Cairo's trailing `MoveTo`
    /// after `ClosePath`, e.g. `x0 y0 m x0 y1 l x1 y1 l x1 y0 l h x0 y0 m`).
    pub fn try_single_rect(&self) -> Option<[f64; 4]> {
        if let Some(r) = self.single_rect {
            return Some(r);
        }
        // Ignore a single trailing MoveTo immediately following ClosePath (zero-area Cairo cursor reset)
        let effective_els: &[PathEl] = if self.els.len() >= 5
            && matches!(self.els[self.els.len() - 1], PathEl::MoveTo(_))
            && matches!(self.els[self.els.len() - 2], PathEl::ClosePath)
        {
            &self.els[..self.els.len() - 1]
        } else {
            &self.els
        };
        if self.has_curves || effective_els.len() < 4 || effective_els.len() > 6 {
            return None;
        }
        // Check 4-corner axis-aligned closed box (`m l l l [l] h`)
        let mut pts = [(0.0f64, 0.0f64); 5];
        let mut n = 0usize;
        for &el in effective_els {
            match el {
                PathEl::MoveTo(p) | PathEl::LineTo(p) => {
                    if n >= 5 {
                        return None;
                    }
                    pts[n] = (p.x, p.y);
                    n += 1;
                }
                PathEl::ClosePath => {}
                _ => return None,
            }
        }
        if n == 5 && (pts[4].0 - pts[0].0).abs() < 1e-6 && (pts[4].1 - pts[0].1).abs() < 1e-6 {
            n = 4;
        }
        if n != 4 {
            return None;
        }
        let mut xs = [pts[0].0, pts[1].0, pts[2].0, pts[3].0];
        let mut ys = [pts[0].1, pts[1].1, pts[2].1, pts[3].1];
        xs.sort_by(f64::total_cmp);
        ys.sort_by(f64::total_cmp);
        let tol = 1e-5;
        if (xs[0] - xs[1]).abs() > tol
            || (xs[2] - xs[3]).abs() > tol
            || (ys[0] - ys[1]).abs() > tol
            || (ys[2] - ys[3]).abs() > tol
        {
            return None;
        }
        // Verify consecutive edges are orthogonal
        for i in 0..4 {
            let a = pts[i];
            let b = pts[(i + 1) % 4];
            if (a.0 - b.0).abs() > tol && (a.1 - b.1).abs() > tol {
                return None;
            }
        }
        Some([xs[0], ys[0], xs[3] - xs[0], ys[3] - ys[0]])
    }
}

/// Convert `kurbo::PathEl` slice into object-space `(verbs, coords, contour_hash)` shifted so the
/// path's minimum point lies near `(0, 0)` — allowing identical repeated vector symbols at
/// different positions on CAD sheets/diagrams to share the EXACT same `BandCurveAtlas` entry!
///
/// Returns `(origin_offset, verbs, coords, contour_hash)`.
/// Normalized object-space path components `(origin, verbs, coords, contour_hash)`.
pub type NormalizedPath = ([f32; 2], Vec<u8>, Vec<f32>, u64);

pub fn normalize_and_hash_path(els: &[PathEl]) -> Option<NormalizedPath> {
    if els.is_empty() {
        return None;
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    for &el in els {
        match el {
            PathEl::MoveTo(p) | PathEl::LineTo(p) => {
                min_x = min_x.min(p.x);
                min_y = min_y.min(p.y);
            }
            PathEl::QuadTo(p1, p2) => {
                for p in [p1, p2] {
                    min_x = min_x.min(p.x);
                    min_y = min_y.min(p.y);
                }
            }
            PathEl::CurveTo(p1, p2, p3) => {
                for p in [p1, p2, p3] {
                    min_x = min_x.min(p.x);
                    min_y = min_y.min(p.y);
                }
            }
            PathEl::ClosePath => {}
        }
    }
    if !min_x.is_finite() || !min_y.is_finite() {
        return None;
    }
    let ox = min_x;
    let oy = min_y;

    let mut verbs = Vec::with_capacity(els.len());
    let mut coords = Vec::with_capacity(els.len() * 4);
    for &el in els {
        match el {
            PathEl::MoveTo(p) => {
                verbs.push(0);
                coords.push((p.x - ox) as f32);
                coords.push((p.y - oy) as f32);
            }
            PathEl::LineTo(p) => {
                verbs.push(1);
                coords.push((p.x - ox) as f32);
                coords.push((p.y - oy) as f32);
            }
            PathEl::QuadTo(p1, p2) => {
                verbs.push(2);
                coords.push((p1.x - ox) as f32);
                coords.push((p1.y - oy) as f32);
                coords.push((p2.x - ox) as f32);
                coords.push((p2.y - oy) as f32);
            }
            PathEl::CurveTo(p1, p2, p3) => {
                verbs.push(3);
                coords.push((p1.x - ox) as f32);
                coords.push((p1.y - oy) as f32);
                coords.push((p2.x - ox) as f32);
                coords.push((p2.y - oy) as f32);
                coords.push((p3.x - ox) as f32);
                coords.push((p3.y - oy) as f32);
            }
            PathEl::ClosePath => verbs.push(4),
        }
    }
    if verbs.is_empty() || coords.len() < 2 {
        return None;
    }

    // Content-addressed hash over normalized shape geometry (tag 0x56454354 = "VECT" distinguishes
    // from font em-space glyph hashes without collisions!).
    let mut hash_buf = Vec::with_capacity(8 + verbs.len() + coords.len() * 4);
    hash_buf.extend_from_slice(&0x5645_4354_u64.to_le_bytes());
    hash_buf.extend_from_slice(&verbs);
    for &c in &coords {
        let q = (c * 1024.0).round() as i32;
        hash_buf.extend_from_slice(&q.to_le_bytes());
    }
    let h = xxhash_rust::xxh3::xxh3_64(&hash_buf);
    Some(([ox as f32, oy as f32], verbs, coords, h))
}

#[inline]
pub fn pack_fill_color(gs: &GraphicsState) -> u32 {
    let [r, g, b, a] = srgb_f32_to_u8(gs.fill_rgb, gs.fill_alpha);
    PrimitiveInstance::pack_straight_rgba8(r, g, b, a)
}

#[inline]
pub fn pack_stroke_color(gs: &GraphicsState) -> u32 {
    let [r, g, b, a] = srgb_f32_to_u8(gs.stroke_rgb, gs.stroke_alpha);
    PrimitiveInstance::pack_straight_rgba8(r, g, b, a)
}

/// Emit a filled PDF path into `page` (routing single `re` rectangles to `PrimKind::SdfRect`,
/// and general polygons/curves to `BandCurveAtlas` -> `PrimKind::SlugShape`).
pub fn transduce_fill_path(
    path: &TransducePathBuilder,
    even_odd: bool,
    gs: &GraphicsState,
    atlas: &BandCurveAtlas,
    page: &mut TransducedPage,
) {
    if path.is_empty() || gs.scissor.is_empty() {
        return;
    }
    if gs.fill_pattern.is_none() && is_none_color_space(&gs.fill_cs) {
        return;
    }
    if gs.fill_alpha <= 0.0 && !gs.in_knockout_group && gs.blend_mode == PdfBlendMode::Normal {
        return;
    }

    // Handle active Type 2 Shading Pattern: push path as clip, emit ShadingQuad, pop clip!
    if let Some(crate::state::ActivePattern::Shading {
        paint_idx,
        shading_ctm_idx,
        sh_bbox,
    }) = gs.fill_pattern
    {
        let fwd_sh = page
            .transforms
            .as_slice()
            .get(shading_ctm_idx as usize)
            .and_then(|t| Affine2D(t.m).inverse())
            .unwrap_or_else(|| gs.ctm.to_f32());
        let clip_sh_box = |box_dev: RectF32| -> RectF32 {
            if let Some(sb) = sh_bbox {
                box_dev.intersect(fwd_sh.transform_rect(RectF32::new(sb[0], sb[1], sb[2], sb[3])))
            } else {
                box_dev
            }
        };
        if let Some(rect) = path.try_single_rect()
            && gs.ctm.is_axis_aligned()
        {
            let p0 = gs.ctm.transform_point(rect[0], rect[1]);
            let p1 = gs.ctm.transform_point(rect[0] + rect[2], rect[1] + rect[3]);
            let dev_box = clip_sh_box(RectF32::new(
                p0.0.min(p1.0) as f32,
                p0.1.min(p1.1) as f32,
                p0.0.max(p1.0) as f32,
                p0.1.max(p1.1) as f32,
            ));
            page.emit_shading_quad(
                paint_idx,
                fwd_sh,
                dev_box,
                gs.scissor,
                gs.blend_mode,
                gs.group_slot,
                gs.fill_alpha,
            );
            return;
        }
        if let Some((origin, verbs, coords, h)) = normalize_and_hash_path(&path.els)
            && let Some((header_idx, bbox_em)) = atlas.get_or_insert_outline(h, &verbs, &coords)
        {
            let fwd = gs
                .ctm
                .pre_concat(Affine2DF64::translate(origin[0] as f64, origin[1] as f64))
                .to_f32();
            let dev_box = clip_sh_box(
                fwd.transform_rect(RectF32::new(bbox_em[0], bbox_em[1], bbox_em[2], bbox_em[3])),
            );
            let next_clip = gs.clip_pushes_in_frame + 1;
            if page.emit_clip_push(header_idx, bbox_em, fwd, gs.scissor, even_odd, next_clip) {
                page.emit_shading_quad(
                    paint_idx,
                    fwd_sh,
                    dev_box,
                    gs.scissor,
                    gs.blend_mode,
                    gs.group_slot,
                    gs.fill_alpha,
                );
                page.emit_clip_pop(gs.scissor, next_clip);
            }
        } else if let Some((d_verbs, d_coords, raw_dev_box)) =
            elements_to_device_path(&path.els, gs.ctm)
        {
            let dev_box = clip_sh_box(raw_dev_box);
            let next_clip = gs.clip_pushes_in_frame + 1;
            if page.emit_clip_direct_path(
                d_verbs,
                d_coords,
                raw_dev_box,
                gs.scissor,
                even_odd,
                next_clip,
            ) {
                page.emit_shading_quad(
                    paint_idx,
                    fwd_sh,
                    dev_box,
                    gs.scissor,
                    gs.blend_mode,
                    gs.group_slot,
                    gs.fill_alpha,
                );
                page.emit_clip_pop(gs.scissor, next_clip);
            }
        }
        return;
    }

    let color = match gs.fill_pattern {
        Some(crate::state::ActivePattern::SolidAvg([r, g, b, a])) => {
            let eff_a = ((a as f32 / 255.0) * gs.fill_alpha.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            PrimitiveInstance::pack_straight_rgba8(r, g, b, eff_a)
        }
        _ => pack_fill_color(gs),
    };

    // Deep-zoom (`max_sv > 1e3`) straight-line polygon fast path:
    // Sutherland-Hodgman clips in exact `f64` against `gs.scissor` before converting to `f32`,
    // avoiding `f32` catastrophic cancellation and `Slug` `f16` coordinate overflow.
    if !path.has_curves && gs.ctm.max_singular_value() > 1e3 {
        let clip_bounds = [
            gs.scissor.x0 as f64 - 8.0,
            gs.scissor.y0 as f64 - 8.0,
            gs.scissor.x1 as f64 + 8.0,
            gs.scissor.y1 as f64 + 8.0,
        ];
        if let Some((d_verbs, d_coords, dev_box)) =
            elements_to_device_path_clipped_f64(&path.els, gs.ctm, clip_bounds)
        {
            page.emit_direct_path(
                d_verbs,
                d_coords,
                dev_box,
                gs.scissor,
                gs.blend_mode,
                gs.group_slot,
                color,
                even_odd,
                gs.fill_alpha,
            );
        }
        return;
    }

    // Fast Path 1: Single axis/oriented rectangle (`re f`) -> 1 `PrimKind::SdfRect` (0 curve bands!)
    if let Some([x, y, w, h]) = path.try_single_rect()
        && w.abs() > 1e-7
        && h.abs() > 1e-7
    {
        let local_rect = Affine2DF64::new(w, 0.0, 0.0, h, x, y);
        let fwd = gs.ctm.pre_concat(local_rect).to_f32();
        page.emit_sdf_rect(
            fwd,
            gs.scissor,
            gs.blend_mode,
            gs.group_slot,
            color,
            false,
            gs.fill_alpha,
            0.0,
            false,
        );
        return;
    }

    // General Path -> object-space `BandCurveAtlas` (`xxh3_64` deduplicated) -> `PrimKind::SlugShape`.
    // Mega-paths (`> 512` elements) and giant curved paths (`> 768 px`, avoiding `f16` shift) route
    // to exact `f32` `DirectPath`; when targeting the CPU renderer (`prefer_cpu_direct_paths`),
    // large filled vector paths (`> 192 px` or `> 24_576 px²`) also bypass `BandCurveAtlas` directly
    // into `SparseTileCov`.
    let max_slug_els = if page.prefer_cpu_direct_paths {
        512
    } else {
        8192
    };
    let mut prefer_direct = path.els.len() > max_slug_els;
    if page.prefer_cpu_direct_paths && !prefer_direct && path.els.len() >= 4 {
        let mut bx0 = f64::INFINITY;
        let mut by0 = f64::INFINITY;
        let mut bx1 = f64::NEG_INFINITY;
        let mut by1 = f64::NEG_INFINITY;
        let mut acc_pt = |p: kurbo::Point| {
            let (dx, dy) = gs.ctm.transform_point(p.x, p.y);
            bx0 = bx0.min(dx);
            by0 = by0.min(dy);
            bx1 = bx1.max(dx);
            by1 = by1.max(dy);
        };
        for &el in &path.els {
            match el {
                kurbo::PathEl::MoveTo(p) | kurbo::PathEl::LineTo(p) => acc_pt(p),
                kurbo::PathEl::QuadTo(p1, p2) => {
                    acc_pt(p1);
                    acc_pt(p2);
                }
                kurbo::PathEl::CurveTo(p1, p2, p3) => {
                    acc_pt(p1);
                    acc_pt(p2);
                    acc_pt(p3);
                }
                kurbo::PathEl::ClosePath => {}
            }
        }
        let bw = (bx1 - bx0).max(0.0);
        let bh = (by1 - by0).max(0.0);
        let max_side = bw.max(bh);
        let dev_area = bw * bh;
        if max_side > 192.0 || dev_area > 24_576.0 {
            prefer_direct = true;
        }
    }
    if !prefer_direct
        && let Some((origin, verbs, coords, h)) = normalize_and_hash_path(&path.els)
        && let Some((header_idx, bbox_em)) = atlas.get_or_insert_outline(h, &verbs, &coords)
    {
        let fwd = gs
            .ctm
            .pre_concat(Affine2DF64::translate(origin[0] as f64, origin[1] as f64))
            .to_f32();
        let dev_box =
            fwd.transform_rect(RectF32::new(bbox_em[0], bbox_em[1], bbox_em[2], bbox_em[3]));
        let max_side = dev_box.width().max(dev_box.height());
        let force_direct = if page.prefer_cpu_direct_paths {
            max_side > 768.0
        } else {
            path.has_curves && (max_side > 768.0 || (path.els.len() >= 64 && max_side > 256.0))
        };
        if !force_direct {
            page.emit_slug_shape(
                header_idx,
                bbox_em,
                fwd,
                gs.scissor,
                gs.blend_mode,
                gs.group_slot,
                color,
                false,
                even_odd,
                gs.fill_alpha,
            );
            return;
        }
    }
    if let Some((d_verbs, d_coords, dev_box)) = elements_to_device_path(&path.els, gs.ctm) {
        page.emit_direct_path(
            d_verbs,
            d_coords,
            dev_box,
            gs.scissor,
            gs.blend_mode,
            gs.group_slot,
            color,
            even_odd,
            gs.fill_alpha,
        );
    }
}

/// Return `Some(duty_cycle)` when a PDF dash pattern is sub-pixel microscopic (`period < 0.05`
/// or `> 4096` dash cycles along `total_len`), matching `sanitize_dashes`'s analytical ink average.
pub fn compute_subpixel_dash_duty(
    raw_dashes: &[f32],
    scale: f32,
    total_len: f64,
    line_cap: LineCap,
    stroke_width: f64,
) -> Option<f32> {
    if raw_dashes.is_empty() {
        return None;
    }
    let round_cap = line_cap == LineCap::Round;
    let mut paired: smallvec::SmallVec<[f64; 8]> = raw_dashes
        .iter()
        .map(|&d| (d.max(0.0) as f64) * (scale as f64))
        .collect();
    if paired.len() % 2 == 1 {
        let len = paired.len();
        for i in 0..len {
            paired.push(paired[i]);
        }
    }
    let period: f64 = paired.iter().sum();
    if !period.is_finite() || period <= 0.0 {
        return None;
    }
    let est_cycles = total_len / period;
    if period < 0.05 || est_cycles > 4096.0 || !est_cycles.is_finite() {
        let mut covered = 0.0f64;
        let cap_ext = if line_cap == LineCap::Butt {
            0.0
        } else {
            stroke_width.max(0.0)
        };
        let mut i = 0;
        while i + 1 < paired.len() {
            let on = paired[i];
            let off = paired[i + 1];
            let eff_on = if on > 0.0 || round_cap {
                (on + cap_ext.min(off)).min(on + off)
            } else {
                0.0
            };
            covered += eff_on;
            i += 2;
        }
        Some((covered / period).clamp(0.0, 1.0) as f32)
    } else {
        None
    }
}

/// Sanitize a PDF dash pattern for `kurbo::stroke`, enforcing bounded dash count (preventing OOM/hangs
/// on microscopic subpixel dashes or `1e9`-pt lines!) and converting `[0 gap]` round-cap dots into
/// tiny `1e-3` on-dashes so `kurbo` renders exact round dots.
///
/// Returns `Ok(Some((phase, dashes)))` to apply dashing, `Ok(None)` for solid stroke, or
/// `Err(duty_cycle)` when subpixel microscopic dashes are replaced by exact average ink coverage.
fn sanitize_dashes(
    raw_dashes: &[f32],
    raw_phase: f32,
    scale: f32,
    total_len: f64,
    line_cap: LineCap,
    stroke_width: f64,
) -> core::result::Result<Option<(f64, Vec<f64>)>, f32> {
    if raw_dashes.is_empty() {
        return Ok(None);
    }
    let round_cap = line_cap == LineCap::Round;
    let mut dashes: Vec<f64> = raw_dashes
        .iter()
        .map(|&d| (d.max(0.0) as f64) * (scale as f64))
        .collect();
    let paired: Vec<f64> = if dashes.len() % 2 == 1 {
        let mut v = Vec::with_capacity(dashes.len() * 2);
        v.extend_from_slice(&dashes);
        v.extend_from_slice(&dashes);
        v
    } else {
        dashes.clone()
    };
    let period: f64 = paired.iter().sum();
    if !period.is_finite() || period <= 0.0 {
        return Ok(None);
    }

    let est_cycles = total_len / period;
    if period < 0.05 || est_cycles > 4096.0 || !est_cycles.is_finite() {
        let mut covered = 0.0f64;
        let cap_ext = if line_cap == LineCap::Butt {
            0.0
        } else {
            stroke_width.max(0.0)
        };
        let mut i = 0;
        while i + 1 < paired.len() {
            let on = paired[i];
            let off = paired[i + 1];
            let eff_on = if on > 0.0 || round_cap {
                (on + cap_ext.min(off)).min(on + off)
            } else {
                0.0
            };
            covered += eff_on;
            i += 2;
        }
        let duty = (covered / period).clamp(0.0, 1.0) as f32;
        return Err(duty);
    }

    if round_cap {
        let mut i = 0;
        while i < paired.len() {
            if paired[i] < 1e-4 {
                let mut adj = paired.clone();
                let mut j = 0;
                while j < adj.len() {
                    if adj[j] < 1e-4 {
                        adj[j] = 1e-3;
                        if j + 1 < adj.len() && adj[j + 1] > 2e-3 {
                            adj[j + 1] -= 1e-3;
                        }
                    }
                    j += 2;
                }
                dashes = adj;
                break;
            }
            i += 2;
        }
    }

    let phase = ((raw_phase as f64) * (scale as f64)).rem_euclid(period);
    Ok(Some((phase, dashes)))
}

/// Normalize subpaths for stroking:
/// - Zero-length subpaths (`x y m x y l S` or `x y m h S`) draw a circle of diameter `line_width`
///   only when `LineCap::Round`, and draw nothing when `LineCap::Butt`/`Square` (ISO 32000-1 §8.5.3.2).
/// - Culls subpaths whose device-space bounding box lies completely outside `cull_rect` before dashing.
fn prepare_stroke_path(
    path: &[PathEl],
    round_cap: bool,
    transform: Option<Affine2DF64>,
    dev_ctm: Affine2DF64,
    cull_rect: [f64; 4],
) -> (BezPath, f64) {
    let mut out = BezPath::new();
    let mut total_len = 0.0f64;

    let tx = |p: Point| -> Point {
        if let Some(m) = transform {
            let (x, y) = m.transform_point(p.x, p.y);
            Point::new(x, y)
        } else {
            p
        }
    };
    let to_dev = |p: Point| -> (f64, f64) {
        if transform.is_some() {
            (p.x, p.y)
        } else {
            dev_ctm.transform_point(p.x, p.y)
        }
    };

    let mut sub_start: Option<Point> = None;
    let mut cur: Option<Point> = None;
    let mut sub_has_len = false;
    let mut sub_len = 0.0f64;
    let mut sub_elems: Vec<PathEl> = Vec::new();
    let mut sub_bb = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];

    let include_bb = |bb: &mut [f64; 4], p: Point| {
        let (dx, dy) = to_dev(p);
        if dx.is_finite() && dy.is_finite() {
            bb[0] = bb[0].min(dx);
            bb[1] = bb[1].min(dy);
            bb[2] = bb[2].max(dx);
            bb[3] = bb[3].max(dy);
        }
    };

    let flush_sub = |out: &mut BezPath,
                     total_len: &mut f64,
                     sub_elems: &mut Vec<PathEl>,
                     sub_start: Option<Point>,
                     sub_has_len: bool,
                     sub_len: f64,
                     sub_bb: [f64; 4],
                     round_cap: bool| {
        if sub_elems.is_empty() {
            return;
        }
        if sub_bb[2] < cull_rect[0]
            || sub_bb[0] > cull_rect[2]
            || sub_bb[3] < cull_rect[1]
            || sub_bb[1] > cull_rect[3]
        {
            sub_elems.clear();
            return;
        }
        if sub_has_len {
            for el in sub_elems.drain(..) {
                out.push(el);
            }
            *total_len += sub_len;
        } else {
            sub_elems.clear();
            if round_cap
                && let Some(p) = sub_start
                && p.x.is_finite()
                && p.y.is_finite()
            {
                out.push(PathEl::MoveTo(Point::new(p.x - 1e-4, p.y)));
                out.push(PathEl::LineTo(Point::new(p.x + 1e-4, p.y)));
            }
        }
    };

    for &raw_el in path {
        let el = if transform.is_some() {
            match raw_el {
                PathEl::MoveTo(p) => PathEl::MoveTo(tx(p)),
                PathEl::LineTo(p) => PathEl::LineTo(tx(p)),
                PathEl::QuadTo(p1, p2) => PathEl::QuadTo(tx(p1), tx(p2)),
                PathEl::CurveTo(p1, p2, p3) => PathEl::CurveTo(tx(p1), tx(p2), tx(p3)),
                PathEl::ClosePath => PathEl::ClosePath,
            }
        } else {
            raw_el
        };
        match el {
            PathEl::MoveTo(p) => {
                flush_sub(
                    &mut out,
                    &mut total_len,
                    &mut sub_elems,
                    sub_start,
                    sub_has_len,
                    sub_len,
                    sub_bb,
                    round_cap,
                );
                sub_start = Some(p);
                cur = Some(p);
                sub_has_len = false;
                sub_len = 0.0;
                sub_bb = [
                    f64::INFINITY,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::NEG_INFINITY,
                ];
                include_bb(&mut sub_bb, p);
                sub_elems.push(PathEl::MoveTo(p));
            }
            PathEl::LineTo(p) => {
                if let Some(c) = cur {
                    let d = (p.x - c.x).hypot(p.y - c.y);
                    if d > 1e-6 && d.is_finite() {
                        sub_has_len = true;
                        sub_len += d;
                    }
                }
                include_bb(&mut sub_bb, p);
                cur = Some(p);
                sub_elems.push(PathEl::LineTo(p));
            }
            PathEl::QuadTo(p1, p2) => {
                if let Some(c) = cur {
                    let d = (p1.x - c.x).hypot(p1.y - c.y) + (p2.x - p1.x).hypot(p2.y - p1.y);
                    if d > 1e-6 && d.is_finite() {
                        sub_has_len = true;
                        sub_len += d;
                    }
                }
                include_bb(&mut sub_bb, p1);
                include_bb(&mut sub_bb, p2);
                cur = Some(p2);
                sub_elems.push(PathEl::QuadTo(p1, p2));
            }
            PathEl::CurveTo(p1, p2, p3) => {
                if let Some(c) = cur {
                    let d = (p1.x - c.x).hypot(p1.y - c.y)
                        + (p2.x - p1.x).hypot(p2.y - p1.y)
                        + (p3.x - p2.x).hypot(p3.y - p2.y);
                    if d > 1e-6 && d.is_finite() {
                        sub_has_len = true;
                        sub_len += d;
                    }
                }
                include_bb(&mut sub_bb, p1);
                include_bb(&mut sub_bb, p2);
                include_bb(&mut sub_bb, p3);
                cur = Some(p3);
                sub_elems.push(PathEl::CurveTo(p1, p2, p3));
            }
            PathEl::ClosePath => {
                if let (Some(c), Some(s)) = (cur, sub_start) {
                    let d = (s.x - c.x).hypot(s.y - c.y);
                    if d > 1e-6 && d.is_finite() {
                        sub_has_len = true;
                        sub_len += d;
                    }
                }
                cur = sub_start;
                sub_elems.push(PathEl::ClosePath);
                flush_sub(
                    &mut out,
                    &mut total_len,
                    &mut sub_elems,
                    sub_start,
                    sub_has_len,
                    sub_len,
                    sub_bb,
                    round_cap,
                );
                sub_start = None;
                sub_len = 0.0;
                sub_bb = [
                    f64::INFINITY,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::NEG_INFINITY,
                ];
            }
        }
    }
    flush_sub(
        &mut out,
        &mut total_len,
        &mut sub_elems,
        sub_start,
        sub_has_len,
        sub_len,
        sub_bb,
        round_cap,
    );
    (out, total_len)
}

/// Returns true when every segment in `els` is strictly horizontal or vertical in device space
/// (table rules, underlines, form boxes — ISO 32000-1 §10.7 automatic stroke adjustment).
fn is_axis_aligned_stroke(els: &[PathEl], ctm: Affine2DF64) -> bool {
    let mut cur = (0.0f64, 0.0f64);
    let mut start = (0.0f64, 0.0f64);
    let mut has_seg = false;
    for &el in els {
        match el {
            PathEl::MoveTo(p) => {
                cur = ctm.transform_point(p.x, p.y);
                start = cur;
            }
            PathEl::LineTo(p) => {
                let next = ctm.transform_point(p.x, p.y);
                let dx = (next.0 - cur.0).abs();
                let dy = (next.1 - cur.1).abs();
                if dx > 1e-3 && dy > 1e-3 {
                    return false;
                }
                if dx > 1e-5 || dy > 1e-5 {
                    has_seg = true;
                }
                cur = next;
            }
            PathEl::ClosePath => {
                let dx = (start.0 - cur.0).abs();
                let dy = (start.1 - cur.1).abs();
                if dx > 1e-3 && dy > 1e-3 {
                    return false;
                }
                cur = start;
            }
            PathEl::QuadTo(..) | PathEl::CurveTo(..) => return false,
        }
    }
    has_seg
}

/// Emit a stroked PDF path into `page`:
/// - Isotropic single `re S` (no dash) -> `PrimKind::SdfRect` stroked (0 curve bands!).
/// - Isotropic straight `m l S` polyline (no dash) -> `PrimKind::SdfLineCapsule` per segment!
/// - Curved, dashed, or anisotropic strokes -> exact cubic/line `kurbo::stroke` outline
///   with bounded dash sanitization & off-screen subpath culling -> `BandCurveAtlas` -> `SlugShape`.
pub fn transduce_stroke_path(
    path: &TransducePathBuilder,
    gs: &GraphicsState,
    atlas: &BandCurveAtlas,
    page: &mut TransducedPage,
) {
    if path.is_empty() || gs.scissor.is_empty() {
        return;
    }
    if gs.stroke_pattern.is_none() && is_none_color_space(&gs.stroke_cs) {
        return;
    }
    if gs.stroke_alpha <= 0.0 && !gs.in_knockout_group && gs.blend_mode == PdfBlendMode::Normal {
        return;
    }

    let max_sv = gs.ctm.max_singular_value();
    if !max_sv.is_finite() || max_sv < 1e-7 {
        return;
    }

    let base_color = match gs.stroke_pattern {
        Some(crate::state::ActivePattern::SolidAvg([r, g, b, a])) => {
            let eff_a = ((a as f32 / 255.0) * gs.stroke_alpha.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            PrimitiveInstance::pack_straight_rgba8(r, g, b, eff_a)
        }
        _ => pack_stroke_color(gs),
    };

    let is_iso = gs.ctm.is_isotropic();
    let round_cap = gs.line_cap == LineCap::Round;
    let has_dash = !gs.dash_array.is_empty() && gs.dash_array.iter().any(|&v| v > 0.0);
    let has_stroke_pattern = matches!(
        gs.stroke_pattern,
        Some(
            crate::state::ActivePattern::Shading { .. }
                | crate::state::ActivePattern::Tiling { .. }
        )
    );

    // Fast Path 1: Isotropic undashed single `re S` -> 1 `PrimKind::SdfRect` stroked!
    if is_iso
        && !has_dash
        && !has_stroke_pattern
        && gs.line_join == LineJoin::Miter
        && let Some([x, y, w, h]) = path.try_single_rect()
        && w.abs() > 1e-7
        && h.abs() > 1e-7
    {
        let scale = gs.ctm.isotropic_scale() as f32;
        let dev_w = (w.abs() as f32) * scale;
        let dev_h = (h.abs() as f32) * scale;
        let dev_lw = if gs.line_width <= 0.0 {
            1.0
        } else {
            let raw_w = (gs.line_width * scale).clamp(1e-3, 65_536.0);
            if (0.10..1.0).contains(&raw_w)
                && gs.ctm.is_axis_aligned()
                && dev_w >= 2.0
                && dev_h >= 2.0
            {
                1.0
            } else {
                raw_w
            }
        };
        let local_rect = Affine2DF64::new(w, 0.0, 0.0, h, x, y);
        let fwd = gs.ctm.pre_concat(local_rect).to_f32();
        page.emit_sdf_rect(
            fwd,
            gs.scissor,
            gs.blend_mode,
            gs.group_slot,
            base_color,
            false,
            gs.stroke_alpha,
            dev_lw * 0.5,
            true,
        );
        return;
    }

    // Fast Path 2: Isotropic undashed straight segments (`m l S`) -> `PrimKind::SdfLineCapsule`!
    // Also handles zero-length subpaths: Round cap -> circular disc capsule, Butt/Square -> skip!
    if is_iso && !has_dash && !has_stroke_pattern && !path.has_curves {
        let scale = gs.ctm.isotropic_scale() as f32;
        let raw_lw = if gs.line_width <= 0.0 {
            1.0
        } else {
            (gs.line_width * scale).clamp(1e-3, 65_536.0)
        };
        let pad = raw_lw * 0.5 + 2.0;
        let cull_x0 = gs.scissor.x0 as f32 - pad;
        let cull_y0 = gs.scissor.y0 as f32 - pad;
        let cull_x1 = gs.scissor.x1 as f32 + pad;
        let cull_y1 = gs.scissor.y1 as f32 + pad;

        let mut segs: smallvec::SmallVec<[([f32; 2], [f32; 2]); 16]> = smallvec::SmallVec::new();
        let mut cur = [0.0f32; 2];
        let mut start = [0.0f32; 2];
        let mut has_cur = false;
        let mut segs_in_subpath = 0u32;
        let mut max_segs_in_subpath = 0u32;
        let mut sub_has_len = false;

        let flush_zero = |segs: &mut smallvec::SmallVec<[([f32; 2], [f32; 2]); 16]>,
                          has_cur: bool,
                          sub_has_len: bool,
                          start: [f32; 2],
                          round_cap: bool,
                          segs_in_subpath: &mut u32,
                          max_segs: &mut u32| {
            if has_cur
                && !sub_has_len
                && round_cap
                && start[0].is_finite()
                && start[1].is_finite()
                && start[0] >= cull_x0
                && start[0] <= cull_x1
                && start[1] >= cull_y0
                && start[1] <= cull_y1
            {
                segs.push((start, start));
                *segs_in_subpath += 1;
                *max_segs = (*max_segs).max(*segs_in_subpath);
            }
        };

        for &el in &path.els {
            match el {
                PathEl::MoveTo(p) => {
                    flush_zero(
                        &mut segs,
                        has_cur,
                        sub_has_len,
                        start,
                        round_cap,
                        &mut segs_in_subpath,
                        &mut max_segs_in_subpath,
                    );
                    let (dx, dy) = gs.ctm.transform_point(p.x, p.y);
                    cur = [dx as f32, dy as f32];
                    start = cur;
                    has_cur = true;
                    segs_in_subpath = 0;
                    sub_has_len = false;
                }
                PathEl::LineTo(p) => {
                    if has_cur {
                        let (dx, dy) = gs.ctm.transform_point(p.x, p.y);
                        let next = [dx as f32, dy as f32];
                        if (next[0] - cur[0]).hypot(next[1] - cur[1]) > 1e-5 {
                            if cur[0].max(next[0]) >= cull_x0
                                && cur[0].min(next[0]) <= cull_x1
                                && cur[1].max(next[1]) >= cull_y0
                                && cur[1].min(next[1]) <= cull_y1
                            {
                                segs.push((cur, next));
                            }
                            segs_in_subpath += 1;
                            max_segs_in_subpath = max_segs_in_subpath.max(segs_in_subpath);
                            sub_has_len = true;
                        }
                        cur = next;
                    }
                }
                PathEl::ClosePath => {
                    if has_cur && (cur[0] - start[0]).hypot(cur[1] - start[1]) > 1e-5 {
                        if cur[0].max(start[0]) >= cull_x0
                            && cur[0].min(start[0]) <= cull_x1
                            && cur[1].max(start[1]) >= cull_y0
                            && cur[1].min(start[1]) <= cull_y1
                        {
                            segs.push((cur, start));
                        }
                        segs_in_subpath += 1;
                        max_segs_in_subpath = max_segs_in_subpath.max(segs_in_subpath);
                        sub_has_len = true;
                    }
                    flush_zero(
                        &mut segs,
                        has_cur,
                        sub_has_len,
                        start,
                        round_cap,
                        &mut segs_in_subpath,
                        &mut max_segs_in_subpath,
                    );
                    cur = start;
                    has_cur = false;
                    sub_has_len = false;
                }
                _ => {}
            }
        }
        flush_zero(
            &mut segs,
            has_cur,
            sub_has_len,
            start,
            round_cap,
            &mut segs_in_subpath,
            &mut max_segs_in_subpath,
        );

        // Single-segment subpaths (or round-cap/round-join polylines) are 100% exact as capsules!
        if max_segs_in_subpath <= 1
            || (gs.line_cap == LineCap::Round && gs.line_join == LineJoin::Round)
        {
            if segs.is_empty() {
                return;
            }
            let dev_lw = if gs.line_width <= 0.0
                || ((0.10..1.0).contains(&raw_lw)
                    && path.els.len() < 1024
                    && is_axis_aligned_stroke(&path.els, gs.ctm)
                    && segs
                        .iter()
                        .all(|(a, b)| (b[0] - a[0]).hypot(b[1] - a[1]) >= 2.0))
            {
                1.0
            } else {
                raw_lw
            };
            let cap = gs.line_cap as u8;
            for (p0, p1) in segs {
                page.emit_sdf_line_capsule(
                    p0,
                    p1,
                    dev_lw * 0.5,
                    cap,
                    gs.scissor,
                    gs.blend_mode,
                    gs.group_slot,
                    base_color,
                    false,
                    gs.stroke_alpha,
                );
            }
            return;
        }
    }

    let cap = match gs.line_cap {
        LineCap::Butt => Cap::Butt,
        LineCap::Round => Cap::Round,
        LineCap::Square => Cap::Square,
    };
    let join = match gs.line_join {
        LineJoin::Miter => Join::Miter,
        LineJoin::Round => Join::Round,
        LineJoin::Bevel => Join::Bevel,
    };

    let dev_pad = ((gs.line_width as f64 * max_sv) * (gs.miter_limit.clamp(1.0, 20.0) as f64)
        + 16.0)
        .min(65_536.0);
    let cull_rect = [
        gs.scissor.x0 as f64 - dev_pad,
        gs.scissor.y0 as f64 - dev_pad,
        gs.scissor.x1 as f64 + dev_pad,
        gs.scissor.y1 as f64 + dev_pad,
    ];

    let (expanded_bez, post_fwd, alpha_mul): (BezPath, Affine2DF64, f32) = if is_iso {
        let scale = gs.ctm.isotropic_scale();
        let raw_w = (gs.line_width as f64 * scale).clamp(1e-3, 65_536.0);
        if !has_dash && gs.line_width > 0.0 && raw_w >= 1.0 && (0.05..=200.0).contains(&scale) {
            // Expand solid non-hairline isotropic strokes in user space so `expanded_bez` and its
            // `BandCurveAtlas` object-space `contour_hash` are 100% DPI- and zoom-invariant!
            let user_lw = gs.line_width as f64;
            let (user_path, _) = prepare_stroke_path(&path.els, round_cap, None, gs.ctm, cull_rect);
            if user_path.elements().is_empty() {
                return;
            }
            let style = Stroke::new(user_lw)
                .with_caps(cap)
                .with_join(join)
                .with_miter_limit(gs.miter_limit.clamp(1.0, 1000.0) as f64);
            let tol = (user_lw * 0.05).clamp(1e-3, 0.05);
            let out = kurbo::stroke(
                user_path.elements().iter().copied(),
                &style,
                &kurbo::StrokeOpts::default(),
                tol,
            );
            (out, gs.ctm, 1.0)
        } else {
            let dev_lw = if gs.line_width <= 0.0
                || ((0.10..1.0).contains(&raw_w)
                    && path.els.len() < 1024
                    && is_axis_aligned_stroke(&path.els, gs.ctm))
            {
                1.0
            } else {
                raw_w
            };
            let (dev_path, total_len) =
                prepare_stroke_path(&path.els, round_cap, Some(gs.ctm), gs.ctm, cull_rect);
            if dev_path.elements().is_empty() {
                return;
            }
            let mut style = Stroke::new(dev_lw)
                .with_caps(cap)
                .with_join(join)
                .with_miter_limit(gs.miter_limit.clamp(1.0, 1000.0) as f64);
            let mut duty_mul = 1.0f32;
            if has_dash {
                match sanitize_dashes(
                    &gs.dash_array,
                    gs.dash_phase,
                    scale as f32,
                    total_len,
                    gs.line_cap,
                    dev_lw,
                ) {
                    Ok(Some((phase, dashes))) => {
                        style = style.with_dashes(phase, dashes);
                    }
                    Ok(None) => {}
                    Err(duty) => {
                        if duty <= 1e-4 {
                            return;
                        }
                        duty_mul = duty;
                    }
                }
            }
            let tol = 0.25_f64.max(dev_lw * 1e-4);
            let out = kurbo::stroke(
                dev_path.elements().iter().copied(),
                &style,
                &kurbo::StrokeOpts::default(),
                tol,
            );
            (out, Affine2DF64::IDENTITY, duty_mul)
        }
    } else {
        let user_lw = if gs.line_width <= 0.0 {
            1.0 / max_sv
        } else {
            (gs.line_width as f64).min(65_536.0 / max_sv)
        };
        let (user_path, total_len) =
            prepare_stroke_path(&path.els, round_cap, None, gs.ctm, cull_rect);
        if user_path.elements().is_empty() {
            return;
        }
        let mut style = Stroke::new(user_lw)
            .with_caps(cap)
            .with_join(join)
            .with_miter_limit(gs.miter_limit.clamp(1.0, 1000.0) as f64);
        let mut duty_mul = 1.0f32;
        if has_dash {
            match sanitize_dashes(
                &gs.dash_array,
                gs.dash_phase,
                1.0,
                total_len,
                gs.line_cap,
                user_lw,
            ) {
                Ok(Some((phase, dashes))) => {
                    style = style.with_dashes(phase, dashes);
                }
                Ok(None) => {}
                Err(duty) => {
                    if duty <= 1e-4 {
                        return;
                    }
                    duty_mul = duty;
                }
            }
        }
        let tol = (0.25 / max_sv).clamp(1e-5, 1.0).max(user_lw * 1e-4);
        let out = kurbo::stroke(
            user_path.elements().iter().copied(),
            &style,
            &kurbo::StrokeOpts::default(),
            tol,
        );
        (out, gs.ctm, duty_mul)
    };

    let eff_alpha = (gs.stroke_alpha * alpha_mul).clamp(0.0, 1.0);

    // Handle active Type 2 Shading Pattern on stroke:
    // clip to the expanded stroke outline, emit ShadingQuad, pop clip.
    if let Some(crate::state::ActivePattern::Shading {
        paint_idx,
        shading_ctm_idx,
        sh_bbox,
    }) = gs.stroke_pattern
    {
        let fwd_sh = page
            .transforms
            .as_slice()
            .get(shading_ctm_idx as usize)
            .and_then(|t| Affine2D(t.m).inverse())
            .unwrap_or_else(|| gs.ctm.to_f32());
        let clip_sh_box = |box_dev: RectF32| -> RectF32 {
            if let Some(sb) = sh_bbox {
                box_dev.intersect(fwd_sh.transform_rect(RectF32::new(sb[0], sb[1], sb[2], sb[3])))
            } else {
                box_dev
            }
        };
        let next_clip = gs.clip_pushes_in_frame + 1;
        if expanded_bez.elements().len() <= 512
            && let Some((origin, verbs, coords, h)) =
                normalize_and_hash_path(expanded_bez.elements())
            && let Some((header_idx, bbox_em)) = atlas.get_or_insert_outline(h, &verbs, &coords)
        {
            let fwd = post_fwd
                .pre_concat(Affine2DF64::translate(origin[0] as f64, origin[1] as f64))
                .to_f32();
            let dev_box = clip_sh_box(
                fwd.transform_rect(RectF32::new(bbox_em[0], bbox_em[1], bbox_em[2], bbox_em[3])),
            );
            if page.emit_clip_push(header_idx, bbox_em, fwd, gs.scissor, false, next_clip) {
                page.emit_shading_quad(
                    paint_idx,
                    fwd_sh,
                    dev_box,
                    gs.scissor,
                    gs.blend_mode,
                    gs.group_slot,
                    eff_alpha,
                );
                page.emit_clip_pop(gs.scissor, next_clip);
            }
        } else if let Some((d_verbs, d_coords, raw_dev_box)) =
            elements_to_device_path(expanded_bez.elements(), post_fwd)
        {
            let dev_box = clip_sh_box(raw_dev_box);
            if page.emit_clip_direct_path(
                d_verbs,
                d_coords,
                raw_dev_box,
                gs.scissor,
                false,
                next_clip,
            ) {
                page.emit_shading_quad(
                    paint_idx,
                    fwd_sh,
                    dev_box,
                    gs.scissor,
                    gs.blend_mode,
                    gs.group_slot,
                    eff_alpha,
                );
                page.emit_clip_pop(gs.scissor, next_clip);
            }
        }
        return;
    }

    let color = if (alpha_mul - 1.0).abs() > 1e-4 {
        let [r, g, b, a] = srgb_f32_to_u8(gs.stroke_rgb, eff_alpha);
        PrimitiveInstance::pack_straight_rgba8(r, g, b, a)
    } else {
        base_color
    };

    let max_slug_stroke_els = if page.prefer_cpu_direct_paths {
        512
    } else {
        4096
    };
    let mut prefer_direct_stroke = expanded_bez.elements().len() > max_slug_stroke_els;
    if page.prefer_cpu_direct_paths && !prefer_direct_stroke && expanded_bez.elements().len() >= 16
    {
        let bb = kurbo::Shape::bounding_box(&expanded_bez);
        let (p0x, p0y) = post_fwd.transform_point(bb.x0, bb.y0);
        let (p1x, p1y) = post_fwd.transform_point(bb.x1, bb.y0);
        let (p2x, p2y) = post_fwd.transform_point(bb.x0, bb.y1);
        let (p3x, p3y) = post_fwd.transform_point(bb.x1, bb.y1);
        let bw = p0x.max(p1x).max(p2x).max(p3x) - p0x.min(p1x).min(p2x).min(p3x);
        let bh = p0y.max(p1y).max(p2y).max(p3y) - p0y.min(p1y).min(p2y).min(p3y);
        if bw.max(bh) > 256.0 || bw * bh > 32_768.0 {
            prefer_direct_stroke = true;
        }
    }
    if !prefer_direct_stroke
        && let Some((origin, verbs, coords, h)) = normalize_and_hash_path(expanded_bez.elements())
        && let Some((header_idx, bbox_em)) = atlas.get_or_insert_outline(h, &verbs, &coords)
    {
        let fwd = post_fwd
            .pre_concat(Affine2DF64::translate(origin[0] as f64, origin[1] as f64))
            .to_f32();
        page.emit_slug_shape(
            header_idx,
            bbox_em,
            fwd,
            gs.scissor,
            gs.blend_mode,
            gs.group_slot,
            color,
            false,
            false,
            eff_alpha,
        );
        return;
    }
    // Mega-stroke fallback (strokes exceeding the curve atlas limit): emit as one
    // unified non-zero `DirectPath` so overlapping translucent strokes never double-blend.
    if let Some((d_verbs, d_coords, dev_box)) =
        elements_to_device_path(expanded_bez.elements(), post_fwd)
    {
        page.emit_direct_path(
            d_verbs,
            d_coords,
            dev_box,
            gs.scissor,
            gs.blend_mode,
            gs.group_slot,
            color,
            false,
            eff_alpha,
        );
    }
}
