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
        if matches!(self.els.last(), Some(PathEl::ClosePath)) {
            // ISO 32000-1 Table 59: `h` terminates the subpath leaving current point at `subpath_start`;
            // a subsequent segment begins a new subpath from that current point.
            self.els
                .push(PathEl::MoveTo(Point::new(self.cur.0, self.cur.1)));
            self.subpath_start = self.cur;
        }
        self.single_rect = None;
        self.els.push(PathEl::LineTo(Point::new(x, y)));
        self.cur = (x, y);
    }

    #[inline]
    pub fn quad_to(&mut self, x1: f64, y1: f64, x2: f64, y2: f64) {
        if !self.has_cur {
            self.move_to(x1, y1);
        } else if matches!(self.els.last(), Some(PathEl::ClosePath)) {
            self.els
                .push(PathEl::MoveTo(Point::new(self.cur.0, self.cur.1)));
            self.subpath_start = self.cur;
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
        } else if matches!(self.els.last(), Some(PathEl::ClosePath)) {
            self.els
                .push(PathEl::MoveTo(Point::new(self.cur.0, self.cur.1)));
            self.subpath_start = self.cur;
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
    if matches!(gs.fill_pattern, Some(crate::state::ActivePattern::Empty))
        || (gs.fill_pattern.is_none() && is_none_color_space(&gs.fill_cs))
    {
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
    // Unified geometry-driven precision rule shared by CPU and all 3 GPU backends:
    // route to `f16` `BandCurveAtlas` ONLY when `els.len() <= 512 && max_side <= 192 px && area <= 24_576 px²`
    // (guaranteeing `f16` ULP <= 0.19 px). Larger or denser paths route directly to exact `f32` `DirectPath`.
    let mut prefer_direct = path.els.len() > 512;
    if !prefer_direct && path.els.len() >= 4 {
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
        if max_side <= 192.0 {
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

/// Exact effective length added to a dash by its end-caps in a gap of length `off` (in device px).
/// - `LineCap::Butt`: `0.0`.
/// - `LineCap::Square`: rectangular extension of total length `w`, clamped to `off`.
/// - `LineCap::Round`: two semicircles of radius `r = w / 2` have area `(π / 4) * w²` when
///   `off >= w`, and exact circle-lens overlap subtraction when `0 < off < w`.
#[inline]
fn dash_cap_effective_ext(line_cap: LineCap, stroke_width: f64, off: f64) -> f64 {
    let w = stroke_width.max(0.0);
    let gap = off.max(0.0);
    if w <= 0.0 || gap <= 0.0 {
        return 0.0;
    }
    match line_cap {
        LineCap::Butt => 0.0,
        LineCap::Square => w.min(gap),
        LineCap::Round => {
            if gap >= w {
                core::f64::consts::FRAC_PI_4 * w
            } else {
                // Two disks of radius `r = w/2` at center spacing `gap < 2r`:
                // union area inside the gap strip `[0, gap] × [-r, r]` divided by `w` equals:
                // `(w/2) * asin(gap / w) + (gap/2) * sqrt(1 - (gap / w)²)`,
                // smoothly matching `0` at `gap = 0` and `(π/4) * w` at `gap = w`.
                let t = (gap / w).clamp(0.0, 1.0);
                0.5 * w * t.asin() + 0.5 * gap * (1.0 - t * t).max(0.0).sqrt()
            }
        }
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
    let has_cap_dot = line_cap != LineCap::Butt;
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
    if period < 0.05 || est_cycles > 65_536.0 || !est_cycles.is_finite() {
        let mut covered = 0.0f64;
        let mut i = 0;
        while i + 1 < paired.len() {
            let on = paired[i];
            let off = paired[i + 1];
            let eff_on = if on > 0.0 || has_cap_dot {
                (on + dash_cap_effective_ext(line_cap, stroke_width, off)).min(on + off)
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
/// on microscopic subpixel dashes or `1e9`-pt lines!) and converting `[0 gap]` round/square-cap
/// dashes into tiny `1e-3` on-dashes so `kurbo` renders exact round dots / square dots per
/// ISO 32000-1 §8.4.3.6.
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
    let has_cap_dot = line_cap != LineCap::Butt;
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
    if period < 0.05 || est_cycles > 65_536.0 || !est_cycles.is_finite() {
        let mut covered = 0.0f64;
        let mut i = 0;
        while i + 1 < paired.len() {
            let on = paired[i];
            let off = paired[i + 1];
            let eff_on = if on > 0.0 || has_cap_dot {
                (on + dash_cap_effective_ext(line_cap, stroke_width, off)).min(on + off)
            } else {
                0.0
            };
            covered += eff_on;
            i += 2;
        }
        let duty = (covered / period).clamp(0.0, 1.0) as f32;
        return Err(duty);
    }

    if has_cap_dot {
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
            let had_seg = sub_elems.len() > 1;
            sub_elems.clear();
            if round_cap
                && had_seg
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

/// Liang-Barsky exact line-segment vs AABB clipping returning `(t0, t1) ⊆ [0, 1]` where
/// `p0 + t * (p1 - p0)` lies inside `[rx0, ry0, rx1, ry1]`.
#[inline]
fn clip_seg_to_rect(p0: (f64, f64), p1: (f64, f64), rect: [f64; 4]) -> Option<(f64, f64)> {
    let dx = p1.0 - p0.0;
    let dy = p1.1 - p0.1;
    let mut t0 = 0.0f64;
    let mut t1 = 1.0f64;
    let checks = [
        (-dx, p0.0 - rect[0]),
        (dx, rect[2] - p0.0),
        (-dy, p0.1 - rect[1]),
        (dy, rect[3] - p0.1),
    ];
    for (p, q) in checks {
        if p.abs() < 1e-12 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }
    (t0 <= t1).then_some((t0, t1))
}

#[inline]
fn push_ccw_poly(out: &mut BezPath, pts: &[(f64, f64)]) {
    if pts.len() < 3 {
        return;
    }
    let mut area2 = 0.0f64;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        area2 += a.0 * b.1 - b.0 * a.1;
    }
    if !area2.is_finite() || area2.abs() < 1e-12 {
        return;
    }
    if area2 > 0.0 {
        out.push(PathEl::MoveTo(Point::new(pts[0].0, pts[0].1)));
        for &p in &pts[1..] {
            out.push(PathEl::LineTo(Point::new(p.0, p.1)));
        }
    } else {
        out.push(PathEl::MoveTo(Point::new(
            pts[pts.len() - 1].0,
            pts[pts.len() - 1].1,
        )));
        for &p in pts[..pts.len() - 1].iter().rev() {
            out.push(PathEl::LineTo(Point::new(p.0, p.1)));
        }
    }
    out.push(PathEl::ClosePath);
}

#[inline]
fn push_ccw_circle(out: &mut BezPath, cx: f64, cy: f64, r: f64) {
    if !cx.is_finite() || !cy.is_finite() || !r.is_finite() || r <= 1e-6 {
        return;
    }
    const KAPPA: f64 = 0.552_284_749_830_793_6;
    let k = r * KAPPA;
    out.push(PathEl::MoveTo(Point::new(cx + r, cy)));
    out.push(PathEl::CurveTo(
        Point::new(cx + r, cy + k),
        Point::new(cx + k, cy + r),
        Point::new(cx, cy + r),
    ));
    out.push(PathEl::CurveTo(
        Point::new(cx - k, cy + r),
        Point::new(cx - r, cy + k),
        Point::new(cx - r, cy),
    ));
    out.push(PathEl::CurveTo(
        Point::new(cx - r, cy - k),
        Point::new(cx - k, cy - r),
        Point::new(cx, cy - r),
    ));
    out.push(PathEl::CurveTo(
        Point::new(cx + k, cy - r),
        Point::new(cx + r, cy - k),
        Point::new(cx + r, cy),
    ));
    out.push(PathEl::ClosePath);
}

/// Strictly positive-winding (`NonZero` union) polygonal stroker for straight-segment subpaths.
/// Eliminates inner-contour self-intersection holes produced by offset-curve strokers when
/// `half_width` exceeds the inscribed radius of a small closed polygon (e.g. thick bevel/round
/// joins on tiny rectangles or polygons).
fn stroke_straight_polygon_positive_winding(
    path: &[PathEl],
    half_w: f64,
    cap: LineCap,
    join: LineJoin,
    miter_limit: f64,
    cull_rect: [f64; 4],
) -> BezPath {
    let mut out = BezPath::new();
    let ml2 = (miter_limit.clamp(1.0, 1000.0)) * (miter_limit.clamp(1.0, 1000.0));
    let mut sub_pts: Vec<(f64, f64)> = Vec::new();
    let mut had_seg = false;

    let flush_sub =
        |out: &mut BezPath, sub_pts: &mut Vec<(f64, f64)>, closed: bool, had_seg: bool| {
            if sub_pts.is_empty() {
                return;
            }
            let mut bb = [
                f64::INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ];
            for &(x, y) in sub_pts.iter() {
                bb[0] = bb[0].min(x);
                bb[1] = bb[1].min(y);
                bb[2] = bb[2].max(x);
                bb[3] = bb[3].max(y);
            }
            if bb[2] < cull_rect[0]
                || bb[0] > cull_rect[2]
                || bb[3] < cull_rect[1]
                || bb[1] > cull_rect[3]
            {
                sub_pts.clear();
                return;
            }

            type DirSeg = ((f64, f64), (f64, f64), (f64, f64));
            let mut segs: smallvec::SmallVec<[DirSeg; 8]> = smallvec::SmallVec::new();
            for w in sub_pts.windows(2) {
                let a = w[0];
                let b = w[1];
                let len = (b.0 - a.0).hypot(b.1 - a.1);
                if len > 1e-7 && len.is_finite() {
                    segs.push((a, b, ((b.0 - a.0) / len, (b.1 - a.1) / len)));
                }
            }
            if closed && sub_pts.len() >= 2 {
                let a = *sub_pts.last().unwrap();
                let b = sub_pts[0];
                let len = (b.0 - a.0).hypot(b.1 - a.1);
                if len > 1e-7 && len.is_finite() {
                    segs.push((a, b, ((b.0 - a.0) / len, (b.1 - a.1) / len)));
                }
            }

            if segs.is_empty() {
                if had_seg && cap == LineCap::Round {
                    push_ccw_circle(out, sub_pts[0].0, sub_pts[0].1, half_w);
                }
                sub_pts.clear();
                return;
            }

            for &(a, b, u) in &segs {
                let nx = -u.1 * half_w;
                let ny = u.0 * half_w;
                push_ccw_poly(
                    out,
                    &[
                        (a.0 - nx, a.1 - ny),
                        (b.0 - nx, b.1 - ny),
                        (b.0 + nx, b.1 + ny),
                        (a.0 + nx, a.1 + ny),
                    ],
                );
            }

            let join_count = if closed {
                segs.len()
            } else {
                segs.len().saturating_sub(1)
            };
            for i in 0..join_count {
                let (_, v, u0) = segs[i];
                let (_, _, u1) = segs[(i + 1) % segs.len()];
                let cross = u0.0 * u1.1 - u0.1 * u1.0;
                let dot = u0.0 * u1.0 + u0.1 * u1.1;
                if cross.abs() < 1e-9 && dot > 0.0 {
                    continue;
                }
                match join {
                    LineJoin::Round => {
                        push_ccw_circle(out, v.0, v.1, half_w);
                    }
                    LineJoin::Bevel | LineJoin::Miter => {
                        let s = if cross >= 0.0 { -1.0 } else { 1.0 };
                        let o0 = (v.0 + s * (-u0.1) * half_w, v.1 + s * u0.0 * half_w);
                        let o1 = (v.0 + s * (-u1.1) * half_w, v.1 + s * u1.0 * half_w);
                        let use_miter = join == LineJoin::Miter
                            && cross.abs() > 1e-7
                            && (2.0 / (1.0 + dot).max(1e-12)) <= ml2;
                        if use_miter {
                            let t = ((o1.0 - o0.0) * u1.1 - (o1.1 - o0.1) * u1.0) / cross;
                            let m_pt = (o0.0 + t * u0.0, o0.1 + t * u0.1);
                            push_ccw_poly(out, &[v, o0, m_pt, o1]);
                        } else {
                            push_ccw_poly(out, &[v, o0, o1]);
                        }
                    }
                }
            }

            if !closed {
                let (start_p, _, start_u) = segs[0];
                let (_, end_p, end_u) = *segs.last().unwrap();
                match cap {
                    LineCap::Butt => {}
                    LineCap::Round => {
                        push_ccw_circle(out, start_p.0, start_p.1, half_w);
                        push_ccw_circle(out, end_p.0, end_p.1, half_w);
                    }
                    LineCap::Square => {
                        let sn = (-start_u.1 * half_w, start_u.0 * half_w);
                        let sd = (-start_u.0 * half_w, -start_u.1 * half_w);
                        push_ccw_poly(
                            out,
                            &[
                                (start_p.0 - sn.0, start_p.1 - sn.1),
                                (start_p.0 + sd.0 - sn.0, start_p.1 + sd.1 - sn.1),
                                (start_p.0 + sd.0 + sn.0, start_p.1 + sd.1 + sn.1),
                                (start_p.0 + sn.0, start_p.1 + sn.1),
                            ],
                        );
                        let en = (-end_u.1 * half_w, end_u.0 * half_w);
                        let ed = (end_u.0 * half_w, end_u.1 * half_w);
                        push_ccw_poly(
                            out,
                            &[
                                (end_p.0 - en.0, end_p.1 - en.1),
                                (end_p.0 + ed.0 - en.0, end_p.1 + ed.1 - en.1),
                                (end_p.0 + ed.0 + en.0, end_p.1 + ed.1 + en.1),
                                (end_p.0 + en.0, end_p.1 + en.1),
                            ],
                        );
                    }
                }
            }
            sub_pts.clear();
        };

    for &el in path {
        match el {
            PathEl::MoveTo(p) => {
                flush_sub(&mut out, &mut sub_pts, false, had_seg);
                sub_pts.push((p.x, p.y));
                had_seg = false;
            }
            PathEl::LineTo(p) => {
                sub_pts.push((p.x, p.y));
                had_seg = true;
            }
            PathEl::ClosePath => {
                had_seg = true;
                flush_sub(&mut out, &mut sub_pts, true, had_seg);
                had_seg = false;
            }
            _ => {}
        }
    }
    flush_sub(&mut out, &mut sub_pts, false, had_seg);
    out
}

/// Fast exact phase-preserving analytical dasher for paths composed strictly of straight
/// single-segment subpaths (`m l`): clips each segment to `cull_rect` via Liang-Barsky while
/// advancing dash phase by `t_enter * seg_len`, deduplicates identical segments inside a single
/// `S` operator, and emits positive-winding dash contours directly.
#[allow(clippy::too_many_arguments)]
fn try_stroke_dashed_straight_segments(
    els: &[PathEl],
    ctm: Affine2DF64,
    dev_lw: f64,
    cap: LineCap,
    raw_dashes: &[f32],
    raw_phase: f32,
    scale: f64,
    cull_rect: [f64; 4],
) -> Option<(BezPath, f32)> {
    // Verify the path consists solely of single-segment straight subpaths (`m l`).
    type StraightSeg = ((f64, f64), (f64, f64), f64);
    let mut segs: Vec<StraightSeg> = Vec::new();
    let mut seen: std::collections::HashSet<(u64, u64, u64, u64)> =
        std::collections::HashSet::new();
    let mut cur_start: Option<(f64, f64)> = None;
    let mut seg_in_sub = 0u8;
    let mut total_visible_len = 0.0f64;
    for &el in els {
        match el {
            PathEl::MoveTo(p) => {
                cur_start = Some(ctm.transform_point(p.x, p.y));
                seg_in_sub = 0;
            }
            PathEl::LineTo(p) => {
                if seg_in_sub > 0 {
                    return None;
                }
                let a = cur_start?;
                let b = ctm.transform_point(p.x, p.y);
                seg_in_sub = 1;
                let seg_len = (b.0 - a.0).hypot(b.1 - a.1);
                if !seg_len.is_finite() || seg_len <= 1e-7 {
                    continue;
                }
                let Some((t0, t1)) = clip_seg_to_rect(a, b, cull_rect) else {
                    continue;
                };
                let q0 = (a.0 + t0 * (b.0 - a.0), a.1 + t0 * (b.1 - a.1));
                let q1 = (a.0 + t1 * (b.0 - a.0), a.1 + t1 * (b.1 - a.1));
                let vis_len = (q1.0 - q0.0).hypot(q1.1 - q0.1);
                if vis_len <= 1e-7 {
                    continue;
                }
                // Deduplicate identical segments within the same `S` operator (ISO 32000-1 §8.5.3.2).
                let key = (
                    (q0.0 * 1024.0).round().to_bits(),
                    (q0.1 * 1024.0).round().to_bits(),
                    (q1.0 * 1024.0).round().to_bits(),
                    (q1.1 * 1024.0).round().to_bits(),
                );
                if seen.insert(key) {
                    total_visible_len += vis_len;
                    segs.push((q0, q1, t0 * seg_len));
                }
            }
            _ => return None,
        }
    }
    let mut out = BezPath::new();
    if segs.is_empty() {
        return Some((out, 1.0));
    }
    let half_w = dev_lw * 0.5;
    let emit_dash_seg = |out: &mut BezPath, a: (f64, f64), b: (f64, f64), u: (f64, f64)| {
        let nx = -u.1 * half_w;
        let ny = u.0 * half_w;
        let (a_eff, b_eff) = if cap == LineCap::Square {
            (
                (a.0 - u.0 * half_w, a.1 - u.1 * half_w),
                (b.0 + u.0 * half_w, b.1 + u.1 * half_w),
            )
        } else {
            (a, b)
        };
        if (b_eff.0 - a_eff.0).hypot(b_eff.1 - a_eff.1) > 1e-7 {
            push_ccw_poly(
                out,
                &[
                    (a_eff.0 - nx, a_eff.1 - ny),
                    (b_eff.0 - nx, b_eff.1 - ny),
                    (b_eff.0 + nx, b_eff.1 + ny),
                    (a_eff.0 + nx, a_eff.1 + ny),
                ],
            );
        }
        if cap == LineCap::Round {
            push_ccw_circle(out, a.0, a.1, half_w);
            if (b.0 - a.0).hypot(b.1 - a.1) > 1e-7 {
                push_ccw_circle(out, b.0, b.1, half_w);
            }
        }
    };

    match sanitize_dashes(
        raw_dashes,
        raw_phase,
        scale as f32,
        total_visible_len,
        cap,
        dev_lw,
    ) {
        Ok(Some((base_phase, dashes))) => {
            let paired: Vec<f64> = if dashes.len() % 2 == 1 {
                let mut v = Vec::with_capacity(dashes.len() * 2);
                v.extend_from_slice(&dashes);
                v.extend_from_slice(&dashes);
                v
            } else {
                dashes
            };
            let period: f64 = paired.iter().sum();
            if period <= 1e-9 {
                return None;
            }
            for (q0, q1, phase_shift) in segs {
                let vis_len = (q1.0 - q0.0).hypot(q1.1 - q0.1);
                let u = ((q1.0 - q0.0) / vis_len, (q1.1 - q0.1) / vis_len);
                let mut p = (base_phase + phase_shift).rem_euclid(period);
                let mut idx = 0usize;
                while idx < paired.len() && p >= paired[idx] {
                    p -= paired[idx];
                    idx += 1;
                }
                if idx >= paired.len() {
                    idx = 0;
                    p = 0.0;
                }
                let mut s = 0.0f64;
                let mut rem_in_seg = paired[idx] - p;
                let mut on = (idx & 1) == 0;
                while s < vis_len - 1e-9 {
                    let step = rem_in_seg.min(vis_len - s);
                    if on && (step > 1e-7 || cap != LineCap::Butt) {
                        let a = (q0.0 + u.0 * s, q0.1 + u.1 * s);
                        let b = (q0.0 + u.0 * (s + step), q0.1 + u.1 * (s + step));
                        emit_dash_seg(&mut out, a, b, u);
                    }
                    s += step;
                    idx = (idx + 1) % paired.len();
                    rem_in_seg = paired[idx];
                    on = (idx & 1) == 0;
                }
            }
            Some((out, 1.0))
        }
        Ok(None) => {
            for (q0, q1, _) in segs {
                let vis_len = (q1.0 - q0.0).hypot(q1.1 - q0.1);
                let u = ((q1.0 - q0.0) / vis_len, (q1.1 - q0.1) / vis_len);
                emit_dash_seg(&mut out, q0, q1, u);
            }
            Some((out, 1.0))
        }
        Err(duty) => {
            if duty <= 1e-4 {
                return Some((out, 0.0));
            }
            for (q0, q1, _) in segs {
                let vis_len = (q1.0 - q0.0).hypot(q1.1 - q0.1);
                let u = ((q1.0 - q0.0) / vis_len, (q1.1 - q0.1) / vis_len);
                emit_dash_seg(&mut out, q0, q1, u);
            }
            Some((out, duty))
        }
    }
}

/// Reverse every subpath of `src` in-place order, flipping its winding number at every point
/// (`w(p) -> -w(p)`) and negating `kurbo::Shape::area()`.
fn reverse_bezpath_subpaths(src: &BezPath) -> BezPath {
    enum Seg {
        Line(Point, Point),
        Quad(Point, Point, Point),
        Cubic(Point, Point, Point, Point),
    }
    let mut out = BezPath::new();
    let mut segs: Vec<Seg> = Vec::new();
    let mut start = Point::ZERO;
    let mut cur = Point::ZERO;
    let mut has_cur = false;
    let flush = |out: &mut BezPath, segs: &mut Vec<Seg>, closed: bool, start: Point, cur: Point| {
        if closed && (cur.x - start.x).hypot(cur.y - start.y) > 1e-9 {
            segs.push(Seg::Line(cur, start));
        }
        if segs.is_empty() {
            return;
        }
        let end_pt = match segs.last().unwrap() {
            Seg::Line(_, b) | Seg::Quad(_, _, b) | Seg::Cubic(_, _, _, b) => *b,
        };
        out.push(PathEl::MoveTo(end_pt));
        for s in segs.drain(..).rev() {
            match s {
                Seg::Line(a, _) => out.push(PathEl::LineTo(a)),
                Seg::Quad(a, c1, _) => out.push(PathEl::QuadTo(c1, a)),
                Seg::Cubic(a, c1, c2, _) => out.push(PathEl::CurveTo(c2, c1, a)),
            }
        }
        if closed {
            out.push(PathEl::ClosePath);
        }
    };
    for &el in src.elements() {
        match el {
            PathEl::MoveTo(p) => {
                if has_cur {
                    flush(&mut out, &mut segs, false, start, cur);
                }
                start = p;
                cur = p;
                has_cur = true;
            }
            PathEl::LineTo(p) => {
                segs.push(Seg::Line(cur, p));
                cur = p;
            }
            PathEl::QuadTo(p1, p2) => {
                segs.push(Seg::Quad(cur, p1, p2));
                cur = p2;
            }
            PathEl::CurveTo(p1, p2, p3) => {
                segs.push(Seg::Cubic(cur, p1, p2, p3));
                cur = p3;
            }
            PathEl::ClosePath => {
                if has_cur {
                    flush(&mut out, &mut segs, true, start, cur);
                    cur = start;
                }
            }
        }
    }
    if has_cur {
        flush(&mut out, &mut segs, false, start, cur);
    }
    out
}

/// Emit an exact single-pass boolean union (`Fill ∪ Stroke`) as one analytical `DirectPath`
/// for same-color opaque `2 Tr` (Fill + Stroke) text glyphs, eliminating both `SrcOver`
/// alpha-conflation along edges and subpixel phase/RGSS quantization mismatches.
pub fn transduce_glyph_fill_stroke_union(
    path: &TransducePathBuilder,
    stroke_gs: &GraphicsState,
    fill_color: u32,
    page: &mut TransducedPage,
) -> bool {
    if path.is_empty() || stroke_gs.scissor.is_empty() {
        return true;
    }
    let is_iso = stroke_gs.ctm.is_isotropic();
    let has_dash =
        !stroke_gs.dash_array.is_empty() && stroke_gs.dash_array.iter().any(|&v| v > 0.0);
    if !is_iso || has_dash {
        return false;
    }
    let scale = stroke_gs.ctm.isotropic_scale();
    if !scale.is_finite() || scale < 1e-7 {
        return true;
    }
    let dev_lw = if stroke_gs.line_width <= 0.0 {
        1.0
    } else {
        (stroke_gs.line_width as f64 * scale).clamp(1e-3, 65_536.0)
    };
    let dev_pad = (dev_lw * (stroke_gs.miter_limit.clamp(1.0, 20.0) as f64) + 16.0).min(65_536.0);
    let cull_rect = [
        stroke_gs.scissor.x0 as f64 - dev_pad,
        stroke_gs.scissor.y0 as f64 - dev_pad,
        stroke_gs.scissor.x1 as f64 + dev_pad,
        stroke_gs.scissor.y1 as f64 + dev_pad,
    ];

    let mut dev_fill = BezPath::new();
    let tx = |p: Point| -> Point {
        let (x, y) = stroke_gs.ctm.transform_point(p.x, p.y);
        Point::new(x, y)
    };
    for &el in &path.els {
        match el {
            PathEl::MoveTo(p) => dev_fill.push(PathEl::MoveTo(tx(p))),
            PathEl::LineTo(p) => dev_fill.push(PathEl::LineTo(tx(p))),
            PathEl::QuadTo(p1, p2) => dev_fill.push(PathEl::QuadTo(tx(p1), tx(p2))),
            PathEl::CurveTo(p1, p2, p3) => {
                dev_fill.push(PathEl::CurveTo(tx(p1), tx(p2), tx(p3)));
            }
            PathEl::ClosePath => dev_fill.push(PathEl::ClosePath),
        }
    }
    if kurbo::Shape::area(&dev_fill) < 0.0 {
        dev_fill = reverse_bezpath_subpaths(&dev_fill);
    }

    let stroke_bez = if !path.has_curves {
        stroke_straight_polygon_positive_winding(
            dev_fill.elements(),
            dev_lw * 0.5,
            stroke_gs.line_cap,
            stroke_gs.line_join,
            stroke_gs.miter_limit as f64,
            cull_rect,
        )
    } else {
        let cap = match stroke_gs.line_cap {
            LineCap::Butt => Cap::Butt,
            LineCap::Round => Cap::Round,
            LineCap::Square => Cap::Square,
        };
        let join = match stroke_gs.line_join {
            LineJoin::Miter => Join::Miter,
            LineJoin::Round => Join::Round,
            LineJoin::Bevel => Join::Bevel,
        };
        let style = Stroke::new(dev_lw)
            .with_caps(cap)
            .with_join(join)
            .with_miter_limit(stroke_gs.miter_limit.clamp(1.0, 1000.0) as f64);
        let tol = 0.05_f64.max(dev_lw * 1e-4);
        let sb = kurbo::stroke(
            dev_fill.elements().iter().copied(),
            &style,
            &kurbo::StrokeOpts::default(),
            tol,
        );
        if kurbo::Shape::area(&sb) < 0.0 {
            reverse_bezpath_subpaths(&sb)
        } else {
            sb
        }
    };

    for &el in stroke_bez.elements() {
        dev_fill.push(el);
    }

    if let Some((d_verbs, d_coords, dev_box)) =
        elements_to_device_path(dev_fill.elements(), Affine2DF64::IDENTITY)
    {
        page.emit_direct_path(
            d_verbs,
            d_coords,
            dev_box,
            stroke_gs.scissor,
            stroke_gs.blend_mode,
            stroke_gs.group_slot,
            fill_color,
            false,
            stroke_gs.fill_alpha,
        );
    }
    true
}

/// Expand a stroked path into its filled outline `TransducePathBuilder`, post-expansion CTM,
/// and subpixel dash-duty opacity multiplier (used when painting strokes with a Type 1 Tiling
/// Pattern so the pattern tiles across the exact expanded stroke geometry).
pub fn expand_stroke_to_fill_path(
    path: &TransducePathBuilder,
    gs: &GraphicsState,
    allow_hairline_snap: bool,
) -> Option<(TransducePathBuilder, Affine2DF64, f32)> {
    if path.is_empty() || gs.scissor.is_empty() {
        return None;
    }
    let max_sv = gs.ctm.max_singular_value();
    if !max_sv.is_finite() || max_sv < 1e-7 {
        return None;
    }
    let is_iso = gs.ctm.is_isotropic();
    let round_cap = gs.line_cap == LineCap::Round;
    let has_dash = !gs.dash_array.is_empty() && gs.dash_array.iter().any(|&v| v > 0.0);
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
    let pad_dev = ((gs.line_width.max(1.0) as f64) * max_sv).clamp(2.0, 65_536.0) + 4.0;
    let cull_rect = [
        gs.scissor.x0 as f64 - pad_dev,
        gs.scissor.y0 as f64 - pad_dev,
        gs.scissor.x1 as f64 + pad_dev,
        gs.scissor.y1 as f64 + pad_dev,
    ];

    let (expanded_bez, post_fwd, alpha_mul): (BezPath, Affine2DF64, f32) = if is_iso {
        let scale = gs.ctm.isotropic_scale();
        let raw_w = ((gs.line_width as f64) * scale).clamp(1e-3, 65_536.0);
        let dev_lw = if gs.line_width <= 0.0
            || (allow_hairline_snap
                && (0.10..1.0).contains(&raw_w)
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
            return None;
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
                        return None;
                    }
                    duty_mul = duty;
                }
            }
        }
        let out = if !has_dash && !path.has_curves {
            stroke_straight_polygon_positive_winding(
                dev_path.elements(),
                dev_lw * 0.5,
                gs.line_cap,
                gs.line_join,
                gs.miter_limit as f64,
                cull_rect,
            )
        } else {
            let tol = 0.25_f64.max(dev_lw * 1e-4);
            kurbo::stroke(
                dev_path.elements().iter().copied(),
                &style,
                &kurbo::StrokeOpts::default(),
                tol,
            )
        };
        (out, Affine2DF64::IDENTITY, duty_mul)
    } else {
        let user_lw = if gs.line_width <= 0.0 {
            1.0 / max_sv
        } else {
            (gs.line_width as f64).min(65_536.0 / max_sv)
        };
        let (user_path, total_len) =
            prepare_stroke_path(&path.els, round_cap, None, gs.ctm, cull_rect);
        if user_path.elements().is_empty() {
            return None;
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
                        return None;
                    }
                    duty_mul = duty;
                }
            }
        }
        let tol = (0.05 / max_sv).clamp(1e-5, 0.25).max(user_lw * 1e-4);
        let out = kurbo::stroke(
            user_path.elements().iter().copied(),
            &style,
            &kurbo::StrokeOpts::default(),
            tol,
        );
        (out, gs.ctm, duty_mul)
    };

    let mut pb = TransducePathBuilder::default();
    for &el in expanded_bez.elements() {
        match el {
            PathEl::MoveTo(p) => pb.move_to(p.x, p.y),
            PathEl::LineTo(p) => pb.line_to(p.x, p.y),
            PathEl::QuadTo(p1, p2) => pb.quad_to(p1.x, p1.y, p2.x, p2.y),
            PathEl::CurveTo(p1, p2, p3) => pb.curve_to(p1.x, p1.y, p2.x, p2.y, p3.x, p3.y),
            PathEl::ClosePath => pb.close(),
        }
    }
    if pb.is_empty() {
        return None;
    }
    Some((pb, post_fwd, alpha_mul))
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
    transduce_stroke_path_opts(path, gs, atlas, page, true);
}

/// Same as `transduce_stroke_path`, with explicit control over axis-aligned hairline snapping
/// (disabled for `Tr = 1/2/5/6` stroked text outlines so subpixel fake-bold strokes keep their exact width).
pub fn transduce_stroke_path_opts(
    path: &TransducePathBuilder,
    gs: &GraphicsState,
    atlas: &BandCurveAtlas,
    page: &mut TransducedPage,
    allow_hairline_snap: bool,
) {
    if path.is_empty() || gs.scissor.is_empty() {
        return;
    }
    if matches!(gs.stroke_pattern, Some(crate::state::ActivePattern::Empty))
        || (gs.stroke_pattern.is_none() && is_none_color_space(&gs.stroke_cs))
    {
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
            if allow_hairline_snap
                && (0.10..1.0).contains(&raw_w)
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
        let mut sub_had_seg = false;

        let flush_zero = |segs: &mut smallvec::SmallVec<[([f32; 2], [f32; 2]); 16]>,
                          has_cur: bool,
                          sub_has_len: bool,
                          sub_had_seg: bool,
                          start: [f32; 2],
                          round_cap: bool,
                          segs_in_subpath: &mut u32,
                          max_segs: &mut u32| {
            if has_cur
                && !sub_has_len
                && sub_had_seg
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
                        sub_had_seg,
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
                    sub_had_seg = false;
                }
                PathEl::LineTo(p) => {
                    if has_cur {
                        sub_had_seg = true;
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
                    if has_cur {
                        sub_had_seg = true;
                        if (cur[0] - start[0]).hypot(cur[1] - start[1]) > 1e-5 {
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
                    }
                    flush_zero(
                        &mut segs,
                        has_cur,
                        sub_has_len,
                        sub_had_seg,
                        start,
                        round_cap,
                        &mut segs_in_subpath,
                        &mut max_segs_in_subpath,
                    );
                    cur = start;
                    has_cur = false;
                    sub_has_len = false;
                    sub_had_seg = false;
                }
                _ => {}
            }
        }
        flush_zero(
            &mut segs,
            has_cur,
            sub_has_len,
            sub_had_seg,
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
                || (allow_hairline_snap
                    && (0.10..1.0).contains(&raw_lw)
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
        if has_dash && !path.has_curves {
            let dev_lw = if gs.line_width <= 0.0 { 1.0 } else { raw_w };
            if let Some((out, duty)) = try_stroke_dashed_straight_segments(
                &path.els,
                gs.ctm,
                dev_lw,
                gs.line_cap,
                &gs.dash_array,
                gs.dash_phase,
                scale,
                cull_rect,
            ) {
                if out.elements().is_empty() || duty <= 1e-4 {
                    return;
                }
                (out, Affine2DF64::IDENTITY, duty)
            } else {
                let (dev_path, total_len) =
                    prepare_stroke_path(&path.els, round_cap, Some(gs.ctm), gs.ctm, cull_rect);
                if dev_path.elements().is_empty() {
                    return;
                }
                let mut style = Stroke::new(dev_lw)
                    .with_caps(cap)
                    .with_join(join)
                    .with_miter_limit(gs.miter_limit.clamp(1.0, 1000.0) as f64);
                let mut use_positive_poly = false;
                let mut duty_mul = 1.0f32;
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
                    Ok(None) => {
                        use_positive_poly = true;
                    }
                    Err(duty) => {
                        if duty <= 1e-4 {
                            return;
                        }
                        duty_mul = duty;
                        use_positive_poly = true;
                    }
                }
                let out = if use_positive_poly {
                    stroke_straight_polygon_positive_winding(
                        dev_path.elements(),
                        dev_lw * 0.5,
                        gs.line_cap,
                        gs.line_join,
                        gs.miter_limit as f64,
                        cull_rect,
                    )
                } else {
                    let tol = 0.05_f64.max(dev_lw * 1e-4);
                    kurbo::stroke(
                        dev_path.elements().iter().copied(),
                        &style,
                        &kurbo::StrokeOpts::default(),
                        tol,
                    )
                };
                (out, Affine2DF64::IDENTITY, duty_mul)
            }
        } else if !has_dash && !path.has_curves {
            // Strictly positive-winding polygonal expansion for undashed straight-edge paths:
            // immune to inner-contour self-intersection holes when `line_width` exceeds polygon size.
            let dev_lw = if gs.line_width <= 0.0
                || (allow_hairline_snap
                    && (0.10..1.0).contains(&raw_w)
                    && path.els.len() < 1024
                    && is_axis_aligned_stroke(&path.els, gs.ctm))
            {
                1.0
            } else {
                raw_w
            };
            let (dev_path, _) =
                prepare_stroke_path(&path.els, round_cap, Some(gs.ctm), gs.ctm, cull_rect);
            if dev_path.elements().is_empty() {
                return;
            }
            let out = stroke_straight_polygon_positive_winding(
                dev_path.elements(),
                dev_lw * 0.5,
                gs.line_cap,
                gs.line_join,
                gs.miter_limit as f64,
                cull_rect,
            );
            if out.elements().is_empty() {
                return;
            }
            (out, Affine2DF64::IDENTITY, 1.0)
        } else if !has_dash
            && gs.line_width > 0.0
            && raw_w >= 1.0
            && (0.05..=200.0).contains(&scale)
        {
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
                || (!has_dash
                    && allow_hairline_snap
                    && (0.10..1.0).contains(&raw_w)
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
            let tol = 0.05_f64.max(dev_lw * 1e-4);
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
        let tol = (0.05 / max_sv).clamp(1e-5, 0.25).max(user_lw * 1e-4);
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

    // Keep `gs.stroke_alpha` as opacity `q` and pass `alpha_mul` (subpixel dash duty) separately
    // via `shape_scale` (`aux_f16[2]`) so knockout groups (`B`/`b`) knock out only the dashed fraction!
    let color = base_color;
    let stroke_opacity = gs.stroke_alpha;

    let mut prefer_direct_stroke = expanded_bez.elements().len() > 512;
    if !prefer_direct_stroke && expanded_bez.elements().len() >= 16 {
        let bb = kurbo::Shape::bounding_box(&expanded_bez);
        let (p0x, p0y) = post_fwd.transform_point(bb.x0, bb.y0);
        let (p1x, p1y) = post_fwd.transform_point(bb.x1, bb.y0);
        let (p2x, p2y) = post_fwd.transform_point(bb.x0, bb.y1);
        let (p3x, p3y) = post_fwd.transform_point(bb.x1, bb.y1);
        let bw = p0x.max(p1x).max(p2x).max(p3x) - p0x.min(p1x).min(p2x).min(p3x);
        let bh = p0y.max(p1y).max(p2y).max(p3y) - p0y.min(p1y).min(p2y).min(p3y);
        if bw.max(bh) > 192.0 || bw * bh > 24_576.0 {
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
            stroke_opacity,
        );
        page.set_last_instance_shape_scale(alpha_mul);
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
            stroke_opacity,
        );
        page.set_last_instance_shape_scale(alpha_mul);
    }
}
