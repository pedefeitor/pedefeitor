use bytemuck::{Pod, Zeroable};

/// 2D affine transform `[a, b, c, d, e, f]` matching PDF `cm` matrix order:
/// `x' = a*x + c*y + e`, `y' = b*x + d*y + f`.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Pod, Zeroable)]
pub struct Affine2D(pub [f32; 6]);

impl Default for Affine2D {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Affine2D {
    pub const IDENTITY: Self = Self([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);

    #[inline]
    pub const fn new(a: f32, b: f32, c: f32, d: f32, e: f32, f: f32) -> Self {
        Self([a, b, c, d, e, f])
    }

    #[inline]
    pub const fn translate(tx: f32, ty: f32) -> Self {
        Self([1.0, 0.0, 0.0, 1.0, tx, ty])
    }

    #[inline]
    pub const fn scale(sx: f32, sy: f32) -> Self {
        Self([sx, 0.0, 0.0, sy, 0.0, 0.0])
    }

    /// PDF concatenation: `new_ctm = lhs * self` (applying `lhs` before `self`, i.e., `cm` operator:
    /// `CTM' = M * CTM` in row-vector convention `[x y 1] * M * CTM`).
    /// Wait: in PDF spec 8.3.3, `cm` computes `CTM_new = M × CTM_old` in row-vector notation,
    /// which transforms a user point `p` by `M` first, then by `CTM_old`!
    /// Here `self.pre_concat(m)` computes `m` applied first, then `self`.
    #[inline]
    pub fn pre_concat(self, m: Self) -> Self {
        let [a1, b1, c1, d1, e1, f1] = m.0;
        let [a2, b2, c2, d2, e2, f2] = self.0;
        Self([
            a1 * a2 + b1 * c2,
            a1 * b2 + b1 * d2,
            c1 * a2 + d1 * c2,
            c1 * b2 + d1 * d2,
            e1 * a2 + f1 * c2 + e2,
            e1 * b2 + f1 * d2 + f2,
        ])
    }

    #[inline]
    pub fn transform_point(self, x: f32, y: f32) -> (f32, f32) {
        let [a, b, c, d, e, f] = self.0;
        (a * x + c * y + e, b * x + d * y + f)
    }

    #[inline]
    pub fn transform_vec(self, dx: f32, dy: f32) -> (f32, f32) {
        let [a, b, c, d, _, _] = self.0;
        (a * dx + c * dy, b * dx + d * dy)
    }

    #[inline]
    pub fn determinant(self) -> f32 {
        let [a, b, c, d, _, _] = self.0;
        a * d - b * c
    }

    #[inline]
    pub fn inverse(self) -> Option<Self> {
        let [a, b, c, d, e, f] = self.0;
        let det = a * d - b * c;
        if det.abs() < 1e-12 || !det.is_finite() {
            return None;
        }
        let inv = 1.0 / det;
        Some(Self([
            d * inv,
            -b * inv,
            -c * inv,
            a * inv,
            (c * f - d * e) * inv,
            (b * e - a * f) * inv,
        ]))
    }

    /// True if the linear 2x2 part is a uniform scale + rotation/reflection (no shear or unequal scaling).
    #[inline]
    pub fn is_isotropic(self) -> bool {
        let [a, b, c, d, _, _] = self.0;
        let len0_sq = a * a + b * b;
        let len1_sq = c * c + d * d;
        let dot = a * c + b * d;
        let tol = 1e-4 * (len0_sq + len1_sq).max(1.0);
        (len0_sq - len1_sq).abs() <= tol && dot.abs() <= tol
    }

    /// Uniform scale factor when `is_isotropic()` is true.
    #[inline]
    pub fn isotropic_scale(self) -> f32 {
        let [a, b, _, _, _, _] = self.0;
        (a * a + b * b).sqrt()
    }

    /// Largest singular value (operator 2-norm) of the linear 2x2 part.
    /// Used to scale user-space stroke tolerance under anisotropic/sheared CTMs.
    #[inline]
    pub fn max_singular_value(self) -> f32 {
        let [a, b, c, d, _, _] = self.0;
        let s1 = a * a + b * b + c * c + d * d;
        let det = a * d - b * c;
        let disc = (s1 * s1 - 4.0 * det * det).max(0.0).sqrt();
        (0.5 * (s1 + disc)).max(0.0).sqrt()
    }

    /// True if axis-aligned (no rotation or shear: `b == 0 && c == 0` or `a == 0 && d == 0`).
    #[inline]
    pub fn is_axis_aligned(self) -> bool {
        let [a, b, c, d, _, _] = self.0;
        let eps = 1e-5;
        (b.abs() <= eps && c.abs() <= eps) || (a.abs() <= eps && d.abs() <= eps)
    }

    #[inline]
    pub fn transform_rect(self, r: RectF32) -> RectF32 {
        let p0 = self.transform_point(r.x0, r.y0);
        let p1 = self.transform_point(r.x1, r.y0);
        let p2 = self.transform_point(r.x0, r.y1);
        let p3 = self.transform_point(r.x1, r.y1);
        RectF32 {
            x0: p0.0.min(p1.0).min(p2.0).min(p3.0),
            y0: p0.1.min(p1.1).min(p2.1).min(p3.1),
            x1: p0.0.max(p1.0).max(p2.0).max(p3.0),
            y1: p0.1.max(p1.1).max(p2.1).max(p3.1),
        }
    }
    #[inline]
    pub fn to_f64(self) -> Affine2DF64 {
        let [a, b, c, d, e, f] = self.0;
        Affine2DF64([a as f64, b as f64, c as f64, d as f64, e as f64, f as f64])
    }
}

/// High-precision `f64` 2D affine transform `[a, b, c, d, e, f]` matching PDF `cm` matrix order:
/// `x' = a*x + c*y + e`, `y' = b*x + d*y + f`.
/// Preserves full 53-bit mantissa accuracy across extreme zoom chains (`10^20x` patterns,
/// deep fractal shading domains, and 381 km `/UserUnit` CAD sheets).
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Pod, Zeroable)]
pub struct Affine2DF64(pub [f64; 6]);

impl Default for Affine2DF64 {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Affine2DF64 {
    pub const IDENTITY: Self = Self([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);

    #[inline]
    pub const fn new(a: f64, b: f64, c: f64, d: f64, e: f64, f: f64) -> Self {
        Self([a, b, c, d, e, f])
    }

    #[inline]
    pub const fn translate(tx: f64, ty: f64) -> Self {
        Self([1.0, 0.0, 0.0, 1.0, tx, ty])
    }

    #[inline]
    pub const fn scale(sx: f64, sy: f64) -> Self {
        Self([sx, 0.0, 0.0, sy, 0.0, 0.0])
    }

    #[inline]
    pub fn pre_concat(self, m: Self) -> Self {
        let [a1, b1, c1, d1, e1, f1] = m.0;
        let [a2, b2, c2, d2, e2, f2] = self.0;
        Self([
            a1 * a2 + b1 * c2,
            a1 * b2 + b1 * d2,
            c1 * a2 + d1 * c2,
            c1 * b2 + d1 * d2,
            e1 * a2 + f1 * c2 + e2,
            e1 * b2 + f1 * d2 + f2,
        ])
    }

    #[inline]
    pub fn transform_point(self, x: f64, y: f64) -> (f64, f64) {
        let [a, b, c, d, e, f] = self.0;
        (a * x + c * y + e, b * x + d * y + f)
    }

    #[inline]
    pub fn transform_vec(self, dx: f64, dy: f64) -> (f64, f64) {
        let [a, b, c, d, _, _] = self.0;
        (a * dx + c * dy, b * dx + d * dy)
    }

    #[inline]
    pub fn determinant(self) -> f64 {
        let [a, b, c, d, _, _] = self.0;
        a * d - b * c
    }

    #[inline]
    pub fn inverse(self) -> Option<Self> {
        let [a, b, c, d, e, f] = self.0;
        let det = a * d - b * c;
        if det == 0.0 || !det.is_finite() {
            return None;
        }
        let inv = 1.0 / det;
        if !inv.is_finite() {
            return None;
        }
        Some(Self([
            d * inv,
            -b * inv,
            -c * inv,
            a * inv,
            (c * f - d * e) * inv,
            (b * e - a * f) * inv,
        ]))
    }

    #[inline]
    pub fn is_isotropic(self) -> bool {
        let [a, b, c, d, _, _] = self.0;
        let len0_sq = a * a + b * b;
        let len1_sq = c * c + d * d;
        let dot = a * c + b * d;
        let tol = 1e-4 * (len0_sq + len1_sq).max(1.0);
        (len0_sq - len1_sq).abs() <= tol && dot.abs() <= tol
    }

    #[inline]
    pub fn isotropic_scale(self) -> f64 {
        let [a, b, _, _, _, _] = self.0;
        a.hypot(b)
    }

    #[inline]
    pub fn max_singular_value(self) -> f64 {
        let [a, b, c, d, _, _] = self.0;
        let s1 = a * a + b * b + c * c + d * d;
        let det = a * d - b * c;
        let disc = (s1 * s1 - 4.0 * det * det).max(0.0).sqrt();
        (0.5 * (s1 + disc)).max(0.0).sqrt()
    }

    #[inline]
    pub fn is_axis_aligned(self) -> bool {
        let [a, b, c, d, _, _] = self.0;
        let scale = a.abs().max(b.abs()).max(c.abs()).max(d.abs()).max(1.0);
        let eps = 1e-5 * scale;
        (b.abs() <= eps && c.abs() <= eps) || (a.abs() <= eps && d.abs() <= eps)
    }

    #[inline]
    pub fn transform_rect_f32(self, r: RectF32) -> RectF32 {
        let p0 = self.transform_point(r.x0 as f64, r.y0 as f64);
        let p1 = self.transform_point(r.x1 as f64, r.y0 as f64);
        let p2 = self.transform_point(r.x0 as f64, r.y1 as f64);
        let p3 = self.transform_point(r.x1 as f64, r.y1 as f64);
        RectF32 {
            x0: p0.0.min(p1.0).min(p2.0).min(p3.0) as f32,
            y0: p0.1.min(p1.1).min(p2.1).min(p3.1) as f32,
            x1: p0.0.max(p1.0).max(p2.0).max(p3.0) as f32,
            y1: p0.1.max(p1.1).max(p2.1).max(p3.1) as f32,
        }
    }

    #[inline]
    pub fn to_f32(self) -> Affine2D {
        let [a, b, c, d, e, f] = self.0;
        Affine2D([a as f32, b as f32, c as f32, d as f32, e as f32, f as f32])
    }
}
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Default, Pod, Zeroable)]
pub struct RectF32 {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

impl RectF32 {
    pub const EMPTY: Self = Self {
        x0: f32::INFINITY,
        y0: f32::INFINITY,
        x1: f32::NEG_INFINITY,
        y1: f32::NEG_INFINITY,
    };

    #[inline]
    pub const fn new(x0: f32, y0: f32, x1: f32, y1: f32) -> Self {
        Self { x0, y0, x1, y1 }
    }

    #[inline]
    pub fn normalized(self) -> Self {
        Self {
            x0: self.x0.min(self.x1),
            y0: self.y0.min(self.y1),
            x1: self.x0.max(self.x1),
            y1: self.y0.max(self.y1),
        }
    }

    #[inline]
    pub fn width(self) -> f32 {
        (self.x1 - self.x0).max(0.0)
    }

    #[inline]
    pub fn height(self) -> f32 {
        (self.y1 - self.y0).max(0.0)
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        self.x1 <= self.x0 || self.y1 <= self.y0
    }

    #[inline]
    pub fn union(self, other: Self) -> Self {
        Self {
            x0: self.x0.min(other.x0),
            y0: self.y0.min(other.y0),
            x1: self.x1.max(other.x1),
            y1: self.y1.max(other.y1),
        }
    }

    #[inline]
    pub fn intersect(self, other: Self) -> Self {
        Self {
            x0: self.x0.max(other.x0),
            y0: self.y0.max(other.y0),
            x1: self.x1.min(other.x1),
            y1: self.y1.min(other.y1),
        }
    }

    #[inline]
    pub fn to_device_bbox(self, page_w: u32, page_h: u32) -> [u16; 4] {
        if self.is_empty() || !self.x0.is_finite() {
            return [0, 0, 0, 0];
        }
        let max_w = page_w.min(u16::MAX as u32) as f32;
        let max_h = page_h.min(u16::MAX as u32) as f32;
        let x0 = self.x0.floor().clamp(0.0, max_w) as u16;
        let y0 = self.y0.floor().clamp(0.0, max_h) as u16;
        let x1 = self.x1.ceil().clamp(0.0, max_w) as u16;
        let y1 = self.y1.ceil().clamp(0.0, max_h) as u16;
        [x0, y0, x1, y1]
    }
}

/// Rectilinear device-space scissor rectangle (`x0, y0, x1, y1` in pixels).
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct ScissorRect {
    pub x0: u16,
    pub y0: u16,
    pub x1: u16,
    pub y1: u16,
}

impl ScissorRect {
    #[inline]
    pub const fn full(w: u32, h: u32) -> Self {
        Self {
            x0: 0,
            y0: 0,
            x1: if w > u16::MAX as u32 {
                u16::MAX
            } else {
                w as u16
            },
            y1: if h > u16::MAX as u32 {
                u16::MAX
            } else {
                h as u16
            },
        }
    }

    #[inline]
    pub fn intersect(self, other: Self) -> Self {
        let x0 = self.x0.max(other.x0);
        let y0 = self.y0.max(other.y0);
        let x1 = self.x1.min(other.x1);
        let y1 = self.y1.min(other.y1);
        if x1 <= x0 || y1 <= y0 {
            Self::default()
        } else {
            Self { x0, y0, x1, y1 }
        }
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.x1 <= self.x0 || self.y1 <= self.y0
    }
}
