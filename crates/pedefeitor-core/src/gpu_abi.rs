//! Shared v2 Zero-IR Analytical GPU Binary ABI (`pedefeitor_core::gpu_abi`).
//!
//! Consumed identically across `pedefeitor-transduce`, `pedefeitor-glyph`, `pedefeitor-metal`,
//! and `pedefeitor-wgpu` with zero intermediate conversion or CPU Bézier flattening.
//!
//! Every GPU-bound structure is `#[repr(C, align(16))]`, `bytemuck::Pod`, and `bytemuck::Zeroable`,
//! matching `vec4<u32>` / `uint4` 128-bit vector loads in MSL and WGSL.

use bytemuck::{Pod, Zeroable};
use half::f16;

use crate::geom::Affine2D;

/// Analytical GPU primitive kind stored in `PrimitiveInstance::kind_blend_meta[0..7]`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PrimKind {
    SdfRect = 0,
    SdfLineCapsule = 1,
    SlugShape = 2,
    ImageQuad = 3,
    ShadingQuad = 4,
    ClipPush = 5,
    ClipPop = 6,
    GroupPush = 7,
    GroupPop = 8,
    /// Exact `f32` device-space curve-band path (`DirectPathData` compiled into `F32PathHeader`).
    DirectPathF32 = 9,
    /// Periodic `PatternType 1` tiling pattern (`TilingPatternRecord` with rect/Slug/F32 mask).
    TilingPattern = 10,
}

impl PrimKind {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::SdfRect),
            1 => Some(Self::SdfLineCapsule),
            2 => Some(Self::SlugShape),
            3 => Some(Self::ImageQuad),
            4 => Some(Self::ShadingQuad),
            5 => Some(Self::ClipPush),
            6 => Some(Self::ClipPop),
            7 => Some(Self::GroupPush),
            8 => Some(Self::GroupPop),
            9 => Some(Self::DirectPathF32),
            10 => Some(Self::TilingPattern),
            _ => None,
        }
    }
}

/// PDF 1.4 blend mode stored in `PrimitiveInstance::kind_blend_meta[8..15]`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum PdfBlendMode {
    #[default]
    Normal = 0,
    Multiply = 1,
    Screen = 2,
    Overlay = 3,
    Darken = 4,
    Lighten = 5,
    ColorDodge = 6,
    ColorBurn = 7,
    HardLight = 8,
    SoftLight = 9,
    Difference = 10,
    Exclusion = 11,
    Hue = 12,
    Saturation = 13,
    Color = 14,
    Luminosity = 15,
}

impl PdfBlendMode {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Multiply,
            2 => Self::Screen,
            3 => Self::Overlay,
            4 => Self::Darken,
            5 => Self::Lighten,
            6 => Self::ColorDodge,
            7 => Self::ColorBurn,
            8 => Self::HardLight,
            9 => Self::SoftLight,
            10 => Self::Difference,
            11 => Self::Exclusion,
            12 => Self::Hue,
            13 => Self::Saturation,
            14 => Self::Color,
            15 => Self::Luminosity,
            _ => Self::Normal,
        }
    }

    /// True if this blend mode can execute directly in the hardware-blended WebGPU render pass
    /// (`Normal`, `Multiply`, `Screen`) without flushing to the scissored compute resolve shader.
    #[inline]
    pub const fn is_wgpu_hw_blend(self) -> bool {
        matches!(self, Self::Normal | Self::Multiply | Self::Screen)
    }

    /// True for PDF non-separable HSL blend modes (`Hue`, `Saturation`, `Color`, `Luminosity`).
    #[inline]
    pub const fn is_non_separable(self) -> bool {
        matches!(
            self,
            Self::Hue | Self::Saturation | Self::Color | Self::Luminosity
        )
    }
}

/// Bitflags packed into `PrimitiveInstance::kind_blend_meta[24..31]`.
pub mod prim_flags {
    /// Fill rule: Even-Odd winding parity (`1`) instead of Non-Zero (`0`).
    pub const EVEN_ODD: u8 = 1 << 0;
    /// `paint_or_color` indexes `PaintShadingRecord` buffer (`1`) instead of inline premul RGBA8 (`0`).
    pub const PAINT_INDIRECT: u8 = 1 << 1;
    /// `ImageQuad` samples a packed 1-bpp `R8Uint` bitplane with in-shader box filtering.
    pub const ONE_BPP_BITPLANE: u8 = 1 << 2;
    /// `GroupPush` creates an isolated PDF 1.4 transparency group.
    pub const ISOLATED_GROUP: u8 = 1 << 3;
    /// `GroupPush` creates a knockout PDF 1.4 transparency group.
    pub const KNOCKOUT_GROUP: u8 = 1 << 4;
    /// Primitive or `GroupPop` multiplies coverage by a soft mask (`/SMask`).
    pub const HAS_SMASK: u8 = 1 << 5;
    /// Soft mask derives mask value from RGB luminosity (`0.30R + 0.59G + 0.11B`) instead of alpha.
    pub const SMASK_LUMINOSITY: u8 = 1 << 6;
    /// `SdfRect` is stroked (`1`) rather than filled (`0`); for `SdfLineCapsule` indicates round caps;
    /// for `ImageQuad` indicates stencil `/ImageMask` tinted by `paint_or_color`.
    pub const STROKED_OR_MASK: u8 = 1 << 7;
    /// For `PrimKind::ClipPush`: intersects the active top clip slot in-place without incrementing
    /// clip stack depth (prevents unbounded clip stack growth on deep chained `W n` sequences!).
    pub const CLIP_INTERSECT: u8 = 1 << 7;
    /// For `PrimKind::ClipPush`: `payload_a` indexes exact `f32` device-space `clip_shapes_f32`
    /// directly (zero `f16` quantization and zero `HashMap` lookup on deep clip sequences!).
    pub const CLIP_F32: u8 = 1 << 6;
}

/// Universal 32-byte (`2 x vec4<u32>`) analytical GPU primitive instance.
///
/// Emitted directly by `pedefeitor-transduce` into a `16 KiB`-aligned `PageAlignedSlab` and
/// consumed zero-copy by both `pedefeitor-metal` (`Apple7` TBDR) and `pedefeitor-wgpu`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct PrimitiveInstance {
    /// Tight device-space AABB `[x0, y0, x1, y1]` quantized in `Q12.4` pixels (1/16 px steps).
    pub bbox_q12_4: [u16; 4],
    /// `[0..7]: PrimKind`, `[8..15]: PdfBlendMode`, `[16..23]: group/clip slot`, `[24..31]: prim_flags`.
    pub kind_blend_meta: u32,
    /// Index into `TransformEntry` buffer mapping device pixel center -> local/object/em space.
    pub inv_ctm_idx: u32,
    /// Kind-specific payload:
    /// - `SlugShape` / `ClipPush`: `SlugBandHeader` index
    /// - `SdfRect`: packed local half-size / corner metadata or `0` (unit `[0,1]x[0,1]` in inv-CTM space)
    /// - `SdfLineCapsule`: packed cap/join style + segment metadata
    /// - `ImageQuad`: image descriptor index in `PaintShadingRecord` / texture table
    /// - `ShadingQuad`: shading descriptor index in `PaintShadingRecord`
    /// - `GroupPush` / `GroupPop`: parent slot / smask slot metadata
    pub payload_a: u32,
    /// Premultiplied RGBA8 solid color (`[r, g, b, a]` packed little-endian) when `PAINT_INDIRECT == 0`,
    /// or index into `PaintShadingRecord` buffer when `PAINT_INDIRECT == 1`.
    pub paint_or_color: u32,
    /// Four `u16` auxiliary payloads:
    /// - `[0]`: `stroke_half_w` (`IEEE 754 binary16`)
    /// - `[1]`: `opacity` (`IEEE 754 binary16`)
    /// - `[2]`: `shape_scale_or_cap` (`IEEE 754 binary16`, e.g., sub-pixel dash duty cycle)
    /// - `[3]`: `smask_idx_plus1` (raw `u16`: `0` = no soft mask, `k + 1` = `SoftMaskRecord[k]`)
    pub aux_f16: [u16; 4],
}

const _: () = assert!(core::mem::size_of::<PrimitiveInstance>() == 32);
const _: () = assert!(core::mem::align_of::<PrimitiveInstance>() == 16);

impl PrimitiveInstance {
    /// Pack `(kind, blend, slot, flags)` into `kind_blend_meta`.
    #[inline]
    pub const fn pack_meta(kind: PrimKind, blend: PdfBlendMode, slot: u8, flags: u8) -> u32 {
        (kind as u32) | ((blend as u32) << 8) | ((slot as u32) << 16) | ((flags as u32) << 24)
    }

    #[inline]
    pub const fn kind(self) -> Option<PrimKind> {
        PrimKind::from_u8((self.kind_blend_meta & 0xFF) as u8)
    }

    #[inline]
    pub fn set_kind(&mut self, kind: PrimKind) {
        self.kind_blend_meta = (self.kind_blend_meta & !0xFF) | (kind as u32);
    }

    #[inline]
    pub const fn blend_mode(self) -> PdfBlendMode {
        PdfBlendMode::from_u8(((self.kind_blend_meta >> 8) & 0xFF) as u8)
    }

    #[inline]
    pub const fn slot(self) -> u8 {
        ((self.kind_blend_meta >> 16) & 0xFF) as u8
    }

    #[inline]
    pub fn set_slot(&mut self, slot: u8) {
        self.kind_blend_meta = (self.kind_blend_meta & !0x00FF_0000) | ((slot as u32) << 16);
    }

    #[inline]
    pub const fn flags(self) -> u8 {
        ((self.kind_blend_meta >> 24) & 0xFF) as u8
    }

    #[inline]
    pub fn set_flags(&mut self, flags: u8) {
        self.kind_blend_meta = (self.kind_blend_meta & !0xFF00_0000) | ((flags as u32) << 24);
    }

    /// 1-based soft mask index packed in `aux_f16[3]` (`0` = none, `k + 1` = `soft_masks[k]`).
    #[inline]
    pub const fn smask_idx_plus1(self) -> u16 {
        self.aux_f16[3]
    }

    /// Optional 0-based soft mask index packed in `aux_f16[3]`.
    #[inline]
    pub const fn smask_idx(self) -> Option<u16> {
        if self.aux_f16[3] == 0 {
            None
        } else {
            Some(self.aux_f16[3] - 1)
        }
    }

    /// Bind (or clear) a 0-based soft mask index in `aux_f16[3]` and synchronize `HAS_SMASK`.
    #[inline]
    pub fn set_smask_idx(&mut self, idx: Option<u16>) {
        match idx {
            Some(i) if i < u16::MAX => {
                self.aux_f16[3] = i + 1;
                let f = self.flags() | prim_flags::HAS_SMASK;
                self.set_flags(f);
            }
            _ => {
                self.aux_f16[3] = 0;
                let f = self.flags() & !prim_flags::HAS_SMASK;
                self.set_flags(f);
            }
        }
    }

    /// Pack four `f32` values into `aux_f16: [u16; 4]`.
    #[inline]
    pub fn pack_aux_f16(
        stroke_half_w: f32,
        opacity: f32,
        smask_or_cap: f32,
        miter: f32,
    ) -> [u16; 4] {
        [
            f16::from_f32(stroke_half_w).to_bits(),
            f16::from_f32(opacity).to_bits(),
            f16::from_f32(smask_or_cap).to_bits(),
            f16::from_f32(miter).to_bits(),
        ]
    }

    /// Quantize a device-space AABB `[x0, y0, x1, y1]` (in pixels) to `Q12.4` `[u16; 4]`,
    /// rounding outward so pixel centers on edges are never clipped.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn quantize_bbox_q12_4(
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        page_w: u32,
        page_h: u32,
        scale_x: f32,
        scale_y: f32,
    ) -> [u16; 4] {
        let max_x = page_w as f32;
        let max_y = page_h as f32;
        let cx0 = x0.clamp(0.0, max_x);
        let cy0 = y0.clamp(0.0, max_y);
        let cx1 = x1.clamp(0.0, max_x);
        let cy1 = y1.clamp(0.0, max_y);
        if cx1 <= cx0 || cy1 <= cy0 || !cx0.is_finite() || !cy0.is_finite() {
            return [0, 0, 0, 0];
        }
        let qx0 = (cx0 * scale_x).floor().clamp(0.0, u16::MAX as f32) as u16;
        let qy0 = (cy0 * scale_y).floor().clamp(0.0, u16::MAX as f32) as u16;
        let qx1 = (cx1 * scale_x).ceil().clamp(0.0, u16::MAX as f32) as u16;
        let qy1 = (cy1 * scale_y).ceil().clamp(0.0, u16::MAX as f32) as u16;
        [qx0, qy0, qx1, qy1]
    }

    /// Pack premultiplied `[r, g, b, a]` bytes into little-endian `u32`.
    #[inline]
    pub const fn pack_premul_rgba8(r: u8, g: u8, b: u8, a: u8) -> u32 {
        u32::from_le_bytes([r, g, b, a])
    }

    /// Pack straight sRGB `[r, g, b, a]` (`0..=255`) into premultiplied RGBA8 `u32`.
    #[inline]
    pub const fn pack_straight_rgba8(r: u8, g: u8, b: u8, a: u8) -> u32 {
        let pr = ((r as u16 * a as u16 + 127) / 255) as u8;
        let pg = ((g as u16 * a as u16 + 127) / 255) as u8;
        let pb = ((b as u16 * a as u16 + 127) / 255) as u8;
        Self::pack_premul_rgba8(pr, pg, pb, a)
    }
}

/// 32-byte (`2 x vec4<u32>`) inverse transform entry mapping device pixel coordinates `(px, py)`
/// into local primitive / em / Slug curve-band space:
/// ```text
/// lx = m[0] * px + m[2] * py + m[4]
/// ly = m[1] * px + m[3] * py + m[5]
/// ```
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct TransformEntry {
    /// 2x3 affine matrix `[m00, m01, m10, m11, tx, ty]` in PDF `Affine2D` column order.
    pub m: [f32; 6],
    /// Jacobian pixel footprint scale `[em_per_px_x, em_per_px_y]` for analytical AA and
    /// `< 4.0 px` 4-tap rotated-grid supersampling (RGSS) trigger.
    pub px_scale: [f32; 2],
}

const _: () = assert!(core::mem::size_of::<TransformEntry>() == 32);
const _: () = assert!(core::mem::align_of::<TransformEntry>() == 16);

impl TransformEntry {
    pub const IDENTITY: Self = Self {
        m: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        px_scale: [1.0, 1.0],
    };

    /// Build a `TransformEntry` from an inverse device-to-local `Affine2D`.
    #[inline]
    pub fn from_inv_affine(inv: Affine2D) -> Self {
        let [a, b, c, d, e, f] = inv.0;
        // Local-space derivatives w.r.t. device (dx=1, dy=0) and (dx=0, dy=1):
        // d_local_x = hypot(a, c), d_local_y = hypot(b, d)
        let sx = a.hypot(c).max(1e-7);
        let sy = b.hypot(d).max(1e-7);
        Self {
            m: [a, b, c, d, e, f],
            px_scale: [sx, sy],
        }
    }

    /// Build a `TransformEntry` by inverting a forward local-to-device `Affine2D`.
    #[inline]
    pub fn from_forward_affine(fwd: Affine2D) -> Option<Self> {
        fwd.inverse().map(Self::from_inv_affine)
    }

    #[inline]
    pub fn transform_point(self, px: f32, py: f32) -> (f32, f32) {
        (
            self.m[0] * px + self.m[2] * py + self.m[4],
            self.m[1] * px + self.m[3] * py + self.m[5],
        )
    }
}

/// 32-byte (`2 x vec4<u32>`) object-space `Slug` curve-band header indexing into the shared
/// `BandCurveAtlas` slabs (`bands: [[u16; 2]]`, `curve_indices: [u16]`, `curves_f16: [[u16; 4]]`).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SlugBandHeader {
    /// Padded object-space bounding box `[min_x, min_y, max_x, max_y]`.
    pub bbox_em: [f32; 4],
    /// Start index in `bands: [[u16; 2]]` for `num_h` horizontal bands;
    /// `num_v` vertical bands immediately follow at `h_band_offset + num_h`.
    pub h_band_offset: u32,
    /// `[0..15]: num_h_bands`, `[16..31]: num_v_bands`.
    pub band_counts: u32,
    /// Base offset into `band_curve_indices: [u16]` (each band's `vec2<u16>.y` is added to this).
    pub index_base: u32,
    /// Base offset into `curves_f16: [[u16; 4]]` (each `u16` curve index is added to this).
    pub curve_base: u32,
}

const _: () = assert!(core::mem::size_of::<SlugBandHeader>() == 32);
const _: () = assert!(core::mem::align_of::<SlugBandHeader>() == 16);

impl SlugBandHeader {
    #[inline]
    pub const fn pack_band_counts(num_h: u16, num_v: u16) -> u32 {
        (num_h as u32) | ((num_v as u32) << 16)
    }

    #[inline]
    pub const fn num_h_bands(self) -> u16 {
        (self.band_counts & 0xFFFF) as u16
    }

    #[inline]
    pub const fn num_v_bands(self) -> u16 {
        ((self.band_counts >> 16) & 0xFFFF) as u16
    }
}

/// Indirect paint / shading / image descriptor kinds stored in `PaintShadingRecord::header[0]`.
pub mod paint_kind {
    pub const SOLID: u32 = 0;
    pub const AXIAL: u32 = 1;
    pub const RADIAL: u32 = 2;
    pub const IMAGE: u32 = 3;
    pub const MESH_OR_TYPE4: u32 = 4;
}

/// Bitflags stored in `PaintShadingRecord::header[2]` when `header[0] == paint_kind::IMAGE`.
pub mod image_flags {
    /// Packed 1-bpp (`R8Uint`) bi-level bitplane.
    pub const ONE_BPP: u32 = 1 << 0;
    /// Texture stores straight (unpremultiplied) 16-bit RGBA (`Rgba16Straight` -> `RGBA16Unorm` / `Rgba16Float`).
    pub const STRAIGHT_16: u32 = 1 << 1;
}

/// Shape mask kinds stored in `TilingPatternRecord::meta[1]`.
pub mod tiling_mask_kind {
    pub const RECT: u32 = 0;
    pub const SLUG: u32 = 1;
    pub const F32_PATH: u32 = 2;
}

/// 32-byte (`2 x vec4`) exact `f32` device-space curve-band path header for `DirectPathF32`,
/// `ClipDirectPath`, `ClipF32`, and direct-path-masked `TilingPattern`s.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct F32PathHeader {
    /// Tight device-space bounding box `[min_x, min_y, max_x, max_y]`.
    pub bbox_dev: [f32; 4],
    /// Start index in `f32_bands` (`num_h` horizontal bands, immediately followed by `num_v` vertical bands).
    pub h_band_offset: u32,
    /// `[0..15]: num_h_bands`, `[16..31]: num_v_bands` (adaptive `4..=128`).
    pub band_counts: u32,
    /// Base offset into `f32_indices: [u32]` (`u32` indices -> zero 65,535 curve limit).
    pub index_base: u32,
    /// Base offset into `f32_curves: [F32QuadCurve]`.
    pub curve_base: u32,
}

const _: () = assert!(core::mem::size_of::<F32PathHeader>() == 32);
const _: () = assert!(core::mem::align_of::<F32PathHeader>() == 16);

impl F32PathHeader {
    #[inline]
    pub const fn pack_band_counts(num_h: u16, num_v: u16) -> u32 {
        (num_h as u32) | ((num_v as u32) << 16)
    }

    #[inline]
    pub const fn num_h_bands(self) -> u16 {
        (self.band_counts & 0xFFFF) as u16
    }

    #[inline]
    pub const fn num_v_bands(self) -> u16 {
        ((self.band_counts >> 16) & 0xFFFF) as u16
    }
}

/// 8-byte (`vec2<u32>`) band descriptor for `F32PathHeader`.
#[repr(C, align(8))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct F32BandEntry {
    pub count: u32,
    pub offset: u32,
}

const _: () = assert!(core::mem::size_of::<F32BandEntry>() == 8);
const _: () = assert!(core::mem::align_of::<F32BandEntry>() == 8);

/// 32-byte (`2 x vec4<f32>`) exact device-space `f32` line segment or quadratic Bézier curve.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct F32QuadCurve {
    /// `[p0.x, p0.y, p1.x, p1.y]` in device pixels (`f32`).
    pub p01: [f32; 4],
    /// `[p2.x, p2.y]` in device pixels (`f32`).
    pub p2: [f32; 2],
    /// `flags & 1 != 0` marks a straight line segment.
    pub flags: u32,
    /// Signed winding multiplicity (`+1` when `p0.y < p2.y`, `-1` when `p0.y > p2.y`;
    /// coalesced when identical oriented curves repeat in the same path).
    pub weight: i32,
}

const _: () = assert!(core::mem::size_of::<F32QuadCurve>() == 32);
const _: () = assert!(core::mem::align_of::<F32QuadCurve>() == 16);

impl F32QuadCurve {
    #[inline]
    pub fn new(p0: [f32; 2], p1: [f32; 2], p2: [f32; 2], is_line: bool) -> Self {
        Self {
            p01: [p0[0], p0[1], p1[0], p1[1]],
            p2: [p2[0], p2[1]],
            flags: u32::from(is_line),
            weight: if p0[1] < p2[1] { 1 } else { -1 },
        }
    }
}

/// 64-byte (`4 x vec4`) periodic `PatternType 1` tiling pattern descriptor.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct TilingPatternRecord {
    /// Pre-normalized device-to-tile-phase linear terms:
    /// `[m0 / x_step, m1 / y_step, m2 / x_step, m3 / y_step]`.
    pub mat_ab_cd: [f32; 4],
    /// `[tx_norm (f64-reduced to [0, 1)), ty_norm (f64-reduced to [0, 1)), cell_px_x, cell_px_y]`.
    pub origin_cell: [f32; 4],
    /// Area-averaged premultiplied RGBA `[r, g, b, a]` for sub-pixel Nyquist fallback (`cell_px < 0.5`).
    pub avg_rgba: [f32; 4],
    /// `[tile_img_idx, mask_kind (tiling_mask_kind::*), mask_idx, mask_flags (bit0 = even_odd)]`.
    pub meta: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<TilingPatternRecord>() == 64);
const _: () = assert!(core::mem::align_of::<TilingPatternRecord>() == 16);

/// 32-byte (`2 x vec4`) soft-mask atlas descriptor (`R8Unorm` 2D texture array or bindless `R8Unorm`).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct SoftMaskRecord {
    /// `[x0, y0, width, height]` in device page pixels.
    pub bounds_px: [i32; 4],
    /// `[atlas_x0, atlas_y0, atlas_layer_or_bindless_slot, default_outside_u8]`.
    pub atlas_loc: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<SoftMaskRecord>() == 32);
const _: () = assert!(core::mem::align_of::<SoftMaskRecord>() == 16);

/// 64-byte (`4 x vec4<u32>`) auxiliary storage-buffer word-offset header shared by Metal, WGPU, and Vulkan.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuAuxHeader {
    /// Word (`u32`) offset of `slug_indices` inside merged `slug_bands_indices` (used by WGPU).
    pub slug_indices_u32_offset: u32,
    /// Word (`u32`) offset of `F32PathHeader[]` inside `aux_u32`.
    pub f32_headers_u32_offset: u32,
    /// Word (`u32`) offset of `F32BandEntry[]` inside `aux_u32`.
    pub f32_bands_u32_offset: u32,
    /// Word (`u32`) offset of `f32_indices: [u32]` inside `aux_u32`.
    pub f32_indices_u32_offset: u32,
    /// Word (`u32`) offset of `F32QuadCurve[]` inside `aux_u32`.
    pub f32_curves_u32_offset: u32,
    /// Word (`u32`) offset of `TilingPatternRecord[]` inside `aux_u32`.
    pub tiling_records_u32_offset: u32,
    /// Word (`u32`) offset of `SoftMaskRecord[]` inside `aux_u32`.
    pub smask_records_u32_offset: u32,
    /// Feature bitmask (`bit0`: has f32 paths, `bit1`: has tiling, `bit2`: has smasks).
    pub flags: u32,
    /// Soft-mask atlas texture dimensions `[width, height, layers, reserved]`.
    pub smask_atlas_info: [u32; 4],
    pub _pad: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<GpuAuxHeader>() == 64);
const _: () = assert!(core::mem::align_of::<GpuAuxHeader>() == 16);

/// 64-byte (`4 x vec4<u32>`) indirect paint, gradient shading, or image descriptor.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct PaintShadingRecord {
    /// `[kind, stop_offset_or_tex_idx, stop_count_or_flags, extend_or_stride]`
    pub header: [u32; 4],
    /// Kind-specific parameter vector 0:
    /// - `SOLID`: premultiplied RGBA `[r, g, b, a]`
    /// - `AXIAL`: `[x0, y0, x1, y1]` in shading space
    /// - `RADIAL`: `[x0, y0, r0, x1]` in shading space
    /// - `IMAGE`: UV rect in atlas `[u0, v0, u1, v1]` (normalized `[0, 1]`)
    pub params0: [f32; 4],
    /// Kind-specific parameter vector 1:
    /// - `AXIAL`: `[t0, t1, opacity, 0.0]`
    /// - `RADIAL`: `[y1, r1, t0, t1]`
    /// - `IMAGE`: `[src_w_px, src_h_px, bitplane_byte_offset_or_0, bitplane_row_stride_or_0]`
    pub params1: [f32; 4],
    /// Kind-specific parameter vector 2:
    /// - `AXIAL`/`RADIAL`: optional background premul RGBA `[r, g, b, a]` (a > 0 if present)
    /// - `IMAGE`: decode/tint premul RGBA `[r, g, b, a]` (for stencil `/ImageMask` or invert flag)
    pub params2: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<PaintShadingRecord>() == 64);
const _: () = assert!(core::mem::align_of::<PaintShadingRecord>() == 16);

/// 16-byte (`vec4<f32>`) color ramp stop / LUT entry for axial, radial, and sampled shadings.
/// Stores premultiplied RGBA `[r, g, b, a]` (uniformly sampled 64/256-entry LUT or keyed stops).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ShadingColorEntry {
    pub rgba: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<ShadingColorEntry>() == 16);

/// 64-byte (`4 x vec4<u32>`) root viewport & zoom uniform block.
///
/// Updating `zoom_pan` zooms from `100%` to `800%` in `< 0.05 ms` without re-transducing the PDF!
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ViewportUniforms {
    /// Output render target size in pixels `[width_px, height_px]`.
    pub viewport_size_px: [f32; 2],
    /// Reciprocal render target size `[1.0 / width_px, 1.0 / height_px]`.
    pub inv_viewport_size: [f32; 2],
    /// Live interactive zoom & pan `[zoom_x, zoom_y, pan_x_px, pan_y_px]`.
    pub zoom_pan: [f32; 4],
    /// Inverse quantization scale mapping `PrimitiveInstance::bbox_q12_4` `u16` to page device px
    /// (typically `[1.0 / 16.0, 1.0 / 16.0]`, automatically scaled for pages wider than `4095 px`).
    pub bbox_inv_scale: [f32; 2],
    /// Base transduced page dimensions `[page_w_px, page_h_px]`.
    pub page_size_px: [u32; 2],
    /// Page clear color in premultiplied RGBA8 (default opaque white `0xFFFF_FFFF`).
    pub bg_rgba8: u32,
    /// Instance range / viewport flags.
    pub flags: u32,
    pub _pad: [u32; 2],
}

const _: () = assert!(core::mem::size_of::<ViewportUniforms>() == 64);
const _: () = assert!(core::mem::align_of::<ViewportUniforms>() == 16);

impl ViewportUniforms {
    /// Construct default 1:1 viewport uniforms for a page of `(page_w, page_h)` pixels.
    #[inline]
    pub fn new(page_w: u32, page_h: u32) -> Self {
        let (qx, qy) = Self::bbox_quant_scales(page_w, page_h);
        Self {
            viewport_size_px: [page_w.max(1) as f32, page_h.max(1) as f32],
            inv_viewport_size: [1.0 / page_w.max(1) as f32, 1.0 / page_h.max(1) as f32],
            zoom_pan: [1.0, 1.0, 0.0, 0.0],
            bbox_inv_scale: [1.0 / qx, 1.0 / qy],
            page_size_px: [page_w, page_h],
            bg_rgba8: 0xFFFF_FFFF,
            flags: 0,
            _pad: [0, 0],
        }
    }

    /// Compute forward quantization scales `(scale_x, scale_y)` for `PrimitiveInstance::quantize_bbox_q12_4`.
    /// Uses exact `16.0` (`Q12.4`, 1/16 px resolution) for all pages up to `4095 px`, scaling down
    /// cleanly so arbitrarily large CAD pages never saturate `u16::MAX`.
    #[inline]
    pub fn bbox_quant_scales(page_w: u32, page_h: u32) -> (f32, f32) {
        let sx = if page_w <= 4095 {
            16.0
        } else {
            (u16::MAX as f32) / (page_w as f32)
        };
        let sy = if page_h <= 4095 {
            16.0
        } else {
            (u16::MAX as f32) / (page_h as f32)
        };
        (sx, sy)
    }

    /// Update interactive viewport scale & pan in-place (`O(1)`, zero re-transduction!).
    #[inline]
    pub fn set_zoom_pan(&mut self, zoom_x: f32, zoom_y: f32, pan_x_px: f32, pan_y_px: f32) {
        self.zoom_pan = [zoom_x, zoom_y, pan_x_px, pan_y_px];
    }

    /// Update output framebuffer resolution in-place while preserving page geometry.
    #[inline]
    pub fn set_viewport_size(&mut self, width_px: u32, height_px: u32) {
        let w = width_px.max(1) as f32;
        let h = height_px.max(1) as f32;
        self.viewport_size_px = [w, h];
        self.inv_viewport_size = [1.0 / w, 1.0 / h];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_abi_struct_sizes_and_alignment() {
        assert_eq!(core::mem::size_of::<PrimitiveInstance>(), 32);
        assert_eq!(core::mem::align_of::<PrimitiveInstance>(), 16);
        assert_eq!(core::mem::size_of::<TransformEntry>(), 32);
        assert_eq!(core::mem::align_of::<TransformEntry>(), 16);
        assert_eq!(core::mem::size_of::<SlugBandHeader>(), 32);
        assert_eq!(core::mem::align_of::<SlugBandHeader>(), 16);
        assert_eq!(core::mem::size_of::<PaintShadingRecord>(), 64);
        assert_eq!(core::mem::align_of::<PaintShadingRecord>(), 16);
        assert_eq!(core::mem::size_of::<ViewportUniforms>(), 64);
        assert_eq!(core::mem::align_of::<ViewportUniforms>(), 16);
        assert_eq!(core::mem::size_of::<F32PathHeader>(), 32);
        assert_eq!(core::mem::align_of::<F32PathHeader>(), 16);
        assert_eq!(core::mem::size_of::<F32BandEntry>(), 8);
        assert_eq!(core::mem::align_of::<F32BandEntry>(), 8);
        assert_eq!(core::mem::size_of::<F32QuadCurve>(), 32);
        assert_eq!(core::mem::align_of::<F32QuadCurve>(), 16);
        assert_eq!(core::mem::size_of::<TilingPatternRecord>(), 64);
        assert_eq!(core::mem::align_of::<TilingPatternRecord>(), 16);
        assert_eq!(core::mem::size_of::<SoftMaskRecord>(), 32);
        assert_eq!(core::mem::align_of::<SoftMaskRecord>(), 16);
        assert_eq!(core::mem::size_of::<GpuAuxHeader>(), 64);
        assert_eq!(core::mem::align_of::<GpuAuxHeader>(), 16);
    }

    #[test]
    fn primitive_instance_meta_and_aux_roundtrip() {
        let meta = PrimitiveInstance::pack_meta(
            PrimKind::SlugShape,
            PdfBlendMode::Luminosity,
            2,
            prim_flags::EVEN_ODD | prim_flags::HAS_SMASK,
        );
        let inst = PrimitiveInstance {
            bbox_q12_4: PrimitiveInstance::quantize_bbox_q12_4(
                10.25, 20.5, 100.75, 200.125, 1000, 1000, 16.0, 16.0,
            ),
            kind_blend_meta: meta,
            inv_ctm_idx: 7,
            payload_a: 42,
            paint_or_color: PrimitiveInstance::pack_straight_rgba8(200, 100, 50, 128),
            aux_f16: PrimitiveInstance::pack_aux_f16(1.5, 0.75, 0.0, 10.0),
        };
        assert_eq!(inst.kind(), Some(PrimKind::SlugShape));
        assert_eq!(inst.blend_mode(), PdfBlendMode::Luminosity);
        assert_eq!(inst.slot(), 2);
        assert_eq!(inst.flags(), prim_flags::EVEN_ODD | prim_flags::HAS_SMASK);
        assert_eq!(inst.bbox_q12_4, [164, 328, 1612, 3202]);
        assert!((f16::from_bits(inst.aux_f16[0]).to_f32() - 1.5).abs() < 1e-3);
        assert!((f16::from_bits(inst.aux_f16[1]).to_f32() - 0.75).abs() < 1e-3);

        let mut sm_inst = inst;
        sm_inst.set_smask_idx(Some(17));
        assert_eq!(sm_inst.smask_idx(), Some(17));
        assert_eq!(sm_inst.smask_idx_plus1(), 18);
        assert_ne!(sm_inst.flags() & prim_flags::HAS_SMASK, 0);
        sm_inst.set_smask_idx(None);
        assert_eq!(sm_inst.smask_idx(), None);
        assert_eq!(sm_inst.flags() & prim_flags::HAS_SMASK, 0);
        assert_eq!(PrimKind::from_u8(9), Some(PrimKind::DirectPathF32));
        assert_eq!(PrimKind::from_u8(10), Some(PrimKind::TilingPattern));
    }
}
