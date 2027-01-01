//! Backend-agnostic GPU scene preparation (`gpu_prep`) shared by `pedefeitor-metal`,
//! `pedefeitor-wgpu`, and `pedefeitor-vulkan`.
//!
//! Translates `TransducedPage` CPU sidecar tables (`DirectPathData`, `ClipShapeF32`,
//! `TilingPatternData`, `SoftMaskBuffer`, `instance_smasks`, `group_metas`, and `Rgba16Straight`
//! flags), consecutive opaque micro-SDF union runs, and oversized `> max_tex_dim` images into
//! flat, `16 KiB`-aligned GPU slabs with **zero overhead** (zero-copy borrow) on normal pages.

use std::collections::HashMap;
use std::ops::Range;

use bytemuck::Pod;
use half::f16;
use pedefeitor_core::{
    Affine2D, F32BandEntry, F32PathHeader, F32QuadCurve, GpuAuxHeader, PageAlignedSlab,
    PaintShadingRecord, PdfBlendMode, PrimKind, PrimitiveInstance, SoftMaskRecord,
    TilingPatternRecord, TransformEntry, ViewportUniforms, image_flags, paint_kind, prim_flags,
    tiling_mask_kind,
};
use xxhash_rust::xxh3::xxh3_64;

use crate::scene::{
    ClipSegF32, DirectPathData, InstanceExtra, SoftMaskBuffer, TransducedImage, TransducedPage,
};

/// Feature & execution-tier requirements extracted from a `TransducedPage`.
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct GpuSceneRequirements {
    pub has_sidecars: bool,
    pub has_f32_paths: bool,
    pub has_tiling_patterns: bool,
    pub has_soft_masks: bool,
    pub has_rgba16_straight: bool,
    pub has_non_isolated_group: bool,
    pub has_knockout_group: bool,
    pub has_non_normal_blend: bool,
    pub has_micro_sdf_runs: bool,
    pub bg_is_opaque: bool,
    pub effective_max_clip_depth: u16,
    pub effective_max_group_depth: u16,
    pub all_rop_compatible: bool,
}

/// True if `inst` is a small opaque `Normal`-blend `SdfRect` or `SdfLineCapsule` eligible for
/// geometric union coalescing into a single nonzero-winding `DirectPathF32`.
#[inline]
fn is_gpu_micro_sdf_candidate(
    page: &TransducedPage,
    idx: usize,
    inst: PrimitiveInstance,
) -> Option<(u32, u8, Option<u16>)> {
    let flags = inst.flags();
    if (flags & prim_flags::PAINT_INDIRECT) != 0
        || inst.blend_mode() != PdfBlendMode::Normal
        || (inst.paint_or_color >> 24) != 255
        || f16::from_bits(inst.aux_f16[1]).to_f32() < 0.999
    {
        return None;
    }
    if !page.instance_extras.is_empty() && page.instance_extras.contains_key(&(idx as u32)) {
        return None;
    }
    let tr = page
        .transforms
        .as_slice()
        .get(inst.inv_ctm_idx as usize)
        .copied()
        .unwrap_or(TransformEntry::IDENTITY);
    let ok = match inst.kind()? {
        PrimKind::SdfRect => {
            if (flags & prim_flags::STROKED_OR_MASK) != 0 {
                return None;
            }
            let w_px = 1.0 / tr.px_scale[0].max(1e-6);
            let h_px = 1.0 / tr.px_scale[1].max(1e-6);
            w_px <= 3.0 && h_px <= 3.0 && w_px > 1e-6 && h_px > 1e-6
        }
        PrimKind::SdfLineCapsule => {
            let hw = tr.px_scale[1];
            let len = tr.px_scale[0];
            hw <= 1.5 && hw > 1e-6 && len <= 3.0
        }
        _ => false,
    };
    if !ok {
        return None;
    }
    let sm = page
        .instance_smasks
        .get(idx)
        .copied()
        .filter(|&m| m != u16::MAX)
        .or_else(|| inst.smask_idx());
    Some((inst.paint_or_color, inst.slot(), sm))
}

impl GpuSceneRequirements {
    /// Analyze `page` in a single linear pass over its instances & sidecar headers.
    pub fn analyze(page: &TransducedPage) -> Self {
        let bg_is_opaque = page.viewport.bg_rgba8.to_le_bytes()[3] == 255;
        let bg_is_white = page.viewport.bg_rgba8 == 0xFFFF_FFFF;
        let has_f32_paths = !page.direct_paths.is_empty() || !page.clip_shapes_f32.is_empty();
        let has_tiling_patterns = !page.tiling_patterns.is_empty();
        let has_soft_masks = !page.soft_masks.is_empty();
        let has_sidecars = has_f32_paths
            || has_tiling_patterns
            || has_soft_masks
            || !page.instance_extras.is_empty()
            || !page.instance_smasks.is_empty();
        let has_rgba16_straight = page
            .images
            .iter()
            .any(|im| matches!(im, TransducedImage::Rgba16Straight { .. }));

        let mut has_non_isolated_group = false;
        let mut has_knockout_group = false;
        let mut has_non_normal_blend = false;
        let mut cur_clip: u16 = 0;
        let mut max_clip: u16 = 0;
        let mut cur_group: u16 = 0;
        let mut max_group: u16 = 0;
        let mut all_rop_compatible = true;

        let mut run_key: Option<(u32, u8, Option<u16>)> = None;
        let mut run_len: u32 = 0;
        let mut run_curves: usize = 0;
        let mut total_micro_curves: usize = 0;
        let mut saw_micro_run = false;
        const MAX_MICRO_SDF_PAGE_CURVES: usize = 524_288;

        for (idx, &inst) in page.instances.as_slice().iter().enumerate() {
            let Some(kind) = inst.kind() else {
                if run_len >= 4 {
                    saw_micro_run = true;
                    total_micro_curves = total_micro_curves.saturating_add(run_curves);
                }
                run_key = None;
                run_len = 0;
                run_curves = 0;
                continue;
            };
            if let Some(k) = is_gpu_micro_sdf_candidate(page, idx, inst) {
                let c_est = match kind {
                    PrimKind::SdfRect => 2usize,
                    PrimKind::SdfLineCapsule => {
                        if inst.payload_a == 1 {
                            10usize
                        } else {
                            4usize
                        }
                    }
                    _ => 0usize,
                };
                if run_key == Some(k) {
                    run_len += 1;
                    run_curves = run_curves.saturating_add(c_est);
                } else {
                    if run_len >= 4 {
                        saw_micro_run = true;
                        total_micro_curves = total_micro_curves.saturating_add(run_curves);
                    }
                    run_key = Some(k);
                    run_len = 1;
                    run_curves = c_est;
                }
            } else {
                if run_len >= 4 {
                    saw_micro_run = true;
                    total_micro_curves = total_micro_curves.saturating_add(run_curves);
                }
                run_key = None;
                run_len = 0;
                run_curves = 0;
            }

            let flags = inst.flags();
            let inst_has_smask = page
                .instance_smasks
                .get(idx)
                .copied()
                .is_some_and(|m| m != u16::MAX)
                || inst.smask_idx_plus1() != 0;

            match kind {
                PrimKind::ClipPush => {
                    if (flags & prim_flags::CLIP_INTERSECT) == 0 {
                        cur_clip = cur_clip.saturating_add(1);
                    } else if cur_clip == 0 {
                        cur_clip = 1;
                    }
                    max_clip = max_clip.max(cur_clip);
                    all_rop_compatible = false;
                }
                PrimKind::ClipPop => {
                    cur_clip = cur_clip.saturating_sub(1);
                    all_rop_compatible = false;
                }
                PrimKind::GroupPush => {
                    let (isolated, knockout) = if let Some(InstanceExtra::GroupPush(gm_idx)) =
                        page.instance_extras.get(&(idx as u32))
                        && let Some(gm) = page.group_metas.get(*gm_idx as usize)
                    {
                        (gm.isolated, gm.knockout)
                    } else {
                        (
                            (flags & prim_flags::ISOLATED_GROUP) != 0,
                            (flags & prim_flags::KNOCKOUT_GROUP) != 0,
                        )
                    };
                    if !isolated {
                        has_non_isolated_group = true;
                    }
                    if knockout {
                        has_knockout_group = true;
                    }
                    cur_group = cur_group.saturating_add(1);
                    max_group = max_group.max(cur_group).max(inst.slot() as u16);
                    all_rop_compatible = false;
                }
                PrimKind::GroupPop => {
                    if inst.blend_mode() != PdfBlendMode::Normal {
                        has_non_normal_blend = true;
                    }
                    cur_group = cur_group.saturating_sub(1);
                    all_rop_compatible = false;
                }
                _ => {
                    let bm = inst.blend_mode();
                    if bm != PdfBlendMode::Normal {
                        has_non_normal_blend = true;
                    }
                    if inst.slot() != 0 || inst_has_smask || (flags & prim_flags::HAS_SMASK) != 0 {
                        all_rop_compatible = false;
                    } else {
                        // ISO 32000-1 §11.4.2: Only `Normal` (always) and `Multiply` over opaque
                        // white (`Multiply(1, C) == C` and affine in backdrop) are algebraically
                        // identical when composited directly over opaque white vs. over an empty
                        // transparent Page Group `(0, 0, 0, 0)` resolved onto white!
                        // `Screen` over white yields `1.0` instead of `C`, so it MUST use the
                        // transparent Page Group backdrop on Tier 2/3.
                        let bm_ok = match bm {
                            PdfBlendMode::Normal => true,
                            PdfBlendMode::Multiply => bg_is_white,
                            _ => false,
                        };
                        if !bm_ok {
                            all_rop_compatible = false;
                        }
                    }
                }
            }
        }

        if run_len >= 4 {
            saw_micro_run = true;
            total_micro_curves = total_micro_curves.saturating_add(run_curves);
        }
        let has_micro_sdf_runs = saw_micro_run && total_micro_curves <= MAX_MICRO_SDF_PAGE_CURVES;

        Self {
            has_sidecars,
            has_f32_paths,
            has_tiling_patterns,
            has_soft_masks,
            has_rgba16_straight,
            has_non_isolated_group,
            has_knockout_group,
            has_non_normal_blend,
            has_micro_sdf_runs,
            bg_is_opaque,
            effective_max_clip_depth: max_clip,
            effective_max_group_depth: max_group,
            all_rop_compatible,
        }
    }

    /// True if the entire page can execute in a single-attachment hardware ROP pass (Tier 1).
    #[inline]
    pub const fn can_use_rop_fast_path(&self) -> bool {
        self.effective_max_group_depth == 0
            && self.effective_max_clip_depth == 0
            && !self.has_soft_masks
            && self.all_rop_compatible
    }

    /// True if the page can execute in the 4-attachment on-chip single-pass TBDR / ROAA / FSI
    /// fast path (Tier 2) with exact mathematical equivalence to ISO 32000-1.
    #[inline]
    pub const fn can_use_single_pass_tbdr(&self) -> bool {
        !self.has_non_isolated_group
            && !self.has_knockout_group
            && self.effective_max_group_depth <= 2
            && self.effective_max_clip_depth <= 2
    }

    /// True if the page requires the exact full-state ISO 32000-1 group/clip pass (Tier 3).
    #[inline]
    pub const fn needs_full_state_pass(&self) -> bool {
        !self.can_use_single_pass_tbdr()
    }
}

/// Shelf-packed `R8Unorm` 2D texture array holding all `SoftMaskBuffer`s of a page.
#[derive(Debug, Clone)]
pub struct PackedSoftMaskAtlas {
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    /// Tightly packed `layers * width * height` `u8` bytes (row stride = `width`).
    pub data: Vec<u8>,
    pub records: Vec<SoftMaskRecord>,
}

impl PackedSoftMaskAtlas {
    pub fn empty() -> Self {
        Self {
            width: 1,
            height: 1,
            layers: 1,
            data: vec![255u8],
            records: Vec::new(),
        }
    }

    /// Pack `soft_masks` into a bounded 2D-array `R8Unorm` atlas respecting `max_tex_dim`
    /// (defaulting `max_layers = 2048`).
    pub fn pack(soft_masks: &[std::sync::Arc<SoftMaskBuffer>], max_tex_dim: u32) -> Self {
        Self::pack_with_max_layers(soft_masks, max_tex_dim, 2048)
    }

    /// Pack `soft_masks` into a bounded 2D-array `R8Unorm` atlas with content-hash deduplication
    /// and First-Fit Decreasing Height (FFDH) shelf packing respecting `max_tex_dim` and `max_layers`.
    pub fn pack_with_max_layers(
        soft_masks: &[std::sync::Arc<SoftMaskBuffer>],
        max_tex_dim: u32,
        max_layers: u32,
    ) -> Self {
        if soft_masks.is_empty() {
            return Self::empty();
        }
        let max_dim = max_tex_dim.max(256);
        let max_layers = max_layers.max(1);

        // 1. Deduplicate identical mask bitmaps by `(width, height, xxh3_64(alpha))`.
        // Different placements (`x0`, `y0`) or `default_outside` values share one atlas tile!
        let mut unique_map: HashMap<(u32, u32, u64), usize> =
            HashMap::with_capacity(soft_masks.len().min(64));
        let mut unique_masks: Vec<&SoftMaskBuffer> = Vec::new();
        let mut mask_to_unique: Vec<usize> = Vec::with_capacity(soft_masks.len());
        for m in soft_masks {
            let key = (m.width, m.height, xxh3_64(&m.alpha));
            let uid = *unique_map.entry(key).or_insert_with(|| {
                let id = unique_masks.len();
                unique_masks.push(m.as_ref());
                id
            });
            mask_to_unique.push(uid);
        }

        // Single unique soft mask fast path: exact dimensions, zero padding waste, 1 layer.
        if unique_masks.len() == 1 {
            let um = unique_masks[0];
            let mw = um.width.min(max_dim).max(1);
            let mh = um.height.min(max_dim).max(1);
            let mut data = vec![um.default_outside; (mw as usize) * (mh as usize)];
            let copy_w = (um.width as usize).min(mw as usize);
            let copy_h = (um.height as usize).min(mh as usize);
            let src_stride = um.width as usize;
            for y in 0..copy_h {
                let s0 = y * src_stride;
                let d0 = y * (mw as usize);
                if s0 + copy_w <= um.alpha.len() {
                    data[d0..d0 + copy_w].copy_from_slice(&um.alpha[s0..s0 + copy_w]);
                }
            }
            let mut records = Vec::with_capacity(soft_masks.len());
            for m in soft_masks {
                records.push(SoftMaskRecord {
                    bounds_px: [m.x0, m.y0, copy_w as i32, copy_h as i32],
                    atlas_loc: [0, 0, 0, m.default_outside as u32],
                });
            }
            return Self {
                width: mw,
                height: mh,
                layers: 1,
                data,
                records,
            };
        }

        // 2. Compute optimal shelf dimensions from total unique mask pixel area.
        let mut max_w = 1u32;
        let mut max_h = 1u32;
        let mut total_area = 0u64;
        for um in &unique_masks {
            let cw = um.width.min(max_dim);
            let ch = um.height.min(max_dim);
            max_w = max_w.max(cw);
            max_h = max_h.max(ch);
            total_area = total_area.saturating_add((cw as u64 + 1) * (ch as u64 + 1));
        }

        #[derive(Copy, Clone, Default)]
        struct Placement {
            x: u32,
            y: u32,
            layer: u32,
            w: u32,
            h: u32,
        }

        // Sort unique mask indices by descending height (tie-break descending width) for FFDH.
        let mut order: Vec<usize> = (0..unique_masks.len()).collect();
        order.sort_unstable_by(|&a, &b| {
            unique_masks[b]
                .height
                .cmp(&unique_masks[a].height)
                .then_with(|| unique_masks[b].width.cmp(&unique_masks[a].width))
        });

        let pack_attempt = |layer_w: u32, layer_h: u32| -> (Vec<Placement>, u32) {
            let mut placements = vec![Placement::default(); unique_masks.len()];
            let mut cur_layer = 0u32;
            let mut cur_x = 0u32;
            let mut cur_y = 0u32;
            let mut shelf_h = 0u32;

            for &uid in &order {
                let um = unique_masks[uid];
                let mw = um.width.min(layer_w);
                let mh = um.height.min(layer_h);
                let pw = mw.saturating_add(1).min(layer_w);
                let ph = mh.saturating_add(1).min(layer_h);

                if cur_x > 0 && cur_x + pw > layer_w {
                    cur_x = 0;
                    cur_y = cur_y.saturating_add(shelf_h);
                    shelf_h = 0;
                }
                if cur_y + ph > layer_h {
                    cur_layer += 1;
                    cur_x = 0;
                    cur_y = 0;
                    shelf_h = 0;
                }
                placements[uid] = Placement {
                    x: cur_x,
                    y: cur_y,
                    layer: cur_layer,
                    w: mw,
                    h: mh,
                };
                cur_x = cur_x.saturating_add(pw);
                shelf_h = shelf_h.max(ph);
            }
            (placements, cur_layer + 1)
        };

        let target_side = (((total_area as f64) * 1.30).sqrt().ceil() as u32)
            .next_power_of_two()
            .clamp(256, max_dim.min(4096));
        let mut layer_w = target_side.max(max_w).min(max_dim);
        let mut layer_h = target_side.max(max_h).min(max_dim);
        let (mut placements, mut layers) = pack_attempt(layer_w, layer_h);

        // If layers exceed adapter `max_layers`, expand shelf size up to `max_dim.min(8192)`.
        if layers > max_layers {
            let big = max_dim.min(8192);
            if layer_w < big || layer_h < big {
                layer_w = big;
                layer_h = big;
                let (pl2, l2) = pack_attempt(layer_w, layer_h);
                placements = pl2;
                layers = l2;
            }
        }
        let clamped_layers = layers.min(max_layers);

        let layer_stride = (layer_w as usize) * (layer_h as usize);
        let mut data = vec![0u8; (clamped_layers as usize) * layer_stride];
        for (uid, um) in unique_masks.iter().enumerate() {
            let pl = placements[uid];
            if pl.layer >= clamped_layers {
                continue;
            }
            let src_stride = um.width as usize;
            let copy_w = pl.w as usize;
            let copy_h = pl.h as usize;
            let layer_base = (pl.layer as usize) * layer_stride;
            for y in 0..copy_h {
                let s0 = y * src_stride;
                let d0 = layer_base + ((pl.y as usize) + y) * (layer_w as usize) + (pl.x as usize);
                if s0 + copy_w <= um.alpha.len() && d0 + copy_w <= data.len() {
                    data[d0..d0 + copy_w].copy_from_slice(&um.alpha[s0..s0 + copy_w]);
                }
            }
        }

        let mut records = Vec::with_capacity(soft_masks.len());
        for (i, m) in soft_masks.iter().enumerate() {
            let pl = placements[mask_to_unique[i]];
            if pl.layer < clamped_layers {
                records.push(SoftMaskRecord {
                    bounds_px: [m.x0, m.y0, pl.w as i32, pl.h as i32],
                    atlas_loc: [pl.x, pl.y, pl.layer, m.default_outside as u32],
                });
            } else {
                // Overflow fallback: safely clamp out-of-range layers to default_outside.
                records.push(SoftMaskRecord {
                    bounds_px: [0, 0, 0, 0],
                    atlas_loc: [0, 0, 0, m.default_outside as u32],
                });
            }
        }

        Self {
            width: layer_w,
            height: layer_h,
            layers: clamped_layers,
            data,
            records,
        }
    }
}

/// Owned backing slabs extracted from [`PreparedGpuScene`] so asynchronous GPU backends
/// (such as zero-copy Metal `newBufferWithBytesNoCopy`) can keep slab memory alive until
/// the submitted command buffer finishes executing on the GPU.
#[derive(Debug, Default)]
pub struct PreparedGpuSceneOwnedSlabs {
    pub instances: Option<PageAlignedSlab<PrimitiveInstance>>,
    pub transforms: Option<PageAlignedSlab<TransformEntry>>,
    pub paints: Option<PageAlignedSlab<PaintShadingRecord>>,
    pub aux_u32: PageAlignedSlab<u32>,
    pub images: Option<Vec<TransducedImage>>,
    pub extra_images: Vec<TransducedImage>,
}

/// True if `img` exceeds hardware `max_tex_dim` on any axis (including 1-bpp byte stride).
#[inline]
fn image_exceeds_max_dim(img: &TransducedImage, max_tex_dim: u32) -> bool {
    match img {
        TransducedImage::Rgba8 { width, height, .. }
        | TransducedImage::Rgba16Straight { width, height, .. } => {
            *width > max_tex_dim || *height > max_tex_dim
        }
        TransducedImage::Bilevel1Bpp {
            width,
            height,
            row_stride_bytes,
            ..
        } => *width > max_tex_dim || *height > max_tex_dim || *row_stride_bytes > max_tex_dim,
    }
}

/// Area-box downsample an oversized `TransducedImage` so both dimensions fit within `max_tex_dim`.
/// Returns `(downsampled_image, converted_1bpp_to_rgba8)`.
fn downsample_image_to_max_dim(
    img: &TransducedImage,
    max_tex_dim: u32,
    is_stencil_mask: bool,
) -> (TransducedImage, bool) {
    let lim = max_tex_dim.max(256);
    match img {
        TransducedImage::Rgba8 {
            width,
            height,
            data,
            ..
        } => {
            let sw = (*width).max(1) as usize;
            let sh = (*height).max(1) as usize;
            let dw = (*width).min(lim).max(1) as usize;
            let dh = (*height).min(lim).max(1) as usize;
            let src = data.as_slice();
            let mut out = PageAlignedSlab::<u8>::zeroed(dw * dh * 4);
            let dst = out.as_mut_slice();
            let sx_per_dx = sw as f64 / dw as f64;
            let sy_per_dy = sh as f64 / dh as f64;
            for dy in 0..dh {
                let fy0 = dy as f64 * sy_per_dy;
                let fy1 = ((dy + 1) as f64 * sy_per_dy).min(sh as f64);
                let iy0 = (fy0.floor() as usize).min(sh - 1);
                let iy1 = (fy1.ceil() as usize).clamp(iy0 + 1, sh);
                for dx in 0..dw {
                    let fx0 = dx as f64 * sx_per_dx;
                    let fx1 = ((dx + 1) as f64 * sx_per_dx).min(sw as f64);
                    let ix0 = (fx0.floor() as usize).min(sw - 1);
                    let ix1 = (fx1.ceil() as usize).clamp(ix0 + 1, sw);
                    let mut acc = [0.0f64; 4];
                    let mut wsum = 0.0f64;
                    for sy in iy0..iy1 {
                        let wy = ((sy + 1) as f64).min(fy1) - (sy as f64).max(fy0);
                        let row = sy * sw;
                        for sx in ix0..ix1 {
                            let wx = ((sx + 1) as f64).min(fx1) - (sx as f64).max(fx0);
                            let w = wx * wy;
                            let o = (row + sx) * 4;
                            if o + 3 < src.len() {
                                acc[0] += src[o] as f64 * w;
                                acc[1] += src[o + 1] as f64 * w;
                                acc[2] += src[o + 2] as f64 * w;
                                acc[3] += src[o + 3] as f64 * w;
                                wsum += w;
                            }
                        }
                    }
                    let inv = if wsum > 1e-9 { 1.0 / wsum } else { 0.0 };
                    let o = (dy * dw + dx) * 4;
                    dst[o] = (acc[0] * inv + 0.5).clamp(0.0, 255.0) as u8;
                    dst[o + 1] = (acc[1] * inv + 0.5).clamp(0.0, 255.0) as u8;
                    dst[o + 2] = (acc[2] * inv + 0.5).clamp(0.0, 255.0) as u8;
                    dst[o + 3] = (acc[3] * inv + 0.5).clamp(0.0, 255.0) as u8;
                }
            }
            (TransducedImage::rgba8(dw as u32, dh as u32, out), false)
        }
        TransducedImage::Rgba16Straight {
            width,
            height,
            data,
            ..
        } => {
            let sw = (*width).max(1) as usize;
            let sh = (*height).max(1) as usize;
            let dw = (*width).min(lim).max(1) as usize;
            let dh = (*height).min(lim).max(1) as usize;
            let src = data.as_slice();
            let mut out = PageAlignedSlab::<u16>::zeroed(dw * dh * 4);
            let dst = out.as_mut_slice();
            let sx_per_dx = sw as f64 / dw as f64;
            let sy_per_dy = sh as f64 / dh as f64;
            for dy in 0..dh {
                let fy0 = dy as f64 * sy_per_dy;
                let fy1 = ((dy + 1) as f64 * sy_per_dy).min(sh as f64);
                let iy0 = (fy0.floor() as usize).min(sh - 1);
                let iy1 = (fy1.ceil() as usize).clamp(iy0 + 1, sh);
                for dx in 0..dw {
                    let fx0 = dx as f64 * sx_per_dx;
                    let fx1 = ((dx + 1) as f64 * sx_per_dx).min(sw as f64);
                    let ix0 = (fx0.floor() as usize).min(sw - 1);
                    let ix1 = (fx1.ceil() as usize).clamp(ix0 + 1, sw);
                    let mut acc = [0.0f64; 4];
                    let mut wsum = 0.0f64;
                    for sy in iy0..iy1 {
                        let wy = ((sy + 1) as f64).min(fy1) - (sy as f64).max(fy0);
                        let row = sy * sw;
                        for sx in ix0..ix1 {
                            let wx = ((sx + 1) as f64).min(fx1) - (sx as f64).max(fx0);
                            let w = wx * wy;
                            let o = (row + sx) * 4;
                            if o + 3 < src.len() {
                                let a = src[o + 3] as f64 / 65535.0;
                                acc[0] += src[o] as f64 * a * w;
                                acc[1] += src[o + 1] as f64 * a * w;
                                acc[2] += src[o + 2] as f64 * a * w;
                                acc[3] += src[o + 3] as f64 * w;
                                wsum += w;
                            }
                        }
                    }
                    let inv = if wsum > 1e-9 { 1.0 / wsum } else { 0.0 };
                    let a_avg = (acc[3] * inv).clamp(0.0, 65535.0);
                    let o = (dy * dw + dx) * 4;
                    if a_avg > 1e-3 {
                        let inv_a = 65535.0 / a_avg;
                        dst[o] = (acc[0] * inv * inv_a + 0.5).clamp(0.0, 65535.0) as u16;
                        dst[o + 1] = (acc[1] * inv * inv_a + 0.5).clamp(0.0, 65535.0) as u16;
                        dst[o + 2] = (acc[2] * inv * inv_a + 0.5).clamp(0.0, 65535.0) as u16;
                        dst[o + 3] = (a_avg + 0.5).clamp(0.0, 65535.0) as u16;
                    }
                }
            }
            (
                TransducedImage::rgba16_straight(dw as u32, dh as u32, out),
                false,
            )
        }
        TransducedImage::Bilevel1Bpp {
            width,
            height,
            row_stride_bytes,
            black_is_1,
            data,
            ..
        } => {
            // Area-box downsample oversized 1-bpp bitplanes into premultiplied RGBA8 so thin
            // 1-bpp lines retain exact coverage rather than dropping under nearest sampling.
            let sw = (*width).max(1) as usize;
            let sh = (*height).max(1) as usize;
            let dw = (*width).min(lim).max(1) as usize;
            let dh = (*height).min(lim).max(1) as usize;
            let stride = (*row_stride_bytes) as usize;
            let src = data.as_slice();
            let mut out = PageAlignedSlab::<u8>::zeroed(dw * dh * 4);
            let dst = out.as_mut_slice();
            let sx_per_dx = sw as f64 / dw as f64;
            let sy_per_dy = sh as f64 / dh as f64;
            for dy in 0..dh {
                let fy0 = dy as f64 * sy_per_dy;
                let fy1 = ((dy + 1) as f64 * sy_per_dy).min(sh as f64);
                let iy0 = (fy0.floor() as usize).min(sh - 1);
                let iy1 = (fy1.ceil() as usize).clamp(iy0 + 1, sh);
                for dx in 0..dw {
                    let fx0 = dx as f64 * sx_per_dx;
                    let fx1 = ((dx + 1) as f64 * sx_per_dx).min(sw as f64);
                    let ix0 = (fx0.floor() as usize).min(sw - 1);
                    let ix1 = (fx1.ceil() as usize).clamp(ix0 + 1, sw);
                    let mut ones = 0u64;
                    let mut total = 0u64;
                    for sy in iy0..iy1 {
                        let row_off = sy * stride;
                        if row_off + stride > src.len() {
                            continue;
                        }
                        let row = &src[row_off..row_off + stride];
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
                        total += (ix1 - ix0) as u64;
                    }
                    let frac_ones = if total > 0 {
                        ones as f64 / total as f64
                    } else {
                        0.0
                    };
                    let ink = if *black_is_1 {
                        frac_ones
                    } else {
                        1.0 - frac_ones
                    };
                    let o = (dy * dw + dx) * 4;
                    if is_stencil_mask {
                        let a = (ink * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                        dst[o] = a;
                        dst[o + 1] = a;
                        dst[o + 2] = a;
                        dst[o + 3] = a;
                    } else {
                        let g = ((1.0 - ink) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                        dst[o] = g;
                        dst[o + 1] = g;
                        dst[o + 2] = g;
                        dst[o + 3] = 255;
                    }
                }
            }
            (TransducedImage::rgba8(dw as u32, dh as u32, out), true)
        }
    }
}

/// Complete prepared GPU scene ready for direct consumption by Metal, WGPU, or Vulkan.
///
/// Borrows `page.instances`, `page.paints`, and `page.images` zero-copy when no sidecars,
/// 16-bit flags, oversized images, or micro-SDF union runs exist!
pub struct PreparedGpuScene<'a> {
    pub reqs: GpuSceneRequirements,
    instances_owned: Option<PageAlignedSlab<PrimitiveInstance>>,
    transforms_owned: Option<PageAlignedSlab<TransformEntry>>,
    paints_owned: Option<PageAlignedSlab<PaintShadingRecord>>,
    images_owned: Option<Vec<TransducedImage>>,
    page: &'a TransducedPage,
    /// Extra `TransducedImage`s appended for periodic tiling pattern tiles (indexed starting at `page.images.len()`).
    pub extra_images: Vec<TransducedImage>,
    /// Packed `16 KiB`-aligned auxiliary buffer (`F32PathHeader`, `F32BandEntry`, `f32_indices`,
    /// `F32QuadCurve`, `TilingPatternRecord`, `SoftMaskRecord`).
    pub aux_u32: PageAlignedSlab<u32>,
    pub aux_header: GpuAuxHeader,
    pub smask_atlas: PackedSoftMaskAtlas,
}

impl<'a> PreparedGpuScene<'a> {
    /// Prepare `page` for GPU execution with a given hardware `max_tex_dim` (default `max_layers = 2048`).
    pub fn prepare(page: &'a TransducedPage, max_tex_dim: u32) -> Self {
        Self::prepare_with_limits(page, max_tex_dim, 2048)
    }

    /// Prepare `page` for GPU execution respecting both `max_tex_dim` and `max_array_layers`.
    pub fn prepare_with_limits(
        page: &'a TransducedPage,
        max_tex_dim: u32,
        max_array_layers: u32,
    ) -> Self {
        let mut reqs = GpuSceneRequirements::analyze(page);
        let has_oversized_images = page
            .images
            .iter()
            .any(|im| image_exceeds_max_dim(im, max_tex_dim));

        // Zero-copy fast path when page has no CPU sidecars, no Rgba16Straight images,
        // no oversized images, and no micro-SDF union runs.
        if !reqs.has_sidecars
            && !reqs.has_rgba16_straight
            && !has_oversized_images
            && !reqs.has_micro_sdf_runs
        {
            let mut aux_u32 = PageAlignedSlab::<u32>::with_capacity(16);
            aux_u32.resize(16, 0);
            return Self {
                reqs,
                instances_owned: None,
                transforms_owned: None,
                paints_owned: None,
                images_owned: None,
                page,
                extra_images: Vec::new(),
                aux_u32,
                aux_header: GpuAuxHeader {
                    smask_atlas_info: [1, 1, 1, 0],
                    ..Default::default()
                },
                smask_atlas: PackedSoftMaskAtlas::empty(),
            };
        }

        // 0. Downsample any oversized images (`> max_tex_dim`) cleanly.
        let mut converted_1bpp_imgs: Vec<(u32, bool)> = Vec::new(); // (img_idx, is_stencil_mask)
        let mut resized_dims: HashMap<u32, (u32, u32)> = HashMap::new();
        let images_owned = if has_oversized_images {
            // Check which 1-bpp images are used as stencil `/ImageMask`s.
            let mut mask_imgs = vec![false; page.images.len()];
            for inst in page.instances.as_slice() {
                if inst.kind() == Some(PrimKind::ImageQuad)
                    && (inst.flags() & prim_flags::STROKED_OR_MASK) != 0
                    && let Some(slot) = mask_imgs.get_mut(inst.payload_a as usize)
                {
                    *slot = true;
                }
            }
            let mut imgs = Vec::with_capacity(page.images.len());
            for (i, im) in page.images.iter().enumerate() {
                if image_exceeds_max_dim(im, max_tex_dim) {
                    let is_mask = mask_imgs[i];
                    let (ds, was_1bpp) = downsample_image_to_max_dim(im, max_tex_dim, is_mask);
                    let (nw, nh) = ds.dimensions();
                    resized_dims.insert(i as u32, (nw, nh));
                    if was_1bpp {
                        converted_1bpp_imgs.push((i as u32, is_mask));
                    }
                    imgs.push(ds);
                } else {
                    imgs.push(im.clone());
                }
            }
            Some(imgs)
        } else {
            None
        };

        // 1. Patch `PaintShadingRecord`s for `Rgba16Straight` flags and any downsampled images.
        let need_paint_patch =
            (reqs.has_rgba16_straight || !resized_dims.is_empty()) && !page.paints.is_empty();
        let mut paints_owned = if need_paint_patch {
            let mut p_slab =
                PageAlignedSlab::<PaintShadingRecord>::with_capacity(page.paints.len());
            p_slab.extend_from_slice(page.paints.as_slice());
            let active_images: &[TransducedImage] = images_owned.as_deref().unwrap_or(&page.images);
            for rec in p_slab.as_mut_slice() {
                if rec.header[0] == paint_kind::IMAGE {
                    let img_idx = rec.header[1];
                    if let Some(TransducedImage::Rgba16Straight { .. }) =
                        active_images.get(img_idx as usize)
                    {
                        rec.header[2] |= image_flags::STRAIGHT_16;
                    }
                    if let Some(&(nw, nh)) = resized_dims.get(&img_idx) {
                        rec.params1[0] = nw as f32;
                        rec.params1[1] = nh as f32;
                    }
                    if let Some(&(_, is_mask)) =
                        converted_1bpp_imgs.iter().find(|&&(id, _)| id == img_idx)
                    {
                        rec.header[2] &= !image_flags::ONE_BPP;
                        if is_mask {
                            // Convert premultiplied tint `params2` into straight RGB for mode 2.
                            let a = rec.params2[3].clamp(0.0, 1.0);
                            if a > 1e-5 {
                                rec.params2[0] = (rec.params2[0] / a).clamp(0.0, 1.0);
                                rec.params2[1] = (rec.params2[1] / a).clamp(0.0, 1.0);
                                rec.params2[2] = (rec.params2[2] / a).clamp(0.0, 1.0);
                            }
                            rec.header[3] = 2;
                        }
                    }
                }
            }
            Some(p_slab)
        } else {
            None
        };

        // 2. Pack soft masks into a deduplicated, shelf-packed 2D-array `R8Unorm` atlas.
        let smask_atlas = PackedSoftMaskAtlas::pack_with_max_layers(
            &page.soft_masks,
            max_tex_dim,
            max_array_layers,
        );

        // 3. Compile all referenced `DirectPathData`, `ClipShapeF32`, `TilingPatternData`,
        //    and coalesce consecutive opaque micro-SDF runs into single nonzero `DirectPathF32`s.
        let page_w_px = page.page_width_px().max(1);
        let page_h_px = page.page_height_px().max(1);
        let mut f32_builder = F32PathPoolBuilder::new(page_w_px as f32, page_h_px as f32);
        #[derive(Copy, Clone)]
        struct RasterizedMaskRef {
            img_id: u32,
            bx0: u32,
            by0: u32,
            bw: u32,
            bh: u32,
        }
        let mut dp_to_f32: HashMap<u32, u32> = HashMap::new();
        let mut dp_raster_cache: HashMap<u32, Option<RasterizedMaskRef>> = HashMap::new();
        let mut clip_f32_to_f32: HashMap<u32, u32> = HashMap::new();
        let mut transforms_owned: Option<PageAlignedSlab<TransformEntry>> = None;

        let mut extra_images: Vec<TransducedImage> = Vec::new();
        let mut pat_to_tile_img: HashMap<u32, u32> = HashMap::new();
        let mut tiling_records: Vec<TilingPatternRecord> = Vec::new();

        let src_insts = page.instances.as_slice();
        let mut insts = PageAlignedSlab::<PrimitiveInstance>::with_capacity(src_insts.len());

        // Track group push soft masks for matching `GroupPop` instances without explicit `GroupPop` extra.
        let mut group_smask_stack: Vec<Option<u16>> = Vec::new();

        let inv_sx = page.viewport.bbox_inv_scale[0];
        let inv_sy = page.viewport.bbox_inv_scale[1];
        let mut idx = 0usize;

        while idx < src_insts.len() {
            // Check for a contiguous run of >= 4 same-color opaque micro-SDFs to coalesce into
            // a single exact geometric-union `DirectPathF32` (eliminating Porter-Duff conflation
            // and 8-bit quantization stalling on tiled micro-rects/lines).
            if reqs.has_micro_sdf_runs
                && let Some(key) = is_gpu_micro_sdf_candidate(page, idx, src_insts[idx])
            {
                let mut end = idx + 1;
                while end < src_insts.len()
                    && is_gpu_micro_sdf_candidate(page, end, src_insts[end]) == Some(key)
                {
                    end += 1;
                }
                if end - idx >= 4
                    && let Some(merged) = compile_micro_sdf_run(
                        page,
                        &src_insts[idx..end],
                        key,
                        inv_sx,
                        inv_sy,
                        &mut f32_builder,
                        smask_atlas.records.len(),
                    )
                {
                    insts.push(merged);
                    reqs.has_f32_paths = true;
                    idx = end;
                    continue;
                }
            }

            let mut inst = src_insts[idx];
            let idx_u32 = idx as u32;
            idx += 1;

            let Some(kind) = inst.kind() else {
                insts.push(inst);
                continue;
            };
            let extra = if page.instance_extras.is_empty() {
                None
            } else {
                page.instance_extras.get(&idx_u32)
            };

            match kind {
                PrimKind::GroupPush => {
                    let (isolated, knockout, gm_sm) = if let Some(InstanceExtra::GroupPush(gm_idx)) =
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
                    let mut f = inst.flags();
                    if isolated {
                        f |= prim_flags::ISOLATED_GROUP;
                    } else {
                        f &= !prim_flags::ISOLATED_GROUP;
                    }
                    if knockout {
                        f |= prim_flags::KNOCKOUT_GROUP;
                    } else {
                        f &= !prim_flags::KNOCKOUT_GROUP;
                    }
                    inst.set_flags(f);
                    group_smask_stack.push(gm_sm);
                }
                PrimKind::GroupPop => {
                    let stack_sm = group_smask_stack.pop().flatten();
                    let pop_sm = if let Some(InstanceExtra::GroupPop(gm_idx)) = extra {
                        page.group_metas
                            .get(*gm_idx as usize)
                            .and_then(|gm| gm.smask_idx)
                            .or(stack_sm)
                    } else {
                        stack_sm
                    };
                    if pop_sm.is_some_and(|i| (i as usize) < smask_atlas.records.len()) {
                        inst.set_smask_idx(pop_sm);
                    } else {
                        inst.set_smask_idx(None);
                    }
                }
                PrimKind::ClipPush => {
                    let flags = inst.flags();
                    if (flags & prim_flags::CLIP_F32) != 0 {
                        let cf_idx = inst.payload_a;
                        let hdr_idx = *clip_f32_to_f32.entry(cf_idx).or_insert_with(|| {
                            if let Some(cf) = page.clip_shapes_f32.get(cf_idx as usize) {
                                let s0 = cf.seg_start as usize;
                                let s1 = s0
                                    .saturating_add(cf.seg_len as usize)
                                    .min(page.clip_segs_f32.len());
                                f32_builder.compile_clip_segs(&page.clip_segs_f32[s0..s1])
                            } else {
                                f32_builder.push_empty()
                            }
                        });
                        inst.payload_a = hdr_idx;
                    } else if let Some(InstanceExtra::ClipDirectPath(dp_idx)) = extra {
                        let hdr_idx = *dp_to_f32.entry(*dp_idx).or_insert_with(|| {
                            if let Some(dp) = page.direct_paths.get(*dp_idx as usize) {
                                f32_builder.compile_direct_path(dp)
                            } else {
                                f32_builder.push_empty()
                            }
                        });
                        inst.payload_a = hdr_idx;
                        inst.set_flags(flags | prim_flags::CLIP_F32);
                    }
                }
                PrimKind::ClipPop => {}
                _ => {
                    // Clear `ONE_BPP_BITPLANE` on ImageQuads whose oversized 1-bpp source was
                    // area-box downsampled to RGBA8 (and propagate stencil alpha into opacity).
                    if kind == PrimKind::ImageQuad
                        && !converted_1bpp_imgs.is_empty()
                        && let Some(&(_, is_mask)) = converted_1bpp_imgs
                            .iter()
                            .find(|&&(id, _)| id == inst.payload_a)
                    {
                        let f = inst.flags() & !prim_flags::ONE_BPP_BITPLANE;
                        inst.set_flags(f);
                        if is_mask
                            && let Some(rec) =
                                page.paints.as_slice().get(inst.paint_or_color as usize)
                        {
                            let ta = rec.params2[3].clamp(0.0, 1.0);
                            let cur_op = f16::from_bits(inst.aux_f16[1]).to_f32();
                            inst.aux_f16[1] =
                                f16::from_f32((cur_op * ta).clamp(0.0, 1.0)).to_bits();
                        }
                    }

                    // Attach per-instance soft mask into `aux_f16[3]` (`smask_idx_plus1`)
                    if let Some(&sm_idx) = page.instance_smasks.get(idx - 1)
                        && sm_idx != u16::MAX
                        && (sm_idx as usize) < smask_atlas.records.len()
                    {
                        inst.set_smask_idx(Some(sm_idx));
                    }

                    // Patch sidecar geometry (`DirectPath` or `TilingPattern`)
                    match extra {
                        Some(InstanceExtra::DirectPath(dp_idx)) => {
                            let dp_id = *dp_idx;
                            let is_solid = (inst.flags() & prim_flags::PAINT_INDIRECT) == 0;
                            let mut emitted_as_mask = false;
                            if is_solid
                                && let Some(dp) = page.direct_paths.get(dp_id as usize)
                                && !dp_to_f32.contains_key(&dp_id)
                                && (dp_raster_cache.contains_key(&dp_id)
                                    || dp.verbs.len() >= 131_072)
                            {
                                let raster_entry = if let Some(&cached) =
                                    dp_raster_cache.get(&dp_id)
                                {
                                    Some(cached)
                                } else if let Some(hdr_idx) =
                                    f32_builder.try_compile_direct_path_bounded(dp, 65_536)
                                {
                                    dp_to_f32.insert(dp_id, hdr_idx);
                                    None
                                } else {
                                    // Hyper-dense path (>65,536 distinct viewport-visible curves):
                                    // rasterize exact 32-subrow analytical coverage once in O(N + P)
                                    // to avoid O(P * N) GPU fragment watchdog timeouts & >100 MiB grid bloat.
                                    let entry = crate::cpu_render::rasterize_direct_path_cov_rgba8(
                                        dp,
                                        page_w_px as usize,
                                        page_h_px as usize,
                                    )
                                    .map(
                                        |(bx0, by0, bw, bh, slab)| {
                                            let raw_img = TransducedImage::rgba8(bw, bh, slab);
                                            let final_img =
                                                if image_exceeds_max_dim(&raw_img, max_tex_dim) {
                                                    downsample_image_to_max_dim(
                                                        &raw_img,
                                                        max_tex_dim,
                                                        true,
                                                    )
                                                    .0
                                                } else {
                                                    raw_img
                                                };
                                            let img_id =
                                                (page.images.len() + extra_images.len()) as u32;
                                            extra_images.push(final_img);
                                            RasterizedMaskRef {
                                                img_id,
                                                bx0,
                                                by0,
                                                bw,
                                                bh,
                                            }
                                        },
                                    );
                                    dp_raster_cache.insert(dp_id, entry);
                                    Some(entry)
                                };

                                if let Some(mask_opt) = raster_entry {
                                    emitted_as_mask = true;
                                    if let Some(RasterizedMaskRef {
                                        img_id,
                                        bx0,
                                        by0,
                                        bw,
                                        bh,
                                    }) = mask_opt
                                    {
                                        let [pr, pg, pb, pa] = inst.paint_or_color.to_le_bytes();
                                        let ca = pa as f32 / 255.0;
                                        let (sr, sg, sb) = if pa > 0 {
                                            let inv = 1.0 / (pa as f32);
                                            (
                                                (pr as f32 * inv).clamp(0.0, 1.0),
                                                (pg as f32 * inv).clamp(0.0, 1.0),
                                                (pb as f32 * inv).clamp(0.0, 1.0),
                                            )
                                        } else {
                                            (0.0, 0.0, 0.0)
                                        };
                                        let p_slab = paints_owned.get_or_insert_with(|| {
                                            let mut s = PageAlignedSlab::with_capacity(
                                                page.paints.len() + 8,
                                            );
                                            s.extend_from_slice(page.paints.as_slice());
                                            s
                                        });
                                        let paint_idx = p_slab.len() as u32;
                                        p_slab.push(PaintShadingRecord {
                                            header: [paint_kind::IMAGE, img_id, 0, 2],
                                            params0: [0.0, 0.0, 1.0, 1.0],
                                            params1: [bw as f32, bh as f32, 0.0, 0.0],
                                            params2: [sr, sg, sb, 1.0],
                                        });

                                        let fwd = Affine2D::new(
                                            bw as f32,
                                            0.0,
                                            0.0,
                                            -(bh as f32),
                                            bx0 as f32,
                                            (by0 + bh) as f32,
                                        );
                                        if let Some(inv_tr) =
                                            TransformEntry::from_forward_affine(fwd)
                                        {
                                            let t_slab =
                                                transforms_owned.get_or_insert_with(|| {
                                                    let mut s = PageAlignedSlab::with_capacity(
                                                        page.transforms.len() + 8,
                                                    );
                                                    s.extend_from_slice(page.transforms.as_slice());
                                                    s
                                                });
                                            let xform_idx = t_slab.len() as u32;
                                            t_slab.push(inv_tr);

                                            let scale_x =
                                                if inv_sx > 0.0 { 1.0 / inv_sx } else { 16.0 };
                                            let scale_y =
                                                if inv_sy > 0.0 { 1.0 / inv_sy } else { 16.0 };
                                            let mq = PrimitiveInstance::quantize_bbox_q12_4(
                                                bx0 as f32,
                                                by0 as f32,
                                                (bx0 + bw) as f32,
                                                (by0 + bh) as f32,
                                                page_w_px,
                                                page_h_px,
                                                scale_x,
                                                scale_y,
                                            );
                                            let old_q = inst.bbox_q12_4;
                                            let clamped_q = [
                                                old_q[0].max(mq[0]),
                                                old_q[1].max(mq[1]),
                                                old_q[2].min(mq[2]),
                                                old_q[3].min(mq[3]),
                                            ];
                                            if clamped_q[2] > clamped_q[0]
                                                && clamped_q[3] > clamped_q[1]
                                            {
                                                inst.bbox_q12_4 = clamped_q;
                                                inst.set_kind(PrimKind::ImageQuad);
                                                let keep_flags = inst.flags()
                                                    & !(prim_flags::EVEN_ODD
                                                        | prim_flags::ONE_BPP_BITPLANE
                                                        | prim_flags::STROKED_OR_MASK);
                                                inst.set_flags(
                                                    keep_flags | prim_flags::PAINT_INDIRECT,
                                                );
                                                inst.inv_ctm_idx = xform_idx;
                                                inst.payload_a = img_id;
                                                inst.paint_or_color = paint_idx;
                                                // For solid `DirectPath`, `paint_or_color`'s alpha
                                                // already carries the effective opacity (`ca`);
                                                // do NOT multiply again by `aux_f16[1]`!
                                                inst.aux_f16[1] =
                                                    f16::from_f32(ca.clamp(0.0, 1.0)).to_bits();
                                                insts.push(inst);
                                            }
                                        }
                                    }
                                }
                            }
                            if emitted_as_mask {
                                continue;
                            }
                            let hdr_idx = *dp_to_f32.entry(dp_id).or_insert_with(|| {
                                if let Some(dp) = page.direct_paths.get(dp_id as usize) {
                                    f32_builder.compile_direct_path(dp)
                                } else {
                                    f32_builder.push_empty()
                                }
                            });
                            inst.set_kind(PrimKind::DirectPathF32);
                            inst.payload_a = hdr_idx;
                        }
                        Some(InstanceExtra::TilingPattern {
                            pat_idx,
                            slug_header,
                            slug_even_odd,
                            direct_path,
                        }) => {
                            if let Some(pat) = page.tiling_patterns.get(*pat_idx as usize) {
                                let tile_img_idx =
                                    *pat_to_tile_img.entry(*pat_idx).or_insert_with(|| {
                                        let tw = pat.tile_w.max(1);
                                        let th = pat.tile_h.max(1);
                                        let need = (tw as usize) * (th as usize) * 4;
                                        let mut slab = PageAlignedSlab::<u8>::zeroed(need);
                                        let copy_n = pat.tile_rgba.len().min(need);
                                        if copy_n > 0 {
                                            slab.as_mut_slice()[..copy_n]
                                                .copy_from_slice(&pat.tile_rgba[..copy_n]);
                                        }
                                        let raw_img = TransducedImage::rgba8(tw, th, slab);
                                        let final_img =
                                            if image_exceeds_max_dim(&raw_img, max_tex_dim) {
                                                downsample_image_to_max_dim(
                                                    &raw_img,
                                                    max_tex_dim,
                                                    false,
                                                )
                                                .0
                                            } else {
                                                raw_img
                                            };
                                        let img_id =
                                            (page.images.len() + extra_images.len()) as u32;
                                        extra_images.push(final_img);
                                        img_id
                                    });

                                let (mask_kind, mask_idx, mask_flags) = if let Some(dp_idx) =
                                    *direct_path
                                {
                                    let even_odd = page
                                        .direct_paths
                                        .get(dp_idx as usize)
                                        .is_some_and(|d| d.even_odd);
                                    let hdr_idx = *dp_to_f32.entry(dp_idx).or_insert_with(|| {
                                        if let Some(dp) = page.direct_paths.get(dp_idx as usize) {
                                            f32_builder.compile_direct_path(dp)
                                        } else {
                                            f32_builder.push_empty()
                                        }
                                    });
                                    (tiling_mask_kind::F32_PATH, hdr_idx, u32::from(even_odd))
                                } else if let Some(shdr) = *slug_header {
                                    (tiling_mask_kind::SLUG, shdr, u32::from(*slug_even_odd))
                                } else {
                                    (tiling_mask_kind::RECT, 0, 0)
                                };

                                let inv_xs = if pat.x_step.abs() > 1e-12 {
                                    1.0 / pat.x_step
                                } else {
                                    0.0
                                };
                                let inv_ys = if pat.y_step.abs() > 1e-12 {
                                    1.0 / pat.y_step
                                } else {
                                    0.0
                                };
                                let m = pat.dev_to_pat;
                                let rec = TilingPatternRecord {
                                    mat_ab_cd: [
                                        (m[0] * inv_xs) as f32,
                                        (m[1] * inv_ys) as f32,
                                        (m[2] * inv_xs) as f32,
                                        (m[3] * inv_ys) as f32,
                                    ],
                                    origin_cell: [
                                        (m[4] * inv_xs).rem_euclid(1.0) as f32,
                                        (m[5] * inv_ys).rem_euclid(1.0) as f32,
                                        pat.cell_px_x,
                                        pat.cell_px_y,
                                    ],
                                    avg_rgba: pat.avg_rgba,
                                    meta: [tile_img_idx, mask_kind, mask_idx, mask_flags],
                                };
                                let rec_idx = tiling_records.len() as u32;
                                tiling_records.push(rec);

                                inst.set_kind(PrimKind::TilingPattern);
                                inst.payload_a = rec_idx;
                                inst.paint_or_color = tile_img_idx;
                            }
                        }
                        _ => {}
                    }
                }
            }
            insts.push(inst);
        }

        // 4. Pack all auxiliary tables into one 16-byte-aligned `PageAlignedSlab<u32>`.
        let mut aux_u32 = PageAlignedSlab::<u32>::with_capacity(64);
        let mut aux_header = GpuAuxHeader {
            smask_atlas_info: [smask_atlas.width, smask_atlas.height, smask_atlas.layers, 0],
            ..Default::default()
        };

        aux_header.f32_headers_u32_offset = push_aligned_pod(&mut aux_u32, &f32_builder.headers);
        aux_header.f32_bands_u32_offset = push_aligned_pod(&mut aux_u32, &f32_builder.bands);
        aux_header.f32_indices_u32_offset = push_aligned_pod(&mut aux_u32, &f32_builder.indices);
        aux_header.f32_curves_u32_offset = push_aligned_pod(&mut aux_u32, &f32_builder.curves);
        aux_header.tiling_records_u32_offset = push_aligned_pod(&mut aux_u32, &tiling_records);
        aux_header.smask_records_u32_offset = push_aligned_pod(&mut aux_u32, &smask_atlas.records);

        let mut aux_flags = 0u32;
        if !f32_builder.headers.is_empty() {
            aux_flags |= 1 << 0;
        }
        if !tiling_records.is_empty() {
            aux_flags |= 1 << 1;
        }
        if !smask_atlas.records.is_empty() {
            aux_flags |= 1 << 2;
        }
        aux_header.flags = aux_flags;

        if aux_u32.len() < 16 {
            aux_u32.resize(16, 0);
        }

        Self {
            reqs,
            instances_owned: Some(insts),
            transforms_owned,
            paints_owned,
            images_owned,
            page,
            extra_images,
            aux_u32,
            aux_header,
            smask_atlas,
        }
    }

    /// Consume `self` and return all owned slabs so async GPU backends can extend slab lifetimes
    /// past `cmd_buf.commit()` without copying.
    pub fn into_owned_slabs(self) -> PreparedGpuSceneOwnedSlabs {
        PreparedGpuSceneOwnedSlabs {
            instances: self.instances_owned,
            transforms: self.transforms_owned,
            paints: self.paints_owned,
            aux_u32: self.aux_u32,
            images: self.images_owned,
            extra_images: self.extra_images,
        }
    }

    #[inline]
    pub fn instances_slab(&self) -> &PageAlignedSlab<PrimitiveInstance> {
        self.instances_owned
            .as_ref()
            .unwrap_or(&self.page.instances)
    }

    #[inline]
    pub fn instances(&self) -> &[PrimitiveInstance] {
        self.instances_slab().as_slice()
    }

    #[inline]
    pub fn transforms_slab(&self) -> &PageAlignedSlab<TransformEntry> {
        self.transforms_owned
            .as_ref()
            .unwrap_or(&self.page.transforms)
    }

    #[inline]
    pub fn transforms(&self) -> &[TransformEntry] {
        self.transforms_slab().as_slice()
    }

    #[inline]
    pub fn paints_slab(&self) -> &PageAlignedSlab<PaintShadingRecord> {
        self.paints_owned.as_ref().unwrap_or(&self.page.paints)
    }

    #[inline]
    pub fn paints(&self) -> &[PaintShadingRecord] {
        self.paints_slab().as_slice()
    }

    #[inline]
    pub fn total_image_count(&self) -> usize {
        self.images_owned
            .as_ref()
            .map_or(self.page.images.len(), Vec::len)
            + self.extra_images.len()
    }

    /// Iterate over all images (page images followed by periodic tiling pattern tiles).
    pub fn all_images(&self) -> impl Iterator<Item = &TransducedImage> {
        let base: &[TransducedImage] = self.images_owned.as_deref().unwrap_or(&self.page.images);
        base.iter().chain(self.extra_images.iter())
    }
}

/// Compile a contiguous run of same-color opaque micro `SdfRect` / `SdfLineCapsule` instances
/// into ONE exact nonzero-winding `DirectPathF32` instance.
fn compile_micro_sdf_run(
    page: &TransducedPage,
    run: &[PrimitiveInstance],
    key: (u32, u8, Option<u16>),
    inv_sx: f32,
    inv_sy: f32,
    f32_builder: &mut F32PathPoolBuilder,
    smask_count: usize,
) -> Option<PrimitiveInstance> {
    let transforms = page.transforms.as_slice();
    let mut raw: Vec<F32QuadCurve> = Vec::with_capacity(run.len() * 2);
    let mut subpaths: Vec<Range<usize>> = Vec::with_capacity(run.len());
    let mut bbox_q = [u16::MAX, u16::MAX, 0u16, 0u16];

    for inst in run {
        let tr = transforms
            .get(inst.inv_ctm_idx as usize)
            .copied()
            .unwrap_or(TransformEntry::IDENTITY);
        let q = inst.bbox_q12_4;
        let clip_x0 = q[0] as f32 * inv_sx;
        let clip_y0 = q[1] as f32 * inv_sy;
        let clip_x1 = q[2] as f32 * inv_sx;
        let clip_y1 = q[3] as f32 * inv_sy;

        let sp_start = raw.len();
        match inst.kind()? {
            PrimKind::SdfRect => {
                if tr.m[1].abs() < 1e-6 && tr.m[2].abs() < 1e-6 {
                    if tr.m[0].abs() < 1e-9 || tr.m[3].abs() < 1e-9 {
                        continue;
                    }
                    let xa = -tr.m[4] / tr.m[0];
                    let xb = (1.0 - tr.m[4]) / tr.m[0];
                    let ya = -tr.m[5] / tr.m[3];
                    let yb = (1.0 - tr.m[5]) / tr.m[3];
                    let mut x0 = xa.min(xb);
                    let mut x1 = xa.max(xb);
                    let mut y0 = ya.min(yb);
                    let mut y1 = ya.max(yb);
                    // Only clamp against quantized scissor bbox if the rect was actually scissored
                    // (`emit_sdf_rect` pads unclipped rects by ±1.0 px before quantization).
                    if x0 < clip_x0 {
                        x0 = clip_x0;
                    }
                    if x1 > clip_x1 {
                        x1 = clip_x1;
                    }
                    if y0 < clip_y0 {
                        y0 = clip_y0;
                    }
                    if y1 > clip_y1 {
                        y1 = clip_y1;
                    }
                    if x1 <= x0 || y1 <= y0 || !x0.is_finite() || !y0.is_finite() {
                        continue;
                    }
                    // Positive-winding rectangle: right edge downward (+1), left edge upward (-1).
                    // Horizontal top/bottom edges never cross horizontal scanlines!
                    raw.push(F32QuadCurve::new([x1, y0], [x1, y1], [x1, y1], true));
                    raw.push(F32QuadCurve::new([x0, y1], [x0, y0], [x0, y0], true));
                } else {
                    // Rotated micro-rect: invert 2×2 affine to map unit corners to device space.
                    let det = tr.m[0] * tr.m[3] - tr.m[1] * tr.m[2];
                    if det.abs() < 1e-12 {
                        continue;
                    }
                    let inv_d = 1.0 / det;
                    let a = tr.m[3] * inv_d;
                    let b = -tr.m[1] * inv_d;
                    let c = -tr.m[2] * inv_d;
                    let d = tr.m[0] * inv_d;
                    let e = -(a * tr.m[4] + c * tr.m[5]);
                    let f = -(b * tr.m[4] + d * tr.m[5]);
                    let pt = |u: f32, v: f32| [a * u + c * v + e, b * u + d * v + f];
                    let mut pts = [pt(0.0, 0.0), pt(1.0, 0.0), pt(1.0, 1.0), pt(0.0, 1.0)];
                    let area2 = (pts[1][0] - pts[0][0]) * (pts[2][1] - pts[0][1])
                        - (pts[1][1] - pts[0][1]) * (pts[2][0] - pts[0][0]);
                    if area2 < 0.0 {
                        pts.swap(1, 3);
                    }
                    for i in 0..4 {
                        let p0 = pts[i];
                        let p1 = pts[(i + 1) & 3];
                        if (p0[1] - p1[1]).abs() > 1e-7 {
                            raw.push(F32QuadCurve::new(p0, p1, p1, true));
                        }
                    }
                }
            }
            PrimKind::SdfLineCapsule => {
                // Inverse of segment transform `m = [ux, -uy, uy, ux, tx, ty]`:
                // `p0 = [-ux*tx + uy*ty, -uy*tx - ux*ty]`, `u = [ux, uy]`, `n = [-uy, ux]`.
                let ux = tr.m[0];
                let uy = tr.m[2];
                let p0x = -(ux * tr.m[4] - uy * tr.m[5]);
                let p0y = -(uy * tr.m[4] + ux * tr.m[5]);
                let len = tr.px_scale[0];
                let hw = tr.px_scale[1];
                let cap = inst.payload_a;
                let nx = -uy * hw;
                let ny = ux * hw;
                if cap == 1 {
                    // Round cap: 2 side lines + 2 semicircular quadratic-pair caps (exact!).
                    let p1x = p0x + ux * len;
                    let p1y = p0y + uy * len;
                    let a_l = [p0x + nx, p0y + ny];
                    let a_r = [p0x - nx, p0y - ny];
                    let b_l = [p1x + nx, p1y + ny];
                    let b_r = [p1x - nx, p1y - ny];
                    let k = 0.552_284_8f32; // circle quarter-arc handle ratio (close to exact)
                    let cap_b = [p1x + ux * hw, p1y + uy * hw];
                    let cap_a = [p0x - ux * hw, p0y - uy * hw];
                    // Positive winding outline around capsule:
                    // a_r -> b_r -> cap_b -> b_l -> a_l -> cap_a -> a_r
                    let push_seg = |out: &mut Vec<F32QuadCurve>, s0: [f32; 2], s1: [f32; 2]| {
                        if (s0[1] - s1[1]).abs() > 1e-7 {
                            out.push(F32QuadCurve::new(s0, s1, s1, true));
                        }
                    };
                    push_seg(&mut raw, a_r, b_r);
                    // Approximate each quarter-circle with 1 exact midpoint quadratic (`sqrt(2)-1` tangent)
                    let tan_q = std::f32::consts::SQRT_2 - 1.0;
                    let _ = k;
                    let q1 = [b_r[0] + ux * hw * tan_q, b_r[1] + uy * hw * tan_q];
                    let q2 = [cap_b[0] - nx * tan_q, cap_b[1] - ny * tan_q];
                    let m1 = [0.5 * (q1[0] + q2[0]), 0.5 * (q1[1] + q2[1])];
                    raw.push(F32QuadCurve::new(b_r, q1, m1, false));
                    raw.push(F32QuadCurve::new(m1, q2, cap_b, false));
                    let q3 = [cap_b[0] + nx * tan_q, cap_b[1] + ny * tan_q];
                    let q4 = [b_l[0] + ux * hw * tan_q, b_l[1] + uy * hw * tan_q];
                    let m2 = [0.5 * (q3[0] + q4[0]), 0.5 * (q3[1] + q4[1])];
                    raw.push(F32QuadCurve::new(cap_b, q3, m2, false));
                    raw.push(F32QuadCurve::new(m2, q4, b_l, false));
                    push_seg(&mut raw, b_l, a_l);
                    let q5 = [a_l[0] - ux * hw * tan_q, a_l[1] - uy * hw * tan_q];
                    let q6 = [cap_a[0] + nx * tan_q, cap_a[1] + ny * tan_q];
                    let m3 = [0.5 * (q5[0] + q6[0]), 0.5 * (q5[1] + q6[1])];
                    raw.push(F32QuadCurve::new(a_l, q5, m3, false));
                    raw.push(F32QuadCurve::new(m3, q6, cap_a, false));
                    let q7 = [cap_a[0] - nx * tan_q, cap_a[1] - ny * tan_q];
                    let q8 = [a_r[0] - ux * hw * tan_q, a_r[1] - uy * hw * tan_q];
                    let m4 = [0.5 * (q7[0] + q8[0]), 0.5 * (q7[1] + q8[1])];
                    raw.push(F32QuadCurve::new(cap_a, q7, m4, false));
                    raw.push(F32QuadCurve::new(m4, q8, a_r, false));
                } else {
                    // Butt (0) or Square (2) cap: exact oriented rectangle
                    let ext = if cap == 2 { hw } else { 0.0 };
                    let ax = p0x - ux * ext;
                    let ay = p0y - uy * ext;
                    let bx = p0x + ux * (len + ext);
                    let by = p0y + uy * (len + ext);
                    let pts = [
                        [ax - nx, ay - ny],
                        [bx - nx, by - ny],
                        [bx + nx, by + ny],
                        [ax + nx, ay + ny],
                    ];
                    for i in 0..4 {
                        let s0 = pts[i];
                        let s1 = pts[(i + 1) & 3];
                        if (s0[1] - s1[1]).abs() > 1e-7 {
                            raw.push(F32QuadCurve::new(s0, s1, s1, true));
                        }
                    }
                }
            }
            _ => continue,
        }
        if raw.len() > sp_start {
            subpaths.push(sp_start..raw.len());
            bbox_q[0] = bbox_q[0].min(q[0]);
            bbox_q[1] = bbox_q[1].min(q[1]);
            bbox_q[2] = bbox_q[2].max(q[2]);
            bbox_q[3] = bbox_q[3].max(q[3]);
        }
    }

    if raw.is_empty() || bbox_q[2] <= bbox_q[0] || bbox_q[3] <= bbox_q[1] {
        return None;
    }

    let hdr_idx = f32_builder.compile_subpath_curves(&raw, Some(&subpaths));
    let (color, slot, sm) = key;
    let mut merged = PrimitiveInstance {
        bbox_q12_4: bbox_q,
        kind_blend_meta: PrimitiveInstance::pack_meta(
            PrimKind::DirectPathF32,
            PdfBlendMode::Normal,
            slot,
            0, // nonzero fill rule (exact geometric union of positive-winding shapes!)
        ),
        inv_ctm_idx: 0,
        payload_a: hdr_idx,
        paint_or_color: color,
        aux_f16: PrimitiveInstance::pack_aux_f16(0.0, 1.0, 0.0, 0.0),
    };
    if sm.is_some_and(|i| (i as usize) < smask_count) {
        merged.set_smask_idx(sm);
    }
    Some(merged)
}

/// Push a `Pod` slice into `dst` starting on a 4-`u32` (16-byte) boundary, returning its word offset.
fn push_aligned_pod<T: Pod>(dst: &mut PageAlignedSlab<u32>, items: &[T]) -> u32 {
    while !dst.len().is_multiple_of(4) {
        dst.push(0);
    }
    let off = dst.len() as u32;
    if !items.is_empty() {
        let bytes: &[u8] = bytemuck::cast_slice(items);
        debug_assert!(bytes.len().is_multiple_of(4));
        let words: &[u32] = bytemuck::cast_slice(bytes);
        dst.extend_from_slice(words);
    }
    off
}

/// Viewport tile descriptor produced by [`compute_viewport_tiles`] for oversized pages.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct ViewportTile {
    pub x0: u32,
    pub y0: u32,
    pub width: u32,
    pub height: u32,
    pub viewport: ViewportUniforms,
}

/// Partition `(vp_w, vp_h)` into viewport tiles `<= max_tile_dim` adjusting `zoom_pan` cleanly
/// so arbitrarily large pages render on GPUs with finite `maxTextureDimension2D`.
pub fn compute_viewport_tiles(base_vp: &ViewportUniforms, max_tile_dim: u32) -> Vec<ViewportTile> {
    let vp_w = (base_vp.viewport_size_px[0].round() as u32).max(1);
    let vp_h = (base_vp.viewport_size_px[1].round() as u32).max(1);
    let tile_dim = max_tile_dim.max(64);
    if vp_w <= tile_dim && vp_h <= tile_dim {
        return vec![ViewportTile {
            x0: 0,
            y0: 0,
            width: vp_w,
            height: vp_h,
            viewport: *base_vp,
        }];
    }
    let mut tiles = Vec::new();
    let mut y0 = 0u32;
    while y0 < vp_h {
        let th = (vp_h - y0).min(tile_dim);
        let mut x0 = 0u32;
        while x0 < vp_w {
            let tw = (vp_w - x0).min(tile_dim);
            let mut tvp = *base_vp;
            tvp.set_viewport_size(tw, th);
            tvp.set_zoom_pan(
                base_vp.zoom_pan[0],
                base_vp.zoom_pan[1],
                base_vp.zoom_pan[2] - x0 as f32,
                base_vp.zoom_pan[3] - y0 as f32,
            );
            tiles.push(ViewportTile {
                x0,
                y0,
                width: tw,
                height: th,
                viewport: tvp,
            });
            x0 += tw;
        }
        y0 += th;
    }
    tiles
}

// =================================================================================================
// Exact `f32` Device-Space Y-Monotonic 2D Curve-Band Path Compiler (`DirectPathData` & `ClipShapeF32`)
// =================================================================================================

#[derive(Default)]
struct F32PathPoolBuilder {
    page_w: f32,
    page_h: f32,
    headers: Vec<F32PathHeader>,
    bands: Vec<F32BandEntry>,
    indices: Vec<u32>,
    curves: Vec<F32QuadCurve>,
}

const MAX_CUBIC_SUBDIV: u32 = 8;

fn reduce_cubic_dev(
    p0: [f32; 2],
    p1: [f32; 2],
    p2: [f32; 2],
    p3: [f32; 2],
    tol_px: f32,
    depth: u32,
    out: &mut Vec<F32QuadCurve>,
) {
    let ex = p3[0] - 3.0 * p2[0] + 3.0 * p1[0] - p0[0];
    let ey = p3[1] - 3.0 * p2[1] + 3.0 * p1[1] - p0[1];
    let err = ex.hypot(ey) / 31.176_914;
    if err <= tol_px || depth >= MAX_CUBIC_SUBDIV {
        let q1 = [
            0.75 * (p1[0] + p2[0]) - 0.25 * (p0[0] + p3[0]),
            0.75 * (p1[1] + p2[1]) - 0.25 * (p0[1] + p3[1]),
        ];
        out.push(F32QuadCurve::new(p0, q1, p3, false));
        return;
    }
    let m01 = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
    let m12 = [0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])];
    let m23 = [0.5 * (p2[0] + p3[0]), 0.5 * (p2[1] + p3[1])];
    let m012 = [0.5 * (m01[0] + m12[0]), 0.5 * (m01[1] + m12[1])];
    let m123 = [0.5 * (m12[0] + m23[0]), 0.5 * (m12[1] + m23[1])];
    let mid = [0.5 * (m012[0] + m123[0]), 0.5 * (m012[1] + m123[1])];
    reduce_cubic_dev(p0, m01, m012, mid, tol_px, depth + 1, out);
    reduce_cubic_dev(mid, m123, m23, p3, tol_px, depth + 1, out);
}

/// Split `c` at its Y-extremum if non-monotonic so every output curve is strictly Y-monotonic
/// (`y0 < y2` or `y0 > y2`, with `y1` clamped into `[min(y0, y2), max(y0, y2)]`), skipping pure
/// horizontal segments which never cross horizontal scanlines.
#[inline]
fn push_y_monotonic(c: F32QuadCurve, out: &mut Vec<F32QuadCurve>) {
    let [x0, y0, x1, y1] = c.p01;
    let [x2, y2] = c.p2;
    let is_line = (c.flags & 1) != 0;
    if is_line {
        if (y0 - y2).abs() > 1e-7 {
            out.push(F32QuadCurve::new([x0, y0], [x2, y2], [x2, y2], true));
        }
        return;
    }
    let denom = y0 - 2.0 * y1 + y2;
    if denom.abs() > 1e-8 {
        let t = (y0 - y1) / denom;
        if t > 1e-5 && t < 1.0 - 1e-5 {
            let mt = 1.0 - t;
            let a0 = [mt * x0 + t * x1, mt * y0 + t * y1];
            let a1 = [mt * x1 + t * x2, mt * y1 + t * y2];
            let mid = [mt * a0[0] + t * a1[0], mt * a0[1] + t * a1[1]];
            if (y0 - mid[1]).abs() > 1e-7 {
                let lo = y0.min(mid[1]);
                let hi = y0.max(mid[1]);
                out.push(F32QuadCurve::new(
                    [x0, y0],
                    [a0[0], a0[1].clamp(lo, hi)],
                    mid,
                    false,
                ));
            }
            if (mid[1] - y2).abs() > 1e-7 {
                let lo = mid[1].min(y2);
                let hi = mid[1].max(y2);
                out.push(F32QuadCurve::new(
                    mid,
                    [a1[0], a1[1].clamp(lo, hi)],
                    [x2, y2],
                    false,
                ));
            }
            return;
        }
    }
    if (y0 - y2).abs() > 1e-7 {
        let lo = y0.min(y2);
        let hi = y0.max(y2);
        out.push(F32QuadCurve::new(
            [x0, y0],
            [x1, y1.clamp(lo, hi)],
            [x2, y2],
            false,
        ));
    }
}

impl F32PathPoolBuilder {
    fn new(page_w: f32, page_h: f32) -> Self {
        Self {
            page_w,
            page_h,
            ..Self::default()
        }
    }

    fn push_empty(&mut self) -> u32 {
        let id = self.headers.len() as u32;
        self.headers.push(F32PathHeader::default());
        id
    }

    fn compile_clip_segs(&mut self, segs: &[ClipSegF32]) -> u32 {
        if segs.is_empty() {
            return self.push_empty();
        }
        let mut raw = Vec::with_capacity(segs.len());
        for s in segs {
            if !s.p0x.is_finite()
                || !s.p0y.is_finite()
                || !s.p1x.is_finite()
                || !s.p1y.is_finite()
                || !s.p2x.is_finite()
                || !s.p2y.is_finite()
            {
                continue;
            }
            if s.is_line {
                if (s.p0x - s.p2x).abs() < 1e-6 && (s.p0y - s.p2y).abs() < 1e-6 {
                    continue;
                }
                raw.push(F32QuadCurve::new(
                    [s.p0x, s.p0y],
                    [s.p2x, s.p2y],
                    [s.p2x, s.p2y],
                    true,
                ));
            } else {
                raw.push(F32QuadCurve::new(
                    [s.p0x, s.p0y],
                    [s.p1x, s.p1y],
                    [s.p2x, s.p2y],
                    false,
                ));
            }
        }
        // ClipSegF32 is a flat segment list without explicit subpath boundaries.
        self.compile_subpath_curves(&raw, None)
    }

    fn extract_direct_path_raw(dp: &DirectPathData) -> (Vec<F32QuadCurve>, Vec<Range<usize>>) {
        let mut raw = Vec::with_capacity(dp.verbs.len());
        let mut subpaths: Vec<Range<usize>> = Vec::new();
        let coords = &dp.coords;
        let mut ci = 0usize;
        let mut cur = [0.0f32; 2];
        let mut start = [0.0f32; 2];
        let mut has_cur = false;
        let mut sp_start = 0usize;

        let push_line = |out: &mut Vec<F32QuadCurve>, a: [f32; 2], b: [f32; 2]| {
            if !a[0].is_finite() || !a[1].is_finite() || !b[0].is_finite() || !b[1].is_finite() {
                return;
            }
            if (a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6 {
                return;
            }
            out.push(F32QuadCurve::new(a, b, b, true));
        };

        for &v in &dp.verbs {
            match v {
                0 if ci + 1 < coords.len() => {
                    if has_cur {
                        push_line(&mut raw, cur, start);
                        if raw.len() > sp_start {
                            subpaths.push(sp_start..raw.len());
                        }
                    }
                    sp_start = raw.len();
                    cur = [coords[ci], coords[ci + 1]];
                    start = cur;
                    has_cur = true;
                    ci += 2;
                }
                1 if ci + 1 < coords.len() => {
                    let next = [coords[ci], coords[ci + 1]];
                    if has_cur {
                        push_line(&mut raw, cur, next);
                    } else {
                        sp_start = raw.len();
                        start = next;
                        has_cur = true;
                    }
                    cur = next;
                    ci += 2;
                }
                2 if ci + 3 < coords.len() => {
                    let p1 = [coords[ci], coords[ci + 1]];
                    let p2 = [coords[ci + 2], coords[ci + 3]];
                    ci += 4;
                    if !has_cur {
                        sp_start = raw.len();
                        cur = p2;
                        start = p2;
                        has_cur = true;
                        continue;
                    }
                    if cur[0].is_finite()
                        && cur[1].is_finite()
                        && p1[0].is_finite()
                        && p1[1].is_finite()
                        && p2[0].is_finite()
                        && p2[1].is_finite()
                    {
                        raw.push(F32QuadCurve::new(cur, p1, p2, false));
                    }
                    cur = p2;
                }
                3 if ci + 5 < coords.len() => {
                    let p1 = [coords[ci], coords[ci + 1]];
                    let p2 = [coords[ci + 2], coords[ci + 3]];
                    let p3 = [coords[ci + 4], coords[ci + 5]];
                    ci += 6;
                    if !has_cur {
                        sp_start = raw.len();
                        cur = p3;
                        start = p3;
                        has_cur = true;
                        continue;
                    }
                    if cur[0].is_finite()
                        && cur[1].is_finite()
                        && p1[0].is_finite()
                        && p1[1].is_finite()
                        && p2[0].is_finite()
                        && p2[1].is_finite()
                        && p3[0].is_finite()
                        && p3[1].is_finite()
                    {
                        reduce_cubic_dev(cur, p1, p2, p3, 0.10, 0, &mut raw);
                    }
                    cur = p3;
                }
                4 => {
                    if has_cur {
                        push_line(&mut raw, cur, start);
                        if raw.len() > sp_start {
                            subpaths.push(sp_start..raw.len());
                        }
                    }
                    cur = start;
                    has_cur = false;
                    sp_start = raw.len();
                }
                _ => {}
            }
        }
        if has_cur {
            push_line(&mut raw, cur, start);
            if raw.len() > sp_start {
                subpaths.push(sp_start..raw.len());
            }
        }
        (raw, subpaths)
    }

    fn compile_direct_path(&mut self, dp: &DirectPathData) -> u32 {
        let (raw, subpaths) = Self::extract_direct_path_raw(dp);
        self.compile_subpath_curves_inner(&raw, Some(&subpaths), None)
            .unwrap()
    }

    fn try_compile_direct_path_bounded(
        &mut self,
        dp: &DirectPathData,
        max_distinct_curves: usize,
    ) -> Option<u32> {
        let (raw, subpaths) = Self::extract_direct_path_raw(dp);
        self.compile_subpath_curves_inner(&raw, Some(&subpaths), Some(max_distinct_curves))
    }

    /// Split all curves to strictly Y-monotonic segments, build exact horizontal band × X-tile
    /// spatial grid with Jordan-Curve-Theorem closed-subpath X-culling + `right_full_wind: i32`
    /// prefix sums, and sort every cell's active curves by descending `max_x`.
    fn compile_subpath_curves(
        &mut self,
        raw: &[F32QuadCurve],
        closed_subpaths: Option<&[Range<usize>]>,
    ) -> u32 {
        self.compile_subpath_curves_inner(raw, closed_subpaths, None)
            .unwrap()
    }

    fn compile_subpath_curves_inner(
        &mut self,
        raw: &[F32QuadCurve],
        closed_subpaths: Option<&[Range<usize>]>,
        max_distinct_curves: Option<usize>,
    ) -> Option<u32> {
        if raw.is_empty() {
            return Some(self.push_empty());
        }

        let has_vp = self.page_w > 0.0 && self.page_h > 0.0;
        let vp_m = 4.0f32;
        let vp_x_lo = -vp_m;
        let vp_x_hi = self.page_w + vp_m;
        let vp_x_right_collapse = vp_x_hi + 2.0;
        let vp_y_lo = -vp_m;
        let vp_y_hi = self.page_h + vp_m;

        // 1. Convert to strictly Y-monotonic curves while preserving closed subpath ranges,
        //    culling curves strictly outside the visible viewport and collapsing curves strictly
        //    right of `page_w + 4` to vertical segments at `x = page_w + 6` (exact +X ray crossings).
        let mut mono: Vec<F32QuadCurve> = Vec::with_capacity(raw.len());
        let mut mono_subpaths: Vec<(Range<usize>, f32, f32)> = Vec::new();
        let mut tmp_sp: Vec<F32QuadCurve> = Vec::new();
        let mut culled_left = false;

        let mut filter_and_push = |c: F32QuadCurve, dst: &mut Vec<F32QuadCurve>| {
            let [x0, y0, x1, _] = c.p01;
            let [x2, y2] = c.p2;
            let c_min_y = y0.min(y2);
            let c_max_y = y0.max(y2);
            let c_min_x = x0.min(x1).min(x2);
            let c_max_x = x0.max(x1).max(x2);
            if has_vp {
                if c_max_y < vp_y_lo || c_min_y > vp_y_hi {
                    return;
                }
                if c_max_x < vp_x_lo {
                    culled_left = true;
                    return;
                }
                if c_min_x > vp_x_hi {
                    dst.push(F32QuadCurve {
                        p01: [vp_x_right_collapse, y0, vp_x_right_collapse, y2],
                        p2: [vp_x_right_collapse, y2],
                        flags: 1,
                        weight: c.weight,
                    });
                    return;
                }
            }
            dst.push(c);
        };

        if let Some(sps) = closed_subpaths {
            mono_subpaths.reserve(sps.len());
            for sp in sps {
                tmp_sp.clear();
                for &c in &raw[sp.start..sp.end] {
                    push_y_monotonic(c, &mut tmp_sp);
                }
                if tmp_sp.is_empty() {
                    continue;
                }
                let mut sp_min_x = f32::INFINITY;
                let mut sp_max_x = f32::NEG_INFINITY;
                let mut sp_min_y = f32::INFINITY;
                let mut sp_max_y = f32::NEG_INFINITY;
                for c in &tmp_sp {
                    sp_min_x = sp_min_x.min(c.p01[0]).min(c.p01[2]).min(c.p2[0]);
                    sp_max_x = sp_max_x.max(c.p01[0]).max(c.p01[2]).max(c.p2[0]);
                    sp_min_y = sp_min_y.min(c.p01[1]).min(c.p2[1]);
                    sp_max_y = sp_max_y.max(c.p01[1]).max(c.p2[1]);
                }
                // Jordan Curve Theorem: a closed subpath strictly outside the viewport on any side
                // contributes identically 0 net winding at every pixel inside `[0, page_w] x [0, page_h]`.
                if has_vp
                    && (sp_max_x < vp_x_lo
                        || sp_min_x > vp_x_hi
                        || sp_max_y < vp_y_lo
                        || sp_min_y > vp_y_hi)
                {
                    continue;
                }
                let s0 = mono.len();
                for &c in &tmp_sp {
                    filter_and_push(c, &mut mono);
                }
                if mono.len() > s0 {
                    // Use the UNCULLED closed-subpath X-span `(sp_min_x, sp_max_x)` so culling a
                    // left-of-viewport edge (e.g. a full-bleed frame at `x = -60`) never shrinks
                    // the subpath's Jordan-Curve-Theorem X range past the viewport!
                    mono_subpaths.push((s0..mono.len(), sp_min_x, sp_max_x));
                }
            }
        } else {
            for &c in raw {
                tmp_sp.clear();
                push_y_monotonic(c, &mut tmp_sp);
                for &mc in &tmp_sp {
                    filter_and_push(mc, &mut mono);
                }
            }
        }

        if mono.is_empty() {
            return Some(self.push_empty());
        }

        // Exact algebraic curve-multiplicity coalescing: when a path contains many repeated
        // identical oriented/anti-oriented segments (e.g. stacked overlays or CAD hatches),
        // fold exact duplicates into a single curve carrying their summed `i32` winding `weight`
        // (and drop net-zero cancelled pairs) with 100% mathematical equivalence!
        if mono.len() > 256 {
            let mut dedup_map: HashMap<[u32; 7], usize> = HashMap::new();
            let mut dedup_curves: Vec<F32QuadCurve> = Vec::new();
            let mut saw_dup = false;
            for &c in &mono {
                let is_line = (c.flags & 1) != 0;
                // Canonicalize orientation so `y0 < y2` and opposing segments cancel algebraically.
                let (p0, p1, p2, w) = if c.p01[1] < c.p2[1] {
                    ([c.p01[0], c.p01[1]], [c.p01[2], c.p01[3]], c.p2, c.weight)
                } else {
                    let p1_rev = if is_line {
                        [c.p01[0], c.p01[1]]
                    } else {
                        [c.p01[2], c.p01[3]]
                    };
                    (c.p2, p1_rev, [c.p01[0], c.p01[1]], c.weight)
                };
                let key = [
                    p0[0].to_bits(),
                    p0[1].to_bits(),
                    p1[0].to_bits(),
                    p1[1].to_bits(),
                    p2[0].to_bits(),
                    p2[1].to_bits(),
                    c.flags,
                ];
                if let Some(&idx) = dedup_map.get(&key) {
                    dedup_curves[idx].weight = dedup_curves[idx].weight.saturating_add(w);
                    saw_dup = true;
                } else {
                    let idx = dedup_curves.len();
                    dedup_map.insert(key, idx);
                    dedup_curves.push(F32QuadCurve {
                        p01: [p0[0], p0[1], p1[0], p1[1]],
                        p2,
                        flags: c.flags,
                        weight: w,
                    });
                }
            }
            if saw_dup {
                dedup_curves.retain(|c| c.weight != 0);
                if dedup_curves.len() * 4 <= mono.len() * 3 {
                    mono = dedup_curves;
                    mono_subpaths.clear();
                    if mono.is_empty() {
                        return Some(self.push_empty());
                    }
                }
            }
        }

        if let Some(limit) = max_distinct_curves
            && mono.len() > limit
        {
            return None;
        }

        // 2. Compute tight viewport-clamped device bbox.
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for c in &mono {
            let [x0, y0, x1, y1] = c.p01;
            let [x2, y2] = c.p2;
            min_x = min_x.min(x0).min(x1).min(x2);
            max_x = max_x.max(x0).max(x1).max(x2);
            min_y = min_y.min(y0).min(y1).min(y2);
            max_y = max_y.max(y0).max(y1).max(y2);
        }
        if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
            return Some(self.push_empty());
        }
        if has_vp {
            if culled_left {
                min_x = min_x.min(vp_x_lo);
            } else {
                min_x = min_x.max(vp_x_lo);
            }
            max_x = max_x.min(vp_x_right_collapse);
            min_y = min_y.max(vp_y_lo);
            max_y = max_y.min(vp_y_hi);
        }
        if max_x <= min_x || max_y <= min_y {
            return Some(self.push_empty());
        }

        let pad_x = ((max_x - min_x) * (1.0 / 1024.0)).max(1e-3);
        let pad_y = ((max_y - min_y) * (1.0 / 1024.0)).max(1e-3);
        min_x -= pad_x;
        max_x += pad_x;
        min_y -= pad_y;
        max_y += pad_y;
        let ext_x = (max_x - min_x).max(1e-6);
        let ext_y = (max_y - min_y).max(1e-6);

        let n = mono.len();
        let mut num_h = (n / 8).next_power_of_two().clamp(4, 128);

        // Choose X-tile column count `num_x` and adaptively bound total cell index fan-out to
        // `<= 4,000,000` u32s (16 MiB) so long page-spanning segments never explode RAM!
        let mut num_x: usize = if n <= 64 || ext_x <= 16.0 {
            1
        } else if !mono_subpaths.is_empty() && mono_subpaths.len() >= 16 {
            let sum_w: f64 = mono_subpaths
                .iter()
                .map(|&(_, sx0, sx1)| (sx1.min(max_x) - sx0.max(min_x)).max(0.0) as f64)
                .sum();
            let avg_w = (sum_w / mono_subpaths.len() as f64) as f32;
            if avg_w < ext_x * 0.25 {
                let target = (ext_x / avg_w.max(8.0)).ceil() as usize;
                target.next_power_of_two().clamp(4, 64)
            } else if n > 2048 {
                16
            } else {
                8
            }
        } else if n > 2048 {
            16
        } else if n > 256 {
            8
        } else {
            1
        };

        if n > 1024 {
            let mut sum_y_frac = 0.0f64;
            let mut sum_x_frac = 0.0f64;
            for c in &mono {
                let [x0, y0, x1, _] = c.p01;
                let [x2, y2] = c.p2;
                let cy0 = y0.min(y2).clamp(min_y, max_y);
                let cy1 = y0.max(y2).clamp(min_y, max_y);
                let cx0 = x0.min(x1).min(x2).clamp(min_x, max_x);
                let cx1 = x0.max(x1).max(x2).clamp(min_x, max_x);
                sum_y_frac += ((cy1 - cy0) / ext_y) as f64;
                sum_x_frac += ((cx1 - cx0) / ext_x) as f64;
            }
            let avg_y_frac = sum_y_frac / (n as f64);
            let avg_x_frac = sum_x_frac / (n as f64);
            const MAX_GRID_INDICES: f64 = 4_000_000.0;
            loop {
                let y_fan = 1.0 + avg_y_frac * (num_h as f64);
                let x_fan = if num_x > 1 {
                    1.0 + avg_x_frac * (num_x as f64)
                } else {
                    1.0
                };
                if (n as f64) * y_fan * x_fan <= MAX_GRID_INDICES {
                    break;
                }
                if num_x > 1 {
                    num_x = (num_x / 2).max(1);
                } else if num_h > 4 {
                    num_h = (num_h / 2).max(4);
                } else {
                    break;
                }
            }
        }
        let nh_f = num_h as f32;

        let h_band_offset = self.bands.len() as u32;
        let index_base = self.indices.len() as u32;
        let curve_base = self.curves.len() as u32;
        self.curves.extend_from_slice(&mono);

        if num_x == 1 {
            let mut h_lists: Vec<Vec<(f32, u32)>> = vec![Vec::new(); num_h];
            for (ci, c) in mono.iter().enumerate() {
                let [x0, y0, x1, _] = c.p01;
                let [x2, y2] = c.p2;
                let c_max_x = x0.max(x1).max(x2);
                let c_min_y = y0.min(y2);
                let c_max_y = y0.max(y2);
                let ny0 = ((c_min_y - min_y) / ext_y * nh_f - 1e-3)
                    .floor()
                    .clamp(0.0, (num_h - 1) as f32) as usize;
                let ny1 = ((c_max_y - min_y) / ext_y * nh_f + 1e-3)
                    .floor()
                    .clamp(0.0, (num_h - 1) as f32) as usize;
                for list in &mut h_lists[ny0..=ny1] {
                    list.push((c_max_x, ci as u32));
                }
            }
            for list in &mut h_lists {
                list.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                let local_off = (self.indices.len() as u32) - index_base;
                let count = list.len() as u32;
                self.bands.push(F32BandEntry {
                    count,
                    offset: local_off,
                });
                for &(_, ci) in list.iter() {
                    self.indices.push(ci);
                }
            }
        } else {
            let total_cells = num_h * num_x;
            let mut cells: Vec<Vec<(f32, u32)>> = vec![Vec::new(); total_cells];
            let mut right_full_wind: Vec<i32> = vec![0i32; total_cells];
            let tile_w = ext_x / (num_x as f32);
            let band_h = ext_y / (num_h as f32);
            // Pad tile acceptance bounds by `tile_pad_x` so pixel boxes straddling a tile
            // boundary at zoom >= 0.25 (`0.5 * inv_zx <= 2.0`) never miss an adjacent curve!
            let tile_pad_x = 2.0f32.max(ext_x * 1e-4);

            let insert_curve = |ci: usize,
                                c: &F32QuadCurve,
                                tx_lo_limit: usize,
                                tx_hi_limit: usize,
                                cells: &mut [Vec<(f32, u32)>],
                                right_full_wind: &mut [i32]| {
                let [x0, y0, x1, _] = c.p01;
                let [x2, y2] = c.p2;
                let c_min_x = x0.min(x1).min(x2);
                let c_max_x = x0.max(x1).max(x2);
                let c_min_y = y0.min(y2);
                let c_max_y = y0.max(y2);
                let dir: i32 = c.weight;

                let ny0 = ((c_min_y - min_y) / ext_y * nh_f - 1e-3)
                    .floor()
                    .clamp(0.0, (num_h - 1) as f32) as usize;
                let ny1 = ((c_max_y - min_y) / ext_y * nh_f + 1e-3)
                    .floor()
                    .clamp(0.0, (num_h - 1) as f32) as usize;

                // Curve only affects tiles `tx` whose padded left edge `tile_x0 - tile_pad_x <= c_max_x`.
                let max_tx = (((c_max_x + tile_pad_x - min_x) / tile_w).floor() as isize)
                    .clamp(0, (num_x - 1) as isize) as usize;
                let eff_hi = max_tx.min(tx_hi_limit);
                if tx_lo_limit > eff_hi {
                    return;
                }

                for by in ny0..=ny1 {
                    let band_y0 = min_y + (by as f32) * band_h;
                    let band_y1 = band_y0 + band_h;
                    let full_band_y = c_min_y <= band_y0 - 1e-4 && c_max_y >= band_y1 + 1e-4;
                    let row_base = by * num_x;
                    for tx in tx_lo_limit..=eff_hi {
                        let tile_x1 = min_x + ((tx + 1) as f32) * tile_w;
                        if full_band_y && c_min_x >= tile_x1 + tile_pad_x {
                            right_full_wind[row_base + tx] += dir;
                        } else {
                            cells[row_base + tx].push((c_max_x, ci as u32));
                        }
                    }
                }
            };

            if !mono_subpaths.is_empty() {
                // Jordan Curve Theorem: a closed subpath `S` strictly right of a tile's padded
                // right edge (`S.min_x > tile_x1 + tile_pad_x`) contributes net winding 0 at
                // every scanline `y` -> only insert `S`'s edges into tiles intersecting `S`'s X-span!
                for &(ref sp, smin_x, smax_x) in &mono_subpaths {
                    let sp_tx0 = (((smin_x - tile_pad_x - min_x) / tile_w).floor() as isize)
                        .clamp(0, (num_x - 1) as isize) as usize;
                    let sp_tx1 = (((smax_x + tile_pad_x - min_x) / tile_w).floor() as isize)
                        .clamp(0, (num_x - 1) as isize) as usize;
                    for (ci, curve) in mono.iter().enumerate().take(sp.end).skip(sp.start) {
                        insert_curve(ci, curve, sp_tx0, sp_tx1, &mut cells, &mut right_full_wind);
                    }
                }
            } else {
                for (ci, c) in mono.iter().enumerate() {
                    insert_curve(ci, c, 0, num_x - 1, &mut cells, &mut right_full_wind);
                }
            }

            for cell_idx in 0..total_cells {
                let list = &mut cells[cell_idx];
                list.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                let local_off = (self.indices.len() as u32) - index_base;
                let count = list.len() as u32;
                self.bands.push(F32BandEntry {
                    count,
                    offset: local_off,
                });
                // When `num_x > 1`, word 0 at `local_off` is `right_full_wind: i32`,
                // immediately followed by `count` curve indices!
                self.indices.push(right_full_wind[cell_idx] as u32);
                for &(_, ci) in list.iter() {
                    self.indices.push(ci);
                }
            }
        }

        let hdr_id = self.headers.len() as u32;
        self.headers.push(F32PathHeader {
            bbox_dev: [min_x, min_y, max_x, max_y],
            h_band_offset,
            band_counts: F32PathHeader::pack_band_counts(num_h as u16, num_x as u16),
            index_base,
            curve_base,
        });
        Some(hdr_id)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use pedefeitor_core::{Affine2D, RectF32, ScissorRect};

    use super::*;
    use crate::scene::TilingPatternData;

    #[test]
    fn zero_copy_fast_path_for_normal_page() {
        let mut page = TransducedPage::new(256, 256);
        page.emit_sdf_rect(
            Affine2D::new(40.0, 0.0, 0.0, 30.0, 10.0, 20.0),
            ScissorRect::full(256, 256),
            PdfBlendMode::Normal,
            0,
            PrimitiveInstance::pack_straight_rgba8(255, 0, 0, 255),
            false,
            1.0,
            0.0,
            false,
        );
        let prep = PreparedGpuScene::prepare(&page, 8192);
        assert!(prep.reqs.can_use_rop_fast_path());
        assert!(prep.reqs.can_use_single_pass_tbdr());
        assert!(!prep.reqs.has_sidecars);
        assert_eq!(prep.instances().as_ptr(), page.instances.as_ptr());
    }

    #[test]
    fn compiles_direct_path_tiling_and_soft_mask_sidecars() {
        let mut page = TransducedPage::new(256, 256);
        let sm = Arc::new(SoftMaskBuffer {
            x0: 10,
            y0: 20,
            width: 32,
            height: 24,
            alpha: vec![128u8; 32 * 24],
            default_outside: 16,
        });
        let sm_idx = page.push_soft_mask(sm).unwrap();
        page.active_smask_idx = Some(sm_idx);

        // Direct path diamond
        page.emit_direct_path(
            vec![0, 1, 1, 1, 4],
            vec![60.0, 10.0, 110.0, 60.0, 60.0, 110.0, 10.0, 60.0],
            RectF32::new(10.0, 10.0, 110.0, 110.0),
            ScissorRect::full(256, 256),
            PdfBlendMode::Normal,
            0,
            PrimitiveInstance::pack_straight_rgba8(0, 180, 90, 255),
            false,
            1.0,
        );

        // Periodic tiling pattern
        let pat = TilingPatternData {
            dev_to_pat: [1.0, 0.0, 0.0, 1.0, 1000.25, -500.5],
            x_step: 8.0,
            y_step: 8.0,
            tile_w: 8,
            tile_h: 8,
            tile_rgba: Arc::new(vec![255u8; 8 * 8 * 4]),
            avg_rgba: [1.0, 1.0, 1.0, 1.0],
            cell_px_x: 8.0,
            cell_px_y: 8.0,
        };
        page.emit_tiling_pattern(
            pat,
            RectF32::new(20.0, 20.0, 100.0, 100.0),
            ScissorRect::full(256, 256),
            PdfBlendMode::Normal,
            0,
            1.0,
            None,
            None,
        );

        let prep = PreparedGpuScene::prepare(&page, 8192);
        assert!(prep.reqs.has_sidecars);
        assert!(prep.reqs.has_f32_paths);
        assert!(prep.reqs.has_tiling_patterns);
        assert!(prep.reqs.has_soft_masks);
        assert_eq!(prep.instances()[0].kind(), Some(PrimKind::DirectPathF32));
        assert_eq!(prep.instances()[0].smask_idx(), Some(0));
        assert_eq!(prep.instances()[1].kind(), Some(PrimKind::TilingPattern));
        assert_eq!(prep.instances()[1].smask_idx(), Some(0));
        assert_eq!(prep.extra_images.len(), 1);
        assert_eq!(prep.smask_atlas.records.len(), 1);
        assert_eq!(prep.smask_atlas.records[0].atlas_loc[3], 16);
    }

    #[test]
    fn coalesces_micro_sdf_run_and_deduplicates_soft_masks_and_downsamples_oversized_images() {
        let mut page = TransducedPage::new(512, 512);
        for i in 0..16 {
            page.emit_sdf_rect(
                Affine2D::new(0.5, 0.0, 0.0, 0.5, 10.0 + i as f32 * 0.6, 10.0),
                ScissorRect::full(512, 512),
                PdfBlendMode::Normal,
                0,
                PrimitiveInstance::pack_straight_rgba8(0, 0, 0, 255),
                false,
                1.0,
                0.0,
                false,
            );
        }
        // Oversized strip image (1024×4 with max_tex_dim = 256)
        let img = TransducedImage::rgba8(1024, 4, PageAlignedSlab::zeroed(1024 * 4 * 4));
        let img_idx = page.push_image(img);
        let paint_idx = page.push_paint(PaintShadingRecord {
            header: [paint_kind::IMAGE, img_idx, 0, 0],
            params0: [0.0, 0.0, 1.0, 1.0],
            params1: [1024.0, 4.0, 0.0, 0.0],
            params2: [1.0, 1.0, 1.0, 1.0],
        });
        page.emit_image_quad(
            img_idx,
            paint_idx,
            Affine2D::new(100.0, 0.0, 0.0, 4.0, 0.0, 50.0),
            ScissorRect::full(512, 512),
            PdfBlendMode::Normal,
            0,
            false,
            false,
            1.0,
        );
        // 100 duplicate soft masks -> 1 unique layer
        let sm_raw = Arc::new(SoftMaskBuffer {
            x0: 0,
            y0: 0,
            width: 32,
            height: 32,
            alpha: vec![200u8; 32 * 32],
            default_outside: 0,
        });
        for _ in 0..100 {
            page.push_soft_mask(Arc::clone(&sm_raw));
        }

        let prep = PreparedGpuScene::prepare_with_limits(&page, 256, 4);
        assert!(prep.reqs.has_micro_sdf_runs);
        assert!(prep.reqs.has_f32_paths);
        // 16 micro-rects collapsed into 1 DirectPathF32 + 1 ImageQuad = 2 instances!
        assert_eq!(prep.instances().len(), 2);
        assert_eq!(prep.instances()[0].kind(), Some(PrimKind::DirectPathF32));
        // Oversized image downsampled to 256×4
        let first_img = prep.all_images().next().unwrap();
        assert_eq!(first_img.dimensions(), (256, 4));
        assert_eq!(prep.paints()[0].params1[0], 256.0);
        // 100 duplicate soft masks packed into 1 single layer!
        assert_eq!(prep.smask_atlas.layers, 1);
        assert_eq!(prep.smask_atlas.records.len(), 100);
    }

    #[test]
    fn viewport_tiling_partitions_oversized_pages_cleanly() {
        let mut vp = ViewportUniforms::new(500, 300);
        vp.set_zoom_pan(2.0, 2.0, 10.0, -5.0);
        vp.set_viewport_size(500, 300);
        let tiles = compute_viewport_tiles(&vp, 200);
        assert_eq!(tiles.len(), 6); // 3 cols x 2 rows
        assert_eq!(tiles[0].width, 200);
        assert_eq!(tiles[2].width, 100);
        assert_eq!(tiles[5].x0, 400);
        assert_eq!(tiles[5].y0, 200);
        assert_eq!(tiles[5].viewport.zoom_pan[2], 10.0 - 400.0);
        assert_eq!(tiles[5].viewport.zoom_pan[3], -5.0 - 200.0);
    }

    #[test]
    fn full_bleed_frame_with_interior_hole_preserves_left_viewport_bbox() {
        // Outer rectangle spans [-60, 1260]^2 (beyond both viewport edges), with an interior hole
        // at [300, 900]^2. Culling the left edge at x = -60 MUST anchor `bbox_dev[0]` at `-4.0`
        // so pixels in [0, 300) are not early-rejected by the GPU bbox test!
        let mut builder = F32PathPoolBuilder::new(1200.0, 1200.0);
        let dp = DirectPathData {
            verbs: vec![0, 1, 1, 1, 4, 0, 1, 1, 1, 4],
            coords: vec![
                -60.0, -60.0, 1260.0, -60.0, 1260.0, 1260.0, -60.0, 1260.0, 300.0, 300.0, 900.0,
                300.0, 900.0, 900.0, 300.0, 900.0,
            ],
            even_odd: true,
        };
        let hdr_id = builder.compile_direct_path(&dp);
        let hdr = builder.headers[hdr_id as usize];
        assert!(
            hdr.bbox_dev[0] <= 0.0,
            "left bbox must cover x=0, got {}",
            hdr.bbox_dev[0]
        );
        assert!(
            hdr.bbox_dev[2] >= 1200.0,
            "right bbox must cover x=1200, got {}",
            hdr.bbox_dev[2]
        );

        // Single box whose left edge is off-viewport (`x = -200`) leaving ONLY a vertical right
        // edge at `x = 150`: must NOT be dropped as degenerate `min_x == max_x`!
        let dp_left_clip = DirectPathData {
            verbs: vec![0, 1, 1, 1, 4],
            coords: vec![-200.0, 10.0, 150.0, 10.0, 150.0, 400.0, -200.0, 400.0],
            even_odd: false,
        };
        let hdr2_id = builder.compile_direct_path(&dp_left_clip);
        let hdr2 = builder.headers[hdr2_id as usize];
        assert!(hdr2.bbox_dev[0] <= 0.0 && hdr2.bbox_dev[2] >= 150.0);
        assert_ne!(hdr2.band_counts, 0);
    }
}
