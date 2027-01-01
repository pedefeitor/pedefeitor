//! Backend-agnostic GPU scene preparation (`gpu_prep`) shared by `pedefeitor-metal`,
//! `pedefeitor-wgpu`, and `pedefeitor-vulkan`.
//!
//! Translates `TransducedPage` CPU sidecar tables (`DirectPathData`, `ClipShapeF32`,
//! `TilingPatternData`, `SoftMaskBuffer`, `instance_smasks`, `group_metas`, and `Rgba16Straight`
//! flags) into flat, `16 KiB`-aligned GPU slabs with **zero overhead** (zero-copy borrow) on
//! normal pages that contain no sidecars.

use std::collections::HashMap;

use bytemuck::Pod;
use pedefeitor_core::{
    F32BandEntry, F32PathHeader, F32QuadCurve, GpuAuxHeader, PageAlignedSlab, PaintShadingRecord,
    PdfBlendMode, PrimKind, PrimitiveInstance, SoftMaskRecord, TilingPatternRecord,
    ViewportUniforms, image_flags, paint_kind, prim_flags, tiling_mask_kind,
};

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
    pub bg_is_opaque: bool,
    pub effective_max_clip_depth: u16,
    pub effective_max_group_depth: u16,
    pub all_rop_compatible: bool,
}

impl GpuSceneRequirements {
    /// Analyze `page` in a single linear pass over its instances & sidecar headers.
    pub fn analyze(page: &TransducedPage) -> Self {
        let bg_is_opaque = page.viewport.bg_rgba8.to_le_bytes()[3] == 255;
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
        let mut cur_clip: u16 = 0;
        let mut max_clip: u16 = 0;
        let mut cur_group: u16 = 0;
        let mut max_group: u16 = 0;
        let mut all_rop_compatible = true;

        for (idx, inst) in page.instances.as_slice().iter().enumerate() {
            let Some(kind) = inst.kind() else {
                continue;
            };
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
                    cur_group = cur_group.saturating_sub(1);
                    all_rop_compatible = false;
                }
                _ => {
                    if inst.slot() != 0 || inst_has_smask || (flags & prim_flags::HAS_SMASK) != 0 {
                        all_rop_compatible = false;
                    } else {
                        let bm_ok = match inst.blend_mode() {
                            PdfBlendMode::Normal | PdfBlendMode::Screen => true,
                            PdfBlendMode::Multiply => bg_is_opaque,
                            _ => false,
                        };
                        if !bm_ok {
                            all_rop_compatible = false;
                        }
                    }
                }
            }
        }

        Self {
            has_sidecars,
            has_f32_paths,
            has_tiling_patterns,
            has_soft_masks,
            has_rgba16_straight,
            has_non_isolated_group,
            has_knockout_group,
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

    /// Pack `soft_masks` into a bounded 2D-array `R8Unorm` atlas respecting `max_tex_dim`.
    pub fn pack(soft_masks: &[std::sync::Arc<SoftMaskBuffer>], max_tex_dim: u32) -> Self {
        if soft_masks.is_empty() {
            return Self::empty();
        }
        let max_dim = max_tex_dim.max(256);

        // Single soft mask fast path: exact dimensions, zero padding waste.
        if soft_masks.len() == 1 {
            let m = &soft_masks[0];
            let mw = m.width.min(max_dim).max(1);
            let mh = m.height.min(max_dim).max(1);
            let mut data = vec![m.default_outside; (mw as usize) * (mh as usize)];
            let copy_w = (m.width as usize).min(mw as usize);
            let copy_h = (m.height as usize).min(mh as usize);
            let src_stride = m.width as usize;
            for y in 0..copy_h {
                let s0 = y * src_stride;
                let d0 = y * (mw as usize);
                if s0 + copy_w <= m.alpha.len() {
                    data[d0..d0 + copy_w].copy_from_slice(&m.alpha[s0..s0 + copy_w]);
                }
            }
            let rec = SoftMaskRecord {
                bounds_px: [m.x0, m.y0, copy_w as i32, copy_h as i32],
                atlas_loc: [0, 0, 0, m.default_outside as u32],
            };
            return Self {
                width: mw,
                height: mh,
                layers: 1,
                data,
                records: vec![rec],
            };
        }

        let mut max_w = 1u32;
        let mut max_h = 1u32;
        for m in soft_masks {
            max_w = max_w.max(m.width.min(max_dim));
            max_h = max_h.max(m.height.min(max_dim));
        }
        let layer_w = max_w.max(256).min(max_dim);
        let layer_h = max_h.max(256).min(max_dim);

        struct Placement {
            x: u32,
            y: u32,
            layer: u32,
            w: u32,
            h: u32,
        }

        let mut placements = Vec::with_capacity(soft_masks.len());
        let mut cur_layer = 0u32;
        let mut cur_x = 0u32;
        let mut cur_y = 0u32;
        let mut shelf_h = 0u32;

        for m in soft_masks {
            let mw = m.width.min(layer_w);
            let mh = m.height.min(layer_h);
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
            placements.push(Placement {
                x: cur_x,
                y: cur_y,
                layer: cur_layer,
                w: mw,
                h: mh,
            });
            cur_x = cur_x.saturating_add(pw);
            shelf_h = shelf_h.max(ph);
        }

        let layers = cur_layer + 1;
        let layer_stride = (layer_w as usize) * (layer_h as usize);
        let mut data = vec![0u8; (layers as usize) * layer_stride];
        let mut records = Vec::with_capacity(soft_masks.len());

        for (m, pl) in soft_masks.iter().zip(placements.iter()) {
            let src_stride = m.width as usize;
            let copy_w = pl.w as usize;
            let copy_h = pl.h as usize;
            let layer_base = (pl.layer as usize) * layer_stride;
            for y in 0..copy_h {
                let s0 = y * src_stride;
                let d0 = layer_base + ((pl.y as usize) + y) * (layer_w as usize) + (pl.x as usize);
                if s0 + copy_w <= m.alpha.len() && d0 + copy_w <= data.len() {
                    data[d0..d0 + copy_w].copy_from_slice(&m.alpha[s0..s0 + copy_w]);
                }
            }
            records.push(SoftMaskRecord {
                bounds_px: [m.x0, m.y0, pl.w as i32, pl.h as i32],
                atlas_loc: [pl.x, pl.y, pl.layer, m.default_outside as u32],
            });
        }

        Self {
            width: layer_w,
            height: layer_h,
            layers,
            data,
            records,
        }
    }
}

/// Complete prepared GPU scene ready for direct consumption by Metal, WGPU, or Vulkan.
///
/// Borrows `page.instances` and `page.paints` zero-copy when no sidecars / 16-bit flags exist!
pub struct PreparedGpuScene<'a> {
    pub reqs: GpuSceneRequirements,
    instances_owned: Option<PageAlignedSlab<PrimitiveInstance>>,
    paints_owned: Option<PageAlignedSlab<PaintShadingRecord>>,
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
    /// Prepare `page` for GPU execution with a given hardware `max_tex_dim`.
    pub fn prepare(page: &'a TransducedPage, max_tex_dim: u32) -> Self {
        let reqs = GpuSceneRequirements::analyze(page);

        // Zero-copy fast path when page has no CPU sidecars and no Rgba16Straight images.
        if !reqs.has_sidecars && !reqs.has_rgba16_straight {
            let mut aux_u32 = PageAlignedSlab::<u32>::with_capacity(16);
            aux_u32.resize(16, 0);
            return Self {
                reqs,
                instances_owned: None,
                paints_owned: None,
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

        // 1. Patch `PaintShadingRecord`s to mark `Rgba16Straight` images with `image_flags::STRAIGHT_16`.
        let paints_owned = if reqs.has_rgba16_straight && !page.paints.is_empty() {
            let mut p_slab =
                PageAlignedSlab::<PaintShadingRecord>::with_capacity(page.paints.len());
            p_slab.extend_from_slice(page.paints.as_slice());
            for rec in p_slab.as_mut_slice() {
                if rec.header[0] == paint_kind::IMAGE
                    && let Some(TransducedImage::Rgba16Straight { .. }) =
                        page.images.get(rec.header[1] as usize)
                {
                    rec.header[2] |= image_flags::STRAIGHT_16;
                }
            }
            Some(p_slab)
        } else {
            None
        };

        // 2. Pack soft masks into a 2D-array `R8Unorm` atlas.
        let smask_atlas = PackedSoftMaskAtlas::pack(&page.soft_masks, max_tex_dim);

        // 3. Compile all referenced `DirectPathData`, `ClipShapeF32`, and `TilingPatternData`.
        let mut f32_builder = F32PathPoolBuilder::default();
        let mut dp_to_f32: HashMap<u32, u32> = HashMap::new();
        let mut clip_f32_to_f32: HashMap<u32, u32> = HashMap::new();

        let mut extra_images: Vec<TransducedImage> = Vec::new();
        let mut pat_to_tile_img: HashMap<u32, u32> = HashMap::new();
        let mut tiling_records: Vec<TilingPatternRecord> = Vec::new();

        let mut insts = PageAlignedSlab::<PrimitiveInstance>::with_capacity(page.instances.len());
        insts.extend_from_slice(page.instances.as_slice());

        // Track group push soft masks for matching `GroupPop` instances without explicit `GroupPop` extra.
        let mut group_smask_stack: Vec<Option<u16>> = Vec::new();

        for (idx, inst) in insts.as_mut_slice().iter_mut().enumerate() {
            let idx_u32 = idx as u32;
            let Some(kind) = inst.kind() else {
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
                    // Attach per-instance soft mask into `aux_f16[3]` (`smask_idx_plus1`)
                    if let Some(&sm_idx) = page.instance_smasks.get(idx)
                        && sm_idx != u16::MAX
                        && (sm_idx as usize) < smask_atlas.records.len()
                    {
                        inst.set_smask_idx(Some(sm_idx));
                    }

                    // Patch sidecar geometry (`DirectPath` or `TilingPattern`)
                    match extra {
                        Some(InstanceExtra::DirectPath(dp_idx)) => {
                            let hdr_idx = *dp_to_f32.entry(*dp_idx).or_insert_with(|| {
                                if let Some(dp) = page.direct_paths.get(*dp_idx as usize) {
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
                                        let img_id =
                                            (page.images.len() + extra_images.len()) as u32;
                                        extra_images.push(TransducedImage::rgba8(tw, th, slab));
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
            paints_owned,
            page,
            extra_images,
            aux_u32,
            aux_header,
            smask_atlas,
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
    pub fn paints_slab(&self) -> &PageAlignedSlab<PaintShadingRecord> {
        self.paints_owned.as_ref().unwrap_or(&self.page.paints)
    }

    #[inline]
    pub fn paints(&self) -> &[PaintShadingRecord] {
        self.paints_slab().as_slice()
    }

    #[inline]
    pub fn total_image_count(&self) -> usize {
        self.page.images.len() + self.extra_images.len()
    }

    /// Iterate over all images (page images followed by periodic tiling pattern tiles).
    pub fn all_images(&self) -> impl Iterator<Item = &TransducedImage> {
        self.page.images.iter().chain(self.extra_images.iter())
    }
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
// Exact `f32` Device-Space Curve-Band Path Compiler (`DirectPathData` & `ClipShapeF32`)
// =================================================================================================

#[derive(Default)]
struct F32PathPoolBuilder {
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

impl F32PathPoolBuilder {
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
        self.compile_curves(&raw)
    }

    fn compile_direct_path(&mut self, dp: &DirectPathData) -> u32 {
        let mut raw = Vec::with_capacity(dp.verbs.len());
        let coords = &dp.coords;
        let mut ci = 0usize;
        let mut cur = [0.0f32; 2];
        let mut start = [0.0f32; 2];
        let mut has_cur = false;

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
                    }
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
                        reduce_cubic_dev(cur, p1, p2, p3, 0.15, 0, &mut raw);
                    }
                    cur = p3;
                }
                4 => {
                    if has_cur {
                        push_line(&mut raw, cur, start);
                    }
                    cur = start;
                    has_cur = false;
                }
                _ => {}
            }
        }
        if has_cur {
            push_line(&mut raw, cur, start);
        }
        self.compile_curves(&raw)
    }

    fn compile_curves(&mut self, raw: &[F32QuadCurve]) -> u32 {
        if raw.is_empty() {
            return self.push_empty();
        }
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for c in raw {
            let [x0, y0, x1, y1] = c.p01;
            let [x2, y2, _, _] = c.p2_meta;
            min_x = min_x.min(x0).min(x1).min(x2);
            max_x = max_x.max(x0).max(x1).max(x2);
            min_y = min_y.min(y0).min(y1).min(y2);
            max_y = max_y.max(y0).max(y1).max(y2);
        }
        if !min_x.is_finite() || !min_y.is_finite() || max_x <= min_x || max_y <= min_y {
            return self.push_empty();
        }

        // Small relative padding so boundary curves never land at band index == num_bands
        let pad_x = ((max_x - min_x) * (1.0 / 1024.0)).max(1e-3);
        let pad_y = ((max_y - min_y) * (1.0 / 1024.0)).max(1e-3);
        min_x -= pad_x;
        max_x += pad_x;
        min_y -= pad_y;
        max_y += pad_y;
        let ext_x = (max_x - min_x).max(1e-6);
        let ext_y = (max_y - min_y).max(1e-6);

        let n = raw.len();
        let num_bands = (n / 8).next_power_of_two().clamp(4, 128);
        let num_h = num_bands as u16;
        let num_v = num_bands as u16;
        let nh_f = num_h as f32;
        let nv_f = num_v as f32;

        let mut h_lists: Vec<Vec<(f32, u32)>> = vec![Vec::new(); num_bands];
        let mut v_lists: Vec<Vec<(f32, u32)>> = vec![Vec::new(); num_bands];

        for (ci, c) in raw.iter().enumerate() {
            let [x0, y0, x1, y1] = c.p01;
            let [x2, y2, _, _] = c.p2_meta;
            let is_line = (c.p2_meta[2].to_bits() & 1) != 0;
            let c_min_x = x0.min(x1).min(x2);
            let c_max_x = x0.max(x1).max(x2);
            let c_min_y = y0.min(y1).min(y2);
            let c_max_y = y0.max(y1).max(y2);

            let is_horiz = if is_line {
                (y0 - y2).abs() < 1e-6
            } else {
                (y0 - y1).abs() < 1e-6 && (y1 - y2).abs() < 1e-6
            };
            let is_vert = if is_line {
                (x0 - x2).abs() < 1e-6
            } else {
                (x0 - x1).abs() < 1e-6 && (x1 - x2).abs() < 1e-6
            };

            if !is_horiz {
                let ny0 = ((c_min_y - min_y) / ext_y * nh_f - 1e-3)
                    .floor()
                    .clamp(0.0, (num_bands - 1) as f32) as usize;
                let ny1 = ((c_max_y - min_y) / ext_y * nh_f + 1e-3)
                    .floor()
                    .clamp(0.0, (num_bands - 1) as f32) as usize;
                for list in &mut h_lists[ny0..=ny1] {
                    list.push((c_max_x, ci as u32));
                }
            }
            if !is_vert {
                let nx0 = ((c_min_x - min_x) / ext_x * nv_f - 1e-3)
                    .floor()
                    .clamp(0.0, (num_bands - 1) as f32) as usize;
                let nx1 = ((c_max_x - min_x) / ext_x * nv_f + 1e-3)
                    .floor()
                    .clamp(0.0, (num_bands - 1) as f32) as usize;
                for list in &mut v_lists[nx0..=nx1] {
                    list.push((c_max_y, ci as u32));
                }
            }
        }

        let h_band_offset = self.bands.len() as u32;
        let index_base = self.indices.len() as u32;
        let curve_base = self.curves.len() as u32;
        self.curves.extend_from_slice(raw);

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
        for list in &mut v_lists {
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

        let hdr_id = self.headers.len() as u32;
        self.headers.push(F32PathHeader {
            bbox_dev: [min_x, min_y, max_x, max_y],
            h_band_offset,
            band_counts: F32PathHeader::pack_band_counts(num_h, num_v),
            index_base,
            curve_base,
        });
        hdr_id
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
}
