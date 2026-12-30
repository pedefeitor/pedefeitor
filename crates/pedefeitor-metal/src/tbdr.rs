//! Apple7 (M1 / M1 Pro) Single-Pass TBDR Programmable Blending Attachment Plan,
//! Deep-Group Overflow Sub-Rect Planner, and Zero-Copy `16 KiB` Buffer Validation.

use bytemuck::Pod;
use pedefeitor_core::{DARWIN_VM_PAGE_SIZE, PageAlignedSlab, PdfError, PrimKind, Result};
use pedefeitor_glyph::SlugAtlasSnapshot;
use pedefeitor_transduce::TransducedPage;

use crate::{APPLE7_TILE_SRAM_LIMIT, MTL_RESOURCE_STORAGE_MODE_SHARED, SharedMetalBufferView};

/// Embedded MSL 2.3/3.0 v2 Zero-IR Analytical Slug + SDF + `[[raster_order_group(0)]]` shader.
pub const SLUG_TBDR_APPLE7_MSL: &str = include_str!("../shaders/slug_tbdr_apple7.metal");

/// Step 6 strict on-chip attachment budget ceiling for a `32x32` Apple7 TBDR tile (`28.6 KiB`).
pub const APPLE7_TBDR_32X32_BUDGET_LIMIT: usize = 29_286;

/// Maximum inline on-chip `MTLStorageModeMemoryless` nested transparency groups (`grp1`, `grp2`).
pub const APPLE7_MAX_INLINE_GROUPS: u16 = 2;

/// Metal storage mode classification for TBDR tile attachments.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum AttachmentStorage {
    /// Unified `StorageModeShared` / `IOSurface` (only for `color[0]` `root`).
    SharedOrIoSurface,
    /// On-chip tile-SRAM-only `MTLStorageModeMemoryless` (ZERO DRAM backing!).
    Memoryless,
}

/// Metal load/store actions for TBDR tile attachments.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum AttachmentActions {
    ClearAndStore,
    ClearAndDontCare,
}

/// Descriptor for one of the 4 TBDR color attachments in the single-pass `Apple7` pipeline.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct TbdrAttachmentSpec {
    pub index: u8,
    pub name: &'static str,
    pub bytes_per_pixel: usize,
    pub storage: AttachmentStorage,
    pub actions: AttachmentActions,
}

/// Hardware timing and batching telemetry returned by `Apple7MetalRenderer::render_page_with_metrics`.
#[derive(Debug, Clone, Default)]
pub struct Apple7RenderMetrics {
    pub gpu_hw_exec_ns: Option<u64>,
    pub gpu_encode_submit_ns: u64,
    pub coalesced_draw_calls: u32,
    pub rop_fast_path_instances: u32,
    pub programmable_blend_instances: u32,
    pub offscreen_group_spills: u32,
    pub draw_break_reasons: pedefeitor_core::DrawBreakCounts,
    pub gpu_slab_bytes_used: usize,
    pub counter_samples_captured: bool,
    pub gputrace_path: Option<String>,
}

/// Complete 4-attachment on-chip TBDR layout (`<= 28.6 KiB / 32x32` tile):
/// - `color[0]` (`root`): `RGBA8Unorm` (`4 B/px`), `StorageModeShared` / `IOSurface`, `Clear + Store`
/// - `color[1]` (`grp1`): `RGBA16Float` (`8 B/px`), `MTLStorageModeMemoryless`, `Clear + DontCare`
/// - `color[2]` (`grp2`): `RGBA16Float` (`8 B/px`), `MTLStorageModeMemoryless`, `Clear + DontCare`
/// - `color[3]` (`masks`): `RGBA16Float` (`8 B/px`, `r`=clip, `g`=parent clip, `b`=`/SMask`, `a`=knockout),
///   `MTLStorageModeMemoryless`, `Clear + DontCare`
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct Apple7TbdrAttachmentPlan {
    pub tile_dim_px: u32,
    pub attachments: [TbdrAttachmentSpec; 4],
}

impl Apple7TbdrAttachmentPlan {
    /// Default Step 6 `32x32` Apple7 TBDR attachment layout (`28,672 B = 28.0 KiB <= 28.6 KiB`).
    pub const fn apple7_32x32() -> Self {
        Self {
            tile_dim_px: 32,
            attachments: [
                TbdrAttachmentSpec {
                    index: 0,
                    name: "root",
                    bytes_per_pixel: 4, // RGBA8Unorm
                    storage: AttachmentStorage::SharedOrIoSurface,
                    actions: AttachmentActions::ClearAndStore,
                },
                TbdrAttachmentSpec {
                    index: 1,
                    name: "grp1",
                    bytes_per_pixel: 8, // RGBA16Float
                    storage: AttachmentStorage::Memoryless,
                    actions: AttachmentActions::ClearAndDontCare,
                },
                TbdrAttachmentSpec {
                    index: 2,
                    name: "grp2",
                    bytes_per_pixel: 8, // RGBA16Float
                    storage: AttachmentStorage::Memoryless,
                    actions: AttachmentActions::ClearAndDontCare,
                },
                TbdrAttachmentSpec {
                    index: 3,
                    name: "masks",
                    bytes_per_pixel: 8, // RGBA16Float
                    storage: AttachmentStorage::Memoryless,
                    actions: AttachmentActions::ClearAndDontCare,
                },
            ],
        }
    }

    #[inline]
    pub const fn bytes_per_pixel_total(&self) -> usize {
        self.attachments[0].bytes_per_pixel
            + self.attachments[1].bytes_per_pixel
            + self.attachments[2].bytes_per_pixel
            + self.attachments[3].bytes_per_pixel
    }

    #[inline]
    pub const fn total_tile_bytes(&self) -> usize {
        let pixels = (self.tile_dim_px as usize) * (self.tile_dim_px as usize);
        pixels * self.bytes_per_pixel_total()
    }

    #[inline]
    pub const fn memoryless_attachment_count(&self) -> usize {
        let mut n = 0;
        let mut i = 0;
        while i < 4 {
            if matches!(self.attachments[i].storage, AttachmentStorage::Memoryless) {
                n += 1;
            }
            i += 1;
        }
        n
    }

    #[inline]
    pub const fn validate(&self) -> Result<()> {
        let total = self.total_tile_bytes();
        if total > APPLE7_TBDR_32X32_BUDGET_LIMIT || total > APPLE7_TILE_SRAM_LIMIT {
            return Err(PdfError::LimitExceeded("apple7_tbdr_28_6_kib"));
        }
        Ok(())
    }
}

const _: () = assert!(
    Apple7TbdrAttachmentPlan::apple7_32x32().total_tile_bytes() == 28_672
        && Apple7TbdrAttachmentPlan::apple7_32x32().total_tile_bytes()
            <= APPLE7_TBDR_32X32_BUDGET_LIMIT
        && Apple7TbdrAttachmentPlan::apple7_32x32().total_tile_bytes() <= APPLE7_TILE_SRAM_LIMIT
);

/// Transient sub-rect off-screen pass emitted ONLY when a page nests more than 2 concurrent
/// isolated transparency groups (`depth > 2`), strictly bounded to the deep group's `bbox_q12_4`.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct DeepGroupSpillPass {
    pub start_instance: u32,
    pub end_instance: u32,
    pub depth: u8,
    pub subrect_px: [u32; 4], // [x0, y0, width, height]
}

/// Execution plan produced from a `TransducedPage` for `Apple7` TBDR rendering.
#[derive(Debug, Clone)]
pub struct Apple7RenderPlan {
    pub attachments: Apple7TbdrAttachmentPlan,
    pub total_instances: u32,
    /// Number of transient off-screen sub-rect textures required (`0` whenever `depth <= 2`!).
    pub offscreen_texture_count: u32,
    /// Spill passes emitted strictly for `depth > 2` groups (empty in 99%+ of PDFs).
    pub spill_passes: Vec<DeepGroupSpillPass>,
}

impl Apple7RenderPlan {
    /// Plan single-pass TBDR vs. tight-bbox deep-group overflow passes (`depth > 2`).
    pub fn plan(page: &TransducedPage) -> Result<Self> {
        let attachments = Apple7TbdrAttachmentPlan::apple7_32x32();
        attachments.validate()?;

        let total_instances = page.instances.len() as u32;
        if page.max_concurrent_group_depth <= APPLE7_MAX_INLINE_GROUPS {
            // Fast path: 100% single-pass on-chip TBDR, ZERO off-screen texture allocations!
            return Ok(Self {
                attachments,
                total_instances,
                offscreen_texture_count: 0,
                spill_passes: Vec::new(),
            });
        }

        // Deep group overflow (`depth > 2`): isolate ONLY the sub-rect of each >2-depth group.
        let mut spill_passes = Vec::new();
        let mut active_spill: Option<(u32, u8, [u16; 4])> = None;
        let inv_sx = page.viewport.bbox_inv_scale[0];
        let inv_sy = page.viewport.bbox_inv_scale[1];
        let page_w = page.page_width_px().max(1);
        let page_h = page.page_height_px().max(1);

        for (idx, inst) in page.instances.as_slice().iter().enumerate() {
            match inst.kind() {
                Some(PrimKind::GroupPush)
                    if inst.slot() as u16 > APPLE7_MAX_INLINE_GROUPS && active_spill.is_none() =>
                {
                    active_spill = Some((idx as u32, inst.slot(), inst.bbox_q12_4));
                }
                Some(PrimKind::GroupPop) => {
                    if let Some((start_idx, depth, bbox)) = active_spill
                        && inst.slot() == depth
                    {
                        let x0 = (bbox[0] as f32 * inv_sx)
                            .floor()
                            .clamp(0.0, (page_w - 1) as f32)
                            as u32;
                        let y0 = (bbox[1] as f32 * inv_sy)
                            .floor()
                            .clamp(0.0, (page_h - 1) as f32)
                            as u32;
                        let x1 = (bbox[2] as f32 * inv_sx)
                            .ceil()
                            .clamp((x0 + 1) as f32, page_w as f32)
                            as u32;
                        let y1 = (bbox[3] as f32 * inv_sy)
                            .ceil()
                            .clamp((y0 + 1) as f32, page_h as f32)
                            as u32;
                        spill_passes.push(DeepGroupSpillPass {
                            start_instance: start_idx,
                            end_instance: (idx as u32) + 1,
                            depth,
                            subrect_px: [
                                x0,
                                y0,
                                x1.saturating_sub(x0).max(1),
                                y1.saturating_sub(y0).max(1),
                            ],
                        });
                        active_spill = None;
                    }
                }
                _ => {}
            }
        }

        let offscreen_texture_count = spill_passes.len() as u32;
        Ok(Self {
            attachments,
            total_instances,
            offscreen_texture_count,
            spill_passes,
        })
    }
}

/// Validate a `PageAlignedSlab<T>` for zero-copy `MTLDevice::newBufferWithBytesNoCopy` binding.
#[inline]
pub fn view_from_page_aligned_slab<T: Pod>(
    slab: &PageAlignedSlab<T>,
) -> Result<SharedMetalBufferView> {
    let ptr = slab.as_ptr().cast::<u8>();
    let byte_len = slab.backing_bytes_len();
    if byte_len == 0 {
        return Ok(SharedMetalBufferView {
            ptr: core::ptr::null(),
            byte_len: 0,
            storage_mode: MTL_RESOURCE_STORAGE_MODE_SHARED,
        });
    }
    if !(ptr as usize).is_multiple_of(DARWIN_VM_PAGE_SIZE)
        || !byte_len.is_multiple_of(DARWIN_VM_PAGE_SIZE)
    {
        return Err(PdfError::LimitExceeded("metal_slab_not_16k_aligned"));
    }
    Ok(SharedMetalBufferView {
        ptr,
        byte_len,
        storage_mode: MTL_RESOURCE_STORAGE_MODE_SHARED,
    })
}

/// Complete zero-copy `16 KiB` UMA buffer view set for dispatching a v2 `TransducedPage` +
/// `SlugAtlasSnapshot` directly to `Apple7` Metal without staging copies!
#[derive(Debug, Copy, Clone)]
pub struct Apple7ZeroCopySceneViews {
    pub instances: SharedMetalBufferView,
    pub transforms: SharedMetalBufferView,
    pub paints: SharedMetalBufferView,
    pub shading_colors: SharedMetalBufferView,
    pub slug_headers: SharedMetalBufferView,
    pub slug_bands: SharedMetalBufferView,
    pub slug_indices: SharedMetalBufferView,
    pub slug_curves_f16: SharedMetalBufferView,
}

impl Apple7ZeroCopySceneViews {
    /// Validate that every v2 scene & `Slug` curve-band slab satisfies `16 KiB` Darwin VM page
    /// alignment for zero-copy `MTLResourceStorageModeShared` Metal wrapping.
    pub fn bind(page: &TransducedPage, atlas: &SlugAtlasSnapshot) -> Result<Self> {
        Ok(Self {
            instances: view_from_page_aligned_slab(&page.instances)?,
            transforms: view_from_page_aligned_slab(&page.transforms)?,
            paints: view_from_page_aligned_slab(&page.paints)?,
            shading_colors: view_from_page_aligned_slab(&page.shading_colors)?,
            slug_headers: view_from_page_aligned_slab(&atlas.headers)?,
            slug_bands: view_from_page_aligned_slab(&atlas.bands)?,
            slug_indices: view_from_page_aligned_slab(&atlas.curve_indices)?,
            slug_curves_f16: view_from_page_aligned_slab(&atlas.curves_f16)?,
        })
    }
}
