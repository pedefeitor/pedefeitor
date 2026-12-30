//! `pedefeitor-metal` — `Apple7` (M1 / M1 Pro) Single-Pass TBDR Programmable Blending &
//! Zero-Copy `DLPack` Tensor Output Backend.
//!
//! Architecture laws enforced by this crate:
//! 1. **Single-Pass On-Chip `MTLStorageModeMemoryless` Tile Attachments (`<= 28.6 KiB / 32x32` tile):**
//!    `color[0]` (`root`, `RGBA8Unorm`, `StorageModeShared`/`IOSurface`) +
//!    `color[1]` (`grp1`, `RGBA16Float`, `Memoryless`) +
//!    `color[2]` (`grp2`, `RGBA16Float`, `Memoryless`) +
//!    `color[3]` (`masks`, `RGBA16Float`, `Memoryless`) = `28,672 B` (`28.0 KiB <= 28.6 KiB <= 32 KiB`).
//!    Nested PDF 1.4 transparency groups (`depth <= 2`), clips, `/SMask`, and all 16 blend modes
//!    execute strictly inside on-chip tile memory via `[[raster_order_group(0)]]` with **0 off-screen
//!    texture allocations** and **0 DRAM round-trips**.
//! 2. **Zero-Copy `16 KiB` Unified Memory Binding (`newBufferWithBytesNoCopy` + `IOSurface`):**
//!    Wraps `PageAlignedSlab<PrimitiveInstance>`, `PageAlignedSlab<TransformEntry>`,
//!    `BandCurveAtlas` slabs, and `IOSurface`-backed `AppleJPEG` textures with zero staging copies.
//! 3. **Zero-Copy `DLPack` Output (`render_page_to_dlpack() -> *mut DLManagedTensor`):**
//!    Points directly to the `16 KiB`-aligned unified memory framebuffer (`0` byte copies to
//!    PyTorch MPS / MLX).

pub mod dlpack;
pub mod tbdr;
pub mod tuning;

#[cfg(all(target_os = "macos", feature = "metal-apple7"))]
pub mod macos_backend;

use bytemuck::Pod;
use pedefeitor_core::{DARWIN_VM_PAGE_SIZE, PageAlignedVec, PdfError, Result};

pub use crate::dlpack::{
    DLDataType, DLDataTypeCode, DLDevice, DLDeviceType, DLManagedTensor, DLTensor,
    export_slab_as_dlpack, render_page_to_dlpack,
};
#[cfg(all(target_os = "macos", feature = "metal-apple7"))]
pub use crate::macos_backend::{Apple7MetalRenderer, PendingMetalPage};
pub use crate::tbdr::{
    APPLE7_MAX_INLINE_GROUPS, APPLE7_TBDR_32X32_BUDGET_LIMIT, Apple7RenderMetrics,
    Apple7RenderPlan, Apple7TbdrAttachmentPlan, Apple7ZeroCopySceneViews, AttachmentActions,
    AttachmentStorage, DeepGroupSpillPass, SLUG_TBDR_APPLE7_MSL, TbdrAttachmentSpec,
    view_from_page_aligned_slab,
};
pub use crate::tuning::{DEFAULT_APPLE_SILICON_TUNING, MetalDarwinTuningConfig};

/// Apple7 (M1 / M1 Pro) shared on-chip tile SRAM pool limit (`32 KiB`).
pub const APPLE7_TILE_SRAM_LIMIT: usize = 32_768;

/// Apple GPU Family 7 (`MTLGPUFamilyApple7`) identifier in Metal.framework.
pub const MTL_GPU_FAMILY_APPLE7: isize = 1007;

/// `MTLResourceStorageModeShared` (`0`) option bit for zero-copy Apple Silicon UMA buffers.
pub const MTL_RESOURCE_STORAGE_MODE_SHARED: usize = 0;

/// Zero-copy `16 KiB` Darwin VM page-aligned buffer descriptor ready for
/// `MTLDevice::newBufferWithBytesNoCopy:length:options:deallocator:` with
/// `MTLResourceStorageModeShared`.
#[derive(Debug, Copy, Clone)]
pub struct SharedMetalBufferView {
    pub ptr: *const u8,
    pub byte_len: usize,
    pub storage_mode: usize,
}

impl SharedMetalBufferView {
    /// Validate `16 KiB` base-pointer alignment and `16 KiB`-multiple backing byte length from a
    /// `PageAlignedVec<T>` before zero-copy Metal binding.
    pub fn from_page_aligned<T: Pod>(buf: &PageAlignedVec<T>) -> Result<Self> {
        let ptr = buf.as_ptr().cast::<u8>();
        let byte_len = buf.backing_bytes_len();
        if !(ptr as usize).is_multiple_of(DARWIN_VM_PAGE_SIZE)
            || !byte_len.is_multiple_of(DARWIN_VM_PAGE_SIZE)
        {
            return Err(PdfError::LimitExceeded("metal_buffer_not_16k_aligned"));
        }
        Ok(Self {
            ptr,
            byte_len,
            storage_mode: MTL_RESOURCE_STORAGE_MODE_SHARED,
        })
    }

    /// Validate an arbitrary raw slice for zero-copy Metal `newBufferWithBytesNoCopy` binding.
    pub fn from_aligned_bytes(bytes: &[u8]) -> Result<Self> {
        let ptr = bytes.as_ptr();
        let byte_len = bytes.len();
        if !(ptr as usize).is_multiple_of(DARWIN_VM_PAGE_SIZE)
            || !byte_len.is_multiple_of(DARWIN_VM_PAGE_SIZE)
        {
            return Err(PdfError::LimitExceeded("metal_buffer_not_16k_aligned"));
        }
        Ok(Self {
            ptr,
            byte_len,
            storage_mode: MTL_RESOURCE_STORAGE_MODE_SHARED,
        })
    }
}

/// Probed Metal `Apple7` device capabilities (zero DRAM tile spill when `supports_apple7`).
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct Apple7DeviceInfo {
    pub supports_apple7: bool,
    pub max_threadgroup_memory_bytes: usize,
    pub has_unified_memory: bool,
}

/// Probe host for an `Apple7` Metal GPU (returns `None` on non-macOS targets).
pub fn probe_apple7_device() -> Option<Apple7DeviceInfo> {
    #[cfg(all(target_os = "macos", feature = "metal-apple7"))]
    {
        use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice, MTLGPUFamily};
        let dev = MTLCreateSystemDefaultDevice()?;
        let supports_apple7 = dev.supportsFamily(MTLGPUFamily::Apple7);
        let has_unified_memory = dev.hasUnifiedMemory();
        let max_tg = dev.maxThreadgroupMemoryLength();
        Some(Apple7DeviceInfo {
            supports_apple7: supports_apple7 && max_tg >= APPLE7_TILE_SRAM_LIMIT,
            max_threadgroup_memory_bytes: max_tg,
            has_unified_memory,
        })
    }
    #[cfg(not(all(target_os = "macos", feature = "metal-apple7")))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use pedefeitor_core::{Affine2D, PageAlignedSlab, PdfBlendMode, RectF32, ScissorRect};
    use pedefeitor_glyph::BandCurveAtlas;
    use pedefeitor_transduce::TransducedPage;

    use super::*;

    #[test]
    fn apple7_tbdr_32x32_attachments_fit_under_28_6_kib_and_msl_contracts_hold() {
        let plan = Apple7TbdrAttachmentPlan::apple7_32x32();
        assert_eq!(plan.tile_dim_px, 32);
        assert_eq!(plan.bytes_per_pixel_total(), 28);
        assert_eq!(plan.total_tile_bytes(), 28_672);
        assert!(plan.total_tile_bytes() <= APPLE7_TBDR_32X32_BUDGET_LIMIT);
        assert!(plan.total_tile_bytes() <= APPLE7_TILE_SRAM_LIMIT);
        assert_eq!(plan.memoryless_attachment_count(), 3);
        assert!(plan.validate().is_ok());

        assert!(SLUG_TBDR_APPLE7_MSL.contains("raster_order_group(0)"));
        assert!(SLUG_TBDR_APPLE7_MSL.contains("APPLE7_TBDR_32X32_BYTES == 28672u"));
        assert!(SLUG_TBDR_APPLE7_MSL.contains("slug_tbdr_vs"));
        assert!(SLUG_TBDR_APPLE7_MSL.contains("slug_tbdr_fs"));
        assert!(SLUG_TBDR_APPLE7_MSL.contains("eval_slug_adaptive"));
        assert!(SLUG_TBDR_APPLE7_MSL.contains("eval_sdf_rect"));
        assert!(SLUG_TBDR_APPLE7_MSL.contains("eval_sdf_line_capsule"));
        assert!(SLUG_TBDR_APPLE7_MSL.contains("FLAG_ONE_BPP_BITPLANE"));
        assert!(SLUG_TBDR_APPLE7_MSL.contains("pdf_set_lum"));
        assert!(SLUG_TBDR_APPLE7_MSL.contains("pdf_set_sat"));
    }

    #[test]
    fn single_pass_zero_offscreen_textures_up_to_depth_2_and_subrect_spill_above_depth_2() {
        let scissor = ScissorRect {
            x0: 0,
            y0: 0,
            x1: 612,
            y1: 792,
        };
        let atlas = BandCurveAtlas::new();
        let mut page = TransducedPage::new(612, 792);

        let b1 = page
            .emit_group_push(
                RectF32::new(10.0, 10.0, 300.0, 300.0),
                scissor,
                1,
                0,
                true,
                false,
                false,
                false,
            )
            .unwrap();
        let b2 = page
            .emit_group_push(
                RectF32::new(20.0, 20.0, 200.0, 200.0),
                scissor,
                2,
                1,
                true,
                false,
                false,
                false,
            )
            .unwrap();
        page.emit_sdf_rect(
            Affine2D::new(100.0, 0.0, 0.0, 50.0, 40.0, 40.0),
            scissor,
            PdfBlendMode::Luminosity,
            2,
            pedefeitor_core::PrimitiveInstance::pack_straight_rgba8(200, 80, 40, 200),
            false,
            0.8,
            0.0,
            false,
        );
        page.emit_group_pop(b2, 2, 1, PdfBlendMode::Multiply, 0.9, false, false);
        page.emit_group_pop(b1, 1, 0, PdfBlendMode::Normal, 1.0, false, false);

        let plan2 = Apple7RenderPlan::plan(&page).unwrap();
        assert_eq!(plan2.offscreen_texture_count, 0);
        assert!(plan2.spill_passes.is_empty());

        let snap = atlas.snapshot();
        let views = Apple7ZeroCopySceneViews::bind(&page, &snap).unwrap();
        assert_eq!((views.instances.ptr as usize) % DARWIN_VM_PAGE_SIZE, 0);
        assert_eq!(views.instances.byte_len % DARWIN_VM_PAGE_SIZE, 0);
        assert_eq!((views.transforms.ptr as usize) % DARWIN_VM_PAGE_SIZE, 0);

        let b3 = page
            .emit_group_push(
                RectF32::new(50.0, 60.0, 150.0, 180.0),
                scissor,
                3,
                2,
                true,
                false,
                false,
                false,
            )
            .unwrap();
        page.emit_group_pop(b3, 3, 2, PdfBlendMode::Screen, 0.5, false, false);

        let plan3 = Apple7RenderPlan::plan(&page).unwrap();
        assert_eq!(plan3.offscreen_texture_count, 1);
        assert_eq!(plan3.spill_passes.len(), 1);
        assert_eq!(plan3.spill_passes[0].depth, 3);
        assert_eq!(plan3.spill_passes[0].subrect_px, [50, 60, 100, 120]);
    }

    #[test]
    fn dlpack_tensor_points_zero_copy_to_16kib_unified_slab_and_cleans_up() {
        let w = 128u32;
        let h = 64u32;
        let mut slab = PageAlignedSlab::<u8>::zeroed((w * h * 4) as usize);
        slab.as_mut_slice()[0..4].copy_from_slice(&[11, 22, 33, 255]);
        let expected_ptr = slab.as_ptr();
        let arc_slab = Arc::new(slab);
        let weak = Arc::downgrade(&arc_slab);

        let managed_ptr = export_slab_as_dlpack(arc_slab, w, h, true).unwrap();
        assert!(!managed_ptr.is_null());

        unsafe {
            let m = &*managed_ptr;
            assert_eq!(m.dl_tensor.data as *const u8, expected_ptr);
            assert_eq!((m.dl_tensor.data as usize) % DARWIN_VM_PAGE_SIZE, 0);
            assert_eq!(m.dl_tensor.ndim, 3);
            assert_eq!(m.dl_tensor.dtype, DLDataType::UINT8);
            assert_eq!(
                std::slice::from_raw_parts(m.dl_tensor.shape, 3),
                &[64, 128, 4]
            );
            assert_eq!(
                std::slice::from_raw_parts(m.dl_tensor.strides, 3),
                &[512, 4, 1]
            );
            assert_eq!(
                std::slice::from_raw_parts(m.dl_tensor.data as *const u8, 4),
                &[11, 22, 33, 255]
            );
            assert_eq!(weak.strong_count(), 1);
            let deleter = m.deleter.expect("DLPack deleter must be set");
            deleter(managed_ptr);
        }
        assert_eq!(weak.strong_count(), 0);
    }
}
