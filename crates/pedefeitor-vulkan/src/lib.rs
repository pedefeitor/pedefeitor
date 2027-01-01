//! `pedefeitor-vulkan` — Zero-Overhead Vulkan 1.3/1.4 Analytical GPU Backend.
//!
//! Consumes the exact same `pedefeitor_core::gpu_abi` slabs (`PrimitiveInstance`,
//! `TransformEntry`, `PaintShadingRecord`) and `pedefeitor_glyph::BandCurveAtlas` emitted by
//! `pedefeitor-transduce` with:
//! - **Vulkan 1.3/1.4 Dynamic Rendering Only** (zero `VkRenderPass` or `VkFramebuffer` objects).
//! - **BDA + 64-byte Push Constants + Single Persistent `set = 0` Bindless Pool** (zero
//!   descriptor set updates per draw).
//! - **Bounded `<= 128 MiB` Triple-Buffered ReBAR Ring** (Windows WDDM guard + automatic
//!   `GpuOnly` overflow streaming via `transfer_queue`).
//! - **Runtime `BlendPath` Capability Probe:**
//!   1. `BlendPath::TileLocalReadRoaa` (`VK_KHR_dynamic_rendering_local_read` +
//!      `VK_EXT_rasterization_order_attachment_access`)
//!   2. `BlendPath::FragmentShaderInterlock` (`VK_EXT_fragment_shader_interlock`)
//!   3. `BlendPath::HybridComputeFallback` (universal Vulkan 1.3 ROP + `@workgroup_size(16,16,1)` compute)
//! - **4-Slot Timeline-Semaphore Headless Ring** (overlapped transduce / GPU raster / DMA readback
//!   with zero `vkDeviceWaitIdle` stalls) + optional Linux zero-copy VRAM `DLPack` export.

pub mod context;
pub mod headless;
pub mod memory;
pub mod pass;
pub mod pipelines;
pub mod shaders_spv;

use std::sync::Arc;

use ash::vk;
use pedefeitor_core::{PageAlignedFramebuffer, Result};
use pedefeitor_glyph::SlugAtlasSnapshot;
use pedefeitor_transduce::{PreparedGpuScene, TransducedPage, compute_viewport_tiles};
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

pub use context::{BlendPath, BlendPolicy, DeviceCapabilities, VulkanConfig, VulkanContext};
#[cfg(all(target_os = "linux", feature = "vulkan-cuda-dlpack"))]
pub use headless::dlpack_export::{
    DLDataType, DLDevice, DLManagedTensor, DLTensor, ExternalHandleKind, ExternalSemaphoreKind,
    VulkanDlpackExport,
};
pub use headless::{HeadlessRing, PendingHeadlessJob};
pub use memory::{HEADLESS_RING_SLOTS, MAX_TOTAL_REBAR_BYTES, REBAR_RING_FRAMES, VulkanMemory};
pub use pass::VulkanRenderStats;
pub use pipelines::{PushConstants, ResolvePushConstants, VulkanPipelines};

/// Zero-overhead Vulkan 1.3/1.4 analytical PDF renderer.
///
/// Field drop order is strictly guaranteed:
/// `headless` (command pools) -> `pipelines` (PSOs) -> `memory` (`gpu_allocator` + buffers/images)
/// -> `ctx` (`VkDevice` + `VkInstance`).
pub struct VulkanRenderer {
    headless: HeadlessRing,
    pipelines: VulkanPipelines,
    memory: VulkanMemory,
    default_policy: BlendPolicy,
    ctx: Arc<VulkanContext>,
}

impl VulkanRenderer {
    /// Initialize with default configuration (auto-probing the highest supported `BlendPath`).
    pub fn new() -> Result<Self> {
        Self::with_config(&VulkanConfig::default())
    }

    /// Quick probe returning `true` when an accessible hardware GPU is likely present on this host
    /// (avoiding Mesa `llvmpipe` dlopen/JIT init and stderr noise on headless CPU-only Linux hosts).
    pub fn has_accessible_hardware_gpu() -> bool {
        #[cfg(target_os = "linux")]
        {
            if std::env::var_os("PEDEFEITOR_FORCE_VULKAN").is_some() {
                return true;
            }
            if let Ok(entries) = std::fs::read_dir("/dev/dri") {
                for entry in entries.flatten() {
                    let name = entry.file_name();
                    if name.to_string_lossy().starts_with("renderD")
                        && std::fs::File::open(entry.path()).is_ok()
                    {
                        return true;
                    }
                }
            }
            false
        }
        #[cfg(not(target_os = "linux"))]
        {
            true
        }
    }

    /// Initialize ONLY if a hardware (non-CPU) Vulkan 1.3+ GPU is available.
    pub fn new_hardware_only() -> Result<Self> {
        if !Self::has_accessible_hardware_gpu() {
            return Err(pedefeitor_core::PdfError::Gpu(
                "no accessible hardware Vulkan GPU detected".into(),
            ));
        }
        let cfg = VulkanConfig {
            allow_software_device: false,
            ..VulkanConfig::default()
        };
        Self::with_config(&cfg)
    }

    #[inline]
    pub fn is_hardware_gpu(&self) -> bool {
        self.ctx.caps.device_type != vk::PhysicalDeviceType::CPU
    }

    /// Initialize with an explicit [`VulkanConfig`].
    pub fn with_config(config: &VulkanConfig) -> Result<Self> {
        let ctx = VulkanContext::new(config)?;
        let memory = VulkanMemory::new(Arc::clone(&ctx))?;
        let pipelines = VulkanPipelines::new(Arc::clone(&ctx), memory.bindless.set0_layout)?;
        let headless = HeadlessRing::new(Arc::clone(&ctx))?;
        Ok(Self {
            headless,
            pipelines,
            memory,
            default_policy: config.blend_policy,
            ctx,
        })
    }

    #[inline]
    pub fn context(&self) -> &VulkanContext {
        &self.ctx
    }

    #[inline]
    pub fn device_name(&self) -> &str {
        &self.ctx.device_name
    }

    #[inline]
    pub fn capabilities(&self) -> DeviceCapabilities {
        self.ctx.caps
    }

    #[inline]
    pub fn active_blend_path(&self) -> BlendPath {
        self.ctx
            .resolve_blend_path(self.default_policy)
            .unwrap_or(self.ctx.default_blend_path)
    }

    #[inline]
    pub fn uses_shader_f16(&self) -> bool {
        self.ctx.use_shader_f16
    }

    #[inline]
    pub fn rebar_allocated_bytes(&self) -> u64 {
        self.memory.total_cpu_to_gpu_bytes
    }

    #[inline]
    pub fn validation_enabled(&self) -> bool {
        self.ctx.validation_enabled
    }

    #[inline]
    pub fn validation_errors(&self) -> u32 {
        self.ctx.validation_state.errors()
    }

    #[inline]
    pub fn validation_warnings(&self) -> u32 {
        self.ctx.validation_state.warnings()
    }

    pub fn validation_messages(&self) -> Vec<String> {
        self.ctx.validation_state.snapshot_messages()
    }

    pub fn reset_validation_counts(&self) {
        self.ctx.validation_state.reset();
    }

    /// Create a `VkSurfaceKHR` via `ash-window` for interactive presentation.
    ///
    /// # Safety
    /// Display and window handles must remain valid for the lifetime of the surface.
    pub unsafe fn create_surface(
        &self,
        display: RawDisplayHandle,
        window: RawWindowHandle,
    ) -> Result<vk::SurfaceKHR> {
        unsafe { self.ctx.create_surface(display, window) }
    }

    /// Render a single `TransducedPage` to a `16 KiB`-aligned host `PageAlignedFramebuffer`
    /// using the renderer's configured `BlendPolicy`.
    pub fn render_page_rgba(
        &mut self,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
    ) -> Result<(PageAlignedFramebuffer, VulkanRenderStats)> {
        self.render_page_with_policy(page, atlas, self.default_policy)
    }

    /// Render a single `TransducedPage` under an explicit [`BlendPolicy`] override (`Auto`,
    /// `ForceRoaa`, `ForceFsi`, `ForceRopCompute`), automatically switching to GPU tiled-viewport
    /// stitching when page dimensions exceed `maxImageDimension2D`.
    pub fn render_page_with_policy(
        &mut self,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
        policy: BlendPolicy,
    ) -> Result<(PageAlignedFramebuffer, VulkanRenderStats)> {
        let w = (page.viewport.viewport_size_px[0].round() as u32).max(1);
        let h = (page.viewport.viewport_size_px[1].round() as u32).max(1);
        let max_dim = self.ctx.caps.max_image_dimension_2d.max(1024);
        if w > max_dim || h > max_dim {
            let mut fb = PageAlignedFramebuffer::new();
            let stats =
                self.render_page_tiled_into(page, atlas, policy, max_dim.min(4096), &mut fb)?;
            return Ok((fb, stats));
        }
        let blend_path = self.ctx.resolve_blend_path(policy)?;
        let job = self.headless.submit_page_sync_slot0(
            &mut self.memory,
            &self.pipelines,
            page,
            atlas,
            blend_path,
        )?;
        self.headless.collect_job(job)
    }

    /// Render a `TransducedPage` using explicit `max_tile_dim` GPU viewport tiles stitched into `dst`.
    pub fn render_page_tiled_into(
        &mut self,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
        policy: BlendPolicy,
        max_tile_dim: u32,
        dst: &mut PageAlignedFramebuffer,
    ) -> Result<VulkanRenderStats> {
        let blend_path = self.ctx.resolve_blend_path(policy)?;
        let max_dim = self.ctx.caps.max_image_dimension_2d.max(1024);
        let full_w = (page.viewport.viewport_size_px[0].round() as usize).max(1);
        let full_h = (page.viewport.viewport_size_px[1].round() as usize).max(1);
        let prep = PreparedGpuScene::prepare_with_limits(page, max_dim, 2048);
        let tiles = compute_viewport_tiles(&page.viewport, max_tile_dim.min(max_dim));
        if tiles.len() == 1
            && tiles[0].width as usize == full_w
            && tiles[0].height as usize == full_h
        {
            let job = self.headless.submit_prepared_with_viewport_sync_slot0(
                &mut self.memory,
                &self.pipelines,
                page,
                &prep,
                &page.viewport,
                atlas,
                blend_path,
            )?;
            return self.headless.collect_job_into(job, dst);
        }

        dst.resize_for_overwrite(full_w * full_h * 4);
        let mut tile_fb = PageAlignedFramebuffer::new();
        let mut agg = VulkanRenderStats {
            total_instances: prep.instances().len() as u32,
            active_blend_path: blend_path,
            used_shader_f16: self.ctx.use_shader_f16,
            ..Default::default()
        };
        let mut hw_total = 0u64;
        let mut any_hw = false;

        for tile in tiles {
            let job = self.headless.submit_prepared_with_viewport_sync_slot0(
                &mut self.memory,
                &self.pipelines,
                page,
                &prep,
                &tile.viewport,
                atlas,
                blend_path,
            )?;
            let st = self.headless.collect_job_into(job, &mut tile_fb)?;
            let tw = tile.width as usize;
            let th = tile.height as usize;
            let row_bytes = tw * 4;
            let src = tile_fb.as_slice();
            let dst_sl = dst.as_mut_slice();
            for y in 0..th {
                let dst_off = (((tile.y0 as usize) + y) * full_w + (tile.x0 as usize)) * 4;
                let src_off = y * row_bytes;
                dst_sl[dst_off..dst_off + row_bytes]
                    .copy_from_slice(&src[src_off..src_off + row_bytes]);
            }
            agg.vk_cmd_draws += st.vk_cmd_draws;
            agg.compute_resolve_dispatches += st.compute_resolve_dispatches;
            agg.clip_mask_passes += st.clip_mask_passes;
            agg.descriptor_updates += st.descriptor_updates;
            agg.rop_fast_path_instances += st.rop_fast_path_instances;
            agg.programmable_blend_instances += st.programmable_blend_instances;
            agg.offscreen_group_spills += st.offscreen_group_spills;
            agg.gpu_encode_submit_ns += st.gpu_encode_submit_ns;
            agg.gpu_slab_bytes_used = agg.gpu_slab_bytes_used.max(st.gpu_slab_bytes_used);
            if let Some(hw) = st.gpu_hw_exec_ns {
                hw_total += hw;
                any_hw = true;
            }
        }
        if any_hw {
            agg.gpu_hw_exec_ns = Some(hw_total);
        }
        Ok(agg)
    }

    /// Render a `TransducedPage` using explicit `max_tile_dim` viewport tiling into a new framebuffer.
    pub fn render_page_tiled_with_policy(
        &mut self,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
        policy: BlendPolicy,
        max_tile_dim: u32,
    ) -> Result<(PageAlignedFramebuffer, VulkanRenderStats)> {
        let mut fb = PageAlignedFramebuffer::new();
        let stats = self.render_page_tiled_into(page, atlas, policy, max_tile_dim, &mut fb)?;
        Ok((fb, stats))
    }

    /// Submit a page asynchronously into the 4-slot headless timeline ring (non-blocking!).
    pub fn submit_page_async(
        &mut self,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
        policy: BlendPolicy,
    ) -> Result<PendingHeadlessJob> {
        let w = (page.viewport.viewport_size_px[0].round() as u32).max(1);
        let h = (page.viewport.viewport_size_px[1].round() as u32).max(1);
        let max_dim = self.ctx.caps.max_image_dimension_2d.max(1024);
        if w > max_dim || h > max_dim {
            return Err(pedefeitor_core::PdfError::Gpu(format!(
                "submit_page_async viewport {w}x{h} exceeds Vulkan maxImageDimension2D ({max_dim}); use render_page_into / render_page_tiled_into"
            )));
        }
        let blend_path = self.ctx.resolve_blend_path(policy)?;
        self.headless.submit_page(
            &mut self.memory,
            &self.pipelines,
            page,
            atlas,
            blend_path,
            None,
        )
    }

    /// Render a single page into a caller-owned reusable `PageAlignedFramebuffer` (zero per-frame
    /// `mmap`/`memset`/`munmap` overhead for interactive zoom loops and multi-page batches!).
    pub fn render_page_into(
        &mut self,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
        dst: &mut PageAlignedFramebuffer,
    ) -> Result<VulkanRenderStats> {
        let w = (page.viewport.viewport_size_px[0].round() as u32).max(1);
        let h = (page.viewport.viewport_size_px[1].round() as u32).max(1);
        let max_dim = self.ctx.caps.max_image_dimension_2d.max(1024);
        if w > max_dim || h > max_dim {
            return self.render_page_tiled_into(
                page,
                atlas,
                self.default_policy,
                max_dim.min(4096),
                dst,
            );
        }
        let blend_path = self.ctx.resolve_blend_path(self.default_policy)?;
        let job = self.headless.submit_page_sync_slot0(
            &mut self.memory,
            &self.pipelines,
            page,
            atlas,
            blend_path,
        )?;
        self.headless.collect_job_into(job, dst)
    }

    /// Collect a previously submitted headless job into a caller-owned reusable framebuffer.
    pub fn collect_page_async_into(
        &self,
        job: PendingHeadlessJob,
        dst: &mut PageAlignedFramebuffer,
    ) -> Result<VulkanRenderStats> {
        self.headless.collect_job_into(job, dst)
    }

    /// Collect a previously submitted headless job once its timeline semaphore completes.
    pub fn collect_page_async(
        &self,
        job: PendingHeadlessJob,
    ) -> Result<(PageAlignedFramebuffer, VulkanRenderStats)> {
        self.headless.collect_job(job)
    }

    /// Pipelined multi-page batch rendering across the 4-slot timeline ring: overlaps CPU
    /// `produce(N+2)`, GPU rasterization`(N+1)`, and DMA + `HOST_CACHED` readback`(N)` with
    /// zero `vkDeviceWaitIdle` stalls!
    pub fn render_batch_pipelined<FProd, FCons>(
        &mut self,
        count: usize,
        policy: BlendPolicy,
        mut produce: FProd,
        mut consume: FCons,
    ) -> Result<()>
    where
        FProd: FnMut(usize) -> Result<(TransducedPage, SlugAtlasSnapshot)>,
        FCons: FnMut(usize, PageAlignedFramebuffer, VulkanRenderStats) -> Result<()>,
    {
        use std::collections::VecDeque;
        let blend_path = self.ctx.resolve_blend_path(policy)?;
        let mut in_flight: VecDeque<(usize, PendingHeadlessJob)> =
            VecDeque::with_capacity(HEADLESS_RING_SLOTS);
        // Keep up to 3 pages in flight concurrently so the 4th slot is always free without
        // blocking `submit_page` before the oldest job is drained!
        let max_in_flight = HEADLESS_RING_SLOTS - 1;

        for idx in 0..count {
            let (page, atlas) = produce(idx)?;
            let job = self.headless.submit_page(
                &mut self.memory,
                &self.pipelines,
                &page,
                &atlas,
                blend_path,
                None,
            )?;
            in_flight.push_back((idx, job));

            if in_flight.len() >= max_in_flight
                && let Some((done_idx, done_job)) = in_flight.pop_front()
            {
                let (fb, stats) = self.headless.collect_job(done_job)?;
                consume(done_idx, fb, stats)?;
            }
        }

        while let Some((done_idx, done_job)) = in_flight.pop_front() {
            let (fb, stats) = self.headless.collect_job(done_job)?;
            consume(done_idx, fb, stats)?;
        }
        Ok(())
    }

    /// Render a page directly into an exportable `DEVICE_LOCAL` Vulkan VRAM buffer and export
    /// `memory_fd` (`OPAQUE_FD` / `DMA_BUF_EXT`) + `semaphore_fd` + C-ABI `DLManagedTensor`!
    #[cfg(all(target_os = "linux", feature = "vulkan-cuda-dlpack"))]
    pub fn render_page_to_dlpack(
        &mut self,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
        prefer_dma_buf: bool,
    ) -> Result<VulkanDlpackExport> {
        let blend_path = self.ctx.resolve_blend_path(self.default_policy)?;
        headless::dlpack_export::render_to_external_dlpack(
            &self.ctx,
            &mut self.memory,
            &self.pipelines,
            &mut self.headless,
            page,
            atlas,
            blend_path,
            prefer_dma_buf,
        )
    }
}

impl Drop for VulkanRenderer {
    fn drop(&mut self) {
        self.headless.destroy_resources(&mut self.memory);
    }
}
