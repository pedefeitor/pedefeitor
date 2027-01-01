//! 4-slot timeline-semaphore headless batch ring (`HOST_VISIBLE | HOST_CACHED` `GpuToCpu`
//! staging buffers, zero `vkDeviceWaitIdle` stalls) and Linux zero-copy VRAM `DLPack` export
//! via `VK_KHR_external_memory_fd` + `VK_KHR_external_semaphore_fd`.

use std::sync::Arc;

use ash::vk;
use pedefeitor_core::{PageAlignedFramebuffer, PdfError, Result, ViewportUniforms};
use pedefeitor_glyph::SlugAtlasSnapshot;
use pedefeitor_transduce::{PreparedGpuScene, TransducedPage};

use crate::context::{BlendPath, VulkanContext};
use crate::memory::{AllocatedBuffer, HEADLESS_RING_SLOTS, REBAR_RING_FRAMES, VulkanMemory};
use crate::pass::{
    CMD_CHUNK_RING, ChunkedCmd, FrameBdas, SlotTargets, VulkanRenderStats, record_page_render,
};
use crate::pipelines::VulkanPipelines;

/// One slot in the 4-slot headless rendering & readback ring.
pub struct HeadlessSlot {
    pub ring_slot: u32,
    pub cmd_pool: vk::CommandPool,
    pub cmd_bufs: [vk::CommandBuffer; CMD_CHUNK_RING],
    pub chunk_timelines: [u64; CMD_CHUNK_RING],
    pub timestamp_pool: Option<vk::QueryPool>,
    pub targets: Option<SlotTargets>,
    pub readback_buf: Option<AllocatedBuffer>,
    pub in_flight_timeline: u64,
}

/// Handle to an asynchronous in-flight GPU render + DMA readback in the 4-slot ring.
#[derive(Copy, Clone, Debug)]
pub struct PendingHeadlessJob {
    pub ring_slot: usize,
    pub timeline_val: u64,
    pub width: u32,
    pub height: u32,
    pub stats: VulkanRenderStats,
}

/// 4-slot timeline-semaphore headless execution engine overlapping CPU transduce(N+2),
/// GPU rasterization(N+1), and DMA + `HOST_CACHED` readback(N) with zero `vkDeviceWaitIdle`.
pub struct HeadlessRing {
    pub slots: [HeadlessSlot; HEADLESS_RING_SLOTS],
    next_seq: u64,
    paints_scratch: Vec<[u32; 4]>,
    aux_u32_scratch: Vec<u32>,
    ctx: Arc<VulkanContext>,
}

impl HeadlessRing {
    pub fn new(ctx: Arc<VulkanContext>) -> Result<Self> {
        let mut slots_vec = Vec::with_capacity(HEADLESS_RING_SLOTS);
        for i in 0..HEADLESS_RING_SLOTS {
            let pool_ci = vk::CommandPoolCreateInfo::default()
                .queue_family_index(ctx.gfx_family_index)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let cmd_pool = unsafe { ctx.device.create_command_pool(&pool_ci, None) }
                .map_err(|e| PdfError::Gpu(format!("create headless cmd pool {i}: {e}")))?;
            let alloc_ci = vk::CommandBufferAllocateInfo::default()
                .command_pool(cmd_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(CMD_CHUNK_RING as u32);
            let cbs = unsafe { ctx.device.allocate_command_buffers(&alloc_ci) }
                .map_err(|e| PdfError::Gpu(format!("allocate headless cmd bufs {i}: {e}")))?;
            let cmd_bufs: [vk::CommandBuffer; CMD_CHUNK_RING] = cbs
                .try_into()
                .map_err(|_| PdfError::Gpu("cmd_bufs array conversion failed".into()))?;
            let timestamp_pool = if ctx.caps.supports_timestamps {
                let qp_ci = vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2);
                unsafe { ctx.device.create_query_pool(&qp_ci, None) }.ok()
            } else {
                None
            };
            slots_vec.push(HeadlessSlot {
                ring_slot: i as u32,
                cmd_pool,
                cmd_bufs,
                chunk_timelines: [0; CMD_CHUNK_RING],
                timestamp_pool,
                targets: None,
                readback_buf: None,
                in_flight_timeline: 0,
            });
        }
        let slots: [HeadlessSlot; HEADLESS_RING_SLOTS] = slots_vec
            .try_into()
            .map_err(|_| PdfError::Gpu("headless ring init failed".into()))?;
        Ok(Self {
            slots,
            next_seq: 0,
            paints_scratch: Vec::with_capacity(64),
            aux_u32_scratch: Vec::new(),
            ctx,
        })
    }

    /// Destroy all GPU allocations owned by the 4-slot ring before `VulkanMemory` drops.
    pub fn destroy_resources(&mut self, mem: &mut VulkanMemory) {
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
        }
        for slot in &mut self.slots {
            if let Some(t) = slot.targets.take() {
                t.destroy(&self.ctx.device, &mut mem.allocator);
            }
            if let Some(rb) = slot.readback_buf.take() {
                rb.destroy(
                    &self.ctx.device,
                    &mut mem.allocator,
                    &mut mem.total_cpu_to_gpu_bytes,
                );
            }
        }
    }

    /// Submit one page asynchronously into the next available slot of the 4-slot timeline ring
    /// (waiting only on that individual slot's prior timeline value, NEVER `vkDeviceWaitIdle`!).
    #[profiling::function]
    pub fn submit_page(
        &mut self,
        mem: &mut VulkanMemory,
        pipes: &VulkanPipelines,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
        blend_path: BlendPath,
        extra_copy_dst: Option<(vk::Buffer, vk::Semaphore)>,
    ) -> Result<PendingHeadlessJob> {
        self.submit_page_inner(mem, pipes, page, atlas, blend_path, extra_copy_dst, false)
    }

    /// Submit one page for synchronous immediate readback, reusing ring slot 0 instead of
    /// rotating through all 4 slots (avoids 4x target allocation overhead on 4k single-frame calls!).
    #[allow(clippy::too_many_arguments)]
    #[profiling::function]
    pub fn submit_page_sync_slot0(
        &mut self,
        mem: &mut VulkanMemory,
        pipes: &VulkanPipelines,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
        blend_path: BlendPath,
    ) -> Result<PendingHeadlessJob> {
        self.submit_page_inner(mem, pipes, page, atlas, blend_path, None, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_page_inner(
        &mut self,
        mem: &mut VulkanMemory,
        pipes: &VulkanPipelines,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
        blend_path: BlendPath,
        extra_copy_dst: Option<(vk::Buffer, vk::Semaphore)>,
        force_slot0: bool,
    ) -> Result<PendingHeadlessJob> {
        let prep =
            PreparedGpuScene::prepare_with_limits(page, self.ctx.caps.max_image_dimension_2d, 2048);
        self.submit_prepared_with_viewport_inner(
            mem,
            pipes,
            page,
            &prep,
            &page.viewport,
            atlas,
            blend_path,
            extra_copy_dst,
            force_slot0,
        )
    }

    /// Submit a pre-compiled `PreparedGpuScene` under an explicit `ViewportUniforms` (used both
    /// by standard single-tile renders and oversized GPU viewport tiling!).
    #[allow(clippy::too_many_arguments)]
    #[profiling::function]
    pub fn submit_prepared_with_viewport(
        &mut self,
        mem: &mut VulkanMemory,
        pipes: &VulkanPipelines,
        page: &TransducedPage,
        prep: &PreparedGpuScene<'_>,
        vp: &ViewportUniforms,
        atlas: &SlugAtlasSnapshot,
        blend_path: BlendPath,
        extra_copy_dst: Option<(vk::Buffer, vk::Semaphore)>,
    ) -> Result<PendingHeadlessJob> {
        self.submit_prepared_with_viewport_inner(
            mem,
            pipes,
            page,
            prep,
            vp,
            atlas,
            blend_path,
            extra_copy_dst,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[profiling::function]
    pub fn submit_prepared_with_viewport_sync_slot0(
        &mut self,
        mem: &mut VulkanMemory,
        pipes: &VulkanPipelines,
        page: &TransducedPage,
        prep: &PreparedGpuScene<'_>,
        vp: &ViewportUniforms,
        atlas: &SlugAtlasSnapshot,
        blend_path: BlendPath,
    ) -> Result<PendingHeadlessJob> {
        self.submit_prepared_with_viewport_inner(
            mem, pipes, page, prep, vp, atlas, blend_path, None, true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_prepared_with_viewport_inner(
        &mut self,
        mem: &mut VulkanMemory,
        pipes: &VulkanPipelines,
        page: &TransducedPage,
        prep: &PreparedGpuScene<'_>,
        vp: &ViewportUniforms,
        atlas: &SlugAtlasSnapshot,
        blend_path: BlendPath,
        extra_copy_dst: Option<(vk::Buffer, vk::Semaphore)>,
        force_slot0: bool,
    ) -> Result<PendingHeadlessJob> {
        let t_encode_start = std::time::Instant::now();
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        let needs_deep_slot0 = prep.reqs.effective_max_clip_depth
            > crate::memory::CLIP_LEVELS_ASYNC as u16
            || prep.reqs.effective_max_group_depth > mem.bindless.async_max_groups as u16;
        let ring_slot = if force_slot0 || needs_deep_slot0 {
            0
        } else {
            (seq as usize) % HEADLESS_RING_SLOTS
        };
        let rebar_frame = (seq as usize) % REBAR_RING_FRAMES;

        // 1. Wait ONLY for this slot's previous work + ReBAR frame slice to finish!
        let prev_slot_tv = self.slots[ring_slot].in_flight_timeline;
        if prev_slot_tv > 0 {
            self.ctx.wait_timeline(prev_slot_tv)?;
        }
        mem.acquire_frame_slab(rebar_frame)?;
        mem.begin_page_bindless_epoch();

        let w = (vp.viewport_size_px[0].round() as u32).max(1);
        let h = (vp.viewport_size_px[1].round() as u32).max(1);
        let byte_len = (w as u64) * (h as u64) * 4;

        // 2. Ensure slot targets (lazy root-only creation + on-demand auxiliary targets) & readback buffer
        let needs_resize = self.slots[ring_slot]
            .targets
            .as_ref()
            .is_none_or(|t| t.width != w || t.height != h);
        if needs_resize {
            if let Some(old) = self.slots[ring_slot].targets.take() {
                old.destroy(&self.ctx.device, &mut mem.allocator);
            }
            let created = SlotTargets::create(mem, ring_slot as u32, w, h)?;
            self.slots[ring_slot].targets = Some(created);
        }
        if let Some(t) = self.slots[ring_slot].targets.as_mut() {
            t.ensure_for_scene(&self.ctx, mem, pipes, prep, vp, blend_path)?;
        }

        let needs_rb = self.slots[ring_slot]
            .readback_buf
            .as_ref()
            .is_none_or(|b| b.size < byte_len);
        if needs_rb {
            if let Some(old) = self.slots[ring_slot].readback_buf.take() {
                old.destroy(
                    &self.ctx.device,
                    &mut mem.allocator,
                    &mut mem.total_cpu_to_gpu_bytes,
                );
            }
            let rb = mem.create_readback_buffer(
                &format!("pedefeitor_slot{ring_slot}_readback_cached"),
                byte_len.next_power_of_two().max(4096),
            )?;
            self.slots[ring_slot].readback_buf = Some(rb);
        }

        // 3. Sync append-only `BandCurveAtlasGpu` deltas + bindless images (with automatic
        //    shelf-packed RGBA8 atlas fallback on descriptor-constrained adapters) + soft-mask atlas
        let mut wait_transfer_tv: u64 = 0;
        if let Some(tv) = mem.sync_atlas_deltas(atlas)? {
            wait_transfer_tv = wait_transfer_tv.max(tv);
        }
        let all_imgs: Vec<_> = prep.all_images().collect();
        let base_img_count = all_imgs.len().saturating_sub(prep.extra_images.len());
        let reserved_smask_layers = if prep.smask_atlas.records.is_empty() {
            0
        } else {
            prep.smask_atlas.layers
        };
        let (img_slots, img_uv_overrides, mut desc_updates, img_tv) =
            mem.ensure_all_images_with_atlas(&all_imgs, base_img_count, reserved_smask_layers)?;
        if let Some(tv) = img_tv {
            wait_transfer_tv = wait_transfer_tv.max(tv);
        }
        let (smask_layer_slots, sm_updates, sm_tv) = mem.ensure_smask_atlas(&prep.smask_atlas)?;
        desc_updates += sm_updates;
        if let Some(tv) = sm_tv {
            wait_transfer_tv = wait_transfer_tv.max(tv);
        }

        // 4. Write per-frame buffers straight into mapped ReBAR memory (overflowing giant CAD to GpuOnly!)
        let (instances_bda, tv1) = mem.upload_frame_slice(rebar_frame, prep.instances(), 16)?;
        let (transforms_bda, tv2) = mem.upload_frame_slice(rebar_frame, prep.transforms(), 16)?;
        let (shading_lut_bda, tv3) =
            mem.upload_frame_slice(rebar_frame, page.shading_colors.as_slice(), 16)?;
        let (tex_map_bda, tv4) = mem.upload_frame_slice(rebar_frame, &img_slots, 16)?;

        // Upload `aux_u32` (patching `SoftMaskRecord::atlas_loc[2]` to bindless `u_textures[]` slot
        // when soft masks are present — zero overhead on soft-mask-free pages!)
        let (aux_u32_bda, tv_aux) = if prep.aux_u32.is_empty() {
            (0u64, None)
        } else if smask_layer_slots.is_empty() {
            mem.upload_frame_slice(rebar_frame, prep.aux_u32.as_slice(), 16)?
        } else {
            self.aux_u32_scratch.clear();
            self.aux_u32_scratch
                .extend_from_slice(prep.aux_u32.as_slice());
            let base = prep.aux_header.smask_records_u32_offset as usize;
            let count = prep.smask_atlas.records.len();
            for k in 0..count {
                let layer_word_idx = base + k * 8 + 6;
                if layer_word_idx < self.aux_u32_scratch.len() {
                    let layer = self.aux_u32_scratch[layer_word_idx] as usize;
                    let slot = smask_layer_slots.get(layer).copied().unwrap_or(0);
                    self.aux_u32_scratch[layer_word_idx] = slot;
                }
            }
            mem.upload_frame_slice(rebar_frame, &self.aux_u32_scratch, 16)?
        };
        for tv in [tv1, tv2, tv3, tv4, tv_aux].into_iter().flatten() {
            wait_transfer_tv = wait_transfer_tv.max(tv);
        }

        // Pack 128-byte `SceneMeta` (`paints[0..7]`) + `PaintShadingRecord[]` (`paints[8..]`)
        // as raw `[u32; 4]` (never `f32::from_bits`!) so 64-bit BDAs are immune to FTZ / sNaN.
        let headers_bda = mem.atlas_gpu.headers.bda;
        let indices_bda = mem.atlas_gpu.indices.bda;
        let curves_bda = mem.atlas_gpu.curves.bda;
        let bands_bda = mem.atlas_gpu.bands.bda;
        let ah = prep.aux_header;

        self.paints_scratch.clear();
        let needed_paints = 8 + prep.paints().len() * 4;
        if self.paints_scratch.capacity() < needed_paints {
            self.paints_scratch
                .reserve(needed_paints - self.paints_scratch.capacity());
        }
        // paints[0]: zoom_pan
        self.paints_scratch.push([
            vp.zoom_pan[0].to_bits(),
            vp.zoom_pan[1].to_bits(),
            vp.zoom_pan[2].to_bits(),
            vp.zoom_pan[3].to_bits(),
        ]);
        // paints[1]: bbox_inv_scale + (w, h)
        self.paints_scratch.push([
            vp.bbox_inv_scale[0].to_bits(),
            vp.bbox_inv_scale[1].to_bits(),
            w,
            h,
        ]);
        // paints[2]: headers_bda, indices_bda
        self.paints_scratch.push([
            headers_bda as u32,
            (headers_bda >> 32) as u32,
            indices_bda as u32,
            (indices_bda >> 32) as u32,
        ]);
        // paints[3]: shading_lut_bda, tex_map_bda
        self.paints_scratch.push([
            shading_lut_bda as u32,
            (shading_lut_bda >> 32) as u32,
            tex_map_bda as u32,
            (tex_map_bda >> 32) as u32,
        ]);
        // paints[4]: aux_u32_bda, f32_headers_u32_offset, f32_bands_u32_offset
        self.paints_scratch.push([
            aux_u32_bda as u32,
            (aux_u32_bda >> 32) as u32,
            ah.f32_headers_u32_offset,
            ah.f32_bands_u32_offset,
        ]);
        // paints[5]: f32_indices, f32_curves, tiling_records, smask_records
        self.paints_scratch.push([
            ah.f32_indices_u32_offset,
            ah.f32_curves_u32_offset,
            ah.tiling_records_u32_offset,
            ah.smask_records_u32_offset,
        ]);
        // paints[6]: aux_flags, bg_rgba8, 0, 0
        self.paints_scratch.push([ah.flags, vp.bg_rgba8, 0, 0]);
        // paints[7]: reserved
        self.paints_scratch.push([0u32; 4]);

        for rec in prep.paints() {
            self.paints_scratch.push(rec.header);
            let p0 = if rec.header[0] == pedefeitor_core::paint_kind::IMAGE
                && let Some(&uv) = img_uv_overrides.get(&rec.header[1])
            {
                uv
            } else {
                rec.params0
            };
            self.paints_scratch.push([
                p0[0].to_bits(),
                p0[1].to_bits(),
                p0[2].to_bits(),
                p0[3].to_bits(),
            ]);
            self.paints_scratch.push([
                rec.params1[0].to_bits(),
                rec.params1[1].to_bits(),
                rec.params1[2].to_bits(),
                rec.params1[3].to_bits(),
            ]);
            self.paints_scratch.push([
                rec.params2[0].to_bits(),
                rec.params2[1].to_bits(),
                rec.params2[2].to_bits(),
                rec.params2[3].to_bits(),
            ]);
        }
        let (paints_bda, tv5) = mem.upload_frame_slice(rebar_frame, &self.paints_scratch, 16)?;
        if let Some(tv) = tv5 {
            wait_transfer_tv = wait_transfer_tv.max(tv);
        }

        let bdas = FrameBdas {
            instances_bda,
            transforms_bda,
            curves_bda,
            bands_bda,
            paints_bda,
        };

        // 5. Record Dynamic Rendering pass(es) with automatic CB chunking + readback DMA
        let slot = &mut self.slots[ring_slot];
        slot.chunk_timelines = [0; CMD_CHUNK_RING];
        let initial_cmd = slot.cmd_bufs[0];
        let targets = slot.targets.as_ref().unwrap();
        let readback_buf = slot.readback_buf.as_ref().unwrap();
        let ts_pool = slot.timestamp_pool;

        unsafe {
            self.ctx
                .device
                .reset_command_buffer(initial_cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| PdfError::Gpu(format!("reset headless cmd: {e}")))?;
            self.ctx
                .device
                .begin_command_buffer(
                    initial_cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| PdfError::Gpu(format!("begin headless cmd: {e}")))?;
            if let Some(qp) = ts_pool {
                self.ctx.device.cmd_reset_query_pool(initial_cmd, qp, 0, 2);
                self.ctx.device.cmd_write_timestamp2(
                    initial_cmd,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    qp,
                    0,
                );
            }
        }

        let mut chunked = ChunkedCmd {
            ctx: &self.ctx,
            pipes,
            set0: mem.bindless.set0,
            cmd_bufs: &slot.cmd_bufs,
            chunk_timelines: &mut slot.chunk_timelines,
            cur_ring_idx: 0,
            pending_wait_tv: wait_transfer_tv,
            wait_is_transfer: true,
            passes_in_chunk: 0,
        };

        let mut stats = record_page_render(
            &self.ctx,
            pipes,
            mem.bindless.set0,
            targets,
            prep,
            vp,
            bdas,
            blend_path,
            &mut chunked,
            desc_updates,
        )?;
        let final_cmd = chunked.cmd();
        let final_wait_tv = chunked.pending_wait_tv;
        let final_wait_is_transfer = chunked.wait_is_transfer;

        if let Some(qp) = ts_pool {
            unsafe {
                self.ctx.device.cmd_write_timestamp2(
                    final_cmd,
                    vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    qp,
                    1,
                );
            }
        }
        stats.gpu_slab_bytes_used = mem.frame_slabs[rebar_frame].cursor as usize;

        let copy_region = [vk::BufferImageCopy::default()
            .buffer_offset(0)
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
            .image_extent(vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            })];

        let dst_buf = extra_copy_dst
            .map(|(b, _)| b)
            .unwrap_or(readback_buf.buffer);
        unsafe {
            self.ctx.device.cmd_copy_image_to_buffer(
                final_cmd,
                targets.root.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                dst_buf,
                &copy_region,
            );
            // Make DMA writes visible to host cached reads (only needed for host readback)
            if extra_copy_dst.is_none() {
                let mem_barrier = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                self.ctx.device.cmd_pipeline_barrier2(
                    final_cmd,
                    &vk::DependencyInfo::default().memory_barriers(&mem_barrier),
                );
            }
            self.ctx
                .device
                .end_command_buffer(final_cmd)
                .map_err(|e| PdfError::Gpu(format!("end headless cmd: {e}")))?;
        }

        // 6. Submit final chunk via `vkQueueSubmit2` chained on the monotonic timeline semaphore!
        let signal_tv = self.ctx.next_timeline_value();
        let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(final_cmd)];
        let mut wait_infos = Vec::new();
        if final_wait_tv > 0 {
            let stage = if final_wait_is_transfer {
                vk::PipelineStageFlags2::VERTEX_SHADER
                    | vk::PipelineStageFlags2::FRAGMENT_SHADER
                    | vk::PipelineStageFlags2::COMPUTE_SHADER
            } else {
                vk::PipelineStageFlags2::ALL_COMMANDS
            };
            wait_infos.push(
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(self.ctx.timeline_semaphore)
                    .value(final_wait_tv)
                    .stage_mask(stage),
            );
        }
        let mut sig_infos = vec![
            vk::SemaphoreSubmitInfo::default()
                .semaphore(self.ctx.timeline_semaphore)
                .value(signal_tv)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
        ];
        if let Some((_, ext_sem)) = extra_copy_dst {
            sig_infos.push(
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(ext_sem)
                    .value(0)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            );
        }

        let submit = [vk::SubmitInfo2::default()
            .wait_semaphore_infos(&wait_infos)
            .command_buffer_infos(&cmd_infos)
            .signal_semaphore_infos(&sig_infos)];
        {
            let q = self
                .ctx
                .graphics_compute_queue
                .lock()
                .map_err(|_| PdfError::Gpu("graphics_compute_queue poisoned".into()))?;
            unsafe {
                self.ctx
                    .device
                    .queue_submit2(*q, &submit, vk::Fence::null())
            }
            .map_err(|e| PdfError::Gpu(format!("graphics queue_submit2 failed: {e}")))?;
        }

        slot.in_flight_timeline = signal_tv;
        mem.frame_slabs[rebar_frame].in_flight_timeline = signal_tv;
        mem.last_graphics_timeline = mem.last_graphics_timeline.max(signal_tv);
        stats.gpu_encode_submit_ns = t_encode_start.elapsed().as_nanos() as u64;

        Ok(PendingHeadlessJob {
            ring_slot,
            timeline_val: signal_tv,
            width: w,
            height: h,
            stats,
        })
    }

    /// Wait on `job.timeline_val`, harvest hardware GPU timestamp delta (`VkQueryPool`),
    /// and copy the finished `HOST_CACHED` staging buffer into a `16 KiB`-aligned framebuffer.
    pub fn collect_job(
        &self,
        job: PendingHeadlessJob,
    ) -> Result<(PageAlignedFramebuffer, VulkanRenderStats)> {
        let mut fb = PageAlignedFramebuffer::new();
        let stats = self.collect_job_into(job, &mut fb)?;
        Ok((fb, stats))
    }

    /// Wait on `job.timeline_val`, harvest hardware GPU timestamp delta (`VkQueryPool`),
    /// and copy the finished `HOST_CACHED` staging buffer into caller-owned reusable `dst`
    /// via `resize_for_overwrite` (zero `memset(0)`, zero per-frame `mmap`/`munmap` TLB shootdowns!).
    pub fn collect_job_into(
        &self,
        mut job: PendingHeadlessJob,
        dst: &mut PageAlignedFramebuffer,
    ) -> Result<VulkanRenderStats> {
        self.ctx.wait_timeline(job.timeline_val)?;
        if let Some(qp) = self.slots[job.ring_slot].timestamp_pool {
            let mut ts = [0u64; 2];
            let ok = unsafe {
                self.ctx.device.get_query_pool_results(
                    qp,
                    0,
                    &mut ts,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            }
            .is_ok();
            if ok && ts[1] >= ts[0] {
                let ns = ((ts[1] - ts[0]) as f64 * (self.ctx.caps.timestamp_period_ns as f64))
                    .round() as u64;
                job.stats.gpu_hw_exec_ns = Some(ns);
            }
        }
        let rb = self.slots[job.ring_slot]
            .readback_buf
            .as_ref()
            .ok_or_else(|| PdfError::Gpu("missing readback buffer".into()))?;
        let alloc = rb
            .allocation
            .as_ref()
            .ok_or_else(|| PdfError::Gpu("missing readback allocation".into()))?;

        // Invalidate mapped range in case host-cached memory is non-coherent
        let byte_len = (job.width as usize) * (job.height as usize) * 4;
        if let Some(src_ptr) = rb.mapped_ptr {
            // Best-effort invalidate if memory isn't HOST_COHERENT
            let _ = unsafe {
                self.ctx
                    .device
                    .invalidate_mapped_memory_ranges(&[vk::MappedMemoryRange::default()
                        .memory(alloc.memory())
                        .offset(alloc.offset())
                        .size(vk::WHOLE_SIZE)])
            };
            dst.resize_for_overwrite(byte_len);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src_ptr.as_ptr(),
                    dst.as_mut_slice().as_mut_ptr(),
                    byte_len,
                );
            }
            Ok(job.stats)
        } else {
            Err(PdfError::Gpu(
                "readback staging buffer not host mapped".into(),
            ))
        }
    }
}

impl Drop for HeadlessRing {
    fn drop(&mut self) {
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
            for s in &self.slots {
                if let Some(qp) = s.timestamp_pool {
                    self.ctx.device.destroy_query_pool(qp, None);
                }
                self.ctx.device.destroy_command_pool(s.cmd_pool, None);
            }
        }
    }
}

// ===========================================================================
// Zero-Copy Linux VRAM DLPack Export (`#[cfg(all(target_os = "linux", feature = "vulkan-cuda-dlpack"))]`)
// ===========================================================================

#[cfg(all(target_os = "linux", feature = "vulkan-cuda-dlpack"))]
pub mod dlpack_export {
    use std::ffi::c_void;
    use std::os::fd::RawFd;
    use std::sync::Arc;

    use ash::vk;
    use pedefeitor_core::{PdfError, Result};
    use pedefeitor_glyph::SlugAtlasSnapshot;
    use pedefeitor_transduce::TransducedPage;

    use crate::context::{BlendPath, VulkanContext};
    use crate::headless::HeadlessRing;
    use crate::memory::VulkanMemory;
    use crate::pass::VulkanRenderStats;
    use crate::pipelines::VulkanPipelines;

    /// DLPack device type `kDLVulkan = 7` (interoperable with CUDA/ROCm external memory import).
    pub const K_DL_VULKAN: i32 = 7;
    pub const K_DL_UINT: u8 = 1;

    /// Selected Linux external memory handle type for zero-copy VRAM sharing.
    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    pub enum ExternalHandleKind {
        OpaqueFd,
        DmaBuf,
    }

    #[repr(C)]
    #[derive(Copy, Clone, Debug)]
    pub struct DLDevice {
        pub device_type: i32,
        pub device_id: i32,
    }

    #[repr(C)]
    #[derive(Copy, Clone, Debug)]
    pub struct DLDataType {
        pub code: u8,
        pub bits: u8,
        pub lanes: u16,
    }

    #[repr(C)]
    #[derive(Debug)]
    pub struct DLTensor {
        pub data: *mut c_void,
        pub device: DLDevice,
        pub ndim: i32,
        pub dtype: DLDataType,
        pub shape: *mut i64,
        pub strides: *mut i64,
        pub byte_offset: u64,
    }

    #[repr(C)]
    pub struct DLManagedTensor {
        pub dl_tensor: DLTensor,
        pub manager_ctx: *mut c_void,
        pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
    }

    /// Selected Linux external semaphore handle type for zero-copy VRAM synchronization.
    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    pub enum ExternalSemaphoreKind {
        /// Persistent POSIX FD (`OPAQUE_FD`, CUDA/ROCm standard; always `>= 0`).
        OpaqueFd,
        /// Linux `sync_file` FD (`SYNC_FD`; `-1` denotes an already-signaled payload per Vulkan spec).
        SyncFd,
    }

    /// Zero-copy Vulkan external-memory VRAM handle exported as `OPAQUE_FD` or `DMA_BUF_EXT`
    /// alongside its synchronization `semaphore_fd` and C-ABI `DLManagedTensor`!
    pub struct VulkanDlpackExport {
        pub tensor: *mut DLManagedTensor,
        pub memory_fd: RawFd,
        pub semaphore_fd: RawFd,
        pub allocation_size: u64,
        pub row_pitch_bytes: u64,
        pub handle_kind: ExternalHandleKind,
        pub sem_handle_kind: ExternalSemaphoreKind,
        pub width: u32,
        pub height: u32,
        pub stats: VulkanRenderStats,
    }

    struct ExportManagerCtx {
        ctx: Arc<VulkanContext>,
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        semaphore: vk::Semaphore,
        memory_fd: RawFd,
        semaphore_fd: RawFd,
        timeline_val: u64,
        shape: [i64; 3],
        strides: [i64; 3],
    }

    unsafe extern "C" fn dlpack_deleter(ptr: *mut DLManagedTensor) {
        if ptr.is_null() {
            return;
        }
        unsafe {
            let managed = Box::from_raw(ptr);
            if !managed.manager_ctx.is_null() {
                let mgr = Box::from_raw(managed.manager_ctx as *mut ExportManagerCtx);
                let _ = mgr.ctx.wait_timeline(mgr.timeline_val);
                if mgr.memory_fd >= 0 {
                    libc::close(mgr.memory_fd);
                }
                if mgr.semaphore_fd >= 0 {
                    libc::close(mgr.semaphore_fd);
                }
                mgr.ctx.device.destroy_semaphore(mgr.semaphore, None);
                mgr.ctx.device.destroy_buffer(mgr.buffer, None);
                mgr.ctx.device.free_memory(mgr.memory, None);
            }
        }
    }

    /// Render a page directly into an exportable `DEVICE_LOCAL` Vulkan VRAM buffer and export
    /// `memory_fd` (`OPAQUE_FD` / `DMA_BUF_EXT`) + `semaphore_fd` + C-ABI `DLManagedTensor`
    /// without touching PCIe or CPU RAM!
    #[allow(clippy::too_many_arguments)]
    pub fn render_to_external_dlpack(
        ctx: &Arc<VulkanContext>,
        mem: &mut VulkanMemory,
        pipes: &VulkanPipelines,
        ring: &mut HeadlessRing,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
        blend_path: BlendPath,
        prefer_dma_buf: bool,
    ) -> Result<VulkanDlpackExport> {
        let ext_mem = ctx.ext_memory_fd.as_ref().ok_or_else(|| {
            PdfError::Gpu("VK_KHR_external_memory_fd not supported on this device".into())
        })?;
        let ext_sem = ctx.ext_semaphore_fd.as_ref().ok_or_else(|| {
            PdfError::Gpu("VK_KHR_external_semaphore_fd not supported on this device".into())
        })?;

        let (handle_type, handle_kind) = if prefer_dma_buf && ctx.caps.supports_external_dma_buf {
            (
                vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                ExternalHandleKind::DmaBuf,
            )
        } else {
            (
                vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD,
                ExternalHandleKind::OpaqueFd,
            )
        };

        let w = (page.viewport.viewport_size_px[0].round() as u32).max(1);
        let h = (page.viewport.viewport_size_px[1].round() as u32).max(1);
        let row_pitch_bytes = (w as u64) * 4;
        let byte_size = row_pitch_bytes * (h as u64);

        let mut ext_buf_ci =
            vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle_type);
        let buf_ci = vk::BufferCreateInfo::default()
            .size(byte_size.max(256))
            .usage(vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut ext_buf_ci);
        let buffer = unsafe { ctx.device.create_buffer(&buf_ci, None) }
            .map_err(|e| PdfError::Gpu(format!("create external export buffer: {e}")))?;
        let reqs = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };

        let mem_props = unsafe {
            ctx.instance
                .get_physical_device_memory_properties(ctx.physical_device)
        };
        let mem_type_idx = (0..mem_props.memory_type_count)
            .find(|&idx| {
                (reqs.memory_type_bits & (1u32 << idx)) != 0
                    && mem_props.memory_types[idx as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .or_else(|| {
                (0..mem_props.memory_type_count)
                    .find(|&idx| (reqs.memory_type_bits & (1u32 << idx)) != 0)
            })
            .ok_or_else(|| PdfError::Gpu("no compatible memory type for external export".into()))?;

        let mut export_ai = vk::ExportMemoryAllocateInfo::default().handle_types(handle_type);
        let mut dedicated_ai = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(mem_type_idx)
            .push_next(&mut export_ai)
            .push_next(&mut dedicated_ai);
        let memory = unsafe { ctx.device.allocate_memory(&alloc_info, None) }
            .map_err(|e| PdfError::Gpu(format!("allocate external VRAM memory: {e}")))?;
        unsafe { ctx.device.bind_buffer_memory(buffer, memory, 0) }
            .map_err(|e| PdfError::Gpu(format!("bind external buffer memory: {e}")))?;

        // Probe supported external semaphore handle type (`OPAQUE_FD` preferred for CUDA/ROCm,
        // falling back to `SYNC_FD` on software/Mesa drivers that export sync_file FDs).
        let (sem_handle_type, sem_handle_kind) = {
            let mut opaque_props = vk::ExternalSemaphoreProperties::default();
            unsafe {
                ctx.instance
                    .get_physical_device_external_semaphore_properties(
                        ctx.physical_device,
                        &vk::PhysicalDeviceExternalSemaphoreInfo::default()
                            .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD),
                        &mut opaque_props,
                    );
            }
            if opaque_props
                .external_semaphore_features
                .contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE)
            {
                (
                    vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD,
                    ExternalSemaphoreKind::OpaqueFd,
                )
            } else {
                let mut sync_props = vk::ExternalSemaphoreProperties::default();
                unsafe {
                    ctx.instance
                        .get_physical_device_external_semaphore_properties(
                            ctx.physical_device,
                            &vk::PhysicalDeviceExternalSemaphoreInfo::default()
                                .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD),
                            &mut sync_props,
                        );
                }
                if sync_props
                    .external_semaphore_features
                    .contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE)
                {
                    (
                        vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD,
                        ExternalSemaphoreKind::SyncFd,
                    )
                } else {
                    return Err(PdfError::Gpu(
                        "device supports neither OPAQUE_FD nor SYNC_FD exportable semaphores"
                            .into(),
                    ));
                }
            }
        };

        let mut export_sem_ci =
            vk::ExportSemaphoreCreateInfo::default().handle_types(sem_handle_type);
        let sem_ci = vk::SemaphoreCreateInfo::default().push_next(&mut export_sem_ci);
        let semaphore = unsafe { ctx.device.create_semaphore(&sem_ci, None) }
            .map_err(|e| PdfError::Gpu(format!("create external semaphore: {e}")))?;

        let job = ring.submit_page(
            mem,
            pipes,
            page,
            atlas,
            blend_path,
            Some((buffer, semaphore)),
        )?;

        let memory_fd = unsafe {
            ext_mem.get_memory_fd(
                &vk::MemoryGetFdInfoKHR::default()
                    .memory(memory)
                    .handle_type(handle_type),
            )
        }
        .map_err(|e| PdfError::Gpu(format!("vkGetMemoryFdKHR failed: {e}")))?;

        let semaphore_fd = unsafe {
            ext_sem.get_semaphore_fd(
                &vk::SemaphoreGetFdInfoKHR::default()
                    .semaphore(semaphore)
                    .handle_type(sem_handle_type),
            )
        }
        .map_err(|e| PdfError::Gpu(format!("vkGetSemaphoreFdKHR failed: {e}")))?;

        let mut mgr = Box::new(ExportManagerCtx {
            ctx: Arc::clone(ctx),
            buffer,
            memory,
            semaphore,
            memory_fd,
            semaphore_fd,
            timeline_val: job.timeline_val,
            shape: [h as i64, w as i64, 4],
            strides: [(w as i64) * 4, 4, 1],
        });
        let shape_ptr = mgr.shape.as_mut_ptr();
        let strides_ptr = mgr.strides.as_mut_ptr();
        let mgr_ptr = Box::into_raw(mgr) as *mut c_void;

        let managed = Box::new(DLManagedTensor {
            dl_tensor: DLTensor {
                data: (memory_fd as isize) as *mut c_void,
                device: DLDevice {
                    device_type: K_DL_VULKAN,
                    device_id: 0,
                },
                ndim: 3,
                dtype: DLDataType {
                    code: K_DL_UINT,
                    bits: 8,
                    lanes: 1,
                },
                shape: shape_ptr,
                strides: strides_ptr,
                byte_offset: 0,
            },
            manager_ctx: mgr_ptr,
            deleter: Some(dlpack_deleter),
        });

        Ok(VulkanDlpackExport {
            tensor: Box::into_raw(managed),
            memory_fd,
            semaphore_fd,
            allocation_size: reqs.size,
            row_pitch_bytes,
            handle_kind,
            sem_handle_kind,
            width: w,
            height: h,
            stats: job.stats,
        })
    }
}
