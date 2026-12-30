//! Draw coalescing & Hybrid ROP-First Dynamic Rendering command recorder supporting all
//! three negotiated tiers (`TileLocalReadRoaa`, `FragmentShaderInterlock`, `HybridComputeFallback`)
//! with strict Vulkan 1.3 `Synchronization2` barriers and zero `VkRenderPass`/`VkFramebuffer` objects.

use ash::vk;
use half::f16;
use pedefeitor_core::{DrawBreakCounts, PdfBlendMode, PdfError, PrimKind, Result, prim_flags};
use pedefeitor_transduce::TransducedPage;

use crate::context::{BlendPath, VulkanContext};
use crate::memory::{
    AllocatedImage, CLIP_LEVELS_PER_RING, CLIP_SLOTS_BASE, PLS_LAYERS_PER_SLOT,
    RW_TARGETS_PER_SLOT, VulkanMemory, WHITE_TEXTURE_SLOT, color_subresource_range,
};
use crate::pipelines::{PushConstants, ResolvePushConstants, VulkanPipelines, pack_render_flags};

/// Telemetry returned by each Vulkan page render (including hardware GPU clock timestamps
/// and draw-coalescing break counters).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct VulkanRenderStats {
    pub total_instances: u32,
    pub vk_cmd_draws: u32,
    pub compute_resolve_dispatches: u32,
    pub clip_mask_passes: u32,
    pub descriptor_updates: u32,
    pub rop_fast_path_instances: u32,
    pub programmable_blend_instances: u32,
    pub offscreen_group_spills: u32,
    pub draw_break_reasons: DrawBreakCounts,
    pub gpu_encode_submit_ns: u64,
    pub gpu_hw_exec_ns: Option<u64>,
    pub gpu_slab_bytes_used: usize,
    pub active_blend_path: BlendPath,
    pub used_shader_f16: bool,
}

impl Default for VulkanRenderStats {
    fn default() -> Self {
        Self {
            total_instances: 0,
            vk_cmd_draws: 0,
            compute_resolve_dispatches: 0,
            clip_mask_passes: 0,
            descriptor_updates: 0,
            rop_fast_path_instances: 0,
            programmable_blend_instances: 0,
            offscreen_group_spills: 0,
            draw_break_reasons: DrawBreakCounts::default(),
            gpu_encode_submit_ns: 0,
            gpu_hw_exec_ns: None,
            gpu_slab_bytes_used: 0,
            active_blend_path: BlendPath::HybridComputeFallback,
            used_shader_f16: false,
        }
    }
}

/// Per-ring-slot GPU render targets (`root`, `grp1/grp2/masks` PLS/ROAA images, `R8` clip masks,
/// and `HybridComputeFallback` resolve scratch layers). Resized lazily on dimension changes so
/// steady-state rendering performs **0 descriptor set updates**!
pub struct SlotTargets {
    pub ring_slot: u32,
    pub width: u32,
    pub height: u32,

    pub root: AllocatedImage,
    /// `RGBA16F` on-chip tile / PLS layers: `[0]=grp1, [1]=grp2, [2]=masks`.
    pub pls_layers: [AllocatedImage; 3],
    /// `R8_UNORM` clip mask stack (`4` nested levels) bound into `u_textures[1 + ring_slot*4 ..]`.
    pub clip_r8: [AllocatedImage; CLIP_LEVELS_PER_RING as usize],

    /// `RGBA8` scratch layers for `HybridComputeFallback` & `group_depth > 2` overflow:
    /// `[0]=resolve_dst_copy`, `[1]=resolve_src_layer`, `[2..=6]=group_layers[0..5]`.
    pub resolve_dst_copy: AllocatedImage,
    pub resolve_src_layer: AllocatedImage,
    pub group_layers: [AllocatedImage; 5],

    /// Pre-allocated `set = 1` descriptor pool + set for `TileLocalReadRoaa` `subpassInput`s
    /// (written ONCE on slot creation/resize -> 0 updates during command recording!).
    pub roaa_ds_pool: Option<vk::DescriptorPool>,
    pub roaa_set1: Option<vk::DescriptorSet>,
}

impl SlotTargets {
    pub fn create(
        ctx: &VulkanContext,
        mem: &mut VulkanMemory,
        pipes: &VulkanPipelines,
        ring_slot: u32,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let w = width.max(1);
        let h = height.max(1);

        let root_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::INPUT_ATTACHMENT
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::SAMPLED;
        let root = mem.create_optimal_image(
            &format!("pedefeitor_slot{ring_slot}_root"),
            w,
            h,
            vk::Format::R8G8B8A8_UNORM,
            root_usage,
        )?;

        let pls_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::INPUT_ATTACHMENT
            | vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::TRANSFER_DST;
        let pls_layers = [
            mem.create_optimal_image(
                &format!("pedefeitor_slot{ring_slot}_pls_grp1"),
                w,
                h,
                vk::Format::R16G16B16A16_SFLOAT,
                pls_usage,
            )?,
            mem.create_optimal_image(
                &format!("pedefeitor_slot{ring_slot}_pls_grp2"),
                w,
                h,
                vk::Format::R16G16B16A16_SFLOAT,
                pls_usage,
            )?,
            mem.create_optimal_image(
                &format!("pedefeitor_slot{ring_slot}_pls_masks"),
                w,
                h,
                vk::Format::R16G16B16A16_SFLOAT,
                pls_usage,
            )?,
        ];

        let clip_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED;
        let clip_r8 = [
            mem.create_optimal_image(
                &format!("pedefeitor_slot{ring_slot}_clip0"),
                w,
                h,
                vk::Format::R8_UNORM,
                clip_usage,
            )?,
            mem.create_optimal_image(
                &format!("pedefeitor_slot{ring_slot}_clip1"),
                w,
                h,
                vk::Format::R8_UNORM,
                clip_usage,
            )?,
            mem.create_optimal_image(
                &format!("pedefeitor_slot{ring_slot}_clip2"),
                w,
                h,
                vk::Format::R8_UNORM,
                clip_usage,
            )?,
            mem.create_optimal_image(
                &format!("pedefeitor_slot{ring_slot}_clip3"),
                w,
                h,
                vk::Format::R8_UNORM,
                clip_usage,
            )?,
        ];

        let rw_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::SAMPLED;
        let resolve_dst_copy = mem.create_optimal_image(
            &format!("pedefeitor_slot{ring_slot}_resolve_dst"),
            w,
            h,
            vk::Format::R8G8B8A8_UNORM,
            rw_usage,
        )?;
        let resolve_src_layer = mem.create_optimal_image(
            &format!("pedefeitor_slot{ring_slot}_resolve_src"),
            w,
            h,
            vk::Format::R8G8B8A8_UNORM,
            rw_usage,
        )?;
        let group_layers = [
            mem.create_optimal_image(
                &format!("pedefeitor_slot{ring_slot}_grp0"),
                w,
                h,
                vk::Format::R8G8B8A8_UNORM,
                rw_usage,
            )?,
            mem.create_optimal_image(
                &format!("pedefeitor_slot{ring_slot}_grp1"),
                w,
                h,
                vk::Format::R8G8B8A8_UNORM,
                rw_usage,
            )?,
            mem.create_optimal_image(
                &format!("pedefeitor_slot{ring_slot}_grp2"),
                w,
                h,
                vk::Format::R8G8B8A8_UNORM,
                rw_usage,
            )?,
            mem.create_optimal_image(
                &format!("pedefeitor_slot{ring_slot}_grp3"),
                w,
                h,
                vk::Format::R8G8B8A8_UNORM,
                rw_usage,
            )?,
            mem.create_optimal_image(
                &format!("pedefeitor_slot{ring_slot}_grp4"),
                w,
                h,
                vk::Format::R8G8B8A8_UNORM,
                rw_usage,
            )?,
        ];

        // Wire persistent `set = 0` slots ONCE on target creation/resize (ZERO updates per draw!):
        let clip_base = CLIP_SLOTS_BASE + ring_slot * CLIP_LEVELS_PER_RING;
        for (i, c) in clip_r8.iter().enumerate() {
            mem.write_bindless_sampled_image(
                0,
                clip_base + i as u32,
                c.view,
                mem.bindless.nearest_sampler,
            );
        }

        let pls_base = ring_slot * PLS_LAYERS_PER_SLOT;
        for (i, p) in pls_layers.iter().enumerate() {
            mem.write_bindless_storage_image(2, pls_base + i as u32, p.view);
        }

        let rw_base = ring_slot * RW_TARGETS_PER_SLOT;
        mem.write_bindless_storage_image(3, rw_base, root.view);
        mem.write_bindless_storage_image(3, rw_base + 1, resolve_dst_copy.view);
        mem.write_bindless_storage_image(3, rw_base + 2, resolve_src_layer.view);
        for (i, g) in group_layers.iter().enumerate() {
            mem.write_bindless_storage_image(3, rw_base + 3 + i as u32, g.view);
        }

        // Pre-allocate static `set = 1` input attachment set for `TileLocalReadRoaa`
        let (roaa_ds_pool, roaa_set1) = if let Some(set1_layout) = pipes.roaa_set1_layout {
            let pool_sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::INPUT_ATTACHMENT)
                .descriptor_count(4)];
            let dp = unsafe {
                ctx.device.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&pool_sizes),
                    None,
                )
            }
            .map_err(|e| PdfError::Gpu(format!("create roaa set1 pool: {e}")))?;
            let layouts = [set1_layout];
            let ds = unsafe {
                ctx.device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(dp)
                        .set_layouts(&layouts),
                )
            }
            .map_err(|e| PdfError::Gpu(format!("allocate roaa set1: {e}")))?[0];

            let views = [
                root.view,
                pls_layers[0].view,
                pls_layers[1].view,
                pls_layers[2].view,
            ];
            let img_infos: [vk::DescriptorImageInfo; 4] = core::array::from_fn(|i| {
                vk::DescriptorImageInfo::default()
                    .image_view(views[i])
                    .image_layout(vk::ImageLayout::RENDERING_LOCAL_READ_KHR)
            });
            let writes: [vk::WriteDescriptorSet<'_>; 4] = core::array::from_fn(|i| {
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::INPUT_ATTACHMENT)
                    .image_info(std::slice::from_ref(&img_infos[i]))
            });
            unsafe { ctx.device.update_descriptor_sets(&writes, &[]) };
            (Some(dp), Some(ds))
        } else {
            (None, None)
        };

        Ok(Self {
            ring_slot,
            width: w,
            height: h,
            root,
            pls_layers,
            clip_r8,
            resolve_dst_copy,
            resolve_src_layer,
            group_layers,
            roaa_ds_pool,
            roaa_set1,
        })
    }

    pub fn destroy(self, device: &ash::Device, allocator: &mut gpu_allocator::vulkan::Allocator) {
        if let Some(dp) = self.roaa_ds_pool {
            unsafe { device.destroy_descriptor_pool(dp, None) };
        }
        self.root.destroy(device, allocator);
        for p in self.pls_layers {
            p.destroy(device, allocator);
        }
        for c in self.clip_r8 {
            c.destroy(device, allocator);
        }
        self.resolve_dst_copy.destroy(device, allocator);
        self.resolve_src_layer.destroy(device, allocator);
        for g in self.group_layers {
            g.destroy(device, allocator);
        }
    }

    #[inline]
    pub fn clip_bindless_slot(&self, depth_idx: usize) -> u32 {
        CLIP_SLOTS_BASE + self.ring_slot * CLIP_LEVELS_PER_RING + (depth_idx as u32)
    }

    #[inline]
    pub fn rw_root_slot(&self) -> u32 {
        self.ring_slot * RW_TARGETS_PER_SLOT
    }

    #[inline]
    pub fn rw_dst_copy_slot(&self) -> u32 {
        self.ring_slot * RW_TARGETS_PER_SLOT + 1
    }

    #[inline]
    pub fn rw_src_layer_slot(&self) -> u32 {
        self.ring_slot * RW_TARGETS_PER_SLOT + 2
    }

    #[inline]
    pub fn rw_group_slot(&self, group_idx: usize) -> u32 {
        self.ring_slot * RW_TARGETS_PER_SLOT + 3 + (group_idx.min(4) as u32)
    }
}

/// GPU device addresses uploaded for a single page render.
#[derive(Copy, Clone)]
pub struct FrameBdas {
    pub instances_bda: u64,
    pub transforms_bda: u64,
    pub curves_bda: u64,
    pub bands_bda: u64,
    pub paints_bda: u64,
}

/// Record the complete page rendering command stream into `cmd` using Dynamic Rendering +
/// `Synchronization2`, leaving `targets.root` in `vk::ImageLayout::TRANSFER_SRC_OPTIMAL` ready
/// for host staging copy or swapchain blit!
#[allow(clippy::too_many_arguments)]
#[profiling::function]
pub fn record_page_render(
    ctx: &VulkanContext,
    pipes: &VulkanPipelines,
    set0: vk::DescriptorSet,
    targets: &SlotTargets,
    page: &TransducedPage,
    bdas: FrameBdas,
    blend_path: BlendPath,
    cmd: vk::CommandBuffer,
    descriptor_updates: u32,
) -> VulkanRenderStats {
    let device = &ctx.device;
    let w = targets.width;
    let h = targets.height;

    let mut stats = VulkanRenderStats {
        total_instances: page.instances.len() as u32,
        vk_cmd_draws: 0,
        compute_resolve_dispatches: 0,
        clip_mask_passes: 0,
        descriptor_updates,
        rop_fast_path_instances: 0,
        programmable_blend_instances: 0,
        offscreen_group_spills: 0,
        draw_break_reasons: DrawBreakCounts::default(),
        gpu_encode_submit_ns: 0,
        gpu_hw_exec_ns: None,
        gpu_slab_bytes_used: 0,
        active_blend_path: blend_path,
        used_shader_f16: ctx.use_shader_f16,
    };

    let base_pc = PushConstants {
        instances_bda: bdas.instances_bda,
        transforms_bda: bdas.transforms_bda,
        curves_bda: bdas.curves_bda,
        bands_bda: bdas.bands_bda,
        paints_bda: bdas.paints_bda,
        inv_viewport_px: [2.0 / (w as f32), 2.0 / (h as f32)],
        tile_origin_px: [0.0, 0.0],
        base_instance: 0,
        render_flags: 0,
    };

    // Bind persistent `set = 0` ONCE for graphics and compute!
    unsafe {
        device.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::GRAPHICS,
            pipes.main_layout,
            0,
            &[set0],
            &[],
        );
        device.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            pipes.main_layout,
            0,
            &[set0],
            &[],
        );
    }

    let bg = page.viewport.bg_rgba8.to_le_bytes();
    let clear_bg = vk::ClearValue {
        color: vk::ClearColorValue {
            float32: [
                bg[0] as f32 / 255.0,
                bg[1] as f32 / 255.0,
                bg[2] as f32 / 255.0,
                bg[3] as f32 / 255.0,
            ],
        },
    };

    // Transition `root`: UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL and clear to page background.
    barrier_image(
        device,
        cmd,
        targets.root.image,
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::PipelineStageFlags2::TOP_OF_PIPE,
        vk::AccessFlags2::NONE,
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
    );

    let insts = page.instances.as_slice();
    if insts.is_empty() {
        begin_single_color_rendering(device, cmd, targets.root.view, w, h, Some(clear_bg));
        unsafe { device.cmd_end_rendering(cmd) };
        barrier_image(
            device,
            cmd,
            targets.root.image,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_READ,
        );
        return stats;
    }

    // Track whether `root` still needs its initial clear (so the very first ROP pass can fuse
    // LOAD_OP_CLEAR with the first draw call = zero wasted clear pass!).
    let mut root_cleared = false;
    let mut root_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
    let mut clip_depth: usize = 0;

    // For `HybridComputeFallback` / deep group overflow:
    let mut active_group_slot: usize = 0;
    let mut group_layouts = [vk::ImageLayout::UNDEFINED; 5];
    let mut dst_copy_layout = vk::ImageLayout::UNDEFINED;
    let mut src_layer_layout = vk::ImageLayout::UNDEFINED;

    // Check if the entire page has `max_concurrent_group_depth <= 2 && max_clip_depth <= 2`
    // for on-chip ROAA / FSI programmable complex scopes.
    let can_use_roaa = blend_path == BlendPath::TileLocalReadRoaa
        && pipes.pso_roaa_programmable.is_some()
        && targets.roaa_set1.is_some()
        && page.max_concurrent_group_depth <= 2;
    let can_use_fsi = blend_path == BlendPath::FragmentShaderInterlock
        && pipes.pso_fsi_programmable.is_some()
        && page.max_concurrent_group_depth <= 2;

    let mut i = 0usize;
    while i < insts.len() {
        let inst = insts[i];
        let Some(kind) = inst.kind() else {
            i += 1;
            continue;
        };

        // -------------------------------------------------------------------
        // 1. FAST PATH: Fixed-Function Hardware ROP Pipeline (`Normal`, `Multiply`, `Screen`)
        //    at `active_group_slot == 0` — coalesces ALL contiguous primitives (including
        //    multiple bindless images!) into ONE `vkCmdDraw(4, run_len, 0, run_start)`!
        // -------------------------------------------------------------------
        let is_renderable = matches!(
            kind,
            PrimKind::SdfRect
                | PrimKind::SdfLineCapsule
                | PrimKind::SlugShape
                | PrimKind::ImageQuad
                | PrimKind::ShadingQuad
        );
        let blend = inst.blend_mode();
        let rop_eligible = is_renderable
            && active_group_slot == 0
            && (inst.slot() == 0)
            && matches!(
                blend,
                PdfBlendMode::Normal | PdfBlendMode::Multiply | PdfBlendMode::Screen
            );

        if rop_eligible {
            let run_start = i;
            let mut run_end = i;
            while run_end < insts.len() {
                let c = insts[run_end];
                let Some(ck) = c.kind() else {
                    break;
                };
                if !matches!(
                    ck,
                    PrimKind::SdfRect
                        | PrimKind::SdfLineCapsule
                        | PrimKind::SlugShape
                        | PrimKind::ImageQuad
                        | PrimKind::ShadingQuad
                ) {
                    break;
                }
                if c.blend_mode() != blend || c.slot() != 0 {
                    break;
                }
                run_end += 1;
            }

            if root_layout != vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL {
                transition_root_to_color_attachment(device, cmd, targets.root.image, root_layout);
                root_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
            }

            let clear_opt = if !root_cleared {
                root_cleared = true;
                Some(clear_bg)
            } else {
                None
            };

            let pso = match blend {
                PdfBlendMode::Multiply => pipes.pso_rop_multiply,
                PdfBlendMode::Screen => pipes.pso_rop_screen,
                _ => pipes.pso_rop_srcover,
            };
            let clip_tex = if clip_depth == 0 {
                WHITE_TEXTURE_SLOT
            } else {
                targets.clip_bindless_slot((clip_depth - 1).min(CLIP_LEVELS_PER_RING as usize - 1))
            };
            let mut pc = base_pc;
            pc.render_flags = pack_render_flags(clip_tex, targets.ring_slot, 0, false);

            begin_single_color_rendering(device, cmd, targets.root.view, w, h, clear_opt);
            set_viewport_scissor(device, cmd, w, h, [0, 0, w, h]);
            unsafe {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pso);
                device.cmd_push_constants(
                    cmd,
                    pipes.main_layout,
                    vk::ShaderStageFlags::VERTEX
                        | vk::ShaderStageFlags::FRAGMENT
                        | vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc),
                );
                device.cmd_draw(cmd, 4, (run_end - run_start) as u32, 0, run_start as u32);
            }
            unsafe { device.cmd_end_rendering(cmd) };
            stats.vk_cmd_draws += 1;
            stats.rop_fast_path_instances += (run_end - run_start) as u32;
            if run_end < insts.len() {
                match insts[run_end].kind() {
                    Some(PrimKind::ClipPush) => stats.draw_break_reasons.clip_mask_push += 1,
                    Some(PrimKind::GroupPush) => stats.draw_break_reasons.group_push += 1,
                    Some(PrimKind::ClipPop | PrimKind::GroupPop) => {}
                    _ => stats.draw_break_reasons.blend_change += 1,
                }
            }
            i = run_end;
            continue;
        }

        // -------------------------------------------------------------------
        // 2. Top-Level `ClipPush` / `ClipPop` (outside groups -> fast `R8_UNORM` bindless mask)
        // -------------------------------------------------------------------
        if active_group_slot == 0 && kind == PrimKind::ClipPush {
            let level = clip_depth.min(CLIP_LEVELS_PER_RING as usize - 1);
            let parent_slot = if clip_depth == 0 {
                WHITE_TEXTURE_SLOT
            } else {
                targets.clip_bindless_slot((clip_depth - 1).min(CLIP_LEVELS_PER_RING as usize - 1))
            };
            let child_img = &targets.clip_r8[level];
            barrier_image(
                device,
                cmd,
                child_img.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            );
            let clear_zero = vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
            };
            let mut pc = base_pc;
            pc.render_flags = pack_render_flags(parent_slot, targets.ring_slot, 0, false);

            begin_single_color_rendering(device, cmd, child_img.view, w, h, Some(clear_zero));
            set_viewport_scissor(device, cmd, w, h, [0, 0, w, h]);
            unsafe {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipes.pso_clip_r8);
                device.cmd_push_constants(
                    cmd,
                    pipes.main_layout,
                    vk::ShaderStageFlags::VERTEX
                        | vk::ShaderStageFlags::FRAGMENT
                        | vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc),
                );
                device.cmd_draw(cmd, 4, 1, 0, i as u32);
                device.cmd_end_rendering(cmd);
            }
            barrier_image(
                device,
                cmd,
                child_img.image,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
            clip_depth += 1;
            stats.clip_mask_passes += 1;
            i += 1;
            continue;
        }
        if active_group_slot == 0 && kind == PrimKind::ClipPop {
            clip_depth = clip_depth.saturating_sub(1);
            i += 1;
            continue;
        }

        // Ensure `root` is cleared before any complex scope reads from `root`!
        if !root_cleared {
            if root_layout != vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL {
                transition_root_to_color_attachment(device, cmd, targets.root.image, root_layout);
                root_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
            }
            begin_single_color_rendering(device, cmd, targets.root.view, w, h, Some(clear_bg));
            unsafe { device.cmd_end_rendering(cmd) };
            root_cleared = true;
        }

        // -------------------------------------------------------------------
        // 3. Complex PDF 1.4 Scope (`GroupPush..GroupPop`, non-separable blend, `/SMask`)
        //    Determine scope end `scope_end` when starting at `active_group_slot == 0`
        //    so `ROAA` or `FSI` can execute the ENTIRE nested group in ONE scope!
        // -------------------------------------------------------------------
        if active_group_slot == 0 && (can_use_roaa || can_use_fsi) {
            let (scope_end, max_local_clips, scope_bbox) = find_complex_scope(page, insts, i, w, h);
            if max_local_clips <= 2 {
                let outer_clip_slot = if clip_depth == 0 {
                    WHITE_TEXTURE_SLOT
                } else {
                    targets
                        .clip_bindless_slot((clip_depth - 1).min(CLIP_LEVELS_PER_RING as usize - 1))
                };

                if can_use_roaa {
                    record_roaa_scope(
                        device,
                        cmd,
                        pipes,
                        set0,
                        targets,
                        insts,
                        i,
                        scope_end,
                        outer_clip_slot,
                        scope_bbox,
                        base_pc,
                        w,
                        h,
                        &mut root_layout,
                        &mut stats,
                    );
                    i = scope_end;
                    continue;
                } else if can_use_fsi {
                    record_fsi_scope(
                        device,
                        cmd,
                        pipes,
                        targets,
                        insts,
                        i,
                        scope_end,
                        outer_clip_slot,
                        scope_bbox,
                        base_pc,
                        w,
                        h,
                        &mut root_layout,
                        &mut stats,
                    );
                    i = scope_end;
                    continue;
                }
            }
        }

        // -------------------------------------------------------------------
        // 4. `BlendPath::HybridComputeFallback` (and deep `group_depth > 2` overflow)
        // -------------------------------------------------------------------
        if root_layout != vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL {
            transition_root_to_color_attachment(device, cmd, targets.root.image, root_layout);
            root_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
        }
        i = record_hybrid_compute_step(
            device,
            cmd,
            pipes,
            targets,
            page,
            insts,
            i,
            base_pc,
            w,
            h,
            &mut clip_depth,
            &mut active_group_slot,
            &mut root_layout,
            &mut group_layouts,
            &mut dst_copy_layout,
            &mut src_layer_layout,
            &mut stats,
        );
    }

    // Ensure `root` is cleared if loop skipped everything
    if !root_cleared {
        begin_single_color_rendering(device, cmd, targets.root.view, w, h, Some(clear_bg));
        unsafe { device.cmd_end_rendering(cmd) };
    }

    // Final barrier: transition `root` -> `TRANSFER_SRC_OPTIMAL` for staging copy / blit.
    let (src_stage, src_access) = match root_layout {
        vk::ImageLayout::GENERAL => (
            vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        ),
        vk::ImageLayout::RENDERING_LOCAL_READ_KHR => (
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        ),
        _ => (
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        ),
    };
    barrier_image(
        device,
        cmd,
        targets.root.image,
        root_layout,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        src_stage,
        src_access,
        vk::PipelineStageFlags2::COPY,
        vk::AccessFlags2::TRANSFER_READ,
    );

    stats
}

/// Find the end index, max nested clip depth, and union bbox of a complex PDF 1.4 scope starting at `start`.
fn find_complex_scope(
    page: &TransducedPage,
    insts: &[pedefeitor_core::PrimitiveInstance],
    start: usize,
    w: u32,
    h: u32,
) -> (usize, usize, [u32; 4]) {
    let mut i = start;
    let mut grp_depth = 0i32;
    let mut clip_depth = 0i32;
    let mut max_clip = 0usize;
    let mut union_bbox = [w, h, 0u32, 0u32];
    let mut has_clip = false;

    while i < insts.len() {
        let inst = insts[i];
        let Some(kind) = inst.kind() else {
            i += 1;
            continue;
        };
        let b = decode_bbox_px(page, inst.bbox_q12_4, w, h);
        if b[2] > b[0] && b[3] > b[1] {
            union_bbox[0] = union_bbox[0].min(b[0]);
            union_bbox[1] = union_bbox[1].min(b[1]);
            union_bbox[2] = union_bbox[2].max(b[2]);
            union_bbox[3] = union_bbox[3].max(b[3]);
        }
        match kind {
            PrimKind::GroupPush => grp_depth += 1,
            PrimKind::GroupPop => {
                grp_depth -= 1;
                i += 1;
                if grp_depth <= 0 {
                    break;
                }
                continue;
            }
            PrimKind::ClipPush => {
                clip_depth += 1;
                max_clip = max_clip.max(clip_depth as usize);
                has_clip = true;
            }
            PrimKind::ClipPop => {
                clip_depth = (clip_depth - 1).max(0);
            }
            _ => {
                if grp_depth == 0 {
                    // Single non-separable primitive outside any group: coalesce contiguous
                    // complex primitives at depth 0!
                    let bm = inst.blend_mode();
                    let is_complex = !matches!(
                        bm,
                        PdfBlendMode::Normal | PdfBlendMode::Multiply | PdfBlendMode::Screen
                    );
                    if !is_complex {
                        break;
                    }
                }
            }
        }
        i += 1;
    }

    if has_clip || union_bbox[2] <= union_bbox[0] || union_bbox[3] <= union_bbox[1] {
        union_bbox = [0, 0, w, h];
    }
    (i.max(start + 1), max_clip, union_bbox)
}

/// Execute a complex PDF 1.4 scope in a **SINGLE** `vkCmdBeginRendering` pass using
/// `VK_KHR_dynamic_rendering_local_read` + `VK_EXT_rasterization_order_attachment_access`!
#[allow(clippy::too_many_arguments)]
fn record_roaa_scope(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    pipes: &VulkanPipelines,
    set0: vk::DescriptorSet,
    targets: &SlotTargets,
    insts: &[pedefeitor_core::PrimitiveInstance],
    start: usize,
    end: usize,
    outer_clip_slot: u32,
    scope_bbox: [u32; 4],
    base_pc: PushConstants,
    w: u32,
    h: u32,
    root_layout: &mut vk::ImageLayout,
    stats: &mut VulkanRenderStats,
) {
    let pso = pipes.pso_roaa_programmable.unwrap();
    let rlayout = pipes.roaa_layout.unwrap();
    let set1 = targets.roaa_set1.unwrap();

    // Transition `root` -> RENDERING_LOCAL_READ_KHR and PLS attachments UNDEFINED -> RENDERING_LOCAL_READ_KHR
    let (src_stage, src_access) = match *root_layout {
        vk::ImageLayout::GENERAL => (
            vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        ),
        _ => (
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        ),
    };
    let pls_src_stage = vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
        | vk::PipelineStageFlags2::FRAGMENT_SHADER
        | vk::PipelineStageFlags2::CLEAR;
    let pls_src_access = vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
        | vk::AccessFlags2::SHADER_STORAGE_WRITE
        | vk::AccessFlags2::TRANSFER_WRITE;
    let barriers = [
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(
                vk::PipelineStageFlags2::FRAGMENT_SHADER
                    | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            )
            .dst_access_mask(
                vk::AccessFlags2::INPUT_ATTACHMENT_READ
                    | vk::AccessFlags2::COLOR_ATTACHMENT_READ
                    | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            )
            .old_layout(*root_layout)
            .new_layout(vk::ImageLayout::RENDERING_LOCAL_READ_KHR)
            .image(targets.root.image)
            .subresource_range(color_subresource_range()),
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(pls_src_stage)
            .src_access_mask(pls_src_access)
            .dst_stage_mask(
                vk::PipelineStageFlags2::FRAGMENT_SHADER
                    | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            )
            .dst_access_mask(
                vk::AccessFlags2::INPUT_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            )
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::RENDERING_LOCAL_READ_KHR)
            .image(targets.pls_layers[0].image)
            .subresource_range(color_subresource_range()),
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(pls_src_stage)
            .src_access_mask(pls_src_access)
            .dst_stage_mask(
                vk::PipelineStageFlags2::FRAGMENT_SHADER
                    | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            )
            .dst_access_mask(
                vk::AccessFlags2::INPUT_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            )
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::RENDERING_LOCAL_READ_KHR)
            .image(targets.pls_layers[1].image)
            .subresource_range(color_subresource_range()),
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(pls_src_stage)
            .src_access_mask(pls_src_access)
            .dst_stage_mask(
                vk::PipelineStageFlags2::FRAGMENT_SHADER
                    | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            )
            .dst_access_mask(
                vk::AccessFlags2::INPUT_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            )
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::RENDERING_LOCAL_READ_KHR)
            .image(targets.pls_layers[2].image)
            .subresource_range(color_subresource_range()),
    ];
    let dep = vk::DependencyInfo::default().image_memory_barriers(&barriers);
    unsafe { device.cmd_pipeline_barrier2(cmd, &dep) };
    *root_layout = vk::ImageLayout::RENDERING_LOCAL_READ_KHR;

    let clear_zero = vk::ClearValue {
        color: vk::ClearColorValue {
            float32: [0.0, 0.0, 0.0, 0.0],
        },
    };
    let clear_ones = vk::ClearValue {
        color: vk::ClearColorValue {
            float32: [1.0, 1.0, 1.0, 1.0],
        },
    };

    let color_atts = [
        vk::RenderingAttachmentInfo::default()
            .image_view(targets.root.view)
            .image_layout(vk::ImageLayout::RENDERING_LOCAL_READ_KHR)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE),
        vk::RenderingAttachmentInfo::default()
            .image_view(targets.pls_layers[0].view)
            .image_layout(vk::ImageLayout::RENDERING_LOCAL_READ_KHR)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .clear_value(clear_zero),
        vk::RenderingAttachmentInfo::default()
            .image_view(targets.pls_layers[1].view)
            .image_layout(vk::ImageLayout::RENDERING_LOCAL_READ_KHR)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .clear_value(clear_zero),
        vk::RenderingAttachmentInfo::default()
            .image_view(targets.pls_layers[2].view)
            .image_layout(vk::ImageLayout::RENDERING_LOCAL_READ_KHR)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .clear_value(clear_ones),
    ];

    let rx0 = scope_bbox[0].min(w.saturating_sub(1));
    let ry0 = scope_bbox[1].min(h.saturating_sub(1));
    let rw = scope_bbox[2].saturating_sub(rx0).max(1).min(w - rx0);
    let rh = scope_bbox[3].saturating_sub(ry0).max(1).min(h - ry0);
    let tight_scissor = [rx0, ry0, rx0 + rw, ry0 + rh];

    let render_info = vk::RenderingInfo::default()
        .render_area(vk::Rect2D {
            offset: vk::Offset2D {
                x: rx0 as i32,
                y: ry0 as i32,
            },
            extent: vk::Extent2D {
                width: rw,
                height: rh,
            },
        })
        .layer_count(1)
        .color_attachments(&color_atts);

    unsafe {
        device.cmd_begin_rendering(cmd, &render_info);
        set_viewport_scissor(device, cmd, w, h, tight_scissor);
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pso);
        device.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::GRAPHICS,
            rlayout,
            0,
            &[set0, set1],
            &[],
        );
    }

    // Track `active_slot` across `GroupPush`/`GroupPop` and coalesce consecutive same-slot runs!
    let mut active_slot = 0u32;
    let mut k = start;
    while k < end {
        let cur = insts[k];
        let Some(kind) = cur.kind() else {
            k += 1;
            continue;
        };
        let is_state = matches!(
            kind,
            PrimKind::GroupPush | PrimKind::GroupPop | PrimKind::ClipPush | PrimKind::ClipPop
        );
        let run_start = k;
        let run_end = if is_state {
            k + 1
        } else {
            let mut r = k + 1;
            while r < end {
                if matches!(
                    insts[r].kind(),
                    Some(
                        PrimKind::GroupPush
                            | PrimKind::GroupPop
                            | PrimKind::ClipPush
                            | PrimKind::ClipPop
                    )
                ) {
                    break;
                }
                r += 1;
            }
            r
        };

        let mut pc = base_pc;
        pc.render_flags = pack_render_flags(outer_clip_slot, targets.ring_slot, active_slot, true);
        unsafe {
            device.cmd_push_constants(
                cmd,
                rlayout,
                vk::ShaderStageFlags::VERTEX
                    | vk::ShaderStageFlags::FRAGMENT
                    | vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&pc),
            );
            device.cmd_draw(cmd, 4, (run_end - run_start) as u32, 0, run_start as u32);
        }
        stats.vk_cmd_draws += 1;
        if !is_state {
            stats.programmable_blend_instances += (run_end - run_start) as u32;
        }

        match kind {
            PrimKind::GroupPush => {
                stats.draw_break_reasons.group_push += 1;
                active_slot = (cur.slot() as u32).clamp(1, 2);
            }
            PrimKind::GroupPop => active_slot = cur.payload_a.min(2),
            PrimKind::ClipPush => stats.draw_break_reasons.clip_mask_push += 1,
            _ => {}
        }
        k = run_end;
    }

    unsafe {
        device.cmd_end_rendering(cmd);
        // Re-bind `set = 0` under `main_layout` (compatible set 0, ensures clean state for next pass)
        device.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::GRAPHICS,
            pipes.main_layout,
            0,
            &[set0],
            &[],
        );
    }
}

/// Execute a complex PDF 1.4 scope over its tight `scope_bbox` scissor using
/// `VK_EXT_fragment_shader_interlock` (`beginInvocationInterlockARB()`).
#[allow(clippy::too_many_arguments)]
fn record_fsi_scope(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    pipes: &VulkanPipelines,
    targets: &SlotTargets,
    insts: &[pedefeitor_core::PrimitiveInstance],
    start: usize,
    end: usize,
    outer_clip_slot: u32,
    scope_bbox: [u32; 4],
    base_pc: PushConstants,
    w: u32,
    h: u32,
    root_layout: &mut vk::ImageLayout,
    stats: &mut VulkanRenderStats,
) {
    let pso = pipes.pso_fsi_programmable.unwrap();

    // Clear PLS scratch layers (`grp1=0, grp2=0, masks=(1,1,1,1)`) via `cmd_clear_color_image`
    let pls_src_stage = vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
        | vk::PipelineStageFlags2::FRAGMENT_SHADER
        | vk::PipelineStageFlags2::CLEAR;
    let pls_src_access = vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
        | vk::AccessFlags2::SHADER_STORAGE_WRITE
        | vk::AccessFlags2::TRANSFER_WRITE;
    let pre_pls = [
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(pls_src_stage)
            .src_access_mask(pls_src_access)
            .dst_stage_mask(vk::PipelineStageFlags2::CLEAR)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(targets.pls_layers[0].image)
            .subresource_range(color_subresource_range()),
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(pls_src_stage)
            .src_access_mask(pls_src_access)
            .dst_stage_mask(vk::PipelineStageFlags2::CLEAR)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(targets.pls_layers[1].image)
            .subresource_range(color_subresource_range()),
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(pls_src_stage)
            .src_access_mask(pls_src_access)
            .dst_stage_mask(vk::PipelineStageFlags2::CLEAR)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(targets.pls_layers[2].image)
            .subresource_range(color_subresource_range()),
    ];
    unsafe {
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&pre_pls),
        );
        let zero = vk::ClearColorValue {
            float32: [0.0, 0.0, 0.0, 0.0],
        };
        let ones = vk::ClearColorValue {
            float32: [1.0, 1.0, 1.0, 1.0],
        };
        let range = [color_subresource_range()];
        device.cmd_clear_color_image(
            cmd,
            targets.pls_layers[0].image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &zero,
            &range,
        );
        device.cmd_clear_color_image(
            cmd,
            targets.pls_layers[1].image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &zero,
            &range,
        );
        device.cmd_clear_color_image(
            cmd,
            targets.pls_layers[2].image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &ones,
            &range,
        );
    }

    // Transition `root` + `pls_layers[0..3]` -> `GENERAL` for coherent `imageLoad`/`imageStore`
    let (src_stage, src_access) = match *root_layout {
        vk::ImageLayout::GENERAL => (
            vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        ),
        _ => (
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        ),
    };
    let to_general = [
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
            .dst_access_mask(
                vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
            )
            .old_layout(*root_layout)
            .new_layout(vk::ImageLayout::GENERAL)
            .image(targets.root.image)
            .subresource_range(color_subresource_range()),
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::CLEAR)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
            .dst_access_mask(
                vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
            )
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .image(targets.pls_layers[0].image)
            .subresource_range(color_subresource_range()),
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::CLEAR)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
            .dst_access_mask(
                vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
            )
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .image(targets.pls_layers[1].image)
            .subresource_range(color_subresource_range()),
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::CLEAR)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
            .dst_access_mask(
                vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
            )
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .image(targets.pls_layers[2].image)
            .subresource_range(color_subresource_range()),
    ];
    unsafe {
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&to_general),
        );
    }
    *root_layout = vk::ImageLayout::GENERAL;

    // Attachmentless Dynamic Rendering over tight `scope_bbox`!
    let render_info = vk::RenderingInfo::default()
        .render_area(vk::Rect2D {
            offset: vk::Offset2D {
                x: scope_bbox[0] as i32,
                y: scope_bbox[1] as i32,
            },
            extent: vk::Extent2D {
                width: (scope_bbox[2] - scope_bbox[0]).max(1),
                height: (scope_bbox[3] - scope_bbox[1]).max(1),
            },
        })
        .layer_count(1);

    unsafe {
        device.cmd_begin_rendering(cmd, &render_info);
        set_viewport_scissor(device, cmd, w, h, scope_bbox);
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pso);
    }

    let mut active_slot = 0u32;
    let mut k = start;
    while k < end {
        let cur = insts[k];
        let Some(kind) = cur.kind() else {
            k += 1;
            continue;
        };
        let is_state = matches!(
            kind,
            PrimKind::GroupPush | PrimKind::GroupPop | PrimKind::ClipPush | PrimKind::ClipPop
        );
        let run_start = k;
        let run_end = if is_state {
            k + 1
        } else {
            let mut r = k + 1;
            while r < end {
                if matches!(
                    insts[r].kind(),
                    Some(
                        PrimKind::GroupPush
                            | PrimKind::GroupPop
                            | PrimKind::ClipPush
                            | PrimKind::ClipPop
                    )
                ) {
                    break;
                }
                r += 1;
            }
            r
        };

        let mut pc = base_pc;
        pc.render_flags = pack_render_flags(outer_clip_slot, targets.ring_slot, active_slot, true);
        unsafe {
            device.cmd_push_constants(
                cmd,
                pipes.main_layout,
                vk::ShaderStageFlags::VERTEX
                    | vk::ShaderStageFlags::FRAGMENT
                    | vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&pc),
            );
            device.cmd_draw(cmd, 4, (run_end - run_start) as u32, 0, run_start as u32);
        }
        stats.vk_cmd_draws += 1;
        if !is_state {
            stats.programmable_blend_instances += (run_end - run_start) as u32;
        }

        match kind {
            PrimKind::GroupPush => {
                stats.draw_break_reasons.group_push += 1;
                active_slot = (cur.slot() as u32).clamp(1, 2);
            }
            PrimKind::GroupPop => active_slot = cur.payload_a.min(2),
            PrimKind::ClipPush => stats.draw_break_reasons.clip_mask_push += 1,
            _ => {}
        }
        k = run_end;
    }

    unsafe { device.cmd_end_rendering(cmd) };
}

/// Universal Vulkan 1.3 `HybridComputeFallback` step (also used for deep `group_depth > 2`).
#[allow(clippy::too_many_arguments)]
fn record_hybrid_compute_step(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    pipes: &VulkanPipelines,
    targets: &SlotTargets,
    page: &TransducedPage,
    insts: &[pedefeitor_core::PrimitiveInstance],
    i: usize,
    base_pc: PushConstants,
    w: u32,
    h: u32,
    clip_depth: &mut usize,
    active_group_slot: &mut usize,
    root_layout: &mut vk::ImageLayout,
    group_layouts: &mut [vk::ImageLayout; 5],
    dst_copy_layout: &mut vk::ImageLayout,
    src_layer_layout: &mut vk::ImageLayout,
    stats: &mut VulkanRenderStats,
) -> usize {
    let inst = insts[i];
    let Some(kind) = inst.kind() else {
        return i + 1;
    };

    let all_stages = vk::ShaderStageFlags::VERTEX
        | vk::ShaderStageFlags::FRAGMENT
        | vk::ShaderStageFlags::COMPUTE;

    match kind {
        PrimKind::ClipPush => {
            let level = (*clip_depth).min(CLIP_LEVELS_PER_RING as usize - 1);
            let parent_slot = if *clip_depth == 0 {
                WHITE_TEXTURE_SLOT
            } else {
                targets.clip_bindless_slot((*clip_depth - 1).min(CLIP_LEVELS_PER_RING as usize - 1))
            };
            let child_img = &targets.clip_r8[level];
            barrier_image(
                device,
                cmd,
                child_img.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            );
            let clear_zero = vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
            };
            let mut pc = base_pc;
            pc.render_flags = pack_render_flags(parent_slot, targets.ring_slot, 0, false);

            begin_single_color_rendering(device, cmd, child_img.view, w, h, Some(clear_zero));
            set_viewport_scissor(device, cmd, w, h, [0, 0, w, h]);
            unsafe {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipes.pso_clip_r8);
                device.cmd_push_constants(
                    cmd,
                    pipes.main_layout,
                    all_stages,
                    0,
                    bytemuck::bytes_of(&pc),
                );
                device.cmd_draw(cmd, 4, 1, 0, i as u32);
                device.cmd_end_rendering(cmd);
            }
            barrier_image(
                device,
                cmd,
                child_img.image,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            );
            *clip_depth += 1;
            stats.clip_mask_passes += 1;
            i + 1
        }
        PrimKind::ClipPop => {
            *clip_depth = clip_depth.saturating_sub(1);
            i + 1
        }
        PrimKind::GroupPush => {
            stats.draw_break_reasons.group_push += 1;
            stats.offscreen_group_spills += 1;
            let slot = (inst.slot() as usize).clamp(1, 5);
            let gidx = slot - 1;
            let isolated = (inst.flags() & prim_flags::ISOLATED_GROUP) != 0;
            if isolated {
                transition_for_color_attachment(
                    device,
                    cmd,
                    targets.group_layers[gidx].image,
                    vk::ImageLayout::UNDEFINED,
                );
                let clear_zero = vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.0, 0.0, 0.0, 0.0],
                    },
                };
                begin_single_color_rendering(
                    device,
                    cmd,
                    targets.group_layers[gidx].view,
                    w,
                    h,
                    Some(clear_zero),
                );
                unsafe { device.cmd_end_rendering(cmd) };
                group_layouts[gidx] = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
            } else {
                let bbox = decode_bbox_px(page, inst.bbox_q12_4, w, h);
                let (parent_img, parent_layout) = if *active_group_slot == 0 {
                    (targets.root.image, *root_layout)
                } else {
                    let pi = (*active_group_slot - 1).min(4);
                    (targets.group_layers[pi].image, group_layouts[pi])
                };
                if bbox[2] > bbox[0] && bbox[3] > bbox[1] {
                    copy_image_subrect(
                        device,
                        cmd,
                        parent_img,
                        parent_layout,
                        targets.group_layers[gidx].image,
                        vk::ImageLayout::UNDEFINED,
                        bbox,
                    );
                    transition_for_color_attachment(
                        device,
                        cmd,
                        parent_img,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    );
                    transition_for_color_attachment(
                        device,
                        cmd,
                        targets.group_layers[gidx].image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    );
                    if *active_group_slot == 0 {
                        *root_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                    } else {
                        group_layouts[(*active_group_slot - 1).min(4)] =
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                    }
                    group_layouts[gidx] = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                }
            }
            *active_group_slot = slot;
            i + 1
        }
        PrimKind::GroupPop => {
            let slot = (inst.slot() as usize).clamp(1, 5);
            let gidx = slot - 1;
            let parent_slot = (inst.payload_a as usize).min(5);
            let bbox = decode_bbox_px(page, inst.bbox_q12_4, w, h);
            let opacity = f16::from_bits(inst.aux_f16[1]).to_f32().clamp(0.0, 1.0);
            let blend = inst.blend_mode();
            let has_smask = (inst.flags() & prim_flags::HAS_SMASK) != 0;
            let smask_lum = (inst.flags() & prim_flags::SMASK_LUMINOSITY) != 0;

            if bbox[2] > bbox[0] && bbox[3] > bbox[1] {
                let (dst_img, dst_layout, dst_rw_slot) = if parent_slot == 0 {
                    (targets.root.image, *root_layout, targets.rw_root_slot())
                } else {
                    let pi = (parent_slot - 1).min(4);
                    (
                        targets.group_layers[pi].image,
                        group_layouts[pi],
                        targets.rw_group_slot(pi),
                    )
                };

                copy_image_subrect(
                    device,
                    cmd,
                    dst_img,
                    dst_layout,
                    targets.resolve_dst_copy.image,
                    *dst_copy_layout,
                    bbox,
                );
                transition_for_compute_rw(
                    device,
                    cmd,
                    targets.resolve_dst_copy.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                );
                transition_for_compute_rw(
                    device,
                    cmd,
                    targets.group_layers[gidx].image,
                    group_layouts[gidx],
                );
                transition_for_compute_rw(
                    device,
                    cmd,
                    dst_img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                );
                *dst_copy_layout = vk::ImageLayout::GENERAL;
                group_layouts[gidx] = vk::ImageLayout::GENERAL;

                let rpc = ResolvePushConstants {
                    bbox_px: bbox,
                    blend_mode: blend as u32,
                    flags: u32::from(has_smask) | (u32::from(smask_lum) << 1),
                    opacity,
                    dst_in_slot: targets.rw_dst_copy_slot(),
                    src_in_slot: targets.rw_group_slot(gidx),
                    smask_slot: targets.rw_dst_copy_slot(),
                    dst_out_slot: dst_rw_slot,
                    _pad: [0; 5],
                };
                dispatch_resolve(device, cmd, pipes, &rpc);
                stats.compute_resolve_dispatches += 1;

                transition_for_color_attachment(device, cmd, dst_img, vk::ImageLayout::GENERAL);
                if parent_slot == 0 {
                    *root_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                } else {
                    group_layouts[(parent_slot - 1).min(4)] =
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                }
            }
            *active_group_slot = parent_slot;
            i + 1
        }
        _ => {
            let blend = inst.blend_mode();
            let inst_slot = inst.slot() as usize;
            let eff_slot = if inst_slot > 0 && inst_slot <= 5 {
                inst_slot
            } else {
                *active_group_slot
            };
            let can_hw_blend = blend == PdfBlendMode::Normal
                || blend == PdfBlendMode::Screen
                || (blend == PdfBlendMode::Multiply && eff_slot == 0);
            let clip_tex = if *clip_depth == 0 {
                WHITE_TEXTURE_SLOT
            } else {
                targets.clip_bindless_slot((*clip_depth - 1).min(CLIP_LEVELS_PER_RING as usize - 1))
            };

            if can_hw_blend {
                let run_start = i;
                let mut run_end = i;
                while run_end < insts.len() {
                    let c = insts[run_end];
                    let Some(ck) = c.kind() else { break };
                    if matches!(
                        ck,
                        PrimKind::ClipPush
                            | PrimKind::ClipPop
                            | PrimKind::GroupPush
                            | PrimKind::GroupPop
                    ) {
                        break;
                    }
                    if c.blend_mode() != blend {
                        break;
                    }
                    let cs = c.slot() as usize;
                    let c_eff = if cs > 0 && cs <= 5 {
                        cs
                    } else {
                        *active_group_slot
                    };
                    if c_eff != eff_slot {
                        break;
                    }
                    run_end += 1;
                }

                let target_view = if eff_slot == 0 {
                    if *root_layout != vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL {
                        transition_for_color_attachment(
                            device,
                            cmd,
                            targets.root.image,
                            *root_layout,
                        );
                        *root_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                    }
                    targets.root.view
                } else {
                    let gi = (eff_slot - 1).min(4);
                    if group_layouts[gi] != vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL {
                        transition_for_color_attachment(
                            device,
                            cmd,
                            targets.group_layers[gi].image,
                            group_layouts[gi],
                        );
                        group_layouts[gi] = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                    }
                    targets.group_layers[gi].view
                };

                let pso = match blend {
                    PdfBlendMode::Multiply => pipes.pso_rop_multiply,
                    PdfBlendMode::Screen => pipes.pso_rop_screen,
                    _ => pipes.pso_rop_srcover,
                };
                let mut pc = base_pc;
                pc.render_flags = pack_render_flags(clip_tex, targets.ring_slot, 0, false);

                begin_single_color_rendering(device, cmd, target_view, w, h, None);
                set_viewport_scissor(device, cmd, w, h, [0, 0, w, h]);
                unsafe {
                    device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pso);
                    device.cmd_push_constants(
                        cmd,
                        pipes.main_layout,
                        all_stages,
                        0,
                        bytemuck::bytes_of(&pc),
                    );
                    device.cmd_draw(cmd, 4, (run_end - run_start) as u32, 0, run_start as u32);
                    device.cmd_end_rendering(cmd);
                }
                stats.vk_cmd_draws += 1;
                stats.rop_fast_path_instances += (run_end - run_start) as u32;
                run_end
            } else {
                // Scissored non-separable compute resolve for single primitive
                let bbox = decode_bbox_px(page, inst.bbox_q12_4, w, h);
                if bbox[2] > bbox[0] && bbox[3] > bbox[1] {
                    transition_for_color_attachment(
                        device,
                        cmd,
                        targets.resolve_src_layer.image,
                        *src_layer_layout,
                    );
                    let clear_zero = vk::ClearValue {
                        color: vk::ClearColorValue {
                            float32: [0.0, 0.0, 0.0, 0.0],
                        },
                    };
                    let mut pc = base_pc;
                    pc.render_flags = pack_render_flags(clip_tex, targets.ring_slot, 0, false);

                    begin_single_color_rendering(
                        device,
                        cmd,
                        targets.resolve_src_layer.view,
                        w,
                        h,
                        Some(clear_zero),
                    );
                    set_viewport_scissor(device, cmd, w, h, bbox);
                    unsafe {
                        device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            pipes.pso_rop_srcover,
                        );
                        device.cmd_push_constants(
                            cmd,
                            pipes.main_layout,
                            all_stages,
                            0,
                            bytemuck::bytes_of(&pc),
                        );
                        device.cmd_draw(cmd, 4, 1, 0, i as u32);
                        device.cmd_end_rendering(cmd);
                    }
                    stats.vk_cmd_draws += 1;
                    *src_layer_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;

                    let (dst_img, dst_layout, dst_rw_slot) = if eff_slot == 0 {
                        (targets.root.image, *root_layout, targets.rw_root_slot())
                    } else {
                        let gi = (eff_slot - 1).min(4);
                        (
                            targets.group_layers[gi].image,
                            group_layouts[gi],
                            targets.rw_group_slot(gi),
                        )
                    };
                    copy_image_subrect(
                        device,
                        cmd,
                        dst_img,
                        dst_layout,
                        targets.resolve_dst_copy.image,
                        *dst_copy_layout,
                        bbox,
                    );
                    transition_for_compute_rw(
                        device,
                        cmd,
                        targets.resolve_dst_copy.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    );
                    transition_for_compute_rw(
                        device,
                        cmd,
                        targets.resolve_src_layer.image,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    );
                    transition_for_compute_rw(
                        device,
                        cmd,
                        dst_img,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    );
                    *dst_copy_layout = vk::ImageLayout::GENERAL;
                    *src_layer_layout = vk::ImageLayout::GENERAL;

                    let rpc = ResolvePushConstants {
                        bbox_px: bbox,
                        blend_mode: blend as u32,
                        flags: 0,
                        opacity: 1.0,
                        dst_in_slot: targets.rw_dst_copy_slot(),
                        src_in_slot: targets.rw_src_layer_slot(),
                        smask_slot: targets.rw_dst_copy_slot(),
                        dst_out_slot: dst_rw_slot,
                        _pad: [0; 5],
                    };
                    dispatch_resolve(device, cmd, pipes, &rpc);
                    stats.compute_resolve_dispatches += 1;
                    stats.programmable_blend_instances += 1;
                    stats.draw_break_reasons.blend_change += 1;

                    transition_for_color_attachment(device, cmd, dst_img, vk::ImageLayout::GENERAL);
                    if eff_slot == 0 {
                        *root_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                    } else {
                        group_layouts[(eff_slot - 1).min(4)] =
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                    }
                }
                i + 1
            }
        }
    }
}

fn dispatch_resolve(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    pipes: &VulkanPipelines,
    rpc: &ResolvePushConstants,
) {
    let wg_x = (rpc.bbox_px[2] - rpc.bbox_px[0]).div_ceil(16).max(1);
    let wg_y = (rpc.bbox_px[3] - rpc.bbox_px[1]).div_ceil(16).max(1);
    unsafe {
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipes.pso_resolve_comp);
        device.cmd_push_constants(
            cmd,
            pipes.main_layout,
            vk::ShaderStageFlags::VERTEX
                | vk::ShaderStageFlags::FRAGMENT
                | vk::ShaderStageFlags::COMPUTE,
            0,
            bytemuck::bytes_of(rpc),
        );
        device.cmd_dispatch(cmd, wg_x, wg_y, 1);
    }
}

fn copy_image_subrect(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    src_img: vk::Image,
    src_old_layout: vk::ImageLayout,
    dst_img: vk::Image,
    dst_old_layout: vk::ImageLayout,
    bbox: [u32; 4],
) {
    let (src_stage, src_access) = layout_src_sync(src_old_layout);
    let (dst_stage, dst_access) = layout_src_sync(dst_old_layout);
    let pre = [
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .old_layout(src_old_layout)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .image(src_img)
            .subresource_range(color_subresource_range()),
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(dst_stage)
            .src_access_mask(dst_access)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .old_layout(dst_old_layout)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(dst_img)
            .subresource_range(color_subresource_range()),
    ];
    let region = [vk::ImageCopy::default()
        .src_subresource(vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        })
        .src_offset(vk::Offset3D {
            x: bbox[0] as i32,
            y: bbox[1] as i32,
            z: 0,
        })
        .dst_subresource(vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        })
        .dst_offset(vk::Offset3D {
            x: bbox[0] as i32,
            y: bbox[1] as i32,
            z: 0,
        })
        .extent(vk::Extent3D {
            width: bbox[2] - bbox[0],
            height: bbox[3] - bbox[1],
            depth: 1,
        })];
    unsafe {
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&pre),
        );
        device.cmd_copy_image(
            cmd,
            src_img,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            dst_img,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &region,
        );
    }
}

fn layout_src_sync(layout: vk::ImageLayout) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    match layout {
        vk::ImageLayout::UNDEFINED => {
            (vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE)
        }
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL | vk::ImageLayout::RENDERING_LOCAL_READ_KHR => (
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        ),
        vk::ImageLayout::GENERAL => (
            vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
        ),
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL => (
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_READ,
        ),
        vk::ImageLayout::TRANSFER_DST_OPTIMAL => (
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_WRITE,
        ),
        _ => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        ),
    }
}

fn transition_for_color_attachment(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    img: vk::Image,
    old_layout: vk::ImageLayout,
) {
    let (src_stage, src_access) = layout_src_sync(old_layout);
    barrier_image(
        device,
        cmd,
        img,
        old_layout,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        src_stage,
        src_access,
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
    );
}

fn transition_for_compute_rw(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    img: vk::Image,
    old_layout: vk::ImageLayout,
) {
    let (src_stage, src_access) = layout_src_sync(old_layout);
    barrier_image(
        device,
        cmd,
        img,
        old_layout,
        vk::ImageLayout::GENERAL,
        src_stage,
        src_access,
        vk::PipelineStageFlags2::COMPUTE_SHADER,
        vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
    );
}

#[inline]
fn transition_root_to_color_attachment(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    img: vk::Image,
    old_layout: vk::ImageLayout,
) {
    let (src_stage, src_access) = match old_layout {
        vk::ImageLayout::GENERAL => (
            vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        ),
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL => (
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_READ,
        ),
        vk::ImageLayout::RENDERING_LOCAL_READ_KHR => (
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        ),
        _ => (
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        ),
    };
    barrier_image(
        device,
        cmd,
        img,
        old_layout,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        src_stage,
        src_access,
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn barrier_image(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) {
    let b = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .image(image)
        .subresource_range(color_subresource_range())];
    let dep = vk::DependencyInfo::default().image_memory_barriers(&b);
    unsafe { device.cmd_pipeline_barrier2(cmd, &dep) };
}

fn begin_single_color_rendering(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    view: vk::ImageView,
    w: u32,
    h: u32,
    clear: Option<vk::ClearValue>,
) {
    let mut att = vk::RenderingAttachmentInfo::default()
        .image_view(view)
        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
        .store_op(vk::AttachmentStoreOp::STORE);
    if let Some(c) = clear {
        att = att.load_op(vk::AttachmentLoadOp::CLEAR).clear_value(c);
    } else {
        att = att.load_op(vk::AttachmentLoadOp::LOAD);
    }
    let atts = [att];
    let info = vk::RenderingInfo::default()
        .render_area(vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: w,
                height: h,
            },
        })
        .layer_count(1)
        .color_attachments(&atts);
    unsafe { device.cmd_begin_rendering(cmd, &info) };
}

fn set_viewport_scissor(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    w: u32,
    h: u32,
    scissor: [u32; 4],
) {
    let vp = [vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: w as f32,
        height: h as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    }];
    let sc = [vk::Rect2D {
        offset: vk::Offset2D {
            x: scissor[0] as i32,
            y: scissor[1] as i32,
        },
        extent: vk::Extent2D {
            width: scissor[2].saturating_sub(scissor[0]).max(1),
            height: scissor[3].saturating_sub(scissor[1]).max(1),
        },
    }];
    unsafe {
        device.cmd_set_viewport(cmd, 0, &vp);
        device.cmd_set_scissor(cmd, 0, &sc);
    }
}

pub fn decode_bbox_px(page: &TransducedPage, q: [u16; 4], w: u32, h: u32) -> [u32; 4] {
    let sx = page.viewport.bbox_inv_scale[0];
    let sy = page.viewport.bbox_inv_scale[1];
    let zp = page.viewport.zoom_pan;
    let x0 = (q[0] as f32 * sx * zp[0] + zp[2])
        .floor()
        .clamp(0.0, w as f32) as u32;
    let y0 = (q[1] as f32 * sy * zp[1] + zp[3])
        .floor()
        .clamp(0.0, h as f32) as u32;
    let x1 = (q[2] as f32 * sx * zp[0] + zp[2])
        .ceil()
        .clamp(0.0, w as f32) as u32;
    let y1 = (q[3] as f32 * sy * zp[1] + zp[3])
        .ceil()
        .clamp(0.0, h as f32) as u32;
    [x0, y0, x1, y1]
}
