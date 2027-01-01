//! Draw coalescing & Hybrid ROP-First + Exact Full-State ISO 32000-1 Dynamic Rendering
//! command recorder supporting all three negotiated tiers (`TileLocalReadRoaa`,
//! `FragmentShaderInterlock`, `HybridComputeFallback`) with strict Vulkan 1.3
//! `Synchronization2` barriers and zero `VkRenderPass`/`VkFramebuffer` objects.

use ash::vk;
use half::f16;
use pedefeitor_core::{
    DrawBreakCounts, PdfBlendMode, PdfError, PrimKind, Result, ViewportUniforms, prim_flags,
};
use pedefeitor_transduce::PreparedGpuScene;

use crate::context::{BlendPath, VulkanContext};
use crate::memory::{
    AllocatedImage, CLIP_LEVELS_PER_RING, CLIP_SLOTS_BASE, CLIP_SLOTS_PER_RING,
    MAX_GROUPS_PER_SLOT, PLS_LAYERS_PER_SLOT, RW_F16_PER_SLOT, RW_F16_SCRATCH_PER_SLOT,
    RW_TARGETS_PER_SLOT, VulkanMemory, WHITE_TEXTURE_SLOT, color_subresource_range,
};
use crate::pipelines::{
    PushConstants, ResolvePushConstants, VulkanPipelines, pack_render_flags,
    pack_resolve_mode_op_flags,
};

const INITIAL_CLIP_LEVELS: usize = 4;
const INITIAL_GROUP_LAYERS: usize = 2;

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

/// One exact ISO 32000-1 `RGBA16F` transparency group layer triple `(col, fg_ag, init)`.
pub struct GroupLayerVk {
    pub col: AllocatedImage,
    pub fg: AllocatedImage,
    pub init: AllocatedImage,
}

impl GroupLayerVk {
    pub fn destroy(self, device: &ash::Device, allocator: &mut gpu_allocator::vulkan::Allocator) {
        self.col.destroy(device, allocator);
        self.fg.destroy(device, allocator);
        self.init.destroy(device, allocator);
    }
}

/// Per-ring-slot GPU render targets (`root`, `root_copy`, `grp1/grp2/masks` PLS/ROAA images,
/// growable `R8` clip masks + `clip_scratch` for `CLIP_INTERSECT`, and growable `RGBA16F`
/// full-state group layers). Resized lazily on dimension changes so steady-state rendering
/// performs **0 descriptor set updates**!
pub struct SlotTargets {
    pub ring_slot: u32,
    pub width: u32,
    pub height: u32,

    pub root: AllocatedImage,
    pub root_copy: AllocatedImage,
    /// `RGBA16F` on-chip tile / PLS layers: `[0]=grp1, [1]=grp2, [2]=masks`.
    pub pls_layers: [AllocatedImage; 3],
    /// Growable `R8_UNORM` clip mask stack (starts at 4, grows up to `CLIP_LEVELS_PER_RING = 32`).
    pub clip_r8: Vec<AllocatedImage>,
    /// `R8_UNORM` scratch target for zero-copy `CLIP_INTERSECT` ping-pong (`clip_base + 32`).
    pub clip_scratch: AllocatedImage,

    /// `RGBA16F` scratch images for Tier 3 exact element split & compute resolve (`binding = 4`):
    /// `[0]=src_col`, `[1]=src_shape`, `[2]=dst_col_copy`, `[3]=dst_fg_copy`.
    pub f16_scratch: [AllocatedImage; 4],
    /// Growable `RGBA16F` full-state group triples `(col, fg, init)` up to `MAX_GROUPS_PER_SLOT = 16`.
    pub group_layers: Vec<GroupLayerVk>,

    /// Pre-allocated `set = 1` descriptor pool + set for `TileLocalReadRoaa` `subpassInput`s.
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
        let root_copy = mem.create_optimal_image(
            &format!("pedefeitor_slot{ring_slot}_root_copy"),
            w,
            h,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST,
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
        let mut clip_r8 = Vec::with_capacity(INITIAL_CLIP_LEVELS);
        for i in 0..INITIAL_CLIP_LEVELS {
            clip_r8.push(mem.create_optimal_image(
                &format!("pedefeitor_slot{ring_slot}_clip{i}"),
                w,
                h,
                vk::Format::R8_UNORM,
                clip_usage,
            )?);
        }
        let clip_scratch = mem.create_optimal_image(
            &format!("pedefeitor_slot{ring_slot}_clip_scratch"),
            w,
            h,
            vk::Format::R8_UNORM,
            clip_usage,
        )?;

        let f16_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST;
        let f16_scratch = [
            mem.create_optimal_image(
                &format!("pedefeitor_slot{ring_slot}_src_col"),
                w,
                h,
                vk::Format::R16G16B16A16_SFLOAT,
                f16_usage,
            )?,
            mem.create_optimal_image(
                &format!("pedefeitor_slot{ring_slot}_src_shape"),
                w,
                h,
                vk::Format::R16G16B16A16_SFLOAT,
                f16_usage,
            )?,
            mem.create_optimal_image(
                &format!("pedefeitor_slot{ring_slot}_dst_col_cp"),
                w,
                h,
                vk::Format::R16G16B16A16_SFLOAT,
                f16_usage,
            )?,
            mem.create_optimal_image(
                &format!("pedefeitor_slot{ring_slot}_dst_fg_cp"),
                w,
                h,
                vk::Format::R16G16B16A16_SFLOAT,
                f16_usage,
            )?,
        ];

        let mut group_layers = Vec::with_capacity(INITIAL_GROUP_LAYERS);
        for g in 0..INITIAL_GROUP_LAYERS {
            group_layers.push(create_group_layer_vk(mem, ring_slot, g, w, h)?);
        }

        // Wire persistent `set = 0` slots ONCE on target creation/resize (ZERO updates per draw!):
        let clip_base = CLIP_SLOTS_BASE + ring_slot * CLIP_SLOTS_PER_RING;
        for (i, c) in clip_r8.iter().enumerate() {
            mem.write_bindless_sampled_image(
                0,
                clip_base + i as u32,
                c.view,
                mem.bindless.nearest_sampler,
            );
        }
        mem.write_bindless_sampled_image(
            0,
            clip_base + CLIP_LEVELS_PER_RING,
            clip_scratch.view,
            mem.bindless.nearest_sampler,
        );

        let pls_base = ring_slot * PLS_LAYERS_PER_SLOT;
        for (i, p) in pls_layers.iter().enumerate() {
            mem.write_bindless_storage_image(2, pls_base + i as u32, p.view);
        }

        let rw_base = ring_slot * RW_TARGETS_PER_SLOT;
        mem.write_bindless_storage_image(3, rw_base, root.view);
        mem.write_bindless_storage_image(3, rw_base + 1, root_copy.view);

        let f16_base = ring_slot * RW_F16_PER_SLOT;
        for (i, s) in f16_scratch.iter().enumerate() {
            mem.write_bindless_storage_image(4, f16_base + i as u32, s.view);
        }
        for (g, grp) in group_layers.iter().enumerate() {
            let gb = f16_base + RW_F16_SCRATCH_PER_SLOT + (g as u32) * 3;
            mem.write_bindless_storage_image(4, gb, grp.col.view);
            mem.write_bindless_storage_image(4, gb + 1, grp.fg.view);
            mem.write_bindless_storage_image(4, gb + 2, grp.init.view);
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
            root_copy,
            pls_layers,
            clip_r8,
            clip_scratch,
            f16_scratch,
            group_layers,
            roaa_ds_pool,
            roaa_set1,
        })
    }

    /// Lazily grow clip & group layer pools to accommodate deeply nested PDF pages without
    /// touching descriptor sets on normal pages (`needed_clips <= 4`, `needed_groups <= 2`).
    pub fn ensure_capacity(
        &mut self,
        mem: &mut VulkanMemory,
        needed_clips: usize,
        needed_groups: usize,
    ) -> Result<()> {
        let target_clips = needed_clips.min(CLIP_LEVELS_PER_RING as usize);
        let clip_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED;
        let clip_base = CLIP_SLOTS_BASE + self.ring_slot * CLIP_SLOTS_PER_RING;
        while self.clip_r8.len() < target_clips {
            let idx = self.clip_r8.len();
            let img = mem.create_optimal_image(
                &format!("pedefeitor_slot{}_clip{idx}", self.ring_slot),
                self.width,
                self.height,
                vk::Format::R8_UNORM,
                clip_usage,
            )?;
            mem.write_bindless_sampled_image(
                0,
                clip_base + idx as u32,
                img.view,
                mem.bindless.nearest_sampler,
            );
            self.clip_r8.push(img);
        }

        let target_groups = needed_groups.min(MAX_GROUPS_PER_SLOT as usize);
        let f16_base = self.ring_slot * RW_F16_PER_SLOT;
        while self.group_layers.len() < target_groups {
            let g = self.group_layers.len();
            let grp = create_group_layer_vk(mem, self.ring_slot, g, self.width, self.height)?;
            let gb = f16_base + RW_F16_SCRATCH_PER_SLOT + (g as u32) * 3;
            mem.write_bindless_storage_image(4, gb, grp.col.view);
            mem.write_bindless_storage_image(4, gb + 1, grp.fg.view);
            mem.write_bindless_storage_image(4, gb + 2, grp.init.view);
            self.group_layers.push(grp);
        }
        Ok(())
    }

    pub fn destroy(self, device: &ash::Device, allocator: &mut gpu_allocator::vulkan::Allocator) {
        if let Some(dp) = self.roaa_ds_pool {
            unsafe { device.destroy_descriptor_pool(dp, None) };
        }
        self.root.destroy(device, allocator);
        self.root_copy.destroy(device, allocator);
        for p in self.pls_layers {
            p.destroy(device, allocator);
        }
        for c in self.clip_r8 {
            c.destroy(device, allocator);
        }
        self.clip_scratch.destroy(device, allocator);
        for s in self.f16_scratch {
            s.destroy(device, allocator);
        }
        for g in self.group_layers {
            g.destroy(device, allocator);
        }
    }

    #[inline]
    pub fn clip_img_by_idx(&self, idx: usize) -> &AllocatedImage {
        if idx >= CLIP_LEVELS_PER_RING as usize {
            &self.clip_scratch
        } else {
            &self.clip_r8[idx.min(self.clip_r8.len() - 1)]
        }
    }

    #[inline]
    pub fn clip_bindless_slot(&self, idx: usize) -> u32 {
        let clamped = if idx >= CLIP_LEVELS_PER_RING as usize {
            CLIP_LEVELS_PER_RING
        } else {
            (idx.min(self.clip_r8.len() - 1)) as u32
        };
        CLIP_SLOTS_BASE + self.ring_slot * CLIP_SLOTS_PER_RING + clamped
    }

    #[inline]
    pub fn rw_root_slot(&self) -> u32 {
        self.ring_slot * RW_TARGETS_PER_SLOT
    }

    #[inline]
    pub fn rw_root_copy_slot(&self) -> u32 {
        self.ring_slot * RW_TARGETS_PER_SLOT + 1
    }

    #[inline]
    pub fn f16_src_col_slot(&self) -> u32 {
        self.ring_slot * RW_F16_PER_SLOT
    }

    #[inline]
    pub fn f16_src_shape_slot(&self) -> u32 {
        self.ring_slot * RW_F16_PER_SLOT + 1
    }

    #[inline]
    pub fn f16_dst_col_copy_slot(&self) -> u32 {
        self.ring_slot * RW_F16_PER_SLOT + 2
    }

    #[inline]
    pub fn f16_dst_fg_copy_slot(&self) -> u32 {
        self.ring_slot * RW_F16_PER_SLOT + 3
    }

    #[inline]
    pub fn f16_group_col_slot(&self, g: usize) -> u32 {
        self.ring_slot * RW_F16_PER_SLOT + RW_F16_SCRATCH_PER_SLOT + (g as u32) * 3
    }

    #[inline]
    pub fn f16_group_fg_slot(&self, g: usize) -> u32 {
        self.ring_slot * RW_F16_PER_SLOT + RW_F16_SCRATCH_PER_SLOT + (g as u32) * 3 + 1
    }

    #[inline]
    pub fn f16_group_init_slot(&self, g: usize) -> u32 {
        self.ring_slot * RW_F16_PER_SLOT + RW_F16_SCRATCH_PER_SLOT + (g as u32) * 3 + 2
    }
}

fn create_group_layer_vk(
    mem: &mut VulkanMemory,
    ring_slot: u32,
    g: usize,
    w: u32,
    h: u32,
) -> Result<GroupLayerVk> {
    let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
        | vk::ImageUsageFlags::STORAGE
        | vk::ImageUsageFlags::TRANSFER_SRC
        | vk::ImageUsageFlags::TRANSFER_DST;
    let col = mem.create_optimal_image(
        &format!("pedefeitor_slot{ring_slot}_grp{g}_col"),
        w,
        h,
        vk::Format::R16G16B16A16_SFLOAT,
        usage,
    )?;
    let fg = mem.create_optimal_image(
        &format!("pedefeitor_slot{ring_slot}_grp{g}_fg"),
        w,
        h,
        vk::Format::R16G16B16A16_SFLOAT,
        usage,
    )?;
    let init = mem.create_optimal_image(
        &format!("pedefeitor_slot{ring_slot}_grp{g}_init"),
        w,
        h,
        vk::Format::R16G16B16A16_SFLOAT,
        usage,
    )?;
    Ok(GroupLayerVk { col, fg, init })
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

#[derive(Copy, Clone)]
struct GroupStackEntry {
    gidx: usize,
    isolated: bool,
    knockout: bool,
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
    prep: &PreparedGpuScene<'_>,
    vp: &ViewportUniforms,
    bdas: FrameBdas,
    blend_path: BlendPath,
    cmd: vk::CommandBuffer,
    descriptor_updates: u32,
) -> VulkanRenderStats {
    let device = &ctx.device;
    let w = targets.width;
    let h = targets.height;
    let insts = prep.instances();

    let mut stats = VulkanRenderStats {
        total_instances: insts.len() as u32,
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

    let bg = vp.bg_rgba8.to_le_bytes();
    let bg_opaque = bg[3] == 255;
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

    // Transition `root`: UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL.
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

    let mut root_cleared = false;
    let mut root_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
    let mut root_copy_layout = vk::ImageLayout::UNDEFINED;

    // Zero-copy clip stack with `CLIP_INTERSECT` ping-pong slot index tracking!
    // Indices `0..clip_r8.len()` refer to `targets.clip_r8[idx]`; index `CLIP_LEVELS_PER_RING` = `clip_scratch`.
    let mut clip_stack: Vec<usize> = Vec::new();
    let mut free_clip_scratch: usize = CLIP_LEVELS_PER_RING as usize;
    let mut clip_layouts = vec![vk::ImageLayout::UNDEFINED; CLIP_SLOTS_PER_RING as usize];

    // Exact Tier 3 group stack & image layout tracking
    let mut group_stack: Vec<GroupStackEntry> = Vec::new();
    let mut grp_layouts: Vec<[vk::ImageLayout; 3]> =
        vec![[vk::ImageLayout::UNDEFINED; 3]; targets.group_layers.len()];
    let mut f16_scratch_layouts = [vk::ImageLayout::UNDEFINED; 4];

    // Tier 2 single-pass ROAA/FSI is provably exact ONLY when there are no non-isolated or
    // knockout groups and nesting fits inside the 2-slot on-chip PLS attachments!
    let single_pass_exact = !prep.reqs.has_non_isolated_group
        && !prep.reqs.has_knockout_group
        && prep.reqs.effective_max_group_depth <= 2;
    let can_use_roaa = blend_path == BlendPath::TileLocalReadRoaa
        && pipes.pso_roaa_programmable.is_some()
        && targets.roaa_set1.is_some()
        && single_pass_exact;
    let can_use_fsi = blend_path == BlendPath::FragmentShaderInterlock
        && pipes.pso_fsi_programmable.is_some()
        && single_pass_exact;

    let all_stages = vk::ShaderStageFlags::VERTEX
        | vk::ShaderStageFlags::FRAGMENT
        | vk::ShaderStageFlags::COMPUTE;

    let mut i = 0usize;
    while i < insts.len() {
        let inst = insts[i];
        let Some(kind) = inst.kind() else {
            i += 1;
            continue;
        };

        // -------------------------------------------------------------------
        // 1. TIER 1 FAST PATH: Fixed-Function Hardware ROP Pipeline
        //    (`Normal`, `Screen`, or `Multiply` when `bg_opaque`) at root level!
        //    Coalesces ALL contiguous renderables (including DirectPathF32, TilingPattern,
        //    multiple bindless images, and soft-masked primitives) into ONE `vkCmdDraw`!
        // -------------------------------------------------------------------
        let blend = inst.blend_mode();
        let rop_blend_ok = blend == PdfBlendMode::Normal
            || blend == PdfBlendMode::Screen
            || (blend == PdfBlendMode::Multiply && bg_opaque);
        if group_stack.is_empty() && is_renderable_kind(kind) && rop_blend_ok {
            let run_start = i;
            let mut run_end = i;
            while run_end < insts.len() {
                let c = insts[run_end];
                let Some(ck) = c.kind() else { break };
                if !is_renderable_kind(ck) || c.blend_mode() != blend {
                    break;
                }
                run_end += 1;
            }

            if root_layout != vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL {
                transition_for_color_attachment(device, cmd, targets.root.image, root_layout);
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
            let clip_tex = active_clip_bindless_slot(targets, &clip_stack);
            let mut pc = base_pc;
            pc.render_flags = pack_render_flags(clip_tex, targets.ring_slot, 0, false);

            begin_single_color_rendering(device, cmd, targets.root.view, w, h, clear_opt);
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
        if group_stack.is_empty() && kind == PrimKind::ClipPush {
            record_clip_push_r8(
                device,
                cmd,
                pipes,
                targets,
                inst,
                i,
                base_pc,
                w,
                h,
                &mut clip_stack,
                &mut free_clip_scratch,
                &mut clip_layouts,
                &mut stats,
            );
            i += 1;
            continue;
        }
        if group_stack.is_empty() && kind == PrimKind::ClipPop {
            clip_stack.pop();
            i += 1;
            continue;
        }

        // Ensure `root` is cleared before any complex scope or group reads from `root`!
        if !root_cleared {
            if root_layout != vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL {
                transition_for_color_attachment(device, cmd, targets.root.image, root_layout);
                root_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
            }
            begin_single_color_rendering(device, cmd, targets.root.view, w, h, Some(clear_bg));
            unsafe { device.cmd_end_rendering(cmd) };
            root_cleared = true;
        }

        // -------------------------------------------------------------------
        // 3. TIER 2 FAST PATH: Single-Pass On-Chip ROAA / FSI Complex Scope
        //    (provably exact: isolated-only, non-knockout, group_depth <= 2, local_clips <= 2)
        // -------------------------------------------------------------------
        if group_stack.is_empty() && (can_use_roaa || can_use_fsi) {
            let (scope_end, max_local_clips, scope_bbox) =
                find_complex_scope(vp, insts, i, w, h, bg_opaque);
            if max_local_clips <= 2 {
                let outer_clip_slot = active_clip_bindless_slot(targets, &clip_stack);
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
        // 4. TIER 3: Exact Full-State ISO 32000-1 GPU Path
        //    (unbounded clips + CLIP_INTERSECT, unbounded RGBA16F groups with
        //     non-isolated backdrop removal §11.4.5 & knockout §11.4.6, 2-MRT Normal
        //     coalescing, and exact f32 scissored compute resolves!)
        // -------------------------------------------------------------------
        match kind {
            PrimKind::ClipPush => {
                record_clip_push_r8(
                    device,
                    cmd,
                    pipes,
                    targets,
                    inst,
                    i,
                    base_pc,
                    w,
                    h,
                    &mut clip_stack,
                    &mut free_clip_scratch,
                    &mut clip_layouts,
                    &mut stats,
                );
                i += 1;
            }
            PrimKind::ClipPop => {
                clip_stack.pop();
                i += 1;
            }
            PrimKind::GroupPush => {
                stats.draw_break_reasons.group_push += 1;
                stats.offscreen_group_spills += 1;
                let gidx = group_stack.len().min(targets.group_layers.len() - 1);
                let isolated = (inst.flags() & prim_flags::ISOLATED_GROUP) != 0;
                let knockout = (inst.flags() & prim_flags::KNOCKOUT_GROUP) != 0;
                let grp = &targets.group_layers[gidx];

                let clear_zero = vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.0, 0.0, 0.0, 0.0],
                    },
                };

                // Clear `col`, `fg`, `init` to transparent black in ONE 3-MRT render pass so
                // even pixels outside `copy_box` are well-defined!
                transition_for_color_attachment(device, cmd, grp.col.image, grp_layouts[gidx][0]);
                transition_for_color_attachment(device, cmd, grp.fg.image, grp_layouts[gidx][1]);
                transition_for_color_attachment(device, cmd, grp.init.image, grp_layouts[gidx][2]);
                let clear_atts = [
                    vk::RenderingAttachmentInfo::default()
                        .image_view(grp.col.view)
                        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .clear_value(clear_zero),
                    vk::RenderingAttachmentInfo::default()
                        .image_view(grp.fg.view)
                        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .clear_value(clear_zero),
                    vk::RenderingAttachmentInfo::default()
                        .image_view(grp.init.view)
                        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .clear_value(clear_zero),
                ];
                let ri = vk::RenderingInfo::default()
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: w,
                            height: h,
                        },
                    })
                    .layer_count(1)
                    .color_attachments(&clear_atts);
                unsafe {
                    device.cmd_begin_rendering(cmd, &ri);
                    device.cmd_end_rendering(cmd);
                }
                grp_layouts[gidx] = [vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL; 3];

                if !isolated {
                    let bbox = decode_bbox_px_vp(vp, inst.bbox_q12_4, w, h);
                    let copy_box = if bbox[2] > bbox[0] && bbox[3] > bbox[1] {
                        bbox
                    } else {
                        [0, 0, w, h]
                    };

                    if let Some(parent) = group_stack.last().copied() {
                        // ISO 32000-1 §11.4.6: non-isolated group inside knockout parent inherits
                        // parent's initial backdrop `(C_0, α_0)` (`parent.init`)!
                        let p_layer = &targets.group_layers[parent.gidx];
                        let (src_img, src_slot_idx) = if parent.knockout {
                            (p_layer.init.image, 2usize)
                        } else {
                            (p_layer.col.image, 0usize)
                        };
                        let src_old = grp_layouts[parent.gidx][src_slot_idx];
                        copy_image_to_two_dsts(
                            device,
                            cmd,
                            src_img,
                            src_old,
                            grp.col.image,
                            grp_layouts[gidx][0],
                            grp.init.image,
                            grp_layouts[gidx][2],
                            copy_box,
                        );
                        grp_layouts[parent.gidx][src_slot_idx] =
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
                        grp_layouts[gidx][0] = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
                        grp_layouts[gidx][2] = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
                    } else {
                        // Parent is `root` (`RGBA8_UNORM`) -> hardware `vkCmdBlitImage` converts
                        // `RGBA8 -> RGBA16F` natively into both `grp.col` and `grp.init`!
                        blit_image_to_two_dsts(
                            device,
                            cmd,
                            targets.root.image,
                            root_layout,
                            grp.col.image,
                            grp_layouts[gidx][0],
                            grp.init.image,
                            grp_layouts[gidx][2],
                            copy_box,
                        );
                        root_layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
                        grp_layouts[gidx][0] = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
                        grp_layouts[gidx][2] = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
                    }
                }

                group_stack.push(GroupStackEntry {
                    gidx,
                    isolated,
                    knockout,
                });
                i += 1;
            }
            PrimKind::GroupPop => {
                if let Some(child) = group_stack.pop() {
                    let bbox = decode_bbox_px_vp(vp, inst.bbox_q12_4, w, h);
                    if bbox[2] > bbox[0] && bbox[3] > bbox[1] {
                        let parent_opt = group_stack.last().copied();
                        let opacity = f16::from_bits(inst.aux_f16[1]).to_f32().clamp(0.0, 1.0);
                        let smask_p1 = inst.smask_idx_plus1() as u32;
                        let clip_tex = active_clip_bindless_slot(targets, &clip_stack);

                        let mut rp_flags = 0u32;
                        if child.isolated {
                            rp_flags |= 1 << 0;
                        }
                        if parent_opt.is_some_and(|p| p.knockout) {
                            rp_flags |= 1 << 1;
                        }
                        if !clip_stack.is_empty() {
                            rp_flags |= 1 << 2;
                        }
                        if smask_p1 > 0 {
                            rp_flags |= 1 << 3;
                        }

                        // Transition child group layers -> GENERAL for compute reads
                        let cg = &targets.group_layers[child.gidx];
                        transition_for_compute_rw(
                            device,
                            cmd,
                            cg.col.image,
                            grp_layouts[child.gidx][0],
                        );
                        transition_for_compute_rw(
                            device,
                            cmd,
                            cg.fg.image,
                            grp_layouts[child.gidx][1],
                        );
                        grp_layouts[child.gidx][0] = vk::ImageLayout::GENERAL;
                        grp_layouts[child.gidx][1] = vk::ImageLayout::GENERAL;
                        if !child.isolated {
                            transition_for_compute_rw(
                                device,
                                cmd,
                                cg.init.image,
                                grp_layouts[child.gidx][2],
                            );
                            grp_layouts[child.gidx][2] = vk::ImageLayout::GENERAL;
                        }

                        if let Some(p) = parent_opt {
                            let pg = &targets.group_layers[p.gidx];
                            copy_image_subrect(
                                device,
                                cmd,
                                pg.col.image,
                                grp_layouts[p.gidx][0],
                                targets.f16_scratch[2].image,
                                f16_scratch_layouts[2],
                                bbox,
                            );
                            copy_image_subrect(
                                device,
                                cmd,
                                pg.fg.image,
                                grp_layouts[p.gidx][1],
                                targets.f16_scratch[3].image,
                                f16_scratch_layouts[3],
                                bbox,
                            );
                            transition_for_compute_rw(
                                device,
                                cmd,
                                targets.f16_scratch[2].image,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            );
                            transition_for_compute_rw(
                                device,
                                cmd,
                                targets.f16_scratch[3].image,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            );
                            transition_for_compute_rw(
                                device,
                                cmd,
                                pg.col.image,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            );
                            transition_for_compute_rw(
                                device,
                                cmd,
                                pg.fg.image,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            );
                            f16_scratch_layouts[2] = vk::ImageLayout::GENERAL;
                            f16_scratch_layouts[3] = vk::ImageLayout::GENERAL;
                            grp_layouts[p.gidx][0] = vk::ImageLayout::GENERAL;
                            grp_layouts[p.gidx][1] = vk::ImageLayout::GENERAL;
                            if p.knockout {
                                transition_for_compute_rw(
                                    device,
                                    cmd,
                                    pg.init.image,
                                    grp_layouts[p.gidx][2],
                                );
                                grp_layouts[p.gidx][2] = vk::ImageLayout::GENERAL;
                            }

                            let rpc = ResolvePushConstants {
                                bbox_px: bbox,
                                paints_bda: bdas.paints_bda,
                                mode_op_flags: pack_resolve_mode_op_flags(
                                    inst.blend_mode() as u32,
                                    3,
                                    rp_flags,
                                    smask_p1,
                                ),
                                opacity,
                                dst_col_in_slot: targets.f16_dst_col_copy_slot(),
                                dst_fg_in_slot: targets.f16_dst_fg_copy_slot(),
                                dst_init_in_slot: targets.f16_group_init_slot(p.gidx),
                                src_col_in_slot: targets.f16_group_col_slot(child.gidx),
                                src_fg_in_slot: targets.f16_group_fg_slot(child.gidx),
                                src_init_in_slot: targets.f16_group_init_slot(child.gidx),
                                out_slots_packed: targets.f16_group_col_slot(p.gidx)
                                    | (targets.f16_group_fg_slot(p.gidx) << 16),
                                clip_tex_slot: clip_tex,
                            };
                            dispatch_resolve(device, cmd, pipes, &rpc);
                        } else {
                            copy_image_subrect(
                                device,
                                cmd,
                                targets.root.image,
                                root_layout,
                                targets.root_copy.image,
                                root_copy_layout,
                                bbox,
                            );
                            transition_for_compute_rw(
                                device,
                                cmd,
                                targets.root_copy.image,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            );
                            transition_for_compute_rw(
                                device,
                                cmd,
                                targets.root.image,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            );
                            root_copy_layout = vk::ImageLayout::GENERAL;
                            root_layout = vk::ImageLayout::GENERAL;

                            let rpc = ResolvePushConstants {
                                bbox_px: bbox,
                                paints_bda: bdas.paints_bda,
                                mode_op_flags: pack_resolve_mode_op_flags(
                                    inst.blend_mode() as u32,
                                    2,
                                    rp_flags,
                                    smask_p1,
                                ),
                                opacity,
                                dst_col_in_slot: targets.rw_root_copy_slot(),
                                dst_fg_in_slot: targets.f16_dst_fg_copy_slot(),
                                dst_init_in_slot: targets.f16_dst_fg_copy_slot(),
                                src_col_in_slot: targets.f16_group_col_slot(child.gidx),
                                src_fg_in_slot: targets.f16_group_fg_slot(child.gidx),
                                src_init_in_slot: targets.f16_group_init_slot(child.gidx),
                                out_slots_packed: targets.rw_root_slot(),
                                clip_tex_slot: clip_tex,
                            };
                            dispatch_resolve(device, cmd, pipes, &rpc);
                        }
                        stats.compute_resolve_dispatches += 1;
                    }
                }
                i += 1;
            }
            _ => {
                let cur_grp = group_stack.last().copied();
                let clip_tex = active_clip_bindless_slot(targets, &clip_stack);

                // Coalesced 2-MRT hardware Normal blend inside any non-knockout group!
                if let Some(g) = cur_grp
                    && !g.knockout
                    && blend == PdfBlendMode::Normal
                {
                    let run_start = i;
                    let mut run_end = i;
                    while run_end < insts.len() {
                        let c = insts[run_end];
                        let Some(ck) = c.kind() else { break };
                        if !is_renderable_kind(ck) || c.blend_mode() != PdfBlendMode::Normal {
                            break;
                        }
                        run_end += 1;
                    }

                    let gl = &targets.group_layers[g.gidx];
                    if grp_layouts[g.gidx][0] != vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL {
                        transition_for_color_attachment(
                            device,
                            cmd,
                            gl.col.image,
                            grp_layouts[g.gidx][0],
                        );
                        grp_layouts[g.gidx][0] = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                    }
                    if grp_layouts[g.gidx][1] != vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL {
                        transition_for_color_attachment(
                            device,
                            cmd,
                            gl.fg.image,
                            grp_layouts[g.gidx][1],
                        );
                        grp_layouts[g.gidx][1] = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                    }

                    let atts = [
                        vk::RenderingAttachmentInfo::default()
                            .image_view(gl.col.view)
                            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                            .load_op(vk::AttachmentLoadOp::LOAD)
                            .store_op(vk::AttachmentStoreOp::STORE),
                        vk::RenderingAttachmentInfo::default()
                            .image_view(gl.fg.view)
                            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                            .load_op(vk::AttachmentLoadOp::LOAD)
                            .store_op(vk::AttachmentStoreOp::STORE),
                    ];
                    let ri = vk::RenderingInfo::default()
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D {
                                width: w,
                                height: h,
                            },
                        })
                        .layer_count(1)
                        .color_attachments(&atts);
                    let mut pc = base_pc;
                    pc.render_flags = pack_render_flags(clip_tex, targets.ring_slot, 0, false);
                    unsafe {
                        device.cmd_begin_rendering(cmd, &ri);
                        set_viewport_scissor(device, cmd, w, h, [0, 0, w, h]);
                        device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            pipes.pso_group_mrt,
                        );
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
                    i = run_end;
                } else {
                    // Exact 2-MRT split element raster (`(cs*q, q)` + `(f_eff, 0, 0, 1)`)
                    // followed by scissored ISO 32000-1 compute resolve!
                    let bbox = decode_bbox_px_vp(vp, inst.bbox_q12_4, w, h);
                    if bbox[2] > bbox[0] && bbox[3] > bbox[1] {
                        transition_for_color_attachment(
                            device,
                            cmd,
                            targets.f16_scratch[0].image,
                            f16_scratch_layouts[0],
                        );
                        transition_for_color_attachment(
                            device,
                            cmd,
                            targets.f16_scratch[1].image,
                            f16_scratch_layouts[1],
                        );
                        let clear_zero = vk::ClearValue {
                            color: vk::ClearColorValue {
                                float32: [0.0, 0.0, 0.0, 0.0],
                            },
                        };
                        let atts = [
                            vk::RenderingAttachmentInfo::default()
                                .image_view(targets.f16_scratch[0].view)
                                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                                .load_op(vk::AttachmentLoadOp::CLEAR)
                                .store_op(vk::AttachmentStoreOp::STORE)
                                .clear_value(clear_zero),
                            vk::RenderingAttachmentInfo::default()
                                .image_view(targets.f16_scratch[1].view)
                                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                                .load_op(vk::AttachmentLoadOp::CLEAR)
                                .store_op(vk::AttachmentStoreOp::STORE)
                                .clear_value(clear_zero),
                        ];
                        let ri = vk::RenderingInfo::default()
                            .render_area(vk::Rect2D {
                                offset: vk::Offset2D {
                                    x: bbox[0] as i32,
                                    y: bbox[1] as i32,
                                },
                                extent: vk::Extent2D {
                                    width: (bbox[2] - bbox[0]).max(1),
                                    height: (bbox[3] - bbox[1]).max(1),
                                },
                            })
                            .layer_count(1)
                            .color_attachments(&atts);
                        let mut pc = base_pc;
                        pc.render_flags = pack_render_flags(clip_tex, targets.ring_slot, 0, false);
                        unsafe {
                            device.cmd_begin_rendering(cmd, &ri);
                            set_viewport_scissor(device, cmd, w, h, bbox);
                            device.cmd_bind_pipeline(
                                cmd,
                                vk::PipelineBindPoint::GRAPHICS,
                                pipes.pso_elem_split,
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

                        transition_for_compute_rw(
                            device,
                            cmd,
                            targets.f16_scratch[0].image,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        );
                        transition_for_compute_rw(
                            device,
                            cmd,
                            targets.f16_scratch[1].image,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        );
                        f16_scratch_layouts[0] = vk::ImageLayout::GENERAL;
                        f16_scratch_layouts[1] = vk::ImageLayout::GENERAL;

                        if let Some(g) = cur_grp {
                            let gl = &targets.group_layers[g.gidx];
                            copy_image_subrect(
                                device,
                                cmd,
                                gl.col.image,
                                grp_layouts[g.gidx][0],
                                targets.f16_scratch[2].image,
                                f16_scratch_layouts[2],
                                bbox,
                            );
                            copy_image_subrect(
                                device,
                                cmd,
                                gl.fg.image,
                                grp_layouts[g.gidx][1],
                                targets.f16_scratch[3].image,
                                f16_scratch_layouts[3],
                                bbox,
                            );
                            transition_for_compute_rw(
                                device,
                                cmd,
                                targets.f16_scratch[2].image,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            );
                            transition_for_compute_rw(
                                device,
                                cmd,
                                targets.f16_scratch[3].image,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            );
                            transition_for_compute_rw(
                                device,
                                cmd,
                                gl.col.image,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            );
                            transition_for_compute_rw(
                                device,
                                cmd,
                                gl.fg.image,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            );
                            f16_scratch_layouts[2] = vk::ImageLayout::GENERAL;
                            f16_scratch_layouts[3] = vk::ImageLayout::GENERAL;
                            grp_layouts[g.gidx][0] = vk::ImageLayout::GENERAL;
                            grp_layouts[g.gidx][1] = vk::ImageLayout::GENERAL;
                            if g.knockout {
                                transition_for_compute_rw(
                                    device,
                                    cmd,
                                    gl.init.image,
                                    grp_layouts[g.gidx][2],
                                );
                                grp_layouts[g.gidx][2] = vk::ImageLayout::GENERAL;
                            }

                            let rpc = ResolvePushConstants {
                                bbox_px: bbox,
                                paints_bda: bdas.paints_bda,
                                mode_op_flags: pack_resolve_mode_op_flags(
                                    blend as u32,
                                    1,
                                    u32::from(g.knockout) << 1,
                                    0,
                                ),
                                opacity: 1.0,
                                dst_col_in_slot: targets.f16_dst_col_copy_slot(),
                                dst_fg_in_slot: targets.f16_dst_fg_copy_slot(),
                                dst_init_in_slot: targets.f16_group_init_slot(g.gidx),
                                src_col_in_slot: targets.f16_src_col_slot(),
                                src_fg_in_slot: targets.f16_src_shape_slot(),
                                src_init_in_slot: targets.f16_src_shape_slot(),
                                out_slots_packed: targets.f16_group_col_slot(g.gidx)
                                    | (targets.f16_group_fg_slot(g.gidx) << 16),
                                clip_tex_slot: WHITE_TEXTURE_SLOT,
                            };
                            dispatch_resolve(device, cmd, pipes, &rpc);
                        } else {
                            copy_image_subrect(
                                device,
                                cmd,
                                targets.root.image,
                                root_layout,
                                targets.root_copy.image,
                                root_copy_layout,
                                bbox,
                            );
                            transition_for_compute_rw(
                                device,
                                cmd,
                                targets.root_copy.image,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            );
                            transition_for_compute_rw(
                                device,
                                cmd,
                                targets.root.image,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            );
                            root_copy_layout = vk::ImageLayout::GENERAL;
                            root_layout = vk::ImageLayout::GENERAL;

                            let rpc = ResolvePushConstants {
                                bbox_px: bbox,
                                paints_bda: bdas.paints_bda,
                                mode_op_flags: pack_resolve_mode_op_flags(blend as u32, 0, 0, 0),
                                opacity: 1.0,
                                dst_col_in_slot: targets.rw_root_copy_slot(),
                                dst_fg_in_slot: targets.f16_dst_fg_copy_slot(),
                                dst_init_in_slot: targets.f16_dst_fg_copy_slot(),
                                src_col_in_slot: targets.f16_src_col_slot(),
                                src_fg_in_slot: targets.f16_src_shape_slot(),
                                src_init_in_slot: targets.f16_src_shape_slot(),
                                out_slots_packed: targets.rw_root_slot(),
                                clip_tex_slot: WHITE_TEXTURE_SLOT,
                            };
                            dispatch_resolve(device, cmd, pipes, &rpc);
                        }

                        stats.compute_resolve_dispatches += 1;
                        stats.programmable_blend_instances += 1;
                        stats.draw_break_reasons.blend_change += 1;
                    }
                    i += 1;
                }
            }
        }
    }

    if !root_cleared {
        if root_layout != vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL {
            transition_for_color_attachment(device, cmd, targets.root.image, root_layout);
            root_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
        }
        begin_single_color_rendering(device, cmd, targets.root.view, w, h, Some(clear_bg));
        unsafe { device.cmd_end_rendering(cmd) };
    }

    // Final barrier: transition `root` -> `TRANSFER_SRC_OPTIMAL` for staging copy / blit.
    let (src_stage, src_access) = layout_src_sync(root_layout);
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

#[inline]
fn is_renderable_kind(kind: PrimKind) -> bool {
    matches!(
        kind,
        PrimKind::SdfRect
            | PrimKind::SdfLineCapsule
            | PrimKind::SlugShape
            | PrimKind::DirectPathF32
            | PrimKind::ImageQuad
            | PrimKind::ShadingQuad
            | PrimKind::TilingPattern
    )
}

#[inline]
fn active_clip_bindless_slot(targets: &SlotTargets, clip_stack: &[usize]) -> u32 {
    match clip_stack.last() {
        None => WHITE_TEXTURE_SLOT,
        Some(&idx) => targets.clip_bindless_slot(idx),
    }
}

/// Record a single `R8_UNORM` analytical clip push (or zero-copy `CLIP_INTERSECT` ping-pong).
#[allow(clippy::too_many_arguments)]
fn record_clip_push_r8(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    pipes: &VulkanPipelines,
    targets: &SlotTargets,
    inst: pedefeitor_core::PrimitiveInstance,
    inst_idx: usize,
    base_pc: PushConstants,
    w: u32,
    h: u32,
    clip_stack: &mut Vec<usize>,
    free_clip_scratch: &mut usize,
    clip_layouts: &mut [vk::ImageLayout],
    stats: &mut VulkanRenderStats,
) {
    let is_intersect = (inst.flags() & prim_flags::CLIP_INTERSECT) != 0;
    let parent_slot = active_clip_bindless_slot(targets, clip_stack);

    let dst_idx = if is_intersect && !clip_stack.is_empty() {
        *free_clip_scratch
    } else {
        // Pick an unused index in `0..targets.clip_r8.len()` (or reuse top if at cap)
        (0..targets.clip_r8.len())
            .find(|idx| !clip_stack.contains(idx) && *idx != *free_clip_scratch)
            .unwrap_or_else(|| clip_stack.len().min(targets.clip_r8.len() - 1))
    };

    let dst_img = targets.clip_img_by_idx(dst_idx);
    let old_layout = clip_layouts[dst_idx];
    let (src_stage, src_access) = layout_src_sync(old_layout);
    barrier_image(
        device,
        cmd,
        dst_img.image,
        old_layout,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        src_stage,
        src_access,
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

    begin_single_color_rendering(device, cmd, dst_img.view, w, h, Some(clear_zero));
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
        device.cmd_draw(cmd, 4, 1, 0, inst_idx as u32);
        device.cmd_end_rendering(cmd);
    }

    barrier_image(
        device,
        cmd,
        dst_img.image,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
        vk::AccessFlags2::SHADER_SAMPLED_READ,
    );
    clip_layouts[dst_idx] = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;

    if is_intersect && let Some(top) = clip_stack.last_mut() {
        std::mem::swap(top, free_clip_scratch);
    } else {
        clip_stack.push(dst_idx);
    }
    stats.clip_mask_passes += 1;
}

/// Find the end index, max nested clip depth, and union bbox of a complex PDF 1.4 scope starting at `start`.
fn find_complex_scope(
    vp: &ViewportUniforms,
    insts: &[pedefeitor_core::PrimitiveInstance],
    start: usize,
    w: u32,
    h: u32,
    bg_opaque: bool,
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
        let b = decode_bbox_px_vp(vp, inst.bbox_q12_4, w, h);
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
                if (inst.flags() & prim_flags::CLIP_INTERSECT) == 0 {
                    clip_depth += 1;
                    max_clip = max_clip.max(clip_depth as usize);
                }
                has_clip = true;
            }
            PrimKind::ClipPop => {
                clip_depth = (clip_depth - 1).max(0);
            }
            _ => {
                if grp_depth == 0 {
                    let bm = inst.blend_mode();
                    let rop_ok = bm == PdfBlendMode::Normal
                        || bm == PdfBlendMode::Screen
                        || (bm == PdfBlendMode::Multiply && bg_opaque);
                    if rop_ok {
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

/// Execute a provably exact isolated complex scope in a **SINGLE** `vkCmdBeginRendering` pass
/// using `VK_KHR_dynamic_rendering_local_read` + `VK_EXT_rasterization_order_attachment_access`!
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

    let (src_stage, src_access) = layout_src_sync(*root_layout);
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

/// Execute a provably exact isolated complex scope over its tight `scope_bbox` scissor using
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

    let (src_stage, src_access) = layout_src_sync(*root_layout);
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

#[allow(clippy::too_many_arguments)]
fn copy_image_to_two_dsts(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    src_img: vk::Image,
    src_old_layout: vk::ImageLayout,
    dst0_img: vk::Image,
    dst0_old_layout: vk::ImageLayout,
    dst1_img: vk::Image,
    dst1_old_layout: vk::ImageLayout,
    bbox: [u32; 4],
) {
    let (ss, sa) = layout_src_sync(src_old_layout);
    let (d0s, d0a) = layout_src_sync(dst0_old_layout);
    let (d1s, d1a) = layout_src_sync(dst1_old_layout);
    let pre = [
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(ss)
            .src_access_mask(sa)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .old_layout(src_old_layout)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .image(src_img)
            .subresource_range(color_subresource_range()),
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(d0s)
            .src_access_mask(d0a)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .old_layout(dst0_old_layout)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(dst0_img)
            .subresource_range(color_subresource_range()),
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(d1s)
            .src_access_mask(d1a)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .old_layout(dst1_old_layout)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(dst1_img)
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
            dst0_img,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &region,
        );
        device.cmd_copy_image(
            cmd,
            src_img,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            dst1_img,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &region,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn blit_image_to_two_dsts(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    src_img: vk::Image,
    src_old_layout: vk::ImageLayout,
    dst0_img: vk::Image,
    dst0_old_layout: vk::ImageLayout,
    dst1_img: vk::Image,
    dst1_old_layout: vk::ImageLayout,
    bbox: [u32; 4],
) {
    let (ss, sa) = layout_src_sync(src_old_layout);
    let (d0s, d0a) = layout_src_sync(dst0_old_layout);
    let (d1s, d1a) = layout_src_sync(dst1_old_layout);
    let pre = [
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(ss)
            .src_access_mask(sa)
            .dst_stage_mask(vk::PipelineStageFlags2::BLIT)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .old_layout(src_old_layout)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .image(src_img)
            .subresource_range(color_subresource_range()),
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(d0s)
            .src_access_mask(d0a)
            .dst_stage_mask(vk::PipelineStageFlags2::BLIT)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .old_layout(dst0_old_layout)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(dst0_img)
            .subresource_range(color_subresource_range()),
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(d1s)
            .src_access_mask(d1a)
            .dst_stage_mask(vk::PipelineStageFlags2::BLIT)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .old_layout(dst1_old_layout)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(dst1_img)
            .subresource_range(color_subresource_range()),
    ];
    let sub = vk::ImageSubresourceLayers {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        mip_level: 0,
        base_array_layer: 0,
        layer_count: 1,
    };
    let offsets = [
        vk::Offset3D {
            x: bbox[0] as i32,
            y: bbox[1] as i32,
            z: 0,
        },
        vk::Offset3D {
            x: bbox[2] as i32,
            y: bbox[3] as i32,
            z: 1,
        },
    ];
    let region = [vk::ImageBlit::default()
        .src_subresource(sub)
        .src_offsets(offsets)
        .dst_subresource(sub)
        .dst_offsets(offsets)];
    unsafe {
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&pre),
        );
        device.cmd_blit_image(
            cmd,
            src_img,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            dst0_img,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &region,
            vk::Filter::NEAREST,
        );
        device.cmd_blit_image(
            cmd,
            src_img,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            dst1_img,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &region,
            vk::Filter::NEAREST,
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
            vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        ),
        vk::ImageLayout::GENERAL => (
            vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
        ),
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => (
            vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        ),
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL => (
            vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::BLIT,
            vk::AccessFlags2::TRANSFER_READ,
        ),
        vk::ImageLayout::TRANSFER_DST_OPTIMAL => (
            vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::BLIT,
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

pub fn decode_bbox_px_vp(vp: &ViewportUniforms, q: [u16; 4], w: u32, h: u32) -> [u32; 4] {
    let sx = vp.bbox_inv_scale[0];
    let sy = vp.bbox_inv_scale[1];
    let zp = vp.zoom_pan;
    let x0 = (q[0] as f32 * sx * zp[0] + zp[2] - 1.0)
        .floor()
        .clamp(0.0, w as f32) as u32;
    let y0 = (q[1] as f32 * sy * zp[1] + zp[3] - 1.0)
        .floor()
        .clamp(0.0, h as f32) as u32;
    let x1 = (q[2] as f32 * sx * zp[0] + zp[2] + 1.0)
        .ceil()
        .clamp(x0 as f32, w as f32) as u32;
    let y1 = (q[3] as f32 * sy * zp[1] + zp[3] + 1.0)
        .ceil()
        .clamp(y0 as f32, h as f32) as u32;
    [x0, y0, x1, y1]
}
