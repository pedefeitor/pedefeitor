//! Dynamic Rendering PSOs (`VkPipelineRenderingCreateInfo` — ZERO `VkRenderPass` or
//! `VkFramebuffer` anywhere in the crate!) + exact 64-byte Push Constant ABI.

use std::sync::Arc;

use ash::vk;
use bytemuck::{Pod, Zeroable};
use pedefeitor_core::{PdfError, Result};

use crate::context::VulkanContext;
use crate::shaders_spv::ShaderBundle;

/// Exact 64-byte Push Constant block matching `shaders/abi.glsl` (`PushConstants`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct PushConstants {
    pub instances_bda: u64,
    pub transforms_bda: u64,
    pub curves_bda: u64,
    pub bands_bda: u64,
    pub paints_bda: u64,
    pub inv_viewport_px: [f32; 2], // 2.0 / vec2(width_px, height_px)
    pub tile_origin_px: [f32; 2],  // pan/tile offset
    pub base_instance: u32,
    pub render_flags: u32,
}

const _: () = assert!(core::mem::size_of::<PushConstants>() == 64);

/// Exact 64-byte Push Constant block matching `shaders/pedefeitor_resolve.comp` (`ResolvePushConstants`).
/// `bbox_px` sits at offset 0 (16B-aligned) and `paints_bda` at offset 16 (8B-aligned) so it satisfies
/// both `scalar` and standard `std430` layout rules cleanly.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct ResolvePushConstants {
    pub bbox_px: [u32; 4],     // 16B: [x0, y0, x1, y1]
    pub paints_bda: u64,       // 8B: SceneMeta BDA
    pub mode_op_flags: u32, // 4B: [0..7]=blend, [8..11]=op_mode, [12..15]=flags, [16..31]=smask_p1
    pub opacity: f32,       // 4B
    pub dst_col_in_slot: u32, // 4B: u_rw_targets (op 0/2) or u_rw_f16 (op 1/3)
    pub dst_fg_in_slot: u32, // 4B: u_rw_f16
    pub dst_init_in_slot: u32, // 4B: u_rw_f16
    pub src_col_in_slot: u32, // 4B: u_rw_f16
    pub src_fg_in_slot: u32, // 4B: u_rw_f16
    pub src_init_in_slot: u32, // 4B: u_rw_f16
    pub out_slots_packed: u32, // 4B: lo16 = out_col_slot, hi16 = out_fg_slot
    pub clip_tex_slot: u32, // 4B: bindless u_textures[] clip mask slot (0 = none)
}

const _: () = assert!(core::mem::size_of::<ResolvePushConstants>() == 64);

/// Pack `ResolvePushConstants::mode_op_flags`.
#[inline]
pub const fn pack_resolve_mode_op_flags(
    blend_mode: u32,
    op_mode: u32,
    flags: u32,
    smask_p1: u32,
) -> u32 {
    (blend_mode & 0xFF)
        | ((op_mode & 0xF) << 8)
        | ((flags & 0xF) << 12)
        | ((smask_p1 & 0xFFFF) << 16)
}

/// Pack `PushConstants::render_flags`.
#[inline]
pub const fn pack_render_flags(
    clip_tex_idx: u32,
    ring_slot: u32,
    active_slot: u32,
    full_vp_clip_quad: bool,
) -> u32 {
    (clip_tex_idx & 0x3FFF)
        | ((ring_slot & 0x3) << 14)
        | ((active_slot & 0x3) << 16)
        | ((full_vp_clip_quad as u32) << 22)
}

/// All Vulkan 1.3/1.4 Dynamic Rendering graphics & compute PSOs compiled through `VkPipelineCache`.
pub struct VulkanPipelines {
    pub main_layout: vk::PipelineLayout,
    pub roaa_set1_layout: Option<vk::DescriptorSetLayout>,
    pub roaa_layout: Option<vk::PipelineLayout>,

    pub pso_rop_srcover_sdf: vk::Pipeline,
    pub pso_rop_srcover_slug: vk::Pipeline,
    pub pso_rop_srcover: vk::Pipeline,
    pub pso_rop_multiply_sdf: vk::Pipeline,
    pub pso_rop_multiply_slug: vk::Pipeline,
    pub pso_rop_multiply: vk::Pipeline,
    pub pso_rop_screen: vk::Pipeline,
    pub pso_clip_r8: vk::Pipeline,
    pub pso_group_mrt: vk::Pipeline,
    pub pso_elem_split: vk::Pipeline,
    pub pso_fsi_programmable: Option<vk::Pipeline>,
    pub pso_roaa_programmable: Option<vk::Pipeline>,
    pub pso_resolve_comp: vk::Pipeline,

    ctx: Arc<VulkanContext>,
}

impl VulkanPipelines {
    pub fn new(ctx: Arc<VulkanContext>, set0_layout: vk::DescriptorSetLayout) -> Result<Self> {
        let spv = ShaderBundle::select(ctx.use_shader_f16);
        let vert_sm = create_shader_module(&ctx.device, spv.vert)?;
        let rop_sm = create_shader_module(&ctx.device, spv.rop_frag)?;
        let clip_sm = create_shader_module(&ctx.device, spv.clip_frag)?;
        let group_mrt_sm = create_shader_module(&ctx.device, spv.group_mrt_frag)?;
        let elem_split_sm = create_shader_module(&ctx.device, spv.elem_split_frag)?;
        let resolve_sm = create_shader_module(&ctx.device, spv.resolve_comp)?;

        let fsi_sm = if ctx.caps.supports_fsi {
            Some(create_shader_module(&ctx.device, spv.fsi_frag)?)
        } else {
            None
        };
        let roaa_sm = if ctx.caps.supports_roaa {
            Some(create_shader_module(&ctx.device, spv.roaa_frag)?)
        } else {
            None
        };

        let pc_range = [vk::PushConstantRange::default()
            .stage_flags(
                vk::ShaderStageFlags::VERTEX
                    | vk::ShaderStageFlags::FRAGMENT
                    | vk::ShaderStageFlags::COMPUTE,
            )
            .offset(0)
            .size(64)];

        let set0_layouts = [set0_layout];
        let main_layout = unsafe {
            ctx.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set0_layouts)
                    .push_constant_ranges(&pc_range),
                None,
            )
        }
        .map_err(|e| PdfError::Gpu(format!("create main pipeline layout failed: {e}")))?;

        let (roaa_set1_layout, roaa_layout) = if ctx.caps.supports_roaa {
            let bindings: [vk::DescriptorSetLayoutBinding<'_>; 4] = core::array::from_fn(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i as u32)
                    .descriptor_type(vk::DescriptorType::INPUT_ATTACHMENT)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            });
            let set1 = unsafe {
                ctx.device.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
            }
            .map_err(|e| PdfError::Gpu(format!("create roaa set1 layout failed: {e}")))?;
            let both = [set0_layout, set1];
            let layout = unsafe {
                ctx.device.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&both)
                        .push_constant_ranges(&pc_range),
                    None,
                )
            }
            .map_err(|e| PdfError::Gpu(format!("create roaa pipeline layout failed: {e}")))?;
            (Some(set1), Some(layout))
        } else {
            (None, None)
        };

        // 1. Hardware ROP pipelines (`SrcOver`, `Multiply`, `Screen`) on `R8G8B8A8_UNORM`
        let rgba_fmt = [vk::Format::R8G8B8A8_UNORM];
        let blend_srcover = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend_multiply = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::DST_COLOR)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend_screen = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE_MINUS_DST_COLOR)
            .dst_color_blend_factor(vk::BlendFactor::ONE)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];

        let spec_map = [vk::SpecializationMapEntry {
            constant_id: 0,
            offset: 0,
            size: core::mem::size_of::<u32>(),
        }];
        let mode_sdf_bytes = 1u32.to_ne_bytes();
        let mode_slug_bytes = 2u32.to_ne_bytes();
        let mode_gen_bytes = 3u32.to_ne_bytes();
        let spec_sdf = vk::SpecializationInfo::default()
            .map_entries(&spec_map)
            .data(&mode_sdf_bytes);
        let spec_slug = vk::SpecializationInfo::default()
            .map_entries(&spec_map)
            .data(&mode_slug_bytes);
        let spec_gen = vk::SpecializationInfo::default()
            .map_entries(&spec_map)
            .data(&mode_gen_bytes);

        let pso_rop_srcover_sdf = create_graphics_pso_spec(
            &ctx,
            main_layout,
            vert_sm,
            rop_sm,
            Some(&spec_sdf),
            &rgba_fmt,
            &blend_srcover,
            vk::PipelineColorBlendStateCreateFlags::empty(),
        )?;
        let pso_rop_srcover_slug = create_graphics_pso_spec(
            &ctx,
            main_layout,
            vert_sm,
            rop_sm,
            Some(&spec_slug),
            &rgba_fmt,
            &blend_srcover,
            vk::PipelineColorBlendStateCreateFlags::empty(),
        )?;
        let pso_rop_srcover = create_graphics_pso_spec(
            &ctx,
            main_layout,
            vert_sm,
            rop_sm,
            Some(&spec_gen),
            &rgba_fmt,
            &blend_srcover,
            vk::PipelineColorBlendStateCreateFlags::empty(),
        )?;
        let pso_rop_multiply_sdf = create_graphics_pso_spec(
            &ctx,
            main_layout,
            vert_sm,
            rop_sm,
            Some(&spec_sdf),
            &rgba_fmt,
            &blend_multiply,
            vk::PipelineColorBlendStateCreateFlags::empty(),
        )?;
        let pso_rop_multiply_slug = create_graphics_pso_spec(
            &ctx,
            main_layout,
            vert_sm,
            rop_sm,
            Some(&spec_slug),
            &rgba_fmt,
            &blend_multiply,
            vk::PipelineColorBlendStateCreateFlags::empty(),
        )?;
        let pso_rop_multiply = create_graphics_pso_spec(
            &ctx,
            main_layout,
            vert_sm,
            rop_sm,
            Some(&spec_gen),
            &rgba_fmt,
            &blend_multiply,
            vk::PipelineColorBlendStateCreateFlags::empty(),
        )?;
        let pso_rop_screen = create_graphics_pso_spec(
            &ctx,
            main_layout,
            vert_sm,
            rop_sm,
            Some(&spec_gen),
            &rgba_fmt,
            &blend_screen,
            vk::PipelineColorBlendStateCreateFlags::empty(),
        )?;

        // 2. Analytical `R8_UNORM` clip mask PSO
        let r8_fmt = [vk::Format::R8_UNORM];
        let blend_replace_r = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(false)
            .color_write_mask(vk::ColorComponentFlags::R)];
        let pso_clip_r8 = create_graphics_pso(
            &ctx,
            main_layout,
            vert_sm,
            clip_sm,
            &r8_fmt,
            &blend_replace_r,
            vk::PipelineColorBlendStateCreateFlags::empty(),
        )?;

        // 3. 2-MRT `RGBA16F` coalesced Normal group PSO (`col` SrcOver + `fg_ag` One/OneMinusSrcColor)
        let f16_2mrt_fmts = [
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Format::R16G16B16A16_SFLOAT,
        ];
        let blend_group_mrt = [
            blend_srcover[0],
            vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::ONE)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_COLOR)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                .alpha_blend_op(vk::BlendOp::ADD)
                .color_write_mask(vk::ColorComponentFlags::RGBA),
        ];
        let pso_group_mrt = create_graphics_pso(
            &ctx,
            main_layout,
            vert_sm,
            group_mrt_sm,
            &f16_2mrt_fmts,
            &blend_group_mrt,
            vk::PipelineColorBlendStateCreateFlags::empty(),
        )?;

        // 4. 2-MRT `RGBA16F` split element PSO (`(cs*q, q)` + `(f_eff, 0, 0, 1)`, REPLACE)
        let blend_replace_2mrt = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(false)
            .color_write_mask(vk::ColorComponentFlags::RGBA); 2];
        let pso_elem_split = create_graphics_pso(
            &ctx,
            main_layout,
            vert_sm,
            elem_split_sm,
            &f16_2mrt_fmts,
            &blend_replace_2mrt,
            vk::PipelineColorBlendStateCreateFlags::empty(),
        )?;

        // 5. `BlendPath::FragmentShaderInterlock` PSO (0 color attachments; pure imageLoad/imageStore!)
        let pso_fsi_programmable = if let Some(fsm) = fsi_sm {
            Some(create_graphics_pso(
                &ctx,
                main_layout,
                vert_sm,
                fsm,
                &[],
                &[],
                vk::PipelineColorBlendStateCreateFlags::empty(),
            )?)
        } else {
            None
        };

        // 6. `BlendPath::TileLocalReadRoaa` PSO (4 local-read tile attachments + ROAA ordering!)
        let pso_roaa_programmable = if let (Some(rsm), Some(rlayout)) = (roaa_sm, roaa_layout) {
            let roaa_fmts = [
                vk::Format::R8G8B8A8_UNORM,
                vk::Format::R16G16B16A16_SFLOAT,
                vk::Format::R16G16B16A16_SFLOAT,
                vk::Format::R16G16B16A16_SFLOAT,
            ];
            let no_blend = [vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(false)
                .color_write_mask(vk::ColorComponentFlags::RGBA); 4];
            Some(create_graphics_pso(
                &ctx,
                rlayout,
                vert_sm,
                rsm,
                &roaa_fmts,
                &no_blend,
                vk::PipelineColorBlendStateCreateFlags::RASTERIZATION_ORDER_ATTACHMENT_ACCESS_EXT,
            )?)
        } else {
            None
        };

        // 7. Scissored `@workgroup_size(16, 16, 1)` exact ISO 32000-1 compute resolve PSO
        let entry_name = c"main";
        let comp_stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(resolve_sm)
            .name(entry_name);
        let comp_ci = [vk::ComputePipelineCreateInfo::default()
            .stage(comp_stage)
            .layout(main_layout)];
        let pso_resolve_comp = unsafe {
            ctx.device
                .create_compute_pipelines(ctx.pipeline_cache, &comp_ci, None)
        }
        .map_err(|(_, e)| PdfError::Gpu(format!("create compute resolve PSO failed: {e}")))?[0];

        unsafe {
            ctx.device.destroy_shader_module(vert_sm, None);
            ctx.device.destroy_shader_module(rop_sm, None);
            ctx.device.destroy_shader_module(clip_sm, None);
            ctx.device.destroy_shader_module(group_mrt_sm, None);
            ctx.device.destroy_shader_module(elem_split_sm, None);
            ctx.device.destroy_shader_module(resolve_sm, None);
            if let Some(m) = fsi_sm {
                ctx.device.destroy_shader_module(m, None);
            }
            if let Some(m) = roaa_sm {
                ctx.device.destroy_shader_module(m, None);
            }
        }

        Ok(Self {
            main_layout,
            roaa_set1_layout,
            roaa_layout,
            pso_rop_srcover_sdf,
            pso_rop_srcover_slug,
            pso_rop_srcover,
            pso_rop_multiply_sdf,
            pso_rop_multiply_slug,
            pso_rop_multiply,
            pso_rop_screen,
            pso_clip_r8,
            pso_group_mrt,
            pso_elem_split,
            pso_fsi_programmable,
            pso_roaa_programmable,
            pso_resolve_comp,
            ctx,
        })
    }
}

impl Drop for VulkanPipelines {
    fn drop(&mut self) {
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
            self.ctx
                .device
                .destroy_pipeline(self.pso_rop_srcover_sdf, None);
            self.ctx
                .device
                .destroy_pipeline(self.pso_rop_srcover_slug, None);
            self.ctx.device.destroy_pipeline(self.pso_rop_srcover, None);
            self.ctx
                .device
                .destroy_pipeline(self.pso_rop_multiply_sdf, None);
            self.ctx
                .device
                .destroy_pipeline(self.pso_rop_multiply_slug, None);
            self.ctx
                .device
                .destroy_pipeline(self.pso_rop_multiply, None);
            self.ctx.device.destroy_pipeline(self.pso_rop_screen, None);
            self.ctx.device.destroy_pipeline(self.pso_clip_r8, None);
            self.ctx.device.destroy_pipeline(self.pso_group_mrt, None);
            self.ctx.device.destroy_pipeline(self.pso_elem_split, None);
            self.ctx
                .device
                .destroy_pipeline(self.pso_resolve_comp, None);
            if let Some(p) = self.pso_fsi_programmable {
                self.ctx.device.destroy_pipeline(p, None);
            }
            if let Some(p) = self.pso_roaa_programmable {
                self.ctx.device.destroy_pipeline(p, None);
            }
            if let Some(l) = self.roaa_layout {
                self.ctx.device.destroy_pipeline_layout(l, None);
            }
            if let Some(l) = self.roaa_set1_layout {
                self.ctx.device.destroy_descriptor_set_layout(l, None);
            }
            self.ctx
                .device
                .destroy_pipeline_layout(self.main_layout, None);
        }
    }
}

fn create_shader_module(device: &ash::Device, words: &[u32]) -> Result<vk::ShaderModule> {
    let ci = vk::ShaderModuleCreateInfo::default().code(words);
    unsafe { device.create_shader_module(&ci, None) }
        .map_err(|e| PdfError::Gpu(format!("vkCreateShaderModule failed: {e}")))
}

fn create_graphics_pso(
    ctx: &VulkanContext,
    layout: vk::PipelineLayout,
    vert_sm: vk::ShaderModule,
    frag_sm: vk::ShaderModule,
    color_formats: &[vk::Format],
    blend_attachments: &[vk::PipelineColorBlendAttachmentState],
    blend_flags: vk::PipelineColorBlendStateCreateFlags,
) -> Result<vk::Pipeline> {
    create_graphics_pso_spec(
        ctx,
        layout,
        vert_sm,
        frag_sm,
        None,
        color_formats,
        blend_attachments,
        blend_flags,
    )
}

#[allow(clippy::too_many_arguments)]
fn create_graphics_pso_spec(
    ctx: &VulkanContext,
    layout: vk::PipelineLayout,
    vert_sm: vk::ShaderModule,
    frag_sm: vk::ShaderModule,
    frag_spec: Option<&vk::SpecializationInfo<'_>>,
    color_formats: &[vk::Format],
    blend_attachments: &[vk::PipelineColorBlendAttachmentState],
    blend_flags: vk::PipelineColorBlendStateCreateFlags,
) -> Result<vk::Pipeline> {
    let entry_name = c"main";
    let mut frag_stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::FRAGMENT)
        .module(frag_sm)
        .name(entry_name);
    if let Some(spec) = frag_spec {
        frag_stage = frag_stage.specialization_info(spec);
    }
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_sm)
            .name(entry_name),
        frag_stage,
    ];

    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_STRIP);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::CLOCKWISE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default()
        .flags(blend_flags)
        .attachments(blend_attachments);
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

    let mut rendering_ci =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(color_formats);

    let gp_ci = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisample)
        .color_blend_state(&color_blend)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .push_next(&mut rendering_ci)];

    let pipes = unsafe {
        ctx.device
            .create_graphics_pipelines(ctx.pipeline_cache, &gp_ci, None)
    }
    .map_err(|(_, e)| PdfError::Gpu(format!("vkCreateGraphicsPipelines failed: {e}")))?;
    Ok(pipes[0])
}
