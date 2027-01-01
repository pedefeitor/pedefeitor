//! `pedefeitor-wgpu` — v2 Hybrid Instanced Analytical WebGPU Renderer (`wgpu 31.0.1`) with
//! Full 1:1 CPU Parity (`DirectPathF32`, `CLIP_F32`, `CLIP_INTERSECT`, `TilingPattern`, `SMask`,
//! Non-Isolated Backdrop Removal, Knockout Groups, Unbounded Clips/Groups, `Rgba16Straight`,
//! Exact Image Downsampling, and Oversized Tiled Viewports).

pub mod shader;

#[cfg(all(target_os = "macos", feature = "metal-hal-zerocopy"))]
pub mod metal_zerocopy;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use bytemuck::{Pod, Zeroable};
use half::f16;
#[cfg(not(target_arch = "wasm32"))]
use pedefeitor_core::PageAlignedFramebuffer;
use pedefeitor_core::{
    DrawBreakCounts, GpuAuxHeader, PageAlignedSlab, PdfBlendMode, PdfError, PrimKind,
    PrimitiveInstance, Result, ViewportUniforms, prim_flags,
};
use pedefeitor_glyph::SlugAtlasSnapshot;
use pedefeitor_transduce::{
    PackedSoftMaskAtlas, PreparedGpuScene, TransducedImage, TransducedPage, compute_viewport_tiles,
};

use crate::shader::{
    BLIT_RGBA_WGSL, INSTANCED_ANALYTICAL_WGSL, generate_group_resolve_wgsl,
    generate_scissored_resolve_wgsl,
};

/// Telemetry returned by each `WgpuAnalyticalRenderer` render call.
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct RenderStats {
    pub total_instances: u32,
    pub hw_instanced_draws: u32,
    pub compute_resolve_dispatches: u32,
    pub clip_mask_passes: u32,
    pub rop_fast_path_instances: u32,
    pub programmable_blend_instances: u32,
    pub offscreen_group_spills: u32,
    pub draw_break_reasons: DrawBreakCounts,
    pub gpu_encode_submit_ns: u64,
    pub gpu_hw_exec_ns: Option<u64>,
    pub gpu_slab_bytes_used: usize,
    pub used_shader_f16: bool,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ResolveUniforms {
    bbox_px: [u32; 4],
    op_mode: u32,
    blend_mode: u32,
    flags: u32,
    smask_p1: u32,
    opacity: f32,
    zoom_x: f32,
    zoom_y: f32,
    pan_x: f32,
    pan_y: f32,
    _pad: [u32; 3],
}

const _: () = assert!(core::mem::size_of::<ResolveUniforms>() == 64);

struct FormatPipelines {
    normal: wgpu::RenderPipeline,
    multiply: wgpu::RenderPipeline,
    screen: wgpu::RenderPipeline,
}

struct GroupLayerGpu {
    col_tex: wgpu::Texture,
    col_view: wgpu::TextureView,
    fg_tex: wgpu::Texture,
    fg_view: wgpu::TextureView,
    _init_tex: wgpu::Texture,
    init_view: wgpu::TextureView,
}

#[inline]
fn inst_texture_id(inst: PrimitiveInstance) -> Option<usize> {
    match inst.kind() {
        Some(PrimKind::ImageQuad) => Some(inst.payload_a as usize),
        Some(PrimKind::TilingPattern) => Some(inst.paint_or_color as usize),
        _ => None,
    }
}

/// Hybrid Instanced Analytical WebGPU Renderer with Full 1:1 CPU Parity.
pub struct WgpuAnalyticalRenderer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    adapter_name: String,
    adapter_backend: wgpu::Backend,
    shader_f16: bool,
    max_texture_dimension_2d: u32,
    gpu_faulted: Arc<AtomicBool>,
    timestamp_query: bool,
    timestamp_inside_encoders: bool,

    scene_bgl: wgpu::BindGroupLayout,
    dynamic_bgl: wgpu::BindGroupLayout,
    rgba_pipelines: FormatPipelines,
    bgra_pipelines: FormatPipelines,
    clip_pipeline: wgpu::RenderPipeline,
    group_mrt_pipeline: wgpu::RenderPipeline,
    elem_split_pipeline: wgpu::RenderPipeline,

    resolve_in_bgl: wgpu::BindGroupLayout,
    resolve_root_out_bgl: wgpu::BindGroupLayout,
    resolve_group_out_bgl: wgpu::BindGroupLayout,
    resolve_root_pipeline: wgpu::ComputePipeline,
    resolve_group_pipeline: wgpu::ComputePipeline,

    blit_bgl: wgpu::BindGroupLayout,
    blit_bgra_pipeline: wgpu::RenderPipeline,
    blit_2mrt_f16_pipeline: wgpu::RenderPipeline,

    white_clip_view: wgpu::TextureView,
    dummy_rgba_view: wgpu::TextureView,
    dummy_rgba16f_view: wgpu::TextureView,
    dummy_1bpp_view: wgpu::TextureView,
    dummy_smask_array_view: wgpu::TextureView,
    dummy_storage_buf: wgpu::Buffer,
}

impl WgpuAnalyticalRenderer {
    /// Asynchronously initialize on the highest-performance available WebGPU adapter.
    pub async fn new_async() -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        Self::from_instance_async(&instance, None).await
    }

    /// Asynchronously initialize compatible with an optional `wgpu::Surface` (browser WebGPU canvas).
    pub async fn from_instance_async(
        instance: &wgpu::Instance,
        compatible_surface: Option<&wgpu::Surface<'_>>,
    ) -> Result<Self> {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|e| PdfError::Gpu(format!("no WebGPU adapter available: {e}")))?;
        Self::from_adapter_async(&adapter).await
    }

    /// Synchronously initialize on native platforms using `pollster`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_blocking() -> Result<Self> {
        pollster::block_on(Self::new_async())
    }

    /// Initialize from an already-selected `wgpu::Adapter`, negotiating `SHADER_F16` if available.
    pub async fn from_adapter_async(adapter: &wgpu::Adapter) -> Result<Self> {
        let info = adapter.get_info();
        let avail_features = adapter.features();
        let avail_limits = adapter.limits();

        let shader_f16 = avail_features.contains(wgpu::Features::SHADER_F16);
        let timestamp_query = avail_features.contains(wgpu::Features::TIMESTAMP_QUERY);
        let timestamp_inside_encoders =
            avail_features.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
        let mut required_features = wgpu::Features::empty();
        if shader_f16 {
            required_features |= wgpu::Features::SHADER_F16;
        }
        if timestamp_query {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        if timestamp_inside_encoders {
            required_features |= wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        }

        let mut required_limits =
            wgpu::Limits::downlevel_defaults().using_resolution(avail_limits.clone());
        required_limits.max_storage_buffers_per_shader_stage =
            avail_limits.max_storage_buffers_per_shader_stage.min(8);
        required_limits.max_storage_buffer_binding_size = avail_limits
            .max_storage_buffer_binding_size
            .min(256 * 1024 * 1024);
        required_limits.max_buffer_size = avail_limits.max_buffer_size.min(256 * 1024 * 1024);
        required_limits.max_texture_dimension_2d = avail_limits.max_texture_dimension_2d.min(8192);

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("pedefeitor_wgpu_v2_device"),
                required_features,
                required_limits,
                ..Default::default()
            })
            .await
            .map_err(|e| PdfError::Gpu(format!("request_device failed: {e}")))?;

        let max_texture_dimension_2d = device.limits().max_texture_dimension_2d;
        let gpu_faulted = Arc::new(AtomicBool::new(false));
        {
            let fault_err = Arc::clone(&gpu_faulted);
            device.on_uncaptured_error(Arc::new(move |_err| {
                fault_err.store(true, Ordering::Release);
            }));
            let fault_lost = Arc::clone(&gpu_faulted);
            device.set_device_lost_callback(move |reason, _msg| {
                if reason != wgpu::DeviceLostReason::Destroyed {
                    fault_lost.store(true, Ordering::Release);
                }
            });
        }

        #[allow(clippy::arc_with_non_send_sync)]
        let device = Arc::new(device);
        #[allow(clippy::arc_with_non_send_sync)]
        let queue = Arc::new(queue);

        let val_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

        let render_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pedefeitor_instanced_analytical_wgsl"),
            source: wgpu::ShaderSource::Wgsl(INSTANCED_ANALYTICAL_WGSL.into()),
        });
        let resolve_root_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pedefeitor_scissored_resolve_root_wgsl"),
            source: wgpu::ShaderSource::Wgsl(generate_scissored_resolve_wgsl(shader_f16).into()),
        });
        let resolve_group_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pedefeitor_scissored_resolve_group_wgsl"),
            source: wgpu::ShaderSource::Wgsl(generate_group_resolve_wgsl().into()),
        });

        let ro_storage = |binding: u32, vis: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: vis,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let uniform_entry = |binding: u32, vis: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: vis,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let tex_2d_unfilt = |binding: u32, vis: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: vis,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };

        // Group 0: 2 uniform buffers + 8 read-only storage buffers (exact WebGPU baseline limit!)
        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pedefeitor_v2_scene_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                ro_storage(1, wgpu::ShaderStages::VERTEX_FRAGMENT),
                ro_storage(2, wgpu::ShaderStages::FRAGMENT),
                ro_storage(3, wgpu::ShaderStages::FRAGMENT),
                ro_storage(4, wgpu::ShaderStages::FRAGMENT),
                ro_storage(5, wgpu::ShaderStages::FRAGMENT),
                ro_storage(6, wgpu::ShaderStages::FRAGMENT),
                ro_storage(7, wgpu::ShaderStages::FRAGMENT),
                ro_storage(8, wgpu::ShaderStages::FRAGMENT),
                uniform_entry(9, wgpu::ShaderStages::FRAGMENT),
            ],
        });

        // Group 1: Clip mask, RGBA/RGBA16F image, 1-bpp R8Uint, and R8Unorm D2Array soft-mask atlas
        let dynamic_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pedefeitor_v2_dynamic_bgl"),
            entries: &[
                tex_2d_unfilt(0, wgpu::ShaderStages::FRAGMENT),
                tex_2d_unfilt(1, wgpu::ShaderStages::FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let render_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pedefeitor_v2_render_pl"),
            bind_group_layouts: &[Some(&scene_bgl), Some(&dynamic_bgl)],
            immediate_size: 0,
        });

        let rgba_pipelines = build_format_pipelines(
            &device,
            &render_pl,
            &render_sm,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let bgra_pipelines = build_format_pipelines(
            &device,
            &render_pl,
            &render_sm,
            wgpu::TextureFormat::Bgra8Unorm,
        );

        let clip_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pedefeitor_v2_clip_r8_pipeline"),
            layout: Some(&render_pl),
            vertex: wgpu::VertexState {
                module: &render_sm,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &render_sm,
                entry_point: Some("fs_clip_mask"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::R8Unorm,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::RED,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let group_mrt_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pedefeitor_v2_group_mrt_pipeline"),
            layout: Some(&render_pl),
            vertex: wgpu::VertexState {
                module: &render_sm,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &render_sm,
                entry_point: Some("fs_group_mrt"),
                compilation_options: Default::default(),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::OneMinusSrc,
                                operation: wgpu::BlendOperation::Add,
                            },
                            alpha: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::Zero,
                                operation: wgpu::BlendOperation::Add,
                            },
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
            }),
            multiview_mask: None,
            cache: None,
        });

        let elem_split_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pedefeitor_v2_elem_split_pipeline"),
            layout: Some(&render_pl),
            vertex: wgpu::VertexState {
                module: &render_sm,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &render_sm,
                entry_point: Some("fs_elem_split"),
                compilation_options: Default::default(),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
            }),
            multiview_mask: None,
            cache: None,
        });

        // Compute resolve input BGL (Group 0) + separate output BGLs (Group 1: root vs group)
        let resolve_in_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pedefeitor_v2_resolve_in_bgl"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                uniform_entry(1, wgpu::ShaderStages::COMPUTE),
                ro_storage(2, wgpu::ShaderStages::COMPUTE),
                tex_2d_unfilt(3, wgpu::ShaderStages::COMPUTE),
                tex_2d_unfilt(4, wgpu::ShaderStages::COMPUTE),
                tex_2d_unfilt(5, wgpu::ShaderStages::COMPUTE),
                tex_2d_unfilt(6, wgpu::ShaderStages::COMPUTE),
                tex_2d_unfilt(7, wgpu::ShaderStages::COMPUTE),
                tex_2d_unfilt(8, wgpu::ShaderStages::COMPUTE),
                tex_2d_unfilt(9, wgpu::ShaderStages::COMPUTE),
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let resolve_root_out_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("pedefeitor_v2_resolve_root_out_bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                }],
            });

        let resolve_group_out_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("pedefeitor_v2_resolve_group_out_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            });

        let resolve_root_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pedefeitor_v2_resolve_root_pl"),
            bind_group_layouts: &[Some(&resolve_in_bgl), Some(&resolve_root_out_bgl)],
            immediate_size: 0,
        });
        let resolve_group_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pedefeitor_v2_resolve_group_pl"),
            bind_group_layouts: &[Some(&resolve_in_bgl), Some(&resolve_group_out_bgl)],
            immediate_size: 0,
        });

        let resolve_root_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("pedefeitor_v2_scissored_resolve_root_pipeline"),
                layout: Some(&resolve_root_pl),
                module: &resolve_root_sm,
                entry_point: Some("cs_resolve_root"),
                compilation_options: Default::default(),
                cache: None,
            });
        let resolve_group_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("pedefeitor_v2_scissored_resolve_group_pipeline"),
                layout: Some(&resolve_group_pl),
                module: &resolve_group_sm,
                entry_point: Some("cs_resolve_group"),
                compilation_options: Default::default(),
                cache: None,
            });

        let blit_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pedefeitor_blit_rgba_wgsl"),
            source: wgpu::ShaderSource::Wgsl(BLIT_RGBA_WGSL.into()),
        });
        let blit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pedefeitor_v2_blit_bgl"),
            entries: &[tex_2d_unfilt(0, wgpu::ShaderStages::FRAGMENT)],
        });
        let blit_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pedefeitor_v2_blit_pl"),
            bind_group_layouts: &[Some(&blit_bgl)],
            immediate_size: 0,
        });
        let blit_bgra_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pedefeitor_v2_blit_rgba_to_bgra"),
            layout: Some(&blit_pl),
            vertex: wgpu::VertexState {
                module: &blit_sm,
                entry_point: Some("vs_blit"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &blit_sm,
                entry_point: Some("fs_blit"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Bgra8Unorm,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let blit_2mrt_f16_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("pedefeitor_v2_blit_2mrt_f16"),
                layout: Some(&blit_pl),
                vertex: wgpu::VertexState {
                    module: &blit_sm,
                    entry_point: Some("vs_blit"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &blit_sm,
                    entry_point: Some("fs_blit_2mrt"),
                    compilation_options: Default::default(),
                    targets: &[
                        Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rgba16Float,
                            blend: Some(wgpu::BlendState::REPLACE),
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                        Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rgba16Float,
                            blend: Some(wgpu::BlendState::REPLACE),
                            write_mask: wgpu::ColorWrites::ALL,
                        }),
                    ],
                }),
                multiview_mask: None,
                cache: None,
            });

        let white_clip_view =
            create_1x1_texture(&device, &queue, wgpu::TextureFormat::R8Unorm, &[255]);
        let dummy_rgba_view = create_1x1_texture(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
            &[0, 0, 0, 0],
        );
        let dummy_rgba16f_view = create_1x1_texture(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba16Float,
            &[0u8; 8],
        );
        let dummy_1bpp_view =
            create_1x1_texture(&device, &queue, wgpu::TextureFormat::R8Uint, &[0]);
        let dummy_smask_array_view =
            upload_smask_array_texture(&device, &queue, &PackedSoftMaskAtlas::empty());

        let dummy_storage_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pedefeitor_v2_dummy_storage"),
            size: 64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        if let Some(err) = val_scope.pop().await {
            return Err(PdfError::Gpu(format!(
                "WebGPU shader/pipeline validation failed: {err}"
            )));
        }

        Ok(Self {
            device,
            queue,
            adapter_name: info.name,
            adapter_backend: info.backend,
            shader_f16,
            max_texture_dimension_2d,
            gpu_faulted,
            timestamp_query,
            timestamp_inside_encoders,
            scene_bgl,
            dynamic_bgl,
            rgba_pipelines,
            bgra_pipelines,
            clip_pipeline,
            group_mrt_pipeline,
            elem_split_pipeline,
            resolve_in_bgl,
            resolve_root_out_bgl,
            resolve_group_out_bgl,
            resolve_root_pipeline,
            resolve_group_pipeline,
            blit_bgl,
            blit_bgra_pipeline,
            blit_2mrt_f16_pipeline,
            white_clip_view,
            dummy_rgba_view,
            dummy_rgba16f_view,
            dummy_1bpp_view,
            dummy_smask_array_view,
            dummy_storage_buf,
        })
    }

    #[inline]
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    #[inline]
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    #[inline]
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    #[inline]
    pub fn adapter_backend(&self) -> wgpu::Backend {
        self.adapter_backend
    }

    #[inline]
    pub fn uses_shader_f16(&self) -> bool {
        self.shader_f16
    }

    #[inline]
    pub fn max_texture_dimension_2d(&self) -> u32 {
        self.max_texture_dimension_2d
    }

    #[inline]
    pub fn is_faulted(&self) -> bool {
        self.gpu_faulted.load(Ordering::Acquire)
    }

    /// Encode all hybrid instanced render passes + exact ISO 32000-1 resolves for `page`
    /// under `vp` targeting `root_tex`.
    #[allow(clippy::too_many_arguments)]
    fn encode_prepared_into_texture(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        page: &TransducedPage,
        prep: &PreparedGpuScene<'_>,
        vp: &ViewportUniforms,
        atlas: &SlugAtlasSnapshot,
        root_tex: &wgpu::Texture,
        root_format: wgpu::TextureFormat,
        w: u32,
        h: u32,
    ) -> RenderStats {
        let mut stats = RenderStats {
            total_instances: prep.instances().len() as u32,
            used_shader_f16: self.shader_f16,
            ..Default::default()
        };

        let vp_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pedefeitor_v2_viewport_ubo"),
            size: core::mem::size_of::<ViewportUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&vp_buf, 0, bytemuck::bytes_of(vp));

        // Merge `atlas.bands` (`[u16; 2]` = 1 `u32` each) + `atlas.curve_indices` (`u16` pairs)
        // into one `array<u32>` storage buffer so Group 0 stays strictly within 8 storage buffers!
        let bands_slice = atlas.bands.as_slice();
        let indices_bytes: &[u8] = bytemuck::cast_slice(atlas.curve_indices.as_slice());
        let idx_u32_len = indices_bytes.len().div_ceil(4);
        let merged_len = (bands_slice.len() + idx_u32_len).max(4);
        let mut merged_bands_indices = vec![0u32; merged_len];
        for (dst, &[a, b]) in merged_bands_indices.iter_mut().zip(bands_slice.iter()) {
            *dst = (a as u32) | ((b as u32) << 16);
        }
        let slug_indices_u32_offset = bands_slice.len() as u32;
        if !indices_bytes.is_empty() {
            let dst_bytes: &mut [u8] =
                bytemuck::cast_slice_mut(&mut merged_bands_indices[bands_slice.len()..]);
            dst_bytes[..indices_bytes.len()].copy_from_slice(indices_bytes);
        }
        let bands_indices_buf = self.upload_u32_slice(&merged_bands_indices, "slug_bands_indices");

        let mut aux_hdr = prep.aux_header;
        aux_hdr.slug_indices_u32_offset = slug_indices_u32_offset;
        let aux_hdr_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pedefeitor_v2_aux_hdr_ubo"),
            size: core::mem::size_of::<GpuAuxHeader>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&aux_hdr_buf, 0, bytemuck::bytes_of(&aux_hdr));

        let inst_buf = self.upload_slab_or_dummy(prep.instances_slab(), "instances");
        let xform_buf = self.upload_slab_or_dummy(&page.transforms, "transforms");
        let hdr_buf = self.upload_slab_or_dummy(&atlas.headers, "slug_headers");
        let curve_buf = self.upload_slab_or_dummy(&atlas.curves_f16, "slug_curves");
        let paint_buf = self.upload_slab_or_dummy(prep.paints_slab(), "paints");
        let lut_buf = self.upload_slab_or_dummy(&page.shading_colors, "shading_lut");
        let aux_buf = self.upload_slab_or_dummy(&prep.aux_u32, "aux_u32");

        let scene_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pedefeitor_v2_scene_bg"),
            layout: &self.scene_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: vp_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: inst_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: xform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: hdr_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: bands_indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: curve_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: paint_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: lut_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: aux_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: aux_hdr_buf.as_entire_binding(),
                },
            ],
        });

        // Upload page images + periodic tiling tiles (preserving Rgba16Straight as Rgba16Float!)
        let mut img_rgba_views: Vec<Option<wgpu::TextureView>> =
            Vec::with_capacity(prep.total_image_count());
        let mut img_1bpp_views: Vec<Option<wgpu::TextureView>> =
            Vec::with_capacity(prep.total_image_count());
        for img in prep.all_images() {
            match img {
                TransducedImage::Rgba8 {
                    width,
                    height,
                    data,
                    ..
                } => {
                    let view = self.upload_rgba8_texture(*width, *height, data.as_slice());
                    img_rgba_views.push(Some(view));
                    img_1bpp_views.push(None);
                }
                TransducedImage::Rgba16Straight {
                    width,
                    height,
                    data,
                    ..
                } => {
                    // Convert straight u16 [0..65535] -> Rgba16Float [0.0..1.0] (preserves straight RGB!)
                    let sl = data.as_slice();
                    let mut f16_data = Vec::with_capacity(sl.len());
                    const INV65535: f32 = 1.0 / 65535.0;
                    for &v in sl {
                        f16_data.push(f16::from_f32(v as f32 * INV65535).to_bits());
                    }
                    let view = self.upload_rgba16f_texture(*width, *height, &f16_data);
                    img_rgba_views.push(Some(view));
                    img_1bpp_views.push(None);
                }
                TransducedImage::Bilevel1Bpp {
                    height,
                    row_stride_bytes,
                    data,
                    ..
                } => {
                    let view =
                        self.upload_1bpp_texture(*row_stride_bytes, *height, data.as_slice());
                    img_1bpp_views.push(Some(view));
                    img_rgba_views.push(None);
                }
            }
        }

        let smask_view_owned = if prep.smask_atlas.records.is_empty() {
            None
        } else {
            Some(upload_smask_array_texture(
                &self.device,
                &self.queue,
                &prep.smask_atlas,
            ))
        };
        let smask_view: &wgpu::TextureView = smask_view_owned
            .as_ref()
            .unwrap_or(&self.dummy_smask_array_view);

        // Clear root texture to `vp.bg_rgba8`
        let root_view = root_tex.create_view(&Default::default());
        let bg = vp.bg_rgba8.to_le_bytes();
        let bg_opaque = bg[3] == 255;
        let clear_bg = wgpu::Color {
            r: bg[0] as f64 / 255.0,
            g: bg[1] as f64 / 255.0,
            b: bg[2] as f64 / 255.0,
            a: bg[3] as f64 / 255.0,
        };
        {
            let _clear_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pedefeitor_v2_clear_root"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &root_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_bg),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
        }

        let insts = prep.instances();
        if insts.is_empty() {
            return stats;
        }

        #[derive(Copy, Clone)]
        struct GroupState {
            slot: usize, // 1-based index into `group_layers`
            isolated: bool,
            knockout: bool,
        }

        let mut clip_textures: Vec<(wgpu::Texture, wgpu::TextureView)> = Vec::new();
        let mut clip_scratch: Option<(wgpu::Texture, wgpu::TextureView)> = None;
        let mut clip_depth: usize = 0;

        let mut group_layers: Vec<GroupLayerGpu> = Vec::new();
        let mut group_stack: Vec<GroupState> = Vec::new();

        let mut resolve_dst_root_copy: Option<(wgpu::Texture, wgpu::TextureView)> = None;
        let mut resolve_dst_col_copy: Option<(wgpu::Texture, wgpu::TextureView)> = None;
        let mut resolve_dst_fg_copy: Option<(wgpu::Texture, wgpu::TextureView)> = None;
        let mut resolve_src_col: Option<(wgpu::Texture, wgpu::TextureView)> = None;
        let mut resolve_src_shape: Option<(wgpu::Texture, wgpu::TextureView)> = None;

        let pipelines_for = |fmt: wgpu::TextureFormat| -> &FormatPipelines {
            if fmt == wgpu::TextureFormat::Bgra8Unorm {
                &self.bgra_pipelines
            } else {
                &self.rgba_pipelines
            }
        };

        let mut i = 0usize;
        while i < insts.len() {
            let inst = insts[i];
            let Some(kind) = inst.kind() else {
                i += 1;
                continue;
            };

            match kind {
                PrimKind::ClipPush => {
                    stats.draw_break_reasons.clip_mask_push += 1;
                    let is_intersect = (inst.flags() & prim_flags::CLIP_INTERSECT) != 0;
                    if is_intersect && clip_depth > 0 {
                        let top = clip_depth - 1;
                        let (_, scratch_view) = clip_scratch
                            .get_or_insert_with(|| self.create_clip_r8_texture(w, h));
                        let parent_clip_view = &clip_textures[top].1;
                        let dyn_bg = self.make_dynamic_bg(
                            parent_clip_view,
                            &self.dummy_rgba_view,
                            &self.dummy_1bpp_view,
                            smask_view,
                        );
                        {
                            let mut pass =
                                encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                    label: Some("pedefeitor_v2_clip_intersect"),
                                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                        view: scratch_view,
                                        depth_slice: None,
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                            store: wgpu::StoreOp::Store,
                                        },
                                    })],
                                    depth_stencil_attachment: None,
                                    ..Default::default()
                                });
                            pass.set_pipeline(&self.clip_pipeline);
                            pass.set_bind_group(0, &scene_bg, &[]);
                            pass.set_bind_group(1, &dyn_bg, &[]);
                            pass.draw(0..4, (i as u32)..((i + 1) as u32));
                        }
                        if let Some(ref mut sc) = clip_scratch {
                            std::mem::swap(&mut clip_textures[top], sc);
                        }
                    } else {
                        if clip_depth >= clip_textures.len() {
                            clip_textures.push(self.create_clip_r8_texture(w, h));
                        }
                        let parent_clip_view: &wgpu::TextureView = if clip_depth == 0 {
                            &self.white_clip_view
                        } else {
                            &clip_textures[clip_depth - 1].1
                        };
                        let dyn_bg = self.make_dynamic_bg(
                            parent_clip_view,
                            &self.dummy_rgba_view,
                            &self.dummy_1bpp_view,
                            smask_view,
                        );
                        let child_view = &clip_textures[clip_depth].1;
                        {
                            let mut pass =
                                encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                    label: Some("pedefeitor_v2_clip_push"),
                                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                        view: child_view,
                                        depth_slice: None,
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                            store: wgpu::StoreOp::Store,
                                        },
                                    })],
                                    depth_stencil_attachment: None,
                                    ..Default::default()
                                });
                            pass.set_pipeline(&self.clip_pipeline);
                            pass.set_bind_group(0, &scene_bg, &[]);
                            pass.set_bind_group(1, &dyn_bg, &[]);
                            pass.draw(0..4, (i as u32)..((i + 1) as u32));
                        }
                        clip_depth += 1;
                    }
                    stats.clip_mask_passes += 1;
                    i += 1;
                }
                PrimKind::ClipPop => {
                    clip_depth = clip_depth.saturating_sub(1);
                    i += 1;
                }
                PrimKind::GroupPush => {
                    stats.draw_break_reasons.group_push += 1;
                    stats.offscreen_group_spills += 1;
                    let slot = group_stack.len() + 1;
                    while group_layers.len() < slot {
                        group_layers.push(self.create_group_layer(w, h));
                    }
                    let gidx = slot - 1;
                    let isolated = (inst.flags() & prim_flags::ISOLATED_GROUP) != 0;
                    let knockout = (inst.flags() & prim_flags::KNOCKOUT_GROUP) != 0;

                    // Clear `fg` to (0,0), and clear `col` & `init` when isolated
                    {
                        let g = &group_layers[gidx];
                        let clear_atts: Vec<Option<wgpu::RenderPassColorAttachment<'_>>> =
                            if isolated {
                                vec![
                                    Some(wgpu::RenderPassColorAttachment {
                                        view: &g.fg_view,
                                        depth_slice: None,
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                            store: wgpu::StoreOp::Store,
                                        },
                                    }),
                                    Some(wgpu::RenderPassColorAttachment {
                                        view: &g.col_view,
                                        depth_slice: None,
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                            store: wgpu::StoreOp::Store,
                                        },
                                    }),
                                    Some(wgpu::RenderPassColorAttachment {
                                        view: &g.init_view,
                                        depth_slice: None,
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                            store: wgpu::StoreOp::Store,
                                        },
                                    }),
                                ]
                            } else {
                                vec![Some(wgpu::RenderPassColorAttachment {
                                    view: &g.fg_view,
                                    depth_slice: None,
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                        store: wgpu::StoreOp::Store,
                                    },
                                })]
                            };
                        let _clear = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("pedefeitor_v2_clear_group"),
                            color_attachments: &clear_atts,
                            depth_stencil_attachment: None,
                            ..Default::default()
                        });
                    }

                    if !isolated {
                        // ISO 32000-1 §11.4.6: non-isolated group inside knockout parent inherits
                        // parent's initial backdrop `(C_0, α_0)`!
                        let src_view: &wgpu::TextureView = match group_stack.last() {
                            None => &root_view,
                            Some(parent) if parent.knockout => {
                                &group_layers[parent.slot - 1].init_view
                            }
                            Some(parent) => &group_layers[parent.slot - 1].col_view,
                        };
                        let bbox = decode_bbox_px_vp(vp, inst.bbox_q12_4, w, h);
                        let copy_box = if bbox[2] > bbox[0] && bbox[3] > bbox[1] {
                            bbox
                        } else {
                            [0, 0, w, h]
                        };
                        let blit_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("pedefeitor_v2_group_backdrop_bg"),
                            layout: &self.blit_bgl,
                            entries: &[wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(src_view),
                            }],
                        });
                        let g = &group_layers[gidx];
                        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("pedefeitor_v2_copy_group_backdrop"),
                            color_attachments: &[
                                Some(wgpu::RenderPassColorAttachment {
                                    view: &g.col_view,
                                    depth_slice: None,
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Load,
                                        store: wgpu::StoreOp::Store,
                                    },
                                }),
                                Some(wgpu::RenderPassColorAttachment {
                                    view: &g.init_view,
                                    depth_slice: None,
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Load,
                                        store: wgpu::StoreOp::Store,
                                    },
                                }),
                            ],
                            depth_stencil_attachment: None,
                            ..Default::default()
                        });
                        pass.set_scissor_rect(
                            copy_box[0],
                            copy_box[1],
                            copy_box[2] - copy_box[0],
                            copy_box[3] - copy_box[1],
                        );
                        pass.set_pipeline(&self.blit_2mrt_f16_pipeline);
                        pass.set_bind_group(0, &blit_bg, &[]);
                        pass.draw(0..3, 0..1);
                    }

                    group_stack.push(GroupState {
                        slot,
                        isolated,
                        knockout,
                    });
                    i += 1;
                }
                PrimKind::GroupPop => {
                    if let Some(child) = group_stack.pop() {
                        let bbox = decode_bbox_px_vp(vp, inst.bbox_q12_4, w, h);
                        if bbox[2] > bbox[0] && bbox[3] > bbox[1] {
                            let cidx = child.slot - 1;
                            let parent_opt = group_stack.last().copied();
                            let opacity = f16::from_bits(inst.aux_f16[1]).to_f32().clamp(0.0, 1.0);
                            let smask_p1 = inst.smask_idx_plus1() as u32;
                            let clip_view: &wgpu::TextureView = if clip_depth == 0 {
                                &self.white_clip_view
                            } else {
                                &clip_textures[clip_depth - 1].1
                            };

                            let mut rp_flags = 0u32;
                            if child.isolated {
                                rp_flags |= 1 << 0;
                            }
                            if parent_opt.is_some_and(|p| p.knockout) {
                                rp_flags |= 1 << 1;
                            }
                            if clip_depth > 0 {
                                rp_flags |= 1 << 2;
                            }
                            if smask_p1 > 0 {
                                rp_flags |= 1 << 3;
                            }

                            let ubo = ResolveUniforms {
                                bbox_px: bbox,
                                op_mode: if parent_opt.is_some() { 3 } else { 2 },
                                blend_mode: inst.blend_mode() as u32,
                                flags: rp_flags,
                                smask_p1,
                                opacity,
                                zoom_x: vp.zoom_pan[0],
                                zoom_y: vp.zoom_pan[1],
                                pan_x: vp.zoom_pan[2],
                                pan_y: vp.zoom_pan[3],
                                _pad: [0; 3],
                            };

                            if let Some(p) = parent_opt {
                                let pidx = p.slot - 1;
                                let (dc_tex, dc_view) = resolve_dst_col_copy.get_or_insert_with(
                                    || self.create_rgba16f_layer(w, h, "pedefeitor_v2_dst_col_cp"),
                                );
                                let (df_tex, df_view) = resolve_dst_fg_copy.get_or_insert_with(
                                    || self.create_rgba16f_layer(w, h, "pedefeitor_v2_dst_fg_cp"),
                                );
                                copy_subrect(encoder, &group_layers[pidx].col_tex, dc_tex, bbox);
                                copy_subrect(encoder, &group_layers[pidx].fg_tex, df_tex, bbox);
                                self.dispatch_resolve_group(
                                    encoder,
                                    &ubo,
                                    &aux_hdr_buf,
                                    &aux_buf,
                                    dc_view,
                                    df_view,
                                    &group_layers[pidx].init_view,
                                    &group_layers[cidx].col_view,
                                    &group_layers[cidx].fg_view,
                                    &group_layers[cidx].init_view,
                                    clip_view,
                                    smask_view,
                                    &group_layers[pidx].col_view,
                                    &group_layers[pidx].fg_view,
                                );
                            } else {
                                let (dr_tex, dr_view) = resolve_dst_root_copy.get_or_insert_with(
                                    || {
                                        let t = self.create_rgba_layer_texture(
                                            w,
                                            h,
                                            "pedefeitor_v2_resolve_dst_root",
                                        );
                                        let v = t.create_view(&Default::default());
                                        (t, v)
                                    },
                                );
                                copy_subrect(encoder, root_tex, dr_tex, bbox);
                                self.dispatch_resolve_root(
                                    encoder,
                                    &ubo,
                                    &aux_hdr_buf,
                                    &aux_buf,
                                    dr_view,
                                    &self.dummy_rgba16f_view,
                                    &self.dummy_rgba16f_view,
                                    &group_layers[cidx].col_view,
                                    &group_layers[cidx].fg_view,
                                    &group_layers[cidx].init_view,
                                    clip_view,
                                    smask_view,
                                    &root_view,
                                );
                            }
                            stats.compute_resolve_dispatches += 1;
                        }
                    }
                    i += 1;
                }
                _ => {
                    let cur_grp = group_stack.last().copied();
                    let blend = inst.blend_mode();
                    let active_clip_view: &wgpu::TextureView = if clip_depth == 0 {
                        &self.white_clip_view
                    } else {
                        &clip_textures[clip_depth - 1].1
                    };

                    let can_hw_root = cur_grp.is_none()
                        && (blend == PdfBlendMode::Normal
                            || blend == PdfBlendMode::Screen
                            || (blend == PdfBlendMode::Multiply && bg_opaque));
                    let can_hw_group =
                        cur_grp.is_some_and(|g| !g.knockout) && blend == PdfBlendMode::Normal;

                    if can_hw_root || can_hw_group {
                        let run_start = i;
                        let mut active_img: Option<usize> = None;
                        let mut run_end = i;
                        while run_end < insts.len() {
                            let cur = insts[run_end];
                            let Some(ck) = cur.kind() else {
                                break;
                            };
                            if matches!(
                                ck,
                                PrimKind::ClipPush
                                    | PrimKind::ClipPop
                                    | PrimKind::GroupPush
                                    | PrimKind::GroupPop
                            ) {
                                break;
                            }
                            if cur.blend_mode() != blend {
                                stats.draw_break_reasons.blend_change += 1;
                                break;
                            }
                            if let Some(img_id) = inst_texture_id(cur) {
                                if let Some(prev_id) = active_img
                                    && prev_id != img_id
                                {
                                    stats.draw_break_reasons.texture_barrier += 1;
                                    break;
                                }
                                active_img = Some(img_id);
                            }
                            run_end += 1;
                        }

                        let (rgba_view, bpp_view) = match active_img {
                            Some(id) => (
                                img_rgba_views
                                    .get(id)
                                    .and_then(|o| o.as_ref())
                                    .unwrap_or(&self.dummy_rgba_view),
                                img_1bpp_views
                                    .get(id)
                                    .and_then(|o| o.as_ref())
                                    .unwrap_or(&self.dummy_1bpp_view),
                            ),
                            None => (&self.dummy_rgba_view, &self.dummy_1bpp_view),
                        };
                        let dyn_bg =
                            self.make_dynamic_bg(active_clip_view, rgba_view, bpp_view, smask_view);

                        if let Some(g) = cur_grp {
                            let gidx = g.slot - 1;
                            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                label: Some("pedefeitor_v2_hw_group_mrt_run"),
                                color_attachments: &[
                                    Some(wgpu::RenderPassColorAttachment {
                                        view: &group_layers[gidx].col_view,
                                        depth_slice: None,
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: wgpu::LoadOp::Load,
                                            store: wgpu::StoreOp::Store,
                                        },
                                    }),
                                    Some(wgpu::RenderPassColorAttachment {
                                        view: &group_layers[gidx].fg_view,
                                        depth_slice: None,
                                        resolve_target: None,
                                        ops: wgpu::Operations {
                                            load: wgpu::LoadOp::Load,
                                            store: wgpu::StoreOp::Store,
                                        },
                                    }),
                                ],
                                depth_stencil_attachment: None,
                                ..Default::default()
                            });
                            pass.set_pipeline(&self.group_mrt_pipeline);
                            pass.set_bind_group(0, &scene_bg, &[]);
                            pass.set_bind_group(1, &dyn_bg, &[]);
                            pass.draw(0..4, (run_start as u32)..(run_end as u32));
                        } else {
                            let fp = pipelines_for(root_format);
                            let pipe = match blend {
                                PdfBlendMode::Multiply => &fp.multiply,
                                PdfBlendMode::Screen => &fp.screen,
                                _ => &fp.normal,
                            };
                            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                label: Some("pedefeitor_v2_hw_instanced_run"),
                                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                    view: &root_view,
                                    depth_slice: None,
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Load,
                                        store: wgpu::StoreOp::Store,
                                    },
                                })],
                                depth_stencil_attachment: None,
                                ..Default::default()
                            });
                            pass.set_pipeline(pipe);
                            pass.set_bind_group(0, &scene_bg, &[]);
                            pass.set_bind_group(1, &dyn_bg, &[]);
                            pass.draw(0..4, (run_start as u32)..(run_end as u32));
                        }
                        stats.hw_instanced_draws += 1;
                        stats.rop_fast_path_instances += (run_end - run_start) as u32;
                        i = run_end;
                    } else {
                        // Exact 2-MRT split element raster + scissored ISO 32000-1 compute resolve!
                        let bbox = decode_bbox_px_vp(vp, inst.bbox_q12_4, w, h);
                        if bbox[2] > bbox[0] && bbox[3] > bbox[1] {
                            let (_, sc_view) = resolve_src_col.get_or_insert_with(|| {
                                self.create_rgba16f_layer(w, h, "pedefeitor_v2_src_col")
                            });
                            let (_, ss_view) = resolve_src_shape.get_or_insert_with(|| {
                                self.create_rgba16f_layer(w, h, "pedefeitor_v2_src_shape")
                            });
                            let (rgba_view, bpp_view) = match inst_texture_id(inst) {
                                Some(id) => (
                                    img_rgba_views
                                        .get(id)
                                        .and_then(|o| o.as_ref())
                                        .unwrap_or(&self.dummy_rgba_view),
                                    img_1bpp_views
                                        .get(id)
                                        .and_then(|o| o.as_ref())
                                        .unwrap_or(&self.dummy_1bpp_view),
                                ),
                                None => (&self.dummy_rgba_view, &self.dummy_1bpp_view),
                            };
                            let dyn_bg = self.make_dynamic_bg(
                                active_clip_view,
                                rgba_view,
                                bpp_view,
                                smask_view,
                            );

                            {
                                let mut pass =
                                    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                        label: Some("pedefeitor_v2_elem_split_render"),
                                        color_attachments: &[
                                            Some(wgpu::RenderPassColorAttachment {
                                                view: sc_view,
                                                depth_slice: None,
                                                resolve_target: None,
                                                ops: wgpu::Operations {
                                                    load: wgpu::LoadOp::Clear(
                                                        wgpu::Color::TRANSPARENT,
                                                    ),
                                                    store: wgpu::StoreOp::Store,
                                                },
                                            }),
                                            Some(wgpu::RenderPassColorAttachment {
                                                view: ss_view,
                                                depth_slice: None,
                                                resolve_target: None,
                                                ops: wgpu::Operations {
                                                    load: wgpu::LoadOp::Clear(
                                                        wgpu::Color::TRANSPARENT,
                                                    ),
                                                    store: wgpu::StoreOp::Store,
                                                },
                                            }),
                                        ],
                                        depth_stencil_attachment: None,
                                        ..Default::default()
                                    });
                                pass.set_scissor_rect(
                                    bbox[0],
                                    bbox[1],
                                    bbox[2] - bbox[0],
                                    bbox[3] - bbox[1],
                                );
                                pass.set_pipeline(&self.elem_split_pipeline);
                                pass.set_bind_group(0, &scene_bg, &[]);
                                pass.set_bind_group(1, &dyn_bg, &[]);
                                pass.draw(0..4, (i as u32)..((i + 1) as u32));
                            }

                            if let Some(g) = cur_grp {
                                let gidx = g.slot - 1;
                                let (dc_tex, dc_view) = resolve_dst_col_copy.get_or_insert_with(
                                    || self.create_rgba16f_layer(w, h, "pedefeitor_v2_dst_col_cp"),
                                );
                                let (df_tex, df_view) = resolve_dst_fg_copy.get_or_insert_with(
                                    || self.create_rgba16f_layer(w, h, "pedefeitor_v2_dst_fg_cp"),
                                );
                                copy_subrect(encoder, &group_layers[gidx].col_tex, dc_tex, bbox);
                                copy_subrect(encoder, &group_layers[gidx].fg_tex, df_tex, bbox);
                                let ubo = ResolveUniforms {
                                    bbox_px: bbox,
                                    op_mode: 1,
                                    blend_mode: blend as u32,
                                    flags: u32::from(g.knockout) << 1,
                                    smask_p1: 0,
                                    opacity: 1.0,
                                    zoom_x: vp.zoom_pan[0],
                                    zoom_y: vp.zoom_pan[1],
                                    pan_x: vp.zoom_pan[2],
                                    pan_y: vp.zoom_pan[3],
                                    _pad: [0; 3],
                                };
                                self.dispatch_resolve_group(
                                    encoder,
                                    &ubo,
                                    &aux_hdr_buf,
                                    &aux_buf,
                                    dc_view,
                                    df_view,
                                    &group_layers[gidx].init_view,
                                    sc_view,
                                    ss_view,
                                    &self.dummy_rgba16f_view,
                                    &self.white_clip_view,
                                    smask_view,
                                    &group_layers[gidx].col_view,
                                    &group_layers[gidx].fg_view,
                                );
                            } else {
                                let (dr_tex, dr_view) = resolve_dst_root_copy.get_or_insert_with(
                                    || {
                                        let t = self.create_rgba_layer_texture(
                                            w,
                                            h,
                                            "pedefeitor_v2_resolve_dst_root",
                                        );
                                        let v = t.create_view(&Default::default());
                                        (t, v)
                                    },
                                );
                                copy_subrect(encoder, root_tex, dr_tex, bbox);
                                let ubo = ResolveUniforms {
                                    bbox_px: bbox,
                                    op_mode: 0,
                                    blend_mode: blend as u32,
                                    flags: 0,
                                    smask_p1: 0,
                                    opacity: 1.0,
                                    zoom_x: vp.zoom_pan[0],
                                    zoom_y: vp.zoom_pan[1],
                                    pan_x: vp.zoom_pan[2],
                                    pan_y: vp.zoom_pan[3],
                                    _pad: [0; 3],
                                };
                                self.dispatch_resolve_root(
                                    encoder,
                                    &ubo,
                                    &aux_hdr_buf,
                                    &aux_buf,
                                    dr_view,
                                    &self.dummy_rgba16f_view,
                                    &self.dummy_rgba16f_view,
                                    sc_view,
                                    ss_view,
                                    &self.dummy_rgba16f_view,
                                    &self.white_clip_view,
                                    smask_view,
                                    &root_view,
                                );
                            }
                            stats.hw_instanced_draws += 1;
                            stats.compute_resolve_dispatches += 1;
                            stats.programmable_blend_instances += 1;
                            stats.draw_break_reasons.blend_change += 1;
                        }
                        i += 1;
                    }
                }
            }
        }

        stats
    }

    #[allow(clippy::too_many_arguments)]
    fn make_resolve_in_bg(
        &self,
        ubo: &ResolveUniforms,
        aux_hdr_buf: &wgpu::Buffer,
        aux_buf: &wgpu::Buffer,
        dst_col_in: &wgpu::TextureView,
        dst_fg_in: &wgpu::TextureView,
        dst_init_in: &wgpu::TextureView,
        src_col_in: &wgpu::TextureView,
        src_fg_in: &wgpu::TextureView,
        src_init_in: &wgpu::TextureView,
        clip_view: &wgpu::TextureView,
        smask_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        let ubo_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pedefeitor_v2_resolve_ubo"),
            size: core::mem::size_of::<ResolveUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&ubo_buf, 0, bytemuck::bytes_of(ubo));

        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pedefeitor_v2_resolve_in_bg"),
            layout: &self.resolve_in_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubo_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: aux_hdr_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: aux_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(dst_col_in),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(dst_fg_in),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(dst_init_in),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(src_col_in),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(src_fg_in),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(src_init_in),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(clip_view),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(smask_view),
                },
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_resolve_root(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ubo: &ResolveUniforms,
        aux_hdr_buf: &wgpu::Buffer,
        aux_buf: &wgpu::Buffer,
        dst_col_in: &wgpu::TextureView,
        dst_fg_in: &wgpu::TextureView,
        dst_init_in: &wgpu::TextureView,
        src_col_in: &wgpu::TextureView,
        src_fg_in: &wgpu::TextureView,
        src_init_in: &wgpu::TextureView,
        clip_view: &wgpu::TextureView,
        smask_view: &wgpu::TextureView,
        root_out_view: &wgpu::TextureView,
    ) {
        let in_bg = self.make_resolve_in_bg(
            ubo,
            aux_hdr_buf,
            aux_buf,
            dst_col_in,
            dst_fg_in,
            dst_init_in,
            src_col_in,
            src_fg_in,
            src_init_in,
            clip_view,
            smask_view,
        );
        let out_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pedefeitor_v2_resolve_root_out_bg"),
            layout: &self.resolve_root_out_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(root_out_view),
            }],
        });
        let wg_x = (ubo.bbox_px[2] - ubo.bbox_px[0]).div_ceil(16).max(1);
        let wg_y = (ubo.bbox_px[3] - ubo.bbox_px[1]).div_ceil(16).max(1);
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("pedefeitor_v2_scissored_resolve_root"),
            ..Default::default()
        });
        cpass.set_pipeline(&self.resolve_root_pipeline);
        cpass.set_bind_group(0, &in_bg, &[]);
        cpass.set_bind_group(1, &out_bg, &[]);
        cpass.dispatch_workgroups(wg_x, wg_y, 1);
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_resolve_group(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ubo: &ResolveUniforms,
        aux_hdr_buf: &wgpu::Buffer,
        aux_buf: &wgpu::Buffer,
        dst_col_in: &wgpu::TextureView,
        dst_fg_in: &wgpu::TextureView,
        dst_init_in: &wgpu::TextureView,
        src_col_in: &wgpu::TextureView,
        src_fg_in: &wgpu::TextureView,
        src_init_in: &wgpu::TextureView,
        clip_view: &wgpu::TextureView,
        smask_view: &wgpu::TextureView,
        grp_col_out: &wgpu::TextureView,
        grp_fg_out: &wgpu::TextureView,
    ) {
        let in_bg = self.make_resolve_in_bg(
            ubo,
            aux_hdr_buf,
            aux_buf,
            dst_col_in,
            dst_fg_in,
            dst_init_in,
            src_col_in,
            src_fg_in,
            src_init_in,
            clip_view,
            smask_view,
        );
        let out_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pedefeitor_v2_resolve_group_out_bg"),
            layout: &self.resolve_group_out_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(grp_col_out),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(grp_fg_out),
                },
            ],
        });
        let wg_x = (ubo.bbox_px[2] - ubo.bbox_px[0]).div_ceil(16).max(1);
        let wg_y = (ubo.bbox_px[3] - ubo.bbox_px[1]).div_ceil(16).max(1);
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("pedefeitor_v2_scissored_resolve_group"),
            ..Default::default()
        });
        cpass.set_pipeline(&self.resolve_group_pipeline);
        cpass.set_bind_group(0, &in_bg, &[]);
        cpass.set_bind_group(1, &out_bg, &[]);
        cpass.dispatch_workgroups(wg_x, wg_y, 1);
    }

    /// Render a `TransducedPage` directly into an existing GPU `wgpu::Texture` (e.g. browser WebGPU canvas).
    pub fn render_page_to_surface_texture(
        &self,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
        surface_tex: &wgpu::Texture,
        surface_format: wgpu::TextureFormat,
    ) -> Result<RenderStats> {
        let w = (page.viewport.viewport_size_px[0].round() as u32).max(1);
        let h = (page.viewport.viewport_size_px[1].round() as u32).max(1);
        let prep = PreparedGpuScene::prepare(page, self.max_texture_dimension_2d);
        let bg_opaque = page.viewport.bg_rgba8.to_le_bytes()[3] == 255;

        let needs_compute_resolve = page.has_non_separable_blend
            || prep.reqs.effective_max_group_depth > 0
            || prep.instances().iter().any(|inst| match inst.blend_mode() {
                PdfBlendMode::Normal | PdfBlendMode::Screen => false,
                PdfBlendMode::Multiply => !bg_opaque,
                _ => true,
            });
        let needs_rgba_backing = needs_compute_resolve
            || (surface_format != wgpu::TextureFormat::Rgba8Unorm
                && surface_format != wgpu::TextureFormat::Bgra8Unorm);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pedefeitor_v2_surface_encoder"),
            });

        let stats = if !needs_rgba_backing {
            self.encode_prepared_into_texture(
                &mut encoder,
                page,
                &prep,
                &page.viewport,
                atlas,
                surface_tex,
                surface_format,
                w,
                h,
            )
        } else {
            let internal = self.create_rgba_layer_texture(w, h, "pedefeitor_v2_surface_backing");
            let st = self.encode_prepared_into_texture(
                &mut encoder,
                page,
                &prep,
                &page.viewport,
                atlas,
                &internal,
                wgpu::TextureFormat::Rgba8Unorm,
                w,
                h,
            );
            let copy_w = w.min(surface_tex.width());
            let copy_h = h.min(surface_tex.height());
            if surface_format == wgpu::TextureFormat::Rgba8Unorm {
                encoder.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &internal,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: surface_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d {
                        width: copy_w,
                        height: copy_h,
                        depth_or_array_layers: 1,
                    },
                );
            } else if surface_format == wgpu::TextureFormat::Bgra8Unorm {
                let internal_view = internal.create_view(&Default::default());
                let surface_view = surface_tex.create_view(&Default::default());
                let blit_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("pedefeitor_v2_blit_bg"),
                    layout: &self.blit_bgl,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&internal_view),
                    }],
                });
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("pedefeitor_v2_blit_rgba_to_bgra_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &surface_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    ..Default::default()
                });
                pass.set_pipeline(&self.blit_bgra_pipeline);
                pass.set_bind_group(0, &blit_bg, &[]);
                pass.draw(0..3, 0..1);
            } else {
                return Err(PdfError::Gpu(format!(
                    "unsupported WebGPU surface format: {surface_format:?}"
                )));
            }
            st
        };

        self.queue.submit([encoder.finish()]);
        Ok(stats)
    }

    /// Render a `TransducedPage` asynchronously into `dst_rgba`, automatically switching to
    /// GPU tiled-viewport stitching when `(w, h)` exceeds `max_texture_dimension_2d`.
    pub async fn render_page_into_slice_async(
        &self,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
        dst_rgba: &mut [u8],
    ) -> Result<RenderStats> {
        let w = (page.viewport.viewport_size_px[0].round() as u32).max(1);
        let h = (page.viewport.viewport_size_px[1].round() as u32).max(1);
        if w > self.max_texture_dimension_2d || h > self.max_texture_dimension_2d {
            return self
                .render_page_tiled_into_slice_async(
                    page,
                    atlas,
                    dst_rgba,
                    self.max_texture_dimension_2d.min(4096),
                )
                .await;
        }
        let prep = PreparedGpuScene::prepare(page, self.max_texture_dimension_2d);
        self.render_single_viewport_into_slice_async(page, &prep, &page.viewport, atlas, dst_rgba)
            .await
    }

    /// Render `page` using explicit `max_tile_dim` GPU viewport tiles stitched into `dst_rgba`.
    pub async fn render_page_tiled_into_slice_async(
        &self,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
        dst_rgba: &mut [u8],
        max_tile_dim: u32,
    ) -> Result<RenderStats> {
        let full_w = (page.viewport.viewport_size_px[0].round() as usize).max(1);
        let full_h = (page.viewport.viewport_size_px[1].round() as usize).max(1);
        if dst_rgba.len() < full_w * full_h * 4 {
            return Err(PdfError::LimitExceeded("wgpu_output_slice_too_small"));
        }
        let prep = PreparedGpuScene::prepare(page, self.max_texture_dimension_2d);
        let tiles = compute_viewport_tiles(&page.viewport, max_tile_dim.min(self.max_texture_dimension_2d));
        if tiles.len() == 1 && tiles[0].width as usize == full_w && tiles[0].height as usize == full_h {
            return self
                .render_single_viewport_into_slice_async(
                    page,
                    &prep,
                    &page.viewport,
                    atlas,
                    dst_rgba,
                )
                .await;
        }

        let mut agg = RenderStats {
            total_instances: prep.instances().len() as u32,
            used_shader_f16: self.shader_f16,
            ..Default::default()
        };
        let mut hw_total = 0u64;
        let mut any_hw = false;
        let mut tile_buf = Vec::new();

        for tile in tiles {
            let tw = tile.width as usize;
            let th = tile.height as usize;
            let tile_bytes = tw * th * 4;
            if tile_buf.len() < tile_bytes {
                tile_buf.resize(tile_bytes, 0);
            }
            let st = self
                .render_single_viewport_into_slice_async(
                    page,
                    &prep,
                    &tile.viewport,
                    atlas,
                    &mut tile_buf[..tile_bytes],
                )
                .await?;
            let row_bytes = tw * 4;
            for y in 0..th {
                let dst_off = (((tile.y0 as usize) + y) * full_w + (tile.x0 as usize)) * 4;
                let src_off = y * row_bytes;
                dst_rgba[dst_off..dst_off + row_bytes]
                    .copy_from_slice(&tile_buf[src_off..src_off + row_bytes]);
            }
            agg.hw_instanced_draws += st.hw_instanced_draws;
            agg.compute_resolve_dispatches += st.compute_resolve_dispatches;
            agg.clip_mask_passes += st.clip_mask_passes;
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

    async fn render_single_viewport_into_slice_async(
        &self,
        page: &TransducedPage,
        prep: &PreparedGpuScene<'_>,
        vp: &ViewportUniforms,
        atlas: &SlugAtlasSnapshot,
        dst_rgba: &mut [u8],
    ) -> Result<RenderStats> {
        let w = (vp.viewport_size_px[0].round() as u32).max(1);
        let h = (vp.viewport_size_px[1].round() as u32).max(1);
        let row_bytes = (w as usize) * 4;
        let needed = row_bytes * (h as usize);
        if dst_rgba.len() < needed {
            return Err(PdfError::LimitExceeded("wgpu_output_slice_too_small"));
        }

        let root_tex = self.create_rgba_layer_texture(w, h, "pedefeitor_v2_root_rgba");
        #[cfg(not(target_arch = "wasm32"))]
        let t_enc = std::time::Instant::now();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pedefeitor_v2_page_encoder"),
            });

        let ts_resources = if self.timestamp_query && self.timestamp_inside_encoders {
            let qs = self.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("pedefeitor_wgpu_ts_qs"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            });
            let resolve = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pedefeitor_wgpu_ts_resolve"),
                size: 16,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pedefeitor_wgpu_ts_readback"),
                size: 16,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            encoder.write_timestamp(&qs, 0);
            Some((qs, resolve, readback))
        } else {
            None
        };

        let mut stats = self.encode_prepared_into_texture(
            &mut encoder,
            page,
            prep,
            vp,
            atlas,
            &root_tex,
            wgpu::TextureFormat::Rgba8Unorm,
            w,
            h,
        );
        stats.gpu_slab_bytes_used = core::mem::size_of_val(prep.instances())
            + page.transforms.len() * core::mem::size_of::<pedefeitor_core::TransformEntry>()
            + core::mem::size_of_val(prep.paints())
            + prep.aux_u32.len() * 4;

        if let Some((ref qs, ref resolve, ref readback)) = ts_resources {
            encoder.write_timestamp(qs, 1);
            encoder.resolve_query_set(qs, 0..2, resolve, 0);
            encoder.copy_buffer_to_buffer(resolve, 0, readback, 0, 16);
        }

        let padded_bpr = align_up(row_bytes, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize);
        let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pedefeitor_v2_readback"),
            size: (padded_bpr * (h as usize)) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &root_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr as u32),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );

        self.queue.submit([encoder.finish()]);
        #[cfg(not(target_arch = "wasm32"))]
        {
            stats.gpu_encode_submit_ns = t_enc.elapsed().as_nanos() as u64;
        }

        let slice = readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let ts_rx = ts_resources.as_ref().map(|(_, _, rb)| {
            let (ttx, trx) = std::sync::mpsc::channel();
            rb.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                let _ = ttx.send(res);
            });
            trx
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|_| PdfError::Gpu("readback channel closed".to_string()))?
            .map_err(|e| PdfError::Gpu(format!("map_async failed: {e:?}")))?;

        {
            let mapped = slice
                .get_mapped_range()
                .map_err(|e| PdfError::Gpu(format!("get_mapped_range failed: {e:?}")))?;
            for y in 0..(h as usize) {
                let src_row = &mapped[y * padded_bpr..y * padded_bpr + row_bytes];
                let dst_row = &mut dst_rgba[y * row_bytes..(y + 1) * row_bytes];
                dst_row.copy_from_slice(src_row);
            }
        }
        readback_buf.unmap();

        if let (Some((_, _, rb)), Some(trx)) = (ts_resources, ts_rx)
            && matches!(trx.recv(), Ok(Ok(())))
            && let Ok(view) = rb.slice(..).get_mapped_range()
        {
            let ts: &[u64] = bytemuck::cast_slice(&view);
            if ts.len() >= 2 && ts[1] >= ts[0] {
                let period = self.queue.get_timestamp_period() as f64;
                stats.gpu_hw_exec_ns = Some(((ts[1] - ts[0]) as f64 * period).round() as u64);
            }
            drop(view);
            rb.unmap();
        }
        Ok(stats)
    }

    /// Synchronously render `page` into a `16 KiB`-aligned `PageAlignedFramebuffer` on native hosts.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_page_rgba(
        &self,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
    ) -> Result<(PageAlignedFramebuffer, RenderStats)> {
        let w = (page.viewport.viewport_size_px[0].round() as u32).max(1);
        let h = (page.viewport.viewport_size_px[1].round() as u32).max(1);
        let mut fb = PageAlignedFramebuffer::zeroed((w as usize) * (h as usize) * 4);
        let stats =
            pollster::block_on(self.render_page_into_slice_async(page, atlas, fb.as_mut_slice()))?;
        Ok((fb, stats))
    }

    /// Synchronously render `page` using explicit `max_tile_dim` viewport tiling on native hosts.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_page_tiled_rgba(
        &self,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
        max_tile_dim: u32,
    ) -> Result<(PageAlignedFramebuffer, RenderStats)> {
        let w = (page.viewport.viewport_size_px[0].round() as u32).max(1);
        let h = (page.viewport.viewport_size_px[1].round() as u32).max(1);
        let mut fb = PageAlignedFramebuffer::zeroed((w as usize) * (h as usize) * 4);
        let stats = pollster::block_on(self.render_page_tiled_into_slice_async(
            page,
            atlas,
            fb.as_mut_slice(),
            max_tile_dim,
        ))?;
        Ok((fb, stats))
    }

    fn upload_u32_slice(&self, words: &[u32], label: &'static str) -> wgpu::Buffer {
        let bytes: &[u8] = bytemuck::cast_slice(words);
        let padded_len = align_up(bytes.len().max(16), 16);
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: padded_len as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if padded_len == bytes.len() {
            self.queue.write_buffer(&buf, 0, bytes);
        } else {
            let mut tmp = vec![0u8; padded_len];
            tmp[..bytes.len()].copy_from_slice(bytes);
            self.queue.write_buffer(&buf, 0, &tmp);
        }
        buf
    }

    fn upload_slab_or_dummy<T: Pod>(
        &self,
        slab: &PageAlignedSlab<T>,
        label: &'static str,
    ) -> wgpu::Buffer {
        if slab.is_empty() {
            return self.dummy_storage_buf.clone();
        }
        let bytes = bytemuck::cast_slice(slab.as_slice());
        let padded_len = align_up(bytes.len().max(16), 16);
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: padded_len as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if padded_len == bytes.len() {
            self.queue.write_buffer(&buf, 0, bytes);
        } else {
            let mut tmp = vec![0u8; padded_len];
            tmp[..bytes.len()].copy_from_slice(bytes);
            self.queue.write_buffer(&buf, 0, &tmp);
        }
        buf
    }

    fn create_clip_r8_texture(&self, w: u32, h: u32) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pedefeitor_v2_clip_r8"),
            size: wgpu::Extent3d {
                width: w.max(1),
                height: h.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = tex.create_view(&Default::default());
        (tex, view)
    }

    fn create_rgba_layer_texture(&self, w: u32, h: u32, label: &'static str) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: w.max(1),
                height: h.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    }

    fn create_rgba16f_layer(
        &self,
        w: u32,
        h: u32,
        label: &'static str,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: w.max(1),
                height: h.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = tex.create_view(&Default::default());
        (tex, view)
    }

    fn create_group_layer(&self, w: u32, h: u32) -> GroupLayerGpu {
        let (col_tex, col_view) = self.create_rgba16f_layer(w, h, "pedefeitor_v2_grp_col");
        let (fg_tex, fg_view) = self.create_rgba16f_layer(w, h, "pedefeitor_v2_grp_fg");
        let (_init_tex, init_view) = self.create_rgba16f_layer(w, h, "pedefeitor_v2_grp_init");
        GroupLayerGpu {
            col_tex,
            col_view,
            fg_tex,
            fg_view,
            _init_tex,
            init_view,
        }
    }

    fn upload_rgba8_texture(&self, width: u32, height: u32, rgba: &[u8]) -> wgpu::TextureView {
        let w = width.max(1);
        let h = height.max(1);
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pedefeitor_v2_img_rgba8"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let row_bytes = (w as usize) * 4;
        if rgba.len() >= row_bytes * (h as usize) {
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &rgba[..row_bytes * (h as usize)],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row_bytes as u32),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        }
        tex.create_view(&Default::default())
    }

    fn upload_rgba16f_texture(
        &self,
        width: u32,
        height: u32,
        f16_bits: &[u16],
    ) -> wgpu::TextureView {
        let w = width.max(1);
        let h = height.max(1);
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pedefeitor_v2_img_rgba16f"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let bytes: &[u8] = bytemuck::cast_slice(f16_bits);
        let row_bytes = (w as usize) * 8;
        if bytes.len() >= row_bytes * (h as usize) {
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &bytes[..row_bytes * (h as usize)],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row_bytes as u32),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        }
        tex.create_view(&Default::default())
    }

    fn upload_1bpp_texture(
        &self,
        row_stride_bytes: u32,
        height: u32,
        data: &[u8],
    ) -> wgpu::TextureView {
        let w = row_stride_bytes.max(1);
        let h = height.max(1);
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pedefeitor_v2_img_1bpp_r8u"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let needed = (w as usize) * (h as usize);
        if data.len() >= needed {
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &data[..needed],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        }
        tex.create_view(&Default::default())
    }

    fn make_dynamic_bg(
        &self,
        clip_view: &wgpu::TextureView,
        rgba_view: &wgpu::TextureView,
        bpp_view: &wgpu::TextureView,
        smask_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pedefeitor_v2_dynamic_bg"),
            layout: &self.dynamic_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(clip_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(rgba_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(bpp_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(smask_view),
                },
            ],
        })
    }
}

fn upload_smask_array_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    atlas: &PackedSoftMaskAtlas,
) -> wgpu::TextureView {
    let w = atlas.width.max(1);
    let h = atlas.height.max(1);
    let layers = atlas.layers.max(1);
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("pedefeitor_v2_smask_array"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2Array),
    });
    let needed = (w as usize) * (h as usize) * (layers as usize);
    if atlas.data.len() >= needed {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &atlas.data[..needed],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: layers,
            },
        );
    }
    tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

fn build_format_pipelines(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
) -> FormatPipelines {
    let make = |label: &'static str, blend: wgpu::BlendState| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        })
    };

    let normal = make(
        "pedefeitor_v2_blend_normal",
        wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
    );
    let multiply = make(
        "pedefeitor_v2_blend_multiply",
        wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Dst,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        },
    );
    let screen = make(
        "pedefeitor_v2_blend_screen",
        wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::OneMinusDst,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        },
    );

    FormatPipelines {
        normal,
        multiply,
        screen,
    }
}

fn create_1x1_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    format: wgpu::TextureFormat,
    pixel: &[u8],
) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("pedefeitor_v2_1x1"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        pixel,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(pixel.len() as u32),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    tex.create_view(&Default::default())
}

fn decode_bbox_px_vp(vp: &ViewportUniforms, bbox_q12_4: [u16; 4], w: u32, h: u32) -> [u32; 4] {
    let inv_sx = vp.bbox_inv_scale[0];
    let inv_sy = vp.bbox_inv_scale[1];
    let zx = vp.zoom_pan[0];
    let zy = vp.zoom_pan[1];
    let px = vp.zoom_pan[2];
    let py = vp.zoom_pan[3];

    let x0 = ((bbox_q12_4[0] as f32 * inv_sx) * zx + px - 1.0)
        .floor()
        .clamp(0.0, w as f32) as u32;
    let y0 = ((bbox_q12_4[1] as f32 * inv_sy) * zy + py - 1.0)
        .floor()
        .clamp(0.0, h as f32) as u32;
    let x1 = ((bbox_q12_4[2] as f32 * inv_sx) * zx + px + 1.0)
        .ceil()
        .clamp(x0 as f32, w as f32) as u32;
    let y1 = ((bbox_q12_4[3] as f32 * inv_sy) * zy + py + 1.0)
        .ceil()
        .clamp(y0 as f32, h as f32) as u32;
    [x0, y0, x1, y1]
}

fn copy_subrect(
    encoder: &mut wgpu::CommandEncoder,
    src: &wgpu::Texture,
    dst: &wgpu::Texture,
    bbox: [u32; 4],
) {
    let bw = bbox[2].saturating_sub(bbox[0]);
    let bh = bbox[3].saturating_sub(bbox[1]);
    if bw == 0 || bh == 0 {
        return;
    }
    encoder.copy_texture_to_texture(
        wgpu::TexelCopyTextureInfo {
            texture: src,
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: bbox[0],
                y: bbox[1],
                z: 0,
            },
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyTextureInfo {
            texture: dst,
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: bbox[0],
                y: bbox[1],
                z: 0,
            },
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::Extent3d {
            width: bw,
            height: bh,
            depth_or_array_layers: 1,
        },
    );
}

#[inline]
const fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}
