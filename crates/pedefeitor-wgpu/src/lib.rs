//! `pedefeitor-wgpu` — v2 Hybrid Instanced Analytical WebGPU Renderer (`wgpu 31.0.1`).
//!
//! Consumes `pedefeitor_transduce::TransducedPage` + `pedefeitor_glyph::SlugAtlasSnapshot`
//! directly (zero intermediate IR, zero CPU Bézier flattening, zero software tile command tapes!):
//!
//! 1. **Hardware-Instanced Fast Path (>90% of primitives):** Coalesces contiguous runs of
//!    `Normal` (`SrcOver`), `Multiply`, and `Screen` `PrimitiveInstance`s into hardware-instanced
//!    `RenderPass::draw(0..4, run_start..run_end)` calls running the WGSL port of the `Slug` +
//!    SDF + 1-bpp image fragment shader with hardware `wgpu::BlendState` and `R8Unorm` clip mask.
//! 2. **Scissored Compute Resolve (`@workgroup_size(16, 16, 1)`):** Flushes the active render
//!    pass around non-separable PDF 1.4 blend modes (`Overlay`..`Luminosity`), nested `/Group`
//!    pops, or `/SMask` regions and dispatches an `f16` (or `f32` fallback) compute shader
//!    strictly over `(ceil(bbox_w / 16), ceil(bbox_h / 16), 1)` intersecting tiles.
//! 3. **Zero-Readback Surface Target + Host Readback:** Renders straight into a WebGPU
//!    `GPUCanvasContext` / `wgpu::TextureView` (`render_page_to_texture_view`) with zero pixel
//!    readback, or into a `16 KiB`-aligned `PageAlignedFramebuffer` (`render_page_rgba`).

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
    DrawBreakCounts, PageAlignedSlab, PdfBlendMode, PdfError, PrimKind, PrimitiveInstance, Result,
    prim_flags,
};
use pedefeitor_glyph::SlugAtlasSnapshot;
use pedefeitor_transduce::{TransducedImage, TransducedPage};

use crate::shader::{BLIT_RGBA_WGSL, INSTANCED_ANALYTICAL_WGSL, generate_scissored_resolve_wgsl};

/// Telemetry returned by each `WgpuAnalyticalRenderer` render call (including native
/// `wgpu::QuerySet` hardware GPU timestamps when `TIMESTAMP_QUERY` is supported).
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
    blend_mode: u32,
    flags: u32,
    opacity: f32,
    _pad: u32,
}

struct FormatPipelines {
    normal: wgpu::RenderPipeline,
    multiply: wgpu::RenderPipeline,
    screen: wgpu::RenderPipeline,
}

/// Hybrid Instanced Analytical WebGPU Renderer (`Slug` + SDF + `R8Unorm` clip + scissored resolve).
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

    resolve_bgl: wgpu::BindGroupLayout,
    resolve_pipeline: wgpu::ComputePipeline,

    blit_bgl: wgpu::BindGroupLayout,
    blit_bgra_pipeline: wgpu::RenderPipeline,

    linear_sampler: wgpu::Sampler,
    white_clip_view: wgpu::TextureView,
    dummy_rgba_view: wgpu::TextureView,
    dummy_1bpp_view: wgpu::TextureView,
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

        let resolve_wgsl = generate_scissored_resolve_wgsl(shader_f16);
        let resolve_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pedefeitor_scissored_resolve_wgsl"),
            source: wgpu::ShaderSource::Wgsl(resolve_wgsl.into()),
        });

        // Group 0: ViewportUniforms + 8 read-only storage buffers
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
        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pedefeitor_v2_scene_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                ro_storage(1, wgpu::ShaderStages::VERTEX_FRAGMENT),
                ro_storage(2, wgpu::ShaderStages::FRAGMENT),
                ro_storage(3, wgpu::ShaderStages::FRAGMENT),
                ro_storage(4, wgpu::ShaderStages::FRAGMENT),
                ro_storage(5, wgpu::ShaderStages::FRAGMENT),
                ro_storage(6, wgpu::ShaderStages::FRAGMENT),
                ro_storage(7, wgpu::ShaderStages::FRAGMENT),
                ro_storage(8, wgpu::ShaderStages::FRAGMENT),
            ],
        });

        // Group 1: Clip mask (`R8Unorm`), RGBA8 image, 1-bpp `R8Uint` bitplane, linear sampler
        let dynamic_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pedefeitor_v2_dynamic_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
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

        // Scissored Compute Resolve layout & pipeline (`@workgroup_size(16, 16, 1)`)
        let resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pedefeitor_v2_resolve_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let resolve_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pedefeitor_v2_resolve_pl"),
            bind_group_layouts: &[Some(&resolve_bgl)],
            immediate_size: 0,
        });

        let resolve_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pedefeitor_v2_scissored_resolve_pipeline"),
            layout: Some(&resolve_pl),
            module: &resolve_sm,
            entry_point: Some("cs_resolve"),
            compilation_options: Default::default(),
            cache: None,
        });

        let blit_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pedefeitor_blit_rgba_wgsl"),
            source: wgpu::ShaderSource::Wgsl(BLIT_RGBA_WGSL.into()),
        });
        let blit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pedefeitor_v2_blit_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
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

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("pedefeitor_v2_linear_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let white_clip_view =
            create_1x1_texture(&device, &queue, wgpu::TextureFormat::R8Unorm, &[255]);
        let dummy_rgba_view = create_1x1_texture(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
            &[0, 0, 0, 0],
        );
        let dummy_1bpp_view =
            create_1x1_texture(&device, &queue, wgpu::TextureFormat::R8Uint, &[0]);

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
            resolve_bgl,
            resolve_pipeline,
            blit_bgl,
            blit_bgra_pipeline,
            linear_sampler,
            white_clip_view,
            dummy_rgba_view,
            dummy_1bpp_view,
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

    /// Returns `true` if the underlying `wgpu::Device` reported an uncaptured validation/OOM error
    /// or was unexpectedly lost, signalling callers (e.g. `pedefeitor-wasm`) to fall back to CPU.
    #[inline]
    pub fn is_faulted(&self) -> bool {
        self.gpu_faulted.load(Ordering::Acquire)
    }

    /// Encode all hybrid instanced render passes + scissored compute resolves for `page`
    /// targeting `root_tex` (and optionally copying directly to an external `surface_tex` with
    /// zero host pixel readback!).
    #[allow(clippy::too_many_arguments)]
    fn encode_page_into_texture(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
        root_tex: &wgpu::Texture,
        root_format: wgpu::TextureFormat,
        w: u32,
        h: u32,
    ) -> RenderStats {
        let mut stats = RenderStats {
            total_instances: page.instances.len() as u32,
            used_shader_f16: self.shader_f16,
            ..Default::default()
        };

        let vp_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pedefeitor_v2_viewport_ubo"),
            size: core::mem::size_of::<pedefeitor_core::ViewportUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&vp_buf, 0, bytemuck::bytes_of(&page.viewport));

        let inst_buf = self.upload_slab_or_dummy(&page.instances, "instances");
        let xform_buf = self.upload_slab_or_dummy(&page.transforms, "transforms");
        let hdr_buf = self.upload_slab_or_dummy(&atlas.headers, "slug_headers");
        let band_buf = self.upload_slab_or_dummy(&atlas.bands, "slug_bands");
        let idx_buf = self.upload_slab_or_dummy(&atlas.curve_indices, "slug_indices");
        let curve_buf = self.upload_slab_or_dummy(&atlas.curves_f16, "slug_curves");
        let paint_buf = self.upload_slab_or_dummy(&page.paints, "paints");
        let lut_buf = self.upload_slab_or_dummy(&page.shading_colors, "shading_lut");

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
                    resource: band_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: idx_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: curve_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: paint_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: lut_buf.as_entire_binding(),
                },
            ],
        });

        // Upload page images (RGBA8 or packed 1-bpp R8Uint bitplanes)
        let mut img_rgba_views: Vec<Option<wgpu::TextureView>> =
            Vec::with_capacity(page.images.len());
        let mut img_1bpp_views: Vec<Option<wgpu::TextureView>> =
            Vec::with_capacity(page.images.len());
        for img in &page.images {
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
                    let sl = data.as_slice();
                    let mut rgba8 = vec![0u8; sl.len()];
                    for (dst, src) in rgba8
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(sl.as_chunks::<4>().0.iter())
                    {
                        let a = src[3] as f32 * (1.0 / 65535.0);
                        dst[0] = ((src[0] as f32 * (1.0 / 65535.0) * a) * 255.0 + 0.5) as u8;
                        dst[1] = ((src[1] as f32 * (1.0 / 65535.0) * a) * 255.0 + 0.5) as u8;
                        dst[2] = ((src[2] as f32 * (1.0 / 65535.0) * a) * 255.0 + 0.5) as u8;
                        dst[3] = (a * 255.0 + 0.5) as u8;
                    }
                    let view = self.upload_rgba8_texture(*width, *height, &rgba8);
                    img_rgba_views.push(Some(view));
                    img_1bpp_views.push(None);
                }
                TransducedImage::Bilevel1Bpp {
                    width: _,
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

        // Clear root texture to `viewport.bg_rgba8`
        let root_view = root_tex.create_view(&Default::default());
        let bg = page.viewport.bg_rgba8.to_le_bytes();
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

        let insts = page.instances.as_slice();
        if insts.is_empty() {
            return stats;
        }

        // Lazily allocated scratch textures for clips, transparency groups, and scissored resolve
        let mut clip_textures: Vec<(wgpu::Texture, wgpu::TextureView)> = Vec::new();
        let mut clip_depth: usize = 0;

        let mut group_textures: Vec<(wgpu::Texture, wgpu::TextureView)> = Vec::new();
        let mut active_group_slot: usize = 0; // 0 = root_tex, 1.. = group_textures[slot - 1]

        let mut resolve_dst_copy: Option<(wgpu::Texture, wgpu::TextureView)> = None;
        let mut resolve_src_layer: Option<(wgpu::Texture, wgpu::TextureView)> = None;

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
                    // Allocate clip level lazily (`R8Unorm`)
                    if clip_depth >= clip_textures.len() {
                        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                            label: Some("pedefeitor_v2_clip_r8"),
                            size: wgpu::Extent3d {
                                width: w,
                                height: h,
                                depth_or_array_layers: 1,
                            },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format: wgpu::TextureFormat::R8Unorm,
                            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                                | wgpu::TextureUsages::TEXTURE_BINDING,
                            view_formats: &[],
                            texture_binding_view_dimension: None,
                        });
                        let view = tex.create_view(&Default::default());
                        clip_textures.push((tex, view));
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
                    );
                    let child_view = &clip_textures[clip_depth].1;
                    {
                        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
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
                    let slot = (inst.slot() as usize).max(1);
                    while group_textures.len() < slot {
                        let tex = self.create_rgba_layer_texture(w, h, "pedefeitor_v2_group_layer");
                        let view = tex.create_view(&Default::default());
                        group_textures.push((tex, view));
                    }
                    let isolated = (inst.flags() & prim_flags::ISOLATED_GROUP) != 0;
                    if isolated {
                        let _clear = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("pedefeitor_v2_clear_group"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &group_textures[slot - 1].1,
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
                    } else {
                        let parent_tex: &wgpu::Texture = if active_group_slot == 0 {
                            root_tex
                        } else {
                            &group_textures[active_group_slot - 1].0
                        };
                        let bbox = decode_bbox_px(page, inst.bbox_q12_4, w, h);
                        copy_subrect(encoder, parent_tex, &group_textures[slot - 1].0, bbox);
                    }
                    active_group_slot = slot;
                    i += 1;
                }
                PrimKind::GroupPop => {
                    let slot = (inst.slot() as usize).max(1);
                    let parent_slot = inst.payload_a as usize;
                    let bbox = decode_bbox_px(page, inst.bbox_q12_4, w, h);
                    let opacity = f16::from_bits(inst.aux_f16[1]).to_f32().clamp(0.0, 1.0);
                    let blend = inst.blend_mode();
                    let has_smask = (inst.flags() & prim_flags::HAS_SMASK) != 0;
                    let smask_lum = (inst.flags() & prim_flags::SMASK_LUMINOSITY) != 0;

                    if slot - 1 < group_textures.len() && bbox[2] > bbox[0] && bbox[3] > bbox[1] {
                        let (dst_copy_tex, dst_copy_view) =
                            resolve_dst_copy.get_or_insert_with(|| {
                                let t = self.create_rgba_layer_texture(
                                    w,
                                    h,
                                    "pedefeitor_v2_resolve_dst",
                                );
                                let v = t.create_view(&Default::default());
                                (t, v)
                            });
                        let (dst_tex, dst_view): (&wgpu::Texture, &wgpu::TextureView) =
                            if parent_slot == 0 {
                                (root_tex, &root_view)
                            } else {
                                let idx = (parent_slot - 1).min(group_textures.len() - 1);
                                (&group_textures[idx].0, &group_textures[idx].1)
                            };
                        copy_subrect(encoder, dst_tex, dst_copy_tex, bbox);
                        self.dispatch_scissored_resolve(
                            encoder,
                            bbox,
                            blend,
                            opacity,
                            has_smask,
                            smask_lum,
                            dst_copy_view,
                            &group_textures[slot - 1].1,
                            &self.dummy_rgba_view,
                            dst_view,
                        );
                        stats.compute_resolve_dispatches += 1;
                    }
                    active_group_slot = parent_slot;
                    i += 1;
                }
                _ => {
                    // Renderable analytical primitive (`SdfRect`, `SdfLineCapsule`, `SlugShape`,
                    // `ImageQuad`, `ShadingQuad`)!
                    let blend = inst.blend_mode();
                    let target_slot = inst.slot() as usize;
                    let effective_slot = if target_slot > 0 && target_slot <= group_textures.len() {
                        target_slot
                    } else {
                        active_group_slot
                    };
                    let can_hw_blend = blend == PdfBlendMode::Normal
                        || blend == PdfBlendMode::Screen
                        || (blend == PdfBlendMode::Multiply && effective_slot == 0);

                    let active_clip_view: &wgpu::TextureView = if clip_depth == 0 {
                        &self.white_clip_view
                    } else {
                        &clip_textures[clip_depth - 1].1
                    };

                    if can_hw_blend {
                        // FAST PATH: Coalesce contiguous run with identical `(blend, slot, image)`
                        // into ONE hardware-instanced `RenderPass::draw(0..4, run_start..run_end)`!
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
                            let c_slot = cur.slot() as usize;
                            let c_eff = if c_slot > 0 && c_slot <= group_textures.len() {
                                c_slot
                            } else {
                                active_group_slot
                            };
                            if c_eff != effective_slot {
                                stats.draw_break_reasons.group_push += 1;
                                break;
                            }
                            if ck == PrimKind::ImageQuad {
                                let img_id = cur.payload_a as usize;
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
                        let dyn_bg = self.make_dynamic_bg(active_clip_view, rgba_view, bpp_view);

                        let (target_view, target_fmt) = if effective_slot == 0 {
                            (&root_view, root_format)
                        } else {
                            (
                                &group_textures[effective_slot - 1].1,
                                wgpu::TextureFormat::Rgba8Unorm,
                            )
                        };
                        let fp = pipelines_for(target_fmt);
                        let pipe = match blend {
                            PdfBlendMode::Multiply => &fp.multiply,
                            PdfBlendMode::Screen => &fp.screen,
                            _ => &fp.normal,
                        };

                        {
                            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                label: Some("pedefeitor_v2_hw_instanced_run"),
                                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                    view: target_view,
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
                        // SCISSORED COMPUTE RESOLVE PATH for non-separable / complex PDF blend modes!
                        let bbox = decode_bbox_px(page, inst.bbox_q12_4, w, h);
                        if bbox[2] > bbox[0] && bbox[3] > bbox[1] {
                            let (src_tex, src_view) = resolve_src_layer.get_or_insert_with(|| {
                                let t = self.create_rgba_layer_texture(
                                    w,
                                    h,
                                    "pedefeitor_v2_resolve_src",
                                );
                                let v = t.create_view(&Default::default());
                                (t, v)
                            });
                            let (dst_copy_tex, dst_copy_view) = resolve_dst_copy
                                .get_or_insert_with(|| {
                                    let t = self.create_rgba_layer_texture(
                                        w,
                                        h,
                                        "pedefeitor_v2_resolve_dst",
                                    );
                                    let v = t.create_view(&Default::default());
                                    (t, v)
                                });

                            let (rgba_view, bpp_view) = if kind == PrimKind::ImageQuad {
                                let id = inst.payload_a as usize;
                                (
                                    img_rgba_views
                                        .get(id)
                                        .and_then(|o| o.as_ref())
                                        .unwrap_or(&self.dummy_rgba_view),
                                    img_1bpp_views
                                        .get(id)
                                        .and_then(|o| o.as_ref())
                                        .unwrap_or(&self.dummy_1bpp_view),
                                )
                            } else {
                                (&self.dummy_rgba_view, &self.dummy_1bpp_view)
                            };
                            let dyn_bg =
                                self.make_dynamic_bg(active_clip_view, rgba_view, bpp_view);

                            {
                                let mut pass =
                                    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                        label: Some("pedefeitor_v2_nonsep_src_render"),
                                        color_attachments: &[Some(
                                            wgpu::RenderPassColorAttachment {
                                                view: src_view,
                                                depth_slice: None,
                                                resolve_target: None,
                                                ops: wgpu::Operations {
                                                    load: wgpu::LoadOp::Clear(
                                                        wgpu::Color::TRANSPARENT,
                                                    ),
                                                    store: wgpu::StoreOp::Store,
                                                },
                                            },
                                        )],
                                        depth_stencil_attachment: None,
                                        ..Default::default()
                                    });
                                pass.set_scissor_rect(
                                    bbox[0],
                                    bbox[1],
                                    bbox[2] - bbox[0],
                                    bbox[3] - bbox[1],
                                );
                                pass.set_pipeline(&self.rgba_pipelines.normal);
                                pass.set_bind_group(0, &scene_bg, &[]);
                                pass.set_bind_group(1, &dyn_bg, &[]);
                                pass.draw(0..4, (i as u32)..((i + 1) as u32));
                            }

                            let (dst_tex, dst_view): (&wgpu::Texture, &wgpu::TextureView) =
                                if effective_slot == 0 {
                                    (root_tex, &root_view)
                                } else {
                                    (
                                        &group_textures[effective_slot - 1].0,
                                        &group_textures[effective_slot - 1].1,
                                    )
                                };
                            copy_subrect(encoder, dst_tex, dst_copy_tex, bbox);
                            self.dispatch_scissored_resolve(
                                encoder,
                                bbox,
                                blend,
                                1.0,
                                false,
                                false,
                                dst_copy_view,
                                src_view,
                                &self.dummy_rgba_view,
                                dst_view,
                            );
                            stats.hw_instanced_draws += 1;
                            stats.compute_resolve_dispatches += 1;
                            stats.programmable_blend_instances += 1;
                            stats.draw_break_reasons.blend_change += 1;
                            let _ = src_tex;
                        }
                        i += 1;
                    }
                }
            }
        }

        stats
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_scissored_resolve(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        bbox: [u32; 4],
        blend: PdfBlendMode,
        opacity: f32,
        has_smask: bool,
        smask_lum: bool,
        dst_in_view: &wgpu::TextureView,
        src_in_view: &wgpu::TextureView,
        smask_view: &wgpu::TextureView,
        dst_out_view: &wgpu::TextureView,
    ) {
        let ubo = ResolveUniforms {
            bbox_px: bbox,
            blend_mode: blend as u32,
            flags: u32::from(has_smask) | (u32::from(smask_lum) << 1),
            opacity,
            _pad: 0,
        };
        let ubo_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pedefeitor_v2_resolve_ubo"),
            size: core::mem::size_of::<ResolveUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&ubo_buf, 0, bytemuck::bytes_of(&ubo));

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pedefeitor_v2_resolve_bg"),
            layout: &self.resolve_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubo_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(dst_in_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(src_in_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(smask_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(dst_out_view),
                },
            ],
        });

        let wg_x = (bbox[2] - bbox[0]).div_ceil(16).max(1);
        let wg_y = (bbox[3] - bbox[1]).div_ceil(16).max(1);
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("pedefeitor_v2_scissored_resolve"),
            ..Default::default()
        });
        cpass.set_pipeline(&self.resolve_pipeline);
        cpass.set_bind_group(0, &bg, &[]);
        cpass.dispatch_workgroups(wg_x, wg_y, 1);
    }

    /// Render a `TransducedPage` directly into an existing GPU `wgpu::Texture` (such as a browser
    /// WebGPU `GPUCanvasContext` swapchain texture) with **ZERO pixel readback to host/JS memory**!
    pub fn render_page_to_surface_texture(
        &self,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
        surface_tex: &wgpu::Texture,
        surface_format: wgpu::TextureFormat,
    ) -> Result<RenderStats> {
        let w = (page.viewport.viewport_size_px[0].round() as u32).max(1);
        let h = (page.viewport.viewport_size_px[1].round() as u32).max(1);

        let needs_compute_resolve = page.has_non_separable_blend
            || page.max_concurrent_group_depth > 0
            || page.has_smask
            || page
                .instances
                .as_slice()
                .iter()
                .any(|inst| !inst.blend_mode().is_wgpu_hw_blend());
        let needs_rgba_backing = needs_compute_resolve
            || (surface_format != wgpu::TextureFormat::Rgba8Unorm
                && surface_format != wgpu::TextureFormat::Bgra8Unorm);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pedefeitor_v2_surface_encoder"),
            });

        let stats = if !needs_rgba_backing {
            self.encode_page_into_texture(
                &mut encoder,
                page,
                atlas,
                surface_tex,
                surface_format,
                w,
                h,
            )
        } else {
            // Render into an internal `Rgba8Unorm` texture supporting STORAGE_BINDING + COPY_SRC,
            // then copy or fullscreen-blit directly to `surface_tex` on GPU (0 host/JS readback!).
            let internal = self.create_rgba_layer_texture(w, h, "pedefeitor_v2_surface_backing");
            let st = self.encode_page_into_texture(
                &mut encoder,
                page,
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

    /// Render a `TransducedPage` asynchronously and read premultiplied `RGBA8` pixels into `dst`
    /// (`width * height * 4` bytes).
    pub async fn render_page_into_slice_async(
        &self,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
        dst_rgba: &mut [u8],
    ) -> Result<RenderStats> {
        let w = (page.viewport.viewport_size_px[0].round() as u32).max(1);
        let h = (page.viewport.viewport_size_px[1].round() as u32).max(1);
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

        // Native `wgpu::QuerySet` hardware timestamp harvesting (NO external wgpu-profiler crate!)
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

        let mut stats = self.encode_page_into_texture(
            &mut encoder,
            page,
            atlas,
            &root_tex,
            wgpu::TextureFormat::Rgba8Unorm,
            w,
            h,
        );
        stats.gpu_slab_bytes_used = page.instances.len()
            * core::mem::size_of::<PrimitiveInstance>()
            + page.transforms.len() * core::mem::size_of::<pedefeitor_core::TransformEntry>()
            + page.paints.len() * core::mem::size_of::<pedefeitor_core::PaintShadingRecord>();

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

    fn upload_slab_or_dummy<T: Pod>(
        &self,
        slab: &PageAlignedSlab<T>,
        label: &'static str,
    ) -> wgpu::Buffer {
        if slab.is_empty() {
            return self.dummy_storage_buf.clone();
        }
        let bytes = bytemuck::cast_slice(slab.as_slice());
        // Pad to multiple of 16 bytes for clean u32/vec4 storage loads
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
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
            ],
        })
    }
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

fn decode_bbox_px(page: &TransducedPage, bbox_q12_4: [u16; 4], w: u32, h: u32) -> [u32; 4] {
    let inv_sx = page.viewport.bbox_inv_scale[0];
    let inv_sy = page.viewport.bbox_inv_scale[1];
    let zx = page.viewport.zoom_pan[0];
    let zy = page.viewport.zoom_pan[1];
    let px = page.viewport.zoom_pan[2];
    let py = page.viewport.zoom_pan[3];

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

#[allow(dead_code)]
fn _assert_abi_pod(_: PrimitiveInstance) {}
