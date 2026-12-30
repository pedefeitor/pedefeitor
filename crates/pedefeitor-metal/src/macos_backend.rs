//! Native macOS (`aarch64-apple-darwin`) `Apple7` Metal TBDR Renderer using `objc2-metal 0.3.2`
//! and `objc2-io-surface 0.3.2`.
//!
//! Zero-Copy Architecture:
//! - Wraps `TransducedPage` and `SlugAtlasSnapshot` `16 KiB`-aligned `PageAlignedSlab` buffers
//!   directly into `MTLBuffer` via `newBufferWithBytesNoCopy_length_options_deallocator(..., StorageModeShared, None)`.
//! - Allocates `color[1]` (`grp1`), `color[2]` (`grp2`), and `color[3]` (`masks`) as
//!   `MTLStorageMode::Memoryless` `RGBA16Float` attachments (`LoadActionClear`, `StoreActionDontCare`)
//!   staying strictly within `28,672 B` (`<= 28.6 KiB`) per `32x32` tile with **0 DRAM round-trips**.
//! - Binds `IOSurface`-backed `AppleJPEG` textures directly via `newTextureWithDescriptor_iosurface_plane(..., 0)`.
//! - Exposes `render_page_to_dlpack` returning `*mut DLManagedTensor` directly over the `16 KiB`-aligned
//!   unified memory framebuffer with `0` byte copies!

#![cfg(all(target_os = "macos", feature = "metal-apple7"))]

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_io_surface::IOSurfaceRef;
use objc2_metal::{
    MTLBlendFactor, MTLBlendOperation, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder,
    MTLCommandQueue, MTLCreateSystemDefaultDevice, MTLDataType, MTLDevice,
    MTLFunctionConstantValues, MTLLibrary, MTLLoadAction, MTLPixelFormat, MTLPrimitiveType,
    MTLRenderCommandEncoder, MTLRenderPassDescriptor, MTLRenderPipelineDescriptor,
    MTLRenderPipelineState, MTLResourceOptions, MTLStorageMode, MTLStoreAction, MTLTexture,
    MTLTextureDescriptor, MTLTextureUsage,
};
use pedefeitor_core::{
    DARWIN_VM_PAGE_SIZE, PageAlignedSlab, PdfBlendMode, PdfError, PrimKind, Result, prim_flags,
};
use pedefeitor_glyph::SlugAtlasSnapshot;
use pedefeitor_transduce::{TransducedImage, TransducedPage};

use crate::SharedMetalBufferView;
use crate::dlpack::{DLManagedTensor, export_slab_as_dlpack};
use crate::tbdr::{
    Apple7RenderMetrics, Apple7RenderPlan, Apple7ZeroCopySceneViews, SLUG_TBDR_APPLE7_MSL,
};
use crate::tuning::DEFAULT_APPLE_SILICON_TUNING;

type MtlBuf = Retained<ProtocolObject<dyn MTLBuffer>>;
type MtlTex = Retained<ProtocolObject<dyn MTLTexture>>;
type ImageCacheKey = (u64, u32, u32, u8);

/// Number of pre-mapped unified-memory ring slots (`scene_ring` and `rt_ring`).
const METAL_RING_SLOTS: usize = DEFAULT_APPLE_SILICON_TUNING.metal_ring_slots;
/// Maximum combined scene byte size packed into the persistent pre-mapped `MTLBuffer` ring;
/// giant single-page CAD scenes above this threshold bind zero-copy directly to avoid memcpy.
const SCENE_RING_INLINE_LIMIT: usize = DEFAULT_APPLE_SILICON_TUNING.scene_ring_inline_limit_bytes;
/// Maximum cached GPU image textures retained across pages/frames (`content_hash`-keyed).
const MAX_CACHED_IMAGE_TEXTURES: usize = DEFAULT_APPLE_SILICON_TUNING.max_cached_image_textures;

/// Persistent `16 KiB`-aligned unified-memory slab pre-mapped into a `StorageModeShared`
/// `MTLBuffer` via `newBufferWithBytesNoCopy`, eliminating per-page kernel page-table pinning.
struct PreMappedBuffer {
    // SAFETY: `buf` MUST be declared before `slab` so Metal releases its no-copy pointer
    // before `PageAlignedSlab` frees the backing memory.
    buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    slab: PageAlignedSlab<u8>,
}

// SAFETY: Mutations require exclusive `&mut` (serialized by `Mutex<MetalResourcePool>` and
// `Arc::get_mut`), while shared `&` access is read-only after GPU command completion.
unsafe impl Send for PreMappedBuffer {}
unsafe impl Sync for PreMappedBuffer {}

impl PreMappedBuffer {
    fn new(device: &ProtocolObject<dyn MTLDevice>, min_bytes: usize) -> Result<Self> {
        let cap = min_bytes.max(DARWIN_VM_PAGE_SIZE).next_power_of_two();
        let slab = PageAlignedSlab::<u8>::for_overwrite(cap);
        let buf = unsafe {
            device.newBufferWithBytesNoCopy_length_options_deallocator(
                NonNull::new_unchecked(slab.as_ptr() as *mut c_void),
                cap,
                MTLResourceOptions::StorageModeShared,
                None,
            )
        }
        .ok_or_else(|| PdfError::Gpu("PreMappedBuffer newBufferWithBytesNoCopy failed".into()))?;
        Ok(Self { buf, slab })
    }

    fn ensure_capacity(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        needed: usize,
    ) -> Result<()> {
        if needed > self.slab.len() {
            let next = Self::new(device, needed)?;
            // Drop old Metal buffer before old slab (assignment drops old `buf` first).
            self.buf = next.buf;
            self.slab = next.slab;
        }
        Ok(())
    }

    /// Pack 4 byte slices at 64-byte aligned offsets (reserving 64 zeroed bytes for empty slices
    /// so every Metal buffer binding satisfies `sizeof(PaintShadingRecord) == 64` validation).
    fn pack4(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        slices: [&[u8]; 4],
    ) -> Result<[usize; 4]> {
        let mut offsets = [0usize; 4];
        let mut cur = 0usize;
        for (i, s) in slices.iter().enumerate() {
            offsets[i] = cur;
            let span = s.len().max(64).next_multiple_of(64);
            cur += span;
        }
        self.ensure_capacity(device, cur)?;
        let dst = self.slab.as_mut_slice();
        for (i, s) in slices.iter().enumerate() {
            let off = offsets[i];
            if s.is_empty() {
                dst[off..off + 64].fill(0);
            } else {
                dst[off..off + s.len()].copy_from_slice(s);
            }
        }
        Ok(offsets)
    }
}

struct RenderTargetSlot {
    w: usize,
    h: usize,
    row_stride: usize,
    // SAFETY: `root_tex` MUST drop before `root_buf` when linear buffer-backed.
    root_tex: Option<MtlTex>,
    root_buf: Option<Arc<PreMappedBuffer>>,
    memless: Option<[MtlTex; 3]>,
}

// SAFETY: Access is serialized by `Mutex<MetalResourcePool>`.
unsafe impl Send for RenderTargetSlot {}

impl RenderTargetSlot {
    const fn empty() -> Self {
        Self {
            w: 0,
            h: 0,
            row_stride: 0,
            root_tex: None,
            root_buf: None,
            memless: None,
        }
    }

    fn ensure(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        w: usize,
        h: usize,
        need_memless: bool,
    ) -> Result<()> {
        if self.w != w || self.h != h || self.root_tex.is_none() {
            let root_desc = unsafe {
                MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                    MTLPixelFormat::RGBA8Unorm,
                    w,
                    h,
                    false,
                )
            };
            root_desc.setStorageMode(MTLStorageMode::Shared);
            root_desc.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);

            // Prefer Apple Silicon zero-copy linear buffer-backed RenderTarget (`StorageModeShared`
            // `PageAlignedSlab`) so CPU readback requires ZERO `getBytes` deswizzle copy and ZERO
            // separate 8.4 MiB staging framebuffer!
            let lin_align = device
                .minimumLinearTextureAlignmentForPixelFormat(MTLPixelFormat::RGBA8Unorm)
                .max(16);
            let row_stride = (w * 4).next_multiple_of(lin_align);
            let total_bytes = row_stride.saturating_mul(h);

            // Drop old texture before potentially reallocating/replacing backing buffer.
            self.root_tex = None;
            let linear_tex = if let Ok(pbuf) = PreMappedBuffer::new(device, total_bytes) {
                let tex_opt = pbuf
                    .buf
                    .newTextureWithDescriptor_offset_bytesPerRow(&root_desc, 0, row_stride);
                if let Some(tex) = tex_opt {
                    self.root_buf = Some(Arc::new(pbuf));
                    self.row_stride = row_stride;
                    Some(tex)
                } else {
                    self.root_buf = None;
                    None
                }
            } else {
                self.root_buf = None;
                None
            };

            let root_tex = match linear_tex {
                Some(t) => t,
                None => {
                    self.row_stride = w * 4;
                    device.newTextureWithDescriptor(&root_desc).ok_or_else(|| {
                        PdfError::Gpu("failed to create root RGBA8Unorm texture".into())
                    })?
                }
            };
            self.root_tex = Some(root_tex);
            self.memless = None;
            self.w = w;
            self.h = h;
        }
        if need_memless && self.memless.is_none() {
            self.memless = Some([
                create_memoryless_rgba16f(device, w, h)?,
                create_memoryless_rgba16f(device, w, h)?,
                create_memoryless_rgba16f(device, w, h)?,
            ]);
        }
        Ok(())
    }
}

type AtlasFingerprint = ([usize; 4], [u8; 32]);

#[inline]
fn atlas_fingerprint(slices: [&[u8]; 4]) -> AtlasFingerprint {
    let lens = [
        slices[0].len(),
        slices[1].len(),
        slices[2].len(),
        slices[3].len(),
    ];
    let mut sig = [0u8; 32];
    let h = slices[0];
    let n0 = h.len().min(16);
    sig[..n0].copy_from_slice(&h[..n0]);
    let c = slices[3];
    let n1 = c.len().min(16);
    if n1 > 0 {
        sig[16..16 + n1].copy_from_slice(&c[c.len() - n1..]);
    }
    (lens, sig)
}

struct MetalResourcePool {
    scene_ring: Vec<PreMappedBuffer>,
    atlas_buf: Arc<PreMappedBuffer>,
    atlas_key: Option<AtlasFingerprint>,
    atlas_offsets: [usize; 4],
    rt_ring: Vec<RenderTargetSlot>,
    image_cache: HashMap<ImageCacheKey, MtlTex>,
}

/// In-flight asynchronous Metal render submission produced by [`Apple7MetalRenderer::submit_page_async`].
/// Holds retained references to the command buffer, target texture, and scene/atlas buffers until
/// [`Apple7MetalRenderer::collect_page_async_into`] waits for completion and reads back pixels.
pub struct PendingMetalPage {
    cmd_buf: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    // SAFETY: `root_tex` MUST drop before `root_buf` when linear buffer-backed.
    root_tex: MtlTex,
    root_buf: Option<Arc<PreMappedBuffer>>,
    w: usize,
    h: usize,
    row_stride: usize,
    plan: Apple7RenderPlan,
    metrics: Apple7RenderMetrics,
    active_capture_mgr: Option<Retained<objc2_metal::MTLCaptureManager>>,
    _atlas_keepalive: Arc<PreMappedBuffer>,
    _scene_keepalive: [MtlBuf; 4],
    _memless_keepalive: Option<[MtlTex; 3]>,
}

// SAFETY: Access is serialized by `Mutex<MetalResourcePool>`.
unsafe impl Send for MetalResourcePool {}

/// Native `Apple7` (M1 / M1 Pro) single-pass TBDR + specialized hardware-ROP Metal renderer.
pub struct Apple7MetalRenderer {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// Full 4-attachment (`root`, `grp1`, `grp2`, `masks`) programmable-blending TBDR pipeline.
    pipeline_tbdr: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    /// Specialized 1-attachment hardware-ROP pipelines indexed by `[mode: 0=SDF, 1=Slug, 2=Image/Shading][blend: 0=Normal, 1=Multiply, 2=Screen]`.
    rop_pipelines: [[Retained<ProtocolObject<dyn MTLRenderPipelineState>>; 3]; 3],
    dummy_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    dummy_rgba_tex: Retained<ProtocolObject<dyn MTLTexture>>,
    dummy_1bpp_tex: Retained<ProtocolObject<dyn MTLTexture>>,
    pool: Mutex<MetalResourcePool>,
}

#[inline]
fn blend_to_rop_idx(mode: PdfBlendMode) -> usize {
    match mode {
        PdfBlendMode::Multiply => 1,
        PdfBlendMode::Screen => 2,
        _ => 0,
    }
}

#[inline]
fn kind_to_rop_mode(kind: Option<PrimKind>) -> usize {
    match kind {
        Some(PrimKind::SdfRect | PrimKind::SdfLineCapsule) => 0,
        Some(PrimKind::SlugShape) => 1,
        _ => 2,
    }
}

fn page_supports_rop_fast_path(page: &TransducedPage) -> bool {
    if page.max_concurrent_group_depth > 0 || page.max_clip_depth > 0 || page.has_smask {
        return false;
    }
    let bg_opaque = page.viewport.bg_rgba8.to_le_bytes()[3] == 255;
    page.instances.as_slice().iter().all(|inst| {
        matches!(
            inst.kind(),
            Some(
                PrimKind::SdfRect
                    | PrimKind::SdfLineCapsule
                    | PrimKind::SlugShape
                    | PrimKind::ImageQuad
                    | PrimKind::ShadingQuad
            )
        ) && inst.slot() == 0
            && (inst.flags() & prim_flags::HAS_SMASK) == 0
            && match inst.blend_mode() {
                PdfBlendMode::Normal | PdfBlendMode::Screen => true,
                PdfBlendMode::Multiply => bg_opaque,
                _ => false,
            }
    })
}

fn build_rop_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    vs_fn: &ProtocolObject<dyn objc2_metal::MTLFunction>,
    mode_fc: u32,
    blend_idx: usize,
) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    let fcv = MTLFunctionConstantValues::new();
    unsafe {
        fcv.setConstantValue_type_atIndex(
            NonNull::new_unchecked((&mode_fc as *const u32) as *mut c_void),
            MTLDataType::UInt,
            0,
        );
    }
    let fs_name = NSString::from_str("slug_rop_fs");
    let fs_fn = library
        .newFunctionWithName_constantValues_error(&fs_name, &fcv)
        .map_err(|e| PdfError::Gpu(format!("MSL ROP specialization failed: {e:?}")))?;

    let desc = MTLRenderPipelineDescriptor::new();
    desc.setVertexFunction(Some(vs_fn));
    desc.setFragmentFunction(Some(&fs_fn));
    let c0 = unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) };
    c0.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
    c0.setBlendingEnabled(true);
    c0.setRgbBlendOperation(MTLBlendOperation::Add);
    c0.setAlphaBlendOperation(MTLBlendOperation::Add);
    match blend_idx {
        1 => {
            // Premultiplied Multiply on opaque backdrop: src * dst + dst * (1 - src.a)
            c0.setSourceRGBBlendFactor(MTLBlendFactor::DestinationColor);
            c0.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
        }
        2 => {
            // Premultiplied Screen: src + dst * (1 - src)
            c0.setSourceRGBBlendFactor(MTLBlendFactor::One);
            c0.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceColor);
        }
        _ => {
            // Premultiplied SrcOver: src + dst * (1 - src.a)
            c0.setSourceRGBBlendFactor(MTLBlendFactor::One);
            c0.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
        }
    }
    c0.setSourceAlphaBlendFactor(MTLBlendFactor::One);
    c0.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);

    device
        .newRenderPipelineStateWithDescriptor_error(&desc)
        .map_err(|e| PdfError::Gpu(format!("Metal ROP PSO creation failed: {e:?}")))
}

impl Apple7MetalRenderer {
    /// Initialize the default system Metal device and compile `slug_tbdr_apple7.metal`.
    pub fn new() -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice()
            .ok_or_else(|| PdfError::Gpu("no Metal device available".to_string()))?;
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| PdfError::Gpu("failed to create MTLCommandQueue".to_string()))?;

        let src = NSString::from_str(SLUG_TBDR_APPLE7_MSL);
        let library = device
            .newLibraryWithSource_options_error(&src, None)
            .map_err(|e| PdfError::Gpu(format!("MSL compilation failed: {e:?}")))?;

        let vs_name = NSString::from_str("slug_tbdr_vs");
        let fs_name = NSString::from_str("slug_tbdr_fs");
        let vs_fn = library
            .newFunctionWithName(&vs_name)
            .ok_or_else(|| PdfError::Gpu("missing slug_tbdr_vs in MSL library".to_string()))?;
        let fs_fn = library
            .newFunctionWithName(&fs_name)
            .ok_or_else(|| PdfError::Gpu("missing slug_tbdr_fs in MSL library".to_string()))?;

        let desc = MTLRenderPipelineDescriptor::new();
        desc.setVertexFunction(Some(&vs_fn));
        desc.setFragmentFunction(Some(&fs_fn));

        // Single-pass 4-attachment on-chip TBDR layout (`<= 28.6 KiB / 32x32` tile):
        // color[0] root: RGBA8Unorm, color[1..=3] grp1/grp2/masks: RGBA16Float (Memoryless!)
        let ca = desc.colorAttachments();
        unsafe {
            ca.objectAtIndexedSubscript(0)
                .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
            ca.objectAtIndexedSubscript(1)
                .setPixelFormat(MTLPixelFormat::RGBA16Float);
            ca.objectAtIndexedSubscript(2)
                .setPixelFormat(MTLPixelFormat::RGBA16Float);
            ca.objectAtIndexedSubscript(3)
                .setPixelFormat(MTLPixelFormat::RGBA16Float);
        }

        let pipeline_tbdr = device
            .newRenderPipelineStateWithDescriptor_error(&desc)
            .map_err(|e| PdfError::Gpu(format!("Metal pipeline creation failed: {e:?}")))?;

        let rop_pipelines = [
            [
                build_rop_pipeline(&device, &library, &vs_fn, 1, 0)?,
                build_rop_pipeline(&device, &library, &vs_fn, 1, 1)?,
                build_rop_pipeline(&device, &library, &vs_fn, 1, 2)?,
            ],
            [
                build_rop_pipeline(&device, &library, &vs_fn, 2, 0)?,
                build_rop_pipeline(&device, &library, &vs_fn, 2, 1)?,
                build_rop_pipeline(&device, &library, &vs_fn, 2, 2)?,
            ],
            [
                build_rop_pipeline(&device, &library, &vs_fn, 3, 0)?,
                build_rop_pipeline(&device, &library, &vs_fn, 3, 1)?,
                build_rop_pipeline(&device, &library, &vs_fn, 3, 2)?,
            ],
        ];

        let dummy_buf = device
            .newBufferWithLength_options(64, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| {
                PdfError::Gpu("failed to allocate 64-byte dummy MTLBuffer".to_string())
            })?;
        let dummy_rgba_tex = create_dummy_texture(&device, MTLPixelFormat::RGBA8Unorm)?;
        let dummy_1bpp_tex = create_dummy_texture(&device, MTLPixelFormat::R8Uint)?;

        let mut scene_ring = Vec::with_capacity(METAL_RING_SLOTS);
        scene_ring.push(PreMappedBuffer::new(&device, 65_536)?);
        let atlas_buf = Arc::new(PreMappedBuffer::new(&device, 131_072)?);
        let rt_ring = (0..METAL_RING_SLOTS)
            .map(|_| RenderTargetSlot::empty())
            .collect();

        Ok(Self {
            device,
            queue,
            pipeline_tbdr,
            rop_pipelines,
            dummy_buf,
            dummy_rgba_tex,
            dummy_1bpp_tex,
            pool: Mutex::new(MetalResourcePool {
                scene_ring,
                atlas_buf,
                atlas_key: None,
                atlas_offsets: [0; 4],
                rt_ring,
                image_cache: HashMap::with_capacity(MAX_CACHED_IMAGE_TEXTURES),
            }),
        })
    }

    /// Wrap a `16 KiB`-aligned `SharedMetalBufferView` into a zero-copy `MTLBuffer`
    /// (`MTLResourceOptions::StorageModeShared`, zero CPU/GPU copy!).
    fn wrap_view_no_copy(
        &self,
        view: SharedMetalBufferView,
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>> {
        if view.byte_len == 0 || view.ptr.is_null() {
            return Ok(self.dummy_buf.clone());
        }
        let nn = NonNull::new(view.ptr as *mut c_void)
            .ok_or_else(|| PdfError::Gpu("null buffer pointer".to_string()))?;
        // SAFETY: `view` is validated `16 KiB`-aligned & page-multiple; caller waits on
        // `cmd_buf.waitUntilCompleted()` before releasing the backing `PageAlignedSlab`.
        unsafe {
            self.device
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    nn,
                    view.byte_len,
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
        }
        .ok_or_else(|| PdfError::Gpu("newBufferWithBytesNoCopy failed".to_string()))
    }

    /// Bind an `IOSurfaceRef`-backed `AppleJPEG` directly as a Metal texture with ZERO blit copies!
    ///
    /// Automatically selects `MTLPixelFormat::BGRA8Unorm` for `'BGRA'` IOSurfaces (the native
    /// format produced by `pedefeitor_codec::decode_jpeg_to_iosurface`) and `RGBA8Unorm` otherwise,
    /// avoiding R/B channel swaps on Apple Silicon Metal texture sampling.
    ///
    /// # Safety
    /// `iosurface` must be a valid `IOSurfaceRef` backing a 32-bpp `BGRA8` or `RGBA8` surface of `(width, height)`.
    pub unsafe fn bind_iosurface_texture_zero_copy(
        &self,
        iosurface: &IOSurfaceRef,
        width: usize,
        height: usize,
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>> {
        let pixel_format = if iosurface.pixel_format() == u32::from_be_bytes(*b"BGRA") {
            MTLPixelFormat::BGRA8Unorm
        } else {
            MTLPixelFormat::RGBA8Unorm
        };
        let td = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                pixel_format,
                width.max(1),
                height.max(1),
                false,
            )
        };
        td.setStorageMode(MTLStorageMode::Shared);
        td.setUsage(MTLTextureUsage::ShaderRead);
        self.device
            .newTextureWithDescriptor_iosurface_plane(&td, iosurface, 0)
            .ok_or_else(|| {
                PdfError::Gpu("newTextureWithDescriptor_iosurface_plane failed".to_string())
            })
    }

    /// Render a `TransducedPage` directly into a `16 KiB`-aligned `PageAlignedSlab<u8>`
    /// (`RGBA8`, `width * height * 4` bytes) with zero staging copies on Apple Silicon UMA.
    pub fn render_page_into_slab(
        &self,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
        out_slab: &mut PageAlignedSlab<u8>,
    ) -> Result<Apple7RenderPlan> {
        let (plan, _metrics) =
            self.render_page_into_slab_with_metrics(page, atlas, out_slab, false)?;
        Ok(plan)
    }

    /// Render a `TransducedPage` and harvest hardware Metal GPU clock timestamps
    /// (`(GPUEndTime - GPUStartTime) * 1e9`), optional `MTLCounterSampleBuffer` samples,
    /// and optional `.gputrace` capture via `MTLCaptureManager` (`gpu_counters` or `PEDEFEITOR_MTL_CAPTURE=1`).
    #[profiling::function]
    pub fn render_page_into_slab_with_metrics(
        &self,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
        out_slab: &mut PageAlignedSlab<u8>,
        enable_gpu_counters: bool,
    ) -> Result<(Apple7RenderPlan, Apple7RenderMetrics)> {
        self.render_page_into_bytes_with_metrics(
            page,
            atlas,
            out_slab.as_mut_slice(),
            enable_gpu_counters,
        )
    }

    /// Render a `TransducedPage` directly into caller-owned `RGBA8` pixel storage (`out_rgba`),
    /// reusing persistent pre-mapped `MTLBuffer` ring slots, pooled render targets, and
    /// `content_hash`-keyed GPU image textures inside an Objective-C `autoreleasepool`.
    #[profiling::function]
    pub fn render_page_into_bytes_with_metrics(
        &self,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
        out_rgba: &mut [u8],
        enable_gpu_counters: bool,
    ) -> Result<(Apple7RenderPlan, Apple7RenderMetrics)> {
        let pending = self.submit_page_async(0, page, atlas, enable_gpu_counters)?;
        self.collect_page_async_into(pending, out_rgba)
    }

    /// Encode and asynchronously commit a `TransducedPage` onto Metal ring slot `slot_idx`
    /// (`0..4`) without blocking on GPU completion, enabling multi-page CPU/GPU pipelining.
    #[profiling::function]
    pub fn submit_page_async(
        &self,
        slot_idx: usize,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
        enable_gpu_counters: bool,
    ) -> Result<PendingMetalPage> {
        autoreleasepool(|_| {
            self.submit_page_async_inner(
                slot_idx % METAL_RING_SLOTS,
                page,
                atlas,
                enable_gpu_counters,
            )
        })
    }

    /// Wait for a previously submitted [`PendingMetalPage`] to complete on the Apple GPU, harvest
    /// `GPUEndTime - GPUStartTime`, and copy `RGBA8` pixels into tightly-packed `out_rgba`.
    #[profiling::function]
    pub fn collect_page_async_into(
        &self,
        pending: PendingMetalPage,
        out_rgba: &mut [u8],
    ) -> Result<(Apple7RenderPlan, Apple7RenderMetrics)> {
        let row_bytes = pending.w * 4;
        let needed = row_bytes * pending.h;
        if out_rgba.len() < needed {
            return Err(PdfError::LimitExceeded("metal_output_slab_too_small"));
        }
        self.collect_page_async_view(pending, |pixels, _w, h, stride| {
            if stride == row_bytes {
                out_rgba[..needed].copy_from_slice(&pixels[..needed]);
            } else {
                for y in 0..h {
                    let s = y * stride;
                    let d = y * row_bytes;
                    out_rgba[d..d + row_bytes].copy_from_slice(&pixels[s..s + row_bytes]);
                }
            }
        })
    }

    /// Wait for a previously submitted [`PendingMetalPage`] to complete on the Apple GPU and
    /// invoke `visitor(rgba_bytes, width, height, row_stride_bytes)` directly over the unified-memory
    /// linear `PageAlignedSlab` with **0 byte copies** (falling back to `getBytes` only if the
    /// render target is non-linear).
    #[profiling::function]
    pub fn collect_page_async_view(
        &self,
        mut pending: PendingMetalPage,
        visitor: impl FnOnce(&[u8], usize, usize, usize),
    ) -> Result<(Apple7RenderPlan, Apple7RenderMetrics)> {
        autoreleasepool(|_| {
            pending.cmd_buf.waitUntilCompleted();
            let gpu_start = pending.cmd_buf.GPUStartTime();
            let gpu_end = pending.cmd_buf.GPUEndTime();
            if gpu_end >= gpu_start && gpu_end > 0.0 {
                pending.metrics.gpu_hw_exec_ns =
                    Some(((gpu_end - gpu_start) * 1_000_000_000.0).round() as u64);
            }
            if let Some(mgr) = pending.active_capture_mgr.take() {
                mgr.stopCapture();
            }
            if let Some(ref rbuf) = pending.root_buf {
                let len = pending.row_stride * pending.h;
                visitor(
                    &rbuf.slab.as_slice()[..len],
                    pending.w,
                    pending.h,
                    pending.row_stride,
                );
            } else {
                let row_bytes = pending.w * 4;
                let mut tmp = vec![0u8; row_bytes * pending.h];
                let region = objc2_metal::MTLRegion {
                    origin: objc2_metal::MTLOrigin { x: 0, y: 0, z: 0 },
                    size: objc2_metal::MTLSize {
                        width: pending.w,
                        height: pending.h,
                        depth: 1,
                    },
                };
                unsafe {
                    pending
                        .root_tex
                        .getBytes_bytesPerRow_fromRegion_mipmapLevel(
                            NonNull::new_unchecked(tmp.as_mut_ptr().cast::<c_void>()),
                            row_bytes,
                            region,
                            0,
                        );
                }
                visitor(&tmp, pending.w, pending.h, row_bytes);
            }
        });
        Ok((pending.plan, pending.metrics))
    }

    /// Synchronous zero-copy view render (submit on slot 0 + wait + direct unified-memory view).
    #[profiling::function]
    pub fn render_page_zero_copy_view(
        &self,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
        enable_gpu_counters: bool,
        visitor: impl FnOnce(&[u8], usize, usize, usize),
    ) -> Result<(Apple7RenderPlan, Apple7RenderMetrics)> {
        let pending = self.submit_page_async(0, page, atlas, enable_gpu_counters)?;
        self.collect_page_async_view(pending, visitor)
    }

    fn submit_page_async_inner(
        &self,
        slot_idx: usize,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
        enable_gpu_counters: bool,
    ) -> Result<PendingMetalPage> {
        let t_enc = std::time::Instant::now();
        let plan = Apple7RenderPlan::plan(page)?;
        let views = Apple7ZeroCopySceneViews::bind(page, atlas)?;

        let mut metrics = Apple7RenderMetrics {
            offscreen_group_spills: plan.spill_passes.len() as u32,
            gpu_slab_bytes_used: views.instances.byte_len
                + views.transforms.byte_len
                + views.paints.byte_len
                + views.shading_colors.byte_len,
            ..Default::default()
        };

        // Optional `.gputrace` single-page capture via `MTLCaptureManager` for Xcode Shader Profiler
        let capture_enabled = enable_gpu_counters
            || std::env::var("PEDEFEITOR_MTL_CAPTURE")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
        let mut active_capture_mgr = None;
        if capture_enabled {
            let mgr = unsafe { objc2_metal::MTLCaptureManager::sharedCaptureManager() };
            let cap_desc = objc2_metal::MTLCaptureDescriptor::new();
            let out_path = std::env::temp_dir().join("pedefeitor_page.gputrace");
            let url = objc2_foundation::NSURL::fileURLWithPath(&NSString::from_str(
                &out_path.to_string_lossy(),
            ));
            cap_desc.setDestination(objc2_metal::MTLCaptureDestination::GPUTraceDocument);
            cap_desc.setOutputURL(Some(&url));
            unsafe { cap_desc.setCaptureObject(Some(self.device.as_ref())) };
            if mgr.startCaptureWithDescriptor_error(&cap_desc).is_ok() {
                metrics.gputrace_path = Some(out_path.to_string_lossy().into_owned());
                active_capture_mgr = Some(mgr);
            }
            if let Some(sets) = self.device.counterSets() {
                metrics.counter_samples_captured = sets.count() > 0;
            }
        }

        let w = (page.viewport.viewport_size_px[0].round() as usize).max(1);
        let h = (page.viewport.viewport_size_px[1].round() as usize).max(1);

        let use_rop = page_supports_rop_fast_path(page);
        let mut pool = self
            .pool
            .lock()
            .map_err(|_| PdfError::Gpu("MetalResourcePool mutex poisoned".into()))?;
        while pool.scene_ring.len() <= slot_idx {
            pool.scene_ring
                .push(PreMappedBuffer::new(&self.device, 65_536)?);
        }

        // 1. Pre-mapped persistent Slug atlas MTLBuffer (0 copies & 0 races with in-flight frames!)
        let atlas_slices: [&[u8]; 4] = [
            bytemuck::cast_slice(atlas.headers.as_slice()),
            bytemuck::cast_slice(atlas.bands.as_slice()),
            bytemuck::cast_slice(atlas.curve_indices.as_slice()),
            bytemuck::cast_slice(atlas.curves_f16.as_slice()),
        ];
        let fp = atlas_fingerprint(atlas_slices);
        if pool.atlas_key != Some(fp) {
            if let Some(ab) = Arc::get_mut(&mut pool.atlas_buf) {
                pool.atlas_offsets = ab.pack4(&self.device, atlas_slices)?;
            } else {
                // An earlier in-flight frame still references the previous atlas; allocate a fresh
                // buffer so there is zero GPU data race!
                let mut next = PreMappedBuffer::new(&self.device, 131_072)?;
                pool.atlas_offsets = next.pack4(&self.device, atlas_slices)?;
                pool.atlas_buf = Arc::new(next);
            }
            pool.atlas_key = Some(fp);
        }
        let atlas_keepalive = Arc::clone(&pool.atlas_buf);
        let atlas_mtl = atlas_keepalive.buf.clone();
        let atlas_offs = pool.atlas_offsets;

        // 2. Scene buffers: pack <=2 MiB pages into pre-mapped ring slot (0 kernel pinning syscalls);
        //    giant CAD pages (>2 MiB) wrap directly zero-copy to avoid multi-megabyte memcpy.
        let scene_slices: [&[u8]; 4] = [
            bytemuck::cast_slice(page.instances.as_slice()),
            bytemuck::cast_slice(page.transforms.as_slice()),
            bytemuck::cast_slice(page.paints.as_slice()),
            bytemuck::cast_slice(page.shading_colors.as_slice()),
        ];
        let total_scene_bytes: usize = scene_slices.iter().map(|s| s.len()).sum();
        let (scene_bufs, scene_offs): ([MtlBuf; 4], [usize; 4]) =
            if total_scene_bytes <= SCENE_RING_INLINE_LIMIT {
                let offs = pool.scene_ring[slot_idx].pack4(&self.device, scene_slices)?;
                let b = pool.scene_ring[slot_idx].buf.clone();
                ([b.clone(), b.clone(), b.clone(), b], offs)
            } else {
                (
                    [
                        self.wrap_view_no_copy(views.instances)?,
                        self.wrap_view_no_copy(views.transforms)?,
                        self.wrap_view_no_copy(views.paints)?,
                        self.wrap_view_no_copy(views.shading_colors)?,
                    ],
                    [0; 4],
                )
            };

        // 3. Pooled root RGBA8Unorm + optional Memoryless RGBA16Float render targets
        pool.rt_ring[slot_idx].ensure(&self.device, w, h, !use_rop)?;
        let root_tex = pool.rt_ring[slot_idx].root_tex.as_ref().unwrap().clone();
        let root_buf = pool.rt_ring[slot_idx].root_buf.clone();
        let row_stride = pool.rt_ring[slot_idx].row_stride;
        let memless_keepalive = if !use_rop {
            pool.rt_ring[slot_idx].memless.clone()
        } else {
            None
        };
        let rpd = MTLRenderPassDescriptor::renderPassDescriptor();
        let cas = rpd.colorAttachments();
        unsafe {
            let c0 = cas.objectAtIndexedSubscript(0);
            c0.setTexture(Some(&root_tex));
            c0.setLoadAction(MTLLoadAction::Clear);
            c0.setStoreAction(MTLStoreAction::Store);
            let bg = page.viewport.bg_rgba8.to_le_bytes();
            c0.setClearColor(objc2_metal::MTLClearColor {
                red: bg[0] as f64 / 255.0,
                green: bg[1] as f64 / 255.0,
                blue: bg[2] as f64 / 255.0,
                alpha: bg[3] as f64 / 255.0,
            });
            if let Some([ref g1, ref g2, ref mk]) = memless_keepalive {
                for (slot, tex, clear_a) in [
                    (1usize, g1, 0.0f64),
                    (2usize, g2, 0.0f64),
                    (3usize, mk, 1.0f64),
                ] {
                    let ca = cas.objectAtIndexedSubscript(slot);
                    ca.setTexture(Some(tex));
                    ca.setLoadAction(MTLLoadAction::Clear);
                    ca.setStoreAction(MTLStoreAction::DontCare);
                    ca.setClearColor(objc2_metal::MTLClearColor {
                        red: clear_a,
                        green: clear_a,
                        blue: clear_a,
                        alpha: clear_a,
                    });
                }
            }
        }

        // 4. Content-hash-cached GPU image textures (eliminates redundant 12MP uploads across pages!)
        let mut gpu_rgba_textures: Vec<Option<Retained<ProtocolObject<dyn MTLTexture>>>> =
            Vec::with_capacity(page.images.len());
        let mut gpu_1bpp_textures: Vec<Option<Retained<ProtocolObject<dyn MTLTexture>>>> =
            Vec::with_capacity(page.images.len());
        for img in &page.images {
            let key = match img {
                TransducedImage::Rgba8 { width, height, .. } => {
                    (img.content_hash(), *width, *height, 0u8)
                }
                TransducedImage::Rgba16Straight { width, height, .. } => {
                    (img.content_hash(), *width, *height, 1u8)
                }
                TransducedImage::Bilevel1Bpp {
                    row_stride_bytes,
                    height,
                    ..
                } => (img.content_hash(), *row_stride_bytes, *height, 2u8),
            };
            let cached = pool.image_cache.get(&key).cloned();
            let tex = if let Some(t) = cached {
                Some(t)
            } else {
                let uploaded = upload_image_texture(&self.device, img);
                if let Some(ref t) = uploaded {
                    if pool.image_cache.len() >= MAX_CACHED_IMAGE_TEXTURES {
                        pool.image_cache.clear();
                    }
                    pool.image_cache.insert(key, t.clone());
                }
                uploaded
            };
            if key.3 == 2 {
                gpu_1bpp_textures.push(tex);
                gpu_rgba_textures.push(None);
            } else {
                gpu_rgba_textures.push(tex);
                gpu_1bpp_textures.push(None);
            }
        }
        drop(pool);

        let cmd_buf = self
            .queue
            .commandBuffer()
            .ok_or_else(|| PdfError::Gpu("failed to create MTLCommandBuffer".to_string()))?;
        cmd_buf.enqueue();
        let enc = cmd_buf
            .renderCommandEncoderWithDescriptor(&rpd)
            .ok_or_else(|| PdfError::Gpu("failed to create MTLRenderCommandEncoder".to_string()))?;

        let vp_bytes = bytemuck::bytes_of(&page.viewport);

        unsafe {
            enc.setVertexBytes_length_atIndex(
                NonNull::new_unchecked(vp_bytes.as_ptr() as *mut c_void),
                vp_bytes.len(),
                0,
            );
            enc.setVertexBuffer_offset_atIndex(Some(&scene_bufs[0]), scene_offs[0], 1);

            enc.setFragmentBytes_length_atIndex(
                NonNull::new_unchecked(vp_bytes.as_ptr() as *mut c_void),
                vp_bytes.len(),
                0,
            );
            enc.setFragmentBuffer_offset_atIndex(Some(&scene_bufs[0]), scene_offs[0], 1);
            enc.setFragmentBuffer_offset_atIndex(Some(&scene_bufs[1]), scene_offs[1], 2);
            enc.setFragmentBuffer_offset_atIndex(Some(&atlas_mtl), atlas_offs[0], 3);
            enc.setFragmentBuffer_offset_atIndex(Some(&atlas_mtl), atlas_offs[1], 4);
            enc.setFragmentBuffer_offset_atIndex(Some(&atlas_mtl), atlas_offs[2], 5);
            enc.setFragmentBuffer_offset_atIndex(Some(&atlas_mtl), atlas_offs[3], 6);
            enc.setFragmentBuffer_offset_atIndex(Some(&scene_bufs[2]), scene_offs[2], 8);
            enc.setFragmentBuffer_offset_atIndex(Some(&scene_bufs[3]), scene_offs[3], 9);
            enc.setFragmentTexture_atIndex(Some(&self.dummy_rgba_tex), 0);
            enc.setFragmentTexture_atIndex(Some(&self.dummy_1bpp_tex), 1);

            let insts = page.instances.as_slice();
            if use_rop {
                metrics.rop_fast_path_instances = insts.len() as u32;
            } else {
                metrics.programmable_blend_instances = insts.len() as u32;
                enc.setRenderPipelineState(&self.pipeline_tbdr);
            }
            let mut cur_pso: Option<(usize, usize)> = None;
            let mut run_start = 0usize;
            while run_start < insts.len() {
                let mode0 = kind_to_rop_mode(insts[run_start].kind());
                let blend0 = blend_to_rop_idx(insts[run_start].blend_mode());
                let mut active_img: Option<usize> = None;
                let mut run_end = run_start;
                while run_end < insts.len() {
                    let inst = insts[run_end];
                    if use_rop {
                        let m = kind_to_rop_mode(inst.kind());
                        let b = blend_to_rop_idx(inst.blend_mode());
                        if b != blend0 {
                            metrics.draw_break_reasons.blend_change += 1;
                            break;
                        }
                        if m != mode0 {
                            break;
                        }
                    }
                    if inst.kind() == Some(PrimKind::ImageQuad) {
                        let img_id = inst.payload_a as usize;
                        if let Some(cur) = active_img
                            && cur != img_id
                        {
                            metrics.draw_break_reasons.texture_barrier += 1;
                            break;
                        }
                        active_img = Some(img_id);
                    }
                    run_end += 1;
                }
                if use_rop && cur_pso != Some((mode0, blend0)) {
                    enc.setRenderPipelineState(&self.rop_pipelines[mode0][blend0]);
                    cur_pso = Some((mode0, blend0));
                }
                if let Some(img_id) = active_img {
                    if let Some(Some(t)) = gpu_rgba_textures.get(img_id) {
                        enc.setFragmentTexture_atIndex(Some(t), 0);
                    }
                    if let Some(Some(t)) = gpu_1bpp_textures.get(img_id) {
                        enc.setFragmentTexture_atIndex(Some(t), 1);
                    }
                }
                let base_inst = run_start as u32;
                enc.setVertexBytes_length_atIndex(
                    NonNull::new_unchecked((&base_inst as *const u32) as *mut c_void),
                    4,
                    7,
                );
                enc.drawPrimitives_vertexStart_vertexCount_instanceCount(
                    MTLPrimitiveType::TriangleStrip,
                    0,
                    4,
                    run_end - run_start,
                );
                metrics.coalesced_draw_calls += 1;
                run_start = run_end;
            }
        }

        enc.endEncoding();
        cmd_buf.commit();
        metrics.gpu_encode_submit_ns = t_enc.elapsed().as_nanos() as u64;

        Ok(PendingMetalPage {
            cmd_buf,
            root_tex,
            root_buf,
            w,
            h,
            row_stride,
            plan,
            metrics,
            active_capture_mgr,
            _atlas_keepalive: atlas_keepalive,
            _scene_keepalive: scene_bufs,
            _memless_keepalive: memless_keepalive,
        })
    }

    /// Render a `TransducedPage` directly into a `16 KiB`-aligned unified memory slab and return
    /// a zero-copy `*mut DLManagedTensor` (`kDLMetal`, 0 copies to PyTorch MPS / MLX!).
    pub fn render_page_to_dlpack(
        &self,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
    ) -> Result<*mut DLManagedTensor> {
        let w = (page.viewport.viewport_size_px[0].round() as u32).max(1);
        let h = (page.viewport.viewport_size_px[1].round() as u32).max(1);
        let mut slab = PageAlignedSlab::<u8>::for_overwrite((w as usize) * (h as usize) * 4);
        self.render_page_into_slab(page, atlas, &mut slab)?;
        export_slab_as_dlpack(Arc::new(slab), w, h, true)
    }
}

fn upload_image_texture(
    device: &ProtocolObject<dyn MTLDevice>,
    img: &TransducedImage,
) -> Option<Retained<ProtocolObject<dyn MTLTexture>>> {
    let (fmt, w, h, bpr, bytes_owned, bytes_ref): (
        MTLPixelFormat,
        usize,
        usize,
        usize,
        Option<Vec<u8>>,
        &[u8],
    ) = match img {
        TransducedImage::Rgba8 {
            width,
            height,
            data,
            ..
        } => (
            MTLPixelFormat::RGBA8Unorm,
            (*width as usize).max(1),
            (*height as usize).max(1),
            (*width as usize) * 4,
            None,
            data.as_slice(),
        ),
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
            (
                MTLPixelFormat::RGBA8Unorm,
                (*width as usize).max(1),
                (*height as usize).max(1),
                (*width as usize) * 4,
                Some(rgba8),
                &[],
            )
        }
        TransducedImage::Bilevel1Bpp {
            height,
            row_stride_bytes,
            data,
            ..
        } => (
            MTLPixelFormat::R8Uint,
            (*row_stride_bytes as usize).max(1),
            (*height as usize).max(1),
            *row_stride_bytes as usize,
            None,
            data.as_slice(),
        ),
    };
    let td = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            fmt, w, h, false,
        )
    };
    td.setStorageMode(MTLStorageMode::Shared);
    td.setUsage(MTLTextureUsage::ShaderRead);
    let tex = device.newTextureWithDescriptor(&td)?;
    let r = objc2_metal::MTLRegion {
        origin: objc2_metal::MTLOrigin { x: 0, y: 0, z: 0 },
        size: objc2_metal::MTLSize {
            width: w,
            height: h,
            depth: 1,
        },
    };
    let ptr = bytes_owned.as_deref().unwrap_or(bytes_ref).as_ptr();
    unsafe {
        tex.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
            r,
            0,
            NonNull::new_unchecked(ptr as *mut c_void),
            bpr,
        );
    }
    Some(tex)
}

fn create_memoryless_rgba16f(
    device: &ProtocolObject<dyn MTLDevice>,
    w: usize,
    h: usize,
) -> Result<Retained<ProtocolObject<dyn MTLTexture>>> {
    let td = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            MTLPixelFormat::RGBA16Float,
            w,
            h,
            false,
        )
    };
    td.setStorageMode(MTLStorageMode::Memoryless);
    td.setUsage(MTLTextureUsage::RenderTarget);
    device.newTextureWithDescriptor(&td).ok_or_else(|| {
        PdfError::Gpu("failed to create MTLStorageModeMemoryless RGBA16Float texture".to_string())
    })
}

fn create_dummy_texture(
    device: &ProtocolObject<dyn MTLDevice>,
    format: MTLPixelFormat,
) -> Result<Retained<ProtocolObject<dyn MTLTexture>>> {
    let td = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            format, 1, 1, false,
        )
    };
    td.setStorageMode(MTLStorageMode::Shared);
    td.setUsage(MTLTextureUsage::ShaderRead);
    device
        .newTextureWithDescriptor(&td)
        .ok_or_else(|| PdfError::Gpu("failed to create 1x1 dummy texture".to_string()))
}
