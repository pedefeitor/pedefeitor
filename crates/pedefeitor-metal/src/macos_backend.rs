//! Native macOS (`aarch64-apple-darwin`) `Apple7` Metal TBDR + Full ISO 32000-1 Parity Renderer
//! using `objc2-metal 0.3.2` and `objc2-io-surface 0.3.2`.
//!
//! Three-Tier Zero-Copy Architecture:
//! - **Tier 1 (Hardware ROP Fast Path):** 1-attachment `RGBA8Unorm` linear UMA target with
//!   `MTLFunctionConstantValues`-specialized PSOs for simple `depth == 0`, `clip == 0` pages.
//! - **Tier 2 (Single-Pass Apple7 TBDR `<= 28.6 KiB / 32×32` tile):** 3 `Memoryless` `RGBA16Float`
//!   attachments (`grp1`, `grp2`, `masks`) with `[[raster_order_group(0)]]` for isolated groups
//!   (`depth <= 2`), clips (`depth <= 2`, including `CLIP_F32` & `CLIP_INTERSECT`), soft masks,
//!   `DirectPathF32`, `TilingPattern`, and all 16 PDF 1.4 blend modes with **0 DRAM round-trips**.
//! - **Tier 3 (Exact Full-State ISO 32000-1):** Automatically activated for non-isolated backdrop
//!   removal (§11.4.5), knockout groups (§11.4.6), deep nested groups (`depth > 2`), and deep
//!   clips (`depth > 2`) using `RGBA16Float` group layers, `RG16Float` `(f_g, α_g)` accumulators,
//!   unbounded `R8Unorm` clip stacks, 2-MRT `Normal` coalescing, and scissored compute resolves.
//! - **Oversized Pages (`> maxTextureDimension2D`):** Automatic GPU tiled-viewport stitching.

#![cfg(all(target_os = "macos", feature = "metal-apple7"))]

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use half::f16;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_io_surface::IOSurfaceRef;
use objc2_metal::{
    MTLBlendFactor, MTLBlendOperation, MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer,
    MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDataType,
    MTLDevice, MTLFunctionConstantValues, MTLLibrary, MTLLoadAction, MTLOrigin, MTLPixelFormat,
    MTLPrimitiveType, MTLRegion, MTLRenderCommandEncoder, MTLRenderPassDescriptor,
    MTLRenderPipelineDescriptor, MTLRenderPipelineState, MTLResourceOptions, MTLScissorRect,
    MTLSize, MTLStorageMode, MTLStoreAction, MTLTexture, MTLTextureDescriptor, MTLTextureType,
    MTLTextureUsage,
};
use pedefeitor_core::{
    DARWIN_VM_PAGE_SIZE, GpuAuxHeader, PageAlignedSlab, PdfBlendMode, PdfError, PrimKind,
    PrimitiveInstance, Result, ViewportUniforms, prim_flags,
};
use pedefeitor_glyph::SlugAtlasSnapshot;
use pedefeitor_transduce::{
    PackedSoftMaskAtlas, PreparedGpuScene, PreparedGpuSceneOwnedSlabs, TransducedImage,
    TransducedPage, compute_viewport_tiles,
};

use crate::SharedMetalBufferView;
use crate::dlpack::{DLManagedTensor, export_slab_as_dlpack};
use crate::tbdr::{
    Apple7RenderMetrics, Apple7RenderPlan, Apple7ZeroCopySceneViews, SLUG_TBDR_APPLE7_MSL,
    view_from_page_aligned_slab,
};
use crate::tuning::DEFAULT_APPLE_SILICON_TUNING;

type MtlBuf = Retained<ProtocolObject<dyn MTLBuffer>>;
type MtlTex = Retained<ProtocolObject<dyn MTLTexture>>;
type ImageCacheKey = (u64, u32, u32, u8);

/// Maximum single-pass Metal render target dimension (Apple Silicon supports 16384; cap tiling
/// chunks at 4096 when oversized so memory stays bounded).
const APPLE7_MAX_TEX_DIM: u32 = 16_384;
const OVERSIZED_TILE_DIM: u32 = 4096;

/// Number of pre-mapped unified-memory ring slots (`scene_ring` and `rt_ring`).
const METAL_RING_SLOTS: usize = DEFAULT_APPLE_SILICON_TUNING.metal_ring_slots;
/// Maximum combined scene byte size packed into the persistent pre-mapped `MTLBuffer` ring.
const SCENE_RING_INLINE_LIMIT: usize = DEFAULT_APPLE_SILICON_TUNING.scene_ring_inline_limit_bytes;
/// Maximum cached GPU image textures retained across pages/frames (`content_hash`-keyed).
const MAX_CACHED_IMAGE_TEXTURES: usize = DEFAULT_APPLE_SILICON_TUNING.max_cached_image_textures;

/// Exact 64-byte compute resolve uniform struct matching `ResolveParams` in `slug_tbdr_apple7.metal`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct ResolveParams {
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

const _: () = assert!(core::mem::size_of::<ResolveParams>() == 64);

/// Persistent `16 KiB`-aligned unified-memory slab pre-mapped into a `StorageModeShared`
/// `MTLBuffer` via `newBufferWithBytesNoCopy`.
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
            self.buf = next.buf;
            self.slab = next.slab;
        }
        Ok(())
    }

    /// Pack `N` byte slices at 64-byte aligned offsets (reserving 64 zeroed bytes for empty slices).
    fn pack<const N: usize>(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        slices: [&[u8]; N],
    ) -> Result<[usize; N]> {
        let mut offsets = [0usize; N];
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

struct FullStateGroupLayer {
    col: MtlTex,   // RGBA16Float
    fg_ag: MtlTex, // RG16Float
    init: MtlTex,  // RGBA16Float
}

struct FullStateTargets {
    w: usize,
    h: usize,
    root_rw: MtlTex,      // RGBA16Float (RenderTarget | ShaderRead | ShaderWrite)
    dst_col_copy: MtlTex, // RGBA16Float
    dst_fg_copy: MtlTex,  // RG16Float
    src_col: MtlTex,      // RGBA16Float
    src_shape: MtlTex,    // R16Float
    clip_stack: Vec<MtlTex>,
    clip_scratch: MtlTex,
    groups: Vec<FullStateGroupLayer>,
}

impl FullStateTargets {
    fn new(device: &ProtocolObject<dyn MTLDevice>, w: usize, h: usize) -> Result<Self> {
        let rw_usage = MTLTextureUsage::RenderTarget
            | MTLTextureUsage::ShaderRead
            | MTLTextureUsage::ShaderWrite;
        let rt_read = MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead;
        Ok(Self {
            w,
            h,
            root_rw: create_private_2d(device, MTLPixelFormat::RGBA16Float, w, h, rw_usage)?,
            dst_col_copy: create_private_2d(device, MTLPixelFormat::RGBA16Float, w, h, rw_usage)?,
            dst_fg_copy: create_private_2d(device, MTLPixelFormat::RG16Float, w, h, rw_usage)?,
            src_col: create_private_2d(device, MTLPixelFormat::RGBA16Float, w, h, rt_read)?,
            src_shape: create_private_2d(device, MTLPixelFormat::R16Float, w, h, rt_read)?,
            clip_stack: Vec::new(),
            clip_scratch: create_private_2d(device, MTLPixelFormat::R8Unorm, w, h, rt_read)?,
            groups: Vec::new(),
        })
    }

    fn ensure_clip_level(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        level: usize,
    ) -> Result<()> {
        let rt_read = MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead;
        while self.clip_stack.len() <= level {
            self.clip_stack.push(create_private_2d(
                device,
                MTLPixelFormat::R8Unorm,
                self.w,
                self.h,
                rt_read,
            )?);
        }
        Ok(())
    }

    fn ensure_group_level(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        slot: usize,
    ) -> Result<()> {
        let rw_usage = MTLTextureUsage::RenderTarget
            | MTLTextureUsage::ShaderRead
            | MTLTextureUsage::ShaderWrite;
        while self.groups.len() < slot {
            self.groups.push(FullStateGroupLayer {
                col: create_private_2d(
                    device,
                    MTLPixelFormat::RGBA16Float,
                    self.w,
                    self.h,
                    rw_usage,
                )?,
                fg_ag: create_private_2d(
                    device,
                    MTLPixelFormat::RG16Float,
                    self.w,
                    self.h,
                    rw_usage,
                )?,
                init: create_private_2d(
                    device,
                    MTLPixelFormat::RGBA16Float,
                    self.w,
                    self.h,
                    rw_usage,
                )?,
            });
        }
        Ok(())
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
    full_state: Option<FullStateTargets>,
}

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
            full_state: None,
        }
    }

    fn ensure(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        w: usize,
        h: usize,
        need_memless: bool,
        need_full_state: bool,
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

            let lin_align = device
                .minimumLinearTextureAlignmentForPixelFormat(MTLPixelFormat::RGBA8Unorm)
                .max(16);
            let row_stride = (w * 4).next_multiple_of(lin_align);
            let total_bytes = row_stride.saturating_mul(h);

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
            self.full_state = None;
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
        if need_full_state
            && self
                .full_state
                .as_ref()
                .is_none_or(|f| f.w != w || f.h != h)
        {
            self.full_state = Some(FullStateTargets::new(device, w, h)?);
        }
        Ok(())
    }
}

type AtlasFingerprint = (u64, u64);

struct MetalResourcePool {
    scene_ring: Vec<PreMappedBuffer>,
    atlas_buf: Arc<PreMappedBuffer>,
    atlas_key: Option<AtlasFingerprint>,
    atlas_offsets: [usize; 4],
    rt_ring: Vec<RenderTargetSlot>,
    image_cache: HashMap<ImageCacheKey, MtlTex>,
}

/// In-flight asynchronous Metal render submission produced by [`Apple7MetalRenderer::submit_page_async`].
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
    _scene_keepalive: [MtlBuf; 5],
    // SAFETY: `_owned_prep_slabs` MUST drop AFTER `_scene_keepalive` so zero-copy
    // `newBufferWithBytesNoCopy` `MTLBuffer` wrappers release before backing slabs are unmapped!
    _owned_prep_slabs: Option<PreparedGpuSceneOwnedSlabs>,
    _memless_keepalive: Option<[MtlTex; 3]>,
    _extra_keepalive: Vec<MtlTex>,
    completed: bool,
}

impl Drop for PendingMetalPage {
    fn drop(&mut self) {
        if !self.completed && self._owned_prep_slabs.is_some() {
            // Guarantee GPU finishes reading zero-copy slabs even if caller drops early.
            self.cmd_buf.waitUntilCompleted();
            self.completed = true;
        }
    }
}

unsafe impl Send for MetalResourcePool {}

/// Native `Apple7` (M1 / M1 Pro) Three-Tier Metal Renderer (`ROP` / `TBDR` / `Full ISO 32000-1`).
pub struct Apple7MetalRenderer {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// Tier 2: Full 4-attachment (`root`, `grp1`, `grp2`, `masks`) programmable-blending TBDR pipeline.
    pipeline_tbdr: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    /// Tier 2: In-pass transparent Page Group -> `vp.bg_rgba8` resolve pipeline (ISO 32000-1 §11.4.2).
    pipeline_tbdr_resolve_bg: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    /// Tier 1: Specialized 1-attachment hardware-ROP pipelines `[mode: 0=SDF, 1=Slug, 2=General][blend: 0=Normal, 1=Multiply, 2=Screen]`.
    rop_pipelines: [[Retained<ProtocolObject<dyn MTLRenderPipelineState>>; 3]; 3],
    /// Tier 3: Unbounded R8Unorm clip push/intersect pipeline.
    pipeline_clip_r8: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    /// Tier 3: Clipped `RGBA16Float` root ROP pipelines `[blend: 0=Normal, 1=Multiply, 2=Screen]`.
    root_clipped_pipelines: [Retained<ProtocolObject<dyn MTLRenderPipelineState>>; 3],
    /// Tier 3: 2-MRT `Normal` group pipeline (`RT0=RGBA16Float SrcOver`, `RT1=RG16Float One/OneMinusSrcColor`).
    pipeline_group_mrt: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    /// Tier 3: 2-MRT split element pipeline (`RT0=RGBA16Float`, `RT1=R16Float`) for knockout/non-separable blends.
    pipeline_elem_split: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    /// Tier 3: Scissored ISO 32000-1 compute resolve kernel (`slug_resolve_cs`).
    pipeline_resolve_cs: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    /// Tier 3: Fullscreen `RGBA16Float -> RGBA8Unorm` blit pipeline.
    pipeline_blit: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,

    dummy_buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    dummy_rgba_tex: MtlTex,
    dummy_1bpp_tex: MtlTex,
    dummy_white_clip_tex: MtlTex,
    dummy_smask_atlas_tex: MtlTex,
    dummy_rgba16f_tex: MtlTex,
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

#[inline]
fn inst_texture_id(inst: PrimitiveInstance) -> Option<usize> {
    match inst.kind() {
        Some(PrimKind::ImageQuad) => Some(inst.payload_a as usize),
        Some(PrimKind::TilingPattern) => Some(inst.paint_or_color as usize),
        _ => None,
    }
}

fn configure_blend(
    att: &objc2_metal::MTLRenderPipelineColorAttachmentDescriptor,
    blend_idx: usize,
) {
    att.setBlendingEnabled(true);
    att.setRgbBlendOperation(MTLBlendOperation::Add);
    att.setAlphaBlendOperation(MTLBlendOperation::Add);
    match blend_idx {
        1 => {
            att.setSourceRGBBlendFactor(MTLBlendFactor::DestinationColor);
            att.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
        }
        2 => {
            att.setSourceRGBBlendFactor(MTLBlendFactor::One);
            att.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceColor);
        }
        _ => {
            att.setSourceRGBBlendFactor(MTLBlendFactor::One);
            att.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
        }
    }
    att.setSourceAlphaBlendFactor(MTLBlendFactor::One);
    att.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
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
    configure_blend(&c0, blend_idx);

    device
        .newRenderPipelineStateWithDescriptor_error(&desc)
        .map_err(|e| PdfError::Gpu(format!("Metal ROP PSO creation failed: {e:?}")))
}

fn build_root_clipped_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    vs_fn: &ProtocolObject<dyn objc2_metal::MTLFunction>,
    fs_fn: &ProtocolObject<dyn objc2_metal::MTLFunction>,
    blend_idx: usize,
) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    let desc = MTLRenderPipelineDescriptor::new();
    desc.setVertexFunction(Some(vs_fn));
    desc.setFragmentFunction(Some(fs_fn));
    let c0 = unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) };
    c0.setPixelFormat(MTLPixelFormat::RGBA16Float);
    configure_blend(&c0, blend_idx);
    device
        .newRenderPipelineStateWithDescriptor_error(&desc)
        .map_err(|e| PdfError::Gpu(format!("Metal root_clipped PSO creation failed: {e:?}")))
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
        let compile_opts = MTLCompileOptions::new();
        #[allow(deprecated)]
        compile_opts.setFastMathEnabled(false);
        let library = device
            .newLibraryWithSource_options_error(&src, Some(&compile_opts))
            .map_err(|e| PdfError::Gpu(format!("MSL compilation failed: {e:?}")))?;

        let get_fn = |name: &str| {
            library
                .newFunctionWithName(&NSString::from_str(name))
                .ok_or_else(|| PdfError::Gpu(format!("missing {name} in MSL library")))
        };

        let vs_fn = get_fn("slug_tbdr_vs")?;
        let tbdr_fs_fn = get_fn("slug_tbdr_fs")?;
        let tbdr_resolve_bg_fs_fn = get_fn("slug_tbdr_resolve_bg_fs")?;
        let clip_fs_fn = get_fn("slug_clip_r8_fs")?;
        let root_clipped_fs_fn = get_fn("slug_root_clipped_fs")?;
        let group_mrt_fs_fn = get_fn("slug_group_mrt_fs")?;
        let elem_split_fs_fn = get_fn("slug_elem_split_fs")?;
        let resolve_cs_fn = get_fn("slug_resolve_cs")?;
        let blit_vs_fn = get_fn("slug_blit_vs")?;
        let blit_fs_fn = get_fn("slug_blit_fs")?;

        // Tier 2: Single-pass 4-attachment on-chip TBDR layout (`<= 28.6 KiB / 32x32` tile)
        let tbdr_desc = MTLRenderPipelineDescriptor::new();
        tbdr_desc.setVertexFunction(Some(&vs_fn));
        tbdr_desc.setFragmentFunction(Some(&tbdr_fs_fn));
        unsafe {
            let ca = tbdr_desc.colorAttachments();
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
            .newRenderPipelineStateWithDescriptor_error(&tbdr_desc)
            .map_err(|e| PdfError::Gpu(format!("Metal TBDR PSO creation failed: {e:?}")))?;

        let tbdr_bg_desc = MTLRenderPipelineDescriptor::new();
        tbdr_bg_desc.setVertexFunction(Some(&blit_vs_fn));
        tbdr_bg_desc.setFragmentFunction(Some(&tbdr_resolve_bg_fs_fn));
        unsafe {
            let ca = tbdr_bg_desc.colorAttachments();
            ca.objectAtIndexedSubscript(0)
                .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
            ca.objectAtIndexedSubscript(1)
                .setPixelFormat(MTLPixelFormat::RGBA16Float);
            ca.objectAtIndexedSubscript(2)
                .setPixelFormat(MTLPixelFormat::RGBA16Float);
            ca.objectAtIndexedSubscript(3)
                .setPixelFormat(MTLPixelFormat::RGBA16Float);
        }
        let pipeline_tbdr_resolve_bg = device
            .newRenderPipelineStateWithDescriptor_error(&tbdr_bg_desc)
            .map_err(|e| {
                PdfError::Gpu(format!("Metal TBDR resolve_bg PSO creation failed: {e:?}"))
            })?;

        // Tier 1: Specialized 1-attachment hardware-ROP PSOs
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

        // Tier 3A: R8Unorm clip push/intersect PSO
        let clip_desc = MTLRenderPipelineDescriptor::new();
        clip_desc.setVertexFunction(Some(&vs_fn));
        clip_desc.setFragmentFunction(Some(&clip_fs_fn));
        unsafe {
            clip_desc
                .colorAttachments()
                .objectAtIndexedSubscript(0)
                .setPixelFormat(MTLPixelFormat::R8Unorm);
        }
        let pipeline_clip_r8 = device
            .newRenderPipelineStateWithDescriptor_error(&clip_desc)
            .map_err(|e| PdfError::Gpu(format!("Metal clip_r8 PSO creation failed: {e:?}")))?;

        // Tier 3B: Clipped RGBA16Float root ROP PSOs
        let root_clipped_pipelines = [
            build_root_clipped_pipeline(&device, &vs_fn, &root_clipped_fs_fn, 0)?,
            build_root_clipped_pipeline(&device, &vs_fn, &root_clipped_fs_fn, 1)?,
            build_root_clipped_pipeline(&device, &vs_fn, &root_clipped_fs_fn, 2)?,
        ];

        // Tier 3C: 2-MRT Normal group PSO (`RT0=RGBA16Float SrcOver`, `RT1=RG16Float One/OneMinusSrcColor`)
        let mrt_desc = MTLRenderPipelineDescriptor::new();
        mrt_desc.setVertexFunction(Some(&vs_fn));
        mrt_desc.setFragmentFunction(Some(&group_mrt_fs_fn));
        unsafe {
            let ca = mrt_desc.colorAttachments();
            let c0 = ca.objectAtIndexedSubscript(0);
            c0.setPixelFormat(MTLPixelFormat::RGBA16Float);
            configure_blend(&c0, 0);

            let c1 = ca.objectAtIndexedSubscript(1);
            c1.setPixelFormat(MTLPixelFormat::RG16Float);
            c1.setBlendingEnabled(true);
            c1.setRgbBlendOperation(MTLBlendOperation::Add);
            c1.setAlphaBlendOperation(MTLBlendOperation::Add);
            c1.setSourceRGBBlendFactor(MTLBlendFactor::One);
            c1.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceColor);
            c1.setSourceAlphaBlendFactor(MTLBlendFactor::One);
            c1.setDestinationAlphaBlendFactor(MTLBlendFactor::Zero);
        }
        let pipeline_group_mrt = device
            .newRenderPipelineStateWithDescriptor_error(&mrt_desc)
            .map_err(|e| PdfError::Gpu(format!("Metal group_mrt PSO creation failed: {e:?}")))?;

        // Tier 3D: 2-MRT split element PSO (`RT0=RGBA16Float`, `RT1=R16Float`, Replace)
        let split_desc = MTLRenderPipelineDescriptor::new();
        split_desc.setVertexFunction(Some(&vs_fn));
        split_desc.setFragmentFunction(Some(&elem_split_fs_fn));
        unsafe {
            let ca = split_desc.colorAttachments();
            ca.objectAtIndexedSubscript(0)
                .setPixelFormat(MTLPixelFormat::RGBA16Float);
            ca.objectAtIndexedSubscript(1)
                .setPixelFormat(MTLPixelFormat::R16Float);
        }
        let pipeline_elem_split = device
            .newRenderPipelineStateWithDescriptor_error(&split_desc)
            .map_err(|e| PdfError::Gpu(format!("Metal elem_split PSO creation failed: {e:?}")))?;

        // Tier 3E: Compute resolve PSO
        let pipeline_resolve_cs = device
            .newComputePipelineStateWithFunction_error(&resolve_cs_fn)
            .map_err(|e| PdfError::Gpu(format!("Metal resolve compute PSO failed: {e:?}")))?;

        // Tier 3F: Fullscreen blit RGBA16Float -> RGBA8Unorm PSO
        let blit_desc = MTLRenderPipelineDescriptor::new();
        blit_desc.setVertexFunction(Some(&blit_vs_fn));
        blit_desc.setFragmentFunction(Some(&blit_fs_fn));
        unsafe {
            blit_desc
                .colorAttachments()
                .objectAtIndexedSubscript(0)
                .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        }
        let pipeline_blit = device
            .newRenderPipelineStateWithDescriptor_error(&blit_desc)
            .map_err(|e| PdfError::Gpu(format!("Metal blit PSO creation failed: {e:?}")))?;

        let dummy_buf = device
            .newBufferWithLength_options(64, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| PdfError::Gpu("failed to allocate 64-byte dummy MTLBuffer".into()))?;
        let dummy_rgba_tex =
            create_dummy_texture(&device, MTLPixelFormat::RGBA8Unorm, &[0, 0, 0, 0])?;
        let dummy_1bpp_tex = create_dummy_texture(&device, MTLPixelFormat::R8Uint, &[0])?;
        let dummy_white_clip_tex = create_dummy_texture(&device, MTLPixelFormat::R8Unorm, &[255])?;
        let dummy_smask_atlas_tex =
            create_smask_array_texture(&device, &PackedSoftMaskAtlas::empty())?;
        let dummy_rgba16f_tex = create_private_2d(
            &device,
            MTLPixelFormat::RGBA16Float,
            1,
            1,
            MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite,
        )?;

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
            pipeline_tbdr_resolve_bg,
            rop_pipelines,
            pipeline_clip_r8,
            root_clipped_pipelines,
            pipeline_group_mrt,
            pipeline_elem_split,
            pipeline_resolve_cs,
            pipeline_blit,
            dummy_buf,
            dummy_rgba_tex,
            dummy_1bpp_tex,
            dummy_white_clip_tex,
            dummy_smask_atlas_tex,
            dummy_rgba16f_tex,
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

    /// Wrap a `16 KiB`-aligned `SharedMetalBufferView` into a zero-copy `MTLBuffer`.
    fn wrap_view_no_copy(
        &self,
        view: SharedMetalBufferView,
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>> {
        if view.byte_len == 0 || view.ptr.is_null() {
            return Ok(self.dummy_buf.clone());
        }
        let nn = NonNull::new(view.ptr as *mut c_void)
            .ok_or_else(|| PdfError::Gpu("null buffer pointer".to_string()))?;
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

    /// Render a `TransducedPage` directly into a `16 KiB`-aligned `PageAlignedSlab<u8>`.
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

    /// Render a `TransducedPage` into caller-owned `RGBA8` storage (`out_rgba`), automatically
    /// switching to tiled-viewport stitching whenever the viewport exceeds `APPLE7_MAX_TEX_DIM`.
    #[profiling::function]
    pub fn render_page_into_bytes_with_metrics(
        &self,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
        out_rgba: &mut [u8],
        enable_gpu_counters: bool,
    ) -> Result<(Apple7RenderPlan, Apple7RenderMetrics)> {
        let w = (page.viewport.viewport_size_px[0].round() as u32).max(1);
        let h = (page.viewport.viewport_size_px[1].round() as u32).max(1);
        if w > APPLE7_MAX_TEX_DIM || h > APPLE7_MAX_TEX_DIM {
            return self.render_page_tiled_into_bytes(
                page,
                atlas,
                out_rgba,
                OVERSIZED_TILE_DIM,
                enable_gpu_counters,
            );
        }
        let pending = self.submit_page_async(0, page, atlas, enable_gpu_counters)?;
        self.collect_page_async_into(pending, out_rgba)
    }

    /// Render a `TransducedPage` into `out_rgba` using explicit `max_tile_dim` viewport tiling
    /// (supports arbitrarily large pages beyond `maxTextureDimension2D`).
    pub fn render_page_tiled_into_bytes(
        &self,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
        out_rgba: &mut [u8],
        max_tile_dim: u32,
        enable_gpu_counters: bool,
    ) -> Result<(Apple7RenderPlan, Apple7RenderMetrics)> {
        let full_w = (page.viewport.viewport_size_px[0].round() as usize).max(1);
        let full_h = (page.viewport.viewport_size_px[1].round() as usize).max(1);
        if out_rgba.len() < full_w * full_h * 4 {
            return Err(PdfError::LimitExceeded("metal_output_slab_too_small"));
        }
        let tiles = compute_viewport_tiles(&page.viewport, max_tile_dim);
        if tiles.len() == 1
            && tiles[0].width as usize == full_w
            && tiles[0].height as usize == full_h
        {
            let pending = self.submit_page_async(0, page, atlas, enable_gpu_counters)?;
            return self.collect_page_async_into(pending, out_rgba);
        }
        let mut last_plan = Apple7RenderPlan::plan(page)?;
        let mut agg = Apple7RenderMetrics::default();
        let mut hw_total = 0u64;
        let mut any_hw = false;
        let prep = PreparedGpuScene::prepare_with_limits(page, APPLE7_MAX_TEX_DIM, 2048);

        for tile in tiles {
            let pending = autoreleasepool(|_| {
                self.submit_prepared_async_inner(
                    0,
                    page,
                    &prep,
                    &tile.viewport,
                    atlas,
                    enable_gpu_counters,
                )
            })?;
            let (pl, m) = self.collect_page_async_view(pending, |pixels, tw, th, stride| {
                let row_bytes = tw * 4;
                for y in 0..th {
                    let dst_y = (tile.y0 as usize) + y;
                    let dst_off = (dst_y * full_w + (tile.x0 as usize)) * 4;
                    let src_off = y * stride;
                    out_rgba[dst_off..dst_off + row_bytes]
                        .copy_from_slice(&pixels[src_off..src_off + row_bytes]);
                }
            })?;
            last_plan = pl;
            agg.gpu_encode_submit_ns += m.gpu_encode_submit_ns;
            agg.coalesced_draw_calls += m.coalesced_draw_calls;
            agg.rop_fast_path_instances += m.rop_fast_path_instances;
            agg.programmable_blend_instances += m.programmable_blend_instances;
            agg.offscreen_group_spills += m.offscreen_group_spills;
            agg.gpu_slab_bytes_used = agg.gpu_slab_bytes_used.max(m.gpu_slab_bytes_used);
            if let Some(hw) = m.gpu_hw_exec_ns {
                hw_total += hw;
                any_hw = true;
            }
        }
        if any_hw {
            agg.gpu_hw_exec_ns = Some(hw_total);
        }
        Ok((last_plan, agg))
    }

    #[profiling::function]
    pub fn submit_page_async(
        &self,
        slot_idx: usize,
        page: &TransducedPage,
        atlas: &SlugAtlasSnapshot,
        enable_gpu_counters: bool,
    ) -> Result<PendingMetalPage> {
        let w = (page.viewport.viewport_size_px[0].round() as u32).max(1);
        let h = (page.viewport.viewport_size_px[1].round() as u32).max(1);
        if w > APPLE7_MAX_TEX_DIM || h > APPLE7_MAX_TEX_DIM {
            return Err(PdfError::LimitExceeded(
                "metal_viewport_exceeds_max_tex_dim",
            ));
        }
        autoreleasepool(|_| {
            let prep = PreparedGpuScene::prepare_with_limits(page, APPLE7_MAX_TEX_DIM, 2048);
            let mut pending = self.submit_prepared_async_inner(
                slot_idx % METAL_RING_SLOTS,
                page,
                &prep,
                &page.viewport,
                atlas,
                enable_gpu_counters,
            )?;
            // Keep zero-copy prepared slabs alive until `cmd_buf.waitUntilCompleted()` finishes!
            pending._owned_prep_slabs = Some(prep.into_owned_slabs());
            Ok(pending)
        })
    }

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

    #[profiling::function]
    pub fn collect_page_async_view(
        &self,
        mut pending: PendingMetalPage,
        visitor: impl FnOnce(&[u8], usize, usize, usize),
    ) -> Result<(Apple7RenderPlan, Apple7RenderMetrics)> {
        let cb_res = autoreleasepool(|_| -> Result<()> {
            pending.cmd_buf.waitUntilCompleted();
            pending.completed = true;
            if let Some(mgr) = pending.active_capture_mgr.take() {
                mgr.stopCapture();
            }
            check_cmd_buf_status(&pending.cmd_buf)?;
            let gpu_start = pending.cmd_buf.GPUStartTime();
            let gpu_end = pending.cmd_buf.GPUEndTime();
            if gpu_end >= gpu_start && gpu_end > 0.0 {
                pending.metrics.gpu_hw_exec_ns =
                    Some(((gpu_end - gpu_start) * 1_000_000_000.0).round() as u64);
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
                let region = MTLRegion {
                    origin: MTLOrigin { x: 0, y: 0, z: 0 },
                    size: MTLSize {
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
            Ok(())
        });
        cb_res?;
        Ok((pending.plan.clone(), std::mem::take(&mut pending.metrics)))
    }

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

    fn submit_prepared_async_inner(
        &self,
        slot_idx: usize,
        page: &TransducedPage,
        prep: &PreparedGpuScene<'_>,
        vp: &ViewportUniforms,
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
                + views.shading_colors.byte_len
                + prep.aux_u32.backing_bytes_len(),
            ..Default::default()
        };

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

        let w = (vp.viewport_size_px[0].round() as usize).max(1);
        let h = (vp.viewport_size_px[1].round() as usize).max(1);

        let use_rop = prep.reqs.can_use_rop_fast_path();
        // Tier 2 `Memoryless` TBDR discards on-chip tile SRAM (`DontCare`) at encoder end and
        // therefore cannot chunk across multiple `MTLCommandBuffer`s. Route pages with heavy
        // full-viewport clip chains or very large programmable-blend instance counts to Tier 3
        // so chunked `MTLCommandBuffer` submission never triggers macOS's GPU watchdog timeout.
        let tier2_exceeds_single_cb_budget = !use_rop
            && !prep.reqs.needs_full_state_pass()
            && (prep.instances().len() > 16_384
                || prep
                    .instances()
                    .iter()
                    .filter(|inst| inst.kind() == Some(PrimKind::ClipPush))
                    .count()
                    > 128);
        let use_full_state =
            !use_rop && (prep.reqs.needs_full_state_pass() || tier2_exceeds_single_cb_budget);
        let need_memless = !use_rop && !use_full_state;

        let mut pool = self
            .pool
            .lock()
            .map_err(|_| PdfError::Gpu("MetalResourcePool mutex poisoned".into()))?;
        while pool.scene_ring.len() <= slot_idx {
            pool.scene_ring
                .push(PreMappedBuffer::new(&self.device, 65_536)?);
        }

        // 1. Pre-mapped persistent Slug atlas MTLBuffer
        let atlas_slices: [&[u8]; 4] = [
            bytemuck::cast_slice(atlas.headers.as_slice()),
            bytemuck::cast_slice(atlas.bands.as_slice()),
            bytemuck::cast_slice(atlas.curve_indices.as_slice()),
            bytemuck::cast_slice(atlas.curves_f16.as_slice()),
        ];
        let fp = (atlas.atlas_id, atlas.generation);
        if pool.atlas_key != Some(fp) {
            if let Some(ab) = Arc::get_mut(&mut pool.atlas_buf) {
                pool.atlas_offsets = ab.pack(&self.device, atlas_slices)?;
            } else {
                let mut next = PreMappedBuffer::new(&self.device, 131_072)?;
                pool.atlas_offsets = next.pack(&self.device, atlas_slices)?;
                pool.atlas_buf = Arc::new(next);
            }
            pool.atlas_key = Some(fp);
        }
        let atlas_keepalive = Arc::clone(&pool.atlas_buf);
        let atlas_mtl = atlas_keepalive.buf.clone();
        let atlas_offs = pool.atlas_offsets;

        // 2. Scene + Aux buffers: pack <= 2 MiB pages into pre-mapped ring slot; wrap giant pages zero-copy.
        let scene_slices: [&[u8]; 5] = [
            bytemuck::cast_slice(prep.instances()),
            bytemuck::cast_slice(prep.transforms()),
            bytemuck::cast_slice(prep.paints()),
            bytemuck::cast_slice(page.shading_colors.as_slice()),
            bytemuck::cast_slice(prep.aux_u32.as_slice()),
        ];
        let total_scene_bytes: usize = scene_slices.iter().map(|s| s.len()).sum();
        let (scene_bufs, scene_offs): ([MtlBuf; 5], [usize; 5]) =
            if total_scene_bytes <= SCENE_RING_INLINE_LIMIT {
                let offs = pool.scene_ring[slot_idx].pack(&self.device, scene_slices)?;
                let b = pool.scene_ring[slot_idx].buf.clone();
                ([b.clone(), b.clone(), b.clone(), b.clone(), b], offs)
            } else {
                let inst_view = view_from_page_aligned_slab(prep.instances_slab())?;
                let xform_view = view_from_page_aligned_slab(prep.transforms_slab())?;
                let paint_view = view_from_page_aligned_slab(prep.paints_slab())?;
                let aux_view = view_from_page_aligned_slab(&prep.aux_u32)?;
                (
                    [
                        self.wrap_view_no_copy(inst_view)?,
                        self.wrap_view_no_copy(xform_view)?,
                        self.wrap_view_no_copy(paint_view)?,
                        self.wrap_view_no_copy(views.shading_colors)?,
                        self.wrap_view_no_copy(aux_view)?,
                    ],
                    [0; 5],
                )
            };

        // 3. Content-hash-cached GPU image textures (page images + periodic tiling tiles)
        let mut gpu_rgba_textures: Vec<Option<MtlTex>> =
            Vec::with_capacity(prep.total_image_count());
        let mut gpu_1bpp_textures: Vec<Option<MtlTex>> =
            Vec::with_capacity(prep.total_image_count());
        for img in prep.all_images() {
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

        // 4. Soft-mask 2D array texture (dummy 1x1x1 white when empty)
        let mut extra_keepalive: Vec<MtlTex> = Vec::new();
        let smask_tex = if prep.smask_atlas.records.is_empty() {
            self.dummy_smask_atlas_tex.clone()
        } else {
            let t = create_smask_array_texture(&self.device, &prep.smask_atlas)?;
            extra_keepalive.push(t.clone());
            t
        };

        // 5. Ensure pooled render targets
        pool.rt_ring[slot_idx].ensure(&self.device, w, h, need_memless, use_full_state)?;
        let root_tex = pool.rt_ring[slot_idx].root_tex.as_ref().unwrap().clone();
        let root_buf = pool.rt_ring[slot_idx].root_buf.clone();
        let row_stride = pool.rt_ring[slot_idx].row_stride;
        let memless_keepalive = if need_memless {
            pool.rt_ring[slot_idx].memless.clone()
        } else {
            None
        };

        let mut cmd_buf = self
            .queue
            .commandBuffer()
            .ok_or_else(|| PdfError::Gpu("failed to create MTLCommandBuffer".to_string()))?;
        cmd_buf.enqueue();

        if use_full_state {
            // Tier 3: Exact Full-State ISO 32000-1 Multi-Pass Metal with command-buffer chunking!
            let fs_targets = pool.rt_ring[slot_idx].full_state.as_mut().unwrap();
            self.encode_full_state_metal(
                &mut cmd_buf,
                fs_targets,
                &root_tex,
                page,
                prep,
                vp,
                &scene_bufs,
                &scene_offs,
                &atlas_mtl,
                &atlas_offs,
                &gpu_rgba_textures,
                &gpu_1bpp_textures,
                &smask_tex,
                &mut metrics,
            )?;
            drop(pool);
        } else {
            drop(pool);
            // Tier 1 (Hardware ROP) or Tier 2 (28.6 KiB Single-Pass Apple7 TBDR)
            // ISO 32000-1 §11.4.2: On Tier 2 with non-Normal blends, clear `root_tex` to
            // transparent `(0,0,0,0)` Page Group and composite over `vp.bg_rgba8` in-pass!
            let tbdr_transparent_pg = !use_rop && prep.reqs.has_non_normal_blend;
            let rpd = MTLRenderPassDescriptor::renderPassDescriptor();
            let cas = rpd.colorAttachments();
            unsafe {
                let c0 = cas.objectAtIndexedSubscript(0);
                c0.setTexture(Some(&root_tex));
                c0.setLoadAction(MTLLoadAction::Clear);
                c0.setStoreAction(MTLStoreAction::Store);
                let bg = vp.bg_rgba8.to_le_bytes();
                c0.setClearColor(if tbdr_transparent_pg {
                    objc2_metal::MTLClearColor {
                        red: 0.0,
                        green: 0.0,
                        blue: 0.0,
                        alpha: 0.0,
                    }
                } else {
                    objc2_metal::MTLClearColor {
                        red: bg[0] as f64 / 255.0,
                        green: bg[1] as f64 / 255.0,
                        blue: bg[2] as f64 / 255.0,
                        alpha: bg[3] as f64 / 255.0,
                    }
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

            let enc = cmd_buf
                .renderCommandEncoderWithDescriptor(&rpd)
                .ok_or_else(|| PdfError::Gpu("failed to create MTLRenderCommandEncoder".into()))?;
            self.bind_common_scene_state(
                &enc,
                vp,
                &prep.aux_header,
                &scene_bufs,
                &scene_offs,
                &atlas_mtl,
                &atlas_offs,
                &smask_tex,
            );

            let insts = prep.instances();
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
                    if let Some(img_id) = inst_texture_id(inst) {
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
                    unsafe {
                        if let Some(Some(t)) = gpu_rgba_textures.get(img_id) {
                            enc.setFragmentTexture_atIndex(Some(t), 0);
                        }
                        if let Some(Some(t)) = gpu_1bpp_textures.get(img_id) {
                            enc.setFragmentTexture_atIndex(Some(t), 1);
                        }
                    }
                }
                let base_inst = run_start as u32;
                unsafe {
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
                }
                metrics.coalesced_draw_calls += 1;
                run_start = run_end;
            }
            if tbdr_transparent_pg {
                enc.setRenderPipelineState(&self.pipeline_tbdr_resolve_bg);
                let vp_bytes = bytemuck::bytes_of(vp);
                unsafe {
                    enc.setFragmentBytes_length_atIndex(
                        NonNull::new_unchecked(vp_bytes.as_ptr() as *mut c_void),
                        vp_bytes.len(),
                        0,
                    );
                    enc.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
                }
            }
            enc.endEncoding();
        }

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
            _owned_prep_slabs: None,
            _memless_keepalive: memless_keepalive,
            _extra_keepalive: extra_keepalive,
            completed: false,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_common_scene_state(
        &self,
        enc: &ProtocolObject<dyn MTLRenderCommandEncoder>,
        vp: &ViewportUniforms,
        aux_hdr: &GpuAuxHeader,
        scene_bufs: &[MtlBuf; 5],
        scene_offs: &[usize; 5],
        atlas_mtl: &MtlBuf,
        atlas_offs: &[usize; 4],
        smask_tex: &MtlTex,
    ) {
        let vp_bytes = bytemuck::bytes_of(vp);
        let aux_bytes = bytemuck::bytes_of(aux_hdr);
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
            enc.setFragmentBuffer_offset_atIndex(Some(atlas_mtl), atlas_offs[0], 3);
            enc.setFragmentBuffer_offset_atIndex(Some(atlas_mtl), atlas_offs[1], 4);
            enc.setFragmentBuffer_offset_atIndex(Some(atlas_mtl), atlas_offs[2], 5);
            enc.setFragmentBuffer_offset_atIndex(Some(atlas_mtl), atlas_offs[3], 6);
            enc.setFragmentBuffer_offset_atIndex(Some(&scene_bufs[2]), scene_offs[2], 8);
            enc.setFragmentBuffer_offset_atIndex(Some(&scene_bufs[3]), scene_offs[3], 9);
            enc.setFragmentBuffer_offset_atIndex(Some(&scene_bufs[4]), scene_offs[4], 10);
            enc.setFragmentBytes_length_atIndex(
                NonNull::new_unchecked(aux_bytes.as_ptr() as *mut c_void),
                aux_bytes.len(),
                11,
            );
            enc.setFragmentTexture_atIndex(Some(&self.dummy_rgba_tex), 0);
            enc.setFragmentTexture_atIndex(Some(&self.dummy_1bpp_tex), 1);
            enc.setFragmentTexture_atIndex(Some(smask_tex), 2);
        }
    }

    /// Tier 3: Exact Full-State ISO 32000-1 Metal Multi-Pass Renderer.
    /// Commits intermediate `MTLCommandBuffer`s every ~128 encoders so 100k clips / 5k groups
    /// never exhaust macOS `IOGPUMetalDeviceShmem`.
    #[allow(clippy::too_many_arguments)]
    fn encode_full_state_metal(
        &self,
        cmd_buf: &mut Retained<ProtocolObject<dyn MTLCommandBuffer>>,
        fs: &mut FullStateTargets,
        root_tex: &MtlTex,
        page: &TransducedPage,
        prep: &PreparedGpuScene<'_>,
        vp: &ViewportUniforms,
        scene_bufs: &[MtlBuf; 5],
        scene_offs: &[usize; 5],
        atlas_mtl: &MtlBuf,
        atlas_offs: &[usize; 4],
        gpu_rgba_textures: &[Option<MtlTex>],
        gpu_1bpp_textures: &[Option<MtlTex>],
        smask_tex: &MtlTex,
        metrics: &mut Apple7RenderMetrics,
    ) -> Result<()> {
        let w = fs.w;
        let h = fs.h;
        let mut encoders_in_cb: u32 = 0;
        // Bound concurrent in-flight chunked `MTLCommandBuffer`s to 4 (matching Vulkan's
        // `CMD_CHUNK_RING`), preventing Apple Metal's 64-CB `MTLCommandQueue` ring exhaustion
        // and driver shmem drops on extreme 100k-pass PDFs while adding zero stalls on normal pages.
        let mut in_flight_cbs: std::collections::VecDeque<
            Retained<ProtocolObject<dyn MTLCommandBuffer>>,
        > = std::collections::VecDeque::with_capacity(4);

        let mut flush_cb_if_needed =
            |cmd_buf: &mut Retained<ProtocolObject<dyn MTLCommandBuffer>>,
             encoders_in_cb: &mut u32|
             -> Result<()> {
                if *encoders_in_cb >= 128 {
                    let committed = cmd_buf.clone();
                    committed.commit();
                    in_flight_cbs.push_back(committed);
                    if in_flight_cbs.len() >= 4
                        && let Some(oldest) = in_flight_cbs.pop_front()
                    {
                        oldest.waitUntilCompleted();
                        check_cmd_buf_status(&oldest)?;
                    }
                    let next = self.queue.commandBuffer().ok_or_else(|| {
                        PdfError::Gpu("failed to create chunked MTLCommandBuffer".to_string())
                    })?;
                    next.enqueue();
                    *cmd_buf = next;
                    *encoders_in_cb = 0;
                }
                Ok(())
            };

        // ISO 32000-1 §11.4.2: Clear `fs.root_rw` (`RGBA16Float`) to transparent Page Group
        // `(0, 0, 0, 0)`. Final `slug_blit_fs` composites the finished Page Group over `vp.bg_rgba8`.
        {
            let rpd = MTLRenderPassDescriptor::renderPassDescriptor();
            unsafe {
                let c0 = rpd.colorAttachments().objectAtIndexedSubscript(0);
                c0.setTexture(Some(&fs.root_rw));
                c0.setLoadAction(MTLLoadAction::Clear);
                c0.setStoreAction(MTLStoreAction::Store);
                c0.setClearColor(objc2_metal::MTLClearColor {
                    red: 0.0,
                    green: 0.0,
                    blue: 0.0,
                    alpha: 0.0,
                });
            }
            let enc = cmd_buf
                .renderCommandEncoderWithDescriptor(&rpd)
                .ok_or_else(|| PdfError::Gpu("clear root_rw encoder failed".into()))?;
            enc.endEncoding();
            encoders_in_cb += 1;
        }

        #[derive(Copy, Clone)]
        struct GroupState {
            slot: usize, // 1-based index into `fs.groups`
            isolated: bool,
            knockout: bool,
            entry_clip_depth: usize,
        }

        let mut clip_depth: usize = 0;
        let mut clip_bboxes: Vec<[u32; 4]> = Vec::new();
        let mut group_stack: Vec<GroupState> = Vec::new();
        let insts = prep.instances();
        let mut i = 0usize;

        while i < insts.len() {
            flush_cb_if_needed(cmd_buf, &mut encoders_in_cb)?;
            let inst = insts[i];
            let Some(kind) = inst.kind() else {
                i += 1;
                continue;
            };

            match kind {
                PrimKind::ClipPush => {
                    metrics.draw_break_reasons.clip_mask_push += 1;
                    let base_clip_depth = group_stack.last().map_or(0, |g| g.entry_clip_depth);
                    let is_intersect = (inst.flags() & prim_flags::CLIP_INTERSECT) != 0;
                    let inst_bbox = decode_bbox_px_vp(vp, inst.bbox_q12_4, w as u32, h as u32);
                    if is_intersect && clip_depth > base_clip_depth {
                        let top = clip_depth - 1;
                        let eff_bbox = intersect_bbox(clip_bboxes[top], inst_bbox);
                        clip_bboxes[top] = eff_bbox;
                        let parent_tex = fs.clip_stack[top].clone();
                        let dst_tex = fs.clip_scratch.clone();
                        autoreleasepool(|_| {
                            self.encode_clip_pass(
                                cmd_buf,
                                &dst_tex,
                                &parent_tex,
                                i as u32,
                                eff_bbox,
                                vp,
                                &prep.aux_header,
                                scene_bufs,
                                scene_offs,
                                atlas_mtl,
                                atlas_offs,
                                smask_tex,
                            )
                        })?;
                        std::mem::swap(&mut fs.clip_stack[top], &mut fs.clip_scratch);
                    } else {
                        fs.ensure_clip_level(&self.device, clip_depth)?;
                        let (parent_tex, parent_bbox) = if clip_depth <= base_clip_depth {
                            (
                                self.dummy_white_clip_tex.clone(),
                                [0, 0, w as u32, h as u32],
                            )
                        } else {
                            (
                                fs.clip_stack[clip_depth - 1].clone(),
                                clip_bboxes[clip_depth - 1],
                            )
                        };
                        let eff_bbox = intersect_bbox(parent_bbox, inst_bbox);
                        if clip_bboxes.len() <= clip_depth {
                            clip_bboxes.push(eff_bbox);
                        } else {
                            clip_bboxes[clip_depth] = eff_bbox;
                        }
                        let dst_tex = fs.clip_stack[clip_depth].clone();
                        autoreleasepool(|_| {
                            self.encode_clip_pass(
                                cmd_buf,
                                &dst_tex,
                                &parent_tex,
                                i as u32,
                                eff_bbox,
                                vp,
                                &prep.aux_header,
                                scene_bufs,
                                scene_offs,
                                atlas_mtl,
                                atlas_offs,
                                smask_tex,
                            )
                        })?;
                        clip_depth += 1;
                    }
                    encoders_in_cb += 1;
                    metrics.coalesced_draw_calls += 1;
                    i += 1;
                }
                PrimKind::ClipPop => {
                    clip_depth = clip_depth.saturating_sub(1);
                    i += 1;
                }
                PrimKind::GroupPush => {
                    metrics.draw_break_reasons.group_push += 1;
                    metrics.offscreen_group_spills += 1;
                    let slot = group_stack.len() + 1;
                    fs.ensure_group_level(&self.device, slot)?;
                    let isolated = (inst.flags() & prim_flags::ISOLATED_GROUP) != 0;
                    let knockout = (inst.flags() & prim_flags::KNOCKOUT_GROUP) != 0;
                    let gidx = slot - 1;

                    // Always clear `fg_ag`, `col`, and `init` to 0 so pooled group textures never
                    // leak stale pixels outside `copy_box` on non-isolated groups!
                    autoreleasepool(|_| -> Result<()> {
                        let rpd = MTLRenderPassDescriptor::renderPassDescriptor();
                        unsafe {
                            let cas = rpd.colorAttachments();
                            let c0 = cas.objectAtIndexedSubscript(0);
                            c0.setTexture(Some(&fs.groups[gidx].fg_ag));
                            c0.setLoadAction(MTLLoadAction::Clear);
                            c0.setStoreAction(MTLStoreAction::Store);
                            c0.setClearColor(objc2_metal::MTLClearColor {
                                red: 0.0,
                                green: 0.0,
                                blue: 0.0,
                                alpha: 0.0,
                            });
                            let c1 = cas.objectAtIndexedSubscript(1);
                            c1.setTexture(Some(&fs.groups[gidx].col));
                            c1.setLoadAction(MTLLoadAction::Clear);
                            c1.setStoreAction(MTLStoreAction::Store);
                            c1.setClearColor(objc2_metal::MTLClearColor {
                                red: 0.0,
                                green: 0.0,
                                blue: 0.0,
                                alpha: 0.0,
                            });
                            let c2 = cas.objectAtIndexedSubscript(2);
                            c2.setTexture(Some(&fs.groups[gidx].init));
                            c2.setLoadAction(MTLLoadAction::Clear);
                            c2.setStoreAction(MTLStoreAction::Store);
                            c2.setClearColor(objc2_metal::MTLClearColor {
                                red: 0.0,
                                green: 0.0,
                                blue: 0.0,
                                alpha: 0.0,
                            });
                        }
                        let enc = cmd_buf
                            .renderCommandEncoderWithDescriptor(&rpd)
                            .ok_or_else(|| PdfError::Gpu("clear group encoder failed".into()))?;
                        enc.endEncoding();
                        Ok(())
                    })?;
                    encoders_in_cb += 1;

                    if !isolated {
                        // ISO 32000-1 §11.4.6: non-isolated group inside knockout parent inherits
                        // parent's INITIAL backdrop `(C_0, α_0)`!
                        let src_backdrop: MtlTex = match group_stack.last() {
                            None => fs.root_rw.clone(),
                            Some(parent) if parent.knockout => {
                                fs.groups[parent.slot - 1].init.clone()
                            }
                            Some(parent) => fs.groups[parent.slot - 1].col.clone(),
                        };
                        let bbox = decode_bbox_px_vp(vp, inst.bbox_q12_4, w as u32, h as u32);
                        let copy_box = if bbox[2] > bbox[0] && bbox[3] > bbox[1] {
                            bbox
                        } else {
                            [0, 0, w as u32, h as u32]
                        };
                        autoreleasepool(|_| -> Result<()> {
                            blit_copy_subrect(
                                cmd_buf,
                                &src_backdrop,
                                &fs.groups[gidx].col,
                                copy_box,
                            )?;
                            blit_copy_subrect(
                                cmd_buf,
                                &src_backdrop,
                                &fs.groups[gidx].init,
                                copy_box,
                            )
                        })?;
                        encoders_in_cb += 2;
                    }

                    group_stack.push(GroupState {
                        slot,
                        isolated,
                        knockout,
                        entry_clip_depth: clip_depth,
                    });
                    i += 1;
                }
                PrimKind::GroupPop => {
                    if let Some(child) = group_stack.pop() {
                        let parent_opt = group_stack.last().copied();
                        let parent_base_clip = parent_opt.map_or(0, |p| p.entry_clip_depth);
                        let has_active_clip = clip_depth > parent_base_clip;
                        let mut bbox = decode_bbox_px_vp(vp, inst.bbox_q12_4, w as u32, h as u32);
                        if has_active_clip {
                            bbox = intersect_bbox(bbox, clip_bboxes[clip_depth - 1]);
                        }
                        if bbox[2] > bbox[0] && bbox[3] > bbox[1] {
                            let cidx = child.slot - 1;
                            let opacity = f16::from_bits(inst.aux_f16[1]).to_f32().clamp(0.0, 1.0);
                            let smask_p1 = inst.smask_idx_plus1() as u32;
                            let clip_tex = if has_active_clip {
                                fs.clip_stack[clip_depth - 1].clone()
                            } else {
                                self.dummy_white_clip_tex.clone()
                            };

                            let mut rp_flags = 0u32;
                            if child.isolated {
                                rp_flags |= 1 << 0;
                            }
                            if parent_opt.is_some_and(|p| p.knockout) {
                                rp_flags |= 1 << 1;
                            }
                            if has_active_clip {
                                rp_flags |= 1 << 2;
                            }
                            if smask_p1 > 0 {
                                rp_flags |= 1 << 3;
                            }

                            let (op_mode, dst_col_tex, dst_fg_tex, dst_init_tex) = match parent_opt
                            {
                                None => (
                                    2u32,
                                    fs.root_rw.clone(),
                                    self.dummy_rgba16f_tex.clone(),
                                    self.dummy_rgba16f_tex.clone(),
                                ),
                                Some(p) => {
                                    let pidx = p.slot - 1;
                                    (
                                        3u32,
                                        fs.groups[pidx].col.clone(),
                                        fs.groups[pidx].fg_ag.clone(),
                                        fs.groups[pidx].init.clone(),
                                    )
                                }
                            };

                            autoreleasepool(|_| -> Result<()> {
                                blit_copy_subrect(cmd_buf, &dst_col_tex, &fs.dst_col_copy, bbox)?;
                                if parent_opt.is_some() {
                                    blit_copy_subrect(cmd_buf, &dst_fg_tex, &fs.dst_fg_copy, bbox)?;
                                }

                                let rp = ResolveParams {
                                    bbox_px: bbox,
                                    op_mode,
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
                                self.dispatch_resolve_cs(
                                    cmd_buf,
                                    &rp,
                                    &scene_bufs[4],
                                    scene_offs[4],
                                    &prep.aux_header,
                                    &fs.dst_col_copy,
                                    if parent_opt.is_some() {
                                        &fs.dst_fg_copy
                                    } else {
                                        &self.dummy_rgba16f_tex
                                    },
                                    &dst_init_tex,
                                    &fs.groups[cidx].col,
                                    &fs.groups[cidx].fg_ag,
                                    &fs.groups[cidx].init,
                                    &clip_tex,
                                    smask_tex,
                                    &dst_col_tex,
                                    &dst_fg_tex,
                                )
                            })?;
                            encoders_in_cb += if parent_opt.is_some() { 3 } else { 2 };
                        }
                    }
                    i += 1;
                }
                _ => {
                    let cur_grp = group_stack.last().copied();
                    let blend = inst.blend_mode();
                    let base_clip_depth = cur_grp.map_or(0, |g| g.entry_clip_depth);
                    let (clip_tex, active_clip_bbox) = if clip_depth <= base_clip_depth {
                        (self.dummy_white_clip_tex.clone(), None)
                    } else {
                        (
                            fs.clip_stack[clip_depth - 1].clone(),
                            Some(clip_bboxes[clip_depth - 1]),
                        )
                    };

                    // Can we coalesce a contiguous hardware-blended run?
                    // Note: `fs.root_rw` starts transparent `(0,0,0,0)` (ISO 32000-1 §11.4.2),
                    // so only `Normal` SrcOver is algebraically exact in hardware blend on root!
                    let can_hw_root = cur_grp.is_none() && blend == PdfBlendMode::Normal;
                    let can_hw_group =
                        cur_grp.is_some_and(|g| !g.knockout) && blend == PdfBlendMode::Normal;

                    if can_hw_root || can_hw_group {
                        let run_start = i;
                        let mut active_img: Option<usize> = None;
                        let mut run_end = i;
                        while run_end < insts.len() {
                            let c = insts[run_end];
                            let Some(ck) = c.kind() else {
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
                            if c.blend_mode() != blend {
                                break;
                            }
                            if let Some(img_id) = inst_texture_id(c) {
                                if let Some(prev) = active_img
                                    && prev != img_id
                                {
                                    break;
                                }
                                active_img = Some(img_id);
                            }
                            run_end += 1;
                        }

                        if let Some(cb) = active_clip_bbox
                            && (cb[2] <= cb[0] || cb[3] <= cb[1])
                        {
                            i = run_end;
                            continue;
                        }

                        autoreleasepool(|_| -> Result<()> {
                            let rpd = MTLRenderPassDescriptor::renderPassDescriptor();
                            unsafe {
                                let cas = rpd.colorAttachments();
                                if let Some(g) = cur_grp {
                                    let gidx = g.slot - 1;
                                    let c0 = cas.objectAtIndexedSubscript(0);
                                    c0.setTexture(Some(&fs.groups[gidx].col));
                                    c0.setLoadAction(MTLLoadAction::Load);
                                    c0.setStoreAction(MTLStoreAction::Store);
                                    let c1 = cas.objectAtIndexedSubscript(1);
                                    c1.setTexture(Some(&fs.groups[gidx].fg_ag));
                                    c1.setLoadAction(MTLLoadAction::Load);
                                    c1.setStoreAction(MTLStoreAction::Store);
                                } else {
                                    let c0 = cas.objectAtIndexedSubscript(0);
                                    c0.setTexture(Some(&fs.root_rw));
                                    c0.setLoadAction(MTLLoadAction::Load);
                                    c0.setStoreAction(MTLStoreAction::Store);
                                }
                            }

                            let enc = cmd_buf
                                .renderCommandEncoderWithDescriptor(&rpd)
                                .ok_or_else(|| {
                                    PdfError::Gpu("tier3 hw run encoder failed".into())
                                })?;
                            if let Some(cb) = active_clip_bbox {
                                enc.setScissorRect(MTLScissorRect {
                                    x: cb[0] as usize,
                                    y: cb[1] as usize,
                                    width: (cb[2] - cb[0]) as usize,
                                    height: (cb[3] - cb[1]) as usize,
                                });
                            }
                            if can_hw_group {
                                enc.setRenderPipelineState(&self.pipeline_group_mrt);
                            } else {
                                enc.setRenderPipelineState(
                                    &self.root_clipped_pipelines[blend_to_rop_idx(blend)],
                                );
                            }
                            self.bind_common_scene_state(
                                &enc,
                                vp,
                                &prep.aux_header,
                                scene_bufs,
                                scene_offs,
                                atlas_mtl,
                                atlas_offs,
                                smask_tex,
                            );
                            unsafe {
                                enc.setFragmentTexture_atIndex(Some(&clip_tex), 3);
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
                                    NonNull::new_unchecked(
                                        (&base_inst as *const u32) as *mut c_void,
                                    ),
                                    4,
                                    7,
                                );
                                enc.drawPrimitives_vertexStart_vertexCount_instanceCount(
                                    MTLPrimitiveType::TriangleStrip,
                                    0,
                                    4,
                                    run_end - run_start,
                                );
                            }
                            enc.endEncoding();
                            Ok(())
                        })?;
                        encoders_in_cb += 1;
                        metrics.coalesced_draw_calls += 1;
                        metrics.rop_fast_path_instances += (run_end - run_start) as u32;
                        i = run_end;
                    } else {
                        // Exact 2-MRT split element raster + scissored compute resolve!
                        let mut bbox = decode_bbox_px_vp(vp, inst.bbox_q12_4, w as u32, h as u32);
                        if let Some(cb) = active_clip_bbox {
                            bbox = intersect_bbox(bbox, cb);
                        }
                        if bbox[2] > bbox[0] && bbox[3] > bbox[1] {
                            autoreleasepool(|_| -> Result<()> {
                                let rpd = MTLRenderPassDescriptor::renderPassDescriptor();
                                unsafe {
                                    let cas = rpd.colorAttachments();
                                    let c0 = cas.objectAtIndexedSubscript(0);
                                    c0.setTexture(Some(&fs.src_col));
                                    c0.setLoadAction(MTLLoadAction::Clear);
                                    c0.setStoreAction(MTLStoreAction::Store);
                                    c0.setClearColor(objc2_metal::MTLClearColor {
                                        red: 0.0,
                                        green: 0.0,
                                        blue: 0.0,
                                        alpha: 0.0,
                                    });
                                    let c1 = cas.objectAtIndexedSubscript(1);
                                    c1.setTexture(Some(&fs.src_shape));
                                    c1.setLoadAction(MTLLoadAction::Clear);
                                    c1.setStoreAction(MTLStoreAction::Store);
                                    c1.setClearColor(objc2_metal::MTLClearColor {
                                        red: 0.0,
                                        green: 0.0,
                                        blue: 0.0,
                                        alpha: 0.0,
                                    });
                                }
                                let enc = cmd_buf
                                    .renderCommandEncoderWithDescriptor(&rpd)
                                    .ok_or_else(|| {
                                        PdfError::Gpu("tier3 elem split encoder failed".into())
                                    })?;
                                enc.setScissorRect(MTLScissorRect {
                                    x: bbox[0] as usize,
                                    y: bbox[1] as usize,
                                    width: (bbox[2] - bbox[0]) as usize,
                                    height: (bbox[3] - bbox[1]) as usize,
                                });
                                enc.setRenderPipelineState(&self.pipeline_elem_split);
                                self.bind_common_scene_state(
                                    &enc,
                                    vp,
                                    &prep.aux_header,
                                    scene_bufs,
                                    scene_offs,
                                    atlas_mtl,
                                    atlas_offs,
                                    smask_tex,
                                );
                                unsafe {
                                    enc.setFragmentTexture_atIndex(Some(&clip_tex), 3);
                                    if let Some(img_id) = inst_texture_id(inst) {
                                        if let Some(Some(t)) = gpu_rgba_textures.get(img_id) {
                                            enc.setFragmentTexture_atIndex(Some(t), 0);
                                        }
                                        if let Some(Some(t)) = gpu_1bpp_textures.get(img_id) {
                                            enc.setFragmentTexture_atIndex(Some(t), 1);
                                        }
                                    }
                                    let base_inst = i as u32;
                                    enc.setVertexBytes_length_atIndex(
                                        NonNull::new_unchecked(
                                            (&base_inst as *const u32) as *mut c_void,
                                        ),
                                        4,
                                        7,
                                    );
                                    enc.drawPrimitives_vertexStart_vertexCount_instanceCount(
                                        MTLPrimitiveType::TriangleStrip,
                                        0,
                                        4,
                                        1,
                                    );
                                }
                                enc.endEncoding();

                                let (op_mode, dst_col_tex, dst_fg_tex, dst_init_tex, dst_ko) =
                                    match cur_grp {
                                        None => (
                                            0u32,
                                            fs.root_rw.clone(),
                                            self.dummy_rgba16f_tex.clone(),
                                            self.dummy_rgba16f_tex.clone(),
                                            false,
                                        ),
                                        Some(g) => {
                                            let gidx = g.slot - 1;
                                            (
                                                1u32,
                                                fs.groups[gidx].col.clone(),
                                                fs.groups[gidx].fg_ag.clone(),
                                                fs.groups[gidx].init.clone(),
                                                g.knockout,
                                            )
                                        }
                                    };
                                blit_copy_subrect(cmd_buf, &dst_col_tex, &fs.dst_col_copy, bbox)?;
                                if cur_grp.is_some() {
                                    blit_copy_subrect(cmd_buf, &dst_fg_tex, &fs.dst_fg_copy, bbox)?;
                                }
                                let rp = ResolveParams {
                                    bbox_px: bbox,
                                    op_mode,
                                    blend_mode: blend as u32,
                                    flags: u32::from(dst_ko) << 1,
                                    smask_p1: 0,
                                    opacity: 1.0,
                                    zoom_x: vp.zoom_pan[0],
                                    zoom_y: vp.zoom_pan[1],
                                    pan_x: vp.zoom_pan[2],
                                    pan_y: vp.zoom_pan[3],
                                    _pad: [0; 3],
                                };
                                self.dispatch_resolve_cs(
                                    cmd_buf,
                                    &rp,
                                    &scene_bufs[4],
                                    scene_offs[4],
                                    &prep.aux_header,
                                    &fs.dst_col_copy,
                                    if cur_grp.is_some() {
                                        &fs.dst_fg_copy
                                    } else {
                                        &self.dummy_rgba16f_tex
                                    },
                                    &dst_init_tex,
                                    &fs.src_col,
                                    &fs.src_shape,
                                    &self.dummy_rgba16f_tex,
                                    &self.dummy_white_clip_tex,
                                    smask_tex,
                                    &dst_col_tex,
                                    &dst_fg_tex,
                                )
                            })?;
                            encoders_in_cb += if cur_grp.is_some() { 4 } else { 3 };
                            metrics.coalesced_draw_calls += 1;
                            metrics.programmable_blend_instances += 1;
                        }
                        i += 1;
                    }
                }
            }
        }

        flush_cb_if_needed(cmd_buf, &mut encoders_in_cb)?;
        // Final 1:1 fullscreen blit `fs.root_rw` (`RGBA16Float`) -> `root_tex` (`RGBA8Unorm`),
        // compositing the finished transparent Page Group over `vp.bg_rgba8` (ISO 32000-1 §11.4.2).
        {
            let rpd = MTLRenderPassDescriptor::renderPassDescriptor();
            unsafe {
                let c0 = rpd.colorAttachments().objectAtIndexedSubscript(0);
                c0.setTexture(Some(root_tex));
                c0.setLoadAction(MTLLoadAction::DontCare);
                c0.setStoreAction(MTLStoreAction::Store);
            }
            let enc = cmd_buf
                .renderCommandEncoderWithDescriptor(&rpd)
                .ok_or_else(|| PdfError::Gpu("final blit encoder failed".into()))?;
            enc.setRenderPipelineState(&self.pipeline_blit);
            let vp_bytes = bytemuck::bytes_of(vp);
            unsafe {
                enc.setFragmentBytes_length_atIndex(
                    NonNull::new_unchecked(vp_bytes.as_ptr() as *mut c_void),
                    vp_bytes.len(),
                    0,
                );
                enc.setFragmentTexture_atIndex(Some(&fs.root_rw), 0);
                enc.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
            }
            enc.endEncoding();
        }
        for cb in in_flight_cbs {
            cb.waitUntilCompleted();
            check_cmd_buf_status(&cb)?;
        }
        let _ = page;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_clip_pass(
        &self,
        cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
        dst_clip: &MtlTex,
        parent_clip: &MtlTex,
        inst_idx: u32,
        scissor_bbox: [u32; 4],
        vp: &ViewportUniforms,
        aux_hdr: &GpuAuxHeader,
        scene_bufs: &[MtlBuf; 5],
        scene_offs: &[usize; 5],
        atlas_mtl: &MtlBuf,
        atlas_offs: &[usize; 4],
        smask_tex: &MtlTex,
    ) -> Result<()> {
        let rpd = MTLRenderPassDescriptor::renderPassDescriptor();
        unsafe {
            let c0 = rpd.colorAttachments().objectAtIndexedSubscript(0);
            c0.setTexture(Some(dst_clip));
            c0.setLoadAction(MTLLoadAction::Clear);
            c0.setStoreAction(MTLStoreAction::Store);
            c0.setClearColor(objc2_metal::MTLClearColor {
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 1.0,
            });
        }
        let enc = cmd_buf
            .renderCommandEncoderWithDescriptor(&rpd)
            .ok_or_else(|| PdfError::Gpu("clip pass encoder failed".into()))?;
        if scissor_bbox[2] > scissor_bbox[0] && scissor_bbox[3] > scissor_bbox[1] {
            enc.setScissorRect(MTLScissorRect {
                x: scissor_bbox[0] as usize,
                y: scissor_bbox[1] as usize,
                width: (scissor_bbox[2] - scissor_bbox[0]) as usize,
                height: (scissor_bbox[3] - scissor_bbox[1]) as usize,
            });
            enc.setRenderPipelineState(&self.pipeline_clip_r8);
            self.bind_common_scene_state(
                &enc, vp, aux_hdr, scene_bufs, scene_offs, atlas_mtl, atlas_offs, smask_tex,
            );
            unsafe {
                enc.setFragmentTexture_atIndex(Some(parent_clip), 3);
                enc.setVertexBytes_length_atIndex(
                    NonNull::new_unchecked((&inst_idx as *const u32) as *mut c_void),
                    4,
                    7,
                );
                enc.drawPrimitives_vertexStart_vertexCount_instanceCount(
                    MTLPrimitiveType::TriangleStrip,
                    0,
                    4,
                    1,
                );
            }
        }
        enc.endEncoding();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_resolve_cs(
        &self,
        cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
        rp: &ResolveParams,
        aux_buf: &MtlBuf,
        aux_off: usize,
        aux_hdr: &GpuAuxHeader,
        dst_col_in: &MtlTex,
        dst_fg_in: &MtlTex,
        dst_init_in: &MtlTex,
        src_col_in: &MtlTex,
        src_fg_in: &MtlTex,
        src_init_in: &MtlTex,
        clip_tex: &MtlTex,
        smask_atlas: &MtlTex,
        dst_col_out: &MtlTex,
        dst_fg_out: &MtlTex,
    ) -> Result<()> {
        let bw = rp.bbox_px[2].saturating_sub(rp.bbox_px[0]);
        let bh = rp.bbox_px[3].saturating_sub(rp.bbox_px[1]);
        if bw == 0 || bh == 0 {
            return Ok(());
        }
        let enc = cmd_buf
            .computeCommandEncoder()
            .ok_or_else(|| PdfError::Gpu("compute resolve encoder failed".into()))?;
        enc.setComputePipelineState(&self.pipeline_resolve_cs);
        let rp_bytes = bytemuck::bytes_of(rp);
        let aux_bytes = bytemuck::bytes_of(aux_hdr);
        unsafe {
            enc.setBytes_length_atIndex(
                NonNull::new_unchecked(rp_bytes.as_ptr() as *mut c_void),
                rp_bytes.len(),
                0,
            );
            enc.setBuffer_offset_atIndex(Some(aux_buf), aux_off, 1);
            enc.setBytes_length_atIndex(
                NonNull::new_unchecked(aux_bytes.as_ptr() as *mut c_void),
                aux_bytes.len(),
                2,
            );
            enc.setTexture_atIndex(Some(dst_col_in), 0);
            enc.setTexture_atIndex(Some(dst_fg_in), 1);
            enc.setTexture_atIndex(Some(dst_init_in), 2);
            enc.setTexture_atIndex(Some(src_col_in), 3);
            enc.setTexture_atIndex(Some(src_fg_in), 4);
            enc.setTexture_atIndex(Some(src_init_in), 5);
            enc.setTexture_atIndex(Some(clip_tex), 6);
            enc.setTexture_atIndex(Some(smask_atlas), 7);
            enc.setTexture_atIndex(Some(dst_col_out), 8);
            enc.setTexture_atIndex(Some(dst_fg_out), 9);
        }
        let tg = MTLSize {
            width: 16,
            height: 16,
            depth: 1,
        };
        let groups = MTLSize {
            width: (bw as usize).div_ceil(16).max(1),
            height: (bh as usize).div_ceil(16).max(1),
            depth: 1,
        };
        enc.dispatchThreadgroups_threadsPerThreadgroup(groups, tg);
        enc.endEncoding();
        Ok(())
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

fn blit_copy_subrect(
    cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
    src: &MtlTex,
    dst: &MtlTex,
    bbox: [u32; 4],
) -> Result<()> {
    let bw = bbox[2].saturating_sub(bbox[0]) as usize;
    let bh = bbox[3].saturating_sub(bbox[1]) as usize;
    if bw == 0 || bh == 0 {
        return Ok(());
    }
    let blit = cmd_buf
        .blitCommandEncoder()
        .ok_or_else(|| PdfError::Gpu("blitCommandEncoder failed".into()))?;
    let origin = MTLOrigin {
        x: bbox[0] as usize,
        y: bbox[1] as usize,
        z: 0,
    };
    let size = MTLSize {
        width: bw,
        height: bh,
        depth: 1,
    };
    unsafe {
        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
            src, 0, 0, origin, size, dst, 0, 0, origin,
        );
    }
    blit.endEncoding();
    Ok(())
}

fn check_cmd_buf_status(cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<()> {
    if cmd_buf.status() == MTLCommandBufferStatus::Error {
        let detail = cmd_buf
            .error()
            .map(|e| e.localizedDescription().to_string())
            .unwrap_or_else(|| "unknown MTLCommandBufferError".to_string());
        return Err(PdfError::Gpu(format!(
            "Metal command buffer failed: {detail}"
        )));
    }
    Ok(())
}

#[inline]
fn intersect_bbox(a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
    [
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ]
}

fn decode_bbox_px_vp(vp: &ViewportUniforms, q: [u16; 4], w: u32, h: u32) -> [u32; 4] {
    let sx = vp.bbox_inv_scale[0];
    let sy = vp.bbox_inv_scale[1];
    let zp = vp.zoom_pan;
    let x0 = ((q[0] as f32 * sx) * zp[0] + zp[2] - 1.0)
        .floor()
        .clamp(0.0, w as f32) as u32;
    let y0 = ((q[1] as f32 * sy) * zp[1] + zp[3] - 1.0)
        .floor()
        .clamp(0.0, h as f32) as u32;
    let x1 = ((q[2] as f32 * sx) * zp[0] + zp[2] + 1.0)
        .ceil()
        .clamp(x0 as f32, w as f32) as u32;
    let y1 = ((q[3] as f32 * sy) * zp[1] + zp[3] + 1.0)
        .ceil()
        .clamp(y0 as f32, h as f32) as u32;
    [x0, y0, x1, y1]
}

fn upload_image_texture(
    device: &ProtocolObject<dyn MTLDevice>,
    img: &TransducedImage,
) -> Option<MtlTex> {
    let (fmt, w, h, bpr, bytes_ref): (MTLPixelFormat, usize, usize, usize, &[u8]) = match img {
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
            data.as_slice(),
        ),
        TransducedImage::Rgba16Straight {
            width,
            height,
            data,
            ..
        } => (
            // Native 16-bit RGBA16Unorm preserves full precision for cached Form DAG bitmaps!
            MTLPixelFormat::RGBA16Unorm,
            (*width as usize).max(1),
            (*height as usize).max(1),
            (*width as usize) * 8,
            bytemuck::cast_slice(data.as_slice()),
        ),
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
    let r = MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: MTLSize {
            width: w,
            height: h,
            depth: 1,
        },
    };
    if bytes_ref.len() >= bpr * h {
        unsafe {
            tex.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
                r,
                0,
                NonNull::new_unchecked(bytes_ref.as_ptr() as *mut c_void),
                bpr,
            );
        }
    }
    Some(tex)
}

fn create_smask_array_texture(
    device: &ProtocolObject<dyn MTLDevice>,
    atlas: &PackedSoftMaskAtlas,
) -> Result<MtlTex> {
    let w = (atlas.width as usize).max(1);
    let h = (atlas.height as usize).max(1);
    let layers = (atlas.layers as usize).max(1);
    let td = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            MTLPixelFormat::R8Unorm,
            w,
            h,
            false,
        )
    };
    td.setTextureType(MTLTextureType::Type2DArray);
    unsafe { td.setArrayLength(layers) };
    td.setStorageMode(MTLStorageMode::Shared);
    td.setUsage(MTLTextureUsage::ShaderRead);
    let tex = device
        .newTextureWithDescriptor(&td)
        .ok_or_else(|| PdfError::Gpu("failed to create soft-mask 2DArray texture".into()))?;
    let r = MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: MTLSize {
            width: w,
            height: h,
            depth: 1,
        },
    };
    let layer_bytes = w * h;
    for l in 0..layers {
        let off = l * layer_bytes;
        if off + layer_bytes <= atlas.data.len() {
            unsafe {
                tex.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                    r,
                    0,
                    l,
                    NonNull::new_unchecked(atlas.data[off..].as_ptr() as *mut c_void),
                    w,
                    layer_bytes,
                );
            }
        }
    }
    Ok(tex)
}

fn create_private_2d(
    device: &ProtocolObject<dyn MTLDevice>,
    format: MTLPixelFormat,
    w: usize,
    h: usize,
    usage: MTLTextureUsage,
) -> Result<MtlTex> {
    let td = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            format,
            w.max(1),
            h.max(1),
            false,
        )
    };
    td.setStorageMode(MTLStorageMode::Private);
    td.setUsage(usage);
    device
        .newTextureWithDescriptor(&td)
        .ok_or_else(|| PdfError::Gpu("failed to create private Metal texture".into()))
}

fn create_memoryless_rgba16f(
    device: &ProtocolObject<dyn MTLDevice>,
    w: usize,
    h: usize,
) -> Result<MtlTex> {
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
    pixel: &[u8],
) -> Result<MtlTex> {
    let td = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            format, 1, 1, false,
        )
    };
    td.setStorageMode(MTLStorageMode::Shared);
    td.setUsage(MTLTextureUsage::ShaderRead);
    let tex = device
        .newTextureWithDescriptor(&td)
        .ok_or_else(|| PdfError::Gpu("failed to create 1x1 dummy texture".to_string()))?;
    let r = MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
    };
    unsafe {
        tex.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
            r,
            0,
            NonNull::new_unchecked(pixel.as_ptr() as *mut c_void),
            pixel.len(),
        );
    }
    Ok(tex)
}
