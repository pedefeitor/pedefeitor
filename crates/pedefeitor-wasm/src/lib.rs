//! Zero-copy `wasm32-unknown-unknown` (`+simd128`) & Browser WebGPU Canvas ABI (`pedefeitor` v2).
//!
//! Zero-IR Pipeline:
//! - Streams PDFs directly from WASM linear memory through `pedefeitor-transduce` (`64 KiB` L1d
//!   ring inflate -> 32-byte `PrimitiveInstance` + object-space `Slug` `FP16` curve bands) with
//!   **zero intermediate IR** and **zero CPU Bézier flattening**.
//! - **Browser WebGPU Canvas (`feature = "webgpu-canvas"`):** Renders straight into a
//!   `GPUCanvasContext` via `pedefeitor-wgpu::WgpuAnalyticalRenderer` with **ZERO pixel readback
//!   to JS linear memory** (`render_page_to_webgpu_canvas`).
//! - **Headless Synchronous Export (`render_page_rgba` / `render_page_to_rgba_slice`):** Evaluates
//!   the analytical `TransducedPage` directly into caller-provided RGBA8 linear memory when
//!   asynchronous WebGPU is unavailable.

use std::alloc::{Layout, alloc, dealloc};
use std::slice;

use pedefeitor_core::{PdfError, RenderLimits};
use pedefeitor_glyph::{
    BandCurveAtlas, Standard14, register_standard14_font, take_missing_standard14_mask,
};
use pedefeitor_parse::PdfDocument;
use pedefeitor_transduce::{
    CodecStreamDecompressor, TransducedPage, eval_transduced_page_rgba, page_pixel_dimensions,
    transduce_page,
};

/// Stable ABI version for host bindings (v3: Zero-IR Slug + Analytical WebGPU Canvas ABI).
#[unsafe(no_mangle)]
pub extern "C" fn pedefeitor_abi_version() -> u32 {
    3
}

/// Register raw font bytes for a Standard 14 fallback slot (`0..18`) inside WASM linear memory.
/// Returns `0` on success or [`err_code::INVALID_ARG`] on invalid slot/buffer.
///
/// # Safety
/// `font_ptr` must be valid for reads of `font_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn register_std14_font(
    slot: u32,
    font_ptr: *const u8,
    font_len: usize,
    is_type1: u32,
) -> i32 {
    if font_ptr.is_null() || font_len == 0 {
        return err_code::INVALID_ARG;
    }
    let Ok(slot_u8) = u8::try_from(slot) else {
        return err_code::INVALID_ARG;
    };
    let Some(kind) = Standard14::from_index(slot_u8) else {
        return err_code::INVALID_ARG;
    };
    // SAFETY: Caller guarantees `[font_ptr .. font_ptr + font_len]` is readable linear memory.
    let bytes = unsafe { slice::from_raw_parts(font_ptr, font_len) }.to_vec();
    register_standard14_font(kind, bytes, is_type1 != 0);
    0
}

/// Atomically read and clear the bitmask of unregistered Standard 14 slots requested during
/// recent page transduction (`bit i` corresponds to `Standard14::from_index(i)`).
#[unsafe(no_mangle)]
pub extern "C" fn take_missing_std14_mask() -> u32 {
    take_missing_standard14_mask()
}

/// Determine whether a [`TransducedPage`]'s output viewport exceeds the single-surface WebGPU
/// texture dimension limit (all PDF features — `DirectPath`, `TilingPattern`, `/SMask`,
/// `CLIP_F32`, non-isolated & knockout groups — execute natively on WebGPU with 1:1 CPU parity!).
pub fn page_requires_cpu_fallback(page: &TransducedPage, max_tex_dim: u32) -> Option<&'static str> {
    let vp_w = (page.viewport.viewport_size_px[0].round() as u32).max(1);
    let vp_h = (page.viewport.viewport_size_px[1].round() as u32).max(1);
    if vp_w > max_tex_dim || vp_h > max_tex_dim {
        return Some("exceeds-gpu-texture-limit");
    }
    None
}

/// Choose a compact, exact-`Q12.4` base transduction DPI for viewport-cropped analytical
/// rendering so cached `TransducedPage` scenes evaluate at arbitrary zoom (e.g. `1000%` / `1920
/// DPI`) with exact `1/16` base-px bbox precision and minimal memory.
pub fn choose_viewport_base_dpi(w_pt: f32, h_pt: f32, target_dpi: f32) -> f32 {
    let max_side_pt = w_pt.max(h_pt).max(1.0);
    let max_dim_dpi = (2048.0 * 72.0) / max_side_pt;
    target_dpi.min(144.0).min(max_dim_dpi).max(1.0)
}

/// Error codes returned as negative `i32` values by the C/WASM ABI.
pub mod err_code {
    pub const INVALID_ARG: i32 = -1;
    pub const PARSE_ERROR: i32 = -2;
    pub const PAGE_OUT_OF_RANGE: i32 = -3;
    pub const COMPILE_ERROR: i32 = -4;
    pub const LIMIT_EXCEEDED: i32 = -5;
    pub const BUFFER_TOO_SMALL: i32 = -6;
}

fn map_error(e: &PdfError) -> i32 {
    match e {
        PdfError::PageOutOfRange { .. } => err_code::PAGE_OUT_OF_RANGE,
        PdfError::LimitExceeded { .. } | PdfError::RecursionLimit(_) => err_code::LIMIT_EXCEEDED,
        _ => err_code::PARSE_ERROR,
    }
}

/// Allocate a 16-byte aligned buffer inside WASM linear memory for zero-copy PDF input or RGBA output.
#[unsafe(no_mangle)]
pub extern "C" fn alloc_buf(len: usize) -> *mut u8 {
    if len == 0 {
        return std::ptr::null_mut();
    }
    let Ok(layout) = Layout::from_size_align(len, 16) else {
        return std::ptr::null_mut();
    };
    // SAFETY: `len > 0` and alignment 16 is a valid power of two.
    unsafe { alloc(layout) }
}

/// Free a buffer previously allocated by [`alloc_buf`].
///
/// # Safety
/// `ptr` must have been returned by [`alloc_buf`] with the exact same `len` and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn free_buf(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(len, 16) {
        // SAFETY: Caller guarantees `ptr` came from `alloc_buf(len)` with alignment 16.
        unsafe { dealloc(ptr, layout) };
    }
}

/// Return the number of pages in a PDF stored in linear memory at `[pdf_ptr .. pdf_ptr + pdf_len]`,
/// or a negative error code on failure.
///
/// # Safety
/// `pdf_ptr` must be valid for reads of `pdf_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn get_page_count(pdf_ptr: *const u8, pdf_len: usize) -> i32 {
    if pdf_ptr.is_null() || pdf_len == 0 {
        return err_code::INVALID_ARG;
    }
    // SAFETY: Caller guarantees `[pdf_ptr .. pdf_ptr + pdf_len]` is readable linear memory.
    let pdf_bytes = unsafe { slice::from_raw_parts(pdf_ptr, pdf_len) };
    let dec = CodecStreamDecompressor;
    let doc = match PdfDocument::open_with_decompressor(pdf_bytes, RenderLimits::default(), &dec) {
        Ok(d) => d,
        Err(e) => return map_error(&e),
    };
    match doc.collect_pages(&dec) {
        Ok(pages) => i32::try_from(pages.len()).unwrap_or(err_code::LIMIT_EXCEEDED),
        Err(e) => map_error(&e),
    }
}

/// Compute rendered pixel dimensions `(width, height)` for `page_idx` at `dpi`, writing them into
/// `*out_w_ptr` and `*out_h_ptr`. Returns `0` on success or a negative error code.
///
/// # Safety
/// `pdf_ptr` must be valid for `pdf_len` bytes; `out_w_ptr` and `out_h_ptr` must be non-null aligned pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn get_page_dimensions(
    pdf_ptr: *const u8,
    pdf_len: usize,
    page_idx: u32,
    dpi: f32,
    out_w_ptr: *mut u32,
    out_h_ptr: *mut u32,
) -> i32 {
    if pdf_ptr.is_null()
        || pdf_len == 0
        || out_w_ptr.is_null()
        || out_h_ptr.is_null()
        || !dpi.is_finite()
        || dpi <= 0.0
    {
        return err_code::INVALID_ARG;
    }
    // SAFETY: Caller guarantees `[pdf_ptr .. pdf_ptr + pdf_len]` is readable linear memory.
    let pdf_bytes = unsafe { slice::from_raw_parts(pdf_ptr, pdf_len) };
    let dec = CodecStreamDecompressor;
    let doc = match PdfDocument::open_with_decompressor(pdf_bytes, RenderLimits::default(), &dec) {
        Ok(d) => d,
        Err(e) => return map_error(&e),
    };
    let pages = match doc.collect_pages(&dec) {
        Ok(p) => p,
        Err(e) => return map_error(&e),
    };
    let Some(entry) = pages.get(page_idx as usize) else {
        return err_code::PAGE_OUT_OF_RANGE;
    };
    let (w, h) = page_pixel_dimensions(&doc, entry, dpi);
    // SAFETY: Caller guarantees non-null writable pointers.
    unsafe {
        *out_w_ptr = w;
        *out_h_ptr = h;
    }
    0
}

/// Render `page_idx` of the PDF at `[pdf_ptr .. pdf_ptr + pdf_len]` at `dpi` directly into the
/// caller-provided RGBA8 buffer at `out_ptr` (synchronous headless zero-IR fallback).
///
/// # Safety
/// - `pdf_ptr` must be valid for reads of `pdf_len` bytes.
/// - `out_ptr` must be valid for writes of at least `width_px * height_px * 4` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn render_page_rgba(
    pdf_ptr: *const u8,
    pdf_len: usize,
    page_idx: u32,
    dpi: f32,
    out_ptr: *mut u8,
) -> i32 {
    unsafe { render_page_rgba_checked(pdf_ptr, pdf_len, page_idx, dpi, out_ptr, usize::MAX) }
}

/// Bounds-checked variant of [`render_page_rgba`] verifying `out_cap >= width_px * height_px * 4`.
///
/// # Safety
/// - `pdf_ptr` must be valid for reads of `pdf_len` bytes.
/// - `out_ptr` must be valid for writes of `min(out_cap, width_px * height_px * 4)` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn render_page_rgba_checked(
    pdf_ptr: *const u8,
    pdf_len: usize,
    page_idx: u32,
    dpi: f32,
    out_ptr: *mut u8,
    out_cap: usize,
) -> i32 {
    if pdf_ptr.is_null() || pdf_len == 0 || out_ptr.is_null() || !dpi.is_finite() || dpi <= 0.0 {
        return err_code::INVALID_ARG;
    }
    // SAFETY: Caller guarantees `[pdf_ptr .. pdf_ptr + pdf_len]` is readable.
    let pdf_bytes = unsafe { slice::from_raw_parts(pdf_ptr, pdf_len) };
    let dec = CodecStreamDecompressor;
    let doc = match PdfDocument::open_with_decompressor(pdf_bytes, RenderLimits::default(), &dec) {
        Ok(d) => d,
        Err(e) => return map_error(&e),
    };
    let atlas = BandCurveAtlas::global();
    let page = match transduce_page(&doc, page_idx as usize, dpi, atlas) {
        Ok(p) => p,
        Err(PdfError::PageOutOfRange { .. }) => return err_code::PAGE_OUT_OF_RANGE,
        Err(PdfError::LimitExceeded { .. } | PdfError::RecursionLimit(_)) => {
            return err_code::LIMIT_EXCEEDED;
        }
        Err(_) => return err_code::COMPILE_ERROR,
    };

    let Some(byte_len) = (page.page_width_px() as usize)
        .checked_mul(page.page_height_px() as usize)
        .and_then(|px| px.checked_mul(4))
    else {
        return err_code::LIMIT_EXCEEDED;
    };
    if byte_len > out_cap {
        return err_code::BUFFER_TOO_SMALL;
    }
    let Ok(ret_len) = i32::try_from(byte_len) else {
        return err_code::LIMIT_EXCEEDED;
    };

    let snap = atlas.snapshot();
    // SAFETY: Caller guarantees `out_ptr` is writable for `byte_len` bytes.
    let out_slice = unsafe { slice::from_raw_parts_mut(out_ptr, byte_len) };
    eval_transduced_page_rgba(&page, &snap, out_slice);
    ret_len
}

/// Synchronous WASM SIMD128 headless export rendering through the v2 Zero-IR `TransducedPage`
/// analytical evaluator (used when Browser WebGPU is unavailable or disabled).
///
/// # Safety
/// - `pdf_ptr` must be valid for reads of `pdf_len` bytes.
/// - `out_ptr` must be valid for writes of at least `width_px * height_px * 4` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn render_page_to_rgba_slice(
    pdf_ptr: *const u8,
    pdf_len: usize,
    page_idx: u32,
    dpi: f32,
    out_ptr: *mut u8,
) -> i32 {
    unsafe { render_page_rgba(pdf_ptr, pdf_len, page_idx, dpi, out_ptr) }
}

/// Browser WebGPU zero-readback `GPUCanvasContext` ABI (`feature = "webgpu-canvas"`).
#[cfg(feature = "webgpu-canvas")]
pub mod webgpu_canvas {
    use super::*;
    use wasm_bindgen::prelude::*;

    /// Telemetry returned by [`render_page_to_webgpu_canvas`] (resolved `Promise<RenderStats>`).
    #[wasm_bindgen]
    #[derive(Copy, Clone, Debug)]
    pub struct RenderStats {
        pub width_px: u32,
        pub height_px: u32,
        pub total_instances: u32,
        pub hw_instanced_draws: u32,
        pub compute_resolve_dispatches: u32,
        pub clip_mask_passes: u32,
        pub used_wgpu: bool,
    }

    /// Stream `page_idx` of a PDF in WASM linear memory (`[pdf_ptr..pdf_ptr+pdf_len]`) through
    /// `pedefeitor-transduce` + `pedefeitor-wgpu::WgpuAnalyticalRenderer` straight into a browser
    /// `<canvas>` `GPUCanvasContext` with **ZERO pixel readback to JS linear memory**!
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen]
    pub async fn render_page_to_webgpu_canvas(
        pdf_ptr: u32,
        pdf_len: u32,
        page_idx: u32,
        dpi: f32,
        canvas: web_sys::HtmlCanvasElement,
    ) -> Result<RenderStats, JsValue> {
        if pdf_ptr == 0 || pdf_len == 0 || !dpi.is_finite() || dpi <= 0.0 {
            return Err(JsValue::from_str("invalid pdf_ptr, pdf_len, or dpi"));
        }

        // SAFETY: JS host passed a valid WASM linear-memory slice allocated via `alloc_buf`.
        let pdf_bytes = unsafe { slice::from_raw_parts(pdf_ptr as *const u8, pdf_len as usize) };
        let dec = CodecStreamDecompressor;
        let doc = PdfDocument::open_with_decompressor(pdf_bytes, RenderLimits::default(), &dec)
            .map_err(|e| JsValue::from_str(&format!("PDF open error: {e}")))?;
        let atlas = BandCurveAtlas::global();
        let page = transduce_page(&doc, page_idx as usize, dpi, atlas)
            .map_err(|e| JsValue::from_str(&format!("PDF transduce error: {e}")))?;
        let snap = atlas.snapshot();

        let width_px = page.page_width_px().max(1);
        let height_px = page.page_height_px().max(1);
        canvas.set_width(width_px);
        canvas.set_height(height_px);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::BROWSER_WEBGPU,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
            .map_err(|e| JsValue::from_str(&format!("WebGPU create_surface failed: {e}")))?;

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|e| JsValue::from_str(&format!("WebGPU adapter unavailable: {e}")))?;

        let renderer = pedefeitor_wgpu::WgpuAnalyticalRenderer::from_adapter_async(&adapter)
            .await
            .map_err(|e| JsValue::from_str(&format!("WgpuAnalyticalRenderer init failed: {e}")))?;

        let surf_caps = surface.get_capabilities(&adapter);
        let format = surf_caps
            .formats
            .iter()
            .copied()
            .find(|&f| f == wgpu::TextureFormat::Rgba8Unorm || f == wgpu::TextureFormat::Bgra8Unorm)
            .or_else(|| surf_caps.formats.first().copied())
            .ok_or_else(|| JsValue::from_str("WebGPU surface reports no supported formats"))?;

        let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_DST;
        if surf_caps
            .usages
            .contains(wgpu::TextureUsages::STORAGE_BINDING)
        {
            usage |= wgpu::TextureUsages::STORAGE_BINDING;
        }

        let config = wgpu::SurfaceConfiguration {
            usage,
            format,
            width: width_px,
            height: height_px,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: surf_caps
                .alpha_modes
                .first()
                .copied()
                .unwrap_or(wgpu::CompositeAlphaMode::Opaque),
            view_formats: vec![],
            color_space: wgpu::SurfaceColorSpace::Auto,
        };
        surface.configure(renderer.device(), &config);

        let frame = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(tex)
            | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
            other => {
                return Err(JsValue::from_str(&format!(
                    "surface get_current_texture unavailable: {other:?}"
                )));
            }
        };

        let stats = renderer
            .render_page_to_surface_texture(&page, &snap, &frame.texture, format)
            .map_err(|e| JsValue::from_str(&format!("WebGPU render failed: {e}")))?;
        renderer.queue().present(frame);

        Ok(RenderStats {
            width_px,
            height_px,
            total_instances: stats.total_instances,
            hw_instanced_draws: stats.hw_instanced_draws,
            compute_resolve_dispatches: stats.compute_resolve_dispatches,
            clip_mask_passes: stats.clip_mask_passes,
            used_wgpu: true,
        })
    }

    /// Capabilities and diagnostics returned by [`PedefeitorEngine::init_webgpu`].
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen]
    pub struct WebGpuInfo {
        pub available: bool,
        pub shader_f16: bool,
        pub max_texture_dimension_2d: u32,
        adapter_name: String,
        preferred_format: String,
        reason: Option<String>,
    }

    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen]
    impl WebGpuInfo {
        #[wasm_bindgen(getter)]
        pub fn adapter_name(&self) -> String {
            self.adapter_name.clone()
        }

        #[wasm_bindgen(getter)]
        pub fn preferred_format(&self) -> String {
            self.preferred_format.clone()
        }

        #[wasm_bindgen(getter)]
        pub fn reason(&self) -> Option<String> {
            self.reason.clone()
        }
    }

    /// Per-page render result and telemetry returned by [`PedefeitorEngine::render_page`].
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen]
    pub struct RenderOutcome {
        pub used_webgpu: bool,
        pub shader_f16: bool,
        pub width_px: u32,
        pub height_px: u32,
        pub total_instances: u32,
        pub hw_instanced_draws: u32,
        pub compute_resolve_dispatches: u32,
        pub clip_mask_passes: u32,
        pub slug_atlas_hits: u32,
        pub slug_atlas_misses: u32,
        pub missing_std14_mask: u32,
        fallback_reason: Option<String>,
        rgba_bytes: Option<js_sys::Uint8ClampedArray>,
    }

    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen]
    impl RenderOutcome {
        #[wasm_bindgen(getter)]
        pub fn fallback_reason(&self) -> Option<String> {
            self.fallback_reason.clone()
        }

        /// Take ownership of the rendered `RGBA8` pixel buffer (populated when `used_webgpu` is
        /// `false`; `undefined` when rendered directly to the WebGPU `OffscreenCanvas`).
        pub fn take_rgba_bytes(&mut self) -> Option<js_sys::Uint8ClampedArray> {
            self.rgba_bytes.take()
        }
    }

    #[cfg(target_arch = "wasm32")]
    struct CachedTransducedPage {
        page_idx: u32,
        base_dpi_bits: u32,
        std14_mask: u32,
        page: TransducedPage,
        base_viewport: pedefeitor_core::ViewportUniforms,
    }

    /// Persistent parsed PDF document handle retaining the XRef table, page tree, and shared
    /// [`pedefeitor_transduce::DocumentMediaCache`] across page flips and zoom changes.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen]
    pub struct PedefeitorDocument {
        pdf_bytes: Vec<u8>,
        pdf_offset: usize,
        header_version: pedefeitor_core::PdfVersion,
        xref: pedefeitor_parse::XRefTable,
        limits: RenderLimits,
        security: Option<pedefeitor_parse::SecurityHandler>,
        pages: Vec<pedefeitor_parse::PageEntry>,
        page_sizes_pt: Vec<f32>,
        media_cache: pedefeitor_transduce::DocumentMediaCache,
        cached_page: Option<CachedTransducedPage>,
        is_encrypted: bool,
        used_linear_xref_recovery: bool,
    }

    #[cfg(target_arch = "wasm32")]
    impl PedefeitorDocument {
        fn open(pdf_bytes: Vec<u8>) -> Result<Self, JsValue> {
            if pdf_bytes.is_empty() {
                return Err(JsValue::from_str("empty PDF buffer"));
            }
            let limits = RenderLimits::default();
            let dec = CodecStreamDecompressor;
            let (
                pdf_offset,
                header_version,
                xref,
                security,
                pages,
                page_sizes_pt,
                is_encrypted,
                used_recovery,
            ) = {
                let doc = PdfDocument::open_with_decompressor(&pdf_bytes, limits, &dec)
                    .map_err(|e| JsValue::from_str(&format!("PDF open error: {e}")))?;
                let pdf_offset = pdf_bytes.len().saturating_sub(doc.data.len());
                let pages = doc
                    .collect_pages(&dec)
                    .map_err(|e| JsValue::from_str(&format!("PDF page tree error: {e}")))?;
                let mut page_sizes_pt = Vec::with_capacity(pages.len() * 3);
                for entry in &pages {
                    let (w_pt, h_pt) = page_pixel_dimensions(&doc, entry, 72.0);
                    page_sizes_pt.push(w_pt as f32);
                    page_sizes_pt.push(h_pt as f32);
                    page_sizes_pt.push(entry.rotate.rem_euclid(360) as f32);
                }
                let is_encrypted = doc.security.is_some();
                let used_recovery = doc.xref.used_linear_fallback;
                (
                    pdf_offset,
                    doc.header_version,
                    doc.xref,
                    doc.security,
                    pages,
                    page_sizes_pt,
                    is_encrypted,
                    used_recovery,
                )
            };

            Ok(Self {
                pdf_bytes,
                pdf_offset,
                header_version,
                xref,
                limits,
                security,
                pages,
                page_sizes_pt,
                media_cache: pedefeitor_transduce::DocumentMediaCache::new(),
                cached_page: None,
                is_encrypted,
                used_linear_xref_recovery: used_recovery,
            })
        }

        fn with_pdf_doc<R>(
            &mut self,
            f: impl FnOnce(
                &PdfDocument<'_>,
                &[pedefeitor_parse::PageEntry],
                &pedefeitor_transduce::DocumentMediaCache,
            ) -> R,
        ) -> R {
            let xref = std::mem::replace(&mut self.xref, pedefeitor_parse::XRefTable::new());
            let security = self.security.take();
            let doc = PdfDocument {
                data: &self.pdf_bytes[self.pdf_offset..],
                header_version: self.header_version,
                xref,
                limits: self.limits,
                security,
            };
            let result = f(&doc, &self.pages, &self.media_cache);
            self.xref = doc.xref;
            self.security = doc.security;
            result
        }
    }

    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen]
    impl PedefeitorDocument {
        pub fn page_count(&self) -> u32 {
            self.pages.len() as u32
        }

        pub fn is_encrypted(&self) -> bool {
            self.is_encrypted
        }

        pub fn used_linear_xref_recovery(&self) -> bool {
            self.used_linear_xref_recovery
        }

        /// Flat `[width_pt, height_pt, rotate_deg, ...]` array for every page in the document.
        pub fn all_page_sizes_pt(&self) -> js_sys::Float32Array {
            js_sys::Float32Array::from(self.page_sizes_pt.as_slice())
        }
    }

    #[cfg(target_arch = "wasm32")]
    struct PersistentWgpuState {
        _instance: wgpu::Instance,
        renderer: pedefeitor_wgpu::WgpuAnalyticalRenderer,
        surface: wgpu::Surface<'static>,
        canvas: web_sys::OffscreenCanvas,
        surface_format: wgpu::TextureFormat,
        surface_usage: wgpu::TextureUsages,
        alpha_mode: wgpu::CompositeAlphaMode,
        configured_size: (u32, u32),
    }

    #[cfg(target_arch = "wasm32")]
    impl PersistentWgpuState {
        fn configure_if_needed(&mut self, w: u32, h: u32, force: bool) {
            if !force && self.configured_size == (w, h) {
                return;
            }
            self.canvas.set_width(w);
            self.canvas.set_height(h);
            let config = wgpu::SurfaceConfiguration {
                usage: self.surface_usage,
                format: self.surface_format,
                width: w,
                height: h,
                present_mode: wgpu::PresentMode::Fifo,
                desired_maximum_frame_latency: 2,
                alpha_mode: self.alpha_mode,
                view_formats: vec![],
                color_space: wgpu::SurfaceColorSpace::Auto,
            };
            self.surface.configure(self.renderer.device(), &config);
            self.configured_size = (w, h);
        }
    }

    /// Persistent browser session engine holding one reusable WebGPU device/surface (targeting an
    /// `OffscreenCanvas` inside a Web Worker) and a reusable CPU analytical scratch buffer.
    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen]
    pub struct PedefeitorEngine {
        wgpu: Option<PersistentWgpuState>,
        wgpu_init_reason: Option<String>,
        rgba_scratch: Vec<u8>,
    }

    #[cfg(target_arch = "wasm32")]
    impl Default for PedefeitorEngine {
        fn default() -> Self {
            Self::new()
        }
    }

    #[cfg(target_arch = "wasm32")]
    #[wasm_bindgen]
    impl PedefeitorEngine {
        #[wasm_bindgen(constructor)]
        pub fn new() -> Self {
            Self {
                wgpu: None,
                wgpu_init_reason: Some("webgpu-not-initialized".to_string()),
                rgba_scratch: Vec::new(),
            }
        }

        /// Browser session ABI version (v5: persistent engine/document + `OffscreenCanvas` WebGPU
        /// + viewport-cropped analytical high-zoom rendering + lazy Standard 14 font registration).
        pub fn session_abi_version(&self) -> u32 {
            5
        }

        /// Lazily initialize WebGPU once against a Worker-owned `OffscreenCanvas`.
        pub async fn init_webgpu(&mut self, canvas: web_sys::OffscreenCanvas) -> WebGpuInfo {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::BROWSER_WEBGPU,
                ..wgpu::InstanceDescriptor::new_without_display_handle()
            });
            let surface = match instance
                .create_surface(wgpu::SurfaceTarget::OffscreenCanvas(canvas.clone()))
            {
                Ok(s) => s,
                Err(e) => {
                    let msg = format!("create_surface failed: {e}");
                    self.wgpu = None;
                    self.wgpu_init_reason = Some(msg.clone());
                    return WebGpuInfo {
                        available: false,
                        shader_f16: false,
                        max_texture_dimension_2d: 0,
                        adapter_name: String::new(),
                        preferred_format: String::new(),
                        reason: Some(msg),
                    };
                }
            };

            let adapter = match instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: Some(&surface),
                    force_fallback_adapter: false,
                    apply_limit_buckets: false,
                })
                .await
            {
                Ok(a) => a,
                Err(e) => {
                    let msg = format!("adapter unavailable: {e}");
                    self.wgpu = None;
                    self.wgpu_init_reason = Some(msg.clone());
                    return WebGpuInfo {
                        available: false,
                        shader_f16: false,
                        max_texture_dimension_2d: 0,
                        adapter_name: String::new(),
                        preferred_format: String::new(),
                        reason: Some(msg),
                    };
                }
            };

            let renderer =
                match pedefeitor_wgpu::WgpuAnalyticalRenderer::from_adapter_async(&adapter).await {
                    Ok(r) => r,
                    Err(e) => {
                        let msg = format!("device/pipeline init failed: {e}");
                        self.wgpu = None;
                        self.wgpu_init_reason = Some(msg.clone());
                        return WebGpuInfo {
                            available: false,
                            shader_f16: false,
                            max_texture_dimension_2d: 0,
                            adapter_name: String::new(),
                            preferred_format: String::new(),
                            reason: Some(msg),
                        };
                    }
                };

            let surf_caps = surface.get_capabilities(&adapter);
            // Prefer `Rgba8Unorm` when exposed (enables zero-blit copy on compute-resolve pages);
            // otherwise use `Bgra8Unorm` (handled by `WgpuAnalyticalRenderer`'s fullscreen blit).
            let surface_format = surf_caps
                .formats
                .iter()
                .copied()
                .find(|&f| f == wgpu::TextureFormat::Rgba8Unorm)
                .or_else(|| {
                    surf_caps
                        .formats
                        .iter()
                        .copied()
                        .find(|&f| f == wgpu::TextureFormat::Bgra8Unorm)
                });
            let Some(surface_format) = surface_format else {
                let msg = "WebGPU surface reports neither Rgba8Unorm nor Bgra8Unorm".to_string();
                self.wgpu = None;
                self.wgpu_init_reason = Some(msg.clone());
                return WebGpuInfo {
                    available: false,
                    shader_f16: false,
                    max_texture_dimension_2d: 0,
                    adapter_name: String::new(),
                    preferred_format: String::new(),
                    reason: Some(msg),
                };
            };

            // `render_page_to_surface_texture` uses an internal `Rgba8Unorm` backing texture for
            // compute resolves, so the swapchain only ever needs `RENDER_ATTACHMENT | COPY_DST`
            // (avoiding `bgra8unorm-storage` rejections on Apple/WebKit and Chromium).
            let surface_usage =
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_DST;
            let alpha_mode = surf_caps
                .alpha_modes
                .first()
                .copied()
                .unwrap_or(wgpu::CompositeAlphaMode::Opaque);

            let info = WebGpuInfo {
                available: true,
                shader_f16: renderer.uses_shader_f16(),
                max_texture_dimension_2d: renderer.max_texture_dimension_2d(),
                adapter_name: renderer.adapter_name().to_string(),
                preferred_format: format!("{surface_format:?}"),
                reason: None,
            };

            self.wgpu_init_reason = None;
            self.wgpu = Some(PersistentWgpuState {
                _instance: instance,
                renderer,
                surface,
                canvas,
                surface_format,
                surface_usage,
                alpha_mode,
                configured_size: (0, 0),
            });

            info
        }

        /// Register raw TTF/OTF/Type1 bytes for a Standard 14 slot (`0..18`).
        pub fn register_standard14_font(&self, slot: u8, bytes: &[u8], is_type1: bool) -> bool {
            let Some(kind) = Standard14::from_index(slot) else {
                return false;
            };
            if bytes.is_empty() {
                return false;
            }
            register_standard14_font(kind, bytes.to_vec(), is_type1);
            true
        }

        pub fn registered_standard14_mask(&self) -> u32 {
            pedefeitor_glyph::registered_standard14_mask()
        }

        /// Parse a PDF once into a persistent [`PedefeitorDocument`] handle.
        pub fn open_document(&self, pdf_bytes: Vec<u8>) -> Result<PedefeitorDocument, JsValue> {
            PedefeitorDocument::open(pdf_bytes)
        }

        /// Render `page_idx` at `dpi` using `backend_mode`:
        /// - `0` = Auto (WebGPU first, automatic CPU fallback)
        /// - `1` = Prefer WebGPU (still falls back cleanly on fault/unsupported page features)
        /// - `2` = Force analytical CPU WASM (`+simd128`)
        ///
        /// When `RenderOutcome::used_webgpu` is `true`, the page has been submitted synchronously
        /// to the `OffscreenCanvas` passed to [`Self::init_webgpu`] so the Worker can immediately
        /// snapshot it with `offscreenCanvas.transferToImageBitmap()` in the same JS turn.
        pub fn render_page(
            &mut self,
            doc: &mut PedefeitorDocument,
            page_idx: u32,
            dpi: f32,
            backend_mode: u8,
        ) -> Result<RenderOutcome, JsValue> {
            if !dpi.is_finite() || dpi <= 0.0 {
                return Err(JsValue::from_str("invalid dpi"));
            }

            // Clear any prior missing-font bits so the mask reflects strictly this page render.
            let _ = take_missing_standard14_mask();

            let atlas = BandCurveAtlas::global();
            let limits = doc.limits;
            let page = doc
                .with_pdf_doc(|pdf_doc, pages, media_cache| {
                    let Some(entry) = pages.get(page_idx as usize) else {
                        return Err(PdfError::PageOutOfRange {
                            page: page_idx as usize,
                            count: pages.len(),
                        });
                    };
                    let (w_est, h_est) = page_pixel_dimensions(pdf_doc, entry, dpi);
                    limits.check_page_pixels(w_est, h_est)?;
                    pedefeitor_transduce::transduce_page_entry_with_cache(
                        pdf_doc,
                        entry,
                        dpi,
                        atlas,
                        Some(media_cache),
                    )
                })
                .map_err(|e| JsValue::from_str(&format!("PDF render error: {e}")))?;

            let missing_std14_mask = take_missing_standard14_mask();
            let snap = atlas.snapshot();
            let width_px = page.page_width_px().max(1);
            let height_px = page.page_height_px().max(1);
            self.render_transduced_outcome(
                &page,
                &snap,
                width_px,
                height_px,
                missing_std14_mask,
                backend_mode,
            )
        }

        /// Render a cropped viewport region of `page_idx` at arbitrary effective `dpi` (e.g.
        /// `1000%` / `1920 DPI` on Retina displays) without allocating a full-page framebuffer.
        ///
        /// `(crop_x_px, crop_y_px)` is the top-left offset in target `dpi` pixel space, and
        /// `(viewport_w_px, viewport_h_px)` is the exact output bitmap / WebGPU surface size.
        /// Reuses a cached base-resolution `TransducedPage` across pan/zoom updates for O(1)
        /// zero-retransduction interactive navigation.
        #[allow(clippy::too_many_arguments)]
        pub fn render_page_viewport(
            &mut self,
            doc: &mut PedefeitorDocument,
            page_idx: u32,
            dpi: f32,
            crop_x_px: f32,
            crop_y_px: f32,
            viewport_w_px: u32,
            viewport_h_px: u32,
            backend_mode: u8,
        ) -> Result<RenderOutcome, JsValue> {
            if !dpi.is_finite() || dpi <= 0.0 {
                return Err(JsValue::from_str("invalid dpi"));
            }
            if !crop_x_px.is_finite() || !crop_y_px.is_finite() {
                return Err(JsValue::from_str("invalid viewport crop offset"));
            }
            let vp_w = viewport_w_px.max(1);
            let vp_h = viewport_h_px.max(1);
            doc.limits
                .check_page_pixels(vp_w, vp_h)
                .map_err(|e| JsValue::from_str(&format!("PDF viewport limit error: {e}")))?;

            let idx = page_idx as usize;
            if idx >= doc.pages.len() {
                return Err(JsValue::from_str(&format!(
                    "PDF render error: {}",
                    PdfError::PageOutOfRange {
                        page: idx,
                        count: doc.pages.len(),
                    }
                )));
            }
            let w_pt = doc.page_sizes_pt.get(idx * 3).copied().unwrap_or(612.0);
            let h_pt = doc.page_sizes_pt.get(idx * 3 + 1).copied().unwrap_or(792.0);
            let base_dpi = choose_viewport_base_dpi(w_pt, h_pt, dpi);
            let base_dpi_bits = base_dpi.to_bits();
            let std14_mask = pedefeitor_glyph::registered_standard14_mask();
            let scale = dpi / base_dpi;

            let atlas = BandCurveAtlas::global();
            let cache_hit = doc.cached_page.as_ref().is_some_and(|c| {
                c.page_idx == page_idx
                    && c.base_dpi_bits == base_dpi_bits
                    && c.std14_mask == std14_mask
            });

            if cache_hit {
                let cached = doc.cached_page.as_mut().expect("checked cache_hit");
                cached.page.viewport = cached.base_viewport;
                cached.page.viewport.set_viewport_size(vp_w, vp_h);
                cached
                    .page
                    .viewport
                    .set_zoom_pan(scale, scale, -crop_x_px, -crop_y_px);
                let snap = atlas.snapshot();
                return self.render_transduced_outcome(
                    &cached.page,
                    &snap,
                    vp_w,
                    vp_h,
                    0,
                    backend_mode,
                );
            }

            let _ = take_missing_standard14_mask();
            let limits = doc.limits;
            let mut page = doc
                .with_pdf_doc(|pdf_doc, pages, media_cache| {
                    let entry = &pages[idx];
                    let (w_est, h_est) = page_pixel_dimensions(pdf_doc, entry, base_dpi);
                    limits.check_page_pixels(w_est, h_est)?;
                    pedefeitor_transduce::transduce_page_entry_with_cache(
                        pdf_doc,
                        entry,
                        base_dpi,
                        atlas,
                        Some(media_cache),
                    )
                })
                .map_err(|e| JsValue::from_str(&format!("PDF render error: {e}")))?;

            let missing_std14_mask = take_missing_standard14_mask();
            let base_viewport = page.viewport;
            page.viewport.set_viewport_size(vp_w, vp_h);
            page.viewport
                .set_zoom_pan(scale, scale, -crop_x_px, -crop_y_px);
            let snap = atlas.snapshot();
            let outcome = self.render_transduced_outcome(
                &page,
                &snap,
                vp_w,
                vp_h,
                missing_std14_mask,
                backend_mode,
            );
            if missing_std14_mask == 0 {
                doc.cached_page = Some(CachedTransducedPage {
                    page_idx,
                    base_dpi_bits,
                    std14_mask,
                    page,
                    base_viewport,
                });
            }
            outcome
        }
    }

    #[cfg(target_arch = "wasm32")]
    impl PedefeitorEngine {
        fn render_transduced_outcome(
            &mut self,
            page: &TransducedPage,
            snap: &pedefeitor_glyph::SlugAtlasSnapshot,
            width_px: u32,
            height_px: u32,
            missing_std14_mask: u32,
            backend_mode: u8,
        ) -> Result<RenderOutcome, JsValue> {
            let total_instances = page.instances.len() as u32;
            let slug_atlas_hits = page.slug_atlas_hits.min(u32::MAX as u64) as u32;
            let slug_atlas_misses = page.slug_atlas_misses.min(u32::MAX as u64) as u32;

            // Drop a faulted WebGPU device immediately so subsequent pages go straight to CPU.
            if let Some(ref st) = self.wgpu
                && st.renderer.is_faulted()
            {
                self.wgpu = None;
                self.wgpu_init_reason = Some("webgpu-device-faulted".to_string());
            }

            let fallback_reason: Option<String>;
            if backend_mode == 2 {
                fallback_reason = Some("forced-cpu".to_string());
            } else if let Some(ref mut st) = self.wgpu {
                if let Some(reason) =
                    page_requires_cpu_fallback(page, st.renderer.max_texture_dimension_2d())
                {
                    fallback_reason = Some(reason.to_string());
                } else {
                    st.configure_if_needed(width_px, height_px, false);
                    let frame_opt = match st.surface.get_current_texture() {
                        wgpu::CurrentSurfaceTexture::Success(tex)
                        | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => Some(tex),
                        wgpu::CurrentSurfaceTexture::Lost
                        | wgpu::CurrentSurfaceTexture::Outdated => {
                            st.configure_if_needed(width_px, height_px, true);
                            match st.surface.get_current_texture() {
                                wgpu::CurrentSurfaceTexture::Success(tex)
                                | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => Some(tex),
                                _ => None,
                            }
                        }
                        _ => None,
                    };

                    if let Some(frame) = frame_opt {
                        match st.renderer.render_page_to_surface_texture(
                            page,
                            snap,
                            &frame.texture,
                            st.surface_format,
                        ) {
                            Ok(stats) if !st.renderer.is_faulted() => {
                                st.renderer.queue().present(frame);
                                return Ok(RenderOutcome {
                                    used_webgpu: true,
                                    shader_f16: st.renderer.uses_shader_f16(),
                                    width_px,
                                    height_px,
                                    total_instances: stats.total_instances,
                                    hw_instanced_draws: stats.hw_instanced_draws,
                                    compute_resolve_dispatches: stats.compute_resolve_dispatches,
                                    clip_mask_passes: stats.clip_mask_passes,
                                    slug_atlas_hits,
                                    slug_atlas_misses,
                                    missing_std14_mask,
                                    fallback_reason: None,
                                    rgba_bytes: None,
                                });
                            }
                            Ok(_) => {
                                self.wgpu = None;
                                self.wgpu_init_reason = Some("webgpu-device-faulted".to_string());
                                fallback_reason = Some("webgpu-device-faulted".to_string());
                            }
                            Err(e) => {
                                fallback_reason = Some(format!("webgpu-render-error: {e}"));
                            }
                        }
                    } else {
                        fallback_reason = Some("webgpu-surface-unavailable".to_string());
                    }
                }
            } else {
                fallback_reason = self
                    .wgpu_init_reason
                    .clone()
                    .or_else(|| Some("webgpu-unavailable".to_string()));
            }

            // Analytical CPU WASM (+simd128) fallback path (100% PDF 1.7/2.0 parity).
            let byte_len = (width_px as usize)
                .checked_mul(height_px as usize)
                .and_then(|px| px.checked_mul(4))
                .ok_or_else(|| JsValue::from_str("page pixel buffer overflow"))?;
            if self.rgba_scratch.len() < byte_len {
                self.rgba_scratch.resize(byte_len, 0);
            }
            let out_slice = &mut self.rgba_scratch[..byte_len];
            pedefeitor_transduce::render_transduced_page_cpu(page, snap, out_slice);

            let clamped = js_sys::Uint8ClampedArray::new_with_length(byte_len as u32);
            clamped.copy_from(out_slice);

            Ok(RenderOutcome {
                used_webgpu: false,
                shader_f16: false,
                width_px,
                height_px,
                total_instances,
                hw_instanced_draws: 0,
                compute_resolve_dispatches: 0,
                clip_mask_passes: 0,
                slug_atlas_hits,
                slug_atlas_misses,
                missing_std14_mask,
                fallback_reason,
                rgba_bytes: Some(clamped),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_red_rect_pdf() -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"%PDF-1.7\n");
        let mut offs = Vec::new();
        let stream = b"1 0 0 rg 10 10 40 40 re f\n";
        let objs: Vec<Vec<u8>> = vec![
            b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n".to_vec(),
            b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n".to_vec(),
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 72 72] /Contents 4 0 R >>\nendobj\n".to_vec(),
            format!(
                "4 0 obj\n<< /Length {} >>\nstream\n{}endstream\nendobj\n",
                stream.len(),
                std::str::from_utf8(stream).unwrap()
            )
            .into_bytes(),
        ];
        for obj in &objs {
            offs.push(out.len());
            out.extend_from_slice(obj);
        }
        let xref_off = out.len();
        out.extend_from_slice(
            format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes(),
        );
        for off in offs {
            out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_off}\n%%EOF\n",
                objs.len() + 1
            )
            .as_bytes(),
        );
        out
    }

    #[test]
    fn wasm_abi_renders_page_zero_copy() {
        let pdf = minimal_red_rect_pdf();
        assert_eq!(pedefeitor_abi_version(), 3);
        let pages = unsafe { get_page_count(pdf.as_ptr(), pdf.len()) };
        assert_eq!(pages, 1);

        let (mut w, mut h) = (0u32, 0u32);
        let rc = unsafe { get_page_dimensions(pdf.as_ptr(), pdf.len(), 0, 72.0, &mut w, &mut h) };
        assert_eq!(rc, 0);
        assert_eq!((w, h), (72, 72));

        let byte_len = (w as usize) * (h as usize) * 4;
        let out_ptr = alloc_buf(byte_len);
        assert!(!out_ptr.is_null());

        let written = unsafe { render_page_rgba(pdf.as_ptr(), pdf.len(), 0, 72.0, out_ptr) };
        assert_eq!(written, byte_len as i32);

        let rgba = unsafe { slice::from_raw_parts(out_ptr, byte_len) };
        // Center pixel (30, 42) must be red (255, 0, 0, 255)
        let center = ((42 * 72 + 30) * 4) as usize;
        assert_eq!(&rgba[center..center + 4], &[255, 0, 0, 255]);
        // Corner pixel (2, 2) must be white (255, 255, 255, 255)
        let corner = ((2 * 72 + 2) * 4) as usize;
        assert_eq!(&rgba[corner..corner + 4], &[255, 255, 255, 255]);

        // Error checks: null pointers, out-of-range page, too-small buffer
        assert_eq!(
            unsafe { render_page_rgba(std::ptr::null(), 0, 0, 72.0, out_ptr) },
            err_code::INVALID_ARG
        );
        assert_eq!(
            unsafe { render_page_rgba(pdf.as_ptr(), pdf.len(), 5, 72.0, out_ptr) },
            err_code::PAGE_OUT_OF_RANGE
        );
        assert_eq!(
            unsafe { render_page_rgba_checked(pdf.as_ptr(), pdf.len(), 0, 72.0, out_ptr, 16) },
            err_code::BUFFER_TOO_SMALL
        );

        let out_ptr2 = alloc_buf(byte_len);
        assert!(!out_ptr2.is_null());
        let written2 =
            unsafe { render_page_to_rgba_slice(pdf.as_ptr(), pdf.len(), 0, 72.0, out_ptr2) };
        assert_eq!(written2, byte_len as i32);
        let rgba2 = unsafe { slice::from_raw_parts(out_ptr2, byte_len) };
        assert_eq!(rgba, rgba2);
        unsafe { free_buf(out_ptr2, byte_len) };

        unsafe { free_buf(out_ptr, byte_len) };
    }

    #[test]
    fn cpu_fallback_predicate_detects_gpu_limits_and_sidecars() {
        let mut page = TransducedPage::new(512, 512);
        assert_eq!(page_requires_cpu_fallback(&page, 8192), None);
        assert_eq!(
            page_requires_cpu_fallback(&page, 256),
            Some("exceeds-gpu-texture-limit")
        );

        // Sidecar features now execute natively on WebGPU with 1:1 CPU parity!
        page.has_smask = true;
        assert_eq!(page_requires_cpu_fallback(&page, 8192), None);
        page.clip_shapes_f32
            .push(pedefeitor_transduce::scene::ClipShapeF32 {
                min_x: 0.0,
                min_y: 0.0,
                max_x: 10.0,
                max_y: 10.0,
                seg_start: 0,
                seg_len: 0,
            });
        assert_eq!(page_requires_cpu_fallback(&page, 8192), None);

        // Viewport-cropped renders check output viewport size rather than base page size.
        page.viewport.set_viewport_size(128, 128);
        assert_eq!(page_requires_cpu_fallback(&page, 256), None);

        // Base DPI selection keeps transduced scenes <= 2048 px on longest side.
        assert_eq!(choose_viewport_base_dpi(612.0, 792.0, 1920.0), 144.0);
        assert_eq!(choose_viewport_base_dpi(612.0, 792.0, 96.0), 96.0);
        let cad_dpi = choose_viewport_base_dpi(3600.0, 2400.0, 720.0);
        assert!((3600.0 * cad_dpi / 72.0) <= 2048.1);

        // C-ABI Standard 14 font registration argument validation
        assert_eq!(
            unsafe { register_std14_font(99, [1u8].as_ptr(), 1, 0) },
            err_code::INVALID_ARG
        );
        assert_eq!(
            unsafe { register_std14_font(0, std::ptr::null(), 0, 0) },
            err_code::INVALID_ARG
        );
        let _ = take_missing_std14_mask();
    }

    #[test]
    fn analytical_viewport_crop_at_10x_matches_exact_coordinates() {
        let pdf = minimal_red_rect_pdf();
        let dec = CodecStreamDecompressor;
        let doc = PdfDocument::open_with_decompressor(&pdf, RenderLimits::default(), &dec).unwrap();
        let atlas = BandCurveAtlas::new();

        // Transduce once at base DPI (144 DPI = 2x), then evaluate a 10x (720 DPI) viewport crop!
        // Red rect is PDF [10..50, 10..50] in a 72x72 pt page (y-down: [10..50, 22..62] pt).
        // At 720 DPI (10 px/pt), the red rect spans x=[100..500], y=[220..620] in full-page space.
        let target_dpi = 720.0f32;
        let base_dpi = choose_viewport_base_dpi(72.0, 72.0, target_dpi);
        let mut page = transduce_page(&doc, 0, base_dpi, &atlas).unwrap();
        let scale = target_dpi / base_dpi;

        // Crop around top-left corner of the red rect: full-page [90..130, 210..250] (40x40 px).
        let (crop_x, crop_y, vp_w, vp_h) = (90.0f32, 210.0f32, 40u32, 40u32);
        page.viewport.set_viewport_size(vp_w, vp_h);
        page.viewport.set_zoom_pan(scale, scale, -crop_x, -crop_y);

        let snap = atlas.snapshot();
        let mut rgba = vec![0u8; (vp_w as usize) * (vp_h as usize) * 4];
        pedefeitor_transduce::render_transduced_page_cpu(&page, &snap, &mut rgba);

        // Local (5, 5) -> full-page (95, 215): outside red rect -> pure white!
        let out_off = ((5 * vp_w + 5) * 4) as usize;
        assert_eq!(&rgba[out_off..out_off + 4], &[255, 255, 255, 255]);
        // Local (20, 20) -> full-page (110, 230): inside red rect -> pure red!
        let in_off = ((20 * vp_w + 20) * 4) as usize;
        assert_eq!(&rgba[in_off..in_off + 4], &[255, 0, 0, 255]);
    }
}
