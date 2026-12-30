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
use pedefeitor_glyph::BandCurveAtlas;
use pedefeitor_parse::PdfDocument;
use pedefeitor_transduce::{
    CodecStreamDecompressor, eval_transduced_page_rgba, page_pixel_dimensions, transduce_page,
};

/// Stable ABI version for host bindings (v3: Zero-IR Slug + Analytical WebGPU Canvas ABI).
#[unsafe(no_mangle)]
pub extern "C" fn pedefeitor_abi_version() -> u32 {
    3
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
}
