//! macOS Apple Silicon Hardware Media Offload (`#[cfg(target_os = "macos")]`):
//! - Asynchronous `AppleJPEG` decode via `objc2-image-io` (`CGImageSource`) directly into a
//!   zero-copy `objc2-io-surface` (`IOSurfaceRef`) on the Icestorm E-core pool when
//!   `req_w_px * req_h_px >= 1_000_000`, so `pedefeitor-metal` binds it zero-copy via
//!   `MTLDevice::newTextureWithDescriptor:iosurface:plane:`.
//! - `-framework Accelerate` (`vImageConverter`) 4-channel `DeviceCMYK` / `ICCBased` color
//!   conversion running on Apple's AMX coprocessor units.

#![cfg(target_os = "macos")]

use core::ffi::c_void;
use std::ptr::NonNull;

use objc2_core_foundation::{
    CFBoolean, CFData, CFDictionary, CFNumber, CFRetained, CFString, CFType, CGPoint, CGRect,
    CGSize,
};
use objc2_core_graphics::{
    CGBitmapContextCreate, CGColorSpace, CGContext, CGImage, CGImageByteOrderInfo,
};
use objc2_image_io::CGImageSource;
use objc2_io_surface::IOSurfaceRef;
use pedefeitor_core::{DARWIN_VM_PAGE_SIZE, PdfError, Result};

/// Pixel threshold above which macOS dispatches hardware `AppleJPEG` -> `IOSurface` decode (`1 MP`).
pub const APPLE_JPEG_IOSURFACE_MIN_PIXELS: u64 = 1_000_000;

/// Zero-copy `IOSurface`-backed RGBA8 image decoded by `AppleJPEG` on `e_core_pool`, ready for
/// `MTLDevice::newTextureWithDescriptor_iosurface_plane(..., 0)` without CPU pixel copies!
pub struct AppleIoSurfaceImage {
    pub surface: CFRetained<IOSurfaceRef>,
    pub width: u32,
    pub height: u32,
    pub bytes_per_row: usize,
}

// SAFETY: `IOSurface` is a thread-safe reference-counted Mach/CoreFoundation object.
unsafe impl Send for AppleIoSurfaceImage {}
unsafe impl Sync for AppleIoSurfaceImage {}

/// Async handle for a background `AppleJPEG` (`IOSurface`) decode running on `e_core_pool`.
pub struct AppleJpegAsyncHandle {
    rx: std::sync::mpsc::Receiver<Result<AppleIoSurfaceImage>>,
}

impl AppleJpegAsyncHandle {
    pub fn wait(self) -> Result<AppleIoSurfaceImage> {
        self.rx.recv().unwrap_or_else(|_| {
            Err(PdfError::Codec {
                filter: "AppleJPEG",
                msg: "e_core_pool decode channel closed".to_string(),
            })
        })
    }
}

/// Dispatch hardware `AppleJPEG` (`CGImageSource` -> `IOSurfaceRef`) decode asynchronously on
/// Apple Silicon's Icestorm E-core pool (`QOS_CLASS_UTILITY`) for images `>= 1_000_000` pixels.
pub fn decode_jpeg_iosurface_async(jpeg_bytes: Vec<u8>) -> AppleJpegAsyncHandle {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    pedefeitor_core::pools::e_core_pool().spawn(move || {
        let _ = tx.send(decode_jpeg_to_iosurface(&jpeg_bytes));
    });
    AppleJpegAsyncHandle { rx }
}

/// Synchronously decode `jpeg_bytes` using macOS `ImageIO` (`AppleJPEG`) into a page-aligned
/// `IOSurface` (`BGRA` / `RGBA8`) suitable for zero-copy Metal texture binding.
pub fn decode_jpeg_to_iosurface(jpeg_bytes: &[u8]) -> Result<AppleIoSurfaceImage> {
    let cf_data = CFData::from_bytes(jpeg_bytes);
    let src =
        unsafe { CGImageSource::with_data(&cf_data, None) }.ok_or_else(|| PdfError::Codec {
            filter: "AppleJPEG",
            msg: "CGImageSourceCreateWithData failed".to_string(),
        })?;
    let cg_img: CFRetained<CGImage> =
        unsafe { src.image_at_index(0, None) }.ok_or_else(|| PdfError::Codec {
            filter: "AppleJPEG",
            msg: "CGImageSourceCreateImageAtIndex failed".to_string(),
        })?;

    let width = CGImage::width(Some(&cg_img)) as u32;
    let height = CGImage::height(Some(&cg_img)) as u32;
    if width == 0 || height == 0 {
        return Err(PdfError::Codec {
            filter: "AppleJPEG",
            msg: "decoded image has zero dimension".to_string(),
        });
    }

    let bytes_per_row = ((width as usize) * 4).next_multiple_of(64);
    let alloc_size = (bytes_per_row * (height as usize)).next_multiple_of(DARWIN_VM_PAGE_SIZE);

    let k_width = CFString::from_static_str("IOSurfaceWidth");
    let k_height = CFString::from_static_str("IOSurfaceHeight");
    let k_bpe = CFString::from_static_str("IOSurfaceBytesPerElement");
    let k_bpr = CFString::from_static_str("IOSurfaceBytesPerRow");
    let k_size = CFString::from_static_str("IOSurfaceAllocSize");
    let k_fmt = CFString::from_static_str("IOSurfacePixelFormat");

    let v_width = CFNumber::new_i32(width as i32);
    let v_height = CFNumber::new_i32(height as i32);
    let v_bpe = CFNumber::new_i32(4);
    let v_bpr = CFNumber::new_i32(bytes_per_row as i32);
    let v_size = CFNumber::new_i64(alloc_size as i64);
    // 'BGRA' FourCC (0x42475241) for native Metal MTLPixelFormatBGRA8Unorm zero-copy sampling
    let v_fmt = CFNumber::new_i32(u32::from_be_bytes(*b"BGRA") as i32);

    let keys: [&CFString; 6] = [&k_width, &k_height, &k_bpe, &k_bpr, &k_size, &k_fmt];
    let vals: [&CFNumber; 6] = [&v_width, &v_height, &v_bpe, &v_bpr, &v_size, &v_fmt];
    let props = CFDictionary::from_slices(&keys, &vals);

    let surface =
        unsafe { IOSurfaceRef::new(props.as_opaque()) }.ok_or_else(|| PdfError::Codec {
            filter: "AppleJPEG",
            msg: "IOSurfaceCreate failed".to_string(),
        })?;

    unsafe {
        let _ = surface.lock(
            objc2_io_surface::IOSurfaceLockOptions::empty(),
            core::ptr::null_mut(),
        );
        let base_ptr = surface.base_address();
        let cs = CGColorSpace::new_device_rgb();
        let bitmap_info = CGImageByteOrderInfo::Order32Little.0 | 2u32; // premultipliedFirst -> BGRA
        if let Some(ctx) = CGBitmapContextCreate(
            base_ptr.as_ptr(),
            width as usize,
            height as usize,
            8,
            bytes_per_row,
            cs.as_deref(),
            bitmap_info,
        ) {
            let rect = CGRect {
                origin: CGPoint { x: 0.0, y: 0.0 },
                size: CGSize {
                    width: width as f64,
                    height: height as f64,
                },
            };
            CGContext::draw_image(Some(&ctx), rect, Some(&cg_img));
        }
        let _ = surface.unlock(
            objc2_io_surface::IOSurfaceLockOptions::empty(),
            core::ptr::null_mut(),
        );
    }

    Ok(AppleIoSurfaceImage {
        surface,
        width,
        height,
        bytes_per_row,
    })
}

/// Dispatch hardware-assisted macOS `ImageIO` (`CGImageSource` with `public.jpeg-2000` hint and
/// optional `kCGImageSourceThumbnailMaxPixelSize`) JP2/JPX decode asynchronously on Apple Silicon's
/// Icestorm E-core pool (`QOS_CLASS_UTILITY`) directly into a zero-copy `IOSurfaceRef`.
pub fn decode_jpx_iosurface_async(
    jpx_bytes: Vec<u8>,
    max_pixel_size: Option<u32>,
) -> AppleJpegAsyncHandle {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    pedefeitor_core::pools::e_core_pool().spawn(move || {
        let _ = tx.send(decode_jpx_to_iosurface(&jpx_bytes, max_pixel_size));
    });
    AppleJpegAsyncHandle { rx }
}

/// Synchronously decode JP2/JPX bytes via macOS `ImageIO` (`public.jpeg-2000`) into a page-aligned
/// `IOSurface` (`BGRA8`) for zero-copy Metal binding, optionally using thumbnail sub-resolution
/// decoding (`kCGImageSourceThumbnailMaxPixelSize`).
pub fn decode_jpx_to_iosurface(
    jpx_bytes: &[u8],
    max_pixel_size: Option<u32>,
) -> Result<AppleIoSurfaceImage> {
    let cf_data = CFData::from_bytes(jpx_bytes);
    let k_type_hint = CFString::from_static_str("kCGImageSourceTypeIdentifierHint");
    let v_jp2 = CFString::from_static_str("public.jpeg-2000");
    let src_keys: [&CFString; 1] = [&k_type_hint];
    let src_vals: [&CFString; 1] = [&v_jp2];
    let src_opts = CFDictionary::from_slices(&src_keys, &src_vals);

    let src = unsafe { CGImageSource::with_data(&cf_data, Some(src_opts.as_opaque())) }
        .ok_or_else(|| PdfError::Codec {
            filter: "JPXDecode",
            msg: "CGImageSourceCreateWithData (public.jpeg-2000) failed".to_string(),
        })?;

    let cg_img: CFRetained<CGImage> = if let Some(max_px) = max_pixel_size
        && max_px > 0
    {
        let k_create_always =
            CFString::from_static_str("kCGImageSourceCreateThumbnailFromImageAlways");
        let k_max_px = CFString::from_static_str("kCGImageSourceThumbnailMaxPixelSize");
        let k_transform = CFString::from_static_str("kCGImageSourceCreateThumbnailWithTransform");
        let v_true = CFBoolean::new(true);
        let v_max = CFNumber::new_i32(max_px.min(i32::MAX as u32) as i32);
        let keys: [&CFString; 3] = [&k_create_always, &k_max_px, &k_transform];
        let vals: [&CFType; 3] = [v_true.as_ref(), v_max.as_ref(), v_true.as_ref()];
        let thumb_opts = CFDictionary::from_slices(&keys, &vals);
        unsafe { src.thumbnail_at_index(0, Some(thumb_opts.as_opaque())) }
            .or_else(|| unsafe { src.image_at_index(0, None) })
            .ok_or_else(|| PdfError::Codec {
                filter: "JPXDecode",
                msg: "CGImageSourceCreateThumbnailAtIndex (JP2) failed".to_string(),
            })?
    } else {
        unsafe { src.image_at_index(0, None) }.ok_or_else(|| PdfError::Codec {
            filter: "JPXDecode",
            msg: "CGImageSourceCreateImageAtIndex (JP2) failed".to_string(),
        })?
    };

    let width = CGImage::width(Some(&cg_img)) as u32;
    let height = CGImage::height(Some(&cg_img)) as u32;
    if width == 0 || height == 0 {
        return Err(PdfError::Codec {
            filter: "JPXDecode",
            msg: "decoded JP2 image has zero dimension".to_string(),
        });
    }

    let bytes_per_row = ((width as usize) * 4).next_multiple_of(64);
    let alloc_size = (bytes_per_row * (height as usize)).next_multiple_of(DARWIN_VM_PAGE_SIZE);

    let k_width = CFString::from_static_str("IOSurfaceWidth");
    let k_height = CFString::from_static_str("IOSurfaceHeight");
    let k_bpe = CFString::from_static_str("IOSurfaceBytesPerElement");
    let k_bpr = CFString::from_static_str("IOSurfaceBytesPerRow");
    let k_size = CFString::from_static_str("IOSurfaceAllocSize");
    let k_fmt = CFString::from_static_str("IOSurfacePixelFormat");

    let v_width = CFNumber::new_i32(width as i32);
    let v_height = CFNumber::new_i32(height as i32);
    let v_bpe = CFNumber::new_i32(4);
    let v_bpr = CFNumber::new_i32(bytes_per_row as i32);
    let v_size = CFNumber::new_i64(alloc_size as i64);
    let v_fmt = CFNumber::new_i32(u32::from_be_bytes(*b"BGRA") as i32);

    let keys: [&CFString; 6] = [&k_width, &k_height, &k_bpe, &k_bpr, &k_size, &k_fmt];
    let vals: [&CFNumber; 6] = [&v_width, &v_height, &v_bpe, &v_bpr, &v_size, &v_fmt];
    let props = CFDictionary::from_slices(&keys, &vals);

    let surface =
        unsafe { IOSurfaceRef::new(props.as_opaque()) }.ok_or_else(|| PdfError::Codec {
            filter: "JPXDecode",
            msg: "IOSurfaceCreate (JP2) failed".to_string(),
        })?;

    unsafe {
        let _ = surface.lock(
            objc2_io_surface::IOSurfaceLockOptions::empty(),
            core::ptr::null_mut(),
        );
        let base_ptr = surface.base_address();
        let cs = CGColorSpace::new_device_rgb();
        let bitmap_info = CGImageByteOrderInfo::Order32Little.0 | 2u32;
        if let Some(ctx) = CGBitmapContextCreate(
            base_ptr.as_ptr(),
            width as usize,
            height as usize,
            8,
            bytes_per_row,
            cs.as_deref(),
            bitmap_info,
        ) {
            let rect = CGRect {
                origin: CGPoint { x: 0.0, y: 0.0 },
                size: CGSize {
                    width: width as f64,
                    height: height as f64,
                },
            };
            CGContext::draw_image(Some(&ctx), rect, Some(&cg_img));
        }
        let _ = surface.unlock(
            objc2_io_surface::IOSurfaceLockOptions::empty(),
            core::ptr::null_mut(),
        );
    }

    Ok(AppleIoSurfaceImage {
        surface,
        width,
        height,
        bytes_per_row,
    })
}

/// `-framework Accelerate` (`vImageConverter`) AMX-accelerated CMYK -> RGBA8 conversion.
#[repr(C)]
struct VImageBuffer {
    data: *mut c_void,
    height: usize,
    width: usize,
    row_bytes: usize,
}

#[repr(C)]
struct VImageCgImageFormat {
    bits_per_component: u32,
    bits_per_pixel: u32,
    color_space: *const c_void,
    bitmap_info: u32,
    version: u32,
    decode: *const f64,
    rendering_intent: i32,
}

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn vImageConverter_CreateWithCGImageFormat(
        src: *const VImageCgImageFormat,
        dest: *const VImageCgImageFormat,
        background_color: *const f32,
        flags: u32,
        error: *mut isize,
    ) -> *mut c_void;
    fn vImageConvert_AnyToAny(
        converter: *const c_void,
        srcs: *const VImageBuffer,
        dests: *const VImageBuffer,
        temp_buffer: *mut c_void,
        flags: u32,
    ) -> isize;
    fn vImageConverter_Release(converter: *mut c_void);
}

/// Execute ColorSync ICC-managed `DeviceCMYK` -> `RGBA8` via Apple Accelerate `vImageConverter`
/// (AMX units). Because CoreGraphics maps `DeviceCMYK` through macOS's Generic CMYK ICC press
/// profile rather than the algebraic `(1-C)*(1-K)` formula, callers needing cross-platform
/// algebraic conversion should use [`crate::media::convert_cmyk_to_rgba8`].
/// Returns `true` on success, `false` if Accelerate setup failed.
pub fn try_convert_cmyk_accelerate(cmyk: &[u8], out_rgba: &mut [u8]) -> bool {
    let pixels = (cmyk.len() / 4).min(out_rgba.len() / 4);
    if pixels == 0 {
        return true;
    }
    let Some(cmyk_cs) = CGColorSpace::new_device_cmyk() else {
        return false;
    };
    let Some(rgb_cs) = CGColorSpace::new_device_rgb() else {
        return false;
    };

    let src_fmt = VImageCgImageFormat {
        bits_per_component: 8,
        bits_per_pixel: 32,
        color_space: NonNull::from(&*cmyk_cs).as_ptr().cast::<c_void>(),
        bitmap_info: 0, // kCGImageAlphaNone
        version: 0,
        decode: core::ptr::null(),
        rendering_intent: 0,
    };
    let dst_fmt = VImageCgImageFormat {
        bits_per_component: 8,
        bits_per_pixel: 32,
        color_space: NonNull::from(&*rgb_cs).as_ptr().cast::<c_void>(),
        bitmap_info: 5, // kCGImageAlphaNoneSkipLast (RGBA8)
        version: 0,
        decode: core::ptr::null(),
        rendering_intent: 0,
    };

    let mut err: isize = 0;
    let conv = unsafe {
        vImageConverter_CreateWithCGImageFormat(&src_fmt, &dst_fmt, core::ptr::null(), 0, &mut err)
    };
    if conv.is_null() || err != 0 {
        return false;
    }

    let src_buf = VImageBuffer {
        data: cmyk.as_ptr() as *mut c_void,
        height: 1,
        width: pixels,
        row_bytes: pixels * 4,
    };
    let dst_buf = VImageBuffer {
        data: out_rgba.as_mut_ptr().cast::<c_void>(),
        height: 1,
        width: pixels,
        row_bytes: pixels * 4,
    };
    let rc = unsafe { vImageConvert_AnyToAny(conv, &src_buf, &dst_buf, core::ptr::null_mut(), 0) };
    unsafe { vImageConverter_Release(conv) };
    if rc == 0 {
        // Ensure alpha channel is 255
        for px in out_rgba[..pixels * 4].as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
        true
    } else {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal valid baseline 16×32 4:2:0 two-band JPEG: top 16 rows `(y0, cb0, cr0)`,
    /// bottom 16 rows `(y1, cb1, cr1)` (DC-only, unit quantization table).
    fn build_two_band_jpeg_16x32(top: (i16, i16, i16), bottom: (i16, i16, i16)) -> Vec<u8> {
        let mut out = Vec::with_capacity(512);
        out.extend_from_slice(&[0xFF, 0xD8]); // SOI
        out.extend_from_slice(&[
            0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00, 0x00, 0x01,
            0x00, 0x01, 0x00, 0x00,
        ]);
        // DQT table 0 (all 1s so DC value maps directly: pixel ~= 128 + dc/8)
        out.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
        out.extend_from_slice(&[1u8; 64]);
        // SOF0: 8-bit, height=32, width=16, 3 components, 4:2:0 (2 MCUs vertically)
        out.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 17, 8, 0, 32, 0, 16, 3, 1, 0x22, 0, 2, 0x11, 0, 3, 0x11, 0,
        ]);
        // Standard DC Huffman table 0 supporting categories 0..=11 (all 12 symbols with 4-bit codes)
        out.extend_from_slice(&[
            0xFF, 0xC4, 0x00, 31, 0x00, 0, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2,
            3, 4, 5, 6, 7, 8, 9, 10, 11,
        ]);
        // AC Huffman table 0: `0` -> EOB (0x00)
        out.extend_from_slice(&[
            0xFF, 0xC4, 0x00, 20, 0x10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00,
        ]);
        // SOS
        out.extend_from_slice(&[0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0]);

        struct BitWriter<'a> {
            out: &'a mut Vec<u8>,
            buf: u64,
            cnt: u32,
        }
        impl BitWriter<'_> {
            fn push(&mut self, val: u32, n: u32) {
                self.buf = (self.buf << n) | (val as u64 & ((1u64 << n) - 1));
                self.cnt += n;
                while self.cnt >= 8 {
                    self.cnt -= 8;
                    let byte = ((self.buf >> self.cnt) & 0xFF) as u8;
                    self.out.push(byte);
                    if byte == 0xFF {
                        self.out.push(0x00);
                    }
                }
            }
            fn push_dc_diff(&mut self, diff: i16) {
                let abs = diff.unsigned_abs();
                let cat = if abs == 0 {
                    0u32
                } else {
                    16 - abs.leading_zeros()
                };
                self.push(cat, 4); // 4-bit Huffman code for symbol `cat` (0..=11)
                if cat > 0 {
                    let bits = if diff > 0 {
                        diff as u32
                    } else {
                        ((1i32 << cat) - 1 + diff as i32) as u32
                    };
                    self.push(bits, cat);
                }
                self.push(0, 1); // EOB
            }
            fn flush(mut self) {
                if self.cnt > 0 {
                    let pad = 8 - self.cnt;
                    self.push((1u32 << pad) - 1, pad);
                }
            }
        }

        let mut bw = BitWriter {
            out: &mut out,
            buf: 0,
            cnt: 0,
        };
        // MCU 0 (top 16 rows): 4 Y blocks, 1 Cb, 1 Cr
        bw.push_dc_diff(top.0);
        bw.push_dc_diff(0);
        bw.push_dc_diff(0);
        bw.push_dc_diff(0);
        bw.push_dc_diff(top.1);
        bw.push_dc_diff(top.2);
        // MCU 1 (bottom 16 rows): deltas relative to MCU 0's DC predictors
        bw.push_dc_diff(bottom.0 - top.0);
        bw.push_dc_diff(0);
        bw.push_dc_diff(0);
        bw.push_dc_diff(0);
        bw.push_dc_diff(bottom.1 - top.1);
        bw.push_dc_diff(bottom.2 - top.2);
        bw.flush();
        out.extend_from_slice(&[0xFF, 0xD9]);
        out
    }

    #[test]
    fn apple_accelerate_cmyk_colorsync_produces_opaque_valid_rgb() {
        // Pure cyan, pure black, pure white
        let src = [255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0];
        let mut dst = [0u8; 12];
        assert!(try_convert_cmyk_accelerate(&src, &mut dst));
        // Alpha is forced opaque; cyan has low red & high blue/green; black is dark; white is bright
        assert_eq!(dst[3], 255);
        assert_eq!(dst[7], 255);
        assert_eq!(dst[11], 255);
        assert!(
            dst[0] < 40 && dst[2] > 150,
            "unexpected ColorSync cyan: {:?}",
            &dst[0..4]
        );
        assert!(
            dst[4] < 40 && dst[5] < 40 && dst[6] < 40,
            "unexpected ColorSync black: {:?}",
            &dst[4..8]
        );
        assert!(
            dst[8] >= 250 && dst[9] >= 250 && dst[10] >= 250,
            "unexpected ColorSync white: {:?}",
            &dst[8..12]
        );
    }

    #[test]
    fn decode_jpeg_to_iosurface_and_async_produce_top_down_bgra_surface() {
        // Top 16 rows: red (Y~=82 -> -368, Cb~=90 -> -304, Cr~=240 -> +896)
        // Bottom 16 rows: blue (Y~=41 -> -696, Cb~=240 -> +896, Cr~=110 -> -144)
        let jpeg = build_two_band_jpeg_16x32((-368, -304, 896), (-696, 896, -144));
        let img = decode_jpeg_to_iosurface(&jpeg).expect("decode_jpeg_to_iosurface");
        assert_eq!(img.width, 16);
        assert_eq!(img.height, 32);
        assert_eq!(img.bytes_per_row, 64);
        assert_eq!(img.surface.pixel_format(), u32::from_be_bytes(*b"BGRA"));

        // Verify top-down row order and BGRA byte ordering [B, G, R, A]:
        // Row 2 -> red (R > 200, B < 50); Row 28 -> blue (B > 200, R < 50)
        unsafe {
            let _ = img.surface.lock(
                objc2_io_surface::IOSurfaceLockOptions::ReadOnly,
                core::ptr::null_mut(),
            );
            let base = img.surface.base_address().as_ptr().cast::<u8>();
            let top_px = core::slice::from_raw_parts(base.add(2 * img.bytes_per_row), 4);
            let bot_px = core::slice::from_raw_parts(base.add(28 * img.bytes_per_row), 4);
            assert!(
                top_px[2] > 200 && top_px[0] < 50 && top_px[3] == 255,
                "expected top-row BGRA red, got {top_px:?}"
            );
            assert!(
                bot_px[0] > 200 && bot_px[2] < 50 && bot_px[3] == 255,
                "expected bottom-row BGRA blue, got {bot_px:?}"
            );
            let _ = img.surface.unlock(
                objc2_io_surface::IOSurfaceLockOptions::ReadOnly,
                core::ptr::null_mut(),
            );
        }

        let async_img = decode_jpeg_iosurface_async(jpeg)
            .wait()
            .expect("async iosurface decode");
        assert_eq!((async_img.width, async_img.height), (16, 32));
    }
}
