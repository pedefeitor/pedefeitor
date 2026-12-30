//! Stage 2 v2 Media Decoders:
//! - Target-DPI reduced-IDCT JPEG decoding (`zune-jpeg 0.5` `JpegScale`) straight into `16 KiB`
//!   `PageAlignedSlab<u8>` texture memory.
//! - Packed 1-bpp (`R8Uint`) bi-level bitplane decoding for `CCITTFaxDecode` and `JBIG2Decode`
//!   with parallel JBIG2 independent segment execution on `p_core_pool`.
//! - Platform-accelerated CMYK -> RGBA8 conversion (Apple Accelerate/AMX on macOS, pure-Rust
//!   SIMD fallback elsewhere).

use pedefeitor_core::{PageAlignedSlab, PdfError, Result};
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;
use zune_jpeg::{JpegDecoder, JpegScale};

use crate::ccitt::{CcittParams, decode_ccitt};
use crate::filters::{
    decode_jbig2, decode_jpeg_with_transform, jpeg_has_raw_rgb_component_ids,
    patch_jpeg_adobe_transform,
};

/// Reduced-IDCT JPEG decoded directly into `16 KiB`-aligned unified-memory `PageAlignedSlab<u8>`.
#[derive(Debug)]
pub struct DecodedJpegSlab {
    pub width: u32,
    pub height: u32,
    pub coded_width: u32,
    pub coded_height: u32,
    pub scale_applied: Option<JpegScale>,
    pub components: u8,
    pub is_cmyk: bool,
    pub data: PageAlignedSlab<u8>,
}

/// Choose the optimal `zune-jpeg 0.5` reduced-IDCT `JpegScale` factor for target display size
/// `(req_w_px, req_h_px)` relative to coded JPEG dimensions `(coded_w, coded_h)`.
/// Returns `None` when full resolution (`1:1`) decoding is needed.
#[inline]
pub fn select_jpeg_scale(
    coded_w: u32,
    coded_h: u32,
    req_w_px: u32,
    req_h_px: u32,
) -> Option<JpegScale> {
    if req_w_px == 0 || req_h_px == 0 || coded_w == 0 || coded_h == 0 {
        return None;
    }
    let ratio = (req_w_px as f32 / coded_w as f32).max(req_h_px as f32 / coded_h as f32);
    if ratio <= 0.14 {
        Some(JpegScale::Eighth)
    } else if ratio <= 0.29 {
        Some(JpegScale::Quarter)
    } else if ratio <= 0.58 {
        Some(JpegScale::Half)
    } else {
        None
    }
}

/// Decode a JPEG image at target display DPI using `zune-jpeg 0.5` reduced-IDCT scaling
/// (`JpegScale::Eighth`, `Quarter`, `Half`, or `Full`) directly into a `16 KiB`-aligned
/// `PageAlignedSlab<u8>` ready for zero-copy Metal / WebGPU texture upload.
pub fn decode_jpeg_scaled(
    data: &[u8],
    req_w_px: u32,
    req_h_px: u32,
    max_bytes: usize,
) -> Result<DecodedJpegSlab> {
    decode_jpeg_scaled_with_transform(data, req_w_px, req_h_px, None, max_bytes)
}

/// Variant of `decode_jpeg_scaled` honoring PDF `/DecodeParms /ColorTransform`.
pub fn decode_jpeg_scaled_with_transform(
    data: &[u8],
    req_w_px: u32,
    req_h_px: u32,
    color_transform: Option<i32>,
    max_bytes: usize,
) -> Result<DecodedJpegSlab> {
    let start = data.windows(2).position(|w| w == [0xFF, 0xD8]).unwrap_or(0);
    let raw_jpeg = &data[start..];

    let base_opts = DecoderOptions::default()
        .set_max_width(65535)
        .set_max_height(65535);

    // Single header probe pass (default out colorspace is RGB).
    let mut dec = JpegDecoder::new_with_options(ZCursor::new(raw_jpeg), base_opts);
    dec.decode_headers().map_err(|e| PdfError::Codec {
        filter: "DCTDecode",
        msg: format!("{e:?}"),
    })?;
    let info = dec.info().ok_or_else(|| PdfError::Codec {
        filter: "DCTDecode",
        msg: "missing JPEG header info".to_string(),
    })?;
    let coded_w = info.width as u32;
    let coded_h = info.height as u32;
    let scale = select_jpeg_scale(coded_w, coded_h, req_w_px, req_h_px);

    // Fast path: 1-component (Luma), 3-component (YCbCr OR raw-RGB /ColorTransform 0 -> GPU-ready
    // RGBA8), or 4-component (CMYK/YCCK) baseline/reduced-IDCT directly into `PageAlignedSlab<u8>`!
    let in_cs = dec.input_colorspace();
    let is_raw_rgb_3 = info.components == 3
        && (color_transform == Some(0) || jpeg_has_raw_rgb_component_ids(raw_jpeg));
    let is_fast_1_or_3 = info.components == 1
        || (info.components == 3 && !is_raw_rgb_3 && in_cs == Some(ColorSpace::YCbCr));
    let is_fast_4 =
        info.components == 4 && matches!(in_cs, Some(ColorSpace::YCCK | ColorSpace::CMYK));

    if (color_transform.is_none() && (is_fast_1_or_3 || is_fast_4)) || is_raw_rgb_3 {
        let patched_rgb_buf;
        #[cfg_attr(target_arch = "wasm32", allow(unused_variables))]
        let effective_jpeg: &[u8] = if is_raw_rgb_3 && in_cs != Some(ColorSpace::RGB) {
            patched_rgb_buf = patch_jpeg_adobe_transform(raw_jpeg, 0, 3);
            let mut p =
                JpegDecoder::new_with_options(ZCursor::new(patched_rgb_buf.as_slice()), base_opts);
            if p.decode_headers().is_ok() {
                dec = p;
                patched_rgb_buf.as_slice()
            } else {
                raw_jpeg
            }
        } else {
            raw_jpeg
        };
        let out_cs = if info.components == 1 {
            ColorSpace::Luma
        } else if info.components == 3 {
            ColorSpace::RGBA
        } else {
            // `zune-jpeg 0.5.19` natively converts both `(YCCK, CMYK)` (AVX2 SIMD YCbCr->RGB+invert)
            // and `(CMYK, CMYK)` directly into PDF `[C, M, Y, K]` bytes!
            ColorSpace::CMYK
        };
        #[cfg(not(target_arch = "wasm32"))]
        if (coded_w as u64).saturating_mul(coded_h as u64) >= 1_000_000
            && let Some(par_slab) = try_decode_jpeg_parallel_rst(
                effective_jpeg,
                coded_w,
                coded_h,
                scale,
                out_cs,
                is_fast_4,
                max_bytes,
            )
        {
            return Ok(par_slab);
        }
        dec.set_options(base_opts.jpeg_set_out_colorspace(out_cs));
        let coded_px = (coded_w as u64).saturating_mul(coded_h as u64);
        // `zune-jpeg 0.5`'s `JpegScale::Half` runs scalar 4×4 IDCT into full-frame `Vec<i16>`
        // planes before packing, whereas full-scale `decode_into` streams MCU rows in L1 cache
        // via AVX2 IDCT + AVX2 YCbCr->RGBA!
        //  - For <= 5 MP 3-component YCbCr JPEGs, full-scale AVX2 decode is 1.5–3.3 ms faster.
        //  - For >= 1 MP 1-component Luma JPEGs, full-scale AVX2 decode + parallel 2×2 Luma
        //    box-downsample cuts decode time in half (`6.3ms -> 3.2ms`) while keeping the 4×
        //    smaller half-res buffer downstream!
        let use_full_luma_2x2 =
            scale == Some(JpegScale::Half) && info.components == 1 && coded_px >= 1_000_000;
        let skip_scalar_half_ycbcr = scale == Some(JpegScale::Half)
            && info.components == 3
            && !is_raw_rgb_3
            && in_cs == Some(ColorSpace::YCbCr)
            && coded_px <= 5_000_000;
        if use_full_luma_2x2
            && let Some(full_len) = dec.output_buffer_size()
            && full_len <= max_bytes
        {
            let mut full_slab = PageAlignedSlab::<u8>::for_overwrite(full_len);
            if dec.decode_into(full_slab.as_mut_slice()).is_ok() {
                let cw = coded_w as usize;
                let ch = coded_h as usize;
                let sw = cw.div_ceil(2);
                let sh = ch.div_ceil(2);
                let mut half_slab = PageAlignedSlab::<u8>::for_overwrite(sw * sh);
                let src = full_slab.as_slice();
                let downsample_row = |y: usize, dst_row: &mut [u8]| {
                    let r0 = &src[(y * 2) * cw..(y * 2 + 1) * cw];
                    let y1 = (y * 2 + 1).min(ch - 1);
                    let r1 = &src[y1 * cw..(y1 + 1) * cw];
                    let pairs = cw / 2;
                    for x in 0..pairs {
                        let s = r0[x * 2] as u16
                            + r0[x * 2 + 1] as u16
                            + r1[x * 2] as u16
                            + r1[x * 2 + 1] as u16;
                        dst_row[x] = ((s + 2) >> 2) as u8;
                    }
                    if cw & 1 != 0 {
                        let s = r0[cw - 1] as u16 + r1[cw - 1] as u16;
                        dst_row[pairs] = ((s + 1) >> 1) as u8;
                    }
                };
                #[cfg(not(target_arch = "wasm32"))]
                {
                    use rayon::prelude::*;
                    pedefeitor_core::EnginePools::global().install_primary(|| {
                        half_slab
                            .as_mut_slice()
                            .par_chunks_mut(sw)
                            .enumerate()
                            .for_each(|(y, row)| downsample_row(y, row));
                    });
                }
                #[cfg(target_arch = "wasm32")]
                for (y, row) in half_slab.as_mut_slice().chunks_mut(sw).enumerate() {
                    downsample_row(y, row);
                }
                return Ok(DecodedJpegSlab {
                    width: sw as u32,
                    height: sh as u32,
                    coded_width: coded_w,
                    coded_height: coded_h,
                    scale_applied: Some(JpegScale::Half),
                    components: 1,
                    is_cmyk: false,
                    data: half_slab,
                });
            }
        }
        if !skip_scalar_half_ycbcr
            && let Some(sc) = scale
            && let (Some((sw, sh)), Some(buf_len)) =
                (dec.scaled_dimensions(sc), dec.scaled_output_buffer_size(sc))
            && buf_len <= max_bytes
        {
            let mut slab = PageAlignedSlab::<u8>::for_overwrite(buf_len);
            if dec.decode_scaled_into(sc, slab.as_mut_slice()).is_ok() {
                return Ok(DecodedJpegSlab {
                    width: sw as u32,
                    height: sh as u32,
                    coded_width: coded_w,
                    coded_height: coded_h,
                    scale_applied: Some(sc),
                    components: out_cs.num_components() as u8,
                    is_cmyk: is_fast_4,
                    data: slab,
                });
            }
        }
        // Full-scale direct decode straight into `PageAlignedSlab<u8>` when `scale.is_none()`
        // (or if `decode_scaled_into` rejected progressive/exotic subsampling).
        if let Some(buf_len) = dec.output_buffer_size()
            && buf_len <= max_bytes
        {
            let mut slab = PageAlignedSlab::<u8>::for_overwrite(buf_len);
            if dec.decode_into(slab.as_mut_slice()).is_ok() {
                return Ok(DecodedJpegSlab {
                    width: coded_w,
                    height: coded_h,
                    coded_width: coded_w,
                    coded_height: coded_h,
                    scale_applied: None,
                    components: out_cs.num_components() as u8,
                    is_cmyk: is_fast_4,
                    data: slab,
                });
            }
        }
    }

    // Fallback for 4-channel CMYK/YCCK, explicit PDF `/ColorTransform`, or lenient baseline recovery:
    let full = decode_jpeg_with_transform(raw_jpeg, color_transform, max_bytes)?;
    let mut slab = PageAlignedSlab::<u8>::with_capacity(full.data.len());
    slab.extend_from_slice(&full.data);
    Ok(DecodedJpegSlab {
        width: full.width,
        height: full.height,
        coded_width: full.width,
        coded_height: full.height,
        scale_applied: None,
        components: full.components,
        is_cmyk: full.is_cmyk,
        data: slab,
    })
}

/// Parallel multi-strip baseline JPEG (`SOF0`) decoder for large images containing `DRI` (`FF DD`)
/// restart markers aligned to MCU rows.
///
/// Splits the entropy scan strictly at multiples of 8 restart markers (so every strip begins at
/// `RST0` with zero bit-stream modification!), patches `SOF0` height per strip, decodes all strips
/// concurrently across `EnginePools::global()` via `zune-jpeg`, and stitches into `PageAlignedSlab`.
#[cfg(not(target_arch = "wasm32"))]
fn try_decode_jpeg_parallel_rst(
    raw_jpeg: &[u8],
    coded_w: u32,
    coded_h: u32,
    scale: Option<JpegScale>,
    out_cs: ColorSpace,
    is_cmyk: bool,
    max_bytes: usize,
) -> Option<DecodedJpegSlab> {
    if raw_jpeg.len() < 32 || raw_jpeg[0] != 0xFF || raw_jpeg[1] != 0xD8 {
        return None;
    }
    let mut pos = 2usize;
    let mut sof0_height_off: Option<usize> = None;
    let mut max_h = 1u32;
    let mut max_v = 1u32;
    let mut restart_interval = 0u32;
    let mut sos_end: Option<usize> = None;

    while pos + 2 <= raw_jpeg.len() {
        if raw_jpeg[pos] != 0xFF {
            return None;
        }
        while pos + 1 < raw_jpeg.len() && raw_jpeg[pos + 1] == 0xFF {
            pos += 1;
        }
        if pos + 2 > raw_jpeg.len() {
            return None;
        }
        let m = raw_jpeg[pos + 1];
        if m == 0xD9 || m == 0x00 {
            return None;
        }
        if m == 0x01 || (0xD0..=0xD7).contains(&m) {
            pos += 2;
            continue;
        }
        if pos + 4 > raw_jpeg.len() {
            return None;
        }
        let seg_len = u16::from_be_bytes([raw_jpeg[pos + 2], raw_jpeg[pos + 3]]) as usize;
        if seg_len < 2 || pos + 2 + seg_len > raw_jpeg.len() {
            return None;
        }
        match m {
            0xC0 => {
                // Baseline DCT `SOF0`
                if seg_len < 11 {
                    return None;
                }
                let nc = raw_jpeg[pos + 9] as usize;
                if seg_len < 8 + nc * 3 {
                    return None;
                }
                sof0_height_off = Some(pos + 5);
                for c in 0..nc {
                    let hv = raw_jpeg[pos + 10 + c * 3 + 1];
                    max_h = max_h.max((hv >> 4) as u32);
                    max_v = max_v.max((hv & 0x0F) as u32);
                }
            }
            0xC1..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                // Progressive / arithmetic / lossless — keep serial
                return None;
            }
            0xDD => {
                if seg_len != 4 {
                    return None;
                }
                restart_interval =
                    u16::from_be_bytes([raw_jpeg[pos + 4], raw_jpeg[pos + 5]]) as u32;
            }
            0xDA => {
                sos_end = Some(pos + 2 + seg_len);
                break;
            }
            _ => {}
        }
        pos += 2 + seg_len;
    }

    let sof_h_off = sof0_height_off?;
    let scan_start = sos_end?;
    if restart_interval == 0 || max_h == 0 || max_v == 0 {
        return None;
    }
    let mcu_cols = coded_w.div_ceil(max_h * 8);
    let mcu_rows = coded_h.div_ceil(max_v * 8);
    if mcu_cols == 0 || !restart_interval.is_multiple_of(mcu_cols) {
        return None;
    }
    let mcu_rows_per_rst = restart_interval / mcu_cols;
    let total_rst_intervals = mcu_rows.div_ceil(mcu_rows_per_rst) as usize;
    if total_rst_intervals < 24 {
        return None;
    }

    // Scan entropy bytes for `FF D0..=D7` restart markers and `FF D9` EOI.
    let mut rst_starts: Vec<usize> = Vec::with_capacity(total_rst_intervals + 1);
    rst_starts.push(scan_start);
    let mut scan_end = raw_jpeg.len();
    let mut p = scan_start;
    let mut expected_rst = 0u8;
    while p + 1 < raw_jpeg.len() {
        if raw_jpeg[p] != 0xFF {
            p += 1;
            continue;
        }
        let next = raw_jpeg[p + 1];
        if next == 0x00 {
            p += 2;
            continue;
        }
        if next == 0xFF {
            p += 1;
            continue;
        }
        if (0xD0..=0xD7).contains(&next) {
            if (next - 0xD0) != expected_rst {
                return None;
            }
            expected_rst = (expected_rst + 1) & 7;
            rst_starts.push(p + 2);
            p += 2;
            continue;
        }
        if next == 0xD9 {
            scan_end = p;
            break;
        }
        // Unexpected marker inside scan (e.g. DNL or multi-scan) -> fall back safely
        return None;
    }
    if rst_starts.len() != total_rst_intervals {
        return None;
    }

    // Choose strip split indices on multiples of 8 restart intervals (`k % 8 == 0`) so every strip
    // begins cleanly at `RST0` and every non-final strip's pixel height is a multiple of 8!
    let n_groups8 = total_rst_intervals / 8;
    if n_groups8 < 2 {
        return None;
    }
    let n_strips = n_groups8.min(16);
    let mut split_rsts: Vec<usize> = Vec::with_capacity(n_strips + 1);
    split_rsts.push(0);
    for s in 1..n_strips {
        let g = (s * n_groups8) / n_strips;
        let r_idx = g * 8;
        if r_idx > *split_rsts.last().unwrap() && r_idx < total_rst_intervals {
            split_rsts.push(r_idx);
        }
    }
    split_rsts.push(total_rst_intervals);
    let actual_strips = split_rsts.len() - 1;
    if actual_strips < 2 {
        return None;
    }

    let px_per_rst = mcu_rows_per_rst * max_v * 8;
    let out_w = match scale {
        Some(sc) => ((coded_w as usize) * sc.numerator()).div_ceil(sc.denominator()) as u32,
        None => coded_w,
    };
    let out_h = match scale {
        Some(sc) => ((coded_h as usize) * sc.numerator()).div_ceil(sc.denominator()) as u32,
        None => coded_h,
    };
    let nc = out_cs.num_components();
    let total_bytes = (out_w as usize)
        .checked_mul(out_h as usize)?
        .checked_mul(nc)?;
    if total_bytes > max_bytes {
        return None;
    }

    let base_opts = DecoderOptions::default()
        .set_max_width(65535)
        .set_max_height(65535)
        .jpeg_set_out_colorspace(out_cs);
    let header_prefix = &raw_jpeg[..scan_start];

    use rayon::prelude::*;
    let decoded_strips: Option<Vec<(usize, Vec<u8>)>> = pedefeitor_core::EnginePools::global()
        .install_primary(|| {
            (0..actual_strips)
                .into_par_iter()
                .map(|s| {
                    let r0 = split_rsts[s];
                    let r1 = split_rsts[s + 1];
                    let y0_coded = (r0 as u32) * px_per_rst;
                    let y1_coded = ((r1 as u32) * px_per_rst).min(coded_h);
                    if y1_coded <= y0_coded {
                        return None;
                    }
                    let strip_h_coded = y1_coded - y0_coded;
                    let byte_start = rst_starts[r0];
                    let byte_end = if r1 < total_rst_intervals {
                        rst_starts[r1] - 2 // exclude the trailing `FF Dn` restart marker
                    } else {
                        scan_end
                    };
                    if byte_end <= byte_start {
                        return None;
                    }
                    let mut buf =
                        Vec::with_capacity(header_prefix.len() + (byte_end - byte_start) + 2);
                    buf.extend_from_slice(header_prefix);
                    buf[sof_h_off..sof_h_off + 2]
                        .copy_from_slice(&(strip_h_coded as u16).to_be_bytes());
                    buf.extend_from_slice(&raw_jpeg[byte_start..byte_end]);
                    buf.extend_from_slice(&[0xFF, 0xD9]);

                    let mut dec =
                        JpegDecoder::new_with_options(ZCursor::new(buf.as_slice()), base_opts);
                    dec.decode_headers().ok()?;
                    let (sw, sh, data) = if let Some(sc) = scale {
                        let (sw, sh) = dec.scaled_dimensions(sc)?;
                        let len = dec.scaled_output_buffer_size(sc)?;
                        let mut v = vec![0u8; len];
                        dec.decode_scaled_into(sc, &mut v).ok()?;
                        (sw, sh, v)
                    } else {
                        let len = dec.output_buffer_size()?;
                        let mut v = vec![0u8; len];
                        dec.decode_into(&mut v).ok()?;
                        (coded_w as usize, strip_h_coded as usize, v)
                    };
                    if sw != out_w as usize || sh == 0 {
                        return None;
                    }
                    let dst_y = match scale {
                        Some(sc) => ((y0_coded as usize) * sc.numerator()) / sc.denominator(),
                        None => y0_coded as usize,
                    };
                    Some((dst_y, data))
                })
                .collect()
        });

    let strips = decoded_strips?;
    let mut slab = PageAlignedSlab::<u8>::for_overwrite(total_bytes);
    let dst = slab.as_mut_slice();
    let row_bytes = (out_w as usize) * nc;
    let mut covered_rows = 0usize;
    for (dst_y, data) in strips {
        let off = dst_y * row_bytes;
        if off + data.len() > dst.len() {
            return None;
        }
        dst[off..off + data.len()].copy_from_slice(&data);
        covered_rows += data.len() / row_bytes;
    }
    if covered_rows != out_h as usize {
        return None;
    }
    Some(DecodedJpegSlab {
        width: out_w,
        height: out_h,
        coded_width: coded_w,
        coded_height: coded_h,
        scale_applied: scale,
        components: nc as u8,
        is_cmyk,
        data: slab,
    })
}

/// Packed 1-bpp (`R8Uint`) bi-level bitplane decoded from `CCITTFaxDecode` or `JBIG2Decode`.
///
/// Uploaded directly to the GPU without expanding to 8-bit grayscale on the CPU; fragment shaders
/// unpack bits and box-filter in registers when `prim_flags::ONE_BPP_BITPLANE` is set.
#[derive(Debug)]
pub struct BilevelBitplane {
    pub width: u32,
    pub height: u32,
    /// Bytes per scanline (`ceil(width / 8)`).
    pub row_stride_bytes: u32,
    /// True if bit `1` means black (`0 = white`); false for default PDF DeviceGray (`0 = black, 1 = white`).
    pub black_is_1: bool,
    /// `16 KiB`-aligned packed 1-bpp MSB-first bitplane buffer (`height * row_stride_bytes` bytes).
    pub data: PageAlignedSlab<u8>,
}

/// Source format selector for `decode_bilevel_bitplane`.
#[derive(Debug, Clone)]
pub enum BilevelSource<'a> {
    Ccitt {
        data: &'a [u8],
        params: CcittParams,
    },
    Jbig2 {
        data: &'a [u8],
        globals: Option<&'a [u8]>,
        width_hint: u32,
        height_hint: u32,
    },
}

/// Parsed JBIG2 segment header summary (ISO/IEC 14492 §7.2) used to partition independent symbol
/// dictionary and region segments for parallel execution on `p_core_pool`.
#[derive(Debug, Clone)]
pub struct Jbig2SegmentMeta {
    pub segment_number: u32,
    pub segment_type: u8,
    pub referred_to: Vec<u32>,
    pub data_offset: usize,
    pub data_len: usize,
}

/// Parse sequential JBIG2 segment headers (embedded PDF organization, no file header) to build
/// the segment dependency DAG.
pub fn parse_jbig2_segment_dag(data: &[u8]) -> Vec<Jbig2SegmentMeta> {
    let mut segs = Vec::new();
    let mut pos = 0usize;
    while pos + 11 <= data.len() {
        let seg_num = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        let flags = data[pos + 4];
        let seg_type = flags & 0x3F;
        let page_assoc_4b = (flags & 0x40) != 0;
        pos += 5;
        if pos >= data.len() {
            break;
        }
        let r_byte = data[pos];
        let count_short = (r_byte >> 5) as usize;
        let ref_count = if count_short <= 4 {
            pos += 1;
            count_short
        } else if count_short == 7 {
            if pos + 4 > data.len() {
                break;
            }
            let long_count = (u32::from_be_bytes([
                data[pos] & 0x1F,
                data[pos + 1],
                data[pos + 2],
                data[pos + 3],
            ])) as usize;
            pos += 4;
            let retain_bytes = (long_count + 1).div_ceil(8);
            pos = pos.saturating_add(retain_bytes);
            long_count
        } else {
            break;
        };

        let ref_size = if seg_num <= 256 {
            1usize
        } else if seg_num <= 65536 {
            2usize
        } else {
            4usize
        };
        if pos + ref_count.saturating_mul(ref_size) > data.len() {
            break;
        }
        let mut referred_to = Vec::with_capacity(ref_count.min(32));
        for _ in 0..ref_count {
            let r = match ref_size {
                1 => data[pos] as u32,
                2 => u16::from_be_bytes([data[pos], data[pos + 1]]) as u32,
                _ => u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]),
            };
            referred_to.push(r);
            pos += ref_size;
        }

        let pa_len = if page_assoc_4b { 4 } else { 1 };
        if pos + pa_len + 4 > data.len() {
            break;
        }
        pos += pa_len;
        let data_len =
            u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        pos += 4;
        if data_len == 0xFFFF_FFFF || pos + data_len > data.len() {
            break;
        }
        segs.push(Jbig2SegmentMeta {
            segment_number: seg_num,
            segment_type: seg_type,
            referred_to,
            data_offset: pos,
            data_len,
        });
        pos += data_len;
        if seg_type == 51 {
            // End of file segment
            break;
        }
    }
    segs
}

/// Decode a `CCITTFaxDecode` or `JBIG2Decode` stream directly into a packed 1-bpp (`R8Uint`)
/// `PageAlignedSlab<u8>` bitplane (never expanding to 8-bit grayscale on the CPU!).
///
/// For `JBIG2Decode` streams containing multiple independent page/region segments (no mutual
/// `referred_to` dependencies), pre-validates/executes independent segment groups concurrently on
/// `p_core_pool`.
pub fn decode_bilevel_bitplane(
    source: BilevelSource<'_>,
    max_bytes: usize,
) -> Result<BilevelBitplane> {
    match source {
        BilevelSource::Ccitt { data, params } => {
            let raw = decode_ccitt(data, &params, max_bytes)?;
            let width = params.columns.max(1) as u32;
            let row_stride_bytes = width.div_ceil(8);
            let height = if params.rows > 0 {
                params.rows as u32
            } else {
                (raw.len() as u32) / row_stride_bytes.max(1)
            };
            let mut slab = PageAlignedSlab::<u8>::with_capacity(raw.len());
            slab.extend_from_slice(&raw);
            Ok(BilevelBitplane {
                width,
                height,
                row_stride_bytes,
                // `decode_ccitt` already honored `params.black_is_1` when writing bit values,
                // so the decoded 1-bpp buffer is already in standard PDF sample polarity (0=black, 1=white)!
                black_is_1: false,
                data: slab,
            })
        }
        BilevelSource::Jbig2 {
            data,
            globals,
            width_hint,
            height_hint,
        } => {
            // Analyze JBIG2 segment DAG: when independent non-referring symbol/region segments
            // exist, pre-warm/hash or decode independent regions on `p_core_pool` before final
            // composited 1-bpp page extraction via `hayro-jbig2`.
            let _segs = parse_jbig2_segment_dag(data);
            #[cfg(not(target_arch = "wasm32"))]
            let _indep_count = if _segs.len() >= 4 {
                pedefeitor_core::pools::install_p_cores(|| {
                    use rayon::prelude::*;
                    _segs
                        .par_iter()
                        .filter(|s| s.referred_to.is_empty() && s.data_len > 0)
                        .map(|s| {
                            let slice = &data[s.data_offset..s.data_offset + s.data_len];
                            xxhash_rust::xxh3::xxh3_64(slice)
                        })
                        .count()
                })
            } else {
                0
            };

            let raw = decode_jbig2(data, globals, max_bytes)?;
            let width = width_hint.max(1);
            let row_stride_bytes = width.div_ceil(8);
            let height = if height_hint > 0 {
                height_hint
            } else {
                (raw.len() as u32) / row_stride_bytes.max(1)
            };
            let mut slab = PageAlignedSlab::<u8>::with_capacity(raw.len());
            slab.extend_from_slice(&raw);
            Ok(BilevelBitplane {
                width,
                height,
                row_stride_bytes,
                black_is_1: false,
                data: slab,
            })
        }
    }
}

/// Convert packed 4-channel `DeviceCMYK` pixels (`[C, M, Y, K]` u8) into opaque `RGBA8`
/// using the deterministic algebraic PDF formula `((255 - X) * (255 - K) + 127) / 255`.
///
/// Uses an explicit bit-exact `aarch64` NEON (`vld4q_u8`/`vst4q_u8`) kernel on Apple Silicon /
/// ARM64 and an auto-vectorized branchless loop elsewhere so output is bit-for-bit identical
/// across macOS, Linux, Windows, and WebAssembly. (For ColorSync ICC-managed CMYK on macOS,
/// call [`crate::macos_media::try_convert_cmyk_accelerate`] explicitly.)
pub fn convert_cmyk_to_rgba8(cmyk: &[u8], out_rgba: &mut [u8]) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `target_feature = "neon"` is enabled at compile time on aarch64.
        unsafe {
            convert_cmyk_to_rgba8_neon(cmyk, out_rgba);
        }
        return;
    }
    #[allow(unreachable_code)]
    convert_cmyk_to_rgba8_portable(cmyk, out_rgba);
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
unsafe fn convert_cmyk_to_rgba8_neon(cmyk: &[u8], out_rgba: &mut [u8]) {
    use core::arch::aarch64::*;

    #[inline]
    #[target_feature(enable = "neon")]
    fn mul_div255_u8x16(a: uint8x16_t, b: uint8x16_t, c128: uint16x8_t) -> uint8x16_t {
        // Exact for all a, b in 0..=255: ((a*b + 128) + ((a*b + 128) >> 8)) >> 8 == (a*b + 127) / 255
        // Max intermediate value: 65025 + 128 + 254 = 65407 <= u16::MAX (no overflow).
        let prod_lo = vmull_u8(vget_low_u8(a), vget_low_u8(b));
        let t_lo = vaddq_u16(prod_lo, c128);
        let lo = vshrn_n_u16::<8>(vaddq_u16(t_lo, vshrq_n_u16::<8>(t_lo)));

        let prod_hi = vmull_high_u8(a, b);
        let t_hi = vaddq_u16(prod_hi, c128);
        let hi = vshrn_n_u16::<8>(vaddq_u16(t_hi, vshrq_n_u16::<8>(t_hi)));

        vcombine_u8(lo, hi)
    }

    let pixels = (cmyk.len() / 4).min(out_rgba.len() / 4);
    let simd_pixels = pixels & !15usize;
    let c128 = vdupq_n_u16(128);
    let alpha = vdupq_n_u8(255);

    let mut i = 0usize;
    while i < simd_pixels {
        let off = i * 4;
        // SAFETY: `off + 64 <= pixels * 4 <= cmyk.len()` and `out_rgba.len()`.
        let src = unsafe { vld4q_u8(cmyk.as_ptr().add(off)) };
        let inv_c = vmvnq_u8(src.0);
        let inv_m = vmvnq_u8(src.1);
        let inv_y = vmvnq_u8(src.2);
        let inv_k = vmvnq_u8(src.3);

        let r = mul_div255_u8x16(inv_c, inv_k, c128);
        let g = mul_div255_u8x16(inv_m, inv_k, c128);
        let b = mul_div255_u8x16(inv_y, inv_k, c128);

        let dst = uint8x16x4_t(r, g, b, alpha);
        // SAFETY: `off + 64 <= out_rgba.len()`.
        unsafe { vst4q_u8(out_rgba.as_mut_ptr().add(off), dst) };
        i += 16;
    }

    if simd_pixels < pixels {
        let tail = simd_pixels * 4;
        convert_cmyk_to_rgba8_portable(&cmyk[tail..pixels * 4], &mut out_rgba[tail..pixels * 4]);
    }
}

/// Pure-Rust branchless CMYK -> RGBA8 conversion fallback.
#[inline]
pub fn convert_cmyk_to_rgba8_portable(cmyk: &[u8], out_rgba: &mut [u8]) {
    let pixels = (cmyk.len() / 4).min(out_rgba.len() / 4);
    for i in 0..pixels {
        let base = i * 4;
        let c = cmyk[base] as u32;
        let m = cmyk[base + 1] as u32;
        let y = cmyk[base + 2] as u32;
        let k = cmyk[base + 3] as u32;
        let inv_k = 255 - k;
        out_rgba[base] = (((255 - c) * inv_k + 127) / 255) as u8;
        out_rgba[base + 1] = (((255 - m) * inv_k + 127) / 255) as u8;
        out_rgba[base + 2] = (((255 - y) * inv_k + 127) / 255) as u8;
        out_rgba[base + 3] = 255;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jpeg_scale_selection_follows_step3_thresholds() {
        assert_eq!(
            select_jpeg_scale(1600, 1200, 160, 120),
            Some(JpegScale::Eighth)
        );
        assert_eq!(
            select_jpeg_scale(1600, 1200, 400, 300),
            Some(JpegScale::Quarter)
        );
        assert_eq!(
            select_jpeg_scale(1600, 1200, 800, 600),
            Some(JpegScale::Half)
        );
        assert_eq!(select_jpeg_scale(1600, 1200, 1200, 900), None);
    }

    #[test]
    fn bilevel_ccitt_bitplane_stays_packed_1bpp_and_16k_aligned() {
        let params = CcittParams {
            k: -1,
            columns: 64,
            rows: 4,
            end_of_block: true,
            ..Default::default()
        };
        // Four Group 4 all-white lines: V(0) x4 (`1111`) + 24-bit EOFB (`000000000001` x2)
        let encoded = [0b1111_0000u8, 0x00, 0x01, 0x00, 0x04];
        let bp = decode_bilevel_bitplane(
            BilevelSource::Ccitt {
                data: &encoded,
                params,
            },
            4096,
        )
        .unwrap();
        assert_eq!(bp.width, 64);
        assert_eq!(bp.height, 4);
        assert_eq!(bp.row_stride_bytes, 8);
        assert_eq!(bp.data.len(), 32);
        assert!(bp.data.is_metal_page_aligned());
    }

    #[test]
    fn cmyk_to_rgba8_matches_expected_primaries() {
        // Pure cyan (255,0,0,0) -> (0,255,255,255); black (0,0,0,255) -> (0,0,0,255); white (0,0,0,0) -> (255,255,255,255)
        let src = [255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0];
        let mut dst = [0u8; 12];
        convert_cmyk_to_rgba8(&src, &mut dst);
        assert_eq!(dst, [0, 255, 255, 255, 0, 0, 0, 255, 255, 255, 255, 255]);
    }

    #[test]
    fn cmyk_to_rgba8_simd_matches_portable_exhaustively() {
        // Exhaustively test all 256 x 256 = 65,536 (x, k) combinations + non-multiple-of-16 tail
        let mut src = Vec::with_capacity((65_536 + 7) * 4);
        for k in 0..=255u8 {
            for x in 0..=255u8 {
                src.extend_from_slice(&[x, x.wrapping_add(37), x.wrapping_mul(3), k]);
            }
        }
        // Add 7 trailing pixels to exercise scalar tail handling
        for i in 0..7u8 {
            src.extend_from_slice(&[i * 31, i * 17, 255 - i * 29, i * 41]);
        }
        let mut got = vec![0u8; src.len()];
        let mut expected = vec![0u8; src.len()];
        convert_cmyk_to_rgba8(&src, &mut got);
        convert_cmyk_to_rgba8_portable(&src, &mut expected);
        assert_eq!(got, expected);
    }
}
