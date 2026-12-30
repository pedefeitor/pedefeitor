//! SIMD-accelerated PNG (`Predictor 10..=15`) and TIFF (`Predictor 2`) row reconstruction.

use fearless_simd::{Level, Simd, dispatch, prelude::*, u8x16, u8x64};
use fearless_simd_macros::simd;
use pedefeitor_core::{PdfError, Result};

/// Predictor parameters parsed from PDF `/DecodeParms`.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct PredictorConfig {
    pub predictor: u32,
    pub colors: u32,
    pub bits_per_component: u32,
    pub columns: u32,
}

impl Default for PredictorConfig {
    fn default() -> Self {
        Self {
            predictor: 1,
            colors: 1,
            bits_per_component: 8,
            columns: 1,
        }
    }
}

/// Apply PDF TIFF/PNG predictor reversal using SIMD fast paths (`fearless_simd`).
pub fn apply_predictor(data: &[u8], cfg: &PredictorConfig, max_bytes: usize) -> Result<Vec<u8>> {
    let pred = cfg.predictor;
    if pred <= 1 {
        if data.len() > max_bytes {
            return Err(PdfError::LimitExceeded("max_stream_bytes"));
        }
        return Ok(data.to_vec());
    }
    let colors = cfg.colors.max(1) as usize;
    let bpc = cfg.bits_per_component.max(1) as usize;
    let columns = cfg.columns.max(1) as usize;
    let bpp = (colors * bpc).div_ceil(8).max(1);
    let row_bytes = (columns * colors * bpc).div_ceil(8);
    if row_bytes == 0 {
        return Ok(Vec::new());
    }

    if pred == 2 {
        return apply_tiff_predictor2(data, colors, bpc, columns, row_bytes, max_bytes);
    }

    if (10..=15).contains(&pred) {
        let stride = row_bytes + 1;
        let rows = data.len() / stride;
        let out_len = rows
            .checked_mul(row_bytes)
            .ok_or(PdfError::LimitExceeded("max_stream_bytes"))?;
        if out_len > max_bytes {
            return Err(PdfError::LimitExceeded("max_stream_bytes"));
        }
        let mut out = vec![0u8; out_len];
        let level = Level::new();
        for r in 0..rows {
            let src_row = &data[r * stride..(r + 1) * stride];
            let filter = src_row[0];
            let src = &src_row[1..];
            let (prev_all, cur_all) = out.split_at_mut(r * row_bytes);
            let cur = &mut cur_all[..row_bytes];
            let prev: &[u8] = if r > 0 {
                &prev_all[(r - 1) * row_bytes..r * row_bytes]
            } else {
                &[]
            };
            match filter {
                0 => cur.copy_from_slice(src),
                1 => png_sub_row(src, cur, bpp),
                2 => {
                    if prev.is_empty() {
                        cur.copy_from_slice(src);
                    } else {
                        dispatch!(level, simd => png_up_row_simd(simd, prev, src, cur));
                    }
                }
                3 => png_average_row(prev, src, cur, bpp),
                4 => png_paeth_row(prev, src, cur, bpp),
                _ => cur.copy_from_slice(src),
            }
        }
        return Ok(out);
    }

    Ok(data.to_vec())
}

/// Pure scalar reference predictor implementation for bit-for-bit SIMD equivalence verification.
pub fn apply_predictor_scalar(
    data: &[u8],
    cfg: &PredictorConfig,
    max_bytes: usize,
) -> Result<Vec<u8>> {
    let pred = cfg.predictor;
    if pred <= 1 {
        return Ok(data.to_vec());
    }
    let colors = cfg.colors.max(1) as usize;
    let bpc = cfg.bits_per_component.max(1) as usize;
    let columns = cfg.columns.max(1) as usize;
    let bpp = (colors * bpc).div_ceil(8).max(1);
    let row_bytes = (columns * colors * bpc).div_ceil(8);
    if row_bytes == 0 {
        return Ok(Vec::new());
    }
    if pred == 2 {
        return apply_tiff_predictor2(data, colors, bpc, columns, row_bytes, max_bytes);
    }
    if (10..=15).contains(&pred) {
        let stride = row_bytes + 1;
        let rows = data.len() / stride;
        let out_len = rows.saturating_mul(row_bytes);
        if out_len > max_bytes {
            return Err(PdfError::LimitExceeded("max_stream_bytes"));
        }
        let mut out = vec![0u8; out_len];
        for r in 0..rows {
            let src_row = &data[r * stride..(r + 1) * stride];
            let filter = src_row[0];
            let src = &src_row[1..];
            let (prev_all, cur_all) = out.split_at_mut(r * row_bytes);
            let cur = &mut cur_all[..row_bytes];
            let prev: &[u8] = if r > 0 {
                &prev_all[(r - 1) * row_bytes..r * row_bytes]
            } else {
                &[]
            };
            match filter {
                0 => cur.copy_from_slice(src),
                1 => {
                    for i in 0..row_bytes {
                        let left = if i >= bpp { cur[i - bpp] } else { 0 };
                        cur[i] = src[i].wrapping_add(left);
                    }
                }
                2 => {
                    for i in 0..row_bytes {
                        let up = prev.get(i).copied().unwrap_or(0);
                        cur[i] = src[i].wrapping_add(up);
                    }
                }
                3 => {
                    for i in 0..row_bytes {
                        let left = if i >= bpp { cur[i - bpp] as u16 } else { 0 };
                        let up = prev.get(i).copied().unwrap_or(0) as u16;
                        cur[i] = src[i].wrapping_add(((left + up) >> 1) as u8);
                    }
                }
                4 => {
                    for i in 0..row_bytes {
                        let a = if i >= bpp { cur[i - bpp] as i32 } else { 0 };
                        let b = prev.get(i).copied().unwrap_or(0) as i32;
                        let c = if i >= bpp {
                            prev.get(i - bpp).copied().unwrap_or(0) as i32
                        } else {
                            0
                        };
                        cur[i] = src[i].wrapping_add(paeth_predictor(a, b, c));
                    }
                }
                _ => cur.copy_from_slice(src),
            }
        }
        return Ok(out);
    }
    Ok(data.to_vec())
}

/// Reconstruct one PNG-predicted row (`filter` = 0..=4) into `cur` using SIMD `Up` fast path.
#[inline]
pub fn reverse_png_row_into(filter: u8, prev: &[u8], src: &[u8], cur: &mut [u8], bpp: usize) {
    reverse_png_row_into_with_level(Level::new(), filter, prev, src, cur, bpp);
}

/// Reconstruct one PNG-predicted row (`filter` = 0..=4) reusing a cached SIMD `Level` (avoids
/// repeated CPUID dispatch probes inside tight row loops).
#[inline]
pub fn reverse_png_row_into_with_level(
    level: Level,
    filter: u8,
    prev: &[u8],
    src: &[u8],
    cur: &mut [u8],
    bpp: usize,
) {
    match filter {
        0 => cur.copy_from_slice(src),
        1 => png_sub_row(src, cur, bpp),
        2 => {
            if prev.is_empty() {
                cur.copy_from_slice(src);
            } else {
                dispatch!(level, simd => png_up_row_simd(simd, prev, src, cur));
            }
        }
        3 => png_average_row(prev, src, cur, bpp),
        4 => png_paeth_row(prev, src, cur, bpp),
        _ => cur.copy_from_slice(src),
    }
}

/// Public fast-path PNG `Sub` (`filter == 1`) unfilter for parallel row-independent streams.
#[inline]
pub fn png_sub_row_into(src: &[u8], cur: &mut [u8], bpp: usize) {
    png_sub_row(src, cur, bpp);
}

/// Reconstruct one TIFF Predictor 2 row in place (8-bit and 16-bit fast paths).
#[inline]
pub fn reverse_tiff2_row_in_place(row: &mut [u8], colors: usize, bpc: usize) {
    match bpc {
        8 => {
            for i in colors..row.len() {
                row[i] = row[i].wrapping_add(row[i - colors]);
            }
        }
        16 => {
            let stride = colors * 2;
            let mut i = stride;
            while i + 1 < row.len() {
                let prev = u16::from_be_bytes([row[i - stride], row[i - stride + 1]]);
                let cur = u16::from_be_bytes([row[i], row[i + 1]]);
                let sum = cur.wrapping_add(prev).to_be_bytes();
                row[i] = sum[0];
                row[i + 1] = sum[1];
                i += 2;
            }
        }
        _ => {}
    }
}

/// PNG `Up` (`filter == 2`): zero horizontal dependency across columns — full-width SIMD `u8` addition!
#[simd]
fn png_up_row_simd<S: Simd>(simd: S, prev: &[u8], src: &[u8], dst: &mut [u8]) {
    let n = dst.len().min(prev.len()).min(src.len());
    let mut i = 0usize;

    // 64-byte SIMD blocks (AVX-512 single vector / AVX2 2x256 / NEON+WASM 4x128)
    while i + 64 <= n {
        let vp = u8x64::from_slice(simd, &prev[i..i + 64]);
        let vs = u8x64::from_slice(simd, &src[i..i + 64]);
        (vp + vs).store_slice(&mut dst[i..i + 64]);
        i += 64;
    }

    // 16-byte SIMD blocks
    while i + 16 <= n {
        let vp = u8x16::from_slice(simd, &prev[i..i + 16]);
        let vs = u8x16::from_slice(simd, &src[i..i + 16]);
        (vp + vs).store_slice(&mut dst[i..i + 16]);
        i += 16;
    }

    // Scalar tail for unaligned widths
    while i < n {
        dst[i] = src[i].wrapping_add(prev[i]);
        i += 1;
    }
}

#[inline]
fn png_sub_row(src: &[u8], cur: &mut [u8], bpp: usize) {
    let n = cur.len();
    let head = bpp.min(n);
    cur[..head].copy_from_slice(&src[..head]);
    match bpp {
        1 => {
            let mut acc = cur.first().copied().unwrap_or(0);
            for i in 1..n {
                acc = acc.wrapping_add(src[i]);
                cur[i] = acc;
            }
        }
        3 => {
            if n >= 3 {
                let (mut r, mut g, mut b) = (cur[0], cur[1], cur[2]);
                let mut i = 3;
                while i + 3 <= n {
                    r = r.wrapping_add(src[i]);
                    g = g.wrapping_add(src[i + 1]);
                    b = b.wrapping_add(src[i + 2]);
                    cur[i] = r;
                    cur[i + 1] = g;
                    cur[i + 2] = b;
                    i += 3;
                }
                while i < n {
                    cur[i] = src[i].wrapping_add(cur[i - 3]);
                    i += 1;
                }
            }
        }
        4 => {
            if n >= 4 {
                let (mut c0, mut c1, mut c2, mut c3) = (cur[0], cur[1], cur[2], cur[3]);
                let mut i = 4;
                while i + 4 <= n {
                    c0 = c0.wrapping_add(src[i]);
                    c1 = c1.wrapping_add(src[i + 1]);
                    c2 = c2.wrapping_add(src[i + 2]);
                    c3 = c3.wrapping_add(src[i + 3]);
                    cur[i] = c0;
                    cur[i + 1] = c1;
                    cur[i + 2] = c2;
                    cur[i + 3] = c3;
                    i += 4;
                }
                while i < n {
                    cur[i] = src[i].wrapping_add(cur[i - 4]);
                    i += 1;
                }
            }
        }
        _ => {
            for i in head..n {
                cur[i] = src[i].wrapping_add(cur[i - bpp]);
            }
        }
    }
}

#[inline]
fn png_average_row(prev: &[u8], src: &[u8], cur: &mut [u8], bpp: usize) {
    let n = cur.len();
    let head = bpp.min(n);
    if prev.is_empty() {
        cur[..head].copy_from_slice(&src[..head]);
        for i in head..n {
            cur[i] = src[i].wrapping_add(cur[i - bpp] >> 1);
        }
    } else {
        for i in 0..head {
            cur[i] = src[i].wrapping_add(prev[i] >> 1);
        }
        for i in head..n {
            let avg = ((cur[i - bpp] as u16 + prev[i] as u16) >> 1) as u8;
            cur[i] = src[i].wrapping_add(avg);
        }
    }
}

#[inline(always)]
fn paeth_predictor(a: i32, b: i32, c: i32) -> u8 {
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

#[inline]
fn png_paeth_row(prev: &[u8], src: &[u8], cur: &mut [u8], bpp: usize) {
    let n = cur.len();
    if prev.is_empty() {
        png_sub_row(src, cur, bpp);
        return;
    }
    let head = bpp.min(n);
    for i in 0..head {
        cur[i] = src[i].wrapping_add(prev[i]);
    }
    for i in head..n {
        let a = cur[i - bpp] as i32;
        let b = prev[i] as i32;
        let c = prev[i - bpp] as i32;
        cur[i] = src[i].wrapping_add(paeth_predictor(a, b, c));
    }
}

fn apply_tiff_predictor2(
    data: &[u8],
    colors: usize,
    bpc: usize,
    columns: usize,
    row_bytes: usize,
    max_bytes: usize,
) -> Result<Vec<u8>> {
    if data.len() > max_bytes {
        return Err(PdfError::LimitExceeded("max_stream_bytes"));
    }
    let mut out = data.to_vec();
    match bpc {
        8 => {
            for row in out.chunks_mut(row_bytes) {
                for i in colors..row.len() {
                    row[i] = row[i].wrapping_add(row[i - colors]);
                }
            }
        }
        16 => {
            let stride = colors * 2;
            for row in out.chunks_mut(row_bytes) {
                let mut i = stride;
                while i + 1 < row.len() {
                    let prev = u16::from_be_bytes([row[i - stride], row[i - stride + 1]]);
                    let cur = u16::from_be_bytes([row[i], row[i + 1]]);
                    let sum = cur.wrapping_add(prev).to_be_bytes();
                    row[i] = sum[0];
                    row[i + 1] = sum[1];
                    i += 2;
                }
            }
        }
        4 => {
            // 4-bpc nibble horizontal differencing
            let mut prev_vals = vec![0u8; colors];
            for row in out.chunks_mut(row_bytes) {
                prev_vals.fill(0);
                let total_samples = columns * colors;
                for s in 0..total_samples {
                    let byte_idx = s >> 1;
                    if byte_idx >= row.len() {
                        break;
                    }
                    let shift = if (s & 1) == 0 { 4 } else { 0 };
                    let raw = (row[byte_idx] >> shift) & 0x0F;
                    let c = s % colors;
                    let val = raw.wrapping_add(prev_vals[c]) & 0x0F;
                    prev_vals[c] = val;
                    row[byte_idx] = (row[byte_idx] & !(0x0F << shift)) | (val << shift);
                }
            }
        }
        2 => {
            // 2-bpc horizontal differencing
            let mut prev_vals = vec![0u8; colors];
            for row in out.chunks_mut(row_bytes) {
                prev_vals.fill(0);
                let total_samples = columns * colors;
                for s in 0..total_samples {
                    let byte_idx = s >> 2;
                    if byte_idx >= row.len() {
                        break;
                    }
                    let shift = 6 - ((s & 3) * 2);
                    let raw = (row[byte_idx] >> shift) & 0x03;
                    let c = s % colors;
                    let val = raw.wrapping_add(prev_vals[c]) & 0x03;
                    prev_vals[c] = val;
                    row[byte_idx] = (row[byte_idx] & !(0x03 << shift)) | (val << shift);
                }
            }
        }
        1 => {
            // 1-bpc horizontal differencing (mod 2 == XOR per channel)
            let mut prev_vals = vec![0u8; colors];
            for row in out.chunks_mut(row_bytes) {
                prev_vals.fill(0);
                let total_samples = columns * colors;
                for s in 0..total_samples {
                    let byte_idx = s >> 3;
                    if byte_idx >= row.len() {
                        break;
                    }
                    let shift = 7 - (s & 7);
                    let raw = (row[byte_idx] >> shift) & 1;
                    let c = s % colors;
                    let val = (raw ^ prev_vals[c]) & 1;
                    prev_vals[c] = val;
                    row[byte_idx] = (row[byte_idx] & !(1 << shift)) | (val << shift);
                }
            }
        }
        _ => {}
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_up_and_all_filters_simd_matches_scalar_bit_for_bit() {
        let widths = [
            1, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129, 513,
        ];
        for &cols in &widths {
            for &colors in &[1u32, 3, 4] {
                let row_bytes = (cols * colors) as usize;
                let rows = 8usize;
                let mut encoded = Vec::with_capacity(rows * (row_bytes + 1));
                let mut state: u32 = 0x1234_5678 ^ (cols * 31 + colors);
                for r in 0..rows {
                    // Exercise Up (2) heavily plus None(0), Sub(1), Avg(3), Paeth(4)
                    let filter = if r % 2 == 1 { 2u8 } else { (r as u8) % 5 };
                    encoded.push(filter);
                    for _ in 0..row_bytes {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        encoded.push((state >> 24) as u8);
                    }
                }
                let cfg = PredictorConfig {
                    predictor: 12,
                    colors,
                    bits_per_component: 8,
                    columns: cols,
                };
                let simd_out = apply_predictor(&encoded, &cfg, 16 * 1024 * 1024).unwrap();
                let scalar_out = apply_predictor_scalar(&encoded, &cfg, 16 * 1024 * 1024).unwrap();
                assert_eq!(
                    simd_out, scalar_out,
                    "SIMD vs scalar mismatch at cols={cols}, colors={colors}"
                );
            }
        }
    }
}
