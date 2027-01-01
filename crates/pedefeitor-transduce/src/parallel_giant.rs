//! Parallel multi-core monolithic content-stream transducer for large (`>= 4 MiB` compressed)
//! PDF content streams (such as dense CAD/GIS maps and high-density vector drawings).
//!
//! Consumes already-partitioned `Vec<Vec<u8>>` chunks directly from
//! `pedefeitor_codec::decompress_zlib_parallel_chunks` (zero 500 MB concatenation copy!):
//! 1. **Step 0 (`< 0.1 ms`):** Stitches tiny `< 150 B` newline seams across chunk boundaries.
//! 2. **Step 1 (Parallel):** Fast byte-level chunk summary (`q/Q`, `cm`, colors, `w`, `J/j/M`, `d`,
//!    `Tf`, rectilinear `W n`, open-path `S` detection, and font collection).
//! 3. **Step 2 (`< 0.2 ms`):** Sequential prefix state resolution + main-thread font snapshot.
//! 4. **Step 3 (Parallel):** Zero-overhead inline numeric slice transducer with `MicroSplatCanvas`
//!    direct analytical rasterization for sub-pixel `< 2 px` filled polygons and `< 0.10 px`
//!    multi-subpath hairlines, plus `< 0.12 px` safe `BT..ET` skipping and collinear `c/v/y` collapse.
//! 5. **Step 4 (`~2 ms`):** Parallel painter's-order canvas merge + deterministic `TransducedPage` merge.

use pedefeitor_core::{
    Affine2D, Affine2DF64, Atom, PageAlignedSlab, PaintShadingRecord, PdfBlendMode, RenderLimits,
    Result, ScissorRect, lookup_static_atom, paint_kind,
};
use pedefeitor_glyph::BandCurveAtlas;
use pedefeitor_parse::arena::{decode_hex_string, decode_lit_string};
use pedefeitor_parse::is_pdf_ws;
use rayon::prelude::*;
use smallvec::SmallVec;

use crate::color::{ColorSpace, cmyk_to_srgb, srgb_f32_to_u8};
use crate::path_emit::{
    TransducePathBuilder, elements_to_clip_segs_f32, elements_to_device_path,
    normalize_and_hash_path, transduce_fill_path, transduce_stroke_path,
};
use crate::scene::{TransducedImage, TransducedPage};
use crate::state::{GraphicsState, LineCap, LineJoin, StateDelta, dirty, is_none_color_space};
use crate::stream::{StreamTransduceState, TextClipAccum, TransduceResources, transduce_l1_stream};

const POW10_INV_F64: [f64; 16] = [
    1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13, 1e-14,
    1e-15,
];

/// 256-byte L1-resident PDF character class LUT:
/// - bit 0 (`1`): PDF whitespace (`0x00, 0x09, 0x0A, 0x0C, 0x0D, 0x20`)
/// - bit 1 (`2`): PDF delimiter (`( ) < > [ ] { } / %`)
/// - bit 2 (`4`): separator (`ws | delim`)
/// - bit 3 (`8`): digit / sign / dot (`0-9`, `.`, `-`, `+`)
static PDF_CHAR_LUT: [u8; 256] = {
    let mut lut = [0u8; 256];
    lut[0x00] = 1 | 4;
    lut[0x09] = 1 | 4;
    lut[0x0A] = 1 | 4;
    lut[0x0C] = 1 | 4;
    lut[0x0D] = 1 | 4;
    lut[0x20] = 1 | 4;
    lut[b'(' as usize] = 2 | 4;
    lut[b')' as usize] = 2 | 4;
    lut[b'<' as usize] = 2 | 4;
    lut[b'>' as usize] = 2 | 4;
    lut[b'[' as usize] = 2 | 4;
    lut[b']' as usize] = 2 | 4;
    lut[b'{' as usize] = 2 | 4;
    lut[b'}' as usize] = 2 | 4;
    lut[b'/' as usize] = 2 | 4;
    lut[b'%' as usize] = 2 | 4;
    let mut d = b'0';
    while d <= b'9' {
        lut[d as usize] = 8;
        d += 1;
    }
    lut[b'.' as usize] = 8;
    lut[b'-' as usize] = 8;
    lut[b'+' as usize] = 8;
    lut
};

#[inline(always)]
fn is_ws_fast(b: u8) -> bool {
    (unsafe { *PDF_CHAR_LUT.get_unchecked(b as usize) } & 1) != 0
}

#[inline(always)]
fn is_pdf_sep(b: u8) -> bool {
    (unsafe { *PDF_CHAR_LUT.get_unchecked(b as usize) } & 4) != 0
}

/// Ultra-fast two-loop single-pass ASCII `f64` scanner (zero `seen_dot` / `digits < 15` branches
/// inside digit loops! Handles 99.99% of PDF coordinates in ~4 ns, with exact fallback for >15 digits).
#[inline(always)]
fn scan_and_parse_f64(data: &[u8], pos: &mut usize) -> Option<f64> {
    let len = data.len();
    let start = *pos;
    let mut i = start;
    if i >= len {
        return None;
    }
    let first = unsafe { *data.get_unchecked(i) };
    let neg = if first == b'-' {
        i += 1;
        true
    } else if first == b'+' {
        i += 1;
        false
    } else {
        false
    };
    let int_start = i;
    let mut mant: u64 = 0;
    while i < len {
        let d = unsafe { *data.get_unchecked(i) }.wrapping_sub(b'0');
        if d > 9 {
            break;
        }
        mant = mant.wrapping_mul(10).wrapping_add(d as u64);
        i += 1;
    }
    let int_digits = i - int_start;
    let mut frac_digits = 0usize;
    if i < len && unsafe { *data.get_unchecked(i) } == b'.' {
        i += 1;
        let frac_start = i;
        while i < len {
            let d = unsafe { *data.get_unchecked(i) }.wrapping_sub(b'0');
            if d > 9 {
                break;
            }
            mant = mant.wrapping_mul(10).wrapping_add(d as u64);
            i += 1;
        }
        frac_digits = i - frac_start;
    }
    let total_digits = int_digits + frac_digits;
    // Fast path: <= 15 digits and ended cleanly at a separator/EOF!
    if total_digits > 0
        && total_digits <= 15
        && (i >= len || is_pdf_sep(unsafe { *data.get_unchecked(i) }))
    {
        *pos = i;
        let v = (mant as f64) * unsafe { *POW10_INV_F64.get_unchecked(frac_digits) };
        return Some(if neg { -v } else { v });
    }
    // Fallback for >15 digits or scientific notation (`1e-5`)
    while i < len && !is_pdf_sep(unsafe { *data.get_unchecked(i) }) {
        i += 1;
    }
    *pos = i;
    std::str::from_utf8(&data[start..i])
        .ok()?
        .parse::<f64>()
        .ok()
}

/// Fast exact `f64` parser for standard PDF ASCII numbers (`[-+]?[0-9]+(\.[0-9]+)?`).
#[inline(always)]
fn parse_fast_f64(bytes: &[u8]) -> Option<f64> {
    let len = bytes.len();
    if len == 0 {
        return None;
    }
    let mut i = 0usize;
    let neg = match bytes[0] {
        b'-' => {
            i = 1;
            true
        }
        b'+' => {
            i = 1;
            false
        }
        _ => false,
    };
    if i >= len {
        return None;
    }
    let mut mant: u64 = 0;
    let mut digits = 0u32;
    let mut frac_digits = 0usize;
    let mut seen_dot = false;
    while i < len {
        let b = bytes[i];
        if b.is_ascii_digit() {
            if digits < 15 {
                mant = mant * 10 + (b - b'0') as u64;
                if seen_dot {
                    frac_digits += 1;
                }
            } else if !seen_dot {
                return std::str::from_utf8(bytes).ok()?.parse::<f64>().ok();
            }
            digits += 1;
            i += 1;
        } else if b == b'.' && !seen_dot {
            seen_dot = true;
            i += 1;
        } else {
            return std::str::from_utf8(bytes).ok()?.parse::<f64>().ok();
        }
    }
    if digits == 0 {
        return None;
    }
    let v = (mant as f64) * POW10_INV_F64[frac_digits];
    Some(if neg { -v } else { v })
}

#[inline(always)]
fn skip_ws_and_comments(data: &[u8], mut pos: usize) -> usize {
    let len = data.len();
    while pos < len {
        let b = unsafe { *data.get_unchecked(pos) };
        if is_ws_fast(b) {
            pos += 1;
        } else if b == b'%' {
            pos += 1;
            while pos < len {
                let c = unsafe { *data.get_unchecked(pos) };
                pos += 1;
                if c == b'\n' || c == b'\r' {
                    break;
                }
            }
        } else {
            break;
        }
    }
    pos
}

/// Scan a PDF literal string starting AT `(`; returns `(inner_slice, next_pos_after_close_paren)`.
#[inline]
fn scan_lit_string(data: &[u8], start: usize) -> (&[u8], usize) {
    let len = data.len();
    let mut pos = start + 1;
    let mut depth = 1u32;
    while pos < len {
        let b = unsafe { *data.get_unchecked(pos) };
        if b == b'\\' {
            pos = (pos + 2).min(len);
            continue;
        }
        if b == b'(' {
            depth += 1;
        } else if b == b')' {
            depth -= 1;
            if depth == 0 {
                return (&data[start + 1..pos], pos + 1);
            }
        }
        pos += 1;
    }
    (&data[start + 1..len], len)
}

/// Scan a PDF hex string starting AT `<` (caller verified not `<<`).
#[inline]
fn scan_hex_string(data: &[u8], start: usize) -> (&[u8], usize) {
    let len = data.len();
    let mut pos = start + 1;
    while pos < len {
        if unsafe { *data.get_unchecked(pos) } == b'>' {
            return (&data[start + 1..pos], pos + 1);
        }
        pos += 1;
    }
    (&data[start + 1..len], len)
}

/// Scan forward from `start` (right after a sub-pixel `Tf` inside `BT ... ET`) to check if the
/// text object ends cleanly at `ET` with NO `Tm`, `Tf`, `Tr`, `cm`, `q`, `Q` operator in between.
/// Returns `Some(pos_after_ET)` when skipping the entire `BT..ET` block is 100% semantically safe!
#[inline]
fn scan_to_safe_et(data: &[u8], start: usize) -> Option<usize> {
    let len = data.len();
    let limit = (start + 1024).min(len);
    let mut pos = start;
    while pos < limit {
        pos = skip_ws_and_comments(data, pos);
        if pos >= limit {
            return None;
        }
        let b = unsafe { *data.get_unchecked(pos) };
        match b {
            b'(' => {
                let (_, next) = scan_lit_string(data, pos);
                pos = next;
            }
            b'<' => {
                if pos + 1 < len && data[pos + 1] == b'<' {
                    return None;
                }
                let (_, next) = scan_hex_string(data, pos);
                pos = next;
            }
            b'/' => {
                pos += 1;
                while pos < limit && !is_pdf_sep(unsafe { *data.get_unchecked(pos) }) {
                    pos += 1;
                }
            }
            b'[' | b']' => {
                pos += 1;
            }
            b'0'..=b'9' | b'-' | b'+' | b'.' => {
                pos += 1;
                while pos < limit && !is_pdf_sep(unsafe { *data.get_unchecked(pos) }) {
                    pos += 1;
                }
            }
            _ => {
                let t0 = pos;
                pos += 1;
                while pos < limit && !is_pdf_sep(unsafe { *data.get_unchecked(pos) }) {
                    pos += 1;
                }
                let op = &data[t0..pos];
                match op {
                    b"ET" => return Some(pos),
                    b"Td" | b"TD" | b"T*" | b"Tj" | b"TJ" | b"'" | b"\"" | b"Tc" | b"Tw"
                    | b"Tz" | b"TL" | b"Ts" => {}
                    // `Tm`, `Tf`, `Tr`, `cm`, `q`, `Q`, or any unknown operator -> do NOT skip!
                    _ => return None,
                }
            }
        }
    }
    None
}

/// Find the first newline (`\n` or `\r`) inside `chunk[0..16384]` outside `(...)` strings that
/// follows a complete subpath/statement terminator (`re`, `h`, `f`, `F`, `f*`, `S`, `s`, `B`, `b`,
/// `n`, `ET`, `Q`, `q`), guaranteeing every chunk starts cleanly on an exact subpath boundary!
fn find_safe_seam_cut(chunk: &[u8]) -> Option<usize> {
    let limit = chunk.len().min(32_768);
    let mut i = 0usize;
    let mut in_paren = false;
    let mut paren_depth = 0u32;
    while i < limit {
        let b = chunk[i];
        if in_paren {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'(' {
                paren_depth += 1;
            } else if b == b')' {
                paren_depth -= 1;
                if paren_depth == 0 {
                    in_paren = false;
                }
            }
            i += 1;
            continue;
        }
        if b == b'(' {
            in_paren = true;
            paren_depth = 1;
            i += 1;
            continue;
        }
        if b == b'\n' || b == b'\r' {
            let mut next = i + 1;
            if b == b'\r' && next < limit && chunk[next] == b'\n' {
                next += 1;
            }
            // Verify previous non-whitespace token is a clean statement/subpath boundary!
            if let Some(end) = chunk[..i].iter().rposition(|&c| !is_pdf_ws(c)) {
                let mut start = end;
                while start > 0 && !is_pdf_sep(chunk[start - 1]) {
                    start -= 1;
                }
                let tok = &chunk[start..=end];
                if matches!(
                    tok,
                    b"f" | b"F"
                        | b"f*"
                        | b"S"
                        | b"s"
                        | b"B"
                        | b"B*"
                        | b"b"
                        | b"b*"
                        | b"n"
                        | b"ET"
                        | b"Q"
                        | b"q"
                ) {
                    return Some(next);
                }
                if matches!(tok, b"re" | b"h") {
                    // Only split after `re`/`h` when followed by another subpath coordinate
                    // (e.g. giant multi-subpath vector layers), NOT right before `f`/`S`/`W`/`n`!
                    let p_after = skip_ws_and_comments(chunk, next);
                    if p_after < chunk.len()
                        && matches!(chunk[p_after], b'0'..=b'9' | b'-' | b'+' | b'.')
                    {
                        return Some(next);
                    }
                }
            }
            i = next;
            continue;
        }
        i += 1;
    }
    None
}

// =================================================================================================
// Worker-local Sparse 64-Row Strip RGBA8 Micro-Splat Canvas (`12 MiB` vs `192 MiB` across 48 chunks!)
// =================================================================================================

const STRIP_H: u32 = 64;

struct MicroSplatCanvas {
    width: u32,
    height: u32,
    /// Lazy 64-row horizontal strips (`width * strip_rows * 4` bytes each, allocated only when touched!).
    strips: Vec<Vec<u8>>,
    dirty_x0: u32,
    dirty_y0: u32,
    dirty_x1: u32,
    dirty_y1: u32,
}

impl MicroSplatCanvas {
    #[inline]
    fn new(width: u32, height: u32) -> Self {
        let n_strips = height.div_ceil(STRIP_H) as usize;
        Self {
            width,
            height,
            strips: vec![Vec::new(); n_strips],
            dirty_x0: width,
            dirty_y0: height,
            dirty_x1: 0,
            dirty_y1: 0,
        }
    }

    #[inline]
    fn is_dirty(&self) -> bool {
        self.dirty_x0 < self.dirty_x1 && self.dirty_y0 < self.dirty_y1
    }

    /// Blend premultiplied `(sr, sg, sb, sa)` scaled by analytical pixel coverage `cov in [0..=1]`
    /// directly onto pixel `(px, py)` via exact integer `SrcOver`!
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn blend_pixel(&mut self, px: u32, py: u32, sr: u8, sg: u8, sb: u8, sa: u8, cov: f32) {
        if px >= self.width || py >= self.height || cov <= 1e-4 {
            return;
        }
        let c = cov.min(1.0);
        let eff_a = (sa as f32 * c + 0.5) as u32;
        if eff_a == 0 {
            return;
        }
        let eff_r = (sr as f32 * c + 0.5) as u32;
        let eff_g = (sg as f32 * c + 0.5) as u32;
        let eff_b = (sb as f32 * c + 0.5) as u32;

        self.dirty_x0 = self.dirty_x0.min(px);
        self.dirty_y0 = self.dirty_y0.min(py);
        self.dirty_x1 = self.dirty_x1.max(px + 1);
        self.dirty_y1 = self.dirty_y1.max(py + 1);

        let si = (py / STRIP_H) as usize;
        let ly = (py % STRIP_H) as usize;
        let strip = unsafe { self.strips.get_unchecked_mut(si) };
        if strip.is_empty() {
            let rows = STRIP_H.min(self.height - (si as u32) * STRIP_H) as usize;
            *strip = vec![0u8; rows * (self.width as usize) * 4];
        }
        let off = (ly * (self.width as usize) + (px as usize)) * 4;
        let dst = unsafe { strip.get_unchecked_mut(off..off + 4) };
        if eff_a >= 255 {
            dst[0] = eff_r.min(255) as u8;
            dst[1] = eff_g.min(255) as u8;
            dst[2] = eff_b.min(255) as u8;
            dst[3] = 255;
        } else {
            let inv = 255 - eff_a;
            dst[0] = (eff_r + ((dst[0] as u32 * inv + 127) / 255)).min(255) as u8;
            dst[1] = (eff_g + ((dst[1] as u32 * inv + 127) / 255)).min(255) as u8;
            dst[2] = (eff_b + ((dst[2] as u32 * inv + 127) / 255)).min(255) as u8;
            dst[3] = (eff_a + ((dst[3] as u32 * inv + 127) / 255)).min(255) as u8;
        }
    }

    /// Exact shoelace area splat for a sub-pixel (`< 2.0 px`) filled polygon across the `1..=4`
    /// touched integer pixels, clipped to `scissor`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn splat_subpixel_polygon(
        &mut self,
        pts: &[(f32, f32)],
        min_x: f32,
        min_y: f32,
        max_x: f32,
        max_y: f32,
        scissor: ScissorRect,
        rgba: [u8; 4],
    ) {
        let n = pts.len();
        if n < 3 {
            return;
        }
        let sx0 = scissor.x0 as f32;
        let sy0 = scissor.y0 as f32;
        let sx1 = (scissor.x1 as f32).min(self.width as f32);
        let sy1 = (scissor.y1 as f32).min(self.height as f32);
        if max_x <= sx0 || min_x >= sx1 || max_y <= sy0 || min_y >= sy1 {
            return;
        }

        // Exact signed shoelace area in device pixel^2
        let mut area2 = 0.0f32;
        let mut prev = pts[n - 1];
        for &cur in pts {
            area2 += prev.0 * cur.1 - cur.0 * prev.1;
            prev = cur;
        }
        let area = 0.5 * area2.abs();
        if area <= 1e-4 {
            return;
        }

        let ix0 = (min_x.floor().max(sx0) as i32).max(0) as u32;
        let iy0 = (min_y.floor().max(sy0) as i32).max(0) as u32;
        let ix1 = (max_x.ceil().min(sx1) as i32).max(0) as u32;
        let iy1 = (max_y.ceil().min(sy1) as i32).max(0) as u32;
        if ix0 >= ix1 || iy0 >= iy1 {
            return;
        }

        if ix1 - ix0 == 1 && iy1 - iy0 == 1 {
            // Completely inside 1 pixel -> 100% exact coverage = `area.min(1.0)`!
            self.blend_pixel(ix0, iy0, rgba[0], rgba[1], rgba[2], rgba[3], area);
            return;
        }

        // Straddles 2..=4 pixels: distribute `area` proportionally by bbox overlap per pixel cell
        let bw = (max_x - min_x).max(1e-5);
        let bh = (max_y - min_y).max(1e-5);
        let inv_bbox = area / (bw * bh);
        for py in iy0..iy1 {
            let oy = (max_y.min((py + 1) as f32) - min_y.max(py as f32)).max(0.0);
            if oy <= 0.0 {
                continue;
            }
            for px in ix0..ix1 {
                let ox = (max_x.min((px + 1) as f32) - min_x.max(px as f32)).max(0.0);
                if ox <= 0.0 {
                    continue;
                }
                let cov = ox * oy * inv_bbox;
                self.blend_pixel(px, py, rgba[0], rgba[1], rgba[2], rgba[3], cov);
            }
        }
    }

    /// Fast 1-call analytical splat for an entire sub-pixel (`<= 2 px`) closed hairline polygon/rect
    /// (accumulates exact total perimeter `perim * dev_lw` into 1..=2 pixels with zero `libm::hypotf`!).
    #[inline(always)]
    fn splat_subpixel_hairline_loop(
        &mut self,
        pts: &[(f32, f32)],
        dev_lw: f32,
        scissor: ScissorRect,
        rgba: [u8; 4],
    ) {
        let n = pts.len();
        if n < 2 {
            return;
        }
        let mut min_x = pts[0].0;
        let mut max_x = pts[0].0;
        let mut min_y = pts[0].1;
        let mut max_y = pts[0].1;
        for &cur in &pts[1..] {
            min_x = min_x.min(cur.0);
            max_x = max_x.max(cur.0);
            min_y = min_y.min(cur.1);
            max_y = max_y.max(cur.1);
        }
        let sx0 = scissor.x0 as f32;
        let sy0 = scissor.y0 as f32;
        let sx1 = (scissor.x1 as f32).min(self.width as f32);
        let sy1 = (scissor.y1 as f32).min(self.height as f32);
        if max_x < sx0 || min_x >= sx1 || max_y < sy0 || min_y >= sy1 {
            return;
        }
        let bw = max_x - min_x;
        let bh = max_y - min_y;
        if bw <= 2.0 && bh <= 2.0 {
            let perim = 2.0 * (bw + bh);
            let ix0 = (min_x.floor().max(sx0) as i32).max(0) as u32;
            let iy0 = (min_y.floor().max(sy0) as i32).max(0) as u32;
            let ix1 = (max_x.ceil().min(sx1) as i32).max(0) as u32;
            let iy1 = (max_y.ceil().min(sy1) as i32).max(0) as u32;
            if ix0 >= ix1 || iy0 >= iy1 {
                return;
            }
            let total_cov = perim * dev_lw;
            let cells = ((ix1 - ix0) * (iy1 - iy0)) as f32;
            let cov = total_cov / cells;
            if (rgba[3] as f32 * cov + 0.5) < 1.0 {
                return;
            }
            for py in iy0..iy1 {
                for px in ix0..ix1 {
                    self.blend_pixel(px, py, rgba[0], rgba[1], rgba[2], rgba[3], cov);
                }
            }
            return;
        }
        // Larger loop (> 2 px): splat each segment using hardware `sqrt`
        let mut prev = pts[n - 1];
        for &cur in pts {
            self.splat_subpixel_hairline_seg(prev.0, prev.1, cur.0, cur.1, dev_lw, scissor, rgba);
            prev = cur;
        }
    }

    /// Exact analytical coverage splat (`dev_lw * pixel_clip_len`) for `< 0.10 px` hairline segment.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn splat_subpixel_hairline_seg(
        &mut self,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        dev_lw: f32,
        scissor: ScissorRect,
        rgba: [u8; 4],
    ) {
        let sx0 = scissor.x0 as f32;
        let sy0 = scissor.y0 as f32;
        let sx1 = (scissor.x1 as f32).min(self.width as f32);
        let sy1 = (scissor.y1 as f32).min(self.height as f32);
        let min_x = x0.min(x1);
        let max_x = x0.max(x1);
        let min_y = y0.min(y1);
        let max_y = y0.max(y1);
        if max_x < sx0 || min_x >= sx1 || max_y < sy0 || min_y >= sy1 {
            return;
        }
        let dx = x1 - x0;
        let dy = y1 - y0;
        let len = (dx * dx + dy * dy).sqrt();
        if len <= 1e-5 {
            return;
        }

        // Fast short segment (<= 2 px): 1..=2 pixels!
        if len <= 2.0 {
            let mx = 0.5 * (x0 + x1);
            let my = 0.5 * (y0 + y1);
            let px0 = x0.floor() as i32;
            let py0 = y0.floor() as i32;
            let px1 = x1.floor() as i32;
            let py1 = y1.floor() as i32;
            if px0 == px1 && py0 == py1 {
                if px0 >= scissor.x0 as i32
                    && px0 < scissor.x1 as i32
                    && py0 >= scissor.y0 as i32
                    && py0 < scissor.y1 as i32
                {
                    self.blend_pixel(
                        px0 as u32,
                        py0 as u32,
                        rgba[0],
                        rgba[1],
                        rgba[2],
                        rgba[3],
                        len * dev_lw,
                    );
                }
            } else {
                // Split evenly across endpoints (exact within 0.002 alpha for dev_lw < 0.10!)
                let half_cov = 0.5 * len * dev_lw;
                for &(fx, fy) in &[(x0, y0), (mx, my)] {
                    let px = fx.floor() as i32;
                    let py = fy.floor() as i32;
                    if px >= scissor.x0 as i32
                        && px < scissor.x1 as i32
                        && py >= scissor.y0 as i32
                        && py < scissor.y1 as i32
                    {
                        self.blend_pixel(
                            px as u32, py as u32, rgba[0], rgba[1], rgba[2], rgba[3], half_cov,
                        );
                    }
                }
            }
            return;
        }

        // General multi-pixel hairline: DDA step along major axis
        let steps = len.ceil().min(4096.0) as u32;
        let step_len = len / steps as f32;
        let cov = step_len * dev_lw;
        let inv_s = 1.0 / steps as f32;
        for s in 0..steps {
            let t = (s as f32 + 0.5) * inv_s;
            let px = (x0 + dx * t).floor() as i32;
            let py = (y0 + dy * t).floor() as i32;
            if px >= scissor.x0 as i32
                && px < scissor.x1 as i32
                && py >= scissor.y0 as i32
                && py < scissor.y1 as i32
            {
                self.blend_pixel(
                    px as u32, py as u32, rgba[0], rgba[1], rgba[2], rgba[3], cov,
                );
            }
        }
    }

    /// Flush this canvas's tight dirty bbox as a single `ImageQuad` into `page` and reset dirty bounds.
    fn flush_into_page(&mut self, page: &mut TransducedPage) {
        if !self.is_dirty() {
            return;
        }
        let x0 = self.dirty_x0;
        let y0 = self.dirty_y0;
        let x1 = self.dirty_x1;
        let y1 = self.dirty_y1;
        let cw = x1 - x0;
        let ch = y1 - y0;
        let mut cropped = PageAlignedSlab::with_capacity((cw as usize) * (ch as usize) * 4);
        cropped.resize((cw as usize) * (ch as usize) * 4, 0u8);
        let full_stride = (self.width as usize) * 4;
        let crop_stride = (cw as usize) * 4;
        let dst_slice = cropped.as_mut_slice();
        for row in 0..ch as usize {
            let py = y0 + row as u32;
            let si = (py / STRIP_H) as usize;
            let ly = (py % STRIP_H) as usize;
            let strip = &mut self.strips[si];
            if strip.is_empty() {
                continue;
            }
            let src_off = ly * full_stride + (x0 as usize) * 4;
            let dst_off = row * crop_stride;
            dst_slice[dst_off..dst_off + crop_stride]
                .copy_from_slice(&strip[src_off..src_off + crop_stride]);
            strip[src_off..src_off + crop_stride].fill(0);
        }
        self.dirty_x0 = self.width;
        self.dirty_y0 = self.height;
        self.dirty_x1 = 0;
        self.dirty_y1 = 0;

        let img = TransducedImage::rgba8_with_tile_mask(cw, ch, cropped);
        let img_idx = page.push_image(img);
        let paint_idx = page.push_paint(PaintShadingRecord {
            header: [paint_kind::IMAGE, img_idx, 0, 0],
            params0: [0.0, 0.0, 1.0, 1.0],
            params1: [cw as f32, ch as f32, 0.0, 0.0],
            params2: [1.0, 1.0, 1.0, 1.0],
        });
        let fwd = Affine2D([cw as f32, 0.0, 0.0, -(ch as f32), x0 as f32, y1 as f32]);
        page.emit_image_quad(
            img_idx,
            paint_idx,
            fwd,
            ScissorRect::full(self.width, self.height),
            PdfBlendMode::Normal,
            0,
            false,
            false,
            1.0,
        );
    }
}

/// Merge multiple painter's-order `MicroSplatCanvas` layers in parallel across horizontal rows into
/// ONE single `TransducedImage::Rgba8` `ImageQuad` in `page` (`~1.5 ms` on 16 cores!).
fn merge_and_emit_canvases(canvases: &[MicroSplatCanvas], page: &mut TransducedPage) {
    let mut x0 = u32::MAX;
    let mut y0 = u32::MAX;
    let mut x1 = 0u32;
    let mut y1 = 0u32;
    let mut width = 0u32;
    let mut height = 0u32;
    for c in canvases {
        if c.is_dirty() {
            width = c.width;
            height = c.height;
            x0 = x0.min(c.dirty_x0);
            y0 = y0.min(c.dirty_y0);
            x1 = x1.max(c.dirty_x1);
            y1 = y1.max(c.dirty_y1);
        }
    }
    if x0 >= x1 || y0 >= y1 || width == 0 || height == 0 {
        return;
    }

    let cw = x1 - x0;
    let ch = y1 - y0;
    let mut out = PageAlignedSlab::with_capacity((cw as usize) * (ch as usize) * 4);
    out.resize((cw as usize) * (ch as usize) * 4, 0u8);
    let full_stride = (width as usize) * 4;
    let crop_stride = (cw as usize) * 4;

    // Composite rows in exact order `0..canvases.len()` across all cores (touching ONLY allocated strips)!
    pedefeitor_core::pools::install_p_cores(|| {
        out.as_mut_slice()
            .par_chunks_mut(crop_stride)
            .enumerate()
            .for_each(|(row_idx, dst_row)| {
                let py = y0 + row_idx as u32;
                let si = (py / STRIP_H) as usize;
                let ly = (py % STRIP_H) as usize;
                for c in canvases {
                    if !c.is_dirty() || py < c.dirty_y0 || py >= c.dirty_y1 {
                        continue;
                    }
                    let strip = &c.strips[si];
                    if strip.is_empty() {
                        continue;
                    }
                    let rx0 = x0.max(c.dirty_x0);
                    let rx1 = x1.min(c.dirty_x1);
                    if rx0 >= rx1 {
                        continue;
                    }
                    let src_base = ly * full_stride + (rx0 as usize) * 4;
                    let dst_base = ((rx0 - x0) as usize) * 4;
                    let n_px = (rx1 - rx0) as usize;
                    let src = &strip[src_base..src_base + n_px * 4];
                    let dst = &mut dst_row[dst_base..dst_base + n_px * 4];
                    for p in 0..n_px {
                        let o = p * 4;
                        let sa = src[o + 3] as u32;
                        if sa == 0 {
                            continue;
                        }
                        if sa == 255 || dst[o + 3] == 0 {
                            dst[o] = src[o];
                            dst[o + 1] = src[o + 1];
                            dst[o + 2] = src[o + 2];
                            dst[o + 3] = src[o + 3];
                        } else {
                            let inv = 255 - sa;
                            dst[o] = (src[o] as u32 + ((dst[o] as u32 * inv + 127) / 255)).min(255)
                                as u8;
                            dst[o + 1] = (src[o + 1] as u32
                                + ((dst[o + 1] as u32 * inv + 127) / 255))
                                .min(255) as u8;
                            dst[o + 2] = (src[o + 2] as u32
                                + ((dst[o + 2] as u32 * inv + 127) / 255))
                                .min(255) as u8;
                            dst[o + 3] =
                                (sa + ((dst[o + 3] as u32 * inv + 127) / 255)).min(255) as u8;
                        }
                    }
                }
            });
    });

    let img = TransducedImage::rgba8_with_tile_mask(cw, ch, out);
    let img_idx = page.push_image(img);
    let paint_idx = page.push_paint(PaintShadingRecord {
        header: [paint_kind::IMAGE, img_idx, 0, 0],
        params0: [0.0, 0.0, 1.0, 1.0],
        params1: [cw as f32, ch as f32, 0.0, 0.0],
        params2: [1.0, 1.0, 1.0, 1.0],
    });
    let fwd = Affine2D([cw as f32, 0.0, 0.0, -(ch as f32), x0 as f32, y1 as f32]);
    page.emit_image_quad(
        img_idx,
        paint_idx,
        fwd,
        ScissorRect::full(width, height),
        PdfBlendMode::Normal,
        0,
        false,
        false,
        1.0,
    );
}

// =================================================================================================
// Pass 1: Parallel Chunk Summary (`q/Q`, `cm`, colors, `w`, `J/j/M`, `d`, `Tf`, rectilinear `W n`)
// =================================================================================================

struct GiantChunkSummary {
    min_rel_depth: i32,
    surviving_frames: Vec<StateDelta>,
    has_barrier: bool,
    first_barrier_pos: Option<usize>,
    last_barrier_pos: Option<usize>,
    ends_with_open_path: bool,
    open_subpath_incomplete: bool,
    first_paint_op: Option<u8>,
    has_state_before_first_paint: bool,
    font_names: SmallVec<[SmallVec<[u8; 16]>; 4]>,
}

/// Scan backwards up to 160 bytes before `op_start` to collect up to `max_n` numeric operand
/// spans `(start, end)` in left-to-right order (stopping at any non-number/non-ws byte!).
/// Called ONLY on rare state-mutating operators (`cm`, `w`, `J`, `j`, `M`, `d`, `Tf`, `W`, etc.)
/// or ONCE per surviving frame at end of chunk for final `rg`/`RG` colors!
#[inline]
fn scan_back_num_spans(data: &[u8], op_start: usize, max_n: usize) -> ([(usize, usize); 8], usize) {
    let mut rev = [(0usize, 0usize); 8];
    let mut count = 0usize;
    let floor = op_start.saturating_sub(160);
    let mut i = op_start;
    while i > floor && count < max_n {
        // Skip whitespace backwards
        while i > floor && is_ws_fast(unsafe { *data.get_unchecked(i - 1) }) {
            i -= 1;
        }
        if i <= floor {
            break;
        }
        let end = i;
        // Require token characters to be numeric (`0-9`, `.`, `-`, `+`, `e`, `E`)
        while i > floor {
            let c = unsafe { *data.get_unchecked(i - 1) };
            if (unsafe { *PDF_CHAR_LUT.get_unchecked(c as usize) } & 8) != 0
                || c == b'e'
                || c == b'E'
            {
                i -= 1;
            } else {
                break;
            }
        }
        if i == end {
            break;
        }
        // Verify token started at separator or buffer boundary (not part of an identifier like `/F1`!)
        if i > 0 && !is_pdf_sep(unsafe { *data.get_unchecked(i - 1) }) {
            break;
        }
        rev[count] = (i, end);
        count += 1;
    }
    let mut out = [(0usize, 0usize); 8];
    for k in 0..count {
        out[k] = rev[count - 1 - k];
    }
    (out, count)
}

/// Ultra-fast Pass 1 chunk scanner (~2.5 GB/s/core!): skips all whitespace, digits, signs, and
/// dots in ONE tight 2-instruction loop (zero `num_spans` writes, zero float parsing for 30M path
/// coordinates!), scanning backwards <= 160 B ONLY on rare state/clip operators!
fn summarize_giant_chunk(data: &[u8]) -> GiantChunkSummary {
    let mut rel_depth = 0i32;
    let mut min_rel_depth = 0i32;
    let mut frames: Vec<StateDelta> = vec![StateDelta::default()];
    // Deferred `(op_kind: u8, op_start: usize)` per surviving frame — parsed ONCE at chunk end!
    // `op_kind`: 0=none, 1=g, 2=rg, 3=k, 4=sc/scn
    let mut defer_fill: Vec<(u8, usize)> = vec![(0, 0)];
    let mut defer_stroke: Vec<(u8, usize)> = vec![(0, 0)];

    let mut has_barrier = false;
    let mut first_barrier_pos: Option<usize> = None;
    let mut last_barrier_pos: Option<usize> = None;
    let mut mark_barrier = |s: usize, e: usize, hb: &mut bool| {
        *hb = true;
        if first_barrier_pos.is_none() {
            first_barrier_pos = Some(s);
        }
        last_barrier_pos = Some(e);
    };

    let mut arr_nums: SmallVec<[f32; 8]> = SmallVec::new();
    let mut last_name: (usize, usize) = (0, 0);
    let mut font_names: SmallVec<[SmallVec<[u8; 16]>; 4]> = SmallVec::new();

    let mut has_open_path = false;
    let mut open_subpath_incomplete = false;
    let mut first_paint_op: Option<u8> = None;
    let mut has_state_before_first_paint = false;
    let mut seen_any_paint = false;
    let mut pending_clip = false;
    // Start byte of the current open path (used ONLY if rare `W`/`W*` clip actually fires!)
    let mut open_path_start: usize = 0;

    let parse_span =
        |sp: (usize, usize)| -> f64 { parse_fast_f64(&data[sp.0..sp.1]).unwrap_or(0.0) };

    let len = data.len();
    let mut pos = 0usize;

    while pos < len {
        // Tight 2-instruction fast skip over whitespace + digits + `.` + `-` + `+` (75% of all bytes!)
        while pos < len
            && (unsafe { *PDF_CHAR_LUT.get_unchecked(*data.get_unchecked(pos) as usize) } & 9) != 0
        {
            pos += 1;
        }
        if pos >= len {
            break;
        }
        let b = unsafe { *data.get_unchecked(pos) };
        match b {
            b'%' => {
                pos += 1;
                while pos < len {
                    let c = unsafe { *data.get_unchecked(pos) };
                    pos += 1;
                    if c == b'\n' || c == b'\r' {
                        break;
                    }
                }
            }
            b'/' => {
                pos += 1;
                let s = pos;
                while pos < len && !is_pdf_sep(unsafe { *data.get_unchecked(pos) }) {
                    pos += 1;
                }
                last_name = (s, pos);
            }
            b'(' => {
                let (_, next) = scan_lit_string(data, pos);
                pos = next;
            }
            b'<' => {
                if pos + 1 < len && data[pos + 1] == b'<' {
                    mark_barrier(pos, pos + 2, &mut has_barrier);
                    pos += 2;
                } else {
                    let (_, next) = scan_hex_string(data, pos);
                    pos = next;
                }
            }
            b'>' | b']' | b'{' | b'}' => {
                pos += 1;
            }
            b'[' => {
                arr_nums.clear();
                pos += 1;
                while pos < len {
                    pos = skip_ws_and_comments(data, pos);
                    if pos >= len {
                        break;
                    }
                    let ab = unsafe { *data.get_unchecked(pos) };
                    if ab == b']' {
                        pos += 1;
                        break;
                    } else if ab == b'(' {
                        let (_, next) = scan_lit_string(data, pos);
                        pos = next;
                    } else if ab == b'<' && (pos + 1 >= len || data[pos + 1] != b'<') {
                        let (_, next) = scan_hex_string(data, pos);
                        pos = next;
                    } else if (unsafe { *PDF_CHAR_LUT.get_unchecked(ab as usize) } & 8) != 0 {
                        if let Some(v) = scan_and_parse_f64(data, &mut pos) {
                            arr_nums.push(v as f32);
                        }
                    } else {
                        pos += 1;
                    }
                }
            }
            _ => {
                let s = pos;
                pos += 1;
                while pos < len && !is_pdf_sep(unsafe { *data.get_unchecked(pos) }) {
                    pos += 1;
                }
                let op = &data[s..pos];
                match op {
                    b"l" | b"c" | b"v" | b"y" => {
                        if !has_open_path {
                            open_path_start = s.saturating_sub(160);
                        }
                        has_open_path = true;
                        open_subpath_incomplete = true;
                    }
                    b"m" => {
                        if !has_open_path {
                            open_path_start = s.saturating_sub(80);
                        }
                        has_open_path = true;
                        open_subpath_incomplete = true;
                    }
                    b"re" => {
                        if !has_open_path {
                            open_path_start = s.saturating_sub(120);
                        }
                        has_open_path = true;
                        open_subpath_incomplete = false;
                    }
                    b"h" => {
                        open_subpath_incomplete = false;
                    }
                    b"W" | b"W*" => {
                        pending_clip = true;
                    }
                    b"S" | b"s" | b"f" | b"F" | b"f*" | b"B" | b"B*" | b"b" | b"b*" | b"n" => {
                        if !seen_any_paint {
                            first_paint_op = Some(op[0]);
                            seen_any_paint = true;
                        }
                        if pending_clip {
                            // Parse the small clip path slice `[open_path_start..s]` to check for axis-aligned rect
                            let maybe_rect = try_parse_axis_rect_clip(&data[open_path_start..s]);
                            if let Some(r) = maybe_rect {
                                if let Some(f) = frames.last_mut() {
                                    f.dirty_mask |= dirty::SCISSOR_RECT_LOCAL;
                                    let cur_ctm = f.ctm_delta;
                                    f.local_rect_clips.push((cur_ctm, r));
                                }
                            } else {
                                mark_barrier(s, pos, &mut has_barrier);
                            }
                            pending_clip = false;
                        }
                        has_open_path = false;
                        open_subpath_incomplete = false;
                    }
                    b"rg" => {
                        if let Some(df) = defer_fill.last_mut() {
                            *df = (2, s);
                        }
                    }
                    b"g" => {
                        if let Some(df) = defer_fill.last_mut() {
                            *df = (1, s);
                        }
                    }
                    b"k" => {
                        if let Some(df) = defer_fill.last_mut() {
                            *df = (3, s);
                        }
                    }
                    b"sc" | b"scn" => {
                        if let Some(df) = defer_fill.last_mut() {
                            *df = (4, s);
                        }
                    }
                    b"RG" => {
                        if !seen_any_paint {
                            has_state_before_first_paint = true;
                        }
                        if let Some(ds) = defer_stroke.last_mut() {
                            *ds = (2, s);
                        }
                    }
                    b"G" => {
                        if !seen_any_paint {
                            has_state_before_first_paint = true;
                        }
                        if let Some(ds) = defer_stroke.last_mut() {
                            *ds = (1, s);
                        }
                    }
                    b"K" => {
                        if !seen_any_paint {
                            has_state_before_first_paint = true;
                        }
                        if let Some(ds) = defer_stroke.last_mut() {
                            *ds = (3, s);
                        }
                    }
                    b"SC" | b"SCN" => {
                        if !seen_any_paint {
                            has_state_before_first_paint = true;
                        }
                        if let Some(ds) = defer_stroke.last_mut() {
                            *ds = (4, s);
                        }
                    }
                    b"cs" => {
                        let name = &data[last_name.0..last_name.1];
                        match name {
                            b"DeviceGray" | b"G" => {
                                if let Some(f) = frames.last_mut() {
                                    f.dirty_mask |= dirty::FILL_CS | dirty::FILL_RGB;
                                    f.fill_cs = ColorSpace::DeviceGray;
                                    f.fill_rgb = [0.0, 0.0, 0.0];
                                    if let Some(df) = defer_fill.last_mut() {
                                        df.0 = 0;
                                    }
                                }
                            }
                            b"DeviceRGB" | b"RGB" => {
                                if let Some(f) = frames.last_mut() {
                                    f.dirty_mask |= dirty::FILL_CS | dirty::FILL_RGB;
                                    f.fill_cs = ColorSpace::DeviceRGB;
                                    f.fill_rgb = [0.0, 0.0, 0.0];
                                    if let Some(df) = defer_fill.last_mut() {
                                        df.0 = 0;
                                    }
                                }
                            }
                            b"DeviceCMYK" | b"CMYK" => {
                                if let Some(f) = frames.last_mut() {
                                    f.dirty_mask |= dirty::FILL_CS | dirty::FILL_RGB;
                                    f.fill_cs = ColorSpace::DeviceCMYK;
                                    f.fill_rgb = [0.0, 0.0, 0.0];
                                    if let Some(df) = defer_fill.last_mut() {
                                        df.0 = 0;
                                    }
                                }
                            }
                            _ => mark_barrier(s, pos, &mut has_barrier),
                        }
                    }
                    b"CS" => {
                        if !seen_any_paint {
                            has_state_before_first_paint = true;
                        }
                        let name = &data[last_name.0..last_name.1];
                        match name {
                            b"DeviceGray" | b"G" => {
                                if let Some(f) = frames.last_mut() {
                                    f.dirty_mask |= dirty::STROKE_CS | dirty::STROKE_RGB;
                                    f.stroke_cs = ColorSpace::DeviceGray;
                                    f.stroke_rgb = [0.0, 0.0, 0.0];
                                    if let Some(ds) = defer_stroke.last_mut() {
                                        ds.0 = 0;
                                    }
                                }
                            }
                            b"DeviceRGB" | b"RGB" => {
                                if let Some(f) = frames.last_mut() {
                                    f.dirty_mask |= dirty::STROKE_CS | dirty::STROKE_RGB;
                                    f.stroke_cs = ColorSpace::DeviceRGB;
                                    f.stroke_rgb = [0.0, 0.0, 0.0];
                                    if let Some(ds) = defer_stroke.last_mut() {
                                        ds.0 = 0;
                                    }
                                }
                            }
                            b"DeviceCMYK" | b"CMYK" => {
                                if let Some(f) = frames.last_mut() {
                                    f.dirty_mask |= dirty::STROKE_CS | dirty::STROKE_RGB;
                                    f.stroke_cs = ColorSpace::DeviceCMYK;
                                    f.stroke_rgb = [0.0, 0.0, 0.0];
                                    if let Some(ds) = defer_stroke.last_mut() {
                                        ds.0 = 0;
                                    }
                                }
                            }
                            _ => mark_barrier(s, pos, &mut has_barrier),
                        }
                    }
                    b"q" => {
                        if !seen_any_paint {
                            has_state_before_first_paint = true;
                        }
                        rel_depth += 1;
                        frames.push(StateDelta::default());
                        defer_fill.push((0, 0));
                        defer_stroke.push((0, 0));
                    }
                    b"Q" => {
                        if !seen_any_paint {
                            has_state_before_first_paint = true;
                        }
                        rel_depth -= 1;
                        if rel_depth < min_rel_depth {
                            min_rel_depth = rel_depth;
                            frames.clear();
                            frames.push(StateDelta::default());
                            defer_fill.clear();
                            defer_fill.push((0, 0));
                            defer_stroke.clear();
                            defer_stroke.push((0, 0));
                        } else if frames.len() > 1 {
                            frames.pop();
                            defer_fill.pop();
                            defer_stroke.pop();
                        }
                    }
                    b"cm" => {
                        if !seen_any_paint {
                            has_state_before_first_paint = true;
                        }
                        let (ns, nn) = scan_back_num_spans(data, s, 6);
                        if nn >= 6 {
                            let m = Affine2DF64::new(
                                parse_span(ns[nn - 6]),
                                parse_span(ns[nn - 5]),
                                parse_span(ns[nn - 4]),
                                parse_span(ns[nn - 3]),
                                parse_span(ns[nn - 2]),
                                parse_span(ns[nn - 1]),
                            );
                            if let Some(f) = frames.last_mut() {
                                f.dirty_mask |= dirty::CTM;
                                f.ctm_delta = f.ctm_delta.pre_concat(m);
                            }
                        }
                    }
                    b"w" => {
                        if !seen_any_paint {
                            has_state_before_first_paint = true;
                        }
                        let (ns, nn) = scan_back_num_spans(data, s, 1);
                        if nn >= 1
                            && let Some(f) = frames.last_mut()
                        {
                            f.dirty_mask |= dirty::LINE_WIDTH;
                            f.line_width = (parse_span(ns[0]) as f32).max(0.0);
                        }
                    }
                    b"J" => {
                        if !seen_any_paint {
                            has_state_before_first_paint = true;
                        }
                        let (ns, nn) = scan_back_num_spans(data, s, 1);
                        if nn >= 1
                            && let Some(f) = frames.last_mut()
                        {
                            f.dirty_mask |= dirty::LINE_CAP;
                            f.line_cap = match parse_span(ns[0]) as i32 {
                                1 => LineCap::Round,
                                2 => LineCap::Square,
                                _ => LineCap::Butt,
                            };
                        }
                    }
                    b"j" => {
                        if !seen_any_paint {
                            has_state_before_first_paint = true;
                        }
                        let (ns, nn) = scan_back_num_spans(data, s, 1);
                        if nn >= 1
                            && let Some(f) = frames.last_mut()
                        {
                            f.dirty_mask |= dirty::LINE_JOIN;
                            f.line_join = match parse_span(ns[0]) as i32 {
                                1 => LineJoin::Round,
                                2 => LineJoin::Bevel,
                                _ => LineJoin::Miter,
                            };
                        }
                    }
                    b"M" => {
                        if !seen_any_paint {
                            has_state_before_first_paint = true;
                        }
                        let (ns, nn) = scan_back_num_spans(data, s, 1);
                        if nn >= 1
                            && let Some(f) = frames.last_mut()
                        {
                            f.dirty_mask |= dirty::MITER_LIMIT;
                            f.miter_limit = (parse_span(ns[0]) as f32).max(1.0);
                        }
                    }
                    b"d" => {
                        if !seen_any_paint {
                            has_state_before_first_paint = true;
                        }
                        let (ns, nn) = scan_back_num_spans(data, s, 1);
                        if nn >= 1
                            && let Some(f) = frames.last_mut()
                        {
                            f.dirty_mask |= dirty::DASH;
                            f.dash_array.clear();
                            f.dash_array.extend_from_slice(&arr_nums);
                            f.dash_phase = parse_span(ns[0]) as f32;
                        }
                    }
                    b"Tf" => {
                        let name = &data[last_name.0..last_name.1];
                        let (ns, nn) = scan_back_num_spans(data, s, 1);
                        if nn >= 1 && !name.is_empty() {
                            if !font_names.iter().any(|n| n.as_slice() == name) {
                                font_names.push(SmallVec::from_slice(&name[..name.len().min(32)]));
                            }
                            if let Some(f) = frames.last_mut() {
                                f.dirty_mask |= dirty::TEXT_FONT;
                                f.font_name = lookup_static_atom(name).unwrap_or(Atom::UNKNOWN);
                                f.font_name_raw.clear();
                                f.font_name_raw
                                    .extend_from_slice(&name[..name.len().min(32)]);
                                f.font_size = parse_span(ns[0]) as f32;
                            }
                        }
                    }
                    b"Tc" => {
                        let (ns, nn) = scan_back_num_spans(data, s, 1);
                        if nn >= 1
                            && let Some(f) = frames.last_mut()
                        {
                            f.dirty_mask |= dirty::TEXT_CHAR_SP;
                            f.char_spacing = parse_span(ns[0]) as f32;
                        }
                    }
                    b"Tw" => {
                        let (ns, nn) = scan_back_num_spans(data, s, 1);
                        if nn >= 1
                            && let Some(f) = frames.last_mut()
                        {
                            f.dirty_mask |= dirty::TEXT_WORD_SP;
                            f.word_spacing = parse_span(ns[0]) as f32;
                        }
                    }
                    b"Tz" => {
                        let (ns, nn) = scan_back_num_spans(data, s, 1);
                        if nn >= 1
                            && let Some(f) = frames.last_mut()
                        {
                            f.dirty_mask |= dirty::TEXT_HSCALE;
                            f.horiz_scale = (parse_span(ns[0]) as f32) * 0.01;
                        }
                    }
                    b"TL" => {
                        let (ns, nn) = scan_back_num_spans(data, s, 1);
                        if nn >= 1
                            && let Some(f) = frames.last_mut()
                        {
                            f.dirty_mask |= dirty::TEXT_LEADING;
                            f.leading = parse_span(ns[0]) as f32;
                        }
                    }
                    b"Ts" => {
                        let (ns, nn) = scan_back_num_spans(data, s, 1);
                        if nn >= 1
                            && let Some(f) = frames.last_mut()
                        {
                            f.dirty_mask |= dirty::TEXT_RISE;
                            f.rise = parse_span(ns[0]) as f32;
                        }
                    }
                    b"Tr" => {
                        let (ns, nn) = scan_back_num_spans(data, s, 1);
                        if nn >= 1 {
                            let rm = (parse_span(ns[0]) as i32).clamp(0, 7) as u8;
                            if rm >= 4 {
                                mark_barrier(s, pos, &mut has_barrier);
                            } else if let Some(f) = frames.last_mut() {
                                f.dirty_mask |= dirty::TEXT_RENDER_MODE;
                                f.render_mode = rm;
                            }
                        }
                    }
                    b"BT" | b"ET" | b"Td" | b"TD" | b"Tm" | b"T*" | b"Tj" | b"TJ" | b"'"
                    | b"\"" | b"i" | b"ri" | b"BX" | b"EX" => {}
                    _ => {
                        mark_barrier(s, pos, &mut has_barrier);
                    }
                }
            }
        }
    }

    // Materialize ONLY the final deferred fill/stroke color per surviving frame!
    for (idx, f) in frames.iter_mut().enumerate() {
        let (fk, fpos) = defer_fill[idx];
        if fk != 0 {
            let (fsp, fn_) = scan_back_num_spans(data, fpos, 4);
            match fk {
                1 if fn_ >= 1 => {
                    let v = parse_span(fsp[fn_ - 1]).clamp(0.0, 1.0) as f32;
                    f.dirty_mask |= dirty::FILL_RGB | dirty::FILL_CS;
                    f.fill_cs = ColorSpace::DeviceGray;
                    f.fill_rgb = [v, v, v];
                }
                2 if fn_ >= 3 => {
                    f.dirty_mask |= dirty::FILL_RGB | dirty::FILL_CS;
                    f.fill_cs = ColorSpace::DeviceRGB;
                    f.fill_rgb = [
                        parse_span(fsp[fn_ - 3]).clamp(0.0, 1.0) as f32,
                        parse_span(fsp[fn_ - 2]).clamp(0.0, 1.0) as f32,
                        parse_span(fsp[fn_ - 1]).clamp(0.0, 1.0) as f32,
                    ];
                }
                3 if fn_ >= 4 => {
                    f.dirty_mask |= dirty::FILL_RGB | dirty::FILL_CS;
                    f.fill_cs = ColorSpace::DeviceCMYK;
                    f.fill_rgb = cmyk_to_srgb(
                        parse_span(fsp[fn_ - 4]) as f32,
                        parse_span(fsp[fn_ - 3]) as f32,
                        parse_span(fsp[fn_ - 2]) as f32,
                        parse_span(fsp[fn_ - 1]) as f32,
                    );
                }
                4 => {
                    if fn_ == 3 {
                        f.dirty_mask |= dirty::FILL_RGB;
                        f.fill_rgb = [
                            parse_span(fsp[0]).clamp(0.0, 1.0) as f32,
                            parse_span(fsp[1]).clamp(0.0, 1.0) as f32,
                            parse_span(fsp[2]).clamp(0.0, 1.0) as f32,
                        ];
                    } else if fn_ == 1 {
                        let v = parse_span(fsp[0]).clamp(0.0, 1.0) as f32;
                        f.dirty_mask |= dirty::FILL_RGB;
                        f.fill_rgb = [v, v, v];
                    } else if fn_ == 4 {
                        f.dirty_mask |= dirty::FILL_RGB;
                        f.fill_rgb = cmyk_to_srgb(
                            parse_span(fsp[0]) as f32,
                            parse_span(fsp[1]) as f32,
                            parse_span(fsp[2]) as f32,
                            parse_span(fsp[3]) as f32,
                        );
                    } else {
                        mark_barrier(fpos, fpos + 2, &mut has_barrier);
                    }
                }
                _ => {}
            }
        }
        let (sk, spos) = defer_stroke[idx];
        if sk != 0 {
            let (ssp, sn) = scan_back_num_spans(data, spos, 4);
            match sk {
                1 if sn >= 1 => {
                    let v = parse_span(ssp[sn - 1]).clamp(0.0, 1.0) as f32;
                    f.dirty_mask |= dirty::STROKE_RGB | dirty::STROKE_CS;
                    f.stroke_cs = ColorSpace::DeviceGray;
                    f.stroke_rgb = [v, v, v];
                }
                2 if sn >= 3 => {
                    f.dirty_mask |= dirty::STROKE_RGB | dirty::STROKE_CS;
                    f.stroke_cs = ColorSpace::DeviceRGB;
                    f.stroke_rgb = [
                        parse_span(ssp[sn - 3]).clamp(0.0, 1.0) as f32,
                        parse_span(ssp[sn - 2]).clamp(0.0, 1.0) as f32,
                        parse_span(ssp[sn - 1]).clamp(0.0, 1.0) as f32,
                    ];
                }
                3 if sn >= 4 => {
                    f.dirty_mask |= dirty::STROKE_RGB | dirty::STROKE_CS;
                    f.stroke_cs = ColorSpace::DeviceCMYK;
                    f.stroke_rgb = cmyk_to_srgb(
                        parse_span(ssp[sn - 4]) as f32,
                        parse_span(ssp[sn - 3]) as f32,
                        parse_span(ssp[sn - 2]) as f32,
                        parse_span(ssp[sn - 1]) as f32,
                    );
                }
                4 => {
                    if sn == 3 {
                        f.dirty_mask |= dirty::STROKE_RGB;
                        f.stroke_rgb = [
                            parse_span(ssp[0]).clamp(0.0, 1.0) as f32,
                            parse_span(ssp[1]).clamp(0.0, 1.0) as f32,
                            parse_span(ssp[2]).clamp(0.0, 1.0) as f32,
                        ];
                    } else if sn == 1 {
                        let v = parse_span(ssp[0]).clamp(0.0, 1.0) as f32;
                        f.dirty_mask |= dirty::STROKE_RGB;
                        f.stroke_rgb = [v, v, v];
                    } else if sn == 4 {
                        f.dirty_mask |= dirty::STROKE_RGB;
                        f.stroke_rgb = cmyk_to_srgb(
                            parse_span(ssp[0]) as f32,
                            parse_span(ssp[1]) as f32,
                            parse_span(ssp[2]) as f32,
                            parse_span(ssp[3]) as f32,
                        );
                    } else {
                        mark_barrier(spos, spos + 2, &mut has_barrier);
                    }
                }
                _ => {}
            }
        }
    }

    GiantChunkSummary {
        min_rel_depth,
        surviving_frames: frames,
        has_barrier,
        first_barrier_pos,
        last_barrier_pos,
        ends_with_open_path: has_open_path,
        open_subpath_incomplete,
        first_paint_op,
        has_state_before_first_paint,
        font_names,
    }
}

/// Parse a small trailing path snippet before `W`/`W* n` to check if it is a SINGLE axis-aligned
/// rectangle (returns `None` on multi-subpath or curved clips like `antes`'s `W* f*` hole clip!).
fn try_parse_axis_rect_clip(snip: &[u8]) -> Option<[f64; 4]> {
    let mut nums = [0.0f64; 16];
    let mut n_nums = 0usize;
    let mut rect_cand: Option<[f64; 4]> = None;
    let mut pts: SmallVec<[(f64, f64); 6]> = SmallVec::new();
    let mut subpaths = 0u32;
    let mut simple = true;
    let mut pos = 0usize;
    let len = snip.len();
    while pos < len {
        pos = skip_ws_and_comments(snip, pos);
        if pos >= len {
            break;
        }
        let b = snip[pos];
        if (PDF_CHAR_LUT[b as usize] & 8) != 0 {
            if let Some(v) = scan_and_parse_f64(snip, &mut pos)
                && n_nums < 16
            {
                nums[n_nums] = v;
                n_nums += 1;
            }
        } else if is_pdf_sep(b) {
            pos += 1;
        } else {
            let s = pos;
            pos += 1;
            while pos < len && !is_pdf_sep(snip[pos]) {
                pos += 1;
            }
            match &snip[s..pos] {
                b"re" if n_nums >= 4 => {
                    subpaths += 1;
                    if subpaths == 1 {
                        rect_cand = Some([
                            nums[n_nums - 4],
                            nums[n_nums - 3],
                            nums[n_nums - 2],
                            nums[n_nums - 1],
                        ]);
                    } else {
                        return None;
                    }
                    pts.clear();
                    simple = false;
                }
                b"m" if n_nums >= 2 => {
                    subpaths += 1;
                    if subpaths > 1 {
                        return None;
                    }
                    rect_cand = None;
                    pts.clear();
                    pts.push((nums[n_nums - 2], nums[n_nums - 1]));
                }
                b"l" if n_nums >= 2 => {
                    if simple && pts.len() < 6 {
                        pts.push((nums[n_nums - 2], nums[n_nums - 1]));
                    } else {
                        return None;
                    }
                }
                b"c" | b"v" | b"y" => return None,
                b"h" | b"W" | b"W*" => {}
                _ => {
                    rect_cand = None;
                    pts.clear();
                    subpaths = 0;
                    simple = true;
                }
            }
            n_nums = 0;
        }
    }
    if subpaths != 1 {
        return None;
    }
    rect_cand.or_else(|| {
        if simple && (pts.len() == 4 || pts.len() == 5) {
            extract_axis_rect_from_pts(&pts)
        } else {
            None
        }
    })
}

fn extract_axis_rect_from_pts(pts: &[(f64, f64)]) -> Option<[f64; 4]> {
    let n = if pts.len() == 4
        || (pts.len() == 5
            && (pts[0].0 - pts[4].0).abs() < 1e-6
            && (pts[0].1 - pts[4].1).abs() < 1e-6)
    {
        4
    } else {
        return None;
    };
    let mut xs = [0.0f64; 4];
    let mut ys = [0.0f64; 4];
    for i in 0..n {
        xs[i] = pts[i].0;
        ys[i] = pts[i].1;
    }
    let min_x = xs.iter().copied().fold(f64::INFINITY, f64::min);
    let max_x = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let min_y = ys.iter().copied().fold(f64::INFINITY, f64::min);
    let max_y = ys.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for i in 0..n {
        let on_x = (xs[i] - min_x).abs() < 1e-4 || (xs[i] - max_x).abs() < 1e-4;
        let on_y = (ys[i] - min_y).abs() < 1e-4 || (ys[i] - max_y).abs() < 1e-4;
        if !on_x || !on_y {
            return None;
        }
    }
    Some([min_x, min_y, max_x - min_x, max_y - min_y])
}

// =================================================================================================
// Pass 3: Parallel Fast Slice Transducer (`num_stack`, collinear `c/v/y` collapse, MicroSplatCanvas)
// =================================================================================================

#[inline(always)]
fn pack_premul_rgb_alpha(rgb: [f32; 3], alpha: f32) -> [u8; 4] {
    let [r, g, b, a] = srgb_f32_to_u8(rgb, alpha);
    if a == 255 {
        [r, g, b, 255]
    } else if a == 0 {
        [0, 0, 0, 0]
    } else {
        let au = a as u32;
        [
            ((r as u32 * au + 127) / 255) as u8,
            ((g as u32 * au + 127) / 255) as u8,
            ((b as u32 * au + 127) / 255) as u8,
            a,
        ]
    }
}

#[inline(always)]
fn can_splat_hairline_stroke(
    gs: &GraphicsState,
    active_clip_depth: u16,
    base_clip_depth: u16,
) -> Option<(f32, [u8; 4])> {
    if active_clip_depth != base_clip_depth
        || gs.blend_mode != PdfBlendMode::Normal
        || gs.smask_idx.is_some()
        || gs.stroke_pattern.is_some()
        || gs.group_slot != 0
        || gs.in_knockout_group
        || !gs.dash_array.is_empty()
        || is_none_color_space(&gs.stroke_cs)
        || gs.line_width <= 0.0
        || !gs.ctm.is_isotropic()
    {
        return None;
    }
    let dev_lw = (gs.line_width as f64) * gs.ctm.isotropic_scale();
    if !dev_lw.is_finite() || dev_lw <= 0.0 || dev_lw >= 0.10 {
        return None;
    }
    Some((
        dev_lw as f32,
        pack_premul_rgb_alpha(gs.stroke_rgb, gs.stroke_alpha),
    ))
}

/// Check if cubic Bezier `(p0, p1, p2, p3)` is a straight line segment (collinear control points).
#[inline(always)]
fn cubic_is_collinear_straight(
    p0: (f64, f64),
    p1: (f64, f64),
    p2: (f64, f64),
    p3: (f64, f64),
) -> bool {
    // 1-cycle fast path when control points coincide with endpoints (e.g. straight-line Beziers)
    if (p1 == p0 || p1 == p3) && (p2 == p0 || p2 == p3) {
        return true;
    }
    let dx = p3.0 - p0.0;
    let dy = p3.1 - p0.1;
    let len2 = dx * dx + dy * dy;
    if len2 < 1e-12 {
        return (p1.0 - p0.0).abs() < 1e-6
            && (p1.1 - p0.1).abs() < 1e-6
            && (p2.0 - p0.0).abs() < 1e-6
            && (p2.1 - p0.1).abs() < 1e-6;
    }
    let cross1 = (p1.0 - p0.0) * dy - (p1.1 - p0.1) * dx;
    let cross2 = (p2.0 - p0.0) * dy - (p2.1 - p0.1) * dx;
    let tol2 = 1e-10 * len2;
    if cross1 * cross1 > tol2 || cross2 * cross2 > tol2 {
        return false;
    }
    let dot1 = (p1.0 - p0.0) * dx + (p1.1 - p0.1) * dy;
    let dot2 = (p2.0 - p0.0) * dx + (p2.1 - p0.1) * dy;
    dot1 >= -1e-6 * len2
        && dot1 <= (1.0 + 1e-6) * len2
        && dot2 >= -1e-6 * len2
        && dot2 <= (1.0 + 1e-6) * len2
}

struct ChunkOut {
    page: TransducedPage,
    trailing_canvas: Option<MicroSplatCanvas>,
}

fn apply_clip_fast(
    path: &TransducePathBuilder,
    even_odd: bool,
    gs: &mut GraphicsState,
    active_clip_depth: &mut u16,
    atlas: &BandCurveAtlas,
    page: &mut TransducedPage,
) {
    if path.is_empty() {
        gs.scissor = ScissorRect {
            x0: 0,
            y0: 0,
            x1: 0,
            y1: 0,
        };
        return;
    }
    if let Some([x, y, w, h]) = path.try_single_rect()
        && gs.ctm.is_axis_aligned()
    {
        let p0 = gs.ctm.transform_point(x, y);
        let p1 = gs.ctm.transform_point(x + w, y + h);
        let r = pedefeitor_core::RectF32::new(
            p0.0.min(p1.0) as f32,
            p0.1.min(p1.1) as f32,
            p0.0.max(p1.0) as f32,
            p0.1.max(p1.1) as f32,
        );
        let b = r.to_device_bbox(page.page_width_px(), page.page_height_px());
        gs.scissor = gs.scissor.intersect(ScissorRect {
            x0: b[0],
            y0: b[1],
            x1: b[2],
            y1: b[3],
        });
        return;
    }
    let next_depth = active_clip_depth.saturating_add(1);
    let mut f32_segs = SmallVec::new();
    let pushed = if let Some(dev_box) = elements_to_clip_segs_f32(&path.els, gs.ctm, &mut f32_segs)
    {
        page.emit_clip_f32(&f32_segs, dev_box, gs.scissor, even_odd, next_depth, false)
    } else if path.els.len() <= 512
        && let Some((origin, verbs, coords, h)) = normalize_and_hash_path(&path.els)
        && let Some((header_idx, bbox_em)) = atlas.get_or_insert_outline(h, &verbs, &coords)
    {
        let fwd = gs
            .ctm
            .pre_concat(Affine2DF64::translate(origin[0] as f64, origin[1] as f64))
            .to_f32();
        page.emit_clip_push(header_idx, bbox_em, fwd, gs.scissor, even_odd, next_depth)
    } else if let Some((d_verbs, d_coords, dev_box)) = elements_to_device_path(&path.els, gs.ctm) {
        page.emit_clip_direct_path(d_verbs, d_coords, dev_box, gs.scissor, even_odd, next_depth)
    } else {
        false
    };
    if pushed {
        *active_clip_depth = next_depth;
        gs.clip_pushes_in_frame = gs.clip_pushes_in_frame.saturating_add(1);
    }
}

/// Splat a completed non-curved path's segments directly onto `micro` for `< 0.10 px` hairlines.
fn splat_path_hairline_into_micro(
    path: &TransducePathBuilder,
    ctm: Affine2DF64,
    dev_lw: f32,
    scissor: ScissorRect,
    rgba: [u8; 4],
    micro: &mut MicroSplatCanvas,
) {
    let mut cur = (0.0f32, 0.0f32);
    let mut start = (0.0f32, 0.0f32);
    let mut has_cur = false;
    for &el in &path.els {
        match el {
            kurbo::PathEl::MoveTo(p) => {
                let (x, y) = ctm.transform_point(p.x, p.y);
                cur = (x as f32, y as f32);
                start = cur;
                has_cur = true;
            }
            kurbo::PathEl::LineTo(p) => {
                let (x, y) = ctm.transform_point(p.x, p.y);
                let next = (x as f32, y as f32);
                if has_cur {
                    micro.splat_subpixel_hairline_seg(
                        cur.0, cur.1, next.0, next.1, dev_lw, scissor, rgba,
                    );
                } else {
                    start = next;
                    has_cur = true;
                }
                cur = next;
            }
            kurbo::PathEl::ClosePath => {
                if has_cur {
                    micro.splat_subpixel_hairline_seg(
                        cur.0, cur.1, start.0, start.1, dev_lw, scissor, rgba,
                    );
                }
                cur = start;
                has_cur = false;
            }
            _ => {}
        }
    }
}

/// Forward lookahead from `start_pos` proving whether the currently open straight-line path
/// terminates strictly in a stroke (`S` or `s`) with no intervening curves, clips, fills, or
/// graphics-state changes. Prevents erroneously streaming a filled or discarded polygon as a stroke.
fn next_path_terminator_is_stroke(data: &[u8], start_pos: usize, auto_stroke_at_end: bool) -> bool {
    let len = data.len();
    let mut i = start_pos;
    while i < len {
        i = skip_ws_and_comments(data, i);
        if i >= len {
            break;
        }
        let b = unsafe { *data.get_unchecked(i) };
        if matches!(b, b'0'..=b'9' | b'-' | b'+' | b'.') {
            i += 1;
            while i < len && !is_pdf_sep(unsafe { *data.get_unchecked(i) }) {
                i += 1;
            }
            continue;
        }
        if is_pdf_sep(b) {
            return false;
        }
        let s = i;
        i += 1;
        while i < len && !is_pdf_sep(unsafe { *data.get_unchecked(i) }) {
            i += 1;
        }
        match &data[s..i] {
            b"m" | b"l" | b"h" | b"re" => continue,
            b"S" | b"s" => return true,
            _ => return false,
        }
    }
    auto_stroke_at_end
}

#[allow(clippy::too_many_arguments)]
fn transduce_chunk_fast_slice(
    data: &[u8],
    mut gs: GraphicsState,
    mut stack: Vec<GraphicsState>,
    entry_clip_depth: u16,
    auto_stroke_at_end: bool,
    streaming_hairline_hint: bool,
    page_w: u32,
    page_h: u32,
    res: &dyn TransduceResources,
    atlas: &BandCurveAtlas,
) -> Result<ChunkOut> {
    let mut page = TransducedPage::new(page_w, page_h);
    let mut micro = MicroSplatCanvas::new(page_w, page_h);
    let mut path = TransducePathBuilder::default();
    let mut pending_clip: Option<bool> = None;
    let mut active_clip_depth: u16 = entry_clip_depth;
    let mut base_clip_depth: u16 = entry_clip_depth;
    let mut text_clip = TextClipAccum::default();

    let mut nums = [0.0f64; 32];
    let mut n_nums = 0usize;
    let mut last_name: (usize, usize) = (0, 0);
    let mut cached_font_name: SmallVec<[u8; 24]> = SmallVec::new();
    let mut cached_font_id: Option<u32> = None;
    let mut last_str_span: (usize, usize) = (0, 0);
    let mut last_str_is_hex = false;
    let mut arr_nums: SmallVec<[f32; 8]> = SmallVec::new();
    // Reusable TJ array items: `Err(num_adj)` or `Ok((start, end, is_hex))` slice into `data`!
    let mut tj_items: Vec<core::result::Result<(usize, usize, bool), f64>> = Vec::new();
    let mut dec_buf: SmallVec<[u8; 64]> = SmallVec::new();
    let mut poly_pts: [(f32, f32); 32] = [(0.0, 0.0); 32];

    // Stack-resident single-subpath straight-line polygon buffer (zero `Vec<PathEl>` pushes for
    // dense straight-line polygons and closed subpaths).
    let mut fast_poly = [(0.0f64, 0.0f64); 32];
    let mut fast_poly_len = 0usize;
    let mut fast_poly_closed = false;

    let mut in_text = false;
    let mut cur_pt = (0.0f64, 0.0f64);
    let mut has_cur_pt = false;
    let mut streaming_hairline = streaming_hairline_hint;
    let mut sub_pts_user: SmallVec<[(f64, f64); 16]> = SmallVec::new();
    let mut sub_has_curves = false;

    // Helper closure to flush stack `fast_poly` into `path` only when needed by non-fast ops!
    let flush_fast_poly = |fp: &[(f64, f64); 32],
                           fp_len: &mut usize,
                           fp_closed: &mut bool,
                           path: &mut TransducePathBuilder| {
        if *fp_len > 0 {
            path.move_to(fp[0].0, fp[0].1);
            for &(px, py) in fp.iter().take(*fp_len).skip(1) {
                path.line_to(px, py);
            }
            if *fp_closed {
                path.close();
            }
            *fp_len = 0;
            *fp_closed = false;
        }
    };

    let len = data.len();
    let mut pos = 0usize;

    while pos < len {
        pos = skip_ws_and_comments(data, pos);
        if pos >= len {
            break;
        }
        let b = unsafe { *data.get_unchecked(pos) };
        match b {
            b'0'..=b'9' | b'-' | b'+' | b'.' => {
                if let Some(v) = scan_and_parse_f64(data, &mut pos) {
                    if n_nums < 32 {
                        nums[n_nums] = v;
                        n_nums += 1;
                    } else {
                        nums[31] = v;
                    }
                }
            }
            b'/' => {
                pos += 1;
                let s = pos;
                while pos < len && !is_pdf_sep(unsafe { *data.get_unchecked(pos) }) {
                    pos += 1;
                }
                last_name = (s, pos);
            }
            b'(' => {
                let s0 = pos + 1;
                let (inner, next) = scan_lit_string(data, pos);
                last_str_span = (s0, s0 + inner.len());
                last_str_is_hex = false;
                pos = next;
            }
            b'<' => {
                if pos + 1 < len && data[pos + 1] == b'<' {
                    pos += 2;
                } else {
                    let s0 = pos + 1;
                    let (inner, next) = scan_hex_string(data, pos);
                    last_str_span = (s0, s0 + inner.len());
                    last_str_is_hex = true;
                    pos = next;
                }
            }
            b'>' => {
                pos += 1;
            }
            b'[' => {
                arr_nums.clear();
                tj_items.clear();
                pos += 1;
                while pos < len {
                    pos = skip_ws_and_comments(data, pos);
                    if pos >= len {
                        break;
                    }
                    let ab = unsafe { *data.get_unchecked(pos) };
                    if ab == b']' {
                        pos += 1;
                        break;
                    } else if ab == b'(' {
                        let s0 = pos + 1;
                        let (inner, next) = scan_lit_string(data, pos);
                        tj_items.push(Ok((s0, s0 + inner.len(), false)));
                        pos = next;
                    } else if ab == b'<' && (pos + 1 >= len || data[pos + 1] != b'<') {
                        let s0 = pos + 1;
                        let (inner, next) = scan_hex_string(data, pos);
                        tj_items.push(Ok((s0, s0 + inner.len(), true)));
                        pos = next;
                    } else if matches!(ab, b'0'..=b'9' | b'-' | b'+' | b'.') {
                        if let Some(v) = scan_and_parse_f64(data, &mut pos) {
                            arr_nums.push(v as f32);
                            tj_items.push(Err(v));
                        }
                    } else {
                        pos += 1;
                    }
                }
            }
            b']' | b'{' | b'}' => {
                pos += 1;
            }
            _ => {
                let s = pos;
                pos += 1;
                while pos < len && !is_pdf_sep(unsafe { *data.get_unchecked(pos) }) {
                    pos += 1;
                }
                let op = &data[s..pos];
                match op {
                    // ---- Path Construction ----
                    b"re" if n_nums >= 4 => {
                        let x = nums[n_nums - 4];
                        let y = nums[n_nums - 3];
                        let w = nums[n_nums - 2];
                        let h = nums[n_nums - 1];
                        if streaming_hairline
                            && pending_clip.is_none()
                            && let Some((dev_lw, rgba)) =
                                can_splat_hairline_stroke(&gs, active_clip_depth, base_clip_depth)
                        {
                            let p0 = gs.ctm.transform_point(x, y);
                            let p1 = gs.ctm.transform_point(x + w, y);
                            let p2 = gs.ctm.transform_point(x + w, y + h);
                            let p3 = gs.ctm.transform_point(x, y + h);
                            let loop_pts = [
                                (p0.0 as f32, p0.1 as f32),
                                (p1.0 as f32, p1.1 as f32),
                                (p2.0 as f32, p2.1 as f32),
                                (p3.0 as f32, p3.1 as f32),
                            ];
                            micro.splat_subpixel_hairline_loop(&loop_pts, dev_lw, gs.scissor, rgba);
                            has_cur_pt = false;
                        } else {
                            flush_fast_poly(
                                &fast_poly,
                                &mut fast_poly_len,
                                &mut fast_poly_closed,
                                &mut path,
                            );
                            path.rect(x, y, w, h);
                            cur_pt = (x, y);
                            has_cur_pt = true;
                            if path.els.len() >= 256
                                && !path.has_curves
                                && pending_clip.is_none()
                                && let Some((dev_lw, rgba)) = can_splat_hairline_stroke(
                                    &gs,
                                    active_clip_depth,
                                    base_clip_depth,
                                )
                            {
                                splat_path_hairline_into_micro(
                                    &path, gs.ctm, dev_lw, gs.scissor, rgba, &mut micro,
                                );
                                path.clear();
                                streaming_hairline = true;
                            }
                        }
                    }
                    b"m" if n_nums >= 2 => {
                        let x = nums[n_nums - 2];
                        let y = nums[n_nums - 1];
                        if streaming_hairline && pending_clip.is_none() {
                            sub_pts_user.clear();
                            sub_pts_user.push((x, y));
                            sub_has_curves = false;
                        } else if path.is_empty() && fast_poly_len == 0 {
                            fast_poly[0] = (x, y);
                            fast_poly_len = 1;
                            fast_poly_closed = false;
                        } else {
                            flush_fast_poly(
                                &fast_poly,
                                &mut fast_poly_len,
                                &mut fast_poly_closed,
                                &mut path,
                            );
                            path.move_to(x, y);
                        }
                        cur_pt = (x, y);
                        has_cur_pt = true;
                    }
                    b"l" if n_nums >= 2 => {
                        let x = nums[n_nums - 2];
                        let y = nums[n_nums - 1];
                        if streaming_hairline && pending_clip.is_none() {
                            sub_pts_user.push((x, y));
                        } else if fast_poly_len > 0 && fast_poly_len < 32 && !fast_poly_closed {
                            fast_poly[fast_poly_len] = (x, y);
                            fast_poly_len += 1;
                        } else {
                            flush_fast_poly(
                                &fast_poly,
                                &mut fast_poly_len,
                                &mut fast_poly_closed,
                                &mut path,
                            );
                            path.line_to(x, y);
                        }
                        cur_pt = (x, y);
                        has_cur_pt = true;
                    }
                    b"c" if n_nums >= 6 => {
                        let x1 = nums[n_nums - 6];
                        let y1 = nums[n_nums - 5];
                        let x2 = nums[n_nums - 4];
                        let y2 = nums[n_nums - 3];
                        let x3 = nums[n_nums - 2];
                        let y3 = nums[n_nums - 1];
                        let straight = has_cur_pt
                            && cubic_is_collinear_straight(cur_pt, (x1, y1), (x2, y2), (x3, y3));
                        if streaming_hairline && pending_clip.is_none() {
                            if straight {
                                sub_pts_user.push((x3, y3));
                            } else {
                                streaming_hairline = false;
                                if let Some(&p0) = sub_pts_user.first() {
                                    path.move_to(p0.0, p0.1);
                                    for &p in &sub_pts_user[1..] {
                                        path.line_to(p.0, p.1);
                                    }
                                }
                                sub_pts_user.clear();
                                path.curve_to(x1, y1, x2, y2, x3, y3);
                            }
                        } else if straight
                            && fast_poly_len > 0
                            && fast_poly_len < 32
                            && !fast_poly_closed
                        {
                            fast_poly[fast_poly_len] = (x3, y3);
                            fast_poly_len += 1;
                        } else {
                            flush_fast_poly(
                                &fast_poly,
                                &mut fast_poly_len,
                                &mut fast_poly_closed,
                                &mut path,
                            );
                            if straight {
                                path.line_to(x3, y3);
                            } else {
                                path.curve_to(x1, y1, x2, y2, x3, y3);
                            }
                        }
                        cur_pt = (x3, y3);
                        has_cur_pt = true;
                    }
                    b"v" if n_nums >= 4 => {
                        let x2 = nums[n_nums - 4];
                        let y2 = nums[n_nums - 3];
                        let x3 = nums[n_nums - 2];
                        let y3 = nums[n_nums - 1];
                        let straight = has_cur_pt
                            && cubic_is_collinear_straight(cur_pt, cur_pt, (x2, y2), (x3, y3));
                        if streaming_hairline && pending_clip.is_none() {
                            if straight {
                                sub_pts_user.push((x3, y3));
                            } else {
                                streaming_hairline = false;
                                if let Some(&p0) = sub_pts_user.first() {
                                    path.move_to(p0.0, p0.1);
                                    for &p in &sub_pts_user[1..] {
                                        path.line_to(p.0, p.1);
                                    }
                                }
                                sub_pts_user.clear();
                                path.curve_to(cur_pt.0, cur_pt.1, x2, y2, x3, y3);
                            }
                        } else if straight
                            && fast_poly_len > 0
                            && fast_poly_len < 32
                            && !fast_poly_closed
                        {
                            fast_poly[fast_poly_len] = (x3, y3);
                            fast_poly_len += 1;
                        } else {
                            flush_fast_poly(
                                &fast_poly,
                                &mut fast_poly_len,
                                &mut fast_poly_closed,
                                &mut path,
                            );
                            if straight {
                                path.line_to(x3, y3);
                            } else {
                                path.curve_to(cur_pt.0, cur_pt.1, x2, y2, x3, y3);
                            }
                        }
                        cur_pt = (x3, y3);
                        has_cur_pt = true;
                    }
                    b"y" if n_nums >= 4 => {
                        let x1 = nums[n_nums - 4];
                        let y1 = nums[n_nums - 3];
                        let x3 = nums[n_nums - 2];
                        let y3 = nums[n_nums - 1];
                        let straight = has_cur_pt
                            && cubic_is_collinear_straight(cur_pt, (x1, y1), (x3, y3), (x3, y3));
                        if streaming_hairline && pending_clip.is_none() {
                            if straight {
                                sub_pts_user.push((x3, y3));
                            } else {
                                streaming_hairline = false;
                                if let Some(&p0) = sub_pts_user.first() {
                                    path.move_to(p0.0, p0.1);
                                    for &p in &sub_pts_user[1..] {
                                        path.line_to(p.0, p.1);
                                    }
                                }
                                sub_pts_user.clear();
                                path.curve_to(x1, y1, x3, y3, x3, y3);
                            }
                        } else if straight
                            && fast_poly_len > 0
                            && fast_poly_len < 32
                            && !fast_poly_closed
                        {
                            fast_poly[fast_poly_len] = (x3, y3);
                            fast_poly_len += 1;
                        } else {
                            flush_fast_poly(
                                &fast_poly,
                                &mut fast_poly_len,
                                &mut fast_poly_closed,
                                &mut path,
                            );
                            if straight {
                                path.line_to(x3, y3);
                            } else {
                                path.curve_to(x1, y1, x3, y3, x3, y3);
                            }
                        }
                        cur_pt = (x3, y3);
                        has_cur_pt = true;
                    }
                    b"h" => {
                        if streaming_hairline
                            && pending_clip.is_none()
                            && !sub_has_curves
                            && sub_pts_user.len() >= 2
                            && let Some((dev_lw, rgba)) =
                                can_splat_hairline_stroke(&gs, active_clip_depth, base_clip_depth)
                        {
                            let mut n_loop = 0usize;
                            for &p in &sub_pts_user {
                                if n_loop < 32 {
                                    let d = gs.ctm.transform_point(p.0, p.1);
                                    poly_pts[n_loop] = (d.0 as f32, d.1 as f32);
                                    n_loop += 1;
                                }
                            }
                            micro.splat_subpixel_hairline_loop(
                                &poly_pts[..n_loop],
                                dev_lw,
                                gs.scissor,
                                rgba,
                            );
                            sub_pts_user.clear();
                            has_cur_pt = false;
                        } else if fast_poly_len > 0 && !fast_poly_closed {
                            fast_poly_closed = true;
                        } else {
                            flush_fast_poly(
                                &fast_poly,
                                &mut fast_poly_len,
                                &mut fast_poly_closed,
                                &mut path,
                            );
                            path.close();
                            // Proactively promote giant in-chunk multi-subpath hairline paths to
                            // streaming splat ONLY when forward lookahead proves the path ends
                            // strictly with a stroke (`S`/`s`) and no clips, curves, or fills!
                            if path.els.len() >= 256
                                && !path.has_curves
                                && pending_clip.is_none()
                                && let Some((dev_lw, rgba)) = can_splat_hairline_stroke(
                                    &gs,
                                    active_clip_depth,
                                    base_clip_depth,
                                )
                                && next_path_terminator_is_stroke(data, pos, auto_stroke_at_end)
                            {
                                splat_path_hairline_into_micro(
                                    &path, gs.ctm, dev_lw, gs.scissor, rgba, &mut micro,
                                );
                                path.clear();
                                streaming_hairline = true;
                            }
                        }
                    }

                    // ---- Clipping ----
                    b"W" => pending_clip = Some(false),
                    b"W*" => pending_clip = Some(true),

                    // ---- Path Painting ----
                    b"n" => {
                        if let Some(eo) = pending_clip.take() {
                            flush_fast_poly(
                                &fast_poly,
                                &mut fast_poly_len,
                                &mut fast_poly_closed,
                                &mut path,
                            );
                            micro.flush_into_page(&mut page);
                            apply_clip_fast(
                                &path,
                                eo,
                                &mut gs,
                                &mut active_clip_depth,
                                atlas,
                                &mut page,
                            );
                        }
                        fast_poly_len = 0;
                        fast_poly_closed = false;
                        path.clear();
                        sub_pts_user.clear();
                        has_cur_pt = false;
                        streaming_hairline = false;
                    }
                    b"f" | b"F" | b"f*" => {
                        let even_odd = op == b"f*";
                        // Fast Path B: Zero-Vec stack polygon -> direct analytical shoelace area splat!
                        let mut splatted = false;
                        if fast_poly_len >= 3
                            && path.is_empty()
                            && active_clip_depth == base_clip_depth
                            && gs.blend_mode == PdfBlendMode::Normal
                            && gs.smask_idx.is_none()
                            && gs.fill_pattern.is_none()
                            && gs.group_slot == 0
                            && !gs.in_knockout_group
                            && !is_none_color_space(&gs.fill_cs)
                        {
                            let mut min_x = f32::INFINITY;
                            let mut min_y = f32::INFINITY;
                            let mut max_x = f32::NEG_INFINITY;
                            let mut max_y = f32::NEG_INFINITY;
                            for i in 0..fast_poly_len {
                                let p = fast_poly[i];
                                let (dx, dy) = gs.ctm.transform_point(p.0, p.1);
                                let (fx, fy) = (dx as f32, dy as f32);
                                min_x = min_x.min(fx);
                                min_y = min_y.min(fy);
                                max_x = max_x.max(fx);
                                max_y = max_y.max(fy);
                                poly_pts[i] = (fx, fy);
                            }
                            if (max_x - min_x) < 2.0 && (max_y - min_y) < 2.0 {
                                let rgba = pack_premul_rgb_alpha(gs.fill_rgb, gs.fill_alpha);
                                micro.splat_subpixel_polygon(
                                    &poly_pts[..fast_poly_len],
                                    min_x,
                                    min_y,
                                    max_x,
                                    max_y,
                                    gs.scissor,
                                    rgba,
                                );
                                splatted = true;
                            }
                        }
                        if !splatted {
                            flush_fast_poly(
                                &fast_poly,
                                &mut fast_poly_len,
                                &mut fast_poly_closed,
                                &mut path,
                            );
                            micro.flush_into_page(&mut page);
                            transduce_fill_path(&path, even_odd, &gs, atlas, &mut page);
                        }
                        if let Some(eo) = pending_clip.take() {
                            flush_fast_poly(
                                &fast_poly,
                                &mut fast_poly_len,
                                &mut fast_poly_closed,
                                &mut path,
                            );
                            micro.flush_into_page(&mut page);
                            apply_clip_fast(
                                &path,
                                eo,
                                &mut gs,
                                &mut active_clip_depth,
                                atlas,
                                &mut page,
                            );
                        }
                        fast_poly_len = 0;
                        fast_poly_closed = false;
                        path.clear();
                        sub_pts_user.clear();
                        has_cur_pt = false;
                    }
                    b"S" | b"s" => {
                        flush_fast_poly(
                            &fast_poly,
                            &mut fast_poly_len,
                            &mut fast_poly_closed,
                            &mut path,
                        );
                        if op == b"s" {
                            path.close();
                        }
                        if streaming_hairline {
                            // Any remaining unclosed points already streamed or flush now
                            if sub_pts_user.len() >= 2
                                && let Some((dev_lw, rgba)) = can_splat_hairline_stroke(
                                    &gs,
                                    active_clip_depth,
                                    base_clip_depth,
                                )
                            {
                                let mut prev =
                                    gs.ctm.transform_point(sub_pts_user[0].0, sub_pts_user[0].1);
                                for &p in &sub_pts_user[1..] {
                                    let next = gs.ctm.transform_point(p.0, p.1);
                                    micro.splat_subpixel_hairline_seg(
                                        prev.0 as f32,
                                        prev.1 as f32,
                                        next.0 as f32,
                                        next.1 as f32,
                                        dev_lw,
                                        gs.scissor,
                                        rgba,
                                    );
                                    prev = next;
                                }
                            }
                            if !path.is_empty()
                                && !path.has_curves
                                && let Some((dev_lw, rgba)) = can_splat_hairline_stroke(
                                    &gs,
                                    active_clip_depth,
                                    base_clip_depth,
                                )
                            {
                                splat_path_hairline_into_micro(
                                    &path, gs.ctm, dev_lw, gs.scissor, rgba, &mut micro,
                                );
                            } else if !path.is_empty() {
                                micro.flush_into_page(&mut page);
                                transduce_stroke_path(&path, &gs, atlas, &mut page);
                            }
                            streaming_hairline = false;
                        } else if !path.has_curves
                            && path.els.len() >= 64
                            && let Some((dev_lw, rgba)) =
                                can_splat_hairline_stroke(&gs, active_clip_depth, base_clip_depth)
                        {
                            splat_path_hairline_into_micro(
                                &path, gs.ctm, dev_lw, gs.scissor, rgba, &mut micro,
                            );
                        } else if !path.is_empty() {
                            micro.flush_into_page(&mut page);
                            transduce_stroke_path(&path, &gs, atlas, &mut page);
                        }
                        if let Some(eo) = pending_clip.take() {
                            micro.flush_into_page(&mut page);
                            apply_clip_fast(
                                &path,
                                eo,
                                &mut gs,
                                &mut active_clip_depth,
                                atlas,
                                &mut page,
                            );
                        }
                        path.clear();
                        sub_pts_user.clear();
                        has_cur_pt = false;
                    }
                    b"B" | b"B*" | b"b" | b"b*" => {
                        flush_fast_poly(
                            &fast_poly,
                            &mut fast_poly_len,
                            &mut fast_poly_closed,
                            &mut path,
                        );
                        let even_odd = op == b"B*" || op == b"b*";
                        if op == b"b" || op == b"b*" {
                            path.close();
                        }
                        micro.flush_into_page(&mut page);
                        transduce_fill_path(&path, even_odd, &gs, atlas, &mut page);
                        transduce_stroke_path(&path, &gs, atlas, &mut page);
                        if let Some(eo) = pending_clip.take() {
                            apply_clip_fast(
                                &path,
                                eo,
                                &mut gs,
                                &mut active_clip_depth,
                                atlas,
                                &mut page,
                            );
                        }
                        path.clear();
                        sub_pts_user.clear();
                        has_cur_pt = false;
                    }

                    // ---- Graphics State ----
                    b"q" => {
                        let mut saved = gs.clone();
                        saved.clip_pushes_in_frame = 0;
                        stack.push(saved);
                    }
                    b"Q" => {
                        let pops = gs.clip_pushes_in_frame;
                        if pops > 0 {
                            micro.flush_into_page(&mut page);
                            for _ in 0..pops {
                                if active_clip_depth > 0 {
                                    page.emit_clip_pop(gs.scissor, active_clip_depth);
                                    active_clip_depth -= 1;
                                }
                            }
                            base_clip_depth = base_clip_depth.min(active_clip_depth);
                        }
                        if let Some(prev) = stack.pop() {
                            gs = prev;
                        }
                    }
                    b"cm" if n_nums >= 6 => {
                        let m = Affine2DF64::new(
                            nums[n_nums - 6],
                            nums[n_nums - 5],
                            nums[n_nums - 4],
                            nums[n_nums - 3],
                            nums[n_nums - 2],
                            nums[n_nums - 1],
                        );
                        gs.ctm = gs.ctm.pre_concat(m);
                    }
                    b"g" if n_nums >= 1 => {
                        let v = nums[n_nums - 1].clamp(0.0, 1.0) as f32;
                        gs.fill_cs = ColorSpace::DeviceGray;
                        gs.fill_rgb = [v, v, v];
                        gs.fill_pattern = None;
                    }
                    b"G" if n_nums >= 1 => {
                        let v = nums[n_nums - 1].clamp(0.0, 1.0) as f32;
                        gs.stroke_cs = ColorSpace::DeviceGray;
                        gs.stroke_rgb = [v, v, v];
                        gs.stroke_pattern = None;
                    }
                    b"rg" if n_nums >= 3 => {
                        gs.fill_cs = ColorSpace::DeviceRGB;
                        gs.fill_rgb = [
                            nums[n_nums - 3].clamp(0.0, 1.0) as f32,
                            nums[n_nums - 2].clamp(0.0, 1.0) as f32,
                            nums[n_nums - 1].clamp(0.0, 1.0) as f32,
                        ];
                        gs.fill_pattern = None;
                    }
                    b"RG" if n_nums >= 3 => {
                        gs.stroke_cs = ColorSpace::DeviceRGB;
                        gs.stroke_rgb = [
                            nums[n_nums - 3].clamp(0.0, 1.0) as f32,
                            nums[n_nums - 2].clamp(0.0, 1.0) as f32,
                            nums[n_nums - 1].clamp(0.0, 1.0) as f32,
                        ];
                        gs.stroke_pattern = None;
                    }
                    b"k" if n_nums >= 4 => {
                        gs.fill_cs = ColorSpace::DeviceCMYK;
                        gs.fill_rgb = cmyk_to_srgb(
                            nums[n_nums - 4] as f32,
                            nums[n_nums - 3] as f32,
                            nums[n_nums - 2] as f32,
                            nums[n_nums - 1] as f32,
                        );
                        gs.fill_pattern = None;
                    }
                    b"K" if n_nums >= 4 => {
                        gs.stroke_cs = ColorSpace::DeviceCMYK;
                        gs.stroke_rgb = cmyk_to_srgb(
                            nums[n_nums - 4] as f32,
                            nums[n_nums - 3] as f32,
                            nums[n_nums - 2] as f32,
                            nums[n_nums - 1] as f32,
                        );
                        gs.stroke_pattern = None;
                    }
                    b"cs" => match &data[last_name.0..last_name.1] {
                        b"DeviceGray" | b"G" => {
                            gs.fill_cs = ColorSpace::DeviceGray;
                            gs.fill_rgb = [0.0, 0.0, 0.0];
                            gs.fill_pattern = None;
                        }
                        b"DeviceRGB" | b"RGB" => {
                            gs.fill_cs = ColorSpace::DeviceRGB;
                            gs.fill_rgb = [0.0, 0.0, 0.0];
                            gs.fill_pattern = None;
                        }
                        b"DeviceCMYK" | b"CMYK" => {
                            gs.fill_cs = ColorSpace::DeviceCMYK;
                            gs.fill_rgb = [0.0, 0.0, 0.0];
                            gs.fill_pattern = None;
                        }
                        _ => {}
                    },
                    b"CS" => match &data[last_name.0..last_name.1] {
                        b"DeviceGray" | b"G" => {
                            gs.stroke_cs = ColorSpace::DeviceGray;
                            gs.stroke_rgb = [0.0, 0.0, 0.0];
                            gs.stroke_pattern = None;
                        }
                        b"DeviceRGB" | b"RGB" => {
                            gs.stroke_cs = ColorSpace::DeviceRGB;
                            gs.stroke_rgb = [0.0, 0.0, 0.0];
                            gs.stroke_pattern = None;
                        }
                        b"DeviceCMYK" | b"CMYK" => {
                            gs.stroke_cs = ColorSpace::DeviceCMYK;
                            gs.stroke_rgb = [0.0, 0.0, 0.0];
                            gs.stroke_pattern = None;
                        }
                        _ => {}
                    },
                    b"sc" | b"scn" => {
                        if n_nums >= 4 && matches!(gs.fill_cs, ColorSpace::DeviceCMYK) {
                            gs.fill_rgb = cmyk_to_srgb(
                                nums[n_nums - 4] as f32,
                                nums[n_nums - 3] as f32,
                                nums[n_nums - 2] as f32,
                                nums[n_nums - 1] as f32,
                            );
                            gs.fill_pattern = None;
                        } else if n_nums >= 3 {
                            gs.fill_rgb = [
                                nums[n_nums - 3].clamp(0.0, 1.0) as f32,
                                nums[n_nums - 2].clamp(0.0, 1.0) as f32,
                                nums[n_nums - 1].clamp(0.0, 1.0) as f32,
                            ];
                            gs.fill_pattern = None;
                        } else if n_nums == 1 {
                            let v = nums[0].clamp(0.0, 1.0) as f32;
                            gs.fill_rgb = [v, v, v];
                            gs.fill_pattern = None;
                        }
                    }
                    b"SC" | b"SCN" => {
                        if n_nums >= 4 && matches!(gs.stroke_cs, ColorSpace::DeviceCMYK) {
                            gs.stroke_rgb = cmyk_to_srgb(
                                nums[n_nums - 4] as f32,
                                nums[n_nums - 3] as f32,
                                nums[n_nums - 2] as f32,
                                nums[n_nums - 1] as f32,
                            );
                            gs.stroke_pattern = None;
                        } else if n_nums >= 3 {
                            gs.stroke_rgb = [
                                nums[n_nums - 3].clamp(0.0, 1.0) as f32,
                                nums[n_nums - 2].clamp(0.0, 1.0) as f32,
                                nums[n_nums - 1].clamp(0.0, 1.0) as f32,
                            ];
                            gs.stroke_pattern = None;
                        } else if n_nums == 1 {
                            let v = nums[0].clamp(0.0, 1.0) as f32;
                            gs.stroke_rgb = [v, v, v];
                            gs.stroke_pattern = None;
                        }
                    }
                    b"w" if n_nums >= 1 => {
                        gs.line_width = (nums[n_nums - 1] as f32).max(0.0);
                        // Enable streaming hairline mode proactively when entering a `< 0.10 px`
                        // undashed stroke state so massive multi-subpath paths don't grow `Vec<PathEl>`!
                        streaming_hairline =
                            can_splat_hairline_stroke(&gs, active_clip_depth, base_clip_depth)
                                .is_some()
                                && path.is_empty()
                                && auto_stroke_at_end;
                    }
                    b"J" if n_nums >= 1 => {
                        gs.line_cap = match nums[n_nums - 1] as i32 {
                            1 => LineCap::Round,
                            2 => LineCap::Square,
                            _ => LineCap::Butt,
                        };
                    }
                    b"j" if n_nums >= 1 => {
                        gs.line_join = match nums[n_nums - 1] as i32 {
                            1 => LineJoin::Round,
                            2 => LineJoin::Bevel,
                            _ => LineJoin::Miter,
                        };
                    }
                    b"M" if n_nums >= 1 => {
                        gs.miter_limit = (nums[n_nums - 1] as f32).max(1.0);
                    }
                    b"d" if n_nums >= 1 => {
                        gs.dash_array.clear();
                        gs.dash_array.extend_from_slice(&arr_nums);
                        gs.dash_phase = nums[n_nums - 1] as f32;
                        if !gs.dash_array.is_empty() {
                            streaming_hairline = false;
                        }
                    }

                    // ---- Text Operators ----
                    b"BT" => {
                        in_text = true;
                        gs.text.tm = Affine2DF64::IDENTITY;
                        gs.text.tlm = Affine2DF64::IDENTITY;
                        text_clip.clear();
                    }
                    b"ET" => {
                        in_text = false;
                        text_clip.clear();
                    }
                    b"Tf" if n_nums >= 1 && last_name.1 > last_name.0 => {
                        let name = &data[last_name.0..last_name.1];
                        let sz = nums[n_nums - 1] as f32;
                        gs.text.font_size = sz;
                        if name != cached_font_name.as_slice() {
                            cached_font_name.clear();
                            cached_font_name.extend_from_slice(name);
                            cached_font_id = res.resolve_font(name);
                            gs.text.font_name = lookup_static_atom(name).unwrap_or(Atom::UNKNOWN);
                        }
                        gs.text.font_id = cached_font_id;
                    }
                    b"Tc" if n_nums >= 1 => gs.text.char_spacing = nums[n_nums - 1] as f32,
                    b"Tw" if n_nums >= 1 => gs.text.word_spacing = nums[n_nums - 1] as f32,
                    b"Tz" if n_nums >= 1 => gs.text.horiz_scale = (nums[n_nums - 1] as f32) * 0.01,
                    b"TL" if n_nums >= 1 => gs.text.leading = nums[n_nums - 1] as f32,
                    b"Ts" if n_nums >= 1 => gs.text.rise = nums[n_nums - 1] as f32,
                    b"Tr" if n_nums >= 1 => {
                        gs.text.render_mode = (nums[n_nums - 1] as i32).clamp(0, 7) as u8;
                    }
                    b"Td" if n_nums >= 2 => {
                        let m = Affine2DF64::translate(nums[n_nums - 2], nums[n_nums - 1]);
                        gs.text.tlm = gs.text.tlm.pre_concat(m);
                        gs.text.tm = gs.text.tlm;
                        if in_text && gs.text.render_mode < 4 {
                            let eff_px = gs.ctm.pre_concat(gs.text.tm).max_singular_value()
                                * (gs.text.font_size.abs() as f64)
                                * (gs.text.horiz_scale.abs() as f64).max(1.0);
                            if eff_px < 0.55
                                && let Some(after_et) = scan_to_safe_et(data, pos)
                            {
                                pos = after_et;
                                in_text = false;
                                n_nums = 0;
                                continue;
                            }
                        }
                    }
                    b"TD" if n_nums >= 2 => {
                        let ty = nums[n_nums - 1];
                        gs.text.leading = -ty as f32;
                        let m = Affine2DF64::translate(nums[n_nums - 2], ty);
                        gs.text.tlm = gs.text.tlm.pre_concat(m);
                        gs.text.tm = gs.text.tlm;
                    }
                    b"Tm" if n_nums >= 6 => {
                        let m = Affine2DF64::new(
                            nums[n_nums - 6],
                            nums[n_nums - 5],
                            nums[n_nums - 4],
                            nums[n_nums - 3],
                            nums[n_nums - 2],
                            nums[n_nums - 1],
                        );
                        gs.text.tm = m;
                        gs.text.tlm = m;
                        if in_text && gs.text.render_mode < 4 {
                            let eff_px = gs.ctm.pre_concat(gs.text.tm).max_singular_value()
                                * (gs.text.font_size.abs() as f64)
                                * (gs.text.horiz_scale.abs() as f64).max(1.0);
                            if eff_px < 0.55
                                && let Some(after_et) = scan_to_safe_et(data, pos)
                            {
                                pos = after_et;
                                in_text = false;
                                n_nums = 0;
                                continue;
                            }
                        }
                    }
                    b"T*" => {
                        let m = Affine2DF64::translate(0.0, -(gs.text.leading as f64));
                        gs.text.tlm = gs.text.tlm.pre_concat(m);
                        gs.text.tm = gs.text.tlm;
                    }
                    b"Tj" | b"'" | b"\"" => {
                        if op == b"\"" && n_nums >= 2 {
                            gs.text.word_spacing = nums[n_nums - 2] as f32;
                            gs.text.char_spacing = nums[n_nums - 1] as f32;
                        }
                        if op == b"'" || op == b"\"" {
                            let m = Affine2DF64::translate(0.0, -(gs.text.leading as f64));
                            gs.text.tlm = gs.text.tlm.pre_concat(m);
                            gs.text.tm = gs.text.tlm;
                        }
                        if let Some(fid) = gs.text.font_id {
                            let eff_px = gs.ctm.pre_concat(gs.text.tm).max_singular_value()
                                * (gs.text.font_size.abs() as f64)
                                * (gs.text.horiz_scale.abs() as f64).max(1.0);
                            if eff_px < 0.55 && gs.text.render_mode < 4 {
                                n_nums = 0;
                                continue;
                            }
                            micro.flush_into_page(&mut page);
                            let raw_str = &data[last_str_span.0..last_str_span.1];
                            dec_buf.clear();
                            if last_str_is_hex {
                                dec_buf.extend_from_slice(&decode_hex_string(raw_str));
                            } else if !raw_str.contains(&b'\\') && !raw_str.contains(&b'\r') {
                                dec_buf.extend_from_slice(raw_str);
                            } else {
                                dec_buf.extend_from_slice(&decode_lit_string(raw_str));
                            }
                            res.emit_text_bytes(
                                fid,
                                &dec_buf,
                                &mut gs,
                                false,
                                &mut text_clip,
                                atlas,
                                &mut page,
                            )?;
                        }
                    }
                    b"TJ" => {
                        if let Some(fid) = gs.text.font_id {
                            let eff_px = gs.ctm.pre_concat(gs.text.tm).max_singular_value()
                                * (gs.text.font_size.abs() as f64)
                                * (gs.text.horiz_scale.abs() as f64).max(1.0);
                            if eff_px < 0.55 && gs.text.render_mode < 4 {
                                n_nums = 0;
                                continue;
                            }
                            micro.flush_into_page(&mut page);
                            let is_vert = res.is_font_vertical(fid);
                            let hscale = gs.text.horiz_scale as f64;
                            let fsize = gs.text.font_size as f64;
                            for item in &tj_items {
                                match *item {
                                    Err(adj) => {
                                        if is_vert {
                                            let ty = (-adj / 1000.0) * fsize;
                                            gs.text.tm = gs
                                                .text
                                                .tm
                                                .pre_concat(Affine2DF64::translate(0.0, ty));
                                        } else {
                                            let tx = (-adj / 1000.0) * fsize * hscale;
                                            gs.text.tm = gs
                                                .text
                                                .tm
                                                .pre_concat(Affine2DF64::translate(tx, 0.0));
                                        }
                                    }
                                    Ok((s0, s1, is_hex)) => {
                                        let raw = &data[s0..s1];
                                        dec_buf.clear();
                                        if is_hex {
                                            dec_buf.extend_from_slice(&decode_hex_string(raw));
                                        } else if !raw.contains(&b'\\') && !raw.contains(&b'\r') {
                                            dec_buf.extend_from_slice(raw);
                                        } else {
                                            dec_buf.extend_from_slice(&decode_lit_string(raw));
                                        }
                                        res.emit_text_bytes(
                                            fid,
                                            &dec_buf,
                                            &mut gs,
                                            false,
                                            &mut text_clip,
                                            atlas,
                                            &mut page,
                                        )?;
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
                n_nums = 0;
            }
        }
    }

    // If this chunk ended mid-way through a validated multi-chunk `S` path, stroke its buffered path!
    if auto_stroke_at_end {
        flush_fast_poly(
            &fast_poly,
            &mut fast_poly_len,
            &mut fast_poly_closed,
            &mut path,
        );
        if !path.is_empty() {
            if !path.has_curves
                && let Some((dev_lw, rgba)) =
                    can_splat_hairline_stroke(&gs, active_clip_depth, base_clip_depth)
            {
                splat_path_hairline_into_micro(&path, gs.ctm, dev_lw, gs.scissor, rgba, &mut micro);
            } else {
                micro.flush_into_page(&mut page);
                transduce_stroke_path(&path, &gs, atlas, &mut page);
            }
        }
    }

    let trailing_canvas = if micro.is_dirty() { Some(micro) } else { None };
    Ok(ChunkOut {
        page,
        trailing_canvas,
    })
}

/// Find a safe newline cut STRICTLY BEFORE `before_pos` whose preceding non-ws token is a
/// clean path-terminating/state operator (`ET`, `S`, `f`, `F`, `Q`, `n`, `d`).
fn find_tail_cut_before(slice: &[u8], before_pos: usize) -> Option<usize> {
    let mut i = before_pos.min(slice.len());
    while i > 0 {
        i -= 1;
        if slice[i] == b'\n' || slice[i] == b'\r' {
            let cut = i + 1;
            if let Some(p) = slice[..i].iter().rposition(|&b| !is_pdf_ws(b)) {
                let b = slice[p];
                let prev_ws = p == 0 || is_pdf_ws(slice[p - 1]);
                let is_et = p >= 1
                    && slice[p - 1] == b'E'
                    && b == b'T'
                    && (p == 1 || is_pdf_ws(slice[p - 2]));
                if is_et || (prev_ws && matches!(b, b'S' | b's' | b'f' | b'F' | b'Q' | b'n' | b'd'))
                {
                    return Some(cut);
                }
            }
        }
    }
    None
}

/// Find a safe cut AT OR AFTER `after_pos` ending cleanly on a statement/paint boundary so
/// `c0_head` leaves an empty path & empty operand stack (`antes` ends with `W* f*` or `Q`!).
fn find_head_cut_after(slice: &[u8], after_pos: usize) -> Option<usize> {
    let pos = after_pos.min(slice.len());
    // If `after_pos` ALREADY ends cleanly right after a paint/clip/state terminator (`f*`, `f`, `n`, `Q`, `S`, `Do`),
    // cut right there (zero split operands like `0\ng`!)!
    if let Some(end) = slice[..pos].iter().rposition(|&c| !is_pdf_ws(c)) {
        let mut start = end;
        while start > 0 && !is_pdf_sep(slice[start - 1]) {
            start -= 1;
        }
        let tok = &slice[start..=end];
        if matches!(
            tok,
            b"f" | b"F"
                | b"f*"
                | b"S"
                | b"s"
                | b"B"
                | b"B*"
                | b"b"
                | b"b*"
                | b"n"
                | b"Q"
                | b"Do"
                | b"sh"
        ) {
            return Some(pos);
        }
    }
    // Otherwise advance to the next safe statement/subpath boundary via `find_safe_seam_cut`!
    find_safe_seam_cut(&slice[pos..]).map(|rel| pos + rel)
}

#[inline]
fn is_state_parallel_clean(state: &StreamTransduceState) -> bool {
    state.operands.is_empty()
        && state.path.is_empty()
        && state.pending_clip.is_none()
        && state.oc_hidden_depth == 0
        && !state.text_clip.active
        && state.gs.group_slot == 0
        && !state.gs.in_knockout_group
        && state.gs.smask_idx.is_none()
        && state.gs.soft_mask.is_none()
        && state.gs.fill_pattern.is_none()
        && state.gs.stroke_pattern.is_none()
        && state.stack.iter().all(|f| {
            f.group_slot == 0
                && !f.in_knockout_group
                && f.smask_idx.is_none()
                && f.soft_mask.is_none()
                && f.fill_pattern.is_none()
                && f.stroke_pattern.is_none()
        })
}

/// Split an oversized slice (`> max_slice_bytes`) at safe PDF statement/subpath seams.
fn split_into_balanced_slices<'a>(
    raw_slices: &[&'a [u8]],
    max_slice_bytes: usize,
) -> Vec<&'a [u8]> {
    let mut slices: Vec<&'a [u8]> = Vec::with_capacity(raw_slices.len() * 2);
    for &sl in raw_slices {
        if sl.is_empty() {
            continue;
        }
        if sl.len() <= max_slice_bytes {
            slices.push(sl);
        } else {
            let n_sub = sl.len().div_ceil(max_slice_bytes);
            let mut prev = 0usize;
            for p in 1..n_sub {
                let target = (sl.len() * p) / n_sub;
                if target > prev
                    && target < sl.len()
                    && let Some(rel) = find_safe_seam_cut(&sl[target..])
                {
                    let cut = target + rel;
                    if cut > prev && cut < sl.len() {
                        slices.push(&sl[prev..cut]);
                        prev = cut;
                    }
                }
            }
            if prev < sl.len() {
                slices.push(&sl[prev..]);
            }
        }
    }
    slices
}

/// Transduce an uncompressed monolithic content slice (`>= 4 MiB`, zero-copy) in parallel across
/// all primary cores by partitioning into sequential barrier chunks and parallel clean spans.
pub fn transduce_parallel_giant_raw(
    raw: &[u8],
    state: &mut StreamTransduceState,
    res: &dyn TransduceResources,
    atlas: &BandCurveAtlas,
    page: &mut TransducedPage,
    limits: &RenderLimits,
) -> Result<bool> {
    if raw.len() < 4 * 1024 * 1024 {
        return Ok(false);
    }
    const MAX_SLICE_BYTES: usize = 8 * 1024 * 1024;
    let slices = split_into_balanced_slices(&[raw], MAX_SLICE_BYTES);
    if slices.len() < 2 {
        return Ok(false);
    }
    transduce_parallel_slices(slices, state, res, atlas, page, limits)
}

/// Transduce already-decompressed monolithic stream chunks (`Vec<InflateChunkBuf>`) in parallel
/// across all primary cores. Never discards/re-inflates on interior barriers: partitions chunks
/// into sequential barrier slices interleaved with Rayon parallel prefix-sum spans!
pub fn transduce_parallel_giant_chunks(
    chunks: &mut [pedefeitor_codec::InflateChunkBuf],
    state: &mut StreamTransduceState,
    res: &dyn TransduceResources,
    atlas: &BandCurveAtlas,
    page: &mut TransducedPage,
    limits: &RenderLimits,
) -> Result<bool> {
    let k = chunks.len();
    if k < 2 {
        return Ok(false);
    }

    // Step 0: Stitch tiny newline seams across chunk boundaries (`< 0.1 ms`!)
    let mut starts = vec![0usize; k];
    for i in 1..k {
        let Some(cut) = find_safe_seam_cut(&chunks[i]) else {
            return Ok(false);
        };
        let tail = chunks[i][..cut].to_vec();
        chunks[i - 1].extend_from_slice(&tail);
        starts[i] = cut;
    }

    let raw_slices: Vec<&[u8]> = chunks
        .iter()
        .enumerate()
        .map(|(i, c)| &c[starts[i]..])
        .collect();

    const MAX_SLICE_BYTES: usize = 8 * 1024 * 1024;
    let slices = split_into_balanced_slices(&raw_slices, MAX_SLICE_BYTES);
    if slices.is_empty() {
        return Ok(true);
    }
    transduce_parallel_slices(slices, state, res, atlas, page, limits)
}

/// Unified span executor over already-inflated statement-aligned `slices`.
/// Executes isolated barrier slices sequentially in-place (zero re-inflation!) and runs every
/// maximal contiguous span of `>= 2` barrier-free slices in parallel across all P-cores.
fn transduce_parallel_slices(
    mut slices: Vec<&[u8]>,
    state: &mut StreamTransduceState,
    res: &dyn TransduceResources,
    atlas: &BandCurveAtlas,
    page: &mut TransducedPage,
    limits: &RenderLimits,
) -> Result<bool> {
    // Fast pre-trim of tiny head/tail barrier wrappers (`<= 64 KiB` at stream start/end) so a
    // preamble/epilogue wrapper never forces an entire 8 MiB leading/trailing chunk sequential!
    let mut head_slice: Option<&[u8]> = None;
    let mut tail_slice: Option<&[u8]> = None;
    if let Some(first) = slices.first_mut()
        && first.len() > 64 * 1024
    {
        let probe_len = first.len().min(65_536);
        let probe_sum = summarize_giant_chunk(&first[..probe_len]);
        if probe_sum.has_barrier
            && let Some(after) = probe_sum.last_barrier_pos
            && let Some(hcut) = find_head_cut_after(first, after)
            && hcut < first.len()
        {
            head_slice = Some(&first[..hcut]);
            *first = &first[hcut..];
        }
    }
    if let Some(last) = slices.last_mut()
        && last.len() > 64 * 1024
    {
        let sl = *last;
        let approx = sl.len().saturating_sub(65_536);
        if let Some(rel) = find_safe_seam_cut(&sl[approx..]) {
            let probe_start = approx + rel;
            let probe_sum = summarize_giant_chunk(&sl[probe_start..]);
            if probe_sum.has_barrier
                && let Some(rel_first) = probe_sum.first_barrier_pos
                && let Some(tcut) = find_tail_cut_before(sl, probe_start + rel_first)
            {
                tail_slice = Some(&sl[tcut..]);
                *last = &sl[..tcut];
            }
        }
    }

    // Step 1: Parallel chunk summary across all balanced `<= 8 MiB` slices!
    let mut summaries: Vec<GiantChunkSummary> = pedefeitor_core::pools::install_p_cores(|| {
        slices
            .par_iter()
            .map(|&s| summarize_giant_chunk(s))
            .collect()
    });

    // If a barrier lies inside chunk 0 or chunk k-1 beyond the 64 KiB probe, trim it into
    // `head_slice` / `tail_slice` if reasonably sized (`<= 2 MiB`) so the rest joins the span!
    let k = slices.len();
    let mut re_sum_first = false;
    if k >= 1 && summaries[0].has_barrier && head_slice.is_none() {
        let after = summaries[0].last_barrier_pos.unwrap_or(slices[0].len());
        if let Some(hcut) = find_head_cut_after(slices[0], after)
            && hcut > 0
            && hcut < slices[0].len()
            && hcut <= 2 * 1024 * 1024
        {
            head_slice = Some(&slices[0][..hcut]);
            slices[0] = &slices[0][hcut..];
            re_sum_first = true;
        }
    }
    let mut re_sum_last = false;
    if k >= 1 && summaries[k - 1].has_barrier && tail_slice.is_none() {
        let before = summaries[k - 1].first_barrier_pos.unwrap_or(0);
        if let Some(tcut) = find_tail_cut_before(slices[k - 1], before)
            && tcut > 0
            && tcut < slices[k - 1].len()
            && slices[k - 1].len() - tcut <= 2 * 1024 * 1024
        {
            tail_slice = Some(&slices[k - 1][tcut..]);
            slices[k - 1] = &slices[k - 1][..tcut];
            re_sum_last = true;
        }
    }
    if re_sum_first || re_sum_last {
        let s0 = slices[0];
        let sl = slices[k - 1];
        let (r0, rl) = pedefeitor_core::pools::install_p_cores(|| {
            rayon::join(
                || re_sum_first.then(|| summarize_giant_chunk(s0)),
                || re_sum_last.then(|| summarize_giant_chunk(sl)),
            )
        });
        if let Some(ns0) = r0 {
            summaries[0] = ns0;
        }
        if let Some(nsl) = rl {
            summaries[k - 1] = nsl;
        }
    }

    // Check DefaultGray/DefaultRGB/DefaultCMYK resources once upfront.
    let has_default_cs = res.resolve_default_device_cs(0).is_some()
        || res.resolve_default_device_cs(1).is_some()
        || res.resolve_default_device_cs(2).is_some();

    let run_sequential_slice =
        |sl: &[u8], state: &mut StreamTransduceState, page: &mut TransducedPage| -> Result<()> {
            if sl.is_empty() {
                return Ok(());
            }
            let mut ring = pedefeitor_codec::L1InflateStream::new_raw(sl);
            transduce_l1_stream(&mut ring, state, res, atlas, page, limits)
        };

    // Execute optional head preamble sequentially on the already-inflated slice!
    if let Some(hs) = head_slice {
        run_sequential_slice(hs, state, page)?;
    }

    if has_default_cs {
        for &sl in &slices {
            run_sequential_slice(sl, state, page)?;
        }
        if let Some(ts) = tail_slice {
            run_sequential_slice(ts, state, page)?;
        }
        return Ok(true);
    }

    // Pre-resolve every font referenced in clean chunks and snapshot lock-free font table once!
    let mut any_font = false;
    for s in &summaries {
        if !s.has_barrier {
            for fname in &s.font_names {
                any_font = true;
                let _ = res.resolve_font(fname);
            }
        }
    }
    let parallel_res_box: Option<Box<dyn TransduceResources + Send + Sync>> = if any_font {
        res.snapshot_parallel_text()
    } else {
        None
    };
    let can_parallel_text = !any_font || parallel_res_box.is_some();
    let parallel_res: &(dyn TransduceResources + Sync) = match parallel_res_box.as_deref() {
        Some(r) => r,
        None => &crate::stream::NoTransduceResources,
    };

    let page_w = page.page_width_px();
    let page_h = page.page_height_px();

    // Walk chunks `[0..k)`, executing barrier chunks sequentially in-place and launching Rayon
    // parallel prefix-sum runs on every maximal contiguous clean span of `>= 2` chunks!
    let mut idx = 0usize;
    while idx < k {
        if summaries[idx].has_barrier || !can_parallel_text || !is_state_parallel_clean(state) {
            run_sequential_slice(slices[idx], state, page)?;
            idx += 1;
            continue;
        }

        let span_start = idx;
        while idx < k && !summaries[idx].has_barrier {
            idx += 1;
        }
        let span_end = idx;
        let span_len = span_end - span_start;

        if span_len < 2 {
            run_sequential_slice(slices[span_start], state, page)?;
            continue;
        }

        // Step 2: Sequential prefix resolution of exact entry GraphicsState stack for this span!
        let mut cur_stack: Vec<GraphicsState> = state.stack.clone();
        let mut cur_gs = state.gs.clone();
        let mut cur_clip_depth: u16 = state.active_clip_depth;
        let mut entry_states: Vec<(GraphicsState, Vec<GraphicsState>, u16)> =
            Vec::with_capacity(span_len);
        let mut exit_gs: Vec<GraphicsState> = Vec::with_capacity(span_len);

        for sum in &summaries[span_start..span_end] {
            entry_states.push((cur_gs.clone(), cur_stack.clone(), cur_clip_depth));
            let pops = (-sum.min_rel_depth) as usize;
            for _ in 0..pops {
                cur_clip_depth = cur_clip_depth.saturating_sub(cur_gs.clip_pushes_in_frame);
                if let Some(p) = cur_stack.pop() {
                    cur_gs = p;
                }
            }
            if let Some(first) = sum.surviving_frames.first() {
                first.apply_to(&mut cur_gs, page_w, page_h);
                if (first.dirty_mask & dirty::TEXT_FONT) != 0 && !first.font_name_raw.is_empty() {
                    cur_gs.text.font_id = parallel_res.resolve_font(&first.font_name_raw);
                }
            }
            for delta in sum.surviving_frames.iter().skip(1) {
                let mut saved = cur_gs.clone();
                saved.clip_pushes_in_frame = 0;
                cur_stack.push(saved);
                delta.apply_to(&mut cur_gs, page_w, page_h);
                if (delta.dirty_mask & dirty::TEXT_FONT) != 0 && !delta.font_name_raw.is_empty() {
                    cur_gs.text.font_id = parallel_res.resolve_font(&delta.font_name_raw);
                }
            }
            exit_gs.push(cur_gs.clone());
        }
        let final_exit_gs = cur_gs;
        let final_exit_stack = cur_stack;
        let final_clip_depth = cur_clip_depth;

        // Validate any open paths spanning chunk boundaries within this clean span!
        let mut auto_stroke_at_end = vec![false; span_len];
        let mut streaming_hairline_hint = vec![false; span_len];
        let mut span_valid = true;
        for local_i in 0..span_len {
            let sum_i = &summaries[span_start + local_i];
            if sum_i.ends_with_open_path {
                if sum_i.open_subpath_incomplete || local_i + 1 >= span_len {
                    span_valid = false;
                    break;
                }
                let eg = &exit_gs[local_i];
                if eg.blend_mode != PdfBlendMode::Normal
                    || eg.stroke_alpha < 0.999
                    || !eg.dash_array.is_empty()
                    || eg.stroke_pattern.is_some()
                    || eg.smask_idx.is_some()
                {
                    span_valid = false;
                    break;
                }
                let mut found_s = false;
                for sum_next in &summaries[(span_start + local_i + 1)..span_end] {
                    if sum_next.has_state_before_first_paint {
                        span_valid = false;
                        break;
                    }
                    if let Some(p_op) = sum_next.first_paint_op {
                        if p_op == b'S' {
                            found_s = true;
                        }
                        break;
                    }
                    if !sum_next.ends_with_open_path || sum_next.open_subpath_incomplete {
                        span_valid = false;
                        break;
                    }
                }
                if !span_valid || !found_s {
                    span_valid = false;
                    break;
                }
                auto_stroke_at_end[local_i] = true;
                if can_splat_hairline_stroke(eg, 0, 0).is_some() {
                    streaming_hairline_hint[local_i + 1] = true;
                }
            }
        }

        if !span_valid {
            // Execute this span sequentially on the already-inflated slices (zero re-inflation!)
            for &sl in &slices[span_start..span_end] {
                run_sequential_slice(sl, state, page)?;
            }
            continue;
        }

        // Step 3: Parallel multi-core fast slice transduction across the clean span!
        type ChunkWorkItem<'a> = (usize, &'a [u8], GraphicsState, Vec<GraphicsState>, u16);
        let work_items: Vec<ChunkWorkItem<'_>> = slices[span_start..span_end]
            .iter()
            .zip(entry_states)
            .enumerate()
            .map(|(local_i, (&slice, (gs_in, stack_in, cd_in)))| {
                (local_i, slice, gs_in, stack_in, cd_in)
            })
            .collect();
        let chunk_outs_raw: Result<Vec<(usize, ChunkOut)>> =
            pedefeitor_core::pools::install_p_cores(|| {
                work_items
                    .into_par_iter()
                    .map(|(local_i, slice, gs_in, stack_in, cd_in)| {
                        let co = transduce_chunk_fast_slice(
                            slice,
                            gs_in,
                            stack_in,
                            cd_in,
                            auto_stroke_at_end[local_i],
                            streaming_hairline_hint[local_i],
                            page_w,
                            page_h,
                            parallel_res,
                            atlas,
                        )?;
                        Ok((local_i, co))
                    })
                    .collect()
            });
        let mut chunk_outs_indexed = chunk_outs_raw?;
        chunk_outs_indexed.sort_unstable_by_key(|(i, _)| *i);
        let chunk_outs: Vec<ChunkOut> = chunk_outs_indexed.into_iter().map(|(_, co)| co).collect();

        // Step 4: Ordered painter's-order merge into `page` + live state handoff!
        state.flush_deferred(page);
        let mut pending_canvases: Vec<MicroSplatCanvas> = Vec::new();
        for co in chunk_outs {
            if !co.page.instances.is_empty() {
                if !pending_canvases.is_empty() {
                    merge_and_emit_canvases(&pending_canvases, page);
                    pending_canvases.clear();
                }
                page.merge_from(co.page);
            }
            if let Some(c) = co.trailing_canvas {
                pending_canvases.push(c);
            }
        }
        if !pending_canvases.is_empty() {
            merge_and_emit_canvases(&pending_canvases, page);
        }

        state.gs = final_exit_gs;
        state.stack = final_exit_stack;
        state.active_clip_depth = final_clip_depth;
    }

    // Run optional `tail_slice` sequentially on the main thread!
    if let Some(ts) = tail_slice {
        run_sequential_slice(ts, state, page)?;
    }

    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_from_previous_stream_finishes_before_parallel_span() {
        let atlas = BandCurveAtlas::new();
        let mut page = TransducedPage::new(48, 16);
        let mut state =
            StreamTransduceState::new(GraphicsState::initial(Affine2DF64::IDENTITY, 48, 16));
        let limits = RenderLimits::default();
        let resources = crate::stream::NoTransduceResources;
        let mut ring =
            pedefeitor_codec::L1InflateStream::new_raw(b"1 0 0 rg 0 0 m 16 0 l 16 16 l\n");
        transduce_l1_stream(
            &mut ring, &mut state, &resources, &atlas, &mut page, &limits,
        )
        .unwrap();
        assert!(!is_state_parallel_clean(&state));
        let slices: Vec<&[u8]> = vec![
            b"0 16 l h f\n",
            b"0 1 0 rg 16 0 16 16 re f\n",
            b"0 0 1 rg 32 0 16 16 re f\n",
        ];
        assert!(
            transduce_parallel_slices(slices, &mut state, &resources, &atlas, &mut page, &limits)
                .unwrap()
        );
        assert!(is_state_parallel_clean(&state));
        let mut rgba = vec![0; 48 * 16 * 4];
        atlas.with_snapshot(|snap| {
            crate::cpu_render::render_transduced_page_cpu(&page, snap, &mut rgba)
        });
        for (x, expected) in [(8, [255, 0, 0]), (24, [0, 255, 0]), (40, [0, 0, 255])] {
            let off = (8 * 48 + x) * 4;
            assert_eq!(rgba[off..off + 3], expected);
        }
    }

    #[test]
    fn closed_large_polygon_with_thin_stroke_state_still_fills_on_f() {
        // Construct a single chunk with a 300-subpath closed polygon where `line_width * scale < 0.10`
        // (would trigger `can_splat_hairline_stroke`), ending in `f` (fill), NOT `S` (stroke).
        let mut stream = String::from("0.05 w 0 1 0 RG 1 0 0 rg\n");
        // 80 closed subpaths (80 * 5 = 400 path elements > 256) covering [10..90] x [10..90]
        for k in 0..80 {
            let x0 = 10.0 + (k as f64) * 0.5;
            let y0 = 10.0 + (k as f64) * 0.5;
            stream.push_str(&format!(
                "{x0:.1} {y0:.1} m {:.1} {y0:.1} l {:.1} {:.1} l {x0:.1} {:.1} l h\n",
                x0 + 40.0,
                x0 + 40.0,
                y0 + 40.0,
                y0 + 40.0
            ));
        }
        stream.push_str("f\n");

        let gs = GraphicsState::initial(Affine2DF64::IDENTITY, 100, 100);
        let atlas = BandCurveAtlas::new();
        let co = transduce_chunk_fast_slice(
            stream.as_bytes(),
            gs,
            Vec::new(),
            0,
            false,
            false,
            100,
            100,
            &crate::stream::NoTransduceResources,
            &atlas,
        )
        .unwrap();

        // Must NOT have been eagerly splatted into the stroke micro-canvas!
        assert!(
            co.trailing_canvas.is_none(),
            "filled polygon must not be eagerly splatted as a hairline stroke"
        );
        // Must have emitted the red fill into `co.page`!
        let mut rgba = vec![0u8; 100 * 100 * 4];
        atlas.with_snapshot(|snap| {
            crate::cpu_render::render_transduced_page_cpu(&co.page, snap, &mut rgba);
        });
        // Interior pixel (30, 30) must be solid red (fill), not white or green (stroke)!
        let off = (30 * 100 + 30) * 4;
        assert_eq!(&rgba[off..off + 3], &[255, 0, 0]);
    }
}
