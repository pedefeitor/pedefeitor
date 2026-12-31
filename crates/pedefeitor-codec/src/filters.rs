//! Complete PDF 1.7 / 2.0 stream decompression filter implementations:
//! FlateDecode (`zlib-rs`), BrotliDecode, LZWDecode, ASCIIHexDecode, ASCII85Decode,
//! RunLengthDecode, CCITTFaxDecode, and DCTDecode (`zune-jpeg`).

use std::io::{self, Read, Write};

use flate2::read::{DeflateDecoder, ZlibDecoder};
use pedefeitor_core::{Atom, PdfError, Result};
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

use crate::ccitt::{CcittParams, decode_ccitt};
use crate::predictor::{
    PredictorConfig, apply_predictor, reverse_png_row_into_with_level, reverse_tiff2_row_in_place,
};

/// Supported PDF stream compression filters.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum FilterKind {
    Flate,
    Brotli,
    Dct,
    AsciiHex,
    Ascii85,
    Lzw,
    RunLength,
    CcittFax,
    Jbig2,
    Jpx,
    /// Pass-through filter (stream decryption already performed in `pedefeitor-parse`).
    Crypt,
}

impl FilterKind {
    pub fn from_atom(atom: Atom) -> Option<Self> {
        match atom {
            Atom::FLATE_DECODE | Atom::FL => Some(Self::Flate),
            Atom::BROTLI_DECODE => Some(Self::Brotli),
            Atom::DCT_DECODE | Atom::DCT => Some(Self::Dct),
            Atom::ASCII_HEX_DECODE | Atom::AHX => Some(Self::AsciiHex),
            Atom::ASCII85_DECODE | Atom::A85 => Some(Self::Ascii85),
            Atom::LZW_DECODE | Atom::LZW => Some(Self::Lzw),
            Atom::RUN_LENGTH_DECODE | Atom::RL => Some(Self::RunLength),
            Atom::CCITT_FAX_DECODE | Atom::CCF => Some(Self::CcittFax),
            Atom::JBIG2_DECODE => Some(Self::Jbig2),
            Atom::JPX_DECODE => Some(Self::Jpx),
            Atom::CRYPT => Some(Self::Crypt),
            _ => None,
        }
    }
}

/// Filter + parameters entry in a PDF stream's `/Filter` + `/DecodeParms` pipeline.
#[derive(Debug, Clone)]
pub struct FilterSpec {
    pub kind: FilterKind,
    pub predictor: PredictorConfig,
    /// LZW `/EarlyChange` (PDF default is `1`).
    pub early_change: bool,
    /// CCITT `/DecodeParms`.
    pub ccitt: CcittParams,
    /// DCT `/ColorTransform` override (`None` = auto from Adobe APP14 / JPEG markers).
    pub color_transform: Option<i32>,
    /// Optional JBIG2 `/JBIG2Globals` shared symbol dictionary stream bytes.
    pub jbig2_globals: Option<Vec<u8>>,
}

impl FilterSpec {
    pub fn simple(kind: FilterKind) -> Self {
        Self {
            kind,
            predictor: PredictorConfig::default(),
            early_change: true,
            ccitt: CcittParams::default(),
            color_transform: None,
            jbig2_globals: None,
        }
    }
}

/// Decoded JPEG image metadata + pixel buffer from `zune-jpeg`.
#[derive(Debug, Clone)]
pub struct DecodedJpeg {
    pub width: u32,
    pub height: u32,
    pub components: u8,
    pub is_cmyk: bool,
    pub data: Vec<u8>,
}

/// Decoded JPEG 2000 image metadata + pixel buffer from native pure-Rust `crate::jpx`.
#[derive(Debug, Clone)]
pub struct DecodedJpx {
    pub width: u32,
    pub height: u32,
    pub components: u8,
    pub has_alpha: bool,
    pub is_cmyk: bool,
    pub data: Vec<u8>,
}

/// Decode a complete PDF filter pipeline sequentially into a bounded byte buffer.
pub fn decode_filter_chain(
    raw: &[u8],
    chain: &[FilterSpec],
    expected_len: Option<usize>,
    max_bytes: usize,
) -> Result<Vec<u8>> {
    if chain.is_empty() {
        if raw.len() > max_bytes {
            return Err(PdfError::LimitExceeded("max_stream_bytes"));
        }
        return Ok(raw.to_vec());
    }

    let mut cur: std::borrow::Cow<'_, [u8]> = std::borrow::Cow::Borrowed(raw);
    for (idx, spec) in chain.iter().enumerate() {
        let hint = if idx + 1 == chain.len() {
            expected_len
        } else {
            None
        };
        let next = decode_single_filter(&cur, spec, hint, max_bytes)?;
        cur = std::borrow::Cow::Owned(next);
    }
    Ok(cur.into_owned())
}

pub fn decode_single_filter(
    input: &[u8],
    spec: &FilterSpec,
    expected_len: Option<usize>,
    max_bytes: usize,
) -> Result<Vec<u8>> {
    match spec.kind {
        FilterKind::Flate => {
            let dec = decode_flate(input, expected_len, max_bytes)?;
            if spec.predictor.predictor >= 2 {
                apply_predictor(&dec, &spec.predictor, max_bytes)
            } else {
                Ok(dec)
            }
        }
        FilterKind::Brotli => {
            let dec = decode_brotli(input, expected_len, max_bytes)?;
            if spec.predictor.predictor >= 2 {
                apply_predictor(&dec, &spec.predictor, max_bytes)
            } else {
                Ok(dec)
            }
        }
        FilterKind::AsciiHex => decode_ascii_hex(input, max_bytes),
        FilterKind::Ascii85 => decode_ascii85(input, max_bytes),
        FilterKind::RunLength => decode_run_length(input, max_bytes),
        FilterKind::Lzw => {
            let dec = decode_lzw(input, spec.early_change, max_bytes)?;
            if spec.predictor.predictor >= 2 {
                apply_predictor(&dec, &spec.predictor, max_bytes)
            } else {
                Ok(dec)
            }
        }
        FilterKind::CcittFax => decode_ccitt(input, &spec.ccitt, max_bytes),
        FilterKind::Dct => Ok(decode_jpeg(input, max_bytes)?.data),
        FilterKind::Jbig2 => decode_jbig2(input, spec.jbig2_globals.as_deref(), max_bytes),
        FilterKind::Jpx => Ok(decode_jpx(input, max_bytes)?.data),
        FilterKind::Crypt => {
            if input.len() > max_bytes {
                return Err(PdfError::LimitExceeded("max_stream_bytes"));
            }
            Ok(input.to_vec())
        }
    }
}

/// `FlateDecode` backed by pure-Rust `zlib-rs` via `flate2` (zero-bounce direct inflate into `out`).
pub fn decode_flate(
    input: &[u8],
    expected_len: Option<usize>,
    max_bytes: usize,
) -> Result<Vec<u8>> {
    let trimmed = input
        .iter()
        .position(|&b| !matches!(b, b' ' | b'\r' | b'\n' | b'\t'))
        .map_or(input, |i| &input[i..]);
    let cap = expected_len
        .unwrap_or_else(|| trimmed.len().saturating_mul(3).max(4096))
        .min(max_bytes.min(16 * 1024 * 1024));
    let mut out = Vec::with_capacity(cap);
    let mut decomp = flate2::Decompress::new(true);
    let mut in_pos = 0usize;
    let mut zlib_err: Option<String> = None;
    loop {
        if out.len() == out.capacity() {
            let add = out.capacity().clamp(32_768, 4 * 1024 * 1024);
            let target = out
                .len()
                .saturating_add(add)
                .min(max_bytes.saturating_add(1));
            if target <= out.len() {
                return Err(PdfError::LimitExceeded("max_stream_bytes"));
            }
            out.reserve(target - out.len());
        }
        let before_in = decomp.total_in();
        let before_out = decomp.total_out();
        let status =
            decomp.decompress_vec(&trimmed[in_pos..], &mut out, flate2::FlushDecompress::None);
        let consumed = (decomp.total_in() - before_in) as usize;
        let produced = (decomp.total_out() - before_out) as usize;
        in_pos += consumed;
        if out.len() > max_bytes {
            return Err(PdfError::LimitExceeded("max_stream_bytes"));
        }
        match status {
            Ok(flate2::Status::StreamEnd) => break,
            Ok(flate2::Status::Ok | flate2::Status::BufError) => {
                if consumed == 0 && produced == 0 {
                    if in_pos >= trimmed.len() {
                        break;
                    }
                    // Output buffer might be full at exact `max_bytes`
                    if out.len() >= max_bytes {
                        return Err(PdfError::LimitExceeded("max_stream_bytes"));
                    }
                    out.reserve(32_768);
                }
            }
            Err(e) => {
                zlib_err = Some(e.to_string());
                break;
            }
        }
    }
    if let Some(e) = zlib_err {
        // Recover streams with corrupt trailing Adler-32 checksums or missing zlib headers:
        // `zlib-rs` drops the final chunk when Adler-32 fails, whereas raw `DeflateDecoder`
        // on `&trimmed[2..]` recovers all uncompressed bytes.
        let mut best = out;
        let mut chunk = [0u8; 16_384];
        for raw_slice in [
            if trimmed.len() > 2 && (trimmed[0] & 0x0F) == 8 {
                Some(&trimmed[2..])
            } else {
                None
            },
            Some(trimmed),
        ]
        .into_iter()
        .flatten()
        {
            let mut raw_dec = DeflateDecoder::new(raw_slice);
            let mut raw_out = Vec::with_capacity(cap);
            loop {
                match raw_dec.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        if raw_out.len().saturating_add(n) > max_bytes {
                            return Err(PdfError::LimitExceeded("max_stream_bytes"));
                        }
                        raw_out.extend_from_slice(&chunk[..n]);
                    }
                    Err(_) => break,
                }
            }
            if raw_out.len() > best.len() {
                best = raw_out;
            }
        }
        if !best.is_empty() {
            return Ok(best);
        }
        return Err(PdfError::Codec {
            filter: "FlateDecode",
            msg: e,
        });
    }
    Ok(out)
}

/// Bounded writer enforcing `max_bytes` during streaming Brotli decompression.
struct BoundedWriter {
    buf: Vec<u8>,
    max_bytes: usize,
}

impl Write for BoundedWriter {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.buf.len().saturating_add(data.len()) > self.max_bytes {
            return Err(io::Error::other("max_stream_bytes exceeded"));
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// PDF 2.0 `BrotliDecode` via pure-Rust `brotli`.
pub fn decode_brotli(
    input: &[u8],
    expected_len: Option<usize>,
    max_bytes: usize,
) -> Result<Vec<u8>> {
    let cap = expected_len
        .unwrap_or_else(|| input.len().saturating_mul(2))
        .min(max_bytes.min(8 * 1024 * 1024));
    let mut reader = io::Cursor::new(input);
    let mut writer = BoundedWriter {
        buf: Vec::with_capacity(cap),
        max_bytes,
    };
    brotli::BrotliDecompress(&mut reader, &mut writer).map_err(|e| {
        if writer.buf.len() >= max_bytes {
            PdfError::LimitExceeded("max_stream_bytes")
        } else {
            PdfError::Codec {
                filter: "BrotliDecode",
                msg: e.to_string(),
            }
        }
    })?;
    Ok(writer.buf)
}

/// `DCTDecode` via pure-Rust `zune-jpeg`, preserving raw RGB8 / CMYK8 / Luma8 channels
/// without mangling non-inverted PDF CMYK streams!
pub fn decode_jpeg(input: &[u8], max_bytes: usize) -> Result<DecodedJpeg> {
    decode_jpeg_with_transform(input, None, max_bytes)
}

/// Rewrite or inject a 14-byte Adobe APP14 marker (`FF EE 00 0E "Adobe" ... <transform>`)
/// when a PDF image explicitly specifies `/DecodeParms << /ColorTransform 0|1 >>` (ISO 32000-1 §7.4.8).
pub(crate) fn patch_jpeg_adobe_transform(
    jpeg_bytes: &[u8],
    pdf_color_transform: i32,
    num_comps: u8,
) -> Vec<u8> {
    // PDF ColorTransform: 0 = no transform (raw RGB or CMYK), 1 = YCbCr (3-ch) or YCCK (4-ch)
    let app14_transform: u8 = if pdf_color_transform == 0 {
        0
    } else if num_comps == 4 {
        2 // YCCK
    } else {
        1 // YCbCr
    };
    let mut out = Vec::with_capacity(jpeg_bytes.len() + 16);
    if jpeg_bytes.len() < 2 || jpeg_bytes[0] != 0xFF || jpeg_bytes[1] != 0xD8 {
        out.extend_from_slice(jpeg_bytes);
        return out;
    }
    out.extend_from_slice(&jpeg_bytes[..2]); // SOI
    // Inject synthetic Adobe APP14 right after SOI
    out.extend_from_slice(&[
        0xFF,
        0xEE,
        0x00,
        0x0E,
        b'A',
        b'd',
        b'o',
        b'b',
        b'e',
        0x00,
        0x64,
        0x00,
        0x00,
        0x00,
        0x00,
        app14_transform,
    ]);
    // Copy remaining markers, stripping any pre-existing Adobe APP14 so ours takes effect
    let mut i = 2usize;
    while i < jpeg_bytes.len() {
        if jpeg_bytes[i] == 0xFF && i + 1 < jpeg_bytes.len() {
            let mk = jpeg_bytes[i + 1];
            if mk == 0xDA || mk == 0xD9 {
                // Start of Scan or EOI: copy rest verbatim!
                out.extend_from_slice(&jpeg_bytes[i..]);
                return out;
            }
            if mk == 0xFF || mk == 0x00 || (0xD0..=0xD8).contains(&mk) || mk == 0x01 {
                out.push(jpeg_bytes[i]);
                out.push(mk);
                i += 2;
                continue;
            }
            if i + 3 < jpeg_bytes.len() {
                let seg_len = u16::from_be_bytes([jpeg_bytes[i + 2], jpeg_bytes[i + 3]]) as usize;
                let end = (i + 2 + seg_len).min(jpeg_bytes.len());
                let is_adobe_app14 = mk == 0xEE
                    && seg_len >= 14
                    && i + 9 <= jpeg_bytes.len()
                    && &jpeg_bytes[i + 4..i + 9] == b"Adobe";
                if !is_adobe_app14 {
                    out.extend_from_slice(&jpeg_bytes[i..end]);
                }
                i = end;
                continue;
            }
        }
        out.extend_from_slice(&jpeg_bytes[i..]);
        break;
    }
    out
}

/// Detect 3-component JPEGs without JFIF/Adobe APP14 markers whose `SOF` component IDs are
/// ASCII `'R'`, `'G'`, `'B'` (ISO 32000-1 §7.4.8 / IJG convention: raw RGB, no YCbCr transform).
pub(crate) fn jpeg_has_raw_rgb_component_ids(jpeg_bytes: &[u8]) -> bool {
    if jpeg_bytes.len() < 4 || jpeg_bytes[0] != 0xFF || jpeg_bytes[1] != 0xD8 {
        return false;
    }
    let mut i = 2usize;
    while i + 3 < jpeg_bytes.len() {
        if jpeg_bytes[i] != 0xFF {
            return false;
        }
        let mk = jpeg_bytes[i + 1];
        if mk == 0xFF || mk == 0x00 || (0xD0..=0xD8).contains(&mk) || mk == 0x01 {
            i += 2;
            continue;
        }
        if mk == 0xDA || mk == 0xD9 {
            return false;
        }
        let seg_len = u16::from_be_bytes([jpeg_bytes[i + 2], jpeg_bytes[i + 3]]) as usize;
        if seg_len < 2 || i + 2 + seg_len > jpeg_bytes.len() {
            return false;
        }
        let payload = &jpeg_bytes[i + 4..i + 2 + seg_len];
        // If explicit JFIF APP0 or Adobe APP14 exists, let zune-jpeg's standard marker logic decide.
        if mk == 0xE0 && payload.starts_with(b"JFIF\0") {
            return false;
        }
        if mk == 0xEE && payload.starts_with(b"Adobe") {
            return false;
        }
        // SOF0/1/2/3/9/10/11
        if matches!(mk, 0xC0..=0xC3 | 0xC9..=0xCB) && payload.len() >= 15 && payload[5] == 3 {
            return payload[6] == b'R' && payload[9] == b'G' && payload[12] == b'B';
        }
        i += 2 + seg_len;
    }
    false
}

/// `DCTDecode` honoring PDF `/DecodeParms /ColorTransform` (`0` = raw RGB/CMYK, `1` = YCbCr/YCCK)
/// and preserving 4-component CMYK/YCCK output so PDF's `/ColorSpace` and `/Decode` invert accurately.
pub fn decode_jpeg_with_transform(
    input: &[u8],
    color_transform: Option<i32>,
    max_bytes: usize,
) -> Result<DecodedJpeg> {
    let start = input
        .windows(2)
        .position(|w| w == [0xFF, 0xD8])
        .unwrap_or(0);
    let raw_jpeg = &input[start..];

    // Guard against hostile progressive JPEG bombs with hundreds of SOS (`0xFF 0xDA`) scans!
    let sos_count = raw_jpeg.windows(2).filter(|w| *w == [0xFF, 0xDA]).count();
    if sos_count > 128 {
        return Err(PdfError::LimitExceeded("excessive progressive JPEG scans"));
    }

    let base_opts = DecoderOptions::default()
        .set_max_width(65535)
        .set_max_height(65535);

    // Probe headers first so we know component count before optionally patching APP14
    let mut probe0 = JpegDecoder::new_with_options(ZCursor::new(raw_jpeg), base_opts);
    probe0.decode_headers().map_err(|e| PdfError::Codec {
        filter: "DCTDecode",
        msg: format!("{e:?}"),
    })?;
    let info0 = probe0.info().ok_or_else(|| PdfError::Codec {
        filter: "DCTDecode",
        msg: "missing JPEG header info".to_string(),
    })?;

    let effective_ct = color_transform.or_else(|| {
        if info0.components == 3 && jpeg_has_raw_rgb_component_ids(raw_jpeg) {
            Some(0)
        } else {
            None
        }
    });

    let patched_buf;
    let (probe, jpeg_bytes) = if let Some(ct) = effective_ct {
        patched_buf = patch_jpeg_adobe_transform(raw_jpeg, ct, info0.components);
        let mut p = JpegDecoder::new_with_options(ZCursor::new(patched_buf.as_slice()), base_opts);
        p.decode_headers().map_err(|e| PdfError::Codec {
            filter: "DCTDecode",
            msg: format!("{e:?}"),
        })?;
        (p, patched_buf.as_slice())
    } else {
        (probe0, raw_jpeg)
    };

    let info = probe.info().ok_or_else(|| PdfError::Codec {
        filter: "DCTDecode",
        msg: "missing JPEG header info".to_string(),
    })?;
    let in_cs = probe.input_colorspace();

    // IMPORTANT zune-jpeg quirks:
    // 1. APP14 transform=0 sets `input_colorspace = CMYK` during `decode_headers()` even for
    //    3-component RGB JPEGs, deferring the 3-component RGB fixup until `decode()`.
    //    So check `info.components == 4` before entering the 4-channel CMYK/YCCK path!
    // 2. zune-jpeg rejects `(YCCK, CMYK)` as unimplemented, whereas `(YCCK, YCCK)` and `(CMYK, CMYK)`
    //    both hit `input_colorspace == output_colorspace` and copy all 4 raw channels untouched!
    let is_ycck = info.components == 4 && in_cs == Some(ColorSpace::YCCK);
    let is_cmyk_raw = info.components == 4 && in_cs == Some(ColorSpace::CMYK);
    let (mut decoder, out_cs) = if is_ycck {
        let opts = base_opts.jpeg_set_out_colorspace(ColorSpace::YCCK);
        let mut d = JpegDecoder::new_with_options(ZCursor::new(jpeg_bytes), opts);
        d.decode_headers().map_err(|e| PdfError::Codec {
            filter: "DCTDecode",
            msg: format!("{e:?}"),
        })?;
        (d, ColorSpace::YCCK)
    } else if is_cmyk_raw || info.components == 4 {
        let opts = base_opts.jpeg_set_out_colorspace(ColorSpace::CMYK);
        let mut d = JpegDecoder::new_with_options(ZCursor::new(jpeg_bytes), opts);
        d.decode_headers().map_err(|e| PdfError::Codec {
            filter: "DCTDecode",
            msg: format!("{e:?}"),
        })?;
        (d, ColorSpace::CMYK)
    } else if info.components == 1 {
        let opts = base_opts.jpeg_set_out_colorspace(ColorSpace::Luma);
        let mut d = JpegDecoder::new_with_options(ZCursor::new(jpeg_bytes), opts);
        d.decode_headers().map_err(|e| PdfError::Codec {
            filter: "DCTDecode",
            msg: format!("{e:?}"),
        })?;
        (d, ColorSpace::Luma)
    } else if info.components == 2 {
        // 2-component DeviceN/Separation JPEGs (e.g. `/DeviceN [/Cyan /Magenta]`):
        // preserve both raw channels untouched via `ColorSpace::LumaA`.
        let opts = base_opts.jpeg_set_out_colorspace(ColorSpace::LumaA);
        let mut d = JpegDecoder::new_with_options(ZCursor::new(jpeg_bytes), opts);
        d.decode_headers().map_err(|e| PdfError::Codec {
            filter: "DCTDecode",
            msg: format!("{e:?}"),
        })?;
        (d, ColorSpace::LumaA)
    } else {
        let opts = base_opts.jpeg_set_out_colorspace(ColorSpace::RGB);
        let mut d = JpegDecoder::new_with_options(ZCursor::new(jpeg_bytes), opts);
        d.decode_headers().map_err(|e| PdfError::Codec {
            filter: "DCTDecode",
            msg: format!("{e:?}"),
        })?;
        (d, ColorSpace::RGB)
    };

    let components = out_cs.num_components() as u8;
    let is_cmyk = is_ycck || is_cmyk_raw || out_cs == ColorSpace::CMYK;
    let est_bytes = (info.width as usize)
        .saturating_mul(info.height as usize)
        .saturating_mul(components.max(1) as usize);
    if est_bytes > max_bytes {
        return Err(PdfError::LimitExceeded("max_stream_bytes"));
    }

    let mut data = match decoder.decode() {
        Ok(d) => d,
        Err(orig_err) => {
            // Tolerance for sequential baseline JPEGs with invalid SOS spectral params
            // `(Ss=0, Se=0, AhAl=0)` instead of `(0, 63, 0)`: patch the baseline SOS header's
            // last 3 bytes to `[0, 63, 0]` (matching `libjpeg`) and retry.
            if let Some(fixed_jpeg) = try_fix_sequential_sos_params(jpeg_bytes) {
                let retry_opts = base_opts.jpeg_set_out_colorspace(out_cs);
                let mut retry_dec =
                    JpegDecoder::new_with_options(ZCursor::new(fixed_jpeg.as_slice()), retry_opts);
                retry_dec.decode().map_err(|_| PdfError::Codec {
                    filter: "DCTDecode",
                    msg: format!("{orig_err:?}"),
                })?
            } else {
                return Err(PdfError::Codec {
                    filter: "DCTDecode",
                    msg: format!("{orig_err:?}"),
                });
            }
        }
    };

    // Convert raw Adobe YCCK `(Y, Cb, Cr, K_raw)` to standard libjpeg/PDF DCTDecode CMYK output:
    // Adobe YCCK encodes `(255 - C, 255 - M, 255 - Y)` in YCbCr and `K_raw` directly, so:
    //   C = 255 - (Y + 1.402*(Cr - 128))
    //   M = 255 - (Y - 0.344136*(Cb - 128) - 0.714136*(Cr - 128))
    //   Y = 255 - (Y + 1.772*(Cb - 128))
    //   K = K_raw
    // Matches libjpeg `ycck_cmyk_convert` + PDF `/Decode [1 0 1 0 1 0 1 0]` / default `[0 1 ...]`!
    if is_ycck {
        for px in data.as_chunks_mut::<4>().0 {
            let y = px[0] as f32;
            let cb = px[1] as f32 - 128.0;
            let cr = px[2] as f32 - 128.0;
            let r = (y + 1.402 * cr + 0.5).clamp(0.0, 255.0) as u8;
            let g = (y - 0.344_136 * cb - 0.714_136 * cr + 0.5).clamp(0.0, 255.0) as u8;
            let b = (y + 1.772 * cb + 0.5).clamp(0.0, 255.0) as u8;
            px[0] = 255u8.wrapping_sub(r);
            px[1] = 255u8.wrapping_sub(g);
            px[2] = 255u8.wrapping_sub(b);
            // px[3] = K_raw unchanged!
        }
    }

    Ok(DecodedJpeg {
        width: info.width as u32,
        height: info.height as u32,
        components,
        is_cmyk,
        data,
    })
}

/// If `jpeg_bytes` is a sequential baseline JPEG (`SOF0` `0xFFC0`, NOT progressive `SOF2` `0xFFC2`)
/// whose `SOS` (`0xFFDA`) header has non-standard `(Ss, Se, AhAl) != (0, 63, 0)`, return a copy with
/// the 3 SOS spectral bytes fixed to `[0, 63, 0]` (matching libjpeg's lenient baseline recovery).
fn try_fix_sequential_sos_params(jpeg_bytes: &[u8]) -> Option<Vec<u8>> {
    if jpeg_bytes.len() < 4 || jpeg_bytes[0] != 0xFF || jpeg_bytes[1] != 0xD8 {
        return None;
    }
    let mut is_sof0 = false;
    let mut i = 2usize;
    while i + 3 < jpeg_bytes.len() {
        if jpeg_bytes[i] != 0xFF {
            return None;
        }
        let mk = jpeg_bytes[i + 1];
        if mk == 0xFF || mk == 0x00 || (0xD0..=0xD8).contains(&mk) || mk == 0x01 {
            i += 2;
            continue;
        }
        let seg_len = u16::from_be_bytes([jpeg_bytes[i + 2], jpeg_bytes[i + 3]]) as usize;
        if seg_len < 2 || i + 2 + seg_len > jpeg_bytes.len() {
            return None;
        }
        match mk {
            0xC0 | 0xC1 => is_sof0 = true,
            0xC2 | 0xC3 => return None, // Progressive / lossless: do not touch SOS spectral params!
            0xDA => {
                if !is_sof0 || seg_len < 6 {
                    return None;
                }
                let p = i + 2 + seg_len - 3;
                let bad_sos =
                    jpeg_bytes[p] != 0 || jpeg_bytes[p + 1] != 63 || jpeg_bytes[p + 2] != 0;
                let missing_eoi = jpeg_bytes.len() < 2
                    || jpeg_bytes[jpeg_bytes.len() - 2] != 0xFF
                    || jpeg_bytes[jpeg_bytes.len() - 1] != 0xD9;
                if !bad_sos && !missing_eoi {
                    return None;
                }
                let mut fixed = Vec::with_capacity(jpeg_bytes.len() + 2);
                fixed.extend_from_slice(jpeg_bytes);
                if bad_sos {
                    fixed[p] = 0;
                    fixed[p + 1] = 63;
                    fixed[p + 2] = 0;
                }
                if missing_eoi {
                    fixed.push(0xFF);
                    fixed.push(0xD9);
                }
                return Some(fixed);
            }
            0xD9 => return None,
            _ => {}
        }
        i += 2 + seg_len;
    }
    None
}

/// `JBIG2Decode` via native pure-Rust DAG-parallel ITU-T T.88 decoder (`crate::jbig2`).
/// Packs decoded bi-level rows into PDF 1-bpp MSB-first bytes (`0 = black, 1 = white`).
pub fn decode_jbig2(input: &[u8], globals: Option<&[u8]>, max_bytes: usize) -> Result<Vec<u8>> {
    crate::jbig2::decode_jbig2(input, globals, max_bytes)
}

/// `JPXDecode` (JPEG 2000) via native pure-Rust resolution-aware & parallel ISO 15444-1 decoder.
pub fn decode_jpx(input: &[u8], max_bytes: usize) -> Result<DecodedJpx> {
    decode_jpx_with_palette(input, true, max_bytes)
}

/// `JPXDecode` with explicit control over whether embedded JP2 palette (`pclr`) indices are
/// resolved (`false` when the enclosing PDF Image XObject supplies its own `/ColorSpace [/Indexed ...]`).
pub fn decode_jpx_with_palette(
    input: &[u8],
    resolve_palette_indices: bool,
    max_bytes: usize,
) -> Result<DecodedJpx> {
    decode_jpx_with_options(input, resolve_palette_indices, None, max_bytes)
}

/// `JPXDecode` with optional target resolution hint (decodes only the needed DWT wavelet level
/// for large high-resolution JP2 scans).
pub fn decode_jpx_with_options(
    input: &[u8],
    resolve_palette_indices: bool,
    target_resolution: Option<(u32, u32)>,
    max_bytes: usize,
) -> Result<DecodedJpx> {
    crate::jpx::decode_jpx_with_options(
        input,
        resolve_palette_indices,
        target_resolution,
        max_bytes,
    )
}

/// `ASCIIHexDecode`
pub fn decode_ascii_hex(input: &[u8], max_bytes: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity((input.len() / 2 + 1).min(max_bytes));
    let mut hi: Option<u8> = None;
    for &b in input {
        if b == b'>' {
            break;
        }
        let n = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => continue,
        };
        if let Some(h) = hi.take() {
            if out.len() >= max_bytes {
                return Err(PdfError::LimitExceeded("max_stream_bytes"));
            }
            out.push((h << 4) | n);
        } else {
            hi = Some(n);
        }
    }
    if let Some(h) = hi {
        if out.len() >= max_bytes {
            return Err(PdfError::LimitExceeded("max_stream_bytes"));
        }
        out.push(h << 4);
    }
    Ok(out)
}

/// `ASCII85Decode` (Adobe Base85 with `z` all-zero shortcut and `~>` EOD).
pub fn decode_ascii85(input: &[u8], max_bytes: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(((input.len() * 4) / 5 + 4).min(max_bytes));
    let mut group = [0u32; 5];
    let mut count = 0usize;
    let mut i = 0usize;

    while i < input.len() {
        let b = input[i];
        i += 1;
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0C | 0x00) {
            continue;
        }
        if b == b'~' {
            break;
        }
        if b == b'z' {
            if count != 0 {
                return Err(PdfError::Codec {
                    filter: "ASCII85Decode",
                    msg: "'z' inside 5-tuple".to_string(),
                });
            }
            if out.len().saturating_add(4) > max_bytes {
                return Err(PdfError::LimitExceeded("max_stream_bytes"));
            }
            out.extend_from_slice(&[0, 0, 0, 0]);
            continue;
        }
        if !(b'!'..=b'u').contains(&b) {
            continue;
        }
        group[count] = (b - b'!') as u32;
        count += 1;
        if count == 5 {
            let mut val: u64 = 0;
            for &d in &group {
                val = val * 85 + d as u64;
            }
            if val > u32::MAX as u64 {
                return Err(PdfError::Codec {
                    filter: "ASCII85Decode",
                    msg: "tuple overflow".to_string(),
                });
            }
            if out.len().saturating_add(4) > max_bytes {
                return Err(PdfError::LimitExceeded("max_stream_bytes"));
            }
            out.extend_from_slice(&(val as u32).to_be_bytes());
            count = 0;
        }
    }

    if count >= 2 {
        for slot in &mut group[count..5] {
            *slot = 84; // 'u' padding
        }
        let mut val: u64 = 0;
        for &d in &group {
            val = val * 85 + d as u64;
        }
        let bytes = (val as u32).to_be_bytes();
        let emit = count - 1;
        if out.len().saturating_add(emit) > max_bytes {
            return Err(PdfError::LimitExceeded("max_stream_bytes"));
        }
        out.extend_from_slice(&bytes[..emit]);
    }
    Ok(out)
}

/// `RunLengthDecode` (PackBits).
pub fn decode_run_length(input: &[u8], max_bytes: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len().min(max_bytes));
    let mut i = 0usize;
    while i < input.len() {
        let len = input[i];
        i += 1;
        if len == 128 {
            break;
        } else if len < 128 {
            let n = (len as usize) + 1;
            if i + n > input.len() {
                break;
            }
            if out.len().saturating_add(n) > max_bytes {
                return Err(PdfError::LimitExceeded("max_stream_bytes"));
            }
            out.extend_from_slice(&input[i..i + n]);
            i += n;
        } else {
            if i >= input.len() {
                break;
            }
            let n = 257 - (len as usize);
            let byte = input[i];
            i += 1;
            if out.len().saturating_add(n) > max_bytes {
                return Err(PdfError::LimitExceeded("max_stream_bytes"));
            }
            out.resize(out.len() + n, byte);
        }
    }
    Ok(out)
}

/// `LZWDecode` (PDF MSB-first variable-width 9..=12 bit codes, supporting `EarlyChange = 1 | 0`).
pub fn decode_lzw(input: &[u8], early_change: bool, max_bytes: usize) -> Result<Vec<u8>> {
    const CLEAR: u16 = 256;
    const EOD: u16 = 257;

    let mut out = Vec::with_capacity(
        input
            .len()
            .saturating_mul(2)
            .min(max_bytes.min(4 * 1024 * 1024)),
    );
    // Flat prefix-chain LZW dictionary (4096 entries max, zero per-entry Vec allocation!)
    let mut prefix = [u16::MAX; 4096];
    let mut suffix = [0u8; 4096];
    let mut first_byte = [0u8; 4096];
    let mut stack = [0u8; 4096];

    for i in 0..256 {
        suffix[i] = i as u8;
        first_byte[i] = i as u8;
    }

    let mut next_code: u16 = 258;
    let mut code_size: u32 = 9;
    let mut prev_code: Option<u16> = None;

    let mut bit_buf: u64 = 0;
    let mut bits_in_buf: u32 = 0;
    let mut byte_pos: usize = 0;

    let early: u16 = if early_change { 1 } else { 0 };

    loop {
        while bits_in_buf < code_size && byte_pos < input.len() {
            bit_buf = (bit_buf << 8) | (input[byte_pos] as u64);
            byte_pos += 1;
            bits_in_buf += 8;
        }
        if bits_in_buf < code_size {
            break;
        }
        bits_in_buf -= code_size;
        let code = ((bit_buf >> bits_in_buf) & ((1u64 << code_size) - 1)) as u16;

        if code == EOD {
            break;
        }
        if code == CLEAR {
            next_code = 258;
            code_size = 9;
            prev_code = None;
            continue;
        }

        let mut sp = 0usize;
        let mut cur = if code < next_code {
            code
        } else if code == next_code {
            let Some(pc) = prev_code else {
                return Err(PdfError::Codec {
                    filter: "LZWDecode",
                    msg: "invalid KwKwK before first code".to_string(),
                });
            };
            stack[sp] = first_byte[pc as usize];
            sp += 1;
            pc
        } else {
            return Err(PdfError::Codec {
                filter: "LZWDecode",
                msg: format!("code {code} out of table range {next_code}"),
            });
        };

        while cur != u16::MAX {
            if sp >= stack.len() {
                return Err(PdfError::Codec {
                    filter: "LZWDecode",
                    msg: "LZW dictionary cycle".to_string(),
                });
            }
            stack[sp] = suffix[cur as usize];
            sp += 1;
            cur = prefix[cur as usize];
        }

        let emitted_first = stack[sp - 1];
        if out.len().saturating_add(sp) > max_bytes {
            return Err(PdfError::LimitExceeded("max_stream_bytes"));
        }
        for k in (0..sp).rev() {
            out.push(stack[k]);
        }

        if let Some(pc) = prev_code
            && next_code < 4096
        {
            prefix[next_code as usize] = pc;
            suffix[next_code as usize] = emitted_first;
            first_byte[next_code as usize] = first_byte[pc as usize];
            next_code += 1;
            if next_code + early >= (1u16 << code_size) && code_size < 12 {
                code_size += 1;
            }
        }
        prev_code = Some(code);
    }

    Ok(out)
}

/// Filter chain supported by constant-RAM streaming readers (`StreamingContentReader`,
/// `StreamingImageRowReader`, and `open_stream_reader`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum StreamFilterMode {
    Raw,
    Flate,
    RunLength,
    Ascii85,
    Ascii85Flate,
    AsciiHex,
    AsciiHexFlate,
}

impl StreamFilterMode {
    /// Classify a PDF `/Filter` chain into a streaming-capable mode.
    /// When `allow_flate_predictor` is false, a trailing `FlateDecode` must have `predictor <= 1`.
    pub fn from_filters(filters: &[FilterSpec], allow_flate_predictor: bool) -> Option<Self> {
        let flate_ok = |f: &FilterSpec| {
            f.kind == FilterKind::Flate && (allow_flate_predictor || f.predictor.predictor <= 1)
        };
        match filters {
            [] => Some(Self::Raw),
            [f] if flate_ok(f) => Some(Self::Flate),
            [f] if f.kind == FilterKind::RunLength => Some(Self::RunLength),
            [f] if f.kind == FilterKind::Ascii85 => Some(Self::Ascii85),
            [f] if f.kind == FilterKind::AsciiHex => Some(Self::AsciiHex),
            [a, f] if a.kind == FilterKind::Ascii85 && flate_ok(f) => Some(Self::Ascii85Flate),
            [a, f] if a.kind == FilterKind::AsciiHex && flate_ok(f) => Some(Self::AsciiHexFlate),
            _ => None,
        }
    }

    #[inline]
    pub fn uses_flate(self) -> bool {
        matches!(self, Self::Flate | Self::Ascii85Flate | Self::AsciiHexFlate)
    }
}

/// Zero-allocation constant-RAM streaming `RunLengthDecode` (PackBits) reader (`impl std::io::Read`).
pub struct StreamingRunLengthReader<'a> {
    data: &'a [u8],
    pos: usize,
    lit_rem: usize,
    rep_rem: usize,
    rep_byte: u8,
    eof: bool,
}

impl<'a> StreamingRunLengthReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            lit_rem: 0,
            rep_rem: 0,
            rep_byte: 0,
            eof: false,
        }
    }
}

impl<'a> Read for StreamingRunLengthReader<'a> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() || self.eof {
            return Ok(0);
        }
        let mut written = 0usize;
        while written < out.len() {
            if self.lit_rem > 0 {
                let avail = self.data.len().saturating_sub(self.pos).min(self.lit_rem);
                if avail == 0 {
                    self.eof = true;
                    break;
                }
                let take = avail.min(out.len() - written);
                out[written..written + take].copy_from_slice(&self.data[self.pos..self.pos + take]);
                self.pos += take;
                self.lit_rem -= take;
                written += take;
                continue;
            }
            if self.rep_rem > 0 {
                let take = self.rep_rem.min(out.len() - written);
                out[written..written + take].fill(self.rep_byte);
                self.rep_rem -= take;
                written += take;
                continue;
            }
            if self.pos >= self.data.len() {
                self.eof = true;
                break;
            }
            let len = self.data[self.pos];
            self.pos += 1;
            if len == 128 {
                self.eof = true;
                break;
            } else if len < 128 {
                self.lit_rem = (len as usize) + 1;
            } else {
                if self.pos >= self.data.len() {
                    self.eof = true;
                    break;
                }
                self.rep_rem = 257 - (len as usize);
                self.rep_byte = self.data[self.pos];
                self.pos += 1;
            }
        }
        Ok(written)
    }
}

/// Zero-allocation constant-RAM streaming `ASCII85Decode` reader (`impl std::io::Read`).
pub struct StreamingAscii85Reader<'a> {
    data: &'a [u8],
    pos: usize,
    pending: [u8; 4],
    pending_pos: u8,
    pending_len: u8,
    eof: bool,
}

impl<'a> StreamingAscii85Reader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            pending: [0; 4],
            pending_pos: 0,
            pending_len: 0,
            eof: false,
        }
    }
}

impl<'a> Read for StreamingAscii85Reader<'a> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        let mut written = 0usize;
        if self.pending_pos < self.pending_len {
            let avail = (self.pending_len - self.pending_pos) as usize;
            let take = avail.min(out.len());
            out[..take].copy_from_slice(
                &self.pending[self.pending_pos as usize..self.pending_pos as usize + take],
            );
            self.pending_pos += take as u8;
            written += take;
            if written == out.len() {
                return Ok(written);
            }
        }
        if self.eof {
            return Ok(written);
        }

        let mut group = [0u32; 5];
        let mut count = 0usize;
        while written < out.len() {
            if self.pos >= self.data.len() {
                self.eof = true;
                break;
            }
            let b = self.data[self.pos];
            self.pos += 1;
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0C | 0x00) {
                continue;
            }
            if b == b'~' {
                self.eof = true;
                break;
            }
            if b == b'z' {
                if count != 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "ASCII85Decode: 'z' inside 5-tuple",
                    ));
                }
                let rem = out.len() - written;
                if rem >= 4 {
                    out[written..written + 4].fill(0);
                    written += 4;
                } else {
                    out[written..].fill(0);
                    written = out.len();
                    self.pending = [0; 4];
                    self.pending_pos = rem as u8;
                    self.pending_len = 4;
                    return Ok(written);
                }
                continue;
            }
            if !(b'!'..=b'u').contains(&b) {
                continue;
            }
            group[count] = (b - b'!') as u32;
            count += 1;
            if count == 5 {
                let mut val: u64 = 0;
                for &d in &group {
                    val = val * 85 + d as u64;
                }
                if val > u32::MAX as u64 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "ASCII85Decode: tuple overflow",
                    ));
                }
                let bytes = (val as u32).to_be_bytes();
                count = 0;
                let rem = out.len() - written;
                if rem >= 4 {
                    out[written..written + 4].copy_from_slice(&bytes);
                    written += 4;
                } else {
                    out[written..].copy_from_slice(&bytes[..rem]);
                    written = out.len();
                    self.pending = bytes;
                    self.pending_pos = rem as u8;
                    self.pending_len = 4;
                    return Ok(written);
                }
            }
        }

        if count >= 2 {
            // Only reached when `self.eof == true` (loop exited early only on `written == out.len()`
            // with `count == 0`, because partial groups only occur at EOF or `~>`).
            for slot in &mut group[count..5] {
                *slot = 84;
            }
            let mut val: u64 = 0;
            for &d in &group {
                val = val * 85 + d as u64;
            }
            let bytes = (val as u32).to_be_bytes();
            let emit = count - 1;
            let rem = out.len() - written;
            if rem >= emit {
                out[written..written + emit].copy_from_slice(&bytes[..emit]);
                written += emit;
            } else {
                out[written..].copy_from_slice(&bytes[..rem]);
                written = out.len();
                self.pending = bytes;
                self.pending_pos = rem as u8;
                self.pending_len = emit as u8;
            }
        }
        Ok(written)
    }
}

/// Zero-allocation constant-RAM streaming `ASCIIHexDecode` reader (`impl std::io::Read`).
pub struct StreamingAsciiHexReader<'a> {
    data: &'a [u8],
    pos: usize,
    hi: Option<u8>,
    eof: bool,
}

impl<'a> StreamingAsciiHexReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            hi: None,
            eof: false,
        }
    }
}

impl<'a> Read for StreamingAsciiHexReader<'a> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() || self.eof {
            return Ok(0);
        }
        let mut written = 0usize;
        while written < out.len() {
            if self.pos >= self.data.len() {
                self.eof = true;
                break;
            }
            let b = self.data[self.pos];
            self.pos += 1;
            if b == b'>' {
                self.eof = true;
                break;
            }
            let n = match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                _ => continue,
            };
            if let Some(h) = self.hi.take() {
                out[written] = (h << 4) | n;
                written += 1;
            } else {
                self.hi = Some(n);
            }
        }
        if self.eof
            && written < out.len()
            && let Some(h) = self.hi.take()
        {
            out[written] = h << 4;
            written += 1;
        }
        Ok(written)
    }
}

enum RawOrFlate<'a> {
    Raw { data: &'a [u8], pos: usize },
    Zlib(ZlibDecoder<&'a [u8]>),
    Deflate(DeflateDecoder<&'a [u8]>),
    RunLength(StreamingRunLengthReader<'a>),
    Ascii85(StreamingAscii85Reader<'a>),
    Ascii85Zlib(ZlibDecoder<StreamingAscii85Reader<'a>>),
    Ascii85Deflate(DeflateDecoder<StreamingAscii85Reader<'a>>),
    AsciiHex(StreamingAsciiHexReader<'a>),
    AsciiHexZlib(ZlibDecoder<StreamingAsciiHexReader<'a>>),
    AsciiHexDeflate(DeflateDecoder<StreamingAsciiHexReader<'a>>),
}

impl<'a> RawOrFlate<'a> {
    fn open(raw: &'a [u8], mode: StreamFilterMode) -> Self {
        let trimmed = if mode == StreamFilterMode::Flate {
            raw.iter()
                .position(|&b| !matches!(b, b' ' | b'\r' | b'\n' | b'\t'))
                .map_or(raw, |i| &raw[i..])
        } else {
            raw
        };
        match mode {
            StreamFilterMode::Raw => Self::Raw {
                data: trimmed,
                pos: 0,
            },
            StreamFilterMode::Flate => Self::Zlib(ZlibDecoder::new(trimmed)),
            StreamFilterMode::RunLength => Self::RunLength(StreamingRunLengthReader::new(trimmed)),
            StreamFilterMode::Ascii85 => Self::Ascii85(StreamingAscii85Reader::new(trimmed)),
            StreamFilterMode::Ascii85Flate => {
                Self::Ascii85Zlib(ZlibDecoder::new(StreamingAscii85Reader::new(trimmed)))
            }
            StreamFilterMode::AsciiHex => Self::AsciiHex(StreamingAsciiHexReader::new(trimmed)),
            StreamFilterMode::AsciiHexFlate => {
                Self::AsciiHexZlib(ZlibDecoder::new(StreamingAsciiHexReader::new(trimmed)))
            }
        }
    }

    fn open_deflate_fallback(raw: &'a [u8], mode: StreamFilterMode) -> Option<Self> {
        let trimmed = if mode == StreamFilterMode::Flate {
            raw.iter()
                .position(|&b| !matches!(b, b' ' | b'\r' | b'\n' | b'\t'))
                .map_or(raw, |i| &raw[i..])
        } else {
            raw
        };
        match mode {
            StreamFilterMode::Flate => Some(Self::Deflate(DeflateDecoder::new(trimmed))),
            StreamFilterMode::Ascii85Flate => Some(Self::Ascii85Deflate(DeflateDecoder::new(
                StreamingAscii85Reader::new(trimmed),
            ))),
            StreamFilterMode::AsciiHexFlate => Some(Self::AsciiHexDeflate(DeflateDecoder::new(
                StreamingAsciiHexReader::new(trimmed),
            ))),
            _ => None,
        }
    }

    fn read_exact_or_eof(&mut self, buf: &mut [u8]) -> Result<usize> {
        let mut filled = 0usize;
        while filled < buf.len() {
            let n = match self {
                Self::Raw { data, pos } => {
                    let avail = data.len().saturating_sub(*pos);
                    if avail == 0 {
                        0
                    } else {
                        let take = avail.min(buf.len() - filled);
                        buf[filled..filled + take].copy_from_slice(&data[*pos..*pos + take]);
                        *pos += take;
                        take
                    }
                }
                Self::Zlib(z) => match z.read(&mut buf[filled..]) {
                    Ok(n) => n,
                    Err(_) if filled > 0 => 0,
                    Err(e) => {
                        return Err(PdfError::Codec {
                            filter: "FlateDecode",
                            msg: e.to_string(),
                        });
                    }
                },
                Self::Deflate(d) => match d.read(&mut buf[filled..]) {
                    Ok(n) => n,
                    Err(_) if filled > 0 => 0,
                    Err(e) => {
                        return Err(PdfError::Codec {
                            filter: "FlateDecode",
                            msg: e.to_string(),
                        });
                    }
                },
                Self::RunLength(r) => match r.read(&mut buf[filled..]) {
                    Ok(n) => n,
                    Err(_) if filled > 0 => 0,
                    Err(e) => {
                        return Err(PdfError::Codec {
                            filter: "RunLengthDecode",
                            msg: e.to_string(),
                        });
                    }
                },
                Self::Ascii85(r) => match r.read(&mut buf[filled..]) {
                    Ok(n) => n,
                    Err(_) if filled > 0 => 0,
                    Err(e) => {
                        return Err(PdfError::Codec {
                            filter: "ASCII85Decode",
                            msg: e.to_string(),
                        });
                    }
                },
                Self::Ascii85Zlib(z) => match z.read(&mut buf[filled..]) {
                    Ok(n) => n,
                    Err(_) if filled > 0 => 0,
                    Err(e) => {
                        return Err(PdfError::Codec {
                            filter: "ASCII85Decode+FlateDecode",
                            msg: e.to_string(),
                        });
                    }
                },
                Self::Ascii85Deflate(d) => match d.read(&mut buf[filled..]) {
                    Ok(n) => n,
                    Err(_) if filled > 0 => 0,
                    Err(e) => {
                        return Err(PdfError::Codec {
                            filter: "ASCII85Decode+FlateDecode",
                            msg: e.to_string(),
                        });
                    }
                },
                Self::AsciiHex(r) => match r.read(&mut buf[filled..]) {
                    Ok(n) => n,
                    Err(_) if filled > 0 => 0,
                    Err(e) => {
                        return Err(PdfError::Codec {
                            filter: "ASCIIHexDecode",
                            msg: e.to_string(),
                        });
                    }
                },
                Self::AsciiHexZlib(z) => match z.read(&mut buf[filled..]) {
                    Ok(n) => n,
                    Err(_) if filled > 0 => 0,
                    Err(e) => {
                        return Err(PdfError::Codec {
                            filter: "ASCIIHexDecode+FlateDecode",
                            msg: e.to_string(),
                        });
                    }
                },
                Self::AsciiHexDeflate(d) => match d.read(&mut buf[filled..]) {
                    Ok(n) => n,
                    Err(_) if filled > 0 => 0,
                    Err(e) => {
                        return Err(PdfError::Codec {
                            filter: "ASCIIHexDecode+FlateDecode",
                            msg: e.to_string(),
                        });
                    }
                },
            };
            if n == 0 {
                break;
            }
            filled += n;
        }
        Ok(filled)
    }
}

/// Constant-RAM streaming row reader for massive raw, `FlateDecode`, `ASCII85Decode`, or
/// `ASCIIHexDecode` images with optional PNG (`Predictor 10..=15`) or TIFF (`Predictor 2`)
/// row reconstruction.
///
/// Holds only a 2-row ring buffer (`2 * row_bytes` bytes) regardless of total image height,
/// enabling multi-gigapixel images to stream directly into a box-filter downsampler in O(1) RAM!
pub struct StreamingImageRowReader<'a> {
    source: RawOrFlate<'a>,
    predictor: PredictorConfig,
    row_bytes: usize,
    bpp: usize,
    is_png_pred: bool,
    is_tiff_pred: bool,
    raw_row: Vec<u8>,
    prev_row: Vec<u8>,
    cur_row: Vec<u8>,
    has_prev: bool,
    bytes_emitted: u64,
    max_output_bytes: u64,
    raw_input: &'a [u8],
    mode: StreamFilterMode,
    first_row: bool,
    simd_level: fearless_simd::Level,
}

impl<'a> StreamingImageRowReader<'a> {
    pub fn new(
        raw: &'a [u8],
        mode: StreamFilterMode,
        predictor: PredictorConfig,
        row_bytes: usize,
        max_output_bytes: u64,
    ) -> Self {
        let colors = predictor.colors.max(1) as usize;
        let bpc = predictor.bits_per_component.max(1) as usize;
        let bpp = (colors * bpc).div_ceil(8).max(1);
        let is_png_pred = (10..=15).contains(&predictor.predictor);
        let is_tiff_pred = predictor.predictor == 2;
        let source = RawOrFlate::open(raw, mode);
        let stride = if is_png_pred {
            row_bytes.saturating_add(1)
        } else {
            row_bytes
        };
        Self {
            source,
            predictor,
            row_bytes,
            bpp,
            is_png_pred,
            is_tiff_pred,
            raw_row: vec![0u8; stride],
            prev_row: vec![0u8; row_bytes],
            cur_row: vec![0u8; row_bytes],
            has_prev: false,
            bytes_emitted: 0,
            max_output_bytes,
            raw_input: raw,
            mode,
            first_row: true,
            simd_level: fearless_simd::Level::new(),
        }
    }

    /// Decode the next image scanline into the internal buffer and return a slice of `row_bytes`,
    /// or `Ok(None)` at EOF.
    pub fn next_row(&mut self) -> Result<Option<&[u8]>> {
        if self.row_bytes == 0 {
            return Ok(None);
        }

        let got = match self.source.read_exact_or_eof(&mut self.raw_row) {
            Ok(n) => n,
            Err(_) if self.first_row && self.mode.uses_flate() => {
                // Retry as raw deflate if zlib header was absent/corrupt
                if let Some(fb) = RawOrFlate::open_deflate_fallback(self.raw_input, self.mode) {
                    self.source = fb;
                    self.source.read_exact_or_eof(&mut self.raw_row)?
                } else {
                    return Ok(None);
                }
            }
            Err(e) => return Err(e),
        };
        self.first_row = false;
        if got == 0 {
            return Ok(None);
        }
        let next_total = self.bytes_emitted.saturating_add(self.row_bytes as u64);
        if next_total > self.max_output_bytes {
            return Err(PdfError::LimitExceeded("max_streaming_bytes"));
        }
        if got < self.raw_row.len() {
            self.raw_row[got..].fill(0);
        }

        if self.is_png_pred {
            std::mem::swap(&mut self.prev_row, &mut self.cur_row);
            let filter = self.raw_row[0];
            let prev: &[u8] = if self.has_prev { &self.prev_row } else { &[] };
            reverse_png_row_into_with_level(
                self.simd_level,
                filter,
                prev,
                &self.raw_row[1..],
                &mut self.cur_row,
                self.bpp,
            );
            self.has_prev = true;
        } else {
            self.cur_row
                .copy_from_slice(&self.raw_row[..self.row_bytes]);
            if self.is_tiff_pred {
                reverse_tiff2_row_in_place(
                    &mut self.cur_row,
                    self.predictor.colors.max(1) as usize,
                    self.predictor.bits_per_component.max(1) as usize,
                );
            }
        }
        self.bytes_emitted = next_total;
        Ok(Some(&self.cur_row))
    }
}

/// Constant-RAM streaming reader for huge PDF content streams (raw, `FlateDecode`, `ASCII85Decode`,
/// `ASCIIHexDecode`, single or multi-stream `/Contents` arrays) that yields chunks snapped to safe
/// top-level PDF token boundaries outside `(...)` literal strings, `<...>` hex strings, `%...\n`
/// comments, `[...]` arrays, `<<...>>` dicts, and `BI ... EI` inline images.
pub struct StreamingContentReader<'a> {
    /// Remaining `(raw_bytes, filter_mode)` segments in `/Contents` order.
    segments: Vec<(&'a [u8], StreamFilterMode)>,
    seg_idx: usize,
    source: Option<RawOrFlate<'a>>,
    raw_input: &'a [u8],
    mode: StreamFilterMode,
    first_read: bool,
    buf: Vec<u8>,
    chunk_target: usize,
    bytes_emitted: u64,
    max_output_bytes: u64,
    eof: bool,
}

impl<'a> StreamingContentReader<'a> {
    pub const DEFAULT_CHUNK_BYTES: usize = 4 * 1024 * 1024;

    pub fn new(segments: Vec<(&'a [u8], StreamFilterMode)>, max_output_bytes: u64) -> Self {
        let mut r = Self {
            segments,
            seg_idx: 0,
            source: None,
            raw_input: &[],
            mode: StreamFilterMode::Raw,
            first_read: true,
            buf: Vec::new(),
            chunk_target: Self::DEFAULT_CHUNK_BYTES,
            bytes_emitted: 0,
            max_output_bytes,
            eof: false,
        };
        r.open_next_segment();
        r
    }

    fn open_next_segment(&mut self) {
        if self.seg_idx >= self.segments.len() {
            self.source = None;
            self.eof = true;
            return;
        }
        let (raw, mode) = self.segments[self.seg_idx];
        self.seg_idx += 1;
        self.raw_input = raw;
        self.mode = mode;
        self.first_read = true;
        self.source = Some(RawOrFlate::open(raw, mode));
    }

    fn fill_until(&mut self, target: usize) -> Result<()> {
        let mut scratch = [0u8; 65_536];
        while self.buf.len() < target && !self.eof {
            let Some(src) = self.source.as_mut() else {
                self.eof = true;
                break;
            };
            let to_read = (target - self.buf.len()).min(scratch.len());
            let got = match src.read_exact_or_eof(&mut scratch[..to_read]) {
                Ok(n) => n,
                Err(_) if self.first_read && self.mode.uses_flate() => {
                    if let Some(fb) = RawOrFlate::open_deflate_fallback(self.raw_input, self.mode) {
                        self.source = Some(fb);
                        self.first_read = false;
                        self.source
                            .as_mut()
                            .unwrap()
                            .read_exact_or_eof(&mut scratch[..to_read])?
                    } else {
                        return Ok(());
                    }
                }
                Err(e) => return Err(e),
            };
            self.first_read = false;
            if got == 0 {
                // Separate concatenated `/Contents` streams with whitespace per ISO 32000-1 §7.7.3.3.
                if !self.buf.is_empty() {
                    self.buf.push(b'\n');
                }
                self.open_next_segment();
                continue;
            }
            let next_total = self.bytes_emitted.saturating_add(got as u64);
            if next_total > self.max_output_bytes {
                return Err(PdfError::LimitExceeded("max_streaming_bytes"));
            }
            self.bytes_emitted = next_total;
            self.buf.extend_from_slice(&scratch[..got]);
        }
        Ok(())
    }

    /// Fill `buf` directly from the streaming filter chain (up to `buf.len()` bytes) with ZERO
    /// intermediate copies and ZERO lexical scanning on the decompressor thread. Returns `Ok(0)` at EOF.
    /// Separates concatenated `/Contents` streams with `b'\n'` per ISO 32000-1 §7.7.3.3.
    pub fn next_raw_block_into(&mut self, buf: &mut [u8]) -> Result<usize> {
        let mut filled = 0usize;
        let target = buf.len();
        while filled < target && !self.eof {
            let Some(src) = self.source.as_mut() else {
                self.eof = true;
                break;
            };
            let got = match src.read_exact_or_eof(&mut buf[filled..target]) {
                Ok(n) => n,
                Err(_) if self.first_read && self.mode.uses_flate() => {
                    if let Some(fb) = RawOrFlate::open_deflate_fallback(self.raw_input, self.mode) {
                        self.source = Some(fb);
                        self.first_read = false;
                        self.source
                            .as_mut()
                            .unwrap()
                            .read_exact_or_eof(&mut buf[filled..target])?
                    } else {
                        return Ok(filled);
                    }
                }
                Err(e) => return Err(e),
            };
            self.first_read = false;
            if got == 0 {
                self.open_next_segment();
                if !self.eof && filled > 0 && filled < target {
                    buf[filled] = b'\n';
                    filled += 1;
                }
                continue;
            }
            let next_total = self.bytes_emitted.saturating_add(got as u64);
            if next_total > self.max_output_bytes {
                return Err(PdfError::LimitExceeded("max_streaming_bytes"));
            }
            self.bytes_emitted = next_total;
            filled += got;
        }
        Ok(filled)
    }

    /// Read the next top-level-aligned content chunk into `out` (overwriting `out`).
    /// Returns `Ok(false)` at EOF.
    pub fn next_chunk(&mut self, out: &mut Vec<u8>) -> Result<bool> {
        out.clear();
        self.fill_until(self.chunk_target)?;
        if self.buf.is_empty() {
            return Ok(false);
        }
        if self.eof {
            out.extend_from_slice(&self.buf);
            self.buf.clear();
            return Ok(true);
        }

        // Find the last safe top-level whitespace boundary inside `self.buf` (outside strings,
        // comments, arrays, dicts, and `BI ... EI` inline images).
        let split = find_last_safe_pdf_split(&self.buf);
        if split == 0 {
            // Very long single string/array/inline-image exceeding 4 MiB: grow up to 64 MiB max
            if self.buf.len() < 64 * 1024 * 1024 {
                let next_target = (self.buf.len() * 2).min(64 * 1024 * 1024);
                self.fill_until(next_target)?;
                if self.eof {
                    out.extend_from_slice(&self.buf);
                    self.buf.clear();
                    return Ok(true);
                }
                let s2 = find_last_safe_pdf_split(&self.buf);
                if s2 > 0 {
                    out.extend_from_slice(&self.buf[..s2]);
                    self.buf.drain(..s2);
                    return Ok(true);
                }
            }
            // Fallback: emit full buffer
            out.extend_from_slice(&self.buf);
            self.buf.clear();
            return Ok(true);
        }
        out.extend_from_slice(&self.buf[..split]);
        self.buf.drain(..split);
        Ok(true)
    }
}

/// Scan `data` tracking PDF lexical state and return the last byte index right after a top-level
/// whitespace byte (not inside `(...)`, `<...>`, `[...]`, `<<...>>`, `%...\n`, or `BI ... EI`).
fn find_last_safe_pdf_split(data: &[u8]) -> usize {
    let mut i = 0usize;
    let n = data.len();
    let mut paren_depth: u32 = 0;
    let mut in_hex = false;
    let mut in_comment = false;
    let mut array_depth: u32 = 0;
    let mut dict_depth: u32 = 0;
    let mut in_inline_img = false;
    let mut in_text = false;
    let mut path_open = false;
    let mut last_safe = 0usize;
    let mut last_clean_op = 0usize;

    while i < n {
        let b = data[i];
        if in_comment {
            if b == b'\n' || b == b'\r' {
                in_comment = false;
                if paren_depth == 0
                    && !in_hex
                    && array_depth == 0
                    && dict_depth == 0
                    && !in_inline_img
                {
                    last_safe = i + 1;
                }
            }
            i += 1;
            continue;
        }
        if paren_depth > 0 {
            if b == b'\\' {
                i += 2;
                continue;
            } else if b == b'(' {
                paren_depth += 1;
            } else if b == b')' {
                paren_depth -= 1;
            }
            i += 1;
            continue;
        }
        if in_hex {
            if b == b'>' {
                in_hex = false;
            }
            i += 1;
            continue;
        }
        if in_inline_img {
            // Exit inline image on whitespace + `EI` + whitespace/EOF
            if b == b'E'
                && i + 1 < n
                && data[i + 1] == b'I'
                && (i == 0 || matches!(data[i - 1], b' ' | b'\t' | b'\r' | b'\n' | 0x0C | 0x00))
                && (i + 2 >= n || matches!(data[i + 2], b' ' | b'\t' | b'\r' | b'\n' | 0x0C | 0x00))
            {
                in_inline_img = false;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }

        match b {
            b'%' => {
                in_comment = true;
                i += 1;
            }
            b'(' => {
                paren_depth = 1;
                i += 1;
            }
            b'/' => {
                // Skip PDF name token completely so it is never mistaken for an operator
                i += 1;
                while i < n
                    && !matches!(
                        data[i],
                        b' ' | b'\t'
                            | b'\r'
                            | b'\n'
                            | 0x0C
                            | 0x00
                            | b'/'
                            | b'<'
                            | b'>'
                            | b'['
                            | b']'
                            | b'('
                            | b')'
                            | b'%'
                    )
                {
                    i += 1;
                }
            }
            b'<' => {
                if i + 1 < n && data[i + 1] == b'<' {
                    dict_depth += 1;
                    i += 2;
                } else {
                    in_hex = true;
                    i += 1;
                }
            }
            b'>' => {
                if i + 1 < n && data[i + 1] == b'>' {
                    dict_depth = dict_depth.saturating_sub(1);
                    i += 2;
                } else {
                    i += 1;
                }
            }
            b'[' => {
                array_depth += 1;
                i += 1;
            }
            b']' => {
                array_depth = array_depth.saturating_sub(1);
                i += 1;
            }
            b' ' | b'\t' | b'\r' | b'\n' | 0x0C | 0x00 => {
                i += 1;
            }
            _ => {
                // Scan a non-delimiter word token (number or operator)
                let start = i;
                while i < n
                    && !matches!(
                        data[i],
                        b' ' | b'\t'
                            | b'\r'
                            | b'\n'
                            | 0x0C
                            | 0x00
                            | b'/'
                            | b'<'
                            | b'>'
                            | b'['
                            | b']'
                            | b'('
                            | b')'
                            | b'%'
                    )
                {
                    i += 1;
                }
                let word = &data[start..i];
                if array_depth == 0 && dict_depth == 0 && !word.is_empty() {
                    if word == b"BI" {
                        in_inline_img = true;
                    } else if i < n
                        && matches!(data[i], b' ' | b'\t' | b'\r' | b'\n' | 0x0C | 0x00)
                        && (word[0].is_ascii_alphabetic() || word[0] == b'\'' || word[0] == b'"')
                        && word != b"true"
                        && word != b"false"
                        && word != b"null"
                    {
                        match word {
                            b"BT" => in_text = true,
                            b"ET" => in_text = false,
                            b"m" | b"l" | b"c" | b"v" | b"y" | b"h" | b"re" | b"W" | b"W*" => {
                                path_open = true;
                            }
                            b"S" | b"s" | b"f" | b"F" | b"f*" | b"B" | b"B*" | b"b" | b"b*"
                            | b"n" => {
                                path_open = false;
                            }
                            _ => {}
                        }
                        // Safe split right after a complete top-level PDF operator!
                        last_safe = i + 1;
                        if !in_text && !path_open {
                            last_clean_op = i + 1;
                        }
                    }
                }
            }
        }
    }
    // Prefer a clean path-closed, text-closed boundary in the upper half of the chunk so
    // downstream parallel prefix-sum streaming starts every chunk with an empty path!
    if last_clean_op >= n / 2 {
        last_clean_op
    } else {
        last_safe
    }
}

/// Open a constant-RAM streaming `Read`er for any `StreamFilterMode` (`Raw`, `Flate`,
/// `ASCII85Decode`, `ASCII85Decode + FlateDecode`, `ASCIIHexDecode`, `ASCIIHexDecode + FlateDecode`).
pub fn open_stream_reader<'a>(raw: &'a [u8], mode: StreamFilterMode) -> Box<dyn Read + 'a> {
    match mode {
        StreamFilterMode::Raw => Box::new(std::io::Cursor::new(raw)),
        StreamFilterMode::Flate => {
            let mut start = 0usize;
            while start < raw.len() && matches!(raw[start], b' ' | b'\t' | b'\r' | b'\n') {
                start += 1;
            }
            let trimmed = &raw[start..];
            let looks_zlib = trimmed.len() >= 2
                && (trimmed[0] & 0x0F) == 8
                && (((trimmed[0] as u16) << 8) | (trimmed[1] as u16)).is_multiple_of(31);
            if looks_zlib {
                Box::new(std::io::BufReader::with_capacity(
                    65_536,
                    flate2::read::ZlibDecoder::new(trimmed),
                ))
            } else {
                Box::new(std::io::BufReader::with_capacity(
                    65_536,
                    flate2::read::DeflateDecoder::new(trimmed),
                ))
            }
        }
        StreamFilterMode::RunLength => Box::new(std::io::BufReader::with_capacity(
            65_536,
            StreamingRunLengthReader::new(raw),
        )),
        StreamFilterMode::Ascii85 => Box::new(std::io::BufReader::with_capacity(
            65_536,
            StreamingAscii85Reader::new(raw),
        )),
        StreamFilterMode::Ascii85Flate => Box::new(std::io::BufReader::with_capacity(
            65_536,
            flate2::read::ZlibDecoder::new(StreamingAscii85Reader::new(raw)),
        )),
        StreamFilterMode::AsciiHex => Box::new(std::io::BufReader::with_capacity(
            65_536,
            StreamingAsciiHexReader::new(raw),
        )),
        StreamFilterMode::AsciiHexFlate => Box::new(std::io::BufReader::with_capacity(
            65_536,
            flate2::read::ZlibDecoder::new(StreamingAsciiHexReader::new(raw)),
        )),
    }
}

/// Open a constant-RAM streaming `Read`er for either an uncompressed or `FlateDecode` stream
/// (trimming leading PDF stream whitespace and auto-detecting zlib vs raw deflate headers).
pub fn open_flate_or_raw_reader<'a>(raw: &'a [u8], is_flate: bool) -> Box<dyn Read + 'a> {
    open_stream_reader(
        raw,
        if is_flate {
            StreamFilterMode::Flate
        } else {
            StreamFilterMode::Raw
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::ZlibEncoder;

    #[test]
    fn filters_roundtrip() {
        // Flate
        let payload = b"pedefeitor zero-GPU SIMD PDF engine!".repeat(64);
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&payload).unwrap();
        let compressed = enc.finish().unwrap();
        assert_eq!(
            decode_flate(&compressed, Some(payload.len()), 1 << 20).unwrap(),
            payload
        );

        // Brotli
        let mut brotli_buf = Vec::new();
        {
            let mut w = brotli::CompressorWriter::new(&mut brotli_buf, 4096, 4, 20);
            w.write_all(&payload).unwrap();
        }
        assert_eq!(
            decode_brotli(&brotli_buf, Some(payload.len()), 1 << 20).unwrap(),
            payload
        );

        // ASCIIHex
        assert_eq!(
            decode_ascii_hex(b"48 65 6C 6C 6F>", 1024).unwrap(),
            b"Hello"
        );

        // ASCII85
        assert_eq!(
            decode_ascii85(b"87cURD]j7BEbo80~>", 1024).unwrap(),
            b"Hello world!"
        );
        assert_eq!(decode_ascii85(b"z~>", 1024).unwrap(), &[0, 0, 0, 0]);

        // RunLength
        assert_eq!(
            decode_run_length(&[2, b'a', b'b', b'c', 254, b'X', 128], 1024).unwrap(),
            b"abcXXX"
        );

        // StreamingImageRowReader with Flate + PNG Predictor 15 matches buffered decode bit-for-bit
        let cols = 37usize;
        let rows = 19usize;
        let bpp = 3usize;
        let row_bytes = cols * bpp;
        let mut pred_bytes = Vec::with_capacity(rows * (row_bytes + 1));
        for r in 0..rows {
            pred_bytes.push((r % 5) as u8);
            for c in 0..row_bytes {
                pred_bytes.push(((r * 13 + c * 7) & 0xFF) as u8);
            }
        }
        let mut zenc = ZlibEncoder::new(Vec::new(), Compression::default());
        zenc.write_all(&pred_bytes).unwrap();
        let zcomp = zenc.finish().unwrap();
        let cfg = PredictorConfig {
            predictor: 15,
            colors: 3,
            bits_per_component: 8,
            columns: cols as u32,
        };
        let mut spec = FilterSpec::simple(FilterKind::Flate);
        spec.predictor = cfg;
        let expected = decode_filter_chain(&zcomp, &[spec], None, 1 << 20).unwrap();

        let mut reader = StreamingImageRowReader::new(
            &zcomp,
            StreamFilterMode::Flate,
            cfg,
            row_bytes,
            (rows * row_bytes) as u64,
        );
        let mut got = Vec::new();
        while let Some(row) = reader.next_row().unwrap() {
            got.extend_from_slice(row);
        }
        assert_eq!(got, expected);
    }
}
