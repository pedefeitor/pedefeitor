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

/// Decoded JPEG 2000 image metadata + pixel buffer from pure-Rust `hayro-jpeg2000`.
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

/// `JBIG2Decode` via pure-Rust `#![forbid(unsafe_code)]` `hayro-jbig2`.
/// Packs decoded bi-level rows into PDF 1-bpp MSB-first bytes (`0 = black, 1 = white`).
pub fn decode_jbig2(input: &[u8], globals: Option<&[u8]>, max_bytes: usize) -> Result<Vec<u8>> {
    let settings = hayro_jbig2::DecodeSettings {
        strict: false,
        memory_limit: Some(max_bytes),
        cancel: None,
    };
    let parsed_globals =
        match globals {
            Some(g) if !g.is_empty() => Some(hayro_jbig2::Globals::new(g, &settings).map_err(
                |e| PdfError::Codec {
                    filter: "JBIG2Decode",
                    msg: format!("globals: {e:?}"),
                },
            )?),
            _ => None,
        };
    let page = hayro_jbig2::Page::new_embedded(input, parsed_globals.as_ref(), &settings).map_err(
        |e| PdfError::Codec {
            filter: "JBIG2Decode",
            msg: format!("{e:?}"),
        },
    )?;
    let bm = page.decode().map_err(|e| PdfError::Codec {
        filter: "JBIG2Decode",
        msg: format!("{e:?}"),
    })?;

    let w = bm.width() as usize;
    let h = bm.height() as usize;
    let row_bytes = w.div_ceil(8);
    let out_len = row_bytes.saturating_mul(h);
    if out_len > max_bytes {
        return Err(PdfError::LimitExceeded("max_stream_bytes"));
    }
    let mut out = vec![0u8; out_len];
    for (y, row_words) in bm.rows().enumerate() {
        if y >= h {
            break;
        }
        let dst_row = &mut out[y * row_bytes..(y + 1) * row_bytes];
        let mut bx = 0usize;
        for &word in row_words {
            // hayro-jbig2 uses 1 = black, 0 = white; PDF DeviceGray default uses 0 = black, 1 = white!
            let be = (!word).to_be_bytes();
            for &byte in &be {
                if bx < row_bytes {
                    dst_row[bx] = byte;
                    bx += 1;
                }
            }
        }
    }
    Ok(out)
}

/// `JPXDecode` (JPEG 2000) via pure-Rust `#![forbid(unsafe_code)]` `hayro-jpeg2000`.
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
    // Guard against hostile JPX codestreams declaring pathological tile counts or huge dimensions
    // before handing off to `hayro-jpeg2000`.
    if let Some(siz_pos) = input.windows(2).position(|w| w == [0xFF, 0x51])
        && siz_pos + 38 <= input.len()
    {
        let s = &input[siz_pos + 2..];
        let xsiz = u32::from_be_bytes([s[4], s[5], s[6], s[7]]);
        let ysiz = u32::from_be_bytes([s[8], s[9], s[10], s[11]]);
        let xtsiz = u32::from_be_bytes([s[20], s[21], s[22], s[23]]).max(1);
        let ytsiz = u32::from_be_bytes([s[24], s[25], s[26], s[27]]).max(1);
        let n_tiles_x = (xsiz as u64).div_ceil(xtsiz as u64);
        let n_tiles_y = (ysiz as u64).div_ceil(ytsiz as u64);
        if n_tiles_x.saturating_mul(n_tiles_y) > 4096 {
            return Err(PdfError::LimitExceeded("excessive JPX tile grid"));
        }
    }
    let settings = hayro_jpeg2000::DecodeSettings {
        resolve_palette_indices,
        strict: false,
        target_resolution,
        cancel: None,
    };
    let img = hayro_jpeg2000::Image::new(input, &settings).map_err(|e| PdfError::Codec {
        filter: "JPXDecode",
        msg: format!("{e:?}"),
    })?;
    let w = img.width();
    let h = img.height();
    let has_alpha = img.has_alpha();
    let nc = img.color_space().num_channels() + u8::from(has_alpha);
    let is_cmyk = matches!(img.color_space(), hayro_jpeg2000::ColorSpace::CMYK);
    let est = (w as usize)
        .saturating_mul(h as usize)
        .saturating_mul(nc.max(1) as usize);
    if est > max_bytes {
        return Err(PdfError::LimitExceeded("max_stream_bytes"));
    }
    let mut ctx = hayro_jpeg2000::DecoderContext::default();
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(par_data) = try_decode_jpx_parallel_tiles(
        input,
        w,
        h,
        nc,
        has_alpha,
        resolve_palette_indices,
        target_resolution,
    ) {
        return Ok(DecodedJpx {
            width: w,
            height: h,
            components: nc,
            has_alpha,
            is_cmyk,
            data: par_data,
        });
    }
    let decoded = img.decode(&mut ctx).map_err(|e| PdfError::Codec {
        filter: "JPXDecode",
        msg: format!("{e:?}"),
    })?;
    let data = decoded.data_u8().map_err(|e| PdfError::Codec {
        filter: "JPXDecode",
        msg: format!("{e:?}"),
    })?;
    Ok(DecodedJpx {
        width: w,
        height: h,
        components: nc,
        has_alpha,
        is_cmyk,
        data,
    })
}

/// Parallel multi-tile JPEG 2000 (ISO/IEC 15444-1) decoder: splits multi-tile J2C / JP2 images
/// (`>= 4` independent tiles) along `SOT` (`0xFF 0x90`) tile-part boundaries into independent
/// 1-tile codestreams preserving exact `SIZ` reference-grid origin `(tx0, ty0)` (for bit-exact
/// DWT parity & subband alignment), decodes all tiles concurrently via `hayro-jpeg2000` on `rayon`,
/// and stitches them into the full output buffer.
///
/// Falls back cleanly to `None` (serial `hayro-jpeg2000`) on single-tile images, `PPM` packed
/// headers, component subsampling (`xrsiz/yrsiz != 1`), palette (`pclr`) boxes, or any anomaly.
#[cfg(not(target_arch = "wasm32"))]
fn try_decode_jpx_parallel_tiles(
    input: &[u8],
    out_w: u32,
    out_h: u32,
    out_nc: u8,
    expected_alpha: bool,
    resolve_palette_indices: bool,
    target_resolution: Option<(u32, u32)>,
) -> Option<Vec<u8>> {
    // 1. Locate J2C codestream (either raw `FF 4F FF 51` or wrapped inside a JP2 `jp2c` box).
    let (jp2_prefix, ihdr_dim_off, cs): (Option<&[u8]>, Option<usize>, &[u8]) = if input
        .starts_with(&[0xFF, 0x4F, 0xFF, 0x51])
    {
        (None, None, input)
    } else if input.len() >= 12 && &input[..12] == b"\x00\x00\x00\x0CjP  \r\n\x87\n" {
        let mut pos = 0usize;
        let mut ihdr_off: Option<usize> = None;
        let mut jp2c_range: Option<(usize, usize, usize)> = None;
        while pos + 8 <= input.len() {
            let raw_len =
                u32::from_be_bytes([input[pos], input[pos + 1], input[pos + 2], input[pos + 3]])
                    as usize;
            let btype = &input[pos + 4..pos + 8];
            let (hdr_len, box_end) = if raw_len == 0 {
                (8usize, input.len())
            } else if raw_len == 1 {
                if pos + 16 > input.len() {
                    return None;
                }
                let xl = u64::from_be_bytes([
                    input[pos + 8],
                    input[pos + 9],
                    input[pos + 10],
                    input[pos + 11],
                    input[pos + 12],
                    input[pos + 13],
                    input[pos + 14],
                    input[pos + 15],
                ]) as usize;
                if xl < 16 || pos + xl > input.len() {
                    return None;
                }
                (16usize, pos + xl)
            } else {
                if raw_len < 8 || pos + raw_len > input.len() {
                    return None;
                }
                (8usize, pos + raw_len)
            };
            if btype == b"jp2h" {
                // Inspect sub-boxes inside `jp2h`: locate `ihdr`, bail on `pclr`/`cmap`.
                let mut sub = pos + hdr_len;
                while sub + 8 <= box_end {
                    let sl = u32::from_be_bytes([
                        input[sub],
                        input[sub + 1],
                        input[sub + 2],
                        input[sub + 3],
                    ]) as usize;
                    if sl < 8 || sub + sl > box_end {
                        return None;
                    }
                    let st = &input[sub + 4..sub + 8];
                    if st == b"ihdr" && sl >= 22 {
                        ihdr_off = Some(sub + 8);
                    } else if st == b"pclr" || st == b"cmap" {
                        return None;
                    }
                    sub += sl;
                }
            } else if btype == b"jp2c" {
                jp2c_range = Some((pos, pos + hdr_len, box_end));
                break;
            }
            pos = box_end;
        }
        let (box_start, payload_start, box_end) = jp2c_range?;
        let ihdr = ihdr_off?;
        (
            Some(&input[..box_start]),
            Some(ihdr),
            &input[payload_start..box_end],
        )
    } else {
        return None;
    };

    // 2. Parse `SOC` (`FF 4F`) + `SIZ` (`FF 51`) marker segment.
    if cs.len() < 46 || !cs.starts_with(&[0xFF, 0x4F, 0xFF, 0x51]) {
        return None;
    }
    let lsiz = u16::from_be_bytes([cs[4], cs[5]]) as usize;
    if lsiz < 41 || 4 + lsiz > cs.len() {
        return None;
    }
    let xsiz = u32::from_be_bytes([cs[8], cs[9], cs[10], cs[11]]);
    let ysiz = u32::from_be_bytes([cs[12], cs[13], cs[14], cs[15]]);
    let xosiz = u32::from_be_bytes([cs[16], cs[17], cs[18], cs[19]]);
    let yosiz = u32::from_be_bytes([cs[20], cs[21], cs[22], cs[23]]);
    let xtsiz = u32::from_be_bytes([cs[24], cs[25], cs[26], cs[27]]);
    let ytsiz = u32::from_be_bytes([cs[28], cs[29], cs[30], cs[31]]);
    let xtosiz = u32::from_be_bytes([cs[32], cs[33], cs[34], cs[35]]);
    let ytosiz = u32::from_be_bytes([cs[36], cs[37], cs[38], cs[39]]);
    let csiz = u16::from_be_bytes([cs[40], cs[41]]) as usize;
    if csiz == 0
        || 42 + csiz * 3 > 4 + lsiz
        || xsiz <= xosiz
        || ysiz <= yosiz
        || xtsiz == 0
        || ytsiz == 0
        || xtosiz > xosiz
        || ytosiz > yosiz
    {
        return None;
    }
    // Require 1:1 component sampling (`xrsiz == 1 && yrsiz == 1`) for clean tile stitching.
    for c in 0..csiz {
        let xrsiz = cs[42 + c * 3 + 1];
        let yrsiz = cs[42 + c * 3 + 2];
        if xrsiz != 1 || yrsiz != 1 {
            return None;
        }
    }
    let full_w = xsiz - xosiz;
    let full_h = ysiz - yosiz;
    // Skip parallel path if `target_resolution` triggered DWT level reduction (already very fast!).
    if out_w != full_w || out_h != full_h {
        let _ = target_resolution;
        return None;
    }

    let n_tiles_x = (xsiz - xtosiz).div_ceil(xtsiz) as usize;
    let n_tiles_y = (ysiz - ytosiz).div_ceil(ytsiz) as usize;
    let n_tiles = n_tiles_x.checked_mul(n_tiles_y)?;
    if !(4..=4096).contains(&n_tiles) {
        return None;
    }

    // 3. Copy clean main header (SOC + SIZ + COD/QCD/..., stripping `TLM`/`PLM`, bailing on `PPM`).
    let mut clean_hdr: Vec<u8> = Vec::with_capacity(512);
    clean_hdr.extend_from_slice(&cs[..4 + lsiz]);
    let mut pos = 4 + lsiz;
    while pos + 2 <= cs.len() {
        if cs[pos] != 0xFF {
            return None;
        }
        let m = cs[pos + 1];
        if m == 0x90 {
            // First SOT — end of main header!
            break;
        }
        if m == 0x60 || m == 0xD9 {
            // `PPM` (packed packet headers across tiles) or premature `EOC`
            return None;
        }
        if pos + 4 > cs.len() {
            return None;
        }
        let lmar = u16::from_be_bytes([cs[pos + 2], cs[pos + 3]]) as usize;
        if lmar < 2 || pos + 2 + lmar > cs.len() {
            return None;
        }
        // Omit tile-index-dependent `TLM` (`0x55`) and `PLM` (`0x57`) markers in synthetic 1-tile hdr
        if m != 0x55 && m != 0x57 {
            clean_hdr.extend_from_slice(&cs[pos..pos + 2 + lmar]);
        }
        pos += 2 + lmar;
    }

    // 4. Scan all `SOT` (`FF 90`) tile-parts and group ranges by `Isot`.
    let mut tile_parts: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_tiles];
    while pos + 2 <= cs.len() {
        if cs[pos] == 0xFF && cs[pos + 1] == 0xD9 {
            break;
        }
        if pos + 12 > cs.len() || cs[pos] != 0xFF || cs[pos + 1] != 0x90 {
            return None;
        }
        let lsot = u16::from_be_bytes([cs[pos + 2], cs[pos + 3]]) as usize;
        if lsot != 10 {
            return None;
        }
        let isot = u16::from_be_bytes([cs[pos + 4], cs[pos + 5]]) as usize;
        let psot =
            u32::from_be_bytes([cs[pos + 6], cs[pos + 7], cs[pos + 8], cs[pos + 9]]) as usize;
        if isot >= n_tiles {
            return None;
        }
        let end = if psot == 0 {
            // Extends to `EOC` (`FF D9`) at end of codestream
            if cs.len() >= 2 && cs[cs.len() - 2] == 0xFF && cs[cs.len() - 1] == 0xD9 {
                cs.len() - 2
            } else {
                cs.len()
            }
        } else {
            if psot < 12 || pos + psot > cs.len() {
                return None;
            }
            pos + psot
        };
        tile_parts[isot].push((pos, end));
        if psot == 0 {
            break;
        }
        pos = end;
    }
    if tile_parts.iter().any(Vec::is_empty) {
        return None;
    }

    // 5. Decode every tile concurrently across `EnginePools::global()` using `hayro-jpeg2000`!
    use rayon::prelude::*;
    let tile_settings = hayro_jpeg2000::DecodeSettings {
        resolve_palette_indices,
        strict: false,
        target_resolution: None,
        cancel: None,
    };

    type DecodedTile = (usize, usize, usize, usize, Vec<u8>);
    let decoded_tiles: Option<Vec<DecodedTile>> = pedefeitor_core::EnginePools::global()
        .install_primary(|| {
            (0..n_tiles)
                .into_par_iter()
                .map(|t| {
                    let tx = t % n_tiles_x;
                    let ty = t / n_tiles_x;
                    let tx0 = (xtosiz + (tx as u32) * xtsiz).max(xosiz);
                    let ty0 = (ytosiz + (ty as u32) * ytsiz).max(yosiz);
                    let tx1 = (xtosiz + (tx as u32 + 1) * xtsiz).min(xsiz);
                    let ty1 = (ytosiz + (ty as u32 + 1) * ytsiz).min(ysiz);
                    if tx1 <= tx0 || ty1 <= ty0 {
                        return None;
                    }
                    let tw = tx1 - tx0;
                    let th = ty1 - ty0;

                    let tp_bytes: usize = tile_parts[t].iter().map(|&(s, e)| e - s).sum();
                    let tile_cs_len = clean_hdr.len() + tp_bytes + 2;
                    let prefix_len = jp2_prefix.map_or(0, |p| p.len() + 8);
                    let mut buf = Vec::with_capacity(prefix_len + tile_cs_len);

                    if let (Some(prefix), Some(ihdr_off)) = (jp2_prefix, ihdr_dim_off) {
                        buf.extend_from_slice(prefix);
                        buf[ihdr_off..ihdr_off + 4].copy_from_slice(&th.to_be_bytes());
                        buf[ihdr_off + 4..ihdr_off + 8].copy_from_slice(&tw.to_be_bytes());
                        let box_len = (8 + tile_cs_len) as u32;
                        buf.extend_from_slice(&box_len.to_be_bytes());
                        buf.extend_from_slice(b"jp2c");
                    }

                    let cs_start = buf.len();
                    buf.extend_from_slice(&clean_hdr);
                    // Patch `SIZ` bounds to the exact single-tile reference grid `[tx0..tx1) x [ty0..ty1)`
                    buf[cs_start + 8..cs_start + 12].copy_from_slice(&tx1.to_be_bytes());
                    buf[cs_start + 12..cs_start + 16].copy_from_slice(&ty1.to_be_bytes());
                    buf[cs_start + 16..cs_start + 20].copy_from_slice(&tx0.to_be_bytes());
                    buf[cs_start + 20..cs_start + 24].copy_from_slice(&ty0.to_be_bytes());
                    buf[cs_start + 24..cs_start + 28].copy_from_slice(&tw.to_be_bytes());
                    buf[cs_start + 28..cs_start + 32].copy_from_slice(&th.to_be_bytes());
                    buf[cs_start + 32..cs_start + 36].copy_from_slice(&tx0.to_be_bytes());
                    buf[cs_start + 36..cs_start + 40].copy_from_slice(&ty0.to_be_bytes());

                    for &(s, e) in &tile_parts[t] {
                        let sot_off = buf.len();
                        buf.extend_from_slice(&cs[s..e]);
                        // Patch `Isot = 0` inside this tile-part's `SOT` marker
                        buf[sot_off + 4] = 0;
                        buf[sot_off + 5] = 0;
                    }
                    buf.extend_from_slice(&[0xFF, 0xD9]);

                    let t_img = hayro_jpeg2000::Image::new(&buf, &tile_settings).ok()?;
                    let t_nc = t_img.color_space().num_channels() + u8::from(t_img.has_alpha());
                    if t_img.width() != tw
                        || t_img.height() != th
                        || t_nc != out_nc
                        || t_img.has_alpha() != expected_alpha
                    {
                        return None;
                    }
                    let mut ctx = hayro_jpeg2000::DecoderContext::default();
                    let dec = t_img.decode(&mut ctx).ok()?;
                    let px = dec.data_u8().ok()?;
                    if px.len() != (tw as usize) * (th as usize) * (out_nc as usize) {
                        return None;
                    }
                    Some((
                        (tx0 - xosiz) as usize,
                        (ty0 - yosiz) as usize,
                        tw as usize,
                        th as usize,
                        px,
                    ))
                })
                .collect()
        });

    let tiles = decoded_tiles?;
    let nc_u = out_nc as usize;
    let w_u = out_w as usize;
    let h_u = out_h as usize;
    let mut out = vec![0u8; w_u * h_u * nc_u];
    for (dx, dy, tw, th, px) in tiles {
        let row_bytes = tw * nc_u;
        for r in 0..th {
            let src_off = r * row_bytes;
            let dst_off = ((dy + r) * w_u + dx) * nc_u;
            out[dst_off..dst_off + row_bytes].copy_from_slice(&px[src_off..src_off + row_bytes]);
        }
    }
    Some(out)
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
