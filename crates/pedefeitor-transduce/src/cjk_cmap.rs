//! Predefined Adobe CJK CMap decoders (`UniJIS/GB/KS/CNS-UTF16/UCS2`, `90ms-RKSJ`,
//! `EUC-H/V`, `GBK-EUC`, `KSC-EUC`, `B5pc`, `ETen-B5`, `CNS-EUC`, `H`/`V`, `GBK2K`, etc.):
//! - Exact Adobe CID tables compiled from official Adobe BSD-3-Clause `cmap-resources`
//!   (see `cjk_tables/ADOBE_CMAP_LICENSE.txt`) for embedded `CIDFontType0`/`CIDFontType2` fonts
//!   and `/UseCMap` inheritance, including 4-byte UTF-16 surrogate pairs and EUC-TW/GB18030 codes.
//! - Compact `.rodata` Unicode tables for non-embedded system CJK fallback fonts.

use std::collections::HashMap;
use std::io::Read;
use std::sync::{Arc, OnceLock};

use flate2::read::ZlibDecoder;
use pedefeitor_glyph::Type0CMap;

/// Adobe CIDSystemInfo `/Ordering` classification for CJK fallback font selection.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub enum CjkOrdering {
    #[default]
    None,
    Japan1,
    Gb1,
    Cns1,
    Korea1,
}

impl CjkOrdering {
    pub fn from_ordering_bytes(b: &[u8]) -> Self {
        if b.eq_ignore_ascii_case(b"Japan1") {
            Self::Japan1
        } else if b.eq_ignore_ascii_case(b"GB1") {
            Self::Gb1
        } else if b.eq_ignore_ascii_case(b"CNS1") {
            Self::Cns1
        } else if b.eq_ignore_ascii_case(b"Korea1") {
            Self::Korea1
        } else {
            Self::None
        }
    }
}

/// Predefined PDF Type 0 CMap decoding rule (ISO 32000-1 Table 118).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub enum PredefinedCMap {
    #[default]
    None,
    /// 2-byte UTF-16BE / UCS-2 (`UniJIS-UTF16-H/V`, `UniKS-UCS2-H`, `UniCNS-UCS2-H`, `UniGB-UTF16-H`).
    UniUtf16 {
        vertical: bool,
        half_width: bool,
        ordering: CjkOrdering,
    },
    /// Shift-JIS / CP932 (`90ms-RKSJ-H/V`, `90msp-RKSJ-H/V`, `83pv-RKSJ-H`, `Add-RKSJ-H/V`).
    ShiftJis { vertical: bool, proportional: bool },
    /// EUC-JP (`EUC-H/V`).
    EucJp { vertical: bool },
    /// GBK / EUC-CN (`GBK-EUC-H/V`, `GB-EUC-H/V`, `GBpc-EUC-H/V`, `GBKp-EUC-H/V`, `GBK2K-H/V`).
    Gbk { vertical: bool },
    /// EUC-KR / UHC (`KSC-EUC-H/V`, `KSCms-UHC-H/V`, `KSCpc-EUC-H`).
    EucKr { vertical: bool },
    /// Big5 (`B5pc-H/V`, `ETen-B5-H/V`, `ETenms-B5-H/V`, `HKscs-B5-H/V`).
    Big5 { vertical: bool },
}

static CP932_LUT: &[u8; 60 * 189 * 2] = include_bytes!("cjk_tables/cp932_to_u16.bin");
static GBK_LUT: &[u8; 126 * 191 * 2] = include_bytes!("cjk_tables/gbk_to_u16.bin");
static BIG5_LUT: &[u8; 94 * 191 * 2] = include_bytes!("cjk_tables/big5_to_u16.bin");
static CP949_LUT: &[u8; 126 * 190 * 2] = include_bytes!("cjk_tables/cp949_to_u16.bin");
static ADOBE_CMAPS_ZLIB: &[u8] = include_bytes!("cjk_tables/adobe_cmaps.zlib");

static ADOBE_CMAP_STORE: OnceLock<HashMap<String, Arc<Type0CMap>>> = OnceLock::new();
static CID_TO_UNI_CACHE: [OnceLock<Vec<(u16, char)>>; 4] = [const { OnceLock::new() }; 4];

/// Infer the Adobe CJK character collection from a predefined CMap name (ISO 32000-1 Table 118).
pub fn infer_cjk_ordering_from_cmap_name(name: &[u8]) -> CjkOrdering {
    let Ok(s) = core::str::from_utf8(name) else {
        return CjkOrdering::None;
    };
    if s == "H"
        || s == "V"
        || s.starts_with("UniJIS")
        || s.starts_with("78-")
        || s.starts_with("83pv")
        || s.starts_with("90ms")
        || s.starts_with("90pv")
        || s.starts_with("Add-")
        || s.starts_with("Ext-")
        || s.starts_with("NWP-")
        || s.starts_with("RKSJ-")
        || s.starts_with("EUC-")
        || s.contains("RKSJ")
        || s.contains("SJIS")
    {
        CjkOrdering::Japan1
    } else if s.starts_with("UniGB")
        || s.starts_with("GB-")
        || s.starts_with("GBpc-")
        || s.starts_with("GBK")
        || s.starts_with("GBKp-")
    {
        CjkOrdering::Gb1
    } else if s.starts_with("UniCNS")
        || s.starts_with("B5")
        || s.starts_with("ETen")
        || s.starts_with("HKscs")
        || s.starts_with("CNS-")
    {
        CjkOrdering::Cns1
    } else if s.starts_with("UniKS") || s.starts_with("KSC") {
        CjkOrdering::Korea1
    } else {
        CjkOrdering::None
    }
}

/// Infer a CJK fallback ordering from a non-embedded CJK `/BaseFont` family name when
/// `/CIDSystemInfo` reports `/Ordering (Identity)` (common in Windows PDF generators).
pub fn infer_cjk_ordering_from_font_name(base_font: &str) -> CjkOrdering {
    let stripped = base_font
        .split_once('+')
        .map_or(base_font, |(_, rest)| rest);
    let low = stripped.to_ascii_lowercase();
    if low.contains("gothic")
        || low.contains("mincho")
        || low.contains("meiryo")
        || low.contains("hiragino")
        || low.contains("kochi")
        || low.contains("ryumin")
        || low.contains("heisei")
        || low.contains("kozmin")
        || low.contains("kozgop")
        || low.contains("ipag")
        || low.contains("ipam")
        || low.contains("osaka")
    {
        CjkOrdering::Japan1
    } else if low.contains("mingliu")
        || low.contains("dfkai")
        || low.contains("biaukai")
        || low.contains("songti")
        || low.contains("lihei")
    {
        CjkOrdering::Cns1
    } else if low.contains("simsun")
        || low.contains("simhei")
        || low.contains("nsimsun")
        || low.contains("kaiti")
        || low.contains("fangsong")
        || low.contains("stsong")
        || low.contains("stheiti")
        || low.contains("pingfang")
        || low.contains("yahei")
    {
        CjkOrdering::Gb1
    } else if low.contains("batang")
        || low.contains("gulim")
        || low.contains("dotum")
        || low.contains("gungsuh")
        || low.contains("malgun")
        || low.contains("myungjo")
        || low.contains("sdgothic")
    {
        CjkOrdering::Korea1
    } else {
        CjkOrdering::None
    }
}

/// Lazily build an exact `Adobe CID -> Unicode` table for `ordering` by inverting the compiled
/// Adobe `UniJIS/GB/CNS/KS-UTF16-H` CMap (plus half-width / vertical supplements so half-width
/// ASCII/katakana and vertical-form CIDs also resolve cleanly on non-embedded Identity-H/V fonts).
pub fn adobe_cid_to_unicode(ordering: CjkOrdering) -> Option<&'static [(u16, char)]> {
    let (idx, cmap_names): (usize, &[&[u8]]) = match ordering {
        CjkOrdering::Japan1 => (
            0,
            &[
                b"UniJIS-UTF16-H",
                b"UniJIS-UCS2-HW-H",
                b"UniJIS-UTF16-V",
                b"UniJIS2004-UTF16-H",
            ],
        ),
        CjkOrdering::Gb1 => (1, &[b"UniGB-UTF16-H", b"UniGB-UTF16-V"]),
        CjkOrdering::Cns1 => (2, &[b"UniCNS-UTF16-H", b"UniCNS-UTF16-V"]),
        CjkOrdering::Korea1 => (3, &[b"UniKS-UTF16-H", b"UniKS-UTF16-V"]),
        CjkOrdering::None => return None,
    };
    let tbl = CID_TO_UNI_CACHE[idx].get_or_init(|| {
        let mut by_cid: Vec<u32> = Vec::new();
        for &cmap_name in cmap_names {
            let Some(cm) = load_predefined_adobe_cmap(cmap_name) else {
                continue;
            };
            let mut cur: Option<&Type0CMap> = Some(&cm);
            while let Some(c) = cur {
                for &(bl, lo, hi, cid_start) in &c.cid_ranges {
                    let span = hi.saturating_sub(lo).min(65_535);
                    for off in 0..=span {
                        let code = lo + off;
                        let cid = cid_start.wrapping_add(off as u16) as usize;
                        let ch_opt = if bl == 2 {
                            char::from_u32(code)
                        } else if bl == 4 {
                            let u0 = (code >> 16) & 0xFFFF;
                            let u1 = code & 0xFFFF;
                            if (0xD800..=0xDBFF).contains(&u0) && (0xDC00..=0xDFFF).contains(&u1) {
                                char::from_u32(0x10000 + ((u0 - 0xD800) << 10) + (u1 - 0xDC00))
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(ch) = ch_opt {
                            if by_cid.len() <= cid {
                                by_cid.resize(cid + 1, 0);
                            }
                            if by_cid[cid] == 0 {
                                by_cid[cid] = ch as u32;
                            }
                        }
                    }
                }
                cur = c.parent.as_deref();
            }
        }
        // Adobe-Japan1-x standard half-width Latin (CID 231..=325 -> U+0020..=U+007E) and
        // half-width Katakana (CID 326..=389 -> U+FF61..=U+FF9F) fallback backfill.
        if ordering == CjkOrdering::Japan1 {
            if by_cid.len() <= 389 {
                by_cid.resize(390, 0);
            }
            for off in 0..=94usize {
                let cid = 231 + off;
                if by_cid[cid] == 0 {
                    by_cid[cid] = (0x0020 + off) as u32;
                }
            }
            for off in 0..=63usize {
                let cid = 326 + off;
                if by_cid[cid] == 0 {
                    by_cid[cid] = (0xFF61 + off) as u32;
                }
            }
        }
        let mut pairs = Vec::new();
        for (cid, &cp) in by_cid.iter().enumerate() {
            if cp != 0
                && cid <= u16::MAX as usize
                && let Some(ch) = char::from_u32(cp)
            {
                pairs.push((cid as u16, ch));
            }
        }
        pairs
    });
    (!tbl.is_empty()).then_some(tbl.as_slice())
}

fn read_varint(buf: &[u8], pos: &mut usize) -> Option<u32> {
    let mut val = 0u32;
    let mut shift = 0u32;
    while *pos < buf.len() && shift < 35 {
        let b = buf[*pos];
        *pos += 1;
        val |= ((b & 0x7F) as u32) << shift;
        if (b & 0x80) == 0 {
            return Some(val);
        }
        shift += 7;
    }
    None
}

fn read_svarint(buf: &[u8], pos: &mut usize) -> Option<i64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    while *pos < buf.len() && shift < 64 {
        let b = buf[*pos];
        *pos += 1;
        val |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            let signed = if (val & 1) == 0 {
                (val >> 1) as i64
            } else {
                -((val >> 1) as i64) - 1
            };
            return Some(signed);
        }
        shift += 7;
    }
    None
}

fn decode_adobe_cmaps() -> HashMap<String, Arc<Type0CMap>> {
    let mut dec = ZlibDecoder::new(ADOBE_CMAPS_ZLIB);
    let mut raw = Vec::with_capacity(600 * 1024);
    if dec.read_to_end(&mut raw).is_err() || raw.len() < 5 || &raw[..4] != b"ACM2" {
        return HashMap::new();
    }
    let mut pos = 4usize;
    let Some(count) = read_varint(&raw, &mut pos).map(|v| v as usize) else {
        return HashMap::new();
    };
    struct RawEntry {
        name: String,
        wmode: u8,
        parent_id: u8,
        codespaces: Vec<(u8, u32, u32)>,
        cid_ranges: Vec<(u8, u32, u32, u16)>,
        notdef_ranges: Vec<(u8, u32, u32, u16)>,
    }
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        if pos >= raw.len() {
            return HashMap::new();
        }
        let nlen = raw[pos] as usize;
        pos += 1;
        if pos + nlen + 2 > raw.len() {
            return HashMap::new();
        }
        let name = String::from_utf8_lossy(&raw[pos..pos + nlen]).into_owned();
        pos += nlen;
        let wmode = raw[pos];
        let parent_id = raw[pos + 1];
        pos += 2;

        let cs_count = read_varint(&raw, &mut pos).unwrap_or(0) as usize;
        let mut codespaces = Vec::with_capacity(cs_count);
        for _ in 0..cs_count {
            if pos >= raw.len() {
                return HashMap::new();
            }
            let bl = raw[pos];
            pos += 1;
            let lo = read_varint(&raw, &mut pos).unwrap_or(0);
            let hi = read_varint(&raw, &mut pos).unwrap_or(0);
            codespaces.push((bl, lo, hi));
        }

        let mut cid_ranges = Vec::new();
        for bl in 1u8..=4u8 {
            let r_count = read_varint(&raw, &mut pos).unwrap_or(0) as usize;
            cid_ranges.reserve(r_count);
            let mut prev_hi: i64 = -1;
            let mut prev_cid_end: i64 = 0;
            for _ in 0..r_count {
                let d_lo = read_varint(&raw, &mut pos).unwrap_or(0) as i64;
                let span = read_varint(&raw, &mut pos).unwrap_or(0) as i64;
                let d_cid = read_svarint(&raw, &mut pos).unwrap_or(0);
                let lo = (prev_hi + 1 + d_lo) as u32;
                let hi = (lo as i64 + span) as u32;
                let cid = (prev_cid_end + d_cid) as u16;
                cid_ranges.push((bl, lo, hi, cid));
                prev_hi = hi as i64;
                prev_cid_end = cid as i64 + span;
            }
        }

        let nr_count = read_varint(&raw, &mut pos).unwrap_or(0) as usize;
        let mut notdef_ranges = Vec::with_capacity(nr_count);
        for _ in 0..nr_count {
            if pos >= raw.len() {
                return HashMap::new();
            }
            let bl = raw[pos];
            pos += 1;
            let lo = read_varint(&raw, &mut pos).unwrap_or(0);
            let span = read_varint(&raw, &mut pos).unwrap_or(0);
            let cid = read_varint(&raw, &mut pos).unwrap_or(0) as u16;
            notdef_ranges.push((bl, lo, lo.saturating_add(span), cid));
        }

        entries.push(RawEntry {
            name,
            wmode,
            parent_id,
            codespaces,
            cid_ranges,
            notdef_ranges,
        });
    }

    // Build Arc<Type0CMap> respecting parent_id dependencies (at most depth 4 in Adobe CMaps).
    let mut built: Vec<Option<Arc<Type0CMap>>> = vec![None; entries.len()];
    let mut raw_opts: Vec<Option<RawEntry>> = entries.into_iter().map(Some).collect();
    for _pass in 0..8 {
        let mut progressed = false;
        for idx in 0..raw_opts.len() {
            if built[idx].is_some() {
                continue;
            }
            let pid = raw_opts[idx].as_ref().map(|e| e.parent_id).unwrap_or(0xFF);
            let parent_arc = if pid == 0xFF {
                None
            } else if let Some(p) = built.get(pid as usize).and_then(|o| o.as_ref()) {
                Some(Arc::clone(p))
            } else {
                continue;
            };
            if let Some(e) = raw_opts[idx].take() {
                let cm = Arc::new(Type0CMap::from_sorted_parts(
                    e.codespaces,
                    e.cid_ranges,
                    e.notdef_ranges,
                    e.wmode,
                    parent_arc,
                ));
                built[idx] = Some(cm);
                raw_opts[idx] = Some(RawEntry {
                    name: e.name,
                    wmode: 0,
                    parent_id: 0xFF,
                    codespaces: Vec::new(),
                    cid_ranges: Vec::new(),
                    notdef_ranges: Vec::new(),
                });
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }

    let mut map = HashMap::with_capacity(built.len());
    for (opt_e, opt_cm) in raw_opts.into_iter().zip(built) {
        if let (Some(e), Some(cm)) = (opt_e, opt_cm) {
            map.insert(e.name, cm);
        }
    }
    map
}

/// Look up an exact predefined ISO 32000-1 Table 118 Adobe CJK CMap (`char_code -> Adobe CID`),
/// lazily decompressed once per process with O(log R) binary-search lookups.
pub fn load_predefined_adobe_cmap(name: &[u8]) -> Option<Arc<Type0CMap>> {
    let s = core::str::from_utf8(name).ok()?;
    let store = ADOBE_CMAP_STORE.get_or_init(decode_adobe_cmaps);
    store.get(s).cloned()
}

#[inline]
fn read_u16_le(buf: &[u8], idx: usize) -> u16 {
    let off = idx * 2;
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
fn cp932_to_bmp(lead: u8, trail: u8) -> u16 {
    let li = if (0x81..=0x9F).contains(&lead) {
        (lead - 0x81) as usize
    } else if (0xE0..=0xFC).contains(&lead) {
        31 + (lead - 0xE0) as usize
    } else {
        return 0;
    };
    if !(0x40..=0xFC).contains(&trail) || trail == 0x7F {
        return 0;
    }
    let ti = (trail - 0x40) as usize;
    read_u16_le(CP932_LUT, li * 189 + ti)
}

impl PredefinedCMap {
    /// Parse a PDF `/Encoding` name atom into a `PredefinedCMap`.
    pub fn from_name(name: &[u8]) -> Self {
        let s = match core::str::from_utf8(name) {
            Ok(s) => s,
            Err(_) => return Self::None,
        };
        let vertical = s.ends_with("-V") || s == "V";
        let hw = s.contains("-HW-");

        if s.starts_with("UniJIS") {
            return Self::UniUtf16 {
                vertical,
                half_width: hw,
                ordering: CjkOrdering::Japan1,
            };
        }
        if s.starts_with("UniGB") {
            return Self::UniUtf16 {
                vertical,
                half_width: hw,
                ordering: CjkOrdering::Gb1,
            };
        }
        if s.starts_with("UniKS") {
            return Self::UniUtf16 {
                vertical,
                half_width: hw,
                ordering: CjkOrdering::Korea1,
            };
        }
        if s.starts_with("UniCNS") {
            return Self::UniUtf16 {
                vertical,
                half_width: hw,
                ordering: CjkOrdering::Cns1,
            };
        }
        if s.contains("RKSJ") || s.contains("SJIS") || s.contains("Shift") {
            let proportional = s.contains("90msp") || s.contains("83pv");
            return Self::ShiftJis {
                vertical,
                proportional,
            };
        }
        if s == "EUC-H" || s == "EUC-V" {
            return Self::EucJp { vertical };
        }
        if s.starts_with("GBK") || s.starts_with("GB-") || s.starts_with("GBpc-") {
            return Self::Gbk { vertical };
        }
        if s.starts_with("KSC") {
            return Self::EucKr { vertical };
        }
        if s.starts_with("B5")
            || s.starts_with("ETen")
            || s.starts_with("HKscs")
            || s.starts_with("CNS-")
        {
            return Self::Big5 { vertical };
        }
        Self::None
    }

    #[inline]
    pub const fn is_active(self) -> bool {
        !matches!(self, Self::None)
    }

    #[inline]
    pub const fn is_vertical(self) -> bool {
        match self {
            Self::None => false,
            Self::UniUtf16 { vertical, .. }
            | Self::ShiftJis { vertical, .. }
            | Self::EucJp { vertical }
            | Self::Gbk { vertical }
            | Self::EucKr { vertical }
            | Self::Big5 { vertical } => vertical,
        }
    }

    #[inline]
    pub const fn ordering(self) -> CjkOrdering {
        match self {
            Self::None => CjkOrdering::None,
            Self::UniUtf16 { ordering, .. } => ordering,
            Self::ShiftJis { .. } | Self::EucJp { .. } => CjkOrdering::Japan1,
            Self::Gbk { .. } => CjkOrdering::Gb1,
            Self::EucKr { .. } => CjkOrdering::Korea1,
            Self::Big5 { .. } => CjkOrdering::Cns1,
        }
    }

    /// Decode the next character from `bytes`, returning:
    /// `(unicode_bmp, width_cid, consumed_bytes, is_single_byte_space)`.
    pub fn decode_next(self, bytes: &[u8]) -> (u16, u16, usize, bool) {
        if bytes.is_empty() {
            return (0, 0, 0, false);
        }
        match self {
            Self::None => (bytes[0] as u16, bytes[0] as u16, 1, bytes[0] == 0x20),
            Self::UniUtf16 {
                half_width,
                ordering,
                ..
            } => {
                if bytes.len() < 2 {
                    return (bytes[0] as u16, bytes[0] as u16, 1, false);
                }
                let u = u16::from_be_bytes([bytes[0], bytes[1]]);
                // Consume 4-byte UTF-16BE surrogate pair cleanly as one character in fallback mode.
                if (0xD800..=0xDBFF).contains(&u) && bytes.len() >= 4 {
                    let lo = u16::from_be_bytes([bytes[2], bytes[3]]);
                    if (0xDC00..=0xDFFF).contains(&lo) {
                        return (0xFFFD, 0xFFFF, 4, false);
                    }
                }
                // Adobe-Japan1/GB1/Korea1/CNS1 proportional ASCII 0x20..=0x7E -> CID 1..=95
                // (or half-width Japan1 CID 231..=325 when `-HW-` is requested).
                let width_cid = if (0x20..=0x7E).contains(&u) {
                    if half_width && ordering == CjkOrdering::Japan1 {
                        (u - 0x20) + 231
                    } else {
                        u - 0x1F
                    }
                } else {
                    0xFFFF
                };
                (u, width_cid, 2, false)
            }
            Self::ShiftJis { proportional, .. } => {
                let b0 = bytes[0];
                if ((0x81..=0x9F).contains(&b0) || (0xE0..=0xFC).contains(&b0)) && bytes.len() >= 2
                {
                    let b1 = bytes[1];
                    let u = cp932_to_bmp(b0, b1);
                    return (u, 0xFFFF, 2, false);
                }
                if (0xA1..=0xDF).contains(&b0) {
                    let u = 0xFF61 + (b0 - 0xA1) as u16;
                    let wcid = 326 + (b0 - 0xA1) as u16;
                    return (u, wcid, 1, false);
                }
                let wcid = if (0x20..=0x7E).contains(&b0) {
                    if proportional {
                        (b0 as u16) - 0x1F
                    } else {
                        (b0 as u16 - 0x20) + 231
                    }
                } else {
                    0
                };
                (b0 as u16, wcid, 1, b0 == 0x20)
            }
            Self::EucJp { .. } => {
                let b0 = bytes[0];
                if b0 == 0x8E && bytes.len() >= 2 {
                    let b1 = bytes[1];
                    if (0xA1..=0xDF).contains(&b1) {
                        let u = 0xFF61 + (b1 - 0xA1) as u16;
                        let wcid = 326 + (b1 - 0xA1) as u16;
                        return (u, wcid, 2, false);
                    }
                    return (0, 0xFFFF, 2, false);
                }
                if (0xA1..=0xFE).contains(&b0) && bytes.len() >= 2 {
                    let b1 = bytes[1];
                    if (0xA1..=0xFE).contains(&b1) {
                        // Bijective JIS X 0208 -> Shift-JIS mapping
                        let j1 = b0 - 0x80;
                        let j2 = b1 - 0x80;
                        let s1 = ((j1 - 1) >> 1) + if j1 <= 0x5E { 0x71 } else { 0xB1 };
                        let s2 = j2
                            + if (j1 & 1) != 0 {
                                0x1F + u8::from(j2 >= 0x60)
                            } else {
                                0x7E
                            };
                        let u = cp932_to_bmp(s1, s2);
                        return (u, 0xFFFF, 2, false);
                    }
                }
                let wcid = if (0x20..=0x7E).contains(&b0) {
                    (b0 as u16 - 0x20) + 231
                } else {
                    0
                };
                (b0 as u16, wcid, 1, b0 == 0x20)
            }
            Self::Gbk { .. } => {
                let b0 = bytes[0];
                if (0x81..=0xFE).contains(&b0) && bytes.len() >= 2 {
                    let b1 = bytes[1];
                    if (0x40..=0xFE).contains(&b1) && b1 != 0x7F {
                        let u =
                            read_u16_le(GBK_LUT, (b0 - 0x81) as usize * 191 + (b1 - 0x40) as usize);
                        return (u, 0xFFFF, 2, false);
                    }
                }
                // Adobe-GB1 half-width ASCII: space = CID 7716, 0x21..=0x7E = CID 814..=907
                let wcid = if b0 == 0x20 {
                    7716
                } else if (0x21..=0x7E).contains(&b0) {
                    814 + (b0 - 0x21) as u16
                } else {
                    0
                };
                (b0 as u16, wcid, 1, b0 == 0x20)
            }
            Self::EucKr { .. } => {
                let b0 = bytes[0];
                if (0x81..=0xFE).contains(&b0) && bytes.len() >= 2 {
                    let b1 = bytes[1];
                    if (0x41..=0xFE).contains(&b1) {
                        let u = read_u16_le(
                            CP949_LUT,
                            (b0 - 0x81) as usize * 190 + (b1 - 0x41) as usize,
                        );
                        return (u, 0xFFFF, 2, false);
                    }
                }
                let wcid = if (0x20..=0x7E).contains(&b0) {
                    (b0 as u16) - 0x1F
                } else {
                    0
                };
                (b0 as u16, wcid, 1, b0 == 0x20)
            }
            Self::Big5 { .. } => {
                let b0 = bytes[0];
                if (0xA1..=0xFE).contains(&b0) && bytes.len() >= 2 {
                    let b1 = bytes[1];
                    if (0x40..=0xFE).contains(&b1) && !(0x7F..=0xA0).contains(&b1) {
                        let u = read_u16_le(
                            BIG5_LUT,
                            (b0 - 0xA1) as usize * 191 + (b1 - 0x40) as usize,
                        );
                        return (u, 0xFFFF, 2, false);
                    }
                }
                let wcid = if (0x20..=0x7E).contains(&b0) {
                    (b0 as u16) - 0x1F
                } else {
                    0
                };
                (b0 as u16, wcid, 1, b0 == 0x20)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predefined_cjk_cmaps_decode_correctly() {
        // 90ms-RKSJ-H: Shift-JIS "あ" (0x82 0xA0 -> U+3042), ASCII 'A' (0x41 -> Adobe-Japan1 CID 264), space (CID 231)
        let sjis = PredefinedCMap::from_name(b"90ms-RKSJ-H");
        assert!(sjis.is_active());
        assert!(!sjis.is_vertical());
        assert_eq!(sjis.ordering(), CjkOrdering::Japan1);
        assert_eq!(sjis.decode_next(&[0x82, 0xA0]), (0x3042, 0xFFFF, 2, false));
        assert_eq!(sjis.decode_next(b"A"), (b'A' as u16, 264, 1, false));
        assert_eq!(sjis.decode_next(b" "), (b' ' as u16, 231, 1, true));

        // 90ms-RKSJ-V: vertical flag
        let sjis_v = PredefinedCMap::from_name(b"90ms-RKSJ-V");
        assert!(sjis_v.is_vertical());
        assert_eq!(sjis_v.decode_next(&[0x82, 0xA0]).0, 0x3042);

        // EUC-H: EUC-JP "あ" (0xA4 0xA2 -> U+3042)
        let euc = PredefinedCMap::from_name(b"EUC-H");
        assert_eq!(euc.ordering(), CjkOrdering::Japan1);
        assert_eq!(euc.decode_next(&[0xA4, 0xA2]), (0x3042, 0xFFFF, 2, false));

        // GBK-EUC-H: GBK "中" (0xD6 0xD0 -> U+4E2D)
        let gbk = PredefinedCMap::from_name(b"GBK-EUC-H");
        assert_eq!(gbk.ordering(), CjkOrdering::Gb1);
        assert_eq!(gbk.decode_next(&[0xD6, 0xD0]), (0x4E2D, 0xFFFF, 2, false));

        // UniJIS-UTF16-H: UTF-16BE "あ" (0x30 0x42 -> U+3042)
        let unijis = PredefinedCMap::from_name(b"UniJIS-UTF16-H");
        assert_eq!(unijis.ordering(), CjkOrdering::Japan1);
        assert_eq!(
            unijis.decode_next(&[0x30, 0x42]),
            (0x3042, 0xFFFF, 2, false)
        );
    }

    #[test]
    fn predefined_adobe_cmaps_decode_cids_and_surrogates() {
        // UniJIS-UTF16-H: 4-byte UTF-16BE surrogate pair <D842DFB7> (U+20BB7) -> Adobe-Japan1 CID 13706
        let uj = load_predefined_adobe_cmap(b"UniJIS-UTF16-H").expect("UniJIS-UTF16-H");
        assert_eq!(uj.wmode, 0);
        assert_eq!(uj.decode_next(&[0xD8, 0x42, 0xDF, 0xB7]), (13706, 4));
        assert_eq!(uj.decode_next(&[0x34, 0x02]), (13698, 2));

        // Vertical child inherits parent's ranges and sets wmode = 1
        let sjis_v = load_predefined_adobe_cmap(b"90ms-RKSJ-V").expect("90ms-RKSJ-V");
        assert_eq!(sjis_v.wmode, 1);
        assert_eq!(sjis_v.decode_next(&[0x83, 0x7C]), (985, 2));

        // Representative Japan1 / GB1 / CNS1 / Korea1 predefined CMaps
        assert_eq!(
            load_predefined_adobe_cmap(b"CNS-EUC-H")
                .unwrap()
                .decode_next(&[0xA1, 0xA1]),
            (99, 2)
        );
        assert_eq!(
            load_predefined_adobe_cmap(b"H")
                .unwrap()
                .decode_next(&[0x21, 0x21]),
            (633, 2)
        );
        assert_eq!(
            load_predefined_adobe_cmap(b"GBK-EUC-H")
                .unwrap()
                .decode_next(&[0xB5, 0xBA]),
            (1435, 2)
        );
        assert_eq!(
            load_predefined_adobe_cmap(b"KSC-EUC-H")
                .unwrap()
                .decode_next(&[0xB0, 0xA1]),
            (1086, 2)
        );
        assert_eq!(
            load_predefined_adobe_cmap(b"ETen-B5-H")
                .unwrap()
                .decode_next(&[0xA4, 0x40]),
            (595, 2)
        );

        // Adobe-Japan1 half-width ASCII (CID 231..=325) and half-width katakana (CID 326..=389)
        let jp = adobe_cid_to_unicode(CjkOrdering::Japan1).expect("Japan1 CID->Unicode table");
        let lookup = |cid: u16| -> Option<char> {
            jp.binary_search_by_key(&cid, |&(c, _)| c)
                .ok()
                .map(|i| jp[i].1)
        };
        assert_eq!(lookup(1), Some(' '));
        assert_eq!(lookup(231), Some('\u{2002}')); // Half-width EN SPACE in UniJIS-UTF16-H
        assert_eq!(lookup(232), Some('!'));
        assert_eq!(lookup(247), Some('0'));
        assert_eq!(lookup(264), Some('A'));
        assert_eq!(lookup(325), Some('~'));
        assert_eq!(lookup(326), Some('\u{FF61}'));
    }
}
