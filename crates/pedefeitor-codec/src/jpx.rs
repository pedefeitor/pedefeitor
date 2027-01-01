//! Pure-Rust, zero-dependency, resolution-aware & parallel ISO/IEC 15444-1 (JPEG 2000 Part 1)
//! `JPXDecode` decoder.
//!
//! Architecture:
//! - JP2 / JPX box container parser (`ihdr`, `bpcc`, `colr` EnumCS + `moxcms` ICC, `pclr`, `cmap`,
//!   `cdef`, `jp2c`) and raw J2C codestream parser (`SOC`, `SIZ`, `COD`/`COC`, `QCD`/`QCC`, `RGN`,
//!   `POC`, `PPM`/`PPT`, `SOT`, `SOD`, `EOC`).
//! - Resolution-level skipping driven by `target_resolution`: skips high-frequency `HL`/`LH`/`HH`
//!   code-blocks and terminates 2D IDWT early at the required `LL` resolution level.
//! - Tier-2 TagTree + bit-stuffed packet header parser supporting all 5 progression orders
//!   (`LRCP`, `RLCP`, `RPCL`, `PCRL`, `CPRL`), `POC`, `SOP`, `EPH`, and `PPM`/`PPT`.
//! - Tier-1 EBCOT bit-plane decoder sharing `crate::mq_coder::MqDecoder` (`BYPASS`, `RESET`,
//!   `TERMALL`, `VSC`, `PREDTERM`, `SEGMARK`, Maxshift `RGN` ROI), executed in parallel across
//!   tiles and code-blocks on `pedefeitor_core::pools::p_core_pool`.
//! - Exact reversible 5/3 integer and irreversible 9/7 floating-point 2D IDWT (arbitrary origin
//!   parity & symmetric whole-sample boundary mirroring), RCT/ICT, DC level shift, subsampling,
//!   palette expansion, channel definition reordering, and `sYCC`/`CIELab`/`CMYK`/ICC color output.

use std::collections::{BTreeMap, HashSet};
use std::sync::OnceLock;

use pedefeitor_core::{PdfError, Result};

use crate::filters::DecodedJpx;
use crate::mq_coder::{MqContext, MqDecoder};

/// Hard dimension safety ceiling for untrusted JPX headers.
const MAX_DIM: u32 = 32_768;
/// Hard tile grid cap against hostile headers.
const MAX_TILES: usize = 4_096;
/// Hard component count cap.
const MAX_COMPS: usize = 16;
/// Hard decomposition level cap.
const MAX_DECOMP_LEVELS: usize = 32;
/// Hard quality layer cap.
const MAX_LAYERS: usize = 65_535;

fn jpx_err(msg: impl Into<String>) -> PdfError {
    PdfError::Codec {
        filter: "JPXDecode",
        msg: msg.into(),
    }
}

#[inline]
fn ceil_div_u32(a: u32, b: u32) -> u32 {
    if a == 0 { 0 } else { (a - 1) / b + 1 }
}

#[inline]
fn ceil_div_i64(a: i64, b: i64) -> i64 {
    (a + b - 1).div_euclid(b)
}

#[inline]
fn floor_log2_u32(v: u32) -> u32 {
    if v <= 1 { 0 } else { 31 - v.leading_zeros() }
}

// ============================================================================
// 1. JP2 / JPX Container Box Parser
// ============================================================================

#[derive(Clone, Debug)]
enum Jp2ColorSpec {
    EnumCs(u32),
    Icc(Vec<u8>),
}

#[derive(Clone, Debug)]
struct Jp2Palette {
    num_entries: usize,
    num_cols: usize,
    col_depths: Vec<(u8, bool)>, // (bits, signed)
    entries: Vec<Vec<i32>>,      // [entry_idx][col_idx]
}

#[derive(Copy, Clone, Debug)]
struct Jp2CmapEntry {
    comp: u16,
    mtyp: u8, // 0 = direct, 1 = palette
    pcol: u8,
}

#[derive(Copy, Clone, Debug)]
struct Jp2CdefEntry {
    cn: u16,
    typ: u16,  // 0 = color, 1 = opacity, 2 = premul opacity
    asoc: u16, // 0 = whole image, 1..=N = color channel index, 65535 = unassociated
}

#[derive(Default, Clone, Debug)]
struct Jp2Metadata {
    color_spec: Option<Jp2ColorSpec>,
    color_prec: i8,
    palette: Option<Jp2Palette>,
    cmap: Vec<Jp2CmapEntry>,
    cdef: Vec<Jp2CdefEntry>,
    bpc_override: Vec<(u8, bool)>,
}

const JP2_SIG: [u8; 12] = [
    0x00, 0x00, 0x00, 0x0C, b'j', b'P', b' ', b' ', 0x0D, 0x0A, 0x87, 0x0A,
];

fn iter_boxes(data: &[u8]) -> Vec<([u8; 4], &[u8])> {
    let mut boxes = Vec::new();
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let raw_len = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        let btype = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
        let (hdr_len, end) = if raw_len == 0 {
            (8usize, data.len())
        } else if raw_len == 1 {
            if pos + 16 > data.len() {
                break;
            }
            let xl = u64::from_be_bytes([
                data[pos + 8],
                data[pos + 9],
                data[pos + 10],
                data[pos + 11],
                data[pos + 12],
                data[pos + 13],
                data[pos + 14],
                data[pos + 15],
            ]) as usize;
            if xl < 16 {
                break;
            }
            (16usize, pos.saturating_add(xl).min(data.len()))
        } else {
            let l = raw_len as usize;
            if l < 8 {
                break;
            }
            (8usize, pos.saturating_add(l).min(data.len()))
        };
        boxes.push((btype, &data[pos + hdr_len..end]));
        if end <= pos {
            break;
        }
        pos = end;
    }
    boxes
}

fn parse_jp2h_subboxes(data: &[u8], meta: &mut Jp2Metadata) {
    for (btype, payload) in iter_boxes(data) {
        match &btype {
            b"bpcc" => {
                meta.bpc_override.clear();
                for &b in payload {
                    meta.bpc_override.push(((b & 0x7F) + 1, (b & 0x80) != 0));
                }
            }
            b"colr" => {
                if payload.len() < 3 {
                    continue;
                }
                let meth = payload[0];
                let prec = payload[1] as i8;
                let spec = match meth {
                    1 if payload.len() >= 7 => {
                        let cs =
                            u32::from_be_bytes([payload[3], payload[4], payload[5], payload[6]]);
                        // Only accept enumerated color spaces we directly support; fall back to
                        // an accompanying Restricted/Full ICC `colr` box for Part-2 wide-gamut
                        // EnumCS values (e.g. 20 = e-sRGB, 21 = ROMM-RGB).
                        match cs {
                            12 | 14 | 16 | 17 | 18 | 24 => Some(Jp2ColorSpec::EnumCs(cs)),
                            _ => None,
                        }
                    }
                    2 | 3 if payload.len() > 3 => Some(Jp2ColorSpec::Icc(payload[3..].to_vec())),
                    _ => None,
                };
                if let Some(s) = spec {
                    let take = match (&meta.color_spec, &s) {
                        (None, _) => true,
                        // Prefer higher precedence, or EnumCS over unsupported/older boxes
                        (Some(_), _) if prec > meta.color_prec => true,
                        _ => false,
                    };
                    if take {
                        meta.color_spec = Some(s);
                        meta.color_prec = prec;
                    }
                }
            }
            b"pclr" => {
                if payload.len() < 3 {
                    continue;
                }
                let ne = u16::from_be_bytes([payload[0], payload[1]]) as usize;
                let npc = payload[2] as usize;
                if ne == 0 || ne > 1024 || npc == 0 || npc > 16 || payload.len() < 3 + npc {
                    continue;
                }
                let mut col_depths = Vec::with_capacity(npc);
                for &b in &payload[3..3 + npc] {
                    col_depths.push(((b & 0x7F) + 1, (b & 0x80) != 0));
                }
                let mut pos = 3 + npc;
                let mut entries = Vec::with_capacity(ne);
                let mut ok = true;
                for _ in 0..ne {
                    let mut row = Vec::with_capacity(npc);
                    for &(bits, signed) in &col_depths {
                        let nbytes = (bits as usize).div_ceil(8);
                        if pos + nbytes > payload.len() {
                            ok = false;
                            break;
                        }
                        let mut v: u32 = 0;
                        for &b in &payload[pos..pos + nbytes] {
                            v = (v << 8) | (b as u32);
                        }
                        pos += nbytes;
                        let val = if signed && bits < 32 && (v & (1u32 << (bits - 1))) != 0 {
                            (v | (!0u32 << bits)) as i32
                        } else {
                            v as i32
                        };
                        row.push(val);
                    }
                    if !ok {
                        break;
                    }
                    entries.push(row);
                }
                if ok {
                    meta.palette = Some(Jp2Palette {
                        num_entries: ne,
                        num_cols: npc,
                        col_depths,
                        entries,
                    });
                }
            }
            b"cmap" => {
                meta.cmap.clear();
                for chunk in payload.as_chunks::<4>().0 {
                    meta.cmap.push(Jp2CmapEntry {
                        comp: u16::from_be_bytes([chunk[0], chunk[1]]),
                        mtyp: chunk[2],
                        pcol: chunk[3],
                    });
                }
            }
            b"cdef" if payload.len() >= 2 => {
                let n = u16::from_be_bytes([payload[0], payload[1]]) as usize;
                meta.cdef.clear();
                for chunk in payload[2..].as_chunks::<6>().0.iter().take(n) {
                    meta.cdef.push(Jp2CdefEntry {
                        cn: u16::from_be_bytes([chunk[0], chunk[1]]),
                        typ: u16::from_be_bytes([chunk[2], chunk[3]]),
                        asoc: u16::from_be_bytes([chunk[4], chunk[5]]),
                    });
                }
            }
            _ => {}
        }
    }
}

fn unwrap_jp2_container(input: &[u8]) -> Result<(Jp2Metadata, &[u8])> {
    if input.starts_with(&[0xFF, 0x4F]) {
        return Ok((Jp2Metadata::default(), input));
    }
    if input.len() >= 12 && input[..12] == JP2_SIG {
        let mut meta = Jp2Metadata::default();
        let mut codestream: Option<&[u8]> = None;
        for (btype, payload) in iter_boxes(input) {
            match &btype {
                b"jp2h" => parse_jp2h_subboxes(payload, &mut meta),
                b"jp2c" => {
                    if codestream.is_none() {
                        codestream = Some(payload);
                    }
                }
                b"chdr" | b"jpch" => parse_jp2h_subboxes(payload, &mut meta),
                _ => {}
            }
        }
        if let Some(cs) = codestream {
            return Ok((meta, cs));
        }
    }
    // Fallback: scan for `SOC` + `SIZ` (`FF 4F FF 51`)
    if let Some(pos) = input.windows(4).position(|w| w == [0xFF, 0x4F, 0xFF, 0x51]) {
        return Ok((Jp2Metadata::default(), &input[pos..]));
    }
    Err(jpx_err("no JPEG 2000 codestream (SOC/SIZ) found"))
}

// ============================================================================
// 2. Codestream Markers & Tile-Part Parameters
// ============================================================================

#[derive(Copy, Clone, Debug)]
struct CompSiz {
    depth: u8,
    signed: bool,
    xrsiz: u32,
    yrsiz: u32,
}

#[derive(Clone, Debug)]
struct SizHeader {
    xsiz: u32,
    ysiz: u32,
    xosiz: u32,
    yosiz: u32,
    xtsiz: u32,
    ytsiz: u32,
    xtosiz: u32,
    ytosiz: u32,
    comps: Vec<CompSiz>,
    n_tiles_x: usize,
}

#[derive(Clone, Debug)]
struct CompCoding {
    num_decomp: u8,
    cblk_w_exp: u8, // actual width = 1 << cblk_w_exp (4..=1024 -> exp 2..=10)
    cblk_h_exp: u8,
    cblk_style: u8,
    reversible_53: bool,
    precinct_exps: Vec<(u8, u8)>, // indexed by resolution level `0..=num_decomp`
}

impl Default for CompCoding {
    fn default() -> Self {
        Self {
            num_decomp: 0,
            cblk_w_exp: 6,
            cblk_h_exp: 6,
            cblk_style: 0,
            reversible_53: true,
            precinct_exps: vec![(15, 15)],
        }
    }
}

#[derive(Clone, Debug)]
struct CompQuant {
    quant_style: u8, // 0 = reversible/none, 1 = scalar derived, 2 = scalar expounded
    guard_bits: u8,
    /// `(exp, mant)` per subband (`0` = NL_LL, then for lev 1..=NL: HL, LH, HH).
    steps: Vec<(u8, u16)>,
}

impl Default for CompQuant {
    fn default() -> Self {
        Self {
            quant_style: 0,
            guard_bits: 1,
            steps: Vec::new(),
        }
    }
}

impl CompQuant {
    /// Returns `(exp_b, mant_b)` for subband index `sb_idx` (`0` = LL, then 1,2,3 = HL,LH,HH at r=1, ...).
    /// `nl` is total decomp levels; `res` is resolution level `0..=nl`.
    fn subband_exp_mant(&self, sb_idx: usize, nl: u8, res: u8) -> (u8, u16) {
        if self.quant_style == 1 {
            // Scalar derived (T.800 Eq E-5): `eps_b = eps_0 - NL + nb`, where `nb = NL` for r=0 else `NL - res + 1`
            let (e0, m0) = self.steps.first().copied().unwrap_or((8, 0));
            let nb = if res == 0 { nl } else { nl - res + 1 };
            let eb = (e0 as i32 - nl as i32 + nb as i32).max(0) as u8;
            (eb, m0)
        } else {
            self.steps.get(sb_idx).copied().unwrap_or((8, 0))
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct PocEntry {
    rs: u8,
    cs: u16,
    lye: u16,
    re: u8,
    ce: u16,
    order: u8,
}

#[derive(Clone, Debug)]
struct CodingParams {
    progression_order: u8,
    num_layers: u16,
    mct: bool,
    use_sop: bool,
    use_eph: bool,
    comp_coding: Vec<CompCoding>,
    comp_quant: Vec<CompQuant>,
    roi_shift: Vec<u8>,
    pocs: Vec<PocEntry>,
}

struct ParsedCodestream<'a> {
    siz: SizHeader,
    main_params: CodingParams,
    /// Per-tile decoded overrides + tile-part bitstream slices + packed packet headers.
    tiles: Vec<TileData<'a>>,
}

struct TileData<'a> {
    params: CodingParams,
    /// Tile-part payload slices (in `tpsot` order).
    parts: Vec<&'a [u8]>,
    /// Tile-local `PPT` packed packet headers concatenated in `Zppt` order.
    ppt_bytes: Vec<u8>,
    /// Tile-specific `PPM` packed header bytes assigned during SOT walk.
    ppm_bytes: Vec<u8>,
}

fn parse_spcod(data: &[u8], has_precincts: bool) -> Result<CompCoding> {
    if data.len() < 5 {
        return Err(jpx_err("truncated SPcod/SPcoc"));
    }
    let num_decomp = data[0];
    if num_decomp as usize > MAX_DECOMP_LEVELS {
        return Err(PdfError::LimitExceeded("jpx_decomp_levels"));
    }
    let cblk_w_exp = (data[1] & 0x0F) + 2;
    let cblk_h_exp = (data[2] & 0x0F) + 2;
    if cblk_w_exp > 10 || cblk_h_exp > 10 || cblk_w_exp + cblk_h_exp > 12 {
        return Err(jpx_err("invalid JPEG 2000 code-block dimensions"));
    }
    let cblk_style = data[3];
    let reversible_53 = data[4] == 1;
    let n_res = num_decomp as usize + 1;
    let mut precinct_exps = Vec::with_capacity(n_res);
    if has_precincts {
        if data.len() < 5 + n_res {
            return Err(jpx_err("truncated precinct size bytes in COD/COC"));
        }
        for &b in &data[5..5 + n_res] {
            precinct_exps.push((b & 0x0F, b >> 4));
        }
    } else {
        precinct_exps.resize(n_res, (15, 15));
    }
    Ok(CompCoding {
        num_decomp,
        cblk_w_exp,
        cblk_h_exp,
        cblk_style,
        reversible_53,
        precinct_exps,
    })
}

fn parse_qcd_body(data: &[u8]) -> Result<CompQuant> {
    if data.is_empty() {
        return Err(jpx_err("empty QCD/QCC body"));
    }
    let sqcd = data[0];
    let quant_style = sqcd & 0x1F;
    let guard_bits = sqcd >> 5;
    let body = &data[1..];
    let mut steps = Vec::new();
    match quant_style {
        0 => {
            for &b in body {
                steps.push((b >> 3, 0));
            }
        }
        1 => {
            if body.len() >= 2 {
                let v = u16::from_be_bytes([body[0], body[1]]);
                steps.push(((v >> 11) as u8, v & 0x07FF));
            }
        }
        2 => {
            for ch in body.as_chunks::<2>().0 {
                let v = u16::from_be_bytes([ch[0], ch[1]]);
                steps.push(((v >> 11) as u8, v & 0x07FF));
            }
        }
        _ => {
            return Err(jpx_err(format!(
                "unsupported QCD quantization style {quant_style}"
            )));
        }
    }
    Ok(CompQuant {
        quant_style,
        guard_bits,
        steps,
    })
}

fn apply_header_marker(
    marker: u8,
    seg: &[u8],
    num_comps: usize,
    params: &mut CodingParams,
    ppt_chunks: Option<&mut BTreeMap<u8, Vec<u8>>>,
    ppm_chunks: Option<&mut BTreeMap<u8, Vec<u8>>>,
    is_tile_hdr: bool,
) -> Result<()> {
    match marker {
        0x52 => {
            // COD
            if seg.len() < 10 {
                return Err(jpx_err("truncated COD marker"));
            }
            let scod = seg[0];
            let has_prec = (scod & 1) != 0;
            params.use_sop = (scod & 2) != 0;
            params.use_eph = (scod & 4) != 0;
            params.progression_order = seg[1];
            params.num_layers = u16::from_be_bytes([seg[2], seg[3]]);
            if params.num_layers == 0 || params.num_layers as usize > MAX_LAYERS {
                return Err(jpx_err("invalid COD num_layers"));
            }
            params.mct = seg[4] != 0;
            let cc = parse_spcod(&seg[5..], has_prec)?;
            for slot in &mut params.comp_coding {
                *slot = cc.clone();
            }
        }
        0x53 => {
            // COC
            let c_bytes = if num_comps < 257 { 1 } else { 2 };
            if seg.len() < c_bytes + 6 {
                return Err(jpx_err("truncated COC marker"));
            }
            let c = if c_bytes == 1 {
                seg[0] as usize
            } else {
                u16::from_be_bytes([seg[0], seg[1]]) as usize
            };
            let scoc = seg[c_bytes];
            let cc = parse_spcod(&seg[c_bytes + 1..], (scoc & 1) != 0)?;
            if c < params.comp_coding.len() {
                params.comp_coding[c] = cc;
            }
        }
        0x5C => {
            // QCD
            let q = parse_qcd_body(seg)?;
            for slot in &mut params.comp_quant {
                *slot = q.clone();
            }
        }
        0x5D => {
            // QCC
            let c_bytes = if num_comps < 257 { 1 } else { 2 };
            if seg.len() < c_bytes + 1 {
                return Err(jpx_err("truncated QCC marker"));
            }
            let c = if c_bytes == 1 {
                seg[0] as usize
            } else {
                u16::from_be_bytes([seg[0], seg[1]]) as usize
            };
            let q = parse_qcd_body(&seg[c_bytes..])?;
            if c < params.comp_quant.len() {
                params.comp_quant[c] = q;
            }
        }
        0x5E => {
            // RGN
            let c_bytes = if num_comps < 257 { 1 } else { 2 };
            if seg.len() < c_bytes + 2 {
                return Err(jpx_err("truncated RGN marker"));
            }
            let c = if c_bytes == 1 {
                seg[0] as usize
            } else {
                u16::from_be_bytes([seg[0], seg[1]]) as usize
            };
            let srgn = seg[c_bytes];
            let sprgn = seg[c_bytes + 1];
            if srgn == 0 && c < params.roi_shift.len() {
                params.roi_shift[c] = sprgn.min(37);
            }
        }
        0x5F => {
            // POC
            let c_bytes = if num_comps < 257 { 1 } else { 2 };
            let entry_len = 5 + 2 * c_bytes;
            if is_tile_hdr {
                params.pocs.clear();
            }
            let mut p = 0usize;
            while p + entry_len <= seg.len() {
                let rs = seg[p];
                let cs = if c_bytes == 1 {
                    seg[p + 1] as u16
                } else {
                    u16::from_be_bytes([seg[p + 1], seg[p + 2]])
                };
                let o1 = p + 1 + c_bytes;
                let lye = u16::from_be_bytes([seg[o1], seg[o1 + 1]]);
                let re = seg[o1 + 2];
                let ce = if c_bytes == 1 {
                    let v = seg[o1 + 3] as u16;
                    if v == 0 { 256 } else { v }
                } else {
                    u16::from_be_bytes([seg[o1 + 3], seg[o1 + 4]])
                };
                let order = seg[o1 + 3 + c_bytes];
                params.pocs.push(PocEntry {
                    rs,
                    cs,
                    lye,
                    re,
                    ce,
                    order,
                });
                p += entry_len;
            }
        }
        0x60 => {
            // PPM (main header packed packet headers)
            if let Some(map) = ppm_chunks
                && !seg.is_empty()
            {
                map.entry(seg[0]).or_default().extend_from_slice(&seg[1..]);
            }
        }
        0x61 => {
            // PPT (tile-part header packed packet headers)
            if let Some(map) = ppt_chunks
                && !seg.is_empty()
            {
                map.entry(seg[0]).or_default().extend_from_slice(&seg[1..]);
            }
        }
        _ => {} // TLM, PLM, PLT, CRG, COM — ignored
    }
    Ok(())
}

fn parse_codestream<'a>(cs: &'a [u8]) -> Result<ParsedCodestream<'a>> {
    if cs.len() < 46 || cs[0] != 0xFF || cs[1] != 0x4F || cs[2] != 0xFF || cs[3] != 0x51 {
        return Err(jpx_err("codestream must start with SOC + SIZ"));
    }
    let lsiz = u16::from_be_bytes([cs[4], cs[5]]) as usize;
    if lsiz < 41 || 4 + lsiz > cs.len() {
        return Err(jpx_err("invalid SIZ marker length"));
    }
    let s = &cs[4..4 + lsiz];
    let xsiz = u32::from_be_bytes([s[4], s[5], s[6], s[7]]);
    let ysiz = u32::from_be_bytes([s[8], s[9], s[10], s[11]]);
    let xosiz = u32::from_be_bytes([s[12], s[13], s[14], s[15]]);
    let yosiz = u32::from_be_bytes([s[16], s[17], s[18], s[19]]);
    let xtsiz = u32::from_be_bytes([s[20], s[21], s[22], s[23]]);
    let ytsiz = u32::from_be_bytes([s[24], s[25], s[26], s[27]]);
    let xtosiz = u32::from_be_bytes([s[28], s[29], s[30], s[31]]);
    let ytosiz = u32::from_be_bytes([s[32], s[33], s[34], s[35]]);
    let csiz = u16::from_be_bytes([s[36], s[37]]) as usize;

    if csiz == 0
        || csiz > MAX_COMPS
        || 38 + csiz * 3 > lsiz
        || xsiz <= xosiz
        || ysiz <= yosiz
        || xtsiz == 0
        || ytsiz == 0
        || xtosiz > xosiz
        || ytosiz > yosiz
    {
        return Err(jpx_err("invalid SIZ geometry or component count"));
    }

    let full_w = xsiz - xosiz;
    let full_h = ysiz - yosiz;
    if full_w > MAX_DIM || full_h > MAX_DIM {
        return Err(PdfError::LimitExceeded("jpx_image_dimensions"));
    }

    let n_tiles_x = ceil_div_u32(xsiz - xtosiz, xtsiz) as usize;
    let n_tiles_y = ceil_div_u32(ysiz - ytosiz, ytsiz) as usize;
    let n_tiles = n_tiles_x.saturating_mul(n_tiles_y);
    if n_tiles == 0 || n_tiles > MAX_TILES {
        return Err(PdfError::LimitExceeded("excessive JPX tile grid"));
    }

    let mut comps = Vec::with_capacity(csiz);
    for c in 0..csiz {
        let ssiz = s[38 + c * 3];
        let xrsiz = s[38 + c * 3 + 1] as u32;
        let yrsiz = s[38 + c * 3 + 2] as u32;
        let depth = (ssiz & 0x7F) + 1;
        let signed = (ssiz & 0x80) != 0;
        if xrsiz == 0 || yrsiz == 0 || depth == 0 || depth > 38 {
            return Err(jpx_err("invalid component precision or subsampling in SIZ"));
        }
        comps.push(CompSiz {
            depth,
            signed,
            xrsiz,
            yrsiz,
        });
    }

    let siz = SizHeader {
        xsiz,
        ysiz,
        xosiz,
        yosiz,
        xtsiz,
        ytsiz,
        xtosiz,
        ytosiz,
        comps,
        n_tiles_x,
    };

    let mut main_params = CodingParams {
        progression_order: 0,
        num_layers: 1,
        mct: false,
        use_sop: false,
        use_eph: false,
        comp_coding: vec![CompCoding::default(); csiz],
        comp_quant: vec![CompQuant::default(); csiz],
        roi_shift: vec![0; csiz],
        pocs: Vec::new(),
    };

    // Parse remaining main header markers until first `SOT` (`FF 90`).
    let mut pos = 4 + lsiz;
    let mut ppm_chunks: BTreeMap<u8, Vec<u8>> = BTreeMap::new();
    while pos + 2 <= cs.len() {
        if cs[pos] != 0xFF {
            return Err(jpx_err("expected marker in JPX main header"));
        }
        let m = cs[pos + 1];
        if m == 0x90 || m == 0xD9 {
            break;
        }
        // ITU-T T.800 Table A.2: markers 0xFF30..=0xFF3F have no length parameter.
        if (0x30..=0x3F).contains(&m) || m == 0x92 {
            pos += 2;
            continue;
        }
        if pos + 4 > cs.len() {
            return Err(jpx_err("truncated marker length in main header"));
        }
        let lmar = u16::from_be_bytes([cs[pos + 2], cs[pos + 3]]) as usize;
        if lmar < 2 || pos + 2 + lmar > cs.len() {
            return Err(jpx_err("invalid marker length in main header"));
        }
        apply_header_marker(
            m,
            &cs[pos + 4..pos + 2 + lmar],
            csiz,
            &mut main_params,
            None,
            Some(&mut ppm_chunks),
            false,
        )?;
        pos += 2 + lmar;
    }

    // Reassemble PPM stream into sequential per-tile-part header chunks (`Nppm` u32 prefixed).
    let mut ppm_headers: Vec<Vec<u8>> = Vec::new();
    if !ppm_chunks.is_empty() {
        let mut flat = Vec::new();
        for (_, chunk) in ppm_chunks {
            flat.extend_from_slice(&chunk);
        }
        let mut p = 0usize;
        while p + 4 <= flat.len() {
            let nppm =
                u32::from_be_bytes([flat[p], flat[p + 1], flat[p + 2], flat[p + 3]]) as usize;
            p += 4;
            let end = p.saturating_add(nppm).min(flat.len());
            ppm_headers.push(flat[p..end].to_vec());
            p = end;
        }
    }

    // Initialize tile structures from main header defaults.
    let mut tiles: Vec<TileData<'a>> = (0..n_tiles)
        .map(|_| TileData {
            params: main_params.clone(),
            parts: Vec::new(),
            ppt_bytes: Vec::new(),
            ppm_bytes: Vec::new(),
        })
        .collect();
    let mut tile_ppt_maps: Vec<BTreeMap<u8, Vec<u8>>> =
        (0..n_tiles).map(|_| BTreeMap::new()).collect();

    // Parse all `SOT` tile-parts.
    let mut ppm_idx = 0usize;
    while pos + 2 <= cs.len() {
        if cs[pos] == 0xFF && cs[pos + 1] == 0xD9 {
            break; // EOC
        }
        if pos + 12 > cs.len() || cs[pos] != 0xFF || cs[pos + 1] != 0x90 {
            // Tolerate trailing padding or scan forward for next SOT/EOC
            break;
        }
        let lsot = u16::from_be_bytes([cs[pos + 2], cs[pos + 3]]) as usize;
        if lsot != 10 {
            return Err(jpx_err("invalid SOT marker length"));
        }
        let isot = u16::from_be_bytes([cs[pos + 4], cs[pos + 5]]) as usize;
        let psot =
            u32::from_be_bytes([cs[pos + 6], cs[pos + 7], cs[pos + 8], cs[pos + 9]]) as usize;
        let tpsot = cs[pos + 10];
        if isot >= n_tiles {
            return Err(jpx_err("SOT tile index out of range"));
        }

        let tp_start = pos;
        let tp_end = if psot == 0 {
            // Runs to EOC (`FF D9`) or end of codestream
            if cs.len() >= 2 && cs[cs.len() - 2] == 0xFF && cs[cs.len() - 1] == 0xD9 {
                cs.len() - 2
            } else {
                cs.len()
            }
        } else {
            if psot < 12 {
                return Err(jpx_err("invalid Psot < 12"));
            }
            tp_start.saturating_add(psot).min(cs.len())
        };

        pos += 12;
        // Parse tile-part header markers until `SOD` (`FF 93`).
        let mut found_sod = false;
        while pos + 2 <= tp_end {
            if cs[pos] != 0xFF {
                return Err(jpx_err("expected marker in tile-part header"));
            }
            let m = cs[pos + 1];
            if m == 0x93 {
                pos += 2;
                found_sod = true;
                break;
            }
            if (0x30..=0x3F).contains(&m) || m == 0x92 {
                pos += 2;
                continue;
            }
            if pos + 4 > tp_end {
                break;
            }
            let lmar = u16::from_be_bytes([cs[pos + 2], cs[pos + 3]]) as usize;
            if lmar < 2 || pos + 2 + lmar > tp_end {
                break;
            }
            // Only replace main-header POCs on the first tile-part (`tpsot == 0`); subsequent
            // tile-parts append additional progression ranges (ISO 15444-1 A.6.6).
            apply_header_marker(
                m,
                &cs[pos + 4..pos + 2 + lmar],
                csiz,
                &mut tiles[isot].params,
                Some(&mut tile_ppt_maps[isot]),
                None,
                tpsot == 0,
            )?;
            pos += 2 + lmar;
        }

        if found_sod && pos <= tp_end {
            tiles[isot].parts.push(&cs[pos..tp_end]);
            if let Some(ppm_slice) = ppm_headers.get(ppm_idx) {
                tiles[isot].ppm_bytes.extend_from_slice(ppm_slice);
                ppm_idx += 1;
            }
        }
        pos = tp_end;
        if psot == 0 {
            break;
        }
    }

    for (t, ppt_map) in tile_ppt_maps.into_iter().enumerate() {
        for (_, chunk) in ppt_map {
            tiles[t].ppt_bytes.extend_from_slice(&chunk);
        }
    }

    Ok(ParsedCodestream {
        siz,
        main_params,
        tiles,
    })
}

// ============================================================================
// 3. Tier-2 Bit-Stuffed Packet Header Reader & TagTree (ISO 15444-1 Annex B)
// ============================================================================

/// MSB-first packet header reader obeying ISO 15444-1 B.10.1 (`0xFF` bit-stuffing).
struct PacketBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    cur_byte: u8,
    bits_left: u8,
    last_was_ff: bool,
}

impl<'a> PacketBitReader<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            cur_byte: 0,
            bits_left: 0,
            last_was_ff: false,
        }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    #[inline]
    fn peek_two_bytes(&self) -> Option<[u8; 2]> {
        if self.bits_left == 0 && self.pos + 2 <= self.data.len() {
            Some([self.data[self.pos], self.data[self.pos + 1]])
        } else {
            None
        }
    }

    #[inline]
    fn skip_bytes(&mut self, n: usize) {
        self.bits_left = 0;
        self.last_was_ff = false;
        self.pos = self.pos.saturating_add(n).min(self.data.len());
    }

    #[inline]
    fn read_bit(&mut self) -> Result<u32> {
        if self.bits_left == 0 {
            if self.pos >= self.data.len() {
                return Err(jpx_err("unexpected EOF in JPX packet header"));
            }
            let b = self.data[self.pos];
            self.pos += 1;
            self.cur_byte = b;
            // After an 0xFF byte, the MSB of the following byte is a stuffed 0 bit -> 7 data bits!
            self.bits_left = if self.last_was_ff { 7 } else { 8 };
            self.last_was_ff = b == 0xFF;
        }
        self.bits_left -= 1;
        Ok(((self.cur_byte >> self.bits_left) & 1) as u32)
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.read_bit()?;
        }
        Ok(v)
    }

    /// Byte-align at end of packet header (T.800 B.10.1: if last byte was `0xFF`, consume the
    /// stuffed trailing byte as well!).
    #[inline]
    fn align_byte(&mut self) {
        self.bits_left = 0;
        if self.last_was_ff && self.pos < self.data.len() {
            self.pos += 1;
        }
        self.last_was_ff = false;
    }

    #[inline]
    fn take_bytes(&mut self, n: usize) -> &'a [u8] {
        let start = self.pos;
        let end = start.saturating_add(n).min(self.data.len());
        self.pos = end;
        &self.data[start..end]
    }
}

/// ISO/IEC 15444-1 Annex B.10.2 Tag Tree.
#[derive(Clone, Debug)]
struct TagTree {
    /// Bottom-up levels: `levels[0]` is leaves `(w x h)`, `levels.last()` is `1x1` root.
    levels: Vec<(usize, usize, Vec<TagNode>)>,
}

#[derive(Copy, Clone, Debug)]
struct TagNode {
    low: u32,
    value: Option<u32>,
}

impl TagTree {
    fn new(width: usize, height: usize) -> Self {
        let mut levels = Vec::new();
        let mut w = width.max(1);
        let mut h = height.max(1);
        loop {
            levels.push((
                w,
                h,
                vec![
                    TagNode {
                        low: 0,
                        value: None,
                    };
                    w * h
                ],
            ));
            if w == 1 && h == 1 {
                break;
            }
            w = w.div_ceil(2);
            h = h.div_ceil(2);
        }
        Self { levels }
    }

    /// Decode `(x, y)` up to `threshold`. Returns `Some(val)` if known and `< threshold`,
    /// or `None` if value is known/proven `>= threshold`.
    fn decode(
        &mut self,
        br: &mut PacketBitReader<'_>,
        x: usize,
        y: usize,
        threshold: u32,
    ) -> Result<Option<u32>> {
        let n_levels = self.levels.len();
        // Walk path from root (`n_levels - 1`) down to leaf (`0`).
        let mut coords = [(0usize, 0usize); 16];
        let mut cx = x;
        let mut cy = y;
        for slot in coords.iter_mut().take(n_levels) {
            *slot = (cx, cy);
            cx >>= 1;
            cy >>= 1;
        }

        let mut parent_low = 0u32;
        for lvl in (0..n_levels).rev() {
            let (lw, _, ref mut nodes) = self.levels[lvl];
            let (nx, ny) = coords[lvl];
            let node = &mut nodes[ny * lw + nx];
            if node.low < parent_low {
                node.low = parent_low;
            }
            while node.value.is_none() && node.low < threshold {
                if br.read_bit()? == 1 {
                    node.value = Some(node.low);
                } else {
                    node.low += 1;
                }
            }
            parent_low = node.value.unwrap_or(node.low);
        }

        let (lw, _, ref nodes) = self.levels[0];
        let leaf = nodes[y * lw + x];
        match leaf.value {
            Some(v) if v < threshold => Ok(Some(v)),
            _ => Ok(None),
        }
    }
}

/// Read number of coding passes for a code-block (ISO 15444-1 Table B.4).
fn read_num_passes(br: &mut PacketBitReader<'_>) -> Result<u32> {
    if br.read_bit()? == 0 {
        return Ok(1);
    }
    if br.read_bit()? == 0 {
        return Ok(2);
    }
    let b2 = br.read_bits(2)?;
    if b2 != 3 {
        return Ok(3 + b2);
    }
    let b5 = br.read_bits(5)?;
    if b5 != 31 {
        return Ok(6 + b5);
    }
    let b7 = br.read_bits(7)?;
    Ok(37 + b7)
}

// ============================================================================
// 4. Tier-1 EBCOT Code-Block Bit-Plane Decoder (ISO 15444-1 Annex D)
// ============================================================================

/// Subband orientation (determines ZC context LUT per Table D.1).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
enum SubbandKind {
    Ll = 0,
    Hl = 1,
    Lh = 2,
    Hh = 3,
}

impl SubbandKind {
    #[inline]
    fn log2_gain(self) -> u8 {
        match self {
            Self::Ll => 0,
            Self::Hl | Self::Lh => 1,
            Self::Hh => 2,
        }
    }
}

/// Precomputed 256-entry ZC context lookup tables for `(LL/LH, HL, HH)` indexed by 8-neighbor bitmask:
/// bit 0=H0, 1=H1, 2=V0, 3=V1, 4=D0, 5=D1, 6=D2, 7=D3.
struct EbcotLuts {
    zc_ll_lh: [u8; 256],
    zc_hl: [u8; 256],
    zc_hh: [u8; 256],
}

static EBCOT_LUTS: OnceLock<EbcotLuts> = OnceLock::new();

fn ebcot_luts() -> &'static EbcotLuts {
    EBCOT_LUTS.get_or_init(|| {
        let mut zc_ll_lh = [0u8; 256];
        let mut zc_hl = [0u8; 256];
        let mut zc_hh = [0u8; 256];

        for mask in 0usize..256 {
            let h = (mask & 1) + ((mask >> 1) & 1);
            let v = ((mask >> 2) & 1) + ((mask >> 3) & 1);
            let d = ((mask >> 4) & 1) + ((mask >> 5) & 1) + ((mask >> 6) & 1) + ((mask >> 7) & 1);

            // Table D.1: LL and LH
            zc_ll_lh[mask] = if h == 2 {
                8
            } else if h == 1 {
                if v >= 1 {
                    7
                } else if d >= 1 {
                    6
                } else {
                    5
                }
            } else if v == 2 {
                4
            } else if v == 1 {
                3
            } else if d >= 2 {
                2
            } else if d == 1 {
                1
            } else {
                0
            };

            // Table D.1: HL (swap H and V)
            zc_hl[mask] = if v == 2 {
                8
            } else if v == 1 {
                if h >= 1 {
                    7
                } else if d >= 1 {
                    6
                } else {
                    5
                }
            } else if h == 2 {
                4
            } else if h == 1 {
                3
            } else if d >= 2 {
                2
            } else if d == 1 {
                1
            } else {
                0
            };

            // Table D.1: HH
            let hv = h + v;
            zc_hh[mask] = if d >= 3 {
                8
            } else if d == 2 {
                if hv >= 1 { 7 } else { 6 }
            } else if d == 1 {
                if hv >= 2 {
                    5
                } else if hv == 1 {
                    4
                } else {
                    3
                }
            } else if hv >= 2 {
                2
            } else if hv == 1 {
                1
            } else {
                0
            };
        }

        EbcotLuts {
            zc_ll_lh,
            zc_hl,
            zc_hh,
        }
    })
}

/// Raw bit-stuffed pass reader for `BYPASS` mode (T.800 Annex D.6).
struct RawPassReader<'a> {
    data: &'a [u8],
    pos: usize,
    cur: u8,
    bits_left: u8,
    last_ff: bool,
}

impl<'a> RawPassReader<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            cur: 0,
            bits_left: 0,
            last_ff: false,
        }
    }

    #[inline]
    fn read_bit(&mut self) -> u8 {
        if self.bits_left == 0 {
            let b = self.data.get(self.pos).copied().unwrap_or(0xFF);
            if self.pos < self.data.len() {
                self.pos += 1;
            }
            self.cur = b;
            self.bits_left = if self.last_ff { 7 } else { 8 };
            self.last_ff = b == 0xFF;
        }
        self.bits_left -= 1;
        (self.cur >> self.bits_left) & 1
    }
}

/// One terminated (or accumulated) byte-segment belonging to a code-block.
#[derive(Clone, Debug)]
struct CblkSegment {
    data: Vec<u8>,
    passes: u32,
    is_raw: bool,
}

#[derive(Clone, Debug)]
struct CodeBlock {
    /// Coordinates inside subband (`[x0..x1) x [y0..y1)` relative to subband origin `(tbx0, tby0)`).
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    included: bool,
    zero_bitplanes: u32,
    lblock: u32,
    total_passes: u32,
    segments: Vec<CblkSegment>,
}

impl CodeBlock {
    fn new(x0: usize, y0: usize, w: usize, h: usize) -> Self {
        Self {
            x0,
            y0,
            w,
            h,
            included: false,
            zero_bitplanes: 0,
            lblock: 3,
            total_passes: 0,
            segments: Vec::new(),
        }
    }

    /// Returns whether 0-based coding pass `pass_idx` is raw (`BYPASS`) and whether it terminates
    /// its segment (per T.800 Table D.8 / D.9).
    #[inline]
    fn pass_is_raw(pass_idx: u32, cblk_style: u8) -> bool {
        let bypass = (cblk_style & 0x01) != 0;
        if !bypass || pass_idx < 10 {
            return false;
        }
        // Pass 0 is Cleanup0. Pass `k >= 1`: `(k - 1) % 3`: 0=SPP, 1=MRP, 2=CUP.
        // For pass_idx >= 10 (5th bitplane onward): SPP and MRP are RAW; CUP is MQ!
        ((pass_idx - 1) % 3) != 2
    }

    #[inline]
    fn pass_terminates(pass_idx: u32, cblk_style: u8) -> bool {
        let bypass = (cblk_style & 0x01) != 0;
        let termall = (cblk_style & 0x04) != 0;
        if termall {
            return true;
        }
        if bypass {
            if pass_idx == 9 {
                return true; // End of 4th cleanup pass before raw passes start
            }
            if pass_idx >= 10 {
                // MRP (`(pass_idx - 1) % 3 == 1`) terminates RAW segment; CUP (`== 2`) terminates MQ segment!
                let ptype = (pass_idx - 1) % 3;
                return ptype == 1 || ptype == 2;
            }
        }
        false
    }
}

fn init_ebcot_contexts() -> [MqContext; 19] {
    let mut ctx = [MqContext::new(0, 0); 19];
    ctx[0] = MqContext::new(4, 0); // All-zero ZC context
    ctx[17] = MqContext::new(3, 0); // RLC context
    ctx[18] = MqContext::new(46, 0); // UNIFORM context
    ctx
}

/// Packed `u16` per-coefficient state in a padded `(w + 2) x (h + 2)` grid (`stride = w + 2`):
/// - Bits `0..=7`: pre-propagated 8-neighbor significance mask `[H0, H1, V0, V1, D0, D1, D2, D3]`
/// - Bit `8`: `FLAG_SIG` (significant)
/// - Bit `9`: `FLAG_SIGN_NEG` (negative sign)
/// - Bit `10`: `FLAG_VISITED` (coded in current bitplane's SPP)
/// - Bit `11`: `FLAG_REFINED` (already refined once in an earlier MRP)
const FLAG_SIG: u16 = 0x0100;
const FLAG_SIGN_NEG: u16 = 0x0200;
const FLAG_VISITED: u16 = 0x0400;
const FLAG_REFINED: u16 = 0x0800;
/// Neighbor mask keeping only causal rows (`H0, H1, V0, D0, D1`) when `VSC && dy == 3`.
const VSC_NEIGHBOR_MASK: u16 = 0x0037;

/// Mark coefficient at `idx` as significant and propagate its 1-bit contribution to all 8 neighbors
/// (called at most ONCE per coefficient across the entire code-block!).
#[inline(always)]
fn mark_significant(flags: &mut [u16], idx: usize, stride: usize, sign_bit: u8) {
    flags[idx] |= FLAG_SIG | if sign_bit != 0 { FLAG_SIGN_NEG } else { 0 };
    flags[idx - 1] |= 1 << 1; // H1 for left neighbor
    flags[idx + 1] |= 1 << 0; // H0 for right neighbor
    flags[idx - stride] |= 1 << 3; // V1 for top neighbor
    flags[idx + stride] |= 1 << 2; // V0 for bottom neighbor
    flags[idx - stride - 1] |= 1 << 7; // D3 for top-left neighbor
    flags[idx - stride + 1] |= 1 << 6; // D2 for top-right neighbor
    flags[idx + stride - 1] |= 1 << 5; // D1 for bottom-left neighbor
    flags[idx + stride + 1] |= 1 << 4; // D0 for bottom-right neighbor
}

/// Compute sign context label (9..=13) and XOR prediction bit per Table D.2 + D.3.
#[inline(always)]
fn sign_context_and_xor(flags: &[u16], idx: usize, stride: usize, vsc_bottom: bool) -> (usize, u8) {
    let contrib = |f: u16| -> i8 {
        if (f & FLAG_SIG) == 0 {
            0
        } else if (f & FLAG_SIGN_NEG) != 0 {
            -1
        } else {
            1
        }
    };
    let h = (contrib(flags[idx - 1]) + contrib(flags[idx + 1])).clamp(-1, 1);
    let v_bot = if vsc_bottom {
        0
    } else {
        contrib(flags[idx + stride])
    };
    let v = (contrib(flags[idx - stride]) + v_bot).clamp(-1, 1);

    match (h, v) {
        (1, 1) => (13, 0),
        (1, 0) => (12, 0),
        (1, -1) => (11, 0),
        (0, 1) => (10, 0),
        (0, 0) => (9, 0),
        (0, -1) => (10, 1),
        (-1, 1) => (11, 1),
        (-1, 0) => (12, 1),
        (-1, -1) => (13, 1),
        _ => (9, 0),
    }
}

/// Thread-local scratch reused across EBCOT code-blocks (zero per-code-block heap allocations!).
#[derive(Default)]
struct EbcotScratch {
    mags: Vec<u64>,
    signs: Vec<u8>,
    nbs: Vec<u8>,
    flags: Vec<u16>,
}

thread_local! {
    static EBCOT_TLS: std::cell::RefCell<EbcotScratch> = std::cell::RefCell::new(EbcotScratch::default());
}

/// Decode all coding passes of one code-block into caller-provided scratch vectors.
#[allow(clippy::too_many_arguments)]
fn decode_codeblock_into(
    cb: &CodeBlock,
    sb_kind: SubbandKind,
    cblk_style: u8,
    scratch: &mut EbcotScratch,
) -> Result<()> {
    let w = cb.w;
    let h = cb.h;
    let n_pix = w * h;
    scratch.mags.clear();
    scratch.mags.resize(n_pix, 0);
    scratch.signs.clear();
    scratch.signs.resize(n_pix, 0);
    scratch.nbs.clear();
    scratch.nbs.resize(n_pix, 0);

    if cb.total_passes == 0 || cb.segments.is_empty() || w == 0 || h == 0 {
        return Ok(());
    }

    let luts = ebcot_luts();
    let zc_lut = match sb_kind {
        SubbandKind::Ll | SubbandKind::Lh => &luts.zc_ll_lh,
        SubbandKind::Hl => &luts.zc_hl,
        SubbandKind::Hh => &luts.zc_hh,
    };

    let reset_ctx = (cblk_style & 0x02) != 0;
    let vsc = (cblk_style & 0x08) != 0;
    let segmark = (cblk_style & 0x20) != 0;

    let stride = w + 2;
    scratch.flags.clear();
    scratch.flags.resize(stride * (h + 2), 0);
    let mags = &mut scratch.mags;
    let signs = &mut scratch.signs;
    let nbs = &mut scratch.nbs;
    let flags = &mut scratch.flags;
    let mut ctx = init_ebcot_contexts();

    let mut bp_i: u32 = cb.zero_bitplanes + 1;
    let mut global_pass: u32 = 0;

    for seg in &cb.segments {
        let mut mq = if !seg.is_raw {
            Some(MqDecoder::new(&seg.data))
        } else {
            None
        };
        let mut raw = if seg.is_raw {
            Some(RawPassReader::new(&seg.data))
        } else {
            None
        };

        for _ in 0..seg.passes {
            if bp_i > 60 {
                break;
            }
            let bit_mask: u64 = 1u64 << (61 - bp_i);
            let nb_val = bp_i.min(255) as u8;

            let pass_kind = if global_pass == 0 {
                2u8
            } else {
                ((global_pass - 1) % 3) as u8
            };

            match pass_kind {
                0 => {
                    // Significance Propagation Pass (SPP): 1-load neighbor test!
                    for strip_y in (0..h).step_by(4) {
                        let strip_h = (h - strip_y).min(4);
                        let row_base = (strip_y + 1) * stride + 1;
                        for x in 0..w {
                            let mut f_idx = row_base + x;
                            for dy in 0..strip_h {
                                let f = flags[f_idx];
                                let vsc_bot = vsc && dy == 3;
                                let nmask = if vsc_bot {
                                    f & VSC_NEIGHBOR_MASK
                                } else {
                                    f & 0xFF
                                };
                                if (f & FLAG_SIG) == 0 && nmask != 0 {
                                    let p_idx = (strip_y + dy) * w + x;
                                    flags[f_idx] = f | FLAG_VISITED;
                                    nbs[p_idx] = nb_val;

                                    let sig_bit = if let Some(ref mut r) = raw {
                                        r.read_bit()
                                    } else {
                                        let zc = zc_lut[nmask as usize] as usize;
                                        mq.as_mut().unwrap().decode(&mut ctx[zc])
                                    };
                                    if sig_bit != 0 {
                                        mags[p_idx] |= bit_mask;
                                        let sign_bit = if let Some(ref mut r) = raw {
                                            r.read_bit()
                                        } else {
                                            let (sc, xor_bit) =
                                                sign_context_and_xor(flags, f_idx, stride, vsc_bot);
                                            mq.as_mut().unwrap().decode(&mut ctx[sc]) ^ xor_bit
                                        };
                                        mark_significant(flags, f_idx, stride, sign_bit);
                                        signs[p_idx] = sign_bit;
                                    }
                                }
                                f_idx += stride;
                            }
                        }
                    }
                }
                1 => {
                    // Magnitude Refinement Pass (MRP)
                    for strip_y in (0..h).step_by(4) {
                        let strip_h = (h - strip_y).min(4);
                        let row_base = (strip_y + 1) * stride + 1;
                        for x in 0..w {
                            let mut f_idx = row_base + x;
                            for dy in 0..strip_h {
                                let f = flags[f_idx];
                                if (f & (FLAG_SIG | FLAG_VISITED)) == FLAG_SIG {
                                    let p_idx = (strip_y + dy) * w + x;
                                    nbs[p_idx] = nb_val;
                                    let bit = if let Some(ref mut r) = raw {
                                        r.read_bit()
                                    } else {
                                        let c_idx = if (f & FLAG_REFINED) != 0 {
                                            16
                                        } else {
                                            let vsc_bot = vsc && dy == 3;
                                            let nmask = if vsc_bot {
                                                f & VSC_NEIGHBOR_MASK
                                            } else {
                                                f & 0xFF
                                            };
                                            if nmask != 0 { 15 } else { 14 }
                                        };
                                        mq.as_mut().unwrap().decode(&mut ctx[c_idx])
                                    };
                                    flags[f_idx] = f | FLAG_REFINED;
                                    if bit != 0 {
                                        mags[p_idx] |= bit_mask;
                                    }
                                }
                                f_idx += stride;
                            }
                        }
                    }
                }
                _ => {
                    // Cleanup Pass (CUP): 4-load RLC fast check!
                    let mq_dec = mq
                        .as_mut()
                        .ok_or_else(|| jpx_err("cleanup pass cannot be raw"))?;
                    let f3_mask: u16 = if vsc {
                        FLAG_SIG | FLAG_VISITED | VSC_NEIGHBOR_MASK
                    } else {
                        FLAG_SIG | FLAG_VISITED | 0xFF
                    };
                    for strip_y in (0..h).step_by(4) {
                        let strip_h = (h - strip_y).min(4);
                        let row_base = (strip_y + 1) * stride + 1;
                        for x in 0..w {
                            let mut dy_start = 0usize;
                            let f0 = row_base + x;
                            if strip_h == 4 {
                                let f1 = f0 + stride;
                                let f2 = f1 + stride;
                                let f3 = f2 + stride;
                                let combined = ((flags[f0] | flags[f1] | flags[f2])
                                    & (FLAG_SIG | FLAG_VISITED | 0xFF))
                                    | (flags[f3] & f3_mask);
                                if combined == 0 {
                                    let rlc = mq_dec.decode(&mut ctx[17]);
                                    if rlc == 0 {
                                        for dy in 0..4 {
                                            nbs[(strip_y + dy) * w + x] = nb_val;
                                        }
                                        continue;
                                    }
                                    let b_hi = mq_dec.decode(&mut ctx[18]);
                                    let b_lo = mq_dec.decode(&mut ctx[18]);
                                    let first_sig = ((b_hi << 1) | b_lo) as usize;
                                    for dy in 0..=first_sig {
                                        nbs[(strip_y + dy) * w + x] = nb_val;
                                    }
                                    let y = strip_y + first_sig;
                                    let f_idx = f0 + first_sig * stride;
                                    let p_idx = y * w + x;
                                    mags[p_idx] |= bit_mask;
                                    let vsc_bot = vsc && first_sig == 3;
                                    let (sc, xor_bit) =
                                        sign_context_and_xor(flags, f_idx, stride, vsc_bot);
                                    let sign_bit = mq_dec.decode(&mut ctx[sc]) ^ xor_bit;
                                    mark_significant(flags, f_idx, stride, sign_bit);
                                    signs[p_idx] = sign_bit;
                                    dy_start = first_sig + 1;
                                }
                            }

                            let mut f_idx = f0 + dy_start * stride;
                            for dy in dy_start..strip_h {
                                let f = flags[f_idx];
                                if (f & (FLAG_SIG | FLAG_VISITED)) != 0 {
                                    flags[f_idx] = f & !FLAG_VISITED;
                                } else {
                                    let p_idx = (strip_y + dy) * w + x;
                                    nbs[p_idx] = nb_val;
                                    let vsc_bot = vsc && dy == 3;
                                    let nmask = if vsc_bot {
                                        f & VSC_NEIGHBOR_MASK
                                    } else {
                                        f & 0xFF
                                    };
                                    let zc = zc_lut[nmask as usize] as usize;
                                    if mq_dec.decode(&mut ctx[zc]) != 0 {
                                        mags[p_idx] |= bit_mask;
                                        let (sc, xor_bit) =
                                            sign_context_and_xor(flags, f_idx, stride, vsc_bot);
                                        let sign_bit = mq_dec.decode(&mut ctx[sc]) ^ xor_bit;
                                        mark_significant(flags, f_idx, stride, sign_bit);
                                        signs[p_idx] = sign_bit;
                                    }
                                }
                                f_idx += stride;
                            }
                        }
                    }

                    if segmark {
                        let _ = mq_dec.decode(&mut ctx[18]);
                        let _ = mq_dec.decode(&mut ctx[18]);
                        let _ = mq_dec.decode(&mut ctx[18]);
                        let _ = mq_dec.decode(&mut ctx[18]);
                    }
                    bp_i += 1;
                }
            }

            if let Some(ref mut mq_dec) = mq {
                mq_dec.add_steps((n_pix as u64) * 2)?;
            }
            if reset_ctx {
                ctx = init_ebcot_contexts();
            }
            global_pass += 1;
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_codeblock_53(
    cb: &CodeBlock,
    sb_kind: SubbandKind,
    cblk_style: u8,
    shift_to_lsb: u32,
    roi_shift: u8,
    roi_thresh: u64,
) -> Result<Vec<i32>> {
    let n_pix = cb.w * cb.h;
    if cb.total_passes == 0 || cb.segments.is_empty() || n_pix == 0 {
        return Ok(vec![0i32; n_pix]);
    }
    EBCOT_TLS.with(|cell| {
        let mut sc = cell.borrow_mut();
        decode_codeblock_into(cb, sb_kind, cblk_style, &mut sc)?;
        let mut out = vec![0i32; n_pix];
        for (pi, dst) in out.iter_mut().enumerate() {
            let mut mag = sc.mags[pi];
            if mag == 0 {
                continue;
            }
            if roi_shift > 0 {
                if mag >= roi_thresh {
                    mag &= !(roi_thresh.saturating_sub(1));
                } else {
                    mag = mag.wrapping_shl(roi_shift as u32);
                }
            }
            let q = (mag >> shift_to_lsb) as i32;
            *dst = if sc.signs[pi] != 0 { -q } else { q };
        }
        Ok(out)
    })
}

#[allow(clippy::too_many_arguments)]
fn decode_codeblock_97(
    cb: &CodeBlock,
    sb_kind: SubbandKind,
    cblk_style: u8,
    mb: u32,
    scale: f64,
    roi_shift: u8,
    roi_thresh: u64,
) -> Result<Vec<f32>> {
    let n_pix = cb.w * cb.h;
    if cb.total_passes == 0 || cb.segments.is_empty() || n_pix == 0 {
        return Ok(vec![0.0f32; n_pix]);
    }
    EBCOT_TLS.with(|cell| {
        let mut sc = cell.borrow_mut();
        decode_codeblock_into(cb, sb_kind, cblk_style, &mut sc)?;
        let mut out = vec![0.0f32; n_pix];
        for (pi, dst) in out.iter_mut().enumerate() {
            let mut mag = sc.mags[pi];
            if mag == 0 {
                continue;
            }
            let mut nb = sc.nbs[pi] as u32;
            if roi_shift > 0 {
                if mag >= roi_thresh {
                    mag &= !(roi_thresh.saturating_sub(1));
                    nb = nb.min(mb);
                } else {
                    mag = mag.wrapping_shl(roi_shift as u32);
                    nb = nb.saturating_sub(roi_shift as u32);
                }
            }
            if nb > 0 && nb <= 60 {
                mag |= 1u64 << (60 - nb);
            }
            let val = ((mag as f64) * scale) as f32;
            *dst = if sc.signs[pi] != 0 { -val } else { val };
        }
        Ok(out)
    })
}

// ============================================================================
// 5. 2D Inverse Discrete Wavelet Transform (Reversible 5/3 & Irreversible 9/7)
// ============================================================================

#[inline(always)]
fn mirror_coord(idx: isize, len: isize) -> usize {
    if len <= 1 {
        return 0;
    }
    let mut p = idx;
    let period = 2 * len - 2;
    p = p.rem_euclid(period);
    if p >= len {
        p = period - p;
    }
    p as usize
}

/// 1D Reversible 5/3 inverse wavelet synthesis on `[i0..i1)` (T.800 Section F.3.8.1).
fn idwt_1d_53(
    low: &[i32],
    high: &[i32],
    i0: usize,
    i1: usize,
    out: &mut [i32],
    scratch: &mut Vec<i32>,
) {
    let len = i1 - i0;
    if len == 0 {
        return;
    }
    if len == 1 {
        out[0] = if (i0 & 1) == 0 {
            low.first().copied().unwrap_or(0)
        } else {
            high.first().copied().unwrap_or(0) >> 1
        };
        return;
    }

    const PAD: isize = 2;
    let ext_len = len + 4;
    scratch.resize(ext_len, 0);

    // Interleave `low` (even global indices) and `high` (odd global indices) into `scratch[2..2+len]`
    let mut li = 0usize;
    let mut hi = 0usize;
    for k in 0..len {
        let g = i0 + k;
        if (g & 1) == 0 {
            scratch[k + 2] = low.get(li).copied().unwrap_or(0);
            li += 1;
        } else {
            scratch[k + 2] = high.get(hi).copied().unwrap_or(0);
            hi += 1;
        }
    }
    // Symmetric whole-sample extension on left and right
    let len_i = len as isize;
    scratch[0] = scratch[2 + mirror_coord(-2, len_i)];
    scratch[1] = scratch[2 + mirror_coord(-1, len_i)];
    scratch[2 + len] = scratch[2 + mirror_coord(len_i, len_i)];
    scratch[3 + len] = scratch[2 + mirror_coord(len_i + 1, len_i)];

    // Step 1 (Eq F-5): update even global indices `2n` for `floor(i0/2) <= n < floor(i1/2) + 1`
    let base_g = i0 as isize - PAD;
    let n_start = (i0 as isize).div_euclid(2);
    let n_end_even = (i1 as isize).div_euclid(2) + 1;
    for n in n_start..n_end_even {
        let pos = (2 * n - base_g) as usize;
        if pos >= 1 && pos + 1 < ext_len {
            scratch[pos] -= (scratch[pos - 1] + scratch[pos + 1] + 2) >> 2;
        }
    }

    // Step 2 (Eq F-6): update odd global indices `2n + 1` for `floor(i0/2) <= n < floor(i1/2)`
    let n_end_odd = (i1 as isize).div_euclid(2);
    for n in n_start..n_end_odd {
        let pos = (2 * n + 1 - base_g) as usize;
        if pos >= 1 && pos + 1 < ext_len {
            scratch[pos] += (scratch[pos - 1] + scratch[pos + 1]) >> 1;
        }
    }

    out[..len].copy_from_slice(&scratch[2..2 + len]);
}

/// 1D Irreversible 9/7 inverse wavelet synthesis on `[i0..i1)` (T.800 Section F.3.8.2).
fn idwt_1d_97(
    low: &[f32],
    high: &[f32],
    i0: usize,
    i1: usize,
    out: &mut [f32],
    scratch: &mut Vec<f32>,
) {
    const ALPHA: f32 = -1.586_134_3;
    const BETA: f32 = -0.052_980_12;
    const GAMMA: f32 = 0.882_911_1;
    const DELTA: f32 = 0.443_506_87;
    const K: f32 = 1.230_174_1;
    const INV_K: f32 = 1.0 / K;

    let len = i1 - i0;
    if len == 0 {
        return;
    }
    if len == 1 {
        out[0] = if (i0 & 1) == 0 {
            low.first().copied().unwrap_or(0.0)
        } else {
            high.first().copied().unwrap_or(0.0) * 0.5
        };
        return;
    }

    const PAD: isize = 4;
    let ext_len = len + 8;
    scratch.resize(ext_len, 0.0);

    let mut li = 0usize;
    let mut hi = 0usize;
    for k in 0..len {
        let g = i0 + k;
        if (g & 1) == 0 {
            scratch[k + 4] = low.get(li).copied().unwrap_or(0.0);
            li += 1;
        } else {
            scratch[k + 4] = high.get(hi).copied().unwrap_or(0.0);
            hi += 1;
        }
    }
    let len_i = len as isize;
    for p in 1..=4isize {
        scratch[(4 - p) as usize] = scratch[4 + mirror_coord(-p, len_i)];
        scratch[(4 + len as isize + p - 1) as usize] =
            scratch[4 + mirror_coord(len_i + p - 1, len_i)];
    }

    let base_g = i0 as isize - PAD;
    let f0 = (i0 as isize).div_euclid(2);
    let f1 = (i1 as isize).div_euclid(2);

    // Step 1: even *= K (`f0 - 1 .. f1 + 2`)
    for n in (f0 - 1)..(f1 + 2) {
        let pos = (2 * n - base_g) as usize;
        if pos < ext_len {
            scratch[pos] *= K;
        }
    }
    // Step 2: odd *= 1/K (`f0 - 2 .. f1 + 2`)
    for n in (f0 - 2)..(f1 + 2) {
        let pos = (2 * n + 1 - base_g) as usize;
        if pos < ext_len {
            scratch[pos] *= INV_K;
        }
    }
    // Step 3: even -= DELTA * (odd_l + odd_r) (`f0 - 1 .. f1 + 2`)
    for n in (f0 - 1)..(f1 + 2) {
        let pos = (2 * n - base_g) as usize;
        if pos >= 1 && pos + 1 < ext_len {
            scratch[pos] -= DELTA * (scratch[pos - 1] + scratch[pos + 1]);
        }
    }
    // Step 4: odd -= GAMMA * (even_l + even_r) (`f0 - 1 .. f1 + 1`)
    for n in (f0 - 1)..(f1 + 1) {
        let pos = (2 * n + 1 - base_g) as usize;
        if pos >= 1 && pos + 1 < ext_len {
            scratch[pos] -= GAMMA * (scratch[pos - 1] + scratch[pos + 1]);
        }
    }
    // Step 5: even -= BETA * (odd_l + odd_r) (`f0 .. f1 + 1`)
    for n in f0..(f1 + 1) {
        let pos = (2 * n - base_g) as usize;
        if pos >= 1 && pos + 1 < ext_len {
            scratch[pos] -= BETA * (scratch[pos - 1] + scratch[pos + 1]);
        }
    }
    // Step 6: odd -= ALPHA * (even_l + even_r) (`f0 .. f1`)
    for n in f0..f1 {
        let pos = (2 * n + 1 - base_g) as usize;
        if pos >= 1 && pos + 1 < ext_len {
            scratch[pos] -= ALPHA * (scratch[pos - 1] + scratch[pos + 1]);
        }
    }

    out[..len].copy_from_slice(&scratch[4..4 + len]);
}

/// 2D Reversible 5/3 synthesis using single-buffer row-major SIMD-vectorizable vertical lifting!
#[allow(clippy::too_many_arguments)]
fn idwt_2d_53(
    ll: &[i32],
    ll_w: usize,
    ll_h: usize,
    hl: &[i32],
    hl_w: usize,
    lh: &[i32],
    lh_h: usize,
    hh: &[i32],
    x0: usize,
    y0: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<i32> {
    if dst_w == 0 || dst_h == 0 {
        return Vec::new();
    }
    const PAD: usize = 2;
    let ext_h = dst_h + 2 * PAD;
    let mut ext = vec![0i32; ext_h * dst_w];
    let mut scratch = Vec::with_capacity(dst_w + 8);

    // Horizontal synthesis written directly into interleaved rows `ext[PAD .. PAD + dst_h]`.
    let mut li = 0usize;
    let mut hi = 0usize;
    for k in 0..dst_h {
        let g = y0 + k;
        let dst_row = &mut ext[(PAD + k) * dst_w..(PAD + k + 1) * dst_w];
        if (g & 1) == 0 {
            if li < ll_h {
                let l_row = &ll[li * ll_w..(li + 1) * ll_w];
                let h_row = if hl_w > 0 {
                    &hl[li * hl_w..(li + 1) * hl_w]
                } else {
                    &[]
                };
                idwt_1d_53(l_row, h_row, x0, x0 + dst_w, dst_row, &mut scratch);
            }
            li += 1;
        } else {
            if hi < lh_h {
                let l_row = &lh[hi * ll_w..(hi + 1) * ll_w];
                let h_row = if hl_w > 0 {
                    &hh[hi * hl_w..(hi + 1) * hl_w]
                } else {
                    &[]
                };
                idwt_1d_53(l_row, h_row, x0, x0 + dst_w, dst_row, &mut scratch);
            }
            hi += 1;
        }
    }

    if dst_h == 1 {
        if (y0 & 1) != 0 {
            for v in &mut ext[PAD * dst_w..(PAD + 1) * dst_w] {
                *v >>= 1;
            }
        }
        ext.copy_within(PAD * dst_w..(PAD + 1) * dst_w, 0);
        ext.truncate(dst_w);
        return ext;
    }

    // Symmetric vertical row mirroring
    let len_i = dst_h as isize;
    for p in 1..=PAD as isize {
        let src_top = (PAD + mirror_coord(-p, len_i)) * dst_w;
        let dst_top = ((PAD as isize - p) as usize) * dst_w;
        ext.copy_within(src_top..src_top + dst_w, dst_top);

        let src_bot = (PAD + mirror_coord(len_i + p - 1, len_i)) * dst_w;
        let dst_bot = (PAD + dst_h + (p - 1) as usize) * dst_w;
        ext.copy_within(src_bot..src_bot + dst_w, dst_bot);
    }

    // Row-major vertical lifting (auto-vectorizes across `x = 0..dst_w`, zero L2 cache thrashing!)
    let base_g = y0 as isize - PAD as isize;
    let f0 = (y0 as isize).div_euclid(2);
    let f1 = ((y0 + dst_h) as isize).div_euclid(2);

    // Step 1 (Eq F-5): even rows
    for n in f0..(f1 + 1) {
        let r = (2 * n - base_g) as usize;
        if r >= 1 && r + 1 < ext_h {
            let (head, tail) = ext.split_at_mut(r * dst_w);
            let prev = &head[(r - 1) * dst_w..r * dst_w];
            let (cur, rest) = tail.split_at_mut(dst_w);
            let next = &rest[..dst_w];
            for x in 0..dst_w {
                cur[x] -= (prev[x] + next[x] + 2) >> 2;
            }
        }
    }
    // Step 2 (Eq F-6): odd rows
    for n in f0..f1 {
        let r = (2 * n + 1 - base_g) as usize;
        if r >= 1 && r + 1 < ext_h {
            let (head, tail) = ext.split_at_mut(r * dst_w);
            let prev = &head[(r - 1) * dst_w..r * dst_w];
            let (cur, rest) = tail.split_at_mut(dst_w);
            let next = &rest[..dst_w];
            for x in 0..dst_w {
                cur[x] += (prev[x] + next[x]) >> 1;
            }
        }
    }

    ext.copy_within(PAD * dst_w..(PAD + dst_h) * dst_w, 0);
    ext.truncate(dst_h * dst_w);
    ext
}

/// 2D Irreversible 9/7 synthesis using single-buffer row-major SIMD-vectorizable vertical lifting!
#[allow(clippy::too_many_arguments)]
fn idwt_2d_97(
    ll: &[f32],
    ll_w: usize,
    ll_h: usize,
    hl: &[f32],
    hl_w: usize,
    lh: &[f32],
    lh_h: usize,
    hh: &[f32],
    x0: usize,
    y0: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    const ALPHA: f32 = -1.586_134_3;
    const BETA: f32 = -0.052_980_12;
    const GAMMA: f32 = 0.882_911_1;
    const DELTA: f32 = 0.443_506_87;
    const K: f32 = 1.230_174_1;
    const INV_K: f32 = 1.0 / K;

    if dst_w == 0 || dst_h == 0 {
        return Vec::new();
    }
    const PAD: usize = 4;
    let ext_h = dst_h + 2 * PAD;
    let mut ext = vec![0.0f32; ext_h * dst_w];
    let mut scratch = Vec::with_capacity(dst_w + 12);

    // Horizontal synthesis written directly into interleaved rows `ext[PAD .. PAD + dst_h]`.
    let mut li = 0usize;
    let mut hi = 0usize;
    for k in 0..dst_h {
        let g = y0 + k;
        let dst_row = &mut ext[(PAD + k) * dst_w..(PAD + k + 1) * dst_w];
        if (g & 1) == 0 {
            if li < ll_h {
                let l_row = &ll[li * ll_w..(li + 1) * ll_w];
                let h_row = if hl_w > 0 {
                    &hl[li * hl_w..(li + 1) * hl_w]
                } else {
                    &[]
                };
                idwt_1d_97(l_row, h_row, x0, x0 + dst_w, dst_row, &mut scratch);
            }
            li += 1;
        } else {
            if hi < lh_h {
                let l_row = &lh[hi * ll_w..(hi + 1) * ll_w];
                let h_row = if hl_w > 0 {
                    &hh[hi * hl_w..(hi + 1) * hl_w]
                } else {
                    &[]
                };
                idwt_1d_97(l_row, h_row, x0, x0 + dst_w, dst_row, &mut scratch);
            }
            hi += 1;
        }
    }

    if dst_h == 1 {
        if (y0 & 1) != 0 {
            for v in &mut ext[PAD * dst_w..(PAD + 1) * dst_w] {
                *v *= 0.5;
            }
        }
        ext.copy_within(PAD * dst_w..(PAD + 1) * dst_w, 0);
        ext.truncate(dst_w);
        return ext;
    }

    // Symmetric vertical row mirroring
    let len_i = dst_h as isize;
    for p in 1..=PAD as isize {
        let src_top = (PAD + mirror_coord(-p, len_i)) * dst_w;
        let dst_top = ((PAD as isize - p) as usize) * dst_w;
        ext.copy_within(src_top..src_top + dst_w, dst_top);

        let src_bot = (PAD + mirror_coord(len_i + p - 1, len_i)) * dst_w;
        let dst_bot = (PAD + dst_h + (p - 1) as usize) * dst_w;
        ext.copy_within(src_bot..src_bot + dst_w, dst_bot);
    }

    let base_g = y0 as isize - PAD as isize;
    let f0 = (y0 as isize).div_euclid(2);
    let f1 = ((y0 + dst_h) as isize).div_euclid(2);

    // Step 1: even rows *= K
    for n in (f0 - 1)..(f1 + 2) {
        let r = (2 * n - base_g) as usize;
        if r < ext_h {
            for v in &mut ext[r * dst_w..(r + 1) * dst_w] {
                *v *= K;
            }
        }
    }
    // Step 2: odd rows *= 1/K
    for n in (f0 - 2)..(f1 + 2) {
        let r = (2 * n + 1 - base_g) as usize;
        if r < ext_h {
            for v in &mut ext[r * dst_w..(r + 1) * dst_w] {
                *v *= INV_K;
            }
        }
    }

    let lift_row = |ext: &mut [f32], r: usize, coeff: f32| {
        let (head, tail) = ext.split_at_mut(r * dst_w);
        let prev = &head[(r - 1) * dst_w..r * dst_w];
        let (cur, rest) = tail.split_at_mut(dst_w);
        let next = &rest[..dst_w];
        for x in 0..dst_w {
            cur[x] -= coeff * (prev[x] + next[x]);
        }
    };

    // Step 3: even -= DELTA * (odd_above + odd_below)
    for n in (f0 - 1)..(f1 + 2) {
        let r = (2 * n - base_g) as usize;
        if r >= 1 && r + 1 < ext_h {
            lift_row(&mut ext, r, DELTA);
        }
    }
    // Step 4: odd -= GAMMA * (even_above + even_below)
    for n in (f0 - 1)..(f1 + 1) {
        let r = (2 * n + 1 - base_g) as usize;
        if r >= 1 && r + 1 < ext_h {
            lift_row(&mut ext, r, GAMMA);
        }
    }
    // Step 5: even -= BETA * (odd_above + odd_below)
    for n in f0..(f1 + 1) {
        let r = (2 * n - base_g) as usize;
        if r >= 1 && r + 1 < ext_h {
            lift_row(&mut ext, r, BETA);
        }
    }
    // Step 6: odd -= ALPHA * (even_above + even_below)
    for n in f0..f1 {
        let r = (2 * n + 1 - base_g) as usize;
        if r >= 1 && r + 1 < ext_h {
            lift_row(&mut ext, r, ALPHA);
        }
    }

    ext.copy_within(PAD * dst_w..(PAD + dst_h) * dst_w, 0);
    ext.truncate(dst_h * dst_w);
    ext
}

// ============================================================================
// 6. Tile Geometry, Precinct/Code-Block Grid, Tier-2 Parsing & Tile Decode
// ============================================================================

struct SubbandPrecinct {
    incl_tree: TagTree,
    zbp_tree: TagTree,
    /// Indices into `SubbandState::cblks`, stored row-major `(cb_w x cb_h)` within this precinct.
    cblk_indices: Vec<usize>,
    cb_w: usize,
    cb_h: usize,
}

struct SubbandState {
    kind: SubbandKind,
    sb_idx: usize,
    res: u8,
    w: usize,
    h: usize,
    cblks: Vec<CodeBlock>,
    /// One entry per precinct in resolution `res` (`num_prec_x * num_prec_y`).
    precincts: Vec<SubbandPrecinct>,
}

struct ResState {
    trx0: usize,
    try0: usize,
    w: usize,
    h: usize,
    ppx: u8,
    ppy: u8,
    px0: i64,
    py0: i64,
    num_prec_x: usize,
    num_prec_y: usize,
    subbands: Vec<SubbandState>,
}

struct TileCompState {
    resolutions: Vec<ResState>,
}

fn build_tile_comp_state(
    tx0: u32,
    ty0: u32,
    tx1: u32,
    ty1: u32,
    comp: &CompSiz,
    coding: &CompCoding,
) -> TileCompState {
    let tcx0 = ceil_div_u32(tx0, comp.xrsiz) as i64;
    let tcy0 = ceil_div_u32(ty0, comp.yrsiz) as i64;
    let tcx1 = ceil_div_u32(tx1, comp.xrsiz) as i64;
    let tcy1 = ceil_div_u32(ty1, comp.yrsiz) as i64;

    let nl = coding.num_decomp;
    let mut resolutions = Vec::with_capacity(nl as usize + 1);
    let mut sb_counter = 0usize;

    for r in 0..=nl {
        let shift = (nl - r) as u32;
        let denom = 1i64 << shift;
        let trx0 = ceil_div_i64(tcx0, denom);
        let try0 = ceil_div_i64(tcy0, denom);
        let trx1 = ceil_div_i64(tcx1, denom);
        let try1 = ceil_div_i64(tcy1, denom);
        let rw = (trx1 - trx0).max(0) as usize;
        let rh = (try1 - try0).max(0) as usize;

        let (ppx, ppy) = coding
            .precinct_exps
            .get(r as usize)
            .copied()
            .unwrap_or((15, 15));
        let pw = 1i64 << ppx;
        let ph = 1i64 << ppy;
        let px0 = trx0.div_euclid(pw);
        let py0 = try0.div_euclid(ph);
        let px1 = ceil_div_i64(trx1, pw);
        let py1 = ceil_div_i64(try1, ph);
        let num_prec_x = if rw == 0 {
            0
        } else {
            (px1 - px0).max(0) as usize
        };
        let num_prec_y = if rh == 0 {
            0
        } else {
            (py1 - py0).max(0) as usize
        };

        let sb_defs: &[(SubbandKind, i64, i64)] = if r == 0 {
            &[(SubbandKind::Ll, 0, 0)]
        } else {
            &[
                (SubbandKind::Hl, 1, 0),
                (SubbandKind::Lh, 0, 1),
                (SubbandKind::Hh, 1, 1),
            ]
        };

        let mut subbands = Vec::with_capacity(sb_defs.len());
        for &(kind, xob, yob) in sb_defs {
            let nb = if r == 0 { nl } else { nl - r + 1 };
            let s_denom = 1i64 << nb;
            let s_off = if r == 0 { 0 } else { 1i64 << (nb - 1) };
            let tbx0 = ceil_div_i64(tcx0 - xob * s_off, s_denom);
            let tby0 = ceil_div_i64(tcy0 - yob * s_off, s_denom);
            let tbx1 = ceil_div_i64(tcx1 - xob * s_off, s_denom);
            let tby1 = ceil_div_i64(tcy1 - yob * s_off, s_denom);
            let sbw = (tbx1 - tbx0).max(0) as usize;
            let sbh = (tby1 - tby0).max(0) as usize;

            let ppx_sb = if r == 0 { ppx } else { ppx.saturating_sub(1) };
            let ppy_sb = if r == 0 { ppy } else { ppy.saturating_sub(1) };
            let xcb_exp = coding.cblk_w_exp.min(ppx_sb);
            let ycb_exp = coding.cblk_h_exp.min(ppy_sb);
            let cb_nom_w = 1i64 << xcb_exp;
            let cb_nom_h = 1i64 << ycb_exp;

            let mut cblks = Vec::new();
            let mut precincts = Vec::with_capacity(num_prec_x * num_prec_y);

            let pw_sb = 1i64 << ppx_sb;
            let ph_sb = 1i64 << ppy_sb;

            for py in 0..num_prec_y {
                let p_sb_y0 = (py0 + py as i64) * ph_sb;
                let p_sb_y1 = p_sb_y0 + ph_sb;
                let iy0 = p_sb_y0.max(tby0);
                let iy1 = p_sb_y1.min(tby1);

                for px in 0..num_prec_x {
                    let p_sb_x0 = (px0 + px as i64) * pw_sb;
                    let p_sb_x1 = p_sb_x0 + pw_sb;
                    let ix0 = p_sb_x0.max(tbx0);
                    let ix1 = p_sb_x1.min(tbx1);

                    if ix0 >= ix1 || iy0 >= iy1 {
                        precincts.push(SubbandPrecinct {
                            incl_tree: TagTree::new(1, 1),
                            zbp_tree: TagTree::new(1, 1),
                            cblk_indices: Vec::new(),
                            cb_w: 0,
                            cb_h: 0,
                        });
                        continue;
                    }

                    let cbx0 = ix0.div_euclid(cb_nom_w);
                    let cbx1 = ceil_div_i64(ix1, cb_nom_w);
                    let cby0 = iy0.div_euclid(cb_nom_h);
                    let cby1 = ceil_div_i64(iy1, cb_nom_h);
                    let n_cbx = (cbx1 - cbx0).max(0) as usize;
                    let n_cby = (cby1 - cby0).max(0) as usize;

                    let mut indices = Vec::with_capacity(n_cbx * n_cby);
                    for cby in cby0..cby1 {
                        let by0 = (cby * cb_nom_h).max(iy0);
                        let by1 = ((cby + 1) * cb_nom_h).min(iy1);
                        for cbx in cbx0..cbx1 {
                            let bx0 = (cbx * cb_nom_w).max(ix0);
                            let bx1 = ((cbx + 1) * cb_nom_w).min(ix1);
                            let idx = cblks.len();
                            cblks.push(CodeBlock::new(
                                (bx0 - tbx0) as usize,
                                (by0 - tby0) as usize,
                                (bx1 - bx0) as usize,
                                (by1 - by0) as usize,
                            ));
                            indices.push(idx);
                        }
                    }

                    precincts.push(SubbandPrecinct {
                        incl_tree: TagTree::new(n_cbx, n_cby),
                        zbp_tree: TagTree::new(n_cbx, n_cby),
                        cblk_indices: indices,
                        cb_w: n_cbx,
                        cb_h: n_cby,
                    });
                }
            }

            subbands.push(SubbandState {
                kind,
                sb_idx: sb_counter,
                res: r,
                w: sbw,
                h: sbh,
                cblks,
                precincts,
            });
            sb_counter += 1;
        }

        resolutions.push(ResState {
            trx0: trx0 as usize,
            try0: try0 as usize,
            w: rw,
            h: rh,
            ppx,
            ppy,
            px0,
            py0,
            num_prec_x,
            num_prec_y,
            subbands,
        });
    }

    TileCompState { resolutions }
}

/// Generate packet iteration sequence `(layer, res, comp, prec_idx)` for one progression range.
#[allow(clippy::too_many_arguments)]
fn emit_progression_packets(
    order: u8,
    rs: u8,
    re: u8,
    cs: usize,
    ce: usize,
    ly_start: u16,
    ly_end: u16,
    tx0: u32,
    ty0: u32,
    tx1: u32,
    ty1: u32,
    comps: &[CompSiz],
    tc_states: &[TileCompState],
    seen: &mut HashSet<(u16, u8, u16, u32)>,
    out: &mut Vec<(u16, u8, usize, usize)>,
    max_packets: usize,
    visit_budget: &mut usize,
) {
    let cs = cs.min(tc_states.len());
    let ce = ce.min(tc_states.len());
    if cs >= ce || rs >= re || ly_start >= ly_end || out.len() >= max_packets || *visit_budget == 0
    {
        return;
    }
    let max_res = tc_states[cs..ce]
        .iter()
        .map(|tc| tc.resolutions.len() as u8)
        .max()
        .unwrap_or(0)
        .min(re);

    let mut push_pkt = |l: u16, r: u8, c: usize, p: usize| -> bool {
        if *visit_budget == 0 || out.len() >= max_packets {
            return false;
        }
        *visit_budget -= 1;
        if seen.insert((l, r, c as u16, p as u32)) {
            out.push((l, r, c, p));
            if out.len() >= max_packets {
                return false;
            }
        }
        *visit_budget > 0
    };

    match order {
        0 => {
            // LRCP
            for l in ly_start..ly_end {
                for r in rs..max_res {
                    for (c, tc) in tc_states.iter().enumerate().take(ce).skip(cs) {
                        if let Some(res) = tc.resolutions.get(r as usize) {
                            for p in 0..(res.num_prec_x * res.num_prec_y) {
                                if !push_pkt(l, r, c, p) {
                                    return;
                                }
                            }
                        }
                    }
                }
            }
        }
        1 => {
            // RLCP
            for r in rs..max_res {
                for l in ly_start..ly_end {
                    for (c, tc) in tc_states.iter().enumerate().take(ce).skip(cs) {
                        if let Some(res) = tc.resolutions.get(r as usize) {
                            for p in 0..(res.num_prec_x * res.num_prec_y) {
                                if !push_pkt(l, r, c, p) {
                                    return;
                                }
                            }
                        }
                    }
                }
            }
        }
        2 => {
            // RPCL (T.800 B.12.1.3)
            for r in rs..max_res {
                let mut x_step = u64::MAX;
                let mut y_step = u64::MAX;
                for c in cs..ce {
                    if let Some(res) = tc_states[c].resolutions.get(r as usize) {
                        let nl = tc_states[c].resolutions.len() as u8 - 1;
                        let sh = (nl - r) as u32;
                        let sx = (comps[c].xrsiz as u64) << (sh + res.ppx as u32);
                        let sy = (comps[c].yrsiz as u64) << (sh + res.ppy as u32);
                        x_step = x_step.min(sx.max(1));
                        y_step = y_step.min(sy.max(1));
                    }
                }
                if x_step == u64::MAX || y_step == u64::MAX {
                    continue;
                }
                let mut y = ty0 as u64;
                while y < ty1 as u64 {
                    let mut x = tx0 as u64;
                    while x < tx1 as u64 {
                        for c in cs..ce {
                            let Some(res) = tc_states[c].resolutions.get(r as usize) else {
                                continue;
                            };
                            if res.num_prec_x == 0 || res.num_prec_y == 0 {
                                continue;
                            }
                            let nl = tc_states[c].resolutions.len() as u8 - 1;
                            let sh = (nl - r) as u32;
                            let sx = (comps[c].xrsiz as u64) << (sh + res.ppx as u32);
                            let sy = (comps[c].yrsiz as u64) << (sh + res.ppy as u32);
                            let y_hit = y.is_multiple_of(sy)
                                || (y == ty0 as u64
                                    && !(res.try0 as u64).is_multiple_of(1u64 << res.ppy));
                            let x_hit = x.is_multiple_of(sx)
                                || (x == tx0 as u64
                                    && !(res.trx0 as u64).is_multiple_of(1u64 << res.ppx));
                            if x_hit && y_hit {
                                let px = (x / sx) as i64 - res.px0;
                                let py = (y / sy) as i64 - res.py0;
                                if px >= 0
                                    && py >= 0
                                    && (px as usize) < res.num_prec_x
                                    && (py as usize) < res.num_prec_y
                                {
                                    let p = (py as usize) * res.num_prec_x + (px as usize);
                                    for l in ly_start..ly_end {
                                        if !push_pkt(l, r, c, p) {
                                            return;
                                        }
                                    }
                                }
                            }
                        }
                        // Advance x to next multiple of `x_step`
                        x = (x / x_step + 1) * x_step;
                    }
                    y = (y / y_step + 1) * y_step;
                }
            }
        }
        3 => {
            // PCRL (T.800 B.12.1.4)
            let mut x_step = u64::MAX;
            let mut y_step = u64::MAX;
            for c in cs..ce {
                let nl = tc_states[c].resolutions.len() as u8 - 1;
                for r in rs..max_res {
                    if let Some(res) = tc_states[c].resolutions.get(r as usize) {
                        let sh = (nl - r) as u32;
                        let sx = (comps[c].xrsiz as u64) << (sh + res.ppx as u32);
                        let sy = (comps[c].yrsiz as u64) << (sh + res.ppy as u32);
                        x_step = x_step.min(sx.max(1));
                        y_step = y_step.min(sy.max(1));
                    }
                }
            }
            if x_step == u64::MAX || y_step == u64::MAX {
                return;
            }
            let mut y = ty0 as u64;
            while y < ty1 as u64 {
                let mut x = tx0 as u64;
                while x < tx1 as u64 {
                    for c in cs..ce {
                        let nl = tc_states[c].resolutions.len() as u8 - 1;
                        for r in rs..max_res {
                            let Some(res) = tc_states[c].resolutions.get(r as usize) else {
                                continue;
                            };
                            if res.num_prec_x == 0 || res.num_prec_y == 0 {
                                continue;
                            }
                            let sh = (nl - r) as u32;
                            let sx = (comps[c].xrsiz as u64) << (sh + res.ppx as u32);
                            let sy = (comps[c].yrsiz as u64) << (sh + res.ppy as u32);
                            let y_hit = y.is_multiple_of(sy)
                                || (y == ty0 as u64
                                    && !(res.try0 as u64).is_multiple_of(1u64 << res.ppy));
                            let x_hit = x.is_multiple_of(sx)
                                || (x == tx0 as u64
                                    && !(res.trx0 as u64).is_multiple_of(1u64 << res.ppx));
                            if x_hit && y_hit {
                                let px = (x / sx) as i64 - res.px0;
                                let py = (y / sy) as i64 - res.py0;
                                if px >= 0
                                    && py >= 0
                                    && (px as usize) < res.num_prec_x
                                    && (py as usize) < res.num_prec_y
                                {
                                    let p = (py as usize) * res.num_prec_x + (px as usize);
                                    for l in ly_start..ly_end {
                                        if !push_pkt(l, r, c, p) {
                                            return;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    x = (x / x_step + 1) * x_step;
                }
                y = (y / y_step + 1) * y_step;
            }
        }
        _ => {
            // CPRL (T.800 B.12.1.5)
            for c in cs..ce {
                let nl = tc_states[c].resolutions.len() as u8 - 1;
                let mut x_step = u64::MAX;
                let mut y_step = u64::MAX;
                for r in rs..max_res {
                    if let Some(res) = tc_states[c].resolutions.get(r as usize) {
                        let sh = (nl - r) as u32;
                        let sx = (comps[c].xrsiz as u64) << (sh + res.ppx as u32);
                        let sy = (comps[c].yrsiz as u64) << (sh + res.ppy as u32);
                        x_step = x_step.min(sx.max(1));
                        y_step = y_step.min(sy.max(1));
                    }
                }
                if x_step == u64::MAX || y_step == u64::MAX {
                    continue;
                }
                let mut y = ty0 as u64;
                while y < ty1 as u64 {
                    let mut x = tx0 as u64;
                    while x < tx1 as u64 {
                        for r in rs..max_res {
                            let Some(res) = tc_states[c].resolutions.get(r as usize) else {
                                continue;
                            };
                            if res.num_prec_x == 0 || res.num_prec_y == 0 {
                                continue;
                            }
                            let sh = (nl - r) as u32;
                            let sx = (comps[c].xrsiz as u64) << (sh + res.ppx as u32);
                            let sy = (comps[c].yrsiz as u64) << (sh + res.ppy as u32);
                            let y_hit = y.is_multiple_of(sy)
                                || (y == ty0 as u64
                                    && !(res.try0 as u64).is_multiple_of(1u64 << res.ppy));
                            let x_hit = x.is_multiple_of(sx)
                                || (x == tx0 as u64
                                    && !(res.trx0 as u64).is_multiple_of(1u64 << res.ppx));
                            if x_hit && y_hit {
                                let px = (x / sx) as i64 - res.px0;
                                let py = (y / sy) as i64 - res.py0;
                                if px >= 0
                                    && py >= 0
                                    && (px as usize) < res.num_prec_x
                                    && (py as usize) < res.num_prec_y
                                {
                                    let p = (py as usize) * res.num_prec_x + (px as usize);
                                    for l in ly_start..ly_end {
                                        if !push_pkt(l, r, c, p) {
                                            return;
                                        }
                                    }
                                }
                            }
                        }
                        x = (x / x_step + 1) * x_step;
                    }
                    y = (y / y_step + 1) * y_step;
                }
            }
        }
    }
}

/// Decoded single tile-component samples (at resolution `NL - reduce_levels`).
struct DecodedTileComp {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    /// Sample values stored as `f32` (exact integers for 5/3 up to 24-bit, float for 9/7),
    /// already inverse-RCT/ICT and inverse-DC-level-shifted.
    samples: Vec<f32>,
}

/// Decode one complete tile (all components) up to resolution `NL - reduce_levels`.
fn decode_tile(
    tile_idx: usize,
    siz: &SizHeader,
    tile: &TileData<'_>,
    reduce_levels: u8,
) -> Result<Vec<DecodedTileComp>> {
    let tx = tile_idx % siz.n_tiles_x;
    let ty = tile_idx / siz.n_tiles_x;
    let tx0 = (siz.xtosiz + (tx as u32) * siz.xtsiz).max(siz.xosiz);
    let ty0 = (siz.ytosiz + (ty as u32) * siz.ytsiz).max(siz.yosiz);
    let tx1 = (siz.xtosiz + (tx as u32 + 1) * siz.xtsiz).min(siz.xsiz);
    let ty1 = (siz.ytosiz + (ty as u32 + 1) * siz.ytsiz).min(siz.ysiz);

    let n_comps = siz.comps.len();
    let mut tc_states: Vec<TileCompState> = (0..n_comps)
        .map(|c| {
            build_tile_comp_state(
                tx0,
                ty0,
                tx1,
                ty1,
                &siz.comps[c],
                &tile.params.comp_coding[c],
            )
        })
        .collect();

    // Concatenate tile-part data payloads.
    let total_data_len: usize = tile.parts.iter().map(|p| p.len()).sum();
    let mut tile_data = Vec::with_capacity(total_data_len);
    for part in &tile.parts {
        tile_data.extend_from_slice(part);
    }

    // Determine packet header source: PPT > PPM > inline in tile_data.
    let external_hdr: Option<&[u8]> = if !tile.ppt_bytes.is_empty() {
        Some(&tile.ppt_bytes)
    } else if !tile.ppm_bytes.is_empty() {
        Some(&tile.ppm_bytes)
    } else {
        None
    };

    // Cap packet enumeration by the maximum number of packets that could possibly be
    // encoded in the available header/tile bitstream (`>= 1` bit per packet, plus overhead).
    let avail_hdr_bytes = external_hdr.map_or(tile_data.len(), <[u8]>::len);
    let max_packets = avail_hdr_bytes
        .saturating_mul(8)
        .saturating_add(64)
        .min(1_000_000);

    // Build ordered packet list using `POC` (if present) or default `COD` progression order,
    // stopping early once `max_packets` or an excessive duplicate scan budget is reached.
    let mut packets = Vec::new();
    let mut seen: HashSet<(u16, u8, u16, u32)> = HashSet::new();
    let mut visit_budget = max_packets.saturating_mul(4).max(16_384);
    if !tile.params.pocs.is_empty() {
        for poc in &tile.params.pocs {
            if packets.len() >= max_packets || visit_budget == 0 {
                break;
            }
            emit_progression_packets(
                poc.order,
                poc.rs,
                poc.re,
                poc.cs as usize,
                poc.ce as usize,
                0,
                poc.lye.min(tile.params.num_layers),
                tx0,
                ty0,
                tx1,
                ty1,
                &siz.comps,
                &tc_states,
                &mut seen,
                &mut packets,
                max_packets,
                &mut visit_budget,
            );
        }
    } else {
        let max_res = tc_states
            .iter()
            .map(|tc| tc.resolutions.len() as u8)
            .max()
            .unwrap_or(1);
        emit_progression_packets(
            tile.params.progression_order,
            0,
            max_res,
            0,
            n_comps,
            0,
            tile.params.num_layers,
            tx0,
            ty0,
            tx1,
            ty1,
            &siz.comps,
            &tc_states,
            &mut seen,
            &mut packets,
            max_packets,
            &mut visit_budget,
        );
    }

    // Parse all Tier-2 packets.
    let mut data_br = PacketBitReader::new(&tile_data);
    let mut ext_hdr_br = external_hdr.map(PacketBitReader::new);

    for (layer, res_lvl, comp_idx, prec_idx) in packets {
        let hdr_br = ext_hdr_br.as_mut().unwrap_or(&mut data_br);
        if hdr_br.remaining() == 0 {
            break;
        }
        // Optional SOP (`FF 91 00 04 Nsop`)
        if data_br.peek_two_bytes() == Some([0xFF, 0x91]) {
            data_br.skip_bytes(6);
        }
        if let Some(ref mut ebr) = ext_hdr_br
            && ebr.peek_two_bytes() == Some([0xFF, 0x91])
        {
            ebr.skip_bytes(6);
        }

        let hdr_br = ext_hdr_br.as_mut().unwrap_or(&mut data_br);
        let Ok(non_empty) = hdr_br.read_bit() else {
            break;
        };
        if non_empty == 0 {
            hdr_br.align_byte();
            if hdr_br.peek_two_bytes() == Some([0xFF, 0x92]) {
                hdr_br.skip_bytes(2);
            }
            continue;
        }

        let coding = &tile.params.comp_coding[comp_idx];
        let max_needed_res = coding.num_decomp.saturating_sub(reduce_levels);
        let keep_cblk_data = res_lvl <= max_needed_res;
        let cblk_style = coding.cblk_style;

        let res_state = &mut tc_states[comp_idx].resolutions[res_lvl as usize];
        // Collect packet body read descriptors from packet header,
        // then read payload bytes sequentially from `data_br` after header alignment!
        type BodySegSpec = (usize, u32, bool);
        let mut body_reads: Vec<(usize, usize, Vec<BodySegSpec>)> = Vec::new();

        for (sb_local, sb) in res_state.subbands.iter_mut().enumerate() {
            if prec_idx >= sb.precincts.len() {
                continue;
            }
            let prec = &mut sb.precincts[prec_idx];
            if prec.cb_w == 0 || prec.cb_h == 0 {
                continue;
            }

            for cby in 0..prec.cb_h {
                for cbx in 0..prec.cb_w {
                    let cb_idx = prec.cblk_indices[cby * prec.cb_w + cbx];
                    let cb = &mut sb.cblks[cb_idx];

                    let included_now = if !cb.included {
                        let first_l = prec.incl_tree.decode(hdr_br, cbx, cby, layer as u32 + 1)?;
                        if first_l.is_some() {
                            cb.included = true;
                            // Decode zero bit-planes from zbp_tree (`threshold = u32::MAX`)
                            let zbp = prec.zbp_tree.decode(hdr_br, cbx, cby, 64)?.unwrap_or(0);
                            cb.zero_bitplanes = zbp;
                            true
                        } else {
                            false
                        }
                    } else {
                        hdr_br.read_bit()? == 1
                    };

                    if !included_now {
                        continue;
                    }

                    let new_passes = read_num_passes(hdr_br)?;
                    while hdr_br.read_bit()? == 1 {
                        cb.lblock = cb.lblock.saturating_add(1);
                    }

                    // Split `new_passes` into terminated segments according to `cblk_style`.
                    let mut seg_specs = Vec::new();
                    let start_p = cb.total_passes;
                    let end_p = start_p + new_passes;
                    let mut seg_start = start_p;
                    for p in start_p..end_p {
                        let terminates =
                            CodeBlock::pass_terminates(p, cblk_style) || (p + 1 == end_p);
                        if terminates {
                            let seg_passes = p + 1 - seg_start;
                            let nbits = cb.lblock + floor_log2_u32(seg_passes);
                            let seg_len = hdr_br.read_bits(nbits.min(31))? as usize;
                            let is_raw = CodeBlock::pass_is_raw(seg_start, cblk_style);
                            seg_specs.push((seg_len, seg_passes, is_raw));
                            seg_start = p + 1;
                        }
                    }
                    cb.total_passes = end_p;
                    body_reads.push((sb_local, cb_idx, seg_specs));
                }
            }
        }

        // End of packet header: byte-align and skip optional EPH (`FF 92`).
        hdr_br.align_byte();
        if hdr_br.peek_two_bytes() == Some([0xFF, 0x92]) {
            hdr_br.skip_bytes(2);
        }

        // Read packet body bytes into code-block segments (skipping storage if above `max_needed_res`).
        for (sb_local, cb_idx, seg_specs) in body_reads {
            let cb = &mut res_state.subbands[sb_local].cblks[cb_idx];
            let prev_passes = cb.total_passes - seg_specs.iter().map(|s| s.1).sum::<u32>();
            let mut cur_pass = prev_passes;
            for (seg_len, seg_passes, is_raw) in seg_specs {
                let bytes = data_br.take_bytes(seg_len);
                if keep_cblk_data {
                    // Check if previous segment was NOT terminated (continue appending to it!).
                    let prev_terminated =
                        cur_pass == 0 || CodeBlock::pass_terminates(cur_pass - 1, cblk_style);
                    if !prev_terminated
                        && let Some(last) = cb.segments.last_mut()
                        && last.is_raw == is_raw
                    {
                        last.data.extend_from_slice(bytes);
                        last.passes += seg_passes;
                    } else {
                        cb.segments.push(CblkSegment {
                            data: bytes.to_vec(),
                            passes: seg_passes,
                            is_raw,
                        });
                    }
                }
                cur_pass += seg_passes;
            }
        }
    }

    // Tier-1 EBCOT decoding + Dequantization + 2D IDWT per component (parallel across components
    // AND code-blocks on `p_core_pool`, discarding per-code-block scratch immediately!).
    let decode_one_comp = |c: usize| -> Result<DecodedTileComp> {
        let tc = &tc_states[c];
        let comp = &siz.comps[c];
        let coding = &tile.params.comp_coding[c];
        let quant = &tile.params.comp_quant[c];
        let roi_shift = tile.params.roi_shift[c];
        let nl = coding.num_decomp;
        let target_res = nl.saturating_sub(reduce_levels);

        if coding.reversible_53 {
            let decode_sb_53 = |sb: &SubbandState| -> Result<Vec<i32>> {
                let mut out = vec![0i32; sb.w * sb.h];
                if sb.w == 0 || sb.h == 0 {
                    return Ok(out);
                }
                let (exp_b, _) = quant.subband_exp_mant(sb.sb_idx, nl, sb.res);
                let mb = (quant.guard_bits as u32 + exp_b as u32)
                    .saturating_sub(1)
                    .max(1);
                let shift_to_lsb = 61u32.saturating_sub(mb);
                let roi_thresh: u64 = if shift_to_lsb < 64 {
                    1u64 << shift_to_lsb
                } else {
                    0
                };

                #[cfg(not(target_arch = "wasm32"))]
                let decoded_cbs: Vec<Result<Vec<i32>>> = if sb.cblks.len() >= 4 {
                    use rayon::prelude::*;
                    sb.cblks
                        .par_iter()
                        .map(|cb| {
                            decode_codeblock_53(
                                cb,
                                sb.kind,
                                coding.cblk_style,
                                shift_to_lsb,
                                roi_shift,
                                roi_thresh,
                            )
                        })
                        .collect()
                } else {
                    sb.cblks
                        .iter()
                        .map(|cb| {
                            decode_codeblock_53(
                                cb,
                                sb.kind,
                                coding.cblk_style,
                                shift_to_lsb,
                                roi_shift,
                                roi_thresh,
                            )
                        })
                        .collect()
                };
                #[cfg(target_arch = "wasm32")]
                let decoded_cbs: Vec<Result<Vec<i32>>> = sb
                    .cblks
                    .iter()
                    .map(|cb| {
                        decode_codeblock_53(
                            cb,
                            sb.kind,
                            coding.cblk_style,
                            shift_to_lsb,
                            roi_shift,
                            roi_thresh,
                        )
                    })
                    .collect();

                for (cb, dec_res) in sb.cblks.iter().zip(decoded_cbs) {
                    let dec = dec_res?;
                    for y in 0..cb.h {
                        let dst_off = (cb.y0 + y) * sb.w + cb.x0;
                        let src_off = y * cb.w;
                        out[dst_off..dst_off + cb.w].copy_from_slice(&dec[src_off..src_off + cb.w]);
                    }
                }
                Ok(out)
            };

            let mut cur_ll = decode_sb_53(&tc.resolutions[0].subbands[0])?;
            let mut cur_w = tc.resolutions[0].w;
            let mut cur_h = tc.resolutions[0].h;

            for r in 1..=target_res {
                let res = &tc.resolutions[r as usize];
                let hl_sb = &res.subbands[0];
                let lh_sb = &res.subbands[1];
                let hh_sb = &res.subbands[2];
                let hl = decode_sb_53(hl_sb)?;
                let lh = decode_sb_53(lh_sb)?;
                let hh = decode_sb_53(hh_sb)?;
                cur_ll = idwt_2d_53(
                    &cur_ll, cur_w, cur_h, &hl, hl_sb.w, &lh, lh_sb.h, &hh, res.trx0, res.try0,
                    res.w, res.h,
                );
                cur_w = res.w;
                cur_h = res.h;
            }

            let target = &tc.resolutions[target_res as usize];
            Ok(DecodedTileComp {
                x0: target.trx0,
                y0: target.try0,
                w: target.w,
                h: target.h,
                samples: cur_ll.into_iter().map(|v| v as f32).collect(),
            })
        } else {
            let decode_sb_97 = |sb: &SubbandState| -> Result<Vec<f32>> {
                let mut out = vec![0.0f32; sb.w * sb.h];
                if sb.w == 0 || sb.h == 0 {
                    return Ok(out);
                }
                let (exp_b, mant_b) = quant.subband_exp_mant(sb.sb_idx, nl, sb.res);
                let mb = (quant.guard_bits as u32 + exp_b as u32)
                    .saturating_sub(1)
                    .max(1);
                let rb = comp.depth as i32 + sb.kind.log2_gain() as i32;
                let delta_b = 2.0f64.powi(rb - exp_b as i32) * (1.0 + (mant_b as f64) / 2048.0);
                let scale = delta_b * 2.0f64.powi(mb as i32 - 61);
                let shift_to_lsb = 61u32.saturating_sub(mb);
                let roi_thresh: u64 = if shift_to_lsb < 64 {
                    1u64 << shift_to_lsb
                } else {
                    0
                };

                #[cfg(not(target_arch = "wasm32"))]
                let decoded_cbs: Vec<Result<Vec<f32>>> = if sb.cblks.len() >= 4 {
                    use rayon::prelude::*;
                    sb.cblks
                        .par_iter()
                        .map(|cb| {
                            decode_codeblock_97(
                                cb,
                                sb.kind,
                                coding.cblk_style,
                                mb,
                                scale,
                                roi_shift,
                                roi_thresh,
                            )
                        })
                        .collect()
                } else {
                    sb.cblks
                        .iter()
                        .map(|cb| {
                            decode_codeblock_97(
                                cb,
                                sb.kind,
                                coding.cblk_style,
                                mb,
                                scale,
                                roi_shift,
                                roi_thresh,
                            )
                        })
                        .collect()
                };
                #[cfg(target_arch = "wasm32")]
                let decoded_cbs: Vec<Result<Vec<f32>>> = sb
                    .cblks
                    .iter()
                    .map(|cb| {
                        decode_codeblock_97(
                            cb,
                            sb.kind,
                            coding.cblk_style,
                            mb,
                            scale,
                            roi_shift,
                            roi_thresh,
                        )
                    })
                    .collect();

                for (cb, dec_res) in sb.cblks.iter().zip(decoded_cbs) {
                    let dec = dec_res?;
                    for y in 0..cb.h {
                        let dst_off = (cb.y0 + y) * sb.w + cb.x0;
                        let src_off = y * cb.w;
                        out[dst_off..dst_off + cb.w].copy_from_slice(&dec[src_off..src_off + cb.w]);
                    }
                }
                Ok(out)
            };

            let mut cur_ll = decode_sb_97(&tc.resolutions[0].subbands[0])?;
            let mut cur_w = tc.resolutions[0].w;
            let mut cur_h = tc.resolutions[0].h;

            for r in 1..=target_res {
                let res = &tc.resolutions[r as usize];
                let hl_sb = &res.subbands[0];
                let lh_sb = &res.subbands[1];
                let hh_sb = &res.subbands[2];
                let hl = decode_sb_97(hl_sb)?;
                let lh = decode_sb_97(lh_sb)?;
                let hh = decode_sb_97(hh_sb)?;
                cur_ll = idwt_2d_97(
                    &cur_ll, cur_w, cur_h, &hl, hl_sb.w, &lh, lh_sb.h, &hh, res.trx0, res.try0,
                    res.w, res.h,
                );
                cur_w = res.w;
                cur_h = res.h;
            }

            let target = &tc.resolutions[target_res as usize];
            Ok(DecodedTileComp {
                x0: target.trx0,
                y0: target.try0,
                w: target.w,
                h: target.h,
                samples: cur_ll,
            })
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    let comp_results_res: Vec<Result<DecodedTileComp>> = if n_comps >= 2 {
        pedefeitor_core::pools::install_p_cores(|| {
            use rayon::prelude::*;
            (0..n_comps).into_par_iter().map(decode_one_comp).collect()
        })
    } else {
        pedefeitor_core::pools::install_p_cores(|| (0..n_comps).map(decode_one_comp).collect())
    };
    #[cfg(target_arch = "wasm32")]
    let comp_results_res: Vec<Result<DecodedTileComp>> =
        (0..n_comps).map(decode_one_comp).collect();

    let mut comp_results = Vec::with_capacity(n_comps);
    for r in comp_results_res {
        comp_results.push(r?);
    }

    // Apply Multi-Component Transform (Inverse RCT / Inverse ICT) when `MCT == 1` and >= 3 components
    // share identical dimensions (T.800 Annex G.2 / G.3).
    if tile.params.mct
        && n_comps >= 3
        && comp_results[0].w == comp_results[1].w
        && comp_results[0].w == comp_results[2].w
        && comp_results[0].h == comp_results[1].h
        && comp_results[0].h == comp_results[2].h
    {
        let len = comp_results[0].samples.len();
        let (s0, rest) = comp_results.split_at_mut(1);
        let (s1, s2_slice) = rest.split_at_mut(1);
        let c0 = &mut s0[0].samples;
        let c1 = &mut s1[0].samples;
        let c2 = &mut s2_slice[0].samples;

        if tile.params.comp_coding[0].reversible_53 {
            // Inverse RCT (Equations G-6, G-7, G-8)
            for i in 0..len {
                let y0 = c0[i] as i32;
                let y1 = c1[i] as i32;
                let y2 = c2[i] as i32;
                let g = y0 - ((y2 + y1) >> 2);
                let r = y2 + g;
                let b = y1 + g;
                c0[i] = r as f32;
                c1[i] = g as f32;
                c2[i] = b as f32;
            }
        } else {
            // Inverse ICT (Equations G-12, G-13, G-14)
            for i in 0..len {
                let y0 = c0[i];
                let cb = c1[i];
                let cr = c2[i];
                c0[i] = y0 + 1.402 * cr;
                c1[i] = y0 - 0.34413 * cb - 0.71414 * cr;
                c2[i] = y0 + 1.772 * cb;
            }
        }
    }

    // Inverse DC Level Shift for unsigned components (T.800 Annex G.1.2)
    for (c, tc_out) in comp_results.iter_mut().enumerate() {
        let comp = &siz.comps[c];
        if !comp.signed {
            let offset = (1i32 << (comp.depth - 1)) as f32;
            for v in &mut tc_out.samples {
                *v += offset;
            }
        }
    }

    Ok(comp_results)
}

// ============================================================================
// 7. Full-Image Assembly, Color Conversion, Palette, Channel Mapping & Entrypoint
// ============================================================================

#[inline]
fn scale_sample_to_u8(val: f32, depth: u8, signed: bool) -> u8 {
    if signed {
        let half = (1i64 << (depth - 1)) as f32;
        let max_v = ((1i64 << depth) - 1) as f32;
        let shifted = (val + half).clamp(0.0, max_v);
        if depth == 8 {
            shifted.round() as u8
        } else {
            ((shifted * 255.0 / max_v) + 0.5).clamp(0.0, 255.0) as u8
        }
    } else {
        let max_v = ((1i64 << depth) - 1) as f32;
        let clamped = val.clamp(0.0, max_v);
        if depth == 8 {
            clamped.round() as u8
        } else if depth > 8 {
            // Exact bit-shift scaling matching OpenJPEG/ISO 15444-1
            let shift = (depth - 8) as u32;
            let rounded = (clamped.round() as i64).clamp(0, (1i64 << depth) - 1);
            ((rounded + (1i64 << (shift - 1))) >> shift).clamp(0, 255) as u8
        } else {
            ((clamped * 255.0 / max_v) + 0.5).clamp(0.0, 255.0) as u8
        }
    }
}

fn convert_sycc_to_srgb(ch0: &mut [u8], ch1: &mut [u8], ch2: &mut [u8]) {
    for i in 0..ch0.len() {
        let y = ch0[i] as f32;
        let cb = ch1[i] as f32 - 128.0;
        let cr = ch2[i] as f32 - 128.0;
        let r = (y + 1.402 * cr).round().clamp(0.0, 255.0) as u8;
        let g = (y - 0.344136 * cb - 0.714136 * cr)
            .round()
            .clamp(0.0, 255.0) as u8;
        let b = (y + 1.772 * cb).round().clamp(0.0, 255.0) as u8;
        ch0[i] = r;
        ch1[i] = g;
        ch2[i] = b;
    }
}

fn convert_cielab_to_srgb(ch0: &mut [u8], ch1: &mut [u8], ch2: &mut [u8]) {
    for i in 0..ch0.len() {
        let l = (ch0[i] as f32) * (100.0 / 255.0);
        let a = (ch1[i] as f32) - 128.0;
        let b = (ch2[i] as f32) - 128.0;
        let fy = (l + 16.0) / 116.0;
        let fx = a / 500.0 + fy;
        let fz = fy - b / 200.0;
        let inv_f = |t: f32| {
            let t3 = t * t * t;
            if t3 > 0.008856 {
                t3
            } else {
                (t - 16.0 / 116.0) / 7.787
            }
        };
        let x = 0.95047 * inv_f(fx);
        let y = 1.00000 * inv_f(fy);
        let z = 1.08883 * inv_f(fz);
        let lin_r = 3.2406 * x - 1.5372 * y - 0.4986 * z;
        let lin_g = -0.9689 * x + 1.8758 * y + 0.0415 * z;
        let lin_b = 0.0557 * x - 0.2040 * y + 1.0570 * z;
        let gamma = |c: f32| {
            let c = c.clamp(0.0, 1.0);
            let s = if c <= 0.0031308 {
                12.92 * c
            } else {
                1.055 * c.powf(1.0 / 2.4) - 0.055
            };
            (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
        };
        ch0[i] = gamma(lin_r);
        ch1[i] = gamma(lin_g);
        ch2[i] = gamma(lin_b);
    }
}

/// Apply an embedded JP2 ICC profile via `moxcms`, preserving 1-channel Grayscale for Gray ICC
/// profiles and converting multi-channel ICC profiles to sRGB (3 channels).
fn apply_jp2_icc(icc_bytes: &[u8], color_planes: &[Vec<u8>]) -> Option<(u8, Vec<u8>)> {
    let src_profile = moxcms::ColorProfile::new_from_slice(icc_bytes).ok()?;
    let dst_profile = moxcms::ColorProfile::new_srgb();
    let n_pix = color_planes.first()?.len();
    let n_ch = color_planes.len();
    let src_layout = match n_ch {
        1 => moxcms::Layout::Gray,
        3 => moxcms::Layout::Rgb,
        4 => moxcms::Layout::Rgba, // CMYK 4-channel packed
        _ => return None,
    };
    let mut src_interleaved = vec![0u8; n_pix * n_ch];
    for i in 0..n_pix {
        for c in 0..n_ch {
            src_interleaved[i * n_ch + c] = color_planes[c][i];
        }
    }
    let transform = src_profile
        .create_transform_8bit(
            src_layout,
            &dst_profile,
            moxcms::Layout::Rgb,
            moxcms::TransformOptions::default(),
        )
        .ok()?;
    let mut dst_rgb = vec![0u8; n_pix * 3];
    transform.transform(&src_interleaved, &mut dst_rgb).ok()?;
    if n_ch == 1 {
        // Grayscale ICC -> keep 1-channel tone-mapped luminance!
        let gray: Vec<u8> = dst_rgb
            .as_chunks::<3>()
            .0
            .iter()
            .map(|rgb| rgb[0])
            .collect();
        Some((1, gray))
    } else {
        Some((3, dst_rgb))
    }
}

/// Pure-Rust resolution-aware & parallel `JPXDecode` entrypoint.
pub fn decode_jpx_with_options(
    input: &[u8],
    resolve_palette_indices: bool,
    target_resolution: Option<(u32, u32)>,
    max_bytes: usize,
) -> Result<DecodedJpx> {
    let (meta, cs) = unwrap_jp2_container(input)?;
    let parsed = parse_codestream(cs)?;
    let siz = &parsed.siz;

    // Output sample grid uses the finest component sampling pitch (`min_xrsiz`, `min_yrsiz`),
    // matching ISO 15444-1 component grid semantics when all components share a subsampling factor.
    let min_xrsiz = siz.comps.iter().map(|c| c.xrsiz).min().unwrap_or(1).max(1);
    let min_yrsiz = siz.comps.iter().map(|c| c.yrsiz).min().unwrap_or(1).max(1);
    let base_x0 = ceil_div_u32(siz.xosiz, min_xrsiz);
    let base_y0 = ceil_div_u32(siz.yosiz, min_yrsiz);
    let base_x1 = ceil_div_u32(siz.xsiz, min_xrsiz);
    let base_y1 = ceil_div_u32(siz.ysiz, min_yrsiz);
    let full_w = base_x1.saturating_sub(base_x0).max(1);
    let full_h = base_y1.saturating_sub(base_y0).max(1);

    // Compute how many DWT resolution levels can be skipped while still meeting `target_resolution`.
    let min_decomp = parsed
        .main_params
        .comp_coding
        .iter()
        .map(|cc| cc.num_decomp)
        .min()
        .unwrap_or(0);
    let reduce_levels: u8 = if let Some((req_w, req_h)) = target_resolution
        && req_w > 0
        && req_h > 0
        && min_decomp > 0
    {
        let rx = full_w / req_w.max(1);
        let ry = full_h / req_h.max(1);
        let ratio = rx.min(ry);
        if ratio >= 2 {
            (floor_log2_u32(ratio) as u8).min(min_decomp)
        } else {
            0
        }
    } else {
        0
    };

    // Reduced output grid dimensions.
    let scale_div = 1u32 << reduce_levels;
    let out_x0 = ceil_div_u32(base_x0, scale_div);
    let out_y0 = ceil_div_u32(base_y0, scale_div);
    let out_x1 = ceil_div_u32(base_x1, scale_div);
    let out_y1 = ceil_div_u32(base_y1, scale_div);
    let out_w = out_x1.saturating_sub(out_x0).max(1);
    let out_h = out_y1.saturating_sub(out_y0).max(1);

    let n_comps = siz.comps.len();
    let est_pixels = (out_w as usize).saturating_mul(out_h as usize);
    let est_bytes = est_pixels.saturating_mul(n_comps.max(3));
    if est_bytes > max_bytes {
        return Err(PdfError::LimitExceeded("max_stream_bytes"));
    }

    // Decode all tiles (parallel on `p_core_pool` when `>= 2` tiles).
    let n_tiles = parsed.tiles.len();
    #[cfg(not(target_arch = "wasm32"))]
    let decoded_tiles: Vec<Result<Vec<DecodedTileComp>>> = if n_tiles >= 2 {
        pedefeitor_core::pools::install_p_cores(|| {
            use rayon::prelude::*;
            (0..n_tiles)
                .into_par_iter()
                .map(|t| decode_tile(t, siz, &parsed.tiles[t], reduce_levels))
                .collect()
        })
    } else {
        (0..n_tiles)
            .map(|t| decode_tile(t, siz, &parsed.tiles[t], reduce_levels))
            .collect()
    };
    #[cfg(target_arch = "wasm32")]
    let decoded_tiles: Vec<Result<Vec<DecodedTileComp>>> = (0..n_tiles)
        .map(|t| decode_tile(t, siz, &parsed.tiles[t], reduce_levels))
        .collect();

    // Assemble per-component full planes (zero-copy direct move for single-tile images!).
    let comp_planes_f32: Vec<(usize, usize, usize, usize, Vec<f32>)> = if n_tiles == 1 {
        let mut iter = decoded_tiles.into_iter();
        let tile_comps = iter.next().unwrap()?;
        tile_comps
            .into_iter()
            .map(|tc| (tc.x0, tc.y0, tc.w, tc.h, tc.samples))
            .collect()
    } else {
        let mut planes: Vec<(usize, usize, usize, usize, Vec<f32>)> = (0..n_comps)
            .map(|c| {
                let csiz = &siz.comps[c];
                let cx0 = ceil_div_u32(ceil_div_u32(siz.xosiz, csiz.xrsiz), scale_div) as usize;
                let cy0 = ceil_div_u32(ceil_div_u32(siz.yosiz, csiz.yrsiz), scale_div) as usize;
                let cx1 = ceil_div_u32(ceil_div_u32(siz.xsiz, csiz.xrsiz), scale_div) as usize;
                let cy1 = ceil_div_u32(ceil_div_u32(siz.ysiz, csiz.yrsiz), scale_div) as usize;
                let cw = cx1.saturating_sub(cx0).max(1);
                let ch = cy1.saturating_sub(cy0).max(1);
                (cx0, cy0, cw, ch, vec![0.0f32; cw * ch])
            })
            .collect();

        for tile_res in decoded_tiles {
            let tile_comps = tile_res?;
            for (c, tc) in tile_comps.into_iter().enumerate() {
                let (cx0, cy0, cw, ch, ref mut plane) = planes[c];
                if tc.w == 0 || tc.h == 0 {
                    continue;
                }
                let dx = tc.x0.saturating_sub(cx0);
                let dy = tc.y0.saturating_sub(cy0);
                let copy_w = tc.w.min(cw.saturating_sub(dx));
                let copy_h = tc.h.min(ch.saturating_sub(dy));
                for r in 0..copy_h {
                    let src_off = r * tc.w;
                    let dst_off = (dy + r) * cw + dx;
                    plane[dst_off..dst_off + copy_w]
                        .copy_from_slice(&tc.samples[src_off..src_off + copy_w]);
                }
            }
        }
        planes
    };

    // Upsample any subsampled components (`xrsiz > 1` or `yrsiz > 1`) onto `(out_w x out_h)` and
    // quantize each raw codestream component to u8 (allocating i32 indices ONLY when `pclr` exists!).
    let out_w_u = out_w as usize;
    let out_h_u = out_h as usize;
    let n_pix = out_w_u * out_h_u;
    let need_palette_i32 = resolve_palette_indices && meta.palette.is_some();

    let mut raw_comp_i32: Vec<Vec<i32>> =
        Vec::with_capacity(if need_palette_i32 { n_comps } else { 0 });
    let mut raw_comp_u8: Vec<Vec<u8>> = Vec::with_capacity(n_comps);

    for (c, (cx0, cy0, cw, ch, plane)) in comp_planes_f32.into_iter().enumerate() {
        let csiz = &siz.comps[c];
        let mut i32_buf = if need_palette_i32 {
            vec![0i32; n_pix]
        } else {
            Vec::new()
        };
        let mut u8_buf = vec![0u8; n_pix];
        if cw == out_w_u && ch == out_h_u && csiz.xrsiz == min_xrsiz && csiz.yrsiz == min_yrsiz {
            if need_palette_i32 {
                for i in 0..n_pix {
                    let v = plane[i];
                    i32_buf[i] = v.round() as i32;
                    u8_buf[i] = scale_sample_to_u8(v, csiz.depth, csiz.signed);
                }
            } else if csiz.depth == 8 && !csiz.signed {
                for (dst, &v) in u8_buf.iter_mut().zip(plane.iter()) {
                    *dst = (v + 0.5).clamp(0.0, 255.0) as u8;
                }
            } else {
                for (dst, &v) in u8_buf.iter_mut().zip(plane.iter()) {
                    *dst = scale_sample_to_u8(v, csiz.depth, csiz.signed);
                }
            }
        } else if cw > 0 && ch > 0 && !plane.is_empty() {
            let xr = csiz.xrsiz as usize;
            let yr = csiz.yrsiz as usize;
            let mx = min_xrsiz as usize;
            let my = min_yrsiz as usize;
            for y in 0..out_h_u {
                let ry = (out_y0 as usize + y) * (scale_div as usize) * my;
                let sy = ((ry / yr) / (scale_div as usize))
                    .saturating_sub(cy0)
                    .min(ch.saturating_sub(1));
                let src_row = sy * cw;
                let dst_row = y * out_w_u;
                for x in 0..out_w_u {
                    let rx = (out_x0 as usize + x) * (scale_div as usize) * mx;
                    let sx = ((rx / xr) / (scale_div as usize))
                        .saturating_sub(cx0)
                        .min(cw.saturating_sub(1));
                    let v = plane.get(src_row + sx).copied().unwrap_or(0.0);
                    if need_palette_i32 {
                        i32_buf[dst_row + x] = v.round() as i32;
                    }
                    u8_buf[dst_row + x] = scale_sample_to_u8(v, csiz.depth, csiz.signed);
                }
            }
        }
        if need_palette_i32 {
            raw_comp_i32.push(i32_buf);
        }
        raw_comp_u8.push(u8_buf);
    }

    // Apply `pclr` + `cmap` palette expansion if present and `resolve_palette_indices` is enabled.
    let mapped_channels: Vec<Vec<u8>> = if resolve_palette_indices
        && let Some(ref pal) = meta.palette
    {
        if !meta.cmap.is_empty() {
            let mut chans = Vec::with_capacity(meta.cmap.len());
            for entry in &meta.cmap {
                let src_c = (entry.comp as usize).min(n_comps - 1);
                if entry.mtyp == 0 {
                    chans.push(raw_comp_u8[src_c].clone());
                } else {
                    let pcol = (entry.pcol as usize).min(pal.num_cols - 1);
                    let (col_bits, col_signed) = pal.col_depths[pcol];
                    let mut buf = vec![0u8; n_pix];
                    for i in 0..n_pix {
                        let idx = (raw_comp_i32[src_c][i].max(0) as usize).min(pal.num_entries - 1);
                        let val = pal.entries[idx][pcol] as f32;
                        buf[i] = scale_sample_to_u8(val, col_bits, col_signed);
                    }
                    chans.push(buf);
                }
            }
            chans
        } else {
            // Implicit cmap: component 0 indexes all palette columns
            let mut chans = Vec::with_capacity(pal.num_cols);
            for pcol in 0..pal.num_cols {
                let (col_bits, col_signed) = pal.col_depths[pcol];
                let mut buf = vec![0u8; n_pix];
                for i in 0..n_pix {
                    let idx = (raw_comp_i32[0][i].max(0) as usize).min(pal.num_entries - 1);
                    let val = pal.entries[idx][pcol] as f32;
                    buf[i] = scale_sample_to_u8(val, col_bits, col_signed);
                }
                chans.push(buf);
            }
            chans
        }
    } else {
        raw_comp_u8
    };

    // Apply `cdef` channel definition reordering and identify opacity/premultiplied alpha channels.
    let (mut color_planes, alpha_plane, premul_alpha) = if !meta.cdef.is_empty() {
        let mut color_tagged: Vec<(u16, Vec<u8>)> = Vec::new();
        let mut alpha: Option<(Vec<u8>, bool)> = None;
        for entry in &meta.cdef {
            let cn = entry.cn as usize;
            if cn >= mapped_channels.len() {
                continue;
            }
            match entry.typ {
                0 => color_tagged.push((entry.asoc, mapped_channels[cn].clone())),
                1 if alpha.is_none() => {
                    alpha = Some((mapped_channels[cn].clone(), false));
                }
                2 if alpha.is_none() => {
                    alpha = Some((mapped_channels[cn].clone(), true));
                }
                _ => {}
            }
        }
        color_tagged.sort_by_key(|(asoc, _)| *asoc);
        let colors: Vec<Vec<u8>> = color_tagged.into_iter().map(|(_, v)| v).collect();
        if colors.is_empty() {
            (mapped_channels, None, false)
        } else if let Some((a, premul)) = alpha {
            (colors, Some(a), premul)
        } else {
            (colors, None, false)
        }
    } else {
        // Without `cdef`: infer trailing opacity channel for JP2 EnumCS and raw J2C (2->GrayA, 4->RGBA).
        let expected_color_ch = match &meta.color_spec {
            Some(Jp2ColorSpec::EnumCs(17)) => Some(1usize),
            Some(Jp2ColorSpec::EnumCs(16 | 18 | 14 | 20 | 21 | 24)) => Some(3usize),
            Some(Jp2ColorSpec::EnumCs(12)) => Some(4usize),
            None => match mapped_channels.len() {
                2 => Some(1usize),
                4 => Some(3usize),
                _ => None,
            },
            _ => None,
        };
        if let Some(ec) = expected_color_ch
            && mapped_channels.len() == ec + 1
        {
            let mut v = mapped_channels;
            let a = v.pop();
            (v, a, false)
        } else {
            (mapped_channels, None, false)
        }
    };

    // Unpremultiply color channels if `cdef` declared premultiplied alpha (`typ == 2`).
    if premul_alpha && let Some(ref alpha) = alpha_plane {
        for plane in &mut color_planes {
            for i in 0..n_pix {
                let a = alpha[i] as u32;
                if a > 0 && a < 255 {
                    plane[i] = (((plane[i] as u32) * 255 + a / 2) / a).min(255) as u8;
                }
            }
        }
    }

    // Apply enumerated or ICC color space conversions (unless palette indices were left raw).
    let mut is_cmyk = false;
    let mut icc_override: Option<(u8, Vec<u8>)> = None;

    if resolve_palette_indices {
        match &meta.color_spec {
            Some(Jp2ColorSpec::EnumCs(18 | 24)) if color_planes.len() >= 3 => {
                let (c0, rest) = color_planes.split_at_mut(1);
                let (c1, c2) = rest.split_at_mut(1);
                convert_sycc_to_srgb(&mut c0[0], &mut c1[0], &mut c2[0]);
            }
            Some(Jp2ColorSpec::EnumCs(14)) if color_planes.len() >= 3 => {
                let (c0, rest) = color_planes.split_at_mut(1);
                let (c1, c2) = rest.split_at_mut(1);
                convert_cielab_to_srgb(&mut c0[0], &mut c1[0], &mut c2[0]);
            }
            Some(Jp2ColorSpec::EnumCs(12)) => {
                is_cmyk = true;
            }
            Some(Jp2ColorSpec::Icc(icc)) => {
                if let Some((ch, buf)) = apply_jp2_icc(icc, &color_planes) {
                    icc_override = Some((ch, buf));
                } else if color_planes.len() == 4 {
                    is_cmyk = true;
                }
            }
            None if color_planes.len() == 3
                && !parsed.main_params.mct
                && siz.comps.len() >= 3
                && siz.comps[0].xrsiz == 1
                && siz.comps[0].yrsiz == 1
                && (siz.comps[1].xrsiz > 1 || siz.comps[1].yrsiz > 1)
                && siz.comps[1].xrsiz == siz.comps[2].xrsiz
                && siz.comps[1].yrsiz == siz.comps[2].yrsiz =>
            {
                // ISO/IEC 15444-1 Annex J.15: raw 3-component chroma-subsampled codestream -> sYCC!
                let (c0, rest) = color_planes.split_at_mut(1);
                let (c1, c2) = rest.split_at_mut(1);
                convert_sycc_to_srgb(&mut c0[0], &mut c1[0], &mut c2[0]);
            }
            _ => {}
        }
    }

    let has_alpha = alpha_plane.is_some();
    let (out_nc, out_data) = if let Some((icc_ch, buf)) = icc_override {
        let icc_ch_u = icc_ch as usize;
        if let Some(ref alpha) = alpha_plane {
            let total_ch = icc_ch_u + 1;
            let mut merged = vec![0u8; n_pix * total_ch];
            for i in 0..n_pix {
                for c in 0..icc_ch_u {
                    merged[i * total_ch + c] = buf[i * icc_ch_u + c];
                }
                merged[i * total_ch + icc_ch_u] = alpha[i];
            }
            (total_ch as u8, merged)
        } else {
            (icc_ch, buf)
        }
    } else {
        let color_nc = color_planes.len();
        let total_nc = color_nc + usize::from(has_alpha);
        let mut data = vec![0u8; n_pix * total_nc];
        for i in 0..n_pix {
            let base = i * total_nc;
            for (c, plane) in color_planes.iter().enumerate() {
                data[base + c] = plane[i];
            }
            if let Some(ref alpha) = alpha_plane {
                data[base + color_nc] = alpha[i];
            }
        }
        (total_nc as u8, data)
    };

    if out_data.len() > max_bytes {
        return Err(PdfError::LimitExceeded("max_stream_bytes"));
    }

    Ok(DecodedJpx {
        width: out_w,
        height: out_h,
        components: out_nc,
        has_alpha,
        is_cmyk,
        data: out_data,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idwt_97_constant_signal_reconstructs_exact() {
        let low = vec![100.0f32; 8];
        let high = vec![0.0f32; 8];
        let mut out = vec![0.0f32; 16];
        let mut scratch = Vec::new();
        idwt_1d_97(&low, &high, 0, 16, &mut out, &mut scratch);
        for &v in &out {
            assert!((v - 100.0).abs() < 1e-4, "expected 100.0, got {v}");
        }
    }

    #[test]
    fn idwt_53_roundtrips_arbitrary_origin() {
        // Constant integer signal `42` with odd origin `i0 = 3, i1 = 10` (len 7 -> 3 even, 4 odd)
        let low = vec![42i32; 3];
        let high = vec![0i32; 4];
        let mut out = vec![0i32; 7];
        let mut scratch = Vec::new();
        idwt_1d_53(&low, &high, 3, 10, &mut out, &mut scratch);
        assert_eq!(out, vec![42; 7]);
    }

    #[test]
    fn hostile_jpx_inputs_never_panic() {
        let cases: &[&[u8]] = &[b"", &[0xFF, 0x4F, 0xFF, 0x51], &[0xFF; 128], &JP2_SIG];
        for &c in cases {
            let _ = decode_jpx_with_options(c, true, None, 1024 * 1024);
        }
    }
}
