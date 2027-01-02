//! Strict ISO 32000-1 (PDF 1.7) & ISO 32000-2 (PDF 2.0) `oracle-ir/v1` emitter for
//! differential testing against the Lean 4 Reference Oracle (`formal/lean/pdf-oracle`).
//!
//! Completely isolated from the Zero-IR GPU/SIMD rendering hot path (`transduce_page_entry`),
//! keeping production rendering at 0 steady-state heap allocations and 0 extra instructions.

use bumpalo::Bump;
use pedefeitor_codec::decode_brotli;
use pedefeitor_core::{
    Atom, ObjId, ObjRef, OracleErrorCategory, PdfError, PdfStandardPolicy, PdfVersion,
    RenderLimits, Result,
};
use pedefeitor_parse::{
    DictRef, ObjStmCache, ParseArena, PdfDocument, PredictorParams, RawVal, StreamDecompressor,
    ValTag, XRefKind, apply_predictor_scalar, concat_affine_um, decompress_flate_bounded_strict,
    extract_filters_and_parms, is_pdf_sep, is_pdf_ws, parse_decimal_um_strict, parse_i64_fast,
    validate_and_flatten_name_tree, validate_and_flatten_number_tree,
};

use crate::arlington_generated::{
    ArlingtonDictSchema, ArlingtonKeyRule, ArlingtonType, SCHEMA_CATALOG,
    SCHEMA_GRAPHICS_STATE_PARAMETER, SCHEMA_PAGE_OBJECT, SCHEMA_PAGE_TREE_NODE,
    SCHEMA_PAGE_TREE_NODE_ROOT, SCHEMA_RESOURCE,
};

/// Strict ISO 32000-1/2 stream decompressor (strict RFC 1950 zlib FCHECK + Adler-32, strict
/// RFC 7932 Brotli, strict ASCIIHex, and exact PNG/TIFF predictors — zero lenient fallback!).
struct StrictOracleDecompressor;

impl StreamDecompressor for StrictOracleDecompressor {
    fn decode_stream(
        &self,
        filters: &[Atom],
        parms: &PredictorParams,
        raw: &[u8],
        max_bytes: usize,
    ) -> Result<Vec<u8>> {
        let mut cur = raw.to_vec();
        for &f in filters {
            match f {
                Atom::FLATE_DECODE | Atom::FL => {
                    cur = decompress_flate_bounded_strict(&cur, max_bytes)?;
                    if parms.predictor >= 2 {
                        cur = apply_predictor_scalar(&cur, parms, max_bytes)?;
                    }
                }
                Atom::BROTLI_DECODE => {
                    cur = decode_brotli(&cur, None, max_bytes)?;
                }
                Atom::ASCII_HEX_DECODE | Atom::AHX => {
                    cur = strict_ascii_hex(&cur, max_bytes)?;
                }
                _ => {
                    return Err(PdfError::Syntax {
                        offset: 0,
                        msg: "unsupported strict stream filter",
                    });
                }
            }
        }
        Ok(cur)
    }
}

fn strict_ascii_hex(raw: &[u8], max_bytes: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut hi: Option<u8> = None;
    for &b in raw {
        if b == b'>' {
            break;
        }
        if let Some(n) = pedefeitor_parse::arena::hex_nibble(b) {
            if let Some(h) = hi.take() {
                if out.len() >= max_bytes {
                    return Err(PdfError::LimitExceeded("max_stream_bytes"));
                }
                out.push((h << 4) | n);
            } else {
                hi = Some(n);
            }
        } else if !is_pdf_ws(b) {
            return Err(PdfError::Syntax {
                offset: 0,
                msg: "invalid byte in ASCIIHexDecode stream",
            });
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

/// Configuration for `--dump-oracle-ir --strict-iso`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct OracleIrConfig {
    pub standard: PdfStandardPolicy,
    pub reject_deprecated_2_0: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum XrefStorageIr {
    Uncompressed { offset: u64 },
    ObjStm { stm_obj: u32, index: u16 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XrefEntryIr {
    pub obj: u32,
    pub gen_num: u16,
    pub storage: XrefStorageIr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlackPtCompMode {
    Default,
    Off,
    On,
}

impl BlackPtCompMode {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "Default",
            Self::Off => "OFF",
            Self::On => "ON",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DisplayOpIr {
    SaveState { depth_after: usize },
    RestoreState { depth_after: usize },
    ConcatMatrix { ctm_um: [i64; 6] },
    SetBlackPtComp { mode: BlackPtCompMode },
    SetHtOrigin { xy_um: [i64; 2] },
    MoveTo { xy_um: [i64; 2] },
    LineTo { xy_um: [i64; 2] },
    CubicTo { pts_um: [i64; 6] },
    ClosePath,
    RectPath { xywh_um: [i64; 4] },
    ClipNonZero,
    ClipEvenOdd,
    EndPathNoOp,
    Stroke,
    CloseAndStroke,
    FillNonZero,
    FillEvenOdd,
    FillAndStrokeNonZero,
    FillAndStrokeEvenOdd,
    BeginText,
    EndText,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageIr {
    pub page_index: usize,
    pub obj: u32,
    pub gen_num: u16,
    pub media_box_um: [i64; 4],
    pub crop_box_um: [i64; 4],
    pub user_unit_um: i64,
    pub rotate_deg: i64,
    pub display_list: Vec<DisplayOpIr>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OracleIrOk {
    pub effective_pdf_version: PdfVersion,
    pub deprecated_keys_present: Vec<String>,
    pub active_xref: Vec<XrefEntryIr>,
    pub pages: Vec<PageIr>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OracleIrResult {
    Ok(OracleIrOk),
    Err(OracleErrorCategory),
}

impl OracleIrResult {
    /// Deterministic canonical UTF-8 JSON matching `PdfSpec.OracleIr.toJson` byte-for-byte.
    pub fn to_json(&self) -> String {
        match self {
            Self::Err(cat) => format!(
                "{{\"schema\":\"oracle-ir/v1\",\"status\":\"err\",\"category\":{}}}",
                json_string(cat.as_str())
            ),
            Self::Ok(doc) => {
                let mut out = String::with_capacity(512);
                out.push_str(
                    "{\"schema\":\"oracle-ir/v1\",\"status\":\"ok\",\"effective_pdf_version\":",
                );
                out.push_str(&json_string(doc.effective_pdf_version.as_str()));
                out.push_str(",\"deprecated_keys_present\":[");
                for (i, k) in doc.deprecated_keys_present.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&json_string(k));
                }
                out.push_str("],\"active_xref\":[");
                for (i, e) in doc.active_xref.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&format!(
                        "{{\"obj\":{},\"gen\":{},\"storage\":",
                        e.obj, e.gen_num
                    ));
                    match e.storage {
                        XrefStorageIr::Uncompressed { offset } => {
                            out.push_str(&format!(
                                "{{\"kind\":\"uncompressed\",\"offset\":{offset}}}"
                            ));
                        }
                        XrefStorageIr::ObjStm { stm_obj, index } => {
                            out.push_str(&format!(
                                "{{\"kind\":\"objstm\",\"stm_obj\":{stm_obj},\"index\":{index}}}"
                            ));
                        }
                    }
                    out.push('}');
                }
                out.push_str("],\"pages\":[");
                for (i, p) in doc.pages.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&format!(
                        "{{\"page_index\":{},\"obj\":{},\"gen\":{},\"media_box_um\":[{},{},{},{}],\"crop_box_um\":[{},{},{},{}],\"user_unit_um\":{},\"rotate_deg\":{},\"display_list\":[",
                        p.page_index,
                        p.obj,
                        p.gen_num,
                        p.media_box_um[0],
                        p.media_box_um[1],
                        p.media_box_um[2],
                        p.media_box_um[3],
                        p.crop_box_um[0],
                        p.crop_box_um[1],
                        p.crop_box_um[2],
                        p.crop_box_um[3],
                        p.user_unit_um,
                        p.rotate_deg,
                    ));
                    for (j, op) in p.display_list.iter().enumerate() {
                        if j > 0 {
                            out.push(',');
                        }
                        write_display_op(&mut out, op);
                    }
                    out.push_str("]}");
                }
                out.push_str("]}");
                out
            }
        }
    }
}

fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 32 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn write_display_op(out: &mut String, op: &DisplayOpIr) {
    match op {
        DisplayOpIr::SaveState { depth_after } => {
            out.push_str(&format!(
                "{{\"op\":\"SaveState\",\"depth_after\":{depth_after}}}"
            ));
        }
        DisplayOpIr::RestoreState { depth_after } => {
            out.push_str(&format!(
                "{{\"op\":\"RestoreState\",\"depth_after\":{depth_after}}}"
            ));
        }
        DisplayOpIr::ConcatMatrix { ctm_um } => {
            out.push_str(&format!(
                "{{\"op\":\"ConcatMatrix\",\"ctm_um\":[{},{},{},{},{},{}]}}",
                ctm_um[0], ctm_um[1], ctm_um[2], ctm_um[3], ctm_um[4], ctm_um[5]
            ));
        }
        DisplayOpIr::SetBlackPtComp { mode } => {
            out.push_str(&format!(
                "{{\"op\":\"SetBlackPtComp\",\"mode\":{}}}",
                json_string(mode.as_str())
            ));
        }
        DisplayOpIr::SetHtOrigin { xy_um } => {
            out.push_str(&format!(
                "{{\"op\":\"SetHtOrigin\",\"xy_um\":[{},{}]}}",
                xy_um[0], xy_um[1]
            ));
        }
        DisplayOpIr::MoveTo { xy_um } => {
            out.push_str(&format!(
                "{{\"op\":\"MoveTo\",\"xy_um\":[{},{}]}}",
                xy_um[0], xy_um[1]
            ));
        }
        DisplayOpIr::LineTo { xy_um } => {
            out.push_str(&format!(
                "{{\"op\":\"LineTo\",\"xy_um\":[{},{}]}}",
                xy_um[0], xy_um[1]
            ));
        }
        DisplayOpIr::CubicTo { pts_um } => {
            out.push_str(&format!(
                "{{\"op\":\"CubicTo\",\"pts_um\":[{},{},{},{},{},{}]}}",
                pts_um[0], pts_um[1], pts_um[2], pts_um[3], pts_um[4], pts_um[5]
            ));
        }
        DisplayOpIr::ClosePath => out.push_str("{\"op\":\"ClosePath\"}"),
        DisplayOpIr::RectPath { xywh_um } => {
            out.push_str(&format!(
                "{{\"op\":\"RectPath\",\"xywh_um\":[{},{},{},{}]}}",
                xywh_um[0], xywh_um[1], xywh_um[2], xywh_um[3]
            ));
        }
        DisplayOpIr::ClipNonZero => out.push_str("{\"op\":\"ClipNonZero\"}"),
        DisplayOpIr::ClipEvenOdd => out.push_str("{\"op\":\"ClipEvenOdd\"}"),
        DisplayOpIr::EndPathNoOp => out.push_str("{\"op\":\"EndPathNoOp\"}"),
        DisplayOpIr::Stroke => out.push_str("{\"op\":\"Stroke\"}"),
        DisplayOpIr::CloseAndStroke => out.push_str("{\"op\":\"CloseAndStroke\"}"),
        DisplayOpIr::FillNonZero => out.push_str("{\"op\":\"FillNonZero\"}"),
        DisplayOpIr::FillEvenOdd => out.push_str("{\"op\":\"FillEvenOdd\"}"),
        DisplayOpIr::FillAndStrokeNonZero => out.push_str("{\"op\":\"FillAndStrokeNonZero\"}"),
        DisplayOpIr::FillAndStrokeEvenOdd => out.push_str("{\"op\":\"FillAndStrokeEvenOdd\"}"),
        DisplayOpIr::BeginText => out.push_str("{\"op\":\"BeginText\"}"),
        DisplayOpIr::EndText => out.push_str("{\"op\":\"EndText\"}"),
    }
}

/// Evaluate raw PDF bytes in strict ISO 32000-1 / 32000-2 mode and produce `OracleIrResult`.
pub fn evaluate_oracle_ir(pdf_bytes: &[u8], cfg: OracleIrConfig) -> OracleIrResult {
    match evaluate_oracle_ir_inner(pdf_bytes, cfg) {
        Ok(ok) => OracleIrResult::Ok(ok),
        Err(e) => OracleIrResult::Err(e.oracle_category()),
    }
}

/// Convenience helper returning canonical `oracle-ir/v1` JSON string.
pub fn dump_oracle_ir_json(pdf_bytes: &[u8], cfg: OracleIrConfig) -> String {
    evaluate_oracle_ir(pdf_bytes, cfg).to_json()
}

fn record_deprecated(
    ver: PdfVersion,
    cfg: OracleIrConfig,
    list: &mut Vec<String>,
    tag: &'static str,
) -> Result<()> {
    if ver >= PdfVersion::V2_0 {
        if !list.iter().any(|s| s == tag) {
            list.push(tag.to_string());
        }
        if cfg.reject_deprecated_2_0 {
            return Err(PdfError::ArlingtonViolation(tag));
        }
    }
    Ok(())
}

fn require_version(ver: PdfVersion, min_ver: PdfVersion, ctx: &'static str) -> Result<()> {
    if ver < min_ver {
        Err(PdfError::VersionViolation(ctx))
    } else {
        Ok(())
    }
}

fn raw_val_matches_arlington(t: ArlingtonType, v: RawVal) -> bool {
    matches!(
        (t, v.tag),
        (ArlingtonType::Boolean, ValTag::Bool)
            | (ArlingtonType::Integer, ValTag::Int)
            | (ArlingtonType::Number, ValTag::Int | ValTag::Real)
            | (ArlingtonType::Name, ValTag::Name)
            | (
                ArlingtonType::String,
                ValTag::LitStr | ValTag::HexStr | ValTag::RawStr
            )
            | (ArlingtonType::Array, ValTag::Array)
            | (ArlingtonType::Dictionary, ValTag::Dict)
            | (ArlingtonType::Stream, ValTag::Stream)
            | (ArlingtonType::Null, ValTag::Null)
    )
}

fn find_arlington_rule(
    rules: &'static [ArlingtonKeyRule],
    key: &[u8],
) -> Option<&'static ArlingtonKeyRule> {
    rules.iter().find(|r| r.key.as_bytes() == key)
}

fn check_arlington_and_collect(
    schema: &ArlingtonDictSchema,
    eff_ver: PdfVersion,
    cfg: OracleIrConfig,
    dict: DictRef,
    arena: &ParseArena<'_>,
    deprecated_keys: &mut Vec<String>,
) -> Result<()> {
    let reject_dep = cfg.reject_deprecated_2_0 && eff_ver >= PdfVersion::V2_0;

    // 1. Validate every present entry against generated Arlington PDF 1.0..=2.0 rules.
    for entry in arena.dict_slice(dict) {
        let Some(kbytes) = arena.atom_name(entry.key) else {
            continue;
        };
        if let Some(rule) = find_arlington_rule(schema.rules, kbytes) {
            if eff_ver < rule.since_version {
                return Err(PdfError::ArlingtonViolation(rule.key));
            }
            if reject_dep
                && let Some(dep_ver) = rule.deprecated_in
                && eff_ver >= dep_ver
            {
                return Err(PdfError::ArlingtonViolation(rule.key));
            }
            if rule.must_be_indirect && entry.val.tag != ValTag::Ref {
                return Err(PdfError::ArlingtonViolation(rule.key));
            }
            if !rule.allowed_types.is_empty() {
                let type_ok = if entry.val.tag == ValTag::Ref {
                    !rule.must_be_direct
                } else {
                    rule.allowed_types
                        .iter()
                        .any(|&t| raw_val_matches_arlington(t, entry.val))
                };
                if !type_ok {
                    return Err(PdfError::ArlingtonViolation(rule.key));
                }
            }
            if !rule.possible_names.is_empty()
                && entry.val.tag == ValTag::Name
                && let Some(a) = entry.val.as_atom()
                && let Some(nbytes) = arena.atom_name(a)
                && !rule.possible_names.iter().any(|p| p.as_bytes() == nbytes)
            {
                return Err(PdfError::ArlingtonViolation(rule.key));
            }
        }
    }

    // 2. Validate unconditionally required non-inheritable keys active at `eff_ver`.
    for rule in schema.rules {
        if rule.required && !rule.inheritable && rule.since_version <= eff_ver {
            let present = arena
                .dict_slice(dict)
                .iter()
                .any(|e| arena.atom_name(e.key) == Some(rule.key.as_bytes()));
            if !present {
                return Err(PdfError::ArlingtonViolation(rule.key));
            }
        }
    }

    // 3. Collect Arlington-deprecated keys at effective version >= 2.0.
    if eff_ver >= PdfVersion::V2_0 {
        for entry in arena.dict_slice(dict) {
            let Some(kbytes) = arena.atom_name(entry.key) else {
                continue;
            };
            if let Some(rule) = find_arlington_rule(schema.rules, kbytes)
                && let Some(dep_ver) = rule.deprecated_in
                && eff_ver >= dep_ver
            {
                let tag = format!("{}/{}", schema.name, rule.key);
                if !deprecated_keys.iter().any(|s| s == &tag) {
                    deprecated_keys.push(tag);
                }
            }
        }
    }
    Ok(())
}

fn evaluate_oracle_ir_inner(pdf_bytes: &[u8], cfg: OracleIrConfig) -> Result<OracleIrOk> {
    let limits = RenderLimits::strict_iso(cfg.standard, cfg.reject_deprecated_2_0);
    let dec = StrictOracleDecompressor;
    let doc = PdfDocument::open_with_decompressor(pdf_bytes, limits, &dec)?;

    let mut cache = ObjStmCache::new();
    let eff_ver = doc.effective_version(&mut cache, &dec)?;

    let mut deprecated_keys = Vec::new();
    if doc.xref.has_hybrid_xref_stm {
        record_deprecated(eff_ver, cfg, &mut deprecated_keys, "Trailer/XRefStm")?;
    }
    if doc.xref.info_id.is_some() {
        record_deprecated(eff_ver, cfg, &mut deprecated_keys, "Trailer/Info")?;
    }

    let active_xref: Vec<XrefEntryIr> = doc
        .xref
        .active_entries_sorted()
        .into_iter()
        .filter_map(|(id, e)| match e.kind() {
            XRefKind::Uncompressed => Some(XrefEntryIr {
                obj: id,
                gen_num: e.aux(),
                storage: XrefStorageIr::Uncompressed {
                    offset: e.payload(),
                },
            }),
            XRefKind::InObjStm => Some(XrefEntryIr {
                obj: id,
                gen_num: 0,
                storage: XrefStorageIr::ObjStm {
                    stm_obj: e.payload() as u32,
                    index: e.aux(),
                },
            }),
            XRefKind::Free | XRefKind::Reserved => None,
        })
        .collect();

    let bump = Bump::new();
    let mut arena = ParseArena::new(&bump);
    let root_id = doc
        .xref
        .root_id
        .ok_or(PdfError::InvalidXRef("missing /Root"))?;
    let cat_val = doc.load_object(root_id, &mut arena, &mut cache, &dec)?;
    let cat_dict = cat_val
        .as_dict()
        .ok_or(PdfError::ArlingtonViolation("catalog must be a dictionary"))?;

    // Strict Arlington Catalog checks (PDF 1.0..=2.0)
    check_arlington_and_collect(
        &SCHEMA_CATALOG,
        eff_ver,
        cfg,
        cat_dict,
        &arena,
        &mut deprecated_keys,
    )?;
    let cat_type = doc
        .dict_get_resolved(cat_dict, Atom::TYPE, &mut arena, &mut cache, &dec)?
        .and_then(RawVal::as_atom);
    if cat_type != Some(Atom::CATALOG) {
        return Err(PdfError::ArlingtonViolation(
            "catalog missing required /Type /Catalog",
        ));
    }
    for (atom, label) in [
        (Atom::AF, "Catalog/AF requires PDF 2.0"),
        (Atom::DPART_ROOT, "Catalog/DPartRoot requires PDF 2.0"),
        (Atom::NAMESPACES, "Catalog/Namespaces requires PDF 2.0"),
    ] {
        if arena.dict_get(cat_dict, atom).is_some() {
            require_version(eff_ver, PdfVersion::V2_0, label)?;
        }
    }

    // Validate optional Name Trees (/Catalog /Names /Dests etc.) and Number Trees (/PageLabels)
    if let Some(names_val) =
        doc.dict_get_resolved(cat_dict, Atom::NAMES, &mut arena, &mut cache, &dec)?
    {
        let names_dict = names_val.as_dict().ok_or(PdfError::ArlingtonViolation(
            "/Catalog /Names must be a dictionary",
        ))?;
        if let Some(dests_v) =
            doc.dict_get_resolved(names_dict, Atom::DESTS, &mut arena, &mut cache, &dec)?
        {
            let dests_d = dests_v.as_dict().ok_or(PdfError::ArlingtonViolation(
                "/Names /Dests must be a name tree dictionary",
            ))?;
            let _ = validate_and_flatten_name_tree(&doc, dests_d, &mut arena, &mut cache, &dec)?;
        }
    }
    if let Some(pl_val) =
        doc.dict_get_resolved(cat_dict, Atom::PAGE_LABELS, &mut arena, &mut cache, &dec)?
    {
        let pl_dict = pl_val.as_dict().ok_or(PdfError::ArlingtonViolation(
            "/Catalog /PageLabels must be a number tree dictionary",
        ))?;
        let _ = validate_and_flatten_number_tree(&doc, pl_dict, &mut arena, &mut cache, &dec)?;
    }

    let pages_ref = arena
        .dict_get(cat_dict, Atom::PAGES)
        .and_then(RawVal::as_ref)
        .ok_or(PdfError::ArlingtonViolation(
            "catalog /Pages must be an indirect reference",
        ))?;

    let mut pages = Vec::new();
    let mut active_stack = Vec::new();
    let mut visited_nodes = 0usize;
    walk_strict_pages(
        &doc,
        eff_ver,
        cfg,
        pages_ref,
        None,
        None,
        0,
        None,
        0,
        &mut active_stack,
        &mut visited_nodes,
        &mut deprecated_keys,
        &mut pages,
        &mut arena,
        &mut cache,
        &dec,
    )?;

    deprecated_keys.sort();
    Ok(OracleIrOk {
        effective_pdf_version: eff_ver,
        deprecated_keys_present: deprecated_keys,
        active_xref,
        pages,
    })
}

#[allow(clippy::too_many_arguments)]
fn walk_strict_pages<'bump>(
    doc: &PdfDocument<'_>,
    eff_ver: PdfVersion,
    cfg: OracleIrConfig,
    node_ref: ObjRef,
    inh_media_um: Option<[i64; 4]>,
    inh_crop_um: Option<[i64; 4]>,
    inh_rotate: i64,
    inh_resources: Option<DictRef>,
    depth: u32,
    active_stack: &mut Vec<ObjId>,
    visited_nodes: &mut usize,
    deprecated_keys: &mut Vec<String>,
    out_pages: &mut Vec<PageIr>,
    arena: &mut ParseArena<'bump>,
    cache: &mut ObjStmCache,
    dec: &dyn StreamDecompressor,
) -> Result<()> {
    doc.limits.check_depth(depth, "page tree recursion")?;
    *visited_nodes += 1;
    if *visited_nodes > doc.limits.max_page_tree_nodes {
        return Err(PdfError::LimitExceeded("max_page_tree_nodes"));
    }
    let node_id = node_ref.obj_id();
    if active_stack.contains(&node_id) {
        return Err(PdfError::IndirectRefCycle("page tree"));
    }
    active_stack.push(node_id);

    let obj = doc.load_object(node_id, arena, cache, dec)?;
    let dict = obj.as_dict().ok_or(PdfError::ArlingtonViolation(
        "page tree node must be a dict",
    ))?;

    let media_um =
        extract_box_um_strict(doc, dict, Atom::MEDIA_BOX, arena, cache, dec)?.or(inh_media_um);
    let crop_um =
        extract_box_um_strict(doc, dict, Atom::CROP_BOX, arena, cache, dec)?.or(inh_crop_um);
    let rotate = match doc.dict_get_resolved(dict, Atom::ROTATE, arena, cache, dec)? {
        Some(rv) => {
            let r = rv
                .as_i64()
                .ok_or(PdfError::ArlingtonViolation("/Rotate must be an integer"))?;
            if r % 90 != 0 {
                return Err(PdfError::ArlingtonViolation(
                    "/Rotate must be a multiple of 90",
                ));
            }
            r.rem_euclid(360)
        }
        None => inh_rotate,
    };
    let resources = match doc.dict_get_resolved(dict, Atom::RESOURCES, arena, cache, dec)? {
        Some(rv) => {
            let rd = rv
                .as_dict()
                .ok_or(PdfError::ArlingtonViolation("/Resources must be a dict"))?;
            check_arlington_and_collect(
                &SCHEMA_RESOURCE,
                eff_ver,
                cfg,
                rd,
                arena,
                deprecated_keys,
            )?;
            Some(rd)
        }
        None => inh_resources,
    };

    let typ = doc
        .dict_get_resolved(dict, Atom::TYPE, arena, cache, dec)?
        .and_then(RawVal::as_atom);

    match typ {
        Some(Atom::PAGES) => {
            let pages_schema = if depth == 0 {
                &SCHEMA_PAGE_TREE_NODE_ROOT
            } else {
                &SCHEMA_PAGE_TREE_NODE
            };
            check_arlington_and_collect(pages_schema, eff_ver, cfg, dict, arena, deprecated_keys)?;
            let _count = doc
                .dict_get_resolved(dict, Atom::COUNT, arena, cache, dec)?
                .and_then(RawVal::as_i64)
                .filter(|&c| c >= 0)
                .ok_or(PdfError::ArlingtonViolation(
                    "/Pages missing non-negative integer /Count",
                ))?;
            let kids_val = doc
                .dict_get_resolved(dict, Atom::KIDS, arena, cache, dec)?
                .ok_or(PdfError::ArlingtonViolation("/Pages missing /Kids"))?;
            let arr = kids_val
                .as_array()
                .ok_or(PdfError::ArlingtonViolation("/Pages /Kids must be array"))?;
            let raw_kids: Vec<RawVal> = arena.array_slice(arr).to_vec();
            for kid in raw_kids {
                let kr = kid.as_ref().ok_or(PdfError::ArlingtonViolation(
                    "/Pages /Kids entries must be indirect references",
                ))?;
                walk_strict_pages(
                    doc,
                    eff_ver,
                    cfg,
                    kr,
                    media_um,
                    crop_um,
                    rotate,
                    resources,
                    depth + 1,
                    active_stack,
                    visited_nodes,
                    deprecated_keys,
                    out_pages,
                    arena,
                    cache,
                    dec,
                )?;
            }
        }
        Some(Atom::PAGE) => {
            check_arlington_and_collect(
                &SCHEMA_PAGE_OBJECT,
                eff_ver,
                cfg,
                dict,
                arena,
                deprecated_keys,
            )?;
            let mb = media_um.ok_or(PdfError::ArlingtonViolation(
                "/Page missing required inheritable /MediaBox",
            ))?;
            let cb = crop_um.unwrap_or(mb);
            if arena.dict_get(dict, Atom::OUTPUT_INTENTS).is_some() {
                require_version(
                    eff_ver,
                    PdfVersion::V2_0,
                    "Page/OutputIntents requires PDF 2.0",
                )?;
            }
            if arena.dict_get(dict, Atom::AF).is_some() {
                require_version(eff_ver, PdfVersion::V2_0, "Page/AF requires PDF 2.0")?;
            }
            let user_unit_um =
                match doc.dict_get_resolved(dict, Atom::USER_UNIT, arena, cache, dec)? {
                    Some(uv) => {
                        require_version(
                            eff_ver,
                            PdfVersion::V1_6,
                            "Page/UserUnit requires PDF 1.6",
                        )?;
                        let uu = raw_val_to_um_strict(uv)?;
                        if uu <= 0 {
                            return Err(PdfError::ArlingtonViolation("/UserUnit must be positive"));
                        }
                        uu
                    }
                    None => 1_000_000,
                };

            let ext_gstates = extract_ext_gstate_table(
                doc,
                eff_ver,
                cfg,
                resources,
                deprecated_keys,
                arena,
                cache,
                dec,
            )?;
            let content_bytes =
                collect_page_contents_strict(doc, eff_ver, dict, arena, cache, dec)?;
            let display_list = interpret_strict_content_stream(
                &content_bytes,
                eff_ver,
                &ext_gstates,
                &doc.limits,
            )?;

            let gen_num = doc
                .xref
                .get(node_id)
                .map(|e| e.aux())
                .unwrap_or(node_ref.generation);
            out_pages.push(PageIr {
                page_index: out_pages.len(),
                obj: node_id.0,
                gen_num,
                media_box_um: mb,
                crop_box_um: cb,
                user_unit_um,
                rotate_deg: rotate,
                display_list,
            });
        }
        _ => {
            active_stack.pop();
            return Err(PdfError::ArlingtonViolation(
                "page tree node missing valid /Type (/Pages or /Page)",
            ));
        }
    }

    active_stack.pop();
    Ok(())
}

fn raw_val_to_um_strict(v: RawVal) -> Result<i64> {
    if let Some(i) = v.as_i64() {
        return i
            .checked_mul(1_000_000)
            .ok_or(PdfError::LimitExceeded("micro-unit overflow"));
    }
    if let Some(f) = v.as_f64() {
        if !f.is_finite() {
            return Err(PdfError::Syntax {
                offset: 0,
                msg: "non-finite real number",
            });
        }
        let s = format!("{f:.9}");
        return parse_decimal_um_strict(s.as_bytes()).ok_or(PdfError::Syntax {
            offset: 0,
            msg: "real micro-unit conversion overflow",
        });
    }
    Err(PdfError::ArlingtonViolation("expected numeric value"))
}

fn extract_box_um_strict<'bump>(
    doc: &PdfDocument<'_>,
    dict: DictRef,
    key: Atom,
    arena: &mut ParseArena<'bump>,
    cache: &mut ObjStmCache,
    dec: &dyn StreamDecompressor,
) -> Result<Option<[i64; 4]>> {
    let Some(v) = doc.dict_get_resolved(dict, key, arena, cache, dec)? else {
        return Ok(None);
    };
    let arr = v.as_array().ok_or(PdfError::ArlingtonViolation(
        "rectangle must be a 4-element array",
    ))?;
    let items: Vec<RawVal> = arena.array_slice(arr).to_vec();
    if items.len() != 4 {
        return Err(PdfError::ArlingtonViolation(
            "rectangle must have exactly 4 numeric elements",
        ));
    }
    let mut out = [0i64; 4];
    for (i, item) in items.into_iter().enumerate() {
        let rv = doc.resolve(item, arena, cache, dec)?;
        out[i] = raw_val_to_um_strict(rv)?;
    }
    Ok(Some(out))
}

#[derive(Debug, Clone)]
struct StrictExtGStateEntry {
    name: Vec<u8>,
    use_black_pt_comp: Option<BlackPtCompMode>,
    ht_origin_um: Option<[i64; 2]>,
}

#[allow(clippy::too_many_arguments)]
fn extract_ext_gstate_table<'bump>(
    doc: &PdfDocument<'_>,
    eff_ver: PdfVersion,
    cfg: OracleIrConfig,
    resources: Option<DictRef>,
    deprecated_keys: &mut Vec<String>,
    arena: &mut ParseArena<'bump>,
    cache: &mut ObjStmCache,
    dec: &dyn StreamDecompressor,
) -> Result<Vec<StrictExtGStateEntry>> {
    let Some(res_dict) = resources else {
        return Ok(Vec::new());
    };
    let Some(eg_val) = doc.dict_get_resolved(res_dict, Atom::EXT_G_STATE, arena, cache, dec)?
    else {
        return Ok(Vec::new());
    };
    let eg_dict = eg_val.as_dict().ok_or(PdfError::ArlingtonViolation(
        "/Resources /ExtGState must be dict",
    ))?;
    let entries: Vec<(Atom, RawVal)> = arena
        .dict_slice(eg_dict)
        .iter()
        .map(|e| (e.key, e.val))
        .collect();
    let mut out = Vec::with_capacity(entries.len());
    for (key_atom, val) in entries {
        let Some(name_bytes) = arena.atom_name(key_atom) else {
            continue;
        };
        let name = name_bytes.to_vec();
        let gs_val = doc.resolve(val, arena, cache, dec)?;
        let gs_dict = gs_val.as_dict().ok_or(PdfError::ArlingtonViolation(
            "/ExtGState entry must be dict",
        ))?;
        check_arlington_and_collect(
            &SCHEMA_GRAPHICS_STATE_PARAMETER,
            eff_ver,
            cfg,
            gs_dict,
            arena,
            deprecated_keys,
        )?;
        let use_black_pt_comp = if let Some(bpc_v) =
            doc.dict_get_resolved(gs_dict, Atom::USE_BLACK_PT_COMP, arena, cache, dec)?
        {
            require_version(
                eff_ver,
                PdfVersion::V2_0,
                "ExtGState/UseBlackPtComp requires PDF 2.0",
            )?;
            match bpc_v.as_atom() {
                Some(Atom::ON) => Some(BlackPtCompMode::On),
                Some(Atom::OFF) => Some(BlackPtCompMode::Off),
                Some(Atom::DEFAULT) => Some(BlackPtCompMode::Default),
                _ => {
                    return Err(PdfError::ArlingtonViolation(
                        "/UseBlackPtComp must be /ON, /OFF, or /Default",
                    ));
                }
            }
        } else {
            None
        };
        let hto_raw = arena
            .dict_slice(gs_dict)
            .iter()
            .find(|e| arena.atom_name(e.key) == Some(b"HTO"))
            .map(|e| e.val);
        let ht_v_opt = if let Some(raw) = hto_raw {
            Some(doc.resolve(raw, arena, cache, dec)?)
        } else {
            doc.dict_get_resolved(gs_dict, Atom::HT_ORIGIN, arena, cache, dec)?
        };
        let ht_origin_um = if let Some(ht_v) = ht_v_opt {
            require_version(eff_ver, PdfVersion::V2_0, "ExtGState/HTO requires PDF 2.0")?;
            let arr = ht_v
                .as_array()
                .ok_or(PdfError::ArlingtonViolation("/HTO must be 2-element array"))?;
            let items: Vec<RawVal> = arena.array_slice(arr).to_vec();
            if items.len() != 2 {
                return Err(PdfError::ArlingtonViolation("/HTO must have 2 elements"));
            }
            let x = raw_val_to_um_strict(doc.resolve(items[0], arena, cache, dec)?)?;
            let y = raw_val_to_um_strict(doc.resolve(items[1], arena, cache, dec)?)?;
            Some([x, y])
        } else {
            None
        };
        out.push(StrictExtGStateEntry {
            name,
            use_black_pt_comp,
            ht_origin_um,
        });
    }
    Ok(out)
}

fn collect_page_contents_strict<'bump>(
    doc: &PdfDocument<'_>,
    eff_ver: PdfVersion,
    page_dict: DictRef,
    arena: &mut ParseArena<'bump>,
    cache: &mut ObjStmCache,
    dec: &dyn StreamDecompressor,
) -> Result<Vec<u8>> {
    let Some(cv) = doc.dict_get_resolved(page_dict, Atom::CONTENTS, arena, cache, dec)? else {
        return Ok(Vec::new());
    };
    let mut stream_indices = Vec::new();
    if let Some(sidx) = cv.as_stream_idx() {
        stream_indices.push(sidx);
    } else if let Some(arr) = cv.as_array() {
        let items: Vec<RawVal> = arena.array_slice(arr).to_vec();
        for item in items {
            let rv = doc.resolve(item, arena, cache, dec)?;
            let sidx = rv.as_stream_idx().ok_or(PdfError::ArlingtonViolation(
                "/Contents array element must be a stream",
            ))?;
            stream_indices.push(sidx);
        }
    } else {
        return Err(PdfError::ArlingtonViolation(
            "/Page /Contents must be a stream or array of streams",
        ));
    }

    let mut combined = Vec::new();
    for (i, sidx) in stream_indices.into_iter().enumerate() {
        if i > 0 {
            combined.push(b'\n');
        }
        let meta = arena
            .stream_meta(sidx)
            .ok_or(PdfError::StreamBounds("missing /Contents stream metadata"))?;
        let (filters, parms) = extract_filters_and_parms(doc, meta.dict, arena, cache, dec)?;
        for &f in &filters {
            if f == Atom::BROTLI_DECODE {
                require_version(
                    eff_ver,
                    PdfVersion::V2_0,
                    "/BrotliDecode filter requires PDF 2.0",
                )?;
            }
        }
        let raw = arena.resolve_stream(doc.data, meta)?;
        let budget = doc
            .limits
            .max_page_decompressed_bytes
            .saturating_sub(combined.len());
        let decoded = if filters.is_empty() {
            if raw.len() > budget {
                return Err(PdfError::LimitExceeded("max_page_decompressed_bytes"));
            }
            raw.to_vec()
        } else {
            dec.decode_stream(&filters, &parms, raw, budget)?
        };
        if combined.len().saturating_add(decoded.len()) > doc.limits.max_page_decompressed_bytes {
            return Err(PdfError::LimitExceeded("max_page_decompressed_bytes"));
        }
        combined.extend_from_slice(&decoded);
    }
    Ok(combined)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fig9State {
    PageDescription,
    PathObject,
    ClippingPath,
    TextObject,
}

#[derive(Debug, Clone)]
enum CsOperand {
    NumUm(i64),
    Name(Vec<u8>),
    Str,
    Array,
    Dict,
}

impl CsOperand {
    fn as_num_um(&self) -> Option<i64> {
        match *self {
            Self::NumUm(v) => Some(v),
            _ => None,
        }
    }
    fn as_name(&self) -> Option<&[u8]> {
        match self {
            Self::Name(n) => Some(n.as_slice()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct StrictGsFrame {
    ctm_um: [i64; 6],
    use_black_pt_comp: BlackPtCompMode,
    ht_origin_um: [i64; 2],
}

impl Default for StrictGsFrame {
    fn default() -> Self {
        Self {
            ctm_um: [1_000_000, 0, 0, 1_000_000, 0, 0],
            use_black_pt_comp: BlackPtCompMode::Default,
            ht_origin_um: [0, 0],
        }
    }
}

fn pop_n_nums(ops: &mut Vec<CsOperand>, n: usize) -> Result<Vec<i64>> {
    if ops.len() < n {
        return Err(PdfError::Syntax {
            offset: 0,
            msg: "insufficient numeric operands for content-stream operator",
        });
    }
    let start = ops.len() - n;
    let mut vals = Vec::with_capacity(n);
    for op in &ops[start..] {
        vals.push(op.as_num_um().ok_or(PdfError::Syntax {
            offset: 0,
            msg: "expected numeric operand",
        })?);
    }
    ops.clear();
    Ok(vals)
}

/// Strict ISO 32000-1 & ISO 32000-2 §8.2 Figure 9 content-stream automaton + exact micro-unit
/// `DisplayOpIr` emitter.
fn interpret_strict_content_stream(
    bytes: &[u8],
    eff_ver: PdfVersion,
    ext_gstates: &[StrictExtGStateEntry],
    limits: &RenderLimits,
) -> Result<Vec<DisplayOpIr>> {
    let mut state = Fig9State::PageDescription;
    let mut gs = StrictGsFrame::default();
    let mut gs_stack: Vec<StrictGsFrame> = Vec::new();
    let mut operands: Vec<CsOperand> = Vec::new();
    let mut out = Vec::new();
    let mut bmc_depth: usize = 0;
    let mut op_count: usize = 0;

    let mut pos = 0usize;
    let len = bytes.len();

    while pos < len {
        // Skip whitespace and comments
        while pos < len {
            let b = bytes[pos];
            if is_pdf_ws(b) {
                pos += 1;
            } else if b == b'%' {
                pos += 1;
                while pos < len && bytes[pos] != b'\n' && bytes[pos] != b'\r' {
                    pos += 1;
                }
            } else {
                break;
            }
        }
        if pos >= len {
            break;
        }

        let b = bytes[pos];
        match b {
            b'/' => {
                pos += 1;
                let start = pos;
                while pos < len && !is_pdf_sep(bytes[pos]) {
                    pos += 1;
                }
                let mut scratch = Vec::new();
                let dec_name = pedefeitor_parse::arena::decode_pdf_name_strict(
                    &bytes[start..pos],
                    &mut scratch,
                )?;
                operands.push(CsOperand::Name(dec_name.to_vec()));
            }
            b'(' => {
                pos += 1;
                let mut depth = 1u32;
                while pos < len && depth > 0 {
                    if bytes[pos] == b'\\' {
                        if pos + 1 >= len {
                            return Err(PdfError::Syntax {
                                offset: pos,
                                msg: "unterminated escape in content-stream string",
                            });
                        }
                        pos += 2;
                        continue;
                    }
                    if bytes[pos] == b'(' {
                        depth += 1;
                    } else if bytes[pos] == b')' {
                        depth -= 1;
                    }
                    pos += 1;
                }
                if depth != 0 {
                    return Err(PdfError::Syntax {
                        offset: pos,
                        msg: "unterminated literal string in content stream",
                    });
                }
                operands.push(CsOperand::Str);
            }
            b'<' => {
                if bytes.get(pos + 1) == Some(&b'<') {
                    pos += 2;
                    let mut depth = 1u32;
                    while pos + 1 < len && depth > 0 {
                        if bytes[pos] == b'<' && bytes[pos + 1] == b'<' {
                            depth += 1;
                            pos += 2;
                        } else if bytes[pos] == b'>' && bytes[pos + 1] == b'>' {
                            depth -= 1;
                            pos += 2;
                        } else {
                            pos += 1;
                        }
                    }
                    if depth != 0 {
                        return Err(PdfError::Syntax {
                            offset: pos,
                            msg: "unterminated dict in content stream",
                        });
                    }
                    operands.push(CsOperand::Dict);
                } else {
                    pos += 1;
                    while pos < len && bytes[pos] != b'>' {
                        let hb = bytes[pos];
                        if pedefeitor_parse::arena::hex_nibble(hb).is_none() && !is_pdf_ws(hb) {
                            return Err(PdfError::Syntax {
                                offset: pos,
                                msg: "invalid hex char in content stream",
                            });
                        }
                        pos += 1;
                    }
                    if pos >= len {
                        return Err(PdfError::Syntax {
                            offset: pos,
                            msg: "unterminated hex string in content stream",
                        });
                    }
                    pos += 1;
                    operands.push(CsOperand::Str);
                }
            }
            b'[' => {
                pos += 1;
                let mut depth = 1u32;
                while pos < len && depth > 0 {
                    match bytes[pos] {
                        b'[' => {
                            depth += 1;
                            pos += 1;
                        }
                        b']' => {
                            depth -= 1;
                            pos += 1;
                        }
                        b'(' => {
                            pos += 1;
                            let mut pd = 1u32;
                            while pos < len && pd > 0 {
                                if bytes[pos] == b'\\' {
                                    pos = (pos + 2).min(len);
                                    continue;
                                }
                                if bytes[pos] == b'(' {
                                    pd += 1;
                                } else if bytes[pos] == b')' {
                                    pd -= 1;
                                }
                                pos += 1;
                            }
                            if pd != 0 {
                                return Err(PdfError::Syntax {
                                    offset: pos,
                                    msg: "unterminated string in array",
                                });
                            }
                        }
                        _ => pos += 1,
                    }
                }
                if depth != 0 {
                    return Err(PdfError::Syntax {
                        offset: pos,
                        msg: "unterminated array in content stream",
                    });
                }
                operands.push(CsOperand::Array);
            }
            b']' | b')' | b'>' => {
                return Err(PdfError::Syntax {
                    offset: pos,
                    msg: "unexpected closing delimiter in content stream",
                });
            }
            _ => {
                let start = pos;
                while pos < len && !is_pdf_sep(bytes[pos]) {
                    pos += 1;
                }
                let tok = &bytes[start..pos];
                if let Some(um) = parse_decimal_um_strict(tok) {
                    operands.push(CsOperand::NumUm(um));
                    continue;
                }
                if matches!(tok, b"true" | b"false" | b"null") {
                    operands.push(CsOperand::Str);
                    continue;
                }

                // Operator dispatch (ISO 32000-1 & ISO 32000-2 §8.2 Figure 9)
                op_count += 1;
                if op_count > limits.max_content_ops {
                    return Err(PdfError::LimitExceeded("max_content_ops"));
                }

                match tok {
                    b"q" => {
                        if state != Fig9State::PageDescription {
                            return Err(PdfError::IllegalAutomatonTransition(
                                "q only legal in PageDescription",
                            ));
                        }
                        if gs_stack.len() >= limits.max_nesting_depth as usize {
                            return Err(PdfError::LimitExceeded("max_graphics_stack_depth"));
                        }
                        gs_stack.push(gs);
                        operands.clear();
                        out.push(DisplayOpIr::SaveState {
                            depth_after: gs_stack.len(),
                        });
                    }
                    b"Q" => {
                        if state != Fig9State::PageDescription {
                            return Err(PdfError::IllegalAutomatonTransition(
                                "Q only legal in PageDescription",
                            ));
                        }
                        let prev = gs_stack
                            .pop()
                            .ok_or(PdfError::UnbalancedGraphicsStack("Q stack underflow"))?;
                        gs = prev;
                        operands.clear();
                        out.push(DisplayOpIr::RestoreState {
                            depth_after: gs_stack.len(),
                        });
                    }
                    b"cm" => {
                        if state != Fig9State::PageDescription {
                            return Err(PdfError::IllegalAutomatonTransition(
                                "cm only legal in PageDescription",
                            ));
                        }
                        let v = pop_n_nums(&mut operands, 6)?;
                        let cm = [v[0], v[1], v[2], v[3], v[4], v[5]];
                        gs.ctm_um = concat_affine_um(cm, gs.ctm_um)
                            .ok_or(PdfError::LimitExceeded("ctm micro-unit overflow"))?;
                        out.push(DisplayOpIr::ConcatMatrix { ctm_um: gs.ctm_um });
                    }
                    b"gs" => {
                        if !matches!(state, Fig9State::PageDescription | Fig9State::TextObject) {
                            return Err(PdfError::IllegalAutomatonTransition(
                                "gs illegal inside PathObject or ClippingPath",
                            ));
                        }
                        let name = operands
                            .last()
                            .and_then(CsOperand::as_name)
                            .ok_or(PdfError::Syntax {
                                offset: start,
                                msg: "gs requires name operand",
                            })?
                            .to_vec();
                        operands.clear();
                        if let Some(entry) = ext_gstates.iter().find(|e| e.name == name) {
                            if let Some(mode) = entry.use_black_pt_comp {
                                gs.use_black_pt_comp = mode;
                                out.push(DisplayOpIr::SetBlackPtComp { mode });
                            }
                            if let Some(xy) = entry.ht_origin_um {
                                gs.ht_origin_um = xy;
                                out.push(DisplayOpIr::SetHtOrigin { xy_um: xy });
                            }
                        }
                    }
                    b"m" => {
                        if !matches!(state, Fig9State::PageDescription | Fig9State::PathObject) {
                            return Err(PdfError::IllegalAutomatonTransition(
                                "m only legal in PageDescription or PathObject",
                            ));
                        }
                        let v = pop_n_nums(&mut operands, 2)?;
                        state = Fig9State::PathObject;
                        out.push(DisplayOpIr::MoveTo {
                            xy_um: [v[0], v[1]],
                        });
                    }
                    b"l" => {
                        if state != Fig9State::PathObject {
                            return Err(PdfError::IllegalAutomatonTransition(
                                "l only legal in PathObject",
                            ));
                        }
                        let v = pop_n_nums(&mut operands, 2)?;
                        out.push(DisplayOpIr::LineTo {
                            xy_um: [v[0], v[1]],
                        });
                    }
                    b"c" => {
                        if state != Fig9State::PathObject {
                            return Err(PdfError::IllegalAutomatonTransition(
                                "c only legal in PathObject",
                            ));
                        }
                        let v = pop_n_nums(&mut operands, 6)?;
                        out.push(DisplayOpIr::CubicTo {
                            pts_um: [v[0], v[1], v[2], v[3], v[4], v[5]],
                        });
                    }
                    b"v" | b"y" => {
                        if state != Fig9State::PathObject {
                            return Err(PdfError::IllegalAutomatonTransition(
                                "v/y only legal in PathObject",
                            ));
                        }
                        let _v = pop_n_nums(&mut operands, 4)?;
                    }
                    b"h" => {
                        if state != Fig9State::PathObject {
                            return Err(PdfError::IllegalAutomatonTransition(
                                "h only legal in PathObject",
                            ));
                        }
                        operands.clear();
                        out.push(DisplayOpIr::ClosePath);
                    }
                    b"re" => {
                        if !matches!(state, Fig9State::PageDescription | Fig9State::PathObject) {
                            return Err(PdfError::IllegalAutomatonTransition(
                                "re only legal in PageDescription or PathObject",
                            ));
                        }
                        let v = pop_n_nums(&mut operands, 4)?;
                        state = Fig9State::PathObject;
                        out.push(DisplayOpIr::RectPath {
                            xywh_um: [v[0], v[1], v[2], v[3]],
                        });
                    }
                    b"W" => {
                        if state != Fig9State::PathObject {
                            return Err(PdfError::IllegalAutomatonTransition(
                                "W only legal in PathObject",
                            ));
                        }
                        operands.clear();
                        state = Fig9State::ClippingPath;
                        out.push(DisplayOpIr::ClipNonZero);
                    }
                    b"W*" => {
                        if state != Fig9State::PathObject {
                            return Err(PdfError::IllegalAutomatonTransition(
                                "W* only legal in PathObject",
                            ));
                        }
                        operands.clear();
                        state = Fig9State::ClippingPath;
                        out.push(DisplayOpIr::ClipEvenOdd);
                    }
                    b"n" | b"S" | b"s" | b"f" | b"F" | b"f*" | b"B" | b"B*" | b"b" | b"b*" => {
                        if !matches!(state, Fig9State::PathObject | Fig9State::ClippingPath) {
                            return Err(PdfError::IllegalAutomatonTransition(
                                "path painting operator outside PathObject/ClippingPath",
                            ));
                        }
                        operands.clear();
                        state = Fig9State::PageDescription;
                        let op = match tok {
                            b"n" => DisplayOpIr::EndPathNoOp,
                            b"S" => DisplayOpIr::Stroke,
                            b"s" => DisplayOpIr::CloseAndStroke,
                            b"f" | b"F" => DisplayOpIr::FillNonZero,
                            b"f*" => DisplayOpIr::FillEvenOdd,
                            b"B" => DisplayOpIr::FillAndStrokeNonZero,
                            b"B*" => DisplayOpIr::FillAndStrokeEvenOdd,
                            b"b" => DisplayOpIr::FillAndStrokeNonZero,
                            b"b*" => DisplayOpIr::FillAndStrokeEvenOdd,
                            _ => unreachable!(),
                        };
                        out.push(op);
                    }
                    b"BT" => {
                        if state != Fig9State::PageDescription {
                            return Err(PdfError::IllegalAutomatonTransition(
                                "BT only legal in PageDescription",
                            ));
                        }
                        operands.clear();
                        state = Fig9State::TextObject;
                        out.push(DisplayOpIr::BeginText);
                    }
                    b"ET" => {
                        if state != Fig9State::TextObject {
                            return Err(PdfError::IllegalAutomatonTransition(
                                "ET only legal in TextObject",
                            ));
                        }
                        operands.clear();
                        state = Fig9State::PageDescription;
                        out.push(DisplayOpIr::EndText);
                    }
                    b"BMC" | b"BDC" => {
                        let allowed = match state {
                            Fig9State::PageDescription | Fig9State::TextObject => true,
                            Fig9State::PathObject => eff_ver >= PdfVersion::V2_0,
                            Fig9State::ClippingPath => false,
                        };
                        if !allowed {
                            return Err(PdfError::IllegalAutomatonTransition(
                                "BMC/BDC illegal in current Figure 9 state",
                            ));
                        }
                        bmc_depth += 1;
                        operands.clear();
                    }
                    b"EMC" => {
                        if bmc_depth == 0 {
                            return Err(PdfError::IllegalAutomatonTransition(
                                "EMC without matching BMC/BDC",
                            ));
                        }
                        bmc_depth -= 1;
                        operands.clear();
                    }
                    // General graphics state & color operators (legal in PageDescription & TextObject)
                    b"w" | b"J" | b"j" | b"M" | b"d" | b"ri" | b"i" | b"CS" | b"cs" | b"SC"
                    | b"SCN" | b"sc" | b"scn" | b"G" | b"g" | b"RG" | b"rg" | b"K" | b"k" => {
                        if !matches!(state, Fig9State::PageDescription | Fig9State::TextObject) {
                            return Err(PdfError::IllegalAutomatonTransition(
                                "graphics/color op illegal inside PathObject/ClippingPath",
                            ));
                        }
                        operands.clear();
                    }
                    // Text state & text showing operators
                    b"Tc" | b"Tw" | b"Tz" | b"TL" | b"Tf" | b"Tr" | b"Ts" => {
                        if !matches!(state, Fig9State::PageDescription | Fig9State::TextObject) {
                            return Err(PdfError::IllegalAutomatonTransition(
                                "text state op illegal inside PathObject/ClippingPath",
                            ));
                        }
                        operands.clear();
                    }
                    b"Td" | b"TD" | b"Tm" | b"T*" | b"Tj" | b"TJ" | b"'" | b"\"" => {
                        if state != Fig9State::TextObject {
                            return Err(PdfError::IllegalAutomatonTransition(
                                "text positioning/showing op only legal inside TextObject",
                            ));
                        }
                        operands.clear();
                    }
                    b"Do" | b"sh" | b"MP" | b"DP" => {
                        if state != Fig9State::PageDescription {
                            return Err(PdfError::IllegalAutomatonTransition(
                                "Do/sh only legal in PageDescription",
                            ));
                        }
                        operands.clear();
                    }
                    _ => {
                        // Reject unrecognized operator in strict ISO mode unless numeric
                        if parse_i64_fast(tok).is_some() {
                            return Err(PdfError::LimitExceeded("numeric overflow"));
                        }
                        return Err(PdfError::Syntax {
                            offset: start,
                            msg: "unrecognized content-stream operator",
                        });
                    }
                }
            }
        }
    }

    if state != Fig9State::PageDescription {
        return Err(PdfError::IllegalAutomatonTransition(
            "content stream ended outside PageDescription state",
        ));
    }
    if !gs_stack.is_empty() {
        return Err(PdfError::UnbalancedGraphicsStack(
            "unclosed q frames at end of content stream",
        ));
    }
    if bmc_depth != 0 {
        return Err(PdfError::IllegalAutomatonTransition(
            "unclosed BMC/BDC at end of content stream",
        ));
    }
    Ok(out)
}
