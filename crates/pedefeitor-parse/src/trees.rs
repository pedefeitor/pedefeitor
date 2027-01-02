//! ISO 32000-1 & ISO 32000-2 §7.9.5 Name Trees and §7.9.6 Number Trees.
//!
//! Provides cycle-safe, bounded validation, flattening, and binary/interval lookup
//! directly over `ParseArena` slices without allocating a heap PDF DOM.

use pedefeitor_core::{Atom, ObjId, PdfError, Result};
use smallvec::SmallVec;

use crate::arena::{DictRef, ParseArena, RawVal};
use crate::parser::{ObjStmCache, PdfDocument};
use crate::xref::StreamDecompressor;

/// Flattened Name Tree key-value pair (`key` is raw PDF byte-string bytes, lexically ordered).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NameTreeEntry {
    pub key: Vec<u8>,
    pub val: RawVal,
}

/// Flattened Number Tree key-value pair (`key` is signed integer, ascending).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NumberTreeEntry {
    pub key: i64,
    pub val: RawVal,
}

/// Validate `/Limits` invariants, cycle freedom, and ascending key ordering on an ISO 32000
/// Name Tree (§7.9.5), returning the flattened key-value list.
pub fn validate_and_flatten_name_tree<'bump>(
    doc: &PdfDocument<'_>,
    root_dict: DictRef,
    arena: &mut ParseArena<'bump>,
    cache: &mut ObjStmCache,
    decompressor: &dyn StreamDecompressor,
) -> Result<Vec<NameTreeEntry>> {
    let mut visited: SmallVec<[ObjId; 32]> = SmallVec::new();
    let mut out = Vec::new();
    let mut node_count = 0usize;
    let _bounds = walk_name_node(
        doc,
        root_dict,
        true,
        0,
        &mut visited,
        &mut node_count,
        &mut out,
        arena,
        cache,
        decompressor,
    )?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn walk_name_node<'bump>(
    doc: &PdfDocument<'_>,
    dict: DictRef,
    is_root: bool,
    depth: u32,
    visited: &mut SmallVec<[ObjId; 32]>,
    node_count: &mut usize,
    out: &mut Vec<NameTreeEntry>,
    arena: &mut ParseArena<'bump>,
    cache: &mut ObjStmCache,
    decompressor: &dyn StreamDecompressor,
) -> Result<Option<(Vec<u8>, Vec<u8>)>> {
    doc.limits.check_depth(depth, "name tree recursion")?;
    *node_count += 1;
    if *node_count > doc.limits.max_page_tree_nodes {
        return Err(PdfError::LimitExceeded("max_name_tree_nodes"));
    }

    let declared_limits = extract_name_limits(doc, dict, is_root, arena, cache, decompressor)?;

    let kids_val = doc.dict_get_resolved(dict, Atom::KIDS, arena, cache, decompressor)?;
    let names_val = doc.dict_get_resolved(dict, Atom::NAMES, arena, cache, decompressor)?;

    let actual_bounds = if let Some(kv) = kids_val {
        if names_val.is_some() && doc.limits.strictness.is_strict() {
            return Err(PdfError::ArlingtonViolation(
                "name tree node cannot contain both /Kids and /Names",
            ));
        }
        let arr = kv.as_array().ok_or(PdfError::ArlingtonViolation(
            "name tree /Kids must be an array",
        ))?;
        let raw_kids: SmallVec<[RawVal; 16]> = arena.array_slice(arr).iter().copied().collect();
        let mut prev_max: Option<Vec<u8>> = None;
        let mut first_min: Option<Vec<u8>> = None;
        let mut last_max: Option<Vec<u8>> = None;

        for kid_raw in raw_kids {
            let kid_ref = kid_raw.as_ref().ok_or(PdfError::ArlingtonViolation(
                "name tree /Kids elements must be indirect references",
            ))?;
            let kid_id = kid_ref.obj_id();
            if visited.contains(&kid_id) {
                return Err(PdfError::IndirectRefCycle("name tree"));
            }
            visited.push(kid_id);
            let kid_obj = doc.load_object(kid_id, arena, cache, decompressor)?;
            let kid_dict = kid_obj.as_dict().ok_or(PdfError::ArlingtonViolation(
                "name tree child is not a dictionary",
            ))?;
            let child_bounds = walk_name_node(
                doc,
                kid_dict,
                false,
                depth + 1,
                visited,
                node_count,
                out,
                arena,
                cache,
                decompressor,
            )?;
            visited.pop();

            if let Some((cmin, cmax)) = child_bounds {
                if let Some(ref pmax) = prev_max
                    && cmin <= *pmax
                {
                    return Err(PdfError::ArlingtonViolation(
                        "name tree child /Limits overlap or out of order",
                    ));
                }
                if first_min.is_none() {
                    first_min = Some(cmin);
                }
                prev_max = Some(cmax.clone());
                last_max = Some(cmax);
            }
        }
        match (first_min, last_max) {
            (Some(lo), Some(hi)) => Some((lo, hi)),
            _ => None,
        }
    } else if let Some(nv) = names_val {
        let arr = nv.as_array().ok_or(PdfError::ArlingtonViolation(
            "name tree /Names must be an array",
        ))?;
        let items: Vec<RawVal> = arena.array_slice(arr).to_vec();
        if (items.len() & 1) != 0 {
            return Err(PdfError::ArlingtonViolation(
                "name tree /Names must have even length",
            ));
        }
        let mut prev_key: Option<Vec<u8>> = None;
        let mut first_key: Option<Vec<u8>> = None;
        for pair in items.as_chunks::<2>().0 {
            let key_val = doc.resolve(pair[0], arena, cache, decompressor)?;
            let key = arena.decode_string(doc.data, key_val)?;
            if let Some(ref pk) = prev_key
                && key <= *pk
            {
                return Err(PdfError::ArlingtonViolation(
                    "name tree /Names keys not strictly sorted",
                ));
            }
            if first_key.is_none() {
                first_key = Some(key.clone());
            }
            prev_key = Some(key.clone());
            out.push(NameTreeEntry { key, val: pair[1] });
        }
        match (first_key, prev_key) {
            (Some(lo), Some(hi)) => Some((lo, hi)),
            _ => None,
        }
    } else if !is_root && doc.limits.strictness.is_strict() {
        return Err(PdfError::ArlingtonViolation(
            "non-root name tree node missing /Kids and /Names",
        ));
    } else {
        None
    };

    if let Some((dmin, dmax)) = declared_limits {
        if dmin > dmax {
            return Err(PdfError::ArlingtonViolation("name tree /Limits min > max"));
        }
        if let Some((amin, amax)) = &actual_bounds
            && (*amin < dmin || *amax > dmax)
        {
            return Err(PdfError::ArlingtonViolation(
                "name tree entries outside declared /Limits",
            ));
        }
        return Ok(Some((dmin, dmax)));
    }
    Ok(actual_bounds)
}

fn extract_name_limits<'bump>(
    doc: &PdfDocument<'_>,
    dict: DictRef,
    is_root: bool,
    arena: &mut ParseArena<'bump>,
    cache: &mut ObjStmCache,
    decompressor: &dyn StreamDecompressor,
) -> Result<Option<(Vec<u8>, Vec<u8>)>> {
    match doc.dict_get_resolved(dict, Atom::LIMITS, arena, cache, decompressor)? {
        Some(v) => {
            if is_root && doc.limits.strictness.is_strict() {
                return Err(PdfError::ArlingtonViolation(
                    "root name tree node must not contain /Limits",
                ));
            }
            let arr = v.as_array().ok_or(PdfError::ArlingtonViolation(
                "name tree /Limits must be 2-element array",
            ))?;
            let items = arena.array_slice(arr);
            if items.len() != 2 {
                return Err(PdfError::ArlingtonViolation(
                    "name tree /Limits must have exactly 2 elements",
                ));
            }
            let [raw_lo, raw_hi] = [items[0], items[1]];
            let lo_v = doc.resolve(raw_lo, arena, cache, decompressor)?;
            let hi_v = doc.resolve(raw_hi, arena, cache, decompressor)?;
            let lo = arena.decode_string(doc.data, lo_v)?;
            let hi = arena.decode_string(doc.data, hi_v)?;
            Ok(Some((lo, hi)))
        }
        None => {
            if !is_root && doc.limits.strictness.is_strict() {
                return Err(PdfError::ArlingtonViolation(
                    "non-root name tree node missing required /Limits",
                ));
            }
            Ok(None)
        }
    }
}

/// Binary/interval search in a validated Name Tree (§7.9.5).
pub fn lookup_name_tree<'bump>(
    doc: &PdfDocument<'_>,
    root_dict: DictRef,
    target: &[u8],
    arena: &mut ParseArena<'bump>,
    cache: &mut ObjStmCache,
    decompressor: &dyn StreamDecompressor,
) -> Result<Option<RawVal>> {
    let mut visited: SmallVec<[ObjId; 32]> = SmallVec::new();
    let mut cur_dict = root_dict;
    let mut depth = 0u32;
    loop {
        doc.limits.check_depth(depth, "name tree lookup")?;
        depth += 1;
        if let Some(nv) =
            doc.dict_get_resolved(cur_dict, Atom::NAMES, arena, cache, decompressor)?
            && let Some(arr) = nv.as_array()
        {
            let items: Vec<RawVal> = arena.array_slice(arr).to_vec();
            for pair in items.as_chunks::<2>().0 {
                let kv = doc.resolve(pair[0], arena, cache, decompressor)?;
                let k = arena.decode_string(doc.data, kv)?;
                if k.as_slice() == target {
                    return Ok(Some(pair[1]));
                }
            }
            return Ok(None);
        }
        let Some(kv) = doc.dict_get_resolved(cur_dict, Atom::KIDS, arena, cache, decompressor)?
        else {
            return Ok(None);
        };
        let Some(arr) = kv.as_array() else {
            return Ok(None);
        };
        let kids: SmallVec<[ObjId; 16]> = arena
            .array_slice(arr)
            .iter()
            .filter_map(|v| v.as_ref().map(|r| r.obj_id()))
            .collect();
        let mut next_dict = None;
        for kid_id in kids {
            if visited.contains(&kid_id) {
                return Err(PdfError::IndirectRefCycle("name tree"));
            }
            let kid_obj = doc.load_object(kid_id, arena, cache, decompressor)?;
            let Some(kd) = kid_obj.as_dict() else {
                continue;
            };
            if let Some((lo, hi)) = extract_name_limits(doc, kd, false, arena, cache, decompressor)?
                && target >= lo.as_slice()
                && target <= hi.as_slice()
            {
                visited.push(kid_id);
                next_dict = Some(kd);
                break;
            }
        }
        match next_dict {
            Some(kd) => cur_dict = kd,
            None => return Ok(None),
        }
    }
}

/// Validate `/Limits` invariants, cycle freedom, and ascending integer ordering on an ISO 32000
/// Number Tree (§7.9.6), returning the flattened key-value list.
pub fn validate_and_flatten_number_tree<'bump>(
    doc: &PdfDocument<'_>,
    root_dict: DictRef,
    arena: &mut ParseArena<'bump>,
    cache: &mut ObjStmCache,
    decompressor: &dyn StreamDecompressor,
) -> Result<Vec<NumberTreeEntry>> {
    let mut visited: SmallVec<[ObjId; 32]> = SmallVec::new();
    let mut out = Vec::new();
    let mut node_count = 0usize;
    let _bounds = walk_number_node(
        doc,
        root_dict,
        true,
        0,
        &mut visited,
        &mut node_count,
        &mut out,
        arena,
        cache,
        decompressor,
    )?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn walk_number_node<'bump>(
    doc: &PdfDocument<'_>,
    dict: DictRef,
    is_root: bool,
    depth: u32,
    visited: &mut SmallVec<[ObjId; 32]>,
    node_count: &mut usize,
    out: &mut Vec<NumberTreeEntry>,
    arena: &mut ParseArena<'bump>,
    cache: &mut ObjStmCache,
    decompressor: &dyn StreamDecompressor,
) -> Result<Option<(i64, i64)>> {
    doc.limits.check_depth(depth, "number tree recursion")?;
    *node_count += 1;
    if *node_count > doc.limits.max_page_tree_nodes {
        return Err(PdfError::LimitExceeded("max_number_tree_nodes"));
    }

    let declared_limits = extract_number_limits(doc, dict, is_root, arena, cache, decompressor)?;

    let kids_val = doc.dict_get_resolved(dict, Atom::KIDS, arena, cache, decompressor)?;
    let nums_val = doc.dict_get_resolved(dict, Atom::NUMS, arena, cache, decompressor)?;

    let actual_bounds = if let Some(kv) = kids_val {
        if nums_val.is_some() && doc.limits.strictness.is_strict() {
            return Err(PdfError::ArlingtonViolation(
                "number tree node cannot contain both /Kids and /Nums",
            ));
        }
        let arr = kv.as_array().ok_or(PdfError::ArlingtonViolation(
            "number tree /Kids must be an array",
        ))?;
        let raw_kids: SmallVec<[RawVal; 16]> = arena.array_slice(arr).iter().copied().collect();
        let mut prev_max: Option<i64> = None;
        let mut first_min: Option<i64> = None;
        let mut last_max: Option<i64> = None;

        for kid_raw in raw_kids {
            let kid_ref = kid_raw.as_ref().ok_or(PdfError::ArlingtonViolation(
                "number tree /Kids elements must be indirect references",
            ))?;
            let kid_id = kid_ref.obj_id();
            if visited.contains(&kid_id) {
                return Err(PdfError::IndirectRefCycle("number tree"));
            }
            visited.push(kid_id);
            let kid_obj = doc.load_object(kid_id, arena, cache, decompressor)?;
            let kid_dict = kid_obj.as_dict().ok_or(PdfError::ArlingtonViolation(
                "number tree child is not a dictionary",
            ))?;
            let child_bounds = walk_number_node(
                doc,
                kid_dict,
                false,
                depth + 1,
                visited,
                node_count,
                out,
                arena,
                cache,
                decompressor,
            )?;
            visited.pop();

            if let Some((cmin, cmax)) = child_bounds {
                if let Some(pmax) = prev_max
                    && cmin <= pmax
                {
                    return Err(PdfError::ArlingtonViolation(
                        "number tree child /Limits overlap or out of order",
                    ));
                }
                if first_min.is_none() {
                    first_min = Some(cmin);
                }
                prev_max = Some(cmax);
                last_max = Some(cmax);
            }
        }
        match (first_min, last_max) {
            (Some(lo), Some(hi)) => Some((lo, hi)),
            _ => None,
        }
    } else if let Some(nv) = nums_val {
        let arr = nv.as_array().ok_or(PdfError::ArlingtonViolation(
            "number tree /Nums must be an array",
        ))?;
        let items: Vec<RawVal> = arena.array_slice(arr).to_vec();
        if (items.len() & 1) != 0 {
            return Err(PdfError::ArlingtonViolation(
                "number tree /Nums must have even length",
            ));
        }
        let mut prev_key: Option<i64> = None;
        let mut first_key: Option<i64> = None;
        for pair in items.as_chunks::<2>().0 {
            let kv = doc.resolve(pair[0], arena, cache, decompressor)?;
            let key = kv.as_i64().ok_or(PdfError::ArlingtonViolation(
                "number tree /Nums key must be an integer",
            ))?;
            if let Some(pk) = prev_key
                && key <= pk
            {
                return Err(PdfError::ArlingtonViolation(
                    "number tree /Nums keys not strictly sorted",
                ));
            }
            if first_key.is_none() {
                first_key = Some(key);
            }
            prev_key = Some(key);
            out.push(NumberTreeEntry { key, val: pair[1] });
        }
        match (first_key, prev_key) {
            (Some(lo), Some(hi)) => Some((lo, hi)),
            _ => None,
        }
    } else if !is_root && doc.limits.strictness.is_strict() {
        return Err(PdfError::ArlingtonViolation(
            "non-root number tree node missing /Kids and /Nums",
        ));
    } else {
        None
    };

    if let Some((dmin, dmax)) = declared_limits {
        if dmin > dmax {
            return Err(PdfError::ArlingtonViolation(
                "number tree /Limits min > max",
            ));
        }
        if let Some((amin, amax)) = actual_bounds
            && (amin < dmin || amax > dmax)
        {
            return Err(PdfError::ArlingtonViolation(
                "number tree entries outside declared /Limits",
            ));
        }
        return Ok(Some((dmin, dmax)));
    }
    Ok(actual_bounds)
}

fn extract_number_limits<'bump>(
    doc: &PdfDocument<'_>,
    dict: DictRef,
    is_root: bool,
    arena: &mut ParseArena<'bump>,
    cache: &mut ObjStmCache,
    decompressor: &dyn StreamDecompressor,
) -> Result<Option<(i64, i64)>> {
    match doc.dict_get_resolved(dict, Atom::LIMITS, arena, cache, decompressor)? {
        Some(v) => {
            if is_root && doc.limits.strictness.is_strict() {
                return Err(PdfError::ArlingtonViolation(
                    "root number tree node must not contain /Limits",
                ));
            }
            let arr = v.as_array().ok_or(PdfError::ArlingtonViolation(
                "number tree /Limits must be 2-element array",
            ))?;
            let items = arena.array_slice(arr);
            if items.len() != 2 {
                return Err(PdfError::ArlingtonViolation(
                    "number tree /Limits must have exactly 2 elements",
                ));
            }
            let [raw_lo, raw_hi] = [items[0], items[1]];
            let lo = doc
                .resolve(raw_lo, arena, cache, decompressor)?
                .as_i64()
                .ok_or(PdfError::ArlingtonViolation(
                    "number tree /Limits element must be integer",
                ))?;
            let hi = doc
                .resolve(raw_hi, arena, cache, decompressor)?
                .as_i64()
                .ok_or(PdfError::ArlingtonViolation(
                    "number tree /Limits element must be integer",
                ))?;
            Ok(Some((lo, hi)))
        }
        None => {
            if !is_root && doc.limits.strictness.is_strict() {
                return Err(PdfError::ArlingtonViolation(
                    "non-root number tree node missing required /Limits",
                ));
            }
            Ok(None)
        }
    }
}

/// Binary/interval search in a validated Number Tree (§7.9.6).
pub fn lookup_number_tree<'bump>(
    doc: &PdfDocument<'_>,
    root_dict: DictRef,
    target: i64,
    arena: &mut ParseArena<'bump>,
    cache: &mut ObjStmCache,
    decompressor: &dyn StreamDecompressor,
) -> Result<Option<RawVal>> {
    let mut visited: SmallVec<[ObjId; 32]> = SmallVec::new();
    let mut cur_dict = root_dict;
    let mut depth = 0u32;
    loop {
        doc.limits.check_depth(depth, "number tree lookup")?;
        depth += 1;
        if let Some(nv) = doc.dict_get_resolved(cur_dict, Atom::NUMS, arena, cache, decompressor)?
            && let Some(arr) = nv.as_array()
        {
            let items: Vec<RawVal> = arena.array_slice(arr).to_vec();
            for pair in items.as_chunks::<2>().0 {
                let kv = doc.resolve(pair[0], arena, cache, decompressor)?;
                if kv.as_i64() == Some(target) {
                    return Ok(Some(pair[1]));
                }
            }
            return Ok(None);
        }
        let Some(kv) = doc.dict_get_resolved(cur_dict, Atom::KIDS, arena, cache, decompressor)?
        else {
            return Ok(None);
        };
        let Some(arr) = kv.as_array() else {
            return Ok(None);
        };
        let kids: SmallVec<[ObjId; 16]> = arena
            .array_slice(arr)
            .iter()
            .filter_map(|v| v.as_ref().map(|r| r.obj_id()))
            .collect();
        let mut next_dict = None;
        for kid_id in kids {
            if visited.contains(&kid_id) {
                return Err(PdfError::IndirectRefCycle("number tree"));
            }
            let kid_obj = doc.load_object(kid_id, arena, cache, decompressor)?;
            let Some(kd) = kid_obj.as_dict() else {
                continue;
            };
            if let Some((lo, hi)) =
                extract_number_limits(doc, kd, false, arena, cache, decompressor)?
                && target >= lo
                && target <= hi
            {
                visited.push(kid_id);
                next_dict = Some(kd);
                break;
            }
        }
        match next_dict {
            Some(kd) => cur_dict = kd,
            None => return Ok(None),
        }
    }
}
