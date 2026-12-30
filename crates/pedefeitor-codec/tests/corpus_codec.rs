use std::path::PathBuf;

use bumpalo::Bump;
use pedefeitor_codec::{
    CcittParams, FilterKind, FilterSpec, PredictorConfig, StreamJob, decompress_batch,
};
use pedefeitor_core::{Atom, ObjId, RenderLimits};
use pedefeitor_parse::{
    BasicFlateDecompressor, DictRef, ObjStmCache, ParseArena, PdfDocument, RawVal,
};

fn build_filter_chain(
    doc: &PdfDocument<'_>,
    dict: DictRef,
    arena: &mut ParseArena<'_>,
    cache: &mut ObjStmCache,
) -> Option<Vec<FilterSpec>> {
    let dec = BasicFlateDecompressor;
    let mut filter_atoms = Vec::new();
    if let Ok(Some(fv)) = doc.dict_get_resolved(dict, Atom::FILTER, arena, cache, &dec) {
        if let Some(a) = fv.as_atom() {
            filter_atoms.push(a);
        } else if let Some(arr) = fv.as_array() {
            let elems: Vec<RawVal> = arena.array_slice(arr).to_vec();
            for e in elems {
                if let Ok(r) = doc.resolve(e, arena, cache, &dec)
                    && let Some(a) = r.as_atom()
                {
                    filter_atoms.push(a);
                }
            }
        }
    }

    let mut parms_dicts: Vec<Option<DictRef>> = Vec::new();
    if let Ok(Some(pv)) = doc.dict_get_resolved(dict, Atom::DECODE_PARMS, arena, cache, &dec) {
        if let Some(d) = pv.as_dict() {
            parms_dicts.push(Some(d));
        } else if let Some(arr) = pv.as_array() {
            let elems: Vec<RawVal> = arena.array_slice(arr).to_vec();
            for e in elems {
                let d = doc
                    .resolve(e, arena, cache, &dec)
                    .ok()
                    .and_then(RawVal::as_dict);
                parms_dicts.push(d);
            }
        }
    }

    let mut specs = Vec::with_capacity(filter_atoms.len());
    for (i, &atom) in filter_atoms.iter().enumerate() {
        let kind = FilterKind::from_atom(atom)?;
        let mut spec = FilterSpec::simple(kind);
        if let Some(Some(pd)) = parms_dicts.get(i).copied() {
            let get_i = |k: Atom, arena: &mut ParseArena<'_>, cache: &mut ObjStmCache| {
                doc.dict_get_resolved(pd, k, arena, cache, &dec)
                    .ok()
                    .flatten()
                    .and_then(RawVal::as_i64)
            };
            let get_b = |k: Atom, arena: &mut ParseArena<'_>, cache: &mut ObjStmCache| {
                doc.dict_get_resolved(pd, k, arena, cache, &dec)
                    .ok()
                    .flatten()
                    .and_then(RawVal::as_bool)
            };
            if let Some(v) = get_i(Atom::PREDICTOR, arena, cache) {
                spec.predictor.predictor = v.max(1) as u32;
            }
            if let Some(v) = get_i(Atom::COLORS, arena, cache) {
                spec.predictor.colors = v.max(1) as u32;
            }
            if let Some(v) = get_i(Atom::BITS_PER_COMPONENT, arena, cache) {
                spec.predictor.bits_per_component = v.max(1) as u32;
            }
            if let Some(v) = get_i(Atom::COLUMNS, arena, cache) {
                spec.predictor.columns = v.max(1) as u32;
                spec.ccitt.columns = v.max(1) as usize;
            }
            if let Some(v) = get_i(Atom::EARLY_CHANGE, arena, cache) {
                spec.early_change = v != 0;
            }
            if let Some(v) = get_i(Atom::K, arena, cache) {
                spec.ccitt.k = v as i32;
            }
            if let Some(v) = get_i(Atom::ROWS, arena, cache) {
                spec.ccitt.rows = v.max(0) as usize;
            }
            if let Some(v) = get_b(Atom::END_OF_LINE, arena, cache) {
                spec.ccitt.end_of_line = v;
            }
            if let Some(v) = get_b(Atom::ENCODED_BYTE_ALIGN, arena, cache) {
                spec.ccitt.encoded_byte_align = v;
            }
            if let Some(v) = get_b(Atom::END_OF_BLOCK, arena, cache) {
                spec.ccitt.end_of_block = v;
            }
            if let Some(v) = get_b(Atom::BLACK_IS_1, arena, cache) {
                spec.ccitt.black_is_1 = v;
            }
            let _ = PredictorConfig::default();
            let _ = CcittParams::default();
        }
        specs.push(spec);
    }
    Some(specs)
}

#[test]
fn decompress_all_compressed_streams_across_corpus() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.parent().unwrap().parent().unwrap();
    let corpus_dir = root.join("tests/corpus");
    if !corpus_dir.is_dir() {
        eprintln!(
            "Skipping external corpus codec test: {} is not present",
            corpus_dir.display()
        );
        return;
    }

    let mut pdfs: Vec<PathBuf> = std::fs::read_dir(&corpus_dir)
        .expect("read corpus dir")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "pdf"))
        .collect();
    pdfs.sort();
    assert!(pdfs.len() >= 20, "expected curated 25-PDF corpus");

    let limits = RenderLimits::default();
    let dec = BasicFlateDecompressor;

    let mut total_streams = 0usize;
    let mut brotli_streams = 0usize;
    let mut predictor_streams = 0usize;
    let mut jpeg_streams = 0usize;
    let mut ccitt_streams = 0usize;
    let mut flate_streams = 0usize;
    let mut failed_streams = 0usize;

    for pdf_path in &pdfs {
        let bytes = std::fs::read(pdf_path).unwrap();
        let Ok(doc) = PdfDocument::open(&bytes, limits) else {
            continue;
        };
        let bump = Bump::new();
        let mut arena = ParseArena::new(&bump);
        let mut cache = ObjStmCache::new();

        let mut owned_jobs: Vec<(ObjId, Vec<u8>, Vec<FilterSpec>)> = Vec::new();
        for (id, entry) in doc.xref.entries.iter().enumerate() {
            if entry.is_free() {
                continue;
            }
            let Ok(val) = doc.load_object(ObjId(id as u32), &mut arena, &mut cache, &dec) else {
                continue;
            };
            let Some(stm_idx) = val.as_stream_idx() else {
                continue;
            };
            let Some(meta) = arena.stream_meta(stm_idx) else {
                continue;
            };
            let Some(filters) = build_filter_chain(&doc, meta.dict, &mut arena, &mut cache) else {
                continue;
            };
            let Ok(raw) = arena.resolve_stream(doc.data, meta) else {
                continue;
            };
            if raw.is_empty() {
                continue;
            }
            for f in &filters {
                match f.kind {
                    FilterKind::Brotli => brotli_streams += 1,
                    FilterKind::Flate => {
                        flate_streams += 1;
                        if f.predictor.predictor >= 10 {
                            predictor_streams += 1;
                        }
                    }
                    FilterKind::Dct => jpeg_streams += 1,
                    FilterKind::CcittFax => ccitt_streams += 1,
                    _ => {}
                }
            }
            owned_jobs.push((ObjId(id as u32), raw.to_vec(), filters));
        }

        let jobs: Vec<StreamJob<'_>> = owned_jobs
            .iter()
            .map(|(id, raw, filters)| StreamJob {
                obj_id: *id,
                raw: raw.as_slice(),
                filters: filters.clone(),
                expected_len: None,
            })
            .collect();

        // Try batch decompression; if a single corrupted stream in a fuzz test fails, verify individually
        match decompress_batch(&jobs, &limits) {
            Ok(map) => {
                total_streams += map.len();
            }
            Err(_) => {
                for job in &jobs {
                    match pedefeitor_codec::decode_filter_chain(
                        job.raw,
                        &job.filters,
                        None,
                        limits.max_stream_bytes,
                    ) {
                        Ok(_) => total_streams += 1,
                        Err(e) => {
                            eprintln!(
                                "Stream err in {} obj {}: {e}",
                                pdf_path.file_name().unwrap().to_string_lossy(),
                                job.obj_id.0
                            );
                            failed_streams += 1;
                        }
                    }
                }
            }
        }
    }

    eprintln!(
        "Stage 2 corpus codec summary: decoded={total_streams} failed={failed_streams} \
         flate={flate_streams} predictor10+={predictor_streams} brotli={brotli_streams} \
         jpeg={jpeg_streams} ccitt={ccitt_streams}"
    );
    assert!(total_streams >= 200, "expected >= 200 decoded streams");
    assert!(brotli_streams >= 1, "expected PDF 2.0 BrotliDecode streams");
    assert!(jpeg_streams >= 1, "expected DCTDecode JPEG streams");
    assert!(ccitt_streams >= 1, "expected CCITTFaxDecode streams");
    assert!(
        failed_streams * 50 <= total_streams,
        "too many stream failures: {failed_streams} / {total_streams}"
    );
}
