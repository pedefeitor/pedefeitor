use std::path::PathBuf;

use bumpalo::Bump;
use pedefeitor_core::{Atom, ObjId, RenderLimits};
use pedefeitor_parse::{
    BasicFlateDecompressor, ObjStmCache, ParseArena, PdfDocument, XRefKind, fuzz_parse,
};

#[test]
fn parse_real_world_corpus_100_plus_zero_panics() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.parent().unwrap().parent().unwrap();
    let ext_dir = root.join("tests/corpus_extended");
    let core_dir = root.join("tests/corpus");

    let mut pdfs: Vec<PathBuf> = Vec::new();
    for dir in [&ext_dir, &core_dir] {
        if let Ok(rd) = std::fs::read_dir(dir) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.extension().is_some_and(|e| e == "pdf") {
                    pdfs.push(p);
                }
            }
        }
    }
    pdfs.sort();
    pdfs.dedup();
    if pdfs.is_empty() {
        eprintln!(
            "Skipping external corpus parse test: neither {} nor {} is present",
            core_dir.display(),
            ext_dir.display()
        );
        return;
    }
    let has_full_external = pdfs.len() >= 100;

    let limits = RenderLimits::default();
    let dec = BasicFlateDecompressor;
    let mut parsed_ok = 0usize;
    let mut pages_ok = 0usize;
    let mut objstm_seen = 0usize;
    let mut fallback_used = 0usize;

    for pdf_path in &pdfs {
        let bytes = std::fs::read(pdf_path).expect("read corpus pdf");
        if let Ok(doc) = PdfDocument::open(&bytes, limits) {
            parsed_ok += 1;
            if doc.xref.used_linear_fallback {
                fallback_used += 1;
            }
            if doc
                .xref
                .entries
                .iter()
                .any(|e| e.kind() == XRefKind::InObjStm)
            {
                objstm_seen += 1;
            }
            if let Ok(pages) = doc.collect_pages(&dec)
                && !pages.is_empty()
            {
                pages_ok += 1;
                // Exercise loading first page object + resources into zero-copy ParseArena
                let bump = Bump::new();
                let mut arena = ParseArena::new(&bump);
                let mut cache = ObjStmCache::new();
                let page_val = doc.load_object(pages[0].obj_id, &mut arena, &mut cache, &dec);
                assert!(
                    page_val.is_ok(),
                    "Failed loading page 0 of {}: {:?}",
                    pdf_path.display(),
                    page_val.err()
                );
            }
        }
    }

    eprintln!(
        "Corpus summary: total={} opened={} pages_resolved={} objstm_pdfs={} linear_fallback={}",
        pdfs.len(),
        parsed_ok,
        pages_ok,
        objstm_seen,
        fallback_used
    );
    if has_full_external {
        assert!(
            parsed_ok >= 100,
            "Expected >= 100 PDFs opened cleanly, got {parsed_ok}"
        );
        assert!(
            pages_ok >= 100,
            "Expected >= 100 PDFs with resolved pages, got {pages_ok}"
        );
        assert!(
            objstm_seen >= 5,
            "Expected >= 5 PDFs with /ObjStm entries, got {objstm_seen}"
        );
    } else {
        assert_eq!(
            parsed_ok,
            pdfs.len(),
            "All synthetic corpus PDFs must parse cleanly"
        );
        assert_eq!(
            pages_ok,
            pdfs.len(),
            "All synthetic corpus PDFs must resolve pages"
        );
    }
}

#[test]
fn fuzz_parse_hostile_and_mutated_inputs_never_panic() {
    // Adversarial edge cases: cyclic /Prev, deep nesting, garbage bytes, truncated streams, huge numbers
    let hostile: &[&[u8]] = &[
        b"",
        b"%PDF-1.7\n",
        b"((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((",
        b"<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<",
        b"[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[",
        b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n2 0 obj\n<< /Type /Pages /Kids [2 0 R] /Count 1 >>\nendobj\nxref\n0 3\n0000000000 65535 f \n0000000009 00000 n \n0000000060 00000 n \ntrailer\n<< /Size 3 /Root 1 0 R /Prev 125 >>\nstartxref\n125\n%%EOF",
        b"%PDF-1.5\n1 0 obj << /Type /ObjStm /N 1000000000 /First 999999 /Length 4 >> stream\nabcd\nendstream endobj\n",
        b"999999999999999 0 obj << /Length -5 >> stream\x00\xff\xfe",
    ];
    for case in hostile {
        fuzz_parse(case);
    }

    // Deterministic PRNG mutation fuzzing over 500 synthetic/mutated buffers
    let mut seed: u64 = 0xDEADBEEF_CAFEBABEu64;
    let mut next_u8 = || -> u8 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as u8
    };
    let tokens: &[&[u8]] = &[
        b"%PDF-2.0\n",
        b"1 0 obj ",
        b"endobj\n",
        b"<< /Type /Pages /Kids [2 0 R] /Length 10 /Filter /FlateDecode >>",
        b"stream\n",
        b"\nendstream\n",
        b"xref\n0 2\n0000000000 65535 f \n0000000009 00000 n \n",
        b"trailer << /Root 1 0 R /Prev 0 >>\nstartxref\n0\n%%EOF",
        b"(nested (parens \\) \\\\ ))",
        b"<DE AD BE EF 0>",
        b"% comment\r\n",
    ];
    for i in 0..500 {
        let len = (next_u8() as usize % 256) + 1;
        let mut buf = Vec::with_capacity(len + 128);
        if i % 2 == 0 {
            for _ in 0..((next_u8() % 8) + 1) {
                let t = tokens[(next_u8() as usize) % tokens.len()];
                buf.extend_from_slice(t);
            }
            // Corrupt random bytes
            for _ in 0..4 {
                if !buf.is_empty() {
                    let pos = (next_u8() as usize) % buf.len();
                    buf[pos] = next_u8();
                }
            }
        } else {
            for _ in 0..len {
                buf.push(next_u8());
            }
        }
        fuzz_parse(&buf);
    }
}

#[test]
fn linear_fallback_recovers_missing_xref() {
    // Valid PDF objects with NO xref and NO startxref!
    let damaged = b"%PDF-1.4\n\
1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n\
2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 612 792] >>\nendobj\n\
3 0 obj\n<< /Type /Page /Parent 2 0 R /Contents 4 0 R >>\nendobj\n\
4 0 obj\n<< /Length 12 >>\nstream\n0 0 10 10 re\nendstream\nendobj\n";

    let doc = PdfDocument::open(damaged, RenderLimits::default()).expect("open damaged pdf");
    assert!(doc.xref.used_linear_fallback);
    assert_eq!(doc.xref.root_id, Some(ObjId(1)));
    let pages = doc
        .collect_pages(&BasicFlateDecompressor)
        .expect("collect pages");
    assert_eq!(pages.len(), 1);
    assert_eq!(pages[0].obj_id, ObjId(3));
    assert_eq!(pages[0].media_box.x1, 612.0);
    assert_eq!(pages[0].media_box.y1, 792.0);

    let bump = Bump::new();
    let mut arena = ParseArena::new(&bump);
    let mut cache = ObjStmCache::new();
    let p_obj = doc
        .load_object(ObjId(3), &mut arena, &mut cache, &BasicFlateDecompressor)
        .unwrap();
    let p_dict = p_obj.as_dict().unwrap();
    assert_eq!(
        arena.dict_get(p_dict, Atom::TYPE).and_then(|v| v.as_atom()),
        Some(Atom::PAGE)
    );
}
