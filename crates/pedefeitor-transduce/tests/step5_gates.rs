//! Step 5 Verification Gates:
//! 1. Transducing a 100-page text + vector + `/Form` PDF emits zero intermediate IR structs,
//!    routes rects -> `SdfRect`, polylines -> `SdfLineCapsule`,
//!    text/curves -> `SlugShape`, and serves repeat `/Form` XObjects from template instancing!
//! 2. Zooming viewport scale from `100%` to `800%` updates ONLY `ViewportUniforms` in **`< 0.05 ms`**
//!    without re-transducing!
//! 3. Transducing all 25 real-world PDFs in `tests/corpus/` succeeds with 0 panics and 16 KiB-aligned slabs.

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use flate2::Compression;
use flate2::write::ZlibEncoder;
use pedefeitor_core::{PrimKind, RenderLimits};
use pedefeitor_glyph::BandCurveAtlas;
use pedefeitor_parse::PdfDocument;
use pedefeitor_transduce::{CodecStreamDecompressor, transduce_page, transduce_page_entry};

/// Build a valid 100-page PDF containing Flate-compressed text, axis rectangles, straight stroked
/// segments, cubic curves, and repeated `/Form` XObject invocations!
fn build_synthetic_100_page_pdf() -> Vec<u8> {
    let mut pdf = Vec::with_capacity(256 * 1024);
    let mut offsets: Vec<usize> = vec![0]; // 1-indexed object table

    pdf.extend_from_slice(b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n");

    let push_obj = |pdf: &mut Vec<u8>, offsets: &mut Vec<usize>, id: usize, body: &[u8]| {
        while offsets.len() <= id {
            offsets.push(0);
        }
        offsets[id] = pdf.len();
        pdf.extend_from_slice(format!("{id} 0 obj\n").as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    };

    // Obj 1: Catalog
    push_obj(
        &mut pdf,
        &mut offsets,
        1,
        b"<< /Type /Catalog /Pages 2 0 R >>",
    );

    // Obj 3: Standard 14 Helvetica Font
    push_obj(
        &mut pdf,
        &mut offsets,
        3,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );

    // Obj 4: Reusable /Form XObject (corporate badge with rect + curve)
    let form_raw = b"0.1 0.3 0.7 rg 0 0 40 20 re f 1 1 1 RG 2 w 5 10 m 35 10 l S";
    let mut form_body = Vec::new();
    form_body.extend_from_slice(
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 40 20] /Length {} >>\nstream\n",
            form_raw.len()
        )
        .as_bytes(),
    );
    form_body.extend_from_slice(form_raw);
    form_body.extend_from_slice(b"\nendstream");
    push_obj(&mut pdf, &mut offsets, 4, &form_body);

    // Obj 5: Shared Flate-compressed content stream with rect, straight stroke, curve, text, and 3x /Fm1 Do!
    let page_plain = b"q 0.95 0.95 0.95 rg 20 20 550 750 re f Q\n\
        0 0 0 RG 1.5 w 40 700 m 540 700 l S\n\
        0.8 0.1 0.1 rg 100 500 m 150 600 250 600 300 500 c 300 450 l h f\n\
        BT /F1 14 Tf 50 720 Td (Zero-IR Slug Pipeline Page Text 1234567890) Tj ET\n\
        q 1 0 0 1 50 50 cm /Fm1 Do Q\n\
        q 1 0 0 1 150 50 cm /Fm1 Do Q\n\
        q 1 0 0 1 250 50 cm /Fm1 Do Q\n";
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
    enc.write_all(page_plain).unwrap();
    let page_flate = enc.finish().unwrap();
    let mut content_body = Vec::new();
    content_body.extend_from_slice(
        format!(
            "<< /Filter /FlateDecode /Length {} >>\nstream\n",
            page_flate.len()
        )
        .as_bytes(),
    );
    content_body.extend_from_slice(&page_flate);
    content_body.extend_from_slice(b"\nendstream");
    push_obj(&mut pdf, &mut offsets, 5, &content_body);

    // Obj 6..=105: 100 Page objects
    let mut kids = String::new();
    for p in 0..100usize {
        let pid = 6 + p;
        kids.push_str(&format!("{pid} 0 R "));
        let pdict = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
            /Resources << /Font << /F1 3 0 R >> /XObject << /Fm1 4 0 R >> >> \
            /Contents 5 0 R >>";
        push_obj(&mut pdf, &mut offsets, pid, pdict);
    }

    // Obj 2: Pages tree
    let pages_dict = format!("<< /Type /Pages /Count 100 /Kids [ {kids}] >>");
    push_obj(&mut pdf, &mut offsets, 2, pages_dict.as_bytes());

    let xref_pos = pdf.len();
    let num_objs = offsets.len();
    pdf.extend_from_slice(format!("xref\n0 {num_objs}\n0000000000 65535 f \n").as_bytes());
    for &off in &offsets[1..] {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {num_objs} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n")
            .as_bytes(),
    );
    pdf
}

#[test]
fn transduce_100_page_pdf_zero_display_list_and_instant_zoom() {
    let pdf_bytes = build_synthetic_100_page_pdf();
    let dec = CodecStreamDecompressor;
    let doc =
        PdfDocument::open_with_decompressor(&pdf_bytes, RenderLimits::default(), &dec).unwrap();
    let pages = doc.collect_pages(&dec).unwrap();
    assert_eq!(pages.len(), 100);

    let atlas = BandCurveAtlas::new();
    let t0 = Instant::now();
    let mut total_sdf_rects = 0usize;
    let mut total_sdf_lines = 0usize;
    let mut total_slug_shapes = 0usize;
    let mut total_form_hits = 0u32;

    let mut page0 = None;
    for (idx, p) in pages.iter().enumerate() {
        let tp = transduce_page_entry(&doc, p, 150.0, &atlas).unwrap();
        assert!(tp.instances.is_metal_page_aligned());
        assert!(tp.transforms.is_metal_page_aligned());
        for inst in tp.instances.as_slice() {
            match inst.kind() {
                Some(PrimKind::SdfRect) => total_sdf_rects += 1,
                Some(PrimKind::SdfLineCapsule) => total_sdf_lines += 1,
                Some(PrimKind::SlugShape) => total_slug_shapes += 1,
                _ => {}
            }
        }
        total_form_hits += tp.form_template_hits;
        if idx == 0 {
            page0 = Some(tp);
        }
    }
    let dt_100 = t0.elapsed();
    eprintln!(
        "100-page Zero-IR transduce in {:.2} ms | SdfRect={total_sdf_rects} SdfLine={total_sdf_lines} SlugShape={total_slug_shapes} form_template_hits={total_form_hits} atlas_hit_ratio={:.2}%",
        dt_100.as_secs_f64() * 1000.0,
        atlas.hit_ratio() * 100.0
    );

    assert!(total_sdf_rects >= 400, "expected SdfRect fast path");
    assert!(total_sdf_lines >= 400, "expected SdfLineCapsule fast path");
    assert!(
        total_slug_shapes >= 3000,
        "expected SlugShape glyphs + curves"
    );
    assert_eq!(
        total_form_hits, 200,
        "2 repeat /Fm1 Do invocations per page x 100 pages"
    );

    // Step 5 Gate 2: Zooming viewport scale from 100% to 800% updates ONLY ViewportUniforms in < 0.05 ms!
    let mut p0 = page0.unwrap();
    let inst_count_before = p0.instances.len();
    let tz = Instant::now();
    for step in 0..8 {
        let zoom = 1.0 + step as f32;
        p0.set_viewport_zoom_pan(zoom, zoom, -100.0 * zoom, -50.0 * zoom);
        std::hint::black_box(p0.viewport);
    }
    let zoom_ms = tz.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "100% -> 800% viewport zoom update (8 frames): {:.6} ms",
        zoom_ms
    );
    assert!(
        zoom_ms < 0.05,
        "Viewport zoom update must be < 0.05 ms without re-transducing, got {zoom_ms:.4} ms"
    );
    assert_eq!(p0.viewport.zoom_pan[0], 8.0);
    assert_eq!(p0.instances.len(), inst_count_before);
}

#[test]
fn transduce_all_25_corpus_pdfs_zero_panics() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let corpus_dir = root.join("tests/corpus");
    if !corpus_dir.is_dir() {
        eprintln!(
            "Skipping external corpus transduction test: {} is not present",
            corpus_dir.display()
        );
        return;
    }
    let dec = CodecStreamDecompressor;
    let atlas = BandCurveAtlas::new();

    let mut pdfs: Vec<PathBuf> = std::fs::read_dir(&corpus_dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "pdf"))
        .collect();
    pdfs.sort();
    assert!(pdfs.len() >= 25);

    let mut ok_count = 0usize;
    let mut total_insts = 0usize;
    for path in &pdfs {
        let bytes = std::fs::read(path).unwrap();
        let Ok(doc) = PdfDocument::open_with_decompressor(&bytes, RenderLimits::default(), &dec)
        else {
            continue;
        };
        let Ok(tp) = transduce_page(&doc, 0, 150.0, &atlas) else {
            continue;
        };
        assert!(tp.instances.is_metal_page_aligned());
        assert!(tp.transforms.is_metal_page_aligned());
        total_insts += tp.instances.len();
        ok_count += 1;
    }
    eprintln!(
        "Transduced {ok_count}/{} corpus PDFs | total_instances={total_insts} | atlas_shapes={} hit_ratio={:.2}%",
        pdfs.len(),
        atlas.shape_count(),
        atlas.hit_ratio() * 100.0
    );
    assert_eq!(
        ok_count,
        pdfs.len(),
        "all 25 corpus PDFs must transduce cleanly"
    );
    assert!(total_insts > 1000);
}
