//! Step 8 Criterion v2 Benchmark Suite:
//! 1. Text-heavy Zero-IR transduction (`160F-2019.pdf`, warm `BandCurveAtlas`)
//! 2. Dense vector / CAD Zero-IR transduction (`Brotli-Prototype-FileA.pdf`, 12,347 instances)
//! 3. Scanned JPEG reduced-IDCT decode (`22060_A1_01_Plans.pdf` @ 150 DPI)
//! 4. 120 Hz live interactive viewport zoom (`100% -> 800%` uniform update, zero re-transduction!)

use std::hint::black_box;
use std::path::PathBuf;

use criterion::{Criterion, criterion_group, criterion_main};
use pedefeitor_core::{PdfBuffer, RenderLimits};
use pedefeitor_glyph::BandCurveAtlas;
use pedefeitor_parse::PdfDocument;
use pedefeitor_transduce::{CodecStreamDecompressor, transduce_page};
use pedefeitor_wgpu::WgpuAnalyticalRenderer;

fn corpus_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/corpus")
        .join(name)
}

fn bench_v2_workloads(c: &mut Criterion) {
    let dec = CodecStreamDecompressor;
    let limits = RenderLimits::default();
    let atlas = BandCurveAtlas::new();

    // 1. Text-heavy Zero-IR transduction (`160F-2019.pdf`, 2,474 instances)
    let text_buf = PdfBuffer::open_file(corpus_path("160F-2019.pdf")).unwrap();
    let text_doc = PdfDocument::open_with_decompressor(text_buf.as_slice(), limits, &dec).unwrap();
    let _ = transduce_page(&text_doc, 0, 150.0, &atlas).unwrap(); // warm object-space Slug atlas
    c.bench_function("v2_transduce_text_160F_2019_150dpi", |b| {
        b.iter(|| {
            let p = transduce_page(black_box(&text_doc), 0, 150.0, &atlas).unwrap();
            black_box(p.instances.len())
        })
    });

    // 2. Dense vector / CAD Zero-IR transduction (`Brotli-Prototype-FileA.pdf`, 12,347 instances)
    let cad_buf = PdfBuffer::open_file(corpus_path("Brotli-Prototype-FileA.pdf")).unwrap();
    let cad_doc = PdfDocument::open_with_decompressor(cad_buf.as_slice(), limits, &dec).unwrap();
    let mut cad_page = transduce_page(&cad_doc, 0, 150.0, &atlas).unwrap();
    c.bench_function("v2_transduce_cad_vector_brotli_150dpi", |b| {
        b.iter(|| {
            let p = transduce_page(black_box(&cad_doc), 0, 150.0, &atlas).unwrap();
            black_box(p.instances.len())
        })
    });

    // 3. Scanned architectural JPEG reduced-IDCT transduction (`22060_A1_01_Plans.pdf`)
    let scan_buf = PdfBuffer::open_file(corpus_path("22060_A1_01_Plans.pdf")).unwrap();
    let scan_doc = PdfDocument::open_with_decompressor(scan_buf.as_slice(), limits, &dec).unwrap();
    let _ = transduce_page(&scan_doc, 0, 150.0, &atlas).unwrap();
    c.bench_function("v2_transduce_scanned_jpeg_plans_150dpi", |b| {
        b.iter(|| {
            let p = transduce_page(black_box(&scan_doc), 0, 150.0, &atlas).unwrap();
            black_box(p.instances.len())
        })
    });

    // 4. 120 Hz live interactive viewport zoom (`100% -> 800%` uniform update — zero re-transduce!)
    c.bench_function("v2_120hz_live_zoom_100_to_800pct", |b| {
        b.iter(|| {
            for step in 1..=8u32 {
                let z = step as f32;
                cad_page.set_viewport_zoom_pan(z, z, -120.0 * z, -80.0 * z);
                black_box(&cad_page.viewport);
            }
        })
    });

    // 5. Full end-to-end WGPU render (`160F-2019.pdf` @ 150 DPI, 1 instanced draw call!)
    if let Ok(gpu) = WgpuAnalyticalRenderer::new_blocking() {
        let text_page = transduce_page(&text_doc, 0, 150.0, &atlas).unwrap();
        let snap = atlas.snapshot();
        c.bench_function("v2_wgpu_render_160F_2019_150dpi", |b| {
            b.iter(|| {
                let (fb, stats) = gpu.render_page_rgba(black_box(&text_page), &snap).unwrap();
                black_box((fb.len(), stats.hw_instanced_draws))
            })
        });
    }
}

criterion_group!(benches, bench_v2_workloads);
criterion_main!(benches);
