//! Deterministic Zero-Noise Instruction & L1/LL Cache Gates (`gungraun 0.20.0`, Linux / Valgrind).
//!
//! Benchmarks `parse_xref_and_dict`, `l1_ring_transduce_page`, and `compile_slug_glyph_batch`
//! under Callgrind + Cachegrind failing on `> 2.0%` instruction or L1 miss regressions.

#[cfg(not(target_os = "linux"))]
fn main() {}

#[cfg(target_os = "linux")]
use std::hint::black_box;
#[cfg(target_os = "linux")]
use std::io::Write;
#[cfg(target_os = "linux")]
use std::path::PathBuf;

#[cfg(target_os = "linux")]
use flate2::Compression;
#[cfg(target_os = "linux")]
use flate2::write::ZlibEncoder;
#[cfg(target_os = "linux")]
use gungraun::prelude::*;
#[cfg(target_os = "linux")]
use gungraun::{Cachegrind, CachegrindMetric, Callgrind, EventKind, LibraryBenchmarkConfig};
#[cfg(target_os = "linux")]
use pedefeitor_codec::L1InflateStream;
#[cfg(target_os = "linux")]
use pedefeitor_core::{Affine2DF64, RenderLimits};
#[cfg(target_os = "linux")]
use pedefeitor_glyph::{BandCurveAtlas, compile_outline_to_slug_bands};
#[cfg(target_os = "linux")]
use pedefeitor_parse::PdfDocument;
#[cfg(target_os = "linux")]
use pedefeitor_transduce::{
    CodecStreamDecompressor, GraphicsState, NoTransduceResources, StreamTransduceState,
    TransducedPage, transduce_l1_stream,
};

#[cfg(target_os = "linux")]
fn load_sample_pdf() -> Vec<u8> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/corpus/160F-2019.pdf");
    std::fs::read(p).expect("read 160F-2019.pdf")
}

#[cfg(target_os = "linux")]
fn build_flate_vector_stream() -> Vec<u8> {
    let mut raw = Vec::with_capacity(128 * 1024);
    raw.extend_from_slice(b"0.1 0.2 0.7 rg 1.0 w\n");
    for i in 0..2_000u32 {
        let x = 10.0 + ((i % 80) as f32) * 8.0;
        let y = 10.0 + ((i / 80) as f32) * 10.0;
        let _ = writeln!(raw, "{x:.1} {y:.1} 6.0 5.0 re f");
    }
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
    enc.write_all(&raw).unwrap();
    enc.finish().unwrap()
}

#[cfg(target_os = "linux")]
fn build_glyph_outlines() -> Vec<(Vec<u8>, Vec<f32>)> {
    let mut out = Vec::with_capacity(32);
    for i in 0..32usize {
        let r = 0.4 + (i % 5) as f32 * 0.015;
        let k = r * 0.552_284_8;
        let verbs = vec![0u8, 3, 3, 3, 3, 4];
        let coords = vec![
            0.5 + r,
            0.5,
            0.5 + r,
            0.5 + k,
            0.5 + k,
            0.5 + r,
            0.5,
            0.5 + r,
            0.5 - k,
            0.5 + r,
            0.5 - r,
            0.5 + k,
            0.5 - r,
            0.5,
            0.5 - r,
            0.5 - k,
            0.5 - k,
            0.5 - r,
            0.5,
            0.5 - r,
            0.5 + k,
            0.5 - r,
            0.5 + r,
            0.5 - k,
            0.5 + r,
            0.5,
        ];
        out.push((verbs, coords));
    }
    out
}

#[cfg(target_os = "linux")]
#[library_benchmark]
#[bench::pdf_160f(setup = load_sample_pdf)]
fn parse_xref_and_dict(bytes: Vec<u8>) -> usize {
    let dec = CodecStreamDecompressor;
    let doc = PdfDocument::open_with_decompressor(black_box(&bytes), RenderLimits::default(), &dec)
        .unwrap();
    let pages = doc.collect_pages(&dec).unwrap();
    black_box(pages.len())
}

#[cfg(target_os = "linux")]
#[library_benchmark]
#[bench::vectors_2k(setup = build_flate_vector_stream)]
fn l1_ring_transduce_page(compressed: Vec<u8>) -> usize {
    let (w, h) = (1024u32, 1024u32);
    let init_gs = GraphicsState::initial(Affine2DF64::IDENTITY, w, h);
    let atlas = BandCurveAtlas::new();
    let mut stream = L1InflateStream::new_flate(black_box(&compressed), 32 * 1024 * 1024);
    let mut state = StreamTransduceState::new(init_gs);
    let mut page = TransducedPage::new(w, h);
    transduce_l1_stream(
        &mut stream,
        &mut state,
        &NoTransduceResources,
        &atlas,
        &mut page,
        &RenderLimits::default(),
    )
    .unwrap();
    black_box(page.instances.len())
}

#[cfg(target_os = "linux")]
#[library_benchmark]
#[bench::cubics_32(setup = build_glyph_outlines)]
fn compile_slug_glyph_batch(outlines: Vec<(Vec<u8>, Vec<f32>)>) -> usize {
    let mut total_bands = 0usize;
    for (v, c) in &outlines {
        if let Some(s) = compile_outline_to_slug_bands(black_box(v), black_box(c)) {
            total_bands += s.bands.len();
        }
    }
    black_box(total_bands)
}

#[cfg(target_os = "linux")]
library_benchmark_group!(
    name = pedefeitor_ci_gates;
    benchmarks = parse_xref_and_dict, l1_ring_transduce_page, compile_slug_glyph_batch
);

#[cfg(target_os = "linux")]
main!(
    config = LibraryBenchmarkConfig::default()
        .tool(Callgrind::default().soft_limits([
            (EventKind::Ir, 2.0),
            (EventKind::L1hits, -2.0),
            (EventKind::LLhits, -2.0),
        ]))
        .tool(Cachegrind::default().soft_limits([
            (CachegrindMetric::Ir, 2.0),
            (CachegrindMetric::D1mr, 2.0),
        ]));
    library_benchmark_groups = pedefeitor_ci_gates
);
