//! Fast Native Microbenchmarks (`divan 0.1.21`) with integrated `divan::AllocProfiler`:
//! 1. `bench_neon_nibble_lexer_64b` (`BytesCount` + 0 allocs)
//! 2. `bench_swar_fixed_float` (`ItemsCount`)
//! 3. `bench_l1_ring_transduce` (100k-operator PDF stream -> `PrimitiveInstance` slab, `BytesCount`, 0 allocs)
//! 4. `bench_slug_cubic_to_fp16_bands` (`skrifa` glyph batch + complex CAD bezier contour, `ItemsCount`)
//! 5. `bench_jpeg_scale_quarter` (`zune-jpeg` `JpegScale::Quarter` vs `Full`)

use std::io::Write;
use std::path::PathBuf;

use divan::counter::{BytesCount, ItemsCount};
use flate2::Compression;
use flate2::write::ZlibEncoder;
use pedefeitor_codec::{L1InflateStream, decode_jpeg_scaled};
use pedefeitor_core::{Affine2DF64, RenderLimits};
use pedefeitor_glyph::{BandCurveAtlas, compile_outline_to_slug_bands};
use pedefeitor_parse::{StructuralIndex, parse_f32_fast};
use pedefeitor_transduce::{
    GraphicsState, NoTransduceResources, StreamTransduceState, TransducedPage, transduce_l1_stream,
};

#[global_allocator]
static ALLOC: divan::AllocProfiler = divan::AllocProfiler::system();

fn main() {
    divan::main();
}

#[divan::bench]
fn bench_neon_nibble_lexer_64b(bencher: divan::Bencher) {
    let sample = b"q 1 0 0 1 72.25 720.5 cm 0.1 0.2 0.8 rg 10 20 300 400 re f Q\n";
    let mut buf = Vec::with_capacity(1024 * 1024);
    while buf.len() < 1024 * 1024 {
        buf.extend_from_slice(sample);
    }
    buf.truncate(1024 * 1024);
    let mut out = Vec::with_capacity(buf.len() / 64 + 1);

    bencher.counter(BytesCount::of_slice(&buf)).bench_local(|| {
        StructuralIndex::build_into(divan::black_box(&buf), &mut out);
        divan::black_box(out.len())
    });
}

#[divan::bench]
fn bench_swar_fixed_float(bencher: divan::Bencher) {
    let tokens: &[&[u8]] = &[
        b"142.85",
        b"-0.5",
        b"720",
        b"0.0012",
        b"-9876.54",
        b"12.345",
        b"0",
        b"1.0",
        b"-42.75",
        b"314.159",
    ];
    let mut batch: Vec<&[u8]> = Vec::with_capacity(10_000);
    for i in 0..10_000 {
        batch.push(tokens[i % tokens.len()]);
    }

    bencher
        .counter(ItemsCount::new(batch.len()))
        .bench_local(|| {
            let mut acc = 0.0f32;
            for &tok in &batch {
                if let Some(v) = parse_f32_fast(divan::black_box(tok)) {
                    acc += v;
                }
            }
            divan::black_box(acc)
        });
}

#[divan::bench]
fn bench_l1_ring_transduce(bencher: divan::Bencher) {
    let mut raw = Vec::with_capacity(3_000_000);
    raw.extend_from_slice(b"0.2 0.4 0.8 rg 0.1 0.1 0.1 RG 1.0 w\n");
    // 25,000 iterations x 4 operators (`re`, `f`, `m`, `l`, `S` = 125k ops)
    for i in 0..20_000u32 {
        let x = 10.0 + ((i % 100) as f32) * 10.0;
        let y = 10.0 + ((i / 100) as f32) * 8.0;
        let _ = writeln!(raw, "{x:.1} {y:.1} 6.0 4.0 re f");
        let _ = writeln!(raw, "{x:.1} {y:.1} m {:.1} {:.1} l S", x + 6.0, y + 4.0);
    }
    let raw_len = raw.len();
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
    enc.write_all(&raw).unwrap();
    let compressed = enc.finish().unwrap();

    let (w, h) = (1275u32, 1650u32);
    let init_gs = GraphicsState::initial(Affine2DF64::IDENTITY, w, h);
    let limits = RenderLimits {
        max_content_ops: 500_000,
        ..RenderLimits::default()
    };
    let atlas = BandCurveAtlas::new();
    let mut stream = L1InflateStream::new_flate(&compressed, 64 * 1024 * 1024);
    let mut state = StreamTransduceState::new(init_gs.clone());
    let mut page = TransducedPage::new(w, h);
    // Warm up slab capacities so benchmark measures steady-state 0-alloc throughput!
    transduce_l1_stream(
        &mut stream,
        &mut state,
        &NoTransduceResources,
        &atlas,
        &mut page,
        &limits,
    )
    .unwrap();

    bencher.counter(BytesCount::new(raw_len)).bench_local(|| {
        stream.reset_flate(&compressed, 64 * 1024 * 1024);
        state.reset_retaining_capacity(init_gs.clone());
        page.reset_retaining_capacity(w, h);
        transduce_l1_stream(
            &mut stream,
            &mut state,
            &NoTransduceResources,
            &atlas,
            &mut page,
            &limits,
        )
        .unwrap();
        divan::black_box(page.instances.len())
    });
}

#[divan::bench]
fn bench_slug_cubic_to_fp16_bands(bencher: divan::Bencher) {
    // 64 multi-cubic glyph + CAD contours
    let mut outlines: Vec<(Vec<u8>, Vec<f32>)> = Vec::with_capacity(64);
    for i in 0..64usize {
        let mut verbs = Vec::new();
        let mut coords = Vec::new();
        let r = 0.42 + (i % 5) as f32 * 0.01;
        let k = r * 0.552_284_8;
        verbs.push(0);
        coords.extend_from_slice(&[0.5 + r, 0.5]);
        verbs.push(3);
        coords.extend_from_slice(&[0.5 + r, 0.5 + k, 0.5 + k, 0.5 + r, 0.5, 0.5 + r]);
        verbs.push(3);
        coords.extend_from_slice(&[0.5 - k, 0.5 + r, 0.5 - r, 0.5 + k, 0.5 - r, 0.5]);
        verbs.push(3);
        coords.extend_from_slice(&[0.5 - r, 0.5 - k, 0.5 - k, 0.5 - r, 0.5, 0.5 - r]);
        verbs.push(3);
        coords.extend_from_slice(&[0.5 + k, 0.5 - r, 0.5 + r, 0.5 - k, 0.5 + r, 0.5]);
        verbs.push(4);
        outlines.push((verbs, coords));
    }

    bencher
        .counter(ItemsCount::new(outlines.len()))
        .bench_local(|| {
            let mut max_curves = 0u16;
            for (v, c) in &outlines {
                if let Some(s) =
                    compile_outline_to_slug_bands(divan::black_box(v), divan::black_box(c))
                {
                    for b in &s.bands {
                        max_curves = max_curves.max(b[0]);
                    }
                }
            }
            divan::black_box(max_curves)
        });
}

fn load_corpus_jpeg() -> Vec<u8> {
    let pdf_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/corpus/22060_A1_01_Plans.pdf");
    if let Ok(bytes) = std::fs::read(pdf_path) {
        let mut pos = 0usize;
        while let Some(rel) = bytes[pos..]
            .windows(3)
            .position(|w| w == [0xFF, 0xD8, 0xFF])
        {
            let start = pos + rel;
            if let Some(end_rel) = bytes[start..].windows(2).position(|w| w == [0xFF, 0xD9]) {
                let end = start + end_rel + 2;
                if end - start > 50_000 {
                    return bytes[start..end].to_vec();
                }
            }
            pos = start + 3;
        }
    }
    Vec::new()
}

#[divan::bench(args = ["quarter", "full"])]
fn bench_jpeg_scale_quarter(bencher: divan::Bencher, mode: &str) {
    let jpeg = load_corpus_jpeg();
    if jpeg.is_empty() {
        return;
    }
    let (req_w, req_h) = if mode == "quarter" {
        (512u32, 512u32)
    } else {
        (4096u32, 4096u32)
    };
    bencher
        .counter(BytesCount::of_slice(&jpeg))
        .bench_local(|| {
            let dec = decode_jpeg_scaled(divan::black_box(&jpeg), req_w, req_h, 64 * 1024 * 1024)
                .unwrap();
            divan::black_box(dec.data.len())
        });
}
