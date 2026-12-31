use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use pedefeitor_parse::{StructuralIndex, scan_obj_headers_simd};

fn build_synthetic_pdf_stream(target_bytes: usize) -> Vec<u8> {
    let chunk = b"q 1 0 0 1 72 720 cm 0.2 0.4 0.8 rg 142.85 -0.5 m 720 400 l 10 20 30 40 re f BT /F1 12 Tf (Hello (nested \\) world)) Tj ET Q\n";
    let mut buf = Vec::with_capacity(target_bytes + chunk.len());
    while buf.len() < target_bytes {
        buf.extend_from_slice(chunk);
    }
    buf.truncate(target_bytes);
    buf
}

fn build_fast_path_stream(target_bytes: usize) -> Vec<u8> {
    let chunk = b"q 1 0 0 1 72 720 cm 0.2 0.4 0.8 rg 142.85 -0.5 m 720 400 l 10 20 30 40 re f S 12.5 34.25 56.75 78.125 90.0 100.5 c Q         \n";
    let mut buf = Vec::with_capacity(target_bytes + chunk.len());
    while buf.len() < target_bytes {
        buf.extend_from_slice(chunk);
    }
    buf.truncate(target_bytes);
    buf
}

fn bench_structural_indexer(c: &mut Criterion) {
    let fast_buf = build_fast_path_stream(1024 * 1024);
    let mixed_buf = build_synthetic_pdf_stream(1024 * 1024);

    let mut group = c.benchmark_group("stage1_simd_lexer");
    group.throughput(Throughput::Bytes(fast_buf.len() as u64));
    group.bench_function("structural_index_1MiB_fast_path", |b| {
        b.iter(|| black_box(StructuralIndex::build(black_box(&fast_buf))))
    });
    group.bench_function("structural_index_1MiB_mixed_strings", |b| {
        b.iter(|| black_box(StructuralIndex::build(black_box(&mixed_buf))))
    });
    group.bench_function("scan_obj_headers_1MiB", |b| {
        b.iter(|| black_box(scan_obj_headers_simd(black_box(&fast_buf), 1_000_000)))
    });
    group.finish();
}

criterion_group!(benches, bench_structural_indexer);
criterion_main!(benches);
