//! Isolated Zero-Allocation Gate (`harness = false` — zero test-harness thread noise!).
//!
//! Warms up `L1InflateStream`, `PageAlignedSlab<PrimitiveInstance>`, `StreamTransduceState`,
//! and `BandCurveAtlas` on Page 1 (repeated fonts + 50,000 vector operators), resets thread-local
//! `ALLOC_COUNT` and `ALLOC_BYTES`, and transduces Page 2.
//!
//! **Hard Gate:** `ALLOC_COUNT == 0` AND `ALLOC_BYTES == 0`!
//! Supports `--features dhat-heap` for full `dhat 0.3.3` heap-profiling verification as well.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::io::Write;

use flate2::Compression;
use flate2::write::ZlibEncoder;
use pedefeitor_codec::L1InflateStream;
use pedefeitor_core::{Affine2DF64, PrimitiveInstance, RenderLimits};
use pedefeitor_glyph::BandCurveAtlas;
use pedefeitor_transduce::{
    GraphicsState, StreamTransduceState, TransduceResources, TransducedPage, transduce_l1_stream,
};

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<u64> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<u64> = const { Cell::new(0) };
}

struct CountingAlloc;

#[cfg(feature = "dhat-heap")]
static DHAT_INNER: dhat::Alloc = dhat::Alloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACKING.with(|t| {
            if t.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
                ALLOC_BYTES.with(|b| b.set(b.get() + layout.size() as u64));
            }
        });
        #[cfg(feature = "dhat-heap")]
        {
            unsafe { DHAT_INNER.alloc(layout) }
        }
        #[cfg(not(feature = "dhat-heap"))]
        {
            unsafe { System.alloc(layout) }
        }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        #[cfg(feature = "dhat-heap")]
        unsafe {
            DHAT_INNER.dealloc(ptr, layout)
        }
        #[cfg(not(feature = "dhat-heap"))]
        unsafe {
            System.dealloc(ptr, layout)
        }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACKING.with(|t| {
            if t.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
                ALLOC_BYTES.with(|b| b.set(b.get() + new_size as u64));
            }
        });
        #[cfg(feature = "dhat-heap")]
        {
            unsafe { DHAT_INNER.realloc(ptr, layout, new_size) }
        }
        #[cfg(not(feature = "dhat-heap"))]
        {
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

/// Minimal steady-state font/glyph resource provider exercising `BandCurveAtlas` hits
/// (`Tj` + `TJ` runs) alongside 50,000 vector operators with ZERO heap allocations!
struct SteadyStateFontResources {
    glyph_hashes: [u64; 128],
}

impl SteadyStateFontResources {
    fn new(atlas: &BandCurveAtlas) -> Self {
        let mut hashes = [0u64; 128];
        // Pre-register printable ASCII contours in object space (`BandCurveAtlas`)
        for (ch, slot) in hashes.iter_mut().enumerate().skip(32).take(95) {
            let h = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(ch as u64 + 1);
            let s = 0.05 + ((ch % 7) as f32) * 0.01;
            let verbs = [0u8, 2, 2, 2, 2, 4];
            let coords = [
                0.5, s, 0.95, s, 0.95, 0.5, 0.95, 0.95, 0.5, 0.95, s, 0.95, s, 0.5, s, s, 0.5, s,
            ];
            let _ = atlas.get_or_insert_outline(h, &verbs, &coords);
            *slot = h;
        }
        Self {
            glyph_hashes: hashes,
        }
    }
}

impl TransduceResources for SteadyStateFontResources {
    fn resolve_font(&self, _name: &[u8]) -> Option<u32> {
        Some(1)
    }

    fn emit_text_bytes(
        &self,
        _font_id: u32,
        decoded_bytes: &[u8],
        gs: &mut GraphicsState,
        _oc_hidden: bool,
        _text_clip: &mut pedefeitor_transduce::stream::TextClipAccum,
        atlas: &BandCurveAtlas,
        page: &mut TransducedPage,
    ) -> pedefeitor_core::Result<()> {
        let fsize = gs.text.font_size as f64;
        let hscale = gs.text.horiz_scale as f64;
        let color = PrimitiveInstance::pack_straight_rgba8(
            (gs.fill_rgb[0] * 255.0) as u8,
            (gs.fill_rgb[1] * 255.0) as u8,
            (gs.fill_rgb[2] * 255.0) as u8,
            (gs.fill_alpha * 255.0) as u8,
        );
        for &b in decoded_bytes {
            let idx = (b as usize).min(127);
            let h = self.glyph_hashes[idx];
            if h != 0
                && let Some((header_idx, bbox_em)) = atlas.get(h)
            {
                let trm = gs.ctm.pre_concat(gs.text.tm).pre_concat(Affine2DF64::new(
                    fsize * hscale,
                    0.0,
                    0.0,
                    fsize,
                    0.0,
                    gs.text.rise as f64,
                ));
                page.emit_slug_shape(
                    header_idx,
                    bbox_em,
                    trm.to_f32(),
                    gs.scissor,
                    gs.blend_mode,
                    gs.group_slot,
                    color,
                    false,
                    false,
                    gs.fill_alpha,
                );
            }
            gs.text.tm = gs
                .text
                .tm
                .pre_concat(Affine2DF64::translate(0.55 * fsize * hscale, 0.0));
        }
        Ok(())
    }
}

/// Build a compressed PDF content stream containing >50,000 vector operators (`re`, `f`, `m`, `l`, `S`, `rg`)
/// plus repeated `BT ... Tf ... Tj ... TJ ... ET` text runs!
fn build_50k_operator_flate_stream() -> Vec<u8> {
    let mut raw = Vec::with_capacity(1_600_000);
    // 10,500 iterations x 5 vector ops = 52,500 vector operators
    raw.extend_from_slice(b"0.15 0.25 0.65 rg 0.1 0.1 0.1 RG 1.25 w\n");
    for i in 0..10_500u32 {
        let x = 20.0 + ((i % 100) as f32) * 10.0;
        let y = 20.0 + ((i / 100) as f32) * 12.0;
        let _ = writeln!(raw, "{x:.1} {y:.1} 8.0 6.0 re f");
        let _ = writeln!(raw, "{x:.1} {y:.1} m {:.1} {:.1} l S", x + 8.0, y + 6.0);
    }
    // 100 repeated text runs (`BT ... Tf ... Td ... Tj / TJ ... ET`)
    for r in 0..100u32 {
        let y = 40.0 + (r as f32) * 14.0;
        let _ = writeln!(
            raw,
            "BT /F1 11 Tf 1 0 0 1 36 {y:.1} Tm (Pedefeitor Zero-IR Slug Pipeline) Tj [(Zero) -20 (Alloc) -15 (Gate)] TJ ET"
        );
    }
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
    enc.write_all(&raw).unwrap();
    enc.finish().unwrap()
}

fn main() {
    #[cfg(feature = "dhat-heap")]
    let _profiler = dhat::Profiler::new_heap();

    let (w, h) = (1275u32, 1650u32);
    let flate_stream = build_50k_operator_flate_stream();
    let atlas = BandCurveAtlas::new();
    let res = SteadyStateFontResources::new(&atlas);
    let limits = RenderLimits {
        max_content_ops: 2_000_000,
        ..RenderLimits::default()
    };

    let base_ctm = Affine2DF64::new(1.0, 0.0, 0.0, 1.0, 0.0, 0.0);
    let init_gs = GraphicsState::initial(base_ctm, w, h);

    // Pre-allocate & warm up Page 1 (L1InflateStream + StreamTransduceState + TransducedPage + BandCurveAtlas)
    let mut stream = L1InflateStream::new_flate(&flate_stream, 64 * 1024 * 1024);
    let mut state = StreamTransduceState::new(init_gs.clone());
    let mut page = TransducedPage::new(w, h);
    transduce_l1_stream(&mut stream, &mut state, &res, &atlas, &mut page, &limits)
        .expect("page 1 warmup transduce");
    state.finish(&mut page);

    let warmup_ops = state.ops_executed;
    let warmup_insts = page.instances.len();
    assert!(
        warmup_ops >= 50_000,
        "expected >= 50,000 vector+text operators, got {warmup_ops}"
    );
    assert!(warmup_insts >= 20_000);

    // Reset reusable buffers (keeping 16 KiB-aligned capacities) & enable strict allocation tracking!
    stream.reset_flate(&flate_stream, 64 * 1024 * 1024);
    state.reset_retaining_capacity(init_gs);
    page.reset_retaining_capacity(w, h);

    ALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACKING.with(|t| t.set(true));

    // Steady-State Page 2 Transduction: MUST perform 0 heap allocations and 0 allocated bytes!
    transduce_l1_stream(&mut stream, &mut state, &res, &atlas, &mut page, &limits)
        .expect("page 2 steady-state transduce");
    state.finish(&mut page);

    TRACKING.with(|t| t.set(false));

    let allocs = ALLOC_COUNT.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    assert_eq!(state.ops_executed, warmup_ops);
    assert_eq!(page.instances.len(), warmup_insts);

    eprintln!(
        "zero_alloc_gate PASS: ops={} instances={} steady_state_allocs={} steady_state_bytes={}",
        state.ops_executed,
        page.instances.len(),
        allocs,
        bytes
    );
    assert_eq!(
        allocs, 0,
        "HARD GATE VIOLATION: steady-state page 2 transduction performed {allocs} heap allocations ({bytes} bytes)"
    );
    assert_eq!(
        bytes, 0,
        "HARD GATE VIOLATION: steady-state page 2 transduction allocated {bytes} bytes"
    );
}
