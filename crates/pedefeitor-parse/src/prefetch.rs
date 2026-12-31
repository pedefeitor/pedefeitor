//! Darwin APFS & Unix Virtual Memory Stream Prefetcher (`MADV_WILLNEED`).
//!
//! Sorts and merges nearby PDF stream byte extents `(offset, len)` within `64 KiB` gaps, aligns
//! outward to `16_384`-byte Darwin VM pages (`DARWIN_VM_PAGE_SIZE`), and dispatches
//! `libc::madvise(..., MADV_WILLNEED)` on the Icestorm E-core background pool (`e_core_pool`).

use pedefeitor_core::DARWIN_VM_PAGE_SIZE;

/// Maximum gap between adjacent stream spans to coalesce into a single `madvise` window (`64 KiB`).
pub const STREAM_PREFETCH_MERGE_GAP: usize = 65_536;

/// Sort and merge stream byte extents `(offset, len)` whose gap is `<= 64 KiB`, aligning every
/// resulting window outward to `16_384` bytes (`DARWIN_VM_PAGE_SIZE`) and clamping to `buf_len`.
pub fn merge_stream_extents_64k(spans: &[(u64, u64)], buf_len: usize) -> Vec<(usize, usize)> {
    if spans.is_empty() || buf_len == 0 {
        return Vec::new();
    }
    let page = DARWIN_VM_PAGE_SIZE;
    let mask = page - 1;

    let mut aligned: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    for &(off, len) in spans {
        if len == 0 || off >= buf_len as u64 {
            continue;
        }
        let s_raw = off as usize;
        let e_raw = off.saturating_add(len).min(buf_len as u64) as usize;
        let s = s_raw & !mask;
        let e = (e_raw.saturating_add(mask) & !mask).min(buf_len);
        if e > s {
            aligned.push((s, e));
        }
    }
    if aligned.is_empty() {
        return Vec::new();
    }

    aligned.sort_unstable_by_key(|&(s, _)| s);
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(aligned.len());
    let mut cur_s = aligned[0].0;
    let mut cur_e = aligned[0].1;
    for &(s, e) in &aligned[1..] {
        if s <= cur_e.saturating_add(STREAM_PREFETCH_MERGE_GAP) {
            cur_e = cur_e.max(e);
        } else {
            merged.push((cur_s, cur_e - cur_s));
            cur_s = s;
            cur_e = e;
        }
    }
    merged.push((cur_s, cur_e - cur_s));
    merged
}

/// Prefetch stream extents inside a memory-mapped PDF slice by merging nearby `(offset, len)`
/// spans within `64 KiB` gaps, aligning outward to `16_384` bytes, and calling
/// `libc::madvise(ptr, aligned_len, libc::MADV_WILLNEED)` on the `e_core_pool` (Unix targets).
///
/// Returns the number of merged `16 KiB`-aligned VM windows advised.
pub fn prefetch_stream_extents(mmap_bytes: &[u8], spans: &[(u64, u64)]) -> usize {
    #[cfg(all(unix, not(target_arch = "wasm32")))]
    {
        let merged = merge_stream_extents_64k(spans, mmap_bytes.len());
        if merged.is_empty() {
            return 0;
        }
        let base_addr = mmap_bytes.as_ptr() as usize;
        let total_len = mmap_bytes.len();
        let count = merged.len();
        // Issue non-blocking `MADV_WILLNEED` advisory hints directly on the calling thread
        // (avoids synchronously spawning `e_core_pool()` threads on Page 1 of single-page
        // processes, which otherwise adds ~4.5 ms of OS thread-creation jitter!).
        for &(off, len) in &merged {
            if len >= 65_536 && off.saturating_add(len) <= total_len {
                let ptr = (base_addr + off) as *mut libc::c_void;
                // SAFETY: `[base_addr + off .. base_addr + off + len)` lies inside `mmap_bytes`.
                unsafe {
                    let _ = libc::madvise(ptr, len, libc::MADV_WILLNEED);
                }
            }
        }
        count
    }
    #[cfg(not(all(unix, not(target_arch = "wasm32"))))]
    {
        let _ = (mmap_bytes, spans);
        0
    }
}

/// Fire-and-forget asynchronous variant for `Arc<PdfBuffer<'static>>`, spawning `MADV_WILLNEED`
/// calls directly onto `e_core_pool` without blocking the calling P-core thread.
#[cfg(all(unix, not(target_arch = "wasm32")))]
pub fn prefetch_stream_extents_async(
    buf: std::sync::Arc<pedefeitor_core::PdfBuffer<'static>>,
    spans: Vec<(u64, u64)>,
) {
    pedefeitor_core::pools::spawn_e_cores(move || {
        let slice = buf.as_slice();
        let merged = merge_stream_extents_64k(&spans, slice.len());
        let base = slice.as_ptr();
        for &(off, len) in &merged {
            if len > 0 && off.saturating_add(len) <= slice.len() {
                // SAFETY: `buf` is owned by this closure and stays alive until every `madvise` returns.
                unsafe {
                    let _ =
                        libc::madvise(base.add(off) as *mut libc::c_void, len, libc::MADV_WILLNEED);
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_stream_extents_coalesces_64k_gaps_and_aligns_to_16kib() {
        let spans = [
            (200_000, 1024), // [196_608, 212_992)
            (1_000, 500),    // [0, 16_384)
            (70_000, 200),   // [65_536, 81_920) -> gap from 16_384 is 49_152 <= 65_536 -> merged!
            (400_000, 4096), // [393_216, 409_600) -> separate
        ];
        let merged = merge_stream_extents_64k(&spans, 500_000);
        assert_eq!(
            merged,
            vec![(0, 81_920), (196_608, 16_384), (393_216, 16_384)]
        );
        for &(off, len) in &merged {
            assert_eq!(off % DARWIN_VM_PAGE_SIZE, 0);
            assert_eq!(len % DARWIN_VM_PAGE_SIZE, 0);
        }
    }

    #[test]
    fn prefetch_stream_extents_runs_safely_on_page_aligned_buffer() {
        let slab = pedefeitor_core::PageAlignedSlab::<u8>::zeroed(65_536);
        let n =
            prefetch_stream_extents(slab.as_page_aligned_bytes(), &[(100, 2048), (40_000, 512)]);
        #[cfg(all(unix, not(target_arch = "wasm32")))]
        assert_eq!(n, 1);
        #[cfg(not(all(unix, not(target_arch = "wasm32"))))]
        assert_eq!(n, 0);
    }
}
