//! Zero-overhead structured telemetry (`RenderTelemetryReport`) for closed-loop
//! autonomous performance engineering and hardware GPU clock reporting.

use serde::{Deserialize, Serialize};

/// Categorized reasons why contiguous hardware-instanced draw coalescing broke a batch.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrawBreakCounts {
    pub blend_change: u32,
    pub clip_mask_push: u32,
    pub group_push: u32,
    pub texture_barrier: u32,
}

/// Complete machine-readable per-page performance, batching, hardware GPU timing,
/// and memory discipline report emitted by `pedefeitor-cli --stats-json <path|->`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RenderTelemetryReport {
    pub document: String,
    pub page_index: u32,
    pub backend: String, // "metal", "vulkan-roaa", "vulkan-fsi", "vulkan-rop", "wgpu"
    pub dpi: f32,

    // Host CPU Stage Timings (nanoseconds, monotonic clock)
    pub xref_and_madvise_ns: u64,
    pub ring_inflate_transduce_ns: u64, // L1StreamRing inflate + NEON lex + PrimitiveInstance emit
    pub slug_band_compile_ns: u64,      // skrifa + cubic->FP16 quadratic + band sort (misses only)
    pub media_decode_ns: u64,           // JpegScale / IOSurface / AMX / 1-bpp bitplane prep
    pub gpu_encode_submit_ns: u64,      // Command buffer recording + driver submit
    pub wall_clock_total_ns: u64,

    // True Hardware GPU Execution Time (nanoseconds from GPU hardware clock, NOT CPU fence wait!)
    pub gpu_hw_exec_ns: Option<u64>,

    // Structural & Batching Efficiency Counters
    pub slug_atlas_hits: u64,
    pub slug_atlas_misses: u64,
    pub max_curves_per_band: u32,
    pub p95_curves_per_band: u32,
    pub emitted_instances: u32,
    pub sdf_fast_path_instances: u32, // SdfRect + SdfLineCapsule count
    pub slug_shape_instances: u32,
    pub form_instanced_draws: u32,
    pub coalesced_draw_calls: u32,
    pub rop_fast_path_instances: u32,
    pub programmable_blend_instances: u32,
    pub offscreen_group_spills: u32,
    pub draw_break_reasons: DrawBreakCounts,

    // Memory & Allocation Discipline
    pub steady_state_heap_allocs: u64,
    pub steady_state_heap_bytes: u64,
    pub gpu_slab_bytes_used: usize,
    pub peak_rss_bytes: usize,
}

impl RenderTelemetryReport {
    /// Serialize this telemetry report as compact JSON.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    /// Serialize this telemetry report as pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Compute `(max_curves_per_band, p95_curves_per_band)` across all compiled Slug bands.
pub fn compute_band_curve_histogram(bands: &[[u16; 2]]) -> (u32, u32) {
    if bands.is_empty() {
        return (0, 0);
    }
    let mut counts: Vec<u32> = bands.iter().map(|b| b[0] as u32).collect();
    counts.sort_unstable();
    let max_c = *counts.last().unwrap_or(&0);
    let p95_idx = ((counts.len() - 1) * 95) / 100;
    let p95_c = counts[p95_idx];
    (max_c, p95_c)
}

/// Query process peak Resident Set Size (RSS) in bytes (`getrusage(RUSAGE_SELF)` on Unix).
pub fn current_peak_rss_bytes() -> usize {
    #[cfg(all(unix, not(target_arch = "wasm32")))]
    {
        let mut usage: libc::rusage = unsafe { core::mem::zeroed() };
        if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) } == 0 {
            let raw = usage.ru_maxrss.max(0) as usize;
            // macOS reports ru_maxrss in bytes; Linux reports kilobytes.
            #[cfg(target_os = "macos")]
            {
                raw
            }
            #[cfg(not(target_os = "macos"))]
            {
                raw.saturating_mul(1024)
            }
        } else {
            0
        }
    }
    #[cfg(not(all(unix, not(target_arch = "wasm32"))))]
    {
        0
    }
}
