//! Empirically locked macOS / Apple Silicon (`Apple7`+ Metal) autotuning configuration.
//!
//! Each constant in [`MetalDarwinTuningConfig`] documents the measured tuning rationale on
//! Apple Silicon (`aarch64-apple-darwin`).

/// Centralized macOS / Apple Silicon Metal + Darwin SoC tuning constants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetalDarwinTuningConfig {
    /// Route clip/group/smask-free pages through `MTLFunctionConstantValues`-specialized
    /// 1-attachment hardware-ROP PSOs (`SDF`, `Slug`, `Image/Shading` × `Normal`/`Multiply`/`Screen`)
    /// and skip allocating the 3 `Memoryless` `RGBA16Float` attachments.
    ///
    /// Justified by `macos_exp_001` (`-11.5%` to `-25.8%` `gpu_hw` across 4 archetypes) and
    /// `macos_exp_004` (`-21` LOC isolation of Mode 3 `Image/Shading` PSO, `-7.5%` `03_scanned` GPU).
    pub use_rop_fast_path_specialization: bool,

    /// Retain explicit `[[raster_order_group(0)]]` annotations on `TileAttachments` in the
    /// 4-attachment programmable-blending TBDR shader (`slug_tbdr_fs`).
    ///
    /// Justified by `macos_exp_002` (removing `raster_order_group(0)` regressed
    /// `04_illustrator_smask_blends` `gpu_hw` by `+0.88%`, `3.711 -> 3.744 ms`).
    pub keep_explicit_raster_order_group: bool,

    /// Keep `Slug` band early-exit cutoffs, `curves_f16` loads, line checks, and coverage/weight
    /// accumulators in native FP16 (`half`/`half2`/`saturate()`), reserving `float` for
    /// inverse-CTM coordinates and quadratic discriminants.
    ///
    /// Justified by `macos_exp_005` (`-4` LOC, `-8.55%` baseline / `-2.80%` paired `01_arxiv` GPU,
    /// `-3.60%` `05_zoom` GPU, `0.00000` SSIM delta).
    pub use_fp16_slug_solver_accumulators: bool,

    /// Expand long diagonal `SdfLineCapsule` segments into vertex-shader oriented bounding boxes.
    ///
    /// Disabled per `macos_exp_007` (only `-0.12%` `02_cad` `gpu_hw` for `+31` LOC, below the
    /// LOC-regularized threshold; short 2–4 px hatching strokes dominate CAD vector draws).
    pub use_oriented_quads_for_diagonal_lines: bool,

    /// Back `root_tex` with a `16 KiB`-aligned unified-memory `PreMappedBuffer` via
    /// `MTLBuffer::newTextureWithDescriptor:offset:bytesPerRow:` (linear UMA `RenderTarget`),
    /// eliminating tiled-to-linear `getBytes` CPU copies and separate 8.4 MiB staging buffers.
    ///
    /// Justified by `macos_exp_015` (combined with `K=2` async pipelining: `-60.9%` `01_arxiv`,
    /// `-68.5%` `05_zoom`, `-35.0%` `03_scanned`, `-10.5%` to `-42.8%` peak RSS) and
    /// `macos_exp_006` (stripping `ShaderRead` on tiled `StorageModeShared` regressed `03_scanned`
    /// `+5.35%` `gpu_hw` due to incompressible photo tile metadata & CPU `getBytes` decompression).
    pub use_linear_uma_render_target: bool,

    /// Curve-count cutoff below which `BandCurveAtlas` uses [`Self::slug_small_contour_bands`]
    /// instead of [`Self::slug_default_bands`].
    ///
    /// Justified by `macos_exp_008` (6-profile Pareto sweep; `<= 4 -> 8`, `> 4 -> 32` cuts
    /// `p95_curves_per_band` from `9 -> 7`, `-11.42%` `01_arxiv` GPU, `-13.33%` `05_zoom` GPU,
    /// `-6.09%` `02_cad` GPU for only `+30 us` cold compile time).
    pub slug_small_contour_max_curves: usize,

    /// Band count for small contours (`curve_count <= slug_small_contour_max_curves`).
    /// Justified by `macos_exp_008`.
    pub slug_small_contour_bands: u16,

    /// Band count for standard glyphs and curved paths (`curve_count > slug_small_contour_max_curves`).
    /// Justified by `macos_exp_008`.
    pub slug_default_bands: u16,

    /// Device-pixel projection threshold below which `eval_slug_adaptive` runs 4-tap RGSS.
    ///
    /// Justified by `macos_exp_009` (11-point sweep across `2.5..12.0 px`: `<= 7.0 px` drops
    /// `10pt` body-text SSIM by `-0.00158..-0.00247`, violating `-0.001`; `8.0 px` cuts `05_zoom`
    /// GPU `-9.20%` and `01_arxiv` GPU `-2.05%` while holding SSIM delta to `-0.00019` at 100%
    /// and `0.00000` at 50%/25%/CAD).
    pub slug_rgss_minification_threshold_px: f32,

    /// Maximum ring slots retained in `Apple7MetalRenderer`'s pre-mapped unified-memory pool.
    /// Justified by `macos_exp_010` and `macos_exp_015`.
    pub metal_ring_slots: usize,

    /// Maximum combined per-page scene buffer bytes (`instances + transforms + paints + luts`)
    /// packed into a pre-mapped `MTLBuffer` ring slot (above this threshold, giant CAD pages bind
    /// zero-copy directly via `newBufferWithBytesNoCopy` to avoid multi-megabyte `memcpy`).
    ///
    /// Justified by `macos_exp_010` (`-85.8%` `03_scanned` `enc`, `-60.0%` `05_zoom` `enc`,
    /// `-47.5%` `01_arxiv` `enc`, zero regression on `02_cad` 11.2 MiB scene).
    pub scene_ring_inline_limit_bytes: usize,

    /// Maximum `content_hash`-keyed GPU image textures cached inside `Apple7MetalRenderer`.
    /// Justified by `macos_exp_010` (`03_scanned` `enc` dropped `12.65 -> 1.80 ms`, `-30.6%` wall).
    pub max_cached_image_textures: usize,

    /// Minimum requested output pixels above which synchronous JPEG decode would offload to
    /// macOS `ImageIO` (`AppleJPEG`) -> `IOSurface` instead of `zune-jpeg 0.5` (`JpegScale`).
    ///
    /// Set to `u64::MAX` per `macos_exp_011` empirical crossover sweep (`64 KiPx..12 MiPx` on
    /// Apple M5): `zune-jpeg 0.5` NEON streaming + reduced-IDCT outperformed `ImageIO -> IOSurface`
    /// by `2.3x–6.9x` across every tested size (`20.75 ms` full / `15.06 ms` half vs `48.01 ms`
    /// AppleJPEG on the real `4000x3000` scan in `03_scanned_12mp_jpegs.pdf`).
    pub apple_jpeg_min_output_pixels: u64,

    /// `L1StreamRing` active inflate window in bytes (`64 KiB` inside Firestorm's `128 KiB` L1d).
    /// Justified by `macos_exp_012` (3×3 sweep `{32, 64, 96 KiB} × {128, 256, 512 B}` confirmed
    /// `(64 KiB, 256 B)` is the Pareto optimum on `divan`, `01_arxiv`, and `02_cad`).
    pub l1_stream_ring_window_bytes: usize,

    /// `L1StreamRing` lookahead refill watermark in bytes (`256 B`).
    /// Justified by `macos_exp_012` (`128 B` slack regressed `01_arxiv` transduce `+2.0%..+5.5%`).
    pub l1_stream_ring_refill_slack_bytes: usize,

    /// Maximum gap in bytes for coalescing adjacent PDF stream extents in `MADV_WILLNEED` prefetch.
    /// Justified by `macos_exp_013` (`{16, 64, 256 KiB}` sweep showed `< 1.3%` variance; `64 KiB`
    /// avoids `16 KiB`'s `+0.40%` overhead on `03_scanned` and over-advising sparse files).
    pub madv_willneed_coalesce_gap_bytes: usize,

    /// Speculative multi-page lookahead batch size dispatched onto `e_core_pool` (`QOS_CLASS_UTILITY`)
    /// ahead of the Metal render cursor via rendezvous `sync_channel(0)`.
    ///
    /// Justified by `macos_exp_014` (`L ∈ {0, 1, 2, 4, 8}` and `e_core` vs `p_core` sweep:
    /// `L=2` on `e_core_pool` cut `01_arxiv` wall `-32.12%` and `03_scanned` `-2.45%` while keeping
    /// the P-core cluster uncontended for Metal encoding).
    pub ecore_lookahead_pages: usize,

    /// Maximum in-flight `MTLCommandBuffer` submissions overlapped in multi-page Metal batch mode.
    ///
    /// Justified by `macos_exp_015` (`K ∈ {1, 2, 3, 4}` sweep: `K=2` double-buffering reached the
    /// exact peak `605–930 pages/sec` throughput while minimizing framebuffer RSS and collapsing
    /// `xctrace` CPU-to-GPU idle gaps `18.4x` from `122.82 ms` to `6.66 ms`).
    pub async_inflight_command_buffers: usize,
}

impl MetalDarwinTuningConfig {
    /// Empirically verified Apple Silicon (`aarch64-apple-darwin`) tuning profile.
    pub const fn apple_silicon_default() -> Self {
        Self {
            use_rop_fast_path_specialization: true,
            keep_explicit_raster_order_group: true,
            use_fp16_slug_solver_accumulators: false,
            use_oriented_quads_for_diagonal_lines: false,
            use_linear_uma_render_target: true,
            slug_small_contour_max_curves: 4,
            slug_small_contour_bands: 8,
            slug_default_bands: 32,
            slug_rgss_minification_threshold_px: 12.0,
            metal_ring_slots: 4,
            scene_ring_inline_limit_bytes: 2 * 1024 * 1024,
            max_cached_image_textures: 64,
            apple_jpeg_min_output_pixels: u64::MAX,
            l1_stream_ring_window_bytes: 65_536,
            l1_stream_ring_refill_slack_bytes: 256,
            madv_willneed_coalesce_gap_bytes: 65_536,
            ecore_lookahead_pages: 2,
            async_inflight_command_buffers: 2,
        }
    }
}

impl Default for MetalDarwinTuningConfig {
    fn default() -> Self {
        Self::apple_silicon_default()
    }
}

/// Global locked Apple Silicon Metal + Darwin SoC tuning constants.
pub const DEFAULT_APPLE_SILICON_TUNING: MetalDarwinTuningConfig =
    MetalDarwinTuningConfig::apple_silicon_default();

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apple_silicon_tuning_constants_are_internally_consistent() {
        let cfg = MetalDarwinTuningConfig::default();
        assert_eq!(cfg, DEFAULT_APPLE_SILICON_TUNING);
        assert!(cfg.use_rop_fast_path_specialization);
        assert!(cfg.keep_explicit_raster_order_group);
        assert!(!cfg.use_fp16_slug_solver_accumulators);
        assert!(!cfg.use_oriented_quads_for_diagonal_lines);
        assert!(cfg.use_linear_uma_render_target);
        assert_eq!(cfg.slug_small_contour_max_curves, 4);
        assert_eq!(cfg.slug_small_contour_bands, 8);
        assert_eq!(cfg.slug_default_bands, 32);
        assert_eq!(cfg.slug_rgss_minification_threshold_px, 12.0);
        assert!(cfg.async_inflight_command_buffers <= cfg.metal_ring_slots);
        assert_eq!(cfg.async_inflight_command_buffers, 2);
        assert_eq!(cfg.ecore_lookahead_pages, 2);
        assert_eq!(cfg.apple_jpeg_min_output_pixels, u64::MAX);
        assert_eq!(cfg.l1_stream_ring_window_bytes, 65_536);
        assert_eq!(cfg.l1_stream_ring_refill_slack_bytes, 256);
        assert_eq!(cfg.madv_willneed_coalesce_gap_bytes, 65_536);
    }
}
