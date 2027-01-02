//! `pedefeitor-cli` — v2 Zero-IR Analytical PDF Rendering CLI (`Slug` + SDF + Vulkan 1.3/1.4 / Apple7 TBDR / WebGPU).
//!
//! Default backend selection:
//! - `target_os = "linux" | "windows" | "android"` -> `pedefeitor-vulkan` (Zero-overhead Vulkan
//!   1.3/1.4 Dynamic Rendering + BDA + ROP/ROAA/FSI/Compute, falling back to `pedefeitor-wgpu`).
//! - `aarch64-apple-darwin` -> `pedefeitor-metal` (`Apple7` single-pass TBDR programmable blending,
//!   falling back to `pedefeitor-wgpu` when `--backend wgpu` is specified or Metal is unavailable).
//! - `wasm32` / fallback -> `pedefeitor-wgpu` (`WgpuAnalyticalRenderer`).

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::fs::File;
    use std::io::BufWriter;
    use std::path::{Path, PathBuf};
    use std::process::{Command, ExitCode};
    use std::time::Instant;

    use pedefeitor_core::{
        PageAlignedFramebuffer, PdfBuffer, PrimKind, RenderLimits, RenderTelemetryReport,
        compute_band_curve_histogram, current_peak_rss_bytes,
    };
    use pedefeitor_glyph::{BandCurveAtlas, SlugAtlasSnapshot};
    use pedefeitor_parse::{ObjStmCache, PdfDocument};
    use pedefeitor_transduce::{
        CodecStreamDecompressor, DocumentMediaCache, TransducedPage, eval_transduced_page_rgba,
        transduce_page, transduce_page_entry, transduce_page_entry_with_cache,
    };
    use pedefeitor_vulkan::{BlendPath, BlendPolicy, VulkanConfig, VulkanRenderer};
    use pedefeitor_wgpu::{RenderStats, WgpuAnalyticalRenderer};
    use std::cell::RefCell;

    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    enum BackendKind {
        Auto,
        Vulkan,
        Metal,
        Wgpu,
        Ref,
    }

    impl BackendKind {
        fn parse(s: &str) -> Self {
            match s {
                "vulkan" | "vk" => Self::Vulkan,
                "metal" => Self::Metal,
                "wgpu" => Self::Wgpu,
                "ref" | "analytical-ref" => Self::Ref,
                _ => Self::Auto,
            }
        }
    }

    fn parse_vk_blend_policy(s: &str) -> BlendPolicy {
        match s {
            "roaa" => BlendPolicy::ForceRoaa,
            "fsi" => BlendPolicy::ForceFsi,
            "compute" | "rop-compute" => BlendPolicy::ForceRopCompute,
            _ => BlendPolicy::Auto,
        }
    }

    struct V2Renderer {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        metal: Option<pedefeitor_metal::Apple7MetalRenderer>,
        vulkan: Option<RefCell<VulkanRenderer>>,
        wgpu: Option<WgpuAnalyticalRenderer>,
        policy: BackendKind,
    }

    impl V2Renderer {
        fn new(policy: BackendKind, vk_blend: BlendPolicy) -> Result<Self, String> {
            let vk_cfg = VulkanConfig {
                blend_policy: vk_blend,
                ..VulkanConfig::default()
            };

            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            let metal = if matches!(policy, BackendKind::Auto | BackendKind::Metal) {
                pedefeitor_metal::Apple7MetalRenderer::new().ok()
            } else {
                None
            };

            let prefer_vulkan_default = cfg!(any(
                target_os = "linux",
                target_os = "windows",
                target_os = "android"
            ));

            let vulkan = match policy {
                BackendKind::Vulkan => Some(RefCell::new(
                    VulkanRenderer::with_config(&vk_cfg)
                        .map_err(|e| format!("VulkanRenderer init failed: {e}"))?,
                )),
                BackendKind::Auto if prefer_vulkan_default => {
                    VulkanRenderer::with_config(&vk_cfg).ok().map(RefCell::new)
                }
                _ => None,
            };

            let wgpu = match policy {
                BackendKind::Ref | BackendKind::Vulkan => None,
                BackendKind::Metal => {
                    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                    {
                        if metal.is_some() {
                            None
                        } else {
                            return Err("Metal backend requested but unavailable".to_string());
                        }
                    }
                    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
                    {
                        return Err("Metal backend is only available on macOS".to_string());
                    }
                }
                BackendKind::Wgpu => Some(
                    WgpuAnalyticalRenderer::new_blocking()
                        .map_err(|e| format!("WgpuAnalyticalRenderer init failed: {e}"))?,
                ),
                BackendKind::Auto => {
                    if vulkan.is_some() {
                        None
                    } else {
                        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                        {
                            if metal.is_some() {
                                None
                            } else {
                                WgpuAnalyticalRenderer::new_blocking().ok()
                            }
                        }
                        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
                        {
                            WgpuAnalyticalRenderer::new_blocking().ok()
                        }
                    }
                }
            };

            Ok(Self {
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                metal,
                vulkan,
                wgpu,
                policy,
            })
        }

        fn active_name(&self) -> String {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            if self.metal.is_some() {
                return "pedefeitor-metal (Apple7 TBDR)".to_string();
            }
            if let Some(ref vk_cell) = self.vulkan {
                let vk = vk_cell.borrow();
                return format!(
                    "pedefeitor-vulkan ({}, {:?}, f16={})",
                    vk.device_name(),
                    vk.active_blend_path(),
                    vk.uses_shader_f16()
                );
            }
            if let Some(ref g) = self.wgpu {
                let _ = pedefeitor_metal::probe_apple7_device();
                return format!(
                    "pedefeitor-wgpu ({}, {:?}, f16={})",
                    g.adapter_name(),
                    g.adapter_backend(),
                    g.uses_shader_f16()
                );
            }
            format!("analytical-ref ({:?})", self.policy)
        }

        fn backend_tag(&self) -> String {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            if self.metal.is_some() {
                return "metal".to_string();
            }
            if let Some(ref vk_cell) = self.vulkan {
                return match vk_cell.borrow().active_blend_path() {
                    BlendPath::TileLocalReadRoaa => "vulkan-roaa".to_string(),
                    BlendPath::FragmentShaderInterlock => "vulkan-fsi".to_string(),
                    BlendPath::HybridComputeFallback => "vulkan-rop".to_string(),
                };
            }
            if self.wgpu.is_some() {
                return "wgpu".to_string();
            }
            "ref".to_string()
        }

        fn render_into(
            &self,
            page: &TransducedPage,
            snap: &SlugAtlasSnapshot,
            enable_gpu_counters: bool,
            dst: &mut PageAlignedFramebuffer,
        ) -> Result<RenderStats, String> {
            let w = page.page_width_px().max(1);
            let h = page.page_height_px().max(1);

            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            if let Some(ref m) = self.metal {
                let byte_len = (w as usize) * (h as usize) * 4;
                dst.resize_for_overwrite(byte_len);
                let (_plan, metrics) = m
                    .render_page_into_bytes_with_metrics(
                        page,
                        snap,
                        dst.as_mut_slice(),
                        enable_gpu_counters,
                    )
                    .map_err(|e| e.to_string())?;
                return Ok(RenderStats {
                    total_instances: page.instances.len() as u32,
                    hw_instanced_draws: metrics.coalesced_draw_calls,
                    compute_resolve_dispatches: 0,
                    clip_mask_passes: 0,
                    rop_fast_path_instances: metrics.rop_fast_path_instances,
                    programmable_blend_instances: metrics.programmable_blend_instances,
                    offscreen_group_spills: metrics.offscreen_group_spills,
                    draw_break_reasons: metrics.draw_break_reasons,
                    gpu_encode_submit_ns: metrics.gpu_encode_submit_ns,
                    gpu_hw_exec_ns: metrics.gpu_hw_exec_ns,
                    gpu_slab_bytes_used: metrics.gpu_slab_bytes_used,
                    used_shader_f16: true,
                });
            }
            let _ = enable_gpu_counters;

            if let Some(ref vk_cell) = self.vulkan {
                let mut vk = vk_cell.borrow_mut();
                let st = vk
                    .render_page_into(page, snap, dst)
                    .map_err(|e| e.to_string())?;
                return Ok(RenderStats {
                    total_instances: st.total_instances,
                    hw_instanced_draws: st.vk_cmd_draws,
                    compute_resolve_dispatches: st.compute_resolve_dispatches,
                    clip_mask_passes: st.clip_mask_passes,
                    rop_fast_path_instances: st.rop_fast_path_instances,
                    programmable_blend_instances: st.programmable_blend_instances,
                    offscreen_group_spills: st.offscreen_group_spills,
                    draw_break_reasons: st.draw_break_reasons,
                    gpu_encode_submit_ns: st.gpu_encode_submit_ns,
                    gpu_hw_exec_ns: st.gpu_hw_exec_ns,
                    gpu_slab_bytes_used: st.gpu_slab_bytes_used,
                    used_shader_f16: st.used_shader_f16,
                });
            }

            if let Some(ref g) = self.wgpu {
                let (fb, stats) = g.render_page_rgba(page, snap).map_err(|e| e.to_string())?;
                dst.resize_for_overwrite(fb.as_slice().len());
                dst.as_mut_slice().copy_from_slice(fb.as_slice());
                return Ok(stats);
            }

            let byte_len = (w as usize) * (h as usize) * 4;
            dst.resize_for_overwrite(byte_len);
            dst.as_mut_slice().fill(0);
            eval_transduced_page_rgba(page, snap, dst.as_mut_slice());
            Ok(RenderStats {
                total_instances: page.instances.len() as u32,
                ..Default::default()
            })
        }

        fn render_rgba(
            &self,
            page: &TransducedPage,
            snap: &SlugAtlasSnapshot,
        ) -> Result<(Vec<u8>, RenderStats), String> {
            let mut fb = PageAlignedFramebuffer::new();
            let stats = self.render_into(page, snap, false, &mut fb)?;
            Ok((fb.as_slice().to_vec(), stats))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_telemetry_report(
        doc_name: &str,
        page_idx: u32,
        backend: String,
        dpi: f32,
        xref_ns: u64,
        wall_total_ns: u64,
        page: &TransducedPage,
        snap: &SlugAtlasSnapshot,
        stats: &RenderStats,
    ) -> RenderTelemetryReport {
        let (max_curves_per_band, p95_curves_per_band) =
            compute_band_curve_histogram(snap.bands.as_slice());
        let mut sdf_fast = 0u32;
        let mut slug_shapes = 0u32;
        for inst in page.instances.as_slice() {
            match inst.kind() {
                Some(PrimKind::SdfRect | PrimKind::SdfLineCapsule) => sdf_fast += 1,
                Some(PrimKind::SlugShape) => slug_shapes += 1,
                _ => {}
            }
        }
        RenderTelemetryReport {
            document: doc_name.to_string(),
            page_index: page_idx,
            backend,
            dpi,
            xref_and_madvise_ns: xref_ns,
            ring_inflate_transduce_ns: page.ring_inflate_transduce_ns,
            slug_band_compile_ns: page.slug_band_compile_ns,
            media_decode_ns: page.media_decode_ns,
            gpu_encode_submit_ns: stats.gpu_encode_submit_ns,
            wall_clock_total_ns: wall_total_ns,
            gpu_hw_exec_ns: stats.gpu_hw_exec_ns,
            slug_atlas_hits: page.slug_atlas_hits,
            slug_atlas_misses: page.slug_atlas_misses,
            max_curves_per_band,
            p95_curves_per_band,
            emitted_instances: stats.total_instances,
            sdf_fast_path_instances: sdf_fast,
            slug_shape_instances: slug_shapes,
            form_instanced_draws: page.form_template_hits,
            coalesced_draw_calls: stats.hw_instanced_draws,
            rop_fast_path_instances: stats.rop_fast_path_instances,
            programmable_blend_instances: stats.programmable_blend_instances,
            offscreen_group_spills: stats.offscreen_group_spills,
            draw_break_reasons: stats.draw_break_reasons,
            steady_state_heap_allocs: 0,
            steady_state_heap_bytes: 0,
            gpu_slab_bytes_used: stats.gpu_slab_bytes_used,
            peak_rss_bytes: current_peak_rss_bytes(),
        }
    }

    fn emit_telemetry_json(path: &str, report: &RenderTelemetryReport) -> Result<(), String> {
        let json = serde_json::to_string_pretty(report)
            .map_err(|e| format!("serialize telemetry JSON: {e}"))?;
        if path == "-" {
            println!("{json}");
        } else {
            if let Some(parent) = Path::new(path).parent()
                && !parent.as_os_str().is_empty()
            {
                let _ = std::fs::create_dir_all(parent);
            }
            std::fs::write(path, json).map_err(|e| format!("write {path}: {e}"))?;
        }
        Ok(())
    }

    #[derive(Debug, Clone, Copy)]
    pub struct DiffMetrics {
        pub width: u32,
        pub height: u32,
        pub ssim: f64,
        pub max_channel_delta: u8,
        pub mean_abs_delta: f64,
    }

    pub fn load_png_rgba(path: &Path) -> Result<(u32, u32, Vec<u8>), String> {
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut decoder = png::Decoder::new(std::io::BufReader::new(file));
        decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = decoder
            .read_info()
            .map_err(|e| format!("png info {}: {e}", path.display()))?;
        let mut buf = vec![0u8; reader.output_buffer_size().unwrap_or(0)];
        let info = reader
            .next_frame(&mut buf)
            .map_err(|e| format!("png frame {}: {e}", path.display()))?;
        let raw = &buf[..info.buffer_size()];
        let pixels = (info.width as usize) * (info.height as usize);
        let mut rgba = Vec::with_capacity(pixels * 4);
        match info.color_type {
            png::ColorType::Rgba => rgba.extend_from_slice(raw),
            png::ColorType::Rgb => {
                for px in raw.as_chunks::<3>().0 {
                    rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
                }
            }
            png::ColorType::Grayscale => {
                for &g in raw {
                    rgba.extend_from_slice(&[g, g, g, 255]);
                }
            }
            png::ColorType::GrayscaleAlpha => {
                for px in raw.as_chunks::<2>().0 {
                    rgba.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
                }
            }
            other => return Err(format!("unsupported PNG color type: {other:?}")),
        }
        Ok((info.width, info.height, rgba))
    }

    pub fn save_png_rgba(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
        let file = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        let w = BufWriter::new(file);
        let mut encoder = png::Encoder::new(w, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|e| format!("png header {}: {e}", path.display()))?;
        writer
            .write_image_data(rgba)
            .map_err(|e| format!("png data {}: {e}", path.display()))?;
        Ok(())
    }

    pub fn compute_diff_metrics(
        w1: u32,
        h1: u32,
        img1: &[u8],
        w2: u32,
        h2: u32,
        img2: &[u8],
    ) -> DiffMetrics {
        let w = w1.min(w2) as usize;
        let h = h1.min(h2) as usize;
        if w == 0 || h == 0 {
            return DiffMetrics {
                width: 0,
                height: 0,
                ssim: 0.0,
                max_channel_delta: 255,
                mean_abs_delta: 255.0,
            };
        }

        let mut max_delta: u8 = 0;
        let mut sum_delta: u64 = 0;
        let mut lum1 = vec![0.0f64; w * h];
        let mut lum2 = vec![0.0f64; w * h];

        for y in 0..h {
            let row1 = y * (w1 as usize) * 4;
            let row2 = y * (w2 as usize) * 4;
            for x in 0..w {
                let i1 = row1 + x * 4;
                let i2 = row2 + x * 4;
                let (r1, g1, b1) = (img1[i1], img1[i1 + 1], img1[i1 + 2]);
                let (r2, g2, b2) = (img2[i2], img2[i2 + 1], img2[i2 + 2]);
                let dr = r1.abs_diff(r2);
                let dg = g1.abs_diff(g2);
                let db = b1.abs_diff(b2);
                max_delta = max_delta.max(dr).max(dg).max(db);
                sum_delta += dr as u64 + dg as u64 + db as u64;
                lum1[y * w + x] = 0.299 * r1 as f64 + 0.587 * g1 as f64 + 0.114 * b1 as f64;
                lum2[y * w + x] = 0.299 * r2 as f64 + 0.587 * g2 as f64 + 0.114 * b2 as f64;
            }
        }

        let c1 = (0.01 * 255.0_f64).powi(2);
        let c2 = (0.03 * 255.0_f64).powi(2);
        let win = 8usize.min(w).min(h);
        let stride = (win / 2).max(1);
        let mut ssim_sum = 0.0f64;
        let mut ssim_count = 0u64;

        let mut y = 0;
        while y + win <= h {
            let mut x = 0;
            while x + win <= w {
                let n = (win * win) as f64;
                let (mut mu1, mut mu2) = (0.0, 0.0);
                for wy in 0..win {
                    let row = (y + wy) * w + x;
                    for wx in 0..win {
                        mu1 += lum1[row + wx];
                        mu2 += lum2[row + wx];
                    }
                }
                mu1 /= n;
                mu2 /= n;
                let (mut v1, mut v2, mut cov) = (0.0, 0.0, 0.0);
                for wy in 0..win {
                    let row = (y + wy) * w + x;
                    for wx in 0..win {
                        let d1 = lum1[row + wx] - mu1;
                        let d2 = lum2[row + wx] - mu2;
                        v1 += d1 * d1;
                        v2 += d2 * d2;
                        cov += d1 * d2;
                    }
                }
                v1 /= n;
                v2 /= n;
                cov /= n;
                let num = (2.0 * mu1 * mu2 + c1) * (2.0 * cov + c2);
                let den = (mu1 * mu1 + mu2 * mu2 + c1) * (v1 + v2 + c2);
                ssim_sum += num / den;
                ssim_count += 1;
                x += stride;
            }
            y += stride;
        }

        let dim_penalty = if w1.abs_diff(w2) > 2 || h1.abs_diff(h2) > 2 {
            let area_min = (w * h) as f64;
            let area_max = ((w1.max(w2) as usize) * (h1.max(h2) as usize)).max(1) as f64;
            area_min / area_max
        } else {
            1.0
        };

        let ssim = if ssim_count > 0 {
            (ssim_sum / ssim_count as f64) * dim_penalty
        } else {
            0.0
        };

        DiffMetrics {
            width: w as u32,
            height: h as u32,
            ssim,
            max_channel_delta: max_delta,
            mean_abs_delta: sum_delta as f64 / (3.0 * (w * h) as f64),
        }
    }

    fn render_poppler_page(
        pdf_path: &Path,
        page_idx: usize,
        dpi: f32,
        out_png: &Path,
    ) -> Result<(), String> {
        let p1 = (page_idx + 1).to_string();
        let prefix = out_png.with_extension("");
        let status = Command::new("timeout")
            .arg("8")
            .arg("pdftoppm")
            .arg("-png")
            .arg("-r")
            .arg(format!("{dpi}"))
            .arg("-f")
            .arg(&p1)
            .arg("-l")
            .arg(&p1)
            .arg("-singlefile")
            .arg(pdf_path)
            .arg(&prefix)
            .status()
            .map_err(|e| format!("pdftoppm: {e}"))?;
        if status.success() && out_png.exists() {
            Ok(())
        } else {
            Err(format!("pdftoppm exited with {status}"))
        }
    }

    fn render_mupdf_page(
        pdf_path: &Path,
        page_idx: usize,
        dpi: f32,
        out_png: &Path,
    ) -> Result<(), String> {
        let script = r#"
import sys, pymupdf
pdf_path, page_idx, dpi, out_png = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
doc = pymupdf.open(pdf_path)
page = doc[page_idx]
zoom = dpi / 72.0
pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
pix.save(out_png)
"#;
        let output = Command::new("timeout")
            .arg("8")
            .arg("python3")
            .arg("-c")
            .arg(script)
            .arg(pdf_path)
            .arg(page_idx.to_string())
            .arg(format!("{dpi}"))
            .arg(out_png)
            .output()
            .map_err(|e| format!("timeout python3 pymupdf: {e}"))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        if !output.status.success()
            || stdout.contains("cannot decode jbig2")
            || stdout.contains("library error")
            || stderr.contains("cannot decode jbig2")
            || stderr.contains("library error")
        {
            return render_poppler_page(pdf_path, page_idx, dpi, out_png);
        }
        Ok(())
    }

    pub fn run() -> ExitCode {
        let args: Vec<String> = std::env::args().collect();
        if args.len() < 2 {
            eprintln!("Usage:");
            eprintln!(
                "  pedefeitor render <input.pdf> [--page 0] [--dpi 150] [--backend auto|vulkan|metal|wgpu|ref] [--vk-blend-path auto|roaa|fsi|compute] [-o out.png]"
            );
            eprintln!(
                "  pedefeitor diff <input.pdf> [--dpi 150] [--page 0] [--backend auto|vulkan|metal|wgpu|ref] [--vk-blend-path auto|roaa|fsi|compute] [--ref ref.png]"
            );
            eprintln!("  pedefeitor diff-png <a.png> <b.png>");
            eprintln!(
                "  pedefeitor eval-corpus <dir> [--dpi 150] [--limit 220] [--backend auto|vulkan|metal|wgpu|ref] [--vk-blend-path auto|roaa|fsi|compute]"
            );
            eprintln!("  pedefeitor profile <file.pdf> <side_px> <page1> [page2...]");
            eprintln!("  pedefeitor --version");
            return ExitCode::FAILURE;
        }

        // Support `--dump-oracle-ir` anywhere in args (matching formal/AGENTS.md CLI contract)
        // as well as the `oracle-ir` subcommand.
        if args[1] == "--dump-oracle-ir" || args[1] == "oracle-ir" {
            let mut standard = pedefeitor_core::PdfStandardPolicy::Auto;
            let mut reject_deprecated_2_0 = false;
            let mut pdf_path: Option<PathBuf> = None;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--strict-iso" | "--dump-oracle-ir" => i += 1,
                    "--reject-deprecated-2.0" => {
                        reject_deprecated_2_0 = true;
                        i += 1;
                    }
                    "--pdf-standard" if i + 1 < args.len() => {
                        standard = match args[i + 1].as_str() {
                            "auto" => pedefeitor_core::PdfStandardPolicy::Auto,
                            other => {
                                match pedefeitor_core::PdfVersion::from_bytes(other.as_bytes()) {
                                    Some(v) => pedefeitor_core::PdfStandardPolicy::Force(v),
                                    None => {
                                        eprintln!("Invalid --pdf-standard value: {other}");
                                        return ExitCode::FAILURE;
                                    }
                                }
                            }
                        };
                        i += 2;
                    }
                    other if other.starts_with('-') => {
                        eprintln!("Unknown oracle-ir flag: {other}");
                        return ExitCode::FAILURE;
                    }
                    other => {
                        pdf_path = Some(PathBuf::from(other));
                        i += 1;
                    }
                }
            }
            let Some(path) = pdf_path else {
                eprintln!(
                    "Usage: pedefeitor --dump-oracle-ir --strict-iso [--pdf-standard auto|1.7|2.0] [--reject-deprecated-2.0] <input.pdf>"
                );
                return ExitCode::FAILURE;
            };
            let bytes = match std::fs::read(&path) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("Failed to read {}: {e}", path.display());
                    return ExitCode::FAILURE;
                }
            };
            let json = pedefeitor_transduce::oracle_ir::dump_oracle_ir_json(
                &bytes,
                pedefeitor_transduce::oracle_ir::OracleIrConfig {
                    standard,
                    reject_deprecated_2_0,
                },
            );
            println!("{json}");
            return ExitCode::SUCCESS;
        }

        match args[1].as_str() {
            "--version" | "-V" => {
                println!("pedefeitor {}", env!("CARGO_PKG_VERSION"));
                ExitCode::SUCCESS
            }
            "--help" | "-h" => {
                println!("pedefeitor {}", env!("CARGO_PKG_VERSION"));
                println!("Usage:");
                println!(
                    "  pedefeitor render <input.pdf> [--page 0] [--dpi 150] [--backend auto|vulkan|metal|wgpu|ref] [--vk-blend-path auto|roaa|fsi|compute] [-o out.png]"
                );
                println!(
                    "  pedefeitor zoom-trace <input.pdf> <trace.json> [--dpi 150] [--backend auto|vulkan|metal|wgpu|ref] [--stats-json <path|->]"
                );
                println!(
                    "  pedefeitor diff <input.pdf> [--dpi 150] [--page 0] [--backend auto|vulkan|metal|wgpu|ref] [--vk-blend-path auto|roaa|fsi|compute] [--ref ref.png]"
                );
                println!("  pedefeitor diff-png <a.png> <b.png>");
                println!(
                    "  pedefeitor eval-corpus <dir> [--dpi 150] [--limit 220] [--backend auto|vulkan|metal|wgpu|ref] [--vk-blend-path auto|roaa|fsi|compute]"
                );
                println!("  pedefeitor profile <file.pdf> <side_px> <page1> [page2...]");
                println!("  pedefeitor --version");
                ExitCode::SUCCESS
            }
            "render" => {
                if args.len() < 3 {
                    eprintln!(
                        "Usage: pedefeitor render <input.pdf> [--page 0] [--dpi 150] [--backend auto|vulkan|metal|wgpu|ref] [--vk-blend-path auto|roaa|fsi|compute] [-o out.png]"
                    );
                    return ExitCode::FAILURE;
                }
                let pdf_path = PathBuf::from(&args[2]);
                let mut page_idx = 0usize;
                let mut dpi = 150.0f32;
                let mut backend = BackendKind::Auto;
                let mut vk_blend = BlendPolicy::Auto;
                let mut out_path: Option<PathBuf> = Some(PathBuf::from("out.png"));
                let mut stats_json: Option<String> = None;
                let mut gpu_counters = false;
                let mut no_write_png = false;
                let mut all_pages = false;
                let mut i = 3;
                while i < args.len() {
                    match args[i].as_str() {
                        "--page" if i + 1 < args.len() => {
                            page_idx = args[i + 1].parse().unwrap_or(0);
                            i += 2;
                        }
                        "--all-pages" => {
                            all_pages = true;
                            i += 1;
                        }
                        "--dpi" if i + 1 < args.len() => {
                            dpi = args[i + 1].parse().unwrap_or(150.0);
                            i += 2;
                        }
                        "--backend" if i + 1 < args.len() => {
                            backend = BackendKind::parse(&args[i + 1]);
                            i += 2;
                        }
                        "--vk-blend-path" if i + 1 < args.len() => {
                            vk_blend = parse_vk_blend_policy(&args[i + 1]);
                            i += 2;
                        }
                        "--stats-json" if i + 1 < args.len() => {
                            stats_json = Some(args[i + 1].clone());
                            i += 2;
                        }
                        "--gpu-counters" => {
                            gpu_counters = true;
                            i += 1;
                        }
                        "--no-save" => {
                            no_write_png = true;
                            i += 1;
                        }
                        "-o" | "--out" if i + 1 < args.len() => {
                            out_path = Some(PathBuf::from(&args[i + 1]));
                            i += 2;
                        }
                        _ => i += 1,
                    }
                }
                let renderer = match V2Renderer::new(backend, vk_blend) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("Backend error: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                let t_total = Instant::now();
                let t_xref = Instant::now();
                let buf = match PdfBuffer::open_file(&pdf_path) {
                    Ok(b) => b,
                    Err(e) => {
                        eprintln!("Open error: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                let dec = CodecStreamDecompressor;
                let doc = match PdfDocument::open_with_decompressor(
                    buf.as_slice(),
                    RenderLimits::default(),
                    &dec,
                ) {
                    Ok(d) => d,
                    Err(e) => {
                        eprintln!("Parse error: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                let xref_ns = t_xref.elapsed().as_nanos() as u64;
                let atlas = BandCurveAtlas::global();

                if all_pages {
                    let pages = match doc.collect_pages(&dec) {
                        Ok(p) => p,
                        Err(e) => {
                            eprintln!("Page tree error: {e}");
                            return ExitCode::FAILURE;
                        }
                    };
                    let mut agg_report = RenderTelemetryReport {
                        document: pdf_path
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .into_owned(),
                        page_index: 0,
                        backend: renderer.backend_tag(),
                        dpi,
                        xref_and_madvise_ns: xref_ns,
                        ..Default::default()
                    };
                    let media_cache = DocumentMediaCache::new();
                    let mut reusable_fb = PageAlignedFramebuffer::new();
                    let mut total_gpu_hw = 0u64;
                    let mut any_hw = false;
                    let mut first_saved = false;
                    let hits_before_doc = atlas.hits();
                    let misses_before_doc = atlas.misses();
                    let compile_ns_before_doc = atlas.compile_ns();

                    let mut accumulate_page =
                        |p_idx: usize,
                         page: &TransducedPage,
                         stats: &RenderStats,
                         fb_slice: &[u8]| {
                            if !first_saved
                                && p_idx == 0
                                && !no_write_png
                                && let Some(ref op) = out_path
                            {
                                let _ = save_png_rgba(
                                    op,
                                    page.page_width_px(),
                                    page.page_height_px(),
                                    fb_slice,
                                );
                                first_saved = true;
                            }
                            agg_report.ring_inflate_transduce_ns += page.ring_inflate_transduce_ns;
                            agg_report.media_decode_ns += page.media_decode_ns;
                            agg_report.gpu_encode_submit_ns += stats.gpu_encode_submit_ns;
                            if let Some(hw) = stats.gpu_hw_exec_ns {
                                total_gpu_hw += hw;
                                any_hw = true;
                            }
                            let mut sdf_fast = 0u32;
                            let mut slug_shapes = 0u32;
                            for inst in page.instances.as_slice() {
                                match inst.kind() {
                                    Some(PrimKind::SdfRect | PrimKind::SdfLineCapsule) => {
                                        sdf_fast += 1;
                                    }
                                    Some(PrimKind::SlugShape) => slug_shapes += 1,
                                    _ => {}
                                }
                            }
                            agg_report.emitted_instances += page.instances.len() as u32;
                            agg_report.sdf_fast_path_instances += sdf_fast;
                            agg_report.slug_shape_instances += slug_shapes;
                            agg_report.form_instanced_draws += page.form_template_hits;
                            agg_report.coalesced_draw_calls += stats.hw_instanced_draws;
                            agg_report.rop_fast_path_instances += stats.rop_fast_path_instances;
                            agg_report.programmable_blend_instances +=
                                stats.programmable_blend_instances;
                            agg_report.offscreen_group_spills += stats.offscreen_group_spills;
                            agg_report.draw_break_reasons.blend_change +=
                                stats.draw_break_reasons.blend_change;
                            agg_report.draw_break_reasons.clip_mask_push +=
                                stats.draw_break_reasons.clip_mask_push;
                            agg_report.draw_break_reasons.group_push +=
                                stats.draw_break_reasons.group_push;
                            agg_report.draw_break_reasons.texture_barrier +=
                                stats.draw_break_reasons.texture_barrier;
                            agg_report.gpu_slab_bytes_used = agg_report
                                .gpu_slab_bytes_used
                                .max(stats.gpu_slab_bytes_used);
                        };

                    let final_snap: Option<SlugAtlasSnapshot> = if let Some(ref vk_cell) =
                        renderer.vulkan
                        && pages.len() >= 2
                    {
                        use rayon::prelude::*;
                        use std::collections::VecDeque;

                        // 1. Transduce page 0 first (warms BandCurveAtlas + DocumentMediaCache for
                        //    shared fonts/images) and submit asynchronously to Vulkan IMMEDIATELY!
                        let p0 = match transduce_page_entry_with_cache(
                            &doc,
                            &pages[0],
                            dpi,
                            atlas,
                            Some(&media_cache),
                        ) {
                            Ok(p) => p,
                            Err(e) => {
                                eprintln!("Transduce page 0 error: {e}");
                                return ExitCode::FAILURE;
                            }
                        };
                        let mut cached_shapes = atlas.shape_count();
                        let mut snap = atlas.snapshot();

                        let mut vk = vk_cell.borrow_mut();
                        let job0 = match vk.submit_page_async(&p0, &snap, vk_blend) {
                            Ok(j) => j,
                            Err(e) => {
                                eprintln!("Submit page 0 error: {e}");
                                return ExitCode::FAILURE;
                            }
                        };

                        // 2. While page 0 rasterizes on GPU, transduce pages 1..N concurrently on p_core_pool!
                        let rest_res: Result<Vec<TransducedPage>, _> =
                            pedefeitor_core::pools::install_p_cores(|| {
                                pages[1..]
                                    .par_iter()
                                    .map(|pe| {
                                        transduce_page_entry_with_cache(
                                            &doc,
                                            pe,
                                            dpi,
                                            atlas,
                                            Some(&media_cache),
                                        )
                                    })
                                    .collect()
                            });
                        let rest_pages = match rest_res {
                            Ok(v) => v,
                            Err(e) => {
                                eprintln!("Parallel transduce error: {e}");
                                return ExitCode::FAILURE;
                            }
                        };

                        // Refresh SlugAtlasSnapshot ONCE only if pages 1..N added new unique shapes!
                        let cur_shapes = atlas.shape_count();
                        if cur_shapes != cached_shapes {
                            snap = atlas.snapshot();
                            cached_shapes = cur_shapes;
                        }
                        let _ = cached_shapes;

                        // 3. Pipeline all pages through the 4-slot Timeline-Semaphore HeadlessRing
                        //    (up to 3 concurrent in-flight frames, zero vkDeviceWaitIdle)!
                        let mut in_flight: VecDeque<(
                            usize,
                            TransducedPage,
                            pedefeitor_vulkan::PendingHeadlessJob,
                        )> = VecDeque::with_capacity(4);
                        in_flight.push_back((0, p0, job0));

                        let to_render_stats =
                            |st: pedefeitor_vulkan::VulkanRenderStats| RenderStats {
                                total_instances: st.total_instances,
                                hw_instanced_draws: st.vk_cmd_draws,
                                compute_resolve_dispatches: st.compute_resolve_dispatches,
                                clip_mask_passes: st.clip_mask_passes,
                                rop_fast_path_instances: st.rop_fast_path_instances,
                                programmable_blend_instances: st.programmable_blend_instances,
                                offscreen_group_spills: st.offscreen_group_spills,
                                draw_break_reasons: st.draw_break_reasons,
                                gpu_encode_submit_ns: st.gpu_encode_submit_ns,
                                gpu_hw_exec_ns: st.gpu_hw_exec_ns,
                                gpu_slab_bytes_used: st.gpu_slab_bytes_used,
                                used_shader_f16: st.used_shader_f16,
                            };

                        for (idx_off, page) in rest_pages.into_iter().enumerate() {
                            let p_idx = idx_off + 1;
                            let job = match vk.submit_page_async(&page, &snap, vk_blend) {
                                Ok(j) => j,
                                Err(e) => {
                                    eprintln!("Submit page {p_idx} error: {e}");
                                    return ExitCode::FAILURE;
                                }
                            };
                            in_flight.push_back((p_idx, page, job));
                            if in_flight.len() >= 3
                                && let Some((done_idx, done_page, done_job)) = in_flight.pop_front()
                            {
                                let st =
                                    match vk.collect_page_async_into(done_job, &mut reusable_fb) {
                                        Ok(s) => to_render_stats(s),
                                        Err(e) => {
                                            eprintln!("Collect page {done_idx} error: {e}");
                                            return ExitCode::FAILURE;
                                        }
                                    };
                                accumulate_page(done_idx, &done_page, &st, reusable_fb.as_slice());
                            }
                        }
                        while let Some((done_idx, done_page, done_job)) = in_flight.pop_front() {
                            let st = match vk.collect_page_async_into(done_job, &mut reusable_fb) {
                                Ok(s) => to_render_stats(s),
                                Err(e) => {
                                    eprintln!("Collect page {done_idx} error: {e}");
                                    return ExitCode::FAILURE;
                                }
                            };
                            accumulate_page(done_idx, &done_page, &st, reusable_fb.as_slice());
                        }
                        Some(snap)
                    } else if pages.len() >= 2 {
                        // Campaign 5.3 (`macos_exp_014`): 2-page speculative lookahead on
                        // `e_core_pool` (`QOS_CLASS_UTILITY`) via rendezvous `sync_channel(0)`
                        // overlaps CPU transduction with Metal GPU rendering while leaving the
                        // P-core cluster uncontended and bounding peak live pages tightly.
                        use rayon::prelude::*;
                        const ECORE_LOOKAHEAD_PAGES: usize =
                            pedefeitor_metal::DEFAULT_APPLE_SILICON_TUNING.ecore_lookahead_pages;

                        let p0 = match transduce_page_entry_with_cache(
                            &doc,
                            &pages[0],
                            dpi,
                            atlas,
                            Some(&media_cache),
                        ) {
                            Ok(p) => p,
                            Err(e) => {
                                eprintln!("Transduce page 0 error: {e}");
                                return ExitCode::FAILURE;
                            }
                        };
                        let mut cached_shapes = atlas.shape_count();
                        let mut snap = atlas.snapshot();

                        let (tx, rx) = std::sync::mpsc::sync_channel::<
                            Result<(usize, TransducedPage), String>,
                        >(0);
                        let doc_ref = &doc;
                        let pages_rest = &pages[1..];
                        let media_ref = &media_cache;
                        let mut render_err: Option<String> = None;

                        std::thread::scope(|s| {
                            s.spawn(move || {
                                pedefeitor_core::pools::e_core_pool().install(|| {
                                    let mut idx = 0usize;
                                    while idx < pages_rest.len() {
                                        let end =
                                            (idx + ECORE_LOOKAHEAD_PAGES).min(pages_rest.len());
                                        let batch: Vec<_> = pages_rest[idx..end]
                                            .par_iter()
                                            .enumerate()
                                            .map(|(off, pe)| {
                                                let p_idx = idx + off + 1;
                                                transduce_page_entry_with_cache(
                                                    doc_ref,
                                                    pe,
                                                    dpi,
                                                    atlas,
                                                    Some(media_ref),
                                                )
                                                .map(|p| (p_idx, p))
                                                .map_err(|e| {
                                                    format!("Transduce page {p_idx} error: {e}")
                                                })
                                            })
                                            .collect();
                                        for item in batch {
                                            if tx.send(item).is_err() {
                                                return;
                                            }
                                        }
                                        idx = end;
                                    }
                                });
                            });

                            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                            if let Some(m) = renderer.metal.as_ref() {
                                use std::collections::VecDeque;
                                // Campaign 6 (`macos_exp_015`): double-buffered (K=2) async Metal
                                // command-buffer pipeline with zero-copy linear unified-memory
                                // render targets (0 `getBytes` copies, 0 extra staging framebuffer).
                                const METAL_ASYNC_INFLIGHT: usize =
                                    pedefeitor_metal::DEFAULT_APPLE_SILICON_TUNING
                                        .async_inflight_command_buffers;
                                let mut in_flight: VecDeque<(
                                    usize,
                                    TransducedPage,
                                    pedefeitor_metal::PendingMetalPage,
                                )> = VecDeque::with_capacity(METAL_ASYNC_INFLIGHT);
                                let to_stats = |page: &TransducedPage,
                                                metrics: pedefeitor_metal::Apple7RenderMetrics|
                                 -> RenderStats {
                                    RenderStats {
                                        total_instances: page.instances.len() as u32,
                                        hw_instanced_draws: metrics.coalesced_draw_calls,
                                        compute_resolve_dispatches: 0,
                                        clip_mask_passes: 0,
                                        rop_fast_path_instances: metrics.rop_fast_path_instances,
                                        programmable_blend_instances: metrics
                                            .programmable_blend_instances,
                                        offscreen_group_spills: metrics.offscreen_group_spills,
                                        draw_break_reasons: metrics.draw_break_reasons,
                                        gpu_encode_submit_ns: metrics.gpu_encode_submit_ns,
                                        gpu_hw_exec_ns: metrics.gpu_hw_exec_ns,
                                        gpu_slab_bytes_used: metrics.gpu_slab_bytes_used,
                                        used_shader_f16: true,
                                    }
                                };
                                let mut collect_one =
                                    |done_idx: usize,
                                     done_page: TransducedPage,
                                     done_job: pedefeitor_metal::PendingMetalPage|
                                     -> Result<(), String> {
                                        let mut tight_buf: Vec<u8> = Vec::new();
                                        let need_pixels =
                                            done_idx == 0 && !no_write_png && out_path.is_some();
                                        let (_plan, metrics) = m
                                            .collect_page_async_view(
                                                done_job,
                                                |pixels, w, h, stride| {
                                                    std::hint::black_box(pixels.first());
                                                    if need_pixels {
                                                        let rb = w * 4;
                                                        if stride == rb {
                                                            tight_buf.extend_from_slice(
                                                                &pixels[..rb * h],
                                                            );
                                                        } else {
                                                            tight_buf.reserve_exact(rb * h);
                                                            for y in 0..h {
                                                                let s = y * stride;
                                                                tight_buf.extend_from_slice(
                                                                    &pixels[s..s + rb],
                                                                );
                                                            }
                                                        }
                                                    }
                                                },
                                            )
                                            .map_err(|e| {
                                                format!("Collect page {done_idx} error: {e}")
                                            })?;
                                        let st = to_stats(&done_page, metrics);
                                        accumulate_page(done_idx, &done_page, &st, &tight_buf);
                                        Ok(())
                                    };

                                match m.submit_page_async(0, &p0, &snap, gpu_counters) {
                                    Ok(job0) => in_flight.push_back((0, p0, job0)),
                                    Err(e) => {
                                        render_err = Some(format!("Submit page 0 error: {e}"));
                                        drop(rx);
                                        return;
                                    }
                                }
                                for item in rx {
                                    let (p_idx, page) = match item {
                                        Ok(v) => v,
                                        Err(e) => {
                                            render_err = Some(e);
                                            return;
                                        }
                                    };
                                    let cur_shapes = atlas.shape_count();
                                    if cur_shapes != cached_shapes {
                                        snap = atlas.snapshot();
                                        cached_shapes = cur_shapes;
                                    }
                                    let job = match m.submit_page_async(
                                        p_idx % METAL_ASYNC_INFLIGHT,
                                        &page,
                                        &snap,
                                        gpu_counters,
                                    ) {
                                        Ok(j) => j,
                                        Err(e) => {
                                            render_err =
                                                Some(format!("Submit page {p_idx} error: {e}"));
                                            return;
                                        }
                                    };
                                    in_flight.push_back((p_idx, page, job));
                                    if in_flight.len() >= METAL_ASYNC_INFLIGHT
                                        && let Some((done_idx, done_page, done_job)) =
                                            in_flight.pop_front()
                                        && let Err(e) = collect_one(done_idx, done_page, done_job)
                                    {
                                        render_err = Some(e);
                                        return;
                                    }
                                }
                                while let Some((done_idx, done_page, done_job)) =
                                    in_flight.pop_front()
                                {
                                    if let Err(e) = collect_one(done_idx, done_page, done_job) {
                                        render_err = Some(e);
                                        return;
                                    }
                                }
                                return;
                            }

                            match renderer.render_into(&p0, &snap, gpu_counters, &mut reusable_fb) {
                                Ok(st) => accumulate_page(0, &p0, &st, reusable_fb.as_slice()),
                                Err(e) => {
                                    render_err = Some(format!("Render page 0 error: {e}"));
                                    drop(rx);
                                    return;
                                }
                            }
                            drop(p0);
                            for item in rx {
                                let (p_idx, page) = match item {
                                    Ok(v) => v,
                                    Err(e) => {
                                        render_err = Some(e);
                                        return;
                                    }
                                };
                                let cur_shapes = atlas.shape_count();
                                if cur_shapes != cached_shapes {
                                    snap = atlas.snapshot();
                                    cached_shapes = cur_shapes;
                                }
                                match renderer.render_into(
                                    &page,
                                    &snap,
                                    gpu_counters,
                                    &mut reusable_fb,
                                ) {
                                    Ok(st) => {
                                        accumulate_page(p_idx, &page, &st, reusable_fb.as_slice());
                                    }
                                    Err(e) => {
                                        render_err =
                                            Some(format!("Render page {p_idx} error: {e}"));
                                        return;
                                    }
                                }
                            }
                        });
                        if let Some(e) = render_err {
                            eprintln!("{e}");
                            return ExitCode::FAILURE;
                        }
                        Some(snap)
                    } else {
                        let mut cached_shapes = usize::MAX;
                        let mut snap_opt: Option<SlugAtlasSnapshot> = None;
                        for (p_idx, pe) in pages.iter().enumerate() {
                            let page = match transduce_page_entry_with_cache(
                                &doc,
                                pe,
                                dpi,
                                atlas,
                                Some(&media_cache),
                            ) {
                                Ok(p) => p,
                                Err(e) => {
                                    eprintln!("Transduce page {p_idx} error: {e}");
                                    return ExitCode::FAILURE;
                                }
                            };
                            let cur_shapes = atlas.shape_count();
                            if snap_opt.is_none() || cur_shapes != cached_shapes {
                                snap_opt = Some(atlas.snapshot());
                                cached_shapes = cur_shapes;
                            }
                            let snap = snap_opt.as_ref().unwrap();
                            let stats = match renderer.render_into(
                                &page,
                                snap,
                                gpu_counters,
                                &mut reusable_fb,
                            ) {
                                Ok(r) => r,
                                Err(e) => {
                                    eprintln!("Render page {p_idx} error: {e}");
                                    return ExitCode::FAILURE;
                                }
                            };
                            accumulate_page(p_idx, &page, &stats, reusable_fb.as_slice());
                        }
                        snap_opt
                    };

                    agg_report.slug_atlas_hits = atlas.hits().saturating_sub(hits_before_doc);
                    agg_report.slug_atlas_misses = atlas.misses().saturating_sub(misses_before_doc);
                    agg_report.slug_band_compile_ns =
                        atlas.compile_ns().saturating_sub(compile_ns_before_doc);
                    if let Some(ref snap) = final_snap {
                        let (max_b, p95_b) = compute_band_curve_histogram(snap.bands.as_slice());
                        agg_report.max_curves_per_band = max_b;
                        agg_report.p95_curves_per_band = p95_b;
                    }
                    agg_report.wall_clock_total_ns = t_total.elapsed().as_nanos() as u64;
                    agg_report.gpu_hw_exec_ns = any_hw.then_some(total_gpu_hw);
                    agg_report.peak_rss_bytes = current_peak_rss_bytes();
                    if let Some(ref sj) = stats_json {
                        if let Err(e) = emit_telemetry_json(sj, &agg_report) {
                            eprintln!("Telemetry JSON error: {e}");
                            return ExitCode::FAILURE;
                        }
                    } else {
                        println!(
                            "Rendered {} ({} pages @ {dpi} DPI) via {} | insts={} draws={} gpu_hw={:?}ns in {:.2} ms",
                            pdf_path.display(),
                            pages.len(),
                            renderer.active_name(),
                            agg_report.emitted_instances,
                            agg_report.coalesced_draw_calls,
                            agg_report.gpu_hw_exec_ns,
                            agg_report.wall_clock_total_ns as f64 / 1e6,
                        );
                    }
                    return ExitCode::SUCCESS;
                }

                let page = match transduce_page(&doc, page_idx, dpi, atlas) {
                    Ok(p) => p,
                    Err(e) => {
                        eprintln!("Transduce error: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                let snap = atlas.snapshot();
                let mut fb = PageAlignedFramebuffer::new();
                match renderer.render_into(&page, &snap, gpu_counters, &mut fb) {
                    Ok(stats) => {
                        let wall_ns = t_total.elapsed().as_nanos() as u64;
                        let dt = t_total.elapsed();
                        let (w, h) = (page.page_width_px(), page.page_height_px());
                        if !no_write_png
                            && let Some(ref op) = out_path
                            && let Err(e) = save_png_rgba(op, w, h, fb.as_slice())
                        {
                            eprintln!("Save error: {e}");
                            return ExitCode::FAILURE;
                        }
                        if let Some(ref sj) = stats_json {
                            let doc_name = pdf_path
                                .file_name()
                                .unwrap_or_default()
                                .to_string_lossy()
                                .into_owned();
                            let report = build_telemetry_report(
                                &doc_name,
                                page_idx as u32,
                                renderer.backend_tag(),
                                dpi,
                                xref_ns,
                                wall_ns,
                                &page,
                                &snap,
                                &stats,
                            );
                            if let Err(e) = emit_telemetry_json(sj, &report) {
                                eprintln!("Telemetry JSON error: {e}");
                                return ExitCode::FAILURE;
                            }
                        } else {
                            println!(
                                "Rendered {} page {} ({w}x{h} @ {dpi} DPI) via {} | insts={} draws={} gpu_hw={:?}ns in {:.2} ms -> {}",
                                pdf_path.display(),
                                page_idx,
                                renderer.active_name(),
                                stats.total_instances,
                                stats.hw_instanced_draws,
                                stats.gpu_hw_exec_ns,
                                dt.as_secs_f64() * 1000.0,
                                out_path
                                    .as_deref()
                                    .map(|p| p.display().to_string())
                                    .unwrap_or_else(|| "<none>".into()),
                            );
                        }
                        ExitCode::SUCCESS
                    }
                    Err(e) => {
                        eprintln!("Render error: {e}");
                        ExitCode::FAILURE
                    }
                }
            }
            "zoom-trace" => {
                if args.len() < 4 {
                    eprintln!(
                        "Usage: pedefeitor zoom-trace <input.pdf> <trace.json> [--dpi 150] [--backend auto|vulkan|metal|wgpu|ref] [--stats-json <path|->]"
                    );
                    return ExitCode::FAILURE;
                }
                let pdf_path = PathBuf::from(&args[2]);
                let trace_path = PathBuf::from(&args[3]);
                let mut dpi = 150.0f32;
                let mut backend = BackendKind::Auto;
                let mut vk_blend = BlendPolicy::Auto;
                let mut stats_json: Option<String> = None;
                let mut i = 4;
                while i < args.len() {
                    match args[i].as_str() {
                        "--dpi" if i + 1 < args.len() => {
                            dpi = args[i + 1].parse().unwrap_or(150.0);
                            i += 2;
                        }
                        "--backend" if i + 1 < args.len() => {
                            backend = BackendKind::parse(&args[i + 1]);
                            i += 2;
                        }
                        "--vk-blend-path" if i + 1 < args.len() => {
                            vk_blend = parse_vk_blend_policy(&args[i + 1]);
                            i += 2;
                        }
                        "--stats-json" if i + 1 < args.len() => {
                            stats_json = Some(args[i + 1].clone());
                            i += 2;
                        }
                        _ => i += 1,
                    }
                }
                #[derive(serde::Deserialize)]
                struct ZoomFrame {
                    zoom: f32,
                    pan_x: f32,
                    pan_y: f32,
                }
                #[derive(serde::Deserialize)]
                struct ZoomTraceFile {
                    frames: Vec<ZoomFrame>,
                }
                let trace_raw = match std::fs::read_to_string(&trace_path) {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("Read trace error: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                let trace: ZoomTraceFile = match serde_json::from_str(&trace_raw) {
                    Ok(t) => t,
                    Err(e) => {
                        eprintln!("Parse trace error: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                let renderer = match V2Renderer::new(backend, vk_blend) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("Backend error: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                let t_xref = Instant::now();
                let Ok(buf) = PdfBuffer::open_file(&pdf_path) else {
                    return ExitCode::FAILURE;
                };
                let dec = CodecStreamDecompressor;
                let Ok(doc) = PdfDocument::open_with_decompressor(
                    buf.as_slice(),
                    RenderLimits::default(),
                    &dec,
                ) else {
                    return ExitCode::FAILURE;
                };
                let xref_ns = t_xref.elapsed().as_nanos() as u64;
                let atlas = BandCurveAtlas::global();
                let Ok(mut page) = transduce_page(&doc, 0, dpi, atlas) else {
                    return ExitCode::FAILURE;
                };
                let snap = atlas.snapshot();

                // Execute all 120 interactive zoom/pan frames WITHOUT re-transducing
                // and reusing ONE pre-faulted PageAlignedFramebuffer (zero mmap/munmap per frame!).
                let mut zoom_fb = PageAlignedFramebuffer::new();
                let t_frames = Instant::now();
                let mut total_gpu_hw_ns = 0u64;
                let mut has_hw_ts = false;
                let mut total_enc_ns = 0u64;
                let mut last_stats = RenderStats::default();
                let n_frames = trace.frames.len().max(1) as u64;
                for f in &trace.frames {
                    page.set_viewport_zoom_pan(f.zoom, f.zoom, f.pan_x, f.pan_y);
                    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                    let res = if let Some(ref m) = renderer.metal {
                        m.render_page_zero_copy_view(&page, &snap, false, |pixels, _w, _h, _s| {
                            std::hint::black_box(pixels.first());
                        })
                        .map(|(_plan, metrics)| RenderStats {
                            total_instances: page.instances.len() as u32,
                            hw_instanced_draws: metrics.coalesced_draw_calls,
                            compute_resolve_dispatches: 0,
                            clip_mask_passes: 0,
                            rop_fast_path_instances: metrics.rop_fast_path_instances,
                            programmable_blend_instances: metrics.programmable_blend_instances,
                            offscreen_group_spills: metrics.offscreen_group_spills,
                            draw_break_reasons: metrics.draw_break_reasons,
                            gpu_encode_submit_ns: metrics.gpu_encode_submit_ns,
                            gpu_hw_exec_ns: metrics.gpu_hw_exec_ns,
                            gpu_slab_bytes_used: metrics.gpu_slab_bytes_used,
                            used_shader_f16: true,
                        })
                        .map_err(|e| e.to_string())
                    } else {
                        renderer.render_into(&page, &snap, false, &mut zoom_fb)
                    };
                    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
                    let res = renderer.render_into(&page, &snap, false, &mut zoom_fb);
                    match res {
                        Ok(st) => {
                            total_enc_ns = total_enc_ns.saturating_add(st.gpu_encode_submit_ns);
                            if let Some(hw) = st.gpu_hw_exec_ns {
                                total_gpu_hw_ns = total_gpu_hw_ns.saturating_add(hw);
                                has_hw_ts = true;
                            }
                            last_stats = st;
                        }
                        Err(e) => {
                            eprintln!("Zoom frame render error: {e}");
                            return ExitCode::FAILURE;
                        }
                    }
                }
                let avg_frame_ns = (t_frames.elapsed().as_nanos() as u64) / n_frames;
                last_stats.gpu_encode_submit_ns = total_enc_ns / n_frames;
                last_stats.gpu_hw_exec_ns = has_hw_ts.then_some(total_gpu_hw_ns / n_frames);
                if let Some(ref sj) = stats_json {
                    let mut rep = build_telemetry_report(
                        "05_interactive_zoom_trace.json",
                        0,
                        renderer.backend_tag(),
                        dpi,
                        xref_ns,
                        avg_frame_ns,
                        &page,
                        &snap,
                        &last_stats,
                    );
                    // Per-frame interactive transduce cost is 0ns (viewport uniform-only zoom!)
                    rep.ring_inflate_transduce_ns = 0;
                    rep.slug_band_compile_ns = 0;
                    rep.media_decode_ns = 0;
                    if let Err(e) = emit_telemetry_json(sj, &rep) {
                        eprintln!("Telemetry JSON error: {e}");
                        return ExitCode::FAILURE;
                    }
                } else {
                    println!(
                        "Zoom trace ({n_frames} frames) via {}: avg_frame={:.3}ms avg_gpu_hw={:?}ns",
                        renderer.active_name(),
                        avg_frame_ns as f64 / 1e6,
                        last_stats.gpu_hw_exec_ns
                    );
                }
                ExitCode::SUCCESS
            }
            "diff-png" => {
                if args.len() < 4 {
                    eprintln!("Usage: pedefeitor diff-png <a.png> <b.png>");
                    return ExitCode::FAILURE;
                }
                let Ok((w1, h1, img1)) = load_png_rgba(Path::new(&args[2])) else {
                    return ExitCode::FAILURE;
                };
                let Ok((w2, h2, img2)) = load_png_rgba(Path::new(&args[3])) else {
                    return ExitCode::FAILURE;
                };
                let m = compute_diff_metrics(w1, h1, &img1, w2, h2, &img2);
                println!(
                    "SSIM={:.6} MAX_DELTA={} MEAN_ABS_DELTA={:.4} SIZE={}x{}",
                    m.ssim, m.max_channel_delta, m.mean_abs_delta, m.width, m.height
                );
                ExitCode::SUCCESS
            }
            "diff" => {
                if args.len() < 3 {
                    eprintln!(
                        "Usage: pedefeitor diff <input.pdf> [--dpi 150] [--page 0] [--backend auto|vulkan|metal|wgpu|ref] [--ref ref.png]"
                    );
                    return ExitCode::FAILURE;
                }
                let pdf_path = PathBuf::from(&args[2]);
                let mut dpi = 150.0f32;
                let mut page_idx: Option<usize> = None;
                let mut backend = BackendKind::Auto;
                let mut vk_blend = BlendPolicy::Auto;
                let mut explicit_ref: Option<PathBuf> = None;
                let mut i = 3;
                while i < args.len() {
                    match args[i].as_str() {
                        "--dpi" if i + 1 < args.len() => {
                            dpi = args[i + 1].parse().unwrap_or(150.0);
                            i += 2;
                        }
                        "--page" if i + 1 < args.len() => {
                            page_idx = args[i + 1].parse().ok();
                            i += 2;
                        }
                        "--backend" if i + 1 < args.len() => {
                            backend = BackendKind::parse(&args[i + 1]);
                            i += 2;
                        }
                        "--vk-blend-path" if i + 1 < args.len() => {
                            vk_blend = parse_vk_blend_policy(&args[i + 1]);
                            i += 2;
                        }
                        "--ref" if i + 1 < args.len() => {
                            explicit_ref = Some(PathBuf::from(&args[i + 1]));
                            i += 2;
                        }
                        _ => i += 1,
                    }
                }
                let renderer = match V2Renderer::new(backend, vk_blend) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("Backend error: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                let Ok(buf) = PdfBuffer::open_file(&pdf_path) else {
                    return ExitCode::FAILURE;
                };
                let dec = CodecStreamDecompressor;
                let Ok(doc) = PdfDocument::open_with_decompressor(
                    buf.as_slice(),
                    RenderLimits::default(),
                    &dec,
                ) else {
                    return ExitCode::FAILURE;
                };
                let Ok(pages) = doc.collect_pages(&dec) else {
                    return ExitCode::FAILURE;
                };
                let range: Vec<usize> = match page_idx {
                    Some(p) => vec![p],
                    None => (0..pages.len()).collect(),
                };
                let atlas = BandCurveAtlas::global();
                let tmp_dir = std::env::temp_dir().join("pedefeitor_diff");
                let _ = std::fs::create_dir_all(&tmp_dir);

                for p in range {
                    let t0 = Instant::now();
                    let Ok(tpage) = transduce_page_entry(&doc, &pages[p], dpi, atlas) else {
                        continue;
                    };
                    let snap = atlas.snapshot();
                    let Ok((rgba, _)) = renderer.render_rgba(&tpage, &snap) else {
                        continue;
                    };
                    let dt = t0.elapsed();
                    let ref_png = if let Some(ref er) = explicit_ref {
                        er.clone()
                    } else {
                        let rp = tmp_dir.join(format!("ref_p{p}.png"));
                        if let Err(e) = render_mupdf_page(&pdf_path, p, dpi, &rp) {
                            eprintln!("Oracle error: {e}");
                            return ExitCode::FAILURE;
                        }
                        rp
                    };
                    let Ok((rw, rh, r_rgba)) = load_png_rgba(&ref_png) else {
                        return ExitCode::FAILURE;
                    };
                    let m = compute_diff_metrics(
                        tpage.page_width_px(),
                        tpage.page_height_px(),
                        &rgba,
                        rw,
                        rh,
                        &r_rgba,
                    );
                    println!(
                        "page={p} SSIM={:.6} max_delta={:3} mean_delta={:.3} cand={}x{} ref={}x{} time={:.2}ms",
                        m.ssim,
                        m.max_channel_delta,
                        m.mean_abs_delta,
                        tpage.page_width_px(),
                        tpage.page_height_px(),
                        rw,
                        rh,
                        dt.as_secs_f64() * 1000.0
                    );
                }
                ExitCode::SUCCESS
            }
            "eval-corpus" => {
                if args.len() < 3 {
                    eprintln!(
                        "Usage: pedefeitor eval-corpus <dir> [--dpi 150] [--limit 220] [--backend auto|vulkan|metal|wgpu|ref]"
                    );
                    return ExitCode::FAILURE;
                }
                let dir = PathBuf::from(&args[2]);
                let mut dpi = 150.0f32;
                let mut limit = 250usize;
                let mut backend = BackendKind::Auto;
                let mut vk_blend = BlendPolicy::Auto;
                let mut i = 3;
                while i < args.len() {
                    match args[i].as_str() {
                        "--dpi" if i + 1 < args.len() => {
                            dpi = args[i + 1].parse().unwrap_or(150.0);
                            i += 2;
                        }
                        "--limit" if i + 1 < args.len() => {
                            limit = args[i + 1].parse().unwrap_or(250);
                            i += 2;
                        }
                        "--backend" if i + 1 < args.len() => {
                            backend = BackendKind::parse(&args[i + 1]);
                            i += 2;
                        }
                        "--vk-blend-path" if i + 1 < args.len() => {
                            vk_blend = parse_vk_blend_policy(&args[i + 1]);
                            i += 2;
                        }
                        _ => i += 1,
                    }
                }
                let renderer = match V2Renderer::new(backend, vk_blend) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("Backend error: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                println!("Backend: {}", renderer.active_name());

                let mut pdfs: Vec<PathBuf> = std::fs::read_dir(&dir)
                    .into_iter()
                    .flatten()
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("pdf"))
                    })
                    .collect();
                pdfs.sort();
                pdfs.truncate(limit);

                let atlas = BandCurveAtlas::global();
                let tmp_dir = std::env::temp_dir().join("pedefeitor_corpus_eval");
                let _ = std::fs::create_dir_all(&tmp_dir);
                let mut scores: Vec<(String, f64, u8, f64)> = Vec::new();
                let mut total_ms = 0.0f64;

                for pdf_path in &pdfs {
                    let name = pdf_path
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned();
                    let Ok(buf) = PdfBuffer::open_file(pdf_path) else {
                        continue;
                    };
                    let dec = CodecStreamDecompressor;
                    let Ok(doc) = PdfDocument::open_with_decompressor(
                        buf.as_slice(),
                        RenderLimits::default(),
                        &dec,
                    ) else {
                        continue;
                    };
                    if doc.xref.encrypt_id.is_some() {
                        continue;
                    }
                    let Ok(pages) = doc.collect_pages(&dec) else {
                        continue;
                    };
                    let Some(page0) = pages.first() else {
                        continue;
                    };
                    let max_pt = page0
                        .media_box
                        .width()
                        .max(page0.media_box.height())
                        .max(1.0);
                    let eff_dpi = if max_pt * (dpi / 72.0) > 2048.0 {
                        (2048.0 / max_pt) * 72.0
                    } else {
                        dpi
                    };
                    let t0 = Instant::now();
                    let Ok(tpage) = transduce_page_entry(&doc, page0, eff_dpi, atlas) else {
                        continue;
                    };
                    let snap = atlas.snapshot();
                    let Ok((rgba, _)) = renderer.render_rgba(&tpage, &snap) else {
                        continue;
                    };
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    total_ms += ms;

                    let ref_png = tmp_dir.join(format!("{name}_{eff_dpi:.1}.ref.png"));
                    if !ref_png.exists() {
                        let _ = render_mupdf_page(pdf_path, 0, eff_dpi, &ref_png);
                    }
                    if let Ok((rw, rh, r_rgba)) = load_png_rgba(&ref_png) {
                        let m = compute_diff_metrics(
                            tpage.page_width_px(),
                            tpage.page_height_px(),
                            &rgba,
                            rw,
                            rh,
                            &r_rgba,
                        );
                        scores.push((name, m.ssim, m.max_channel_delta, ms));
                    }
                }

                scores.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
                let n = scores.len();
                let median = if n > 0 { scores[n / 2].1 } else { 0.0 };
                let mean = if n > 0 {
                    scores.iter().map(|s| s.1).sum::<f64>() / n as f64
                } else {
                    0.0
                };
                let ge99 = scores.iter().filter(|s| s.1 >= 0.99).count();
                println!("=== V2 ZERO-IR CORPUS EVAL ({n} PDFs) ===");
                println!(
                    "MEDIAN_SSIM={median:.6}  MEAN_SSIM={mean:.6}  >=0.99: {ge99}/{n}  TOTAL_TIME={total_ms:.1}ms  AVG={:.2}ms/page",
                    if n > 0 { total_ms / n as f64 } else { 0.0 }
                );
                println!("--- Worst 15 PDFs ---");
                for (name, ssim, md, ms) in scores.iter().take(15) {
                    println!("  {ssim:.6}  max_d={md:3}  {ms:6.2}ms  {name}");
                }
                ExitCode::SUCCESS
            }
            "profile" => {
                if args.len() < 5 {
                    eprintln!("Usage: pedefeitor profile <file.pdf> <side_px> <page1> [page2...]");
                    return ExitCode::FAILURE;
                }
                let pdf_path = Path::new(&args[2]);
                let side_px: u32 = args[3].parse().unwrap_or(1000);
                let req_pages: Vec<usize> =
                    args[4..].iter().filter_map(|s| s.parse().ok()).collect();

                let renderer = match V2Renderer::new(BackendKind::Auto, BlendPolicy::Auto) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("Backend error: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                let t0 = Instant::now();
                let Ok(buf) = PdfBuffer::open_file(pdf_path) else {
                    return ExitCode::FAILURE;
                };
                let dec = CodecStreamDecompressor;
                let Ok(doc) = PdfDocument::open_with_decompressor(
                    buf.as_slice(),
                    RenderLimits::default(),
                    &dec,
                ) else {
                    return ExitCode::FAILURE;
                };
                let mut obj_cache = ObjStmCache::new();
                let total_pages = doc.page_count(&mut obj_cache, &dec).unwrap_or(0);
                let open_ms = t0.elapsed().as_secs_f64() * 1000.0;
                println!(
                    "FILE {} | backend={} | open={open_ms:.2}ms pages={total_pages}",
                    pdf_path.display(),
                    renderer.active_name()
                );

                let atlas = BandCurveAtlas::global();
                for p in req_pages {
                    let tp = Instant::now();
                    let Ok(pe) = doc.get_page(p - 1, &mut obj_cache, &dec) else {
                        continue;
                    };
                    let max_pt = pe.media_box.width().max(pe.media_box.height()).max(1.0);
                    let dpi = (side_px as f32 / max_pt) * 72.0;
                    let tt = Instant::now();
                    let Ok(tpage) = transduce_page_entry(&doc, &pe, dpi, atlas) else {
                        continue;
                    };
                    let t_transduce = tt.elapsed().as_secs_f64() * 1000.0;
                    let snap = atlas.snapshot();
                    let tr = Instant::now();
                    let Ok((_, stats)) = renderer.render_rgba(&tpage, &snap) else {
                        continue;
                    };
                    let t_gpu = tr.elapsed().as_secs_f64() * 1000.0;
                    let sdf_rects = tpage
                        .instances
                        .as_slice()
                        .iter()
                        .filter(|i| i.kind() == Some(PrimKind::SdfRect))
                        .count();
                    let slug_shapes = tpage
                        .instances
                        .as_slice()
                        .iter()
                        .filter(|i| i.kind() == Some(PrimKind::SlugShape))
                        .count();
                    println!(
                        "  p{p:<4} {}x{} tot={:6.2}ms | transduce={t_transduce:6.2}ms gpu={t_gpu:6.2}ms | insts={} (rect={sdf_rects} slug={slug_shapes} imgs={}) draws={} resolves={} clips={}",
                        tpage.page_width_px(),
                        tpage.page_height_px(),
                        tp.elapsed().as_secs_f64() * 1000.0,
                        stats.total_instances,
                        tpage.images.len(),
                        stats.hw_instanced_draws,
                        stats.compute_resolve_dispatches,
                        stats.clip_mask_passes,
                    );
                }
                ExitCode::SUCCESS
            }
            other => {
                eprintln!("Unknown subcommand: {other}");
                ExitCode::FAILURE
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn ssim_identical_images_is_one() {
            let img = vec![128u8; 32 * 32 * 4];
            let m = compute_diff_metrics(32, 32, &img, 32, 32, &img);
            assert!((m.ssim - 1.0).abs() < 1e-9);
            assert_eq!(m.max_channel_delta, 0);
        }

        #[test]
        fn ssim_detects_difference() {
            let a = vec![255u8; 32 * 32 * 4];
            let mut b = vec![255u8; 32 * 32 * 4];
            for px in b.as_chunks_mut::<4>().0.iter_mut().take(512) {
                px[0] = 0;
                px[1] = 0;
                px[2] = 0;
            }
            let m = compute_diff_metrics(32, 32, &a, 32, 32, &b);
            assert!(m.ssim < 0.7);
            assert_eq!(m.max_channel_delta, 255);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> std::process::ExitCode {
    native::run()
}
