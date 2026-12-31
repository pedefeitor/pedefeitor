//! `cargo xtask perf` — Agent-Readable Diagnostic Probes, Baselines, Comparisons & Gates.
//!
//! Subcommands:
//! 1. `cargo xtask perf baseline --tag <name>`
//! 2. `cargo xtask perf compare --base <tag> --cand <tag>`
//! 3. `cargo xtask perf cpu-hotspots --archetype <id>`
//! 4. `cargo xtask perf asm --symbol <fn_path>`
//! 5. `cargo xtask perf gpu-audit --archetype <id>`
//! 6. `cargo xtask perf gate`

use std::collections::BTreeMap;
#[cfg(target_os = "macos")]
use std::collections::BTreeSet;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
#[cfg(target_os = "macos")]
use std::process::Child;
use std::process::{Command, ExitCode};
#[cfg(target_os = "macos")]
use std::time::Duration;
use std::time::Instant;

#[cfg(target_os = "macos")]
struct CaffeinateGuard(Option<Child>);

#[cfg(target_os = "macos")]
impl CaffeinateGuard {
    fn acquire() -> Self {
        let pid = std::process::id().to_string();
        let child = Command::new("caffeinate")
            .args(["-dims", "-w", &pid])
            .spawn()
            .ok();
        Self(child)
    }
}

#[cfg(target_os = "macos")]
impl Drop for CaffeinateGuard {
    fn drop(&mut self) {
        if let Some(ref mut c) = self.0 {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

#[cfg(not(target_os = "macos"))]
struct CaffeinateGuard;

#[cfg(not(target_os = "macos"))]
impl CaffeinateGuard {
    fn acquire() -> Self {
        Self
    }
}

use pedefeitor_core::RenderTelemetryReport;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize)]
struct CorpusManifest {
    archetypes: Vec<ArchetypeEntry>,
}

#[derive(Debug, Clone, Deserialize)]
struct ArchetypeEntry {
    id: String,
    kind: String,
    path: String,
    ref_png: Option<String>,
    trace: Option<String>,
    pages: Option<u32>,
    dpi: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CompetitorTiming {
    tool: String,
    median_ms: f64,
    mean_ms: f64,
    min_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ArchetypeSnapshot {
    id: String,
    telemetry: RenderTelemetryReport,
    median_wall_ns: u64,
    median_transduce_ns: u64,
    median_gpu_hw_ns: Option<u64>,
    ssim: Option<f64>,
    competitors: Vec<CompetitorTiming>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BaselineSnapshot {
    tag: String,
    git_rev: String,
    archetypes: Vec<ArchetypeSnapshot>,
    divan_summary: BTreeMap<String, f64>,
    min_ssim: f64,
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn load_manifest(root: &Path) -> Result<CorpusManifest, String> {
    let p = root.join("perf/corpus_manifest.json");
    let raw =
        std::fs::read_to_string(&p).map_err(|e| format!("failed to read {}: {e}", p.display()))?;
    serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", p.display()))
}

fn ensure_cli_built(root: &Path, profile: &str) -> Result<PathBuf, String> {
    let mut cmd = Command::new("cargo");
    cmd.current_dir(root)
        .arg("build")
        .arg("-p")
        .arg("pedefeitor-cli")
        .arg("--bin")
        .arg("pedefeitor");
    if profile == "profiling" {
        cmd.arg("--profile").arg("profiling");
        cmd.env("RUSTFLAGS", "-C force-frame-pointers=yes");
    } else {
        cmd.arg("--release");
    }
    let status = cmd
        .status()
        .map_err(|e| format!("cargo build pedefeitor: {e}"))?;
    if !status.success() {
        return Err("cargo build pedefeitor failed".into());
    }
    let dir = if profile == "profiling" {
        "target/profiling"
    } else {
        "target/release"
    };
    Ok(root.join(dir).join("pedefeitor"))
}

fn find_validation_layer_env() -> Option<(String, String)> {
    // Check system validation layers first, then workspace scratch vktools if downloaded
    for dir in [
        "/usr/share/vulkan/explicit_layer.d",
        "/etc/vulkan/explicit_layer.d",
    ] {
        if Path::new(dir)
            .join("VkLayer_khronos_validation.json")
            .is_file()
        {
            return Some((dir.to_string(), String::new()));
        }
    }
    if let Ok(p) = std::env::var("VK_ADD_LAYER_PATH")
        && Path::new(&p)
            .join("VkLayer_khronos_validation.json")
            .is_file()
    {
        return Some((p, std::env::var("LD_LIBRARY_PATH").unwrap_or_default()));
    }
    // Check standard scratch download location
    if let Ok(home) = std::env::var("HOME") {
        let base = PathBuf::from(home).join(".config/orca/agy-sessions");
        if let Ok(entries) = std::fs::read_dir(&base) {
            for e in entries.flatten() {
                let brain = e.path().join("brain");
                if let Ok(convs) = std::fs::read_dir(&brain) {
                    for c in convs.flatten() {
                        let vk = c.path().join("scratch/vktools/root");
                        let layer_dir = vk.join("usr/share/vulkan/explicit_layer.d");
                        let lib_dir = vk.join("usr/lib/x86_64-linux-gnu");
                        if layer_dir.join("VkLayer_khronos_validation.json").is_file() {
                            return Some((
                                layer_dir.to_string_lossy().into_owned(),
                                lib_dir.to_string_lossy().into_owned(),
                            ));
                        }
                    }
                }
            }
        }
    }
    None
}

fn run_archetype_once(
    root: &Path,
    cli: &Path,
    arch: &ArchetypeEntry,
    save_png: Option<&Path>,
    gpu_counters: bool,
    enable_validation: bool,
) -> Result<RenderTelemetryReport, String> {
    let mut cmd = Command::new(cli);
    cmd.current_dir(root);
    if enable_validation {
        cmd.env("PEDEFEITOR_VK_VALIDATION", "1");
        cmd.env("MTL_SHADER_VALIDATION", "1");
        cmd.env("MTL_DEBUG_LAYER", "1");
        if let Some((layer_path, lib_path)) = find_validation_layer_env() {
            cmd.env("VK_ADD_LAYER_PATH", layer_path);
            if !lib_path.is_empty() {
                cmd.env("LD_LIBRARY_PATH", lib_path);
            }
        }
    }
    if arch.kind == "zoom_trace" {
        let trace = arch
            .trace
            .as_deref()
            .ok_or_else(|| format!("archetype {} missing trace path", arch.id))?;
        cmd.arg("zoom-trace")
            .arg(&arch.path)
            .arg(trace)
            .arg("--dpi")
            .arg(format!("{}", arch.dpi))
            .arg("--stats-json")
            .arg("-");
    } else {
        cmd.arg("render")
            .arg(&arch.path)
            .arg("--dpi")
            .arg(format!("{}", arch.dpi))
            .arg("--stats-json")
            .arg("-");
        if arch.pages.unwrap_or(1) > 1 {
            cmd.arg("--all-pages");
        }
        if let Some(p) = save_png {
            cmd.arg("-o").arg(p);
        } else {
            cmd.arg("--no-save");
        }
        if gpu_counters {
            cmd.arg("--gpu-counters");
        }
    }
    let out = cmd
        .output()
        .map_err(|e| format!("run pedefeitor-cli on {}: {e}", arch.id))?;
    if !out.status.success() {
        return Err(format!(
            "pedefeitor-cli failed on {}: {}",
            arch.id,
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let json_start = stdout
        .find('{')
        .ok_or_else(|| format!("no JSON found in stdout for {}: {stdout}", arch.id))?;
    serde_json::from_str(&stdout[json_start..]).map_err(|e| {
        format!(
            "parse telemetry JSON for {}: {e}\n{}",
            arch.id,
            &stdout[json_start..]
        )
    })
}

fn load_png_rgba(path: &Path) -> Result<(u32, u32, Vec<u8>), String> {
    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut decoder = png::Decoder::new(BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(|e| format!("png info: {e}"))?;
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap_or(0)];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| format!("png frame: {e}"))?;
    let raw = &buf[..info.buffer_size()];
    let mut rgba = Vec::with_capacity((info.width as usize) * (info.height as usize) * 4);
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
        other => return Err(format!("unsupported color type {other:?}")),
    }
    Ok((info.width, info.height, rgba))
}

fn compute_ssim(w1: u32, h1: u32, img1: &[u8], w2: u32, h2: u32, img2: &[u8]) -> f64 {
    let w = w1.min(w2) as usize;
    let h = h1.min(h2) as usize;
    if w == 0 || h == 0 {
        return 0.0;
    }
    let mut lum1 = vec![0.0f64; w * h];
    let mut lum2 = vec![0.0f64; w * h];
    for y in 0..h {
        let row1 = y * (w1 as usize) * 4;
        let row2 = y * (w2 as usize) * 4;
        for x in 0..w {
            let i1 = row1 + x * 4;
            let i2 = row2 + x * 4;
            lum1[y * w + x] =
                0.299 * img1[i1] as f64 + 0.587 * img1[i1 + 1] as f64 + 0.114 * img1[i1 + 2] as f64;
            lum2[y * w + x] =
                0.299 * img2[i2] as f64 + 0.587 * img2[i2 + 1] as f64 + 0.114 * img2[i2 + 2] as f64;
        }
    }
    let c1 = (0.01 * 255.0_f64).powi(2);
    let c2 = (0.03 * 255.0_f64).powi(2);
    let win = 8usize.min(w).min(h);
    let stride = (win / 2).max(1);
    let mut sum = 0.0;
    let mut cnt = 0u64;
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
            sum += ((2.0 * mu1 * mu2 + c1) * (2.0 * cov + c2))
                / ((mu1 * mu1 + mu2 * mu2 + c1) * (v1 + v2 + c2));
            cnt += 1;
            x += stride;
        }
        y += stride;
    }
    if cnt > 0 { sum / cnt as f64 } else { 0.0 }
}

fn benchmark_competitors(root: &Path, arch: &ArchetypeEntry) -> Vec<CompetitorTiming> {
    if arch.kind != "pdf" {
        return Vec::new();
    }
    let mut results = Vec::new();
    let pdf_abs = root.join(&arch.path);
    let tmp_prefix = std::env::temp_dir().join(format!("xtask_comp_{}", arch.id));

    // Competitor 1: pdftoppm (Poppler) if installed
    if Command::new("pdftoppm").arg("-v").output().is_ok() {
        let mut times = Vec::new();
        for run in 0..4usize {
            let t0 = Instant::now();
            let ok = Command::new("pdftoppm")
                .arg("-png")
                .arg("-r")
                .arg(format!("{}", arch.dpi as u32))
                .arg("-f")
                .arg("1")
                .arg("-l")
                .arg(format!("{}", arch.pages.unwrap_or(1)))
                .arg(&pdf_abs)
                .arg(&tmp_prefix)
                .output()
                .is_ok_and(|o| o.status.success());
            if ok && run >= 1 {
                times.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
        }
        if !times.is_empty() {
            times.sort_by(|a, b| a.total_cmp(b));
            results.push(CompetitorTiming {
                tool: "pdftoppm".into(),
                median_ms: times[times.len() / 2],
                mean_ms: times.iter().sum::<f64>() / times.len() as f64,
                min_ms: times[0],
            });
        }
    }

    // Competitor 2: mutool draw (or pymupdf) if available
    if Command::new("mutool").arg("-v").output().is_ok() {
        let mut times = Vec::new();
        let out_pat = std::env::temp_dir().join(format!("xtask_mu_{}_%d.png", arch.id));
        for run in 0..4usize {
            let t0 = Instant::now();
            let ok = Command::new("mutool")
                .arg("draw")
                .arg("-r")
                .arg(format!("{}", arch.dpi as u32))
                .arg("-o")
                .arg(&out_pat)
                .arg(&pdf_abs)
                .output()
                .is_ok_and(|o| o.status.success());
            if ok && run >= 1 {
                times.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
        }
        if !times.is_empty() {
            times.sort_by(|a, b| a.total_cmp(b));
            results.push(CompetitorTiming {
                tool: "mutool".into(),
                median_ms: times[times.len() / 2],
                mean_ms: times.iter().sum::<f64>() / times.len() as f64,
                min_ms: times[0],
            });
        }
    } else if Command::new("python3")
        .args(["-c", "import pymupdf"])
        .output()
        .is_ok_and(|o| o.status.success())
    {
        let mut times = Vec::new();
        let py = format!(
            "import pymupdf; d=pymupdf.open({:?}); m=pymupdf.Matrix({}/72.0,{}/72.0); [p.get_pixmap(matrix=m,alpha=False) for p in d]",
            pdf_abs.to_string_lossy(),
            arch.dpi,
            arch.dpi
        );
        for run in 0..4usize {
            let t0 = Instant::now();
            let ok = Command::new("python3")
                .args(["-c", &py])
                .output()
                .is_ok_and(|o| o.status.success());
            if ok && run >= 1 {
                times.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
        }
        if !times.is_empty() {
            times.sort_by(|a, b| a.total_cmp(b));
            results.push(CompetitorTiming {
                tool: "pymupdf".into(),
                median_ms: times[times.len() / 2],
                mean_ms: times.iter().sum::<f64>() / times.len() as f64,
                min_ms: times[0],
            });
        }
    }
    results
}

fn run_divan_summary(root: &Path) -> BTreeMap<String, f64> {
    let mut map = BTreeMap::new();
    let out = Command::new("cargo")
        .current_dir(root)
        .args([
            "bench",
            "-p",
            "pedefeitor-cli",
            "--bench",
            "divan_hotpaths",
            "--",
            "--sample-count",
            "15",
        ])
        .output();
    let Ok(out) = out else {
        return map;
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let mut current_group = String::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.contains("bench_") && !trimmed.contains('│') {
            if let Some(idx) = trimmed.find("bench_") {
                current_group = trimmed[idx..]
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .to_string();
            }
            continue;
        }
        if let Some(cols_start) = line.find('│') {
            let left = &line[..cols_start];
            let name_part = left.trim_start_matches(['├', '╰', '│', '─', ' ']).trim();
            let key = if name_part.starts_with("bench_") {
                name_part
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .to_string()
            } else if matches!(name_part, "quarter" | "full") && !current_group.is_empty() {
                format!("{current_group}/{name_part}")
            } else {
                continue;
            };
            // Parse median column (3rd column separated by '│')
            let cols: Vec<&str> = line.split('│').collect();
            if cols.len() >= 4
                && let Some(ms) = parse_divan_time_us(cols[2].trim())
            {
                map.insert(key, ms);
            }
        }
    }
    map
}

fn parse_divan_time_us(s: &str) -> Option<f64> {
    let mut parts = s.split_whitespace();
    let val: f64 = parts.next()?.parse().ok()?;
    let unit = parts.next()?;
    Some(match unit {
        "ns" => val / 1_000.0,
        "µs" | "us" => val,
        "ms" => val * 1_000.0,
        "s" => val * 1_000_000.0,
        _ => return None,
    })
}

fn cmd_baseline(root: &Path, tag: &str, runs: usize, skip_competitors: bool) -> Result<(), String> {
    let _caff = CaffeinateGuard::acquire();
    let manifest = load_manifest(root)?;
    let cli = ensure_cli_built(root, "release")?;
    let git_rev = Command::new("git")
        .current_dir(root)
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".into());

    println!("=== Capturing Baseline `{tag}` (git {git_rev}, {runs} measured runs + 1 warmup) ===");
    let tmp_png = std::env::temp_dir().join("xtask_baseline_p1.png");
    let mut snapshots = Vec::new();
    let mut min_ssim = 1.0f64;

    for arch in &manifest.archetypes {
        // Warmup run (also writes page-1 PNG for SSIM check!)
        let save_p = arch.ref_png.as_ref().map(|_| tmp_png.as_path());
        let warmup = run_archetype_once(root, &cli, arch, save_p, false, false)?;

        let ssim = if let Some(ref ref_rel) = arch.ref_png {
            let ref_abs = root.join(ref_rel);
            let (rw, rh, r_rgba) = load_png_rgba(&ref_abs)?;
            let (cw, ch, c_rgba) = load_png_rgba(&tmp_png)?;
            let s = compute_ssim(cw, ch, &c_rgba, rw, rh, &r_rgba);
            min_ssim = min_ssim.min(s);
            Some(s)
        } else {
            None
        };

        let mut samples: Vec<RenderTelemetryReport> = Vec::with_capacity(runs);
        for _ in 0..runs {
            samples.push(run_archetype_once(root, &cli, arch, None, false, false)?);
        }
        if samples.is_empty() {
            samples.push(warmup);
        }
        samples.sort_by_key(|r| r.wall_clock_total_ns);
        let median_rep = samples[samples.len() / 2].clone();
        let median_wall_ns = median_rep.wall_clock_total_ns;
        let mut t_ns: Vec<u64> = samples
            .iter()
            .map(|r| r.ring_inflate_transduce_ns)
            .collect();
        t_ns.sort_unstable();
        let median_transduce_ns = t_ns[t_ns.len() / 2];

        let mut hw_ns: Vec<u64> = samples.iter().filter_map(|r| r.gpu_hw_exec_ns).collect();
        hw_ns.sort_unstable();
        let median_gpu_hw_ns = (!hw_ns.is_empty()).then(|| hw_ns[hw_ns.len() / 2]);

        let competitors = if skip_competitors {
            Vec::new()
        } else {
            benchmark_competitors(root, arch)
        };

        let hit_tot = median_rep.slug_atlas_hits + median_rep.slug_atlas_misses;
        let hit_pct = if hit_tot > 0 {
            100.0 * median_rep.slug_atlas_hits as f64 / hit_tot as f64
        } else {
            100.0
        };
        println!(
            "  {:<28} wall={:7.2}ms | transduce={:6.2}ms slug={:5.2}ms media={:6.2}ms enc={:5.2}ms gpu_hw={:7} | draws={:<4} insts={:<7} hit={:5.1}% max_b={:<2} ssim={}",
            arch.id,
            median_wall_ns as f64 / 1e6,
            median_transduce_ns as f64 / 1e6,
            median_rep.slug_band_compile_ns as f64 / 1e6,
            median_rep.media_decode_ns as f64 / 1e6,
            median_rep.gpu_encode_submit_ns as f64 / 1e6,
            median_gpu_hw_ns
                .map(|v| format!("{:.2}ms", v as f64 / 1e6))
                .unwrap_or_else(|| "N/A".into()),
            median_rep.coalesced_draw_calls,
            median_rep.emitted_instances,
            hit_pct,
            median_rep.max_curves_per_band,
            ssim.map(|s| format!("{s:.5}"))
                .unwrap_or_else(|| "—".into()),
        );
        for c in &competitors {
            let speedup = c.median_ms / (median_wall_ns as f64 / 1e6).max(1e-3);
            println!(
                "      vs {:<10} competitor={:7.2}ms  ratio={:.2}x",
                c.tool, c.median_ms, speedup
            );
        }

        snapshots.push(ArchetypeSnapshot {
            id: arch.id.clone(),
            telemetry: median_rep,
            median_wall_ns,
            median_transduce_ns,
            median_gpu_hw_ns,
            ssim,
            competitors,
        });

        // 2-second thermal cool-down between heavy multi-page/zoom batches on macOS
        #[cfg(target_os = "macos")]
        if arch.pages.unwrap_or(1) > 1 || arch.kind == "zoom_trace" {
            std::thread::sleep(Duration::from_secs(2));
        }
    }

    let divan_summary = run_divan_summary(root);
    if !divan_summary.is_empty() {
        println!("--- Divan Microbenchmarks (median µs) ---");
        for (k, v) in &divan_summary {
            println!("  {k:<36} {v:9.2} µs");
        }
    }

    let baseline = BaselineSnapshot {
        tag: tag.to_string(),
        git_rev,
        archetypes: snapshots,
        divan_summary,
        min_ssim,
    };
    let out_dir = root.join("target/perf/baselines");
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let out_path = out_dir.join(format!("{tag}.json"));
    let json = serde_json::to_string_pretty(&baseline).map_err(|e| e.to_string())?;
    std::fs::write(&out_path, json).map_err(|e| format!("write {}: {e}", out_path.display()))?;
    println!("Saved baseline -> {}", out_path.display());
    Ok(())
}

fn pct_delta(base: f64, cand: f64) -> f64 {
    if base.abs() < 1e-9 {
        0.0
    } else {
        ((cand - base) / base) * 100.0
    }
}

fn cmd_compare(root: &Path, base_tag: &str, cand_tag: &str) -> Result<(), String> {
    let load = |t: &str| -> Result<BaselineSnapshot, String> {
        let p = root.join(format!("target/perf/baselines/{t}.json"));
        let raw = std::fs::read_to_string(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
        serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", p.display()))
    };
    let base = load(base_tag)?;
    let cand = load(cand_tag)?;

    println!(
        "=== A/B Comparison: `{base_tag}` ({}) -> `{cand_tag}` ({}) ===",
        base.git_rev, cand.git_rev
    );
    println!(
        "{:<28} {:>10} {:>10} {:>9} {:>10} {:>9} {:>8} {:>8}",
        "Archetype", "Base(ms)", "Cand(ms)", "WallΔ%", "TransΔ%", "GpuHwΔ%", "Draws", "SSIMΔ"
    );

    let mut best_gain_pct = 0.0f64;
    let mut worst_reg_pct = 0.0f64;
    let mut ssim_ok = true;

    for b in &base.archetypes {
        let Some(c) = cand.archetypes.iter().find(|x| x.id == b.id) else {
            continue;
        };
        let wall_d = pct_delta(b.median_wall_ns as f64, c.median_wall_ns as f64);
        let trans_d = pct_delta(b.median_transduce_ns as f64, c.median_transduce_ns as f64);
        let gpu_d = match (b.median_gpu_hw_ns, c.median_gpu_hw_ns) {
            (Some(bg), Some(cg)) => Some(pct_delta(bg as f64, cg as f64)),
            _ => None,
        };
        let ssim_d = match (b.ssim, c.ssim) {
            (Some(bs), Some(cs)) => Some(cs - bs),
            _ => None,
        };
        if let Some(sd) = ssim_d
            && sd < -0.001
        {
            ssim_ok = false;
        }
        best_gain_pct = best_gain_pct.min(wall_d);
        if let Some(gd) = gpu_d {
            best_gain_pct = best_gain_pct.min(gd);
        }
        worst_reg_pct = worst_reg_pct.max(wall_d);

        println!(
            "{:<28} {:>10.2} {:>10.2} {:>+8.2}% {:>+9.2}% {:>9} {:>3}->{:<3} {:>8}",
            b.id,
            b.median_wall_ns as f64 / 1e6,
            c.median_wall_ns as f64 / 1e6,
            wall_d,
            trans_d,
            gpu_d
                .map(|v| format!("{v:+.2}%"))
                .unwrap_or_else(|| "N/A".into()),
            b.telemetry.coalesced_draw_calls,
            c.telemetry.coalesced_draw_calls,
            ssim_d
                .map(|v| format!("{v:+.5}"))
                .unwrap_or_else(|| "—".into()),
        );
    }

    if !base.divan_summary.is_empty() && !cand.divan_summary.is_empty() {
        println!("\n--- Divan Microbenchmark Deltas ---");
        for (k, bv) in &base.divan_summary {
            if let Some(cv) = cand.divan_summary.get(k) {
                let d = pct_delta(*bv, *cv);
                best_gain_pct = best_gain_pct.min(d);
                println!("  {k:<36} {bv:9.2} -> {cv:9.2} µs ({d:+.2}%)");
            }
        }
    }

    let keep = (-best_gain_pct >= 3.0) && (worst_reg_pct <= 1.0) && ssim_ok;
    println!(
        "\nVERDICT: {} (best_gain={:+.2}%, worst_wall_reg={:+.2}%, ssim_ok={ssim_ok})",
        if keep {
            "KEEP / COMMIT"
        } else {
            "NEUTRAL / REVERT"
        },
        best_gain_pct,
        worst_reg_pct
    );
    Ok(())
}

fn cmd_cpu_hotspots(root: &Path, arch_id: &str) -> Result<(), String> {
    let manifest = load_manifest(root)?;
    let arch = manifest
        .archetypes
        .iter()
        .find(|a| a.id == arch_id || a.id.starts_with(arch_id))
        .ok_or_else(|| format!("unknown archetype `{arch_id}`"))?;
    let cli = ensure_cli_built(root, "profiling")?;
    let out_dir = root.join("target/perf");
    let _ = std::fs::create_dir_all(&out_dir);

    #[cfg(target_os = "macos")]
    {
        let trace_path = out_dir.join(format!("hotspots_{}.trace", arch.id));
        let _ = std::fs::remove_dir_all(&trace_path);
        let mut cmd = Command::new("xcrun");
        cmd.current_dir(root).args([
            "xctrace",
            "record",
            "--template",
            "CPU Counters",
            "--output",
            &trace_path.to_string_lossy(),
            "--launch",
            "--",
            &cli.to_string_lossy(),
            "render",
            &arch.path,
            "--no-save",
        ]);
        let st = cmd.status().map_err(|e| format!("xctrace failed: {e}"))?;
        if !st.success() {
            return Err("xctrace failed".into());
        }
        println!(
            "Recorded macOS CPU Counters trace -> {}",
            trace_path.display()
        );
        Ok(())
    }

    #[cfg(target_os = "linux")]
    {
        let mut cli_args: Vec<String> = Vec::new();
        if arch.kind == "zoom_trace" {
            cli_args.extend([
                "zoom-trace".into(),
                arch.path.clone(),
                arch.trace.clone().unwrap_or_default(),
                "--dpi".into(),
                format!("{}", arch.dpi),
            ]);
        } else {
            cli_args.extend([
                "render".into(),
                arch.path.clone(),
                "--dpi".into(),
                format!("{}", arch.dpi),
                "--no-save".into(),
            ]);
            if arch.pages.unwrap_or(1) > 1 {
                cli_args.push("--all-pages".into());
            }
        }

        // 1. perf stat (JSON or summary counters)
        println!("=== perf stat ({}) ===", arch.id);
        let stat = Command::new("perf")
            .current_dir(root)
            .args([
                "stat",
                "-e",
                "task-clock,context-switches,page-faults,cycles,instructions,branches,branch-misses,L1-dcache-load-misses",
                "--",
            ])
            .arg(&cli)
            .args(&cli_args)
            .output();
        if let Ok(o) = stat {
            print!("{}", String::from_utf8_lossy(&o.stderr));
        }

        // 2. perf record + top 25 symbols
        let perf_data = out_dir.join(format!("perf_{}.data", arch.id));
        let rec = Command::new("perf")
            .current_dir(root)
            .args([
                "record",
                "-e",
                "cpu-clock",
                "-F",
                "999",
                "-g",
                "--call-graph",
                "fp",
                "-o",
            ])
            .arg(&perf_data)
            .arg("--")
            .arg(&cli)
            .args(&cli_args)
            .status();

        if matches!(rec, Ok(s) if s.success()) {
            println!("=== Top 25 Hottest Functions ({}) ===", arch.id);
            let rep = Command::new("perf")
                .current_dir(root)
                .args([
                    "report",
                    "--stdio",
                    "-n",
                    "--no-children",
                    "--percent-limit",
                    "0.5",
                    "-i",
                ])
                .arg(&perf_data)
                .output();
            if let Ok(o) = rep {
                let mut shown = 0usize;
                for line in String::from_utf8_lossy(&o.stdout).lines() {
                    if line.starts_with('#') || line.trim().is_empty() {
                        continue;
                    }
                    println!("  {line}");
                    shown += 1;
                    if shown >= 25 {
                        break;
                    }
                }
            }
        } else {
            println!(
                "(perf record unavailable under current kernel permissions; falling back to stage telemetry)"
            );
            let rep = run_archetype_once(root, &cli, arch, None, false, false)?;
            println!("{}", serde_json::to_string_pretty(&rep).unwrap());
        }
        Ok(())
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = (arch, cli, out_dir);
        Err("cpu-hotspots is only supported on macOS and Linux".into())
    }
}

fn cmd_asm(root: &Path, symbol: &str) -> Result<(), String> {
    // Prefer `cargo asm` if installed, else disassemble from `--profile profiling` via `objdump`.
    if Command::new("cargo")
        .args(["asm", "--version"])
        .output()
        .is_ok_and(|o| o.status.success())
    {
        let out = Command::new("cargo")
            .current_dir(root)
            .args([
                "asm",
                "--profile",
                "profiling",
                "-p",
                "pedefeitor-cli",
                symbol,
            ])
            .output()
            .map_err(|e| format!("cargo asm: {e}"))?;
        let asm_text = String::from_utf8_lossy(&out.stdout);
        println!("{asm_text}");
        pipe_llvm_mca(&asm_text);
        return Ok(());
    }

    let cli = ensure_cli_built(root, "profiling")?;
    let out = Command::new("objdump")
        .args(["-d", "-C", "--no-show-raw-insn"])
        .arg(&cli)
        .output()
        .map_err(|e| format!("objdump: {e}"))?;
    let text = String::from_utf8_lossy(&out.stdout);
    let mut printing = false;
    let mut lines_printed = 0usize;
    let mut matched_asm = String::new();
    for line in text.lines() {
        if line.ends_with(">:") {
            printing = line.contains(symbol);
            if printing {
                println!("{line}");
            }
            continue;
        }
        if printing {
            if line.trim().is_empty() {
                printing = false;
                if lines_printed >= 80 {
                    break;
                }
                continue;
            }
            println!("{line}");
            if let Some((_, insn)) = line.split_once('\t') {
                matched_asm.push_str(insn.trim());
                matched_asm.push('\n');
            }
            lines_printed += 1;
            if lines_printed >= 140 {
                println!("  ... (truncated at 140 instructions)");
                break;
            }
        }
    }
    if lines_printed == 0 {
        println!(
            "No matching symbol containing `{symbol}` found in {}",
            cli.display()
        );
    } else {
        pipe_llvm_mca(&matched_asm);
    }
    Ok(())
}

fn pipe_llvm_mca(asm: &str) {
    if asm.is_empty() {
        return;
    }
    let mcpu = if cfg!(target_os = "macos") {
        "-mcpu=apple-m1"
    } else {
        "-mcpu=native"
    };
    if let Ok(mut child) = Command::new("llvm-mca")
        .arg(mcpu)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
    {
        if let Some(mut stdin) = child.stdin.take() {
            use std::io::Write;
            let _ = stdin.write_all(asm.as_bytes());
        }
        if let Ok(out) = child.wait_with_output() {
            println!("=== llvm-mca ({mcpu}) ===");
            println!("{}", String::from_utf8_lossy(&out.stdout));
        }
    }
}

fn cmd_gpu_audit(root: &Path, arch_id: &str) -> Result<(), String> {
    let manifest = load_manifest(root)?;
    let arch = manifest
        .archetypes
        .iter()
        .find(|a| a.id == arch_id || a.id.starts_with(arch_id))
        .ok_or_else(|| format!("unknown archetype `{arch_id}`"))?;
    let cli = ensure_cli_built(root, "release")?;
    let rep = run_archetype_once(root, &cli, arch, None, true, true)?;
    println!("=== GPU Audit (`{}` via `{}`) ===", arch.id, rep.backend);
    println!("{}", serde_json::to_string_pretty(&rep).unwrap());
    Ok(())
}

#[cfg(target_os = "macos")]
fn extract_xml_tag_u64(row: &str, tag: &str) -> Option<u64> {
    let open = format!("<{tag}");
    let start = row.find(&open)?;
    let after_open = &row[start + open.len()..];
    let gt = after_open.find('>')?;
    let body = &after_open[gt + 1..];
    let close = format!("</{tag}>");
    let end = body.find(&close)?;
    body[..end].trim().parse::<u64>().ok()
}

#[cfg(target_os = "macos")]
fn parse_xctrace_gpu_intervals_xml(xml: &str, process_substr: &str) -> String {
    let mut intervals: Vec<(u64, u64)> = Vec::new();
    let mut cmd_buf_ids: BTreeSet<String> = BTreeSet::new();
    let mut render_encoders: BTreeSet<String> = BTreeSet::new();
    let mut blit_intervals = 0usize;
    let mut compute_intervals = 0usize;
    let mut render_intervals = 0usize;

    for row_part in xml.split("<row>").skip(1) {
        let Some(row_end) = row_part.find("</row>") else {
            continue;
        };
        let row = &row_part[..row_end];
        if !row.contains(process_substr) {
            continue;
        }
        if let (Some(st), Some(dur)) = (
            extract_xml_tag_u64(row, "start-time"),
            extract_xml_tag_u64(row, "duration"),
        ) {
            intervals.push((st, st.saturating_add(dur)));
        }
        if row.contains("Blit") {
            blit_intervals += 1;
        } else if row.contains("Compute") {
            compute_intervals += 1;
        } else if row.contains("Render") {
            render_intervals += 1;
        }
        if let Some(pos) = row.find("Command Buffer ") {
            let tail = &row[pos..];
            let end = tail.find([':', '(', '"']).unwrap_or(tail.len().min(32));
            cmd_buf_ids.insert(tail[..end].trim().to_string());
        }
        if let Some(pos) = row.find("Render Command ") {
            let tail = &row[pos..];
            let end = tail.find([' ', '(', '"']).unwrap_or(tail.len().min(32));
            render_encoders.insert(tail[..end].trim().to_string());
        }
    }

    intervals.sort_unstable();
    let total_active_ns: u64 = intervals.iter().map(|(s, e)| e.saturating_sub(*s)).sum();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (s, e) in &intervals {
        if let Some(last) = merged.last_mut()
            && *s <= last.1
        {
            last.1 = last.1.max(*e);
        } else {
            merged.push((*s, *e));
        }
    }
    let mut gaps_ns: Vec<u64> = Vec::new();
    for win in merged.windows(2) {
        if win[1].0 > win[0].1 {
            gaps_ns.push(win[1].0 - win[0].1);
        }
    }
    let total_gap_ns: u64 = gaps_ns.iter().sum();
    let max_gap_ns = gaps_ns.iter().copied().max().unwrap_or(0);
    let mean_gap_ns = if gaps_ns.is_empty() {
        0.0
    } else {
        total_gap_ns as f64 / gaps_ns.len() as f64
    };

    format!(
        "intervals={} (render={} compute={} blit={}) | cmd_buffers={} render_encoders={} | active_gpu={:.2}ms | cpu_to_gpu_gaps={} total={:.2}ms mean={:.2}ms max={:.2}ms",
        intervals.len(),
        render_intervals,
        compute_intervals,
        blit_intervals,
        cmd_buf_ids.len(),
        render_encoders.len(),
        total_active_ns as f64 / 1e6,
        gaps_ns.len(),
        total_gap_ns as f64 / 1e6,
        mean_gap_ns / 1e6,
        max_gap_ns as f64 / 1e6,
    )
}

#[cfg(target_os = "macos")]
fn cmd_metal_trace(root: &Path, arch_id: &str) -> Result<(), String> {
    let manifest = load_manifest(root)?;
    let arch = manifest
        .archetypes
        .iter()
        .find(|a| a.id == arch_id || a.id.starts_with(arch_id))
        .ok_or_else(|| format!("unknown archetype `{arch_id}`"))?;
    let cli = ensure_cli_built(root, "profiling")?;
    let out_dir = root.join("target/perf");
    let _ = std::fs::create_dir_all(&out_dir);
    let trace_path = out_dir.join(format!("mst_{}.trace", arch.id));
    let toc_path = out_dir.join(format!("mst_{}_toc.xml", arch.id));
    let gpu_xml = out_dir.join(format!("gpu_intervals_{}.xml", arch.id));
    let cpu_xml = out_dir.join(format!("cpu_samples_{}.xml", arch.id));
    let _ = std::fs::remove_dir_all(&trace_path);

    let mut cmd = Command::new("xcrun");
    cmd.current_dir(root).args([
        "xctrace",
        "record",
        "--template",
        "Metal System Trace",
        "--output",
        &trace_path.to_string_lossy(),
        "--launch",
        "--",
        &cli.to_string_lossy(),
    ]);
    if arch.kind == "zoom_trace" {
        cmd.args([
            "zoom-trace",
            &arch.path,
            arch.trace.as_deref().unwrap_or_default(),
            "--dpi",
            &format!("{}", arch.dpi),
        ]);
    } else {
        cmd.args([
            "render",
            &arch.path,
            "--dpi",
            &format!("{}", arch.dpi),
            "--no-save",
        ]);
        if arch.pages.unwrap_or(1) > 1 {
            cmd.arg("--all-pages");
        }
    }
    let st = cmd.status().map_err(|e| format!("xctrace record: {e}"))?;
    if !st.success() {
        return Err(format!("xctrace record failed ({st})"));
    }

    run_checked(
        root,
        Command::new("xcrun").args([
            "xctrace",
            "export",
            "--input",
            &trace_path.to_string_lossy(),
            "--toc",
            "--output",
            &toc_path.to_string_lossy(),
        ]),
    )?;
    run_checked(
        root,
        Command::new("xcrun").args([
            "xctrace",
            "export",
            "--input",
            &trace_path.to_string_lossy(),
            "--xpath",
            r#"/trace-toc/run[@number="1"]/data/table[@schema="metal-gpu-intervals"]"#,
            "--output",
            &gpu_xml.to_string_lossy(),
        ]),
    )?;
    let _ = Command::new("xcrun")
        .current_dir(root)
        .args([
            "xctrace",
            "export",
            "--input",
            &trace_path.to_string_lossy(),
            "--xpath",
            r#"/trace-toc/run[@number="1"]/data/table[@schema="time-profile"]"#,
            "--output",
            &cpu_xml.to_string_lossy(),
        ])
        .status();

    let xml = std::fs::read_to_string(&gpu_xml)
        .map_err(|e| format!("read {}: {e}", gpu_xml.display()))?;
    println!(
        "=== Metal System Trace (`{}`) ===\n  {}\n  XML: {}",
        arch.id,
        parse_xctrace_gpu_intervals_xml(&xml, "pedefeitor"),
        gpu_xml.display(),
    );
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn cmd_metal_trace(_root: &Path, _arch_id: &str) -> Result<(), String> {
    Err("metal-trace is only supported on macOS".into())
}

fn cmd_metal_validate(root: &Path) -> Result<(), String> {
    let _caff = CaffeinateGuard::acquire();
    let manifest = load_manifest(root)?;
    let cli = ensure_cli_built(root, "release")?;
    println!("=== Metal API & Shader Validation (`MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER=1`) ===");
    for arch in &manifest.archetypes {
        let mut cmd = Command::new(&cli);
        cmd.current_dir(root)
            .env("MTL_SHADER_VALIDATION", "1")
            .env("MTL_DEBUG_LAYER", "1");
        if arch.kind == "zoom_trace" {
            cmd.args([
                "zoom-trace",
                &arch.path,
                arch.trace.as_deref().unwrap_or_default(),
                "--dpi",
                &format!("{}", arch.dpi),
                "--stats-json",
                "-",
            ]);
        } else {
            cmd.args([
                "render",
                &arch.path,
                "--dpi",
                &format!("{}", arch.dpi),
                "--no-save",
                "--stats-json",
                "-",
            ]);
            if arch.pages.unwrap_or(1) > 1 {
                cmd.arg("--all-pages");
            }
        }
        let out = cmd
            .output()
            .map_err(|e| format!("validate {}: {e}", arch.id))?;
        let stderr = String::from_utf8_lossy(&out.stderr);
        let has_err = stderr.lines().any(|l| {
            let low = l.to_ascii_lowercase();
            low.contains("failed assertion")
                || low.contains("validation error")
                || low.contains("shader validation")
                || (low.contains("warning:") && low.contains("metal"))
        });
        if !out.status.success() || has_err {
            return Err(format!(
                "Metal validation failed on {} (status={}):\n{stderr}",
                arch.id, out.status
            ));
        }
        println!(
            "  PASS: {:<28} (0 Metal API/shader validation errors)",
            arch.id
        );
    }
    Ok(())
}

fn cmd_gate(root: &Path) -> Result<(), String> {
    let _caff = CaffeinateGuard::acquire();
    println!("=== [1/4] Isolated Zero-Allocation Gate (harness=false) ===");
    run_checked(
        root,
        Command::new("cargo").args([
            "test",
            "-p",
            "pedefeitor-transduce",
            "--release",
            "--test",
            "zero_alloc_gate",
            "--",
            "--nocapture",
        ]),
    )?;

    println!("=== [2/4] Strict Workspace Clippy (-D warnings) ===");
    run_checked(
        root,
        Command::new("cargo").args([
            "clippy",
            "--workspace",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ]),
    )?;

    println!("=== [3/4] Full Workspace Release Test Suite ===");
    run_checked(
        root,
        Command::new("cargo").args(["test", "--workspace", "--release"]),
    )?;

    #[cfg(target_os = "macos")]
    {
        println!("=== [4/4] Apple Silicon Metal TBDR + Zero-Copy WebGPU HAL Gate ===");
        run_checked(
            root,
            Command::new("cargo").args([
                "test",
                "-p",
                "pedefeitor-metal",
                "--release",
                "--test",
                "metal_gates",
                "--",
                "--nocapture",
            ]),
        )?;
        run_checked(
            root,
            Command::new("cargo").args([
                "test",
                "-p",
                "pedefeitor-wgpu",
                "--release",
                "--features",
                "metal-hal-zerocopy",
                "--",
                "--nocapture",
            ]),
        )?;
    }

    #[cfg(not(target_os = "macos"))]
    {
        println!("=== [4/4] 200+ PDF Vulkan Validation + SyncVal + Cross-Backend Parity Gate ===");
        let mut vk_cmd = Command::new("cargo");
        vk_cmd.args([
            "test",
            "-p",
            "pedefeitor-vulkan",
            "--release",
            "--test",
            "vulkan_gates",
            "extended_200_pdf_corpus_validation_and_parity",
            "--",
            "--ignored",
            "--nocapture",
        ]);
        if let Some((layer_path, lib_path)) = find_validation_layer_env() {
            vk_cmd.env("VK_ADD_LAYER_PATH", layer_path);
            if !lib_path.is_empty() {
                vk_cmd.env("LD_LIBRARY_PATH", lib_path);
            }
        }
        run_checked(root, &mut vk_cmd)?;
    }

    println!("ALL PERF & INVARIANT GATES PASSED!");
    Ok(())
}

fn run_checked(root: &Path, cmd: &mut Command) -> Result<(), String> {
    let st = cmd
        .current_dir(root)
        .status()
        .map_err(|e| format!("spawn command failed: {e}"))?;
    if !st.success() {
        return Err(format!("command exited with status {st}"));
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 || args[1] != "perf" {
        eprintln!("Usage:");
        eprintln!("  cargo xtask perf baseline --tag <name> [--runs 5] [--skip-competitors]");
        eprintln!("  cargo xtask perf compare --base <tag> --cand <tag>");
        eprintln!("  cargo xtask perf cpu-hotspots --archetype <id>");
        eprintln!("  cargo xtask perf asm --symbol <fn_path>");
        eprintln!("  cargo xtask perf gpu-audit --archetype <id>");
        eprintln!("  cargo xtask perf metal-trace --archetype <id>");
        eprintln!("  cargo xtask perf metal-validate");
        eprintln!("  cargo xtask perf gate");
        return ExitCode::FAILURE;
    }

    let root = workspace_root();
    let res = match args[2].as_str() {
        "baseline" => {
            let mut tag = String::from("baseline");
            let mut runs = 5usize;
            let mut skip_comp = false;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--tag" if i + 1 < args.len() => {
                        tag = args[i + 1].clone();
                        i += 2;
                    }
                    "--runs" if i + 1 < args.len() => {
                        runs = args[i + 1].parse().unwrap_or(5).max(1);
                        i += 2;
                    }
                    "--skip-competitors" => {
                        skip_comp = true;
                        i += 1;
                    }
                    _ => i += 1,
                }
            }
            cmd_baseline(&root, &tag, runs, skip_comp)
        }
        "compare" => {
            let mut base = String::new();
            let mut cand = String::new();
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--base" if i + 1 < args.len() => {
                        base = args[i + 1].clone();
                        i += 2;
                    }
                    "--cand" if i + 1 < args.len() => {
                        cand = args[i + 1].clone();
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            if base.is_empty() || cand.is_empty() {
                Err("compare requires --base <tag> --cand <tag>".into())
            } else {
                cmd_compare(&root, &base, &cand)
            }
        }
        "cpu-hotspots" => {
            let mut arch = String::from("02_cad_500k_vectors");
            let mut i = 3;
            while i < args.len() {
                if args[i] == "--archetype" && i + 1 < args.len() {
                    arch = args[i + 1].clone();
                    i += 2;
                } else {
                    i += 1;
                }
            }
            cmd_cpu_hotspots(&root, &arch)
        }
        "asm" => {
            let mut sym = String::new();
            let mut i = 3;
            while i < args.len() {
                if args[i] == "--symbol" && i + 1 < args.len() {
                    sym = args[i + 1].clone();
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if sym.is_empty() {
                Err("asm requires --symbol <fn_path>".into())
            } else {
                cmd_asm(&root, &sym)
            }
        }
        "gpu-audit" => {
            let mut arch = String::from("04_illustrator_smask_blends");
            let mut i = 3;
            while i < args.len() {
                if args[i] == "--archetype" && i + 1 < args.len() {
                    arch = args[i + 1].clone();
                    i += 2;
                } else {
                    i += 1;
                }
            }
            cmd_gpu_audit(&root, &arch)
        }
        "metal-trace" => {
            let mut arch = String::from("02_cad_500k_vectors");
            let mut i = 3;
            while i < args.len() {
                if args[i] == "--archetype" && i + 1 < args.len() {
                    arch = args[i + 1].clone();
                    i += 2;
                } else {
                    i += 1;
                }
            }
            cmd_metal_trace(&root, &arch)
        }
        "metal-validate" => cmd_metal_validate(&root),
        "gate" => cmd_gate(&root),
        other => Err(format!("unknown perf subcommand `{other}`")),
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("xtask error: {e}");
            ExitCode::FAILURE
        }
    }
}
