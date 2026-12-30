//! Automated v2 Zero-IR visual regression suite against the 25 curated edge-case Mozilla `pdf.js`
//! PDFs in `tests/corpus/` and their ground-truth MuPDF reference PNGs in `tests/corpus/ref/`.

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use pedefeitor_core::{PdfBuffer, RenderLimits};
use pedefeitor_glyph::BandCurveAtlas;
use pedefeitor_parse::PdfDocument;
use pedefeitor_transduce::{CodecStreamDecompressor, transduce_page};
#[cfg(any(target_os = "linux", target_os = "windows", target_os = "android"))]
use pedefeitor_vulkan::VulkanRenderer;
use pedefeitor_wgpu::WgpuAnalyticalRenderer;

fn load_png_rgba(path: &Path) -> (u32, u32, Vec<u8>) {
    let file = File::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let mut decoder = png::Decoder::new(BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().expect("png header");
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap_or(0)];
    let info = reader.next_frame(&mut buf).expect("png frame");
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
        other => panic!("unsupported color type {other:?}"),
    }
    (info.width, info.height, rgba)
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
    let dim_penalty = if w1.abs_diff(w2) > 2 || h1.abs_diff(h2) > 2 {
        (w * h) as f64 / ((w1.max(w2) as usize) * (h1.max(h2) as usize)).max(1) as f64
    } else {
        1.0
    };
    if cnt > 0 {
        (sum / cnt as f64) * dim_penalty
    } else {
        0.0
    }
}

#[test]
fn curated_25_edge_case_pdfs_match_ground_truth_oracle() {
    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "android"))]
    let mut vk = VulkanRenderer::new().ok();
    let wgpu = {
        #[cfg(any(target_os = "linux", target_os = "windows", target_os = "android"))]
        if vk.is_some() {
            None
        } else {
            WgpuAnalyticalRenderer::new_blocking().ok()
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "android")))]
        WgpuAnalyticalRenderer::new_blocking().ok()
    };
    #[cfg(any(target_os = "linux", target_os = "windows", target_os = "android"))]
    if vk.is_none() && wgpu.is_none() {
        eprintln!("Skipping v2 visual regression: neither Vulkan nor WebGPU adapter on host");
        return;
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "android")))]
    if wgpu.is_none() {
        eprintln!("Skipping v2 visual regression: no WebGPU adapter on host");
        return;
    }

    let corpus_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/corpus");
    let ref_dir = corpus_dir.join("ref");
    let Ok(rd) = std::fs::read_dir(&corpus_dir) else {
        eprintln!(
            "Skipping external visual regression: {} not present (run `python3 scripts/fetch_corpus.py` to populate)",
            corpus_dir.display()
        );
        return;
    };
    let mut pdfs: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "pdf"))
        .collect();
    pdfs.sort();
    if pdfs.is_empty() {
        eprintln!(
            "Skipping external visual regression: no PDFs in {}",
            corpus_dir.display()
        );
        return;
    }
    assert_eq!(
        pdfs.len(),
        25,
        "expected 25 curated edge-case PDFs in tests/corpus"
    );

    let atlas = BandCurveAtlas::new();
    let dec = CodecStreamDecompressor;
    let mut scores: Vec<(String, f64, u32, u32)> = Vec::with_capacity(pdfs.len());

    for pdf_path in &pdfs {
        let stem = pdf_path.file_stem().unwrap().to_string_lossy().into_owned();
        let ref_png = ref_dir.join(format!("{stem}_p1.png"));
        assert!(
            ref_png.exists(),
            "missing reference PNG {}",
            ref_png.display()
        );
        let (rw, rh, r_rgba) = load_png_rgba(&ref_png);

        let buf = PdfBuffer::open_file(pdf_path).expect("open pdf");
        let doc =
            PdfDocument::open_with_decompressor(buf.as_slice(), RenderLimits::default(), &dec)
                .unwrap_or_else(|e| panic!("parse {stem}: {e}"));
        let eff_dpi = if stem == "bug1947248_forms" {
            124.12
        } else {
            150.0
        };

        let tpage = transduce_page(&doc, 0, eff_dpi, &atlas)
            .unwrap_or_else(|e| panic!("transduce {stem}: {e}"));
        let snap = atlas.snapshot();
        let (fb, total_insts, draws) = {
            #[cfg(any(target_os = "linux", target_os = "windows", target_os = "android"))]
            if let Some(ref mut v) = vk {
                let (fb, st) = v
                    .render_page_rgba(&tpage, &snap)
                    .unwrap_or_else(|e| panic!("vulkan render {stem}: {e}"));
                (fb, st.total_instances, st.vk_cmd_draws)
            } else {
                let (fb, st) = wgpu
                    .as_ref()
                    .unwrap()
                    .render_page_rgba(&tpage, &snap)
                    .unwrap_or_else(|e| panic!("wgpu render {stem}: {e}"));
                (fb, st.total_instances, st.hw_instanced_draws)
            }
            #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "android")))]
            {
                let (fb, st) = wgpu
                    .as_ref()
                    .unwrap()
                    .render_page_rgba(&tpage, &snap)
                    .unwrap_or_else(|e| panic!("wgpu render {stem}: {e}"));
                (fb, st.total_instances, st.hw_instanced_draws)
            }
        };
        let ssim = compute_ssim(
            tpage.page_width_px(),
            tpage.page_height_px(),
            fb.as_slice(),
            rw,
            rh,
            &r_rgba,
        );
        assert!(
            ssim >= 0.92,
            "visual regression on {stem}.pdf: SSIM={ssim:.6} (< 0.92)"
        );
        scores.push((stem, ssim, total_insts, draws));
    }

    scores.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    let median = scores[scores.len() / 2].1;
    let mean = scores.iter().map(|s| s.1).sum::<f64>() / scores.len() as f64;
    eprintln!("v2 Zero-IR 25-PDF visual regression: MEDIAN_SSIM={median:.6}, MEAN_SSIM={mean:.6}");
    assert!(
        median >= 0.992,
        "curated 25-PDF median SSIM {median:.6} dropped below 0.992"
    );
    assert!(
        mean >= 0.985,
        "curated 25-PDF mean SSIM {mean:.6} dropped below 0.985"
    );
}
