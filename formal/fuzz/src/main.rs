//! Pure-Rust structure-aware Differential Random Testing (DRT) harness comparing
//! `pedefeitor --strict-iso` (in-process) against the kernel-checked Lean 4 Reference Oracle
//! (`formal/lean/.lake/build/bin/pdf-oracle --batch-stdin`) across ISO 32000-1 (PDF 1.7)
//! and ISO 32000-2 (PDF 2.0).

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use flate2::Compression;
use flate2::write::ZlibEncoder;
use pedefeitor_core::{PdfStandardPolicy, PdfVersion, RenderLimits};
use pedefeitor_parse::{BasicFlateDecompressor, PdfDocument};
use pedefeitor_transduce::oracle_ir::{OracleIrConfig, dump_oracle_ir_json};
use xxhash_rust::xxh3::xxh3_64;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next_u64() as usize) % n
        }
    }

    fn bool(&mut self, num: usize, den: usize) -> bool {
        self.range(den) < num
    }
}

struct OracleWorker {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl OracleWorker {
    fn spawn(bin: &Path, cfg: OracleIrConfig) -> Result<Self, String> {
        let mut cmd = Command::new(bin);
        cmd.arg("--strict-iso").arg("--batch-stdin");
        match cfg.standard {
            PdfStandardPolicy::Auto => {
                cmd.arg("--pdf-standard").arg("auto");
            }
            PdfStandardPolicy::Force(v) => {
                cmd.arg("--pdf-standard").arg(v.as_str());
            }
        }
        if cfg.reject_deprecated_2_0 {
            cmd.arg("--reject-deprecated-2.0");
        }
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("failed to spawn pdf-oracle {}: {e}", bin.display()))?;
        let stdin = child.stdin.take().ok_or("missing oracle stdin")?;
        let stdout = BufReader::new(child.stdout.take().ok_or("missing oracle stdout")?);
        Ok(Self {
            child,
            stdin,
            stdout,
        })
    }

    fn query(&mut self, pdf_bytes: &[u8]) -> Result<String, String> {
        let len = u32::try_from(pdf_bytes.len()).map_err(|_| "pdf too large")?;
        self.stdin
            .write_all(&len.to_le_bytes())
            .and_then(|_| self.stdin.write_all(pdf_bytes))
            .and_then(|_| self.stdin.flush())
            .map_err(|e| format!("write to oracle failed: {e}"))?;
        let mut line = String::new();
        let n = self
            .stdout
            .read_line(&mut line)
            .map_err(|e| format!("read from oracle failed: {e}"))?;
        if n == 0 {
            return Err("pdf-oracle EOF unexpectedly".to_string());
        }
        Ok(line.trim_end_matches(['\r', '\n']).to_string())
    }
}

impl Drop for OracleWorker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Debug, Clone)]
struct Divergence {
    label: String,
    cfg: OracleIrConfig,
    pdf: Vec<u8>,
    lean_json: String,
    rust_json: String,
    reason: String,
}

fn check_pair(
    label: &str,
    pdf: &[u8],
    cfg: OracleIrConfig,
    worker: &mut OracleWorker,
) -> Option<Divergence> {
    let lean_json = match worker.query(pdf) {
        Ok(s) => s,
        Err(e) => {
            return Some(Divergence {
                label: label.to_string(),
                cfg,
                pdf: pdf.to_vec(),
                lean_json: format!("ORACLE_CRASH: {e}"),
                rust_json: String::new(),
                reason: "Invariant 1 violation: pdf-oracle crashed/EOF".to_string(),
            });
        }
    };

    let rust_res = catch_unwind(AssertUnwindSafe(|| dump_oracle_ir_json(pdf, cfg)));
    let rust_json = match rust_res {
        Ok(s) => s,
        Err(_) => {
            return Some(Divergence {
                label: label.to_string(),
                cfg,
                pdf: pdf.to_vec(),
                lean_json,
                rust_json: "RUST_PANIC".to_string(),
                reason: "Invariant 1 violation: pedefeitor panicked in strict mode".to_string(),
            });
        }
    };

    // Invariant 4: Lenient production mode must NEVER panic on any input.
    let lenient_ok = catch_unwind(AssertUnwindSafe(|| {
        if let Ok(doc) = PdfDocument::open(pdf, RenderLimits::fuzz()) {
            let _ = doc.collect_pages(&BasicFlateDecompressor);
        }
    }));
    if lenient_ok.is_err() {
        return Some(Divergence {
            label: label.to_string(),
            cfg,
            pdf: pdf.to_vec(),
            lean_json,
            rust_json,
            reason: "Invariant 4 violation: pedefeitor panicked in lenient mode".to_string(),
        });
    }

    let lean_ok = lean_json.contains("\"status\":\"ok\"");
    let rust_ok = rust_json.contains("\"status\":\"ok\"");

    if lean_ok {
        if !rust_ok || lean_json != rust_json {
            return Some(Divergence {
                label: label.to_string(),
                cfg,
                pdf: pdf.to_vec(),
                lean_json,
                rust_json,
                reason: "Invariant 2 violation: positive oracle-ir/v1 payload mismatch".to_string(),
            });
        }
    } else if rust_ok {
        return Some(Divergence {
            label: label.to_string(),
            cfg,
            pdf: pdf.to_vec(),
            lean_json,
            rust_json,
            reason: "Invariant 3 violation: Lean rejected but Rust accepted".to_string(),
        });
    }

    None
}

/// Build a canonical classic-xref PDF from `(obj_id, gen, body_bytes)` entries.
fn build_classic_pdf(
    header: &str,
    objects: &[(u32, u16, Vec<u8>)],
    trailer_extra: &str,
) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(header.as_bytes());
    buf.push(b'\n');

    let max_id = objects.iter().map(|o| o.0).max().unwrap_or(0);
    let mut offsets: Vec<Option<(usize, u16)>> = vec![None; (max_id + 1) as usize];
    for (id, gen_num, body) in objects {
        let off = buf.len();
        offsets[*id as usize] = Some((off, *gen_num));
        buf.extend_from_slice(format!("{id} {gen_num} obj\n").as_bytes());
        buf.extend_from_slice(body);
        buf.extend_from_slice(b"\nendobj\n");
    }

    let xref_off = buf.len();
    buf.extend_from_slice(format!("xref\n0 {}\n", max_id + 1).as_bytes());
    buf.extend_from_slice(b"0000000000 65535 f \n");
    for slot in offsets.iter().skip(1) {
        if let Some((off, gen_num)) = slot {
            buf.extend_from_slice(format!("{off:010} {gen_num:05} n \n").as_bytes());
        } else {
            buf.extend_from_slice(b"0000000000 00001 f \n");
        }
    }
    buf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R {} >>\nstartxref\n{xref_off}\n%%EOF\n",
            max_id + 1,
            trailer_extra
        )
        .as_bytes(),
    );
    buf
}

fn zlib_compress(data: &[u8]) -> Vec<u8> {
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(data).unwrap();
    enc.finish().unwrap()
}

/// Encode raw bytes as a valid RFC 7932 Brotli stream using an uncompressed meta-block
/// (WBITS=16 bit 0, ISLAST=0, MNIBBLES=00 -> 4 nibbles = 16-bit MLEN-1, ISUNCOMPRESSED=1,
/// byte-aligned payload, followed by ISLAST=1 ISEMPTY=1).
fn brotli_uncompressed_encode(data: &[u8]) -> Vec<u8> {
    assert!(!data.is_empty() && data.len() <= 65535);
    let mut bits: u64 = 0;
    let mut nbits: u32 = 0;
    let mut out = Vec::new();
    let push_bits = |bits: &mut u64, nbits: &mut u32, out: &mut Vec<u8>, v: u64, n: u32| {
        *bits |= (v & ((1u64 << n) - 1)) << *nbits;
        *nbits += n;
        while *nbits >= 8 {
            out.push((*bits & 0xFF) as u8);
            *bits >>= 8;
            *nbits -= 8;
        }
    };
    push_bits(&mut bits, &mut nbits, &mut out, 0, 1); // WBITS = 16
    push_bits(&mut bits, &mut nbits, &mut out, 0, 1); // ISLAST = 0
    push_bits(&mut bits, &mut nbits, &mut out, 0, 2); // MNIBBLES = 0 (4 nibbles)
    push_bits(&mut bits, &mut nbits, &mut out, (data.len() - 1) as u64, 16);
    push_bits(&mut bits, &mut nbits, &mut out, 1, 1); // ISUNCOMPRESSED = 1
    if nbits > 0 {
        out.push((bits & 0xFF) as u8);
        bits = 0;
        nbits = 0;
    }
    out.extend_from_slice(data);
    push_bits(&mut bits, &mut nbits, &mut out, 1, 1); // ISLAST = 1
    push_bits(&mut bits, &mut nbits, &mut out, 1, 1); // ISEMPTY = 1
    if nbits > 0 {
        out.push((bits & 0xFF) as u8);
    }
    out
}

fn make_stream_obj(dict_extra: &str, payload: &[u8]) -> Vec<u8> {
    let mut b = format!("<< /Length {} {dict_extra} >>\nstream\n", payload.len()).into_bytes();
    b.extend_from_slice(payload);
    b.extend_from_slice(b"\nendstream");
    b
}

/// Curated smoke fixtures covering all ISO 32000-1 & ISO 32000-2 Phase 0–4 invariants.
fn curated_smoke_cases() -> Vec<(&'static str, Vec<u8>, OracleIrConfig, bool)> {
    let mut cases = Vec::new();
    let cfg_auto = OracleIrConfig::default();
    let cfg_17 = OracleIrConfig {
        standard: PdfStandardPolicy::Force(PdfVersion::V1_7),
        reject_deprecated_2_0: false,
    };
    let cfg_20_strict_dep = OracleIrConfig {
        standard: PdfStandardPolicy::Auto,
        reject_deprecated_2_0: true,
    };

    // 1. Valid minimal PDF 1.7
    let cs1 = b"q 1 0 0 1 72 72 cm 0 0 100 50 re W n Q";
    let pdf17 = build_classic_pdf(
        "%PDF-1.7",
        &[
            (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
            (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
            (
                3,
                0,
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>".to_vec(),
            ),
            (4, 0, make_stream_obj("", cs1)),
        ],
        "",
    );
    cases.push(("valid_minimal_17", pdf17.clone(), cfg_auto, true));

    // 2. Valid PDF 2.0 with /UseBlackPtComp, /HTOrigin, /UserUnit, BMC in PathObject, FlateDecode
    let cs2_raw = b"q /GS1 gs 1.5 0 0 1.5 10.25 20.5 cm 0 0 m /Tag BMC 100 0 l EMC h f Q";
    let cs2_z = zlib_compress(cs2_raw);
    let pdf20 = build_classic_pdf(
        "%PDF-2.0",
        &[
            (1, 0, b"<< /Type /Catalog /Pages 2 0 R /AF [] >>".to_vec()),
            (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 612 792] >>".to_vec()),
            (
                3,
                0,
                b"<< /Type /Page /Parent 2 0 R /UserUnit 2.5 /Rotate 90 /Resources << /ExtGState << /GS1 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
            ),
            (4, 0, make_stream_obj("/Filter /FlateDecode", &cs2_z)),
            (5, 0, b"<< /Type /ExtGState /UseBlackPtComp /ON /HTOrigin [12.5 24.25] >>".to_vec()),
        ],
        "",
    );
    cases.push(("valid_20_bpc_ht_flate", pdf20.clone(), cfg_auto, true));
    // Reject same PDF 2.0 file when forced to --pdf-standard 1.7
    cases.push(("pdf20_rejected_under_17", pdf20, cfg_17, false));

    // 3. Valid PDF 2.0 with BrotliDecode uncompressed meta-block
    let cs_br = brotli_uncompressed_encode(b"q 0 0 50 50 re S Q");
    let pdf20_br = build_classic_pdf(
        "%PDF-2.0",
        &[
            (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
            (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
            (
                3,
                0,
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R >>".to_vec(),
            ),
            (4, 0, make_stream_obj("/Filter /BrotliDecode", &cs_br)),
        ],
        "",
    );
    cases.push(("valid_20_brotli", pdf20_br, cfg_auto, true));

    // 4. BrotliDecode rejected in %PDF-1.7
    let pdf17_br = build_classic_pdf(
        "%PDF-1.7",
        &[
            (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
            (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
            (
                3,
                0,
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R >>".to_vec(),
            ),
            (4, 0, make_stream_obj("/Filter /BrotliDecode", &cs_br)),
        ],
        "",
    );
    cases.push(("brotli_rejected_in_17", pdf17_br, cfg_auto, false));

    // 5. %PDF-1.7 upgraded to 2.0 via /Catalog /Version /2.0
    let pdf_upg = build_classic_pdf(
        "%PDF-1.7",
        &[
            (
                1,
                0,
                b"<< /Type /Catalog /Version /2.0 /Pages 2 0 R /AF [] >>".to_vec(),
            ),
            (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
            (
                3,
                0,
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>".to_vec(),
            ),
        ],
        "",
    );
    cases.push(("version_upgrade_catalog_20", pdf_upg, cfg_auto, true));

    // 6. %PDF-2.0 with /Catalog /Version /1.4 never downgrades below 2.0
    let pdf_nodown = build_classic_pdf(
        "%PDF-2.0",
        &[
            (
                1,
                0,
                b"<< /Type /Catalog /Version /1.4 /Pages 2 0 R /AF [] >>".to_vec(),
            ),
            (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
            (
                3,
                0,
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>".to_vec(),
            ),
        ],
        "",
    );
    cases.push(("version_never_downgrades", pdf_nodown, cfg_auto, true));

    // 7. Bare CR after stream keyword rejected (§7.3.8.1)
    let mut bare_cr = b"<< /Length 4 >>\nstream\r1234\nendstream".to_vec();
    let pdf_bare_cr = build_classic_pdf(
        "%PDF-2.0",
        &[
            (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
            (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
            (
                3,
                0,
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R >>".to_vec(),
            ),
            (4, 0, std::mem::take(&mut bare_cr)),
        ],
        "",
    );
    cases.push(("bare_cr_stream_rejected", pdf_bare_cr, cfg_auto, false));

    // 8. Cyclic /Prev XRef chain
    let mut cyc = Vec::new();
    cyc.extend_from_slice(b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    let xoff = cyc.len();
    cyc.extend_from_slice(
        format!(
            "xref\n0 2\n0000000000 65535 f \n0000000009 00000 n \ntrailer\n<< /Size 2 /Root 1 0 R /Prev {xoff} >>\nstartxref\n{xoff}\n%%EOF\n"
        )
        .as_bytes(),
    );
    cases.push(("cyclic_xref", cyc, cfg_auto, false));

    // 9. Incremental update shadow + explicit `f` deletion masking older revision!
    let mut inc = pdf17.clone();
    let prev_sxref_pos = inc.windows(9).rposition(|w| w == b"startxref").unwrap();
    let prev_off: usize = std::str::from_utf8(&inc[prev_sxref_pos + 10..])
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap();
    let new_obj4_off = inc.len();
    inc.extend_from_slice(b"4 0 obj\n");
    inc.extend_from_slice(&make_stream_obj("", b"q 5 5 10 10 re f Q"));
    inc.extend_from_slice(b"\nendobj\n");
    let new_xref_off = inc.len();
    inc.extend_from_slice(
        format!(
            "xref\n4 1\n{new_obj4_off:010} 00000 n \ntrailer\n<< /Size 5 /Root 1 0 R /Prev {prev_off} >>\nstartxref\n{new_xref_off}\n%%EOF\n"
        )
        .as_bytes(),
    );
    cases.push(("incremental_shadow", inc, cfg_auto, true));

    // 10. Unbalanced q/Q rejected
    let pdf_unbal = build_classic_pdf(
        "%PDF-1.7",
        &[
            (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
            (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
            (
                3,
                0,
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R >>".to_vec(),
            ),
            (4, 0, make_stream_obj("", b"q 0 0 10 10 re f")),
        ],
        "",
    );
    cases.push(("unbalanced_qQ", pdf_unbal, cfg_auto, false));

    // 11. Illegal Figure 9 transition (BT inside BT)
    let pdf_bt = build_classic_pdf(
        "%PDF-1.7",
        &[
            (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
            (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
            (
                3,
                0,
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R >>".to_vec(),
            ),
            (4, 0, make_stream_obj("", b"BT BT ET ET")),
        ],
        "",
    );
    cases.push(("illegal_bt_in_bt", pdf_bt, cfg_auto, false));

    // 12. Truncated stream (/Length past EOF)
    let pdf_trunc = build_classic_pdf(
        "%PDF-1.7",
        &[
            (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
            (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
            (
                3,
                0,
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R >>".to_vec(),
            ),
            (
                4,
                0,
                b"<< /Length 99999 >>\nstream\nabc\nendstream".to_vec(),
            ),
        ],
        "",
    );
    cases.push(("truncated_stream", pdf_trunc, cfg_auto, false));

    // 13. Valid Name Tree (/Names /Dests) & Number Tree (/PageLabels)
    let pdf_trees = build_classic_pdf(
        "%PDF-2.0",
        &[
            (
                1,
                0,
                b"<< /Type /Catalog /Pages 2 0 R /Names << /Dests 5 0 R >> /PageLabels 8 0 R >>"
                    .to_vec(),
            ),
            (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
            (
                3,
                0,
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>".to_vec(),
            ),
            (5, 0, b"<< /Kids [6 0 R 7 0 R] >>".to_vec()),
            (
                6,
                0,
                b"<< /Limits [(alpha) (beta)] /Names [(alpha) 3 0 R (beta) 3 0 R] >>".to_vec(),
            ),
            (
                7,
                0,
                b"<< /Limits [(gamma) (zeta)] /Names [(gamma) 3 0 R (zeta) 3 0 R] >>".to_vec(),
            ),
            (8, 0, b"<< /Kids [9 0 R 10 0 R] >>".to_vec()),
            (
                9,
                0,
                b"<< /Limits [0 5] /Nums [0 << /S /D >> 5 << /S /r >>] >>".to_vec(),
            ),
            (
                10,
                0,
                b"<< /Limits [10 20] /Nums [10 << /S /A >>] >>".to_vec(),
            ),
        ],
        "",
    );
    cases.push(("valid_name_and_number_trees", pdf_trees, cfg_auto, true));

    // 14. Cyclic /Pages tree rejected
    let pdf_cyc_pages = build_classic_pdf(
        "%PDF-1.7",
        &[
            (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
            (2, 0, b"<< /Type /Pages /Kids [2 0 R] /Count 1 >>".to_vec()),
        ],
        "",
    );
    cases.push(("cyclic_page_tree", pdf_cyc_pages, cfg_auto, false));

    // 15. PDF 2.0 deprecated /ProcSet flagged in default mode, rejected with --reject-deprecated-2.0
    let pdf20_dep = build_classic_pdf(
        "%PDF-2.0",
        &[
            (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
            (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
            (
                3,
                0,
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /ProcSet [/PDF] >> >>".to_vec(),
            ),
        ],
        "",
    );
    cases.push((
        "pdf20_deprecated_procset_warn",
        pdf20_dep.clone(),
        cfg_auto,
        true,
    ));
    cases.push((
        "pdf20_deprecated_procset_reject",
        pdf20_dep,
        cfg_20_strict_dep,
        false,
    ));

    // 16. PDF 1.5+ /XRef stream + FlateDecode + PNG Predictor 12 + /ObjStm
    let objstm_payload = b"3 0 << /Type /Page /Parent 2 0 R /MediaBox [0 0 300 400] >>";
    let objstm_z = zlib_compress(objstm_payload);
    let mut xbuf = Vec::new();
    xbuf.extend_from_slice(b"%PDF-1.7\n");
    let o1 = xbuf.len();
    xbuf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    let o2 = xbuf.len();
    xbuf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");
    let o4 = xbuf.len();
    xbuf.extend_from_slice(b"4 0 obj\n");
    xbuf.extend_from_slice(&make_stream_obj(
        "/Type /ObjStm /N 1 /First 4 /Filter /FlateDecode",
        &objstm_z,
    ));
    xbuf.extend_from_slice(b"\nendobj\n");
    let o5 = xbuf.len();
    // Build /W [1 4 1] entries for obj 0..=5 with PNG Up (filter=2) rows!
    let raw_rows: [[u8; 6]; 6] = [
        [0, 0, 0, 0, 0, 255],
        [
            1,
            (o1 >> 24) as u8,
            (o1 >> 16) as u8,
            (o1 >> 8) as u8,
            o1 as u8,
            0,
        ],
        [
            1,
            (o2 >> 24) as u8,
            (o2 >> 16) as u8,
            (o2 >> 8) as u8,
            o2 as u8,
            0,
        ],
        [2, 0, 0, 0, 4, 0], // obj 3 inside ObjStm 4 index 0
        [
            1,
            (o4 >> 24) as u8,
            (o4 >> 16) as u8,
            (o4 >> 8) as u8,
            o4 as u8,
            0,
        ],
        [
            1,
            (o5 >> 24) as u8,
            (o5 >> 16) as u8,
            (o5 >> 8) as u8,
            o5 as u8,
            0,
        ],
    ];
    let mut png_encoded = Vec::new();
    let mut prev = [0u8; 6];
    for row in &raw_rows {
        png_encoded.push(2u8); // PNG Up predictor
        for j in 0..6 {
            png_encoded.push(row[j].wrapping_sub(prev[j]));
        }
        prev = *row;
    }
    let xref_z = zlib_compress(&png_encoded);
    xbuf.extend_from_slice(b"5 0 obj\n");
    xbuf.extend_from_slice(&make_stream_obj(
        "/Type /XRef /Size 6 /Root 1 0 R /W [1 4 1] /Filter /FlateDecode /DecodeParms << /Predictor 12 /Columns 6 >>",
        &xref_z,
    ));
    xbuf.extend_from_slice(format!("\nendobj\nstartxref\n{o5}\n%%EOF\n").as_bytes());
    cases.push(("xref_stream_png12_objstm", xbuf, cfg_auto, true));

    // 17. Arlington PDF 1.7 direct /Extensions OK, indirect /Extensions rejected (fn:MustBeDirect), PDF 1.6 rejected (SinceVersion=1.7)
    let pdf_ext_direct = build_classic_pdf(
        "%PDF-1.7",
        &[
            (
                1,
                0,
                b"<< /Type /Catalog /Pages 2 0 R /Extensions << >> >>".to_vec(),
            ),
            (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
            (
                3,
                0,
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>".to_vec(),
            ),
        ],
        "",
    );
    cases.push((
        "arlington_catalog_extensions_direct_ok",
        pdf_ext_direct,
        cfg_auto,
        true,
    ));

    let pdf_ext_indirect = build_classic_pdf(
        "%PDF-1.7",
        &[
            (
                1,
                0,
                b"<< /Type /Catalog /Pages 2 0 R /Extensions 4 0 R >>".to_vec(),
            ),
            (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
            (
                3,
                0,
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>".to_vec(),
            ),
            (4, 0, b"<< >>".to_vec()),
        ],
        "",
    );
    cases.push((
        "arlington_catalog_extensions_indirect_err",
        pdf_ext_indirect,
        cfg_auto,
        false,
    ));

    let pdf_ext_16 = build_classic_pdf(
        "%PDF-1.6",
        &[
            (
                1,
                0,
                b"<< /Type /Catalog /Pages 2 0 R /Extensions << >> >>".to_vec(),
            ),
            (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
            (
                3,
                0,
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>".to_vec(),
            ),
        ],
        "",
    );
    cases.push((
        "arlington_catalog_extensions_16_err",
        pdf_ext_16,
        cfg_auto,
        false,
    ));

    // 18. Arlington /PageLayout PossibleValues check
    let pdf_bad_layout = build_classic_pdf(
        "%PDF-1.7",
        &[
            (
                1,
                0,
                b"<< /Type /Catalog /Pages 2 0 R /PageLayout /NotALayout >>".to_vec(),
            ),
            (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
            (
                3,
                0,
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>".to_vec(),
            ),
        ],
        "",
    );
    cases.push((
        "arlington_catalog_pagelayout_invalid_err",
        pdf_bad_layout,
        cfg_auto,
        false,
    ));

    // 19. Arlington PDF 2.0 /ExtGState /HTO (ISO 32000-2 Table 57) + deprecated /TR
    let pdf_gs_hto_tr = build_classic_pdf(
        "%PDF-2.0",
        &[
            (1, 0, b"<< /Type /Catalog /Pages 2 0 R /SpiderInfo << >> >>".to_vec()),
            (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
            (
                3,
                0,
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources << /ExtGState << /G0 5 0 R >> >> /Contents 4 0 R >>".to_vec(),
            ),
            (4, 0, make_stream_obj("", b"q /G0 gs Q")),
            (5, 0, b"<< /Type /ExtGState /HTO [5.5 -3.25] /TR /Identity >>".to_vec()),
        ],
        "",
    );
    cases.push((
        "arlington_pdf20_hto_and_deprecated_warn",
        pdf_gs_hto_tr.clone(),
        cfg_auto,
        true,
    ));
    cases.push((
        "arlington_pdf20_hto_and_deprecated_reject",
        pdf_gs_hto_tr,
        cfg_20_strict_dep,
        false,
    ));

    cases
}

/// Structure-aware random PDF 1.7 + PDF 2.0 generator/mutator covering XRef, incremental updates,
/// Page/Name/Number trees, content streams, Arlington keys, and raw syntax corruptions.
fn generate_mutated_pdf(rng: &mut SplitMix64, seeds: &[Vec<u8>]) -> Vec<u8> {
    let strategy = rng.range(100);
    if strategy < 25 {
        // 1. Structure-aware random valid/near-valid PDF 1.7 or 2.0 with content-stream ops
        let is_20 = rng.bool(1, 2);
        let hdr = if is_20 {
            "%PDF-2.0"
        } else {
            ["%PDF-1.4", "%PDF-1.5", "%PDF-1.6", "%PDF-1.7"][rng.range(4)]
        };
        let cat_extra = match rng.range(12) {
            0 => "/Version /2.0",
            1 => "/Version /1.5",
            2 => "/AF []",
            3 => "/DPartRoot 5 0 R",
            4 => "/Namespaces []",
            5 => "/Extensions << >>",
            6 => "/Extensions 5 0 R",
            7 => "/SpiderInfo << >>",
            8 => "/NeedsRendering true",
            9 => "/PageLayout /SinglePage",
            10 => "/PageLayout /BogusLayout",
            _ => "",
        };
        let mut cs = String::new();
        let n_ops = 1 + rng.range(14);
        let mut q_depth = 0usize;
        let mut in_path = false;
        let mut in_text = false;
        for _ in 0..n_ops {
            let pick = rng.range(14);
            match pick {
                0 if !in_path && !in_text && q_depth < 4 => {
                    cs.push_str("q ");
                    q_depth += 1;
                }
                1 if !in_path && !in_text && q_depth > 0 => {
                    cs.push_str("Q ");
                    q_depth -= 1;
                }
                2 if !in_path && !in_text => {
                    let nums = [
                        "1",
                        "0",
                        "-0",
                        "0.5",
                        ".25",
                        "1.",
                        "72.0000005",
                        "-12.0000015",
                        "0.0000025",
                        "10.1234567",
                    ];
                    let a = nums[rng.range(nums.len())];
                    let e = nums[rng.range(nums.len())];
                    let f = nums[rng.range(nums.len())];
                    cs.push_str(&format!("{a} 0 0 {a} {e} {f} cm "));
                }
                3 if !in_text => {
                    cs.push_str(&format!(
                        "{} {} {} {} re ",
                        rng.range(200),
                        rng.range(200),
                        1 + rng.range(100),
                        1 + rng.range(100)
                    ));
                    in_path = true;
                }
                4 if !in_text => {
                    cs.push_str(&format!("{}.25 {}.75 m ", rng.range(100), rng.range(100)));
                    in_path = true;
                }
                5 if in_path => {
                    cs.push_str(&format!("{} {} l ", rng.range(100), rng.range(100)));
                }
                6 if in_path => {
                    cs.push_str("h ");
                }
                7 if in_path => {
                    let p = ["W n ", "W* f ", "S ", "s ", "f ", "f* ", "B ", "n "][rng.range(8)];
                    cs.push_str(p);
                    in_path = false;
                }
                8 if !in_path && !in_text => {
                    cs.push_str("BT ");
                    in_text = true;
                }
                9 if in_text => {
                    cs.push_str("ET ");
                    in_text = false;
                }
                10 if !in_path => {
                    cs.push_str("/GS1 gs ");
                }
                11 if !in_path => {
                    cs.push_str("/P BMC /P EMC ");
                }
                12 if in_path => {
                    // Tests ISO 32000-1 vs 2.0 BMC-in-PathObject difference!
                    cs.push_str("/P BMC EMC ");
                }
                _ => {
                    // Occasionally inject intentional fault (scientific notation, bad transition, etc.)
                    let fault = [
                        "1e5 0 m f ",
                        "Q ",
                        "BT BT ",
                        "W ",
                        "1 0 0 1 0 0 cm ",
                        "BOGUS ",
                    ][rng.range(6)];
                    cs.push_str(fault);
                }
            }
        }
        // Close open states most of the time so we get rich positive equivalence coverage!
        if rng.bool(3, 4) {
            if in_path {
                cs.push_str("n ");
            }
            if in_text {
                cs.push_str("ET ");
            }
            for _ in 0..q_depth {
                cs.push_str("Q ");
            }
        }

        let (filter_attr, payload) = match rng.range(4) {
            0 => ("", cs.as_bytes().to_vec()),
            1 => ("/Filter /FlateDecode", zlib_compress(cs.as_bytes())),
            2 if !cs.is_empty() => (
                "/Filter /BrotliDecode",
                brotli_uncompressed_encode(cs.as_bytes()),
            ),
            _ => ("", cs.as_bytes().to_vec()),
        };

        let bpc_attr = match rng.range(4) {
            0 => "/UseBlackPtComp /ON",
            1 => "/UseBlackPtComp /OFF",
            2 => "/UseBlackPtComp /Default",
            _ => "",
        };
        let ht_attr = match rng.range(5) {
            0 => "/HTO [1.5 -2.25]",
            1 => "/HTOrigin [1.5 -2.25]",
            2 => "/TR /Identity",
            3 => "/RI /Perceptual",
            _ => "",
        };
        let rot = [0, 90, 180, 270, -90, 45][rng.range(6)];
        let procset = if rng.bool(1, 5) {
            "/ProcSet [/PDF]"
        } else {
            ""
        };
        let uu = match rng.range(5) {
            0 => "/UserUnit 2.0",
            1 => "/UserUnit 0",
            _ => "",
        };
        let page_extra = match rng.range(6) {
            0 => "/OutputIntents []",
            1 => "/ID (page-1)",
            2 => "/AF []",
            _ => "",
        };

        build_classic_pdf(
            hdr,
            &[
                (1, 0, format!("<< /Type /Catalog /Pages 2 0 R {cat_extra} >>").into_bytes()),
                (
                    2,
                    0,
                    b"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 612 792] >>".to_vec(),
                ),
                (
                    3,
                    0,
                    format!(
                        "<< /Type /Page /Parent 2 0 R /Rotate {rot} {uu} {page_extra} /Resources << {procset} /ExtGState << /GS1 5 0 R >> >> /Contents 4 0 R >>"
                    )
                    .into_bytes(),
                ),
                (4, 0, make_stream_obj(filter_attr, &payload)),
                (
                    5,
                    0,
                    format!("<< /Type /ExtGState {bpc_attr} {ht_attr} >>").into_bytes(),
                ),
            ],
            "",
        )
    } else if strategy < 50 {
        // 2. Structure-aware incremental update & XRef chain mutator
        let base = seeds[rng.range(seeds.len())].clone();
        let mut out = base;
        if let Some(pos) = out.windows(9).rposition(|w| w == b"startxref")
            && let Some(prev_str) = std::str::from_utf8(&out[pos + 9..])
                .ok()
                .and_then(|s| s.split_whitespace().next())
            && let Ok(prev_off) = prev_str.parse::<usize>()
        {
            let mode = rng.range(4);
            match mode {
                0 => {
                    // Valid incremental update overriding obj 4
                    let o4 = out.len();
                    out.extend_from_slice(b"4 0 obj\n");
                    out.extend_from_slice(&make_stream_obj("", b"q 10 10 20 20 re S Q"));
                    out.extend_from_slice(b"\nendobj\n");
                    let xoff = out.len();
                    out.extend_from_slice(
                        format!(
                            "xref\n4 1\n{o4:010} 00000 n \ntrailer\n<< /Size 6 /Root 1 0 R /Prev {prev_off} >>\nstartxref\n{xoff}\n%%EOF\n"
                        )
                        .as_bytes(),
                    );
                }
                1 => {
                    // Explicit `f` deletion of obj 4 in newer revision
                    let xoff = out.len();
                    out.extend_from_slice(
                        format!(
                            "xref\n4 1\n0000000000 00001 f \ntrailer\n<< /Size 6 /Root 1 0 R /Prev {prev_off} >>\nstartxref\n{xoff}\n%%EOF\n"
                        )
                        .as_bytes(),
                    );
                }
                2 => {
                    // Cyclic /Prev back to itself
                    let xoff = out.len();
                    out.extend_from_slice(
                        format!(
                            "xref\n0 1\n0000000000 65535 f \ntrailer\n<< /Size 6 /Root 1 0 R /Prev {xoff} >>\nstartxref\n{xoff}\n%%EOF\n"
                        )
                        .as_bytes(),
                    );
                }
                _ => {
                    // Out-of-bounds /Prev
                    let xoff = out.len();
                    out.extend_from_slice(
                        format!(
                            "xref\n0 1\n0000000000 65535 f \ntrailer\n<< /Size 6 /Root 1 0 R /Prev 999999 >>\nstartxref\n{xoff}\n%%EOF\n"
                        )
                        .as_bytes(),
                    );
                }
            }
        }
        out
    } else if strategy < 70 {
        // 3. Structure-aware Name/Number tree & multi-level Page tree generator
        let bad_limits = rng.bool(1, 3);
        let cycle = rng.bool(1, 6);
        let k1 = rng.range(10) as i64;
        let k2 = k1 + 1 + rng.range(5) as i64;
        let k3 = if bad_limits {
            k2
        } else {
            k2 + 1 + rng.range(5) as i64
        };
        let k4 = k3 + 1 + rng.range(5) as i64;
        let lim1_hi = if bad_limits { k1 } else { k2 };
        let pages_kids = if cycle {
            "[2 0 R 3 0 R]"
        } else {
            "[3 0 R 4 0 R]"
        };
        let hdr = if rng.bool(1, 2) {
            "%PDF-2.0"
        } else {
            "%PDF-1.7"
        };
        build_classic_pdf(
            hdr,
            &[
                (1, 0, b"<< /Type /Catalog /Pages 2 0 R /Names << /Dests 5 0 R >> /PageLabels 8 0 R >>".to_vec()),
                (
                    2,
                    0,
                    format!("<< /Type /Pages /Kids {pages_kids} /Count 2 /MediaBox [0 0 400 600] >>")
                        .into_bytes(),
                ),
                (3, 0, b"<< /Type /Page /Parent 2 0 R >>".to_vec()),
                (4, 0, b"<< /Type /Page /Parent 2 0 R /CropBox [10 10 390 590] /Rotate 180 >>".to_vec()),
                (5, 0, b"<< /Kids [6 0 R 7 0 R] >>".to_vec()),
                (
                    6,
                    0,
                    if bad_limits {
                        b"<< /Limits [(b) (a)] /Names [(a) 3 0 R] >>".to_vec()
                    } else {
                        b"<< /Limits [(a) (b)] /Names [(a) 3 0 R (b) 4 0 R] >>".to_vec()
                    },
                ),
                (7, 0, b"<< /Limits [(c) (d)] /Names [(c) 3 0 R] >>".to_vec()),
                (8, 0, b"<< /Kids [9 0 R 10 0 R] >>".to_vec()),
                (
                    9,
                    0,
                    format!("<< /Limits [{k1} {lim1_hi}] /Nums [{k1} 3 0 R {k2} 4 0 R] >>").into_bytes(),
                ),
                (
                    10,
                    0,
                    format!("<< /Limits [{k3} {k4}] /Nums [{k3} 3 0 R {k4} 4 0 R] >>").into_bytes(),
                ),
            ],
            "",
        )
    } else {
        // 4. Raw byte-level mutation of a valid seed (truncation, bitflip, byte splice)
        let mut buf = seeds[rng.range(seeds.len())].clone();
        if buf.is_empty() {
            return buf;
        }
        let edits = 1 + rng.range(4);
        for _ in 0..edits {
            match rng.range(5) {
                0 if !buf.is_empty() => {
                    let idx = rng.range(buf.len());
                    buf[idx] ^= 1u8 << rng.range(8);
                }
                1 if buf.len() > 8 => {
                    let new_len = rng.range(buf.len());
                    buf.truncate(new_len);
                }
                2 if !buf.is_empty() => {
                    let idx = rng.range(buf.len());
                    buf[idx] = (*b"\r\n()<>[]/%")[rng.range(10)];
                }
                3 if !buf.is_empty() => {
                    let idx = rng.range(buf.len());
                    buf.insert(idx, (rng.next_u64() & 0xFF) as u8);
                }
                _ if buf.len() > 4 => {
                    let idx = rng.range(buf.len());
                    buf.remove(idx);
                }
                _ => {}
            }
        }
        buf
    }
}

fn save_divergence(dir: &Path, div: &Divergence) {
    let _ = fs::create_dir_all(dir);
    let hash = format!("{:016x}", xxh3_64(&div.pdf));
    let pdf_path = dir.join(format!("{hash}.pdf"));
    let diff_path = dir.join(format!("{hash}.diff.json"));
    let _ = fs::write(&pdf_path, &div.pdf);
    let report = serde_json::json!({
        "label": div.label,
        "reason": div.reason,
        "config": format!("{:?}", div.cfg),
        "pdf_len": div.pdf.len(),
        "lean_json": div.lean_json,
        "rust_json": div.rust_json,
    });
    let _ = fs::write(&diff_path, serde_json::to_string_pretty(&report).unwrap());
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut oracle_bin = PathBuf::from("formal/lean/.lake/build/bin/pdf-oracle");
    let mut iters: usize = 0;
    let mut threads: usize = 4;
    let mut seed: u64 = 0x5EED_CAFE_2027_0001;
    let mut artifacts_dir = PathBuf::from("formal/fuzz/artifacts/divergences");

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--oracle-bin" if i + 1 < args.len() => {
                oracle_bin = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--iters" if i + 1 < args.len() => {
                iters = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                threads = args[i + 1].parse().unwrap_or(4).max(1);
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().unwrap_or(seed);
                i += 2;
            }
            "--artifacts-dir" if i + 1 < args.len() => {
                artifacts_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let smoke = curated_smoke_cases();
    let mut execs = 0usize;
    let mut divergences = 0usize;

    // 1. Run all curated smoke fixtures across matching worker configs
    for (name, pdf, cfg, expected_ok) in &smoke {
        let mut w = OracleWorker::spawn(&oracle_bin, *cfg).expect("spawn pdf-oracle");
        execs += 1;
        if let Some(div) = check_pair(name, pdf, *cfg, &mut w) {
            eprintln!(
                "SMOKE DIVERGENCE [{name}]: {}\n  lean: {}\n  rust: {}",
                div.reason, div.lean_json, div.rust_json
            );
            save_divergence(&artifacts_dir, &div);
            divergences += 1;
        } else {
            let got = dump_oracle_ir_json(pdf, *cfg);
            let is_ok = got.contains("\"status\":\"ok\"");
            if is_ok != *expected_ok {
                eprintln!(
                    "SMOKE EXPECTATION MISMATCH [{name}]: expected_ok={expected_ok}, got={got}"
                );
                divergences += 1;
            }
        }
    }

    // 2. Multi-threaded structure-aware DRT campaign
    if iters > 0 && divergences == 0 {
        let seeds: Arc<Vec<Vec<u8>>> = Arc::new(
            smoke
                .iter()
                .filter(|(_, _, _, ok)| *ok)
                .map(|(_, pdf, _, _)| pdf.clone())
                .collect(),
        );
        let div_count = Arc::new(AtomicUsize::new(0));
        let done_count = Arc::new(AtomicUsize::new(0));
        let per_thread = iters.div_ceil(threads);
        let oracle_bin = Arc::new(oracle_bin);
        let artifacts_dir = Arc::new(artifacts_dir);

        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let seeds = Arc::clone(&seeds);
            let div_count = Arc::clone(&div_count);
            let done_count = Arc::clone(&done_count);
            let oracle_bin = Arc::clone(&oracle_bin);
            let artifacts_dir = Arc::clone(&artifacts_dir);
            let start_idx = tid * per_thread;
            let count = iters.saturating_sub(start_idx).min(per_thread);
            handles.push(thread::spawn(move || {
                if count == 0 {
                    return;
                }
                let cfg = match tid % 4 {
                    0 => OracleIrConfig::default(),
                    1 => OracleIrConfig {
                        standard: PdfStandardPolicy::Force(PdfVersion::V1_7),
                        reject_deprecated_2_0: false,
                    },
                    2 => OracleIrConfig {
                        standard: PdfStandardPolicy::Force(PdfVersion::V2_0),
                        reject_deprecated_2_0: false,
                    },
                    _ => OracleIrConfig {
                        standard: PdfStandardPolicy::Auto,
                        reject_deprecated_2_0: true,
                    },
                };
                let mut worker = OracleWorker::spawn(&oracle_bin, cfg).expect("spawn worker");
                let mut rng =
                    SplitMix64(seed ^ ((tid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
                for k in 0..count {
                    if div_count.load(Ordering::Relaxed) >= 5 {
                        break;
                    }
                    let pdf = generate_mutated_pdf(&mut rng, &seeds);
                    let label = format!("fuzz_t{tid}_i{k}");
                    if let Some(div) = check_pair(&label, &pdf, cfg, &mut worker) {
                        eprintln!(
                            "FUZZ DIVERGENCE [{label}]: {}\n  lean: {}\n  rust: {}",
                            div.reason, div.lean_json, div.rust_json
                        );
                        save_divergence(&artifacts_dir, &div);
                        div_count.fetch_add(1, Ordering::Relaxed);
                    }
                    done_count.fetch_add(1, Ordering::Relaxed);
                }
            }));
        }
        for h in handles {
            let _ = h.join();
        }
        execs += done_count.load(Ordering::Relaxed);
        divergences += div_count.load(Ordering::Relaxed);
    }

    println!("{{\"fuzz_execs\":{execs},\"divergences_found\":{divergences}}}");
    if divergences > 0 {
        std::process::exit(1);
    }
}
