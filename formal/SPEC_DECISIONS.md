# ISO 32000-1 (PDF 1.7) & ISO 32000-2 (PDF 2.0) Formal Specification Decisions

This log records every prose ambiguity, ISO 32000-1 vs. ISO 32000-2 divergence, and canonical normalization rule shared between `formal/lean/PdfSpec/` (`pdf-oracle`) and `pedefeitor --dump-oracle-ir --strict-iso`.

---

## SD-001: Effective PDF Version Resolution (ISO 32000-1 §7.5.2, ISO 32000-2 §7.5.2 & §7.7.2 Table 29)
- **Rule:** In `--strict-iso` mode, the file MUST begin at byte offset `0` with `%PDF-M.m` followed by a valid EOL (`\r\n`, `\n`, or `\r`), where `M.m ∈ {1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 2.0}`.
- **Catalog `/Version` Override:** When `/Catalog` contains a valid `/Version` name (`/1.0`..`/1.7` or `/2.0`) and `catalog_ver > header_ver`, the document's `effective_pdf_version` is `catalog_ver`. If `catalog_ver <= header_ver`, `header_ver` stands (a PDF never downgrades its version via `/Catalog /Version`).
- **Explicit Policy (`--pdf-standard 1.7|2.0`):** When forced to `1.7`, any file whose `effective_pdf_version > 1.7` or that uses a `SinceVersion = 2.0` feature (`BrotliDecode`, `/UseBlackPtComp`, `/HTOrigin`, page-level `/OutputIntents`, UTF-8 BOM decoded as UTF-8) fails with `VersionViolation`.

## SD-002: Numeric Micro-Unit Normalization (`_um`)
- **ISO Rule (§7.3.3):** Real literals match `[+-]?([0-9]+(\.[0-9]*)?|\.[0-9]+)`. Scientific notation (`1e5`, `1E-3`) is strictly illegal in ISO 32000-1 and ISO 32000-2.
- **Canonical Encoding:** Coordinates, boxes, `/UserUnit`, and CTM components are parsed directly from raw decimal digits into exact integer micro-units (`value * 1_000_000`), rounding digits beyond the 6th fractional place **half-to-even** (`i128` in Rust, exact `Int` in Lean), with `-0` normalized to `0`.
- **CTM Multiplication (`cm`):** `M_new = M_cm × M_ctm` is computed in exact integer micro-units by `roundHalfEvenDiv (a * b + c * d) 1_000_000` (summed before the single division per matrix entry) so Lean and Rust produce bit-identical `ctm_um`.

## SD-003: Stream Keyword EOL & Exact `/Length` Bounds (ISO 32000-1 & ISO 32000-2 §7.3.8.1)
- **Rule:** Immediately following the keyword `stream`, ONLY `CR+LF` (`0x0D 0x0A`) or single `LF` (`0x0A`) is legal. A bare `CR` (`0x0D` not followed by `0x0A`) is strictly rejected with `StreamBounds` (eliminating ambiguity when the first byte of stream data is `0x0A`).
- **`/Length` Check:** Declared `/Length` must be a non-negative integer `L` with `data_start + L <= buf.size`. After skipping optional single EOL (`CR+LF`, `LF`, or `CR`) at `data_start + L`, the immediately following token MUST be `endstream` (followed by a PDF delimiter, whitespace, or EOF).

## SD-004: Text String Decoding — UTF-8 BOM in PDF 2.0 vs. PDF 1.7 (ISO 32000-2 §7.9.2.2)
- **`0xFE 0xFF` prefix:** Decoded as `UTF-16BE` in all versions (`1.0..=2.0`); unpaired surrogates are rejected in `--strict-iso` with `SyntaxError`.
- **`0xEF 0xBB 0xBF` prefix:**
  - When `effective_pdf_version >= 2.0`: decoded strictly as `UTF-8` (invalid UTF-8 sequences rejected with `SyntaxError`).
  - When `effective_pdf_version <= 1.7`: treated as `PDFDocEncoding` bytes (`U+00EF U+00BB U+00BF`) per ISO 32000-1 backward compatibility.
- **Otherwise:** Decoded via ISO 32000-2 Annex D.2 `PDFDocEncoding` 256-entry table.

## SD-005: Cross-Reference Precedence & 64-Bit Packing (ISO 32000-1 & ISO 32000-2 §7.5)
- **Newest-Revision-Wins:** Walking backward from `startxref` via `/XRefStm` (same revision, checked before `/Prev` on hybrid files) and `/Prev` (earlier revisions), the first entry encountered for `obj` (whether in-use `n`, compressed type `2`, or free `f`) shadows all older revisions. Free entries (`f` / type `0`) mask older in-use entries.
- **Cyclic `/Prev` / `/XRefStm`:** Revisiting any already-visited byte offset fails immediately with `XrefCycle`.
- **Hybrid XRef Deprecation in PDF 2.0 (§7.5.8.4):** Classic `xref` trailers containing `/XRefStm` are recorded in `deprecated_keys_present` when `effective_pdf_version == 2.0` (and rejected with `ArlingtonSchemaViolation` under `--reject-deprecated-2.0`).

## SD-006: Content-Stream Figure 9 Automaton (ISO 32000-1 vs. ISO 32000-2 §8.2 Figure 9)
- **States:** `PageDescription`, `PathObject`, `ClippingPath`, `TextObject`, `InlineImage`.
- **ISO 32000-2 Clarifications:**
  - General graphics-state (`w`, `J`, `j`, `M`, `d`, `ri`, `i`, `gs`) and color operators are allowed in `PageDescription` and `TextObject` (forbidden in `PathObject` / `ClippingPath`); `q`, `Q`, and `cm` are allowed ONLY in `PageDescription` (strictly forbidden inside `BT ... ET` or active `PathObject`).
  - Marked-content operators (`MP`, `DP`, `BMC`, `BDC`, `EMC`) are allowed in `PageDescription`, `TextObject`, and `PathObject` (in ISO 32000-2; tracked via `bmc_depth` balanced at EOF).
  - Clipping operators (`W`, `W*`) transition `PathObject -> ClippingPath` and MUST be immediately followed by a path-painting operator (`S`, `s`, `f`, `F`, `f*`, `B`, `B*`, `b`, `b*`) or `n` (`EndPathNoOp`), returning to `PageDescription`.
  - Unbalanced `q`/`Q` (underflow on `Q` or `depth > 0` at EOF) fails with `UnbalancedGraphicsStack`.
  - PDF 2.0 `/ExtGState` keys `/UseBlackPtComp` (`/ON`, `/OFF`, `/Default`) and `/HTO` (ISO 32000-2 Table 57; `/HTOrigin` also accepted as an alias) (`[x y]`) are graphics-state-scoped and restored by `Q`.

## SD-007: Arlington PDF 1.0–2.0 Dictionary Schema Validation & Deprecation Telemetry
- **Source of Truth:** Both `formal/lean/PdfSpec/Arlington/Schema.lean` and `crates/pedefeitor-transduce/src/arlington_generated.rs` are deterministically generated from 18 SHA-256-verified PDF Association Arlington PDF Model TSVs (`commit 45b24c5b3a5c`, Apache-2.0) covering 277 key rules across PDF `1.0..=2.0`.
- **Duplicate Dictionary Keys (§7.3.7):** Both Lean (`parseDictItems`) and Rust (`ParseArena::push_dict`) deduplicate duplicate keys using last-entry-wins semantics before schema validation.
- **Name Hex Escapes (§7.3.5):** In `--strict-iso` mode, every `#` in a PDF name MUST be followed by two hex digits (`0-9A-Fa-f`) and `#00` is rejected with `SyntaxError`.
- **Deprecation Gate (`--reject-deprecated-2.0`):** At `effective_pdf_version >= 2.0`, Arlington-deprecated keys present in validated dictionaries (`Catalog`, `PageObject`, `PageTreeNode`, `Resource`, `GraphicsStateParameter`) plus trailer keys (`Trailer/XRefStm`, `Trailer/Info`) are reported in `deprecated_keys_present` (sorted) and rejected with `ArlingtonSchemaViolation` when `--reject-deprecated-2.0` is set.

## DRT Triage Log (Real Divergences Caught & Resolved)
1. **Bucket A — Incremental `f` free-entry shadowing (`pedefeitor-parse/src/xref.rs`):** `XRefTable::set_if_empty` checked `is_free()` instead of `is_unset()`, allowing older `/Prev` revisions to resurrect objects deleted in newer revisions. Fixed with `XRefEntry::explicit_free` (`Kind = 3`).
2. **Bucket A — Classic `xref` `f` entry validation (`pedefeitor-parse/src/parser.rs`):** `parse_classic_xref_section` used `.unwrap_or(0)` / `.unwrap_or(65535)` on `f` entries even in strict mode, silently accepting corrupted offsets and generations `> 65535`. Fixed to enforce exact 10-digit offset and 5-digit generation `<= 65535` in `StrictIso`.
3. **Bucket B — RFC 7932 §9.2 Brotli padding validation (`formal/lean/PdfSpec/Defs/Brotli.lean`):** `alignByte` and final-byte trailing bits did not verify zero padding (`0x07`/`0x13` vs `0x03`). Fixed to reject non-zero padding bits strictly per RFC 7932.
4. **Bucket A — Lenient Flate/zlib recovery (`pedefeitor-parse/src/xref.rs` & `oracle_ir.rs`):** Lenient production zlib decompressor tolerated raw-DEFLATE fallback and truncated zlib trailers. Isolated strict RFC 1950 + Adler-32 validation into `decompress_flate_bounded_strict` and `StrictOracleDecompressor`.
5. **Bucket A — Strict `#XX` PDF name hex-escape enforcement (`pedefeitor-parse/src/{arena,parser}.rs` & `oracle_ir.rs`):** Caught on `/C#ontents 4 0 R` at DRT iter #5,826; lenient name decoder silently kept invalid `#on` escapes instead of rejecting per §7.3.5. Added `decode_pdf_name_strict` for `StrictIso`.
