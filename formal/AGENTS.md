# AGENTS.md — Lean 4 Formal Specification & Differential Oracle for ISO 32000-1 (PDF 1.7) & ISO 32000-2 (PDF 2.0)

## 0. Objective & Architectural Scope

You are building and proving a total, executable **Lean 4 Reference Oracle** (`pdf-oracle`) for the discrete, security- and correctness-critical layers of **ISO 32000-1:2008 (PDF 1.7)** and **ISO 32000-2:2020 (PDF 2.0)**, paired with a **Differential Random Testing (DRT)** harness against `pedefeitor`.

The Lean 4 model does NOT sit in `pedefeitor`'s hot rendering path (`L1StreamRing` -> GPU `PrimitiveInstance` slabs). Instead, both `pdf-oracle` and `pedefeitor --dump-oracle-ir --strict-iso [--pdf-standard auto|1.7|2.0] [--reject-deprecated-2.0]` consume raw PDF bytes and emit a canonical JSON intermediate representation (`oracle-ir/v1`) for automated equivalence checking.

### In-Scope Subsystems (Prove & Differentially Test)
1. **Effective Version Lattice (ISO 32000-1 §7.5.2 & ISO 32000-2 §7.5.2, §7.7.2):** `%PDF-1.0`..`%PDF-2.0` header parsing, `/Catalog /Version` override monotonicity (`effectiveVersion = max(headerVer, catalogVer)`), and version-gated feature enforcement.
2. **Lexical, String, & Object Layer (§7.2, §7.3, ISO 32000-2 §7.9.2.2):** Booleans, integers, exact decimal reals, literal/hex strings, **PDF 2.0 UTF-8 BOM (`0xEF 0xBB 0xBF`) text strings** alongside `UTF-16BE` and `PDFDocEncoding`, `#xx`-normalized names, arrays, dictionaries, streams (`/Length` bounds + strict `CR+LF`/`LF` EOL per ISO 32000-2 §7.3.8.1), indirect references (`obj gen R`), and pure total `FlateDecode` (+ PNG Predictor 10–15) & PDF 2.0 `BrotliDecode`.
3. **Cross-Reference, 64-Bit Offsets, & Incremental Updates (§7.5):** Classic `xref` tables, 64-bit `/XRef` streams (§7.5.8, lossless 46-bit `XRefEntry` packing), `/ObjStm`, `/Prev` trailer chains, hybrid-reference files (valid in 1.5–1.7, deprecated in 2.0), and deterministic newest-revision-wins resolution.
4. **Document Trees (§7.7.3, §7.9.5, §7.9.6):** Page tree attribute inheritance (`/Resources`, `/MediaBox`, `/CropBox`, `/Rotate`), `/UserUnit`, PDF 2.0 page-level `/OutputIntents` / `/AF`, cycle rejection, plus Name tree and Number tree `/Limits` ordering and interval disjointness.
5. **Content-Stream State Machine (ISO 32000-1 & ISO 32000-2 §8.2 Figure 9, §8.4, §8.6.5.9, §9.4):** Version-aware Figure 9 automaton, operand stack typing, graphics state stack (`q` / `Q`) isolation (including PDF 2.0 `/UseBlackPtComp` & `/HTOrigin`), exact fixed-point `cm` composition, scoped clipping (`W` / `W*`), and `BT` / `ET` text-object transitions.
6. **Full Arlington PDF 1.0–2.0 Schema Predicates:** Machine-generated, version-parameterized dictionary required-key, type, `SinceVersion` (`1.0..=2.0`), and `DeprecatedIn` (`2.0`) predicates derived from the PDF Association Arlington PDF Model TSVs.

### Out-of-Scope Subsystems (Do NOT Formalize in Lean)
- Floating-point Bézier flattening, Slug curve band evaluation, GPU tile rasterization, anti-aliasing, and blending math.
- TrueType / CFF font hinting bytecode virtual machines and ICC profile multidimensional interpolation.
- Heuristic repair of broken real-world PDFs (the Lean oracle models strict ISO 32000-1 / 32000-2 semantics; `pedefeitor` lenient recovery is tested separately for crash-freedom and mandatory `RepairFlags` telemetry).

---

## 1. Hard Integrity Rules (Zero-Tolerance Anti-Cheat Gates)

Every commit and phase transition MUST pass `./scripts/verify_gates.sh --stats-json`.

### 1.1 Forbidden Lean Constructs in `formal/lean/PdfSpec/`
- **BANNED tokens/attributes:** `sorry`, `admit`, `axiom`, `partial`, `unsafe`, `native_decide`, `@[extern]`, `@[implemented_by]`, `@[csimp]`, `lcProof`, `debug_trace`, `set_option maxHeartbeats` (> 200000).
- **No `IO` in `PdfSpec/`:** Only `OracleCli/Main.lean` may import or execute `IO`.
- **Explicit Termination Only:** Every recursive parser, graph traversal, decoder, or interpreter loop MUST prove termination via structural recursion or `termination_by` / `decreasing_by`.

### 1.2 Axiom Allowlist (`PdfSpec/AxiomAudit.lean`)
`PdfSpec/AxiomAudit.lean` inspects `Lean.collectAxioms` on every theorem listed in `PdfSpec/PinnedStatements.lean` and fails elaboration if any theorem transitively depends on anything outside `{propext, Classical.choice, Quot.sound}`.

### 1.3 Standalone Kernel Replay
`scripts/verify_gates.sh` MUST execute:
```bash
cd formal/lean
lake build --fail-fast
lake env leanchecker --fresh PdfSpec
```

### 1.4 Theorem Statement Locking (`PdfSpec/PinnedStatements.lean`)
Never weaken a theorem statement to make a proof pass. `PinnedStatements.lean` is SHA-256 locked in `scripts/pinned_statements.sha256`. If a statement is mathematically false due to an ISO edge case, produce a minimal counterexample, document it in `formal/SPEC_DECISIONS.md`, and obtain approval before updating `PinnedStatements.lean`.

---

## 2. Canonical Differential Oracle Contract (`oracle-ir/v1`)

Both `lake exe pdf-oracle --strict-iso [--pdf-standard auto|1.7|2.0] [--reject-deprecated-2.0] <input.pdf>` and `pedefeitor --dump-oracle-ir --strict-iso [--pdf-standard auto|1.7|2.0] [--reject-deprecated-2.0] <input.pdf>` emit UTF-8 JSON conforming to `oracle-ir/v1` with deterministic key ordering and exact 64-bit integer micro-units (`_um`, scaled by `1_000_000`, round-half-to-even, `-0` canonicalized to `0`).

Error categories:
`"XrefCycle" | "IndirectRefCycle" | "SyntaxError" | "StreamBounds" | "UnbalancedGraphicsStack" | "IllegalAutomatonTransition" | "ArlingtonSchemaViolation" | "VersionViolation" | "ResourceLimitExceeded"`.
