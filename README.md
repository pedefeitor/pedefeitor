# pedefeitor

**A high-throughput, memory-safe, pure-Rust PDF 1.7 & 2.0 rendering engine built on a Zero-IR streaming pipeline and analytical curve rendering.**

`pedefeitor` is designed from the ground up to render everything from dense multi-hundred-page documents and complex Illustrator transparency groups to multi-gigapixel scans and massive CAD drawings—without C/C++ FFI dependencies, without heap-allocated PDF DOMs, and without CPU Bézier flattening.

---

## Key Strengths

- **100% Pure Rust, Zero C/C++ FFI:** No `-sys` C libraries in default builds. All parsing, decompression (`zlib-rs`, Brotli, JPEG, JPEG 2000, JBIG2, CCITT, LZW), font outline extraction (`skrifa` + `read-fonts`), color management (`moxcms`), and rendering run in memory-safe Rust.
- **Zero-DOM, Zero-IR Streaming Architecture:**
  - Input PDFs are read zero-copy over memory-mapped slices (`mmap` on native, linear memory on WebAssembly) using a flat 64-bit XRef table, pre-interned static `Atom(u16)` keys, and bump-allocated views—never building a heap-allocated object tree.
  - Content streams inflate incrementally through a 64 KiB L1d-resident ring buffer (`L1InflateStream`) directly into compact 32-byte GPU/raster primitive instances, avoiding full-stream decompression buffers and intermediate display lists.
  - Steady-state transduction is verified by an automated zero-allocation gate (`0` heap allocations after warmup).
- **Resolution-Independent Analytical Rendering (Slug + SDF):**
  - Both font glyphs and curved vector paths compile once in object space into content-addressed `FP16` quadratic curve bands (based on the Slug algorithm) shared across sizes, rotations, shears, and pages—eliminating CPU polyline flattening and enabling instant uniform-only viewport zoom.
  - Rectangles and straight stroked segments take dedicated analytical SDF fast paths (`SdfRect`, `SdfLineCapsule`).
- **Multi-Backend Execution (Native GPU, Analytical CPU, & WebAssembly):**
  - **Vulkan 1.3 / 1.4 (`pedefeitor-vulkan`):** Dynamic rendering, Buffer Device Address (BDA) + push-constant ABI, zero descriptor-set updates, hardware ROP draw coalescing, and automatic blend-tier negotiation (`VK_KHR_dynamic_rendering_local_read` + ROAA, `VK_EXT_fragment_shader_interlock`, or hybrid compute fallback), plus optional Linux VRAM `DLPack` export.
  - **Apple Silicon Metal (`pedefeitor-metal`):** Native `Apple7+` TBDR programmable blending in on-chip tile memory, 16 KiB page-aligned zero-copy unified memory slabs, asymmetric Firestorm/Icestorm QoS thread pools, and hardware `IOSurface`/AMX media offload on macOS.
  - **WebGPU (`pedefeitor-wgpu`):** Cross-platform WGSL `f16`/subgroups analytical backend targeting desktop and browser WebGPU.
  - **Parallel Analytical CPU (`pedefeitor-transduce`):** Multi-threaded L1-resident `16×16` macro-tile analytical compositor with SIMD scanline acceleration, per-page glyph mask caching, and full PDF 1.4 transparency/blend-mode support.
  - **WebAssembly (`pedefeitor-wasm`):** `wasm32-unknown-unknown` (`+simd128`) zero-copy linear-memory ABI with direct browser WebGPU canvas rendering and synchronous headless RGBA export.
- **Built for Scale & Untrusted Inputs:**
  - Every parser loop, XObject/pattern recursion, PostScript Type 4 calculator, and stream decoder enforces strict `RenderLimits` budgets (memory, recursion depth, step counts) and returns `Result<_, PdfError>` without panicking on malformed or hostile files.
  - Speculative bit-level parallel DEFLATE decompression and 3-pass algebraic `q`/`Q` prefix-sum content transduction scale monolithic multi-hundred-megabyte streams across all CPU cores.
  - O(1)-RAM streaming downsamplers handle multi-gigapixel images and multi-million-triangle Type 5 lattice meshes without exhausting memory.

---

## PDF 1.7 & 2.0 Feature Support

| Area | Capabilities |
| :--- | :--- |
| **Document & Security** | Classic `xref`, XRef streams, `/ObjStm`, incremental updates, damaged-XRef linear SIMD recovery, Standard Security Handler (RC4 / AES-128 / AES-256), Optional Content Groups (`/OCG`, `/OCMD`, `/VE`), `/UserUnit`, annotations (`/AP /N`). |
| **Compression & Codecs** | `FlateDecode` (including parallel speculative inflate), `BrotliDecode` (PDF 2.0), `LZWDecode`, `ASCII85Decode`, `ASCIIHexDecode`, `RunLengthDecode`, TIFF & SIMD PNG predictors (`10..=15`), `DCTDecode` (reduced-IDCT `JpegScale` + parallel RST strips), `JPXDecode` (parallel multi-tile JPEG 2000), `CCITTFaxDecode` (Group 3 & 4, packed 1-bpp bitplanes), `JBIG2Decode`. |
| **Color Spaces** | `DeviceGray`, `DeviceRGB`, `DeviceCMYK`, `CalGray`, `CalRGB`, `Lab`, `ICCBased` (via `moxcms`), `Indexed`, `Separation`, `DeviceN`, custom `/Decode` arrays, `/Matte` un-premultiplication. |
| **Typography & Fonts** | TrueType, OpenType, CFF (`Type1C` / `CIDFontType0C`), PostScript Type 1 (`PFA`/`PFB`), Type 0 CID fonts (horizontal & vertical writing modes, predefined & custom CMaps, `/W` & `/W2`), Type 3 `/CharProcs` with object-space outline caching, Standard 14 AFM metrics, automatic broken-`loca` font repair. |
| **Vector Graphics & Clips** | Non-zero & even-odd fills, isotropic & anisotropic stroke expansion, caps/joins/miters/dashes, rectilinear scissor fast paths, chained in-place clip intersections, text clipping modes (`Tr 4..7`), `/Form` XObject template instancing and DAG memoization. |
| **Patterns & Shadings** | Type 1 Tiling Patterns (colored, uncolored, nested/recursive with Nyquist sub-pixel area integration, periodic folding, and high-zoom vector inlining), Type 2 Shading Patterns, Shading Types `1` (Function-based with SIMD/register-compiled PostScript Type 4), `2` (Axial), `3` (Radial), `4` & `5` (Gouraud meshes), `6` & `7` (Coons & Tensor-Product patch meshes). |
| **PDF 1.4 Transparency** | Isolated & non-isolated `/Group` transparency groups, knockout groups, all 16 PDF separable & non-separable blend modes (`Normal`, `Multiply`, `Screen`, `Overlay`, `Darken`, `Lighten`, `ColorDodge`, `ColorBurn`, `HardLight`, `SoftLight`, `Difference`, `Exclusion`, `Hue`, `Saturation`, `Color`, `Luminosity`), alpha & luminosity `/SMask` with transfer functions (`/TR`) and backdrop colors (`/BC`). |

---

## Workspace Architecture

```text
pedefeitor/
├── crates/
│   ├── pedefeitor-core       # Error types, RenderLimits, 16 KiB aligned slabs, GPU ABI, telemetry, QoS pools
│   ├── pedefeitor-parse      # SIMD structural bitmask lexer, 64-bit XRef, zero-copy dicts, security handler
│   ├── pedefeitor-codec      # L1 streaming inflate ring, parallel DEFLATE, JPEG/JPX/CCITT/JBIG2/predictors
│   ├── pedefeitor-glyph      # skrifa/read-fonts loader, flat CMap LUTs, object-space FP16 Slug curve atlas
│   ├── pedefeitor-transduce  # Zero-IR streaming transducer, q/Q prefix-sum, PS Type 4 SIMD, analytical CPU renderer
│   ├── pedefeitor-vulkan     # Native Vulkan 1.3/1.4 backend (Dynamic Rendering, BDA, ROAA / FSI / Compute)
│   ├── pedefeitor-metal      # Native Apple Silicon Metal backend (TBDR programmable blending, zero-copy unified memory)
│   ├── pedefeitor-wgpu       # Cross-platform WebGPU WGSL backend (f16, subgroups, timestamp queries)
│   ├── pedefeitor-wasm       # wasm32-unknown-unknown (+simd128) & browser WebGPU Canvas ABI
│   ├── pedefeitor-cli        # Command-line renderer, visual diff tool, corpus runner, and benchmarks
│   └── xtask                 # Performance baselines, CPU/GPU profiling probes, disassembly & CI gates
└── THIRD_PARTY_NOTICES.md
```

---

## Getting Started

### Prerequisites

- **Rust** toolchain supporting Edition `2024` and Cargo resolver `3`
- Optional: Vulkan 1.3+ drivers (Linux/Windows) or macOS Apple Silicon (Metal) for GPU backends; CPU rendering works everywhere with no GPU required.

### Build

```bash
cargo build --release --bin pedefeitor
```

### Render a PDF

```bash
# Render page 0 at 150 DPI using the default backend for your platform
cargo run --release --bin pedefeitor -- render input.pdf --page 0 --dpi 150 -o out.png

# Explicitly select a backend: auto | vulkan | metal | wgpu | ref (analytical CPU)
cargo run --release --bin pedefeitor -- render input.pdf --dpi 300 --backend ref -o out.png

# Render all pages and emit structured JSON telemetry (stage timings + hardware GPU timestamps)
cargo run --release --bin pedefeitor -- render input.pdf --all-pages --stats-json stats.json
```

### Visual Diffing & Profiling

```bash
# Compare rendered output against a reference PNG or system renderer
cargo run --release --bin pedefeitor -- diff input.pdf --dpi 150 --ref reference.png

# Run workspace checks, unit/integration tests, and the zero-allocation steady-state gate
cargo clippy --workspace -- -D warnings
cargo test --workspace
cargo test --release -p pedefeitor-transduce --test zero_alloc_gate

# Run performance diagnostic probes and benchmarks via xtask
cargo xtask perf gate
cargo bench -p pedefeitor-cli --bench divan_hotpaths
```

### WebAssembly Build

```bash
RUSTFLAGS="-C target-feature=+simd128" \
  cargo build --release -p pedefeitor-wasm --target wasm32-unknown-unknown
```

---

## Observability & Performance Engineering

`pedefeitor` includes built-in, zero-overhead instrumentation:
- **Structured Telemetry (`--stats-json`):** Emits per-page nanosecond breakdowns for XRef/prefetch, streaming transduction, Slug curve compilation, media decoding, GPU command encoding, hardware GPU execution clocks (`VkQueryPool` / `MTLCommandBuffer` / `wgpu::QuerySet`), draw-call coalescing counts, and atlas hit rates.
- **Optional Tracy Profiling:** Enable `--features tracy` for live frame and thread-wait traces; compiles to zero instructions when disabled.
- **Microbenchmarks & Determinism:** Supports `divan` (allocation-tracked hot-path microbenchmarks) and `gungraun` (Callgrind/Cachegrind instruction and cache-miss regression checks on Linux).

---

## Verifying Signed Releases

Every GitHub Release ships `SHA256SUMS`, keyless Sigstore Cosign bundles (`.sigstore.json`), third-party license attributions (`THIRD_PARTY_LICENSES.txt`), and GitHub SLSA Build Level 3 attestations (on public releases):

```bash
# 1. Verify SHA-256 checksum
sha256sum -c SHA256SUMS --ignore-missing

# 2. Verify keyless Sigstore Cosign bundle (check release notes for exact --certificate-identity)
cosign verify-blob pedefeitor-<version>-<target>.tar.xz \
  --bundle pedefeitor-<version>-<target>.tar.xz.sigstore.json \
  --certificate-oidc-issuer "https://token.actions.githubusercontent.com" \
  --certificate-identity-regexp "^https://github\\.com/pedefeitor/pedefeitor/\\.github/workflows/release\\.yml@refs/(tags/v.*|heads/main)$"

# 3. Verify GitHub SLSA Build Level 3 provenance attestation (public releases)
gh attestation verify pedefeitor-<version>-<target>.tar.xz --repo pedefeitor/pedefeitor
```

---

## License & Third-Party Notices

`pedefeitor` is licensed under the **MIT License** — see [LICENSE](LICENSE).

Font and vector curve rendering uses the **Slug Algorithm** by Eric Lengyel ([JCGT paper](https://jcgt.org/published/0006/02/02/), [reference implementation](https://github.com/EricLengyel/Slug), MIT License / Public Domain Patent Dedication). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for details.
