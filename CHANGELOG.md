# Changelog

All notable changes to `pedefeitor` will be documented in this file.

## [0.1.3](https://github.com/pedefeitor/pedefeitor/compare/v0.1.2...v0.1.3) (2027-01-02)


### Features

* **formal:** add Lean 4 ISO 32000-1/2 reference oracle, 26 proofs, Arlington 1.0-2.0 schema, and DRT CI ([8640073](https://github.com/pedefeitor/pedefeitor/commit/8640073a862ef796799c8639020aa5a7d0b445fcb3ff5ca68fb8a616a23be4f1))

## [0.1.2](https://github.com/pedefeitor/pedefeitor/compare/v0.1.1...v0.1.2) (2027-01-02)


### Bug Fixes

* **release:** update WASM V8 smoke test for session ABI v5 and render_page_viewport ([be15d92](https://github.com/pedefeitor/pedefeitor/commit/be15d924fb1b870aa4172447ba3a1dac2d5cc50ad1a6219579b06dd143881496))

## [0.1.1](https://github.com/pedefeitor/pedefeitor/compare/v0.1.0...v0.1.1) (2027-01-02)


### Features

* **wasm:** add viewport-cropped analytical rendering API with cached transduction ([2d3dbb3](https://github.com/pedefeitor/pedefeitor/commit/2d3dbb3b64715a5fca5e65e55435509d0b875e1a918e388d4df700539cae904c))

## [0.1.0](https://github.com/pedefeitor/pedefeitor/compare/v0.1.0-rc.8...v0.1.0) (2027-01-02)


### Miscellaneous

* **release:** graduate from rc prereleases to stable v0.1.0 ([b2da681](https://github.com/pedefeitor/pedefeitor/commit/b2da681c17ed157698a1aa39e920814bcd2ccea43412bfbd8254c31821e6be55))

## [0.1.0-rc.8](https://github.com/pedefeitor/pedefeitor/compare/v0.1.0-rc.7...v0.1.0-rc.8) (2027-01-01)


### Bug Fixes

* **wgpu:** lazily create root storage bind group to avoid validation error on direct swapchain surfaces ([0574f32](https://github.com/pedefeitor/pedefeitor/commit/0574f32ce1f5b8162e5a83c590c00bb597e05066d68164f0b6924ca911159679))

## [0.1.0-rc.7](https://github.com/pedefeitor/pedefeitor/compare/v0.1.0-rc.6...v0.1.0-rc.7) (2027-01-01)


### Features

* **engine:** harden ISO 32000-1 rendering parity across CPU, Metal, WGPU, and Vulkan ([155de07](https://github.com/pedefeitor/pedefeitor/commit/155de0769b1815d3c685565b97afb130e7371d5694182a7ac8d49e13b238b5e9))
* **gpu:** achieve 1:1 CPU rendering parity across Metal, WGPU, Vulkan, and WASM ([5d5c334](https://github.com/pedefeitor/pedefeitor/commit/5d5c3348896c6ff830c38d55f1431ccf70addcca164a1b6a48c432c1e90c293b))

## [0.1.0-rc.6](https://github.com/pedefeitor/pedefeitor/compare/v0.1.0-rc.5...v0.1.0-rc.6) (2027-01-01)


### Bug Fixes

* **glyph:** prevent infinite loop in ToUnicode CMap tokenizer on Adobe dict headers ([776d9bd](https://github.com/pedefeitor/pedefeitor/commit/776d9bdf940848ec86cb905b1879632ecf44900ab25baf704faccb641b9ed0ed))

## [0.1.0-rc.5](https://github.com/pedefeitor/pedefeitor/compare/v0.1.0-rc.4...v0.1.0-rc.5) (2026-12-31)


### Bug Fixes

* **wgpu:** use textureSampleLevel(0.0) for browser WGSL uniformity and validate pipelines at init ([88131d3](https://github.com/pedefeitor/pedefeitor/commit/88131d359877dace4eccfb9cd402b9f72489ba813dcfc5fa100350afeb719f8c))

## [0.1.0-rc.4](https://github.com/pedefeitor/pedefeitor/compare/v0.1.0-rc.3...v0.1.0-rc.4) (2026-12-31)


### Features

* **codec:** replace hayro-jbig2 and hayro-jpeg2000 with native pure-Rust decoders ([a020401](https://github.com/pedefeitor/pedefeitor/commit/a020401d545e2e4d47c3cfc2d2689e7dee78bb7ed729f21a8a7de23ab7d5df47))


### Bug Fixes

* **codec:** isolate Windows thread ID in step3_gates zero-alloc harness ([aadc161](https://github.com/pedefeitor/pedefeitor/commit/aadc161d546091f3a44698ef55ea1d83e71c5671672abac99361524fb012a93b))
* **engine:** harden codecs, streaming, color/shading, tiling, forms, and fonts ([59cac7a](https://github.com/pedefeitor/pedefeitor/commit/59cac7afdfdbb371c16d27c9424cb8232b7f43018087348d88fbb95a144b3cca))

## [0.1.0-rc.3](https://github.com/pedefeitor/pedefeitor/compare/v0.1.0-rc.2...v0.1.0-rc.3) (2026-12-31)


### Bug Fixes

* **wasm:** pin Binaryen version_134.a in release.yml and add V8 WASM smoke test ([c548046](https://github.com/pedefeitor/pedefeitor/commit/c5480464e9d4fe865ea55f40797ad365b5238d37def101fb74fcefe068bb43b2))

## [0.1.0-rc.2](https://github.com/pedefeitor/pedefeitor/compare/v0.1.0-rc.1...v0.1.0-rc.2) (2026-12-31)


### Features

* **glyph:** add runtime Standard 14 font registry and missing-slot tracking for wasm32 ([c9d81ec](https://github.com/pedefeitor/pedefeitor/commit/c9d81ecdf8fae4298a9902571d5fcba8f5677d8b9a62beff7ad32b722fc53ca7))
* **wasm:** add persistent PedefeitorEngine/PedefeitorDocument with OffscreenCanvas WebGPU and automatic CPU fallback ([3522899](https://github.com/pedefeitor/pedefeitor/commit/3522899dfaa32b9523f4e79c145a2edc1a588e7736d89208250b640c7ba0a03d))


### Bug Fixes

* **wgpu:** add fullscreen Rgba8Unorm-to-Bgra8Unorm blit and GPU fault/limit tracking ([e2be88e](https://github.com/pedefeitor/pedefeitor/commit/e2be88e335399ae4ce3babf7e58d2839e4d67404d9a079f017263c958495daf8))

## [0.1.0-rc.1](https://github.com/pedefeitor/pedefeitor/releases/tag/v0.1.0-rc.1) (2026-12-30)

### Features

* Initial pre-release of `pedefeitor`, a pure-Rust PDF 1.7 & 2.0 Zero-IR analytical rendering engine (Slug + SDF) with Vulkan 1.3/1.4, Apple Silicon Metal (TBDR), WebGPU, parallel analytical CPU, and WebAssembly (`+simd128` + WebGPU Canvas) backends.
* Signed multi-platform release binaries (`pedefeitor`) and WebAssembly bundles (`pedefeitor-wasm`) with `SHA256SUMS`, keyless Sigstore Cosign bundles, third-party license notices, and GitHub SLSA Build Level 3 attestations.
