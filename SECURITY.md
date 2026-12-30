# Security Policy

`pedefeitor` parses and renders untrusted PDF 1.7 / 2.0 files and enforces strict `RenderLimits` resource budgets (memory, recursion depth, step counts) without panicking on malformed input.

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

Instead, please use GitHub's **Private Vulnerability Reporting** ("Report a vulnerability" under the **Security** tab of `pedefeitor/pedefeitor`).

When reporting a vulnerability, please include:
- A minimal reproducing PDF file or byte sequence (if applicable)
- Exact command / flags / backend (`auto`, `vulkan`, `metal`, `wgpu`, `ref`, or `wasm`)
- Expected behavior vs. observed behavior (panic, OOM, unbounded loop, memory safety issue, etc.)
- `pedefeitor --version` and target OS / architecture

## Scope

In scope:
- Panics, out-of-bounds memory accesses, or `unsafe` soundness bugs triggered by malformed PDFs
- Denial-of-service bypasses of `RenderLimits` (unbounded allocation, stack overflow, infinite loops, decompression bombs)
- Supply-chain or release artifact verification issues

## Supported Versions

Security fixes are applied to the latest pre-release / release branch on `main`.
