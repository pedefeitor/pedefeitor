#!/usr/bin/env bash
set -euo pipefail

# Differential pixel oracle for pedefeitor.
# Usage: scripts/verify_oracle.sh <input.pdf> [dpi=150] [oracle=auto|mupdf|poppler] [out_dir]
# Renders reference PNGs using mutool / PyMuPDF (MuPDF engine) or pdftoppm (Poppler),
# renders candidate PNGs with pedefeitor-cli, and reports per-page SSIM & max-channel delta.

PDF_PATH="${1:?Usage: verify_oracle.sh <input.pdf> [dpi] [oracle] [out_dir]}"
DPI="${2:-150}"
ORACLE="${3:-auto}"
OUT_DIR="${4:-$(mktemp -d)}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CLI_BIN="${REPO_ROOT}/target/release/pedefeitor-cli"
if [[ ! -x "${CLI_BIN}" ]]; then
    CLI_BIN="${REPO_ROOT}/target/debug/pedefeitor-cli"
fi

REF_DIR="${OUT_DIR}/ref"
CAND_DIR="${OUT_DIR}/cand"
mkdir -p "${REF_DIR}" "${CAND_DIR}"

render_reference() {
    if [[ "${ORACLE}" == "poppler" ]]; then
        pdftoppm -png -r "${DPI}" "${PDF_PATH}" "${REF_DIR}/page"
    elif command -v mutool >/dev/null 2>&1 && [[ "${ORACLE}" != "poppler" ]]; then
        mutool draw -r "${DPI}" -o "${REF_DIR}/page-%04d.png" "${PDF_PATH}"
    elif python3 -c "import pymupdf" >/dev/null 2>&1 && [[ "${ORACLE}" != "poppler" ]]; then
        local out
        out="$(python3 - "${PDF_PATH}" "${DPI}" "${REF_DIR}" 2>&1 <<'PYEOF'
import sys, os, pymupdf
pdf_path, dpi, ref_dir = sys.argv[1], float(sys.argv[2]), sys.argv[3]
doc = pymupdf.open(pdf_path)
zoom = dpi / 72.0
mat = pymupdf.Matrix(zoom, zoom)
for idx, page in enumerate(doc, start=1):
    pix = page.get_pixmap(matrix=mat, alpha=False)
    pix.save(os.path.join(ref_dir, f"page-{idx:04d}.png"))
PYEOF
)" || true
        if [[ "${out}" == *"cannot decode jbig2"* || "${out}" == *"library error"* || -z "$(ls -A "${REF_DIR}" 2>/dev/null)" ]]; then
            rm -f "${REF_DIR}"/*.png
            pdftoppm -png -r "${DPI}" "${PDF_PATH}" "${REF_DIR}/page"
        fi
    elif command -v pdftoppm >/dev/null 2>&1; then
        pdftoppm -png -r "${DPI}" "${PDF_PATH}" "${REF_DIR}/page"
    else
        echo "ERROR: No reference renderer found (mutool, python3-pymupdf, or pdftoppm)." >&2
        exit 1
    fi
}

render_reference
echo "Reference PNGs rendered to ${REF_DIR}"

if [[ -x "${CLI_BIN}" ]]; then
    page_idx=0
    for ref_png in $(ls -1 "${REF_DIR}"/*.png | sort); do
        cand_png="${CAND_DIR}/page-$(printf '%04d' $((page_idx + 1))).png"
        "${CLI_BIN}" render "${PDF_PATH}" --page "${page_idx}" --dpi "${DPI}" -o "${cand_png}" >/dev/null
        metrics="$("${CLI_BIN}" diff-png "${cand_png}" "${ref_png}")"
        echo "page=${page_idx} ${metrics}"
        page_idx=$((page_idx + 1))
    done
else
    echo "NOTE: pedefeitor-cli binary not built yet; build with 'cargo build --release -p pedefeitor-cli' to run pixel diffs."
fi
