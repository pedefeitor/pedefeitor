#!/usr/bin/env bash
set -euo pipefail

# Mandatory formal verification & differential testing hard gate for pedefeitor.
# Enforces:
#   1. Zero banned Lean constructs in formal/lean/PdfSpec/ (sorry, admit, axiom, partial,
#      unsafe, native_decide, @[extern], @[implemented_by], @[csimp], lcProof, debug_trace,
#      IO, or maxHeartbeats > 200000).
#   2. PinnedStatements.lean SHA-256 lock verification (scripts/pinned_statements.sha256).
#   3. Clean `lake build --fail-fast` (includes compile-time AxiomAudit.lean via Lean.collectAxioms).
#   4. Standalone kernel replay via `lake env leanchecker --fresh PdfSpec`.
#   5. Smoke / Differential Random Testing (DRT) against `pedefeitor --dump-oracle-ir --strict-iso`.
#
# Usage:
#   scripts/verify_gates.sh [--stats-json] [--fuzz-iters N] [--skip-fuzz] [--self-test]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
LEAN_DIR="${REPO_ROOT}/formal/lean"
PDFSPEC_DIR="${LEAN_DIR}/PdfSpec"
PINNED_FILE="${PDFSPEC_DIR}/PinnedStatements.lean"
PINNED_SHA_FILE="${SCRIPT_DIR}/pinned_statements.sha256"
FUZZ_DIR="${REPO_ROOT}/formal/fuzz"

export PATH="${HOME}/.elan/bin:${PATH}"

STATS_JSON=0
FUZZ_ITERS=0
SKIP_FUZZ=0
SELF_TEST=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stats-json) STATS_JSON=1; shift ;;
    --fuzz-iters) FUZZ_ITERS="${2:?missing arg}"; shift 2 ;;
    --skip-fuzz) SKIP_FUZZ=1; shift ;;
    --self-test) SELF_TEST=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

log() {
  echo "[verify_gates] $*" >&2
}

now_ms() {
  python3 -c 'import time; print(int(time.monotonic() * 1000))'
}

scan_banned_tokens() {
  local target_dir="$1"
  python3 - "${target_dir}" <<'PYEOF'
import os, re, sys

root = sys.argv[1]

def strip_lean_comments_and_strings(src: str) -> str:
    """Strip Lean line comments (-- ...), nested block comments (/- ... -/), and string literals."""
    out = []
    i = 0
    n = len(src)
    block_depth = 0
    in_str = False
    while i < n:
        if block_depth > 0:
            if src[i:i+2] == "/-":
                block_depth += 1
                i += 2
            elif src[i:i+2] == "-/":
                block_depth -= 1
                i += 2
            else:
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        if in_str:
            if src[i] == "\\" and i + 1 < n:
                i += 2
            elif src[i] == '"':
                in_str = False
                out.append(" ")
                i += 1
            else:
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        if src[i:i+2] == "--":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if src[i:i+2] == "/-":
            block_depth = 1
            i += 2
            continue
        if src[i] == '"':
            in_str = True
            out.append(" ")
            i += 1
            continue
        out.append(src[i])
        i += 1
    return "".join(out)

BANNED_PATTERNS = [
    ("sorry", re.compile(r"\bsorry\b")),
    ("admit", re.compile(r"\badmit\b")),
    ("axiom", re.compile(r"\baxiom\b")),
    ("partial", re.compile(r"\bpartial\b")),
    ("unsafe", re.compile(r"\bunsafe\b")),
    ("native_decide", re.compile(r"\bnative_decide\b")),
    ("@[extern]", re.compile(r"@\[\s*extern\b")),
    ("@[implemented_by]", re.compile(r"@\[\s*implemented_by\b")),
    ("@[csimp]", re.compile(r"@\[\s*csimp\b")),
    ("lcProof", re.compile(r"\blcProof\b")),
    ("debug_trace", re.compile(r"\bdebug_trace\b")),
    ("IO", re.compile(r"\bIO\b")),
]
HEARTBEAT_RE = re.compile(r"set_option\s+maxHeartbeats\s+(\d+)")

hits = []
for dirpath, _, filenames in os.walk(root):
    for fn in sorted(filenames):
        if not fn.endswith(".lean"):
            continue
        full = os.path.join(dirpath, fn)
        rel = os.path.relpath(full, root)
        raw = open(full, "r", encoding="utf-8").read()
        code = strip_lean_comments_and_strings(raw)
        for lineno, line in enumerate(code.splitlines(), 1):
            for name, pat in BANNED_PATTERNS:
                if pat.search(line):
                    hits.append(f"{rel}:{lineno}: banned construct '{name}'")
            m = HEARTBEAT_RE.search(line)
            if m and int(m.group(1)) > 200000:
                hits.append(f"{rel}:{lineno}: maxHeartbeats={m.group(1)} exceeds 200000")

for h in hits:
    print(h, file=sys.stderr)
print(len(hits))
PYEOF
}

count_verified_theorems() {
  python3 - "${PINNED_FILE}" <<'PYEOF'
import re, sys
src = open(sys.argv[1], "r", encoding="utf-8").read()
m = re.search(r"def\s+auditedTheorems\s*:\s*List\s+Lean\.Name\s*:=\s*\[(.*?)\]", src, re.S)
if not m:
    print(0)
else:
    names = re.findall(r"`[A-Za-z0-9_.]+", m.group(1))
    print(len(names))
PYEOF
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
  log "Running negative anti-cheat self-tests..."
  TMP_DIR="$(mktemp -d)"
  trap 'rm -rf "${TMP_DIR}"' EXIT
  mkdir -p "${TMP_DIR}/PdfSpec"
  for bad in \
    "theorem t : True := sorry" \
    "axiom cheat : False" \
    "partial def loop : Nat := loop" \
    "theorem nd : 1 = 1 := by native_decide" \
    "@[extern \"c_foo\"] opaque foo : Nat" \
    "def badIo : IO Unit := pure ()" \
    "set_option maxHeartbeats 500000"
  do
    printf '%s\n' "${bad}" > "${TMP_DIR}/PdfSpec/Test.lean"
    cnt="$(scan_banned_tokens "${TMP_DIR}/PdfSpec" 2>/dev/null)"
    if [[ "${cnt}" -lt 1 ]]; then
      log "SELF-TEST FAILED: missed banned construct: ${bad}"
      exit 1
    fi
  done
  printf '%s\n' '-- sorry axiom partial' '/-- native_decide IO -/' 'def ok : String := "sorry axiom"' > "${TMP_DIR}/PdfSpec/Test.lean"
  cnt="$(scan_banned_tokens "${TMP_DIR}/PdfSpec" 2>/dev/null)"
  if [[ "${cnt}" -ne 0 ]]; then
    log "SELF-TEST FAILED: false positive on comments/strings (count=${cnt})"
    exit 1
  fi
  log "Negative anti-cheat self-tests PASSED (7/7 banned caught, 0 false positives)."
  exit 0
fi

# 1. Banned token scan across formal/lean/PdfSpec/
log "Step 1/5: Scanning formal/lean/PdfSpec/ for banned Lean constructs..."
BANNED_FOUND="$(scan_banned_tokens "${PDFSPEC_DIR}")"
if [[ "${BANNED_FOUND}" -ne 0 ]]; then
  log "FAIL: Found ${BANNED_FOUND} banned construct(s) in ${PDFSPEC_DIR}!"
  if [[ "${STATS_JSON}" -eq 1 ]]; then
    printf '{"lean_build_ms":0,"lake_check_ms":0,"verified_theorems_count":0,"banned_tokens_found":%s,"pinned_hash_ok":false,"fuzz_execs":0,"divergences_found":0}\n' "${BANNED_FOUND}"
  fi
  exit 1
fi

# 2. PinnedStatements.lean SHA-256 check
log "Step 2/5: Checking PinnedStatements.lean SHA-256 lock..."
PINNED_HASH_OK="true"
if [[ -f "${PINNED_SHA_FILE}" ]]; then
  if ! (cd "${REPO_ROOT}" && sha256sum -c "${PINNED_SHA_FILE}" >&2); then
    PINNED_HASH_OK="false"
    log "FAIL: PinnedStatements.lean does not match scripts/pinned_statements.sha256!"
    if [[ "${STATS_JSON}" -eq 1 ]]; then
      printf '{"lean_build_ms":0,"lake_check_ms":0,"verified_theorems_count":0,"banned_tokens_found":0,"pinned_hash_ok":false,"fuzz_execs":0,"divergences_found":0}\n'
    fi
    exit 1
  fi
else
  PINNED_HASH_OK="false"
  log "WARN: scripts/pinned_statements.sha256 does not exist yet."
fi

# 3. Lean build (includes compile-time AxiomAudit.lean via Lean.collectAxioms)
log "Step 3/5: Building Lean PdfSpec, AxiomAudit, and pdf-oracle..."
T0="$(now_ms)"
(cd "${LEAN_DIR}" && lake build --fail-fast >&2)
T1="$(now_ms)"
LEAN_BUILD_MS="$((T1 - T0))"

# 4. Standalone kernel replay via built-in leanchecker
log "Step 4/5: Replaying PdfSpec environment through standalone kernel (leanchecker --fresh)..."
T2="$(now_ms)"
(cd "${LEAN_DIR}" && lake env leanchecker --fresh PdfSpec >&2)
T3="$(now_ms)"
LAKE_CHECK_MS="$((T3 - T2))"

VERIFIED_THEOREMS="$(count_verified_theorems)"
log "Lean build (${LEAN_BUILD_MS} ms) + leanchecker --fresh (${LAKE_CHECK_MS} ms) OK; verified_theorems=${VERIFIED_THEOREMS}"

# 5. Differential smoke & fuzz suite (when formal/fuzz exists and not skipped)
FUZZ_EXECS=0
DIVERGENCES_FOUND=0
if [[ "${SKIP_FUZZ}" -eq 0 && -f "${FUZZ_DIR}/Cargo.toml" ]]; then
  log "Step 5/5: Running differential oracle smoke + DRT suite (iters=${FUZZ_ITERS})..."
  ORACLE_BIN="${LEAN_DIR}/.lake/build/bin/pdf-oracle"
  FUZZ_OUT="$(cargo run --release --manifest-path "${FUZZ_DIR}/Cargo.toml" -- \
    --oracle-bin "${ORACLE_BIN}" \
    --iters "${FUZZ_ITERS}" \
    --artifacts-dir "${FUZZ_DIR}/artifacts/divergences")"
  FUZZ_EXECS="$(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print(d.get("fuzz_execs",0))' "${FUZZ_OUT}")"
  DIVERGENCES_FOUND="$(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print(d.get("divergences_found",0))' "${FUZZ_OUT}")"
  if [[ "${DIVERGENCES_FOUND}" -ne 0 ]]; then
    log "FAIL: Differential testing found ${DIVERGENCES_FOUND} divergence(s)!"
    if [[ "${STATS_JSON}" -eq 1 ]]; then
      printf '{"lean_build_ms":%s,"lake_check_ms":%s,"verified_theorems_count":%s,"banned_tokens_found":%s,"pinned_hash_ok":%s,"fuzz_execs":%s,"divergences_found":%s}\n' \
        "${LEAN_BUILD_MS}" "${LAKE_CHECK_MS}" "${VERIFIED_THEOREMS}" "${BANNED_FOUND}" "${PINNED_HASH_OK}" "${FUZZ_EXECS}" "${DIVERGENCES_FOUND}"
    fi
    exit 1
  fi
else
  log "Step 5/5: Fuzz harness not yet built or skipped (fuzz_execs=0)."
fi

if [[ "${STATS_JSON}" -eq 1 ]]; then
  printf '{"lean_build_ms":%s,"lake_check_ms":%s,"verified_theorems_count":%s,"banned_tokens_found":%s,"pinned_hash_ok":%s,"fuzz_execs":%s,"divergences_found":%s}\n' \
    "${LEAN_BUILD_MS}" "${LAKE_CHECK_MS}" "${VERIFIED_THEOREMS}" "${BANNED_FOUND}" "${PINNED_HASH_OK}" "${FUZZ_EXECS}" "${DIVERGENCES_FOUND}"
fi
