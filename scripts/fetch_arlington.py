#!/usr/bin/env python3
"""Fetch and SHA-256-verify the pinned PDF Association Arlington PDF Model TSV snapshot
(ISO 32000-1 & ISO 32000-2, Apache-2.0 License) into formal/arlington/tsv/.

Usage:
  python3 scripts/fetch_arlington.py              # Download missing/mismatched files & verify SHA-256
  python3 scripts/fetch_arlington.py --verify-only # Only verify local files against pinned SHA-256
"""

import argparse
import hashlib
import os
import sys
import urllib.request

ARLINGTON_COMMIT = "45b24c5b3a5cb201ae19064dad39432996fd523d"
RAW_BASE = (
    f"https://raw.githubusercontent.com/pdf-association/arlington-pdf-model/"
    f"{ARLINGTON_COMMIT}/tsv/latest/"
)

# Pinned (filename, sha256) manifest for all 18 core PDF 1.0..=2.0 Arlington schemas
PINNED_FILES = [
    ("Catalog.tsv", "50127e6d0eda2ce1d407a3b0520156da63224670b8dff86e2bd9ecd2ac0c02ea"),
    ("PageTreeNodeRoot.tsv", "73324feafd3530cb9fc51bfec807f7f18d1fcca7023959b55435316b90d5fd2a"),
    ("PageTreeNode.tsv", "c7297403fe56da58e6b2f9176cf50a015ead15dbf971e03dc289e9ed25c23bb2"),
    ("PageObject.tsv", "fe6a65b73368e78889659ee1a1c995587cb364a229760acc4e4699b9ac7378af"),
    ("FileTrailer.tsv", "2c36f833ebc5ff112ef58455123034e67cdde0c908b8c5878030896f4632d5b5"),
    ("Stream.tsv", "d2897c7a08cd47a97352f3e389041cd3f73e42bef1b9c18fc9a86bac349397fa"),
    ("XRefStream.tsv", "1d1e8232e2c6fa11ec0b66ee6a960d99ebb88ed69715652c3eb555c4ae1ed0cd"),
    ("ObjectStream.tsv", "6f017756bbaa3f02f083ea7b83d4d0d4b65346e0193fef02c2fe11ee4fa5b2b8"),
    ("GraphicsStateParameter.tsv", "60dffee7bec8fa8ee3a1baa3602f5149d4559d2b077928917d2205d61a8a38c9"),
    ("Resource.tsv", "93b954912ded68625bc980593d2676d6cb34afff0d3da063ac6507ff6bef667a"),
    ("FontType0.tsv", "382cce715818bcb0e184a8efc81fce97565eb92e335c6333c098e80696a01efa"),
    ("FontType1.tsv", "20d69d9c677cfc2628018bb2d3e49d33f7d0581ff34e6683a298718fbecc28b7"),
    ("FontType3.tsv", "0c9b128cf880744486fbcefa00c44bf4fb61a8067675cb8c09e2e752017be22d"),
    ("FontTrueType.tsv", "2e3d6b4391ac2cb286ecc7dd6b84a8a267a424e78ad5e9a88a73991a1831a564"),
    ("XObjectImage.tsv", "c2cb7e69095bbc6f8534f749783b6ee07c1c85d5834a69d71c63c27fbc700b95"),
    ("XObjectFormType1.tsv", "f756bdcd4f96c0305cf186c34abe92cd33ea161ad11a1784573e4a9c0b847769"),
    ("OutputIntents.tsv", "11cce35cb05a29457e87f62fc11285c31caa790ee7984bd34ffb98854c4136e3"),
    ("Name.tsv", "b831f43040f0a676f172b799cb61b460463a4e80dca35cefbac355f58c3c6bfc"),
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch & verify pinned Arlington PDF Model TSVs")
    parser.add_argument("--verify-only", action="store_true", help="Do not download; verify local files")
    parser.add_argument("--out-dir", default="formal/arlington/tsv", help="Output TSV directory")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ok = 0
    for fn, expected in PINNED_FILES:
        dst = os.path.join(args.out_dir, fn)
        if os.path.exists(dst) and sha256_file(dst) == expected:
            ok += 1
            continue
        if args.verify_only:
            print(f"ERROR: {dst} missing or SHA-256 mismatch (expected {expected})", file=sys.stderr)
            return 1
        url = RAW_BASE + fn
        req = urllib.request.Request(url, headers={"User-Agent": "pedefeitor-arlington-fetch"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        got = hashlib.sha256(data).hexdigest()
        if got != expected:
            print(
                f"ERROR: SHA-256 mismatch for {fn}: got {got}, expected {expected}",
                file=sys.stderr,
            )
            return 1
        with open(dst, "wb") as f:
            f.write(data)
        ok += 1
    print(f"Verified {ok}/{len(PINNED_FILES)} Arlington PDF Model TSVs (commit {ARLINGTON_COMMIT[:12]}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
