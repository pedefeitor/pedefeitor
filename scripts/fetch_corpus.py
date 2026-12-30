#!/usr/bin/env python3
"""Fetch representative edge-case PDFs from Mozilla's pdf.js/test/pdfs repository
and generate MuPDF reference PNGs for the 25 core corpus PDFs."""

import concurrent.futures
import json
import os
import sys
import urllib.request
from pathlib import Path

API_URL = "https://api.github.com/repos/mozilla/pdf.js/contents/test/pdfs"
RAW_BASE = "https://raw.githubusercontent.com/mozilla/pdf.js/master/test/pdfs/"

# Curated keywords to ensure we capture all key PDF edge cases:
# /ObjStm, PNG Predictor 12, Type 1 / CID / Type 3 fonts, nested /SMask transparency groups,
# dense CAD sheet, Brotli PDF 2.0, shadings, CCITT, JPEG, linearized, damaged/fuzzed.
PRIORITY_NAMES = [
    "22060_A1_01_Plans.pdf",          # Dense CAD sheet
    "Brotli-Prototype-FileA.pdf",     # PDF 2.0 BrotliDecode
    "alphatrans.pdf",                 # Transparency / alpha
    "Embedded_font.pdf",              # Embedded font
    "ArabicCIDTrueType.pdf",          # CID TrueType font
    "ZapfDingbats.pdf",               # Standard 14 / Type 1 symbol font
    "ShowText-ShadingPattern.pdf",    # Shadings & text clipping
    "Type3WordSpacing.pdf",           # Type 3 font
    "ContentStreamNoCycleType3insideType3.pdf",
    "ContentStreamCycleType3insideType3.pdf",
    "TrueType_without_cmap.pdf",
    "IndexedCS_negative_and_high.pdf",
    "TAMReview.pdf",                  # Multi-page typography / layout
    "160F-2019.pdf",                  # Complex form / vector / text
    "S2.pdf",                         # Rich layout
    "basicapi.pdf",
    "tracemonkey.pdf",                # Classic multi-page academic paper
    "compressed.tracemonkey-pldi-09.pdf",  # /ObjStm + XRef stream + Predictor 12
    "blendmode.pdf",                  # PDF 1.4 blend modes
    "smask.pdf",                      # Soft masks
    "canvas.pdf",
    "ccitt_1.pdf",                    # CCITT fax
    "jpeg_rgb.pdf",                   # JPEG DCT
    "linearized.pdf",                 # Linearized PDF
    "type1_charstring.pdf",
    "cid_font.pdf",
    "shading.pdf",
    "GHOSTSCRIPT-698804-1-fuzzed.pdf",
    "PDFBOX-3148-2-fuzzed.pdf",
    "Pages-tree-refs.pdf",
    "Test-plusminus.pdf",
    "ThuluthFeatures.pdf",
    "XiaoBiaoSong.pdf",
    "90ms_rksj_h_sample.pdf",
]

KEYWORDS = [
    "smask", "mask", "blend", "trans", "alpha", "group", "knockout",
    "type1", "type3", "cid", "cff", "font", "cmap",
    "objstm", "xref", "predictor", "linear", "flate", "brotli",
    "shading", "mesh", "axial", "radial", "pattern", "tiling",
    "ccitt", "jbig", "jpeg", "dct", "cmyk", "indexed", "separation",
    "cad", "plan", "map", "chart", "graph", "stroke", "clip", "form",
]


def download_one(item, dest_dir: Path):
    name, url = item
    out = dest_dir / name
    if out.exists() and out.stat().st_size > 0:
        return (name, True, out.stat().st_size)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "pedefeitor-corpus"})
        with urllib.request.urlopen(req, timeout=25) as r:
            data = r.read()
        out.write_bytes(data)
        return (name, True, len(data))
    except Exception as e:
        return (name, False, str(e))


def inspect_pdf_features(path: Path):
    data = path.read_bytes()
    feats = set()
    if b"/ObjStm" in data:
        feats.add("ObjStm")
    if b"/Predictor 12" in data or b"/Predictor 15" in data or b"/Predictor 11" in data or b"/Predictor 14" in data:
        feats.add("PNGPredictor")
    if b"/SMask" in data:
        feats.add("SMask")
    if b"/Group" in data and b"/Transparency" in data:
        feats.add("TransGroup")
    if b"/BM" in data:
        feats.add("BlendMode")
    if b"/Type1" in data or b"/FontFile " in data or b"/Type1C" in data:
        feats.add("Type1")
    if b"/CIDFontType" in data or b"/Type0" in data:
        feats.add("CIDFont")
    if b"/Type3" in data:
        feats.add("Type3")
    if b"/Shading" in data or b"/ShadingType" in data:
        feats.add("Shading")
    if b"/CCITTFaxDecode" in data or b"/CCF" in data:
        feats.add("CCITT")
    if b"/DCTDecode" in data:
        feats.add("JPEG")
    if b"/BrotliDecode" in data:
        feats.add("Brotli")
    if b"/Linearized" in data:
        feats.add("Linearized")
    if b"/Pattern" in data:
        feats.add("Pattern")
    return feats


def main():
    root = Path(__file__).resolve().parent.parent
    corpus_dir = root / "tests" / "corpus"
    ext_dir = root / "tests" / "corpus_extended"
    ref_dir = corpus_dir / "ref"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    ext_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)

    req = urllib.request.Request(API_URL, headers={"User-Agent": "pedefeitor-corpus"})
    with urllib.request.urlopen(req, timeout=20) as r:
        items = json.loads(r.read())

    all_pdfs = [
        x for x in items
        if x["name"].endswith(".pdf") and x.get("download_url") and 100 <= x["size"] <= 8_000_000
    ]
    by_name = {x["name"]: x for x in all_pdfs}

    selected = []
    seen = set()

    # 1. Add priority names that exist
    for name in PRIORITY_NAMES:
        if name in by_name and name not in seen:
            selected.append(by_name[name])
            seen.add(name)

    # 2. Add keyword-matching PDFs (up to 140)
    for x in all_pdfs:
        if len(selected) >= 140:
            break
        low = x["name"].lower()
        if x["name"] not in seen and any(k in low for k in KEYWORDS) and x["size"] <= 1_500_000:
            selected.append(x)
            seen.add(x["name"])

    # 3. Fill up to 225 diverse PDFs (sorted by modest size so downloads are fast & varied)
    remaining = [x for x in all_pdfs if x["name"] not in seen and x["size"] <= 500_000]
    remaining.sort(key=lambda x: x["name"])
    for x in remaining:
        if len(selected) >= 225:
            break
        selected.append(x)
        seen.add(x["name"])

    print(f"Downloading {len(selected)} PDFs into {ext_dir} ...")
    tasks = [(x["name"], x["download_url"]) for x in selected]
    ok_files = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for name, ok, info in ex.map(lambda t: download_one(t, ext_dir), tasks):
            if ok:
                ok_files.append(ext_dir / name)
            else:
                print(f"  WARN failed {name}: {info}", file=sys.stderr)

    print(f"Downloaded {len(ok_files)} PDFs successfully.")

    # Select 25 representative edge-case PDFs for tests/corpus/ covering all required categories
    import pymupdf

    valid_pdfs = []
    for p in ok_files:
        try:
            doc = pymupdf.open(str(p))
            if len(doc) >= 1 and not doc.is_encrypted:
                feats = inspect_pdf_features(p)
                valid_pdfs.append((p, len(doc), p.stat().st_size, feats))
            doc.close()
        except Exception:
            pass

    print(f"Validated {len(valid_pdfs)} non-encrypted renderable PDFs.")

    # Pick 25 maximizing feature coverage + including CAD sheet & Brotli & ObjStm & Predictor 12 & SMask & Type1 & CID
    chosen = []
    chosen_names = set()

    def add_if(pred, limit=1):
        added = 0
        for item in valid_pdfs:
            if item[0].name in chosen_names:
                continue
            if pred(item):
                chosen.append(item)
                chosen_names.add(item[0].name)
                added += 1
                if added >= limit:
                    break

    # Must-have specific showcase files
    add_if(lambda x: x[0].name == "22060_A1_01_Plans.pdf", 1)
    add_if(lambda x: x[0].name == "Brotli-Prototype-FileA.pdf", 1)
    add_if(lambda x: "ObjStm" in x[3] and "PNGPredictor" in x[3], 3)
    add_if(lambda x: "SMask" in x[3] and "TransGroup" in x[3], 3)
    add_if(lambda x: "BlendMode" in x[3], 2)
    add_if(lambda x: "Type1" in x[3], 3)
    add_if(lambda x: "CIDFont" in x[3], 3)
    add_if(lambda x: "Type3" in x[3], 2)
    add_if(lambda x: "Shading" in x[3], 2)
    add_if(lambda x: "CCITT" in x[3], 2)
    add_if(lambda x: "JPEG" in x[3], 2)
    add_if(lambda x: "Linearized" in x[3], 2)
    add_if(lambda x: "Pattern" in x[3], 2)
    # Fill to exactly 25
    add_if(lambda x: x[2] < 300_000, 25 - len(chosen))
    chosen = chosen[:25]

    manifest = []
    zoom = 150.0 / 72.0
    mat = pymupdf.Matrix(zoom, zoom)

    for p, pages, sz, feats in chosen:
        dst = corpus_dir / p.name
        if not dst.exists():
            dst.write_bytes(p.read_bytes())
        # Render page 1 reference PNG at 150 DPI via MuPDF
        stem = p.stem
        ref_png = ref_dir / f"{stem}_p1.png"
        if not ref_png.exists():
            doc = pymupdf.open(str(dst))
            page = doc[0]
            # Cap huge CAD sheets so reference PNG stays manageable while keeping aspect
            rect = page.rect
            page_zoom = zoom
            if max(rect.width, rect.height) * page_zoom > 4096:
                page_zoom = 4096.0 / max(rect.width, rect.height)
            pix = page.get_pixmap(matrix=pymupdf.Matrix(page_zoom, page_zoom), alpha=False)
            pix.save(str(ref_png))
            dpi_used = round(page_zoom * 72.0, 2)
            doc.close()
        else:
            dpi_used = 150.0
        manifest.append({
            "file": p.name,
            "pages": pages,
            "size": sz,
            "dpi": dpi_used,
            "features": sorted(feats),
            "ref_png": f"ref/{stem}_p1.png",
        })
        print(f"  CORPUS: {p.name:40s} pages={pages:3d} feats={sorted(feats)}")

    (corpus_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(manifest)} corpus entries + reference PNGs to {corpus_dir}")


if __name__ == "__main__":
    main()
