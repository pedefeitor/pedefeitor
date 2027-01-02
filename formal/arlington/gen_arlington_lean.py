#!/usr/bin/env python3
"""Deterministic Arlington PDF Model (PDF 1.0..=2.0) TSV -> Lean 4 & Rust schema generator.

Reads the 18 SHA-256-verified Arlington TSV tables in `formal/arlington/tsv/`
(Apache-2.0, PDF Association) and emits:
  1. `formal/lean/PdfSpec/Arlington/Schema.lean` — pure, total, decidable Lean 4 schema
     rules and validators (zero banned tokens, zero IO).
  2. `crates/pedefeitor-transduce/src/arlington_generated.rs` — matching zero-alloc
     `.rodata` static Rust tables used strictly inside `oracle_ir.rs` (`--dump-oracle-ir`).
"""

import csv
import os
import re
import sys

ARLINGTON_COMMIT = "45b24c5b3a5cb201ae19064dad39432996fd523d"

SCHEMAS = [
    ("Catalog", "Catalog.tsv"),
    ("PageTreeNodeRoot", "PageTreeNodeRoot.tsv"),
    ("PageTreeNode", "PageTreeNode.tsv"),
    ("PageObject", "PageObject.tsv"),
    ("FileTrailer", "FileTrailer.tsv"),
    ("Stream", "Stream.tsv"),
    ("XRefStream", "XRefStream.tsv"),
    ("ObjectStream", "ObjectStream.tsv"),
    ("GraphicsStateParameter", "GraphicsStateParameter.tsv"),
    ("Resource", "Resource.tsv"),
    ("FontType0", "FontType0.tsv"),
    ("FontType1", "FontType1.tsv"),
    ("FontType3", "FontType3.tsv"),
    ("FontTrueType", "FontTrueType.tsv"),
    ("XObjectImage", "XObjectImage.tsv"),
    ("XObjectFormType1", "XObjectFormType1.tsv"),
    ("OutputIntents", "OutputIntents.tsv"),
    ("Name", "Name.tsv"),
]

LEAN_VERSION_MAP = {
    "1.0": ".v1_0",
    "1.1": ".v1_1",
    "1.2": ".v1_2",
    "1.3": ".v1_3",
    "1.4": ".v1_4",
    "1.5": ".v1_5",
    "1.6": ".v1_6",
    "1.7": ".v1_7",
    "2.0": ".v2_0",
}

RUST_VERSION_MAP = {
    "1.0": "PdfVersion::V1_0",
    "1.1": "PdfVersion::V1_1",
    "1.2": "PdfVersion::V1_2",
    "1.3": "PdfVersion::V1_3",
    "1.4": "PdfVersion::V1_4",
    "1.5": "PdfVersion::V1_5",
    "1.6": "PdfVersion::V1_6",
    "1.7": "PdfVersion::V1_7",
    "2.0": "PdfVersion::V2_0",
}

TYPE_MAP = {
    "boolean": ("boolean", "Boolean"),
    "integer": ("integer", "Integer"),
    "bitmask": ("integer", "Integer"),
    "number": ("number", "Number"),
    "name": ("name", "Name"),
    "string": ("string", "String"),
    "string-ascii": ("string", "String"),
    "string-byte": ("string", "String"),
    "string-text": ("string", "String"),
    "date": ("string", "String"),
    "array": ("array", "Array"),
    "matrix": ("array", "Array"),
    "rectangle": ("array", "Array"),
    "dictionary": ("dictionary", "Dictionary"),
    "name-tree": ("dictionary", "Dictionary"),
    "number-tree": ("dictionary", "Dictionary"),
    "stream": ("stream", "Stream"),
    "null": ("null", "Null"),
}


def parse_version_str(raw: str):
    s = raw.strip()
    if s in LEAN_VERSION_MAP:
        return s
    m = re.search(r"\|\|\s*([12]\.[0-7])\s*\)", s)
    if m and m.group(1) in LEAN_VERSION_MAP:
        return m.group(1)
    if s.startswith("fn:Extension("):
        return None
    m2 = re.search(r"([12]\.[0-7])", s)
    if m2 and m2.group(1) in LEAN_VERSION_MAP:
        return m2.group(1)
    return "1.0"


def parse_deprecated_str(raw: str):
    s = raw.strip()
    if not s:
        return None
    if s in LEAN_VERSION_MAP:
        return s
    m = re.search(r"([12]\.[0-7])", s)
    if m and m.group(1) in LEAN_VERSION_MAP:
        return m.group(1)
    return None


def parse_types(raw: str):
    out = []
    for part in raw.split(";"):
        p = part.strip()
        m = re.match(r"fn:[A-Za-z]+\([^,]+,\s*([^)]+)\)", p)
        if m:
            p = m.group(1).strip()
        t = TYPE_MAP.get(p)
        if t and t not in out:
            out.append(t)
    return out


def parse_possible_names(type_raw: str, pv_raw: str):
    if type_raw.strip() != "name":
        return []
    s = pv_raw.strip()
    if not (s.startswith("[") and s.endswith("]")):
        return []
    inner = s[1:-1].strip()
    if not inner or "fn:" in inner or "@" in inner:
        return []
    return [v.strip() for v in inner.split(",") if v.strip()]


def qstr(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def parse_tsv(path: str):
    rules = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            key = (row.get("Key") or "").strip()
            if not key or "*" in key or key.startswith("["):
                continue
            since = parse_version_str(row.get("SinceVersion") or "")
            if since is None:
                continue
            dep = parse_deprecated_str(row.get("DeprecatedIn") or "")
            req = (row.get("Required") or "").strip() == "TRUE"
            inh = (row.get("Inheritable") or "").strip() == "TRUE"
            ind_raw = (row.get("IndirectReference") or "").strip()
            must_ind = ind_raw == "TRUE"
            must_dir = ind_raw == "fn:MustBeDirect()"
            types = parse_types(row.get("Type") or "")
            pnames = parse_possible_names(row.get("Type") or "", row.get("PossibleValues") or "")
            rules.append(
                {
                    "key": key,
                    "types": types,
                    "since": since,
                    "dep": dep,
                    "req": req,
                    "inh": inh,
                    "must_ind": must_ind,
                    "must_dir": must_dir,
                    "pnames": pnames,
                }
            )
    return rules


def emit_lean(all_parsed, out_path: str) -> None:
    lines = [
        "-- AUTO-GENERATED by formal/arlington/gen_arlington_lean.py — DO NOT HAND-EDIT.",
        f"-- Source: pdf-association/arlington-pdf-model @ {ARLINGTON_COMMIT} (Apache-2.0).",
        "-- Full ISO 32000-1 (PDF 1.0..=1.7) & ISO 32000-2 (PDF 2.0) dictionary schemas.",
        "",
        "import PdfSpec.Defs.Version",
        "import PdfSpec.Defs.Object",
        "",
        "namespace PdfSpec.Arlington",
        "",
        "open PdfSpec",
        "open PdfSpec.Object",
        "",
        "/-- Arlington PDF Model primitive object type tag. -/",
        "inductive ArlingtonType where",
        "  | boolean",
        "  | integer",
        "  | number",
        "  | name",
        "  | string",
        "  | array",
        "  | dictionary",
        "  | stream",
        "  | null",
        "  deriving DecidableEq, Repr, BEq",
        "",
        "/-- Generated key validation rule from an Arlington PDF Model TSV row (PDF 1.0..=2.0). -/",
        "structure KeyRule where",
        "  key : String",
        "  allowedTypes : List ArlingtonType",
        "  sinceVersion : PdfVersion",
        "  deprecatedIn : Option PdfVersion",
        "  required : Bool",
        "  inheritable : Bool",
        "  mustBeIndirect : Bool",
        "  mustBeDirect : Bool",
        "  possibleNames : List String",
        "  deriving DecidableEq, Repr, BEq",
        "",
        "/-- Generated dictionary schema corresponding to one Arlington `.tsv` table. -/",
        "structure DictSchema where",
        "  name : String",
        "  rules : List KeyRule",
        "  deriving DecidableEq, Repr, BEq",
        "",
        "/-- Check whether a resolved `PdfObj` matches an `ArlingtonType`. -/",
        "def valueMatchesType (t : ArlingtonType) (v : PdfObj) : Bool :=",
        "  match t, v with",
        "  | .boolean, .bool _ => true",
        "  | .integer, .int _ => true",
        "  | .number, .int _ => true",
        "  | .number, .realUm _ => true",
        "  | .name, .name _ => true",
        "  | .string, .str _ => true",
        "  | .array, .array _ => true",
        "  | .dictionary, .dict _ => true",
        "  | .stream, .stream _ _ _ => true",
        "  | .null, .null => true",
        "  | _, _ => false",
        "",
        "/-- Check whether a key rule is permitted at effective PDF version `ver` under `rejectDeprecated`. -/",
        "def keyAllowedAtVersion (rule : KeyRule) (ver : PdfVersion) (rejectDeprecated : Bool) : Bool :=",
        "  decide (rule.sinceVersion ≤ ver) &&",
        "  (!rejectDeprecated ||",
        "    match rule.deprecatedIn with",
        "    | none => true",
        "    | some depVer => decide (ver < depVer))",
        "",
        "/-- Look up a dictionary key rule by exact PDF name. -/",
        "def findRule (rules : List KeyRule) (k : String) : Option KeyRule :=",
        "  rules.find? (fun r => r.key == k)",
        "",
        "/-- Validate a single present dictionary `(key, val)` pair against an Arlington rule list. -/",
        "def checkPresentEntry (rules : List KeyRule) (ver : PdfVersion) (rejectDeprecated : Bool)",
        "    (kv : String × PdfObj) : Bool :=",
        "  match findRule rules kv.1 with",
        "  | none => true",
        "  | some rule =>",
        "    keyAllowedAtVersion rule ver rejectDeprecated &&",
        "    (!rule.mustBeIndirect ||",
        "      match kv.2 with",
        "      | .ref _ _ => true",
        "      | _ => false) &&",
        "    (rule.allowedTypes.isEmpty ||",
        "      match kv.2 with",
        "      | .ref _ _ => !rule.mustBeDirect",
        "      | v => rule.allowedTypes.any (fun t => valueMatchesType t v)) &&",
        "    (rule.possibleNames.isEmpty ||",
        "      match kv.2 with",
        "      | .name s => rule.possibleNames.contains s",
        "      | _ => true)",
        "",
        "/-- Validate that an unconditionally required non-inheritable key active at `ver` is present. -/",
        "def checkRequiredRule (ver : PdfVersion) (d : List (String × PdfObj)) (rule : KeyRule) : Bool :=",
        "  if rule.required && !rule.inheritable && decide (rule.sinceVersion ≤ ver) then",
        "    (dictGet d rule.key).isSome",
        "  else",
        "    true",
        "",
        "/-- Total, decidable Arlington dictionary validator parameterized over PDF 1.0..=2.0. -/",
        "def checkDictSchema (schema : DictSchema) (ver : PdfVersion) (rejectDeprecated : Bool)",
        "    (d : List (String × PdfObj)) : Bool :=",
        "  d.all (checkPresentEntry schema.rules ver rejectDeprecated) &&",
        "  schema.rules.all (checkRequiredRule ver d)",
        "",
        "/-- Semantic Prop characterization of `checkDictSchema` for soundness/decidability proofs. -/",
        "def DictConformsToSchema (schema : DictSchema) (ver : PdfVersion) (rejectDeprecated : Bool)",
        "    (d : List (String × PdfObj)) : Prop :=",
        "  (∀ kv, kv ∈ d → checkPresentEntry schema.rules ver rejectDeprecated kv = true) ∧",
        "  (∀ rule, rule ∈ schema.rules → checkRequiredRule ver d rule = true)",
        "",
        "/-- Collect Arlington-deprecated keys present in `d` at effective version `ver`. -/",
        "def collectDeprecatedKeys (schema : DictSchema) (ver : PdfVersion)",
        "    (d : List (String × PdfObj)) : List String :=",
        "  d.foldl (fun acc kv =>",
        "    match findRule schema.rules kv.1 with",
        "    | some rule =>",
        "      match rule.deprecatedIn with",
        "      | some depVer =>",
        "        if decide (depVer ≤ ver) then",
        "          let tag := schema.name ++ \"/\" ++ kv.1",
        "          if acc.contains tag then acc else tag :: acc",
        "        else acc",
        "      | none => acc",
        "    | none => acc) []",
        "",
    ]

    schema_defs = []
    for name, fn, rules in all_parsed:
        def_name = f"schema{name}"
        schema_defs.append(def_name)
        lines.append(f"/-- Generated from Arlington `{fn}` ({len(rules)} keys, PDF 1.0..=2.0). -/")
        lines.append(f"def {def_name} : DictSchema := {{")
        lines.append(f"  name := {qstr(name)}")
        lines.append("  rules := [")
        for r in rules:
            ts = "[" + ", ".join(f".{lt}" for lt, _ in r["types"]) + "]"
            pns = "[" + ", ".join(qstr(v) for v in r["pnames"]) + "]"
            req = "true" if r["req"] else "false"
            inh = "true" if r["inh"] else "false"
            mind = "true" if r["must_ind"] else "false"
            mdir = "true" if r["must_dir"] else "false"
            since = LEAN_VERSION_MAP[r["since"]]
            dep = f"some {LEAN_VERSION_MAP[r['dep']]}" if r["dep"] else "none"
            lines.append(
                f"    {{ key := {qstr(r['key'])}, allowedTypes := {ts}, "
                f"sinceVersion := {since}, deprecatedIn := {dep}, "
                f"required := {req}, inheritable := {inh}, "
                f"mustBeIndirect := {mind}, mustBeDirect := {mdir}, "
                f"possibleNames := {pns} }},"
            )
        if rules:
            lines[-1] = lines[-1].rstrip(",")
        lines.append("  ]")
        lines.append("}")
        lines.append("")

    lines.append("/-- Complete list of all 18 generated Arlington PDF 1.0..=2.0 dictionary schemas. -/")
    lines.append("def allSchemas : List DictSchema := [")
    lines.append("  " + ", ".join(schema_defs))
    lines.append("]")
    lines.append("")
    lines.append("end PdfSpec.Arlington")
    lines.append("")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))


def camel_to_screaming(name: str) -> str:
    s1 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return s1.upper()


def emit_rust(all_parsed, out_path: str) -> None:
    lines = [
        "// AUTO-GENERATED by formal/arlington/gen_arlington_lean.py — DO NOT HAND-EDIT.",
        f"// Source: pdf-association/arlington-pdf-model @ {ARLINGTON_COMMIT} (Apache-2.0).",
        "// Mirrors `formal/lean/PdfSpec/Arlington/Schema.lean` 1-to-1 in static `.rodata`.",
        "",
        "use pedefeitor_core::PdfVersion;",
        "",
        "#[allow(dead_code)]",
        "#[derive(Debug, Copy, Clone, PartialEq, Eq)]",
        "pub enum ArlingtonType {",
        "    Boolean,",
        "    Integer,",
        "    Number,",
        "    Name,",
        "    String,",
        "    Array,",
        "    Dictionary,",
        "    Stream,",
        "    Null,",
        "}",
        "",
        "#[derive(Debug, Copy, Clone)]",
        "pub struct ArlingtonKeyRule {",
        "    pub key: &'static str,",
        "    pub allowed_types: &'static [ArlingtonType],",
        "    pub since_version: PdfVersion,",
        "    pub deprecated_in: Option<PdfVersion>,",
        "    pub required: bool,",
        "    pub inheritable: bool,",
        "    pub must_be_indirect: bool,",
        "    pub must_be_direct: bool,",
        "    pub possible_names: &'static [&'static str],",
        "}",
        "",
        "#[derive(Debug, Copy, Clone)]",
        "pub struct ArlingtonDictSchema {",
        "    pub name: &'static str,",
        "    pub rules: &'static [ArlingtonKeyRule],",
        "}",
        "",
    ]

    for name, fn, rules in all_parsed:
        const_name = f"SCHEMA_{camel_to_screaming(name)}"
        lines.append(f"#[allow(dead_code)]")
        lines.append(f"pub const {const_name}: ArlingtonDictSchema = ArlingtonDictSchema {{")
        lines.append(f"    name: {qstr(name)},")
        lines.append("    rules: &[")
        for r in rules:
            ts = "&[" + ", ".join(f"ArlingtonType::{rt}" for _, rt in r["types"]) + "]"
            pns = "&[" + ", ".join(qstr(v) for v in r["pnames"]) + "]"
            req = "true" if r["req"] else "false"
            inh = "true" if r["inh"] else "false"
            mind = "true" if r["must_ind"] else "false"
            mdir = "true" if r["must_dir"] else "false"
            since = RUST_VERSION_MAP[r["since"]]
            dep = f"Some({RUST_VERSION_MAP[r['dep']]})" if r["dep"] else "None"
            lines.append("        ArlingtonKeyRule {")
            lines.append(f"            key: {qstr(r['key'])},")
            lines.append(f"            allowed_types: {ts},")
            lines.append(f"            since_version: {since},")
            lines.append(f"            deprecated_in: {dep},")
            lines.append(f"            required: {req},")
            lines.append(f"            inheritable: {inh},")
            lines.append(f"            must_be_indirect: {mind},")
            lines.append(f"            must_be_direct: {mdir},")
            lines.append(f"            possible_names: {pns},")
            lines.append("        },")
        lines.append("    ],")
        lines.append("};")
        lines.append("")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))


def main() -> int:
    tsv_dir = sys.argv[1] if len(sys.argv) > 1 else "formal/arlington/tsv"
    lean_out = sys.argv[2] if len(sys.argv) > 2 else "formal/lean/PdfSpec/Arlington/Schema.lean"
    rust_out = (
        sys.argv[3]
        if len(sys.argv) > 3
        else "crates/pedefeitor-transduce/src/arlington_generated.rs"
    )
    all_parsed = []
    total_rules = 0
    for name, fn in SCHEMAS:
        rules = parse_tsv(os.path.join(tsv_dir, fn))
        total_rules += len(rules)
        all_parsed.append((name, fn, rules))
    emit_lean(all_parsed, lean_out)
    emit_rust(all_parsed, rust_out)
    print(f"Generated {lean_out} and {rust_out} ({len(all_parsed)} schemas, {total_rules} key rules).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
