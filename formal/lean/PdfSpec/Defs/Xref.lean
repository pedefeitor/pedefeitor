import PdfSpec.Defs.Version
import PdfSpec.Defs.Object
import PdfSpec.Defs.Flate
import PdfSpec.Defs.Brotli
import PdfSpec.Defs.OracleIr

namespace PdfSpec.Xref

open PdfSpec
open PdfSpec.Object
open PdfSpec.Flate
open PdfSpec.OracleIr

/-- Exact 64-bit packed XRef word mirroring `pedefeitor-parse/src/xref.rs`:
    - Bits 63..62: Kind (`0` unset, `1` uncompressed, `2` in ObjStm, `3` explicit free)
    - Bits 61..16: 46-bit byte offset (up to 64 TiB — ISO 32000-2 64-bit offsets!) or ObjStm ObjId
    - Bits 15..0 : 16-bit generation or ObjStm index -/
def packXref64 (kind payload aux : Nat) : Nat :=
  let k := kind % 4
  let p := payload % (2 ^ 46)
  let a := aux % (2 ^ 16)
  k * (2 ^ 62) + p * (2 ^ 16) + a

def unpackXref64Kind (word : Nat) : Nat :=
  (word / (2 ^ 62)) % 4

def unpackXref64Payload (word : Nat) : Nat :=
  (word / (2 ^ 16)) % (2 ^ 46)

def unpackXref64Aux (word : Nat) : Nat :=
  word % (2 ^ 16)

/-- Semantic XRef table entry value (distinguishing explicit `free` from absent). -/
inductive XrefEntryVal where
  | free (nextObj : Nat) (gen : Nat)
  | uncompressed (offset : Nat) (gen : Nat)
  | objStm (stmObj : Nat) (index : Nat)
  deriving DecidableEq, Repr, BEq

abbrev XrefRevision := List (Nat × XrefEntryVal)

def lookupInRevision (rev : XrefRevision) (obj : Nat) : Option XrefEntryVal :=
  match rev.find? (fun p => p.1 == obj) with
  | some (_, v) => some v
  | none => none

/-- Look up `obj` across revisions ordered newest-first (`R_k :: ... :: R_0 :: []`).
    The first revision defining `obj` (including `.free`) shadows all older revisions. -/
def lookupRevisionsNewestFirst (revs : List XrefRevision) (obj : Nat) : Option XrefEntryVal :=
  match revs with
  | [] => none
  | r :: older =>
    match lookupInRevision r obj with
    | some e => some e
    | none => lookupRevisionsNewestFirst older obj

structure XrefState where
  revisionsNewestFirst : List XrefRevision := []
  rootRef : Option (Nat × Nat) := none
  infoRef : Option (Nat × Nat) := none
  hasHybridXrefStm : Bool := false
  deriving Repr

structure XrefChainOutcome where
  result : Except ErrorCategory XrefState
  steps : Nat
  deriving Repr

private def readBeNat (buf : ByteArray) (pos width : Nat) : Nat :=
  let rec go (i : Nat) (acc : Nat) : Nat :=
    match i with
    | 0 => acc
    | i' + 1 =>
      let idx := pos + (width - i)
      let b := if idx < buf.size then (buf.get! idx).toNat else 0
      go i' (acc * 256 + b)
  go width 0

private def parseClassicEntries (buf : ByteArray) (pos : Nat) (baseId count : Nat)
    (acc : XrefRevision) : Except ErrorCategory (XrefRevision × Nat) :=
  match count with
  | 0 => .ok (acc, pos)
  | count' + 1 =>
    let (offW, p1) := readWord buf pos
    let (genW, p2) := readWord buf p1
    let (flgW, p3) := readWord buf p2
    let flg := bytesToAscii flgW
    match parseIntStrict offW, parseIntStrict genW with
    | some offI, some genI =>
      if offI < 0 || genI < 0 || genI > 65535 then .error .syntaxError
      else if flg == "n" then
        if offI == 0 then .error .syntaxError
        else parseClassicEntries buf p3 (baseId + 1) count' ((baseId, .uncompressed offI.toNat genI.toNat) :: acc)
      else if flg == "f" then
        parseClassicEntries buf p3 (baseId + 1) count' ((baseId, .free offI.toNat genI.toNat) :: acc)
      else
        .error .syntaxError
    | _, _ => .error .syntaxError

private def parseClassicSubsections (buf : ByteArray) (pos : Nat) (fuel : Nat)
    (acc : XrefRevision) : Except ErrorCategory (XrefRevision × Nat) :=
  match fuel with
  | 0 => .error .resourceLimitExceeded
  | fuel' + 1 =>
    let p := skipWsAndComments buf pos
    if hasBytesAt buf p [116, 114, 97, 105, 108, 101, 114] then -- "trailer"
      .ok (acc.reverse, p)
    else
      let (w1, p1) := readWord buf p
      let (w2, p2) := readWord buf p1
      match parseIntStrict w1, parseIntStrict w2 with
      | some fI, some cI =>
        if fI < 0 || cI < 0 then .error .syntaxError
        else
          match parseClassicEntries buf p2 fI.toNat cI.toNat acc with
          | .error e => .error e
          | .ok (acc', p3) =>
            if p3 ≤ p && cI > 0 then .error .syntaxError
            else parseClassicSubsections buf p3 fuel' acc'
      | _, _ => .error .syntaxError

private def extractFilterNames (d : List (String × PdfObj)) : Except ErrorCategory (List String) :=
  match dictGet d "Filter" with
  | none => .ok []
  | some (.name s) => .ok [s]
  | some (.array xs) =>
    xs.mapM fun
      | .name s => .ok s
      | _ => .error .syntaxError
  | some _ => .error .syntaxError

/-- Validate strict syntax container filter allowlist (`/ObjStm` & `/XRef`). -/
def decodeSyntaxContainerStream (ver : PdfVersion) (d : List (String × PdfObj))
    (raw : ByteArray) (maxOut : Nat) : Except ErrorCategory ByteArray := do
  let filters ← extractFilterNames d
  let (pred, colors, bpc, cols) :=
    match dictGet d "DecodeParms" with
    | some (.dict pd) =>
      let getNat (k : String) (defv : Nat) : Nat :=
        match dictGet pd k with
        | some (.int n) => if n ≥ 1 then n.toNat else defv
        | _ => defv
      (getNat "Predictor" 1, getNat "Colors" 1, getNat "BitsPerComponent" 8, getNat "Columns" 1)
    | _ => (1, 1, 8, 1)
  let mut cur := raw
  for f in filters do
    if f == "FlateDecode" || f == "Fl" then
      let dec ← decodeZlib cur maxOut
      cur ← applyPredictor dec pred colors bpc cols maxOut
    else if f == "BrotliDecode" then
      if ver < .v2_0 then
        throw .versionViolation
      cur ← PdfSpec.Brotli.decodeBrotli cur maxOut
    else if f == "ASCIIHexDecode" || f == "AHx" then
      cur ← decodeAsciiHex cur maxOut
    else
      throw .syntaxError
  return cur

private def parseXrefStreamEntries (decoded : ByteArray) (w0 w1 w2 : Nat)
    (subs : List (Nat × Nat)) : Except ErrorCategory XrefRevision := do
  let entrySize := w0 + w1 + w2
  if entrySize == 0 then throw .syntaxError
  let mut pos := 0
  let mut acc : XrefRevision := []
  for (firstId, count) in subs do
    for i in [0:count] do
      if pos + entrySize > decoded.size then
        throw .streamBounds
      let f0 := if w0 == 0 then 1 else readBeNat decoded pos w0
      let f1 := readBeNat decoded (pos + w0) w1
      let f2 := readBeNat decoded (pos + w0 + w1) w2
      pos := pos + entrySize
      let oid := firstId + i
      if f0 == 0 then
        acc := (oid, .free f1 f2) :: acc
      else if f0 == 1 then
        if f1 == 0 then throw .syntaxError
        acc := (oid, .uncompressed f1 f2) :: acc
      else if f0 == 2 then
        acc := (oid, .objStm f1 f2) :: acc
      else
        throw .syntaxError
  return acc.reverse

private def applyTrailerMeta (d : List (String × PdfObj)) (st : XrefState) (isClassic : Bool) :
    XrefState × List Nat :=
  let rootRef :=
    match st.rootRef, dictGet d "Root" with
    | none, some (.ref o g) => some (o, g)
    | cur, _ => cur
  let infoRef :=
    match st.infoRef, dictGet d "Info" with
    | none, some (.ref o g) => some (o, g)
    | cur, _ => cur
  let hasHybrid := st.hasHybridXrefStm || (isClassic && (dictGet d "XRefStm").isSome)
  let nextPrev : List Nat :=
    match dictGet d "Prev" with
    | some (.int n) => if n ≥ 0 then [n.toNat] else []
    | _ => []
  let nextXstm : List Nat :=
    match dictGet d "XRefStm" with
    | some (.int n) => if n ≥ 0 then [n.toNat] else []
    | _ => []
  ({ st with rootRef := rootRef, infoRef := infoRef, hasHybridXrefStm := hasHybrid },
   nextXstm ++ nextPrev)

/-- Parse a single XRef section (classic `xref` + `trailer` OR PDF 1.5+ `/XRef` stream). -/
def parseXrefSectionAt (buf : ByteArray) (ver : PdfVersion) (offset : Nat) (st : XrefState) :
    Except ErrorCategory (XrefState × List Nat) :=
  if offset ≥ buf.size then .error .syntaxError
  else
    let p := skipWsAndComments buf offset
    if hasBytesAt buf p [120, 114, 101, 102] &&
       (p + 4 ≥ buf.size || isPdfSep (buf.get! (p + 4))) then
      do
        let (rev, pTrailer) ← parseClassicSubsections buf (p + 4) (buf.size + 1) []
        let (tw, pDict) := readWord buf pTrailer
        if bytesToAscii tw != "trailer" then throw .syntaxError
        let (tv, _) ← parseValueFuel buf pDict 1024
        match tv with
        | .dict td =>
          let st1 := { st with revisionsNewestFirst := st.revisionsNewestFirst ++ [rev] }
          .ok (applyTrailerMeta td st1 true)
        | _ => .error .syntaxError
    else
      do
        let (_idW, p1) := readWord buf p
        let (_genW, p2) := readWord buf p1
        let (kwW, p3) := readWord buf p2
        if bytesToAscii kwW != "obj" then throw .syntaxError
        let (dv, p4) ← parseValueFuel buf p3 1024
        let td ← match dv with | .dict d => .ok d | _ => .error .syntaxError
        let (sw, p5) := readWord buf p4
        if bytesToAscii sw != "stream" then throw .syntaxError
        let dataStart ← skipStreamEolStrict buf p5
        let len ← match dictGet td "Length" with
          | some (.int n) => if n ≥ 0 then .ok n.toNat else .error .streamBounds
          | _ => .error .streamBounds
        let (sOff, sLen) ← locateStreamEndStrict buf dataStart len
        let rawSlice := buf.extract sOff (sOff + sLen)
        let decoded ← decodeSyntaxContainerStream ver td rawSlice (4 * 1024 * 1024)
        let (w0, w1, w2) ← match dictGet td "W" with
          | some (.array [.int a, .int b, .int c]) =>
            if a ≥ 0 && b ≥ 0 && c ≥ 0 && a ≤ 8 && b ≤ 8 && c ≤ 8 then
              .ok (a.toNat, b.toNat, c.toNat)
            else .error .syntaxError
          | _ => .error .syntaxError
        let sizeVal ← match dictGet td "Size" with
          | some (.int n) => if n ≥ 0 then .ok n.toNat else .error .syntaxError
          | _ => .error .syntaxError
        let subs ← match dictGet td "Index" with
          | none => .ok [(0, sizeVal)]
          | some (.array xs) =>
            let rec pairs : List PdfObj → Except ErrorCategory (List (Nat × Nat))
              | [] => .ok []
              | .int a :: .int b :: rest =>
                if a ≥ 0 && b ≥ 0 then (pairs rest).map fun ps => (a.toNat, b.toNat) :: ps
                else .error .syntaxError
              | _ => .error .syntaxError
            pairs xs
          | some _ => .error .syntaxError
        let rev ← parseXrefStreamEntries decoded w0 w1 w2 subs
        let st1 := { st with revisionsNewestFirst := st.revisionsNewestFirst ++ [rev] }
        .ok (applyTrailerMeta td st1 false)

/-- Bounded `/Prev` + `/XRefStm` chain walker with explicit cycle detection (`visited`) and
    step counting (`steps ≤ fuel`). -/
def parseXrefChainBounded (buf : ByteArray) (ver : PdfVersion) (fuel : Nat)
    (pending : List Nat) (visited : List Nat) (st : XrefState) : XrefChainOutcome :=
  match fuel with
  | 0 =>
    match pending with
    | [] => { result := .ok st, steps := 0 }
    | _ :: _ => { result := .error .resourceLimitExceeded, steps := 0 }
  | fuel' + 1 =>
    match pending with
    | [] => { result := .ok st, steps := 0 }
    | off :: rest =>
      if visited.contains off then
        { result := .error .xrefCycle, steps := 1 }
      else
        match parseXrefSectionAt buf ver off st with
        | .error e => { result := .error e, steps := 1 }
        | .ok (st', newOffsets) =>
          let sub := parseXrefChainBounded buf ver fuel' (newOffsets ++ rest) (off :: visited) st'
          { result := sub.result, steps := sub.steps + 1 }

/-- Find last `startxref` offset in the trailing 4096 bytes of `buf`. -/
def findStartxrefOffset (buf : ByteArray) : Except ErrorCategory Nat :=
  let pat : List UInt8 := [115, 116, 97, 114, 116, 120, 114, 101, 102] -- "startxref"
  let minPos := if buf.size > 4096 then buf.size - 4096 else 0
  let rec rsearch : Nat → Option Nat
    | 0 => if 0 ≥ minPos && hasBytesAt buf 0 pat then some 0 else none
    | i' + 1 =>
      let i := i' + 1
      if i < minPos then none
      else if hasBytesAt buf i pat then some i
      else rsearch i'
  match rsearch buf.size with
  | none => .error .syntaxError
  | some p =>
    let (offW, _) := readWord buf (p + 9)
    match parseIntStrict offW with
    | some n => if n ≥ 0 then .ok n.toNat else .error .syntaxError
    | none => .error .syntaxError

/-- Top-level bounded XRef chain parser initialized with `fuel = buf.size + 1`. -/
def parseXrefChain (buf : ByteArray) (ver : PdfVersion) (startxref : Nat) : XrefChainOutcome :=
  parseXrefChainBounded buf ver (buf.size + 1) [startxref] [] {}

/-- Bounded indirect reference resolver with explicit `visited` cycle guard. -/
def resolveIndirectBounded (loadObj : Nat → Except ErrorCategory PdfObj)
    (fuel : Nat) (visited : List Nat) (obj : PdfObj) : Except ErrorCategory PdfObj :=
  match fuel with
  | 0 => .error .resourceLimitExceeded
  | fuel' + 1 =>
    match obj with
    | .ref id _gen =>
      if visited.contains id then
        .error .indirectRefCycle
      else
        match loadObj id with
        | .error e => .error e
        | .ok nextObj => resolveIndirectBounded loadObj fuel' (id :: visited) nextObj
    | other => .ok other

/-- Parse an indirect object `<id> <gen> obj <val> [stream ... endstream] endobj` strictly. -/
def parseIndirectAt (buf : ByteArray) (expectedId expectedGen offset : Nat)
    (resolveLen : PdfObj → Except ErrorCategory Nat) : Except ErrorCategory PdfObj := do
  if offset ≥ buf.size then throw .syntaxError
  let (idW, p1) := readWord buf offset
  let (genW, p2) := readWord buf p1
  let (kwW, p3) := readWord buf p2
  if bytesToAscii kwW != "obj" then throw .syntaxError
  match parseIntStrict idW, parseIntStrict genW with
  | some oid, some ogen =>
    if oid != (expectedId : Int) || ogen != (expectedGen : Int) then
      throw .syntaxError
  | _, _ => throw .syntaxError
  let (val, p4) ← parseValueFuel buf p3 2048
  match val with
  | .dict d =>
    let (nw, p5) := readWord buf p4
    if bytesToAscii nw == "stream" then
      let dataStart ← skipStreamEolStrict buf p5
      let lenObj ← match dictGet d "Length" with
        | some lv => .ok lv
        | none => .error .streamBounds
      let declLen ← resolveLen lenObj
      let (sOff, sLen) ← locateStreamEndStrict buf dataStart declLen
      .ok (.stream d sOff sLen)
    else
      .ok (.dict d)
  | other => .ok other

/-- Active (non-free) sorted `XrefEntryIr` list from `XrefState` for `oracle-ir/v1`. -/
def activeXrefIr (st : XrefState) : List XrefEntryIr :=
  let allIds := st.revisionsNewestFirst.foldl
    (fun acc rev => rev.foldl (fun a (oid, _) => if a.contains oid then a else oid :: a) acc) []
  let sortedIds := allIds.mergeSort (fun a b => a ≤ b)
  sortedIds.filterMap fun oid =>
    match lookupRevisionsNewestFirst st.revisionsNewestFirst oid with
    | some (.uncompressed off gen) =>
      some { obj := oid, gen := gen, storage := .uncompressed off }
    | some (.objStm stm idx) =>
      some { obj := oid, gen := 0, storage := .objStm stm idx }
    | _ => none

end PdfSpec.Xref
