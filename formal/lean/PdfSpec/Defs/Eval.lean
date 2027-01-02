import PdfSpec.Defs.Version
import PdfSpec.Defs.MicroUnits
import PdfSpec.Defs.TextString
import PdfSpec.Defs.Flate
import PdfSpec.Defs.Brotli
import PdfSpec.Defs.Object
import PdfSpec.Defs.Xref
import PdfSpec.Defs.Trees
import PdfSpec.Defs.ContentStream
import PdfSpec.Defs.OracleIr
import PdfSpec.Arlington.Schema

namespace PdfSpec.Eval

open PdfSpec
open PdfSpec.MicroUnits
open PdfSpec.Object
open PdfSpec.Xref
open PdfSpec.Trees
open PdfSpec.ContentStream
open PdfSpec.Arlington
open PdfSpec.OracleIr

private def requireVer (eff minVer : PdfVersion) : Except ErrorCategory Unit :=
  if eff < minVer then .error .versionViolation else .ok ()

private def addDeprecated (eff : PdfVersion) (cfg : OracleConfig)
    (deps : List String) (tag : String) : Except ErrorCategory (List String) :=
  if PdfVersion.v2_0 ≤ eff then
    if cfg.rejectDeprecated20 then .error .arlingtonSchemaViolation
    else .ok (if deps.contains tag then deps else tag :: deps)
  else .ok deps

private def checkArlingtonAndCollect (schema : DictSchema) (eff : PdfVersion)
    (cfg : OracleConfig) (d : List (String × PdfObj)) (deps : List String) :
    Except ErrorCategory (List String) := do
  let rejectDep := cfg.rejectDeprecated20 && decide (PdfVersion.v2_0 ≤ eff)
  if !checkDictSchema schema eff rejectDep d then
    throw .arlingtonSchemaViolation
  if PdfVersion.v2_0 ≤ eff then
    let found := collectDeprecatedKeys schema eff d
    let mut out := deps
    for tag in found do
      if !out.contains tag then
        out := tag :: out
    return out
  else
    return deps

/-- Load an indirect object by `objId` (supporting both uncompressed objects and `/ObjStm`),
    with explicit recursion fuel and cycle protection. -/
private def loadObjectFuel (buf : ByteArray) (ver : PdfVersion) (xref : XrefState)
    (fuel : Nat) (visitedObjStm : List Nat) (objId : Nat) : Except ErrorCategory PdfObj :=
  match fuel with
  | 0 => .error .resourceLimitExceeded
  | fuel' + 1 =>
    match lookupRevisionsNewestFirst xref.revisionsNewestFirst objId with
    | none => .error .syntaxError
    | some (.free _ _) => .ok .null
    | some (.uncompressed off gen) =>
      parseIndirectAt buf objId gen off fun lenObj =>
        match lenObj with
        | .int n => if n ≥ 0 then .ok n.toNat else .error .streamBounds
        | .ref lid _ =>
          if lid == objId then .error .indirectRefCycle
          else
            match loadObjectFuel buf ver xref fuel' visitedObjStm lid with
            | .ok (.int n) => if n ≥ 0 then .ok n.toNat else .error .streamBounds
            | .ok _ => .error .streamBounds
            | .error e => .error e
        | _ => .error .streamBounds
    | some (.objStm stmId idxHint) =>
      if visitedObjStm.contains stmId then .error .indirectRefCycle
      else
        match loadObjectFuel buf ver xref fuel' (stmId :: visitedObjStm) stmId with
        | .error e => .error e
        | .ok (.stream d sOff sLen) =>
          do
            let nVal ← match dictGet d "N" with
              | some (.int n) => if n ≥ 0 then .ok n.toNat else .error .syntaxError
              | _ => .error .syntaxError
            let firstVal ← match dictGet d "First" with
              | some (.int n) => if n ≥ 0 then .ok n.toNat else .error .syntaxError
              | _ => .error .syntaxError
            let rawSlice := buf.extract sOff (sOff + sLen)
            let decoded ← decodeSyntaxContainerStream ver d rawSlice (4 * 1024 * 1024)
            if firstVal > decoded.size then throw .syntaxError
            let hdrSlice := decoded.extract 0 firstVal
            let rec readPairs (p : Nat) (rem : Nat) (acc : List (Nat × Nat)) :
                List (Nat × Nat) :=
              match rem with
              | 0 => acc.reverse
              | rem' + 1 =>
                let (w1, p1) := readWord hdrSlice p
                let (w2, p2) := readWord hdrSlice p1
                match parseIntStrict w1, parseIntStrict w2 with
                | some oid, some roff =>
                  if oid ≥ 0 && roff ≥ 0 then
                    readPairs p2 rem' ((oid.toNat, roff.toNat) :: acc)
                  else acc.reverse
                | _, _ => acc.reverse
            let pairs := readPairs 0 nVal []
            let relOffOpt :=
              match pairs[idxHint]? with
              | some (oid, roff) => if oid == objId then some roff else none
              | none => none
            let relOff ← match relOffOpt.orElse (fun _ =>
                (pairs.find? (fun p => p.1 == objId)).map Prod.snd) with
              | some r => .ok r
              | none => .error .syntaxError
            let absPos := firstVal + relOff
            if absPos ≥ decoded.size then throw .syntaxError
            let (obj, _) ← parseValueFuel decoded absPos 2048
            return obj
        | .ok _ => .error .syntaxError

private def resolveObj (buf : ByteArray) (ver : PdfVersion) (xref : XrefState)
    (obj : PdfObj) : Except ErrorCategory PdfObj :=
  resolveIndirectBounded (loadObjectFuel buf ver xref 16 []) 32 [] obj

private def dictGetResolved (buf : ByteArray) (ver : PdfVersion) (xref : XrefState)
    (d : List (String × PdfObj)) (k : String) : Except ErrorCategory (Option PdfObj) :=
  match dictGet d k with
  | none => .ok none
  | some v => (resolveObj buf ver xref v).map some

private def objToUm (v : PdfObj) : Except ErrorCategory Int :=
  match v with
  | .int n => .ok (n * 1000000)
  | .realUm um => .ok um
  | _ => .error .arlingtonSchemaViolation

private def extractBoxUm (buf : ByteArray) (ver : PdfVersion) (xref : XrefState)
    (d : List (String × PdfObj)) (k : String) :
    Except ErrorCategory (Option (Int × Int × Int × Int)) := do
  match ← dictGetResolved buf ver xref d k with
  | none => return none
  | some (.array [v0, v1, v2, v3]) =>
    let u0 ← objToUm (← resolveObj buf ver xref v0)
    let u1 ← objToUm (← resolveObj buf ver xref v1)
    let u2 ← objToUm (← resolveObj buf ver xref v2)
    let u3 ← objToUm (← resolveObj buf ver xref v3)
    return some (u0, u1, u2, u3)
  | some _ => throw .arlingtonSchemaViolation

/-- Validate Name Tree (`/Catalog /Names /Dests`) strictly (§7.9.5). -/
private def validateNameTreeFuel (buf : ByteArray) (ver : PdfVersion) (xref : XrefState)
    (d : List (String × PdfObj)) (isRoot : Bool) (visited : List Nat) (fuel : Nat) :
    Except ErrorCategory (Option (List UInt8 × List UInt8)) :=
  match fuel with
  | 0 => .error .resourceLimitExceeded
  | fuel' + 1 => do
    let declLimits ←
      match ← dictGetResolved buf ver xref d "Limits" with
      | some (.array [v0, v1]) =>
        if isRoot then throw .arlingtonSchemaViolation
        let b0 ← match ← resolveObj buf ver xref v0 with | .str bs => .ok bs.toList | _ => .error .arlingtonSchemaViolation
        let b1 ← match ← resolveObj buf ver xref v1 with | .str bs => .ok bs.toList | _ => .error .arlingtonSchemaViolation
        if bytesLt b1 b0 then throw .arlingtonSchemaViolation
        pure (some (b0, b1))
      | some _ => throw .arlingtonSchemaViolation
      | none =>
        if !isRoot then throw .arlingtonSchemaViolation
        pure none
    let kidsOpt ← dictGetResolved buf ver xref d "Kids"
    let namesOpt ← dictGetResolved buf ver xref d "Names"
    let actualBounds ←
      match kidsOpt, namesOpt with
      | some (.array kids), none =>
        let mut prevMax : Option (List UInt8) := none
        let mut firstMin : Option (List UInt8) := none
        let mut lastMax : Option (List UInt8) := none
        for kr in kids do
          let kidId ← match kr with | .ref oid _ => .ok oid | _ => .error .arlingtonSchemaViolation
          if visited.contains kidId then throw .indirectRefCycle
          let kObj ← loadObjectFuel buf ver xref 16 [] kidId
          let kd ← match kObj with | .dict dd => .ok dd | _ => .error .arlingtonSchemaViolation
          let cb ← validateNameTreeFuel buf ver xref kd false (kidId :: visited) fuel'
          if let some (cmin, cmax) := cb then
            if let some pmax := prevMax then
              if bytesLe cmin pmax then throw .arlingtonSchemaViolation
            if firstMin.isNone then firstMin := some cmin
            prevMax := some cmax
            lastMax := some cmax
        pure (match firstMin, lastMax with | some a, some b => some (a, b) | _, _ => none)
      | none, some (.array items) =>
        if items.length % 2 != 0 then throw .arlingtonSchemaViolation
        let rec checkPairs (xs : List PdfObj) (prev : Option (List UInt8))
            (firstK : Option (List UInt8)) :
            Except ErrorCategory (Option (List UInt8 × List UInt8)) :=
          match xs with
          | [] => .ok (match firstK, prev with | some a, some b => some (a, b) | _, _ => none)
          | kObj :: _vObj :: rest => do
            let kb ← match ← resolveObj buf ver xref kObj with | .str bs => .ok bs.toList | _ => .error .arlingtonSchemaViolation
            if let some pk := prev then
              if bytesLe kb pk then throw .arlingtonSchemaViolation
            checkPairs rest (some kb) (firstK.orElse (fun _ => some kb))
          | _ => .error .arlingtonSchemaViolation
        checkPairs items none none
      | some _, some _ => throw .arlingtonSchemaViolation
      | none, none =>
        if !isRoot then throw .arlingtonSchemaViolation
        pure none
      | _, _ => throw .arlingtonSchemaViolation
    match declLimits, actualBounds with
    | some (dmin, dmax), some (amin, amax) =>
      if bytesLt amin dmin || bytesLt dmax amax then throw .arlingtonSchemaViolation
      return some (dmin, dmax)
    | some lim, none => return some lim
    | none, ab => return ab

/-- Validate Number Tree (`/Catalog /PageLabels`) strictly (§7.9.6). -/
private def validateNumberTreeFuel (buf : ByteArray) (ver : PdfVersion) (xref : XrefState)
    (d : List (String × PdfObj)) (isRoot : Bool) (visited : List Nat) (fuel : Nat) :
    Except ErrorCategory (Option (Int × Int)) :=
  match fuel with
  | 0 => .error .resourceLimitExceeded
  | fuel' + 1 => do
    let declLimits ←
      match ← dictGetResolved buf ver xref d "Limits" with
      | some (.array [v0, v1]) =>
        if isRoot then throw .arlingtonSchemaViolation
        let n0 ← match ← resolveObj buf ver xref v0 with | .int i => .ok i | _ => .error .arlingtonSchemaViolation
        let n1 ← match ← resolveObj buf ver xref v1 with | .int i => .ok i | _ => .error .arlingtonSchemaViolation
        if n0 > n1 then throw .arlingtonSchemaViolation
        pure (some (n0, n1))
      | some _ => throw .arlingtonSchemaViolation
      | none =>
        if !isRoot then throw .arlingtonSchemaViolation
        pure none
    let kidsOpt ← dictGetResolved buf ver xref d "Kids"
    let numsOpt ← dictGetResolved buf ver xref d "Nums"
    let actualBounds ←
      match kidsOpt, numsOpt with
      | some (.array kids), none =>
        let mut prevMax : Option Int := none
        let mut firstMin : Option Int := none
        let mut lastMax : Option Int := none
        for kr in kids do
          let kidId ← match kr with | .ref oid _ => .ok oid | _ => .error .arlingtonSchemaViolation
          if visited.contains kidId then throw .indirectRefCycle
          let kObj ← loadObjectFuel buf ver xref 16 [] kidId
          let kd ← match kObj with | .dict dd => .ok dd | _ => .error .arlingtonSchemaViolation
          let cb ← validateNumberTreeFuel buf ver xref kd false (kidId :: visited) fuel'
          if let some (cmin, cmax) := cb then
            if let some pmax := prevMax then
              if cmin ≤ pmax then throw .arlingtonSchemaViolation
            if firstMin.isNone then firstMin := some cmin
            prevMax := some cmax
            lastMax := some cmax
        pure (match firstMin, lastMax with | some a, some b => some (a, b) | _, _ => none)
      | none, some (.array items) =>
        if items.length % 2 != 0 then throw .arlingtonSchemaViolation
        let rec checkPairs (xs : List PdfObj) (prev : Option Int) (firstK : Option Int) :
            Except ErrorCategory (Option (Int × Int)) :=
          match xs with
          | [] => .ok (match firstK, prev with | some a, some b => some (a, b) | _, _ => none)
          | kObj :: _vObj :: rest => do
            let kn ← match ← resolveObj buf ver xref kObj with | .int i => .ok i | _ => .error .arlingtonSchemaViolation
            if let some pk := prev then
              if kn ≤ pk then throw .arlingtonSchemaViolation
            checkPairs rest (some kn) (firstK.orElse (fun _ => some kn))
          | _ => .error .arlingtonSchemaViolation
        checkPairs items none none
      | some _, some _ => throw .arlingtonSchemaViolation
      | none, none =>
        if !isRoot then throw .arlingtonSchemaViolation
        pure none
      | _, _ => throw .arlingtonSchemaViolation
    match declLimits, actualBounds with
    | some (dmin, dmax), some (amin, amax) =>
      if amin < dmin || amax > dmax then throw .arlingtonSchemaViolation
      return some (dmin, dmax)
    | some lim, none => return some lim
    | none, ab => return ab

private def extractExtGStates (buf : ByteArray) (ver : PdfVersion) (cfg : OracleConfig)
    (xref : XrefState) (resOpt : Option (List (String × PdfObj))) (deps : List String) :
    Except ErrorCategory (List String × List ExtGStateEntry) := do
  let some resDict := resOpt | return (deps, [])
  let some egVal ← dictGetResolved buf ver xref resDict "ExtGState" | return (deps, [])
  let egDict ← match egVal with | .dict d => .ok d | _ => .error .arlingtonSchemaViolation
  let mut curDeps := deps
  let mut out : List ExtGStateEntry := []
  for (nm, rawV) in egDict do
    let gsObj ← resolveObj buf ver xref rawV
    let gsDict ← match gsObj with | .dict d => .ok d | _ => .error .arlingtonSchemaViolation
    curDeps ← checkArlingtonAndCollect schemaGraphicsStateParameter ver cfg gsDict curDeps
    let bpcOpt ←
      match ← dictGetResolved buf ver xref gsDict "UseBlackPtComp" with
      | none => pure none
      | some (.name "ON") =>
        requireVer ver .v2_0
        pure (some .on)
      | some (.name "OFF") =>
        requireVer ver .v2_0
        pure (some .off)
      | some (.name "Default") =>
        requireVer ver .v2_0
        pure (some .defaultMode)
      | some _ => throw .arlingtonSchemaViolation
    let htRaw ←
      match ← dictGetResolved buf ver xref gsDict "HTO" with
      | some v => pure (some v)
      | none => dictGetResolved buf ver xref gsDict "HTOrigin"
    let htOpt ←
      match htRaw with
      | none => pure none
      | some (.array [vx, vy]) =>
        requireVer ver .v2_0
        let x ← objToUm (← resolveObj buf ver xref vx)
        let y ← objToUm (← resolveObj buf ver xref vy)
        pure (some (x, y))
      | some _ => throw .arlingtonSchemaViolation
    out := { name := nm, useBlackPtComp := bpcOpt, htOriginUm := htOpt } :: out
  return (curDeps, out.reverse)

private def collectContentsBytes (buf : ByteArray) (ver : PdfVersion) (xref : XrefState)
    (pageDict : List (String × PdfObj)) : Except ErrorCategory ByteArray := do
  let some cv ← dictGetResolved buf ver xref pageDict "Contents" | return ByteArray.empty
  let streams : List (List (String × PdfObj) × Nat × Nat) ←
    match cv with
    | .stream d off len => .ok [(d, off, len)]
    | .array items =>
      items.mapM fun item => do
        match ← resolveObj buf ver xref item with
        | .stream d off len => .ok (d, off, len)
        | _ => .error .arlingtonSchemaViolation
    | _ => .error .arlingtonSchemaViolation
  let mut combined := ByteArray.empty
  let mut first := true
  for (d, off, len) in streams do
    if !first then combined := combined.push 10
    first := false
    let raw := buf.extract off (off + len)
    let decoded ← decodeSyntaxContainerStream ver d raw (4 * 1024 * 1024)
    if combined.size + decoded.size > 8 * 1024 * 1024 then
      throw .resourceLimitExceeded
    combined := combined ++ decoded
  return combined

private def normRotate (r : Int) : Int :=
  let m := r % 360
  if m < 0 then m + 360 else m

private def walkStrictPagesFuel (buf : ByteArray) (ver : PdfVersion) (cfg : OracleConfig)
    (xref : XrefState) (nodeId nodeGen : Nat) (inh : InheritedPageAttrs)
    (visited : List Nat) (fuel : Nat) (deps : List String) (pagesAcc : List PageIr) :
    Except ErrorCategory (List String × List PageIr) :=
  match fuel with
  | 0 => .error .resourceLimitExceeded
  | fuel' + 1 => do
    if visited.contains nodeId then throw .indirectRefCycle
    let obj ← loadObjectFuel buf ver xref 16 [] nodeId
    let d ← match obj with | .dict dd => .ok dd | _ => .error .arlingtonSchemaViolation
    let media ← extractBoxUm buf ver xref d "MediaBox"
    let crop ← extractBoxUm buf ver xref d "CropBox"
    let rot ←
      match ← dictGetResolved buf ver xref d "Rotate" with
      | none => pure inh.rotateDeg
      | some (.int r) =>
        if r % 90 != 0 then throw .arlingtonSchemaViolation
        pure (normRotate r)
      | some _ => throw .arlingtonSchemaViolation
    let (deps1, resOpt) ←
      match ← dictGetResolved buf ver xref d "Resources" with
      | none => pure (deps, inh.resources)
      | some (.dict rd) =>
        let deps' ← checkArlingtonAndCollect schemaResource ver cfg rd deps
        pure (deps', some rd)
      | some _ => throw .arlingtonSchemaViolation
    let merged : InheritedPageAttrs :=
      { mediaBoxUm := media.orElse (fun _ => inh.mediaBoxUm)
        cropBoxUm := crop.orElse (fun _ => inh.cropBoxUm)
        rotateDeg := rot
        resources := resOpt }
    match ← dictGetResolved buf ver xref d "Type" with
    | some (.name "Pages") =>
      let pagesSchema := if visited.isEmpty then schemaPageTreeNodeRoot else schemaPageTreeNode
      let deps2 ← checkArlingtonAndCollect pagesSchema ver cfg d deps1
      match ← dictGetResolved buf ver xref d "Count" with
      | some (.int c) => if c < 0 then throw .arlingtonSchemaViolation
      | _ => throw .arlingtonSchemaViolation
      let kids ←
        match ← dictGetResolved buf ver xref d "Kids" with
        | some (.array ks) => pure ks
        | _ => throw .arlingtonSchemaViolation
      let mut curDeps := deps2
      let mut curPages := pagesAcc
      for k in kids do
        let (kidId, kidGen) ← match k with
          | .ref oid g => .ok (oid, g)
          | _ => .error .arlingtonSchemaViolation
        let (dNext, pNext) ← walkStrictPagesFuel buf ver cfg xref kidId kidGen merged
          (nodeId :: visited) fuel' curDeps curPages
        curDeps := dNext
        curPages := pNext
      return (curDeps, curPages)
    | some (.name "Page") =>
      let deps2 ← checkArlingtonAndCollect schemaPageObject ver cfg d deps1
      let some mb := merged.mediaBoxUm | throw .arlingtonSchemaViolation
      let cb := merged.cropBoxUm.getD mb
      if (dictGet d "OutputIntents").isSome then requireVer ver .v2_0
      if (dictGet d "AF").isSome then requireVer ver .v2_0
      let uu ←
        match ← dictGetResolved buf ver xref d "UserUnit" with
        | none => pure 1000000
        | some uv =>
          requireVer ver .v1_6
          let u ← objToUm uv
          if u ≤ 0 then throw .arlingtonSchemaViolation
          pure u
      let (deps3, extGs) ← extractExtGStates buf ver cfg xref merged.resources deps2
      let csBytes ← collectContentsBytes buf ver xref d
      let csOps ← parseContentStreamOps csBytes 100000
      let dispList ← runStreamFinal ver extGs 32 csOps
      let actualGen :=
        match lookupRevisionsNewestFirst xref.revisionsNewestFirst nodeId with
        | some (.uncompressed _ g) => g
        | _ => nodeGen
      let pageIr : PageIr :=
        { pageIndex := pagesAcc.length
          obj := nodeId
          gen := actualGen
          mediaBoxUm := mb
          cropBoxUm := cb
          userUnitUm := uu
          rotateDeg := merged.rotateDeg
          displayList := dispList }
      return (deps3, pagesAcc ++ [pageIr])
    | _ => throw .arlingtonSchemaViolation

/-- Top-level pure, total ISO 32000-1 & ISO 32000-2 executable Lean 4 Reference Oracle. -/
def evaluatePdf (cfg : OracleConfig) (buf : ByteArray) : OracleIrResult :=
  match run buf with
  | .ok doc => .ok doc
  | .error cat => .err cat
where
  run (buf : ByteArray) : Except ErrorCategory OracleIrOk := do
    if buf.size == 0 then throw .syntaxError
    if buf.size > 16 * 1024 * 1024 then throw .resourceLimitExceeded
    let some hdrVer := PdfVersion.parseHeaderStrict buf | throw .syntaxError
    match cfg.standard with
    | .force maxVer => if maxVer < hdrVer then throw .versionViolation
    | .auto => pure ()
    let sxref ← findStartxrefOffset buf
    let xrefOut := parseXrefChain buf hdrVer sxref
    let xref ← xrefOut.result
    let some (rootId, _rootGen) := xref.rootRef | throw .syntaxError
    let catObj ← loadObjectFuel buf hdrVer xref 16 [] rootId
    let catDict ← match catObj with | .dict d => .ok d | _ => .error .arlingtonSchemaViolation
    let catVerOpt ←
      match ← dictGetResolved buf hdrVer xref catDict "Version" with
      | none => pure none
      | some (.name s) =>
        match PdfVersion.ofStr? s with
        | some v => pure (some v)
        | none => throw .arlingtonSchemaViolation
      | some _ => throw .arlingtonSchemaViolation
    let effVer := PdfVersion.effective hdrVer catVerOpt
    match cfg.standard with
    | .force maxVer => if maxVer < effVer then throw .versionViolation
    | .auto => pure ()
    let mut deps : List String := []
    if xref.hasHybridXrefStm then
      deps ← addDeprecated effVer cfg deps "Trailer/XRefStm"
    if xref.infoRef.isSome then
      deps ← addDeprecated effVer cfg deps "Trailer/Info"
    deps ← checkArlingtonAndCollect schemaCatalog effVer cfg catDict deps
    match ← dictGetResolved buf effVer xref catDict "Type" with
    | some (.name "Catalog") => pure ()
    | _ => throw .arlingtonSchemaViolation
    if (dictGet catDict "AF").isSome then requireVer effVer .v2_0
    if (dictGet catDict "DPartRoot").isSome then requireVer effVer .v2_0
    if (dictGet catDict "Namespaces").isSome then requireVer effVer .v2_0
    if let some nv ← dictGetResolved buf effVer xref catDict "Names" then
      let nd ← match nv with | .dict d => .ok d | _ => .error .arlingtonSchemaViolation
      if let some dv ← dictGetResolved buf effVer xref nd "Dests" then
        let dd ← match dv with | .dict d => .ok d | _ => .error .arlingtonSchemaViolation
        let _ ← validateNameTreeFuel buf effVer xref dd true [] 64
    if let some plv ← dictGetResolved buf effVer xref catDict "PageLabels" then
      let pld ← match plv with | .dict d => .ok d | _ => .error .arlingtonSchemaViolation
      let _ ← validateNumberTreeFuel buf effVer xref pld true [] 64
    let (pagesId, pagesGen) ←
      match dictGet catDict "Pages" with
      | some (.ref oid g) => .ok (oid, g)
      | _ => .error .arlingtonSchemaViolation
    let (depsFinal, pages) ← walkStrictPagesFuel buf effVer cfg xref pagesId pagesGen {} [] 64 deps []
    let sortedDeps := depsFinal.mergeSort (fun a b => a ≤ b)
    return {
      effectivePdfVersion := effVer
      deprecatedKeysPresent := sortedDeps
      activeXref := activeXrefIr xref
      pages := pages
    }

end PdfSpec.Eval
