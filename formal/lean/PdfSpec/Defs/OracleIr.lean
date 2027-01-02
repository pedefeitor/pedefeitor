import PdfSpec.Defs.Version
import PdfSpec.Defs.MicroUnits

namespace PdfSpec.OracleIr

open PdfSpec.MicroUnits

inductive ErrorCategory where
  | xrefCycle
  | indirectRefCycle
  | syntaxError
  | streamBounds
  | unbalancedGraphicsStack
  | illegalAutomatonTransition
  | arlingtonSchemaViolation
  | versionViolation
  | resourceLimitExceeded
  deriving DecidableEq, Repr, BEq

def ErrorCategory.toStr : ErrorCategory → String
  | .xrefCycle => "XrefCycle"
  | .indirectRefCycle => "IndirectRefCycle"
  | .syntaxError => "SyntaxError"
  | .streamBounds => "StreamBounds"
  | .unbalancedGraphicsStack => "UnbalancedGraphicsStack"
  | .illegalAutomatonTransition => "IllegalAutomatonTransition"
  | .arlingtonSchemaViolation => "ArlingtonSchemaViolation"
  | .versionViolation => "VersionViolation"
  | .resourceLimitExceeded => "ResourceLimitExceeded"

inductive XrefStorageIr where
  | uncompressed (offset : Nat)
  | objStm (stmObj : Nat) (index : Nat)
  deriving DecidableEq, Repr, BEq

structure XrefEntryIr where
  obj : Nat
  gen : Nat
  storage : XrefStorageIr
  deriving DecidableEq, Repr, BEq

inductive BlackPtCompMode where
  | defaultMode
  | off
  | on
  deriving DecidableEq, Repr, BEq

def BlackPtCompMode.toStr : BlackPtCompMode → String
  | .defaultMode => "Default"
  | .off => "OFF"
  | .on => "ON"

inductive DisplayOpIr where
  | saveState (depthAfter : Nat)
  | restoreState (depthAfter : Nat)
  | concatMatrix (ctm : AffineUm)
  | setBlackPtComp (mode : BlackPtCompMode)
  | setHtOrigin (xUm yUm : Int)
  | moveTo (xUm yUm : Int)
  | lineTo (xUm yUm : Int)
  | cubicTo (x1 y1 x2 y2 x3 y3 : Int)
  | closePath
  | rectPath (x y w h : Int)
  | clipNonZero
  | clipEvenOdd
  | endPathNoOp
  | stroke
  | closeAndStroke
  | fillNonZero
  | fillEvenOdd
  | fillAndStrokeNonZero
  | fillAndStrokeEvenOdd
  | beginText
  | endText
  deriving DecidableEq, Repr, BEq

structure PageIr where
  pageIndex : Nat
  obj : Nat
  gen : Nat
  mediaBoxUm : Int × Int × Int × Int
  cropBoxUm : Int × Int × Int × Int
  userUnitUm : Int
  rotateDeg : Int
  displayList : List DisplayOpIr
  deriving DecidableEq, Repr, BEq

structure OracleIrOk where
  effectivePdfVersion : PdfVersion
  deprecatedKeysPresent : List String
  activeXref : List XrefEntryIr
  pages : List PageIr
  deriving DecidableEq, Repr, BEq

inductive OracleIrResult where
  | ok (doc : OracleIrOk)
  | err (cat : ErrorCategory)
  deriving DecidableEq, Repr, BEq

private def hexDigit (n : Nat) : Char :=
  if n < 10 then Char.ofNat (48 + n) else Char.ofNat (87 + n)

private def escapeJsonChar (c : Char) : String :=
  match c with
  | '"' => "\\\""
  | '\\' => "\\\\"
  | '\n' => "\\n"
  | '\r' => "\\r"
  | '\t' => "\\t"
  | _ =>
    let n := c.toNat
    if n < 32 then
      String.ofList ['\\', 'u', '0', '0', hexDigit (n / 16), hexDigit (n % 16)]
    else
      String.singleton c

def jsonString (s : String) : String :=
  "\"" ++ (s.toList.foldl (fun acc c => acc ++ escapeJsonChar c) "") ++ "\""

private def joinComma (xs : List String) : String :=
  String.intercalate "," xs

private def renderInt (x : Int) : String :=
  if x == 0 then "0" else toString x

private def renderXrefStorage (s : XrefStorageIr) : String :=
  match s with
  | .uncompressed off =>
    "{\"kind\":\"uncompressed\",\"offset\":" ++ toString off ++ "}"
  | .objStm stm idx =>
    "{\"kind\":\"objstm\",\"stm_obj\":" ++ toString stm ++ ",\"index\":" ++ toString idx ++ "}"

private def renderXrefEntry (e : XrefEntryIr) : String :=
  "{\"obj\":" ++ toString e.obj ++ ",\"gen\":" ++ toString e.gen ++
    ",\"storage\":" ++ renderXrefStorage e.storage ++ "}"

private def renderDisplayOp (op : DisplayOpIr) : String :=
  match op with
  | .saveState d =>
    "{\"op\":\"SaveState\",\"depth_after\":" ++ toString d ++ "}"
  | .restoreState d =>
    "{\"op\":\"RestoreState\",\"depth_after\":" ++ toString d ++ "}"
  | .concatMatrix m =>
    "{\"op\":\"ConcatMatrix\",\"ctm_um\":[" ++
      joinComma [renderInt m.a, renderInt m.b, renderInt m.c, renderInt m.d, renderInt m.e, renderInt m.f] ++ "]}"
  | .setBlackPtComp m =>
    "{\"op\":\"SetBlackPtComp\",\"mode\":" ++ jsonString m.toStr ++ "}"
  | .setHtOrigin x y =>
    "{\"op\":\"SetHtOrigin\",\"xy_um\":[" ++ renderInt x ++ "," ++ renderInt y ++ "]}"
  | .moveTo x y =>
    "{\"op\":\"MoveTo\",\"xy_um\":[" ++ renderInt x ++ "," ++ renderInt y ++ "]}"
  | .lineTo x y =>
    "{\"op\":\"LineTo\",\"xy_um\":[" ++ renderInt x ++ "," ++ renderInt y ++ "]}"
  | .cubicTo x1 y1 x2 y2 x3 y3 =>
    "{\"op\":\"CubicTo\",\"pts_um\":[" ++
      joinComma [renderInt x1, renderInt y1, renderInt x2, renderInt y2, renderInt x3, renderInt y3] ++ "]}"
  | .closePath => "{\"op\":\"ClosePath\"}"
  | .rectPath x y w h =>
    "{\"op\":\"RectPath\",\"xywh_um\":[" ++
      joinComma [renderInt x, renderInt y, renderInt w, renderInt h] ++ "]}"
  | .clipNonZero => "{\"op\":\"ClipNonZero\"}"
  | .clipEvenOdd => "{\"op\":\"ClipEvenOdd\"}"
  | .endPathNoOp => "{\"op\":\"EndPathNoOp\"}"
  | .stroke => "{\"op\":\"Stroke\"}"
  | .closeAndStroke => "{\"op\":\"CloseAndStroke\"}"
  | .fillNonZero => "{\"op\":\"FillNonZero\"}"
  | .fillEvenOdd => "{\"op\":\"FillEvenOdd\"}"
  | .fillAndStrokeNonZero => "{\"op\":\"FillAndStrokeNonZero\"}"
  | .fillAndStrokeEvenOdd => "{\"op\":\"FillAndStrokeEvenOdd\"}"
  | .beginText => "{\"op\":\"BeginText\"}"
  | .endText => "{\"op\":\"EndText\"}"

private def renderBox (b : Int × Int × Int × Int) : String :=
  let (x0, y0, x1, y1) := b
  "[" ++ joinComma [renderInt x0, renderInt y0, renderInt x1, renderInt y1] ++ "]"

private def renderPage (p : PageIr) : String :=
  "{\"page_index\":" ++ toString p.pageIndex ++
    ",\"obj\":" ++ toString p.obj ++
    ",\"gen\":" ++ toString p.gen ++
    ",\"media_box_um\":" ++ renderBox p.mediaBoxUm ++
    ",\"crop_box_um\":" ++ renderBox p.cropBoxUm ++
    ",\"user_unit_um\":" ++ renderInt p.userUnitUm ++
    ",\"rotate_deg\":" ++ renderInt p.rotateDeg ++
    ",\"display_list\":[" ++ joinComma (p.displayList.map renderDisplayOp) ++ "]}"

/-- Canonical deterministic UTF-8 `oracle-ir/v1` JSON encoder. -/
def toJson (r : OracleIrResult) : String :=
  match r with
  | .err cat =>
    "{\"schema\":\"oracle-ir/v1\",\"status\":\"err\",\"category\":" ++ jsonString cat.toStr ++ "}"
  | .ok doc =>
    "{\"schema\":\"oracle-ir/v1\",\"status\":\"ok\",\"effective_pdf_version\":" ++
      jsonString doc.effectivePdfVersion.toStr ++
      ",\"deprecated_keys_present\":[" ++ joinComma (doc.deprecatedKeysPresent.map jsonString) ++ "]" ++
      ",\"active_xref\":[" ++ joinComma (doc.activeXref.map renderXrefEntry) ++ "]" ++
      ",\"pages\":[" ++ joinComma (doc.pages.map renderPage) ++ "]}"

end PdfSpec.OracleIr
