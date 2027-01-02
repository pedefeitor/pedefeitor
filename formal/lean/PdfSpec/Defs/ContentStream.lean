import PdfSpec.Defs.Version
import PdfSpec.Defs.MicroUnits
import PdfSpec.Defs.Object
import PdfSpec.Defs.OracleIr

namespace PdfSpec.ContentStream

open PdfSpec
open PdfSpec.MicroUnits
open PdfSpec.Object
open PdfSpec.OracleIr

/-- ISO 32000-1 & ISO 32000-2 §8.2 Figure 9 content-stream state automaton. -/
inductive Fig9State where
  | pageDescription
  | pathObject
  | clippingPath
  | textObject
  deriving DecidableEq, Repr, BEq

/-- Scoped graphics state frame saved/restored by `q` / `Q` (ISO 32000-1 §8.4 & ISO 32000-2 §8.6.5.9). -/
structure GsFrame where
  ctmUm : AffineUm := AffineUm.identity
  clipDepth : Nat := 0
  useBlackPtComp : BlackPtCompMode := .defaultMode
  htOriginUm : Int × Int := (0, 0)
  deriving DecidableEq, Repr, BEq

/-- Resolved PDF 2.0 `/ExtGState` parameters referenced by `gs`. -/
structure ExtGStateEntry where
  name : String
  useBlackPtComp : Option BlackPtCompMode := none
  htOriginUm : Option (Int × Int) := none
  deriving DecidableEq, Repr, BEq

/-- Typed content-stream operand stack item. -/
inductive CsOperand where
  | numUm (v : Int)
  | name (s : String)
  | str
  | array
  | dict
  deriving DecidableEq, Repr, BEq

/-- Typed, decoded content-stream operator instruction for step semantics & proofs. -/
inductive CsOp where
  | q
  | Q
  | cm (m : AffineUm)
  | gs (name : String)
  | m (x y : Int)
  | l (x y : Int)
  | c (x1 y1 x2 y2 x3 y3 : Int)
  | vy
  | h
  | re (x y w h : Int)
  | W
  | WStar
  | n
  | S
  | s
  | f
  | fStar
  | B
  | BStar
  | b
  | bStar
  | BT
  | ET
  | bmc
  | emc
  | genGsOrColor
  | textState
  | textShow
  | pageOnly
  deriving DecidableEq, Repr, BEq

/-- Complete interpreter state for a content stream. -/
structure CsState where
  fig9 : Fig9State := .pageDescription
  gs : GsFrame := {}
  gsStack : List GsFrame := []
  bmcDepth : Nat := 0
  emittedRev : List DisplayOpIr := []
  deriving DecidableEq, Repr, BEq

/-- Legal Figure 9 state predicate for every single emitted `DisplayOpIr` transition. -/
def legalOpTransition (sBefore : Fig9State) (op : DisplayOpIr) (sAfter : Fig9State) : Prop :=
  match op with
  | .saveState _ | .restoreState _ | .concatMatrix _ =>
    sBefore = .pageDescription ∧ sAfter = .pageDescription
  | .setBlackPtComp _ | .setHtOrigin _ _ =>
    (sBefore = .pageDescription ∨ sBefore = .textObject) ∧ sAfter = sBefore
  | .moveTo _ _ | .rectPath _ _ _ _ =>
    (sBefore = .pageDescription ∨ sBefore = .pathObject) ∧ sAfter = .pathObject
  | .lineTo _ _ | .cubicTo _ _ _ _ _ _ | .closePath =>
    sBefore = .pathObject ∧ sAfter = .pathObject
  | .clipNonZero | .clipEvenOdd =>
    sBefore = .pathObject ∧ sAfter = .clippingPath
  | .endPathNoOp | .stroke | .closeAndStroke | .fillNonZero | .fillEvenOdd
  | .fillAndStrokeNonZero | .fillAndStrokeEvenOdd =>
    (sBefore = .pathObject ∨ sBefore = .clippingPath) ∧ sAfter = .pageDescription
  | .beginText =>
    sBefore = .pageDescription ∧ sAfter = .textObject
  | .endText =>
    sBefore = .textObject ∧ sAfter = .pageDescription

/-- A trace of `(stateBefore, emittedOp, stateAfter)` triples is legal iff every emitted op
    satisfies ISO 32000-1/2 Figure 9 transitions. -/
def traceLegal : List (Fig9State × DisplayOpIr × Fig9State) → Prop
  | [] => True
  | (sb, op, sa) :: rest => legalOpTransition sb op sa ∧ traceLegal rest

/-- A contiguous, unbroken chain of legal ISO 32000-1/2 Figure 9 transitions connecting
    `sStart` to `sEnd`. -/
def traceChain (sStart : Fig9State) : List (Fig9State × DisplayOpIr × Fig9State) → Fig9State → Prop
  | [], sEnd => sStart = sEnd
  | (sb, op, sa) :: rest, sEnd =>
    sStart = sb ∧ legalOpTransition sb op sa ∧ traceChain sa rest sEnd

/-- Relative `q`/`Q` graphics-stack balance predicate: starting from local nesting depth `d`,
    `ops` never pops below depth `0` and terminates at depth `0`. -/
def qsBalanced : List CsOp → Nat → Prop
  | [], d => d = 0
  | .q :: rest, d => qsBalanced rest (d + 1)
  | .Q :: _, 0 => False
  | .Q :: rest, d' + 1 => qsBalanced rest d'
  | _ :: rest, d => qsBalanced rest d

/-- Single-step content-stream operator semantics (pure, total, proof-friendly). -/
def stepOp (ver : PdfVersion) (extGs : List ExtGStateEntry) (maxDepth : Nat)
    (st : CsState) (op : CsOp) : Except ErrorCategory CsState :=
  match op with
  | .q =>
    if st.fig9 != .pageDescription then .error .illegalAutomatonTransition
    else if st.gsStack.length ≥ maxDepth then .error .resourceLimitExceeded
    else
      let stk' := st.gs :: st.gsStack
      .ok { st with gsStack := stk', emittedRev := .saveState stk'.length :: st.emittedRev }
  | .Q =>
    if st.fig9 != .pageDescription then .error .illegalAutomatonTransition
    else
      match st.gsStack with
      | [] => .error .unbalancedGraphicsStack
      | prev :: rest =>
        .ok { st with gs := prev, gsStack := rest, emittedRev := .restoreState rest.length :: st.emittedRev }
  | .cm m =>
    if st.fig9 != .pageDescription then .error .illegalAutomatonTransition
    else
      let ctm' := AffineUm.concat m st.gs.ctmUm
      .ok { st with gs := { st.gs with ctmUm := ctm' },
                    emittedRev := .concatMatrix ctm' :: st.emittedRev }
  | .gs nm =>
    if st.fig9 != .pageDescription && st.fig9 != .textObject then
      .error .illegalAutomatonTransition
    else
      match extGs.find? (fun e => e.name == nm) with
      | none => .ok st
      | some e =>
        let (gs1, em1) :=
          match e.useBlackPtComp with
          | some mode =>
            ({ st.gs with useBlackPtComp := mode }, DisplayOpIr.setBlackPtComp mode :: st.emittedRev)
          | none => (st.gs, st.emittedRev)
        let (gs2, em2) :=
          match e.htOriginUm with
          | some (x, y) =>
            ({ gs1 with htOriginUm := (x, y) }, DisplayOpIr.setHtOrigin x y :: em1)
          | none => (gs1, em1)
        .ok { st with gs := gs2, emittedRev := em2 }
  | .m x y =>
    if st.fig9 != .pageDescription && st.fig9 != .pathObject then
      .error .illegalAutomatonTransition
    else
      .ok { st with fig9 := .pathObject, emittedRev := .moveTo x y :: st.emittedRev }
  | .l x y =>
    if st.fig9 != .pathObject then .error .illegalAutomatonTransition
    else .ok { st with emittedRev := .lineTo x y :: st.emittedRev }
  | .c x1 y1 x2 y2 x3 y3 =>
    if st.fig9 != .pathObject then .error .illegalAutomatonTransition
    else .ok { st with emittedRev := .cubicTo x1 y1 x2 y2 x3 y3 :: st.emittedRev }
  | .vy =>
    if st.fig9 != .pathObject then .error .illegalAutomatonTransition
    else .ok st
  | .h =>
    if st.fig9 != .pathObject then .error .illegalAutomatonTransition
    else .ok { st with emittedRev := .closePath :: st.emittedRev }
  | .re x y w h =>
    if st.fig9 != .pageDescription && st.fig9 != .pathObject then
      .error .illegalAutomatonTransition
    else
      .ok { st with fig9 := .pathObject, emittedRev := .rectPath x y w h :: st.emittedRev }
  | .W =>
    if st.fig9 != .pathObject then .error .illegalAutomatonTransition
    else .ok { st with fig9 := .clippingPath, emittedRev := .clipNonZero :: st.emittedRev }
  | .WStar =>
    if st.fig9 != .pathObject then .error .illegalAutomatonTransition
    else .ok { st with fig9 := .clippingPath, emittedRev := .clipEvenOdd :: st.emittedRev }
  | .n | .S | .s | .f | .fStar | .B | .BStar | .b | .bStar =>
    if st.fig9 != .pathObject && st.fig9 != .clippingPath then
      .error .illegalAutomatonTransition
    else
      let gs' :=
        if st.fig9 == .clippingPath then { st.gs with clipDepth := st.gs.clipDepth + 1 }
        else st.gs
      let disp :=
        match op with
        | .n => DisplayOpIr.endPathNoOp
        | .S => .stroke
        | .s => .closeAndStroke
        | .f => .fillNonZero
        | .fStar => .fillEvenOdd
        | .B | .b => .fillAndStrokeNonZero
        | _ => .fillAndStrokeEvenOdd
      .ok { st with fig9 := .pageDescription, gs := gs', emittedRev := disp :: st.emittedRev }
  | .BT =>
    if st.fig9 != .pageDescription then .error .illegalAutomatonTransition
    else .ok { st with fig9 := .textObject, emittedRev := .beginText :: st.emittedRev }
  | .ET =>
    if st.fig9 != .textObject then .error .illegalAutomatonTransition
    else .ok { st with fig9 := .pageDescription, emittedRev := .endText :: st.emittedRev }
  | .bmc =>
    let allowed :=
      match st.fig9 with
      | .pageDescription | .textObject => true
      | .pathObject => PdfVersion.v2_0 ≤ ver
      | .clippingPath => false
    if !allowed then .error .illegalAutomatonTransition
    else .ok { st with bmcDepth := st.bmcDepth + 1 }
  | .emc =>
    if st.bmcDepth == 0 then .error .illegalAutomatonTransition
    else .ok { st with bmcDepth := st.bmcDepth - 1 }
  | .genGsOrColor | .textState =>
    if st.fig9 != .pageDescription && st.fig9 != .textObject then
      .error .illegalAutomatonTransition
    else .ok st
  | .textShow =>
    if st.fig9 != .textObject then .error .illegalAutomatonTransition
    else .ok st
  | .pageOnly =>
    if st.fig9 != .pageDescription then .error .illegalAutomatonTransition
    else .ok st

/-- Execute a sequence of typed `CsOp` operators cleanly by structural induction on the list. -/
def runOps (ver : PdfVersion) (extGs : List ExtGStateEntry) (maxDepth : Nat)
    (st : CsState) : List CsOp → Except ErrorCategory CsState
  | [] => .ok st
  | op :: rest =>
    match stepOp ver extGs maxDepth st op with
    | .error e => .error e
    | .ok st' => runOps ver extGs maxDepth st' rest

/-- Execute a full page content stream, enforcing balanced `q`/`Q`, `BMC`/`EMC`, and final
    `pageDescription` state. -/
def runStreamFinal (ver : PdfVersion) (extGs : List ExtGStateEntry) (maxDepth : Nat)
    (ops : List CsOp) : Except ErrorCategory (List DisplayOpIr) :=
  match runOps ver extGs maxDepth {} ops with
  | .error e => .error e
  | .ok finalSt =>
    if finalSt.fig9 != .pageDescription then .error .illegalAutomatonTransition
    else if !finalSt.gsStack.isEmpty then .error .unbalancedGraphicsStack
    else if finalSt.bmcDepth != 0 then .error .illegalAutomatonTransition
    else .ok finalSt.emittedRev.reverse

/-- Helper: pop `n` numeric operands from the top (head) of a reversed operand stack. -/
private def popNumsRev (opsRev : List CsOperand) (n : Nat) : Option (List Int) :=
  let rec go (stk : List CsOperand) (k : Nat) (acc : List Int) : Option (List Int) :=
    match k with
    | 0 => some acc
    | k' + 1 =>
      match stk with
      | .numUm v :: rest => go rest k' (v :: acc)
      | _ => none
  go opsRev n []

private def skipBalancedLitStr (buf : ByteArray) (pos : Nat) (depth : Nat) :
    Except ErrorCategory Nat :=
  if h : pos < buf.size then
    let b := buf.get! pos
    if b == 92 then
      if pos + 1 ≥ buf.size then .error .syntaxError
      else skipBalancedLitStr buf (pos + 2) depth
    else if b == 40 then skipBalancedLitStr buf (pos + 1) (depth + 1)
    else if b == 41 then
      if depth == 1 then .ok (pos + 1) else skipBalancedLitStr buf (pos + 1) (depth - 1)
    else skipBalancedLitStr buf (pos + 1) depth
  else .error .syntaxError
termination_by buf.size - pos

private def skipBalancedHexStr (buf : ByteArray) (pos : Nat) : Except ErrorCategory Nat :=
  if h : pos < buf.size then
    let b := buf.get! pos
    if b == 62 then .ok (pos + 1)
    else if isPdfWs b || (hexNibble b).isSome then skipBalancedHexStr buf (pos + 1)
    else .error .syntaxError
  else .error .syntaxError
termination_by buf.size - pos

private def skipBalancedDict (buf : ByteArray) (pos : Nat) (depth : Nat) :
    Except ErrorCategory Nat :=
  if h : pos + 1 < buf.size then
    let b0 := buf.get! pos
    let b1 := buf.get! (pos + 1)
    if b0 == 60 && b1 == 60 then skipBalancedDict buf (pos + 2) (depth + 1)
    else if b0 == 62 && b1 == 62 then
      if depth == 1 then .ok (pos + 2) else skipBalancedDict buf (pos + 2) (depth - 1)
    else skipBalancedDict buf (pos + 1) depth
  else .error .syntaxError
termination_by buf.size - pos

private def skipBalancedArray (buf : ByteArray) (pos : Nat) (depth : Nat) :
    Except ErrorCategory Nat :=
  if h : pos < buf.size then
    let b := buf.get! pos
    if b == 91 then skipBalancedArray buf (pos + 1) (depth + 1)
    else if b == 93 then
      if depth == 1 then .ok (pos + 1) else skipBalancedArray buf (pos + 1) (depth - 1)
    else if b == 40 then
      match skipBalancedLitStr buf (pos + 1) 1 with
      | .error e => .error e
      | .ok np =>
        if np > pos then skipBalancedArray buf np depth else .error .syntaxError
    else skipBalancedArray buf (pos + 1) depth
  else .error .syntaxError
termination_by buf.size - pos

/-- Tokenize raw content-stream bytes into a typed `List CsOp` (matching `oracle_ir.rs`). -/
def parseContentStreamOps (buf : ByteArray) (maxOps : Nat) : Except ErrorCategory (List CsOp) :=
  let rec loop (pos : Nat) (opsRev : List CsOperand) (accRev : List CsOp)
      (opCnt : Nat) (fuel : Nat) : Except ErrorCategory (List CsOp) :=
    match fuel with
    | 0 => .error .resourceLimitExceeded
    | fuel' + 1 =>
      let p := skipWsAndComments buf pos
      if p ≥ buf.size then .ok accRev.reverse
      else
        let b := buf.get! p
        if b == 47 then -- '/'
          let (w, e) := readWord buf (p + 1)
          let (rawName, np) :=
            if p + 1 < buf.size && isPdfSep (buf.get! (p + 1)) then ([], p + 1) else (w, e)
          match decodePdfName rawName with
          | .error err => .error err
          | .ok nm => loop np (.name nm :: opsRev) accRev opCnt fuel'
        else if b == 40 then
          match skipBalancedLitStr buf (p + 1) 1 with
          | .error err => .error err
          | .ok np => loop np (.str :: opsRev) accRev opCnt fuel'
        else if b == 60 then
          if p + 1 < buf.size && buf.get! (p + 1) == 60 then
            match skipBalancedDict buf (p + 2) 1 with
            | .error err => .error err
            | .ok np => loop np (.dict :: opsRev) accRev opCnt fuel'
          else
            match skipBalancedHexStr buf (p + 1) with
            | .error err => .error err
            | .ok np => loop np (.str :: opsRev) accRev opCnt fuel'
        else if b == 91 then
          match skipBalancedArray buf (p + 1) 1 with
          | .error err => .error err
          | .ok np => loop np (.array :: opsRev) accRev opCnt fuel'
        else if b == 93 || b == 41 || b == 62 then
          .error .syntaxError
        else
          let (w, np) := readWord buf p
          if w.isEmpty then .error .syntaxError
          else
            match parseDecimalUmStrict w with
            | some um => loop np (.numUm um :: opsRev) accRev opCnt fuel'
            | none =>
              let tok := bytesToAscii w
              if tok == "true" || tok == "false" || tok == "null" then
                loop np (.str :: opsRev) accRev opCnt fuel'
              else
                let opCnt' := opCnt + 1
                if opCnt' > maxOps then .error .resourceLimitExceeded
                else
                  let parsedOp : Except ErrorCategory CsOp :=
                    match tok with
                    | "q" => .ok .q
                    | "Q" => .ok .Q
                    | "cm" =>
                      match popNumsRev opsRev 6 with
                      | some [a, b, c, d, e, f] => .ok (.cm { a, b, c, d, e, f })
                      | _ => .error .syntaxError
                    | "gs" =>
                      match opsRev with
                      | .name nm :: _ => .ok (.gs nm)
                      | _ => .error .syntaxError
                    | "m" =>
                      match popNumsRev opsRev 2 with
                      | some [x, y] => .ok (.m x y)
                      | _ => .error .syntaxError
                    | "l" =>
                      match popNumsRev opsRev 2 with
                      | some [x, y] => .ok (.l x y)
                      | _ => .error .syntaxError
                    | "c" =>
                      match popNumsRev opsRev 6 with
                      | some [x1, y1, x2, y2, x3, y3] => .ok (.c x1 y1 x2 y2 x3 y3)
                      | _ => .error .syntaxError
                    | "v" | "y" =>
                      match popNumsRev opsRev 4 with
                      | some _ => .ok .vy
                      | _ => .error .syntaxError
                    | "h" => .ok .h
                    | "re" =>
                      match popNumsRev opsRev 4 with
                      | some [x, y, rw, rh] => .ok (.re x y rw rh)
                      | _ => .error .syntaxError
                    | "W" => .ok .W
                    | "W*" => .ok .WStar
                    | "n" => .ok .n
                    | "S" => .ok .S
                    | "s" => .ok .s
                    | "f" | "F" => .ok .f
                    | "f*" => .ok .fStar
                    | "B" => .ok .B
                    | "B*" => .ok .BStar
                    | "b" => .ok .b
                    | "b*" => .ok .bStar
                    | "BT" => .ok .BT
                    | "ET" => .ok .ET
                    | "BMC" | "BDC" => .ok .bmc
                    | "EMC" => .ok .emc
                    | "w" | "J" | "j" | "M" | "d" | "ri" | "i"
                    | "CS" | "cs" | "SC" | "SCN" | "sc" | "scn"
                    | "G" | "g" | "RG" | "rg" | "K" | "k" => .ok .genGsOrColor
                    | "Tc" | "Tw" | "Tz" | "TL" | "Tf" | "Tr" | "Ts" => .ok .textState
                    | "Td" | "TD" | "Tm" | "T*" | "Tj" | "TJ" | "'" | "\"" => .ok .textShow
                    | "Do" | "sh" | "MP" | "DP" => .ok .pageOnly
                    | _ => .error .syntaxError
                  match parsedOp with
                  | .error err => .error err
                  | .ok cop => loop np [] (cop :: accRev) opCnt' fuel'
  loop 0 [] [] 0 (buf.size + 1)

end PdfSpec.ContentStream
