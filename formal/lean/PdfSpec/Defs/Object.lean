import PdfSpec.Defs.MicroUnits
import PdfSpec.Defs.OracleIr

namespace PdfSpec.Object

open PdfSpec.MicroUnits
open PdfSpec.OracleIr

/-- Pure, total ISO 32000-1/2 §7.3 PDF object model. -/
inductive PdfObj where
  | null
  | bool (b : Bool)
  | int (n : Int)
  | realUm (um : Int)
  | name (s : String)
  | str (bytes : ByteArray)
  | ref (obj : Nat) (gen : Nat)
  | array (items : List PdfObj)
  | dict (entries : List (String × PdfObj))
  | stream (dict : List (String × PdfObj)) (dataOffset : Nat) (dataLen : Nat)
  deriving BEq

def isPdfWs (b : UInt8) : Bool :=
  b == 0 || b == 9 || b == 10 || b == 12 || b == 13 || b == 32

def isPdfDelim (b : UInt8) : Bool :=
  b == 40 || b == 41 || b == 60 || b == 62 || b == 91 || b == 93 || b == 123 || b == 125 || b == 47 || b == 37

def isPdfSep (b : UInt8) : Bool :=
  isPdfWs b || isPdfDelim b

def hexNibble (b : UInt8) : Option Nat :=
  let n := b.toNat
  if 48 ≤ n && n ≤ 57 then some (n - 48)
  else if 65 ≤ n && n ≤ 70 then some (n - 55)
  else if 97 ≤ n && n ≤ 102 then some (n - 87)
  else none

private def skipLineComment (buf : ByteArray) (pos : Nat) : Nat :=
  if h : pos < buf.size then
    let b := buf.get! pos
    if b == 10 || b == 13 then pos
    else skipLineComment buf (pos + 1)
  else pos
termination_by buf.size - pos

/-- Skip PDF whitespace and `%...` line comments, provably terminating via `buf.size - pos`. -/
def skipWsAndComments (buf : ByteArray) (pos : Nat) : Nat :=
  if h : pos < buf.size then
    let b := buf.get! pos
    if isPdfWs b then skipWsAndComments buf (pos + 1)
    else if b == 37 then -- '%'
      let after := skipLineComment buf (pos + 1)
      if after > pos then skipWsAndComments buf after else after
    else pos
  else pos
termination_by buf.size - pos

private def scanWordEnd (buf : ByteArray) (pos : Nat) : Nat :=
  if h : pos < buf.size then
    if isPdfSep (buf.get! pos) then pos
    else scanWordEnd buf (pos + 1)
  else pos
termination_by buf.size - pos

def readWord (buf : ByteArray) (pos : Nat) : List UInt8 × Nat :=
  let s := skipWsAndComments buf pos
  let e := scanWordEnd buf s
  let rec sliceList (i : Nat) (acc : List UInt8) : List UInt8 :=
    if i < e then
      sliceList (i + 1) (acc ++ [buf.get! i])
    else acc
  termination_by e - i
  (sliceList s [], e)

def bytesToAscii (bs : List UInt8) : String :=
  String.ofList (bs.map fun b => Char.ofNat b.toNat)

def decodePdfName (bs : List UInt8) : Except ErrorCategory String :=
  match bs with
  | [] => .ok ""
  | b :: rest =>
    if b == 35 then -- '#'
      match rest with
      | h1 :: h2 :: tail =>
        match hexNibble h1, hexNibble h2 with
        | some hi, some lo =>
          let byteVal := hi * 16 + lo
          if byteVal == 0 then .error .syntaxError
          else (decodePdfName tail).map fun s => String.singleton (Char.ofNat byteVal) ++ s
        | _, _ => .error .syntaxError
      | _ => .error .syntaxError
    else
      (decodePdfName rest).map fun s => String.singleton (Char.ofNat b.toNat) ++ s

/-- Parse strict signed integer token (`[+-]?[0-9]+`). -/
def parseIntStrict (bs : List UInt8) : Option Int :=
  match bs with
  | [] => none
  | first :: tail =>
    let (neg, digits) :=
      if first == 45 then (true, tail)
      else if first == 43 then (false, tail)
      else (false, first :: tail)
    if digits.isEmpty then none
    else
      let rec go (ds : List UInt8) (acc : Nat) : Option Nat :=
        match ds with
        | [] => some acc
        | b :: rest =>
          if 48 ≤ b.toNat && b.toNat ≤ 57 then go rest (acc * 10 + (b.toNat - 48))
          else none
      match go digits 0 with
      | none => none
      | some v => some (if neg then -(v : Int) else (v : Int))

/-- Parse balanced literal string `(...)` with strict escape and EOF termination checks. -/
private def parseLitStringAux (buf : ByteArray) (pos : Nat) (parenDepth : Nat) (acc : ByteArray) :
    Except ErrorCategory (ByteArray × Nat) :=
  if h : pos < buf.size then
    let b := buf.get! pos
    if b == 92 then -- '\'
      if pos + 1 ≥ buf.size then .error .syntaxError
      else
        let nxt := buf.get! (pos + 1)
        match nxt.toNat with
        | 110 => parseLitStringAux buf (pos + 2) parenDepth (acc.push 10)  -- \n
        | 114 => parseLitStringAux buf (pos + 2) parenDepth (acc.push 13)  -- \r
        | 116 => parseLitStringAux buf (pos + 2) parenDepth (acc.push 9)   -- \t
        | 98  => parseLitStringAux buf (pos + 2) parenDepth (acc.push 8)   -- \b
        | 102 => parseLitStringAux buf (pos + 2) parenDepth (acc.push 12)  -- \f
        | 40  => parseLitStringAux buf (pos + 2) parenDepth (acc.push 40)  -- \(
        | 41  => parseLitStringAux buf (pos + 2) parenDepth (acc.push 41)  -- \)
        | 92  => parseLitStringAux buf (pos + 2) parenDepth (acc.push 92)  -- \\
        | 10  => parseLitStringAux buf (pos + 2) parenDepth acc            -- \<LF>
        | 13  =>
          if pos + 2 < buf.size && buf.get! (pos + 2) == 10 then
            parseLitStringAux buf (pos + 3) parenDepth acc
          else
            parseLitStringAux buf (pos + 2) parenDepth acc
        | c =>
          if 48 ≤ c && c ≤ 55 then
            let d0 := c - 48
            if pos + 2 < buf.size && 48 ≤ (buf.get! (pos + 2)).toNat && (buf.get! (pos + 2)).toNat ≤ 55 then
              let d1 := (buf.get! (pos + 2)).toNat - 48
              if pos + 3 < buf.size && 48 ≤ (buf.get! (pos + 3)).toNat && (buf.get! (pos + 3)).toNat ≤ 55 then
                let d2 := (buf.get! (pos + 3)).toNat - 48
                let val := (d0 * 64 + d1 * 8 + d2) % 256
                parseLitStringAux buf (pos + 4) parenDepth (acc.push (UInt8.ofNat val))
              else
                let val := (d0 * 8 + d1) % 256
                parseLitStringAux buf (pos + 3) parenDepth (acc.push (UInt8.ofNat val))
            else
              parseLitStringAux buf (pos + 2) parenDepth (acc.push (UInt8.ofNat d0))
          else
            parseLitStringAux buf (pos + 2) parenDepth (acc.push nxt)
    else if b == 40 then -- '('
      parseLitStringAux buf (pos + 1) (parenDepth + 1) (acc.push b)
    else if b == 41 then -- ')'
      if parenDepth == 1 then .ok (acc, pos + 1)
      else parseLitStringAux buf (pos + 1) (parenDepth - 1) (acc.push b)
    else if b == 13 then -- unescaped CR or CRLF -> LF (§7.3.4.2)
      if pos + 1 < buf.size && buf.get! (pos + 1) == 10 then
        parseLitStringAux buf (pos + 2) parenDepth (acc.push 10)
      else
        parseLitStringAux buf (pos + 1) parenDepth (acc.push 10)
    else
      parseLitStringAux buf (pos + 1) parenDepth (acc.push b)
  else
    .error .syntaxError
termination_by buf.size - pos

/-- Parse strict hex string `<...>` rejecting non-hex non-whitespace characters and EOF. -/
private def parseHexStringAux (buf : ByteArray) (pos : Nat) (hi : Option Nat) (acc : ByteArray) :
    Except ErrorCategory (ByteArray × Nat) :=
  if pos < buf.size then
    let b := buf.get! pos
    if b == 62 then -- '>'
      let acc' := match hi with | some h => acc.push (UInt8.ofNat (h * 16)) | none => acc
      .ok (acc', pos + 1)
    else if isPdfWs b then
      parseHexStringAux buf (pos + 1) hi acc
    else
      match hexNibble b with
      | none => .error .syntaxError
      | some n =>
        match hi with
        | none => parseHexStringAux buf (pos + 1) (some n) acc
        | some h => parseHexStringAux buf (pos + 1) none (acc.push (UInt8.ofNat (h * 16 + n)))
  else
    .error .syntaxError
termination_by buf.size - pos

/-- Strict ISO 32000-1/2 §7.3.8.1 EOL after `stream`: ONLY `LF` or `CR+LF`, never bare `CR`. -/
def skipStreamEolStrict (buf : ByteArray) (pos : Nat) : Except ErrorCategory Nat :=
  if pos ≥ buf.size then .error .streamBounds
  else
    let b := buf.get! pos
    if b == 10 then .ok (pos + 1)
    else if b == 13 then
      if pos + 1 < buf.size && buf.get! (pos + 1) == 10 then .ok (pos + 2)
      else .error .streamBounds
    else .error .streamBounds

def hasBytesAt (buf : ByteArray) (pos : Nat) (pat : List UInt8) : Bool :=
  match pat with
  | [] => true
  | b :: rest =>
    if pos < buf.size && buf.get! pos == b then hasBytesAt buf (pos + 1) rest
    else false

def endstreamBytes : List UInt8 :=
  [101, 110, 100, 115, 116, 114, 101, 97, 109] -- "endstream"

/-- Strict ISO 32000-1/2 §7.3.8.1 stream slice locator proving `dataStart + len ≤ buf.size`. -/
def locateStreamEndStrict (buf : ByteArray) (dataStart : Nat) (declaredLen : Nat) :
    Except ErrorCategory (Nat × Nat) :=
  let endPos := dataStart + declaredLen
  if endPos > buf.size then
    .error .streamBounds
  else
    let after :=
      if endPos < buf.size && buf.get! endPos == 13 then
        if endPos + 1 < buf.size && buf.get! (endPos + 1) == 10 then endPos + 2 else endPos + 1
      else if endPos < buf.size && buf.get! endPos == 10 then
        endPos + 1
      else
        endPos
    if hasBytesAt buf after endstreamBytes then
      let afterKw := after + 9
      if afterKw < buf.size && !isPdfSep (buf.get! afterKw) then
        .error .streamBounds
      else
        .ok (dataStart, declaredLen)
    else
      .error .streamBounds

mutual
/-- Total, fuel-bounded PDF value parser (`fuel` bounds recursion + container items). -/
def parseValueFuel (buf : ByteArray) (pos : Nat) (fuel : Nat) :
    Except ErrorCategory (PdfObj × Nat) :=
  match fuel with
  | 0 => .error .resourceLimitExceeded
  | fuel' + 1 =>
    let p := skipWsAndComments buf pos
    if p ≥ buf.size then .error .syntaxError
    else
      let b := buf.get! p
      if b == 47 then -- '/'
        let (w, e) := readWord buf (p + 1)
        -- Special case: empty name `/` when next byte is immediately a separator
        let (rawName, nextPos) :=
          if p + 1 < buf.size && isPdfSep (buf.get! (p + 1)) then ([], p + 1)
          else (w, e)
        match decodePdfName rawName with
        | .error err => .error err
        | .ok nm => .ok (.name nm, nextPos)
      else if b == 40 then -- '('
        match parseLitStringAux buf (p + 1) 1 ByteArray.empty with
        | .error err => .error err
        | .ok (bs, np) => .ok (.str bs, np)
      else if b == 60 then -- '<' or '<<'
        if p + 1 < buf.size && buf.get! (p + 1) == 60 then
          parseDictItems buf (p + 2) fuel' []
        else
          match parseHexStringAux buf (p + 1) none ByteArray.empty with
          | .error err => .error err
          | .ok (bs, np) => .ok (.str bs, np)
      else if b == 91 then -- '['
        parseArrayItems buf (p + 1) fuel' []
      else if b == 62 || b == 93 || b == 41 then
        .error .syntaxError
      else
        let (w, e) := readWord buf p
        if w.isEmpty then .error .syntaxError
        else
          let s := bytesToAscii w
          if s == "null" then .ok (.null, e)
          else if s == "true" then .ok (.bool true, e)
          else if s == "false" then .ok (.bool false, e)
          else
            match parseIntStrict w with
            | some iv =>
              if iv > 0 then
                let (w2, e2) := readWord buf e
                match parseIntStrict w2 with
                | some gv =>
                  if gv ≥ 0 && gv ≤ 65535 then
                    let (w3, e3) := readWord buf e2
                    if bytesToAscii w3 == "R" then
                      .ok (.ref iv.toNat gv.toNat, e3)
                    else .ok (.int iv, e)
                  else .ok (.int iv, e)
                | none => .ok (.int iv, e)
              else .ok (.int iv, e)
            | none =>
              match parseDecimalUmStrict w with
              | some um => .ok (.realUm um, e)
              | none => .error .syntaxError

def parseArrayItems (buf : ByteArray) (pos : Nat) (fuel : Nat) (acc : List PdfObj) :
    Except ErrorCategory (PdfObj × Nat) :=
  match fuel with
  | 0 => .error .resourceLimitExceeded
  | fuel' + 1 =>
    let p := skipWsAndComments buf pos
    if p ≥ buf.size then .error .syntaxError
    else if buf.get! p == 93 then -- ']'
      .ok (.array acc.reverse, p + 1)
    else
      match parseValueFuel buf p fuel' with
      | .error e => .error e
      | .ok (v, np) =>
        if np ≤ p then .error .syntaxError
        else parseArrayItems buf np fuel' (v :: acc)

def parseDictItems (buf : ByteArray) (pos : Nat) (fuel : Nat)
    (acc : List (String × PdfObj)) : Except ErrorCategory (PdfObj × Nat) :=
  match fuel with
  | 0 => .error .resourceLimitExceeded
  | fuel' + 1 =>
    let p := skipWsAndComments buf pos
    if p + 1 < buf.size && buf.get! p == 62 && buf.get! (p + 1) == 62 then
      .ok (.dict acc.reverse, p + 2)
    else if p ≥ buf.size then
      .error .syntaxError
    else if buf.get! p != 47 then
      .error .syntaxError
    else
      match parseValueFuel buf p fuel' with
      | .error e => .error e
      | .ok (.name k, np1) =>
        let p2 := skipWsAndComments buf np1
        if p2 + 1 < buf.size && buf.get! p2 == 62 && buf.get! (p2 + 1) == 62 then
          .error .syntaxError
        else
          match parseValueFuel buf p2 fuel' with
          | .error e => .error e
          | .ok (v, np2) =>
            if np2 ≤ p then .error .syntaxError
            else
              let accDedup := acc.filter (fun kv => kv.1 != k)
              parseDictItems buf np2 fuel' ((k, v) :: accDedup)
      | .ok (_, _) => .error .syntaxError
end

def dictGet (d : List (String × PdfObj)) (k : String) : Option PdfObj :=
  match d.find? (fun p => p.1 == k) with
  | some (_, v) => some v
  | none => none

end PdfSpec.Object
