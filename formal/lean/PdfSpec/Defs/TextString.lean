import PdfSpec.Defs.Version
import PdfSpec.Defs.OracleIr

namespace PdfSpec.TextString

open PdfSpec
open PdfSpec.OracleIr

/-- ISO 32000-2 Annex D.2 `PDFDocEncoding` mapping for a single byte. -/
def pdfDocEncodingChar (b : UInt8) : Option Char :=
  match b.toNat with
  | 0x18 => some (Char.ofNat 0x02D8)
  | 0x19 => some (Char.ofNat 0x02C7)
  | 0x1A => some (Char.ofNat 0x02C6)
  | 0x1B => some (Char.ofNat 0x02D9)
  | 0x1C => some (Char.ofNat 0x02DD)
  | 0x1D => some (Char.ofNat 0x02DB)
  | 0x1E => some (Char.ofNat 0x02DA)
  | 0x1F => some (Char.ofNat 0x02DC)
  | 0x7F => none
  | 0x80 => some (Char.ofNat 0x2022)
  | 0x81 => some (Char.ofNat 0x2020)
  | 0x82 => some (Char.ofNat 0x2021)
  | 0x83 => some (Char.ofNat 0x2026)
  | 0x84 => some (Char.ofNat 0x2014)
  | 0x85 => some (Char.ofNat 0x2013)
  | 0x86 => some (Char.ofNat 0x0192)
  | 0x87 => some (Char.ofNat 0x2044)
  | 0x88 => some (Char.ofNat 0x2039)
  | 0x89 => some (Char.ofNat 0x203A)
  | 0x8A => some (Char.ofNat 0x2212)
  | 0x8B => some (Char.ofNat 0x2030)
  | 0x8C => some (Char.ofNat 0x201E)
  | 0x8D => some (Char.ofNat 0x201C)
  | 0x8E => some (Char.ofNat 0x201D)
  | 0x8F => some (Char.ofNat 0x2018)
  | 0x90 => some (Char.ofNat 0x2019)
  | 0x91 => some (Char.ofNat 0x201A)
  | 0x92 => some (Char.ofNat 0x2122)
  | 0x93 => some (Char.ofNat 0xFB01)
  | 0x94 => some (Char.ofNat 0xFB02)
  | 0x95 => some (Char.ofNat 0x0141)
  | 0x96 => some (Char.ofNat 0x0152)
  | 0x97 => some (Char.ofNat 0x0160)
  | 0x98 => some (Char.ofNat 0x0178)
  | 0x99 => some (Char.ofNat 0x017D)
  | 0x9A => some (Char.ofNat 0x0131)
  | 0x9B => some (Char.ofNat 0x0142)
  | 0x9C => some (Char.ofNat 0x0153)
  | 0x9D => some (Char.ofNat 0x0161)
  | 0x9E => some (Char.ofNat 0x017E)
  | 0x9F => none
  | 0xA0 => some (Char.ofNat 0x20AC)
  | n => some (Char.ofNat n)

/-- Strict RFC 3629 UTF-8 byte-list decoder (rejects overlongs, surrogates, and > U+10FFFF). -/
def decodeUtf8List : List UInt8 → Except ErrorCategory (List Char)
  | [] => .ok []
  | b0 :: rest =>
    let n0 := b0.toNat
    if n0 < 0x80 then
      match decodeUtf8List rest with
      | .ok cs => .ok (Char.ofNat n0 :: cs)
      | .error e => .error e
    else if 0xC2 ≤ n0 && n0 ≤ 0xDF then
      match rest with
      | b1 :: rest1 =>
        let n1 := b1.toNat
        if 0x80 ≤ n1 && n1 ≤ 0xBF then
          let cp := ((n0 - 0xC0) * 64) + (n1 - 0x80)
          match decodeUtf8List rest1 with
          | .ok cs => .ok (Char.ofNat cp :: cs)
          | .error e => .error e
        else .error .syntaxError
      | [] => .error .syntaxError
    else if 0xE0 ≤ n0 && n0 ≤ 0xEF then
      match rest with
      | b1 :: b2 :: rest2 =>
        let n1 := b1.toNat
        let n2 := b2.toNat
        let valid1 :=
          if n0 == 0xE0 then 0xA0 ≤ n1 && n1 ≤ 0xBF
          else if n0 == 0xED then 0x80 ≤ n1 && n1 ≤ 0x9F
          else 0x80 ≤ n1 && n1 ≤ 0xBF
        if valid1 && 0x80 ≤ n2 && n2 ≤ 0xBF then
          let cp := ((n0 - 0xE0) * 4096) + ((n1 - 0x80) * 64) + (n2 - 0x80)
          match decodeUtf8List rest2 with
          | .ok cs => .ok (Char.ofNat cp :: cs)
          | .error e => .error e
        else .error .syntaxError
      | _ => .error .syntaxError
    else if 0xF0 ≤ n0 && n0 ≤ 0xF4 then
      match rest with
      | b1 :: b2 :: b3 :: rest3 =>
        let n1 := b1.toNat
        let n2 := b2.toNat
        let n3 := b3.toNat
        let valid1 :=
          if n0 == 0xF0 then 0x90 ≤ n1 && n1 ≤ 0xBF
          else if n0 == 0xF4 then 0x80 ≤ n1 && n1 ≤ 0x8F
          else 0x80 ≤ n1 && n1 ≤ 0xBF
        if valid1 && 0x80 ≤ n2 && n2 ≤ 0xBF && 0x80 ≤ n3 && n3 ≤ 0xBF then
          let cp := ((n0 - 0xF0) * 262144) + ((n1 - 0x80) * 4096) + ((n2 - 0x80) * 64) + (n3 - 0x80)
          match decodeUtf8List rest3 with
          | .ok cs => .ok (Char.ofNat cp :: cs)
          | .error e => .error e
        else .error .syntaxError
      | _ => .error .syntaxError
    else
      .error .syntaxError

/-- Strict UTF-16BE byte-list decoder (rejects odd byte counts and unpaired surrogates). -/
def decodeUtf16BeList : List UInt8 → Except ErrorCategory (List Char)
  | [] => .ok []
  | [_] => .error .syntaxError
  | hi :: lo :: rest =>
    let u := hi.toNat * 256 + lo.toNat
    if 0xD800 ≤ u && u ≤ 0xDBFF then
      match rest with
      | hi2 :: lo2 :: rest2 =>
        let u2 := hi2.toNat * 256 + lo2.toNat
        if 0xDC00 ≤ u2 && u2 ≤ 0xDFFF then
          let cp := 0x10000 + ((u - 0xD800) * 1024) + (u2 - 0xDC00)
          match decodeUtf16BeList rest2 with
          | .ok cs => .ok (Char.ofNat cp :: cs)
          | .error e => .error e
        else .error .syntaxError
      | _ => .error .syntaxError
    else if 0xDC00 ≤ u && u ≤ 0xDFFF then
      .error .syntaxError
    else
      match decodeUtf16BeList rest with
      | .ok cs => .ok (Char.ofNat u :: cs)
      | .error e => .error e

/-- Strict `PDFDocEncoding` byte-list decoder. -/
def decodePdfDocList : List UInt8 → Except ErrorCategory (List Char)
  | [] => .ok []
  | b :: rest =>
    match pdfDocEncodingChar b with
    | none => .error .syntaxError
    | some c =>
      match decodePdfDocList rest with
      | .ok cs => .ok (c :: cs)
      | .error e => .error e

/-- Selected text-string encoding mode per ISO 32000-2 §7.9.2.2. -/
inductive TextEncodingKind where
  | utf16be
  | utf8
  | pdfDocEncoding
  deriving DecidableEq, Repr, BEq

def detectTextEncoding (ver : PdfVersion) (bytes : List UInt8) : TextEncodingKind :=
  match bytes with
  | 0xFE :: 0xFF :: _ => .utf16be
  | 0xEF :: 0xBB :: 0xBF :: _ =>
    if PdfVersion.v2_0 ≤ ver then .utf8 else .pdfDocEncoding
  | _ => .pdfDocEncoding

/-- ISO 32000-2 §7.9.2.2 total 3-way PDF text string decoder. -/
def decodeTextString (ver : PdfVersion) (bytes : List UInt8) : Except ErrorCategory String :=
  match detectTextEncoding ver bytes with
  | .utf16be =>
    match bytes with
    | _ :: _ :: payload => (decodeUtf16BeList payload).map String.ofList
    | _ => .error .syntaxError
  | .utf8 =>
    match bytes with
    | _ :: _ :: _ :: payload => (decodeUtf8List payload).map String.ofList
    | _ => .error .syntaxError
  | .pdfDocEncoding =>
    (decodePdfDocList bytes).map String.ofList

end PdfSpec.TextString
