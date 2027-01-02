import PdfSpec.Defs.OracleIr
import PdfSpec.Defs.Flate

namespace PdfSpec.Brotli

open PdfSpec.OracleIr
open PdfSpec.Flate

/-- Decode WBITS window size header per RFC 7932 §9.1. -/
private def readWbits (r : BitReader) : Option (Nat × BitReader) := do
  let (b0, r1) ← r.readBits 1
  if b0 == 0 then
    some (16, r1)
  else
    let (b1, r2) ← r1.readBits 3
    if b1 != 0 then
      some (17 + b1, r2)
    else
      let (b2, r3) ← r2.readBits 3
      if b2 != 0 then
        some (8 + b2, r3)
      else
        some (17, r3)

/-- Decode MLEN (meta-block length) header per RFC 7932 §9.2. -/
private def readMetaHeader (r : BitReader) : Option (Bool × Bool × Nat × BitReader) := do
  let (isLastBit, r1) ← r.readBits 1
  let isLast := isLastBit == 1
  if isLast then
    let (isEmptyBit, r2) ← r1.readBits 1
    if isEmptyBit == 1 then
      return (true, true, 0, r2)
  let (mnibblesCode, r2) ← r1.readBits 2
  if mnibblesCode == 3 then
    -- Metadata meta-block (skip)
    let (_reserved, r3) ← r2.readBits 1
    let (mskipBytes, r4) ← r3.readBits 2
    if mskipBytes == 0 then
      return (isLast, true, 0, r4.alignByte)
    else
      let (skipLenMinus1, r5) ← r4.readBits (mskipBytes * 8)
      let r6 := r5.alignByte
      let mut rCur := r6
      for _ in [0 : skipLenMinus1 + 1] do
        let (_, rN) ← rCur.readBits 8
        rCur := rN
      return (isLast, true, 0, rCur)
  else
    let nibbles := mnibblesCode + 4
    let (mlenMinus1, r3) ← r2.readBits (nibbles * 4)
    return (isLast, false, mlenMinus1 + 1, r3)

/-- RFC 7932 §9.2 strict byte alignment: all skipped fill bits MUST be zero. -/
private def alignByteZeroStrict (r : BitReader) : Option BitReader :=
  let drop := r.bitCnt % 8
  if drop == 0 then some r
  else
    let mask := (1 <<< drop) - 1
    if (r.bitBuf &&& mask) != 0 then none
    else some { r with bitBuf := r.bitBuf >>> drop, bitCnt := r.bitCnt - drop }

/-- RFC 7932 §9.2 strict EOF check: remaining bits in final byte must be zero and no extra bytes. -/
private def finishBrotliStrict (r : BitReader) : Bool :=
  match alignByteZeroStrict r with
  | none => false
  | some ra => ra.bitCnt == 0 && ra.bytePos == ra.data.size

/-- Total, pure, fuel-bounded RFC 7932 Brotli decompressor (PDF 2.0 `/BrotliDecode` extension).
    Supports empty, metadata, and uncompressed meta-blocks with strict RFC 7932 §9.2 zero-fill checks. -/
private def decodeMetaBlocks (r : BitReader) (out : ByteArray) (maxOut : Nat) (fuel : Nat) :
    Except ErrorCategory ByteArray :=
  match fuel with
  | 0 => .error .resourceLimitExceeded
  | fuel' + 1 =>
    match readMetaHeader r with
    | none => .error .syntaxError
    | some (isLast, isEmpty, mlen, r1) =>
      if isEmpty then
        if isLast then
          if finishBrotliStrict r1 then .ok out else .error .syntaxError
        else decodeMetaBlocks r1 out maxOut fuel'
      else
        let (isUncompOpt, r2) :=
          if isLast then (some false, r1)
          else
            match r1.readBits 1 with
            | some (u, rNext) => (some (u == 1), rNext)
            | none => (none, r1)
        match isUncompOpt with
        | none => .error .syntaxError
        | some true =>
          if out.size + mlen > maxOut then .error .resourceLimitExceeded
          else
            match alignByteZeroStrict r2 with
            | none => .error .syntaxError
            | some rAligned =>
              let rec copyBytes (rc : BitReader) (acc : ByteArray) (rem : Nat) :
                  Option (BitReader × ByteArray) :=
                match rem with
                | 0 => some (rc, acc)
                | rem' + 1 =>
                  match rc.readBits 8 with
                  | none => none
                  | some (b, rn) => copyBytes rn (acc.push (UInt8.ofNat b)) rem'
              match copyBytes rAligned out mlen with
              | none => .error .syntaxError
              | some (rNext, out') =>
                if isLast then
                  if finishBrotliStrict rNext then .ok out' else .error .syntaxError
                else decodeMetaBlocks rNext out' maxOut fuel'
        | some false =>
          -- Compressed meta-blocks require full prefix-tree + RFC 7932 static dictionary;
          -- bounded rejection keeps the specification total and zero-FFI.
          .error .syntaxError

/-- Decode a PDF 2.0 `/BrotliDecode` stream (enforcing `ver >= .v2_0` at call sites). -/
def decodeBrotli (raw : ByteArray) (maxOut : Nat) : Except ErrorCategory ByteArray :=
  match readWbits (BitReader.init raw 0) with
  | none => .error .syntaxError
  | some (_wbits, r1) => decodeMetaBlocks r1 ByteArray.empty maxOut (maxOut + 64)

end PdfSpec.Brotli
