import PdfSpec.Defs.OracleIr

namespace PdfSpec.Flate

open PdfSpec.OracleIr

/-- Pure bit-reader state over `ByteArray` for RFC 1950/1951 DEFLATE decoding. -/
structure BitReader where
  data : ByteArray
  bytePos : Nat
  bitBuf : Nat
  bitCnt : Nat

def BitReader.init (data : ByteArray) (startPos : Nat := 0) : BitReader :=
  { data := data, bytePos := startPos, bitBuf := 0, bitCnt := 0 }

private def refillBits (r : BitReader) (need : Nat) (fuel : Nat) : BitReader :=
  match fuel with
  | 0 => r
  | fuel' + 1 =>
    if r.bitCnt ≥ need || r.bytePos ≥ r.data.size then r
    else
      let b := (r.data.get! r.bytePos).toNat
      refillBits
        { data := r.data, bytePos := r.bytePos + 1,
          bitBuf := r.bitBuf + (b <<< r.bitCnt), bitCnt := r.bitCnt + 8 }
        need fuel'

def BitReader.readBits (r : BitReader) (n : Nat) : Option (Nat × BitReader) :=
  if n == 0 then some (0, r)
  else
    let r' := refillBits r n 8
    if r'.bitCnt < n then none
    else
      let mask := (1 <<< n) - 1
      let val := r'.bitBuf &&& mask
      some (val, { r' with bitBuf := r'.bitBuf >>> n, bitCnt := r'.bitCnt - n })

def BitReader.alignByte (r : BitReader) : BitReader :=
  let drop := r.bitCnt % 8
  { r with bitBuf := r.bitBuf >>> drop, bitCnt := r.bitCnt - drop }

def BitReader.readAlignedU16LE (r : BitReader) : Option (Nat × BitReader) :=
  let r0 := r.alignByte
  match r0.readBits 16 with
  | some (v, r1) => some (v, r1)
  | none => none

/-- Canonical Huffman decoding table mapping `(bitLen, reversedCode)` -> `symbol`. -/
structure HuffTable where
  maxBits : Nat
  /-- Array indexed by bit length `1..=maxBits`, each storing `(code, sym)` pairs. -/
  entries : Array (Array (Nat × Nat))
  deriving Repr

private def revBitsAux (val : Nat) (bits : Nat) (acc : Nat) : Nat :=
  match bits with
  | 0 => acc
  | b' + 1 => revBitsAux (val >>> 1) b' ((acc <<< 1) ||| (val &&& 1))

private def buildHuffTable (lengths : Array Nat) : Except ErrorCategory HuffTable :=
  Id.run do
    let maxB := lengths.foldl (fun m l => if l > m then l else m) 0
    if maxB == 0 then
      return .ok { maxBits := 0, entries := #[] }
    if maxB > 15 then
      return .error .syntaxError
    let mut blCount : Array Nat := Array.replicate (maxB + 1) 0
    for l in lengths do
      if l > 0 then
        blCount := blCount.set! l (blCount[l]! + 1)
    let mut nextCode : Array Nat := Array.replicate (maxB + 1) 0
    let mut code := 0
    for bits in [1 : maxB + 1] do
      code := (code + blCount[bits - 1]!) <<< 1
      nextCode := nextCode.set! bits code
    let mut buckets : Array (Array (Nat × Nat)) := Array.replicate (maxB + 1) #[]
    for sym in [0 : lengths.size] do
      let l := lengths[sym]!
      if l > 0 then
        let c := nextCode[l]!
        nextCode := nextCode.set! l (c + 1)
        let rc := revBitsAux c l 0
        buckets := buckets.set! l (buckets[l]!.push (rc, sym))
    return .ok { maxBits := maxB, entries := buckets }

private def decodeHuffSymAux (r : BitReader) (tbl : HuffTable) (len : Nat) (fuel : Nat) :
    Option (Nat × BitReader) :=
  match fuel with
  | 0 => none
  | fuel' + 1 =>
    if len > tbl.maxBits then none
    else
      let r' := refillBits r len 4
      if r'.bitCnt < len then none
      else
        let mask := (1 <<< len) - 1
        let code := r'.bitBuf &&& mask
        let bucket := tbl.entries[len]!
        match bucket.find? (fun p => p.1 == code) with
        | some (_, sym) =>
          some (sym, { r' with bitBuf := r'.bitBuf >>> len, bitCnt := r'.bitCnt - len })
        | none => decodeHuffSymAux r' tbl (len + 1) fuel'

private def decodeHuffSym (r : BitReader) (tbl : HuffTable) : Option (Nat × BitReader) :=
  decodeHuffSymAux r tbl 1 (tbl.maxBits + 1)

private def fixedLitLengths : Array Nat :=
  Id.run do
    let mut arr := Array.replicate 288 0
    for i in [0:144] do arr := arr.set! i 8
    for i in [144:256] do arr := arr.set! i 9
    for i in [256:280] do arr := arr.set! i 7
    for i in [280:288] do arr := arr.set! i 8
    return arr

private def fixedDistLengths : Array Nat := Array.replicate 32 5

private def lenBase : Array Nat :=
  #[3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258]

private def lenExtra : Array Nat :=
  #[0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0]

private def distBase : Array Nat :=
  #[1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,
    1025,1537,2049,3073,4097,6145,8193,12289,16385,24577]

private def distExtra : Array Nat :=
  #[0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13]

private def clOrder : Array Nat :=
  #[16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15]

private def lzCopy (out : ByteArray) (dist len : Nat) (maxOut : Nat) :
    Except ErrorCategory ByteArray :=
  if dist == 0 || dist > out.size then
    .error .syntaxError
  else if out.size + len > maxOut then
    .error .resourceLimitExceeded
  else
    Id.run do
      let mut acc := out
      for _ in [0:len] do
        let b := acc.get! (acc.size - dist)
        acc := acc.push b
      return .ok acc

private def decodeHuffmanBlock (r : BitReader) (litTbl distTbl : HuffTable)
    (out : ByteArray) (maxOut : Nat) (fuel : Nat) :
    Except ErrorCategory (BitReader × ByteArray) :=
  match fuel with
  | 0 => .error .resourceLimitExceeded
  | fuel' + 1 =>
    match decodeHuffSym r litTbl with
    | none => .error .syntaxError
    | some (sym, r1) =>
      if sym < 256 then
        if out.size + 1 > maxOut then .error .resourceLimitExceeded
        else decodeHuffmanBlock r1 litTbl distTbl (out.push (UInt8.ofNat sym)) maxOut fuel'
      else if sym == 256 then
        .ok (r1, out)
      else if sym ≤ 285 then
        let idx := sym - 257
        let base := lenBase[idx]!
        let extra := lenExtra[idx]!
        match r1.readBits extra with
        | none => .error .syntaxError
        | some (ev, r2) =>
          let matchLen := base + ev
          match decodeHuffSym r2 distTbl with
          | none => .error .syntaxError
          | some (dsym, r3) =>
            if dsym ≥ 30 then .error .syntaxError
            else
              let dBase := distBase[dsym]!
              let dExtra := distExtra[dsym]!
              match r3.readBits dExtra with
              | none => .error .syntaxError
              | some (dev, r4) =>
                match lzCopy out (dBase + dev) matchLen maxOut with
                | .error e => .error e
                | .ok out' => decodeHuffmanBlock r4 litTbl distTbl out' maxOut fuel'
      else
        .error .syntaxError

private def readCodeLengths (r : BitReader) (clTbl : HuffTable) (total : Nat)
    (acc : Array Nat) (fuel : Nat) : Except ErrorCategory (BitReader × Array Nat) :=
  match fuel with
  | 0 => .error .resourceLimitExceeded
  | fuel' + 1 =>
    if acc.size ≥ total then .ok (r, acc)
    else
      match decodeHuffSym r clTbl with
      | none => .error .syntaxError
      | some (sym, r1) =>
        if sym ≤ 15 then
          readCodeLengths r1 clTbl total (acc.push sym) fuel'
        else if sym == 16 then
          if acc.size == 0 then .error .syntaxError
          else
            match r1.readBits 2 with
            | none => .error .syntaxError
            | some (rep, r2) =>
              let prev := acc[acc.size - 1]!
              let cnt := 3 + rep
              let acc' := (List.replicate cnt prev).foldl Array.push acc
              readCodeLengths r2 clTbl total acc' fuel'
        else if sym == 17 then
          match r1.readBits 3 with
          | none => .error .syntaxError
          | some (rep, r2) =>
            let cnt := 3 + rep
            let acc' := (List.replicate cnt 0).foldl Array.push acc
            readCodeLengths r2 clTbl total acc' fuel'
        else if sym == 18 then
          match r1.readBits 7 with
          | none => .error .syntaxError
          | some (rep, r2) =>
            let cnt := 11 + rep
            let acc' := (List.replicate cnt 0).foldl Array.push acc
            readCodeLengths r2 clTbl total acc' fuel'
        else
          .error .syntaxError

private def readDynamicTables (r : BitReader) :
    Except ErrorCategory (BitReader × HuffTable × HuffTable) := do
  let some (hlitOff, r1) := r.readBits 5 | .error .syntaxError
  let some (hdistOff, r2) := r1.readBits 5 | .error .syntaxError
  let some (hclenOff, r3) := r2.readBits 4 | .error .syntaxError
  let hlit := hlitOff + 257
  let hdist := hdistOff + 1
  let hclen := hclenOff + 4
  let mut rCur := r3
  let mut clLens := Array.replicate 19 0
  for i in [0:hclen] do
    let some (v, rNext) := rCur.readBits 3 | .error .syntaxError
    clLens := clLens.set! (clOrder[i]!) v
    rCur := rNext
  let clTbl ← buildHuffTable clLens
  let (r4, allLens) ← readCodeLengths rCur clTbl (hlit + hdist) #[] (hlit + hdist + 64)
  if allLens.size != hlit + hdist then
    .error .syntaxError
  else
    let litTbl ← buildHuffTable (allLens.extract 0 hlit)
    let distTbl ← buildHuffTable (allLens.extract hlit (hlit + hdist))
    .ok (r4, litTbl, distTbl)

private def decodeStoredBlock (r : BitReader) (out : ByteArray) (maxOut : Nat) :
    Except ErrorCategory (BitReader × ByteArray) := do
  let some (len, r1) := r.readAlignedU16LE | .error .syntaxError
  let some (nlen, r2) := r1.readAlignedU16LE | .error .syntaxError
  if (len ^^^ nlen) != 0xFFFF then
    .error .syntaxError
  else if out.size + len > maxOut then
    .error .resourceLimitExceeded
  else
    let mut rCur := r2
    let mut acc := out
    for _ in [0:len] do
      let some (b, rNext) := rCur.readBits 8 | .error .syntaxError
      acc := acc.push (UInt8.ofNat b)
      rCur := rNext
    .ok (rCur, acc)

private def inflateBlocks (r : BitReader) (out : ByteArray) (maxOut : Nat) (fuel : Nat) :
    Except ErrorCategory (BitReader × ByteArray) :=
  match fuel with
  | 0 => .error .resourceLimitExceeded
  | fuel' + 1 =>
    match r.readBits 1 with
    | none => .error .syntaxError
    | some (bfinal, r1) =>
      match r1.readBits 2 with
      | none => .error .syntaxError
      | some (btype, r2) =>
        let stepRes : Except ErrorCategory (BitReader × ByteArray) :=
          if btype == 0 then
            decodeStoredBlock r2 out maxOut
          else if btype == 1 then do
            let lt ← buildHuffTable fixedLitLengths
            let dt ← buildHuffTable fixedDistLengths
            decodeHuffmanBlock r2 lt dt out maxOut (maxOut + 16)
          else if btype == 2 then do
            let (r3, lt, dt) ← readDynamicTables r2
            decodeHuffmanBlock r3 lt dt out maxOut (maxOut + 16)
          else
            .error .syntaxError
        match stepRes with
        | .error e => .error e
        | .ok (rNext, out') =>
          if bfinal == 1 then .ok (rNext, out')
          else inflateBlocks rNext out' maxOut fuel'

/-- RFC 1950 Adler-32 checksum over decompressed bytes. -/
private def adler32 (data : ByteArray) : Nat :=
  Id.run do
    let mut s1 : Nat := 1
    let mut s2 : Nat := 0
    for i in [0:data.size] do
      s1 := (s1 + (data.get! i).toNat) % 65521
      s2 := (s2 + s1) % 65521
    return s2 * 65536 + s1

/-- Pure, total, fuel-bounded strict RFC 1950 (zlib + Adler-32) decompressor. -/
def decodeZlib (raw : ByteArray) (maxOut : Nat) : Except ErrorCategory ByteArray :=
  if raw.size < 6 then .error .syntaxError
  else
    let cmf := (raw.get! 0).toNat
    let flg := (raw.get! 1).toNat
    if (cmf &&& 0x0F) == 8 && (cmf >>> 4) ≤ 7 && ((cmf * 256 + flg) % 31 == 0) && ((flg &&& 0x20) == 0) then
      match inflateBlocks (BitReader.init raw 2) ByteArray.empty maxOut (maxOut + 64) with
      | .error e => .error e
      | .ok (rEnd, out) =>
        let rAligned := rEnd.alignByte
        match rAligned.readBits 8 with
        | none => .error .syntaxError
        | some (a0, r1) =>
          match r1.readBits 8 with
          | none => .error .syntaxError
          | some (a1, r2) =>
            match r2.readBits 8 with
            | none => .error .syntaxError
            | some (a2, r3) =>
              match r3.readBits 8 with
              | none => .error .syntaxError
              | some (a3, _) =>
                let expected := a0 * 16777216 + a1 * 65536 + a2 * 256 + a3
                if expected == adler32 out then .ok out
                else .error .syntaxError
    else
      .error .syntaxError

private def paeth (a b c : Nat) : Nat :=
  let pa : Int := Int.natAbs ((b : Int) - (c : Int))
  let pb : Int := Int.natAbs ((a : Int) - (c : Int))
  let pc : Int := Int.natAbs ((a : Int) + (b : Int) - 2 * (c : Int))
  if pa ≤ pb && pa ≤ pc then a
  else if pb ≤ pc then b
  else c

/-- Total PNG Predictor (`Predictor 10..=15`) & TIFF Predictor 2 row decoder. -/
def applyPredictor (data : ByteArray) (predictor colors bpc columns : Nat)
    (maxOut : Nat) : Except ErrorCategory ByteArray :=
  if predictor ≤ 1 then .ok data
  else if predictor ≥ 10 && predictor ≤ 15 then
    let bpp := ((colors * bpc) + 7) / 8
    let bpp' := if bpp == 0 then 1 else bpp
    let rowBytes := (columns * colors * bpc + 7) / 8
    let stride := rowBytes + 1
    if rowBytes == 0 || data.size == 0 then .ok ByteArray.empty
    else
      Id.run do
        let rows := (data.size + stride - 1) / stride
        if rows * rowBytes > maxOut then
          return .error .resourceLimitExceeded
        let mut out := ByteArray.emptyWithCapacity (rows * rowBytes)
        let mut prev := ByteArray.mk (Array.replicate rowBytes 0)
        for r in [0:rows] do
          let base := r * stride
          if base ≥ data.size then break
          let ftype := (data.get! base).toNat
          let mut cur := ByteArray.mk (Array.replicate rowBytes 0)
          for x in [0:rowBytes] do
            let rawB := if base + 1 + x < data.size then (data.get! (base + 1 + x)).toNat else 0
            let left := if x ≥ bpp' then (cur.get! (x - bpp')).toNat else 0
            let up := (prev.get! x).toNat
            let upLeft := if x ≥ bpp' then (prev.get! (x - bpp')).toNat else 0
            let recon :=
              match ftype with
              | 0 => rawB
              | 1 => (rawB + left) % 256
              | 2 => (rawB + up) % 256
              | 3 => (rawB + (left + up) / 2) % 256
              | 4 => (rawB + paeth left up upLeft) % 256
              | _ => rawB
            cur := cur.set! x (UInt8.ofNat recon)
            out := out.push (UInt8.ofNat recon)
          prev := cur
        return .ok out
  else if predictor == 2 then
    -- TIFF horizontal differencing (8-bit common case)
    let rowBytes := (columns * colors * bpc + 7) / 8
    if rowBytes == 0 then .ok ByteArray.empty
    else
      Id.run do
        let mut out := data
        let rows := data.size / rowBytes
        for r in [0:rows] do
          let base := r * rowBytes
          for x in [colors:rowBytes] do
            let prevB := (out.get! (base + x - colors)).toNat
            let curB := (out.get! (base + x)).toNat
            out := out.set! (base + x) (UInt8.ofNat ((curB + prevB) % 256))
        return .ok out
  else
    .error .syntaxError

/-- Pure `ASCIIHexDecode` filter. -/
def decodeAsciiHex (raw : ByteArray) (maxOut : Nat) : Except ErrorCategory ByteArray :=
  Id.run do
    let mut out := ByteArray.empty
    let mut hi : Option Nat := none
    for i in [0:raw.size] do
      let b := (raw.get! i).toNat
      if b == 62 then break -- '>'
      let nib : Option Nat :=
        if 48 ≤ b && b ≤ 57 then some (b - 48)
        else if 65 ≤ b && b ≤ 70 then some (b - 55)
        else if 97 ≤ b && b ≤ 102 then some (b - 87)
        else none
      match nib with
      | some n =>
        match hi with
        | none => hi := some n
        | some h =>
          if out.size + 1 > maxOut then return .error .resourceLimitExceeded
          out := out.push (UInt8.ofNat (h * 16 + n))
          hi := none
      | none =>
        if b == 0 || b == 9 || b == 10 || b == 12 || b == 13 || b == 32 then pure ()
        else return .error .syntaxError
    if let some h := hi then
      if out.size + 1 > maxOut then return .error .resourceLimitExceeded
      out := out.push (UInt8.ofNat (h * 16))
    return .ok out

end PdfSpec.Flate
