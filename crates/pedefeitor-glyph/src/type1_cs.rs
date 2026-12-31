//! Pure-Rust PostScript Type 1 CharString interpreter (Adobe Type 1 Font Format §6)
//! providing exact `seac` composite origin tracking across `flex` / `setcurrentpoint`
//! and standard `OtherSubrs[3]` hint replacement.

use std::collections::HashMap;

use crate::outline::GlyphOutline;

/// Decrypted PostScript Type 1 `/Subrs`, `/CharStrings`, `/Encoding`, and `/FontMatrix` table.
pub struct Type1CharStringTable {
    font_matrix: [f64; 6],
    subrs: Vec<Vec<u8>>,
    charstrings: HashMap<String, Vec<u8>>,
    builtin_encoding: [Option<String>; 256],
}

impl Type1CharStringTable {
    /// Parse a single-subfont (non-CID, non-Multiple-Master) PostScript Type 1 PFA/PFB font.
    /// Returns `None` for CID-keyed or Multiple Master Type 1 fonts (handled by `read-fonts`).
    pub fn parse(raw: &[u8]) -> Option<Self> {
        if raw.len() < 16 {
            return None;
        }
        let (ascii_part, eexec_raw) = split_pfb_or_pfa(raw)?;
        // Bail out to `read-fonts` for CID-keyed or Multiple Master Type 1 fonts.
        if find_bytes(&ascii_part, b"/CIDInit").is_some()
            || find_bytes(&ascii_part, b"/WeightVector").is_some()
            || find_bytes(&ascii_part, b"/Blend").is_some()
        {
            return None;
        }

        let font_matrix =
            parse_font_matrix(&ascii_part).unwrap_or([0.001, 0.0, 0.0, 0.001, 0.0, 0.0]);
        let builtin_encoding = parse_builtin_encoding(&ascii_part);
        let decrypted = decrypt_eexec(&eexec_raw)?;
        if find_bytes(&decrypted, b"/WeightVector").is_some()
            || find_bytes(&decrypted, b"/Blend").is_some()
        {
            return None;
        }

        let len_iv = parse_len_iv(&decrypted).unwrap_or(4);
        let custom_rd = parse_custom_rd_name(&decrypted);
        let subrs = parse_subrs(&decrypted, len_iv, custom_rd.as_deref());
        let charstrings = parse_charstrings(&decrypted, len_iv, custom_rd.as_deref());
        if charstrings.is_empty() {
            return None;
        }

        Some(Self {
            font_matrix,
            subrs,
            charstrings,
            builtin_encoding,
        })
    }

    pub fn builtin_encoding(&self) -> &[Option<String>; 256] {
        &self.builtin_encoding
    }

    pub fn glyph_names(&self) -> impl Iterator<Item = &str> {
        self.charstrings.keys().map(String::as_str)
    }

    pub fn has_glyph(&self, name: &str) -> bool {
        self.charstrings.contains_key(name)
    }

    /// Evaluate a glyph's horizontal advance width in 1/1000 em units from its `hsbw`/`sbw` op.
    pub fn glyph_advance_1000(&self, glyph_name: &str) -> Option<f32> {
        let cs = self.charstrings.get(glyph_name)?;
        let mut dummy = GlyphOutline::default();
        let mut eval = T1Evaluator {
            table: self,
            out: &mut dummy,
            cs_stack: Vec::with_capacity(32),
            ps_stack: Vec::with_capacity(16),
            x: 0.0,
            y: 0.0,
            sbx: 0.0,
            wx: None,
            origin_x: 0.0,
            origin_y: 0.0,
            is_open: false,
            flex_active: false,
            flex_pts: Vec::with_capacity(8),
            in_seac: false,
            steps: 0,
        };
        let _ = eval.eval_bytes(cs, 0);
        eval.wx.map(|w| (w * self.font_matrix[0] * 1000.0) as f32)
    }

    /// Evaluate the Type 1 CharString for `glyph_name` into normalized em coordinates in `out`.
    /// Returns `true` if `glyph_name` exists in `/CharStrings` and was evaluated cleanly.
    pub fn draw_glyph(&self, glyph_name: &str, out: &mut GlyphOutline) -> bool {
        let Some(cs) = self.charstrings.get(glyph_name) else {
            return false;
        };
        let mut eval = T1Evaluator {
            table: self,
            out,
            cs_stack: Vec::with_capacity(32),
            ps_stack: Vec::with_capacity(16),
            x: 0.0,
            y: 0.0,
            sbx: 0.0,
            wx: None,
            origin_x: 0.0,
            origin_y: 0.0,
            is_open: false,
            flex_active: false,
            flex_pts: Vec::with_capacity(8),
            in_seac: false,
            steps: 0,
        };
        if eval.eval_bytes(cs, 0).is_ok() {
            if eval.is_open {
                eval.out.verbs.push(4);
            }
            true
        } else {
            eval.out.verbs.clear();
            eval.out.coords.clear();
            false
        }
    }
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Split PFB (binary tagged segments) or PFA (ASCII/binary) into `(header_ascii, eexec_bytes)`.
fn split_pfb_or_pfa(raw: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    if raw[0] == 0x80 && raw.len() >= 6 && matches!(raw[1], 1 | 2) {
        let mut ascii = Vec::new();
        let mut binary = Vec::new();
        let mut pos = 0usize;
        while pos + 2 <= raw.len() && raw[pos] == 0x80 {
            let seg_type = raw[pos + 1];
            if seg_type == 3 {
                break;
            }
            if pos + 6 > raw.len() {
                break;
            }
            let seg_len =
                u32::from_le_bytes([raw[pos + 2], raw[pos + 3], raw[pos + 4], raw[pos + 5]])
                    as usize;
            pos += 6;
            let end = pos.saturating_add(seg_len).min(raw.len());
            let chunk = &raw[pos..end];
            if seg_type == 1 && binary.is_empty() {
                ascii.extend_from_slice(chunk);
            } else if seg_type == 2 {
                binary.extend_from_slice(chunk);
            }
            pos = end;
        }
        if !binary.is_empty() {
            return Some((ascii, binary));
        }
        // Fallback: some PFBs put hex eexec inside an ASCII segment
        return split_pfa_eexec(&ascii);
    }
    split_pfa_eexec(raw)
}

fn split_pfa_eexec(raw: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let idx = find_bytes(raw, b"eexec")?;
    let mut start = idx + 5;
    // Skip single delimiter / whitespace after `eexec`
    if start < raw.len() && raw[start] == b'\r' {
        start += 1;
        if start < raw.len() && raw[start] == b'\n' {
            start += 1;
        }
    } else if start < raw.len() && matches!(raw[start], b' ' | b'\t' | b'\n') {
        start += 1;
    }
    if start >= raw.len() {
        return None;
    }
    Some((raw[..idx].to_vec(), raw[start..].to_vec()))
}

fn is_hex_digit(b: u8) -> bool {
    b.is_ascii_hexdigit()
}

fn hex_nibble(b: u8) -> u8 {
    match b {
        b'0'..=b'9' => b - b'0',
        b'a'..=b'f' => b - b'a' + 10,
        b'A'..=b'F' => b - b'A' + 10,
        _ => 0,
    }
}

fn decrypt_eexec(raw: &[u8]) -> Option<Vec<u8>> {
    // Adobe Type 1 spec §7.2: if the first 4 non-whitespace bytes are all ASCII hex digits,
    // treat as ASCII-hex encoded eexec; otherwise binary.
    let mut first4 = [0u8; 4];
    let mut n = 0usize;
    let mut first_non_ws = 0usize;
    for (i, &b) in raw.iter().enumerate() {
        if !b.is_ascii_whitespace() {
            if n == 0 {
                first_non_ws = i;
            }
            first4[n] = b;
            n += 1;
            if n == 4 {
                break;
            }
        }
    }
    if n < 4 {
        return None;
    }
    let is_hex = first4.iter().all(|&b| is_hex_digit(b));
    let mut cipher_owned: Vec<u8> = Vec::new();
    let cipher: &[u8] = if is_hex {
        cipher_owned.reserve(raw.len() / 2);
        let mut hi: Option<u8> = None;
        for &b in &raw[first_non_ws..] {
            if is_hex_digit(b) {
                let v = hex_nibble(b);
                if let Some(h) = hi.take() {
                    cipher_owned.push((h << 4) | v);
                } else {
                    hi = Some(v);
                }
            }
        }
        &cipher_owned
    } else {
        raw
    };
    if cipher.len() <= 4 {
        return None;
    }
    let mut r: u16 = 55665;
    let mut out = Vec::with_capacity(cipher.len() - 4);
    for (idx, &byte) in cipher.iter().enumerate() {
        let plain = byte ^ ((r >> 8) as u8);
        r = (byte as u16)
            .wrapping_add(r)
            .wrapping_mul(52845)
            .wrapping_add(22719);
        if idx >= 4 {
            out.push(plain);
        }
    }
    Some(out)
}

fn decrypt_charstring(cipher: &[u8], len_iv: usize) -> Vec<u8> {
    if len_iv == usize::MAX {
        return cipher.to_vec();
    }
    if cipher.len() <= len_iv {
        return Vec::new();
    }
    let mut r: u16 = 4330;
    let mut out = Vec::with_capacity(cipher.len() - len_iv);
    for (idx, &byte) in cipher.iter().enumerate() {
        let plain = byte ^ ((r >> 8) as u8);
        r = (byte as u16)
            .wrapping_add(r)
            .wrapping_mul(52845)
            .wrapping_add(22719);
        if idx >= len_iv {
            out.push(plain);
        }
    }
    out
}

fn parse_font_matrix(ascii: &[u8]) -> Option<[f64; 6]> {
    let idx = find_bytes(ascii, b"/FontMatrix")?;
    let rest = &ascii[idx + 11..];
    let open = rest.iter().position(|&b| b == b'[' || b == b'{')?;
    let close = rest[open + 1..]
        .iter()
        .position(|&b| b == b']' || b == b'}')?;
    let slice = std::str::from_utf8(&rest[open + 1..open + 1 + close]).ok()?;
    let mut nums = [0.0f64; 6];
    let mut count = 0usize;
    for tok in slice.split_whitespace() {
        if count < 6 {
            nums[count] = tok.parse::<f64>().ok()?;
            count += 1;
        }
    }
    (count == 6).then_some(nums)
}

fn parse_len_iv(plain: &[u8]) -> Option<usize> {
    let idx = find_bytes(plain, b"/lenIV")?;
    let rest = &plain[idx + 6..];
    let mut i = 0;
    while i < rest.len() && rest[i].is_ascii_whitespace() {
        i += 1;
    }
    let s = i;
    if i < rest.len() && rest[i] == b'-' {
        i += 1;
    }
    while i < rest.len() && rest[i].is_ascii_digit() {
        i += 1;
    }
    let v = std::str::from_utf8(&rest[s..i]).ok()?.parse::<i32>().ok()?;
    if v < 0 {
        Some(usize::MAX)
    } else {
        Some(v as usize)
    }
}

fn skip_ws_and_comments(data: &[u8], mut i: usize) -> usize {
    while i < data.len() {
        let b = data[i];
        if b.is_ascii_whitespace() || b == 0 {
            i += 1;
        } else if b == b'%' {
            while i < data.len() && data[i] != b'\n' && data[i] != b'\r' {
                i += 1;
            }
        } else {
            break;
        }
    }
    i
}

fn read_ps_token(data: &[u8], start: usize) -> Option<(&[u8], usize)> {
    let i = skip_ws_and_comments(data, start);
    if i >= data.len() {
        return None;
    }
    let mut j = i;
    while j < data.len()
        && !data[j].is_ascii_whitespace()
        && !matches!(
            data[j],
            b'/' | b'[' | b']' | b'{' | b'}' | b'(' | b')' | b'%'
        )
    {
        j += 1;
    }
    if j == i {
        if data[i] == b'/' {
            j = i + 1;
            while j < data.len()
                && !data[j].is_ascii_whitespace()
                && !matches!(
                    data[j],
                    b'/' | b'[' | b']' | b'{' | b'}' | b'(' | b')' | b'%'
                )
            {
                j += 1;
            }
            return Some((&data[i..j], j));
        }
        return Some((&data[i..i + 1], i + 1));
    }
    Some((&data[i..j], j))
}

fn is_rd_token(tok: &[u8], custom_rd: Option<&[u8]>) -> bool {
    tok == b"RD" || tok == b"-|" || custom_rd.is_some_and(|c| tok == c)
}

/// Detect custom binary-readstring operator aliases defined in Type 1 Private dicts
/// (e.g. `/RD {string currentfile exch readstring pop} executeonly def`).
fn parse_custom_rd_name(plain: &[u8]) -> Option<Vec<u8>> {
    let mut pos = 0usize;
    let mut last_name: Option<Vec<u8>> = None;
    let mut in_proc = false;
    let mut saw_readstring = false;
    while let Some((tok, next_pos)) = read_ps_token(plain, pos) {
        pos = next_pos;
        if tok == b"/Subrs" || tok == b"/CharStrings" {
            break;
        }
        if tok.starts_with(b"/") && tok.len() > 1 && !in_proc {
            last_name = Some(tok[1..].to_vec());
        } else if tok == b"{" {
            in_proc = true;
            saw_readstring = false;
        } else if tok == b"}" {
            if in_proc
                && saw_readstring
                && let Some(ref name) = last_name
                && name != b"RD"
                && name != b"-|"
            {
                return Some(name.clone());
            }
            in_proc = false;
        } else if in_proc && tok == b"readstring" {
            saw_readstring = true;
        }
    }
    None
}

/// Parse the ASCII header `/Encoding` table (`StandardEncoding` or `dup <code> /<name> put`).
fn parse_builtin_encoding(ascii: &[u8]) -> [Option<String>; 256] {
    let mut out: [Option<String>; 256] = std::array::from_fn(|_| None);
    let Some(start) = find_bytes(ascii, b"/Encoding") else {
        return out;
    };
    let slice = &ascii[start + 9..];
    let mut pos = 0usize;
    if let Some((first, next)) = read_ps_token(slice, pos) {
        if first == b"StandardEncoding" {
            for code in 0..=255u8 {
                if let Some(name) = crate::cmap::encoding_code_to_name(
                    crate::cmap::SimpleEncodingKind::Standard,
                    code,
                ) {
                    out[code as usize] = Some(name.to_string());
                }
            }
            return out;
        }
        pos = next;
    }
    while let Some((tok, next_pos)) = read_ps_token(slice, pos) {
        pos = next_pos;
        if tok == b"def" || tok == b"readonly" || tok == b"currentdict" {
            break;
        }
        if tok == b"dup" {
            let Some((code_tok, p1)) = read_ps_token(slice, pos) else {
                break;
            };
            let Some((name_tok, p2)) = read_ps_token(slice, p1) else {
                break;
            };
            let Some((put_tok, p3)) = read_ps_token(slice, p2) else {
                break;
            };
            if put_tok == b"put"
                && name_tok.starts_with(b"/")
                && name_tok.len() > 1
                && let Ok(code) = std::str::from_utf8(code_tok).unwrap_or("").parse::<usize>()
                && code < 256
            {
                out[code] = Some(String::from_utf8_lossy(&name_tok[1..]).into_owned());
                pos = p3;
            }
        }
    }
    out
}

fn parse_subrs(plain: &[u8], len_iv: usize, custom_rd: Option<&[u8]>) -> Vec<Vec<u8>> {
    let Some(start_pos) = find_bytes(plain, b"/Subrs") else {
        return Vec::new();
    };
    let end_limit = find_bytes(&plain[start_pos..], b"/CharStrings")
        .map(|off| start_pos + off)
        .unwrap_or(plain.len());
    let slice = &plain[start_pos + 6..end_limit];
    let mut subrs: Vec<Vec<u8>> = Vec::new();
    let mut pos = 0usize;
    while let Some((tok, next_pos)) = read_ps_token(slice, pos) {
        pos = next_pos;
        if tok == b"/Subrs" && !subrs.is_empty() {
            break;
        }
        if tok == b"dup" {
            let Some((idx_tok, p1)) = read_ps_token(slice, pos) else {
                break;
            };
            let Some((len_tok, p2)) = read_ps_token(slice, p1) else {
                break;
            };
            let Some((rd_tok, p3)) = read_ps_token(slice, p2) else {
                break;
            };
            if is_rd_token(rd_tok, custom_rd)
                && let (Ok(idx), Ok(clen)) = (
                    std::str::from_utf8(idx_tok).unwrap_or("").parse::<usize>(),
                    std::str::from_utf8(len_tok).unwrap_or("").parse::<usize>(),
                )
            {
                // Exactly 1 whitespace delimiter follows `RD` / `-|` before binary bytes!
                let bin_start = p3 + 1;
                if bin_start <= slice.len() && bin_start + clen <= slice.len() && idx < 65_536 {
                    if subrs.len() <= idx {
                        subrs.resize(idx + 1, Vec::new());
                    }
                    subrs[idx] = decrypt_charstring(&slice[bin_start..bin_start + clen], len_iv);
                    pos = bin_start + clen;
                    continue;
                }
            }
        }
    }
    subrs
}

fn parse_charstrings(
    plain: &[u8],
    len_iv: usize,
    custom_rd: Option<&[u8]>,
) -> HashMap<String, Vec<u8>> {
    let Some(start_pos) = find_bytes(plain, b"/CharStrings") else {
        return HashMap::new();
    };
    let slice = &plain[start_pos + 12..];
    let mut map = HashMap::new();
    let mut pos = 0usize;
    while let Some((tok, next_pos)) = read_ps_token(slice, pos) {
        pos = next_pos;
        if tok == b"end" || (tok == b"/CharStrings" && !map.is_empty()) {
            break;
        }
        if tok.starts_with(b"/") && tok.len() > 1 {
            let Some((len_tok, p1)) = read_ps_token(slice, pos) else {
                break;
            };
            let Some((rd_tok, p2)) = read_ps_token(slice, p1) else {
                break;
            };
            if is_rd_token(rd_tok, custom_rd)
                && let Ok(clen) = std::str::from_utf8(len_tok).unwrap_or("").parse::<usize>()
            {
                let bin_start = p2 + 1;
                if bin_start <= slice.len() && bin_start + clen <= slice.len() {
                    let gname = String::from_utf8_lossy(&tok[1..]).into_owned();
                    let dec = decrypt_charstring(&slice[bin_start..bin_start + clen], len_iv);
                    map.insert(gname, dec);
                    pos = bin_start + clen;
                    continue;
                }
            }
        }
    }
    map
}

struct T1Evaluator<'a> {
    table: &'a Type1CharStringTable,
    out: &'a mut GlyphOutline,
    cs_stack: Vec<f64>,
    ps_stack: Vec<f64>,
    x: f64,
    y: f64,
    sbx: f64,
    wx: Option<f64>,
    origin_x: f64,
    origin_y: f64,
    is_open: bool,
    flex_active: bool,
    flex_pts: Vec<(f64, f64)>,
    in_seac: bool,
    steps: u32,
}

impl T1Evaluator<'_> {
    #[inline]
    fn tx(&self, x: f64, y: f64) -> (f32, f32) {
        let m = self.table.font_matrix;
        (
            (m[0] * x + m[2] * y + m[4]) as f32,
            (m[1] * x + m[3] * y + m[5]) as f32,
        )
    }

    #[inline]
    fn emit_move(&mut self, x: f64, y: f64) {
        if self.is_open {
            self.out.verbs.push(4);
        }
        self.is_open = true;
        let (px, py) = self.tx(x, y);
        self.out.verbs.push(0);
        self.out.coords.push(px);
        self.out.coords.push(py);
    }

    #[inline]
    fn emit_line(&mut self, x: f64, y: f64) {
        if !self.is_open {
            self.emit_move(self.x, self.y);
        }
        let (px, py) = self.tx(x, y);
        self.out.verbs.push(1);
        self.out.coords.push(px);
        self.out.coords.push(py);
    }

    #[inline]
    fn emit_cubic(&mut self, x1: f64, y1: f64, x2: f64, y2: f64, x3: f64, y3: f64) {
        if !self.is_open {
            self.emit_move(self.x, self.y);
        }
        let (p1x, p1y) = self.tx(x1, y1);
        let (p2x, p2y) = self.tx(x2, y2);
        let (p3x, p3y) = self.tx(x3, y3);
        self.out.verbs.push(3);
        self.out.coords.push(p1x);
        self.out.coords.push(p1y);
        self.out.coords.push(p2x);
        self.out.coords.push(p2y);
        self.out.coords.push(p3x);
        self.out.coords.push(p3y);
    }

    #[inline]
    fn pop_cs(&mut self) -> Result<f64, ()> {
        self.cs_stack.pop().ok_or(())
    }

    fn eval_bytes(&mut self, cs: &[u8], depth: u32) -> Result<(), ()> {
        if depth > 32 {
            return Err(());
        }
        let mut i = 0usize;
        while i < cs.len() {
            self.steps = self.steps.wrapping_add(1);
            if self.steps > 100_000 {
                return Err(());
            }
            let b0 = cs[i];
            i += 1;
            if b0 >= 32 {
                let val = if b0 <= 246 {
                    (b0 as i32 - 139) as f64
                } else if b0 <= 250 {
                    if i >= cs.len() {
                        return Err(());
                    }
                    let b1 = cs[i] as i32;
                    i += 1;
                    ((b0 as i32 - 247) * 256 + b1 + 108) as f64
                } else if b0 <= 254 {
                    if i >= cs.len() {
                        return Err(());
                    }
                    let b1 = cs[i] as i32;
                    i += 1;
                    (-(b0 as i32 - 251) * 256 - b1 - 108) as f64
                } else {
                    if i + 4 > cs.len() {
                        return Err(());
                    }
                    let v = i32::from_be_bytes([cs[i], cs[i + 1], cs[i + 2], cs[i + 3]]);
                    i += 4;
                    v as f64
                };
                if self.cs_stack.len() < 64 {
                    self.cs_stack.push(val);
                }
                continue;
            }
            match b0 {
                1 | 3 => {
                    // hstem / vstem
                    self.cs_stack.clear();
                }
                4 => {
                    // vmoveto
                    let dy = self.pop_cs()?;
                    if self.flex_active {
                        self.flex_pts.push((0.0, dy));
                    } else {
                        self.y += dy;
                        self.emit_move(self.x, self.y);
                    }
                    self.cs_stack.clear();
                }
                5 => {
                    // rlineto
                    let dy = self.pop_cs()?;
                    let dx = self.pop_cs()?;
                    self.x += dx;
                    self.y += dy;
                    self.emit_line(self.x, self.y);
                    self.cs_stack.clear();
                }
                6 => {
                    // hlineto
                    let dx = self.pop_cs()?;
                    self.x += dx;
                    self.emit_line(self.x, self.y);
                    self.cs_stack.clear();
                }
                7 => {
                    // vlineto
                    let dy = self.pop_cs()?;
                    self.y += dy;
                    self.emit_line(self.x, self.y);
                    self.cs_stack.clear();
                }
                8 => {
                    // rrcurveto
                    let dy3 = self.pop_cs()?;
                    let dx3 = self.pop_cs()?;
                    let dy2 = self.pop_cs()?;
                    let dx2 = self.pop_cs()?;
                    let dy1 = self.pop_cs()?;
                    let dx1 = self.pop_cs()?;
                    let x1 = self.x + dx1;
                    let y1 = self.y + dy1;
                    let x2 = x1 + dx2;
                    let y2 = y1 + dy2;
                    let x3 = x2 + dx3;
                    let y3 = y2 + dy3;
                    self.emit_cubic(x1, y1, x2, y2, x3, y3);
                    self.x = x3;
                    self.y = y3;
                    self.cs_stack.clear();
                }
                9 => {
                    // closepath
                    if self.is_open {
                        self.out.verbs.push(4);
                        self.is_open = false;
                    }
                    self.cs_stack.clear();
                }
                10 => {
                    // callsubr
                    let idx = self.pop_cs()?.round() as i32;
                    if idx < 0 || (idx as usize) >= self.table.subrs.len() {
                        return Err(());
                    }
                    let subr = &self.table.subrs[idx as usize];
                    self.eval_bytes(subr, depth + 1)?;
                }
                11 => {
                    // return
                    return Ok(());
                }
                12 => {
                    if i >= cs.len() {
                        return Err(());
                    }
                    let b1 = cs[i];
                    i += 1;
                    match b1 {
                        0..=2 => {
                            // dotsection / vstem3 / hstem3
                            self.cs_stack.clear();
                        }
                        6 => {
                            // seac: asb adx ady bchar achar seac
                            if self.in_seac {
                                return Err(());
                            }
                            let achar = self.pop_cs()?.round() as i32;
                            let bchar = self.pop_cs()?.round() as i32;
                            let ady = self.pop_cs()?;
                            let adx = self.pop_cs()?;
                            let asb = self.pop_cs()?;
                            self.cs_stack.clear();

                            let base_name = standard_encoding_name(bchar).ok_or(())?;
                            let accent_name = standard_encoding_name(achar).ok_or(())?;
                            let base_cs = self.table.charstrings.get(base_name).ok_or(())?;
                            let accent_cs = self.table.charstrings.get(accent_name).ok_or(())?;

                            let saved_sbx = self.sbx;
                            let saved_ox = self.origin_x;
                            let saved_oy = self.origin_y;
                            self.in_seac = true;

                            // 1. Evaluate base character at origin (0, 0)
                            self.origin_x = 0.0;
                            self.origin_y = 0.0;
                            self.x = 0.0;
                            self.y = 0.0;
                            self.sbx = 0.0;
                            self.is_open = false;
                            self.flex_active = false;
                            self.flex_pts.clear();
                            self.eval_bytes(base_cs, depth + 1)?;
                            if self.is_open {
                                self.out.verbs.push(4);
                                self.is_open = false;
                            }

                            // 2. Evaluate accent character at origin (bsb + adx - asb, ady).
                            // Both `hsbw` (+asb) and `setcurrentpoint` (+origin) preserve exact
                            // composite accent placement even across flex curves!
                            let bsb = saved_sbx;
                            self.origin_x = bsb + adx - asb;
                            self.origin_y = ady;
                            self.x = self.origin_x;
                            self.y = self.origin_y;
                            self.sbx = 0.0;
                            self.cs_stack.clear();
                            self.ps_stack.clear();
                            self.flex_active = false;
                            self.flex_pts.clear();
                            self.eval_bytes(accent_cs, depth + 1)?;
                            if self.is_open {
                                self.out.verbs.push(4);
                                self.is_open = false;
                            }

                            self.origin_x = saved_ox;
                            self.origin_y = saved_oy;
                            self.sbx = saved_sbx;
                            self.in_seac = false;
                            return Ok(());
                        }
                        7 => {
                            // sbw: sbx sby wx wy
                            let _wy = self.pop_cs()?;
                            let wx = self.pop_cs()?;
                            let sby = self.pop_cs()?;
                            let sbx = self.pop_cs()?;
                            if self.wx.is_none() {
                                self.wx = Some(wx);
                            }
                            self.sbx = sbx;
                            self.x = self.origin_x + sbx;
                            self.y = self.origin_y + sby;
                            self.cs_stack.clear();
                        }
                        12 => {
                            // div: num1 num2 -> num1/num2
                            let num2 = self.pop_cs()?;
                            let num1 = self.pop_cs()?;
                            if num2 == 0.0 {
                                return Err(());
                            }
                            self.cs_stack.push(num1 / num2);
                        }
                        16 => {
                            // callothersubr: arg1..argn n othersubr#
                            let subr_no = self.pop_cs()?.round() as i32;
                            let n_args = self.pop_cs()?.round().max(0.0) as usize;
                            match subr_no {
                                1 => {
                                    // Begin flex
                                    self.flex_active = true;
                                    self.flex_pts.clear();
                                    for _ in 0..n_args {
                                        let _ = self.cs_stack.pop();
                                    }
                                }
                                2 => {
                                    // Record flex point (already captured in moveto while flex_active)
                                    for _ in 0..n_args {
                                        let _ = self.cs_stack.pop();
                                    }
                                }
                                0 => {
                                    // End flex: `flex_height final_x final_y 3 0 callothersubr`
                                    self.flex_active = false;
                                    if n_args < 3 || self.cs_stack.len() < 3 {
                                        return Err(());
                                    }
                                    let final_y = self.pop_cs()?;
                                    let final_x = self.pop_cs()?;
                                    let _flex_height = self.pop_cs()?;
                                    for _ in 3..n_args {
                                        let _ = self.cs_stack.pop();
                                    }
                                    if self.flex_pts.len() >= 7 {
                                        let (rpx, rpy) = self.flex_pts[0];
                                        let (bcp1x, bcp1y) = self.flex_pts[1];
                                        let (bcp2x, bcp2y) = self.flex_pts[2];
                                        let (p2x, p2y) = self.flex_pts[3];
                                        let (bcp3x, bcp3y) = self.flex_pts[4];
                                        let (bcp4x, bcp4y) = self.flex_pts[5];
                                        let (p3x, p3y) = self.flex_pts[6];

                                        let c1x = self.x + rpx + bcp1x;
                                        let c1y = self.y + rpy + bcp1y;
                                        let c2x = c1x + bcp2x;
                                        let c2y = c1y + bcp2y;
                                        let m_x = c2x + p2x;
                                        let m_y = c2y + p2y;
                                        self.emit_cubic(c1x, c1y, c2x, c2y, m_x, m_y);

                                        let c3x = m_x + bcp3x;
                                        let c3y = m_y + bcp3y;
                                        let c4x = c3x + bcp4x;
                                        let c4y = c3y + bcp4y;
                                        let e_x = c4x + p3x;
                                        let e_y = c4y + p3y;
                                        self.emit_cubic(c3x, c3y, c4x, c4y, e_x, e_y);
                                        self.x = e_x;
                                        self.y = e_y;
                                    }
                                    self.flex_pts.clear();
                                    // Push so `pop pop setcurrentpoint` sets (final_x, final_y)
                                    self.ps_stack.push(final_y);
                                    self.ps_stack.push(final_x);
                                }
                                3 => {
                                    // Hint replacement (`subr_idx 1 3 callothersubr`):
                                    // drop arg and push 3 so `pop callsubr` invokes no-op Subr 3.
                                    for _ in 0..n_args {
                                        let _ = self.cs_stack.pop();
                                    }
                                    self.ps_stack.push(3.0);
                                }
                                _ => {
                                    // Generic PostScript OtherSubr passthrough: move args to PS stack
                                    // in reverse so subsequent `pop`s retrieve them in order.
                                    for _ in 0..n_args {
                                        if let Some(v) = self.cs_stack.pop() {
                                            self.ps_stack.push(v);
                                        }
                                    }
                                }
                            }
                        }
                        17 => {
                            // pop: pop from PostScript stack onto charstring stack
                            let v = self.ps_stack.pop().unwrap_or(0.0);
                            self.cs_stack.push(v);
                        }
                        33 => {
                            // setcurrentpoint: x y (relative to current glyph origin, preserving seac offset!)
                            let y = self.pop_cs()?;
                            let x = self.pop_cs()?;
                            self.x = self.origin_x + x;
                            self.y = self.origin_y + y;
                            self.cs_stack.clear();
                        }
                        _ => {
                            self.cs_stack.clear();
                        }
                    }
                }
                13 => {
                    // hsbw: sbx wx
                    let wx = self.pop_cs()?;
                    let sbx = self.pop_cs()?;
                    if self.wx.is_none() {
                        self.wx = Some(wx);
                    }
                    self.sbx = sbx;
                    self.x = self.origin_x + sbx;
                    self.y = self.origin_y;
                    self.cs_stack.clear();
                }
                14 => {
                    // endchar
                    if self.is_open {
                        self.out.verbs.push(4);
                        self.is_open = false;
                    }
                    self.cs_stack.clear();
                    return Ok(());
                }
                21 => {
                    // rmoveto
                    let dy = self.pop_cs()?;
                    let dx = self.pop_cs()?;
                    if self.flex_active {
                        self.flex_pts.push((dx, dy));
                    } else {
                        self.x += dx;
                        self.y += dy;
                        self.emit_move(self.x, self.y);
                    }
                    self.cs_stack.clear();
                }
                22 => {
                    // hmoveto
                    let dx = self.pop_cs()?;
                    if self.flex_active {
                        self.flex_pts.push((dx, 0.0));
                    } else {
                        self.x += dx;
                        self.emit_move(self.x, self.y);
                    }
                    self.cs_stack.clear();
                }
                30 => {
                    // vhcurveto: dy1 dx2 dy2 dx3
                    let dx3 = self.pop_cs()?;
                    let dy2 = self.pop_cs()?;
                    let dx2 = self.pop_cs()?;
                    let dy1 = self.pop_cs()?;
                    let x1 = self.x;
                    let y1 = self.y + dy1;
                    let x2 = x1 + dx2;
                    let y2 = y1 + dy2;
                    let x3 = x2 + dx3;
                    let y3 = y2;
                    self.emit_cubic(x1, y1, x2, y2, x3, y3);
                    self.x = x3;
                    self.y = y3;
                    self.cs_stack.clear();
                }
                31 => {
                    // hvcurveto: dx1 dx2 dy2 dy3
                    let dy3 = self.pop_cs()?;
                    let dy2 = self.pop_cs()?;
                    let dx2 = self.pop_cs()?;
                    let dx1 = self.pop_cs()?;
                    let x1 = self.x + dx1;
                    let y1 = self.y;
                    let x2 = x1 + dx2;
                    let y2 = y1 + dy2;
                    let x3 = x2;
                    let y3 = y2 + dy3;
                    self.emit_cubic(x1, y1, x2, y2, x3, y3);
                    self.x = x3;
                    self.y = y3;
                    self.cs_stack.clear();
                }
                _ => {
                    self.cs_stack.clear();
                }
            }
        }
        Ok(())
    }
}

/// Adobe Type 1 StandardEncoding byte code -> PostScript glyph name (used by `seac`).
fn standard_encoding_name(code: i32) -> Option<&'static str> {
    match code {
        32 => Some("space"),
        33 => Some("exclam"),
        34 => Some("quotedbl"),
        35 => Some("numbersign"),
        36 => Some("dollar"),
        37 => Some("percent"),
        38 => Some("ampersand"),
        39 => Some("quoteright"),
        40 => Some("parenleft"),
        41 => Some("parenright"),
        42 => Some("asterisk"),
        43 => Some("plus"),
        44 => Some("comma"),
        45 => Some("hyphen"),
        46 => Some("period"),
        47 => Some("slash"),
        48 => Some("zero"),
        49 => Some("one"),
        50 => Some("two"),
        51 => Some("three"),
        52 => Some("four"),
        53 => Some("five"),
        54 => Some("six"),
        55 => Some("seven"),
        56 => Some("eight"),
        57 => Some("nine"),
        58 => Some("colon"),
        59 => Some("semicolon"),
        60 => Some("less"),
        61 => Some("equal"),
        62 => Some("greater"),
        63 => Some("question"),
        64 => Some("at"),
        65 => Some("A"),
        66 => Some("B"),
        67 => Some("C"),
        68 => Some("D"),
        69 => Some("E"),
        70 => Some("F"),
        71 => Some("G"),
        72 => Some("H"),
        73 => Some("I"),
        74 => Some("J"),
        75 => Some("K"),
        76 => Some("L"),
        77 => Some("M"),
        78 => Some("N"),
        79 => Some("O"),
        80 => Some("P"),
        81 => Some("Q"),
        82 => Some("R"),
        83 => Some("S"),
        84 => Some("T"),
        85 => Some("U"),
        86 => Some("V"),
        87 => Some("W"),
        88 => Some("X"),
        89 => Some("Y"),
        90 => Some("Z"),
        91 => Some("bracketleft"),
        92 => Some("backslash"),
        93 => Some("bracketright"),
        94 => Some("asciicircum"),
        95 => Some("underscore"),
        96 => Some("quoteleft"),
        97 => Some("a"),
        98 => Some("b"),
        99 => Some("c"),
        100 => Some("d"),
        101 => Some("e"),
        102 => Some("f"),
        103 => Some("g"),
        104 => Some("h"),
        105 => Some("i"),
        106 => Some("j"),
        107 => Some("k"),
        108 => Some("l"),
        109 => Some("m"),
        110 => Some("n"),
        111 => Some("o"),
        112 => Some("p"),
        113 => Some("q"),
        114 => Some("r"),
        115 => Some("s"),
        116 => Some("t"),
        117 => Some("u"),
        118 => Some("v"),
        119 => Some("w"),
        120 => Some("x"),
        121 => Some("y"),
        122 => Some("z"),
        123 => Some("braceleft"),
        124 => Some("bar"),
        125 => Some("braceright"),
        126 => Some("asciitilde"),
        161 => Some("exclamdown"),
        162 => Some("cent"),
        163 => Some("sterling"),
        164 => Some("fraction"),
        165 => Some("yen"),
        166 => Some("florin"),
        167 => Some("section"),
        168 => Some("currency"),
        169 => Some("quotesingle"),
        170 => Some("quotedblleft"),
        171 => Some("guillemotleft"),
        172 => Some("guilsinglleft"),
        173 => Some("guilsinglright"),
        174 => Some("fi"),
        175 => Some("fl"),
        177 => Some("endash"),
        178 => Some("dagger"),
        179 => Some("daggerdbl"),
        180 => Some("periodcentered"),
        182 => Some("paragraph"),
        183 => Some("bullet"),
        184 => Some("quotesinglbase"),
        185 => Some("quotedblbase"),
        186 => Some("quotedblright"),
        187 => Some("guillemotright"),
        188 => Some("ellipsis"),
        189 => Some("perthousand"),
        191 => Some("questiondown"),
        193 => Some("grave"),
        194 => Some("acute"),
        195 => Some("circumflex"),
        196 => Some("tilde"),
        197 => Some("macron"),
        198 => Some("breve"),
        199 => Some("dotaccent"),
        200 => Some("dieresis"),
        202 => Some("ring"),
        203 => Some("cedilla"),
        205 => Some("hungarumlaut"),
        206 => Some("ogonek"),
        207 => Some("caron"),
        208 => Some("emdash"),
        225 => Some("AE"),
        227 => Some("ordfeminine"),
        232 => Some("Lslash"),
        233 => Some("Oslash"),
        234 => Some("OE"),
        235 => Some("ordmasculine"),
        241 => Some("ae"),
        245 => Some("dotlessi"),
        248 => Some("lslash"),
        249 => Some("oslash"),
        250 => Some("oe"),
        251 => Some("germandbls"),
        _ => None,
    }
}
