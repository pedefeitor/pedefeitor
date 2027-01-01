//! Pre-compiled flat `CMapLut` tables (zero tree walks during text rendering loops)
//! plus PDF standard single-byte encodings (`WinAnsi`, `MacRoman`, `Standard`, `Symbol`, `ZapfDingbats`)
//! and `/ToUnicode` CMap parser.

use std::sync::Arc;

use read_fonts::ps::agl;

/// Flat character-code-to-`GlyphId` lookup table compiled once per font.
#[derive(Debug, Clone)]
pub enum CMapLut {
    /// O(1) 256-entry direct lookup array for simple 1-byte PDF fonts (`Type1`, `TrueType`, `Type3`).
    Simple(Box<[u32; 256]>),
    /// O(1) 2-level page table for 16-bit CID fonts (`pages[cid >> 8][cid & 0xFF]`).
    Cid {
        identity: bool,
        pages: Box<[Option<Box<[u32; 256]>>; 256]>,
    },
}

impl CMapLut {
    pub fn simple(table: [u32; 256]) -> Self {
        Self::Simple(Box::new(table))
    }

    pub fn cid_identity() -> Self {
        Self::Cid {
            identity: true,
            pages: Box::new([const { None }; 256]),
        }
    }

    pub fn cid_from_gid_map(map_bytes: &[u8]) -> Self {
        let mut pages: Box<[Option<Box<[u32; 256]>>; 256]> = Box::new([const { None }; 256]);
        let count = (map_bytes.len() / 2).min(65_536);
        for cid in 0..count {
            let gid = u16::from_be_bytes([map_bytes[cid * 2], map_bytes[cid * 2 + 1]]) as u32;
            if gid != 0 {
                let hi = cid >> 8;
                let lo = cid & 0xFF;
                let page = pages[hi].get_or_insert_with(|| Box::new([0u32; 256]));
                page[lo] = gid;
            }
        }
        Self::Cid {
            identity: false,
            pages,
        }
    }

    /// Build a 2-level O(1) CID->GID lookup table from explicit `(cid, gid)` pairs
    /// (e.g., from a CID-keyed CFF font's `charset` table!).
    pub fn cid_from_pairs(pairs: &[(u16, u32)]) -> Self {
        let mut pages: Box<[Option<Box<[u32; 256]>>; 256]> = Box::new([const { None }; 256]);
        for &(cid, gid) in pairs {
            if gid != 0 {
                let hi = (cid >> 8) as usize;
                let lo = (cid & 0xFF) as usize;
                let page = pages[hi].get_or_insert_with(|| Box::new([0u32; 256]));
                page[lo] = gid;
            }
        }
        Self::Cid {
            identity: false,
            pages,
        }
    }

    /// O(1) branchless/flat lookup: zero tree walks!
    #[inline(always)]
    pub fn map(&self, code: u16) -> u32 {
        match self {
            Self::Simple(tbl) => tbl[(code & 0xFF) as usize],
            Self::Cid { identity, pages } => {
                if *identity {
                    code as u32
                } else {
                    let hi = (code >> 8) as usize;
                    let lo = (code & 0xFF) as usize;
                    pages[hi].as_ref().map_or(0, |p| p[lo])
                }
            }
        }
    }
}

/// PDF single-byte encoding tables mapping byte `0..=255` -> Unicode scalar (or Adobe glyph name).
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum SimpleEncodingKind {
    Standard,
    WinAnsi,
    MacRoman,
    MacExpert,
    Symbol,
    ZapfDingbats,
    BuiltIn,
}

/// Resolve an Adobe glyph name (e.g., `"A"`, `"fi"`, `"uni0041"`, `"u1F600"`, `"a73"`) to Unicode `char`.
pub fn glyph_name_to_char(name: &str) -> Option<char> {
    if let Some(ch) = agl::name_to_char(name) {
        return Some(ch);
    }
    // ZapfDingbats `aNNN` names (PDF Annex D.6)
    if let Some(rest) = name.strip_prefix('a')
        && let Ok(n) = rest.parse::<u16>()
        && let Some(ch) = zapf_a_name_to_unicode(n)
    {
        return Some(ch);
    }
    // `uniXXXX` or `uXXXX` fallback (guard UTF-8 char boundaries on untrusted non-ASCII glyph names!)
    if let Some(hex) = name.strip_prefix("uni")
        && hex.len() >= 4
        && hex.is_char_boundary(4)
        && let Ok(cp) = u32::from_str_radix(&hex[..4], 16)
    {
        return char::from_u32(cp);
    }
    if let Some(hex) = name.strip_prefix('u')
        && (4..=6).contains(&hex.len())
        && let Ok(cp) = u32::from_str_radix(hex, 16)
    {
        return char::from_u32(cp);
    }
    None
}

/// Map a byte code `0..=255` in a standard PDF single-byte encoding to its Unicode codepoint.
pub fn encoding_code_to_unicode(kind: SimpleEncodingKind, code: u8) -> Option<char> {
    match kind {
        SimpleEncodingKind::WinAnsi => win_ansi_to_unicode(code),
        SimpleEncodingKind::MacRoman => mac_roman_to_unicode(code),
        SimpleEncodingKind::Standard
        | SimpleEncodingKind::BuiltIn
        | SimpleEncodingKind::MacExpert => standard_to_unicode(code),
        SimpleEncodingKind::Symbol => symbol_to_unicode(code),
        SimpleEncodingKind::ZapfDingbats => zapf_dingbats_to_unicode(code),
    }
}

/// Map a byte code `0..=255` in a standard PDF single-byte encoding to its PostScript glyph name.
pub fn encoding_code_to_name(kind: SimpleEncodingKind, code: u8) -> Option<&'static str> {
    if let Some(ch) = encoding_code_to_unicode(kind, code) {
        // Fast ASCII direct check for Type 1 / CFF lookup
        return match ch {
            ' ' => Some("space"),
            '!' => Some("exclam"),
            '"' => Some("quotedbl"),
            '#' => Some("numbersign"),
            '$' => Some("dollar"),
            '%' => Some("percent"),
            '&' => Some("ampersand"),
            '\'' => Some("quotesingle"),
            '(' => Some("parenleft"),
            ')' => Some("parenright"),
            '*' => Some("asterisk"),
            '+' => Some("plus"),
            ',' => Some("comma"),
            '-' => Some("hyphen"),
            '.' => Some("period"),
            '/' => Some("slash"),
            ':' => Some("colon"),
            ';' => Some("semicolon"),
            '<' => Some("less"),
            '=' => Some("equal"),
            '>' => Some("greater"),
            '?' => Some("question"),
            '@' => Some("at"),
            '[' => Some("bracketleft"),
            '\\' => Some("backslash"),
            ']' => Some("bracketright"),
            '^' => Some("asciicircum"),
            '_' => Some("underscore"),
            '`' => Some("grave"),
            '{' => Some("braceleft"),
            '|' => Some("bar"),
            '}' => Some("braceright"),
            '~' => Some("asciitilde"),
            '0' => Some("zero"),
            '1' => Some("one"),
            '2' => Some("two"),
            '3' => Some("three"),
            '4' => Some("four"),
            '5' => Some("five"),
            '6' => Some("six"),
            '7' => Some("seven"),
            '8' => Some("eight"),
            '9' => Some("nine"),
            'A' => Some("A"),
            'B' => Some("B"),
            'C' => Some("C"),
            'D' => Some("D"),
            'E' => Some("E"),
            'F' => Some("F"),
            'G' => Some("G"),
            'H' => Some("H"),
            'I' => Some("I"),
            'J' => Some("J"),
            'K' => Some("K"),
            'L' => Some("L"),
            'M' => Some("M"),
            'N' => Some("N"),
            'O' => Some("O"),
            'P' => Some("P"),
            'Q' => Some("Q"),
            'R' => Some("R"),
            'S' => Some("S"),
            'T' => Some("T"),
            'U' => Some("U"),
            'V' => Some("V"),
            'W' => Some("W"),
            'X' => Some("X"),
            'Y' => Some("Y"),
            'Z' => Some("Z"),
            'a' => Some("a"),
            'b' => Some("b"),
            'c' => Some("c"),
            'd' => Some("d"),
            'e' => Some("e"),
            'f' => Some("f"),
            'g' => Some("g"),
            'h' => Some("h"),
            'i' => Some("i"),
            'j' => Some("j"),
            'k' => Some("k"),
            'l' => Some("l"),
            'm' => Some("m"),
            'n' => Some("n"),
            'o' => Some("o"),
            'p' => Some("p"),
            'q' => Some("q"),
            'r' => Some("r"),
            's' => Some("s"),
            't' => Some("t"),
            'u' => Some("u"),
            'v' => Some("v"),
            'w' => Some("w"),
            'x' => Some("x"),
            'y' => Some("y"),
            'z' => Some("z"),
            _ => None,
        };
    }
    None
}

fn win_ansi_to_unicode(b: u8) -> Option<char> {
    const CP1252_HIGH: [u16; 32] = [
        0x20AC, 0x0000, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021, 0x02C6, 0x2030, 0x0160,
        0x2039, 0x0152, 0x0000, 0x017D, 0x0000, 0x0000, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022,
        0x2013, 0x2014, 0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0x0000, 0x017E, 0x0178,
    ];
    if (0x80..=0x9F).contains(&b) {
        let u = CP1252_HIGH[(b - 0x80) as usize];
        if u != 0 {
            char::from_u32(u as u32)
        } else {
            None
        }
    } else if b >= 0x20 {
        char::from_u32(b as u32)
    } else {
        None
    }
}

fn mac_roman_to_unicode(b: u8) -> Option<char> {
    const MAC_HIGH: [u16; 128] = [
        0x00C4, 0x00C5, 0x00C7, 0x00C9, 0x00D1, 0x00D6, 0x00DC, 0x00E1, 0x00E0, 0x00E2, 0x00E4,
        0x00E3, 0x00E5, 0x00E7, 0x00E9, 0x00E8, 0x00EA, 0x00EB, 0x00ED, 0x00EC, 0x00EE, 0x00EF,
        0x00F1, 0x00F3, 0x00F2, 0x00F4, 0x00F6, 0x00F5, 0x00FA, 0x00F9, 0x00FB, 0x00FC, 0x2020,
        0x00B0, 0x00A2, 0x00A3, 0x00A7, 0x2022, 0x00B6, 0x00DF, 0x00AE, 0x00A9, 0x2122, 0x00B4,
        0x00A8, 0x2260, 0x00C6, 0x00D8, 0x221E, 0x00B1, 0x2264, 0x2265, 0x00A5, 0x00B5, 0x2202,
        0x2211, 0x220F, 0x03C0, 0x222B, 0x00AA, 0x00BA, 0x03A9, 0x00E6, 0x00F8, 0x00BF, 0x00A1,
        0x00AC, 0x221A, 0x0192, 0x2248, 0x2206, 0x00AB, 0x00BB, 0x2026, 0x00A0, 0x00C0, 0x00C3,
        0x00D5, 0x0152, 0x0153, 0x2013, 0x2014, 0x201C, 0x201D, 0x2018, 0x2019, 0x00F7, 0x25CA,
        0x00FF, 0x0178, 0x2044, 0x20AC, 0x2039, 0x203A, 0xFB01, 0xFB02, 0x2021, 0x00B7, 0x201A,
        0x201E, 0x2030, 0x00C2, 0x00CA, 0x00C1, 0x00CB, 0x00C8, 0x00CD, 0x00CE, 0x00CF, 0x00CC,
        0x00D3, 0x00D4, 0xF8FF, 0x00D2, 0x00DA, 0x00DB, 0x00D9, 0x0131, 0x02C6, 0x02DC, 0x00AF,
        0x02D8, 0x02D9, 0x02DA, 0x00B8, 0x02DD, 0x02DB, 0x02C7,
    ];
    if b >= 0x80 {
        char::from_u32(MAC_HIGH[(b - 0x80) as usize] as u32)
    } else if b >= 0x20 {
        char::from_u32(b as u32)
    } else {
        None
    }
}

fn standard_to_unicode(b: u8) -> Option<char> {
    match b {
        0x27 => Some('\u{2019}'),
        0x60 => Some('\u{2018}'),
        0xA1 => Some('\u{00A1}'),
        0xA2 => Some('\u{00A2}'),
        0xA3 => Some('\u{00A3}'),
        0xA4 => Some('\u{2044}'),
        0xA5 => Some('\u{00A5}'),
        0xA6 => Some('\u{0192}'),
        0xA7 => Some('\u{00A7}'),
        0xA8 => Some('\u{00A4}'),
        0xA9 => Some('\''),
        0xAA => Some('\u{201C}'),
        0xAB => Some('\u{00AB}'),
        0xAC => Some('\u{2039}'),
        0xAD => Some('\u{203A}'),
        0xAE => Some('\u{FB01}'),
        0xAF => Some('\u{FB02}'),
        0xB1 => Some('\u{2013}'),
        0xB2 => Some('\u{2020}'),
        0xB3 => Some('\u{2021}'),
        0xB4 => Some('\u{00B7}'),
        0xB6 => Some('\u{00B6}'),
        0xB7 => Some('\u{2022}'),
        0xB8 => Some('\u{201A}'),
        0xB9 => Some('\u{201E}'),
        0xBA => Some('\u{201D}'),
        0xBB => Some('\u{00BB}'),
        0xBC => Some('\u{2026}'),
        0xBD => Some('\u{2030}'),
        0xBF => Some('\u{00BF}'),
        0xD0 => Some('\u{2014}'),
        0xE1 => Some('\u{00C6}'),
        0xE3 => Some('\u{00AA}'),
        0xE8 => Some('\u{0141}'),
        0xE9 => Some('\u{00D8}'),
        0xEA => Some('\u{0152}'),
        0xEB => Some('\u{00BA}'),
        0xF1 => Some('\u{00E6}'),
        0xF5 => Some('\u{0131}'),
        0xF8 => Some('\u{0142}'),
        0xF9 => Some('\u{00F8}'),
        0xFA => Some('\u{0153}'),
        0xFB => Some('\u{00DF}'),
        0x20..=0x7E => char::from_u32(b as u32),
        _ => win_ansi_to_unicode(b),
    }
}

fn symbol_to_unicode(b: u8) -> Option<char> {
    let cp = match b {
        0x20 => 0x0020,
        0x21 => 0x0021,
        0x22 => 0x2200,
        0x23 => 0x0023,
        0x24 => 0x2203,
        0x25 => 0x0025,
        0x26 => 0x0026,
        0x27 => 0x220B,
        0x28 => 0x0028,
        0x29 => 0x0029,
        0x2A => 0x2217,
        0x2B => 0x002B,
        0x2C => 0x002C,
        0x2D => 0x2212,
        0x2E => 0x002E,
        0x2F => 0x002F,
        0x30..=0x39 => b as u32,
        0x41 => 0x0391,
        0x42 => 0x0392,
        0x43 => 0x03A7,
        0x44 => 0x0394,
        0x45 => 0x0395,
        0x46 => 0x03A6,
        0x47 => 0x0393,
        0x48 => 0x0397,
        0x49 => 0x0399,
        0x4B => 0x039A,
        0x4C => 0x039B,
        0x4D => 0x039C,
        0x4E => 0x039D,
        0x4F => 0x039F,
        0x50 => 0x03A0,
        0x51 => 0x0398,
        0x52 => 0x03A1,
        0x53 => 0x03A3,
        0x54 => 0x03A4,
        0x55 => 0x03A5,
        0x57 => 0x03A9,
        0x58 => 0x039E,
        0x59 => 0x03A8,
        0x5A => 0x0396,
        0x61 => 0x03B1,
        0x62 => 0x03B2,
        0x63 => 0x03C7,
        0x64 => 0x03B4,
        0x65 => 0x03B5,
        0x66 => 0x03C6,
        0x67 => 0x03B3,
        0x68 => 0x03B7,
        0x69 => 0x03B9,
        0x6B => 0x03BA,
        0x6C => 0x03BB,
        0x6D => 0x03BC,
        0x6E => 0x03BD,
        0x6F => 0x03BF,
        0x70 => 0x03C0,
        0x71 => 0x03B8,
        0x72 => 0x03C1,
        0x73 => 0x03C3,
        0x74 => 0x03C4,
        0x75 => 0x03C5,
        0x77 => 0x03C9,
        0x78 => 0x03BE,
        0x79 => 0x03C8,
        0x7A => 0x03B6,
        0xA3 => 0x2264,
        0xA5 => 0x221E,
        0xB0 => 0x00B0,
        0xB1 => 0x00B1,
        0xB3 => 0x2265,
        0xB4 => 0x00D7,
        0xB5 => 0x221D,
        0xB6 => 0x2202,
        0xB7 => 0x2022,
        0xB8 => 0x00F7,
        0xB9 => 0x2260,
        0xBA => 0x2261,
        0xBB => 0x2248,
        0xD6 => 0x221A,
        0xE5 => 0x2211,
        0xF2 => 0x222B,
        _ => return None,
    };
    char::from_u32(cp)
}

fn zapf_dingbats_to_unicode(b: u8) -> Option<char> {
    if (0x21..=0x7E).contains(&b) {
        return char::from_u32(0x2700 + (b as u32 - 0x20));
    }
    if b == 0x20 {
        return Some(' ');
    }
    None
}

fn zapf_a_name_to_unicode(n: u16) -> Option<char> {
    if (1..=206).contains(&n) {
        char::from_u32(0x2700 + (n as u32))
    } else {
        None
    }
}

/// Tokenize a PDF `/ToUnicode` CMap stream properly around `<<`, `>>`, `<...>`, `(str)`, `[`, `]`,
/// `%comments`, and whitespace so compact entries like `<0001><0041>` or `[<0041><0042>]` and
/// Adobe dictionary headers like `<< /Registry (Adobe) /Ordering (UCS) /Supplement 0 >>` parse
/// reliably with guaranteed forward progress on every input byte.
fn next_to_unicode_token<'a>(bytes: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
    let n = bytes.len();
    loop {
        while *pos < n && (bytes[*pos].is_ascii_whitespace() || bytes[*pos] == 0) {
            *pos += 1;
        }
        if *pos >= n {
            return None;
        }
        if bytes[*pos] == b'%' {
            while *pos < n && bytes[*pos] != b'\n' && bytes[*pos] != b'\r' {
                *pos += 1;
            }
            continue;
        }
        break;
    }
    let start = *pos;
    match bytes[start] {
        b'<' if start + 1 < n && bytes[start + 1] == b'<' => {
            *pos += 2;
            Some(&bytes[start..*pos])
        }
        b'<' => {
            *pos += 1;
            while *pos < n && bytes[*pos] != b'>' {
                *pos += 1;
            }
            if *pos < n {
                *pos += 1;
            }
            Some(&bytes[start..*pos])
        }
        b'>' if start + 1 < n && bytes[start + 1] == b'>' => {
            *pos += 2;
            Some(&bytes[start..*pos])
        }
        b'>' | b'[' | b']' => {
            *pos += 1;
            Some(&bytes[start..*pos])
        }
        b'(' => {
            *pos += 1;
            let mut depth = 1u32;
            while *pos < n && depth > 0 {
                match bytes[*pos] {
                    b'\\' => {
                        *pos = (*pos + 2).min(n);
                    }
                    b'(' => {
                        depth += 1;
                        *pos += 1;
                    }
                    b')' => {
                        depth -= 1;
                        *pos += 1;
                    }
                    _ => {
                        *pos += 1;
                    }
                }
            }
            Some(&bytes[start..*pos])
        }
        _ => {
            while *pos < n
                && !bytes[*pos].is_ascii_whitespace()
                && !matches!(bytes[*pos], b'<' | b'>' | b'[' | b']' | b'(' | b'%' | 0)
            {
                *pos += 1;
            }
            if *pos == start {
                *pos += 1;
            }
            Some(&bytes[start..*pos])
        }
    }
}

fn parse_hex_bytes_u32(tok: &[u8]) -> Option<u32> {
    if tok.first() != Some(&b'<') || tok.last() != Some(&b'>') {
        return None;
    }
    let mut val = 0u32;
    let mut digits = 0usize;
    for &b in &tok[1..tok.len() - 1] {
        if b.is_ascii_whitespace() {
            continue;
        }
        let nib = match b {
            b'0'..=b'9' => (b - b'0') as u32,
            b'a'..=b'f' => (b - b'a' + 10) as u32,
            b'A'..=b'F' => (b - b'A' + 10) as u32,
            _ => return None,
        };
        if digits >= 8 {
            return None;
        }
        val = (val << 4) | nib;
        digits += 1;
    }
    (digits > 0).then_some(val)
}

/// Decode a UTF-16BE hex string `<XXXX>` (or surrogate pair `<D8XXDCXX>` / ligature) into its
/// primary Unicode scalar value.
fn parse_utf16be_hex_char(tok: &[u8]) -> Option<char> {
    if tok.first() != Some(&b'<') || tok.last() != Some(&b'>') {
        return None;
    }
    let mut hex = Vec::with_capacity(8);
    for &b in &tok[1..tok.len() - 1] {
        if b.is_ascii_whitespace() {
            continue;
        }
        let nib = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => return None,
        };
        hex.push(nib);
    }
    if hex.is_empty() {
        return None;
    }
    if hex.len() <= 4 {
        let mut v = 0u32;
        for d in hex {
            v = (v << 4) | (d as u32);
        }
        return char::from_u32(v);
    }
    // 2+ UTF-16BE code units: decode surrogate pair or take first BMP scalar.
    let u0 =
        ((hex[0] as u32) << 12) | ((hex[1] as u32) << 8) | ((hex[2] as u32) << 4) | (hex[3] as u32);
    if (0xD800..=0xDBFF).contains(&u0) && hex.len() >= 8 {
        let u1 = ((hex[4] as u32) << 12)
            | ((hex[5] as u32) << 8)
            | ((hex[6] as u32) << 4)
            | (hex[7] as u32);
        if (0xDC00..=0xDFFF).contains(&u1) {
            return char::from_u32(0x10000 + ((u0 - 0xD800) << 10) + (u1 - 0xDC00));
        }
    }
    char::from_u32(u0)
}

/// Parse a PDF `/ToUnicode` CMap stream (`beginbfchar` / `beginbfrange`) into flat `(code -> char)` entries.
pub fn parse_to_unicode_cmap(bytes: &[u8]) -> Vec<(u16, char)> {
    let mut out = Vec::new();
    let capped = &bytes[..bytes.len().min(4 * 1024 * 1024)];
    let mut tokens: Vec<&[u8]> = Vec::new();
    let mut pos = 0usize;
    while tokens.len() < 262_144 {
        let Some(tok) = next_to_unicode_token(capped, &mut pos) else {
            break;
        };
        tokens.push(tok);
    }
    let mut i = 0usize;
    while i < tokens.len() {
        if tokens[i] == b"beginbfchar" {
            i += 1;
            while i + 1 < tokens.len() && tokens[i] != b"endbfchar" {
                if let (Some(src), Some(ch)) = (
                    parse_hex_bytes_u32(tokens[i]),
                    parse_utf16be_hex_char(tokens[i + 1]),
                ) {
                    out.push((src as u16, ch));
                }
                i += 2;
            }
        } else if tokens[i] == b"beginbfrange" {
            i += 1;
            while i + 2 < tokens.len() && tokens[i] != b"endbfrange" {
                if let (Some(lo), Some(hi)) = (
                    parse_hex_bytes_u32(tokens[i]),
                    parse_hex_bytes_u32(tokens[i + 1]),
                ) {
                    if tokens[i + 2] == b"[" {
                        let mut code = lo;
                        let mut j = i + 3;
                        while j < tokens.len() && tokens[j] != b"]" {
                            if let Some(ch) = parse_utf16be_hex_char(tokens[j])
                                && code <= hi
                            {
                                out.push((code as u16, ch));
                                code = code.saturating_add(1);
                            }
                            j += 1;
                        }
                        i = if j < tokens.len() { j + 1 } else { j };
                        continue;
                    } else if let Some(dst_start_ch) = parse_utf16be_hex_char(tokens[i + 2]) {
                        let dst_start = dst_start_ch as u32;
                        let span = hi.saturating_sub(lo).min(4096);
                        for off in 0..=span {
                            if let Some(ch) = char::from_u32(dst_start + off) {
                                out.push(((lo + off) as u16, ch));
                            }
                        }
                    }
                }
                i += 3;
            }
        } else {
            i += 1;
        }
    }
    out
}

/// Parsed Type 0 `/Encoding` CMap stream (`begincodespacerange`, `begincidchar`, `begincidrange`,
/// `beginnotdefchar`, `beginnotdefrange`, `/WMode`, and `/UseCMap` / `usecmap` inheritance).
#[derive(Debug, Clone, Default)]
pub struct Type0CMap {
    /// Codespace ranges `(byte_len, lo_code, hi_code)` for variable-length decoding.
    pub codespaces: Vec<(u8, u32, u32)>,
    /// Explicit `(code, byte_len) -> cid` ranges `(byte_len, lo_code, hi_code, cid_start)`.
    pub cid_ranges: Vec<(u8, u32, u32, u16)>,
    /// `beginnotdefchar` / `beginnotdefrange` constant-CID fallback ranges `(byte_len, lo, hi, cid)`.
    /// Per ISO 32000-1 §9.7.6.3, every code in `lo..=hi` maps to the exact constant `cid`.
    pub notdef_ranges: Vec<(u8, u32, u32, u16)>,
    /// Writing mode (`0` = horizontal, `1` = vertical).
    pub wmode: u8,
    /// True when `/WMode` was explicitly specified in this CMap (otherwise inherited from parent).
    pub wmode_explicit: bool,
    /// Optional parent CMap name referenced via `/Name usecmap` inside the CMap stream body.
    pub use_cmap_name: Option<String>,
    /// Optional inherited parent CMap (`/UseCMap` stream or predefined Adobe CMap).
    pub parent: Option<Arc<Type0CMap>>,
    /// True when `cid_ranges` is strictly sorted and disjoint by `(byte_len, lo_code)` for O(log N) lookup.
    cid_sorted: bool,
}

impl Type0CMap {
    /// Construct a pre-sorted, disjoint `Type0CMap` (e.g. from compiled Adobe CMap tables)
    /// enabling O(log N) binary-search lookups.
    pub fn from_sorted_parts(
        codespaces: Vec<(u8, u32, u32)>,
        cid_ranges: Vec<(u8, u32, u32, u16)>,
        notdef_ranges: Vec<(u8, u32, u32, u16)>,
        wmode: u8,
        parent: Option<Arc<Type0CMap>>,
    ) -> Self {
        Self {
            codespaces,
            cid_ranges,
            notdef_ranges,
            wmode,
            wmode_explicit: true,
            use_cmap_name: None,
            parent,
            cid_sorted: true,
        }
    }

    /// Attach a parent CMap (`/UseCMap` / `usecmap`), inheriting `wmode` if not explicitly set.
    pub fn set_parent(&mut self, parent: Arc<Type0CMap>) {
        if !self.wmode_explicit {
            self.wmode = parent.wmode;
        }
        self.parent = Some(parent);
    }

    /// Sort and normalize `cid_ranges` into strictly disjoint runs (later entries win on overlap)
    /// so `lookup_cid` runs in O(log R) via binary search.
    pub fn sort_cid_ranges(&mut self) {
        if self.cid_ranges.len() <= 1 {
            self.cid_sorted = true;
            return;
        }
        // Preserve definition order for equal `(blen, lo)` so later entries override earlier ones.
        let mut indexed: Vec<(usize, u8, u32, u32, u16)> = self
            .cid_ranges
            .iter()
            .enumerate()
            .map(|(i, &(bl, lo, hi, cid))| (i, bl, lo, hi, cid))
            .collect();
        indexed.sort_by_key(|&(i, bl, lo, _, _)| (bl, lo, i));

        let mut disjoint: Vec<(u8, u32, u32, u16)> = Vec::with_capacity(indexed.len());
        for (_, bl, lo, hi, cid) in indexed {
            if lo > hi {
                continue;
            }
            if let Some(last) = disjoint.last().copied()
                && last.0 == bl
                && lo <= last.2
            {
                disjoint.pop();
                if last.1 < lo {
                    disjoint.push((bl, last.1, lo - 1, last.3));
                }
                disjoint.push((bl, lo, hi, cid));
                if last.2 > hi {
                    let rem_cid = last.3.wrapping_add((hi + 1 - last.1) as u16);
                    disjoint.push((bl, hi + 1, last.2, rem_cid));
                }
                // Keep suffix sorted for subsequent merges
                let tail_start = disjoint.len().saturating_sub(3);
                disjoint[tail_start..].sort_by_key(|&(b, l, _, _)| (b, l));
            } else {
                disjoint.push((bl, lo, hi, cid));
            }
        }
        self.cid_ranges = disjoint;
        self.cid_sorted = true;
    }

    /// Decode the next character code from `bytes[pos..]`, returning `(cid, consumed_bytes)`.
    pub fn decode_next(&self, bytes: &[u8]) -> (u16, usize) {
        if bytes.is_empty() {
            return (0, 0);
        }
        // Match longest valid codespace range (1..=4 bytes) across this CMap and inherited parents.
        let mut matched_len = 0usize;
        let mut matched_code = 0u32;
        let mut has_1byte_cs = false;
        let mut cur = Some(self);
        let mut depth = 0u32;
        while let Some(cm) = cur {
            if depth >= 16 {
                break;
            }
            depth += 1;
            for &(blen, lo, hi) in &cm.codespaces {
                let n = blen as usize;
                if n == 1 {
                    has_1byte_cs = true;
                }
                if n == 0 || n > bytes.len() || n > 4 {
                    continue;
                }
                let mut val = 0u32;
                for &b in &bytes[..n] {
                    val = (val << 8) | (b as u32);
                }
                // Per PDF spec 9.7.6.2, each byte of `val` must fall between corresponding bytes of `lo` and `hi`.
                let mut ok = true;
                for k in 0..n {
                    let shift = (n - 1 - k) * 8;
                    let bv = (val >> shift) & 0xFF;
                    let blo = (lo >> shift) & 0xFF;
                    let bhi = (hi >> shift) & 0xFF;
                    if bv < blo || bv > bhi {
                        ok = false;
                        break;
                    }
                }
                if ok && n > matched_len {
                    matched_len = n;
                    matched_code = val;
                }
            }
            cur = cm.parent.as_deref();
        }
        if matched_len == 0 {
            matched_len = if has_1byte_cs || bytes.len() < 2 {
                1
            } else {
                2
            };
            matched_code = if matched_len == 2 {
                u16::from_be_bytes([bytes[0], bytes[1]]) as u32
            } else {
                bytes[0] as u32
            };
        }
        let cid = self
            .lookup_cid(matched_len as u8, matched_code)
            .unwrap_or(0);
        (cid, matched_len)
    }

    #[inline]
    fn lookup_cid_local(&self, byte_len: u8, code: u32) -> Option<u16> {
        if self.cid_sorted {
            let idx = self
                .cid_ranges
                .partition_point(|&(bl, lo, _, _)| (bl, lo) <= (byte_len, code));
            if idx > 0 {
                let (bl, lo, hi, cid_start) = self.cid_ranges[idx - 1];
                if bl == byte_len && code >= lo && code <= hi {
                    return Some(cid_start.wrapping_add((code - lo) as u16));
                }
            }
            return None;
        }
        for &(blen, lo, hi, cid_start) in &self.cid_ranges {
            if blen == byte_len && code >= lo && code <= hi {
                return Some(cid_start.wrapping_add((code - lo) as u16));
            }
        }
        None
    }

    #[inline]
    fn lookup_notdef_local(&self, byte_len: u8, code: u32) -> Option<u16> {
        for &(blen, lo, hi, cid) in &self.notdef_ranges {
            if blen == byte_len && code >= lo && code <= hi {
                return Some(cid);
            }
        }
        None
    }

    pub fn lookup_cid(&self, byte_len: u8, code: u32) -> Option<u16> {
        // Pass 1: check explicit cidchar/cidrange mappings down the inheritance chain (child wins).
        let mut cur = Some(self);
        let mut depth = 0u32;
        while let Some(cm) = cur {
            if depth >= 16 {
                break;
            }
            depth += 1;
            if let Some(cid) = cm.lookup_cid_local(byte_len, code) {
                return Some(cid);
            }
            cur = cm.parent.as_deref();
        }
        // Pass 2: check notdefchar/notdefrange constant-CID fallbacks down the inheritance chain.
        let mut cur = Some(self);
        let mut depth = 0u32;
        while let Some(cm) = cur {
            if depth >= 16 {
                break;
            }
            depth += 1;
            if let Some(cid) = cm.lookup_notdef_local(byte_len, code) {
                return Some(cid);
            }
            cur = cm.parent.as_deref();
        }
        None
    }
}

fn parse_hex_with_len(tok: &str) -> Option<(u8, u32)> {
    let trimmed = tok.trim_matches(|c| c == '<' || c == '>');
    if trimmed.is_empty() || trimmed.len() > 8 {
        return None;
    }
    let byte_len = trimmed.len().div_ceil(2) as u8;
    let val = u32::from_str_radix(trimmed, 16).ok()?;
    Some((byte_len, val))
}

/// Parse a PDF Type 0 CMap stream (`begincodespacerange`, `begincidchar`, `begincidrange`, `/WMode`).
pub fn parse_type0_cmap_stream(bytes: &[u8]) -> Type0CMap {
    let mut cmap = Type0CMap::default();
    let capped = &bytes[..bytes.len().min(2 * 1024 * 1024)];
    let text = String::from_utf8_lossy(capped);
    // Split keeping `<...>` as separate tokens even when adjacent (`<00><FF>`)!
    let mut tokens: Vec<&str> = Vec::new();
    let mut i = 0usize;
    let b = text.as_bytes();
    while i < b.len() && tokens.len() < 262_144 {
        while i < b.len() && (b[i].is_ascii_whitespace() || b[i] == 0) {
            i += 1;
        }
        if i >= b.len() {
            break;
        }
        if b[i] == b'%' {
            while i < b.len() && b[i] != b'\n' && b[i] != b'\r' {
                i += 1;
            }
            continue;
        }
        if b[i] == b'<' {
            let s = i;
            if i + 1 < b.len() && b[i + 1] == b'<' {
                i += 2;
                tokens.push(&text[s..i]);
            } else {
                i += 1;
                while i < b.len() && b[i] != b'>' {
                    i += 1;
                }
                if i < b.len() {
                    i += 1;
                }
                tokens.push(&text[s..i]);
            }
        } else if b[i] == b'>' {
            i += if i + 1 < b.len() && b[i + 1] == b'>' {
                2
            } else {
                1
            };
        } else {
            let s = i;
            while i < b.len() && !b[i].is_ascii_whitespace() && b[i] != b'<' && b[i] != b'>' {
                i += 1;
            }
            if i == s {
                i += 1;
            } else {
                tokens.push(&text[s..i]);
            }
        }
    }

    let mut idx = 0usize;
    while idx < tokens.len() {
        match tokens[idx] {
            "/WMode" if idx + 1 < tokens.len() => {
                if let Ok(m) = tokens[idx + 1].parse::<u8>() {
                    cmap.wmode = m;
                    cmap.wmode_explicit = true;
                }
                idx += 2;
            }
            "usecmap" => {
                if idx > 0
                    && let Some(parent_name) = tokens[idx - 1].strip_prefix('/')
                    && !parent_name.is_empty()
                {
                    cmap.use_cmap_name = Some(parent_name.to_string());
                }
                idx += 1;
            }
            "begincodespacerange" => {
                idx += 1;
                while idx + 1 < tokens.len() && tokens[idx] != "endcodespacerange" {
                    if let (Some((l1, lo)), Some((l2, hi))) = (
                        parse_hex_with_len(tokens[idx]),
                        parse_hex_with_len(tokens[idx + 1]),
                    ) {
                        cmap.codespaces.push((l1.max(l2), lo, hi));
                    }
                    idx += 2;
                }
            }
            "begincidchar" => {
                idx += 1;
                while idx + 1 < tokens.len() && tokens[idx] != "endcidchar" {
                    if let (Some((blen, code)), Ok(cid)) = (
                        parse_hex_with_len(tokens[idx]),
                        tokens[idx + 1].parse::<u32>(),
                    ) {
                        cmap.cid_ranges.push((blen, code, code, cid as u16));
                    }
                    idx += 2;
                }
            }
            "begincidrange" => {
                idx += 1;
                while idx + 2 < tokens.len() && tokens[idx] != "endcidrange" {
                    if let (Some((l1, lo)), Some((l2, hi)), Ok(cid)) = (
                        parse_hex_with_len(tokens[idx]),
                        parse_hex_with_len(tokens[idx + 1]),
                        tokens[idx + 2].parse::<u32>(),
                    ) {
                        cmap.cid_ranges.push((l1.max(l2), lo, hi, cid as u16));
                    }
                    idx += 3;
                }
            }
            "beginnotdefchar" => {
                idx += 1;
                while idx + 1 < tokens.len() && tokens[idx] != "endnotdefchar" {
                    if let (Some((blen, code)), Ok(cid)) = (
                        parse_hex_with_len(tokens[idx]),
                        tokens[idx + 1].parse::<u32>(),
                    ) {
                        cmap.notdef_ranges.push((blen, code, code, cid as u16));
                    }
                    idx += 2;
                }
            }
            "beginnotdefrange" => {
                idx += 1;
                while idx + 2 < tokens.len() && tokens[idx] != "endnotdefrange" {
                    if let (Some((l1, lo)), Some((l2, hi)), Ok(cid)) = (
                        parse_hex_with_len(tokens[idx]),
                        parse_hex_with_len(tokens[idx + 1]),
                        tokens[idx + 2].parse::<u32>(),
                    ) {
                        cmap.notdef_ranges.push((l1.max(l2), lo, hi, cid as u16));
                    }
                    idx += 3;
                }
            }
            _ => idx += 1,
        }
    }
    cmap.sort_cid_ranges();
    cmap
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn to_unicode_cmap_handles_adobe_dict_headers_and_stray_angle_brackets() {
        // Real Adobe/InDesign ToUnicode CMap pattern (`<< /Registry (Adobe) ... >>`)
        // previously caused an infinite loop on the trailing `>` of `>>`.
        let adobe_cmap = br#"/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
/CIDSystemInfo
<< /Registry (Adobe)
/Ordering (UCS) /Supplement 0 >> def
/CMapName /Adobe-Identity-UCS def
/CMapType 2 def
1 begincodespacerange
<0000> <FFFF>
endcodespacerange
3 beginbfchar
<20> <0020>
<97><2014>
<E9> <00E9>
endbfchar
2 beginbfrange
<41> <43> <0041>
<61> <62> [<0061><0062>]
endbfrange
endcmap"#;
        let entries = parse_to_unicode_cmap(adobe_cmap);
        assert_eq!(
            entries,
            vec![
                (0x20, ' '),
                (0x97, '\u{2014}'),
                (0xE9, '\u{00E9}'),
                (0x41, 'A'),
                (0x42, 'B'),
                (0x43, 'C'),
                (0x61, 'a'),
                (0x62, 'b'),
            ]
        );

        // Malformed / adversarial inputs with stray `>`, `>>`, unclosed `<`, or nested `(` must
        // always terminate cleanly without looping or over-allocating.
        assert!(parse_to_unicode_cmap(b">>> <<< (unclosed \\) > <").is_empty());
        assert_eq!(
            parse_to_unicode_cmap(b">>> beginbfchar <01><0041> endbfchar >>>"),
            vec![(1, 'A')]
        );
    }

    #[test]
    fn type0_cmap_usecmap_and_notdefrange() {
        let parent = Arc::new(parse_type0_cmap_stream(
            b"1 begincodespacerange <0000> <FFFF> endcodespacerange
              1 begincidchar <1234> 100 endcidchar
              1 beginnotdefrange <8000> <8FFF> 5327 endnotdefrange",
        ));
        let mut child = parse_type0_cmap_stream(
            b"/Padre usecmap
              1 begincidchar <1234> 200 endcidchar
              1 begincidchar <8123> 42 endcidchar",
        );
        assert_eq!(child.use_cmap_name.as_deref(), Some("Padre"));
        child.set_parent(parent);

        // Child overrides parent cidchar
        assert_eq!(child.decode_next(&[0x12, 0x34]), (200, 2));
        // Explicit cidchar takes priority over notdefrange
        assert_eq!(child.decode_next(&[0x81, 0x23]), (42, 2));
        // Unmapped codes in notdefrange all map to the exact constant CID (not offset!)
        assert_eq!(child.decode_next(&[0x80, 0x00]), (5327, 2));
        assert_eq!(child.decode_next(&[0x8F, 0xFF]), (5327, 2));
        // Unmapped code outside notdefrange maps to 0
        assert_eq!(child.decode_next(&[0x70, 0x00]), (0, 2));
    }
}
