//! Exact Adobe Standard 14 AFM advance widths (in 1/1000 em units) for PDFs that omit `/Widths`.

/// Look up exact Standard 14 AFM advance width (in 1/1000 em) for a PDF `/BaseFont`, encoding,
/// optional `/Differences` glyph name, and byte code.
pub fn standard14_width_encoded(
    base_font: &str,
    encoding: pedefeitor_glyph::SimpleEncodingKind,
    diff_name: Option<&str>,
    code: u8,
) -> Option<f32> {
    let stripped = base_font
        .split_once('+')
        .map_or(base_font, |(_, rest)| rest);
    let low = stripped.to_ascii_lowercase();

    if low.contains("courier") || low.contains("mono") {
        if code < 32 && diff_name.is_none() {
            return Some(0.0);
        }
        return Some(600.0);
    }
    if low.contains("zapfdingbats") || low.contains("dingbat") {
        if code < 32 && diff_name.is_none() {
            return Some(0.0);
        }
        return Some(zapf_dingbats_width(code) as f32);
    }
    if low.contains("symbol") {
        if code < 32 && diff_name.is_none() {
            return Some(0.0);
        }
        return Some(symbol_width(code) as f32);
    }

    let is_times = low.contains("times") || low.contains("serif") || low.contains("nimbusrom");
    let is_helv = low.contains("helvetica") || low.contains("arial") || low.contains("sans");

    if !is_times && !is_helv {
        return None;
    }

    // Handle explicit `/Differences` glyph name overrides (e.g. `9 /space`, `133 /ellipsis`,
    // `128 /Euro`, `186 /ordmasculine`, `201 /Eacute`, `225 /aacute`).
    // Keep `.notdef` falling through to Standard 14 base width (e.g. `32 /.notdef`).
    if let Some(raw_name) = diff_name {
        let name = raw_name.strip_prefix('/').unwrap_or(raw_name);
        if name != ".notdef"
            && let Some(w) = standard14_glyph_name_width(base_font, is_times, name)
        {
            return Some(w);
        }
    }

    // Control characters (< 32) have zero width in Standard 14 fonts.
    if code < 32 {
        return Some(0.0);
    }
    if code > 126 {
        use pedefeitor_glyph::SimpleEncodingKind as BaseEncoding;
        // Resolve standard single-byte encoding codes > 126 to their Adobe glyph name so
        // Standard 14 fonts omitting `/Widths` and `/Encoding` (or using Standard/WinAnsi/MacRoman)
        // get exact Adobe AFM advance widths (e.g. `0xAE /fi`, `0xAF /fl`, `AE`, `ae`, `OE`, `oe`).
        let enc_name: Option<&str> = match encoding {
            BaseEncoding::BuiltIn | BaseEncoding::Standard => match code {
                0xA1 => Some("exclamdown"),
                0xA2 => Some("cent"),
                0xA3 => Some("sterling"),
                0xA4 => Some("fraction"),
                0xA5 => Some("yen"),
                0xA6 => Some("florin"),
                0xA7 => Some("section"),
                0xA8 => Some("currency"),
                0xA9 => Some("quotesingle"),
                0xAA => Some("quotedblleft"),
                0xAB => Some("guillemotleft"),
                0xAC => Some("guilsinglleft"),
                0xAD => Some("guilsinglright"),
                0xAE => Some("fi"),
                0xAF => Some("fl"),
                0xB1 => Some("endash"),
                0xB2 => Some("dagger"),
                0xB3 => Some("daggerdbl"),
                0xB4 => Some("periodcentered"),
                0xB6 => Some("paragraph"),
                0xB7 => Some("bullet"),
                0xB8 => Some("quotesinglbase"),
                0xB9 => Some("quotedblbase"),
                0xBA => Some("quotedblright"),
                0xBB => Some("guillemotright"),
                0xBC => Some("ellipsis"),
                0xBD => Some("perthousand"),
                0xBF => Some("questiondown"),
                0xD0 => Some("emdash"),
                0xE1 => Some("AE"),
                0xE3 => Some("ordfeminine"),
                0xE8 => Some("Lslash"),
                0xE9 => Some("Oslash"),
                0xEA => Some("OE"),
                0xEB => Some("ordmasculine"),
                0xF1 => Some("ae"),
                0xF5 => Some("dotlessi"),
                0xF8 => Some("lslash"),
                0xF9 => Some("oslash"),
                0xFA => Some("oe"),
                0xFB => Some("germandbls"),
                _ => None,
            },
            BaseEncoding::WinAnsi => match code {
                0x7F | 0x81 | 0x8D | 0x8F | 0x90 | 0x9D => Some("bullet"),
                0x80 => Some("Euro"),
                0x82 => Some("quotesinglbase"),
                0x83 => Some("florin"),
                0x84 => Some("quotedblbase"),
                0x85 => Some("ellipsis"),
                0x86 => Some("dagger"),
                0x87 => Some("daggerdbl"),
                0x88 => Some("circumflex"),
                0x89 => Some("perthousand"),
                0x8A => Some("Scaron"),
                0x8B => Some("guilsinglleft"),
                0x8C => Some("OE"),
                0x8E => Some("Zcaron"),
                0x91 => Some("quoteleft"),
                0x92 => Some("quoteright"),
                0x93 => Some("quotedblleft"),
                0x94 => Some("quotedblright"),
                0x95 => Some("bullet"),
                0x96 => Some("endash"),
                0x97 => Some("emdash"),
                0x98 => Some("tilde"),
                0x99 => Some("trademark"),
                0x9A => Some("scaron"),
                0x9B => Some("guilsinglright"),
                0x9C => Some("oe"),
                0x9E => Some("zcaron"),
                0x9F => Some("Ydieresis"),
                0xA0 => Some("nbspace"),
                0xA1 => Some("exclamdown"),
                0xA2 => Some("cent"),
                0xA3 => Some("sterling"),
                0xA4 => Some("currency"),
                0xA5 => Some("yen"),
                0xA6 => Some("brokenbar"),
                0xA7 => Some("section"),
                0xA8 => Some("dieresis"),
                0xA9 => Some("copyright"),
                0xAA => Some("ordfeminine"),
                0xAB => Some("guillemotleft"),
                0xAC => Some("logicalnot"),
                0xAD => Some("sfthyphen"),
                0xAE => Some("registered"),
                0xAF => Some("macron"),
                0xB0 => Some("degree"),
                0xB1 => Some("plusminus"),
                0xB2 => Some("twosuperior"),
                0xB3 => Some("threesuperior"),
                0xB4 => Some("acute"),
                0xB5 => Some("mu"),
                0xB6 => Some("paragraph"),
                0xB7 => Some("periodcentered"),
                0xB8 => Some("cedilla"),
                0xB9 => Some("onesuperior"),
                0xBA => Some("ordmasculine"),
                0xBB => Some("guillemotright"),
                0xBC => Some("onequarter"),
                0xBD => Some("onehalf"),
                0xBE => Some("threequarters"),
                0xBF => Some("questiondown"),
                0xC0 => Some("Agrave"),
                0xC1 => Some("Aacute"),
                0xC2 => Some("Acircumflex"),
                0xC3 => Some("Atilde"),
                0xC4 => Some("Adieresis"),
                0xC5 => Some("Aring"),
                0xC6 => Some("AE"),
                0xC7 => Some("Ccedilla"),
                0xC8 => Some("Egrave"),
                0xC9 => Some("Eacute"),
                0xCA => Some("Ecircumflex"),
                0xCB => Some("Edieresis"),
                0xCC => Some("Igrave"),
                0xCD => Some("Iacute"),
                0xCE => Some("Icircumflex"),
                0xCF => Some("Idieresis"),
                0xD0 => Some("Eth"),
                0xD1 => Some("Ntilde"),
                0xD2 => Some("Ograve"),
                0xD3 => Some("Oacute"),
                0xD4 => Some("Ocircumflex"),
                0xD5 => Some("Otilde"),
                0xD6 => Some("Odieresis"),
                0xD7 => Some("multiply"),
                0xD8 => Some("Oslash"),
                0xD9 => Some("Ugrave"),
                0xDA => Some("Uacute"),
                0xDB => Some("Ucircumflex"),
                0xDC => Some("Udieresis"),
                0xDD => Some("Yacute"),
                0xDE => Some("Thorn"),
                0xDF => Some("germandbls"),
                0xE0 => Some("agrave"),
                0xE1 => Some("aacute"),
                0xE2 => Some("acircumflex"),
                0xE3 => Some("atilde"),
                0xE4 => Some("adieresis"),
                0xE5 => Some("aring"),
                0xE6 => Some("ae"),
                0xE7 => Some("ccedilla"),
                0xE8 => Some("egrave"),
                0xE9 => Some("eacute"),
                0xEA => Some("ecircumflex"),
                0xEB => Some("edieresis"),
                0xEC => Some("igrave"),
                0xED => Some("iacute"),
                0xEE => Some("icircumflex"),
                0xEF => Some("idieresis"),
                0xF0 => Some("eth"),
                0xF1 => Some("ntilde"),
                0xF2 => Some("ograve"),
                0xF3 => Some("oacute"),
                0xF4 => Some("ocircumflex"),
                0xF5 => Some("otilde"),
                0xF6 => Some("odieresis"),
                0xF7 => Some("divide"),
                0xF8 => Some("oslash"),
                0xF9 => Some("ugrave"),
                0xFA => Some("uacute"),
                0xFB => Some("ucircumflex"),
                0xFC => Some("udieresis"),
                0xFD => Some("yacute"),
                0xFE => Some("thorn"),
                0xFF => Some("ydieresis"),
                _ => None,
            },
            BaseEncoding::MacRoman => match code {
                0xA0 => Some("dagger"),
                0xA1 => Some("degree"),
                0xA2 => Some("cent"),
                0xA3 => Some("sterling"),
                0xA4 => Some("section"),
                0xA5 => Some("bullet"),
                0xA6 => Some("paragraph"),
                0xA7 => Some("germandbls"),
                0xA8 => Some("registered"),
                0xA9 => Some("copyright"),
                0xAA => Some("trademark"),
                0xAE => Some("AE"),
                0xAF => Some("Oslash"),
                0xB4 => Some("yen"),
                0xBB => Some("ordfeminine"),
                0xBC => Some("ordmasculine"),
                0xBE => Some("ae"),
                0xBF => Some("oslash"),
                0xC0 => Some("questiondown"),
                0xC1 => Some("exclamdown"),
                0xC4 => Some("florin"),
                0xC7 => Some("guillemotleft"),
                0xC8 => Some("guillemotright"),
                0xC9 => Some("ellipsis"),
                0xCA => Some("nbspace"),
                0xCE => Some("OE"),
                0xCF => Some("oe"),
                0xD0 => Some("endash"),
                0xD1 => Some("emdash"),
                0xD2 => Some("quotedblleft"),
                0xD3 => Some("quotedblright"),
                0xD4 => Some("quoteleft"),
                0xD5 => Some("quoteright"),
                0xDA => Some("fraction"),
                0xDB => Some("Euro"),
                0xDC => Some("guilsinglleft"),
                0xDD => Some("guilsinglright"),
                0xDE => Some("fi"),
                0xDF => Some("fl"),
                0xE0 => Some("daggerdbl"),
                0xE1 => Some("periodcentered"),
                0xE2 => Some("quotesinglbase"),
                0xE3 => Some("quotedblbase"),
                0xE4 => Some("perthousand"),
                0xF5 => Some("dotlessi"),
                _ => None,
            },
            _ => None,
        };
        if let Some(name) = enc_name
            && let Some(w) = standard14_glyph_name_width(base_font, is_times, name)
        {
            return Some(w);
        }
        return Some(match (encoding, code) {
            // StandardEncoding / BuiltIn Type 1:
            // 0x80..=0xA0 are unencoded (.notdef -> 0), 0xC1..=0xCF are combining accents (333)
            (BaseEncoding::BuiltIn | BaseEncoding::Standard, 0x7F..=0xA0) => 0.0,
            (BaseEncoding::BuiltIn | BaseEncoding::Standard, 0xC1..=0xCF) => 333.0,
            _ => {
                if is_times {
                    500.0
                } else {
                    556.0
                }
            }
        });
    }
    standard14_width(base_font, code)
}

/// Exact Adobe AFM width (in 1/1000 em) for Standard 14 Times/Helvetica PostScript glyph names
/// used in `/Encoding /Differences` when `/Widths` is omitted.
fn standard14_glyph_name_width(base_font: &str, is_times: bool, name: &str) -> Option<f32> {
    if name.len() == 1 {
        let b = name.as_bytes()[0];
        if (32..=126).contains(&b) {
            return standard14_width(base_font, b);
        }
    }
    let low = base_font.to_ascii_lowercase();
    let bold = low.contains("bold") || low.contains("-bd");
    let italic = low.contains("italic") || low.contains("oblique");
    let w = match name {
        "space" | "nbspace" | "uni0020" | "uni00A0" => {
            if is_times {
                250.0
            } else {
                278.0
            }
        }
        "ellipsis" => 1000.0,
        "emdash" => 1000.0,
        "endash" => {
            if is_times {
                500.0
            } else {
                556.0
            }
        }
        "perthousand" => 1000.0,
        "trademark" => {
            if is_times {
                980.0
            } else {
                1000.0
            }
        }
        "Euro" | "euro" => {
            if is_times {
                500.0
            } else {
                556.0
            }
        }
        "bullet" => 350.0,
        "ordmasculine" => {
            if is_times {
                if bold { 330.0 } else { 310.0 }
            } else {
                365.0
            }
        }
        "ordfeminine" => {
            if is_times {
                if bold { 300.0 } else { 276.0 }
            } else {
                370.0
            }
        }
        "quoteleft" | "quoteright" | "quotesinglbase" | "guilsinglleft" | "guilsinglright" => {
            if is_times {
                333.0
            } else {
                222.0
            }
        }
        "quotedblleft" | "quotedblright" | "quotedblbase" => {
            if is_times {
                if bold { 500.0 } else { 444.0 }
            } else {
                333.0
            }
        }
        "guillemotleft" | "guillemotright" => {
            if is_times {
                500.0
            } else {
                556.0
            }
        }
        "fi" | "fl" => {
            if is_times {
                556.0
            } else {
                if bold { 611.0 } else { 500.0 }
            }
        }
        "ae" => {
            if is_times {
                if bold { 722.0 } else { 667.0 }
            } else {
                889.0
            }
        }
        "AE" => {
            if is_times {
                if bold { 1000.0 } else { 889.0 }
            } else {
                1000.0
            }
        }
        "oe" => {
            if is_times {
                722.0
            } else {
                944.0
            }
        }
        "OE" => {
            if is_times {
                if bold { 1000.0 } else { 889.0 }
            } else {
                1000.0
            }
        }
        "germandbls" => {
            if is_times {
                if bold { 556.0 } else { 500.0 }
            } else {
                611.0
            }
        }
        "dotlessi" => {
            if is_times {
                278.0
            } else {
                if bold { 278.0 } else { 222.0 }
            }
        }
        "degree" => 400.0,
        "copyright" | "registered" => {
            if is_times {
                if bold { 747.0 } else { 760.0 }
            } else {
                737.0
            }
        }
        "section" | "dagger" | "daggerdbl" | "sterling" | "yen" | "cent" | "currency"
        | "florin" => {
            if is_times {
                500.0
            } else {
                556.0
            }
        }
        "brokenbar" => {
            if is_times {
                match (bold, italic) {
                    (false, false) => 200.0,
                    (false, true) => 275.0,
                    _ => 220.0,
                }
            } else if bold {
                280.0
            } else {
                260.0
            }
        }
        "dieresis" | "macron" | "acute" | "cedilla" | "circumflex" | "tilde" | "grave"
        | "breve" | "dotaccent" | "ring" | "hungarumlaut" | "ogonek" | "caron" => 333.0,
        "plusminus" | "multiply" | "divide" | "logicalnot" | "minus" => {
            if is_times {
                match (bold, italic) {
                    (false, false) => 564.0,
                    (true, false) => 570.0,
                    (false, true) => 675.0,
                    (true, true) => {
                        if matches!(name, "logicalnot" | "minus") {
                            606.0
                        } else {
                            570.0
                        }
                    }
                }
            } else {
                584.0
            }
        }
        "onesuperior" | "twosuperior" | "threesuperior" => {
            if is_times {
                300.0
            } else {
                333.0
            }
        }
        "onequarter" | "onehalf" | "threequarters" => {
            if is_times {
                750.0
            } else {
                834.0
            }
        }
        "mu" => {
            if is_times {
                match (bold, italic) {
                    (false, _) => 500.0,
                    (true, false) => 556.0,
                    (true, true) => 576.0,
                }
            } else if bold {
                611.0
            } else {
                556.0
            }
        }
        "paragraph" => {
            if is_times {
                match (bold, italic) {
                    (false, false) => 453.0,
                    (true, false) => 540.0,
                    (false, true) => 523.0,
                    (true, true) => 500.0,
                }
            } else if bold {
                556.0
            } else {
                537.0
            }
        }
        "fraction" => {
            if is_times {
                167.0
            } else {
                278.0
            }
        }
        "Eth" => 722.0,
        "Thorn" => {
            if is_times {
                if !bold && !italic { 556.0 } else { 611.0 }
            } else {
                667.0
            }
        }
        "eth" => {
            if is_times {
                500.0
            } else if bold {
                611.0
            } else {
                556.0
            }
        }
        "thorn" => {
            if is_times {
                if bold && !italic { 556.0 } else { 500.0 }
            } else if bold {
                611.0
            } else {
                556.0
            }
        }
        "exclamdown" => 333.0,
        "questiondown" => {
            if is_times {
                if bold { 500.0 } else { 444.0 }
            } else {
                611.0
            }
        }
        "periodcentered" => {
            if is_times {
                250.0
            } else {
                278.0
            }
        }
        "hyphen" | "sfthyphen" => 333.0,
        "period" | "comma" | "colon" | "semicolon" => {
            if is_times {
                if bold { 333.0 } else { 250.0 }
            } else {
                278.0
            }
        }
        _ => {
            // Accented Latin glyphs (`Eacute`, `ntilde`, `aacute`, `iacute`, `Odieresis`, `Ccedilla`, etc.)
            // inherit the exact AFM advance width of their base ASCII letter!
            const SUFFIXES: &[&str] = &[
                "acute",
                "grave",
                "circumflex",
                "tilde",
                "dieresis",
                "ring",
                "cedilla",
                "caron",
                "macron",
                "breve",
                "dotaccent",
                "ogonek",
                "hungarumlaut",
                "slash",
            ];
            for suf in SUFFIXES {
                if let Some(stem) = name.strip_suffix(suf)
                    && stem.len() == 1
                {
                    let b = stem.as_bytes()[0];
                    if b.is_ascii_alphabetic() {
                        return standard14_width(base_font, b);
                    }
                }
            }
            return None;
        }
    };
    Some(w)
}

/// Look up exact Standard 14 AFM advance width (in 1/1000 em) for a PDF `/BaseFont` and byte code.
pub fn standard14_width(base_font: &str, code: u8) -> Option<f32> {
    let stripped = base_font
        .split_once('+')
        .map_or(base_font, |(_, rest)| rest);
    let low = stripped.to_ascii_lowercase();

    if low.contains("courier") || low.contains("mono") {
        return Some(if code < 32 { 0.0 } else { 600.0 });
    }
    if low.contains("zapfdingbats") || low.contains("dingbat") {
        return Some(if code < 32 {
            0.0
        } else {
            zapf_dingbats_width(code) as f32
        });
    }
    if low.contains("symbol") {
        return Some(if code < 32 {
            0.0
        } else {
            symbol_width(code) as f32
        });
    }

    let bold = low.contains("bold") || low.contains("-bd");
    let italic = low.contains("italic") || low.contains("oblique");
    let is_times = low.contains("times") || low.contains("serif") || low.contains("nimbusrom");
    let is_helv = low.contains("helvetica") || low.contains("arial") || low.contains("sans");

    if !is_times && !is_helv {
        return None;
    }

    if code < 32 {
        return Some(0.0);
    }
    if code > 126 {
        return Some(if is_times { 500.0 } else { 556.0 });
    }
    let idx = (code - 32) as usize;
    let w = if is_times {
        match (bold, italic) {
            (false, false) => TIMES_ROMAN[idx],
            (true, false) => TIMES_BOLD[idx],
            (false, true) => TIMES_ITALIC[idx],
            (true, true) => TIMES_BOLD_ITALIC[idx],
        }
    } else if bold {
        HELVETICA_BOLD[idx]
    } else {
        HELVETICA[idx]
    };
    Some(w as f32)
}

// ASCII 32..=126 exact Adobe AFM widths (1/1000 em)
const HELVETICA: [u16; 95] = [
    278, 278, 355, 556, 556, 889, 667, 222, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556,
    556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667,
    611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667,
    667, 611, 278, 278, 278, 469, 556, 222, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500,
    222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584,
];

const HELVETICA_BOLD: [u16; 95] = [
    278, 333, 474, 556, 556, 889, 722, 278, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556,
    556, 556, 556, 556, 556, 556, 556, 333, 333, 584, 584, 584, 611, 975, 722, 722, 722, 722, 667,
    611, 778, 722, 278, 556, 722, 611, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667,
    667, 611, 333, 278, 333, 584, 556, 278, 556, 611, 556, 611, 556, 333, 611, 611, 278, 278, 556,
    278, 889, 611, 611, 611, 611, 389, 556, 333, 611, 556, 778, 556, 556, 500, 389, 280, 389, 584,
];

const TIMES_ROMAN: [u16; 95] = [
    250, 333, 408, 500, 500, 833, 778, 333, 333, 333, 500, 564, 250, 333, 250, 278, 500, 500, 500,
    500, 500, 500, 500, 500, 500, 500, 278, 278, 564, 564, 564, 444, 921, 722, 667, 667, 722, 611,
    556, 722, 722, 333, 389, 722, 611, 889, 722, 722, 556, 722, 667, 556, 611, 722, 722, 944, 722,
    722, 611, 333, 278, 333, 469, 500, 333, 444, 500, 444, 500, 444, 333, 500, 500, 278, 278, 500,
    278, 778, 500, 500, 500, 500, 333, 389, 278, 500, 500, 722, 500, 500, 444, 480, 200, 480, 541,
];

const TIMES_BOLD: [u16; 95] = [
    250, 333, 555, 500, 500, 1000, 833, 333, 333, 333, 500, 570, 250, 333, 250, 278, 500, 500, 500,
    500, 500, 500, 500, 500, 500, 500, 333, 333, 570, 570, 570, 500, 930, 722, 667, 722, 722, 667,
    611, 778, 778, 389, 500, 778, 667, 944, 722, 778, 611, 778, 722, 556, 667, 722, 722, 1000, 722,
    722, 667, 333, 278, 333, 581, 500, 333, 500, 556, 444, 556, 444, 333, 500, 556, 278, 333, 556,
    278, 833, 556, 500, 556, 556, 444, 389, 333, 556, 500, 722, 500, 500, 444, 394, 220, 394, 520,
];

const TIMES_ITALIC: [u16; 95] = [
    250, 333, 420, 500, 500, 833, 778, 333, 333, 333, 500, 675, 250, 333, 250, 278, 500, 500, 500,
    500, 500, 500, 500, 500, 500, 500, 333, 333, 675, 675, 675, 500, 920, 611, 611, 667, 722, 611,
    611, 722, 722, 333, 444, 667, 556, 833, 667, 722, 611, 722, 611, 500, 556, 722, 611, 833, 611,
    556, 556, 389, 278, 389, 422, 500, 333, 500, 500, 444, 500, 444, 278, 500, 500, 278, 278, 444,
    278, 722, 500, 500, 500, 500, 389, 389, 278, 500, 444, 667, 444, 444, 389, 400, 275, 400, 541,
];

const TIMES_BOLD_ITALIC: [u16; 95] = [
    250, 389, 555, 500, 500, 833, 778, 333, 333, 333, 500, 570, 250, 333, 250, 278, 500, 500, 500,
    500, 500, 500, 500, 500, 500, 500, 333, 333, 570, 570, 570, 500, 832, 667, 667, 667, 722, 667,
    667, 722, 778, 389, 500, 667, 611, 889, 722, 722, 611, 722, 667, 556, 611, 722, 667, 889, 667,
    611, 611, 333, 278, 333, 570, 500, 333, 500, 500, 444, 500, 444, 333, 500, 556, 278, 278, 500,
    278, 778, 556, 500, 500, 500, 389, 389, 278, 556, 444, 667, 500, 444, 389, 348, 220, 348, 570,
];

// Exact Adobe Symbol AFM advance widths for ASCII 32..=126 (e.g. 'q' = theta = 521)
const SYMBOL_ASCII: [u16; 95] = [
    250, 333, 713, 500, 549, 833, 778, 439, 333, 333, 500, 549, 250, 549, 250, 278, 500, 500, 500,
    500, 500, 500, 500, 500, 500, 500, 278, 278, 549, 549, 549, 444, 549, 722, 667, 722, 612, 611,
    763, 603, 722, 333, 631, 722, 686, 889, 722, 722, 768, 741, 556, 592, 611, 690, 439, 768, 645,
    795, 611, 333, 863, 333, 658, 500, 500, 631, 549, 549, 494, 439, 521, 411, 603, 329, 603, 549,
    549, 576, 521, 549, 549, 521, 549, 603, 439, 576, 713, 686, 493, 686, 494, 480, 200, 480, 549,
];

fn symbol_width(code: u8) -> u16 {
    if (32..=126).contains(&code) {
        SYMBOL_ASCII[(code - 32) as usize]
    } else {
        600
    }
}

// Exact Adobe ZapfDingbats AFM advance widths for byte codes 0x20..=0xFE (1/1000 em).
const ZAPF_DINGBATS_WIDTHS: [u16; 223] = [
    278, 974, 961, 974, 980, 719, 789, 790, 791, 690, 960, 939, 549, 855, 911, 933, 911, 945, 974,
    755, 846, 762, 761, 571, 677, 763, 760, 759, 754, 494, 552, 537, 577, 692, 786, 788, 788, 790,
    793, 794, 816, 823, 789, 841, 823, 833, 816, 831, 923, 744, 723, 749, 790, 792, 695, 776, 768,
    792, 759, 707, 708, 682, 701, 826, 815, 789, 789, 707, 687, 696, 689, 786, 787, 713, 791, 785,
    791, 873, 761, 762, 762, 759, 759, 892, 892, 788, 784, 438, 138, 277, 415, 392, 392, 668, 668,
    278, 390, 390, 317, 317, 276, 276, 509, 509, 410, 410, 234, 234, 334, 334, 278, 278, 278, 278,
    278, 278, 278, 278, 278, 278, 278, 278, 278, 278, 278, 278, 278, 278, 278, 732, 544, 544, 910,
    667, 760, 760, 776, 595, 694, 626, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788,
    788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788,
    788, 788, 788, 788, 788, 788, 788, 788, 788, 894, 838, 1016, 458, 748, 924, 748, 918, 927, 928,
    928, 834, 873, 828, 924, 924, 917, 930, 931, 463, 883, 836, 836, 867, 867, 696, 696, 874, 278,
    874, 760, 946, 771, 865, 771, 888, 967, 888, 831, 873, 927, 970, 918,
];

fn zapf_dingbats_width(code: u8) -> u16 {
    if (0x20..=0xFE).contains(&code) {
        ZAPF_DINGBATS_WIDTHS[(code - 0x20) as usize]
    } else {
        278
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pedefeitor_glyph::SimpleEncodingKind;

    #[test]
    fn winansi_extended_and_zapf_afm_widths_match_spec() {
        let win = SimpleEncodingKind::WinAnsi;
        // Helvetica WinAnsi superscripts & vulgar fractions (exact Core14 AFM)
        assert_eq!(
            standard14_width_encoded("Helvetica", win, None, 0xB9),
            Some(333.0)
        );
        assert_eq!(
            standard14_width_encoded("Helvetica", win, None, 0xB2),
            Some(333.0)
        );
        assert_eq!(
            standard14_width_encoded("Helvetica", win, None, 0xB3),
            Some(333.0)
        );
        assert_eq!(
            standard14_width_encoded("Helvetica", win, None, 0xBC),
            Some(834.0)
        );
        assert_eq!(
            standard14_width_encoded("Helvetica", win, None, 0xBD),
            Some(834.0)
        );
        assert_eq!(
            standard14_width_encoded("Helvetica", win, None, 0xBE),
            Some(834.0)
        );
        assert_eq!(
            standard14_width_encoded("Times-Roman", win, None, 0xB9),
            Some(300.0)
        );
        assert_eq!(
            standard14_width_encoded("Times-Roman", win, None, 0xBD),
            Some(750.0)
        );
        // ZapfDingbats AFM widths (0x33 check mark = 755, 0x6C black circle = 791)
        let zb = SimpleEncodingKind::ZapfDingbats;
        assert_eq!(
            standard14_width_encoded("ZapfDingbats", zb, None, 0x33),
            Some(755.0)
        );
        assert_eq!(
            standard14_width_encoded("ZapfDingbats", zb, None, 0x6C),
            Some(791.0)
        );
    }
}
