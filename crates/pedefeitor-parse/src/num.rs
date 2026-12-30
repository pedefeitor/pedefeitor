//! Fast SWAR / fixed-point coordinate & number parsers for PDF streams and objects.
//!
//! Fast path handles `[-+]?[0-9]{1,6}(\.[0-9]{1,4})?` directly into `i32` scaled by `10^frac_digits`,
//! then multiplies by `POW10_INV_F32[frac_digits]`. Falls back to Rust std's Eisel-Lemire parser
//! only for >6 integer digits, >4 fractional digits, or scientific notation.

const POW10_INV_F32: [f32; 5] = [1.0, 0.1, 0.01, 0.001, 0.0001];
/// Exact IEEE-754 powers of 10 (`10^0..=10^9` are exact in `f64`), guaranteeing single-rounding
/// bit-identical results to `str::parse::<f64>()` (e.g., `0.858` == `0.8580`, `1.92` == `1.920`).
const POW10_F64: [f64; 10] = [
    1.0,
    10.0,
    100.0,
    1_000.0,
    10_000.0,
    100_000.0,
    1_000_000.0,
    10_000_000.0,
    100_000_000.0,
    1_000_000_000.0,
];

/// Parse a PDF numeric token into `f32` using the fixed-point fast path.
#[inline]
pub fn parse_f32_fast(bytes: &[u8]) -> Option<f32> {
    if bytes.is_empty() {
        return None;
    }
    let mut i = 0usize;
    let neg = match bytes[0] {
        b'-' => {
            i = 1;
            true
        }
        b'+' => {
            i = 1;
            false
        }
        _ => false,
    };
    if i >= bytes.len() {
        return None;
    }

    let mut acc: i32 = 0;
    let mut int_digits: u32 = 0;
    let mut frac_digits: u32 = 0;
    let mut saw_dot = false;

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_digit() {
            let d = (b - b'0') as i32;
            if !saw_dot {
                int_digits += 1;
                if int_digits > 6 {
                    return parse_f32_fallback(bytes);
                }
            } else {
                frac_digits += 1;
                if frac_digits > 4 {
                    return parse_f32_fallback(bytes);
                }
            }
            // Max value is 999999 * 10000 + 9999 = 9,999,999,999 which can overflow i32
            // when int_digits + frac_digits > 9. Guard total digits <= 9 for i32!
            if int_digits + frac_digits > 9 {
                return parse_f32_fallback(bytes);
            }
            acc = acc * 10 + d;
            i += 1;
        } else if b == b'.' && !saw_dot {
            saw_dot = true;
            i += 1;
        } else {
            return parse_f32_fallback(bytes);
        }
    }

    if int_digits == 0 && frac_digits == 0 {
        return None;
    }
    let signed = if neg { -acc } else { acc };
    Some((signed as f32) * POW10_INV_F32[frac_digits as usize])
}

/// Parse a PDF numeric token into `f64` using the fixed-point fast path.
#[inline]
pub fn parse_f64_fast(bytes: &[u8]) -> Option<f64> {
    if bytes.is_empty() {
        return None;
    }
    let mut i = 0usize;
    let neg = match bytes[0] {
        b'-' => {
            i = 1;
            true
        }
        b'+' => {
            i = 1;
            false
        }
        _ => false,
    };
    if i >= bytes.len() {
        return None;
    }

    let mut acc: i64 = 0;
    let mut int_digits: u32 = 0;
    let mut frac_digits: u32 = 0;
    let mut saw_dot = false;

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_digit() {
            let d = (b - b'0') as i64;
            if !saw_dot {
                int_digits += 1;
            } else {
                frac_digits += 1;
                if frac_digits > 9 {
                    return parse_f64_fallback(bytes);
                }
            }
            if int_digits + frac_digits > 15 {
                return parse_f64_fallback(bytes);
            }
            acc = acc * 10 + d;
            i += 1;
        } else if b == b'.' && !saw_dot {
            saw_dot = true;
            i += 1;
        } else {
            return parse_f64_fallback(bytes);
        }
    }

    if int_digits == 0 && frac_digits == 0 {
        return None;
    }
    let signed = if neg { -acc } else { acc };
    let v = if frac_digits == 0 {
        signed as f64
    } else {
        (signed as f64) / POW10_F64[frac_digits as usize]
    };
    Some(v)
}

#[cold]
fn parse_f32_fallback(bytes: &[u8]) -> Option<f32> {
    core::str::from_utf8(bytes)
        .ok()?
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite())
}

#[cold]
fn parse_f64_fallback(bytes: &[u8]) -> Option<f64> {
    core::str::from_utf8(bytes)
        .ok()?
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
}

/// Fast ASCII signed 64-bit integer parser (returns `None` on overflow or non-digits).
#[inline]
pub fn parse_i64_fast(bytes: &[u8]) -> Option<i64> {
    if bytes.is_empty() {
        return None;
    }
    let mut i = 0usize;
    let neg = match bytes[0] {
        b'-' => {
            i = 1;
            true
        }
        b'+' => {
            i = 1;
            false
        }
        _ => false,
    };
    if i >= bytes.len() {
        return None;
    }
    let mut acc: i64 = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if !b.is_ascii_digit() {
            return None;
        }
        let d = (b - b'0') as i64;
        acc = acc.checked_mul(10)?;
        acc = if neg {
            acc.checked_sub(d)?
        } else {
            acc.checked_add(d)?
        };
        i += 1;
    }
    Some(acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_point_parser_matches_std() {
        let cases: &[&[u8]] = &[
            b"0",
            b"-0",
            b"720",
            b"142.85",
            b"-0.5",
            b"+12.3456",
            b".25",
            b"-.75",
            b"123456.789",
            b"999999.9999",
            b"1e-5",
            b"-3.14159265",
        ];
        for &c in cases {
            let expected: f32 = core::str::from_utf8(c).unwrap().parse().unwrap();
            let got = parse_f32_fast(c).unwrap();
            assert!(
                (got - expected).abs() <= 1e-4 * expected.abs().max(1.0),
                "case {:?}: got {got}, expected {expected}",
                core::str::from_utf8(c)
            );
            let expected64: f64 = core::str::from_utf8(c).unwrap().parse().unwrap();
            let got64 = parse_f64_fast(c).unwrap();
            assert!((got64 - expected64).abs() <= 1e-9 * expected64.abs().max(1.0));
        }
        assert_eq!(parse_f32_fast(b"."), None);
        assert_eq!(parse_f32_fast(b"-"), None);
        assert_eq!(parse_i64_fast(b"-42"), Some(-42));
        assert_eq!(parse_i64_fast(b"+1024"), Some(1024));
        assert_eq!(parse_i64_fast(b"12.3"), None);
    }
}
