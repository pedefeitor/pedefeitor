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

/// Exact integer division with IEEE round-half-to-even semantics (symmetric around 0).
/// Matches `PdfSpec.MicroUnits.roundHalfEvenDiv` in `formal/lean`.
#[inline]
pub fn round_half_even_div_i128(num: i128, den: u64) -> Option<i64> {
    if den == 0 {
        return Some(0);
    }
    let den128 = den as u128;
    let abs_num = num.unsigned_abs();
    let q = abs_num / den128;
    let r = abs_num % den128;
    let twice_r = r.checked_mul(2)?;
    let q_rounded = if twice_r > den128 {
        q.checked_add(1)?
    } else if twice_r < den128 {
        q
    } else if (q & 1) == 1 {
        q.checked_add(1)?
    } else {
        q
    };
    if num < 0 {
        if q_rounded == 0 {
            Some(0)
        } else if q_rounded == (i64::MAX as u128) + 1 {
            Some(i64::MIN)
        } else {
            i64::try_from(q_rounded).ok().map(|v| -v)
        }
    } else {
        i64::try_from(q_rounded).ok()
    }
}

/// Strict ISO 32000-1/2 §7.3.3 decimal parser (no scientific notation) to exact signed
/// 64-bit micro-units (`value * 1_000_000`), rounded half-to-even with `-0` canonicalized to `0`.
/// Matches `PdfSpec.MicroUnits.parseDecimalUmStrict` in `formal/lean`.
pub fn parse_decimal_um_strict(bytes: &[u8]) -> Option<i64> {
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

    let mut int_val: u128 = 0;
    let mut int_digits: usize = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        int_val = int_val
            .checked_mul(10)?
            .checked_add((bytes[i] - b'0') as u128)?;
        int_digits += 1;
        i += 1;
    }

    let mut frac_micro: u128 = 0;
    let mut frac_digits: usize = 0;
    let mut round_digit: u8 = 0;
    let mut has_trailing_nonzero = false;

    if i < bytes.len() {
        if bytes[i] != b'.' {
            return None;
        }
        i += 1;
        while i < bytes.len() {
            let b = bytes[i];
            if !b.is_ascii_digit() {
                return None;
            }
            let d = b - b'0';
            if frac_digits < 6 {
                frac_micro = frac_micro * 10 + d as u128;
            } else if frac_digits == 6 {
                round_digit = d;
            } else if d != 0 {
                has_trailing_nonzero = true;
            }
            frac_digits += 1;
            i += 1;
        }
    }

    if int_digits == 0 && frac_digits == 0 {
        return None;
    }

    if frac_digits < 6 {
        let mut pad = 1u128;
        for _ in 0..(6 - frac_digits) {
            pad *= 10;
        }
        frac_micro *= pad;
    }

    let base_mag = int_val.checked_mul(1_000_000)?.checked_add(frac_micro)?;
    let rounded_mag = if round_digit > 5 {
        base_mag.checked_add(1)?
    } else if round_digit < 5 {
        base_mag
    } else if has_trailing_nonzero || (base_mag & 1) == 1 {
        base_mag.checked_add(1)?
    } else {
        base_mag
    };

    if rounded_mag == 0 {
        return Some(0);
    }
    if neg {
        if rounded_mag == (i64::MAX as u128) + 1 {
            Some(i64::MIN)
        } else {
            i64::try_from(rounded_mag).ok().map(|v| -v)
        }
    } else {
        i64::try_from(rounded_mag).ok()
    }
}

/// Exact ISO 32000-1/2 §8.3.3 `cm` composition `M_new = M_cm × M_ctm` in micro-units.
/// Matches `PdfSpec.MicroUnits.AffineUm.concat` in `formal/lean`.
#[inline]
pub fn concat_affine_um(cm: [i64; 6], ctm: [i64; 6]) -> Option<[i64; 6]> {
    let mul_add = |p: i64, q: i64, r: i64, s: i64| -> Option<i64> {
        let sum = (p as i128)
            .checked_mul(q as i128)?
            .checked_add((r as i128).checked_mul(s as i128)?)?;
        round_half_even_div_i128(sum, 1_000_000)
    };
    Some([
        mul_add(cm[0], ctm[0], cm[1], ctm[2])?,
        mul_add(cm[0], ctm[1], cm[1], ctm[3])?,
        mul_add(cm[2], ctm[0], cm[3], ctm[2])?,
        mul_add(cm[2], ctm[1], cm[3], ctm[3])?,
        mul_add(cm[4], ctm[0], cm[5], ctm[2])?.checked_add(ctm[4])?,
        mul_add(cm[4], ctm[1], cm[5], ctm[3])?.checked_add(ctm[5])?,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_decimal_micro_units_half_to_even() {
        assert_eq!(parse_decimal_um_strict(b"0"), Some(0));
        assert_eq!(parse_decimal_um_strict(b"-0"), Some(0));
        assert_eq!(parse_decimal_um_strict(b"-0.0000000"), Some(0));
        assert_eq!(parse_decimal_um_strict(b"72.5"), Some(72_500_000));
        assert_eq!(parse_decimal_um_strict(b".25"), Some(250_000));
        assert_eq!(parse_decimal_um_strict(b"1."), Some(1_000_000));
        assert_eq!(parse_decimal_um_strict(b"0.0000005"), Some(0));
        assert_eq!(parse_decimal_um_strict(b"0.0000015"), Some(2));
        assert_eq!(parse_decimal_um_strict(b"0.0000025"), Some(2));
        assert_eq!(parse_decimal_um_strict(b"0.00000250001"), Some(3));
        assert_eq!(parse_decimal_um_strict(b"-0.0000015"), Some(-2));
        assert_eq!(parse_decimal_um_strict(b"1e5"), None);
        assert_eq!(parse_decimal_um_strict(b"."), None);
        assert_eq!(parse_decimal_um_strict(b"-"), None);

        let id = [1_000_000, 0, 0, 1_000_000, 0, 0];
        let tr = [1_000_000, 0, 0, 1_000_000, 72_000_000, 72_000_000];
        assert_eq!(concat_affine_um(id, tr), Some(tr));
        assert_eq!(concat_affine_um(tr, id), Some(tr));
    }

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
