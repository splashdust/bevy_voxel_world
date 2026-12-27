//! Powers, exponentials and logarithms
//!
//! This module reduces each argument to a small interval before evaluating
//! a Taylor series. It uses operations with results fixed by IEEE 754 and
//! works with the bits of an `f64` as integers. This keeps terrain generation
//! independent of the platform math library.
//!
//! Stream power raises a node's drainage area to its area exponent with
//! [`power`], or with `sqrt` where the exponent is 0.5, and the rivers and
//! lakes pass reuses it.

/// ln 2's high part, whose low 21 bits of mantissa are 0, so k·`LN2_HIGH`
/// is exact for every `k` an `f64`'s exponent takes: fdlibm's `ln2_hi`.
const LN2_HIGH: f64 = f64::from_bits(0x3FE6_2E42_FEE0_0000);

/// What ln 2 less [`LN2_HIGH`] leaves: fdlibm's `ln2_lo`.
const LN2_LOW: f64 = f64::from_bits(0x3DEA_39EF_3579_3C76);

/// 1 / ln 2.
const LOG2_E: f64 = std::f64::consts::LOG2_E;

/// √2.
const SQRT2: f64 = std::f64::consts::SQRT_2;

/// Returns `base` raised to `exponent`, for a positive `base` and any real
/// `exponent`, as e^(exponent · ln base): 1 for an exponent of 0. A `base`
/// of 0 or below, or NaN, gives 0, and a NaN exponent NaN.
pub fn power(base: f64, exponent: f64) -> f64 {
    let positive = base > 0.0;
    if !positive {
        return 0.0;
    }
    exp(exponent * ln(base))
}

/// Returns e^`x`: 0 below about −745, where it's below the least `f64`, and
/// infinity above about 709.8, where it's past the greatest.
///
/// With k the nearest integer to x / ln 2 and r = x − k·ln 2, worked out
/// in two parts so it's exact to an ulp, e^x is e^r · 2^k, and e^r its
/// Taylor series to r¹⁴/14!, for |r| ≤ ln 2 / 2.
pub fn exp(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > 709.9 {
        return f64::INFINITY;
    }
    if x < -745.2 {
        return 0.0;
    }
    let k = (x * LOG2_E + 0.5).floor();
    let r = (x - k * LN2_HIGH) - k * LN2_LOW;
    // e^r, by Horner's rule from the 14th term down.
    let mut series = 1.0 / 87_178_291_200.0;
    for n in (1..14).rev() {
        series = series * r + 1.0 / FACTORIALS[n];
    }
    let series = series * r + 1.0;
    scaled(series, k as i32)
}

/// n! for n from 0 to 13.
const FACTORIALS: [f64; 14] = [
    1.0,
    1.0,
    2.0,
    6.0,
    24.0,
    120.0,
    720.0,
    5_040.0,
    40_320.0,
    362_880.0,
    3_628_800.0,
    39_916_800.0,
    479_001_600.0,
    6_227_020_800.0,
];

/// Returns `x` · 2^`k`, for `x` from about 0.7 to 1.42 and `k` from −1076
/// to 1025: each multiplication but the last is by a power of two whose
/// result is normal, so exact, and the last rounds once.
fn scaled(x: f64, k: i32) -> f64 {
    if k > 1023 {
        return x * two_to(1023) * two_to(k - 1023);
    }
    if k < -1022 {
        return x * two_to(k + 64) * two_to(-64);
    }
    x * two_to(k)
}

/// Returns 2^`k` for `k` from −1022 to 1023, from its bits.
fn two_to(k: i32) -> f64 {
    f64::from_bits(((k + 1023) as u64) << 52)
}

/// Returns ln `x`, for a positive `x`: −∞ at 0, NaN below 0 and for NaN,
/// and ∞ at ∞.
///
/// With x = m · 2^e and m from √2/2 to √2, ln x is e · ln 2 + ln m, and
/// ln m = 2·atanh(s) for s = (m − 1) / (m + 1), |s| ≤ 0.1716, its odd
/// series to s¹⁹/19.
pub fn ln(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return x;
    }
    // A subnormal is scaled up by 2⁵⁴ first, which is exact.
    let (x, shift) = match x < f64::MIN_POSITIVE {
        true => (x * two_to(54), -54),
        false => (x, 0),
    };
    let bits = x.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i64 - 1023 + shift;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if m > SQRT2 {
        m *= 0.5;
        e += 1;
    }
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    // 1 + s²/3 + s⁴/5 + … + s¹⁸/19, by Horner's rule.
    let mut series = 1.0 / 19.0;
    for odd in (1..=17).rev().step_by(2) {
        series = series * s2 + 1.0 / f64::from(odd);
    }
    let e = e as f64;
    e * LN2_HIGH + (e * LN2_LOW + 2.0 * s * series)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_constants_split_ln_2() {
        assert!((LN2_HIGH + LN2_LOW - std::f64::consts::LN_2).abs() <= f64::EPSILON);
        assert_eq!(LN2_HIGH.to_bits() & 0x1f_ffff, 0);
    }

    #[test]
    fn exp_and_ln_meet_their_edges() {
        assert_eq!(exp(0.0), 1.0);
        assert_eq!(ln(1.0), 0.0);
        assert_eq!(exp(-800.0), 0.0);
        assert_eq!(exp(800.0), f64::INFINITY);
        assert_eq!(ln(0.0), f64::NEG_INFINITY);
        assert!(ln(-1.0).is_nan());
        assert_eq!(power(0.0, 2.0), 0.0);
        assert_eq!(power(5.0, 0.0), 1.0);
        assert!(exp(709.7).is_finite());
        assert!(exp(-745.0) > 0.0);
    }
}
