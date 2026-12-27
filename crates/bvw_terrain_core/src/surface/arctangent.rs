//! Portable arctangent
//!
//! This module computes arctangents with the same arithmetic on every
//! platform. It adapts `atan` from `libm`, based on `s_atan.c` from FreeBSD.
//! The original notice follows.
//!
//! Where `libm` selects a range from the high word of the argument, this
//! implementation compares the magnitude with the first `f64` in that range.
//! The boundaries agree for every argument and require only comparisons,
//! absolute value and basic arithmetic.
//!
//! ```text
//! ====================================================
//! Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//!
//! Developed at SunPro, a Sun Microsystems, Inc. business.
//! Permission to use, copy, modify, and distribute this
//! software is freely granted, provided that this notice
//! is preserved.
//! ====================================================
//! ```

/// atan(0.5), atan(1), atan(1.5) and atan(∞), their high parts, by their
/// bits, with the decimals `libm` gives them.
const ATAN_HIGH: [f64; 4] = [
    f64::from_bits(0x3FDD_AC67_0561_BB4F), // 4.636_476_090_008_060_935_15e-1
    f64::from_bits(0x3FE9_21FB_5444_2D18), // 7.853_981_633_974_482_789_99e-1
    f64::from_bits(0x3FEF_730B_D281_F69B), // 9.827_937_232_473_290_540_82e-1
    f64::from_bits(0x3FF9_21FB_5444_2D18), // 1.570_796_326_794_896_558_00e0
];

/// atan(0.5), atan(1), atan(1.5) and atan(∞), what their high parts leave.
const ATAN_LOW: [f64; 4] = [
    f64::from_bits(0x3C7A_2B7F_222F_65E2), // 2.269_877_745_296_168_709_24e-17
    f64::from_bits(0x3C81_A626_3314_5C07), // 3.061_616_997_868_383_017_93e-17
    f64::from_bits(0x3C70_0788_7AF0_CBBD), // 1.390_331_103_123_099_845_16e-17
    f64::from_bits(0x3C91_A626_3314_5C07), // 6.123_233_995_736_766_035_87e-17
];

/// The odd series' coefficients.
const SERIES: [f64; 11] = [
    f64::from_bits(0x3FD5_5555_5555_550D), // 3.333_333_333_333_293_180_27e-1
    f64::from_bits(0xBFC9_9999_9998_EBC4), // -1.999_999_999_987_648_324_76e-1
    f64::from_bits(0x3FC2_4924_9200_83FF), // 1.428_571_427_250_346_637_11e-1
    f64::from_bits(0xBFBC_71C6_FE23_1671), // -1.111_111_040_546_235_578_80e-1
    f64::from_bits(0x3FB7_45CD_C54C_206E), // 9.090_887_133_436_506_561_96e-2
    f64::from_bits(0xBFB3_B0F2_AF74_9A6D), // -7.691_876_205_044_829_994_95e-2
    f64::from_bits(0x3FB1_0D66_A0D0_3D51), // 6.661_073_137_387_531_206_69e-2
    f64::from_bits(0xBFAD_DE2D_52DE_FD9A), // -5.833_570_133_790_573_486_45e-2
    f64::from_bits(0x3FA9_7B4B_2476_0DEB), // 4.976_877_994_615_932_360_17e-2
    f64::from_bits(0xBFA2_B444_2C6A_6C2F), // -3.653_157_274_421_691_552_70e-2
    f64::from_bits(0x3F90_AD3A_E322_DA11), // 1.628_582_011_536_578_236_23e-2
];

/// 2⁶⁶, above which the arctangent is π/2 to within rounding.
const HUGE: f64 = 73_786_976_294_838_206_464.0;

/// 2⁻²⁷, below which the arctangent is its argument to within rounding.
const TINY: f64 = 1.0 / 134_217_728.0;

/// Returns the arctangent of `x`, in radians, from −π/2 to π/2.
///
/// The argument is reduced to [0, 7/16] by atan(x) = −atan(−x) and
/// atan(t) = atan(c) + atan((t − c)/(1 + c·t)) for c = 1/2, 1 or 3/2, or
/// atan(t) = π/2 + atan(−1/t), and the arctangent of what's left is an odd
/// series of degree 23.
pub fn arctangent(x: f64) -> f64 {
    let size = x.abs();
    if x.is_nan() {
        return x;
    }
    if size >= HUGE {
        // `libm` adds a tiny number here to raise the inexact flag, which
        // changes no bit of the result.
        let z = ATAN_HIGH[3];
        return if x < 0.0 { -z } else { z };
    }
    let (reduced, range) = if size < 0.4375 {
        if size < TINY {
            return x;
        }
        (x, None)
    } else if size < 1.1875 {
        if size < 0.6875 {
            ((2.0 * size - 1.0) / (2.0 + size), Some(0))
        } else {
            ((size - 1.0) / (size + 1.0), Some(1))
        }
    } else if size < 2.4375 {
        ((size - 1.5) / (1.0 + 1.5 * size), Some(2))
    } else {
        (-1.0 / size, Some(3))
    };
    let z = reduced * reduced;
    let w = z * z;
    let [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10] = SERIES;
    let odd = z * (a0 + w * (a2 + w * (a4 + w * (a6 + w * (a8 + w * a10)))));
    let even = w * (a1 + w * (a3 + w * (a5 + w * (a7 + w * a9))));
    let Some(range) = range else {
        return reduced - reduced * (odd + even);
    };
    let z = ATAN_HIGH[range] - (reduced * (odd + even) - ATAN_LOW[range] - reduced);
    if x < 0.0 { -z } else { z }
}
