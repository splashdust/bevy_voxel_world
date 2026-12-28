//! Sine and cosine in turns
//!
//! This module uses the same floating-point operations on every target so
//! the gully filter places its stripes consistently. One turn spans one
//! stripe. Reducing the angle to within an eighth of a turn of zero keeps
//! the arguments of the Taylor polynomials small.

/// 2π.
const TAU: f64 = std::f64::consts::TAU;

/// Returns the sine and the cosine of `turns` turns, in that order: of the
/// angle 2π·`turns`.
///
/// The turns are reduced by the nearest quarter turn, q, to r within 1/8,
/// whose angle x = 2πr, within π/4, goes through the Taylor series of the
/// sine to x¹³/13! and of the cosine to x¹⁴/14!, then the quadrant q mod 4
/// turns the pair. A NaN gives NaNs, and an infinity does too. Beyond about
/// 2⁵¹ turns the reduction has no bits left and the result is no
/// longer within 1e-12.
pub fn sin_cos_turns(turns: f64) -> (f64, f64) {
    let q = (turns * 4.0 + 0.5).floor();
    let r = turns - q * 0.25;
    let x = r * TAU;
    let x2 = x * x;
    let sine = x
        * (1.0
            + x2 * (-1.0 / 6.0
                + x2 * (1.0 / 120.0
                    + x2 * (-1.0 / 5040.0
                        + x2 * (1.0 / 362_880.0
                            + x2 * (-1.0 / 39_916_800.0
                                + x2 * (1.0 / 6_227_020_800.0)))))));
    let cosine = 1.0
        + x2 * (-0.5
            + x2 * (1.0 / 24.0
                + x2 * (-1.0 / 720.0
                    + x2 * (1.0 / 40_320.0
                        + x2 * (-1.0 / 3_628_800.0
                            + x2 * (1.0 / 479_001_600.0
                                + x2 * (-1.0 / 87_178_291_200.0)))))));
    // The quadrant, from q's two low bits, for any q an `i64` holds; a
    // larger q, or a NaN, takes the saturated cast's quadrant, and its
    // pair is NaN anyway where `turns` is.
    match (q as i64) & 3 {
        0 => (sine, cosine),
        1 => (cosine, -sine),
        2 => (-sine, -cosine),
        _ => (-cosine, sine),
    }
}
