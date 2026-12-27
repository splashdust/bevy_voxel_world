//! Noise along a line
//!
//! This module supplies one-dimensional noise to bend a river course in
//! [`crate::rivers`]. At integer k, the high 53 bits of the [`hash`] of the
//! seed and k give a gradient g in [−1, 1) after scaling by 2⁻⁵³ and
//! stretching the unit interval.
//!
//! At position x in [k, k + 1), the fraction t = x − k sets the smoothstep
//! weight S(t) = t²(3 − 2t) for blending the two corner ramps.
//!
//! ```text
//! n = 2 · (g₀·t·(1 − S) + g₁·(t − 1)·S)
//! ```
//!
//! It is 0 at every integer, is continuous, and lies about between −1 and 1:
//! the factor 2 makes a ramp of 1 at a cell's middle reach 1. It is worked
//! out in the crate's exact operations, so it gives the same bits on every
//! platform.
//!
//! [`hash`]: fn@crate::hash

use crate::hash::{Seed, hash};

/// Returns the line's noise at `x` under `seed`.
pub(crate) fn line(seed: Seed, x: f64) -> f64 {
    let cell = x.floor();
    let t = x - cell;
    let k = cell as i64;
    let s = t * t * (3.0 - 2.0 * t);
    2.0 * (gradient(seed, k) * t * (1.0 - s)
        + gradient(seed, k.wrapping_add(1)) * (t - 1.0) * s)
}

/// Returns the gradient of the corner `k`, from −1 up to 1, never 1.
fn gradient(seed: Seed, k: i64) -> f64 {
    let bits = hash(seed.0, k) >> 11;
    bits as f64 / 9_007_199_254_740_992.0 * 2.0 - 1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_is_0_at_each_integer_and_stays_about_within_1() {
        let seed = Seed(12345);
        let mut most = 0.0f64;
        for k in -50..50 {
            assert_eq!(line(seed, f64::from(k)), 0.0);
        }
        for step in 0..20_000 {
            let value = line(seed, -50.0 + f64::from(step) * 0.005);
            if value.abs() > most {
                most = value.abs();
            }
        }
        assert!(most <= 1.0 && most > 0.3, "{most}");
    }

    #[test]
    fn it_is_continuous_and_depends_on_its_seed() {
        let a = Seed(1);
        for step in 0..1000 {
            let x = f64::from(step) * 0.0137;
            assert!((line(a, x) - line(a, x + 1e-6)).abs() < 1e-4);
        }
        let differs = (0..100)
            .any(|k| line(a, f64::from(k) + 0.5) != line(Seed(2), f64::from(k) + 0.5));
        assert!(differs);
    }
}
