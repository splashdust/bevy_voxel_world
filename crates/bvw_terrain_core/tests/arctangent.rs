//! The crate's own arctangent, measured against `std`'s.

#![cfg(feature = "precompute")]
#![allow(
    clippy::disallowed_methods,
    reason = "std's atan is the reference the crate's own is measured against, here only"
)]

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use bvw_terrain_core::surface::arctangent;

/// Returns how many `f64`s lie from `a` to `b`, both finite and of one
/// sign.
fn ulps(a: f64, b: f64) -> u64 {
    a.to_bits().abs_diff(b.to_bits())
}

/// Samples from 0 to 10⁶: evenly through each range the arctangent reduces
/// its argument to, then spread over the decades up to 10⁶, with each
/// range's ends and the numbers either side of them.
fn samples() -> Vec<f64> {
    let mut samples = Vec::new();
    for (from, to) in [
        (0.0, 0.4375),
        (0.4375, 0.6875),
        (0.6875, 1.1875),
        (1.1875, 2.4375),
    ] {
        for step in 0..20_000 {
            samples.push(from + (to - from) * f64::from(step) / 20_000.0);
        }
    }
    let mut x: f64 = 2.4375;
    while x < 1e6 {
        samples.push(x);
        x *= 1.0001;
    }
    for end in [0.4375f64, 0.6875, 1.1875, 2.4375, 1.0 / 134_217_728.0, 1e6] {
        samples.extend([
            end,
            f64::from_bits(end.to_bits() - 1),
            f64::from_bits(end.to_bits() + 1),
        ]);
    }
    samples
}

#[test]
fn the_arctangent_is_within_an_ulp_of_stds_from_0_to_a_million() {
    let mut largest = 0;
    for x in samples() {
        let (own, reference) = (arctangent(x), x.atan());
        largest = largest.max(ulps(own, reference));
        assert_eq!(arctangent(-x).to_bits(), (-own).to_bits(), "odd at {x}");
    }
    println!("the largest error is {largest} ulps");
    assert!(largest <= 1, "{largest} ulps");
}

#[test]
fn the_arctangent_never_falls_as_its_argument_rises() {
    let samples = samples();
    let mut sorted = samples.clone();
    sorted.sort_by(f64::total_cmp);
    for pair in sorted.windows(2) {
        assert!(arctangent(pair[0]) <= arctangent(pair[1]), "at {pair:?}");
    }
}

#[test]
fn the_arctangent_of_0_and_infinity_are_0_and_a_right_angle() {
    assert_eq!(arctangent(0.0).to_bits(), 0.0f64.to_bits());
    assert_eq!(arctangent(f64::INFINITY), std::f64::consts::FRAC_PI_2);
    assert_eq!(arctangent(1e300), std::f64::consts::FRAC_PI_2);
    assert_eq!(arctangent(1.0), std::f64::consts::FRAC_PI_4);
    assert!(arctangent(f64::NAN).is_nan());
}
