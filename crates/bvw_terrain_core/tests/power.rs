//! The crate's own power function, measured against `std`'s, and its
//! golden fixture.

#![cfg(feature = "precompute")]
#![allow(
    clippy::disallowed_methods,
    reason = "std's powf is the reference the crate's own is measured against, here only"
)]

mod golden;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use bvw_terrain_core::power::power;

/// Bases from 1e-6 to 1e12, spread evenly over the decades, with the
/// decades themselves and numbers near 1.
fn bases() -> Vec<f64> {
    let mut bases = Vec::new();
    let mut base: f64 = 1e-6;
    while base <= 1e12 {
        bases.push(base);
        base *= 1.0137;
    }
    for decade in -6..=12 {
        bases.push(10f64.powi(decade));
    }
    bases.extend([1.0, 1.0 + 1e-12, 1.0 - 1e-12, 2.0, 0.5, 64.0, 4096.0]);
    bases
}

/// Exponents from −4 to 4, evenly, with the ends, 0, ±0.5 and ±1.
fn exponents() -> Vec<f64> {
    let mut exponents: Vec<f64> = (0..=160)
        .map(|step| -4.0 + f64::from(step) * 0.05)
        .collect();
    exponents.extend([0.0, 0.5, -0.5, 1.0, -1.0, 0.45, 0.123_456_789, -3.999_999]);
    exponents
}

#[test]
fn the_power_function_is_within_1e_10_of_stds_over_its_range() {
    let mut largest: f64 = 0.0;
    for base in bases() {
        for exponent in exponents() {
            let (own, reference) = (power(base, exponent), base.powf(exponent));
            let error = ((own - reference) / reference).abs();
            assert!(
                error <= 1e-10,
                "{base}^{exponent}: {own} against {reference}, {error:e}"
            );
            if error > largest {
                largest = error;
            }
        }
    }
    println!("the largest relative error is {largest:e}");
}

#[test]
fn the_power_function_meets_its_edges() {
    assert_eq!(power(7.5, 0.0), 1.0);
    assert_eq!(power(1.0, 3.7), 1.0);
    assert_eq!(power(0.0, 0.5), 0.0);
    assert_eq!(power(-2.0, 0.5), 0.0);
    assert!(power(4.0, f64::NAN).is_nan());
    assert_eq!(power(10.0, 400.0), f64::INFINITY);
    assert_eq!(power(10.0, -400.0), 0.0);
}

/// The bases and exponents the fixture holds the power of.
fn golden_grid() -> Vec<(f64, f64)> {
    let bases = [
        1e-6, 3.3e-4, 0.07, 0.5, 1.0, 1.5, 2.0, 64.0, 1234.5, 2.5e7, 1e12,
    ];
    let exponents = [-4.0, -1.5, -0.5, 0.0, 0.25, 0.45, 0.5, 0.6, 1.0, 2.5, 4.0];
    let mut grid = Vec::new();
    for base in bases {
        for exponent in exponents {
            grid.push((base, exponent));
        }
    }
    grid
}

#[test]
fn the_power_function_is_golden() {
    let mut entries = golden::Entries::default();
    for (base, exponent) in golden_grid() {
        entries.numbers(format!("{base}^{exponent}"), [power(base, exponent)]);
    }
    golden::fixture!("power").check(&entries);
}

#[test]
fn miri_the_power_function_is_golden_at_a_few_points() {
    let mut entries = golden::Entries::default();
    for (base, exponent) in [(0.07, 0.45), (2.5e7, -1.5), (1234.5, 0.6)] {
        entries.numbers(format!("{base}^{exponent}"), [power(base, exponent)]);
    }
    golden::fixture!("power").check_some(&entries);
}
