//! The crate's own sine and cosine of a turn, measured against `std`'s, and
//! its golden fixture.

#![cfg(feature = "precompute")]
#![allow(
    clippy::disallowed_methods,
    reason = "std's sin and cos are the reference the crate's own are measured against, here only"
)]

mod golden;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use bvw_terrain_core::cosine::sin_cos_turns;

/// Turns from far below 0 to far above, evenly, with the quarter turns,
/// their neighbours and numbers a long way out.
fn turns() -> Vec<f64> {
    let mut turns: Vec<f64> = (-4_000..=4_000)
        .map(|step| f64::from(step) * 0.003_71)
        .collect();
    for quarter in -40..=40 {
        let at = f64::from(quarter) * 0.25;
        turns.extend([at, at + 1e-9, at - 1e-9]);
    }
    turns.extend([
        0.0,
        1e-300,
        -1e-300,
        0.123_456_789,
        -0.987_654_321,
        1e3 + 0.37,
        -1e3 - 0.37,
        1e6 + 0.37,
        -1e6 - 0.61,
        1e9 + 0.37,
        -123_456_789.012_345,
        1e12 + 0.5,
    ]);
    turns
}

#[test]
fn the_sine_and_cosine_are_within_1e_12_of_stds() {
    let mut largest: f64 = 0.0;
    for turn in turns() {
        let (sine, cosine) = sin_cos_turns(turn);
        let angle = turn * std::f64::consts::TAU;
        // Far out, the angle's own rounding is the standard library's, and
        // the reference is the angle of the turns' fraction alone.
        let fraction = (turn - turn.round()) * std::f64::consts::TAU;
        let (reference_sine, reference_cosine) = match turn.abs() < 1e3 {
            true => (angle.sin(), angle.cos()),
            false => (fraction.sin(), fraction.cos()),
        };
        let error = (sine - reference_sine)
            .abs()
            .max((cosine - reference_cosine).abs());
        assert!(
            error <= 1e-12,
            "{turn} turns: {sine}, {cosine}, error {error:e}"
        );
        largest = largest.max(error);
    }
    println!("the largest error is {largest:e}");
}

#[test]
fn the_sine_and_cosine_meet_their_edges() {
    assert_eq!(sin_cos_turns(0.0), (0.0, 1.0));
    let (sine, cosine) = sin_cos_turns(0.25);
    assert!((sine - 1.0).abs() < 1e-15 && cosine.abs() < 1e-15);
    let (sine, cosine) = sin_cos_turns(0.5);
    assert!(sine.abs() < 1e-15 && (cosine + 1.0).abs() < 1e-15);
    let (sine, cosine) = sin_cos_turns(-0.25);
    assert!((sine + 1.0).abs() < 1e-15 && cosine.abs() < 1e-15);
    let (sine, cosine) = sin_cos_turns(f64::NAN);
    assert!(sine.is_nan() && cosine.is_nan());
    let (sine, cosine) = sin_cos_turns(f64::INFINITY);
    assert!(sine.is_nan() && cosine.is_nan());
}

/// The arguments the fixture holds the sine and cosine of: negative and far
/// ones included.
fn golden_arguments() -> Vec<f64> {
    vec![
        0.0,
        0.01,
        0.125,
        0.2,
        0.25,
        0.3,
        0.5,
        0.7,
        0.75,
        0.999,
        1.0,
        1.37,
        2.5,
        17.61,
        -0.01,
        -0.125,
        -0.25,
        -0.3,
        -0.5,
        -0.75,
        -1.0,
        -1.37,
        -2.5,
        -17.61,
        1234.5678,
        -1234.5678,
        1e6 + 0.37,
        -1e6 - 0.61,
        123_456_789.012_345,
        -987_654_321.098_765,
        1e12 + 0.5,
    ]
}

#[test]
fn the_sine_and_cosine_are_golden() {
    let mut entries = golden::Entries::default();
    for turn in golden_arguments() {
        let (sine, cosine) = sin_cos_turns(turn);
        entries.numbers(format!("{turn} turns"), [sine, cosine]);
    }
    golden::fixture!("cosine").check(&entries);
}

#[test]
fn miri_the_sine_and_cosine_are_golden_at_a_few_points() {
    let mut entries = golden::Entries::default();
    for turn in [0.01, -0.3, 17.61, -1234.5678] {
        let (sine, cosine) = sin_cos_turns(turn);
        entries.numbers(format!("{turn} turns"), [sine, cosine]);
    }
    golden::fixture!("cosine").check_some(&entries);
}
