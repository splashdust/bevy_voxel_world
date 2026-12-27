//! Curves: their values, gradients and bounds.

mod common;
mod golden;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use bvw_terrain_core::settings::{CaveShape, ConditionKind, StackEntryKind};
use bvw_terrain_core::{
    Bound, BoxBound, BuiltInInput, Curve, CurveForm, CurvePoint, Input, Jet, Jet2,
    Setting, Terraces, hash,
};
use golden::{Entries, fixture};
use serde_json::Map;

/// The input that the curves of these tests are over.
const X: Input = Input::BuiltIn(BuiltInInput::Height);

/// A points curve over `input`.
fn points(input: Input, points: Vec<(f64, Setting)>, repeat: bool) -> Setting {
    Setting::from(Curve {
        input,
        form: CurveForm::Points {
            points: points
                .into_iter()
                .map(|(input, value)| CurvePoint {
                    input,
                    value,
                    other_fields: Map::new(),
                })
                .collect(),
            repeat,
        },
        other_fields: Map::new(),
    })
}

/// A points curve over [`X`] whose points' values are numbers.
fn numbers(pairs: &[(f64, f64)], repeat: bool) -> Setting {
    let pairs = pairs
        .iter()
        .map(|&(x, y)| (x, Setting::Number(y)))
        .collect();
    points(X, pairs, repeat)
}

/// Returns the value of `setting` where [`X`] is `x`.
fn at(setting: &Setting, x: f64) -> f64 {
    setting.value(&mut |_: &Input| x)
}

/// Returns the slope of `setting` along [`X`] where it's `x`: its gradient
/// where X's gradient is (1, 0).
fn slope_at(setting: &Setting, x: f64) -> f64 {
    let jet: Jet2 = setting.value(&mut |_: &Input| Jet2 {
        value: x,
        gradient: [1.0, 0.0],
    });
    jet.gradient[0]
}

#[test]
fn one_point_gives_a_constant() {
    let curve = numbers(&[(3.0, 7.5)], false);

    for x in [-1e9, -4.0, 3.0, 3.5, 1e9] {
        assert_eq!(at(&curve, x), 7.5);
        assert_eq!(slope_at(&curve, x), 0.0);
    }
}

#[test]
fn two_points_make_an_s() {
    let curve = numbers(&[(0.0, 0.0), (1.0, 1.0)], false);

    // Steffen's tangents are 0 at both ends, so the segment is the Hermite
    // cubic 3t² − 2t³.
    assert_eq!(at(&curve, 0.0), 0.0);
    assert_eq!(at(&curve, 0.25), 0.15625);
    assert_eq!(at(&curve, 0.5), 0.5);
    assert_eq!(at(&curve, 0.75), 0.84375);
    assert_eq!(at(&curve, 1.0), 1.0);
    assert_eq!(slope_at(&curve, 0.5), 1.5);
    assert_eq!(slope_at(&curve, 0.0), 0.0);
}

#[test]
fn the_end_values_hold_outside_the_first_and_last_points() {
    let curve = numbers(
        &[(-1.0, -40.0), (0.0, 8.0), (0.5, 40.0), (1.0, 70.0)],
        false,
    );

    for x in [-1e9, -3.0, -1.0] {
        assert_eq!(at(&curve, x), -40.0);
        assert_eq!(slope_at(&curve, x), 0.0);
    }
    for x in [1.0, 1.5, 1e9] {
        assert_eq!(at(&curve, x), 70.0);
        assert_eq!(slope_at(&curve, x), 0.0);
    }
}

#[test]
fn a_curve_passes_through_its_points() {
    let pairs = [
        (-1.0, 0.0),
        (0.2, 30.0),
        (0.6, 12.0),
        (1.0, 90.0),
        (4.0, 90.0),
    ];
    let curve = numbers(&pairs, false);

    for (x, y) in pairs {
        assert_eq!(at(&curve, x), y, "at {x}");
    }
}

#[test]
fn the_tangents_at_the_first_and_last_points_are_0() {
    let curve = numbers(&[(0.0, 1.0), (2.0, 5.0), (3.0, 11.0)], false);

    assert!(slope_at(&curve, 1e-9).abs() < 1e-6);
    assert!(slope_at(&curve, 3.0 - 1e-9).abs() < 1e-6);
}

/// Points with every kind of segment: rising, falling, flat, a peak, a
/// trough, and uneven spacing.
const MIXED: [(f64, f64); 9] = [
    (-3.0, 2.0),
    (-1.0, 5.0),
    (-0.5, 5.0),
    (0.0, -1.0),
    (0.25, -4.0),
    (2.0, 3.0),
    (2.1, 3.5),
    (6.0, 40.0),
    (7.0, 39.0),
];

/// Returns `count` evenly spaced inputs from `from` to `to`.
fn spaced(from: f64, to: f64, count: u32) -> impl Iterator<Item = f64> {
    (0..=count).map(move |step| from + (to - from) * f64::from(step) / f64::from(count))
}

#[test]
fn the_curve_is_c1_at_every_point() {
    let curve = numbers(&MIXED, false);

    for (x, _) in MIXED {
        let before = slope_at(&curve, x - 1e-9);
        let after = slope_at(&curve, x + 1e-9);
        assert!(
            (before - after).abs() < 1e-6,
            "at {x}: {before} and {after}"
        );
    }
}

#[test]
fn no_segment_passes_the_values_at_its_ends() {
    let curve = numbers(&MIXED, false);

    for pair in MIXED.windows(2) {
        let [(x0, y0), (x1, y1)] = [pair[0], pair[1]];
        let (low, high) = if y0 < y1 { (y0, y1) } else { (y1, y0) };
        for x in spaced(x0, x1, 1000) {
            let y = at(&curve, x);
            assert!(low <= y && y <= high, "at {x}: {y} outside {low}..{high}");
        }
    }
}

#[test]
fn monotone_data_stays_monotone() {
    let rising = [
        (0.0, 0.0),
        (1.0, 0.1),
        (1.5, 4.0),
        (5.0, 4.5),
        (5.1, 9.0),
        (9.0, 9.0),
    ];
    let curve = numbers(&rising, false);

    let mut previous = f64::NEG_INFINITY;
    for x in spaced(-1.0, 10.0, 20_000) {
        let y = at(&curve, x);
        assert!(y >= previous, "at {x}: {y} after {previous}");
        assert!(slope_at(&curve, x) >= 0.0, "at {x}");
        previous = y;
    }
}

#[test]
fn the_value_is_the_same_with_or_without_a_gradient() {
    let curve = numbers(&MIXED, false);

    for x in spaced(-4.0, 8.0, 999) {
        let jet: Jet2 = curve.value(&mut |_: &Input| Jet2::constant(x));
        assert_eq!(jet.value.to_bits(), at(&curve, x).to_bits(), "at {x}");
    }
}

/// The fixture's noise layer Benches: a repeating profile of a step.
const BENCHES: [(f64, f64); 3] = [(0.0, 0.0), (5.0, 1.0), (12.0, 12.0)];

#[test]
fn repeat_reads_x_at_x_less_k_periods_and_adds_k_rises() {
    let curve = numbers(&BENCHES, true);

    // P is 12 and R is 12.
    assert_eq!(at(&curve, 5.0), 1.0);
    assert_eq!(at(&curve, 17.0), 13.0);
    assert_eq!(at(&curve, 24.0), 24.0);
    assert_eq!(at(&curve, -7.0), -11.0);
    assert_eq!(at(&curve, -12.0), -12.0);
    assert_eq!(at(&curve, 12_005.0), 12_001.0);
    assert_eq!(at(&curve, 3.0 + 120.0), at(&curve, 3.0) + 120.0);
}

#[test]
fn a_repeating_curve_is_c1_across_its_joins() {
    let curve = numbers(&BENCHES, true);

    for join in [-24.0, -12.0, 0.0, 12.0, 36.0] {
        let (before, after) = (join - 1e-9, join + 1e-9);
        assert!(
            (at(&curve, before) - at(&curve, after)).abs() < 1e-6,
            "at {join}"
        );
        let (slope_before, slope_after) =
            (slope_at(&curve, before), slope_at(&curve, after));
        assert!(
            (slope_before - slope_after).abs() < 1e-6,
            "at {join}: {slope_before} and {slope_after}"
        );
        // The tangent at a join comes from both periods' slopes, 11/7 and
        // 1/5, so the curve doesn't flatten there as a curve's ends do.
        assert!(slope_after > 0.1, "at {join}: {slope_after}");
    }
}

#[test]
fn two_repeating_points_make_a_straight_ramp() {
    let curve = numbers(&[(0.0, 0.0), (2.0, 1.0)], true);

    assert_eq!(at(&curve, 0.5), 0.25);
    assert_eq!(at(&curve, 5.5), 2.75);
    assert_eq!(at(&curve, -3.0), -1.5);
    assert_eq!(slope_at(&curve, 2.0), 0.5);
}

/// A terraces curve over [`X`].
fn terraces(step_height: impl Into<Setting>, sharpness: impl Into<Setting>) -> Setting {
    Setting::from(Curve {
        input: X,
        form: CurveForm::Terraces(Terraces {
            step_height: step_height.into(),
            sharpness: sharpness.into(),
            other_fields: Map::new(),
        }),
        other_fields: Map::new(),
    })
}

#[test]
fn terraces_give_s_times_k_plus_the_ramp_and_the_step() {
    let curve = terraces(6.0, 0.5);

    // t = 0.75: k = 0, f = 0.75 and u = 0.5, so the value is
    // 6 · (0.5 · 0.75 + 0.5 · (0.5 + 0.5 · 0.5⁷)) = 3.76171875.
    assert_eq!(at(&curve, 4.5), 3.76171875);
    // t = 2.25: k = 2, f = 0.25 and u = -0.5, so the value is
    // 6 · (2 + 0.5 · 0.25 + 0.5 · (0.5 − 0.5 · 0.5⁷)) = 14.23828125.
    assert_eq!(at(&curve, 13.5), 14.23828125);
    // At a join and half-way along a step, terraces pass their input.
    for x in [-12.0, -3.0, 0.0, 3.0, 6.0, 9.0, 600.0] {
        assert_eq!(at(&curve, x), x);
    }
}

#[test]
fn sharpness_0_is_the_input_itself() {
    for step_height in [0.5, 1.0, 6.0, 7.3] {
        let curve = terraces(step_height, 0.0);
        for x in spaced(-50.0, 50.0, 997).chain([-1e9, 1e9, 0.1, -0.1]) {
            // s · (k + (x / s − k)), which rounds four times.
            let rounding = 2.0 * f64::EPSILON * (x.abs() + step_height);
            assert!(
                (at(&curve, x) - x).abs() <= rounding,
                "at {x}, step {step_height}"
            );
            assert!((slope_at(&curve, x) - 1.0).abs() <= f64::EPSILON, "at {x}");
        }
    }
}

#[test]
fn terraces_are_monotone_and_within_half_a_step_of_their_input() {
    for (step_height, sharpness) in [(6.0, 0.3), (6.0, 1.0), (0.5, 0.9), (7.3, 0.6)] {
        let curve = terraces(step_height, sharpness);
        let mut previous = f64::NEG_INFINITY;
        for x in spaced(-40.0, 40.0, 40_000) {
            let y = at(&curve, x);
            assert!(y >= previous, "at {x}: {y} after {previous}");
            assert!((y - x).abs() <= step_height / 2.0, "at {x}: {y}");
            previous = y;
        }
    }
}

#[test]
fn the_slope_at_a_join_is_1_plus_6_sharpness_times_the_inputs() {
    for sharpness in [0.0, 0.25, 0.8, 1.0] {
        let curve = terraces(6.0, sharpness);
        for join in [-6.0, 0.0, 6.0, 60.0] {
            let jet: Jet2 = curve.value(&mut |_: &Input| Jet2 {
                value: join,
                gradient: [2.0, -0.5],
            });
            let factor = 1.0 + 6.0 * sharpness;
            assert!((jet.gradient[0] - factor * 2.0).abs() < 1e-12, "{jet:?}");
            assert!((jet.gradient[1] - factor * -0.5).abs() < 1e-12, "{jet:?}");
        }
    }
}

#[test]
fn sharpness_1_makes_treads_flat_across_their_middle() {
    let curve = terraces(6.0, 1.0);

    for middle in [-9.0, 3.0, 9.0] {
        assert_eq!(slope_at(&curve, middle), 0.0, "at {middle}");
    }
}

/// A second input, which nested curves follow.
const V: Input = Input::BuiltIn(BuiltInInput::Depth);
/// A third input.
const W: Input = Input::BuiltIn(BuiltInInput::Slope);

/// The inputs at a column whose position is `p`: X runs along p's second
/// axis, V along its first, and W along both.
fn inputs_at(origin: [f64; 3], p: [f64; 2]) -> impl FnMut(&Input) -> Jet2 {
    move |input: &Input| match input {
        input if *input == X => Jet2 {
            value: origin[0] + p[1],
            gradient: [0.0, 1.0],
        },
        input if *input == V => Jet2 {
            value: origin[1] + p[0],
            gradient: [1.0, 0.0],
        },
        _ => Jet2 {
            value: origin[2] + p[0] + p[1],
            gradient: [1.0, 1.0],
        },
    }
}

/// Returns the gradient of `setting` by central differences, at the
/// position 0 of [`inputs_at`] `origin`.
fn central_differences(setting: &Setting, origin: [f64; 3]) -> [f64; 2] {
    let h = 1e-6;
    let value = |p: [f64; 2]| setting.value(&mut inputs_at(origin, p)).value;
    [
        (value([h, 0.0]) - value([-h, 0.0])) / (2.0 * h),
        (value([0.0, h]) - value([0.0, -h])) / (2.0 * h),
    ]
}

#[test]
fn a_nested_points_gradient_reaches_through_the_tangents() {
    // The middle point's value Y follows V: Y = 1.5 and dY/dV = 1.5 at
    // V = 0, the middle of an S from 0.5 to 2.5.
    let nested = numbers(&[(-1.0, 0.5), (1.0, 2.5)], false);
    let nested = match nested {
        Setting::Curve(mut curve) => {
            curve.input = V;
            Setting::Curve(curve)
        }
        Setting::Number(_) => unreachable!(),
    };
    let curve = points(
        X,
        vec![(0.0, 0.0.into()), (1.0, nested), (3.0, 3.0.into())],
        false,
    );
    let origin = [0.5, 0.0, 0.0];

    let jet = curve.value(&mut inputs_at(origin, [0.0, 0.0]));
    let measured = central_differences(&curve, origin);

    // At x = 0.5, t = 0.5 in the first segment. The tangent at the middle
    // point is p = (2·Y + (3 − Y)/2) / 3, so dm/dY = 0.5, and
    // df/dY = h01(0.5) + h11(0.5) · dm/dY = 0.5 − 0.125 · 0.5 = 0.4375.
    // Along X, f = 3.25t² − 1.75t³, whose slope at 0.5 is 1.9375.
    assert_eq!(jet.value, 0.59375);
    assert_eq!(jet.gradient, [0.4375 * 1.5, 1.9375]);
    let tolerance = 1e-6;
    for axis in [0, 1] {
        assert!(
            (jet.gradient[axis] - measured[axis]).abs() < tolerance,
            "{measured:?}"
        );
    }
    // Leaving the tangents' part out gives h01(0.5) · 1.5 alone.
    let without_tangents = 0.5 * 1.5;
    assert!((without_tangents - measured[0]).abs() > 100.0 * tolerance);
}

/// A curve three deep: points over X, one of whose values is terraces over
/// W whose sharpness follows V, another a repeating curve over V with a
/// point over W.
fn three_deep() -> Setting {
    let over_w = |pairs: &[(f64, f64)]| match numbers(pairs, false) {
        Setting::Curve(mut curve) => {
            curve.input = W;
            Setting::Curve(curve)
        }
        Setting::Number(_) => unreachable!(),
    };
    let sharpness = match numbers(&[(-2.0, 0.1), (2.0, 0.9)], false) {
        Setting::Curve(mut curve) => {
            curve.input = V;
            Setting::Curve(curve)
        }
        Setting::Number(_) => unreachable!(),
    };
    let terraces = match terraces(3.0, sharpness) {
        Setting::Curve(mut curve) => {
            curve.input = W;
            Setting::Curve(curve)
        }
        Setting::Number(_) => unreachable!(),
    };
    let repeating = points(
        V,
        vec![
            (0.0, 1.0.into()),
            (1.0, over_w(&[(-3.0, 1.5), (0.0, 2.0), (3.0, 6.0)])),
            (4.0, 5.0.into()),
        ],
        true,
    );
    points(
        X,
        vec![
            (-2.0, (-4.0).into()),
            (0.0, terraces),
            (1.0, repeating),
            (2.5, over_w(&[(-1.0, 7.0), (1.0, 9.0)])),
            (4.0, 12.0.into()),
        ],
        false,
    )
}

#[test]
fn the_gradient_of_curves_nested_three_deep_matches_central_differences() {
    let curve = three_deep();

    for x in spaced(-2.5, 4.5, 37) {
        for v in [-1.7, 0.3, 2.9, 5.2] {
            for w in [-2.2, -0.6, 0.45, 1.3] {
                let origin = [x, v, w];
                let jet = curve.value(&mut inputs_at(origin, [0.0, 0.0]));
                let measured = central_differences(&curve, origin);
                for axis in [0, 1] {
                    let error = (jet.gradient[axis] - measured[axis]).abs();
                    assert!(
                        error < 1e-5 * (1.0 + measured[axis].abs()),
                        "at {origin:?}: {:?} against {measured:?}",
                        jet.gradient
                    );
                }
            }
        }
    }
}

/// Returns the bound of `setting` where [`X`] lies in `from..=to`.
fn bound_over(setting: &Setting, from: f64, to: f64) -> Bound {
    setting.bound(&mut |_: &Input| Bound {
        least: from,
        most: to,
    })
}

/// Asserts that `bound` is `least..=most`, to within a part in 10¹⁰.
fn assert_near(bound: Bound, least: f64, most: f64) {
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-10 * (1.0 + b.abs());
    assert!(
        close(bound.least, least) && close(bound.most, most),
        "{bound:?}"
    );
    assert!(
        bound.least <= least && most <= bound.most,
        "{bound:?} holds {least}..{most}"
    );
}

#[test]
fn a_points_bound_comes_from_its_ends_and_the_points_within() {
    let curve = numbers(&MIXED, false);

    // Between its ends, -0.75 and 0.1, lie the points (-0.5, 5) and (0, -1),
    // and the value at 0.1, on the way down to -4, is below -1.
    assert!(at(&curve, 0.1) < -1.0);
    assert_near(bound_over(&curve, -0.75, 0.1), at(&curve, 0.1), 5.0);
    let (a, b) = (at(&curve, 0.5), at(&curve, 1.75));
    assert_near(bound_over(&curve, 0.5, 1.75), a, b);
    assert_near(bound_over(&curve, -1e9, -2.0), 2.0, at(&curve, -2.0));
    assert_near(bound_over(&curve, 8.0, 1e9), 39.0, 39.0);
    assert_near(
        bound_over(&curve, f64::NEG_INFINITY, f64::INFINITY),
        -4.0,
        40.0,
    );
}

#[test]
fn a_nested_points_bound_comes_from_its_curves_bound_over_its_inputs_interval() {
    let nested = match numbers(&[(-1.0, 0.5), (1.0, 2.5)], false) {
        Setting::Curve(mut curve) => {
            curve.input = V;
            Setting::Curve(curve)
        }
        Setting::Number(_) => unreachable!(),
    };
    let curve = points(
        X,
        vec![(0.0, 0.0.into()), (1.0, nested), (3.0, 3.0.into())],
        false,
    );
    let mut inputs = |input: &Input| match input {
        // The nested curve's bound over V in 0..1 is 1.5..2.5.
        input if *input == V => Bound {
            least: 0.0,
            most: 1.0,
        },
        _ => Bound {
            least: 0.5,
            most: 2.0,
        },
    };

    // Each end lies within a segment that reaches the nested point, so it
    // lies between that segment's ends: 0..2.5 and 1.5..3.
    assert_near(curve.bound(&mut inputs), 0.0, 3.0);
}

#[test]
fn a_repeating_bound_counts_the_rise_of_each_period_it_spans() {
    let curve = numbers(&BENCHES, true);

    let (a, b) = (at(&curve, 13.0), at(&curve, 16.0));
    assert_near(bound_over(&curve, 13.0, 16.0), a, b);
    // The profile rises, so over several periods the ends bound it.
    let (a, b) = (at(&curve, -30.0), at(&curve, 50.0));
    assert_near(bound_over(&curve, -30.0, 50.0), a, b);
    let bound = bound_over(&curve, f64::NEG_INFINITY, 0.0);
    assert_eq!(
        (bound.least, bound.most),
        (f64::NEG_INFINITY, f64::INFINITY)
    );
}

#[test]
fn a_terraces_bound_comes_from_its_ends_or_half_a_step_about_its_input() {
    let curve = terraces(6.0, 0.7);
    let (a, b) = (at(&curve, -4.0), at(&curve, 13.0));
    assert_near(bound_over(&curve, -4.0, 13.0), a, b);

    // The step height follows X too: over -4..0.5 it's bound by 2..7.0625,
    // so the terraces lie within 3.53125 of their input.
    let following = terraces(numbers(&[(-1.0, 2.0), (1.0, 8.0)], false), 0.7);
    assert_near(bound_over(&following, -4.0, 0.5), -7.53125, 4.03125);
}

/// A source of numbers from 0 to 1, from the crate's hash.
struct Draws(u64);

impl Draws {
    fn next(&mut self) -> f64 {
        self.0 = hash(self.0, 1u32);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn between(&mut self, from: f64, to: f64) -> f64 {
        from + (to - from) * self.next()
    }

    fn chance(&mut self, chance: f64) -> bool {
        self.next() < chance
    }

    fn input(&mut self) -> Input {
        match (self.next() * 3.0) as u32 {
            0 => X,
            1 => V,
            _ => W,
        }
    }

    /// Returns a random setting nested at most `depth` deep, whose numbers
    /// lie in `from..to`. Only a setting whose range is `free` may be
    /// terraces, which follow their input wherever it goes, or repeat, which
    /// rises with each period.
    fn setting(&mut self, depth: u32, from: f64, to: f64, free: bool) -> Setting {
        if depth == 0 || self.chance(0.3) {
            return Setting::Number(self.between(from, to));
        }
        let input = self.input();
        if free && self.chance(0.25) {
            let step_height = self.setting(depth - 1, 0.5, 8.0, false);
            let sharpness = self.setting(depth - 1, 0.0, 1.0, false);
            let mut curve = terraces(step_height, sharpness);
            if let Setting::Curve(curve) = &mut curve {
                curve.input = input;
            }
            return curve;
        }
        let count = 1 + (self.next() * 6.0) as u32;
        let mut x = self.between(-20.0, 20.0);
        let mut pairs = Vec::new();
        for _ in 0..count {
            pairs.push((x, self.setting(depth - 1, from, to, free)));
            x += self.between(0.05, 6.0);
        }
        let repeat = free && count > 1 && self.chance(0.3);
        points(input, pairs, repeat)
    }

    /// Returns a random interval within -60..60, sometimes one value.
    fn interval(&mut self) -> Bound {
        let centre = self.between(-60.0, 60.0);
        let half = match (self.next() * 5.0) as u32 {
            0 => 0.0,
            1 => 0.01,
            2 => 0.5,
            3 => 4.0,
            _ => 30.0,
        };
        Bound {
            least: centre - half,
            most: centre + half,
        }
    }
}

#[test]
fn no_sampled_value_falls_outside_its_bound() {
    let mut draws = Draws(0x5eed);
    for trial in 0..3000 {
        let curve = draws.setting(3, -10.0, 10.0, true);
        let box_ = [draws.interval(), draws.interval(), draws.interval()];
        let interval_of = |input: &Input| match input {
            input if *input == X => box_[0],
            input if *input == V => box_[1],
            _ => box_[2],
        };
        let bound = curve.bound(&mut |input: &Input| interval_of(input));
        for _ in 0..200 {
            let sample =
                box_.map(|interval| draws.between(interval.least, interval.most));
            let value = curve.value(&mut |input: &Input| match input {
                input if *input == X => sample[0],
                input if *input == V => sample[1],
                _ => sample[2],
            });
            assert!(
                bound.least <= value && value <= bound.most,
                "trial {trial}: {value} at {sample:?} is outside {bound:?} over {box_:?}: \
                 {curve:?}"
            );
        }
    }
}

/// Returns the bounds over a box of an input whose value lies in `value`
/// and whose gradient's components lie within `±reach`.
fn input_bounds(value: Bound, reach: [f64; 2]) -> BoxBound {
    BoxBound {
        value,
        gradient: reach.map(|reach| Bound {
            least: -reach,
            most: reach,
        }),
        slope: (reach[0] * reach[0] + reach[1] * reach[1]).sqrt(),
        hessian: 0.0,
        third: 0.0,
    }
}

#[test]
fn a_points_slope_along_its_input_is_at_most_twice_its_segments() {
    // The S from 0 to 1 is steepest at its middle, 1.5, within twice its
    // segment's slope of 1.
    let curve = numbers(&[(0.0, 0.0), (1.0, 1.0)], false);
    let x = BoxBound {
        gradient: [Bound::exactly(1.0), Bound::exactly(0.0)],
        slope: 1.0,
        ..input_bounds(
            Bound {
                least: 0.25,
                most: 0.75,
            },
            [0.0; 2],
        )
    };
    let bound = curve.box_bound(&mut |_: &Input| x);
    assert_near(bound.value, 0.15625, 0.84375);
    assert_near(bound.gradient[0], 0.0, 2.0);
    assert_near(bound.gradient[1], 0.0, 0.0);
    assert!((bound.slope - 2.0).abs() < 1e-9, "{bound:?}");
    // Its second and third derivatives are 6 − 12t and −12 here: at most 6
    // and 12 times its slope.
    assert!((bound.hessian - 6.0).abs() < 1e-9, "{bound:?}");
    assert!((bound.third - 12.0).abs() < 1e-9, "{bound:?}");
    // Beyond its points it holds its end values, and doesn't vary.
    let beyond = BoxBound {
        value: Bound {
            least: 2.0,
            most: 9.0,
        },
        ..x
    };
    let bound = curve.box_bound(&mut |_: &Input| beyond);
    assert_eq!(bound.gradient, [Bound::exactly(0.0); 2]);
    assert_eq!(bound.slope, 0.0);
}

#[test]
fn terraces_slope_along_their_input_lies_between_1_less_and_1_plus_6_sharpness() {
    let curve = terraces(2.0, 0.5);
    let x = BoxBound {
        gradient: [Bound::exactly(2.0), Bound::exactly(0.0)],
        slope: 2.0,
        ..input_bounds(
            Bound {
                least: -3.0,
                most: 5.0,
            },
            [0.0; 2],
        )
    };
    let bound = curve.box_bound(&mut |_: &Input| x);
    assert_near(bound.gradient[0], 1.0, 8.0);
    assert!((bound.slope - 8.0).abs() < 1e-9, "{bound:?}");
    // 84σ/s along the input, times its slope squared.
    assert!(
        (bound.hessian - 84.0 * 0.5 / 2.0 * 4.0).abs() < 1e-9,
        "{bound:?}"
    );
}

#[test]
fn no_sampled_gradient_falls_outside_its_box_bound() {
    let mut draws = Draws(0xb0b0);
    for trial in 0..2000 {
        let curve = draws.setting(3, -10.0, 10.0, true);
        let boxes = [0; 3].map(|_| {
            let reach = [draws.between(0.0, 3.0), draws.between(0.0, 3.0)];
            input_bounds(draws.interval(), reach)
        });
        let of = |input: &Input| match input {
            input if *input == X => 0,
            input if *input == V => 1,
            _ => 2,
        };
        let bound = curve.box_bound(&mut |input: &Input| boxes[of(input)]);
        for _ in 0..100 {
            let jets = boxes.map(|bounds| Jet2 {
                value: draws.between(bounds.value.least, bounds.value.most),
                gradient: [0, 1].map(|axis| {
                    let reach = bounds.gradient[axis].most;
                    draws.between(-reach, reach)
                }),
            });
            let jet = curve.value(&mut |input: &Input| jets[of(input)]);
            let [gx, gz] = jet.gradient;
            let slope = (gx * gx + gz * gz).sqrt();
            assert!(
                bound.value.contains(jet.value)
                    && bound.gradient[0].contains(gx)
                    && bound.gradient[1].contains(gz)
                    && slope <= bound.slope,
                "trial {trial}: {jet:?} at {jets:?} is outside {bound:?} over {boxes:?}: \
                 {curve:?}"
            );
        }
    }
}

/// Returns every setting of `settings` that can be a curve, each named as
/// the panel names it.
fn every_setting(
    settings: &bvw_terrain_core::TerrainSettings,
) -> Vec<(String, &Setting)> {
    let mut all = Vec::new();
    for field in &settings.noise_fields {
        let item = format!("noise field {:?}", field.name);
        all.push((format!("{item}: roughness"), &field.roughness));
        all.push((format!("{item}: valley smoothing"), &field.valley_smoothing));
        all.push((format!("{item}: slope smoothing"), &field.slope_smoothing));
        all.push((format!("{item}: warp strength"), &field.warp_strength));
        for (place, steering) in (1..).zip(&field.steerings) {
            all.push((
                format!("{item}: steering {place}'s target"),
                &steering.target,
            ));
            all.push((
                format!("{item}: steering {place}'s strength"),
                &steering.strength,
            ));
        }
    }
    for entry in &settings.stack {
        match &entry.kind {
            StackEntryKind::NoiseLayer(layer) => {
                let item = format!("noise layer {:?}", entry.name);
                all.push((format!("{item}: height"), &layer.height));
                all.push((format!("{item}: smoothness"), &layer.smoothness));
                all.push((format!("{item}: opacity"), &layer.opacity));
            }
            StackEntryKind::ErosionStep(step) => {
                let item = format!("erosion step {:?}", entry.name);
                let (power, gullies) = (&step.stream_power, &step.gully_filter);
                all.push((format!("{item}: erodibility"), &power.erodibility));
                all.push((format!("{item}: gully strength"), &gullies.strength));
                all.push((format!("{item}: gully weight"), &gullies.weight));
                all.push((format!("{item}: gully detail"), &gullies.detail));
            }
        }
    }
    for layer in &settings.soil_layers {
        all.push((
            format!("soil layer {:?}: thickness", layer.name),
            &layer.thickness,
        ));
    }
    for rule in &settings.material_rules {
        let item = format!("material rule {:?}", rule.name);
        for (place, condition) in (1..).zip(&rule.conditions) {
            match &condition.kind {
                ConditionKind::Range { from, to, .. } => {
                    for (end, setting) in [("from", from), ("to", to)] {
                        if let Some(setting) = setting {
                            all.push((
                                format!("{item}: condition {place}'s {end}"),
                                setting,
                            ));
                        }
                    }
                }
                ConditionKind::Chance { chance } => {
                    all.push((format!("{item}: condition {place}'s chance"), chance));
                }
                ConditionKind::SoilLayers { .. } | ConditionKind::NearestWater { .. } => {
                }
            }
        }
    }
    for carver in &settings.cave_carvers {
        let item = format!("cave carver {:?}", carver.name);
        match &carver.shape {
            CaveShape::Rooms { openness, .. } => {
                all.push((format!("{item}: openness"), openness));
            }
            CaveShape::Tunnels { width } | CaveShape::Fissures { width } => {
                all.push((format!("{item}: width"), width));
            }
        }
    }
    all
}

/// Returns every curve within `setting`, itself first, each named as a
/// problem in it would name it: "height at point 3's point 1".
fn curves_within(name: &str, setting: &Setting, nested: &str) -> Vec<(String, Curve)> {
    let Setting::Curve(curve) = setting else {
        return Vec::new();
    };
    let mut curves = vec![(format!("{name}{nested}"), (**curve).clone())];
    let joint = if nested.is_empty() { " at" } else { "'s" };
    match &curve.form {
        CurveForm::Points { points, .. } => {
            for (place, point) in (1..).zip(points) {
                let nested = format!("{nested}{joint} point {place}");
                curves.extend(curves_within(name, &point.value, &nested));
            }
        }
        CurveForm::Terraces(terraces) => {
            let step_height = format!("{nested}'s step height");
            curves.extend(curves_within(name, &terraces.step_height, &step_height));
            let sharpness = format!("{nested}'s sharpness");
            curves.extend(curves_within(name, &terraces.sharpness, &sharpness));
        }
    }
    curves
}

/// Adds to `samples` the inputs at which every curve within `curve`,
/// itself included, is to be read: by input, each point's input, the
/// half-way points between them, values outside the first and the last
/// point near and far, and ±1e9; or for terraces, every quarter of a step
/// from -9/4 of a step to 9/4, and ±1e9.
fn add_samples(curve: &Curve, samples: &mut Vec<(Input, Vec<f64>)>) {
    let mut these = vec![-1e9, 1e9];
    match &curve.form {
        CurveForm::Points { points, .. } => {
            let (first, last) = (points[0].input, points[points.len() - 1].input);
            let span = if last > first { last - first } else { 1.0 };
            these.extend([first - span / 2.0, first - span * 2.5]);
            these.extend([last + span / 2.0, last + span * 2.5]);
            for pair in points.windows(2) {
                these.push((pair[0].input + pair[1].input) / 2.0);
            }
            for point in points {
                these.push(point.input);
                if let Setting::Curve(nested) = &point.value {
                    add_samples(nested, samples);
                }
            }
        }
        CurveForm::Terraces(terraces) => {
            let step = match terraces.step_height {
                Setting::Number(step) => step,
                Setting::Curve(_) => 1.0,
            };
            these.extend((-9..=9).map(|quarter| f64::from(quarter) * step / 4.0));
            for setting in [&terraces.step_height, &terraces.sharpness] {
                if let Setting::Curve(nested) = setting {
                    add_samples(nested, samples);
                }
            }
        }
    }
    match samples.iter_mut().find(|(input, _)| *input == curve.input) {
        Some((_, inputs)) => inputs.extend(these),
        None => samples.push((curve.input.clone(), these)),
    }
}

#[test]
fn every_curve_of_the_fixture_settings_is_golden() {
    let settings = common::settings();
    let mut entries = Entries::default();
    for (name, setting) in every_setting(&settings) {
        for (name, curve) in curves_within(&name, setting, "") {
            let mut samples = Vec::new();
            add_samples(&curve, &mut samples);
            for (_, inputs) in &mut samples {
                inputs.sort_by(f64::total_cmp);
                inputs.dedup();
            }
            // Reading i takes each input's i-th sample, wrapping around,
            // with a gradient of (1, 0) for the curve's own input and (0, 1)
            // for the inputs of the curves within it. Bound i is over each
            // input's i-th and next samples. The last bound is over ±1e9.
            let count = samples
                .iter()
                .map(|(_, inputs)| inputs.len())
                .fold(0, |a, b| a.max(b));
            let sample = |input: &Input, i| {
                let (_, inputs) = samples.iter().find(|(held, _)| held == input).unwrap();
                inputs[i % inputs.len()]
            };
            let setting = Setting::from(curve.clone());
            let (mut read, mut values, mut gradients, mut bounds) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for i in 0..count {
                read.extend(samples.iter().map(|(input, _)| sample(input, i)));
                let jet = setting.value(&mut |input: &Input| Jet2 {
                    value: sample(input, i),
                    gradient: if *input == curve.input {
                        [1.0, 0.0]
                    } else {
                        [0.0, 1.0]
                    },
                });
                values.push(jet.value);
                gradients.extend(jet.gradient);
                let bound = setting.bound(&mut |input: &Input| {
                    Bound::between(sample(input, i), sample(input, i + 1))
                });
                bounds.extend([bound.least, bound.most]);
            }
            let bound = setting.bound(&mut |_: &Input| Bound::between(-1e9, 1e9));
            bounds.extend([bound.least, bound.most]);
            entries.numbers(format!("{name}: inputs"), read);
            entries.numbers(format!("{name}: values"), values);
            entries.numbers(format!("{name}: gradients"), gradients);
            entries.numbers(format!("{name}: bounds"), bounds);
        }
    }

    fixture!("curves").check(&entries);
}
