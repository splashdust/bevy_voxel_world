//! Evaluating settings
//!
//! This module evaluates a setting from the input values supplied by the
//! caller. The same calculation works for noise, the surface below a layer
//! and voxel depth.
//!
//! With [`Jet2`] inputs, the chain rule propagates gradients through the
//! values and tangents of nested curves.
//!
//! For a bound over an input interval, the evaluator checks both ends and all
//! curve points inside it. Each segment stays between its endpoint values.
//! Nested curves contribute bounds over their own input intervals.
//!
//! [`Jet2`]: crate::Jet2

use super::{Curve, CurveForm, Input, Setting};
use crate::bound::{Bound, BoxBound, greatest_of, least_of, length, times_size};
use crate::jet::Jet;

/// How much a bound is widened at each end, as a fraction of the size of
/// the values it's worked out from: 2⁻⁴⁰, thousands of ulps. A value
/// between two others can round past them by an ulp or two, so a bound from
/// the ends alone could miss it.
const ROUNDING: f64 = 1.0 / 1_099_511_627_776.0;

impl Setting {
    /// Returns the setting's value, where `inputs` gives the value of each
    /// input its curves follow, with its derivatives: as an `f64` for the
    /// value alone, or as a [`Jet2`](crate::Jet2) for the value with its
    /// gradient.
    ///
    /// Settings that the one checker refuses give values of no meaning, but
    /// never a panic.
    pub fn value<J: Jet>(&self, inputs: &mut impl FnMut(&Input) -> J) -> J {
        match self {
            Self::Number(number) => J::constant(*number),
            Self::Curve(curve) => curve.value(inputs),
        }
    }

    /// Returns the bound on the setting's value, where `inputs` gives the
    /// bound on each input its curves follow, such as its bound over a box
    /// of columns.
    pub fn bound(&self, inputs: &mut impl FnMut(&Input) -> Bound) -> Bound {
        match self {
            Self::Number(number) => Bound::exactly(*number),
            Self::Curve(curve) => curve.bound(inputs),
        }
    }

    /// Returns the bounds over a box of columns on the setting's value and
    /// on its derivatives, where `inputs` gives those of each input its
    /// curves follow.
    ///
    /// The value's bound is [`bound`](Self::bound)'s. The gradient's
    /// carries, by the chain rule, a bound on the curve's slope along its
    /// input and one on how far its value moves with the values of its
    /// points:
    ///
    /// - a points curve's slope along its input lies between 0 and twice
    ///   the slope of the segment it's in, since Steffen's tangents are at
    ///   most twice the slopes beside them, and its second and third
    ///   derivatives are at most 6 and 12 times that slope over the
    ///   segment's width and its square. Its value moves
    ///   with its points' values by at most 1 + w/w′ in all, w the widest
    ///   segment and w′ the narrowest, plus twice the most periods a
    ///   repeating curve rises by;
    /// - terraces' slope along their input lies between 1 − σ and 1 + 6σ,
    ///   and their second and third derivatives are at most 84σ/s and
    ///   840σ/s². Their value moves
    ///   with their sharpness by at most 0.32·s, and with their step height
    ///   by at most σ·(0.32 + 6|x/s|).
    ///
    /// The bounds on the second and third derivatives are infinite where a
    /// curve's points' values, or terraces' step height or sharpness, vary
    /// across the box.
    pub fn box_bound(&self, inputs: &mut impl FnMut(&Input) -> BoxBound) -> BoxBound {
        match self {
            Self::Number(number) => BoxBound::exactly(*number),
            Self::Curve(curve) => curve.box_bound(inputs),
        }
    }
}

impl Setting {
    /// Returns the setting's value as [`value`](Self::value) does, where
    /// `inputs` may give an input no value, as height above water has none
    /// where no water lies within the cap. A points curve over an input
    /// with no value gives its last point's value, as if its input lay far
    /// beyond it, and terraces give +∞, since they never lie more than half
    /// a step from their input.
    pub(crate) fn value_or_last(
        &self,
        inputs: &mut impl FnMut(&Input) -> Option<f64>,
    ) -> f64 {
        let curve = match self {
            Self::Number(number) => return *number,
            Self::Curve(curve) => curve,
        };
        let x = inputs(&curve.input);
        match &curve.form {
            CurveForm::Points { points, repeat } => match x {
                Some(x) => points_value(
                    points,
                    |point| point.input,
                    &mut |point| point.value.value_or_last(inputs),
                    *repeat,
                    x,
                ),
                None => points
                    .last()
                    .map_or(0.0, |last| last.value.value_or_last(inputs)),
            },
            CurveForm::Terraces(terraces) => match x {
                Some(x) => {
                    let step_height = terraces.step_height.value_or_last(inputs);
                    let sharpness = terraces.sharpness.value_or_last(inputs);
                    terraces_value(x, step_height, sharpness)
                }
                None => f64::INFINITY,
            },
        }
    }

    /// Returns the bound on the setting's value as [`bound`](Self::bound)
    /// does, where `inputs` may give an input no value: see
    /// [`value_or_last`](Self::value_or_last).
    #[cfg_attr(
        not(feature = "precompute"),
        allow(
            dead_code,
            reason = "only the base top and the panel's flags bound them"
        )
    )]
    pub(crate) fn bound_or_last(
        &self,
        inputs: &mut impl FnMut(&Input) -> Option<Bound>,
    ) -> Bound {
        let curve = match self {
            Self::Number(number) => return Bound::exactly(*number),
            Self::Curve(curve) => curve,
        };
        let x = inputs(&curve.input);
        match &curve.form {
            CurveForm::Points { points, repeat } => match x {
                Some(x) => {
                    let held: Vec<(f64, Bound)> = points
                        .iter()
                        .map(|point| (point.input, point.value.bound_or_last(inputs)))
                        .collect();
                    points_bound(&held, *repeat, x)
                }
                None => points
                    .last()
                    .map_or(Bound::exactly(0.0), |last| last.value.bound_or_last(inputs)),
            },
            CurveForm::Terraces(terraces) => match x {
                Some(x) => {
                    let step_height = terraces.step_height.bound_or_last(inputs);
                    let sharpness = terraces.sharpness.bound_or_last(inputs);
                    terraces_bound(x, step_height, sharpness)
                }
                None => Bound::exactly(f64::INFINITY),
            },
        }
    }
}

impl Curve {
    /// Returns the curve's value where `inputs` gives the value of its input
    /// and of every input its nested curves follow: see
    /// [`Setting::value`].
    pub fn value<J: Jet>(&self, inputs: &mut impl FnMut(&Input) -> J) -> J {
        let x = inputs(&self.input);
        match &self.form {
            CurveForm::Points { points, repeat } => points_value(
                points,
                |point| point.input,
                &mut |point| point.value.value(inputs),
                *repeat,
                x,
            ),
            CurveForm::Terraces(terraces) => {
                let step_height = terraces.step_height.value(inputs);
                let sharpness = terraces.sharpness.value(inputs);
                terraces_value(x, step_height, sharpness)
            }
        }
    }

    /// Returns the bound on the curve's value where `inputs` gives the
    /// bound on its input and on every input its nested curves follow: see
    /// [`Setting::bound`].
    pub fn bound(&self, inputs: &mut impl FnMut(&Input) -> Bound) -> Bound {
        let x = inputs(&self.input);
        match &self.form {
            CurveForm::Points { points, repeat } => {
                let held: Vec<(f64, Bound)> = points
                    .iter()
                    .map(|point| (point.input, point.value.bound(inputs)))
                    .collect();
                points_bound(&held, *repeat, x)
            }
            CurveForm::Terraces(terraces) => {
                let step_height = terraces.step_height.bound(inputs);
                let sharpness = terraces.sharpness.bound(inputs);
                terraces_bound(x, step_height, sharpness)
            }
        }
    }
}

impl Curve {
    /// Returns the bounds over a box of columns on the curve's value and on
    /// its derivatives, where `inputs` gives those of its input and of every
    /// input its nested curves follow: see [`Setting::box_bound`].
    pub fn box_bound(&self, inputs: &mut impl FnMut(&Input) -> BoxBound) -> BoxBound {
        let x = inputs(&self.input);
        match &self.form {
            CurveForm::Points { points, repeat } => {
                let held: Vec<(f64, BoxBound)> = points
                    .iter()
                    .map(|point| (point.input, point.value.box_bound(inputs)))
                    .collect();
                points_box_bound(&held, *repeat, x)
            }
            CurveForm::Terraces(terraces) => {
                let step_height = terraces.step_height.box_bound(inputs);
                let sharpness = terraces.sharpness.box_bound(inputs);
                terraces_box_bound(x, step_height, sharpness)
            }
        }
    }
}

/// Returns the bounds over a box on a value that follows `x` with a slope
/// along it within `slope` and second and third derivatives at most `bends`
/// in size, and moves with other values by `moved` along each axis and
/// `moved_slope` in all, by the chain rule. Where the bends are NaN, the
/// bounds on the second and third derivatives are infinite.
fn chained(
    value: Bound,
    x: BoxBound,
    slope: Bound,
    bends: [f64; 2],
    moved: [f64; 2],
    moved_slope: f64,
) -> BoxBound {
    let gradient = [0, 1].map(|axis| {
        slope.product(x.gradient[axis]).plus(Bound {
            least: -moved[axis],
            most: moved[axis],
        })
    });
    let steepest = slope.size();
    let [bend, turn] = bends;
    let (hessian, third) = match bend.is_nan() || turn.is_nan() {
        true => (f64::INFINITY, f64::INFINITY),
        false => {
            let squared = times_size(x.slope, x.slope);
            (
                times_size(bend, squared) + times_size(steepest, x.hessian),
                times_size(turn, times_size(squared, x.slope))
                    + 3.0 * times_size(bend, times_size(x.slope, x.hessian))
                    + times_size(steepest, x.third),
            )
        }
    };
    let bounds = BoxBound {
        value,
        gradient,
        slope: least_of(
            times_size(steepest, x.slope) + moved_slope,
            length(gradient),
        ),
        hessian,
        third,
    };
    let margin = |bound: Bound| ROUNDING * (bound.magnitude() + bounds.slope);
    BoxBound {
        gradient: bounds
            .gradient
            .map(|component| component.widened(margin(component))),
        slope: bounds.slope + ROUNDING * bounds.slope,
        ..bounds
    }
}

/// Returns the bounds over a box on a points curve over `x`, whose points'
/// inputs and bounds are `held`: see [`Setting::box_bound`].
fn points_box_bound(held: &[(f64, BoxBound)], repeat: bool, x: BoxBound) -> BoxBound {
    let values: Vec<(f64, Bound)> = held
        .iter()
        .map(|(input, bound)| (*input, bound.value))
        .collect();
    let value = points_bound(&values, repeat, x.value);
    let (slope, bends) = points_slope(&values, repeat, x.value);
    let varying = held.iter().any(|(_, bound)| !bound.is_constant());
    if !varying {
        return chained(value, x, slope, bends, [0.0; 2], 0.0);
    }
    // How far the value moves with its points' values, in all: the
    // Hermite weights of a segment's ends sum to 1, the tangents' weights
    // to at most w/4, and Steffen's tangents move with the values they're
    // worked out from by at most 4/w′ in all.
    let widths: Vec<f64> = held.windows(2).map(|pair| pair[1].0 - pair[0].0).collect();
    let (mut widest, mut narrowest) = (0.0, f64::INFINITY);
    for &width in &widths {
        widest = greatest_of(width, widest);
        narrowest = least_of(width, narrowest);
    }
    let mut reach = match widths.is_empty() {
        true => 1.0,
        false => 1.0 + widest / narrowest,
    };
    if reach.is_nan() || reach < 1.0 {
        reach = f64::INFINITY;
    }
    let period = match (held.first(), held.last()) {
        (Some(first), Some(last)) => last.0 - first.0,
        _ => 0.0,
    };
    if repeat && period > 0.0 {
        let first = held[0].0;
        let periods = |end: f64| ((end - first) / period).floor().abs();
        let most = greatest_of(periods(x.value.least), periods(x.value.most));
        reach = match most.is_finite() {
            true => reach + 2.0 * most,
            false => f64::INFINITY,
        };
    }
    let mut moved = [0.0; 2];
    let mut moved_slope: f64 = 0.0;
    for (_, bound) in held {
        for (axis, moved) in moved.iter_mut().enumerate() {
            *moved = greatest_of(*moved, bound.gradient[axis].size());
        }
        moved_slope = greatest_of(moved_slope, bound.slope);
    }
    chained(
        value,
        x,
        slope,
        [f64::NAN; 2],
        moved.map(|moved| times_size(reach, moved)),
        times_size(reach, moved_slope),
    )
}

/// Returns the bound on a points curve's slope along its input over `x`,
/// with its points' inputs and value bounds `held`, and the most its second
/// and third derivatives there can be, from the segments `x` reaches.
fn points_slope(held: &[(f64, Bound)], repeat: bool, x: Bound) -> (Bound, [f64; 2]) {
    let mut slope = Bound::exactly(0.0);
    let mut bends: [f64; 2] = [0.0; 2];
    if held.len() < 2 {
        return (slope, bends);
    }
    let (first, last) = (held[0].0, held[held.len() - 1].0);
    let period = last - first;
    // The spans of the input, within a period if it repeats, that `x`
    // reaches.
    let all = (f64::NEG_INFINITY, f64::INFINITY);
    let spans: Vec<(f64, f64)> = if !(x.least.is_finite() && x.most.is_finite()) {
        vec![all]
    } else if !repeat || period.is_nan() || period <= 0.0 {
        vec![(x.least, x.most)]
    } else if x.most - x.least >= period {
        vec![all]
    } else {
        let k = ((x.least - first) / period).floor();
        let (from, to) = (x.least - k * period, x.most - k * period);
        match to <= last {
            true => vec![(from, to)],
            false => vec![(from, last), (first, to - period)],
        }
    };
    for pair in held.windows(2) {
        let ((x0, y0), (x1, y1)) = (pair[0], pair[1]);
        let reached = spans.iter().any(|&(from, to)| from <= x1 && x0 <= to);
        if !reached {
            continue;
        }
        let width = x1 - x0;
        let secant = y1.minus(y0).times(1.0 / width);
        slope = slope.hull(secant.times(2.0));
        bends[0] = greatest_of(bends[0], 6.0 * secant.size() / width);
        bends[1] = greatest_of(bends[1], 12.0 * secant.size() / (width * width));
    }
    (slope, bends)
}

/// Returns the bounds over a box on terraces over `x` whose step height and
/// sharpness lie within theirs: see [`Setting::box_bound`].
fn terraces_box_bound(
    x: BoxBound,
    step_height: BoxBound,
    sharpness: BoxBound,
) -> BoxBound {
    let value = terraces_bound(x.value, step_height.value, sharpness.value);
    let sharpest = sharpness.value.size();
    let slope = Bound {
        least: 1.0 - sharpest,
        most: 1.0 + 6.0 * sharpest,
    };
    let fixed = step_height.is_constant() && sharpness.is_constant();
    let lowest = step_height.value.least.abs();
    let highest = step_height.value.size();
    if fixed {
        let bends = [
            84.0 * sharpest / lowest,
            840.0 * sharpest / (lowest * lowest),
        ];
        return chained(value, x, slope, bends, [0.0; 2], 0.0);
    }
    let by_sharpness = 0.32 * highest;
    let by_height = sharpest * (0.32 + 6.0 * x.value.size() / lowest);
    let moved = [0, 1].map(|axis| {
        times_size(by_sharpness, sharpness.gradient[axis].size())
            + times_size(by_height, step_height.gradient[axis].size())
    });
    let moved_slope = times_size(by_sharpness, sharpness.slope)
        + times_size(by_height, step_height.slope);
    chained(value, x, slope, [f64::NAN; 2], moved, moved_slope)
}

/// Returns the bound on terraces over `x` whose step height and sharpness
/// lie within theirs.
///
/// Terraces of a fixed step height and sharpness never fall as their input
/// rises, so they're bound by their values at the ends of its interval.
/// Where either follows an input, they're bound by never lying more than
/// half a step from their input.
fn terraces_bound(x: Bound, step_height: Bound, sharpness: Bound) -> Bound {
    let fixed = step_height.is_exact() && sharpness.is_exact();
    let bound = match fixed && x.least.is_finite() && x.most.is_finite() {
        true => {
            let at = |x| terraces_value(x, step_height.least, sharpness.least);
            Bound::between(at(x.least), at(x.most))
        }
        false => {
            let half_a_step = step_height.most * 0.5;
            Bound {
                least: x.least - half_a_step,
                most: x.most + half_a_step,
            }
        }
    };
    bound.widened(ROUNDING * (bound.magnitude() + step_height.magnitude()))
}

/// Returns the bound on a points curve over `x`, whose points' inputs and
/// bounds are `held`: see [`points_value`].
///
/// A repeating curve's bound over an interval that spans periods is its
/// bound over the part of each period the interval covers, each risen by
/// its period's k·R. A period it covers whole is bound by every point.
fn points_bound(held: &[(f64, Bound)], repeat: bool, x: Bound) -> Bound {
    let (Some(first), Some(last)) = (held.first(), held.last()) else {
        return Bound::exactly(0.0);
    };
    let every_point = held
        .iter()
        .fold(first.1, |hull, (_, bound)| hull.hull(*bound));
    let period = last.0 - first.0;
    let bound = if !repeat || period.is_nan() || period <= 0.0 {
        span_bound(held, false, x.least, x.most)
    } else {
        let rise = last.1.minus(first.1);
        if !(x.least.is_finite() && x.most.is_finite()) {
            match rise == Bound::exactly(0.0) {
                true => every_point,
                false => Bound::between(f64::NEG_INFINITY, f64::INFINITY),
            }
        } else {
            let first_k = ((x.least - first.0) / period).floor();
            let last_k = ((x.most - first.0) / period).floor();
            let from = x.least - first_k * period;
            if first_k == last_k {
                let to = x.most - first_k * period;
                span_bound(held, true, from, to).plus(rise.times(first_k))
            } else {
                let to = x.most - last_k * period;
                let head = span_bound(held, true, from, last.0).plus(rise.times(first_k));
                let tail = span_bound(held, true, first.0, to).plus(rise.times(last_k));
                let mut bound = head.hull(tail);
                if last_k - first_k >= 2.0 {
                    // k·R is linear in k, so the periods between are bound
                    // by the first and the last of them.
                    let between = every_point.plus(rise.times(first_k + 1.0));
                    bound = bound
                        .hull(between)
                        .hull(every_point.plus(rise.times(last_k - 1.0)));
                }
                bound
            }
        }
    };
    let size = held.iter().fold(0.0, |size, (_, bound)| {
        let magnitude = bound.magnitude();
        if magnitude > size { magnitude } else { size }
    });
    bound.widened(ROUNDING * (bound.magnitude() + size))
}

/// Returns the bound on a points curve, with `held` its points' inputs and
/// bounds, over inputs from `from` to `to` within one period if it
/// `repeats`, before any widening for rounding.
fn span_bound(held: &[(f64, Bound)], repeats: bool, from: f64, to: f64) -> Bound {
    let Bound {
        least: from,
        most: to,
    } = Bound::between(from, to);
    let at_end = |end: f64| {
        let mut exact = true;
        let mut value = |point: &(f64, Bound)| {
            exact &= point.1.is_exact();
            point.1.least
        };
        let value = within_period(held, &|point| point.0, &mut value, repeats, end);
        if exact {
            return Bound::exactly(value);
        }
        // Some point the value depends on follows an input, but whatever
        // its value, the segment lies between the values at its ends.
        let segment = held
            .windows(2)
            .find(|pair| pair[0].0 <= end && end < pair[1].0);
        let (Some(first), Some(last)) = (held.first(), held.last()) else {
            return Bound::exactly(0.0);
        };
        match segment {
            Some(pair) => pair[0].1.hull(pair[1].1),
            None if end.is_nan() || end <= first.0 => first.1,
            None if end >= last.0 => last.1,
            // Inputs that don't rise, which the checker refuses.
            None => held
                .iter()
                .fold(first.1, |hull, (_, bound)| hull.hull(*bound)),
        }
    };
    let mut bound = at_end(from).hull(at_end(to));
    for (input, point) in held {
        if from < *input && *input < to {
            bound = bound.hull(*point);
        }
    }
    bound
}

/// Returns the value at `x` of terraces of step height s and sharpness σ.
///
/// With t = x / s, k = floor(t), f = t − k and u = 2f − 1, the value is
/// s · (k + (1 − σ)·f + σ·(0.5 + 0.5·u⁷)), summed from the left, with u⁷ as
/// the multiplications u⁴ · u² · u. Every step of it rises with x within a
/// step, and rounding keeps that order, so the value never falls as x
/// rises, even by an ulp. The curve is C¹ across steps, with a slope at
/// each join 1 + 6σ times the input's, and never more than s/2 from its
/// input. At sharpness 0 it's s · (k + f), the input to within its
/// rounding.
pub(crate) fn terraces_value<J: Jet>(x: J, step_height: J, sharpness: J) -> J {
    let t = x / step_height;
    let k = t.value().floor();
    let f = t - k;
    let u = f * 2.0 - 1.0;
    let u2 = u * u;
    let u4 = u2 * u2;
    let u7 = u4 * u2 * u;
    let ramp = (J::constant(1.0) - sharpness) * f;
    let step = sharpness * (u7 * 0.5 + 0.5);
    step_height * (ramp + k + step)
}

/// Returns the value at `x` of a points curve whose points are `points`, by
/// rising input, each point's input as `input` reads it and its value as
/// `value` works it out.
///
/// Steffen's method interpolates the points: a piecewise cubic Hermite
/// curve, C¹, whose tangent at each point is
/// (sign(s₀) + sign(s₁)) · min(|s₀|, |s₁|, |p| / 2), with s₀ and s₁ the
/// slopes of the segments before and after it, and p the slope of the
/// parabola through it and its two neighbours, (s₀h₁ + s₁h₀) / (h₀ + h₁),
/// where h₀ and h₁ are the segments' widths. So no segment passes the
/// values at its ends. The tangents at the first and last points are 0, and
/// the curve holds their values beyond them.
///
/// With `repeat`, the points describe one period P, from the first point's
/// input x₀ to the last's, and R is the last value less the first. The
/// value at x is the value at x − kP plus k·R, where k = floor((x − x₀) / P).
/// The tangents at the first and last points are then worked out from the
/// points of the neighbouring periods: both are the tangent of the last
/// segment's slope and the first's, so the joins are C¹.
pub(crate) fn points_value<T, J: Jet>(
    points: &[T],
    input: impl Fn(&T) -> f64,
    value: &mut impl FnMut(&T) -> J,
    repeat: bool,
    x: J,
) -> J {
    let (Some(first), Some(last)) = (points.first(), points.last()) else {
        return J::constant(0.0);
    };
    let period = input(last) - input(first);
    if !repeat || period.is_nan() || period <= 0.0 {
        return within_period(points, &input, value, false, x);
    }
    let k = ((x.value() - input(first)) / period).floor();
    let rise = value(last) - value(first);
    within_period(points, &input, value, true, x - k * period) + rise * k
}

/// Returns the value at `x` of the points curve `points`, as
/// [`points_value`] gives it, with `x` within one period if it `repeats`.
fn within_period<T, J: Jet>(
    points: &[T],
    input: &impl Fn(&T) -> f64,
    value: &mut impl FnMut(&T) -> J,
    repeats: bool,
    x: J,
) -> J {
    let (Some(first), Some(last)) = (points.first(), points.last()) else {
        return J::constant(0.0);
    };
    // NaN reads as the first value, so that no comparison below meets one.
    // A repeating curve's first point starts its first segment, whose
    // tangent there is the join's.
    let past_first = match repeats {
        true => x.value() >= input(first),
        false => x.value() > input(first),
    };
    if !past_first {
        return value(first);
    }
    if x.value() >= input(last) {
        return value(last);
    }
    // Here x0 ≤ x < x_last, so there are two points or more. The segment
    // runs from the last point at or below x to the next one.
    let at_or_below = points.partition_point(|point| input(point) <= x.value());
    let start = at_or_below.clamp(1, points.len() - 1) - 1;
    let (p0, p1) = (&points[start], &points[start + 1]);
    let (x0, x1) = (input(p0), input(p1));
    let (y0, y1) = (value(p0), value(p1));
    let width = x1 - x0;
    let slope = (y1 - y0) / width;

    let m0 = match start.checked_sub(1).map(|before| &points[before]) {
        Some(before) => {
            let before_width = x0 - input(before);
            let before_slope = (y0 - value(before)) / before_width;
            tangent(before_slope, before_width, slope, width)
        }
        None => end_tangent(points, input, value, repeats),
    };
    let m1 = match points.get(start + 2) {
        Some(after) => {
            let after_width = input(after) - x1;
            let after_slope = (value(after) - y1) / after_width;
            tangent(slope, width, after_slope, after_width)
        }
        None => end_tangent(points, input, value, repeats),
    };

    // Steffen's form of the cubic: y0 + d·(m0 + d·(b + d·a)), d = x − x0.
    let a = (m0 + m1 - slope * 2.0) / (width * width);
    let b = (slope * 3.0 - m0 * 2.0 - m1) / width;
    let d = x - x0;
    y0 + d * (m0 + d * (b + d * a))
}

/// Returns the tangent at the first and the last of `points`: 0, or if the
/// curve `repeats`, the tangent between the last segment's slope and the
/// first's, which follows it a period on.
fn end_tangent<T, J: Jet>(
    points: &[T],
    input: &impl Fn(&T) -> f64,
    value: &mut impl FnMut(&T) -> J,
    repeats: bool,
) -> J {
    let (Some(first), Some(last)) = (points.first(), points.last()) else {
        return J::constant(0.0);
    };
    if !repeats || points.len() < 2 {
        return J::constant(0.0);
    }
    let (second, last_but_one) = (&points[1], &points[points.len() - 2]);
    let first_width = input(second) - input(first);
    let first_slope = (value(second) - value(first)) / first_width;
    let last_width = input(last) - input(last_but_one);
    let last_slope = (value(last) - value(last_but_one)) / last_width;
    tangent(last_slope, last_width, first_slope, first_width)
}

/// Returns Steffen's tangent at a point between a segment of slope `before`
/// and width `before_width` and one of slope `after` and width
/// `after_width`.
fn tangent<J: Jet>(before: J, before_width: f64, after: J, after_width: f64) -> J {
    let (b, a) = (before.value(), after.value());
    let same_sign = (b > 0.0 && a > 0.0) || (b < 0.0 && a < 0.0);
    if !same_sign {
        return J::constant(0.0);
    }
    // Every candidate has the slopes' sign, so the least in size is the
    // nearest 0, and twice it is the tangent.
    let half_parabola = (before * after_width + after * before_width)
        / (before_width + after_width)
        * 0.5;
    let mut least = before;
    if a.abs() < least.value().abs() {
        least = after;
    }
    if half_parabola.value().abs() < least.value().abs() {
        least = half_parabola;
    }
    least * 2.0
}
