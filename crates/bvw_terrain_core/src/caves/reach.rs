//! Cave reach
//!
//! This module bounds the depths and heights where a carver can have positive
//! openness or width. The points of each curve split its input into
//! intervals. Within an interval the curve stays between the endpoint values,
//! so the interval can contribute only if an endpoint can be positive.
//!
//! All other inputs remain free. For example, a noise field can take any
//! value in its range. The reach spans all qualifying intervals, including
//! gaps between separate bands.

use crate::bound::Bound;
use crate::curve::{BuiltInInput, CurveForm, Input, Setting};

/// Returns the interval of `over`, depth or height, on which `setting` can
/// be above 0, its ends infinite where it's unbounded, or none where it
/// can't be above 0 anywhere.
pub(crate) fn reach(setting: &Setting, over: BuiltInInput) -> Option<Bound> {
    let mut knots = Vec::new();
    knots_of(setting, over, &mut knots);
    knots.sort_by(f64::total_cmp);
    knots.dedup();
    let mut intervals = Vec::with_capacity(knots.len() + 1);
    let mut from = f64::NEG_INFINITY;
    for knot in &knots {
        intervals.push(Bound {
            least: from,
            most: *knot,
        });
        from = *knot;
    }
    intervals.push(Bound {
        least: from,
        most: f64::INFINITY,
    });
    let mut reach: Option<Bound> = None;
    for interval in intervals {
        if positive(setting, over, interval) {
            reach = Some(reach.map_or(interval, |reach| reach.hull(interval)));
        }
    }
    reach
}

/// Adds to `knots` the input of every point of every curve over `over` in
/// `setting`, at any depth of nesting.
fn knots_of(setting: &Setting, over: BuiltInInput, knots: &mut Vec<f64>) {
    let Setting::Curve(curve) = setting else {
        return;
    };
    match &curve.form {
        CurveForm::Points { points, .. } => {
            for point in points {
                if curve.input == Input::BuiltIn(over) {
                    knots.push(point.input);
                }
                knots_of(&point.value, over, knots);
            }
        }
        CurveForm::Terraces(terraces) => {
            knots_of(&terraces.step_height, over, knots);
            knots_of(&terraces.sharpness, over, knots);
        }
    }
}

/// Returns whether `setting` can be above 0 where `over` lies in
/// `interval` and every other input is free.
fn positive(setting: &Setting, over: BuiltInInput, interval: Bound) -> bool {
    let curve = match setting {
        Setting::Number(number) => return *number > 0.0,
        Setting::Curve(curve) => curve,
    };
    let (points, repeat) = match &curve.form {
        CurveForm::Points { points, repeat } => (points, *repeat),
        // The one checker refuses terraces on a setting bounded at either
        // end, as openness and width are.
        CurveForm::Terraces(_) => return true,
    };
    if points.is_empty() {
        return false;
    }
    let restricted = curve.input == Input::BuiltIn(over) && !repeat;
    let (from, to) = match restricted {
        true => (interval.least, interval.most),
        false => (f64::NEG_INFINITY, f64::INFINITY),
    };
    // The points whose values the curve takes between: from the last at or
    // below `from`, or the first, to the first at or above `to`, or the
    // last.
    let start = points
        .iter()
        .rposition(|point| point.input <= from)
        .unwrap_or(0);
    let end = points
        .iter()
        .position(|point| point.input >= to)
        .unwrap_or(points.len() - 1);
    points[start..=end.max(start)]
        .iter()
        .any(|point| positive(&point.value, over, interval))
}
