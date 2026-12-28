//! Surface bounds
//!
//! This module bounds the surface and its slope over a box of columns. See
//! [bounds over a box](super#bounds-over-a-box).

use super::{DEGREES, Surface, arctangent};
use crate::bound::{Bound, BoxBound, greatest_of, least_of, length};
use crate::column::{KeptInput, fixed};
use crate::curve::{BuiltInInput, Input};
use crate::noise::ColumnBox;
use crate::noise::bounds::Bounds;
use crate::settings::Blend;

use super::{KeptBound, SurfaceBound};

/// How much the bounds are widened against rounding, as a fraction of the
/// size of the values a step works with: 2⁻³⁶. A blend rounds a handful of
/// times, each within an ulp, 2⁻⁵² of those sizes.
const ROUNDING: f64 = 1.0 / 68_719_476_736.0;

/// The relative margin of 2⁻⁴⁰ on slope bounds covers rounding in the
/// gradient length, [`arctangent()`] and the conversion to degrees.
/// Each operation contributes at most about two ulps, or 2⁻⁵¹.
const SLOPE_ROUNDING: f64 = 1.0 / 1_099_511_627_776.0;

/// The LOD level from which the gully filter's slope mask is left out of a
/// bound over a chunk column's box.
const MASK_LEVELS: u8 = 3;

/// The bound from 0 to 1, where an opacity and the fill margin's weight
/// lie.
const ZERO_TO_ONE: Bound = Bound {
    least: 0.0,
    most: 1.0,
};

impl Surface {
    /// Returns bounds over `columns` on the surface and its slope, or none
    /// where no column of the box lies within the terrain rectangle.
    ///
    /// A box that reaches beyond the rectangle is bounded over its part
    /// within it. Its columns beyond take the fill column's constants,
    /// which the caller adds.
    pub fn bound(&self, columns: ColumnBox) -> Option<SurfaceBound> {
        self.bound_with(columns, true)
    }

    /// Returns bounds over `columns` as [`bound`](Self::bound) does, for a
    /// chunk column of LOD level `level`: from level 3 on, the gully
    /// filter's slope mask is left out, and its reach taken whole.
    pub fn bound_at_level(&self, columns: ColumnBox, level: u8) -> Option<SurfaceBound> {
        self.bound_with(columns, level < MASK_LEVELS)
    }

    /// Returns the bounds as [`bound`](Self::bound) does, with the gully
    /// filter's slope mask read where `mask`.
    pub(super) fn bound_with(
        &self,
        columns: ColumnBox,
        mask: bool,
    ) -> Option<SurfaceBound> {
        let within = self.within_rectangle(columns)?;
        let mut fields = self.fields.bounds(within);
        Some(self.surface_bound(&mut fields, within, mask).0)
    }

    /// Returns bounds over `columns` on every value a column keeps that soil
    /// layers and material rules read: the surface and its slope, as
    /// [`bound`](Self::bound) gives them, and each input the columns keep,
    /// each noise field after the fill margin's blend toward 0, rounded to
    /// its fixed point. None where no column of the box lies within the terrain
    /// rectangle.
    ///
    /// A box that reaches beyond the rectangle is bounded over its part
    /// within it. Its columns beyond are the fill column, whose noise fields
    /// and value maps are 0, which the caller adds.
    pub fn kept_bound(&self, columns: ColumnBox) -> Option<KeptBound> {
        self.kept_bound_with(columns, true)
    }

    /// Returns bounds over `columns` as [`kept_bound`](Self::kept_bound)
    /// does, for a chunk column of LOD level `level`: from level 3 on, the
    /// gully filter's slope mask is left out, and its reach taken whole.
    pub fn kept_bound_at_level(
        &self,
        columns: ColumnBox,
        level: u8,
    ) -> Option<KeptBound> {
        self.kept_bound_with(columns, level < MASK_LEVELS)
    }

    /// Returns the bounds as [`kept_bound`](Self::kept_bound) does, with the
    /// gully filter's slope mask read where `mask`.
    fn kept_bound_with(&self, columns: ColumnBox, mask: bool) -> Option<KeptBound> {
        let within = self.within_rectangle(columns)?;
        let mut bounds = self.fields.bounds(within);
        let (surface, weight) = self.surface_bound(&mut bounds, within, mask);
        let fields = self
            .kept
            .iter()
            .enumerate()
            .map(|(at, key)| {
                let found = match key {
                    KeptInput::Key(key) => bounds.of_key(*key),
                    KeptInput::Cue { cue, reading } => bounds.of_cue(*cue, *reading),
                };
                let value = found.map_or(Bound::exactly(0.0), |field| field.value);
                let blended = match weight {
                    // v + w·(0 − v) is v·(1 − w), with 1 − w within 0..1.
                    // A value map isn't blended.
                    Some(weight) if at < self.kept_field_count => {
                        let keeps = Bound {
                            least: 1.0 - weight.value.most,
                            most: 1.0 - weight.value.least,
                        };
                        let blended = value.product(keeps);
                        blended.widened(ROUNDING * (blended.magnitude() + 1.0))
                    }
                    _ => value,
                };
                kept(blended, key.step())
            })
            .collect();
        Some(KeptBound { surface, fields })
    }

    /// Returns the bounds over `within`, all within the rectangle, on the
    /// surface and its slope, from the noise fields' `bounds` over it, with
    /// the bounds on the fill margin's weight where the margin blends.
    fn surface_bound(
        &self,
        bounds: &mut Bounds<'_>,
        within: ColumnBox,
        mask: bool,
    ) -> (SurfaceBound, Option<BoxBound>) {
        let mut surface = self.stack_bound_with(bounds, within, self.stack.len(), mask);
        let mut margin = None;
        if self.fill_margin > 0.0 {
            let weight = self.margin_bound(within);
            let fill = BoxBound::exactly(self.fill_height);
            let blended = surface.plus(weight.times(fill.minus(surface)));
            surface = widened(blended, &[surface, weight, fill]);
            margin = Some(weight);
        }
        let bound = SurfaceBound {
            surface,
            kept_surface: kept(surface.value, fixed::HEIGHT),
            kept_slope: slope_bound(&surface),
        };
        (bound, margin)
    }

    /// Returns the part of `columns` within the rectangle, or none where
    /// no column of it is.
    pub(super) fn within_rectangle(&self, columns: ColumnBox) -> Option<ColumnBox> {
        let [from, to] = self.rectangle;
        let clip = |axis: usize| {
            let least = greatest_of_i64(i64::from(columns.least[axis]), from[axis]);
            let most = least_of_i64(i64::from(columns.most[axis]), to[axis] - 1);
            (least <= most).then_some((least as i32, most as i32))
        };
        let (x, z) = (clip(0)?, clip(1)?);
        Some(ColumnBox {
            least: [x.0, z.0],
            most: [x.1, z.1],
        })
    }

    /// Returns the bounds over `columns`, all within the rectangle, on the
    /// surface that the entries of the stack below the index `end` leave,
    /// before the fill margin.
    ///
    /// The gully filters' slope masks are left out, since a bound over the
    /// whole rectangle would read the pivots of every cell of it.
    pub(super) fn stack_bound(&self, columns: ColumnBox, end: usize) -> BoxBound {
        self.stack_bound_with(&mut self.fields.bounds(columns), columns, end, false)
    }

    /// Returns the bounds as [`stack_bound`](Self::stack_bound) does, from
    /// the noise fields' `fields` over the box `columns`.
    fn stack_bound_with(
        &self,
        fields: &mut Bounds<'_>,
        columns: ColumnBox,
        end: usize,
        mask: bool,
    ) -> BoxBound {
        let mut surface = BoxBound::exactly(self.base_height);
        for (index, entry) in self.stack[..end].iter().enumerate() {
            if let Some(power) = &entry.stream_power
                && let Some((grid, change)) = &power.change
            {
                let change = change.bound(grid, columns);
                surface = widened(surface.plus(change), &[surface, change]);
            }
            if entry.gully.is_some() {
                let offset = self.gully_bound(index, fields, columns, surface, mask);
                surface = widened(surface.plus(offset), &[surface, offset]);
            }
            let Some(layer) = &entry.layer else {
                continue;
            };
            let below = surface;
            let mut inputs = |input: &Input| match input {
                Input::Key(key) => fields.of_key(*key).unwrap_or(BoxBound::exactly(0.0)),
                Input::Cue(cue) => fields
                    .of_cue(cue.cue, cue.reading)
                    .unwrap_or(BoxBound::exactly(0.0)),
                Input::BuiltIn(BuiltInInput::SurfaceBelow) => below,
                _ => BoxBound::exactly(0.0),
            };
            let height = layer.height.box_bound(&mut inputs);
            let opacity = layer.opacity.box_bound(&mut inputs);
            let (blended, smoothness) = match layer.blend {
                Blend::Add => (below.plus(opacity.times(height)), None),
                Blend::Replace => (lerp(below, height, opacity), None),
                Blend::Max | Blend::Min => {
                    let smoothness = layer.smoothness.box_bound(&mut inputs);
                    let smooth = match layer.blend {
                        Blend::Max => smooth_min(
                            below.scaled(-1.0),
                            height.scaled(-1.0),
                            smoothness,
                        )
                        .scaled(-1.0),
                        _ => smooth_min(below, height, smoothness),
                    };
                    (lerp(below, smooth, opacity), Some(smoothness))
                }
            };
            let mut operands = vec![below, height, opacity];
            operands.extend(smoothness);
            surface = widened(blended, &operands);
        }
        surface
    }

    /// Returns the bounds over `columns`, all within the rectangle, on the
    /// fill margin's weight.
    fn margin_bound(&self, columns: ColumnBox) -> BoxBound {
        let along = |axis: usize| {
            let centre = |column: i32| f64::from(column) + 0.5;
            edge_blend_bound(
                axis,
                centre(columns.least[axis]),
                centre(columns.most[axis]),
                self.rectangle[0][axis] as f64,
                self.rectangle[1][axis] as f64,
                self.fill_margin,
            )
        };
        let one = BoxBound::exactly(1.0);
        let (fx, fz) = (along(0), along(1));
        let weight = one.minus(one.minus(fx).times(one.minus(fz)));
        widened(weight, &[one, fx, fz]).within(ZERO_TO_ONE)
    }
}

/// Returns the bounds of lerp(b, x, o) = b + o·(x − b).
fn lerp(b: BoxBound, x: BoxBound, o: BoxBound) -> BoxBound {
    b.plus(o.times(x.minus(b)))
}

/// Returns the bounds of sminₖ(a, b).
///
/// Where |a − b| < k, sminₖ's derivatives along a, b and k are w/2,
/// 1 − w/2 and −(w/2 − w²/4), with w in 0..1, and elsewhere those of
/// min(a, b): so its gradient is λ∇a + (1 − λ)∇b + μ∇k, with λ in 0..1 and
/// μ in −1/4..0, and its value lies from min(a, b) − k/4 to min(a, b). Its
/// second derivatives jump where |a − b| = k, and their bound is left
/// infinite.
fn smooth_min(a: BoxBound, b: BoxBound, k: BoxBound) -> BoxBound {
    let min = Bound {
        least: least_of(a.value.least, b.value.least),
        most: least_of(a.value.most, b.value.most),
    };
    let deepest = greatest_of(k.value.most, 0.0) * 0.25;
    let by_smoothness = Bound {
        least: -0.25,
        most: 0.0,
    };
    let gradient = [0, 1].map(|axis| {
        a.gradient[axis]
            .hull(b.gradient[axis])
            .plus(by_smoothness.product(k.gradient[axis]))
    });
    let slope = greatest_of(a.slope, b.slope) + 0.25 * k.slope;
    BoxBound {
        value: Bound {
            least: min.least - deepest,
            most: min.most,
        },
        gradient,
        slope: least_of(slope, length(gradient)),
        hessian: f64::INFINITY,
        third: f64::INFINITY,
    }
}

/// Returns the bounds, over the column centres from `least` to `most`
/// along `axis`, on f = 3t² − 2t³, with t = 1 − d/`margin` within 0..1 and
/// d the distance to the nearer of `from` and `to`.
///
/// d is least at an end of the span and most there or at the middle of the
/// rectangle, and f falls as d rises, by at most 6t(1 − t)/m a voxel. Its
/// second derivatives jump where t reaches 0, and their bound is left
/// infinite.
fn edge_blend_bound(
    axis: usize,
    least: f64,
    most: f64,
    from: f64,
    to: f64,
    margin: f64,
) -> BoxBound {
    let distance = |centre: f64| least_of(centre - from, to - centre);
    let (at_least, at_most) = (distance(least), distance(most));
    let nearest = least_of(at_least, at_most);
    let middle = from * 0.5 + to * 0.5;
    let farthest = match least <= middle && middle <= most {
        true => greatest_of(distance(middle), greatest_of(at_least, at_most)),
        false => greatest_of(at_least, at_most),
    };
    let t = |distance: f64| {
        let t = 1.0 - distance / margin;
        greatest_of(least_of(t, 1.0), 0.0)
    };
    let f = |t: f64| t * t * (3.0 - t * 2.0);
    let (t_least, t_most) = (t(farthest), t(nearest));
    let steepest_t = match t_least <= 0.5 && 0.5 <= t_most {
        true => 0.5,
        false => match (t_least - 0.5).abs() < (t_most - 0.5).abs() {
            true => t_least,
            false => t_most,
        },
    };
    let steepest = 6.0 * steepest_t * (1.0 - steepest_t) / margin;
    let mut gradient = [Bound::exactly(0.0); 2];
    gradient[axis] = Bound {
        least: -steepest,
        most: steepest,
    };
    let bound = BoxBound {
        value: Bound {
            least: f(t_least),
            most: f(t_most),
        },
        gradient,
        slope: steepest,
        hessian: f64::INFINITY,
        third: f64::INFINITY,
    };
    widened(bound, &[BoxBound::exactly(1.0)]).within(ZERO_TO_ONE)
}

/// Returns `bound` widened against the rounding of the step that worked it
/// out from `operands`: by [`ROUNDING`] of their sizes and, for its
/// gradient and slope, of their slopes and of their sizes times the slopes
/// of the others.
fn widened(bound: BoxBound, operands: &[BoxBound]) -> BoxBound {
    let mut size = 1.0;
    let mut slope = 0.0;
    let mut total = 1.0;
    for operand in operands {
        total += operand.value.size();
    }
    for operand in operands {
        size += operand.value.size();
        slope += operand.slope * total;
    }
    size += bound.value.size();
    slope += bound.slope;
    let gradient = slope * ROUNDING;
    BoxBound {
        value: bound.value.widened(size * ROUNDING),
        gradient: bound.gradient.map(|component| component.widened(gradient)),
        slope: bound.slope + gradient,
        ..bound
    }
}

/// Returns the bound, in `step`s' values, on what values within `value`
/// keep: rounding to a step never falls as the value rises, so the ends
/// rounded bound every value between them rounded.
fn kept(value: Bound, step: f64) -> Bound {
    Bound {
        least: fixed::value(fixed::steps(value.least, step), step),
        most: fixed::value(fixed::steps(value.most, step), step),
    }
}

/// Returns the range of stored slopes in degrees. Since [`arctangent()`]
/// increases with its input, the shortest and longest possible gradients
/// suffice. The bounds include a rounding margin before quantisation.
fn slope_bound(surface: &BoxBound) -> Bound {
    let nearest = |component: Bound| match component.least <= 0.0 && 0.0 <= component.most
    {
        true => 0.0,
        false => least_of(component.least.abs(), component.most.abs()),
    };
    let [x, z] = surface.gradient.map(nearest);
    let shortest = (x * x + z * z).sqrt() * (1.0 - SLOPE_ROUNDING);
    let longest =
        least_of(surface.slope, length(surface.gradient)) * (1.0 + SLOPE_ROUNDING);
    let degrees = |length: f64| arctangent(length) * DEGREES;
    let least = greatest_of(degrees(shortest) * (1.0 - SLOPE_ROUNDING), 0.0);
    let most = degrees(longest) * (1.0 + SLOPE_ROUNDING);
    kept(Bound { least, most }, fixed::SLOPE)
}

/// Returns the lesser of `a` and `b`.
fn least_of_i64(a: i64, b: i64) -> i64 {
    if a < b { a } else { b }
}

/// Returns the greater of `a` and `b`.
fn greatest_of_i64(a: i64, b: i64) -> i64 {
    if a > b { a } else { b }
}
