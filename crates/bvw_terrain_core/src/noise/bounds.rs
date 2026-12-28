//! Noise field bounds
//!
//! This module bounds the values and slopes of noise fields over a box of
//! columns. See [bounds over a box](super#bounds-over-a-box).

use super::basis::{self, CURVATURE, STEEPEST, TURNING};
use super::field::{FieldPlan, Octave, Octaves};
use super::taylor::Taylor;
use super::{ColumnBox, NoiseFields};
use crate::bound::{Bound, BoxBound, greatest_of, least_of, length, times_size};
use crate::cue_map::bound_at;
use crate::curve::{Input, Reading};
use crate::settings::Style;

/// How much every bound is widened against rounding, as a fraction of its
/// size: 2⁻³⁶. The values it bounds take a few hundred roundings at most,
/// each within an ulp, 2⁻⁵² of their size.
const ROUNDING: f64 = 1.0 / 68_719_476_736.0;

/// How much the box an octave reads is widened against the rounding of a
/// column's lattice coordinates, as a fraction of the size of the terms
/// they sum: 2⁻⁴⁶, 64 ulps.
const LATTICE_ROUNDING: f64 = 1.0 / 70_368_744_177_664.0;

/// The most s·g / (1 + s·g²)² can be over every g ≥ 0, over √s: at
/// s·g² = 1/3, it's 9 / (16·√3).
const SLOPE_FACTOR_PEAK: f64 = 0.324_759_526_419_164_4;

/// The bounds of a field over the box.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FieldBounds {
    /// The bounds on its value.
    pub(crate) value: BoxBound,
    /// The bounds on how far its warp moves a position, along x and z.
    pub(crate) warp: [BoxBound; 2],
}

/// What a field's bounds over the box are, so far.
#[derive(Clone, Copy)]
#[allow(
    clippy::large_enum_variant,
    reason = "a call holds one for each field, and reads them by copy"
)]
enum Held {
    NotYet,
    /// Being worked out, so a field that follows it in a cycle, which the
    /// one checker refuses, takes its bounds over the whole plane.
    Working,
    Done(FieldBounds),
}

/// The bounds of noise fields over a box of columns, each worked out once.
pub(crate) struct Bounds<'a> {
    fields: &'a NoiseFields,
    /// The box.
    columns: ColumnBox,
    /// Each value map's bounds over the box, by its index, once worked out.
    maps: Vec<Option<BoxBound>>,
    /// Each cue reading's bounds over the box, by its index, once worked
    /// out.
    reads: Vec<Option<BoxBound>>,
    /// The bounds of where each cue map's wobble reads positions over the
    /// box, and the most the wobble's Jacobian's norm can add to 1, by the
    /// map's index, once worked out.
    wobbles: Vec<Option<([BoxBound; 2], f64)>>,
    /// The bounds on the position's coordinates over the box: every column
    /// centre within it.
    position: [BoxBound; 2],
    held: Vec<Held>,
}

impl<'a> Bounds<'a> {
    /// Returns the bounds of `fields` over `columns`.
    pub(crate) fn new(fields: &'a NoiseFields, columns: ColumnBox) -> Self {
        let position = [0, 1].map(|axis| {
            let ends =
                [columns.least[axis], columns.most[axis]].map(|end| f64::from(end) + 0.5);
            let Bound { least, most } = Bound::between(ends[0], ends[1]);
            BoxBound::coordinate(axis, least, most)
        });
        Self {
            fields,
            columns,
            maps: vec![None; fields.maps.len()],
            reads: vec![None; fields.reads.len()],
            wobbles: vec![None; fields.cue_maps.len()],
            position,
            held: vec![Held::NotYet; fields.plans.len()],
        }
    }

    /// Returns the bounds on the value of the noise field or the enabled
    /// value map `key` and on its derivatives, or none if there's no such
    /// field or map.
    pub(crate) fn of_key(&mut self, key: uuid::Uuid) -> Option<BoxBound> {
        if let Some(field) = self.fields.index(key) {
            return Some(self.field(field).value);
        }
        let map = self.fields.map_index(key)?;
        Some(self.map(map))
    }

    /// Returns the bounds on the reading `reading` of the map cue `cue` of
    /// an enabled cue map, or none if there's no such cue.
    pub(crate) fn of_cue(
        &mut self,
        cue: uuid::Uuid,
        reading: Reading,
    ) -> Option<BoxBound> {
        let read = self.fields.read_index(cue, reading)?;
        Some(self.read(read))
    }

    /// Returns the bounds of the cue reading of index `read`.
    fn read(&mut self, read: usize) -> BoxBound {
        if let Some(bound) = self.reads[read] {
            return bound;
        }
        let fields = self.fields;
        let plan = fields.reads[read];
        let (q, moved) = self.wobble(plan.map);
        let least = [q[0].value.least, q[1].value.least];
        let most = [q[0].value.most, q[1].value.most];
        let readings = fields.cue_maps[plan.map].readings.as_deref();
        let bound = bound_at(readings, plan.cue, plan.reading, least, most);
        // Nowhere painted near, a reading is exactly 0.
        let bound = match bound.value == Bound::exactly(0.0) && bound.is_constant() {
            true => BoxBound::exactly(0.0),
            false => compose_reading(bound, q, moved),
        };
        self.reads[read] = Some(bound);
        bound
    }

    /// Returns the bounds on where the wobble of the cue map of index `map`
    /// reads each position over the box, and the most its Jacobian's norm
    /// can be.
    fn wobble(&mut self, map: usize) -> ([BoxBound; 2], f64) {
        if let Some(held) = self.wobbles[map] {
            return held;
        }
        let plan = &self.fields.cue_maps[map];
        let held = match &plan.axes {
            None => (self.position, 0.0),
            Some(axes) => {
                let warp = [0, 1].map(|axis| {
                    fbm_bounds(&axes[axis], self.position, 0.0)
                        .scaled(plan.strength)
                        .widened(ROUNDING)
                });
                let q = [0, 1].map(|axis| self.position[axis].plus(warp[axis]));
                let moved = (warp[0].slope * warp[0].slope
                    + warp[1].slope * warp[1].slope)
                    .sqrt();
                (q, moved)
            }
        };
        self.wobbles[map] = Some(held);
        held
    }

    /// Returns the bounds of the value map of index `map`.
    fn map(&mut self, map: usize) -> BoxBound {
        let (fields, columns) = (self.fields, self.columns);
        *self.maps[map].get_or_insert_with(|| fields.map_bound(map, columns))
    }

    /// Returns the bounds of the field of index `field`.
    pub(crate) fn field(&mut self, field: usize) -> FieldBounds {
        match self.held[field] {
            Held::Done(bounds) => return bounds,
            Held::Working => return whole_plane(),
            Held::NotYet => {}
        }
        self.held[field] = Held::Working;
        let fields = self.fields;
        let plan = &fields.plans[field];
        for key in &plan.follows {
            if let Some(followed) = fields.index(*key) {
                self.field(followed);
            }
            if let Some(map) = fields.map_index(*key) {
                self.map(map);
            }
        }
        for (cue, reading) in &plan.cue_follows {
            if let Some(read) = fields.read_index(*cue, *reading) {
                self.read(read);
            }
        }
        let (held, maps, reads) = (&self.held, &self.maps, &self.reads);
        let mut inputs = |input: &Input| input_bound(fields, held, maps, reads, input);
        let mut bounds = field_bounds(plan, self.position, &mut inputs);
        if !plan.steerings.is_empty() {
            bounds.value = steered_bounds(plan, bounds.value, &mut inputs);
        }
        self.held[field] = Held::Done(bounds);
        bounds
    }

    /// Returns the fold of the warp of the field of index `field` over the
    /// box, or none if it has no warp: the most its strength's magnitude can
    /// be, by the strength's bound, times the steeper of the two axes' slope
    /// bounds, each per voxel.
    pub(crate) fn warp_fold(&mut self, field: usize) -> Option<f64> {
        let fields = self.fields;
        let plan = &fields.plans[field];
        let warp = plan.warp.as_ref()?;
        for key in &plan.follows {
            if let Some(followed) = fields.index(*key) {
                self.field(followed);
            }
            if let Some(map) = fields.map_index(*key) {
                self.map(map);
            }
        }
        for (cue, reading) in &plan.cue_follows {
            if let Some(read) = fields.read_index(*cue, *reading) {
                self.read(read);
            }
        }
        let (held, maps, reads) = (&self.held, &self.maps, &self.reads);
        let mut inputs = |input: &Input| input_bound(fields, held, maps, reads, input);
        let strength = warp.strength.box_bound(&mut inputs).value;
        let strongest = greatest_of(strength.least.abs(), strength.most.abs());
        let [w1, w2] =
            [0, 1].map(|axis| fbm_bounds(&warp.axes[axis], self.position, 0.0).slope);
        Some(strongest * greatest_of(w1, w2))
    }
}

/// Returns the bounds on the input `input` of a field's settings, where
/// `held` holds what's known of `fields`' bounds so far, and `maps` the
/// value maps' bounds the field follows.
fn input_bound(
    fields: &NoiseFields,
    held: &[Held],
    maps: &[Option<BoxBound>],
    reads: &[Option<BoxBound>],
    input: &Input,
) -> BoxBound {
    match input {
        Input::Key(key) => match fields.index(*key).map(|followed| held[followed]) {
            Some(Held::Done(bounds)) => bounds.value,
            Some(_) => whole_plane().value,
            // A value map's, or none for a key that names nothing.
            None => fields
                .map_index(*key)
                .and_then(|map| maps[map])
                .unwrap_or(BoxBound::exactly(0.0)),
        },
        // A cue reading's, or 0 for a cue of no enabled cue map.
        Input::Cue(cue) => fields
            .read_index(cue.cue, cue.reading)
            .and_then(|read| reads[read])
            .unwrap_or(BoxBound::exactly(0.0)),
        Input::BuiltIn(_) => BoxBound::exactly(0.0),
    }
}

/// Returns the bounds on a field's value `value` once its field steerings
/// move it: one cue map's together, f + Σ w·s·(T − f), the maps one after
/// another, and kept within −1..1.
fn steered_bounds(
    plan: &FieldPlan,
    mut value: BoxBound,
    inputs: &mut impl FnMut(&Input) -> BoxBound,
) -> BoxBound {
    for group in &plan.steerings {
        let mut sum: Option<BoxBound> = None;
        for steer in group {
            let weight = inputs(&steer.weight);
            // A cue that's nowhere painted near moves nothing.
            if weight.value == Bound::exactly(0.0) && weight.is_constant() {
                continue;
            }
            let target = steer.target.box_bound(inputs);
            let strength = steer.strength.box_bound(inputs);
            let term = weight
                .times(strength)
                .times(target.minus(value))
                .widened(ROUNDING);
            sum = Some(match sum {
                None => term,
                Some(sum) => sum.plus(term),
            });
        }
        if let Some(sum) = sum {
            value = value.plus(sum);
        }
    }
    value.within(PLUS_OR_MINUS_ONE)
}

/// Returns the bounds of a cue reading, `reading`, which `bound` bounds
/// where it's read at the positions `q`, which a wobble moves from the
/// columns' own, by a Jacobian whose norm is at most `moved` more than the
/// identity's: its value and the chain rule through the positions.
fn compose_reading(reading: BoxBound, q: [BoxBound; 2], moved: f64) -> BoxBound {
    let along = reading.gradient;
    let gradient = [0, 1].map(|axis| {
        along[0]
            .product(q[0].gradient[axis])
            .plus(along[1].product(q[1].gradient[axis]))
    });
    let stretch = (1.0 + ROUNDING) * (1.0 + moved);
    let along_size = [along[0].size(), along[1].size()];
    let turns = q[0].hessian + q[1].hessian;
    let bounds = BoxBound {
        value: reading.value,
        gradient,
        slope: least_of(stretch * reading.slope, length(gradient)),
        hessian: times_size(reading.hessian, stretch * stretch)
            + times_size(along_size[0], q[0].hessian)
            + times_size(along_size[1], q[1].hessian),
        third: times_size(reading.third, stretch * stretch * stretch)
            + 3.0 * times_size(reading.hessian, stretch * turns)
            + times_size(along_size[0], q[0].third)
            + times_size(along_size[1], q[1].third),
    };
    bounds.widened(ROUNDING)
}

/// The bounds of a field over the whole plane.
fn whole_plane() -> FieldBounds {
    let mut value = BoxBound::unbounded();
    value.value = Bound {
        least: -1.0,
        most: 1.0,
    };
    FieldBounds {
        value,
        warp: [BoxBound::unbounded(); 2],
    }
}

/// The bound from −1 to 1, where every field and octave lies.
const PLUS_OR_MINUS_ONE: Bound = Bound {
    least: -1.0,
    most: 1.0,
};

/// Returns the bounds of the field of `plan` where the position's lie in
/// `position` and `inputs` gives those of its settings' inputs.
fn field_bounds(
    plan: &FieldPlan,
    position: [BoxBound; 2],
    inputs: &mut impl FnMut(&Input) -> BoxBound,
) -> FieldBounds {
    let roughness = plan.roughness.box_bound(inputs);
    let valley = plan.valley.as_ref().map(|valley| valley.box_bound(inputs));
    let slope = plan.slope.as_ref().map(|slope| slope.box_bound(inputs));
    let (q, warp, moved) = match &plan.warp {
        None => (position, [BoxBound::exactly(0.0); 2], 0.0),
        Some(warp) => {
            let strength = warp.strength.box_bound(inputs);
            let warp = [0, 1].map(|axis| {
                strength
                    .times(fbm_bounds(&warp.axes[axis], position, 0.0))
                    .widened(ROUNDING)
            });
            let q = [0, 1].map(|axis| position[axis].plus(warp[axis]));
            let moved =
                (warp[0].slope * warp[0].slope + warp[1].slope * warp[1].slope).sqrt();
            (q, warp, moved)
        }
    };
    let smoothing = valley.is_some() || slope.is_some();
    let one = BoxBound::exactly(1.0);
    let mut amplitude = one;
    let mut sum = BoxBound::exactly(0.0);
    let mut total = one;
    let mut plain = sum;
    for (index, (octave, lattice)) in plan.octaves.iter().enumerate() {
        let n = styled(plan.style, octave_bounds(&octave, &lattice, q, moved));
        if index == 0 {
            sum = n;
            plain = n;
            continue;
        }
        amplitude = amplitude.times(roughness);
        let mut weight = amplitude;
        if smoothing {
            let a = plain.divided(total).within(PLUS_OR_MINUS_ONE);
            if let Some(valley) = valley {
                let factor =
                    one.minus(valley.times(one.minus(a).scaled(0.5)))
                        .within(Bound {
                            least: 0.0,
                            most: 1.0,
                        });
                weight = weight.times(factor);
            }
            if let Some(slope) = slope {
                weight = weight.times(slope_factor(slope, a, plan.feature_size));
            }
            plain = plain.plus(amplitude.times(n));
        }
        sum = sum.plus(weight.times(n));
        total = total.plus(amplitude);
    }
    FieldBounds {
        value: sum
            .divided(total)
            .widened(ROUNDING)
            .within(PLUS_OR_MINUS_ONE),
        warp,
    }
}

/// Returns the bounds of 1 / (1 + s·|λ₀∇a|²), slope smoothing's factor,
/// where s lies in `slope` and a in `a`.
///
/// With g = λ₀|∇a| and S the divisor, the factor's gradient is
/// −(∇s·g² + 2s·λ₀²·H(a)∇a) / S², and g² / S² is at most 1/(4s) and
/// s·g / S² at most 9√s / (16√3) over every g, so the gradient is bounded
/// whatever the bound on ∇a.
fn slope_factor(slope: BoxBound, a: BoxBound, feature_size: f64) -> BoxBound {
    let scale = feature_size.abs();
    let turn = times_size(a.hessian, scale);
    let along = |axis: usize| BoxBound {
        value: a.gradient[axis].times(feature_size),
        gradient: [Bound {
            least: -turn,
            most: turn,
        }; 2],
        slope: turn,
        hessian: times_size(a.third, scale),
        third: f64::INFINITY,
    };
    let squared = along(0).squared().plus(along(1).squared());
    let mut divisor = slope.times(squared).shifted(1.0);
    divisor.value.least = greatest_of(divisor.value.least, 1.0);
    let mut factor = divisor.reciprocal();
    let Bound {
        least: s_least,
        most: s_most,
    } = slope.value;
    let g_squared = squared.value.most;
    let first = match s_least > 0.0 {
        true => least_of(g_squared, 0.25 / s_least),
        false => g_squared,
    };
    let s_most = greatest_of(s_most, 0.0);
    let second = least_of(
        SLOPE_FACTOR_PEAK * s_most.sqrt(),
        times_size(s_most, g_squared.sqrt()),
    );
    let steepest = times_size(slope.slope, first) + 2.0 * times_size(turn, second);
    if steepest < factor.slope {
        factor.slope = steepest;
        factor.gradient = factor.gradient.map(|component| Bound {
            least: greatest_of(component.least, -steepest),
            most: least_of(component.most, steepest),
        });
    }
    factor.value = factor.value.within(Bound {
        least: 0.0,
        most: 1.0,
    });
    factor
}

/// Returns the bounds of `n` shaped by `style`.
fn styled(style: Style, n: BoxBound) -> BoxBound {
    let shaped = match style {
        Style::Fbm => return n,
        Style::Ridged => {
            let t = BoxBound::exactly(1.0).minus(n.magnitude_of());
            t.squared().scaled(2.0).shifted(-1.0)
        }
        Style::Billow => n.magnitude_of().scaled(2.0).shifted(-1.0),
    };
    shaped.within(PLUS_OR_MINUS_ONE)
}

/// Returns the bounds of an fBm of `octaves`, of roughness 0.5, where the
/// positions it reads lie in `q`, moved by a warp whose Jacobian's norm is
/// at most `moved`.
fn fbm_bounds(octaves: &Octaves, q: [BoxBound; 2], moved: f64) -> BoxBound {
    let mut sum = BoxBound::exactly(0.0);
    let mut amplitude = 1.0;
    let mut total = 0.0;
    for (index, (octave, lattice)) in octaves.iter().enumerate() {
        if index > 0 {
            amplitude *= 0.5;
        }
        total += amplitude;
        sum = sum.plus(octave_bounds(&octave, &lattice, q, moved).scaled(amplitude));
    }
    sum.scaled(1.0 / total).within(PLUS_OR_MINUS_ONE)
}

/// Returns the bounds of `octave`, whose lattice matrix is `lattice`, where
/// the positions it reads lie in `q`, which a warp whose Jacobian's norm is
/// at most `moved` has moved from the columns' own.
///
/// In lattice units, the basis over the box it reads is bounded by its
/// value and gradient at the box's middle and [`CURVATURE`], and never
/// beyond ±1 for its value or [`STEEPEST`] for its slope. Its second and
/// third derivatives come from [`CURVATURE`] and [`TURNING`] by the chain
/// rule through the lattice coordinates.
fn octave_bounds(
    octave: &Octave,
    lattice: &[[f64; 2]; 2],
    q: [BoxBound; 2],
    moved: f64,
) -> BoxBound {
    // A column's lattice coordinates round by a few ulps of the terms they
    // sum, which near the `i32` limits is far more than the bounds'
    // widening, so the box they're read over is widened by as much.
    let read = |row: [f64; 2], offset: f64| {
        let mut read = q[0]
            .scaled(row[0])
            .plus(q[1].scaled(row[1]))
            .shifted(offset);
        let terms = q[0].value.size() * row[0].abs() + q[1].value.size() * row[1].abs();
        read.value = read
            .value
            .widened(LATTICE_ROUNDING * (terms + offset.abs()));
        read
    };
    let u = read(lattice[0], octave.offset[0]);
    let w = read(lattice[1], octave.offset[1]);
    let middle = |bound: Bound| {
        (
            bound.least * 0.5 + bound.most * 0.5,
            (bound.most - bound.least) * 0.5,
        )
    };
    let ((uc, hu), (wc, hw)) = (middle(u.value), middle(w.value));
    let steepest = Bound {
        least: -STEEPEST,
        most: STEEPEST,
    };
    let (value, along, lattice_slope) =
        match [uc, wc, hu, hw].iter().all(|end| end.is_finite()) {
            true => {
                let series: Taylor<3> = basis::at(octave.corners, uc, wc);
                let [n, nu, nw] = series.0;
                let reach = (hu * hu + hw * hw).sqrt();
                let turn = CURVATURE * reach;
                let spread = nu.abs() * hu + nw.abs() * hw + 0.5 * turn * reach;
                let value = Bound {
                    least: n - spread,
                    most: n + spread,
                };
                let component = |d: f64| Bound {
                    least: greatest_of(d - turn, -STEEPEST),
                    most: least_of(d + turn, STEEPEST),
                };
                let slope = least_of((nu * nu + nw * nw).sqrt() + turn, STEEPEST);
                (value, [component(nu), component(nw)], slope)
            }
            false => (PLUS_OR_MINUS_ONE, [steepest; 2], STEEPEST),
        };
    let gradient = [0, 1].map(|axis| {
        along[0]
            .product(u.gradient[axis])
            .plus(along[1].product(w.gradient[axis]))
    });
    // The lattice matrix is a rotation over the wavelength, whose norm is
    // the length of its first row, and the warp adds at most `moved` to the
    // identity's norm of 1.
    let [row_x, row_z] = lattice[0];
    let stretch =
        (row_x * row_x + row_z * row_z).sqrt() * (1.0 + ROUNDING) * (1.0 + moved);
    let along_size = [along[0].size(), along[1].size()];
    let by_row = |row: [f64; 2], of: fn(&BoxBound) -> f64| {
        times_size(row[0].abs(), of(&q[0])) + times_size(row[1].abs(), of(&q[1]))
    };
    let turns = [0, 1].map(|axis| by_row(lattice[axis], |q| q.hessian));
    let thirds = [0, 1].map(|axis| by_row(lattice[axis], |q| q.third));
    let bounds = BoxBound {
        value: value.within(PLUS_OR_MINUS_ONE),
        gradient,
        slope: least_of(stretch * lattice_slope, length(gradient)),
        hessian: CURVATURE * stretch * stretch
            + times_size(along_size[0], turns[0])
            + times_size(along_size[1], turns[1]),
        third: TURNING * stretch * stretch * stretch
            + 3.0 * CURVATURE * times_size(stretch, turns[0] + turns[1])
            + times_size(along_size[0], thirds[0])
            + times_size(along_size[1], thirds[1]),
    };
    bounds.widened(ROUNDING).within(PLUS_OR_MINUS_ONE)
}
