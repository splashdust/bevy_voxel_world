//! Gully erosion
//!
//! This module applies the gully filter at an erosion step in the surface
//! stack. See [the gully filter](super#the-gully-filter).

use uuid::Uuid;

use super::Surface;
use crate::Jet2;
use crate::bound::{Bound, BoxBound};
use crate::curve::{Input, Setting};
use crate::gully::{Gully, PivotSlope, Varying};
use crate::jet::Jet;
use crate::noise::ColumnBox;
use crate::noise::Tile;
use crate::noise::bounds::Bounds;

/// An erosion step's gully filter in the stack: the filter, and the three
/// settings that may follow noise fields and value maps.
#[derive(Clone, Debug)]
pub(super) struct GullyEntry {
    pub filter: Gully,
    pub strength: Setting,
    pub weight: Setting,
    pub detail: Setting,
}

/// How many cells of the finest octave a box's slope mask reads the pivots
/// of, at most: a box that holds more takes the mask as 1.
const MASK_CELLS: usize = 4096;

/// What a bound that has nothing to say gives, in voxels: far past what a
/// kept column's fixed point holds.
const UNBOUNDED: f64 = 1e12;

/// A cell of a grid whose gully offsets are worked out together.
#[derive(Clone, Copy, Debug)]
pub(super) struct GullyCell {
    /// Its place in the noise tile.
    pub cell: [u32; 2],
    /// Its column.
    pub column: [i64; 2],
    /// The surface below the filter there, with its gradient.
    pub below: Jet2,
}

/// What the surface below gives at the pivots the cells need, by octave and
/// cell, found by a binary search.
struct PivotTable {
    octaves: Vec<Vec<([i64; 2], PivotSlope)>>,
}

impl PivotTable {
    /// Returns what the surface below gives at the pivot of `cell` in
    /// `octave`, which the table holds.
    fn get(&self, octave: usize, cell: [i64; 2]) -> PivotSlope {
        let held = &self.octaves[octave];
        match held.binary_search_by(|(at, _)| at.cmp(&cell)) {
            Ok(at) => held[at].1,
            Err(_) => PivotSlope::default(),
        }
    }
}

impl GullyEntry {
    /// Returns the keys of the noise fields and value maps its settings
    /// follow, in the order they're first followed.
    pub fn followed(&self) -> Vec<Uuid> {
        let mut keys = Vec::new();
        let mut follow = |input: &Input| {
            if let Input::Key(key) = input
                && !keys.contains(key)
            {
                keys.push(*key);
            }
        };
        for setting in [&self.strength, &self.weight, &self.detail] {
            crate::column::walk(setting, &mut follow);
        }
        keys
    }
}

/// Returns `column` as the column an `i32` holds, nearest.
fn clamped(column: [i64; 2]) -> [i32; 2] {
    column.map(|along| along.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32)
}

impl Surface {
    /// Returns the surface that the entries of the stack up to and including
    /// the index `index`'s stream power leave at each of `columns`, the
    /// gully filter of the entry `index` itself left out, with its gradient.
    /// That's the surface the filter reads at its pivots.
    pub(super) fn through(&self, index: usize, columns: &[[i64; 2]]) -> Vec<Jet2> {
        if columns.is_empty() {
            return Vec::new();
        }
        let clamped_columns: Vec<[i32; 2]> =
            columns.iter().map(|c| clamped(*c)).collect();
        let mut noise = self.fields.scattered::<Jet2>(&clamped_columns);
        clamped_columns
            .iter()
            .enumerate()
            .map(|(at, column)| {
                self.stack_through(
                    &mut noise,
                    [at as u32, 0],
                    index + 1,
                    column.map(i64::from),
                    true,
                )
            })
            .collect()
    }

    /// Returns the offsets that the gully filter of the entry `index` adds
    /// to the surface below it at each of `cells`, of `noise`, with their
    /// approximate gradients. Each is what the filter gives that cell's
    /// column alone: the pivots' surfaces are shared, and no more.
    ///
    /// # Panics
    ///
    /// If the entry has no gully filter.
    pub(super) fn gully_offsets(
        &self,
        index: usize,
        noise: &mut Tile<'_, Jet2>,
        cells: &[GullyCell],
    ) -> Vec<Jet2> {
        let gully = self.stack[index]
            .gully
            .as_ref()
            .expect("the entry has a gully filter");
        let filter = &gully.filter;
        let positions: Vec<[f64; 2]> = cells
            .iter()
            .map(|cell| cell.column.map(|along| along as f64 + 0.5))
            .collect();
        let table = self.pivot_table(index, filter, &positions);
        cells
            .iter()
            .zip(&positions)
            .map(|(cell, position)| {
                let mut inputs = |input: &Input| match input {
                    Input::Key(key) => noise
                        .field(*key, cell.cell)
                        .map_or(0.0, |field| field.value()),
                    Input::Cue(cue) => noise
                        .cue(cue.cue, cue.reading, cell.cell)
                        .map_or(0.0, |field| field.value()),
                    Input::BuiltIn(_) => 0.0,
                };
                let varying = Varying {
                    strength: gully.strength.value(&mut inputs),
                    weight: gully.weight.value(&mut inputs),
                    detail: gully.detail.value(&mut inputs),
                };
                filter.offset(*position, cell.below, varying, &|octave, at| {
                    table.get(octave, at)
                })
            })
            .collect()
    }

    /// Returns what the surface below the gully filter of the entry `index`
    /// gives at every pivot the columns at `positions` need.
    fn pivot_table(
        &self,
        index: usize,
        filter: &Gully,
        positions: &[[f64; 2]],
    ) -> PivotTable {
        let mut needed: Vec<Vec<crate::gully::Pivot>> = Vec::new();
        for octave in 0..filter.octaves() {
            let mut pivots = Vec::new();
            for position in positions {
                filter.pivots_near(octave, *position, &mut |pivot| pivots.push(pivot));
            }
            pivots.sort();
            pivots.dedup();
            needed.push(pivots);
        }
        let columns: Vec<[i64; 2]> = needed
            .iter()
            .flat_map(|pivots| pivots.iter().map(|pivot| pivot.column))
            .collect();
        let mut surfaces = self.through(index, &columns).into_iter();
        let octaves = needed
            .into_iter()
            .map(|pivots| {
                pivots
                    .into_iter()
                    .map(|pivot| {
                        let surface = surfaces.next().expect("a surface for every pivot");
                        (pivot.cell, PivotSlope::of_gradient(surface.gradient))
                    })
                    .collect()
            })
            .collect();
        PivotTable { octaves }
    }

    /// Returns the bounds, over the box `columns`, on the offset the gully
    /// filter of the entry `index` adds to a surface below it within
    /// `below`, from the noise fields' `fields` over the box.
    ///
    /// Its reach is the most the offset can be in size, scaled by the
    /// slope mask's bound: from the slopes at the finest octave's pivots
    /// within reach of the box, or left out, taking the reach whole, where
    /// `mask` is false, or where the box holds more than a few thousand
    /// cells of the finest octave. Where the weight can reach 0 the offset
    /// is bounded by a far larger number than any kept height holds.
    pub(super) fn gully_bound(
        &self,
        index: usize,
        fields: &mut Bounds<'_>,
        columns: ColumnBox,
        below: BoxBound,
        mask: bool,
    ) -> BoxBound {
        let gully = self.stack[index]
            .gully
            .as_ref()
            .expect("the entry has a gully filter");
        let filter = &gully.filter;
        let mut inputs = |input: &Input| match input {
            Input::Key(key) => fields.of_key(*key).unwrap_or(BoxBound::exactly(0.0)),
            Input::Cue(cue) => fields
                .of_cue(cue.cue, cue.reading)
                .unwrap_or(BoxBound::exactly(0.0)),
            Input::BuiltIn(_) => BoxBound::exactly(0.0),
        };
        let strength = gully.strength.box_bound(&mut inputs).value;
        let weight = gully.weight.box_bound(&mut inputs).value;
        let detail = gully.detail.box_bound(&mut inputs).value;
        let strength = if strength.most > 0.0 {
            strength.most
        } else {
            0.0
        };
        let detail = if detail.most > 0.0 { detail.most } else { 0.0 };
        let (reach, gradient) = match weight.least > 0.0 {
            true => (
                filter.reach(strength, weight.least),
                filter.gradient_reach(strength, weight.least, below.slope),
            ),
            false => (UNBOUNDED, UNBOUNDED),
        };
        let mask = match mask {
            true => self.mask_bound(index, filter, columns),
            false => 1.0,
        };
        let reach = reach * filter.most_of_reach(mask, detail);
        let cap = |size: f64| if size < UNBOUNDED { size } else { UNBOUNDED };
        let (reach, gradient) = (cap(reach), cap(gradient));
        BoxBound {
            value: Bound {
                least: -reach,
                most: reach,
            },
            gradient: [Bound {
                least: -gradient,
                most: gradient,
            }; 2],
            slope: gradient,
            hessian: f64::INFINITY,
            third: f64::INFINITY,
        }
    }

    /// Returns an upper bound on the first octave's slope mask over the box
    /// `columns`: the mask at the steepest slope the surface below the
    /// filter of the entry `index` has at any pivot of the finest octave
    /// within reach of the box.
    fn mask_bound(&self, index: usize, filter: &Gully, columns: ColumnBox) -> f64 {
        let Some(finest) = filter.octaves().checked_sub(1) else {
            return 1.0;
        };
        let centre = |column: i32| f64::from(column) + 0.5;
        let least = columns.least.map(centre);
        let most = columns.most.map(centre);
        let mut pivot_columns = Vec::new();
        let looked =
            filter.pivots_reaching(finest, least, most, MASK_CELLS, &mut |pivot| {
                pivot_columns.push(pivot.column);
            });
        if looked > MASK_CELLS || pivot_columns.is_empty() {
            return 1.0;
        }
        let mut steepest = 0.0;
        for surface in self.through(index, &pivot_columns) {
            let slope = PivotSlope::of_gradient(surface.gradient).slope;
            if slope.is_nan() || slope > steepest {
                steepest = slope;
            }
        }
        match steepest.is_nan() {
            true => 1.0,
            false => filter.mask_for(steepest),
        }
    }
}
