//! Terrain surface
//!
//! This module evaluates the surface, slope and retained noise fields for one
//! column or a whole [`ColumnTile`] at any LOD level. [`Surface`] also bounds
//! height and slope over a box of columns. Both live columns and the terrain
//! precompute use the same fixed-point rounding.
//!
//! # The stack
//!
//! The surface starts at the base height, and each enabled noise layer,
//! bottom first, turns the surface below it, b, into a new one with its
//! height h, its opacity o and, for max and min, its smoothness k:
//!
//! - add gives b + o·h;
//! - max gives lerp(b, smaxₖ(b, h), o);
//! - min gives lerp(b, sminₖ(b, h), o);
//! - replace gives lerp(b, h, o),
//!
//! where lerp(b, x, o) is b + o·(x − b), as the fill margin's blend is
//! written, and sminₖ(a, b) is Quilez's quadratic smooth minimum,
//! min(a, b) − k·w²/4 with w = max(k − |a − b|, 0) / k, worked out as
//! min(a, b) − k·w·w / 4, and min(a, b) where k is 0. smaxₖ(a, b) is
//! −sminₖ(−a, −b). Every minimum and maximum is an explicit comparison, and
//! where a and b are equal, min(a, b) is b. A layer's height, opacity and
//! smoothness are each a number, or a curve over noise fields, value maps
//! or the surface below it. A value map reads as [`crate::value_map`] says,
//! from the cells [`Surface::with_value_maps`] is given, with its exact
//! gradient. A cue reading reads as [`crate::cue_map`] says, from the
//! cells [`Surface::with_painted_maps`] is given, with its gradient, and a
//! noise field it steers is steered.
//!
//! A disabled noise layer is skipped and costs nothing: no noise field
//! that it alone follows is worked out.
//!
//! An enabled erosion step with stream power on adds its stream power's
//! change to the surface below it, read at the column by bicubic
//! Catmull-Rom with its gradient: see [`crate::stream_power`]. The change
//! is a pass's result, so the terrain precompute gives it to the surface
//! with [`Surface::set_stream_power`], and until then, as in live columns,
//! it's 0.
//!
//! # The gully filter
//!
//! An enabled erosion step with its gully filter on then adds the filter's
//! offset, as [`crate::gully`] says, to the surface it has so far, with its
//! approximate gradient. The filter reads the surface below it, stream power
//! included, at the column and at the pivots of each octave around it, so
//! every path that works a column out, live columns' and the precompute's
//! alike, reads the surfaces of the columns that hold those pivots too: a
//! column alone reads each, and a tile reads each once, so each column gets
//! the same bits either way. A later erosion step reads the gully filters of
//! the earlier ones in the surface below it, at its own pivots.
//!
//! Every value carries its analytic gradient through the blends and the
//! curves, by the chain rule. Where the gradient jumps, as at
//! |a − b| = 0 in a minimum of smoothness 0, it's the one of the side the
//! comparison picks.
//!
//! # The terrain rectangle and the fill margin
//!
//! Only columns within the terrain rectangle are worked out: every column
//! beyond it is the fill column, [`KeptColumn::fill`], which the caller
//! puts there. After the whole stack, the surface blends toward the fill
//! height over the fill margin m inside the rectangle's edge. A column's
//! distance to the nearer x side is d_x = min(x + 0.5 − from.x,
//! to.x − (x + 0.5)), t_x = 1 − d_x/m kept within 0..1 and
//! f_x = 3t_x² − 2t_x³, worked out as t_x·t_x·(3 − 2t_x); f_z likewise. The
//! weight is w = 1 − (1 − f_x)(1 − f_z), and the surface becomes
//! h + w·(fill height − h), its gradient carrying w's. Each noise field the
//! column keeps blends toward 0 with the same weight, as v + w·(0 − v). A
//! value map the column keeps isn't blended: it's read as painted up to the
//! rectangle's edge. A margin of 0 changes nothing.
//!
//! # The slope
//!
//! The slope in degrees is `atan(|∇h|) · 180/π`. Here ∇h is the analytic
//! gradient of the surface after the fill margin. Applying [`arctangent()`]
//! to its length gives an angle from 0° for flat to 90° for vertical.
//!
//! # Fixed point
//!
//! A column's kept values are rounded as the last step of each column, to
//! the steps of [`fixed`]: the surface 1/256 voxel, the slope 1/256 degree
//! and each noise field and value map 2⁻¹⁵. A value map's reading, within
//! 0..1, always fits. Its water is a dry column's until the rivers
//! and lakes pass gives it water. A value beyond what an `i32` of its steps
//! holds saturates, and a NaN keeps 0: a column's [`ColumnValues::clamped`]
//! and a tile's [`ColumnTile::clamped`] count them by kind, through the
//! same code, for the author to be told.
//!
//! # Tiles
//!
//! A [`ColumnTile`] is worked out a piece at a time across the cells within
//! the rectangle: the stack one noise layer at a time, bottom first, each
//! after the noise fields and value maps it follows, then the noise fields
//! and value maps the columns keep, a value map read across the tile once,
//! the first time anything asks for it. Each cell gets the bits that working its column out alone gives.
//! [`Surface::work_out_tile_observed`] names each [`Piece`] as it finishes
//! across the tile, so its caller can time each one; this crate reads no
//! clock.
//!
//! # Over the terrain rectangle
//!
//! For an editor's panel, [`Surface`] gives what a [`Sampled`] input does
//! over the whole rectangle: its range, its [`Spread`](crate::spread::Spread)
//! over the grid of [`crate::spread`], and a [`Picture`] of any size, each
//! value worked out from its column alone. Its inputs are a noise field,
//! the kept slope and surface, and the surface below or after any entry of
//! the stack, whose bounds over a box it gives as well as the whole
//! stack's. [`Surface::warp_fold`] gives a noise field's warp fold over the
//! rectangle.
//!
//! # Bounds over a box
//!
//! [`Surface::bound`] bounds the surface's value, its gradient and its
//! slope over a box of columns, from each piece's bounds over the box by
//! interval arithmetic, through the fill margin's weight, and from them
//! the least and the most the kept surface and the kept slope can be
//! there. The gully filter is bounded by its reach, scaled by its slope
//! mask's bound over the box, which reads the surface below it at the
//! finest octave's pivots within reach of the box. [`Surface::bound_at_level`]
//! and [`Surface::kept_bound_at_level`] leave the mask out at LOD level 3
//! and coarser, taking the reach whole, as the live columns' hint bounds
//! do there. A box that reaches beyond the rectangle is bounded over its part
//! within it, and the caller adds the fill column's constants.
//! [`Surface::kept_bound`] adds the least and the most each noise field and
//! value map a column keeps can be there, each noise field after the fill
//! margin's blend toward 0, which
//! soil layers' thicknesses and material rules' range ends and chances are
//! bounded from.
//!
//! [`fixed`]: crate::column::fixed

mod arctangent;
mod bounds;
mod gully;
mod sampled;

use std::f64::consts::PI;
use std::sync::Arc;

use uuid::Uuid;

use crate::Jet2;
use crate::bound::{Bound, BoxBound};
use crate::column::{
    Clamped, ColumnTile, KeptColumn, KeptInput, TILE_EDGE, fixed, kept_fields,
    kept_inputs, kept_value_maps, walk,
};
use crate::cue_map::PaintedMaps;
use crate::curve::{BuiltInInput, Input};
use crate::gully::Gully;
use crate::hash::Seed;
use crate::jet::Jet;
use crate::noise::{NoiseFields, Tile};
use crate::settings::{Blend, NoiseLayer, StackEntryKind, TerrainSettings};
use crate::stream_power::{Change, NodeGrid};
use crate::value_map::ValueMaps;
pub use arctangent::arctangent;
use gully::{GullyCell, GullyEntry};
pub use sampled::{Picture, Sampled};

/// Degrees in a radian: 180/π.
const DEGREES: f64 = 180.0 / PI;

/// A terrain's surface, from its settings, ready to work out.
#[derive(Clone, Debug)]
pub struct Surface {
    /// The height the surface starts from.
    base_height: f64,
    /// Every entry of the stack, bottom first.
    stack: Vec<Entry>,
    /// The noise fields the layers and the kept fields follow.
    fields: NoiseFields,
    /// Every noise field's key, in the settings' order.
    field_keys: Vec<Uuid>,
    /// The terrain rectangle's `from`, inclusive, and `to`, exclusive.
    rectangle: [[i64; 2]; 2],
    /// The height the surface blends toward inside the rectangle's edge.
    fill_height: f64,
    /// How far inside the edge it blends.
    fill_margin: f64,
    /// The keys of the inputs a column keeps: the noise fields, sorted,
    /// then the value maps, sorted, as [`kept_inputs`] gives them.
    kept: Vec<KeptInput>,
    /// How many of [`kept`](Self::kept) are noise fields.
    kept_field_count: usize,
    /// The keys of the noise fields a column keeps, sorted.
    kept_field_keys: Vec<Uuid>,
    /// The keys of the value maps a column keeps, sorted.
    kept_value_maps: Vec<Uuid>,
    /// The fill column.
    fill: KeptColumn,
    /// The rivers and lakes pass's change to the surface, once it's worked
    /// out: added to the kept surface, and its gradient to the slope's.
    rivers: Option<crate::rivers::Change>,
}

/// An entry of the stack: its key, and the noise layer it applies, if it's
/// an enabled noise layer, or the stream power and the gully filter it
/// applies, if it's an enabled erosion step with either on.
#[derive(Clone, Debug)]
struct Entry {
    /// The entry's key.
    key: Uuid,
    /// The noise layer it applies: none for a disabled entry and for an
    /// erosion step.
    layer: Option<NoiseLayer>,
    /// The stream power it applies: none for a noise layer, a disabled
    /// erosion step and one with stream power off.
    stream_power: Option<StreamPowerEntry>,
    /// The gully filter it applies, after its stream power: none for a
    /// noise layer, a disabled erosion step and one with the gully filter
    /// off.
    gully: Option<GullyEntry>,
}

/// An erosion step's stream power in the stack: its grid of nodes, and its
/// change once the terrain precompute has worked it out. Until then, as in
/// live columns, its change is 0.
#[derive(Clone, Debug)]
struct StreamPowerEntry {
    grid: NodeGrid,
    change: Option<(NodeGrid, Arc<Change>)>,
}

/// A piece of the surface that a tile's evaluation works out across the
/// tile, named by its key: see [`Surface::work_out_tile_observed`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Piece {
    /// A noise field: its own octaves and its warp, after the fields its
    /// settings follow, which are pieces of their own.
    NoiseField(Uuid),
    /// A noise layer of the stack: its curves and its blend, after the
    /// noise fields it follows, which are pieces of their own.
    NoiseLayer(Uuid),
    /// An erosion step's gully filter, by the erosion step's key: its
    /// offsets at the tile's columns, after the noise fields its strength,
    /// weight and detail follow, which are pieces of their own. The time
    /// between the last piece and this one also holds what the step's stream
    /// power adds to the surface.
    Gully(Uuid),
}

impl Piece {
    /// Returns the piece's key.
    pub fn key(self) -> Uuid {
        match self {
            Self::NoiseField(key) | Self::NoiseLayer(key) | Self::Gully(key) => key,
        }
    }
}

/// A column's values, as [`Surface::column`] works them out.
#[derive(Clone, Debug, PartialEq)]
pub struct ColumnValues {
    /// The terrain surface, after the fill margin, with its gradient.
    pub surface: Jet2,
    /// The slope, in degrees.
    pub slope: f64,
    /// The value of each input the column keeps, each noise field after
    /// the fill margin, in the order of [`Surface::kept_inputs`].
    pub fields: Vec<f64>,
    /// The column's built-in kept values.
    pub kept: KeptColumn,
    /// Each input the column keeps, in its fixed-point step, in the order of
    /// [`Surface::kept_inputs`].
    pub kept_fields: Vec<i32>,
    /// The keys of the noise fields worked out for the column, in the
    /// settings' order.
    pub evaluated: Vec<Uuid>,
    /// How many of the column's kept values were clamped, by kind.
    pub clamped: Clamped,
}

/// Bounds over a box of columns on the surface and its slope.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceBound {
    /// The bounds on the surface after the fill margin, before it's
    /// rounded: on its value, its gradient and its slope, the gradient's
    /// length. Its second and third derivatives' bounds may be infinite.
    pub surface: BoxBound,
    /// The least and the most kept surface, in voxels.
    pub kept_surface: Bound,
    /// The least and the most kept slope, in degrees.
    pub kept_slope: Bound,
}

/// Bounds over a box of columns on the values a column keeps that soil
/// layers and material rules read: see [`Surface::kept_bound`].
#[derive(Clone, Debug, PartialEq)]
pub struct KeptBound {
    /// The bounds on the surface and its slope.
    pub surface: SurfaceBound,
    /// The least and the most each input the columns keep can be, each
    /// noise field after the fill margin, as kept in its fixed point, in
    /// the order of [`Surface::kept_inputs`].
    pub fields: Vec<Bound>,
}

impl Surface {
    /// Returns the surface of `settings`, whose value maps read as
    /// unpainted, 0, everywhere.
    pub fn new(settings: &TerrainSettings) -> Self {
        Self::with_painted_maps(settings, &PaintedMaps::new())
    }

    /// Returns the surface of `settings`, whose value maps read the cells
    /// `maps` holds of them. A value map whose cells it doesn't hold, or
    /// that the settings disable, reads as unpainted, 0, everywhere.
    pub fn with_value_maps(settings: &TerrainSettings, maps: &ValueMaps) -> Self {
        Self::with_painted_maps(settings, &PaintedMaps::of_values(maps.clone()))
    }

    /// Returns the surface of `settings`, whose painted maps read the cells
    /// `maps` holds of them. A painted map whose cells it doesn't hold, or
    /// that the settings disable, reads as unpainted everywhere.
    pub fn with_painted_maps(settings: &TerrainSettings, maps: &PaintedMaps) -> Self {
        let stack = settings
            .stack
            .iter()
            .map(|entry| Entry {
                key: entry.key,
                layer: match &entry.kind {
                    StackEntryKind::NoiseLayer(layer) if entry.enabled => {
                        Some(layer.clone())
                    }
                    _ => None,
                },
                stream_power: match &entry.kind {
                    StackEntryKind::ErosionStep(step)
                        if entry.enabled && step.stream_power.enabled =>
                    {
                        NodeGrid::checked(
                            &settings.rectangle,
                            step.stream_power.node_spacing,
                        )
                        .map(|grid| StreamPowerEntry { grid, change: None })
                    }
                    _ => None,
                },
                gully: match &entry.kind {
                    StackEntryKind::ErosionStep(step)
                        if entry.enabled && step.gully_filter.enabled =>
                    {
                        let filter = &step.gully_filter;
                        Some(GullyEntry {
                            filter: Gully::new(
                                filter,
                                Seed::effective(settings.seed, step.seed),
                            ),
                            strength: filter.strength.clone(),
                            weight: filter.weight.clone(),
                            detail: filter.detail.clone(),
                        })
                    }
                    _ => None,
                },
            })
            .collect();
        let rectangle = &settings.rectangle;
        Self {
            base_height: settings.base_height,
            stack,
            fields: NoiseFields::with_painted_maps(settings, maps),
            field_keys: settings
                .noise_fields
                .iter()
                .map(|field| field.key)
                .collect(),
            rectangle: [
                [rectangle.from.x, rectangle.from.z],
                [rectangle.to.x, rectangle.to.z],
            ],
            fill_height: settings.fill_height,
            fill_margin: settings.fill_margin,
            kept: kept_inputs(settings),
            kept_field_count: kept_fields(settings).len(),
            kept_field_keys: kept_fields(settings),
            kept_value_maps: kept_value_maps(settings),
            fill: KeptColumn::fill(settings),
            rivers: None,
        }
    }

    /// Gives the surface the rivers and lakes pass's `change`, which the
    /// kept surface adds from then on, and its gradient the slope.
    pub fn set_rivers_change(&mut self, change: crate::rivers::Change) {
        self.rivers = Some(change);
    }

    /// Gives the erosion step `step`'s stream power its `change`, which
    /// the surface it leaves adds from then on, in place of 0. Returns
    /// whether it took it: not where `step` isn't an enabled erosion step
    /// with stream power on, or `change` isn't of its grid's node counts.
    pub fn set_stream_power(&mut self, step: Uuid, change: Arc<Change>) -> bool {
        let Some(grid) = self.stream_power_grid(step) else {
            return false;
        };
        self.set_stream_power_on_grid(step, grid, change)
    }

    /// Attaches a stream power change on its original grid for live
    /// columns. It remains at the same positions while the current settings
    /// wait for a replacement. Only an enabled stream power step reads it.
    pub fn set_stream_power_on_grid(
        &mut self,
        step: Uuid,
        grid: NodeGrid,
        change: Arc<Change>,
    ) -> bool {
        let entry = self
            .stack
            .iter_mut()
            .find(|entry| entry.key == step)
            .and_then(|entry| entry.stream_power.as_mut());
        match entry {
            Some(entry) if grid.counts() == change.counts() => {
                entry.change = Some((grid, change));
                true
            }
            _ => false,
        }
    }

    /// Returns the stream power grid for `step` when the erosion step and
    /// stream power are enabled and the grid fits in address space. All
    /// other steps return `None`.
    pub fn stream_power_grid(&self, step: Uuid) -> Option<NodeGrid> {
        let entry = self.stack.iter().find(|entry| entry.key == step)?;
        entry.stream_power.as_ref().map(|power| power.grid)
    }

    /// Returns the surface below the erosion step `step` at `column`: the
    /// stack's entries beneath it, earlier erosion steps' stream power
    /// included, before the fill margin, in `f64`, and the value there of
    /// `erodibility`, over the noise fields and painted maps at `column`,
    /// with built-in inputs read as 0. None where
    /// `step` isn't in the stack.
    ///
    /// The column may lie beyond the terrain rectangle, where the stack is
    /// worked out as within it.
    pub fn below_step(
        &self,
        step: Uuid,
        column: [i32; 2],
        erodibility: &crate::curve::Setting,
    ) -> Option<(f64, f64)> {
        let end = self.entry(step)?;
        let mut noise = self.fields.tile::<Jet2>(column, 0, [1, 1]);
        let at = column.map(i64::from);
        let below = self.stack_until(&mut noise, [0, 0], end, at).value;
        let k = erodibility.value(&mut |input: &Input| match input {
            Input::Key(key) => noise.field(*key, [0, 0]).map_or(0.0, |jet| jet.value),
            Input::Cue(cue) => noise
                .cue(cue.cue, cue.reading, [0, 0])
                .map_or(0.0, |jet| jet.value),
            Input::BuiltIn(_) => 0.0,
        });
        Some((below, k))
    }

    /// Returns the surface below the erosion step `step` at each of
    /// `columns`, and the value there of `erodibility`, as
    /// [`below_step`](Self::below_step) gives them at each column alone,
    /// bit for bit, worked out across the columns together: each noise
    /// field they follow once across all of them, and each gully filter
    /// below sharing the surfaces at the pivots the columns need. None where
    /// `step` isn't in the stack.
    ///
    /// The columns may be scattered, and lie beyond the terrain rectangle,
    /// where the stack is worked out as within it.
    pub fn below_step_columns(
        &self,
        step: Uuid,
        columns: &[[i32; 2]],
        erodibility: &crate::curve::Setting,
    ) -> Option<Vec<(f64, f64)>> {
        let end = self.entry(step)?;
        if columns.is_empty() {
            return Some(Vec::new());
        }
        let cell = |at: usize| [at as u32, 0];
        let mut noise = self.fields.scattered::<Jet2>(columns);
        let mut surfaces = vec![Jet2::constant(self.base_height); columns.len()];
        for (index, entry) in self.stack[..end].iter().enumerate() {
            if let Some(layer) = &entry.layer {
                for followed in followed_by(layer) {
                    noise.work_out_observed(followed, &mut |_| {});
                }
                for (at, surface) in surfaces.iter_mut().enumerate() {
                    *surface = apply(layer, &mut noise, cell(at), *surface);
                }
            }
            if let Some(power) = &entry.stream_power
                && let Some((grid, change)) = &power.change
            {
                for (surface, column) in surfaces.iter_mut().zip(columns) {
                    *surface = *surface + change.at(grid, column.map(i64::from));
                }
            }
            if let Some(gully) = &entry.gully {
                for followed in gully.followed() {
                    noise.work_out_observed(followed, &mut |_| {});
                }
                let cells: Vec<GullyCell> = columns
                    .iter()
                    .zip(&surfaces)
                    .enumerate()
                    .map(|(at, (column, below))| GullyCell {
                        cell: cell(at),
                        column: column.map(i64::from),
                        below: *below,
                    })
                    .collect();
                let offsets = self.gully_offsets(index, &mut noise, &cells);
                for (surface, offset) in surfaces.iter_mut().zip(offsets) {
                    *surface = *surface + offset;
                }
            }
        }
        let mut followed = Vec::new();
        walk(erodibility, &mut |input: &Input| {
            if let Input::Key(key) = input
                && !followed.contains(key)
            {
                followed.push(*key);
            }
        });
        for key in followed {
            noise.work_out_observed(key, &mut |_| {});
        }
        Some(
            surfaces
                .iter()
                .enumerate()
                .map(|(at, surface)| {
                    let k = erodibility.value(&mut |input: &Input| match input {
                        Input::Key(key) => {
                            noise.field(*key, cell(at)).map_or(0.0, |jet| jet.value)
                        }
                        Input::Cue(cue) => noise
                            .cue(cue.cue, cue.reading, cell(at))
                            .map_or(0.0, |jet| jet.value),
                        Input::BuiltIn(_) => 0.0,
                    });
                    (surface.value, k)
                })
                .collect(),
        )
    }

    /// Returns the keys of the noise fields a column keeps, sorted: see
    /// [`kept_fields`].
    pub fn kept_fields(&self) -> &[Uuid] {
        &self.kept_field_keys
    }

    /// Returns the cue readings a column keeps, sorted by the cue's key and
    /// then the reading's name: see [`kept_cue_readings`](crate::column::kept_cue_readings).
    pub fn kept_cue_readings(&self) -> Vec<(Uuid, crate::curve::Reading)> {
        self.kept
            .iter()
            .filter_map(|input| match input {
                KeptInput::Cue { cue, reading } => Some((*cue, *reading)),
                KeptInput::Key(_) => None,
            })
            .collect()
    }

    /// Returns the keys of the value maps a column keeps, sorted: see
    /// [`kept_value_maps`].
    pub fn kept_value_maps(&self) -> &[Uuid] {
        &self.kept_value_maps
    }

    /// Returns the keys of the inputs a column keeps: its noise fields,
    /// then its value maps, as [`kept_inputs`] gives them.
    pub fn kept_inputs(&self) -> &[KeptInput] {
        &self.kept
    }

    /// Returns the pieces a column works out, which a tile's evaluation
    /// names as each finishes: every enabled noise layer of the stack,
    /// bottom first, then each enabled erosion step's gully filter, then
    /// every noise field that one of them or a column's kept fields follow,
    /// directly or through other fields, in the settings' order. A noise layer's smoothness is followed only for a
    /// max or a min blend, which use it. No other piece is worked out.
    pub fn worked_out(&self) -> Vec<Piece> {
        let mut followed = Vec::new();
        for (_, layer) in self.layers() {
            followed.extend(followed_by(layer));
        }
        for entry in &self.stack {
            if let Some(gully) = &entry.gully {
                followed.extend(gully.followed());
            }
        }
        followed.extend(self.kept.iter().filter_map(|input| input.key()));
        self.layers()
            .map(|(key, _)| Piece::NoiseLayer(key))
            .chain(
                self.stack
                    .iter()
                    .filter(|entry| entry.gully.is_some())
                    .map(|entry| Piece::Gully(entry.key)),
            )
            .chain(
                self.fields
                    .with_followed(followed)
                    .into_iter()
                    .map(Piece::NoiseField),
            )
            .collect()
    }

    /// Returns the fill column: see [`KeptColumn::fill`].
    pub fn fill_column(&self) -> KeptColumn {
        self.fill
    }

    /// Returns whether `column` lies within the terrain rectangle.
    pub fn contains(&self, column: [i64; 2]) -> bool {
        let [from, to] = self.rectangle;
        (0..2).all(|axis| from[axis] <= column[axis] && column[axis] < to[axis])
    }

    /// Returns a column tile of the chunk column whose first column is
    /// `first_column`, at LOD level `level`, keeping this surface's inputs,
    /// with every cell the fill column: see [`ColumnTile::new`].
    pub fn empty_tile(&self, level: u8, first_column: [i32; 2]) -> ColumnTile {
        ColumnTile::new(level, first_column, self.kept.clone(), self.fill)
    }

    /// Returns the values of `column`, or none where it lies beyond the
    /// terrain rectangle, where every column is the fill column.
    pub fn column(&self, column: [i32; 2]) -> Option<ColumnValues> {
        let at = column.map(i64::from);
        if !self.contains(at) {
            return None;
        }
        let mut noise = self.fields.tile::<Jet2>(column, 0, [1, 1]);
        let mut fields = vec![0.0; self.kept.len()];
        let mut kept_fields = vec![0; self.kept.len()];
        let mut clamped = Clamped::default();
        let (surface, slope, kept) = self.work_out(
            &mut noise,
            [0, 0],
            at,
            (&mut fields, &mut kept_fields),
            &mut clamped,
        );
        let evaluated = self
            .field_keys
            .iter()
            .filter(|key| noise.evaluations(**key) > 0)
            .copied()
            .collect();
        Some(ColumnValues {
            surface,
            slope,
            kept_fields,
            fields,
            kept,
            evaluated,
            clamped,
        })
    }

    /// Works out every cell of `tile` within the terrain rectangle, and
    /// leaves the others as they are, for its caller to put the fill column
    /// in.
    ///
    /// A noise field is worked out across every such cell before the stack
    /// is worked out across them, and each cell gets the bits that
    /// [`column`](Self::column) gives its column. The tile's count of
    /// clamped values adds each such cell's.
    ///
    /// # Panics
    ///
    /// If `tile` keeps other inputs than [`kept_inputs`](Self::kept_inputs).
    pub fn work_out_tile(&self, tile: &mut ColumnTile) {
        self.work_out_tile_observed(tile, &mut |_| {});
    }

    /// Works out `tile` as [`work_out_tile`](Self::work_out_tile) does, and
    /// calls `finished` as each noise field and each noise layer finishes
    /// across the tile, naming it. Returns how many cells it worked out:
    /// those within the rectangle.
    ///
    /// The stack is worked out one noise layer at a time across the tile,
    /// bottom first. Before each layer, every noise field it can follow is
    /// worked out across the tile, after the fields their settings follow,
    /// and each is named as it finishes, so the time between two calls is
    /// one piece's own work: a field's octaves and warp, or a layer's
    /// curves and blend. After the stack come the noise fields the columns
    /// keep that nothing in the stack follows. A field is named once, the
    /// first time it's worked out, and an enabled layer or gully filter once,
    /// the filter after the fields it follows. What follows
    /// the last call, the fill margin, the slope and the fixed point, is no
    /// piece's.
    ///
    /// The observer changes no bit of the tile.
    ///
    /// # Panics
    ///
    /// If `tile` keeps other inputs than [`kept_inputs`](Self::kept_inputs).
    pub fn work_out_tile_observed(
        &self,
        tile: &mut ColumnTile,
        finished: &mut dyn FnMut(Piece),
    ) -> u32 {
        assert_eq!(
            tile.fields(),
            self.kept,
            "the tile keeps the surface's inputs"
        );
        let level = tile.level();
        let origin = tile.cell_column([0, 0]);
        self.work_out_cells(
            origin,
            level,
            [TILE_EDGE, TILE_EDGE],
            finished,
            &mut |cell, kept, fields, clamped| tile.set(cell, kept, fields, clamped),
        )
    }

    /// Works out the cells within the terrain rectangle, and within what an
    /// `i32` holds, of a grid of `size` cells at LOD level `level`, whose
    /// cell (i, j) stands at the column `origin` + (i, j)·2^level, as a
    /// tile's evaluation does: see
    /// [`work_out_tile_observed`](Self::work_out_tile_observed). Calls
    /// `finished` as each piece finishes across the grid, and `set` with
    /// each such cell, its built-in kept values, its kept inputs in the
    /// order of [`kept_inputs`](Self::kept_inputs) and its count of
    /// clamped values, in rows along x. Returns how many cells it worked
    /// out.
    pub(crate) fn work_out_cells(
        &self,
        origin: [i64; 2],
        level: u8,
        size: [u32; 2],
        finished: &mut dyn FnMut(Piece),
        set: &mut CellSink<'_>,
    ) -> u32 {
        let spacing = 1i64 << level;
        let cell_column = |[i, j]: [u32; 2]| {
            [
                origin[0] + i64::from(i) * spacing,
                origin[1] + i64::from(j) * spacing,
            ]
        };
        // The cells within the rectangle, and within what an `i32` holds,
        // along each axis: a run, since the rectangle is.
        let runs = [0, 1].map(|axis| {
            let inside = |cell: u32| {
                let mut at = [0, 0];
                at[axis] = cell;
                let column = cell_column(at)[axis];
                let [from, to] = [self.rectangle[0][axis], self.rectangle[1][axis]];
                from <= column && column < to && i32::try_from(column).is_ok()
            };
            let first = (0..size[axis]).find(|cell| inside(*cell));
            first.map(|first| {
                let last = (first..size[axis]).take_while(|cell| inside(*cell)).last();
                (first, last.unwrap_or(first) + 1)
            })
        });
        let [Some((i0, i1)), Some((j0, j1))] = runs else {
            return 0;
        };
        let origin = cell_column([i0, j0]).map(|along| along as i32);
        let size = [i1 - i0, j1 - j0];
        let mut noise = self.fields.tile::<Jet2>(origin, level, size);
        let index = |[i, j]: [u32; 2]| j as usize * size[0] as usize + i as usize;
        let mut surfaces = vec![Jet2::constant(self.base_height); index([0, size[1]])];
        for (entry_index, entry) in self.stack.iter().enumerate() {
            if let Some(layer) = &entry.layer {
                for followed in followed_by(layer) {
                    noise.work_out_observed(followed, &mut |field| {
                        finished(Piece::NoiseField(field));
                    });
                }
                for j in 0..size[1] {
                    for i in 0..size[0] {
                        let at = index([i, j]);
                        surfaces[at] = apply(layer, &mut noise, [i, j], surfaces[at]);
                    }
                }
                finished(Piece::NoiseLayer(entry.key));
            }
            if let Some(power) = &entry.stream_power
                && let Some((grid, change)) = &power.change
            {
                for j in 0..size[1] {
                    for i in 0..size[0] {
                        let at = index([i, j]);
                        let column = cell_column([i + i0, j + j0]);
                        surfaces[at] = surfaces[at] + change.at(grid, column);
                    }
                }
            }
            if let Some(gully) = &entry.gully {
                for followed in gully.followed() {
                    noise.work_out_observed(followed, &mut |field| {
                        finished(Piece::NoiseField(field));
                    });
                }
                let mut cells = Vec::with_capacity(surfaces.len());
                for j in 0..size[1] {
                    for i in 0..size[0] {
                        cells.push(GullyCell {
                            cell: [i, j],
                            column: cell_column([i + i0, j + j0]),
                            below: surfaces[index([i, j])],
                        });
                    }
                }
                let offsets = self.gully_offsets(entry_index, &mut noise, &cells);
                for (surface, offset) in surfaces.iter_mut().zip(offsets) {
                    *surface = *surface + offset;
                }
                finished(Piece::Gully(entry.key));
            }
        }
        for key in self.kept.iter().filter_map(|input| input.key()) {
            noise.work_out_observed(key, &mut |field| {
                finished(Piece::NoiseField(field));
            });
        }
        let mut fields = vec![0.0; self.kept.len()];
        let mut kept_fields = vec![0; self.kept.len()];
        for j in j0..j1 {
            for i in i0..i1 {
                let column = cell_column([i, j]);
                let cell = [i - i0, j - j0];
                let mut clamped = Clamped::default();
                let (_, _, kept) = self.finish(
                    surfaces[index(cell)],
                    &mut noise,
                    cell,
                    column,
                    (&mut fields, &mut kept_fields),
                    &mut clamped,
                );
                set([i, j], kept, &kept_fields, clamped);
            }
        }
        size[0] * size[1]
    }

    /// Returns the enabled noise layers of the stack, bottom first, with
    /// their entries' keys.
    fn layers(&self) -> impl Iterator<Item = (Uuid, &NoiseLayer)> {
        self.stack
            .iter()
            .filter_map(|entry| entry.layer.as_ref().map(|layer| (entry.key, layer)))
    }

    /// Works out the column `column`, at the cell `cell` of `noise`: its
    /// surface with its gradient, its slope and its kept values. Puts the
    /// value of each noise field it keeps in the first of `fields`, and its
    /// kept value in the second, and counts each kept value clamped in
    /// `clamped`.
    fn work_out(
        &self,
        noise: &mut Tile<'_, Jet2>,
        cell: [u32; 2],
        column: [i64; 2],
        (fields, kept_fields): (&mut [f64], &mut [i32]),
        clamped: &mut Clamped,
    ) -> (Jet2, f64, KeptColumn) {
        let surface = self.stack_until(noise, cell, self.stack.len(), column);
        self.finish(surface, noise, cell, column, (fields, kept_fields), clamped)
    }

    /// Works out the rest of the column `column`, at the cell `cell` of
    /// `noise`, from `surface`, the surface the stack leaves there: as
    /// [`work_out`](Self::work_out) says.
    fn finish(
        &self,
        mut surface: Jet2,
        noise: &mut Tile<'_, Jet2>,
        cell: [u32; 2],
        column: [i64; 2],
        (fields, kept_fields): (&mut [f64], &mut [i32]),
        clamped: &mut Clamped,
    ) -> (Jet2, f64, KeptColumn) {
        let weight = self.margin_weight(column);
        if let Some(weight) = weight {
            surface = surface + weight * (Jet2::constant(self.fill_height) - surface);
        }
        for (at, (value, key)) in fields.iter_mut().zip(&self.kept).enumerate() {
            let field = match key {
                KeptInput::Key(key) => noise.field(*key, cell),
                KeptInput::Cue { cue, reading } => noise.cue(*cue, *reading, cell),
            }
            .map_or(0.0, |jet| jet.value);
            *value = match weight {
                // A value map isn't blended.
                Some(weight) if at < self.kept_field_count => {
                    field + weight.value * (0.0 - field)
                }
                _ => field,
            };
        }
        let mut rounded = fixed::keep(surface.value, fixed::HEIGHT, &mut clamped.surface);
        if let Some(change) = &self.rivers {
            let [cx, cz] = change.gradient(column);
            surface.gradient = [surface.gradient[0] + cx, surface.gradient[1] + cz];
            rounded = rounded.saturating_add(change.at(column));
        }
        let [gx, gz] = surface.gradient;
        let slope = arctangent((gx * gx + gz * gz).sqrt()) * DEGREES;
        let kept = KeptColumn::dry(
            rounded,
            fixed::keep(slope, fixed::SLOPE, &mut clamped.slope),
        );
        for (at, (kept, value)) in kept_fields.iter_mut().zip(fields.iter()).enumerate() {
            let step = self.kept[at].step();
            *kept = if at < self.kept_field_count {
                fixed::keep(*value, step, &mut clamped.noise_fields)
            } else {
                // Painted-map readings fit within their fixed-point steps.
                fixed::steps(*value, step)
            };
        }
        (surface, slope, kept)
    }

    /// Returns the surface that the entries of the stack below the index
    /// `end` leave at the cell `cell` of `noise`, the column `column`, with
    /// its gradient, before the fill margin.
    fn stack_until(
        &self,
        noise: &mut Tile<'_, Jet2>,
        cell: [u32; 2],
        end: usize,
        column: [i64; 2],
    ) -> Jet2 {
        self.stack_through(noise, cell, end, column, false)
    }

    /// Returns the surface that the entries of the stack below the index
    /// `end` leave, as [`stack_until`](Self::stack_until) does, but with the
    /// gully filter of the last of them left out where `spare_last_gully`:
    /// the surface that filter reads.
    fn stack_through(
        &self,
        noise: &mut Tile<'_, Jet2>,
        cell: [u32; 2],
        end: usize,
        column: [i64; 2],
        spare_last_gully: bool,
    ) -> Jet2 {
        let mut surface = Jet2::constant(self.base_height);
        for (index, entry) in self.stack[..end].iter().enumerate() {
            if let Some(layer) = &entry.layer {
                surface = apply(layer, noise, cell, surface);
            }
            if let Some(power) = &entry.stream_power
                && let Some((grid, change)) = &power.change
            {
                surface = surface + change.at(grid, column);
            }
            if entry.gully.is_some() && !(spare_last_gully && index + 1 == end) {
                let at = GullyCell {
                    cell,
                    column,
                    below: surface,
                };
                surface = surface + self.gully_offsets(index, noise, &[at])[0];
            }
        }
        surface
    }

    /// Returns the index in the stack of the entry `key`.
    fn entry(&self, key: Uuid) -> Option<usize> {
        self.stack.iter().position(|entry| entry.key == key)
    }

    /// Returns the fill margin's weight at `column`, with its gradient, or
    /// none where the margin is 0.
    fn margin_weight(&self, column: [i64; 2]) -> Option<Jet2> {
        let margin = self.fill_margin;
        // A margin of 0 changes nothing, and the one checker refuses one
        // below 0 or not a number.
        let blends = margin > 0.0;
        if !blends {
            return None;
        }
        let along = |axis: usize| {
            let mut gradient = [0.0; 2];
            gradient[axis] = 1.0;
            let centre = Jet2 {
                value: column[axis] as f64 + 0.5,
                gradient,
            };
            let [from, to] = [self.rectangle[0][axis], self.rectangle[1][axis]];
            edge_blend(centre, from as f64, to as f64, margin)
        };
        let one = Jet2::constant(1.0);
        Some(one - (one - along(0)) * (one - along(1)))
    }
}

/// What takes each cell a grid's evaluation works out: its place, its
/// built-in kept values, its kept noise fields and its count of clamped
/// values.
pub(crate) type CellSink<'a> = dyn FnMut([u32; 2], KeptColumn, &[i32], Clamped) + 'a;

/// Returns the surface `layer` makes of `below`, the surface below it, at
/// the cell `cell` of `noise`, with its gradient.
fn apply(
    layer: &NoiseLayer,
    noise: &mut Tile<'_, Jet2>,
    cell: [u32; 2],
    below: Jet2,
) -> Jet2 {
    let mut inputs = |input: &Input| match input {
        // A noise field's or a value map's, and 0 for a key that names
        // neither.
        Input::Key(key) => noise.field(*key, cell).unwrap_or(Jet2::constant(0.0)),
        // A cue reading's, and 0 for a cue of no enabled cue map.
        Input::Cue(cue) => noise
            .cue(cue.cue, cue.reading, cell)
            .unwrap_or(Jet2::constant(0.0)),
        Input::BuiltIn(BuiltInInput::SurfaceBelow) => below,
        // The one checker refuses any other input here.
        _ => Jet2::constant(0.0),
    };
    let height = layer.height.value(&mut inputs);
    let opacity = layer.opacity.value(&mut inputs);
    match layer.blend {
        Blend::Add => below + opacity * height,
        Blend::Max => {
            let smoothness = layer.smoothness.value(&mut inputs);
            lerp(below, smooth_max(below, height, smoothness), opacity)
        }
        Blend::Min => {
            let smoothness = layer.smoothness.value(&mut inputs);
            lerp(below, smooth_min(below, height, smoothness), opacity)
        }
        Blend::Replace => lerp(below, height, opacity),
    }
}

/// Returns the keys that `layer`'s settings can follow as its blend uses
/// them, in the order they're first followed: its height's and opacity's,
/// and its smoothness's for a max or min blend. Some may name value maps
/// or nothing.
fn followed_by(layer: &NoiseLayer) -> Vec<Uuid> {
    let mut keys = Vec::new();
    let mut follow = |input: &Input| {
        if let Input::Key(key) = input
            && !keys.contains(key)
        {
            keys.push(*key);
        }
    };
    walk(&layer.height, &mut follow);
    walk(&layer.opacity, &mut follow);
    if matches!(layer.blend, Blend::Max | Blend::Min) {
        walk(&layer.smoothness, &mut follow);
    }
    keys
}

/// Returns lerp(`b`, `x`, `o`): b + o·(x − b).
fn lerp<J: Jet>(b: J, x: J, o: J) -> J {
    b + o * (x - b)
}

/// Returns the lesser of `a` and `b` by an explicit comparison: `b` where
/// they're equal.
fn least<J: Jet>(a: J, b: J) -> J {
    if a.value() < b.value() { a } else { b }
}

/// Returns sminₖ(`a`, `b`), Quilez's quadratic smooth minimum of
/// smoothness `k`: min(a, b) − k·w²/4, with w = max(k − |a − b|, 0) / k,
/// and min(a, b) where k is 0.
pub(crate) fn smooth_min<J: Jet>(a: J, b: J, k: J) -> J {
    let min = least(a, b);
    let smooth = k.value() > 0.0;
    if !smooth {
        return min;
    }
    let difference = a - b;
    let apart = match difference.value() < 0.0 {
        true => difference * -1.0,
        false => difference,
    };
    let gap = k - apart;
    // Where w is 0, the minimum less 0 is the minimum.
    let near = gap.value() > 0.0;
    if !near {
        return min;
    }
    let w = gap / k;
    min - k * w * w / 4.0
}

/// Returns smaxₖ(`a`, `b`) = −sminₖ(−a, −b).
pub(crate) fn smooth_max<J: Jet>(a: J, b: J, k: J) -> J {
    smooth_min(a * -1.0, b * -1.0, k) * -1.0
}

/// Returns f = 3t² − 2t³ for t = 1 − d/`margin` kept within 0..1, where d
/// is the distance from `centre` to the nearer of `from` and `to`.
fn edge_blend<J: Jet>(centre: J, from: f64, to: f64, margin: f64) -> J {
    let near = centre - from;
    let far = J::constant(to) - centre;
    let distance = match near.value() <= far.value() {
        true => near,
        false => far,
    };
    let t = J::constant(1.0) - distance / margin;
    let t = if t.value() < 0.0 {
        J::constant(0.0)
    } else if t.value() > 1.0 {
        J::constant(1.0)
    } else {
        t
    };
    t * t * (J::constant(3.0) - t * 2.0)
}
