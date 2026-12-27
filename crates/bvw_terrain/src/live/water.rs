//! Water between terrain updates
//!
//! This module keeps the last completed rivers and lakes pass so live columns
//! can show water while a new pass runs.

use std::sync::Arc;
use std::time::Duration;

use bevy::tasks::{Task, futures_lite::future::yield_now};

use bvw_terrain_core::Bound;
use bvw_terrain_core::TerrainSettings;
use bvw_terrain_core::column::{ColumnTile, KeptColumn, TILE_EDGE, fixed};
use bvw_terrain_core::cue_map::PaintedMaps;
use bvw_terrain_core::noise::ColumnBox;
use bvw_terrain_core::precompute::{
    RiversResult, Stage, rivers_sample_time, same_rivers_settings,
};
use bvw_terrain_core::rivers::{Bounds, SHIELD_VOXELS};
use bvw_terrain_core::settings::{StackEntryKind, WaterGuideKind, WaterKind};
use bvw_terrain_core::surface::{ColumnValues, Picture, Surface};

use super::{Answer, LiveColumns, power};
use crate::hints::HintBounds;

#[derive(Clone, Default)]
pub(super) struct WaterState {
    pub(super) finished: Option<RiversResult>,
    pub(super) stale: bool,
    pub(super) foreign: bool,
    pub(super) stream_power_changed: bool,
    stream_power_steps: Arc<[uuid::Uuid]>,
}

impl WaterState {
    pub(super) fn installed(
        result: RiversResult,
        settings: &TerrainSettings,
        foreign: bool,
        stale: bool,
    ) -> Self {
        let stream_power_steps = settings.stack.iter().filter_map(|entry| {
            (entry.enabled && matches!(&entry.kind, StackEntryKind::ErosionStep(step) if step.stream_power.enabled))
                .then_some(entry.key)
        }).collect();
        Self {
            finished: Some(result),
            stale,
            foreign,
            stream_power_changed: false,
            stream_power_steps,
        }
    }

    pub(super) fn reads_stream_power(&self, step: &uuid::Uuid) -> bool {
        self.stream_power_steps.contains(step)
    }

    pub(super) fn same_as(&self, other: &Self) -> bool {
        match (&self.finished, &other.finished) {
            (Some(old), Some(new)) => {
                self.stale == other.stale
                    && self.foreign == other.foreign
                    && old.same_snapshot(new)
            }
            (None, None) => true,
            _ => false,
        }
    }

    pub(super) fn retains_ground(&self) -> bool {
        !self.stale
            && self
                .finished
                .as_ref()
                .is_some_and(|result| result.stored_ground_bounds().is_some())
    }

    pub(super) fn for_settings(
        &self,
        before: &TerrainSettings,
        after: &TerrainSettings,
        painted: &super::painting::Painted,
    ) -> Self {
        if self.stale || !same_rivers_settings(before, after) {
            return self.for_painting(after, painted);
        }
        self.clone()
    }

    pub(super) fn for_painting(
        &self,
        settings: &TerrainSettings,
        painted: &super::painting::Painted,
    ) -> Self {
        let mut next = self.clone();
        next.stale = self.foreign
            || self.stream_power_changed
            || self
                .finished
                .as_ref()
                .is_none_or(|result| !result.matches_preview(settings, &painted.cells()));
        next
    }

    pub(super) fn stream_power_landed(&mut self) {
        self.stream_power_changed = true;
        self.stale = true;
    }

    pub(super) fn surface(
        &self,
        settings: &TerrainSettings,
        maps: &PaintedMaps,
        changes: &power::Changes,
    ) -> Surface {
        let mut surface = power::surface(settings, maps, changes);
        if settings.water.enabled
            && let Some(result) = &self.finished
        {
            surface.set_rivers_change(result.change());
        }
        surface
    }

    pub(super) fn preview(&self, settings: &TerrainSettings) -> Option<Preview> {
        settings.water.enabled.then(|| Preview {
            last: self.finished.clone(),
            stale: self.stale || self.finished.is_none(),
            sea: fixed::steps(settings.sea_level, fixed::HEIGHT),
        })
    }
}

/// The water a snapshot of live columns shows under its settings.
pub(super) struct Preview {
    last: Option<RiversResult>,
    stale: bool,
    sea: i32,
}

impl Preview {
    pub(super) fn column(&self, column: [i64; 2], kept: &mut KeptColumn) {
        let previous = self.last.as_ref().and_then(|last| {
            let surface = last.finished_surface(column)?;
            if !self.stale
                && let Some((surface, slope)) = last.stored_ground(column)
            {
                kept.surface = surface;
                kept.slope = slope;
            }
            last.apply(column, kept);
            Some((surface, last.sea_level()?))
        });
        if !self.stale && previous.is_some() {
            return;
        }
        if previous == Some((kept.surface, self.sea)) {
            return;
        }

        let shield = fixed::steps(f64::from(SHIELD_VOXELS), fixed::HEIGHT);
        let bottom = kept.surface.saturating_sub(shield);
        if kept.surface < self.sea {
            kept.distance_to_water = 0;
            kept.nearest_water = Some(WaterKind::Sea);
            kept.water_level = Some(self.sea);
            kept.cave_shield = Some([bottom, self.sea.saturating_add(shield)]);
        } else if let Some(level) = kept.own_water_level() {
            // Keep the last river or lake at its world height. A raised
            // bed can displace it, but must never lift it onto a hillside.
            let was_sea = kept.nearest_water == Some(WaterKind::Sea);
            if was_sea || kept.surface >= level {
                // A zero distance would still place a highest water voxel.
                kept.distance_to_water = fixed::DISTANCE_TO_WATER_PER_VOXEL;
                if was_sea {
                    kept.water_level = Some(self.sea);
                }
                kept.cave_shield = None;
            } else if let Some([low, high]) = kept.cave_shield {
                // A lower bed needs protection down to its new floor.
                kept.cave_shield = Some([low.min(bottom), high]);
            }
        }
    }

    fn column_to_read(&self, surface: &Surface, sample: [i64; 2], level: u8) -> [i64; 2] {
        let cell = sample.map(|axis| axis >> level);
        let corner = cell.map(|axis| axis << level);
        let river = self
            .last
            .as_ref()
            .and_then(|last| last.river_column(level, cell));
        river.filter(|at| surface.contains(*at)).unwrap_or_else(|| {
            if surface.contains(corner) {
                corner
            } else {
                sample
            }
        })
    }

    pub(super) fn column_at(
        &self,
        surface: &Surface,
        sample: [i64; 2],
        level: u8,
    ) -> Option<ColumnValues> {
        let at = self.column_to_read(surface, sample, level);
        let mut values =
            surface.column([i32::try_from(at[0]).ok()?, i32::try_from(at[1]).ok()?])?;
        self.column(at, &mut values.kept);
        let corner = sample.map(|axis| (axis >> level) << level);
        values.kept.river_offset = [0, 1].map(|axis| (at[axis] - corner[axis]) as i32);
        Some(values)
    }

    pub(super) fn fill(&self, surface: &Surface, tile: &mut ColumnTile) {
        let level = tile.level();
        let origin = tile.cell_column([0, 0]);
        for j in 0..TILE_EDGE {
            for i in 0..TILE_EDGE {
                let cell = [i, j];
                let column = tile.cell_column(cell);
                if surface.contains(column)
                    && column.into_iter().all(|v| i32::try_from(v).is_ok())
                {
                    self.column(column, tile.kept_mut(cell));
                }
            }
        }
        let Some(last) = &self.last else {
            return;
        };
        let least = origin.map(|axis| axis >> level);
        let most = least.map(|axis| axis + i64::from(TILE_EDGE) - 1);
        for (cell, river) in last.river_cells_within(level, least, most) {
            let cell = [0, 1].map(|axis| (cell[axis] - least[axis]) as u32);
            let corner = tile.cell_column(cell);
            if !surface.contains(corner) {
                continue;
            }
            if let Some(mut values) = surface.column(river.map(|axis| axis as i32)) {
                self.column(river, &mut values.kept);
                values.kept.river_offset =
                    [0, 1].map(|axis| (river[axis] - corner[axis]) as i32);
                // The tile already counted the minimum corner's clamps.
                tile.set(cell, values.kept, &values.kept_fields, Default::default());
            }
        }
    }

    pub(super) fn has_change(&self) -> bool {
        self.last.is_some()
    }

    pub(super) fn stored_ground_bounds(&self) -> Option<Bound> {
        if self.stale {
            return None;
        }
        self.last.as_ref()?.stored_ground_bounds()
    }

    pub(super) fn pass_bounds(&self, footprint: ColumnBox) -> Option<Bounds> {
        self.last.as_ref()?.bounds(
            footprint.least.map(i64::from),
            footprint.most.map(i64::from),
        )
    }

    pub(super) fn finished_bounds(&self) -> Option<Bounds> {
        if self.stale {
            return None;
        }
        let last = self.last.as_ref()?;
        let [least, end] = last.rectangle();
        last.bounds(least, end.map(|axis| axis - 1))
    }

    pub(super) fn base_top(
        &self,
        materials: &bvw_terrain_core::materials::Materials,
        bound: &bvw_terrain_core::surface::KeptBound,
        pass: Option<Bounds>,
    ) -> f64 {
        let lowest = bound.surface.kept_surface.least;
        let inputs = if let (false, Some(pass)) = (self.stale, pass) {
            pass
        } else {
            let sea = f64::from(self.sea) * fixed::HEIGHT;
            let cap = fixed::distance_to_water(fixed::BEYOND_THE_CAP);
            let top = retained_water_top(pass)
                .filter(|level| *level > sea)
                .unwrap_or(sea);
            Bounds {
                change: Bound::exactly(0.0),
                water_levels: None,
                any_dry: true,
                fresh_depth: None,
                water_depth: Bound {
                    least: 0.0,
                    most: if top > lowest { top - lowest } else { 0.0 },
                },
                distance_to_water: Bound {
                    least: 0.0,
                    most: cap,
                },
                height_above_water: Some(Bound {
                    least: f64::NEG_INFINITY,
                    most: f64::INFINITY,
                }),
                flow: Bound {
                    least: 0.0,
                    most: pass.map_or(0.0, |p| p.flow.most),
                },
            }
        };
        // Its highest voxel can replace a solid voxel just below the ground.
        let top = materials.base_top_over_water(bound, &inputs);
        let below_water = lowest - 1.0;
        if (self.stale || inputs.water_levels.is_some()) && below_water < top {
            below_water
        } else {
            top
        }
    }

    /// Bound the last water levels and the provisional sea. Any column
    /// may have dried out since the last pass.
    pub(super) fn hint_bounds(
        &self,
        bounds: &mut HintBounds,
        surface: Bound,
        pass: Option<Bounds>,
    ) {
        if !self.stale
            && let Some(pass) = pass
        {
            bounds.highest_water_top =
                pass.water_levels.map(|water| water.most.ceil() as i32);
            if !pass.any_dry {
                bounds.lowest_water_top =
                    pass.water_levels.map(|water| water.least.floor() as i32);
            }
            return;
        }
        let sea = f64::from(self.sea) * fixed::HEIGHT;
        let fresh = retained_water_top(pass).map(|level| level.ceil() as i32);
        let provisional =
            (surface.least.is_nan() || surface.least < sea).then(|| sea.ceil() as i32);
        bounds.highest_water_top = fresh.max(provisional);
    }
}

/// Only rivers and lakes retain their level. In a box containing both
/// fresh water and sea the maximum of all old levels is a safe upper bound.
fn retained_water_top(pass: Option<Bounds>) -> Option<f64> {
    let pass = pass?;
    pass.fresh_depth?;
    Some(pass.water_levels?.most)
}

/// The terrain columns that live lookups can reach.
pub(super) fn rectangle_columns(settings: &TerrainSettings) -> [[i64; 2]; 2] {
    let rectangle = &settings.rectangle;
    let within = |v: i64| v.clamp(i64::from(i32::MIN), i64::from(i32::MAX));
    [
        [rectangle.from.x, rectangle.from.z].map(within),
        [rectangle.to.x, rectangle.to.z].map(within),
    ]
}

/// Level-0 chunk columns whose voxels can differ after a pass lands. The
/// new pass sampled the surface currently under the stale water, so this
/// compares the two readings without evaluating the stack again.
fn landed_changes(previous: &Preview, next: &RiversResult) -> Vec<[[i64; 2]; 2]> {
    let edge = crate::hints::chunk_column_size(0);
    let [first, end] = next.rectangle();
    let before = previous.last.as_ref().map(RiversResult::change);
    let after = next.change();
    let differs = |at| {
        let old_change = before.as_ref().map_or(0, |before| before.at(at));
        let old_gradient = before
            .as_ref()
            .map_or([0.0; 2], |before| before.gradient(at));
        if old_change != after.at(at) || old_gradient != after.gradient(at) {
            return true;
        }
        let Some(surface) = next.finished_surface(at) else {
            return false;
        };
        let mut shown = KeptColumn::dry(surface, 0);
        let mut finished = shown;
        next.apply(at, &mut finished);
        // Even when the provisional sea covers it, a former river can
        // still be the column selected for a coarse cell.
        let mut prior = shown;
        if let Some(last) = &previous.last {
            last.apply(at, &mut prior);
        }
        let river = |column: KeptColumn| {
            (column.nearest_water == Some(WaterKind::River)
                && column.own_water_level().is_some())
            .then_some(column.flow)
        };
        previous.column(at, &mut shown);
        shown != finished || river(prior) != river(finished)
    };
    let mut dirty: Vec<[[i64; 2]; 2]> = Vec::new();
    let mut previous_row = 0..0;
    for z in (first[1].div_euclid(edge) * edge..end[1]).step_by(edge as usize) {
        let row_start = dirty.len();
        for x in (first[0].div_euclid(edge) * edge..end[0]).step_by(edge as usize) {
            let from = [x, z];
            let past = from.map(|axis| axis + edge);
            let clipped_from = [0, 1].map(|axis| from[axis].max(first[axis]));
            let clipped_past = [0, 1].map(|axis| past[axis].min(end[axis]));
            if (clipped_from[1]..clipped_past[1])
                .any(|z| (clipped_from[0]..clipped_past[0]).any(|x| differs([x, z])))
            {
                match dirty
                    .last_mut()
                    .filter(|last| last[0][1] == z && last[1][0] == x)
                {
                    Some(last) => last[1][0] = past[0],
                    None => dirty.push([from, past]),
                }
            }
        }
        let row = row_start..dirty.len();
        let same = previous_row.len() == row.len()
            && dirty[previous_row.clone()]
                .iter()
                .zip(&dirty[row.clone()])
                .all(|(a, b)| a[0][0] == b[0][0] && a[1][0] == b[1][0]);
        if same {
            for area in &mut dirty[previous_row.clone()] {
                area[1][1] += edge;
            }
            dirty.truncate(row_start);
        } else {
            previous_row = row;
        }
    }
    dirty
}

/// Ground and water read from the same live column snapshot.
#[derive(Clone, Debug)]
pub struct WaterSurfacePicture {
    /// The ground heights, in voxels.
    pub ground: Picture,
    /// The depth above each ground sample, zero where the sample is dry.
    pub water_depth: Vec<f64>,
}

static SAMPLE_TIME: crate::once::Once<Duration> = crate::once::Once::new();

/// The time of the rivers and lakes pass, measured or estimated before it runs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WaterCost {
    /// The duration of the pass.
    pub time: Duration,
    /// Whether the duration was extrapolated from a central sample.
    pub estimated: bool,
}

impl super::queries::ColumnSnapshot {
    fn water_column(&self, sample: [i64; 2], level: u8) -> Option<KeptColumn> {
        let width = 1_i64 << level;
        let surface = &self.surface;
        match &self.water {
            Some(water) => {
                let corner = sample.map(|axis| axis.div_euclid(width) * width);
                self.overlay
                    .as_ref()
                    .and_then(|stored| {
                        let source = stored.stored.source.as_ref()?;
                        if surface.contains(corner) {
                            source.column_at(level, corner, |key| stored.current(key))
                        } else {
                            let at = water.column_to_read(surface, sample, level);
                            source.column_at(0, at, |key| stored.current(key))
                        }
                    })
                    .or_else(|| {
                        water
                            .column_at(surface, sample, level)
                            .map(|values| values.kept)
                    })
            }
            None => {
                let at = [
                    i32::try_from(sample[0]).ok()?,
                    i32::try_from(sample[1]).ok()?,
                ];
                surface.column(at).map(|values| values.kept)
            }
        }
    }
}

impl<I: Copy + Send + Sync + 'static> LiveColumns<I> {
    pub(super) fn swap_water(
        &self,
        held: &mut super::Held<I>,
        water: WaterState,
        overlay: Option<std::sync::Arc<super::stored::Overlay>>,
    ) -> Result<super::Invalidated, Vec<crate::refusal::TerrainRefusal>> {
        use bevy::math::IVec3;
        use bevy_voxel_world::prelude::VoxelRange;
        use std::sync::{Arc, RwLock};

        if held.water.same_as(&water) {
            held.put(overlay);
            return Ok(super::Invalidated::Nothing);
        }
        let within = |v: i64| v.clamp(i64::from(i32::MIN), i64::from(i32::MAX));
        let changed = match (
            overlay.is_none(),
            held.water.preview(&held.settings),
            &water.finished,
        ) {
            (true, Some(previous), Some(next)) if !water.stale => {
                landed_changes(&previous, next)
            }
            _ => vec![rectangle_columns(&held.settings)],
        };
        let slot = Arc::new(RwLock::new(overlay));
        let state = super::state(
            &held.settings,
            &held.indexes,
            &self.costs,
            &held.painted,
            (&held.changes, &water),
            &slot,
            &held.dropper,
        )?;
        state.carry_from(&self.shared.state(), &changed);
        self.shared.replace_within(
            state,
            changed.iter().map(|bounds| {
                let [first, end] =
                    bounds.map(|corner| corner.map(|axis| within(axis) as i32));
                VoxelRange::new(
                    IVec3::new(first[0], i32::MIN, first[1]),
                    IVec3::new(end[0], i32::MAX, end[1]),
                )
            }),
        );
        held.slot = slot;
        held.water_revision += 1;
        let old = std::mem::replace(&mut held.water, water);
        held.dropper.drop_later(Some(old));
        Ok(if changed.is_empty() {
            super::Invalidated::Nothing
        } else {
            super::Invalidated::Columns
        })
    }

    /// Whether terrain water is enabled in the held settings.
    pub fn water_enabled(&self) -> bool {
        self.held().settings.water.enabled
    }

    /// Returns the revision of the water the live columns show.
    pub fn water_revision(&self) -> u64 {
        self.held().water_revision
    }

    /// Samples ground and terrain water on a regular grid, clipping edge
    /// samples to the terrain rectangle. Water uses the coarsest LOD that
    /// fits the distance between samples.
    pub fn water_surface_picture(
        &self,
        first: [i64; 2],
        spacing: u32,
        size: [u32; 2],
    ) -> Task<Answer<WaterSurfacePicture>> {
        let snapshot = self.snapshot_columns();
        let rectangle = [
            [
                snapshot.settings.rectangle.from.x,
                snapshot.settings.rectangle.from.z,
            ],
            [
                snapshot.settings.rectangle.to.x,
                snapshot.settings.rectangle.to.z,
            ],
        ];
        let level = spacing
            .max(1)
            .ilog2()
            .min(u32::from(bvw_terrain_core::precompute::TOP_LEVEL))
            as u8;
        super::queries::pool().spawn(async move {
            let capacity = size[0] as usize * size[1] as usize;
            let mut values = Vec::with_capacity(capacity);
            let mut water_depth = Vec::with_capacity(capacity);
            let mut range = Bound {
                least: f64::INFINITY,
                most: f64::NEG_INFINITY,
            };
            for z in 0..size[1] {
                for x in 0..size[0] {
                    let pixel = [x, z];
                    let sample = [0, 1].map(|axis| {
                        first[axis]
                            .saturating_add(
                                i64::from(pixel[axis]).saturating_mul(i64::from(spacing)),
                            )
                            .clamp(rectangle[0][axis], rectangle[1][axis] - 1)
                    });
                    let kept = snapshot.water_column(sample, level);
                    let ground = kept.map_or(f64::NAN, |kept| kept.surface());
                    if ground.is_finite() {
                        range = range.hull(Bound::exactly(ground));
                    }
                    values.push(ground);
                    water_depth.push(kept.map_or(0.0, |kept| kept.water_depth()));
                }
                yield_now().await;
            }
            Answer {
                count: snapshot.count,
                value: WaterSurfacePicture {
                    ground: Picture {
                        size,
                        values,
                        range,
                    },
                    water_depth,
                },
            }
        })
    }

    /// Reads the higher of the ground and the water surface at each
    /// requested level-0 column. Positions outside the terrain rectangle
    /// have no top. The answer keeps the order of the requested columns.
    pub fn water_surface_tops(
        &self,
        columns: Vec<[i64; 2]>,
    ) -> Task<Answer<Vec<Option<f64>>>> {
        let snapshot = self.snapshot_columns();
        super::queries::pool().spawn(async move {
            let mut value = Vec::with_capacity(columns.len());
            for group in columns.chunks(64) {
                for &column in group {
                    let top = snapshot
                        .surface
                        .contains(column)
                        .then(|| snapshot.water_column(column, 0))
                        .flatten()
                        .map(|column| column.surface() + column.water_depth());
                    value.push(top);
                }
                yield_now().await;
            }
            Answer {
                count: snapshot.count,
                value,
            }
        })
    }

    /// Asks for the lowest ground along the outline of a lake guide, after the
    /// fill margin and before any water guide carves. The answer uses the
    /// settings and erosion results held when the query was made. It is
    /// absent for a missing guide or an outline that samples no ground.
    pub fn lake_guide_default_level(&self, key: uuid::Uuid) -> Task<Answer<Option<f64>>> {
        let held = self.held();
        let count = held.count;
        let sample = held.settings.water_guides.iter().find_map(|guide| {
            let WaterGuideKind::Lake { outline, .. } = &guide.kind else {
                return None;
            };
            (guide.key == key).then(|| {
                let mut settings = held.settings.clone();
                settings.soil_layers.clear();
                settings.material_rules.clear();
                settings.cave_carvers.clear();
                let surface = power::surface(
                    &settings,
                    &held.painted.maps(&settings),
                    &held.changes,
                );
                (outline.clone(), surface)
            })
        });
        super::queries::pool().spawn(async move {
            let value = match sample {
                Some((outline, surface)) => {
                    bvw_terrain_core::rivers::guide::default_level_for_surface(
                        &outline, &surface, yield_now,
                    )
                    .await
                }
                None => None,
            };
            Answer { count, value }
        })
    }

    /// Asks for the latest time of the rivers and lakes pass. Before the
    /// first run, the query times a central sample once on the compute pool.
    pub fn water_cost(&self) -> Option<bevy::tasks::Task<Answer<WaterCost>>> {
        let held = self.held();
        let settings = &held.settings;
        if !settings.water.enabled {
            return None;
        }
        let count = held.count;
        let measured = held
            .stage_times
            .get(&Stage::RiversAndLakes)
            .map(|timing| timing.time.time);
        let estimate = measured.is_none().then(|| {
            (
                settings.clone(),
                power::surface(settings, &held.painted.maps(settings), &held.changes),
            )
        });
        Some(super::queries::pool().spawn(async move {
            let value = match (measured, estimate) {
                (Some(time), _) => WaterCost {
                    time,
                    estimated: false,
                },
                (_, Some((settings, surface))) => {
                    let sample = SAMPLE_TIME
                        .get(|| rivers_sample_time(&settings, &surface))
                        .await;
                    let (_, columns) = super::queries::estimated_columns(&settings);
                    let seconds = sample.as_secs_f64() * columns as f64 / 65_536.0;
                    WaterCost {
                        time: Duration::try_from_secs_f64(seconds)
                            .unwrap_or(Duration::MAX),
                        estimated: true,
                    }
                }
                (None, None) => unreachable!("an estimate is requested before a run"),
            };
            Answer { count, value }
        }))
    }
}
