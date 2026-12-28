//! Live stream power
//!
//! This module keeps the last stream power result for each erosion step,
//! keyed by the step ID. Live and precomputed columns read the same height
//! changes. A step contributes zero until its first result arrives.
//!
//! A result stays on its original grid until the next run supplies a
//! replacement. Disabling the step keeps the result for use when the step is
//! enabled again. The worker that computes or loads the result builds its
//! pyramid of hulls off the main thread.
//!
//! On the same grid, only nodes whose rounded change differs invalidate
//! columns. A change of grid invalidates both footprints. Both cases include
//! two extra nodes for Catmull-Rom interpolation and the reach of the gully
//! filter at every height.

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use bevy::math::IVec3;
use bevy_voxel_world::prelude::VoxelRange;
use bvw_terrain_core::TerrainSettings;
use bvw_terrain_core::cue_map::PaintedMaps;
use bvw_terrain_core::precompute::{PrecomputedTerrain, Stage, gully_invalidation_reach};
use bvw_terrain_core::settings::StackEntryKind;
use bvw_terrain_core::stream_power::{Change, NodeGrid};
use bvw_terrain_core::surface::Surface;
use uuid::Uuid;

use super::run::StageTiming;
use super::{Answer, Invalidated, LiveColumns, state};
use crate::refusal::TerrainRefusal;

/// The change of each erosion step's stream power the handle holds, by the
/// step's key.
pub(super) type Changes = BTreeMap<Uuid, (NodeGrid, Arc<Change>)>;

/// Returns the surface of `settings` over the cells of the value maps
/// `maps`, with each enabled erosion step's held change read on its
/// original grid in place of 0.
pub(super) fn surface(
    settings: &TerrainSettings,
    maps: &PaintedMaps,
    changes: &Changes,
) -> Surface {
    let mut surface = Surface::with_painted_maps(settings, maps);
    for (step, (grid, change)) in changes {
        surface.set_stream_power_on_grid(*step, *grid, Arc::clone(change));
    }
    surface
}

/// Estimated single-thread cost in nanoseconds per node per step.
pub const STREAM_POWER_NANOS: f64 = 131.0;

/// An erosion step's stream power's cost: its time over its count of nodes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StreamPowerCost {
    /// The time it took in the last run that worked it out, over the nodes
    /// of that run's grid.
    Ran {
        /// How long the stage took.
        time: Duration,
        /// How many nodes its grid held.
        nodes: u64,
    },
    /// The initial single-thread estimate uses the grid size and step count.
    Estimated {
        /// What it's estimated to take.
        time: Duration,
        /// How many nodes its grid holds.
        nodes: u64,
    },
}

/// Returns the estimate of the time stream power takes over its grid's
/// nodes, in seconds: its nodes times its steps times
/// [`STREAM_POWER_NANOS`].
fn estimated(settings: &TerrainSettings, step: Uuid) -> Option<(f64, u64)> {
    let grid = grid_of(settings, step)?;
    let steps = settings.stack.iter().find_map(|entry| match &entry.kind {
        StackEntryKind::ErosionStep(erosion) if entry.key == step => {
            Some(erosion.stream_power.steps)
        }
        _ => None,
    })?;
    let nodes = grid.len() as u64;
    Some((
        nodes as f64 * steps as f64 * STREAM_POWER_NANOS / 1e9,
        nodes,
    ))
}

/// Returns the estimate of every enabled stream power of `settings`
/// without a whole time in `whole`, in seconds, added up.
pub(super) fn estimated_without(
    settings: &TerrainSettings,
    whole: &[(Stage, Duration)],
) -> f64 {
    settings
        .stack
        .iter()
        .filter(|entry| {
            let stage = Stage::StreamPower(entry.key);
            !whole.iter().any(|(has, _)| *has == stage)
        })
        .filter_map(|entry| estimated(settings, entry.key))
        .map(|(seconds, _)| seconds)
        .sum()
}

/// Returns the grid of the erosion step `step`'s stream power in
/// `settings`, if it's an enabled erosion step with stream power on.
pub(super) fn grid_of(settings: &TerrainSettings, step: Uuid) -> Option<NodeGrid> {
    settings.stack.iter().find_map(|entry| match &entry.kind {
        StackEntryKind::ErosionStep(erosion)
            if entry.key == step && entry.enabled && erosion.stream_power.enabled =>
        {
            Some(NodeGrid::new(
                &settings.rectangle,
                erosion.stream_power.node_spacing,
            ))
        }
        _ => None,
    })
}

/// Whether a step is still an erosion step, even if it's disabled.
pub(super) fn has_step(settings: &TerrainSettings, step: Uuid) -> bool {
    settings.stack.iter().any(|entry| {
        entry.key == step && matches!(entry.kind, StackEntryKind::ErosionStep(_))
    })
}

/// Whether stored columns carry a result from a removed erosion step.
pub(super) fn has_absent_steps(
    result: &PrecomputedTerrain,
    settings: &TerrainSettings,
) -> bool {
    result.kept_results().iter().any(|kept| {
        matches!(Stage::named(kept.name()), Some(Stage::StreamPower(step)) if !has_step(settings, step))
    })
}

/// Returns the changes in `result` for erosion steps still in the stack.
pub(super) fn kept_changes(
    result: &PrecomputedTerrain,
    settings: &TerrainSettings,
) -> Changes {
    result
        .kept_results()
        .iter()
        .filter_map(|kept| kept.stream_power_on_grid())
        .filter(|(step, _, _)| has_step(settings, *step))
        .map(|(step, grid, change)| (step, (grid, change)))
        .collect()
}

impl<I: Copy + Send + Sync + 'static> LiveColumns<I> {
    /// Returns the stream power cost and node count for an enabled erosion step.
    ///
    /// Until the stage runs, the estimate scales with the number of nodes
    /// and steps. The estimate assumes one thread. Returns `None` if the
    /// settings disable the step or its stream power.
    pub fn stream_power_cost(&self, step: Uuid) -> Option<Answer<StreamPowerCost>> {
        let held = self.held();
        grid_of(&held.settings, step)?;
        let timing = held.stage_times.get(&Stage::StreamPower(step));
        let value = match timing {
            Some(StageTiming {
                time,
                nodes: Some(nodes),
            }) => StreamPowerCost::Ran {
                time: time.time,
                nodes: *nodes,
            },
            _ => {
                let (seconds, nodes) = estimated(&held.settings, step)?;
                StreamPowerCost::Estimated {
                    time: Duration::try_from_secs_f64(seconds).unwrap_or(Duration::MAX),
                    nodes,
                }
            }
        };
        Some(Answer {
            count: held.count,
            value,
        })
    }

    /// Returns the revision of the stream power changes the surface reads.
    /// Panel pictures and spreads can follow swaps even when no stage ran,
    /// such as when a saved terrain is opened.
    pub fn stream_power_revision(&self) -> u64 {
        self.held().stream_power_revision
    }

    /// Takes the stream power results `result` holds as its kept results,
    /// each as the change live columns read for its erosion step from now
    /// on, as [`take_landed`](Self::take_landed) takes one that landed, and
    /// invalidates the columns whose readings they change: for a file whose
    /// precomputed columns are stale or missing, but whose kept results
    /// show its erosion at once. [`take_stored`](Self::take_stored) takes
    /// them too.
    pub fn take_kept(
        &self,
        result: &PrecomputedTerrain,
    ) -> Result<Invalidated, Vec<TerrainRefusal>> {
        let mut held = self.held();
        let overlay = held.overlay();
        let changes = kept_changes(result, &held.settings);
        self.swap_changes(&mut held, changes, overlay)
    }

    /// Takes the stream power change `change` of the erosion step `step` as
    /// the one live columns read from now on, and invalidates the columns
    /// whose readings it changes. The change it replaces is dropped off the
    /// calling thread.
    #[cfg(test)]
    pub(crate) fn take_change(
        &self,
        step: Uuid,
        change: Arc<Change>,
    ) -> Result<Invalidated, Vec<TerrainRefusal>> {
        let mut held = self.held();
        let Some(grid) = grid_of(&held.settings, step) else {
            return Ok(Invalidated::Nothing);
        };
        let overlay = held.overlay();
        self.swap_changes(&mut held, Changes::from([(step, (grid, change))]), overlay)
    }

    /// Replaces the held changes of the same steps and invalidates the
    /// columns that read a different change.
    pub(super) fn swap_changes(
        &self,
        held: &mut super::Held<I>,
        new: Changes,
        overlay: Option<Arc<super::stored::Overlay>>,
    ) -> Result<Invalidated, Vec<TerrainRefusal>> {
        if new.is_empty() {
            held.put(overlay);
            return Ok(Invalidated::Nothing);
        }
        let settings = &held.settings;
        let mut columns = changed_columns(settings, &held.changes, &new);
        if columns.is_empty() {
            for (step, change) in new {
                let previous = held.changes.insert(step, change);
                held.dropper.drop_later(previous);
            }
            held.put(overlay);
            return Ok(Invalidated::Nothing);
        }
        let mut taken = held.changes.clone();
        taken.extend(new);
        let mut water = held.water.clone();
        water.stream_power_landed();
        if held.water.retains_ground() {
            columns.push(super::water::rectangle_columns(settings));
        }
        let slot = Arc::new(RwLock::new(overlay));
        let state = state(
            settings,
            &held.indexes,
            &self.costs,
            &held.painted,
            (&taken, &water),
            &slot,
            &held.dropper,
        )?;
        state.carry_from(&self.shared.state(), &columns);
        let ranges = columns.into_iter().map(|bounds| {
            let [first, end] = bounds.map(|corner| corner.map(|along| along as i32));
            VoxelRange::new(
                IVec3::new(first[0], i32::MIN, first[1]),
                IVec3::new(end[0], i32::MAX, end[1]),
            )
        });
        self.shared.replace_within(state, ranges);
        held.slot = slot;
        held.water = water;
        held.stream_power_revision += 1;
        held.dropper
            .drop_later(Some(std::mem::replace(&mut held.changes, taken)));
        Ok(Invalidated::Columns)
    }
}

/// Column footprints changed by replacing these erosion steps' results.
pub(super) fn changed_columns(
    settings: &TerrainSettings,
    old: &Changes,
    new: &Changes,
) -> Vec<[[i64; 2]; 2]> {
    let mut columns = Vec::new();
    for (step, (grid, change)) in new {
        if grid_of(settings, *step).is_none() {
            continue;
        }
        let old = old.get(step);
        let mut add = |grid, nodes| {
            if let Some(nodes) = nodes
                && let Some(bounds) = grown(columns_reading(grid, nodes), settings)
            {
                columns.push(bounds);
            }
        };
        match old {
            Some((before, prior)) if grid == before => {
                if !Arc::ptr_eq(change, prior) {
                    add(*grid, change.differing(Some(prior)));
                }
            }
            Some((before, prior)) => {
                add(*before, prior.differing(None));
                add(*grid, change.differing(None));
            }
            None => add(*grid, change.differing(None)),
        }
    }
    columns
}

/// Returns the footprint of changed nodes, including columns past a grid
/// edge where the Catmull-Rom reads that edge's node.
fn columns_reading(grid: NodeGrid, nodes: [[usize; 2]; 2]) -> [[i64; 2]; 2] {
    let mut columns = grid.columns_reading(nodes);
    for (axis, count) in grid.counts().into_iter().enumerate() {
        if nodes[0][axis] == 0 {
            columns[0][axis] = i64::MIN;
        }
        if nodes[1][axis] == count - 1 {
            columns[1][axis] = i64::MAX;
        }
    }
    columns
}

/// Returns `columns`, from the least column to the most, excluded, grown by
/// the gully filters' reach on every side, within the rectangle of
/// `settings`, or none where none lies within it.
fn grown(
    [least, most]: [[i64; 2]; 2],
    settings: &TerrainSettings,
) -> Option<[[i64; 2]; 2]> {
    let reach = gully_invalidation_reach(settings);
    let rectangle = &settings.rectangle;
    let [from, to] = [
        [rectangle.from.x, rectangle.from.z],
        [rectangle.to.x, rectangle.to.z],
    ];
    let within = |axis: usize, column: i64| {
        column
            .clamp(from[axis], to[axis])
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX))
    };
    let columns = [
        [0, 1].map(|axis| within(axis, least[axis].saturating_sub(reach))),
        [0, 1].map(|axis| within(axis, most[axis].saturating_add(reach))),
    ];
    (0..2)
        .all(|axis| columns[0][axis] < columns[1][axis])
        .then_some(columns)
}
