//! Installing precomputed results
//!
//! This module updates live columns as each stage of the terrain precompute
//! finishes. [`LiveColumns::take_landed`] accepts a new result and its
//! timing. [`LiveColumns::take_stored`] restores a complete result when
//! opening a file or undoing an edit.
//!
//! Both calls report what the swap invalidates. A separate thread drops the
//! previous result.

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use bevy::math::IVec3;
use bevy_voxel_world::prelude::VoxelRange;
use bvw_terrain_core::precompute::{
    Landed, PrecomputedTerrain, Stage, StageResult, StageTime,
};

use super::power;
use super::stored::{Overlay, Stored};
use super::water::WaterState;
use super::{LiveColumns, state};
use crate::refusal::TerrainRefusal;

/// A stage's measured time and, for stream power, the node count it timed.
pub(super) struct StageTiming {
    pub(super) time: StageTime,
    pub(super) nodes: Option<u64>,
}

/// What taking a result invalidated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Invalidated {
    /// Nothing: the replacement keeps the columns' values.
    Nothing,
    /// Every voxel, which resets light. This can happen when stored columns
    /// another release made or fresh columns without a reusable water pass
    /// replace live columns or give way to them.
    Everything,
    /// The columns reached by a replaced pass result, at every height.
    /// Stream power includes the reach of interpolation and the gully filter.
    /// A rivers and lakes result covers changes to the surface or water.
    Columns,
}

impl<I: Copy + Send + Sync + 'static> LiveColumns<I> {
    /// Takes `result` as its stored columns, in place of any it held, and
    /// reads them from now on wherever they're current for the settings it
    /// holds: see the crate's § Live columns and stored columns.
    ///
    /// Taking stored columns this release made can invalidate the columns
    /// reached by their stream power or rivers and lakes results, at every
    /// height. Tiles and hint slots outside those columns stand. When
    /// stored columns from another release or fresh columns without a
    /// reusable water pass replace live columns or give way to them,
    /// every voxel is invalidated. A result carrying stream power for a
    /// removed step is obsolete and ignored.
    ///
    /// The result it held before is dropped on the handle's own thread for
    /// dropping results, never on the calling thread. It refuses where the
    /// terrain's hint tables can't be allocated again, keeping what it
    /// held.
    pub fn take_stored(
        &self,
        result: Arc<PrecomputedTerrain>,
    ) -> Result<Invalidated, Vec<TerrainRefusal>> {
        let mut held = self.held();
        if power::has_absent_steps(&result, &held.settings) {
            held.dropper.drop_later(Some(result));
            return Ok(Invalidated::Nothing);
        }
        let water_result = result.rivers_and_lakes();
        let stored = Arc::new(Stored::new(result));
        let changes = power::kept_changes(&stored.result, &held.settings);
        let overlay = Arc::new(Overlay::of(
            Arc::clone(&stored),
            &held.settings,
            &held.materials,
            &held.painted,
        ));
        let everything = held
            .overlay()
            .is_some_and(|shown| shown.differs_from_live())
            || overlay.differs_from_live();
        let mut columns = power::changed_columns(&held.settings, &held.changes, &changes);
        let stream_power_changed =
            !columns.is_empty() || (everything && !changes.is_empty());
        let mut water = held.water.clone();
        if let Some(result) = water_result {
            let foreign = !stored.this_release;
            let stale = foreign
                || (!overlay.all_current()
                    && !result.matches_preview(&held.settings, &held.painted.cells()));
            water =
                WaterState::installed(result, stored.result.settings(), foreign, stale);
        } else if stream_power_changed {
            water.stream_power_landed();
        }
        let water_changed = held.settings.water.enabled && !water.same_as(&held.water);
        if water_changed {
            columns.push(super::water::rectangle_columns(&held.settings));
        }
        let mut taken = held.changes.clone();
        taken.extend(changes);

        let invalidated = if everything || !columns.is_empty() {
            let slot = Arc::new(RwLock::new(Some(overlay)));
            let state = match state(
                &held.settings,
                &held.indexes,
                &self.costs,
                &held.painted,
                (&taken, &water),
                &slot,
                &held.dropper,
            ) {
                Ok(state) => state,
                Err(refusal) => {
                    held.dropper.drop_later(Some((slot, stored, taken, water)));
                    return Err(refusal);
                }
            };
            let invalidated = if everything {
                self.shared.replace(state);
                Invalidated::Everything
            } else {
                state.carry_from(&self.shared.state(), &columns);
                self.shared.replace_within(
                    state,
                    columns.into_iter().map(|bounds| {
                        let [first, end] =
                            bounds.map(|corner| corner.map(|axis| axis as i32));
                        VoxelRange::new(
                            IVec3::new(first[0], i32::MIN, first[1]),
                            IVec3::new(end[0], i32::MAX, end[1]),
                        )
                    }),
                );
                Invalidated::Columns
            };
            held.slot = slot;
            invalidated
        } else {
            held.put(Some(overlay));
            Invalidated::Nothing
        };
        held.stream_power_revision += u64::from(stream_power_changed);
        held.water_revision += u64::from(water_changed || everything);
        let old_water = std::mem::replace(&mut held.water, water);
        let old_changes = std::mem::replace(&mut held.changes, taken);
        held.dropper.drop_later(Some((old_water, old_changes)));
        let old = held.stored.replace(stored);
        held.dropper.drop_later(old);
        Ok(invalidated)
    }

    /// Takes a stage's result as it lands, `landed`, and swaps it in, in the
    /// call, recording the stage's time. Returns what the swap invalidates.
    ///
    /// The precomputed columns' stage's result is the finished
    /// `PrecomputedTerrain`, taken as [`take_stored`](Self::take_stored)
    /// takes it. An erosion step's stream power result is the change live
    /// columns read from then on in place of the one they read until now,
    /// and it invalidates the columns that change moves, at every height
    /// ([`Invalidated::Columns`]), as [`take_stored`](Self::take_stored)
    /// does with the stream power results a result holds. The rivers and
    /// lakes pass replaces the last finished water.
    pub fn take_landed(
        &self,
        landed: Landed,
    ) -> Result<Invalidated, Vec<TerrainRefusal>> {
        let mut held = self.held();
        if matches!(landed.stage, Stage::StreamPower(step) if !power::has_step(&held.settings, step))
        {
            held.dropper.drop_later(Some(landed.result));
            return Ok(Invalidated::Nothing);
        }
        let stream_power = match &landed.result {
            StageResult::Pass(kept) => kept.stream_power_on_grid(),
            StageResult::Columns(_) => None,
        };
        held.stage_times.insert(
            landed.stage,
            StageTiming {
                time: landed.time,
                nodes: stream_power.as_ref().map(|(_, grid, _)| grid.len() as u64),
            },
        );
        if landed.time.whole {
            held.whole_times.insert(landed.stage, landed.time.time);
        }
        held.taken += 1;
        match landed.result {
            StageResult::Columns(result) => {
                drop(held);
                self.take_stored(result)
            }
            StageResult::Pass(kept) => {
                let invalidated = match stream_power {
                    Some((step, grid, change)) => {
                        let overlay = held.overlay();
                        self.swap_changes(
                            &mut held,
                            BTreeMap::from([(step, (grid, change))]),
                            overlay,
                        )
                    }
                    None => match kept.rivers_and_lakes() {
                        Some(result)
                            if held.settings.water.enabled
                                && result.matches_preview(
                                    &held.settings,
                                    &held.painted.maps(&held.settings),
                                ) =>
                        {
                            let water = WaterState::installed(
                                result,
                                &held.settings,
                                false,
                                false,
                            );
                            self.swap_water(&mut held, water, None)
                        }
                        _ => Ok(Invalidated::Nothing),
                    },
                };
                held.dropper.drop_later(Some(kept));
                invalidated
            }
        }
    }

    /// Returns the stored columns it holds, if any.
    pub fn stored(&self) -> Option<Arc<PrecomputedTerrain>> {
        self.held()
            .stored
            .as_ref()
            .map(|stored| Arc::clone(&stored.result))
    }

    /// Returns each stage's time in the last run that ran it, of those whose
    /// results it took as they landed, in stage order, with whether that
    /// run worked out the whole stage: for the precomputed columns, every
    /// region of columns.
    pub fn stage_times(&self) -> Vec<(Stage, StageTime)> {
        self.held()
            .stage_times
            .iter()
            .map(|(stage, timing)| (*stage, timing.time))
            .collect()
    }

    /// Returns how many stages' results it has taken as they landed: one
    /// more for each, so that an answer that reads the stage times, such as
    /// the [estimate](Self::estimate), can be asked again when it changes.
    pub fn stages_taken(&self) -> u64 {
        self.held().taken
    }

    /// Returns how many results the handle's thread for dropping them has
    /// dropped, for the tests.
    #[cfg(test)]
    pub(crate) fn dropped_off_thread(&self) -> usize {
        self.held().dropper.dropped()
    }

    /// Returns each stage's time the last time a run worked it out whole,
    /// of the stages a run of the settings it holds has: each enabled
    /// erosion step's stream power, the rivers and lakes pass where water
    /// is enabled, and the precomputed columns.
    pub(super) fn whole_times(&self) -> Vec<(Stage, Duration)> {
        let held = self.held();
        let settings = &held.settings;
        let steps = settings.stack.iter().filter_map(|entry| {
            power::grid_of(settings, entry.key).map(|_| Stage::StreamPower(entry.key))
        });
        let rivers = settings.water.enabled.then_some(Stage::RiversAndLakes);
        steps
            .chain(rivers)
            .chain([Stage::Columns])
            .filter_map(|stage| held.whole_times.get(&stage).map(|time| (stage, *time)))
            .collect()
    }
}
