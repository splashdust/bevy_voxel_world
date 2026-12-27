//! Painting live columns
//!
//! This module applies whole painted maps or changed regions to live columns.
//! Changes run in order on the async compute pool.
//!
//! A value map rebuilds only the blocks touched by a change and shares the
//! others. A cue map recomputes readings within reach of the change and
//! compares them with the previous readings.
//!
//! For a regional edit the terrain keeps tiles and hint slots outside the
//! affected columns. Invalidation includes the reach of displaced lookups and
//! extends through every height.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock};

use bevy::math::IVec3;
use bevy::tasks::{AsyncComputeTaskPool, TaskPool};
use bevy_voxel_world::prelude::VoxelRange;
use bvw_terrain_core::TerrainSettings;
use bvw_terrain_core::cue_map::{
    CueMap, CueMaps, CueReadings, PaintedMaps, Plan, ReadingsChange,
};
use bvw_terrain_core::precompute::{
    PaintedCells, cue_maps_read, gully_invalidation_pad, value_maps_read,
};
use bvw_terrain_core::settings::PaintedMapKind;
use bvw_terrain_core::value_map::{CELL, ValueMap, ValueMaps};
use bvw_world_file::painted_maps::CueCells;
use bvw_world_file::part_index::ColumnsKey;
use uuid::Uuid;

use super::stored::Overlay;
use super::{Held, LiveColumns, state};

/// How far a cell's B-spline reaches, in cells, past the cell: a change of
/// cells changes the readings of the columns within 2 cells of them.
const REACH: i64 = 2;

/// The painted maps' cells the handle holds, by key: each held whether the
/// settings list its map or not, with the readings of the cue maps worked
/// out from them.
#[derive(Clone, Default)]
pub(super) struct Painted {
    /// Each value map's cells.
    pub values: ValueMaps,
    /// Each cue map's cells.
    pub cues: CueMaps,
    /// The readings worked out of the cue maps' cells, under the settings
    /// they were last refreshed for.
    readings: BTreeMap<Uuid, Arc<CueReadings>>,
}

impl Painted {
    /// Returns whether it holds the cells of the painted map `key`.
    fn holds(&self, key: Uuid) -> bool {
        self.values.get(key).is_some() || self.cues.get(key).is_some()
    }

    /// Returns whether it lacks the cells of a painted map `settings` list.
    pub fn waits_for(&self, settings: &TerrainSettings) -> bool {
        settings.painted_maps.iter().any(|map| !self.holds(map.key))
    }

    /// Returns the painted maps' cells alone, which what a stored result is
    /// current for is worked out from.
    pub fn cells(&self) -> PaintedMaps {
        PaintedMaps::from_parts(self.values.clone(), self.cues.clone(), BTreeMap::new())
    }

    /// Returns the readings held of the cue map `key` where they were worked
    /// out for the plan `plan` from the cells it holds now.
    fn kept(&self, key: Uuid, plan: &Plan) -> Option<&Arc<CueReadings>> {
        let cells = self.cues.get(key).cloned().unwrap_or_default();
        self.readings.get(&key).filter(|held| {
            held.plan() == plan
                && (Arc::ptr_eq(held.cells(), &cells)
                    || (held.cells().is_unpainted() && cells.is_unpainted()))
        })
    }

    /// Returns the readings of each enabled cue map of `settings`, as the
    /// ones held where they were worked out for the same plan from the
    /// same cells, and worked out again here otherwise.
    fn readings_for(
        &self,
        settings: &TerrainSettings,
    ) -> BTreeMap<Uuid, Arc<CueReadings>> {
        let mut readings = BTreeMap::new();
        for map in &settings.painted_maps {
            let Some(plan) = Plan::of(settings, map.key) else {
                continue;
            };
            let cells = self.cues.get(map.key).cloned().unwrap_or_default();
            let readings_of = match self.kept(map.key, &plan) {
                Some(kept) => Arc::clone(kept),
                None => Arc::new(CueReadings::of_plan(plan, cells)),
            };
            readings.insert(map.key, readings_of);
        }
        readings
    }

    /// Works the readings out for `settings`, unless they are.
    pub fn refresh(&mut self, settings: &TerrainSettings) {
        self.readings = self.readings_for(settings);
    }

    /// Returns the plan of the cue map `key` of `settings` where it's enabled,
    /// the handle holds its cells and its readings aren't worked out for
    /// that plan from them: a map whose cells aren't held waits for them.
    fn stale_plan(&self, settings: &TerrainSettings, key: Uuid) -> Option<Plan> {
        let plan = Plan::of(settings, key)?;
        (self.cues.get(key).is_some() && self.kept(key, &plan).is_none()).then_some(plan)
    }

    /// Returns whether an enabled cue map of `settings` has readings that
    /// aren't worked out for its plan from the cells held.
    pub fn is_stale(&self, settings: &TerrainSettings) -> bool {
        settings
            .painted_maps
            .iter()
            .any(|map| self.stale_plan(settings, map.key).is_some())
    }

    /// Returns the painted maps under `settings`, ready to read: the
    /// readings held, whichever plan they were worked out for, for each
    /// cue map enabled, and none, which read as unpainted, where none is
    /// held yet. Readings that are stale are answered from, until they're
    /// worked out again.
    pub fn maps(&self, settings: &TerrainSettings) -> PaintedMaps {
        let readings = self
            .readings
            .iter()
            .filter(|(key, _)| Plan::of(settings, **key).is_some())
            .map(|(key, readings)| (*key, Arc::clone(readings)))
            .collect();
        PaintedMaps::from_parts(self.values.clone(), self.cues.clone(), readings)
    }
}

/// The changes of painted maps' cells handed over and not yet taken, in
/// the order they were handed.
#[derive(Default)]
pub(super) struct Painting {
    queue: Mutex<VecDeque<Change>>,
    /// Held while a task takes changes, so that they're taken one at a
    /// time, in order.
    taking: Mutex<()>,
    /// How many changes are handed over and not yet taken, and rebuilds of
    /// readings not yet done.
    pending: AtomicUsize,
    /// Whether a task that works readings out again is queued and hasn't
    /// begun: a later change of settings is covered by it.
    rebuild_queued: AtomicBool,
}

/// A change of a painted map's cells.
enum Change {
    /// The whole map.
    Whole(Uuid, Vec<(ColumnsKey, PaintedCells)>),
    /// Some regions of it.
    Regions(Uuid, Vec<(ColumnsKey, PaintedCells)>),
}

/// What a change does to the cells the handle holds.
enum Changed {
    /// Every cell may have changed.
    Whole,
    /// The value map's cells changed from the least to the most cell along
    /// x and along z, both included, or none changed.
    Values(Option<[[i64; 2]; 2]>),
    /// The cue map's readings changed from the least to the most cell along
    /// x and along z, both included, or none changed.
    Cues(Option<[[i64; 2]; 2]>),
}

impl<I: Copy + Send + Sync + 'static> LiveColumns<I> {
    /// Hands over the cells of the painted map `key`, whole: every region
    /// of columns at LOD level 3 that holds a painted cell, as a value
    /// map's or a cue map's section holds them. A region not handed over
    /// is unpainted, and a map handed over with no region reads unpainted
    /// everywhere. The cells the handle held of the map go.
    ///
    /// The handle takes the change off the main thread, after every change
    /// handed over before it: see [`painting_settled`](Self::painting_settled).
    /// Then, where something the voxels read follows the map, the terrain
    /// answers from the new cells, and invalidates every voxel; or, when
    /// these are the last cells the settings' painted maps waited for, it
    /// stops answering `NotYet`.
    pub fn set_painted_map(&self, key: Uuid, regions: Vec<(ColumnsKey, PaintedCells)>) {
        self.paint(Change::Whole(key, regions));
    }

    /// Hands over changed regions of the cells of the painted map `key`:
    /// each region of columns at LOD level 3 replaces the cells the handle
    /// held of it, as a stroke changes them. A region handed over with no
    /// painted cell unpaints it.
    ///
    /// The handle takes the change off the main thread, after every change
    /// handed over before it, working the value map's pyramid out again for
    /// the blocks the regions touch alone. Then, where something the voxels
    /// read follows the map, the terrain answers from the new cells, and
    /// invalidates only the columns whose readings changed, grown by the
    /// B-spline's reach of 2 cells, at every height: every other tile and
    /// hint slot stands.
    pub fn change_painted_map(
        &self,
        key: Uuid,
        regions: Vec<(ColumnsKey, PaintedCells)>,
    ) {
        self.paint(Change::Regions(key, regions));
    }

    /// Returns whether the handle has taken every change of painted maps'
    /// cells handed over, so the terrain answers from them.
    pub fn painting_settled(&self) -> bool {
        self.painting.pending.load(Ordering::Acquire) == 0
    }

    /// Returns the revision of the painted cells and cue readings actually
    /// held. It changes when a background task publishes its result.
    pub fn painted_maps_revision(&self) -> u64 {
        self.held().painted_maps_revision
    }

    /// Queues `change`, and spawns a task that takes every change queued.
    fn paint(&self, change: Change) {
        self.painting.pending.fetch_add(1, Ordering::AcqRel);
        lock(&self.painting.queue).push_back(change);
        let handle = self.clone();
        let pool = AsyncComputeTaskPool::get_or_init(TaskPool::default);
        pool.spawn(async move { handle.take_painting() }).detach();
    }

    /// Takes every change queued, one at a time, in order. A task that
    /// finds the queue empty took nothing: an earlier task took its change.
    fn take_painting(&self) {
        let _taking = lock(&self.painting.taking);
        loop {
            let Some(change) = lock(&self.painting.queue).pop_front() else {
                return;
            };
            self.take(change);
            self.painting.pending.fetch_sub(1, Ordering::AcqRel);
        }
    }

    /// Takes `change`: works the map's new cells and readings out from
    /// those the handle holds, without its lock, then holds them, and has the
    /// terrain answer from them as far as they reach.
    fn take(&self, change: Change) {
        // Only the task taking changes changes the painted maps' cells, so
        // those read here are those it replaces below.
        let (settings, mut painted) = {
            let held = lock(&self.held);
            (held.settings.clone(), held.painted.clone())
        };
        let (key, changed, plan) = match change {
            Change::Whole(key, regions) => {
                let (values, cues) = split(regions);
                let map =
                    ValueMap::of_regions(values.iter().map(|(key, cells)| (*key, cells)));
                painted.values.insert(key, Arc::new(map));
                let cells =
                    CueMap::of_regions(cues.iter().map(|(key, cells)| (*key, cells)));
                painted.cues.insert(key, Arc::new(cells));
                painted.readings.remove(&key);
                painted.refresh(&settings);
                (key, Changed::Whole, None)
            }
            Change::Regions(key, regions) => {
                let (values, cues) = split(regions);
                let mut map = painted
                    .values
                    .get(key)
                    .map_or_else(ValueMap::new, |map| (**map).clone());
                let mut changed: Option<[[i64; 2]; 2]> = None;
                for (region, cells) in &values {
                    if let Some(rect) = map.set_region(*region, cells) {
                        changed = Some(join(changed, rect));
                    }
                }
                painted.values.insert(key, Arc::new(map));
                let mut cells = painted
                    .cues
                    .get(key)
                    .map_or_else(CueMap::new, |cells| (**cells).clone());
                let mut painted_cells: Option<[[i64; 2]; 2]> = None;
                for (region, held) in &cues {
                    if let Some(rect) = cells.set_region(*region, held) {
                        painted_cells = Some(join(painted_cells, rect));
                    }
                }
                let cells = Arc::new(cells);
                painted.cues.insert(key, Arc::clone(&cells));
                // The cue map's readings, worked out again within reach of
                // the cells that changed.
                let plan = Plan::of(&settings, key);
                let old = painted.readings.get(&key).cloned();
                let readings_changed = match (painted_cells, old, &plan) {
                    (None, _, _) => Changed::Cues(None),
                    (Some(rect), Some(old), Some(plan)) if old.plan() == plan => {
                        let (reworked, found) = old.rework(cells, rect);
                        painted.readings.insert(key, Arc::new(reworked));
                        Changed::Cues(found)
                    }
                    (Some(_), _, Some(_)) => {
                        painted.readings.remove(&key);
                        painted.refresh(&settings);
                        Changed::Whole
                    }
                    // Not an enabled cue map: its cells are held, and read
                    // by nothing.
                    (Some(_), _, None) => Changed::Cues(None),
                };
                let changed = match (readings_changed, changed) {
                    (Changed::Cues(None), Some(cells)) => Changed::Values(Some(cells)),
                    (readings_changed, _) => readings_changed,
                };
                (key, changed, plan)
            }
        };
        let mut held = lock(&self.held);
        // Settings changed since may have changed what the readings read.
        let changed = match (&changed, &plan) {
            (Changed::Cues(Some(_)), Some(plan))
                if Plan::of(&held.settings, key).as_ref() != Some(plan) =>
            {
                Changed::Whole
            }
            _ => changed,
        };
        // Settings that changed since leave readings worked out for the
        // plan before them, which answer until the rebuild they queued is
        // done.
        held.painted = painted;
        held.painted_maps_revision += 1;
        self.answer_from_painted(&mut held, key, changed);
    }

    /// Has the cue maps' readings worked out again off the main thread,
    /// where the settings `held` holds changed what they're worked out from,
    /// unless a task that does is queued and hasn't begun: it reads the
    /// settings as they are when it begins, so a later change supersedes
    /// one still pending.
    ///
    /// The readings held answer until the new ones swap in; the swap
    /// invalidates the voxels whose readings changed, as a stroke's do.
    pub(super) fn rework_readings_later(&self, held: &Held<I>) {
        if !held.painted.is_stale(&held.settings)
            || self.painting.rebuild_queued.swap(true, Ordering::AcqRel)
        {
            return;
        }
        self.painting.pending.fetch_add(1, Ordering::AcqRel);
        let handle = self.clone();
        let pool = AsyncComputeTaskPool::get_or_init(TaskPool::default);
        pool.spawn(async move {
            handle.rework_readings();
            handle.painting.pending.fetch_sub(1, Ordering::AcqRel);
        })
        .detach();
    }

    /// Works the readings of every cue map whose settings changed out
    /// again, from the settings the handle holds now and, after every
    /// change of cells handed over before, swaps them in.
    fn rework_readings(&self) {
        let _taking = lock(&self.painting.taking);
        self.painting.rebuild_queued.store(false, Ordering::Release);
        let (settings, painted) = {
            let held = lock(&self.held);
            (held.settings.clone(), held.painted.clone())
        };
        let mut worked = Vec::new();
        for map in &settings.painted_maps {
            let Some(plan) = painted.stale_plan(&settings, map.key) else {
                continue;
            };
            let cells = painted.cues.get(map.key).cloned().unwrap_or_default();
            let readings = Arc::new(CueReadings::of_plan(plan.clone(), cells));
            worked.push((map.key, plan, readings));
        }
        let mut held = lock(&self.held);
        for (key, plan, readings) in worked {
            // Settings that changed since queued a task of their own.
            if Plan::of(&held.settings, key).as_ref() != Some(&plan) {
                continue;
            }
            let old = held.painted.readings.insert(key, Arc::clone(&readings));
            held.painted_maps_revision += 1;
            let changed = match old.map(|old| readings.changes_from(&old)) {
                Some(ReadingsChange::Cells(cells)) => Changed::Cues(cells),
                Some(ReadingsChange::Everywhere) | None => Changed::Whole,
            };
            self.answer_from_painted(&mut held, key, changed);
        }
    }

    /// Holds the handle's taking of changes and rebuilds, for the tests.
    #[cfg(test)]
    pub(crate) fn hold_painting(&self) -> MutexGuard<'_, ()> {
        lock(&self.painting.taking)
    }

    /// Returns the readings held of the cue map `key`, for the tests.
    #[cfg(test)]
    pub(crate) fn readings_held(&self, key: Uuid) -> Option<Arc<CueReadings>> {
        lock(&self.held).painted.readings.get(&key).cloned()
    }

    /// Has the terrain answer from the painted maps' cells `held` holds,
    /// after `changed` of the map `key`, reading its stored columns where
    /// they're current for those cells.
    fn answer_from_painted(&self, held: &mut Held<I>, key: Uuid, changed: Changed) {
        let waiting = held.painted.waits_for(&held.settings);
        let read = value_maps_read(&held.settings).contains(&key)
            || cue_maps_read(&held.settings).contains(&key);
        // A paint edit can move out of an archived snapshot or restore it.
        // Either transition can change values throughout its stored regions.
        let overlay = held.stored.as_ref().map(|stored| {
            Arc::new(Overlay::of(
                Arc::clone(stored),
                &held.settings,
                &held.materials,
                &held.painted,
            ))
        });
        let shown = held
            .overlay()
            .is_some_and(|shown| shown.differs_from_live())
            || overlay
                .as_ref()
                .is_some_and(|shown| shown.differs_from_live());
        let whole = waiting != held.waiting
            || (read && (shown || matches!(changed, Changed::Whole)));
        let columns = match (read, changed) {
            (true, Changed::Values(Some(cells))) => grown(cells, &held.settings, key),
            (true, Changed::Cues(Some(cells))) => grown_cues(cells, &held.settings, key),
            _ => None,
        };
        if !whole && columns.is_none() {
            held.put(overlay);
            return;
        }
        let water = if read {
            held.water.for_painting(&held.settings, &held.painted)
        } else {
            held.water.clone()
        };
        let whole = whole || held.water.retains_ground() != water.retains_ground();
        let slot = Arc::new(RwLock::new(overlay));
        let Ok(state) = state(
            &held.settings,
            &held.indexes,
            &self.costs,
            &held.painted,
            (&held.changes, &water),
            &slot,
            &held.dropper,
        ) else {
            // The tables over the same rectangle were allocated before: were
            // they not to be now, the terrain keeps the cells it had.
            return;
        };
        match columns {
            Some(columns) if !whole => {
                state.carry_from(&self.shared.state(), &[columns]);
                let [first, end] = columns.map(|corner| corner.map(|along| along as i32));
                let range = VoxelRange::new(
                    IVec3::new(first[0], i32::MIN, first[1]),
                    IVec3::new(end[0], i32::MAX, end[1]),
                );
                self.shared.replace_within(state, [range]);
            }
            _ => {
                self.shared.replace(state);
                held.waiting = waiting;
            }
        }
        held.slot = slot;
        held.water = water;
    }

    /// Waits for the handle to take every change of painted maps' cells
    /// handed over, for the tests.
    #[cfg(test)]
    pub(crate) fn settle_painting(&self) {
        while !self.painting_settled() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

/// Returns the least rectangle holding `rect` and `found`.
fn join(found: Option<[[i64; 2]; 2]>, rect: [[i64; 2]; 2]) -> [[i64; 2]; 2] {
    match found {
        None => rect,
        Some([least, most]) => [
            [least[0].min(rect[0][0]), least[1].min(rect[0][1])],
            [most[0].max(rect[1][0]), most[1].max(rect[1][1])],
        ],
    }
}

/// Returns the columns whose readings change where the cells from `least`
/// to `most`, both included, change, within the rectangle of `settings`,
/// beyond which a column reads 0: those within the B-spline's reach of 2
/// cells of them, and within the reach of the gully filters above whatever
/// follows the value map `key`, from the least, included, to the most,
/// excluded, or none where none lies within the rectangle.
fn grown(
    [least, most]: [[i64; 2]; 2],
    settings: &TerrainSettings,
    key: Uuid,
) -> Option<[[i64; 2]; 2]> {
    let pad = gully_invalidation_pad(settings, key);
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
        [0, 1].map(|axis| within(axis, (least[axis] - REACH) * CELL - pad)),
        [0, 1].map(|axis| within(axis, (most[axis] + REACH + 1) * CELL + pad)),
    ];
    (0..2)
        .all(|axis| columns[0][axis] < columns[1][axis])
        .then_some(columns)
}

/// Returns the voxels a cue map's readings that changed over the cells from
/// `least` to `most`, both included, can change what the terrain reads of
/// it at: the columns they reach by Catmull-Rom, grown by the map's wobble
/// and then by the gully filters above what follows it. The result is
/// clipped to the rectangle, with its greatest column excluded.
fn grown_cues(
    cells: [[i64; 2]; 2],
    settings: &TerrainSettings,
    key: Uuid,
) -> Option<[[i64; 2]; 2]> {
    let strength = settings.painted_maps.iter().find_map(|map| {
        match (&map.kind, map.key == key) {
            (PaintedMapKind::Cues(cues), true) => Some(cues.wobble_strength),
            _ => None,
        }
    })?;
    let [least, most] = CueReadings::columns_reading(cells);
    let rectangle = &settings.rectangle;
    let [from, to] = [
        [rectangle.from.x, rectangle.from.z],
        [rectangle.to.x, rectangle.to.z],
    ];
    let grow = grown_by(strength) + gully_invalidation_pad(settings, key);
    let within = |axis: usize, column: i64| {
        column
            .clamp(from[axis], to[axis])
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX))
    };
    let columns = [
        [0, 1].map(|axis| within(axis, least[axis] - grow)),
        [0, 1].map(|axis| within(axis, most[axis] + 1 + grow)),
    ];
    (0..2)
        .all(|axis| columns[0][axis] < columns[1][axis])
        .then_some(columns)
}

/// Returns how many voxels a wobble of `strength` moves a lookup by, rounded
/// up, and one more for the rounding.
fn grown_by(strength: f64) -> i64 {
    let strength = strength.abs().ceil();
    match strength.is_finite() && strength < 1.0e12 {
        true => strength as i64 + 1,
        false => 1_000_000_000_000,
    }
}

/// Returns `regions`' value cells and cue cells, apart.
#[allow(clippy::type_complexity, reason = "the two kinds of a section's cells")]
fn split(
    regions: Vec<(ColumnsKey, PaintedCells)>,
) -> (
    Vec<(ColumnsKey, bvw_world_file::painted_maps::ValueCells)>,
    Vec<(ColumnsKey, CueCells)>,
) {
    let mut values = Vec::new();
    let mut cues = Vec::new();
    for (key, cells) in regions {
        match cells {
            PaintedCells::Values(cells) => values.push((key, cells)),
            PaintedCells::Cues(cells) => cues.push((key, cells)),
        }
    }
    (values, cues)
}

/// Locks `mutex`, through a poisoning: everything behind the handle's
/// locks is whole between calls.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
