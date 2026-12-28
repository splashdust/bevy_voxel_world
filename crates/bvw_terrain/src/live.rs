//! Live columns
//!
//! This module computes terrain columns on demand from the settings and
//! painted maps. The live handle lets an editor change those inputs while the
//! generator continues to serve chunks.

mod costs;
mod painting;
mod power;
mod queries;
mod reads;
mod refine;
mod run;
mod stored;
mod water;

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError, RwLock};

use bvw_terrain_core::TerrainSettings;
use bvw_terrain_core::column::ColumnTile;
use bvw_terrain_core::materials::Materials;
use bvw_terrain_core::noise::ColumnBox;
use bvw_terrain_core::precompute::unavailable_stream_power_grids;
use bvw_terrain_core::surface::Surface;
use bvw_world_file::materials::{MaterialEntry, MaterialTable};

use crate::dropper::Dropper;
use crate::hints::{HintBounds, HintTables, chunk_column_size};
use crate::materials::{Binding, MaterialIndexes};
use crate::refusal::TerrainRefusal;
use crate::source::{ColumnSource, HeldColumns, TileFailed};
use crate::terrain::{ClampedValues, Shared, State, Terrain};
#[cfg(test)]
pub(crate) use costs::work_out_timed;
use costs::{Costs, Recorder};
pub use costs::{PieceCost, TIMED_TILES};
use painting::{Painted, Painting};
use power::Changes;
pub use power::StreamPowerCost;
pub use queries::{
    Answer, CarverCosts, MaterialCosts, PaintedMapPicture, PaintedMapPixels,
};
#[cfg(test)]
pub(crate) use queries::{
    carver_timings, estimated_columns, game_timings, material_timings,
    stored_samples_read,
};
pub use refine::ChunkColumns;
pub use run::Invalidated;
#[cfg(test)]
pub(crate) use stored::dropped_here;
use stored::{Overlay, Stored};
use water::{Preview, WaterState};
pub use water::{WaterCost, WaterSurfacePicture};

/// Where a terrain's live columns read their stored columns: replaced as
/// the handle takes new ones, under the settings of the terrain's state.
type StoredSlot = RwLock<Option<Arc<Overlay>>>;

/// The live columns' adapter: each tile worked out with
/// `bvw_terrain_core`'s evaluation, a noise field at a time across it,
/// timing each piece, and each hint slot filled the first time it's asked
/// for, from the bounds over the chunk column's footprint on the surface
/// and on the kept inputs the soil layers and material rules read.
///
/// While the handle doesn't hold the cells of every painted map the
/// settings list, it has no tile, so every chunk within the rectangle is
/// `NotYet`, and every hint bound hints nothing, filling no slot.
///
/// Where the handle's stored columns are current, it reads them instead:
/// a tile all of whose regions of columns are current is filled from them,
/// and a hint slot from the stored hint bounds while those are current.
struct LiveSource {
    surface: Option<Surface>,
    water: Option<Preview>,
    materials: Materials,
    hints: HintTables,
    /// Whether it waits for the cells of a painted map the settings list.
    waiting: bool,
    /// Where each piece's time across a tile goes.
    recorder: Recorder,
    /// The handle's stored columns, with where they're current under these
    /// settings.
    stored: Arc<StoredSlot>,
    /// Where this source's surface and stored columns go when it is dropped.
    dropper: Dropper,
}

impl Drop for LiveSource {
    fn drop(&mut self) {
        let overlay = self
            .stored
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        self.dropper
            .drop_later(Some((self.surface.take(), self.water.take(), overlay)));
    }
}

impl ColumnSource for LiveSource {
    fn tile(&self, level: u8, first_column: [i32; 2]) -> Option<HeldColumns> {
        if self.waiting {
            return None;
        }
        if let Some(overlay) = self.overlay()
            && let Some(source) = &overlay.stored.source
        {
            let read = source.regions_read(level, first_column);
            if !read.is_empty()
                && read.iter().all(|key| overlay.current(*key))
                && let Some(mut held) = source.tile(level, first_column)
            {
                held.stored = Some(Arc::clone(source) as Arc<dyn ColumnSource>);
                return Some(held);
            }
        }
        Some(HeldColumns::default())
    }

    fn fill(
        &self,
        tile: &mut ColumnTile,
        mut held: HeldColumns,
    ) -> Result<(), TileFailed> {
        if let Some(stored) = held.stored.take() {
            #[cfg(test)]
            STORED_TILES_HERE.with(|count| count.set(count.get() + 1));
            return stored.fill(tile, held);
        }
        let (times, cells) = costs::work_out_timed(self.surface(), tile);
        self.recorder.record(&times, cells);
        if let Some(water) = &self.water {
            water.fill(self.surface(), tile);
        }
        Ok(())
    }

    fn hint_bounds(&self, level: u8, first_column: [i32; 2]) -> HintBounds {
        if self.waiting {
            return HintBounds::UNBOUNDED;
        }
        self.hints
            .get_or_fill(level, first_column, || self.bounds(level, first_column))
    }

    fn fill_hint_bounds(&self, level: u8, first_column: [i32; 2]) -> bool {
        !self.waiting
            && self
                .hints
                .fill(level, first_column, || self.bounds(level, first_column))
    }

    fn hinted_columns(&self) -> Vec<Vec<[i32; 2]>> {
        self.hints.filled_columns()
    }

    fn hint_tables(&self) -> Option<&HintTables> {
        Some(&self.hints)
    }

    #[cfg(test)]
    fn filled_hint_slots(&self) -> usize {
        self.hints.filled()
    }
}

impl LiveSource {
    fn surface(&self) -> &Surface {
        self.surface
            .as_ref()
            .expect("present until the source is dropped")
    }

    /// Returns the stored columns, with where they're current.
    fn overlay(&self) -> Option<Arc<Overlay>> {
        self.stored
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Returns the hint bounds of the chunk column whose first column is
    /// `first_column`, at `level`: the stored ones while they're current,
    /// and otherwise those worked out over its footprint.
    fn bounds(&self, level: u8, first_column: [i32; 2]) -> HintBounds {
        if let Some(overlay) = self.overlay()
            && overlay.hint_bounds
            && let Some(source) = &overlay.stored.source
        {
            return source.hint_bounds(level, first_column);
        }
        self.work_out(level, first_column)
    }

    /// Works out the hint bounds of the chunk column whose first column is
    /// `first_column`, at `level`, from the surface's bounds over its
    /// footprint.
    ///
    /// A bound over a box is a pure function of the box and the settings,
    /// so threads that race to fill a slot agree.
    fn work_out(&self, level: u8, first_column: [i32; 2]) -> HintBounds {
        #[cfg(test)]
        WORKED_OUT_HERE.with(|count| count.set(count.get() + 1));
        let size = chunk_column_size(level);
        let last =
            |first: i32| (i64::from(first) + size - 1).min(i64::from(i32::MAX)) as i32;
        let footprint = ColumnBox {
            least: first_column,
            most: first_column.map(last),
        };
        match self.surface().kept_bound_at_level(footprint, level) {
            Some(mut bound) => {
                let pass = self
                    .water
                    .as_ref()
                    .and_then(|water| water.pass_bounds(footprint));
                if let Some(ground) =
                    self.water.as_ref().and_then(Preview::stored_ground_bounds)
                {
                    bound.surface.kept_surface = ground;
                } else if let Some(pass) = pass {
                    let before = bound.surface.kept_surface;
                    // A partially overlapping old rectangle also includes columns with no change.
                    let change = pass.change.hull(bvw_terrain_core::Bound::exactly(0.0));
                    bound.surface.kept_surface.least = before.least + change.least;
                    bound.surface.kept_surface.most = before.most + change.most;
                }
                // A central difference can read the retained change one
                // column beyond its pyramid's rectangle.
                if self.water.as_ref().is_some_and(Preview::has_change) {
                    bound.surface.kept_slope = bvw_terrain_core::Bound {
                        least: 0.0,
                        most: 90.0,
                    };
                }
                let (raw, kept) =
                    (bound.surface.surface.value, bound.surface.kept_surface);
                let end = |raw: f64, kept: f64| if raw.is_nan() { raw } else { kept };
                let least = end(raw.least, kept.least);
                // The base top lies below the lowest surface, so where that
                // bounds nothing, so does the base top.
                let base_top = match least.is_nan() {
                    true => f64::NAN,
                    false => self.water.as_ref().map_or_else(
                        || self.materials.base_top_over(&bound),
                        |water| water.base_top(&self.materials, &bound, pass),
                    ),
                };
                let most = end(raw.most, kept.most);
                let mut hints = HintBounds::of_surfaces(least, most, base_top);
                if let Some(water) = &self.water {
                    water.hint_bounds(
                        &mut hints,
                        bvw_terrain_core::Bound { least, most },
                        pass,
                    );
                }
                hints
            }
            None => HintBounds::NOTHING,
        }
    }
}

#[cfg(test)]
thread_local! {
    /// How many hint bounds live columns have worked out on this thread,
    /// for the tests.
    static WORKED_OUT_HERE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
thread_local! {
    /// How many tiles live columns have filled from their stored columns on
    /// this thread, for the tests.
    static STORED_TILES_HERE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Returns how many tiles live columns have filled from their stored
/// columns on the calling thread, for the tests.
#[cfg(test)]
pub(crate) fn stored_tiles_here() -> usize {
    STORED_TILES_HERE.with(std::cell::Cell::get)
}

/// Returns how many hint bounds live columns have worked out on the calling
/// thread, for the tests.
#[cfg(test)]
pub(crate) fn worked_out_here() -> usize {
    WORKED_OUT_HERE.with(std::cell::Cell::get)
}

impl<I: Copy + Send + Sync + 'static> Terrain<I> {
    /// Returns a terrain over live columns, which work its columns out from
    /// `settings` as its chunks ask for them, with the handle that changes
    /// its settings and hands it the painted maps' cells.
    ///
    /// Until the handle holds the cells of every painted map the settings
    /// list, every chunk within the terrain rectangle is `NotYet`: see
    /// [`LiveColumns::set_painted_map`]. Settings that list none answer at
    /// once.
    ///
    /// `materials` is the material table the settings name materials from,
    /// and `bind` gives the game's material index of an entry of it, as
    /// `WorldFileGenerator::new`'s binding does: it runs once for each
    /// material the settings name, now and whenever new settings land,
    /// never per voxel.
    ///
    /// It refuses settings the checker refuses against `materials`,
    /// settings of an algorithm version this release doesn't make, and a
    /// binding that leaves a material the settings name unbound, naming
    /// the material, with every reason it finds. Settings it accepts it may
    /// still refuse when a stream power grid exceeds the target's address
    /// space or their hint tables can't be allocated.
    pub fn live(
        settings: TerrainSettings,
        materials: MaterialTable,
        bind: impl Fn(&MaterialEntry) -> Option<I> + Send + Sync + 'static,
    ) -> Result<(Self, LiveColumns<I>), Vec<TerrainRefusal>> {
        let bind: Binding<I> = Arc::new(bind);
        let indexes = accepted(&settings, &materials, &bind)?;
        let costs = Arc::new(Costs::default());
        let painted = Painted::default();
        let dropper = Dropper::default();
        let slot = Arc::new(StoredSlot::default());
        let changes = Changes::new();
        let water = WaterState::default();
        let state = state(
            &settings,
            &indexes,
            &costs,
            &painted,
            (&changes, &water),
            &slot,
            &dropper,
        )?;
        costs.settle(&settings);
        let (terrain, shared) = Terrain::with_state(state);
        let handle = LiveColumns {
            shared,
            held: Arc::new(Mutex::new(Held {
                waiting: painted.waits_for(&settings),
                painted,
                settings,
                materials,
                bind,
                indexes,
                count: 0,
                game: None,
                material_costs: None,
                base_tops: None,
                carver_costs: None,
                stored: None,
                changes,
                water,
                water_revision: 0,
                slot,
                dropper,
                stage_times: BTreeMap::new(),
                whole_times: BTreeMap::new(),
                taken: 0,
                stream_power_revision: 0,
                painted_maps_revision: 0,
            })),
            costs,
            painting: Arc::default(),
        };
        Ok((terrain, handle))
    }
}

/// Live columns' handle: it changes the settings a terrain over live
/// columns works its columns out from, and invalidates what the change
/// reaches.
///
/// Clones share the terrain.
pub struct LiveColumns<I> {
    shared: Arc<Shared<I>>,
    held: Arc<Mutex<Held<I>>>,
    /// Each piece's cost, measured as tiles are worked out.
    costs: Arc<Costs>,
    /// The changes of painted maps' cells handed over and not yet taken.
    painting: Arc<Painting>,
}

impl<I> Clone for LiveColumns<I> {
    fn clone(&self) -> Self {
        Self {
            shared: Arc::clone(&self.shared),
            held: Arc::clone(&self.held),
            costs: Arc::clone(&self.costs),
            painting: Arc::clone(&self.painting),
        }
    }
}

/// What the handle holds besides the terrain's answers.
struct Held<I> {
    /// The settings as last handed over, names and all.
    settings: TerrainSettings,
    /// The painted maps' cells, as last handed over.
    painted: Painted,
    /// Whether the terrain's state waits for the cells of a painted map the
    /// settings list, and so answers `NotYet`.
    waiting: bool,
    /// The material table the settings name materials from.
    materials: MaterialTable,
    /// The game's binding of its entries.
    bind: Binding<I>,
    /// The game's indexes of the materials the settings name.
    indexes: MaterialIndexes<I>,
    /// How many changes of settings the handle has taken.
    count: u64,
    /// What a game pays to stream, timed or to be timed, with the
    /// settings it's timed under.
    game: Option<(TerrainSettings, Arc<crate::once::Once<std::time::Duration>>)>,
    /// The soil layers' and material rules' costs, timed or to be timed,
    /// with the settings they're timed under.
    material_costs: Option<(TerrainSettings, Arc<crate::once::Once<MaterialCosts>>)>,
    /// The time a column's base top takes the precompute, in nanoseconds,
    /// timed or to be timed, with the settings it's timed under.
    base_tops: Option<(TerrainSettings, Arc<crate::once::Once<f64>>)>,
    /// The cave carvers' costs, timed or to be timed, with the settings
    /// they're timed under.
    carver_costs: Option<(TerrainSettings, Arc<crate::once::Once<CarverCosts>>)>,
    /// The stored columns it holds, if any.
    stored: Option<Arc<Stored>>,
    /// The change of each erosion step's stream power it was last given,
    /// which the terrain's surface reads.
    changes: Changes,
    water: WaterState,
    water_revision: u64,
    /// Where the terrain's current state reads them, with where they're
    /// current under the settings.
    slot: Arc<StoredSlot>,
    /// The thread that drops the results it lets go.
    dropper: Dropper,
    /// Each stage's time in the last run that ran it, as the results it
    /// took had them.
    stage_times: BTreeMap<bvw_terrain_core::precompute::Stage, run::StageTiming>,
    /// Each stage's time the last time a run ran it over every region.
    whole_times: BTreeMap<bvw_terrain_core::precompute::Stage, std::time::Duration>,
    /// How many stages' results it has taken.
    taken: u64,
    /// Swaps that changed what the terrain surface reads of stream power.
    stream_power_revision: u64,
    /// Swaps of painted cells or their asynchronously rebuilt cue readings.
    painted_maps_revision: u64,
}

impl<I> Held<I> {
    /// Returns the stored columns the terrain's current state reads, with
    /// where they're current.
    fn overlay(&self) -> Option<Arc<Overlay>> {
        self.slot
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Has the terrain's current state read `overlay` from now on, and
    /// drops the one it replaces off this thread.
    fn put(&self, overlay: Option<Arc<Overlay>>) {
        let old = std::mem::replace(
            &mut *self.slot.write().unwrap_or_else(PoisonError::into_inner),
            overlay,
        );
        self.dropper.drop_later(old);
    }
}

impl<I> Drop for Held<I> {
    fn drop(&mut self) {
        self.dropper.drop_later(self.stored.take());
        self.dropper.drop_later(self.water.finished.take());
        self.dropper
            .drop_later(Some(std::mem::take(&mut self.changes)));
    }
}

impl<I: Copy + Send + Sync + 'static> LiveColumns<I> {
    /// Takes whole settings, and diffs them against the settings it holds.
    ///
    /// A change that alters nothing the voxels read invalidates nothing: a
    /// name, the order of the noise fields, the cave carvers or the painted
    /// maps, or the settings of a disabled item or of a noise field that
    /// nothing enabled follows. Any other change empties the tile cache and
    /// invalidates every voxel, which resets light, and by the time the
    /// world takes that range, the terrain gives the new settings' voxels.
    /// So does a change that lists a painted map whose cells the handle
    /// doesn't hold, which makes every chunk within the rectangle `NotYet`
    /// until they're handed over, or that drops the last such map.
    ///
    /// A change of what a cue map's readings are worked out from, its edge
    /// softness, outside cue or cues' slots, has them worked out again on
    /// the async compute pool, not here: the readings held answer until the
    /// new ones swap in, and the swap invalidates the voxels whose readings
    /// changed, as a stroke's do. A later change supersedes a rebuild still
    /// pending. See [`painting_settled`](Self::painting_settled).
    ///
    /// It refuses what [`Terrain::live`] refuses, and the terrain keeps the
    /// settings it had.
    pub fn set(&self, settings: TerrainSettings) -> Result<(), Vec<TerrainRefusal>> {
        let mut held = self.held.lock().unwrap_or_else(PoisonError::into_inner);
        let indexes = accepted(&settings, &held.materials, &held.bind)?;
        let waiting = held.painted.waits_for(&settings);
        let retires_stored = held
            .stored
            .as_ref()
            .is_some_and(|stored| power::has_absent_steps(&stored.result, &settings));
        let overlay = held
            .stored
            .as_ref()
            .filter(|_| !retires_stored)
            .map(|stored| {
                Arc::new(Overlay::of(
                    Arc::clone(stored),
                    &settings,
                    &held.materials,
                    &held.painted,
                ))
            });
        // A stored snapshot can have other bits than the live state on
        // either side of the edit, including an undo back to its inputs.
        let shown = held
            .overlay()
            .is_some_and(|shown| shown.differs_from_live())
            || overlay
                .as_ref()
                .is_some_and(|shown| shown.differs_from_live());
        let mut water = held
            .water
            .for_settings(&held.settings, &settings, &held.painted);
        if held.changes.keys().any(|step| {
            water.reads_stream_power(step) && !power::has_step(&settings, *step)
        }) {
            water.stream_power_landed();
        }
        // Where the voxels read nothing that changed, the tiles stand.
        if !reads::same(&held.settings, &settings)
            || (shown && held.settings != settings)
            || waiting != held.waiting
            || held.water.retains_ground() != water.retains_ground()
        {
            let slot = Arc::new(RwLock::new(overlay));
            let state = state(
                &settings,
                &indexes,
                &self.costs,
                &held.painted,
                (&held.changes, &water),
                &slot,
                &held.dropper,
            )?;
            self.shared.replace(state);
            held.slot = slot;
            held.waiting = waiting;
        } else {
            held.put(overlay);
        }
        held.water = water;
        if retires_stored {
            let old = held.stored.take();
            held.dropper.drop_later(old);
        }
        held.indexes = indexes;
        if held.settings != settings {
            held.count += 1;
        }
        let removed: Vec<_> = held
            .changes
            .extract_if(.., |step, _| !power::has_step(&settings, *step))
            .collect();
        if !removed.is_empty() {
            held.dropper.drop_later(Some(removed));
        }
        let has_stage = |stage: &bvw_terrain_core::precompute::Stage| {
            use bvw_terrain_core::precompute::Stage;
            !matches!(stage, Stage::StreamPower(step) if !power::has_step(&settings, *step))
        };
        held.stage_times.retain(|stage, _| has_stage(stage));
        held.whole_times.retain(|stage, _| has_stage(stage));
        self.costs.settle(&settings);
        held.settings = settings;
        // The cue maps' readings, worked out again off this thread where
        // the settings change what they're worked out from.
        self.rework_readings_later(&held);
        Ok(())
    }

    /// Returns the settings it holds, as last handed over.
    pub fn settings(&self) -> TerrainSettings {
        self.held
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .settings
            .clone()
    }

    /// Returns how many kept values were clamped in the columns worked out
    /// under the settings, and in the fill column.
    pub fn clamped(&self) -> ClampedValues {
        self.shared.clamped()
    }
}

/// Returns the game's indexes of the materials `settings` name, bound
/// through `materials` with `bind`, or every reason the settings are
/// refused.
fn accepted<I: Copy>(
    settings: &TerrainSettings,
    materials: &MaterialTable,
    bind: &Binding<I>,
) -> Result<MaterialIndexes<I>, Vec<TerrainRefusal>> {
    let mut refusals = Vec::new();
    if !settings.algorithm_version.is_made() {
        refusals.push(TerrainRefusal::AlgorithmVersion(settings.algorithm_version));
    }
    refusals.extend(
        settings
            .check(Some(materials))
            .into_iter()
            .map(TerrainRefusal::Problem),
    );
    if refusals.is_empty() {
        refusals.extend(
            unavailable_stream_power_grids(settings).map(TerrainRefusal::StreamPowerGrid),
        );
    }
    if !refusals.is_empty() {
        return Err(refusals);
    }
    MaterialIndexes::bind(settings, materials, bind)
}

/// Returns what a terrain over live columns answers from under accepted
/// `settings`, whose materials' indexes are `indexes`, with the painted
/// maps' cells `painted`: no tile yet, and every hint slot empty, with each
/// tile's pieces timed into `costs`, reading the stored columns in `stored`
/// where they're current. It waits while `painted` lacks a painted map the
/// settings list. It refuses them when their hint tables can't be
/// allocated.
fn state<I: Copy>(
    settings: &TerrainSettings,
    indexes: &MaterialIndexes<I>,
    costs: &Arc<Costs>,
    painted: &Painted,
    (changes, water): (&Changes, &WaterState),
    stored: &Arc<StoredSlot>,
    dropper: &Dropper,
) -> Result<State<I>, Vec<TerrainRefusal>> {
    let rectangle = &settings.rectangle;
    let hints = HintTables::new(
        [rectangle.from.x, rectangle.from.z],
        [rectangle.to.x, rectangle.to.z],
    )
    .map_err(|too_large| {
        vec![TerrainRefusal::HintTables {
            bytes: too_large.bytes,
        }]
    })?;
    let materials = Materials::new(settings);
    let source = LiveSource {
        surface: Some(water.surface(settings, &painted.maps(settings), changes)),
        water: water.preview(settings),
        materials,
        hints,
        waiting: painted.waits_for(settings),
        recorder: Recorder::new(costs, settings),
        stored: Arc::clone(stored),
        dropper: dropper.clone(),
    };
    Ok(State::new(settings, indexes, source))
}
