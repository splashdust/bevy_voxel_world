//! Terrain generation
//!
//! This module turns column tiles into voxel lookups and uses bounds over
//! chunk columns to answer fill hints.

use std::any::Any;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, RwLock};

use bevy::math::IVec3;
use bevy_voxel_world::prelude::{
    ChunkAnswer, ChunkKey, FillHint, MeshLookup, StreamingReach, VoxelLookupFn,
    VoxelRange, VoxelWorldGenerator, WorldVoxel,
};
use bevy_voxel_world::world_file::KindOwner;
use bvw_terrain_core::caves::{CaveInputs, CaveReach, Caves, ChunkCaves};
use bvw_terrain_core::column::{
    Clamped, ColumnTile, KeptColumn, TILE_EDGE, highest_water_voxel,
};
use bvw_terrain_core::materials::{
    CellKind, ColumnMaterials, ColumnView, Materials, NearCaves, cell_kind, topmost,
};
use bvw_terrain_core::settings::{Fill, TerrainSettings};

use crate::hints::{self, HintBounds, Hinted};
use crate::materials::MaterialIndexes;
use crate::source::{ColumnSource, HeldColumns};
use crate::tiles::{TileCache, TileKey, Worked};

/// A terrain's generator: a [`VoxelWorldGenerator`] that answers each chunk
/// from the column tiles of its terrain column source.
///
/// It goes anywhere in a stack of generators, through `with_fallback`. Its
/// voxels, its skirts and its tiles are as the crate's docs say. It is
/// built with its source: [`Terrain::new`] builds one that reads a world
/// file through its kind owner, [`Terrain::owner`], and with `precompute`,
/// `Terrain::live` builds one over live columns, with the handle that
/// changes its settings, and `Terrain::precomputed` one over a
/// `PrecomputedTerrain`.
pub struct Terrain<I> {
    shared: Arc<Shared<I>>,
    /// Its kind owner, made the first time it's asked for, so that each
    /// call of [`owner`](Self::owner) gives the one owner.
    owner: OnceLock<KindOwner<I>>,
}

/// What a terrain shares with the handle that changes it.
pub(crate) struct Shared<I> {
    /// What the terrain answers from: replaced whole when its settings
    /// change, so a lookup made before keeps the one it was made from.
    /// None while a terrain of a world file waits for its kind owner to
    /// install, and once it installed a file with no terrain.
    state: RwLock<Option<Arc<State<I>>>>,
    /// The id of the hints of `state`, which `fill_hint` reads without a
    /// lock to tell whether the hints it last read are current: or
    /// [`WAITING`] or [`EMPTY`] while there's no state.
    current: AtomicU64,
    /// The ranges changed since the world last took them.
    invalidations: Mutex<Vec<VoxelRange>>,
    /// How many tiles the terrain has had its source fill, under any
    /// settings, for the tests.
    #[cfg(test)]
    pub tiles_filled: std::sync::atomic::AtomicUsize,
}

/// What a terrain answers from, under one set of settings.
pub(crate) struct State<I> {
    /// The terrain rectangle's `from`, inclusive, and `to`, exclusive.
    rectangle: [[i64; 2]; 2],
    /// What lies beyond the rectangle.
    fill: Fill,
    /// The fill column: every column beyond the rectangle.
    fill_column: KeptColumn,
    /// The fill column's soil layers' depths and rules' range ends and
    /// chances.
    fill_materials: ColumnMaterials,
    /// The soil layers, base material and material rules.
    materials: Materials,
    /// The enabled cave carvers.
    caves: Caves,
    /// The cave carvers' inputs of a chunk all of whose columns are the
    /// fill column.
    fill_caves: CaveInputs,
    /// The game's index of each of the materials' choices.
    choices: Vec<I>,
    /// The game's index of the water material.
    water: I,
    /// The game's indexes of the materials the settings name.
    indexes: MaterialIndexes<I>,
    /// The noise fields and value maps each column keeps, in a tile's
    /// order.
    fields: Vec<bvw_terrain_core::column::KeptInput>,
    /// Where the columns come from.
    source: Arc<dyn ColumnSource>,
    /// What `fill_hint` answers from.
    hints: Arc<Hints<I>>,
    /// The tiles worked out under these settings.
    tiles: Mutex<TileCache>,
    /// How many values were clamped in the tiles worked out, and in the
    /// fill column.
    clamped: Mutex<ClampedValues>,
}

/// What a terrain's `fill_hint` answers from, under one set of settings:
/// apart from its state's tiles, so that a thread holding it keeps nothing
/// large alive.
pub(crate) struct Hints<I> {
    /// Unique among every terrain's hints in the process.
    id: u64,
    /// The terrain rectangle's `from`, inclusive, and `to`, exclusive.
    rectangle: [[i64; 2]; 2],
    /// The fill column's hint bounds: its constants beyond the rectangle.
    fill: HintBounds,
    /// The game's index of the base material.
    base: I,
    /// The game's index of the water material.
    water: I,
    /// How deep and at what heights the enabled cave carvers reach, worked
    /// out once when the settings land.
    caves: CaveReach,
    /// Where the hint bounds within the rectangle come from.
    source: Arc<dyn ColumnSource>,
}

/// The next id of a terrain's hints.
static NEXT_HINTS: AtomicU64 = AtomicU64::new(1);

/// The `current` of a terrain waiting for its kind owner to install: it
/// answers every key `NotYet` and hints `Unknown`.
const WAITING: u64 = 0;

/// The `current` of a terrain whose kind owner installed a file with no
/// terrain: it answers and hints `Unset` everywhere.
const EMPTY: u64 = u64::MAX;

thread_local! {
    /// Caches the last set of hint bounds read by this thread.
    ///
    /// The main thread can ask for a hint on every chunk it visits. An atomic
    /// check of the current ID lets repeated lookups skip the lock. A change
    /// of terrain or settings makes the next lookup read the new bounds
    /// under the lock.
    static LAST_HINTS: RefCell<Option<(u64, Arc<dyn Any + Send + Sync>)>> =
        const { RefCell::new(None) };
}

impl<I: Copy> Hints<I> {
    /// Returns the hint bounds of the chunk column of `key`: the fill's
    /// constants where it lies wholly beyond the rectangle, read with no
    /// table, the source's where it lies wholly within, and both combined
    /// where it lies across the edge.
    pub fn bounds(&self, key: ChunkKey) -> HintBounds {
        let [first, end] = hints::footprint(key);
        let [from, to] = self.rectangle;
        let meets = (0..2).all(|axis| first[axis] < to[axis] && from[axis] < end[axis]);
        if !meets {
            return self.fill;
        }
        let min = key.min_voxel();
        let within = self.source.hint_bounds(key.lod_level, [min.x, min.z]);
        let inside =
            (0..2).all(|axis| from[axis] <= first[axis] && end[axis] <= to[axis]);
        match inside {
            true => within,
            false => within.hull(self.fill),
        }
    }

    /// Returns the fill hint of `key`, by the hint rule.
    fn hint(&self, key: ChunkKey) -> FillHint<I> {
        let bottom = i64::from(key.min_voxel().y);
        let top = bottom + i64::from(key.voxel_extent());
        match hints::rule(&self.bounds(key), bottom, top, &self.caves) {
            Hinted::Air => FillHint::Uniform(WorldVoxel::Unset),
            Hinted::Base => FillHint::Uniform(WorldVoxel::Solid(self.base)),
            Hinted::Water => FillHint::Uniform(WorldVoxel::Solid(self.water)),
            Hinted::Unknown => FillHint::Unknown,
        }
    }
}

/// How many kept values were clamped while a terrain's columns were worked
/// out: each didn't fit an `i32` of its fixed-point steps and kept the
/// nearest one, or was NaN and kept 0.
///
/// The fill column is one column, the same in every cell beyond the
/// terrain rectangle, so its count is its own, given once, never multiplied
/// by the cells it fills.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClampedValues {
    /// Over the cells within the terrain rectangle of every column tile
    /// worked out under the settings.
    pub tiles: Clamped,
    /// The fill column's own: its surface, when the fill height lies more
    /// than 8,388,608 voxels from 0.
    pub fill: Clamped,
}

#[cfg_attr(
    not(feature = "precompute"),
    allow(dead_code, reason = "only terrains built in code use these")
)]
impl<I: Copy> State<I> {
    /// Returns what a terrain answers from under `settings`, with
    /// `indexes` the game's indexes of the materials they name, reading its
    /// columns and its hint bounds from `source`.
    ///
    /// The fill column's constant hint bounds, which the hint rule reads
    /// beyond the rectangle, take its own base top with `floor`, in every
    /// build: see [`HintBounds::fill`].
    pub fn new(
        settings: &TerrainSettings,
        indexes: &MaterialIndexes<I>,
        source: impl ColumnSource,
    ) -> Self {
        let rectangle = &settings.rectangle;
        let rectangle = [
            [rectangle.from.x, rectangle.from.z],
            [rectangle.to.x, rectangle.to.z],
        ];
        let source: Arc<dyn ColumnSource> = Arc::new(source);
        let materials = Materials::new(settings);
        let fill_column = KeptColumn::fill(settings);
        let fill_materials = fill_materials(&materials, &fill_column);
        let fill_base_top = materials.base_top(fill_materials.view());
        let choices = materials
            .choices()
            .iter()
            .map(|id| indexes.index(*id))
            .collect();
        let base = indexes.index(settings.base_material);
        let water = indexes.index(settings.water.material);
        let caves = Caves::new(settings);
        let fill_caves = CaveInputs::uniform(&fill_column, caves.kept_inputs().len());
        let reach = caves.reach();
        Self {
            rectangle,
            fill: settings.fill,
            fill_column,
            fill_materials,
            materials,
            caves,
            fill_caves,
            choices,
            water,
            indexes: indexes.clone(),
            fields: bvw_terrain_core::column::kept_inputs(settings),
            source: Arc::clone(&source),
            hints: Arc::new(Hints {
                id: NEXT_HINTS.fetch_add(1, Ordering::Relaxed),
                rectangle,
                fill: HintBounds::fill(settings, fill_base_top),
                base,
                water,
                caves: reach,
                source,
            }),
            tiles: Mutex::default(),
            clamped: Mutex::new(ClampedValues {
                tiles: Clamped::default(),
                fill: KeptColumn::fill_clamped(settings),
            }),
        }
    }

    /// Returns the game's indexes of the materials the settings name.
    pub fn indexes(&self) -> &MaterialIndexes<I> {
        &self.indexes
    }

    /// Returns where its columns and hint bounds come from.
    #[cfg(feature = "precompute")]
    pub fn source(&self) -> &dyn ColumnSource {
        &*self.source
    }

    /// Takes from `old`, the state it follows under the same settings,
    /// every tile and every filled hint slot that lies wholly outside the
    /// rectangles of changed columns, whose ends are exclusive, and its
    /// counts of clamped values.
    #[cfg(feature = "precompute")]
    pub fn carry_from(&self, old: &State<I>, columns: &[[[i64; 2]; 2]]) {
        let meets = |least: [i64; 2], end: [i64; 2]| {
            columns.iter().any(|[from, to]| {
                (0..2).all(|axis| least[axis] < to[axis] && from[axis] < end[axis])
            })
        };
        // A tile's cells reach from a cell before its chunk column to one
        // past its end.
        let tiles = lock(&old.tiles).carried(|(level, first_column)| {
            let spacing = 1i64 << level;
            let least = first_column.map(|first| i64::from(first) - spacing);
            let end = least.map(|least| least + i64::from(TILE_EDGE) * spacing);
            !meets(least, end)
        });
        *lock(&self.tiles) = tiles;
        if let (Some(tables), Some(held)) =
            (self.source.hint_tables(), old.source.hint_tables())
        {
            tables.carry_from(held, &|level, first_column| {
                let least = first_column.map(i64::from);
                let end = least.map(|least| least + hints::chunk_column_size(level));
                !meets(least, end)
            });
        }
        *lock(&self.clamped) = *lock(&old.clamped);
    }

    /// Returns whether `column` lies within the terrain rectangle.
    fn contains(&self, column: [i64; 2]) -> bool {
        let [from, to] = self.rectangle;
        (0..2).all(|axis| from[axis] <= column[axis] && column[axis] < to[axis])
    }

    /// Returns whether any cell of the tile of the chunk column whose first
    /// column is `first_column`, at `level`, lies within the rectangle, its
    /// padding included.
    fn tile_meets_rectangle(&self, level: u8, first_column: [i32; 2]) -> bool {
        let spacing = 1i64 << level;
        let [from, to] = self.rectangle;
        (0..2).all(|axis| {
            let first = i64::from(first_column[axis]) - spacing;
            let last = first + i64::from(TILE_EDGE - 1) * spacing;
            first < to[axis] && from[axis] <= last
        })
    }

    /// Returns the tile `key` with its materials, kept, or worked out now
    /// by its source from what it `held` of it, and kept: the cache's lock
    /// is taken once, and a tile being worked out by another lookup is
    /// waited for rather than worked out twice.
    ///
    /// None where the source couldn't fill it, as when a region of columns
    /// it reads fails to decode: then its chunk column is invalidated at
    /// every height, so that each of its keys asks again, and is answered
    /// `NotYet`, a hole.
    fn tile(
        &self,
        shared: &Shared<I>,
        key: TileKey,
        held: HeldColumns,
    ) -> Option<Arc<Worked>> {
        let slot = lock(&self.tiles).slot(key);
        slot.get_or_init(|| {
            let (level, first_column) = key;
            let mut tile = ColumnTile::new(
                level,
                first_column,
                self.fields.clone(),
                self.fill_column,
            );
            if self.source.fill(&mut tile, held).is_err() {
                lock(&shared.invalidations).push(chunk_column_range(level, first_column));
                return None;
            }
            lock(&self.clamped).tiles.add(tile.clamped());
            #[cfg(test)]
            shared
                .tiles_filled
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let materials = self.materials.tile(&tile);
            Some(Arc::new(Worked { tile, materials }))
        })
        .clone()
    }
}

/// Returns the voxels of the chunk column whose first column is
/// `first_column`, at `level`, at every height.
fn chunk_column_range(level: u8, first_column: [i32; 2]) -> VoxelRange {
    let end = |first: i32| {
        let end = i64::from(first) + hints::chunk_column_size(level);
        end.min(i64::from(i32::MAX)) as i32
    };
    VoxelRange::new(
        IVec3::new(first_column[0], i32::MIN, first_column[1]),
        IVec3::new(end(first_column[0]), i32::MAX, end(first_column[1])),
    )
}

/// Returns the fill column's soil layers' depths and rules' range ends and
/// chances under `materials`: its noise fields read 0, as a tile's cells
/// that hold it do.
pub(crate) fn fill_materials(
    materials: &Materials,
    fill: &KeptColumn,
) -> ColumnMaterials {
    materials.column(fill, &vec![0.0; materials.kept_inputs().len()])
}

#[cfg_attr(
    not(feature = "precompute"),
    allow(dead_code, reason = "only terrains built in code use these")
)]
impl<I: Copy + Send + Sync + 'static> Terrain<I> {
    /// Returns a terrain answering from `state`, and what it shares with
    /// its handle.
    pub(crate) fn with_state(state: State<I>) -> (Self, Arc<Shared<I>>) {
        let shared = Arc::new(Shared {
            current: AtomicU64::new(state.hints.id),
            state: RwLock::new(Some(Arc::new(state))),
            invalidations: Mutex::default(),
            #[cfg(test)]
            tiles_filled: Default::default(),
        });
        (Self::with_shared(Arc::clone(&shared)), shared)
    }

    /// Returns a terrain answering from what `shared` holds.
    pub(crate) fn with_shared(shared: Arc<Shared<I>>) -> Self {
        Self {
            shared,
            owner: OnceLock::new(),
        }
    }

    /// Returns what the terrain shares with its handle and its owner.
    pub(crate) fn shared_state(&self) -> &Arc<Shared<I>> {
        &self.shared
    }

    /// Returns the place of its kind owner.
    pub(crate) fn owner_cell(&self) -> &OnceLock<KindOwner<I>> {
        &self.owner
    }

    /// Returns what the terrain shares with its handle, for the tests.
    #[cfg(all(test, feature = "precompute"))]
    pub(crate) fn shared(&self) -> &Arc<Shared<I>> {
        &self.shared
    }
}

#[cfg_attr(
    not(feature = "precompute"),
    allow(dead_code, reason = "only terrains built in code use these")
)]
impl<I> Shared<I> {
    /// Returns a terrain's shared state that waits for its kind owner to
    /// install.
    pub fn waiting() -> Self {
        Self {
            current: AtomicU64::new(WAITING),
            state: RwLock::new(None),
            invalidations: Mutex::default(),
            #[cfg(test)]
            tiles_filled: Default::default(),
        }
    }

    /// Returns what the terrain answers from now, which a terrain built
    /// with its settings always has.
    ///
    /// # Panics
    ///
    /// If the terrain has none, as a terrain of a world file before its
    /// kind owner installs.
    pub fn state(&self) -> Arc<State<I>> {
        self.state_now()
            .expect("a terrain built with its settings always answers from them")
    }

    /// Returns what the terrain answers from now, or none while it has
    /// nothing to answer from.
    pub fn state_now(&self) -> Option<Arc<State<I>>> {
        self.state
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Answers from `state` from now on, and invalidates every voxel, so
    /// that by the time the world takes the range, every lookup gives the
    /// new voxels.
    ///
    /// The new state's hint slots are all empty, so every slot is emptied
    /// before the world takes the range.
    pub fn replace(&self, state: State<I>) {
        self.answer_from(Some(state));
        lock(&self.invalidations).push(VoxelRange::EVERYTHING);
    }

    /// Answers from `state` from now on, and invalidates the voxels of
    /// `ranges` alone. `state` follows the current state, carrying over
    /// every tile and hint slot that lies wholly outside the changed ranges.
    #[cfg(feature = "precompute")]
    pub fn replace_within(
        &self,
        state: State<I>,
        ranges: impl IntoIterator<Item = VoxelRange>,
    ) {
        self.answer_from(Some(state));
        lock(&self.invalidations).extend(ranges);
    }

    /// Answers from `state` from now on, or `Unset` everywhere where it's
    /// none, invalidating nothing: the caller does. Returns whether the
    /// terrain answered keys before, from settings or as `Unset`, so that
    /// they're to be invalidated.
    pub fn answer_from(&self, state: Option<State<I>>) -> bool {
        let id = state.as_ref().map_or(EMPTY, |state| state.hints.id);
        *self.state.write().unwrap_or_else(PoisonError::into_inner) = state.map(Arc::new);
        self.current.swap(id, Ordering::AcqRel) != WAITING
    }

    /// Returns whether the terrain still answers from `state`: no change of
    /// settings has replaced it, and so emptied its hint slots.
    #[cfg(feature = "precompute")]
    pub fn answers_from(&self, state: &State<I>) -> bool {
        self.current.load(Ordering::Acquire) == state.hints.id
    }

    /// Returns how many hint slots the current state's source has filled,
    /// for the tests.
    #[cfg(test)]
    pub fn filled_hint_slots(&self) -> usize {
        self.state().source.filled_hint_slots()
    }

    /// Returns how many values were clamped under the current settings.
    pub fn clamped(&self) -> ClampedValues {
        *lock(&self.state().clamped)
    }
}

impl<I: Copy + Send + Sync + 'static> Shared<I> {
    /// Returns `answer` of the current hints, read without a lock while
    /// this thread last read the same hints.
    ///
    /// # Panics
    ///
    /// If the terrain has no state, as [`state`](Self::state) does.
    #[cfg(all(test, feature = "precompute"))]
    pub fn with_hints<R>(&self, answer: impl FnOnce(&Hints<I>) -> R) -> R {
        self.try_with_hints(answer)
            .expect("a terrain built with its settings always answers from them")
    }

    /// Returns `answer` of the current hints, read without a lock while
    /// this thread last read the same hints, or none while the terrain has
    /// no state.
    fn try_with_hints<R>(&self, answer: impl FnOnce(&Hints<I>) -> R) -> Option<R> {
        let current = self.current.load(Ordering::Acquire);
        LAST_HINTS.with(|last| {
            let mut last = last.borrow_mut();
            if let Some((id, hints)) = &*last
                && *id == current
                && let Some(hints) = hints.downcast_ref::<Hints<I>>()
            {
                return Some(answer(hints));
            }
            let hints = Arc::clone(&self.state_now()?.hints);
            let held: Arc<dyn Any + Send + Sync> = hints.clone();
            *last = Some((hints.id, held));
            Some(answer(&hints))
        })
    }

    /// Returns the fill hint of `key`: `Unknown` while the terrain waits
    /// for its kind owner, `Unset` once it installed a file with no
    /// terrain, and otherwise by the hint rule.
    fn hint(&self, key: ChunkKey) -> FillHint<I> {
        loop {
            match self.current.load(Ordering::Acquire) {
                WAITING => return FillHint::Unknown,
                EMPTY => return FillHint::Uniform(WorldVoxel::Unset),
                _ => {}
            }
            // The state may have gone between the two reads, as at a
            // reload that removed the terrain: read `current` again.
            if let Some(hint) = self.try_with_hints(|hints| hints.hint(key)) {
                return hint;
            }
        }
    }
}

impl<I: Copy + Send + Sync + 'static> Terrain<I> {
    fn lookup<T>(
        &self,
        key: ChunkKey,
        answer: impl Fn(WorldVoxel<I>, u16) -> T + Send + 'static,
    ) -> ChunkAnswer<Box<dyn FnMut(IVec3) -> T + Send>> {
        let Some(state) = self.shared.state_now() else {
            return match self.shared.current.load(Ordering::Acquire) {
                EMPTY => {
                    ChunkAnswer::Voxels(Box::new(move |_| answer(WorldVoxel::Unset, 0)))
                }
                _ => ChunkAnswer::NotYet,
            };
        };
        let min = key.min_voxel();
        let level = key.lod_level;
        let first_column = [min.x, min.z];
        let meets = state.tile_meets_rectangle(level, first_column);
        // What the source holds of the tile, for the lookup to fill it
        // from: the regions of columns it reads, which it keeps.
        let mut held = match meets {
            true => match state.source.tile(level, first_column) {
                Some(held) => Some(held),
                None => return ChunkAnswer::NotYet,
            },
            false => None,
        };
        let shared = Arc::clone(&self.shared);
        let chunk = VoxelRange::of_chunk(key);
        let mut tile: Option<Option<Arc<Worked>>> = None;
        // Each of the chunk's 32 × 32 columns' choices, its 32 cells from
        // the bottom up, worked out as runs down the column when the
        // column's first solid cell is asked for.
        let mut columns = ChunkColumns::default();
        // The chunk's caves, with the carvers' inputs they were worked out
        // over.
        let mut carved: Option<(CaveInputs, ChunkCaves)> = None;
        ChunkAnswer::Voxels(Box::new(move |position: IVec3| {
            // The padding: a skirt, `Unset`, except where the terrain holds
            // water there.
            let padding = !chunk.contains(position);
            // The cell holding the position, and its minimum corner's
            // height: a coarse cell is what level 0 is there.
            let cell = |along: i32, from: i32| ((along - from) >> level) + 1;
            let cell = [cell(position.x, min.x), cell(position.z, min.z)];
            if !cell.iter().all(|c| (0..TILE_EDGE as i32).contains(c)) {
                return answer(WorldVoxel::Unset, 0);
            }
            let cell = cell.map(|c| c as u32);
            let corner_y = (position.y >> level) << level;
            let worked = match meets {
                true => {
                    let worked = tile.get_or_insert_with(|| {
                        let held = held.take().unwrap_or_default();
                        state.tile(&shared, (level, first_column), held)
                    });
                    // A tile its source couldn't fill is a hole, answered
                    // `NotYet` once its chunks ask again.
                    match worked.as_deref() {
                        Some(worked) => Some(worked),
                        None => return answer(WorldVoxel::Unset, 0),
                    }
                }
                false => None,
            };
            let at = worked
                .map(|worked| worked.tile.cell_column(cell))
                .filter(|column| state.contains(*column));
            let (column, view) = match (worked, at) {
                (Some(worked), Some(_)) => {
                    (*worked.tile.column(cell), worked.materials.column(cell))
                }
                _ if state.fill == Fill::Floor => {
                    (state.fill_column, state.fill_materials.view())
                }
                _ => return answer(WorldVoxel::Unset, 0),
            };
            // The cut: a cell is solid when its minimum corner's voxel's
            // centre lies below the surface, and then its topmost voxel
            // gives its material. Water stands above it, and in the
            // padding too.
            let bed = match cell_kind(&column, level, corner_y) {
                CellKind::Unset => return answer(WorldVoxel::Unset, 0),
                CellKind::Water => {
                    // A coarse cell can contain the highest water voxel well
                    // below its upper face. Preserve that voxel's exact top.
                    let drop = column
                        .highest_water_voxel()
                        .filter(|y| (*y >> level) == (corner_y >> level))
                        .map_or(0, |y| ((1 << level) - 1 - (y - corner_y)) as u16);
                    return answer(WorldVoxel::Solid(state.water), drop);
                }
                _ if padding => return answer(WorldVoxel::Unset, 0),
                CellKind::Bed => true,
                CellKind::Solid => false,
            };
            let k = ((position.y - min.y) >> level) as usize;
            // The column's own place: a coarse cell a river runs through
            // takes the river's column, whose position its chance hashes
            // and cave inputs use.
            let corner = |along: i32| (along >> level) << level;
            let own = [
                corner(position.x) + column.river_offset[0],
                corner(position.z) + column.river_offset[1],
            ];
            let moved = column.river_offset != [0, 0];
            // The caves: worked out for the whole chunk when its first
            // solid cell is asked for, over the samples its cave band
            // reaches. A coarse cell is carved where level 0 is at its
            // minimum corner, or its river column's. The cave shield keeps
            // its voxels solid.
            let chunk_min = [min.x, min.y, min.z];
            let sample = [cell[0] as usize - 1, cell[1] as usize - 1];
            if !state.caves.carve_nothing() {
                let (inputs, caves) = carved.get_or_insert_with(|| {
                    let inputs = match worked {
                        Some(worked) => {
                            CaveInputs::of_tile(&worked.tile, state.caves.kept_inputs())
                        }
                        None => state.fill_caves.clone(),
                    };
                    let caves = state.caves.chunk(&inputs, level, chunk_min);
                    (inputs, caves)
                });
                let here = match moved {
                    true => state.caves.carves(
                        &inputs.column(sample, state.caves.kept_inputs()),
                        [own[0], corner_y, own[1]],
                    ),
                    false => caves.carved([sample[0], k, sample[1]]),
                };
                if here && !column.shields(corner_y) {
                    return answer(WorldVoxel::Air, 0);
                }
            }
            // Whether a level-0 voxel of the cell's column is cave air: from
            // the chunk's caves at its samples, and alone elsewhere. Without
            // carvers that can carve, the materials never ask.
            let mut air = |y: i32| match &carved {
                Some((inputs, caves)) => {
                    !column.shields(y)
                        && match moved {
                            true => state.caves.carves(
                                &inputs.column(sample, state.caves.kept_inputs()),
                                [own[0], y, own[1]],
                            ),
                            false => state.caves.carves_in_column(
                                caves, inputs, level, chunk_min, sample, y,
                            ),
                        }
                }
                None => false,
            };
            let choice = match bed {
                true => columns.bed(&state.materials, view, own, cell, &mut air),
                false => columns.choice(
                    &state.materials,
                    view,
                    own,
                    cell,
                    min.y,
                    level,
                    k,
                    &mut air,
                ),
            };
            answer(WorldVoxel::Solid(state.choices[choice as usize]), 0)
        }))
    }
}

impl<I: Copy + Send + Sync + 'static> VoxelWorldGenerator<I> for Terrain<I> {
    fn chunk(&self, key: ChunkKey) -> ChunkAnswer<VoxelLookupFn<I>> {
        self.lookup(key, |voxel, _| voxel)
    }

    fn chunk_for_mesh(&self, key: ChunkKey) -> ChunkAnswer<MeshLookup<I>> {
        match self.lookup(key, |voxel, drop| (voxel, drop)) {
            ChunkAnswer::Voxels(lookup) => {
                ChunkAnswer::Voxels(MeshLookup::LoweredTops(lookup))
            }
            ChunkAnswer::NotYet => ChunkAnswer::NotYet,
        }
    }

    /// Hints each chunk by the hint rule, from its chunk column's hint
    /// bounds at its LOD level: `Uniform(Unset)` where its whole level-0
    /// extent lies above the highest surface and water top, the base
    /// material where it lies below the base top, and `Unknown` otherwise.
    fn fill_hint(&self, key: ChunkKey) -> FillHint<I> {
        self.shared.hint(key)
    }

    /// Hands the keys the terrain is asked about to its source, which keeps
    /// the regions of columns they read resident, as a world file's does.
    fn want(&self, wanted: &[ChunkKey]) {
        if let Some(state) = self.shared.state_now() {
            state.source.want(wanted);
        }
    }

    /// Hands the world's streaming reach to the terrain's source.
    fn reach(&self, reach: &StreamingReach) {
        if let Some(state) = self.shared.state_now() {
            state.source.reach(reach);
        }
    }

    fn take_invalidations(&self) -> Vec<VoxelRange> {
        std::mem::take(&mut *lock(&self.shared.invalidations))
    }
}

/// The choices of a chunk's columns, each worked out as runs down the
/// column the first time one of its cells is asked for.
#[derive(Default)]
struct ChunkColumns {
    /// Each column's 32 choices from the bottom up, x fastest, then z:
    /// allocated when the first is asked for.
    choices: Vec<u32>,
    /// Whether each column's choices are worked out.
    done: Vec<bool>,
    /// The heights of the topmost voxels of a column's solid cells, from
    /// the bottom up, reused from column to column.
    ys: Vec<i32>,
    /// Their depths below a cave and heights above a cave, reused from
    /// column to column.
    near: Vec<NearCaves>,
    /// Each column's bed choice, worked out when asked for.
    bed: Vec<Option<u32>>,
}

impl ChunkColumns {
    /// Returns the choice of the cell under the one that holds the highest
    /// water voxel of the column in `cell`: the bed's, which the voxel just
    /// below the surface has, at `at`, worked out as if it were solid.
    fn bed(
        &mut self,
        materials: &Materials,
        view: ColumnView<'_>,
        at: [i32; 2],
        cell: [u32; 2],
        air: &mut dyn FnMut(i32) -> bool,
    ) -> u32 {
        const EDGE: usize = 32;
        if self.bed.is_empty() {
            self.bed = vec![None; EDGE * EDGE];
        }
        let column = (cell[1] as usize - 1) * EDGE + (cell[0] as usize - 1);
        if let Some(choice) = self.bed[column] {
            return choice;
        }
        let y = highest_water_voxel(view.surface());
        let mut near = [NearCaves::NONE];
        let near = match materials.scan_limits(view) {
            [0, 0] => None,
            _ => {
                materials.column_near_caves(view, &[y], air, &mut near);
                Some(&near[..])
            }
        };
        let mut choice = [0];
        materials.column_choices(view, at, &[y], near, &mut choice);
        self.bed[column] = Some(choice[0]);
        choice[0]
    }

    /// Returns the choice of the `k`th cell from the bottom of the column
    /// in `cell` of a chunk at `level` whose bottom is at `bottom`: the
    /// column at `at`, with `view` its materials, where `air` says whether
    /// its level-0 voxel at a height is cave air. The cell is solid.
    #[expect(clippy::too_many_arguments, reason = "a lookup's per-cell values")]
    fn choice(
        &mut self,
        materials: &Materials,
        view: ColumnView<'_>,
        at: [i32; 2],
        cell: [u32; 2],
        bottom: i32,
        level: u8,
        k: usize,
        air: &mut dyn FnMut(i32) -> bool,
    ) -> u32 {
        const EDGE: usize = 32;
        if self.done.is_empty() {
            self.choices = vec![0; EDGE * EDGE * EDGE];
            self.done = vec![false; EDGE * EDGE];
        }
        let column = (cell[1] as usize - 1) * EDGE + (cell[0] as usize - 1);
        let choices = &mut self.choices[column * EDGE..(column + 1) * EDGE];
        if !self.done[column] {
            self.done[column] = true;
            // Solid cells lie below every air cell of a column, so its
            // solid cells are the first few.
            self.ys.clear();
            let surface = view.surface();
            for j in 0..EDGE as i32 {
                match topmost(surface, level, bottom + (j << level)) {
                    Some(y) => self.ys.push(y),
                    None => break,
                }
            }
            let solid = self.ys.len();
            // The cave inputs as running counts down the column, or each
            // scanned from alone at coarse levels.
            let near = match materials.scan_limits(view) {
                [0, 0] => None,
                _ => {
                    self.near.clear();
                    self.near.resize(solid, NearCaves::NONE);
                    materials.column_near_caves(view, &self.ys, air, &mut self.near);
                    Some(&self.near[..])
                }
            };
            materials.column_choices(view, at, &self.ys, near, &mut choices[..solid]);
        }
        choices[k]
    }
}

/// Locks `mutex`, through a poisoning: everything behind the crate's locks
/// is whole between calls.
fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The fill column's base top, in every build: a game, built without
/// `precompute`, hints beyond the rectangle from the fill column's constant
/// hint bounds alone.
#[cfg(test)]
mod fill_base_top {
    use std::sync::Arc;

    use bvw_terrain_core::column::KeptColumn;
    use bvw_terrain_core::curve::{BuiltInInput, Curve, CurveForm, CurvePoint, Input};
    use bvw_terrain_core::materials::Materials;
    use bvw_terrain_core::settings::{Fill, SoilLayer};
    use bvw_terrain_core::{AlgorithmVersion, Setting, TerrainSettings};
    use bvw_world_file::materials::MaterialTable;
    use serde_json::Map;
    use uuid::Uuid;

    use super::{State, fill_materials};
    use crate::hints::HintBounds;
    use crate::materials::{Binding, MaterialIndexes};
    use crate::source::ColumnSource;
    use bvw_terrain_core::column::ColumnTile;

    /// A source with no columns and no hint bounds: the fill's hint bounds
    /// are the generator's own.
    struct NoSource;

    impl ColumnSource for NoSource {
        fn fill(
            &self,
            _tile: &mut ColumnTile,
            _held: crate::source::HeldColumns,
        ) -> Result<(), crate::source::TileFailed> {
            Ok(())
        }

        fn hint_bounds(&self, _level: u8, _first_column: [i32; 2]) -> HintBounds {
            HintBounds::NOTHING
        }

        #[cfg(feature = "precompute")]
        fn fill_hint_bounds(&self, _level: u8, _first_column: [i32; 2]) -> bool {
            false
        }

        #[cfg(feature = "precompute")]
        fn hinted_columns(&self) -> Vec<Vec<[i32; 2]>> {
            Vec::new()
        }

        fn filled_hint_slots(&self) -> usize {
            0
        }
    }

    /// Returns a points curve over `input` through `pairs`.
    fn curve(input: Input, pairs: &[(f64, f64)]) -> Setting {
        Setting::from(Curve {
            input,
            form: CurveForm::Points {
                points: pairs
                    .iter()
                    .map(|&(input, value)| CurvePoint {
                        input,
                        value: value.into(),
                        other_fields: Map::new(),
                    })
                    .collect(),
                repeat: false,
            },
            other_fields: Map::new(),
        })
    }

    /// With `floor`, the fill column's constant base top is the per-column
    /// base top of the fill column, under the bar-weight reference
    /// terrain's soil layers over the fixture's settings and rules, rounded
    /// down: and below the fill height by the soil layers' thickness there.
    /// Without the fixture's carvers, since with them its cave moss, on
    /// cave floors in every soil layer and the base, can match wherever its
    /// tunnels carve, at any depth, so there's no base top.
    #[test]
    fn the_fill_columns_base_top_is_its_per_column_base_top() {
        let materials = MaterialTable::parse(include_bytes!(
            "../../bvw_world_file/fixtures/terrain/objects/e349fbec2ef114b43739c27f531732ec3196ac07c9c44dfda64737550f33f80d.bin"
        ))
        .expect("the fixture's table reads");
        let mut settings = TerrainSettings::parse(
            include_bytes!(
                "../../bvw_world_file/fixtures/terrain/objects/9cc682959ae44d03cd7470fccb2ffa5dc7b078e7bc1565ae42c52f2e5d1aaa37.bin"
            ),
            AlgorithmVersion::LATEST,
            Some(&materials),
        )
        .expect("the fixture's settings read");
        let continents = settings.noise_fields[0].key;
        let soil_layer = |number: u128, material, thickness| SoilLayer {
            key: Uuid::from_u128(number),
            name: format!("Soil layer {number}"),
            enabled: true,
            material,
            thickness,
            other_fields: Map::new(),
        };
        let built_in = |input| Input::BuiltIn(input);
        settings.soil_layers = vec![
            soil_layer(
                421,
                13,
                curve(
                    built_in(BuiltInInput::SurfaceHeight),
                    &[(140.0, 0.0), (180.0, 2.0)],
                ),
            ),
            soil_layer(
                422,
                10,
                curve(
                    built_in(BuiltInInput::Slope),
                    &[(0.0, 3.0), (35.0, 2.0), (50.0, 0.0)],
                ),
            ),
            soil_layer(
                423,
                11,
                curve(Input::Key(continents), &[(-1.0, 3.0), (1.0, 6.0)]),
            ),
        ];
        settings.fill = Fill::Floor;
        settings.fill_height = -40.0;
        let carvers = std::mem::take(&mut settings.cave_carvers);
        let bind: Binding<u32> = Arc::new(|entry| Some(entry.id()));
        let indexes = MaterialIndexes::bind(&settings, &materials, &bind)
            .expect("every material binds");
        let state = State::new(&settings, &indexes, NoSource);

        let alone = Materials::new(&settings);
        let fill = KeptColumn::fill(&settings);
        let base_top = alone.base_top(fill_materials(&alone, &fill).view());
        assert_eq!(state.hints.fill.base_top, Some(base_top.floor() as i32));
        // The fill column is flat and its noise fields read 0: 0 of snow at
        // −40, 3 of topsoil and 4.5 of subsoil, unless a rule lowers it.
        assert!(base_top <= -47.5, "{base_top}");
        assert_eq!(state.hints.fill.lowest_surface, Some(-40));

        // With them, none.
        settings.cave_carvers = carvers;
        let state = State::new(&settings, &indexes, NoSource);
        assert_eq!(state.hints.fill.base_top, None);

        // With `none`, nothing beyond the rectangle.
        settings.fill = Fill::None;
        let state = State::new(&settings, &indexes, NoSource);
        assert_eq!(state.hints.fill, HintBounds::NOTHING);
    }
}
