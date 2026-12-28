//! Light solver
//!
//! This module works out the light of a level-0 chunk from what is within
//! light reach of it. [`LightTask`] runs the first solve of a chunk in its
//! chunk task, and [`relight`] runs the same solve again in a relight task.
//! Both read the 3×3×3 chunks around the chunk from the
//! [world view](super::view). [`solve_sky`] and [`solve_voxel`], or
//! [`solve_voxel_colors`] in a world with light colours, each fill a light
//! box from those chunks and run the [kernel](super::kernel) over it. The
//! result is a [`Solved`], which holds the [`ChunkLight`] and what landing it
//! needs.
//!
//! # Why a solve reads only voxels
//!
//! The light of a chunk is a pure function of the occupancy, light filters,
//! direct sky and emissive voxels of the 3×3×3 chunks around it. A solve reads them into a
//! light box for sky light and one for voxel light, each reaching the light
//! reach of that light past each face of the chunk. It never reads the light
//! of a neighbour. So the order chunks arrive in can't change the light of a
//! chunk, and no light outlives what made it.
//!
//! Sky light spreads from voxels with direct sky, each taken from the column
//! answer of its own chunk: see [`sky`](super::sky). Voxel light spreads from
//! emissive voxels. Light with no source in its light box does no work. A
//! solve can instead be given the voxels of its light box that have direct
//! sky as [`DirectSky::Cells`], so sky can enter a voxel from any side. A
//! solve can also be told to take no sky fill.
//!
//! # Which emissive voxels join a solve
//!
//! An emissive voxel joins a solve only if its light could reach the chunk in
//! the rounds it has left. The solve tells this from how far outside the chunk
//! the emissive voxel is along each axis:
//!
//! - With [`LightShape::Diamond`], every round is one face step, so the light
//!   gets there only if the sum of the three distances is no more than the
//!   rounds left.
//! - With [`LightShape::Round`], every even round moves light a voxel along
//!   every axis at once, so that sum would drop emissive voxels whose light
//!   does get there. The solve counts the rounds instead. Each even round left
//!   takes one off every distance, and the face steps of the other rounds must
//!   cover what is left.
//!
//! For example, light from an emissive voxel at level 15 has 14 rounds at
//! reach 14. Five voxels outside the chunk along every axis, the emissive
//! voxel is 15 face steps away, so with diamond spread its light never gets
//! there. With round spread its light has 7 even rounds, which cover all
//! three distances, so it does.
//!
//! Where no emissive voxel joins, voxel light isn't spread at all. This check,
//! the cull, costs a few additions per emissive voxel in the light box.
//!
//! The cull and the reach run below only decide whether to do work, so they
//! count a translucent voxel as open with no delay. Near light filters they
//! can keep an emissive voxel or a light colour whose light the filters hold
//! back, and the run then finds that it lights nothing. The runs themselves
//! delay light at every filter: see [`kernel`](super::kernel).
//!
//! # Light colours
//!
//! In a light box of more than one light colour, voxel light runs once per
//! light colour: see [`color`](super::color) for why. The emissive voxels of a
//! light colour can pass the cull and still have their light kept from the
//! chunk by solids. So when [`REACH_RUN_COLORS`] or more light colours pass
//! the cull, and `skip_unreached_colors` is on, the solve first runs the reach
//! run,
//! [`colors_reaching`]. The reach run runs the rounds of the kernel backwards
//! from the open voxels of the chunk, through the open voxels of the light
//! box. It finds exactly the light colours whose light reaches an open voxel
//! of the chunk, and only those light colours run.
//!
//! The reach run costs about one run, whatever the number of light colours.
//! It saves the most where solids keep many light colours from the chunk, as
//! in caves and rooms. Where every light colour reaches, it costs that one run
//! and saves nothing. With fewer light colours, the runs it could skip cost
//! less than it does. It never changes light.
//!
//! # Chunks that aren't loaded
//!
//! A neighbour that isn't loaded reads as solid: no light passes through it,
//! and it holds no sources. A solve can be told to read it as air instead,
//! with [`Missing`]. Air that a fill hint keeps from spawning reads as what
//! its hint says: see [`hinted`](super::hinted). Every solve of a world chunk
//! reads missing neighbours as solid, takes its direct sky from column
//! answers, and takes sky fill where the world has it.
//!
//! Nothing is kept for chunks that have retired. So the light beside a chunk
//! that isn't loaded, whether it hasn't arrived yet or has retired, can be
//! darker than the truth, but never brighter. The light of a chunk whose whole
//! light box is loaded is exact.
//!
//! The first solve of a chunk reads its neighbours from the world view as its
//! chunk task finds it. Neighbours that arrive later relight the chunk in a
//! relight task: see [`relight`](super::relight).
//!
//! # References
//!
//! - [Veloren, terrain mesher](https://gitlab.com/veloren/veloren/-/blob/master/voxygen/src/mesh/terrain.rs)
//!   works the light of a chunk out again for each mesh, from the voxels in a
//!   halo around the chunk.
//! - [rustcraft, lighting notes](https://github.com/ArturTrumpfheller/rustcraft/blob/main/docs/LIGHTING.md)
//!   works the light of a region out again from a halo as wide as the reach of
//!   light, reading voxels it doesn't know as solid.
//! - [tesserae, light propagation](https://github.com/mkappworks-dev/tesserae/pull/3)
//!   found that solving a chunk again from the light of its neighbours can't
//!   take light away, since each of two chunks can hold up the light of the
//!   other. So a solve here reads only voxels.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::LocalKey;
use std::time::Duration;

use bevy::platform::time::Instant;
use bevy::prelude::*;

use super::color::{
    unpack, ChunkColor, ComponentMixer, EmissionTable, Emitter, RunMixer,
    COMPONENT_COLORS, WHITE,
};
use super::config::LightPrecision;
use super::config::LightShape;
use super::faces::{could_reach_sooner, run_hashes, BorderLevels, Face, FaceHashes};
use super::fill::seed::{CellsAround, FillSeeds, Seeding};
use super::fill::{FillCells, CELL};
use super::filter::{hand_off_rounds, FilterTable, Pass};
use super::inputs::{EmissiveVoxel, LightInputs, Occupancy, Rescan};
use super::kernel::{
    hash_direct_faces, LightBox, Plane, Row, Seed, TwoWords, Waiting, HAND_OFF,
    MAX_ONE_WORD_REACH,
};
use super::levels::{LevelScale, LightLevels};
use super::sky::{ColumnAnswer, SkyFound, SkyWalk, WalkCounters};
use super::slot::{
    own_faces_see, sky_color_slot_bytes, slot_bytes, ChunkBorders, FacesSee, OwnColors,
    SlotParts,
};
use super::view::{world_position, LightView, Missing, Snapshot};
use crate::chunk::{ChunkData, CHUNK_SIZE_I, CHUNK_SIZE_U};
use crate::grid::{GridId, GridKey};
use crate::translucency::LightFilter;
use crate::voxel::WorldVoxel;

const CHUNK: usize = CHUNK_SIZE_U as usize;

/// The sky light or the voxel light of a chunk, in steps of its precision.
///
/// It holds either one level for every open voxel, or a level per voxel as
/// one bit plane per bit of the level. The planes take 16 KiB at 16 steps and
/// 32 KiB at 256.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ChunkLevels {
    Uniform(u8),
    Planes(Box<[Plane]>),
}

impl ChunkLevels {
    /// The level at the chunk's voxel `x`, `y`, `z`, which must be open.
    pub fn at(&self, x: usize, y: usize, z: usize) -> u8 {
        match self {
            ChunkLevels::Uniform(level) => *level,
            ChunkLevels::Planes(planes) => planes
                .iter()
                .enumerate()
                .map(|(bit, plane)| ((plane[x + y * CHUNK] >> z & 1) as u8) << bit)
                .sum(),
        }
    }
}

/// A level-0 chunk's light, and what it keeps for its neighbours' solves.
#[derive(Debug)]
pub(crate) struct ChunkLight {
    pub inputs: Arc<LightInputs>,
    pub sky: ChunkLevels,
    pub voxel: ChunkLevels,
    /// The light colour of its voxel light.
    pub color: ChunkColor,
    /// The colour its sky light took from the light filters it passed:
    /// [`ChunkColor::White`] unless its light box ran three component runs
    /// of sky light.
    pub sky_color: ChunkColor,
    /// The levels of each light colour on the faces where light of two or
    /// more light colours lights the voxels of the chunk. The arrival
    /// comparison, [`could_reach_sooner`], reads them.
    pub borders: BorderLevels,
    /// The precision its levels are steps of: the world's when it was
    /// solved, which a change of precision leaves behind until it relights.
    pub precision: LightPrecision,
}

impl ChunkLight {
    /// Whether `other` holds the same levels and light colours as this light
    /// in every voxel. Their border levels may differ.
    pub fn same_light(&self, other: &ChunkLight) -> bool {
        self.precision == other.precision
            && self.sky == other.sky
            && self.voxel == other.voxel
            && self.color == other.color
            && self.sky_color == other.sky_color
    }

    /// Whether `other` is the [same light](Self::same_light) with the same
    /// border levels, so that landing `other` would change nothing the face
    /// neighbours of the chunk read.
    pub fn same_light_and_borders(&self, other: &ChunkLight) -> bool {
        self.same_light(other) && self.borders == other.borders
    }

    /// Whether only white light lights the chunk, if any light does.
    pub fn is_white(&self) -> bool {
        self.color == ChunkColor::White && self.borders.is_empty()
    }

    /// Returns the light at the voxel `local` of the chunk, which holds
    /// `voxel`:
    ///
    /// - An emissive voxel holds its own level and light colour, and no sky
    ///   light, whether it is opaque or translucent. That is what the cell of
    ///   an emissive voxel shows faces in its slot: see
    ///   [`put_lamp`](super::slot::put_lamp).
    /// - Any other opaque voxel holds no light.
    /// - A translucent voxel, of a material in `filters`, holds the light
    ///   leaving it, as an open voxel does.
    pub fn levels_at<I: Copy + PartialEq>(
        &self,
        local: UVec3,
        voxel: WorldVoxel<I>,
        emission: &EmissionTable<I>,
        filters: &FilterTable<I>,
    ) -> LightLevels {
        if let WorldVoxel::Solid(material) = voxel {
            let emitter = emission.get(material);
            if emitter.is_some() || filters.get(material).is_none() {
                return emitted(emission, emitter);
            }
        }
        self.open_levels_at(local.x as usize, local.y as usize, local.z as usize)
    }

    /// Returns the light at the open voxel `x`, `y`, `z` of the chunk.
    pub fn open_levels_at(&self, x: usize, y: usize, z: usize) -> LightLevels {
        LightLevels::of_steps(
            self.sky.at(x, y, z),
            self.voxel.at(x, y, z),
            self.precision,
        )
        .with_voxel_color(self.color.at(x, y, z))
        .with_sky_color(self.sky_color.at(x, y, z))
    }
}

/// Returns the light that an emissive voxel holds when its material gives
/// off `emitter`, with the light colour that `emission` names for it. A
/// voxel with no `emitter` is opaque and holds no light.
pub(crate) fn emitted<I: Copy + PartialEq>(
    emission: &EmissionTable<I>,
    emitter: Option<Emitter>,
) -> LightLevels {
    let Some(emitter) = emitter else {
        return LightLevels::new(0, 0);
    };
    LightLevels::new(0, emitter.level)
        .with_voxel_color(unpack(emission.color(emitter.material)))
}

/// What a world's chunk tasks need to solve light, shared by all of them.
#[derive(Clone)]
pub(crate) struct LightTaskSettings<I> {
    pub precision: LightPrecision,
    pub voxel_scale: LevelScale,
    /// The levels of sky light, or `None` with sky light off.
    pub sky_scale: Option<LevelScale>,
    pub shape: LightShape,
    /// Whether the world's chunks show their light, so a solve turns a
    /// chunk's light into the bytes of its slot.
    pub routed: bool,
    /// Each emissive material, its level and its light colour.
    pub emission: EmissionTable<I>,
    /// The light filter of each translucent material, which world chunks
    /// read as they build their inputs.
    pub filters: FilterTable<I>,
    pub counters: Arc<LightCounters>,
    /// Counts the world's changes to these settings, so light solved under
    /// older settings can be told apart as it lands.
    pub generation: u64,
    /// The `generation` of the last change to the sky rule.
    pub sky_generation: u64,
    /// The `generation` of the last change to the emissive list. A chunk's
    /// emissive voxels found before it are stale.
    pub emission_generation: u64,
    /// The `generation` of the last change to the light filters of the
    /// world. The light filters a chunk task found before it are stale.
    pub filter_generation: u64,
    /// Counts the changes to the emissive list of the world that changed only
    /// light colours and left every level alone.
    pub color_generation: u64,
    /// For each material index of `emission`, the `color_generation` of the
    /// last change that changed only its light colour. It is 0 where no such
    /// change came after the last change to the emissive list that moved a
    /// level or a material.
    pub recolored: Arc<[u64]>,
    /// The cells of the world's sky fill field, with sky light and sky fill
    /// on.
    pub fill: Option<FillCells>,
    /// Whether a solve whose light box still holds [`REACH_RUN_COLORS`] or
    /// more light colours after the cull first finds, with
    /// [`colors_reaching`], which of them reach the chunk, and runs only
    /// those.
    pub skip_unreached_colors: bool,
}

/// Counts of light work in a world, for tests and benchmarks.
#[derive(Default)]
pub(crate) struct LightCounters {
    /// The chunks solved since a benchmark or test asked to record them, or
    /// `None` while nothing asks.
    pub solved_keys: std::sync::Mutex<Option<Vec<GridKey>>>,
    /// Chunks whose voxels were scanned for emissive voxels.
    pub emissive_scans: AtomicU64,
    pub solves: AtomicU64,
    /// Runs of voxel light of one light colour each, in solves where the
    /// chunks around the chunk note emissive materials of two or more light
    /// colours, or hold a light filter with a colour. A solve with one light
    /// colour and no such filter runs as in a white world, and isn't counted.
    pub color_runs: AtomicU64,
    /// Of those, the component runs that light was handed on to at a light
    /// filter with a colour.
    pub component_runs: AtomicU64,
    /// Runs of sky light of one colour component each, three in every solve
    /// whose light box holds a light filter with a colour or takes direct
    /// sky through one. A solve that runs sky light once isn't counted.
    pub sky_component_runs: AtomicU64,
    /// Runs of [`colors_reaching`], each on a light box that still held
    /// [`REACH_RUN_COLORS`] or more light colours after the cull, with
    /// `skip_unreached_colors` on.
    pub reach_runs: AtomicU64,
    /// Light colours whose runs were skipped, because a reach run found that
    /// none of their light reaches the chunk.
    pub colors_skipped: AtomicU64,
    /// Solves of voxel light that spread none, because no emissive voxel
    /// around the chunk could light it. Only solves whose chunks around the
    /// chunk hold an emissive voxel count.
    pub voxel_boxes_culled: AtomicU64,
    /// Time spent solving, in nanoseconds, summed over every chunk task.
    pub solve_nanos: AtomicU64,
    /// Time spent reading the world view before solving, in nanoseconds,
    /// summed over every chunk task and relight task.
    pub snapshot_nanos: AtomicU64,
    /// Relight tasks started.
    pub relights: AtomicU64,
    /// Of those, the relight tasks started for sub-grid chunks.
    #[cfg(feature = "sub_grids")]
    pub sub_grid_relights: AtomicU64,
    /// Sub-grid chunks solved in their chunk tasks. A sub-grid's commit
    /// leaves its chunks' solves to relights, so this counts only chunks
    /// that got no inputs from a commit.
    #[cfg(feature = "sub_grids")]
    pub sub_grid_chunk_solves: AtomicU64,
    /// Time relight tasks spent, from reading the world view to the end of
    /// their solve, in nanoseconds.
    pub relight_nanos: AtomicU64,
    /// Relight tasks started for light entries.
    pub entry_relights: AtomicU64,
    /// Time relight tasks for light entries spent, in nanoseconds.
    pub entry_relight_nanos: AtomicU64,
    /// Main-thread time spent landing light and starting relights, in
    /// nanoseconds.
    pub main_thread_nanos: AtomicU64,
    /// The most main-thread time spent landing light and starting relights
    /// in one frame, in nanoseconds.
    pub max_frame_nanos: AtomicU64,
    /// The most time relights ran on the main thread in one frame, in
    /// nanoseconds. Relights run there only on WASM.
    pub max_relight_frame_nanos: AtomicU64,
    /// The longest relight run on the main thread, in nanoseconds.
    pub max_relight_nanos: AtomicU64,
    /// Time chunk tasks spent working out their column answers, in
    /// nanoseconds.
    pub column_nanos: AtomicU64,
    pub walks: WalkCounters,
    /// Sky probes started.
    pub probes: AtomicU64,
    /// Voxel lookups sky probes made.
    pub probe_lookups: AtomicU64,
    /// Sky probes whose mask was thrown away, because their position was
    /// edited while they ran or the sky record was emptied.
    pub probes_discarded: AtomicU64,
    /// Coarse chunks solved, in their chunk tasks.
    pub coarse_solves: AtomicU64,
    /// Time coarse chunk tasks spent solving light, walks included, in
    /// nanoseconds.
    pub coarse_nanos: AtomicU64,
    /// Voxel lookups coarse chunks' walks made.
    pub coarse_lookups: AtomicU64,
    /// Solves that seeded sky fill.
    pub fill_seeded: AtomicU64,
    /// Time solves spent seeding sky fill, from the cells around the chunk
    /// to the end of the 7-voxel run, in nanoseconds. Filling the box's open
    /// and lit rows, which every solve of sky light does, isn't counted.
    pub fill_seed_nanos: AtomicU64,
    /// Relights started because a sky fill cell changed.
    pub fill_relights: AtomicU64,
    /// Of those, the relights that stopped before solving because the
    /// chunk's seeds were the ones its light was solved from.
    pub fill_relights_skipped: AtomicU64,
    /// Main-thread time spent updating the sky fill field, in nanoseconds.
    pub fill_update_nanos: AtomicU64,
    /// Main-thread time spent on sky fill in all, from collecting fill
    /// probes to marking chunks to relight, in nanoseconds.
    pub fill_main_thread_nanos: AtomicU64,
    /// Fill probes started.
    pub fill_probes: AtomicU64,
    /// Voxel lookups fill probes made.
    pub fill_probe_lookups: AtomicU64,
    /// Walks `light_at` ran on request, where nothing renders.
    pub requests: super::request::RequestCounters,
}

/// The 3×3×3 chunk positions around a chunk, at
/// `(x + 1) + (y + 1) × 3 + (z + 1) × 9` for offsets from -1 to 1.
pub(crate) type Neighbourhood = [Option<Arc<LightInputs>>; 27];

/// A plane of voxels for each chunk position of a [`Neighbourhood`], at the
/// same index, or `None` where none is set.
pub(crate) type DirectCells = [Option<Box<Plane>>; 27];

/// Where a solve finds the voxels of its box that have direct sky.
pub(crate) enum DirectSky {
    /// In the column answer of each chunk: in each column the answer lets
    /// sky light into, the voxels from the top of the chunk down to the first
    /// opaque voxel. Light filters on the way delay it by the rounds their
    /// summed drops make. Sky light only enters going down the -Y of the
    /// grid.
    Columns,
    /// In these cells, worked out before the solve, which can give a voxel
    /// direct sky from any side: the cells at full strength, and the cells
    /// that light filters delay, by the rounds of their delay, fewest first.
    /// Every cell set must be open. A column answer adds nothing to them.
    Cells(Box<DirectCells>, Vec<(u32, Box<DirectCells>)>),
    /// Cells as [`Cells`](Self::Cells) gives them, one set for each colour
    /// component, red, green and blue, where some voxel takes direct sky
    /// through light filters with a colour. Each component drops by its own
    /// drops, so sky light runs once for each.
    #[cfg(feature = "sub_grids")]
    Components(Box<[CellSky; 3]>),
}

impl DirectSky {
    /// Whether some voxel takes this direct sky through a light filter with a
    /// colour, in cells.
    fn takes_colored_cells(&self) -> bool {
        #[cfg(feature = "sub_grids")]
        if let DirectSky::Components(_) = self {
            return true;
        }
        false
    }
}

/// The direct sky of [`DirectSky::Cells`]: the cells at full strength, and
/// the cells that light filters delay, by the rounds of their delay.
#[cfg(feature = "sub_grids")]
pub(crate) type CellSky = (Box<DirectCells>, Vec<(u32, Box<DirectCells>)>);

/// How a solve of the chunk at `key` reads its box: how it reads positions
/// holding nothing, and whether it takes sky fill.
///
/// A world chunk reads missing chunks as solid and takes sky fill. A
/// sub-grid's chunk reads its grid's missing chunks as air and takes no sky
/// fill.
fn reading(key: GridKey) -> (Missing, bool) {
    if key.is_world() {
        (Missing::Solid, true)
    } else {
        (Missing::Air, false)
    }
}

/// Where the solve of the chunk at `key`, whose own inputs are `inputs`,
/// finds direct sky in the box `snapshot` read, with sky light on.
///
/// A world chunk takes it from column answers. A sub-grid's chunk takes it
/// from its enclosure where the snapshot holds its grid's line record: see
/// the `enclosure` module. Otherwise every open voxel of its own
/// has direct sky, so its own sky is the top level everywhere.
fn direct_sky(
    key: GridKey,
    snapshot: &Snapshot,
    inputs: &LightInputs,
    reach: u32,
) -> DirectSky {
    if key.is_world() {
        return DirectSky::Columns;
    }
    #[cfg(feature = "sub_grids")]
    if let Some(lines) = &snapshot.lines {
        return super::sub_grid::enclosure::direct_cells(
            &snapshot.neighbours,
            inputs,
            key.position(),
            lines,
            reach,
        );
    }
    #[cfg(not(feature = "sub_grids"))]
    let _ = (snapshot, reach);
    let mut own: Box<Plane> = Box::new([0; CHUNK * CHUNK]);
    for (index, column) in own.iter_mut().enumerate() {
        *column = !inputs.opaque().column(index % CHUNK, index / CHUNK);
    }
    let mut cells: Box<DirectCells> = Box::new(std::array::from_fn(|_| None));
    cells[neighbour_index(IVec3::ZERO)] = Some(own);
    DirectSky::Cells(cells, Vec::new())
}

pub(crate) fn neighbour_index(offset: IVec3) -> usize {
    ((offset.x + 1) + (offset.y + 1) * 3 + (offset.z + 1) * 9) as usize
}

/// A finished solve: the chunk's light and what landing it needs.
pub(crate) struct Solved {
    pub light: Arc<ChunkLight>,
    pub faces: FaceHashes,
    /// The version of the light of each face neighbour that the solve
    /// compared against, by [`Face`]. It is `None` where the chunk had no
    /// neighbour, or where the solve compared nothing: only the chunk task of
    /// a world chunk compares.
    pub seen: [Option<u64>; 6],
    /// By [`Face`], whether the chunk's light could reach the neighbour sooner
    /// than the neighbour's light says, judged against the version in `seen`.
    pub reaches: [bool; 6],
    /// In a world showing its light, what the chunk's faces read from its
    /// own voxels.
    pub own: FacesSee,
    /// In a world showing its light, what the solve worked out for the slot
    /// of the chunk.
    pub slot: SlotParts,
    /// What a chunk task found out about the chunk's columns, with sky light
    /// on. A relight finds nothing.
    pub sky: Option<SkyFound>,
    /// The edit stamp of the chunk's position when its chunk task started,
    /// which its voxels reflect. 0 for a relight, which keeps the inputs it
    /// read.
    pub own_edits: u64,
    /// The world's edit frame when its chunk task started, or 0 for a
    /// relight: see [`LightSettings::edit_frame`](super::LightSettings).
    pub edit_frame: u64,
    /// The [generation](LightTaskSettings::generation) of the settings it was
    /// solved under.
    pub generation: u64,
    /// The [emission generation](LightTaskSettings::emission_generation) its
    /// inputs' emissive voxels were found under.
    pub emission: u64,
    /// The [colour generation](LightTaskSettings::color_generation) of the
    /// settings it was solved under.
    pub color_generation: u64,
    /// For a relight that found the chunk's emissive voxels again, the inputs
    /// it read from the world view, which its light's inputs replace.
    pub rescanned: Option<Arc<LightInputs>>,
    /// The hash of the sky fill seeds it was solved from, for a chunk that
    /// takes sky fill: see [`Seeding`].
    pub fill_seeds: Option<u64>,
    /// The inputs of the chunks and hinted air around the chunk as the solve
    /// read them, its own included.
    pub read: Box<Neighbourhood>,
}

impl Solved {
    /// The chunk's inputs as the world view held them when the solve read
    /// them.
    pub fn read_inputs(&self) -> &Arc<LightInputs> {
        self.rescanned.as_ref().unwrap_or(&self.light.inputs)
    }
}

/// A chunk task's part in solving light: the world's settings, its world view
/// and, with sky light on, what the chunk needs to work out its direct sky.
pub(crate) struct LightTask<I> {
    pub settings: Arc<LightTaskSettings<I>>,
    /// The grid of the chunk the task solves.
    pub grid: GridId,
    pub view: LightView,
    pub walk: Option<SkyWalk<I>>,
    /// The edit stamp of the chunk's position when the task started.
    pub own_edits: u64,
    /// The world's edit frame when the task started.
    pub edit_frame: u64,
}

impl<I: Copy + PartialEq + 'static> LightTask<I> {
    /// Works out the chunk's column answer, scans its voxels and solves its
    /// light, reading the chunks around it from the world view. `chunk` must be
    /// a level-0 chunk with the default data shape.
    pub fn solve(self, chunk: &ChunkData<I>) -> Solved {
        let settings = &self.settings;
        let (columns, found) = match self.walk {
            Some(walk) => {
                let started = Instant::now();
                let (columns, found) =
                    walk.answer(chunk, &settings.filters, &settings.counters.walks);
                settings
                    .counters
                    .column_nanos
                    .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
                (columns, Some(found))
            }
            None => (ColumnAnswer::none(), None),
        };
        let (inputs, scanned) =
            LightInputs::of(chunk, &settings.emission, &settings.filters, columns);
        if scanned {
            settings
                .counters
                .emissive_scans
                .fetch_add(1, Ordering::Relaxed);
        }
        let key = GridKey::new(self.grid, chunk.key);
        let (missing, take_fill) = reading(key);
        let seeding = seeding(settings, &inputs, key, take_fill);
        let snapshot = read_snapshot(&self.view, key, missing, settings);
        let direct = direct_sky_if_lit(settings, key, &snapshot, &inputs);
        // Only the arrival of a world chunk reads the comparison. A chunk of
        // a sub-grid relights none of its neighbours as its light lands.
        let compare = key.is_world();
        let mut solved = solve(
            key,
            snapshot,
            Arc::new(inputs),
            settings,
            seeding,
            direct,
            compare,
        );
        #[cfg(feature = "sub_grids")]
        if self.grid != GridId::WORLD {
            settings
                .counters
                .sub_grid_chunk_solves
                .fetch_add(1, Ordering::Relaxed);
        }
        solved.sky = found;
        solved.own_edits = self.own_edits;
        solved.edit_frame = self.edit_frame;
        solved
    }
}

/// A chunk task's part when the world view already holds light for the
/// chunk's voxels: a chunk re-meshed after a voxel edit, whose light the edit
/// relights on its own. The task skips its solve and works out only what the
/// chunk's new mesh needs from that light.
pub(crate) struct KeptTask<I> {
    pub settings: Arc<LightTaskSettings<I>>,
    pub light: Arc<ChunkLight>,
    /// The world's edit frame when the task started.
    pub edit_frame: u64,
}

/// The light a chunk task kept, as [`KeptTask`] reads it.
pub(crate) struct KeptLight {
    pub light: Arc<ChunkLight>,
    /// In a world showing its light, what the chunk's faces read from its
    /// own voxels.
    pub own: FacesSee,
    /// In a world showing its light, what the task worked out for the slot
    /// of the chunk.
    pub slot: SlotParts,
    pub edit_frame: u64,
}

impl<I> KeptTask<I> {
    pub fn solve(self) -> KeptLight {
        let own = if self.settings.routed {
            own_faces_see(&self.light)
        } else {
            FacesSee::default()
        };
        let slot = slot_parts(&self.settings, &self.light, &own);
        KeptLight {
            light: self.light,
            own,
            slot,
            edit_frame: self.edit_frame,
        }
    }
}

/// Solves the light of the chunk at `key` again from the world view, as a
/// relight does, reading the chunks around it on its grid. Returns `None` if
/// the chunk is no longer in the view.
///
/// With `rescan`, it first finds the chunk's emissive voxels again under the
/// world's emissive list, for a chunk whose emissive voxels were found under
/// an older one.
pub(crate) fn relight<I: Copy + PartialEq>(
    settings: &LightTaskSettings<I>,
    view: &LightView,
    key: GridKey,
    rescan: Option<Rescan<I>>,
    unless_seeds: Option<u64>,
) -> Option<Solved> {
    let read = view.read().chunks.get(&key)?.light.inputs.clone();
    let (inputs, rescanned) = match rescan {
        Some(rescan) => {
            if !settings.emission.is_empty() {
                settings
                    .counters
                    .emissive_scans
                    .fetch_add(1, Ordering::Relaxed);
            }
            let inputs = read.rescanned(key.position(), &rescan, &settings.emission);
            // A rescan that finds the same emissive voxels keeps the inputs
            // the world view holds. The solves around the chunk read those
            // inputs, and new ones would count as replaced when this light
            // lands, which relights those chunks for nothing.
            let inputs = if inputs.emissive == read.emissive {
                read.clone()
            } else {
                Arc::new(inputs)
            };
            (inputs, Some(read))
        }
        None => (read, None),
    };
    let (missing, take_fill) = reading(key);
    let seeding = seeding(settings, &inputs, key, take_fill);
    if let (Some(seeding), Some(solved_from)) = (&seeding, unless_seeds) {
        if seeding.hash == solved_from && rescanned.is_none() {
            settings
                .counters
                .fill_relights_skipped
                .fetch_add(1, Ordering::Relaxed);
            return None;
        }
    }
    let snapshot = read_snapshot(view, key, missing, settings);
    let direct = direct_sky_if_lit(settings, key, &snapshot, &inputs);
    let mut solved = solve(key, snapshot, inputs, settings, seeding, direct, false);
    solved.rescanned = rescanned;
    Some(solved)
}

/// The [`direct_sky`] of the chunk at `key`, worked out only with sky light
/// on. With it off no solve reads direct sky, so it gives the column answers,
/// which cost nothing to name.
fn direct_sky_if_lit<I>(
    settings: &LightTaskSettings<I>,
    key: GridKey,
    snapshot: &Snapshot,
    inputs: &LightInputs,
) -> DirectSky {
    let Some(scale) = &settings.sky_scale else {
        return DirectSky::Columns;
    };
    direct_sky(key, snapshot, inputs, scale.reach())
}

/// The sky fill seeds of the chunk at `key` with `inputs`, for a chunk
/// that takes sky fill in a world with sky light and sky fill on. A solve
/// that doesn't `take_fill` seeds none. Only the world has sky fill, so
/// another grid's chunk takes none either way.
fn seeding<I>(
    settings: &LightTaskSettings<I>,
    inputs: &LightInputs,
    key: GridKey,
    take_fill: bool,
) -> Option<Seeding> {
    if !take_fill {
        return None;
    }
    let (cells, scale) = (settings.fill.as_ref()?, settings.sky_scale.as_ref()?);
    let position = world_position(&key)?;
    if !inputs.touches_solid() {
        return None;
    }
    Some(Seeding::of(&read_cells(cells, position), scale))
}

fn read_snapshot<I>(
    view: &LightView,
    key: GridKey,
    missing: Missing,
    settings: &LightTaskSettings<I>,
) -> Snapshot {
    let started = Instant::now();
    let snapshot = Snapshot::read(&view.read(), key, missing);
    settings
        .counters
        .snapshot_nanos
        .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    snapshot
}

/// Solves the light of the chunk at `key`, whose own inputs are `inputs`,
/// among the chunks around it in `snapshot`. `seeding` holds its sky fill
/// seeds, and `direct` says where its light box finds direct sky.
///
/// With `compare`, it also compares the light with the light of each face
/// neighbour, for the arrival of the chunk: see [`Solved::reaches`]. A relight
/// doesn't compare, since its landing never reads the comparison.
fn solve<I>(
    key: GridKey,
    mut snapshot: Snapshot,
    inputs: Arc<LightInputs>,
    settings: &LightTaskSettings<I>,
    seeding: Option<Seeding>,
    direct: DirectSky,
    compare: bool,
) -> Solved {
    snapshot.neighbours[neighbour_index(IVec3::ZERO)] = Some(inputs.clone());
    let started = Instant::now();
    let fill_seeds = seeding.as_ref().map(|seeding| seeding.hash);
    let (sky, sky_faces, sky_color) = match &settings.sky_scale {
        Some(scale) => solve_sky(
            &snapshot.neighbours,
            snapshot.missing,
            direct,
            scale,
            settings.shape,
            seeding.as_ref(),
            &settings.counters,
        ),
        None => (ChunkLevels::Uniform(0), [0; 6], ChunkColor::White),
    };
    let colors = settings.emission.is_colored().then_some(&settings.emission);
    let (voxel, voxel_faces, color, borders) = if colors.is_some() {
        let (voxel, faces, color, borders) = solve_voxel_colors(
            &snapshot.neighbours,
            snapshot.missing,
            &settings.voxel_scale,
            settings.shape,
            &settings.emission,
            settings.skip_unreached_colors,
            &settings.counters,
        );
        // Only the arrival comparison reads border levels, and it never runs
        // for a chunk of a sub-grid: an edit relights every chunk of the grid
        // whose light can change.
        let borders = if key.is_world() {
            borders
        } else {
            BorderLevels::default()
        };
        (voxel, faces, color, borders)
    } else {
        let (voxel, faces) = solve_voxel(
            &snapshot.neighbours,
            snapshot.missing,
            &settings.voxel_scale,
            settings.shape,
            &settings.counters,
        );
        (voxel, faces, ChunkColor::White, BorderLevels::default())
    };
    let counters = &settings.counters;
    counters.solves.fetch_add(1, Ordering::Relaxed);
    if let Some(keys) = counters.solved_keys.lock().unwrap().as_mut() {
        keys.push(key);
    }
    counters
        .solve_nanos
        .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);

    let light = Arc::new(ChunkLight {
        inputs,
        sky,
        voxel,
        color,
        sky_color,
        borders,
        precision: settings.precision,
    });
    let faces = FaceHashes {
        sky: sky_faces,
        voxel: voxel_faces,
    };
    let mut seen = [None; 6];
    let mut reaches = [false; 6];
    for face in Face::ALL.into_iter().filter(|_| compare) {
        if let Some((neighbour, version)) = &snapshot.faces[face as usize] {
            seen[face as usize] = Some(*version);
            reaches[face as usize] = could_reach_sooner(
                &light,
                neighbour,
                face,
                &settings.voxel_scale,
                settings.sky_scale.as_ref(),
                colors,
            );
        }
    }
    let own = if settings.routed {
        own_faces_see(&light)
    } else {
        FacesSee::default()
    };
    let slot = slot_parts(settings, &light, &own);
    Solved {
        light,
        faces,
        seen,
        reaches,
        own,
        slot,
        sky: None,
        own_edits: 0,
        edit_frame: 0,
        generation: settings.generation,
        emission: settings.emission_generation,
        color_generation: settings.color_generation,
        rescanned: None,
        fill_seeds,
        read: Box::new(snapshot.neighbours),
    }
}

/// Returns what a solve works out for the slot of the chunk lit by `light`,
/// whose faces read `own` from its own voxels. In a world that doesn't show
/// its light, it returns nothing.
fn slot_parts<I>(
    settings: &LightTaskSettings<I>,
    light: &ChunkLight,
    own: &FacesSee,
) -> SlotParts {
    if !settings.routed {
        return SlotParts::default();
    }
    let colors = settings
        .emission
        .is_colored()
        .then(|| settings.emission.colors());
    SlotParts {
        bytes: own.needs_slot().then(|| slot_bytes(light)),
        own_colors: colors.map(|colors| OwnColors::of(light, colors)),
        sky_color_bytes: own
            .needs_sky_color_slot()
            .then(|| sky_color_slot_bytes(light)),
        borders: Some(ChunkBorders::of(light, colors)),
    }
}

thread_local! {
    /// Each thread's boxes, one per row width, kept between solves so a solve
    /// allocates no box.
    static ONE_WORD_BOX: RefCell<Option<LightBox<u64>>> = const { RefCell::new(None) };
    static TWO_WORD_BOX: RefCell<Option<LightBox<TwoWords>>> = const { RefCell::new(None) };
}

/// Solves voxel light for the chunk at the centre of `neighbours`, reading
/// the positions that hold nothing as `missing` says. Returns it with its
/// face hashes, indexed by [`Face`].
pub(crate) fn solve_voxel(
    neighbours: &Neighbourhood,
    missing: Missing,
    scale: &LevelScale,
    shape: LightShape,
    counters: &LightCounters,
) -> (ChunkLevels, [u64; 6]) {
    let centre = centre(neighbours);
    let unlit = (ChunkLevels::Uniform(0), [0; 6]);
    if !centre.opaque().has_open_voxel() {
        return unlit;
    }
    let seeds = seeds(neighbours, scale, shape, |_| true);
    if seeds.is_empty() {
        let held = neighbours
            .iter()
            .flatten()
            .any(|inputs| !inputs.emissive.is_empty());
        if held {
            counters.voxel_boxes_culled.fetch_add(1, Ordering::Relaxed);
        }
        return unlit;
    }
    let (planes, faces) = spread(neighbours, missing, scale, shape, &seeds, None, None);
    (chunk_levels(planes, centre.opaque()), faces)
}

/// Solves voxel light for the chunk at the centre of `neighbours`, as
/// [`solve_voxel`] does, in a world whose emissive list `emission` holds a
/// light colour other than white. Returns its levels, face hashes, light
/// colour and border levels.
///
/// It finds the light colours around the chunk from the emissive materials
/// that the chunks of `neighbours` note, without reading their emissive
/// voxels:
///
/// - With one light colour or none, and no light filter with a colour in its
///   light box, it solves in one run, as in a white world.
/// - Otherwise it runs once per light colour, from the emissive voxels of
///   that light colour alone, and drops the runs that light no voxel of the
///   chunk. The level of a voxel is the highest level the runs give it, which
///   is the level one run of all the emissive voxels would give. The light
///   colour of a voxel mixes the light colours of the runs at their levels:
///   see [`RunMixer`].
///
/// A run that meets a light filter with a colour may hand off there, and the
/// component runs then carry its light on: see [`color`](super::color). The
/// three component runs come after every colour run, and only those that
/// something handed on to run at all. The emissive voxels of a light colour
/// of one pure component run in its component run, which they would match
/// anyway. So a light box of K light colours pays at most K + 3 runs.
///
/// With `skip_unreached`, a light box that still holds [`REACH_RUN_COLORS`]
/// or more light colours after the cull first runs [`colors_reaching`]. Only
/// the light colours it finds then run. Every run it skips would have been
/// dropped, so skipping changes nothing the solve returns. The reach run
/// counts every light filter as open with no delay. So it also keeps every
/// light colour whose hand-offs could light the chunk, since light handed on
/// at a filter is never earlier than light passing the filter as air.
///
/// The face hashes mix the hashes of every run, each keyed by its light
/// colour, and each component run by its component: see [`run_hashes`].
pub(crate) fn solve_voxel_colors<I>(
    neighbours: &Neighbourhood,
    missing: Missing,
    scale: &LevelScale,
    shape: LightShape,
    emission: &EmissionTable<I>,
    skip_unreached: bool,
    counters: &LightCounters,
) -> (ChunkLevels, [u64; 6], ChunkColor, BorderLevels) {
    let colors = light_colors(neighbours, emission);
    let colored_filters = neighbours.iter().flatten().any(|inputs| {
        inputs
            .filters
            .as_ref()
            .is_some_and(|filters| filters.any_colored())
    });
    if colors.len() <= 1 && !colored_filters {
        let (voxel, faces) = solve_voxel(neighbours, missing, scale, shape, counters);
        let color = colors.first().copied().unwrap_or(WHITE);
        let faces = run_hashes([(color, faces)]);
        let color = match voxel {
            ChunkLevels::Uniform(0) => ChunkColor::White,
            _ => ChunkColor::of(color),
        };
        return (voxel, faces, color, BorderLevels::default());
    }
    let unlit = (
        ChunkLevels::Uniform(0),
        [0; 6],
        ChunkColor::White,
        BorderLevels::default(),
    );
    let centre = centre(neighbours);
    if !centre.opaque().has_open_voxel() {
        return unlit;
    }
    let (mut colors, mut seeded): (Vec<u16>, Vec<Vec<Seed>>) = colors
        .into_iter()
        .map(|color| {
            let seeds = seeds(neighbours, scale, shape, |voxel| {
                emission.color(voxel.material()) == color
            });
            (color, seeds)
        })
        .filter(|(_, seeds)| !seeds.is_empty())
        .unzip();
    if seeded.is_empty() {
        counters.voxel_boxes_culled.fetch_add(1, Ordering::Relaxed);
        return unlit;
    }
    if skip_unreached && seeded.len() >= REACH_RUN_COLORS {
        counters.reach_runs.fetch_add(1, Ordering::Relaxed);
        let reaching = colors_reaching(neighbours, missing, scale, shape, &seeded);
        let skipped = reaching.iter().filter(|reaches| !**reaches).count();
        counters
            .colors_skipped
            .fetch_add(skipped as u64, Ordering::Relaxed);
        let mut reaches = reaching.iter();
        colors.retain(|_| *reaches.next().expect("a colour"));
        let mut reaches = reaching.iter();
        seeded.retain(|_| *reaches.next().expect("a colour"));
    }
    let reach = scale.reach();
    let component_colors = COMPONENT_COLORS;
    // The seeds of each component run, and the voxels where it joins.
    let mut components: [(Vec<Seed>, Vec<Arrival>); 3] = Default::default();
    let mut runs = Vec::new();
    let mut run = |color: u16, light: [f32; 3], seeds: &[Seed], arrivals: &[Arrival]| {
        let pass = |filter: &LightFilter| Pass::of_run(filter, light, reach);
        let filtering = Filtering {
            pass: &pass,
            arrivals,
        };
        let (planes, faces, hand_offs) = spread_through(
            neighbours, missing, scale, shape, seeds, None, None, &filtering,
        );
        counters.color_runs.fetch_add(1, Ordering::Relaxed);
        if lights_any(&planes, centre.opaque()) {
            runs.push(Run {
                color,
                planes,
                faces,
            });
        }
        hand_offs
    };
    for (color, seeds) in colors.into_iter().zip(seeded) {
        if let Some(c) = component_colors
            .iter()
            .position(|component| *component == color)
        {
            components[c].0 = seeds;
            continue;
        }
        let light = unpack(color).to_f32_array_no_alpha();
        for (round, filter, row, z) in run(color, light, &seeds, &[]) {
            let after = hand_off_rounds(&filter, light, reach, 1);
            for ((_, arrivals), after) in components.iter_mut().zip(after) {
                if let Some(after) = after {
                    arrivals.push((round + after, row, z));
                }
            }
        }
    }
    for (c, (seeds, arrivals)) in components.iter().enumerate() {
        if seeds.is_empty() && arrivals.is_empty() {
            continue;
        }
        let mut light = [0.0; 3];
        light[c] = 1.0;
        if !arrivals.is_empty() {
            counters.component_runs.fetch_add(1, Ordering::Relaxed);
        }
        let hand_offs = run(component_colors[c], light, seeds, arrivals);
        debug_assert!(hand_offs.is_empty(), "a component run never hands off");
    }
    match runs.len() {
        0 => unlit,
        1 => {
            let run = runs.pop().expect("one run");
            (
                chunk_levels(run.planes, centre.opaque()),
                run_hashes([(run.color, run.faces)]),
                ChunkColor::of(run.color),
                BorderLevels::default(),
            )
        }
        _ => mixed(&runs, centre.opaque(), scale.precision()),
    }
}

/// The fewest light colours a light box must still hold after the cull for a
/// solve to run [`colors_reaching`] first. With fewer, the runs it could skip
/// cost less than the reach run does.
const REACH_RUN_COLORS: usize = 4;

/// The run of one light colour over a light box.
struct Run {
    /// The packed light colour of the emissive voxels it spread from.
    color: u16,
    planes: Box<[Plane]>,
    faces: [u64; 6],
}

/// Returns the packed light colours of the emissive materials that the
/// chunks of `neighbours` note, each once, sorted.
fn light_colors<I>(neighbours: &Neighbourhood, emission: &EmissionTable<I>) -> Vec<u16> {
    let mut colors = Vec::new();
    let materials = neighbours
        .iter()
        .flatten()
        .flat_map(|inputs| inputs.emissive.materials());
    for material in materials {
        let color = emission.color(*material);
        if !colors.contains(&color) {
            colors.push(color);
        }
    }
    colors.sort_unstable();
    colors
}

/// Whether `planes` light any open voxel of the chunk.
fn lights_any(planes: &[Plane], opaque: &Occupancy) -> bool {
    planes.iter().any(|plane| {
        plane.iter().enumerate().any(|(column, bits)| {
            bits & !opaque.column(column % CHUNK, column / CHUNK) != 0
        })
    })
}

/// Returns the levels, face hashes, light colour and border levels of a
/// chunk whose voxels two or more of `runs` light, with levels in steps of
/// `precision`.
///
/// A voxel that only one run lights takes the light colour of that run as it
/// is. The face hashes mix the hash of each run with its light colour, so
/// they change wherever the light of a run crosses a face at another time.
///
/// The border levels hold the levels of each run on the faces that two or
/// more runs light. They are kept even where every lit voxel of the chunk
/// ends up with the same light colour.
fn mixed(
    runs: &[Run],
    opaque: &Occupancy,
    precision: LightPrecision,
) -> (ChunkLevels, [u64; 6], ChunkColor, BorderLevels) {
    let levels: Vec<Vec<u8>> = runs.iter().map(|run| voxel_levels(&run.planes)).collect();
    let run_colors: Vec<u16> = runs.iter().map(|run| run.color).collect();
    let mixer = RunMixer::new(&run_colors, precision);
    let mut packed = vec![WHITE; CHUNK * CHUNK * CHUNK];
    let mut planes = empty_planes(precision);
    let (mut one, mut uniform) = (None, true);
    for column in 0..CHUNK * CHUNK {
        let mut open = !opaque.column(column % CHUNK, column / CHUNK);
        while open != 0 {
            let z = open.trailing_zeros() as usize;
            open &= open - 1;
            let index = column + z * CHUNK * CHUNK;
            let Some((top, color)) = mixer.mix(|run| levels[run][index]) else {
                continue;
            };
            packed[index] = color;
            // Whether every lit voxel so far has the same light colour.
            uniform &= *one.get_or_insert(packed[index]) == packed[index];
            for (bit, plane) in planes.iter_mut().enumerate() {
                plane[column] |= ((top >> bit & 1) as u32) << z;
            }
        }
    }
    let faces = run_hashes(runs.iter().map(|run| (run.color, run.faces)));
    let borders = BorderLevels::of(
        runs.iter()
            .zip(&levels)
            .map(|(run, levels)| (run.color, &levels[..])),
        opaque,
        precision,
    );
    let color = match one {
        Some(one) if uniform => ChunkColor::of(one),
        _ => ChunkColor::Mixed(packed.into()),
    };
    (chunk_levels(planes, opaque), faces, color, borders)
}

/// Returns the level in `planes` of each voxel of the chunk, at
/// [`voxel_index`](super::color::voxel_index).
fn voxel_levels(planes: &[Plane]) -> Vec<u8> {
    let mut levels = vec![0; CHUNK * CHUNK * CHUNK];
    for (bit, plane) in planes.iter().enumerate() {
        for (column, bits) in plane.iter().enumerate() {
            let mut bits = *bits;
            while bits != 0 {
                let z = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                levels[column + z * CHUNK * CHUNK] |= 1 << bit;
            }
        }
    }
    levels
}

/// The sky fill cells of the 27 positions around `position`.
fn read_cells(cells: &FillCells, position: IVec3) -> CellsAround {
    let cells = cells.read();
    std::array::from_fn(|index| {
        let index = index as i32;
        let offset = IVec3::new(index % 3, index / 3 % 3, index / 9) - IVec3::ONE;
        cells.get(&(position + offset)).cloned()
    })
}

/// Solves sky light for the chunk at the centre of `neighbours`, reading the
/// positions that hold nothing as `missing` says. It spreads from the voxels
/// `direct` gives direct sky and, for a chunk that takes sky fill, the sky
/// fill seeds `fill` found from the cells around it, and the voxels of the
/// cells sky fill counts as direct sky. Returns it with its face hashes,
/// indexed by [`Face`], and the colour it took from the light filters it
/// passed.
///
/// Direct sky holds the top level and doesn't fade. A chunk whose open voxels
/// all have direct sky needs no spreading, and takes no sky fill.
///
/// Sky light runs once, meeting every light filter by its dim, unless sky
/// light can meet a filter with a colour. It tells this by predicting: the
/// light box holds such a filter, or takes direct sky through one from the
/// column answers. Then it runs three times, once for each colour component,
/// and the colour of each voxel mixes the three: see
/// [`color`](super::color). The chunks of sub-grids, which take direct sky
/// in cells, also run three times where a voxel takes direct sky through a
/// filter with a colour, as `DirectSky::Components` gives it.
pub(crate) fn solve_sky(
    neighbours: &Neighbourhood,
    missing: Missing,
    direct: DirectSky,
    scale: &LevelScale,
    shape: LightShape,
    fill: Option<&Seeding>,
    counters: &LightCounters,
) -> (ChunkLevels, [u64; 6], ChunkColor) {
    let centre = centre(neighbours);
    if !centre.opaque().has_open_voxel() {
        return (ChunkLevels::Uniform(0), [0; 6], ChunkColor::White);
    }
    let colored = direct.takes_colored_cells()
        || neighbours.iter().flatten().any(|inputs| {
            inputs
                .filters
                .as_ref()
                .is_some_and(|filters| filters.any_colored())
                || matches!(direct, DirectSky::Columns) && inputs.takes_colored_sky()
        });
    let run = |component| {
        sky_run(
            neighbours, missing, &direct, scale, shape, fill, counters, component,
        )
    };
    if !colored {
        let (levels, faces) = run(None);
        return (levels, faces, ChunkColor::White);
    }
    counters.sky_component_runs.fetch_add(3, Ordering::Relaxed);
    let runs = [0, 1, 2].map(|component| run(Some(component)));
    let faces = run_hashes(
        COMPONENT_COLORS
            .into_iter()
            .zip(&runs)
            .map(|(color, (_, faces))| (color, *faces)),
    );
    let (levels, color) = mixed_components(
        &runs.map(|(levels, _)| levels),
        centre.opaque(),
        scale.precision(),
    );
    (levels, faces, color)
}

/// Runs sky light once over the light box of the chunk at the centre of
/// `neighbours`, as [`solve_sky`] describes, and returns its levels and face
/// hashes.
///
/// With a `component`, it runs the component run of that colour component:
/// direct sky joins by the drops of that component in its columns, and every
/// light filter delays it by the drop of that component, or closes where the
/// filter blocks it. With none, it runs the one run of a light box where sky
/// light meets no filter with a colour, which meets every filter by its dim.
#[allow(clippy::too_many_arguments)]
fn sky_run(
    neighbours: &Neighbourhood,
    missing: Missing,
    direct: &DirectSky,
    scale: &LevelScale,
    shape: LightShape,
    fill: Option<&Seeding>,
    counters: &LightCounters,
    component: Option<usize>,
) -> (ChunkLevels, [u64; 6]) {
    let centre = centre(neighbours);
    let reach = scale.reach();
    // Direct sky that light filters delay joins the light at the end of the
    // round of its delay, a box of cells for each number of rounds.
    let mut later: Vec<(u32, Box<DirectCells>)> = Vec::new();
    let mut direct: DirectCells = match direct {
        DirectSky::Columns => {
            let mut direct: DirectCells = std::array::from_fn(|_| None);
            for (index, inputs) in neighbours.iter().enumerate() {
                let Some(inputs) = inputs else {
                    continue;
                };
                // Without a colour near, every component drops alike.
                let by = component.unwrap_or(0);
                for (rounds, plane) in inputs.direct_sky_by_rounds(reach, by) {
                    if rounds == 0 {
                        direct[index] = Some(plane);
                        continue;
                    }
                    let at = match later.iter().position(|(held, _)| *held == rounds) {
                        Some(at) => at,
                        None => {
                            later.push((rounds, Box::new(std::array::from_fn(|_| None))));
                            later.len() - 1
                        }
                    };
                    later[at].1[index] = Some(plane);
                }
            }
            later.sort_by_key(|(rounds, _)| *rounds);
            direct
        }
        DirectSky::Cells(cells, joining) => {
            later = joining.clone();
            (**cells).clone()
        }
        // `solve_sky` runs every component of these.
        #[cfg(feature = "sub_grids")]
        DirectSky::Components(components) => {
            let (cells, joining) = &components[component.unwrap_or(0)];
            later = joining.clone();
            (**cells).clone()
        }
    };
    if let Some(seeding) = fill {
        add_sunlit(&mut direct, neighbours, &seeding.sunlit);
    }
    let own = direct[neighbour_index(IVec3::ZERO)].as_deref();
    if let Some(own) = own {
        let all_direct = (0..CHUNK * CHUNK).all(|column| {
            own[column] == !centre.opaque().column(column % CHUNK, column / CHUNK)
        });
        if all_direct {
            // The open voxels all have the same level, but a regenerated
            // chunk can block different parts of a face at that level.
            let mut faces = [0; 6];
            hash_direct_faces(own, &mut faces);
            return (ChunkLevels::Uniform(scale.precision().top()), faces);
        }
    }
    let seeds = fill.and_then(|seeding| Some((seeding.seeds.as_ref()?, seeding.took)));
    if direct.iter().all(Option::is_none) && later.is_empty() && seeds.is_none() {
        return (ChunkLevels::Uniform(0), [0; 6]);
    }
    let pass = |filter: &LightFilter| match component {
        Some(component) => Pass::of_component(filter, component, reach),
        None => Pass::by_dim(filter, reach),
    };
    let filtering = Filtering {
        pass: &pass,
        arrivals: &[],
    };
    let (mut planes, faces, _) = spread_through(
        neighbours,
        missing,
        scale,
        shape,
        &[],
        Some((&direct, &later)),
        seeds.map(|(seeds, took)| (seeds, took, counters)),
        &filtering,
    );
    if let Some(own) = own {
        for plane in planes.iter_mut() {
            for (column, direct) in plane.iter_mut().zip(own.iter()) {
                *column |= direct;
            }
        }
    }
    (chunk_levels(planes, centre.opaque()), faces)
}

/// Returns the levels and sky light colour of a chunk whose open voxels the
/// three component runs `runs`, of red, green and blue, light, with levels
/// in steps of `precision`.
///
/// The level of a voxel is the highest of the three, and its colour the
/// three mixed by the fixed mixing curve, through a [`ComponentMixer`]. The
/// chunk holds one colour where every lit voxel mixes to the same.
fn mixed_components(
    runs: &[ChunkLevels; 3],
    opaque: &Occupancy,
    precision: LightPrecision,
) -> (ChunkLevels, ChunkColor) {
    if let [ChunkLevels::Uniform(red), ChunkLevels::Uniform(green), ChunkLevels::Uniform(blue)] =
        runs
    {
        let (top, color) = ComponentMixer::new(precision).mix([*red, *green, *blue]);
        let color = if top == 0 {
            ChunkColor::White
        } else {
            ChunkColor::of(color)
        };
        return (ChunkLevels::Uniform(top), color);
    }
    let levels: Vec<Vec<u8>> = runs.iter().map(levels_by_voxel).collect();
    let mixer = ComponentMixer::new(precision);
    let mut packed = vec![WHITE; CHUNK * CHUNK * CHUNK];
    let mut planes = empty_planes(precision);
    let (mut one, mut uniform) = (None, true);
    for column in 0..CHUNK * CHUNK {
        let mut open = !opaque.column(column % CHUNK, column / CHUNK);
        while open != 0 {
            let z = open.trailing_zeros() as usize;
            open &= open - 1;
            let index = column + z * CHUNK * CHUNK;
            let (top, color) =
                mixer.mix([levels[0][index], levels[1][index], levels[2][index]]);
            if top == 0 {
                continue;
            }
            packed[index] = color;
            uniform &= *one.get_or_insert(color) == color;
            for (bit, plane) in planes.iter_mut().enumerate() {
                plane[column] |= ((top >> bit & 1) as u32) << z;
            }
        }
    }
    let color = match one {
        None => ChunkColor::White,
        Some(one) if uniform => ChunkColor::of(one),
        _ => ChunkColor::Mixed(packed.into()),
    };
    (chunk_levels(planes, opaque), color)
}

/// Returns the level of each voxel of the chunk in `levels`, at
/// [`voxel_index`](super::color::voxel_index).
fn levels_by_voxel(levels: &ChunkLevels) -> Vec<u8> {
    match levels {
        ChunkLevels::Uniform(level) => vec![*level; CHUNK * CHUNK * CHUNK],
        ChunkLevels::Planes(planes) => voxel_levels(planes),
    }
}

/// Adds to `direct` the voxels of the cells `sunlit` holds for each position
/// of `neighbours` that has inputs, which sky fill counts as direct sky.
fn add_sunlit(direct: &mut DirectCells, neighbours: &Neighbourhood, sunlit: &[u64; 27]) {
    for (index, (plane, cells)) in direct.iter_mut().zip(sunlit).enumerate() {
        if *cells == 0 || neighbours[index].is_none() {
            continue;
        }
        let plane = plane.get_or_insert_with(|| Box::new([0; CHUNK * CHUNK]));
        let mut left = *cells;
        while left != 0 {
            let bit = left.trailing_zeros() as usize;
            left &= left - 1;
            let (cx, cy, cz) = (bit & 3, bit >> 2 & 3, bit >> 4);
            let z_bits = 0xffu32 << (cz * CELL);
            for y in cy * CELL..(cy + 1) * CELL {
                for x in cx * CELL..(cx + 1) * CELL {
                    plane[x + y * CHUNK] |= z_bits;
                }
            }
        }
    }
}

fn centre(neighbours: &Neighbourhood) -> &LightInputs {
    neighbours[neighbour_index(IVec3::ZERO)]
        .as_ref()
        .expect("the chunk's own inputs")
}

fn chunk_levels(planes: Box<[Plane]>, opaque: &Occupancy) -> ChunkLevels {
    one_level(&planes, opaque).map_or(ChunkLevels::Planes(planes), ChunkLevels::Uniform)
}

/// Sky fill's seeds for a solve, the time finding them took, and where to
/// count the time seeding took.
type Filling<'a> = (&'a FillSeeds, Duration, &'a LightCounters);

/// Voxels a solve starts lit: those lit from the start, a plane per chunk of
/// the neighbourhood, and boxes of planes of voxels lit at the end of a
/// round, by that round.
type Lit<'a> = (&'a DirectCells, &'a [(u32, Box<DirectCells>)]);

/// Spreads light through the box around the chunk at the centre of
/// `neighbours`, from `seeds`, from the voxels set in `lit`, a plane per
/// chunk of the neighbourhood, and from the seeds of sky fill in `fill`. The
/// positions of `neighbours` that hold nothing read as `missing` says.
/// Light meets every light filter by its dim alone. Returns the levels
/// and face hashes of the chunk.
///
/// A voxel `lit` sets at the end of a round joins the light then, as the
/// seeds of sky fill do, even where it holds a light filter. It holds the level
/// of that round.
fn spread(
    neighbours: &Neighbourhood,
    missing: Missing,
    scale: &LevelScale,
    shape: LightShape,
    seeds: &[Seed],
    lit: Option<Lit<'_>>,
    fill: Option<Filling<'_>>,
) -> (Box<[Plane]>, [u64; 6]) {
    let reach = scale.reach();
    let by_dim = |filter: &LightFilter| Pass::by_dim(filter, reach);
    let filtering = Filtering {
        pass: &by_dim,
        arrivals: &[],
    };
    let (planes, faces, _) = spread_through(
        neighbours, missing, scale, shape, seeds, lit, fill, &filtering,
    );
    (planes, faces)
}

/// How one run meets the light filters of its light box.
struct Filtering<'a> {
    /// How the run meets each light filter.
    pass: &'a dyn Fn(&LightFilter) -> Pass,
    /// The voxels that join the light at the end of a round whether or not
    /// light reaches them, each as the round, the index of its row in the box
    /// and its bit along the row.
    arrivals: &'a [Arrival],
}

/// A voxel of a light box that joins the light at the end of a round: the
/// round, the index of its row in the box and its bit along the row.
type Arrival = (u32, u32, u32);

/// A voxel of a light box where a run handed off, as the step first touched
/// it: the round, the light filter of the voxel, the index of its row in the
/// box and its bit along the row.
type HandOff = (u32, LightFilter, u32, u32);

/// Spreads light as [`spread`] does, meeting each light filter as
/// `filtering` says and joining its arrivals. Returns the levels and face
/// hashes of the chunk, and the voxels where the run handed off.
#[allow(clippy::too_many_arguments)]
fn spread_through(
    neighbours: &Neighbourhood,
    missing: Missing,
    scale: &LevelScale,
    shape: LightShape,
    seeds: &[Seed],
    lit: Option<Lit<'_>>,
    fill: Option<Filling<'_>>,
    filtering: &Filtering<'_>,
) -> (Box<[Plane]>, [u64; 6], Vec<HandOff>) {
    let around = (neighbours, missing);
    let run = (seeds, lit, fill, filtering);
    if scale.reach() <= MAX_ONE_WORD_REACH {
        spread_in(&ONE_WORD_BOX, around, scale, shape, run)
    } else {
        spread_in(&TWO_WORD_BOX, around, scale, shape, run)
    }
}

/// The sources of one run and how it meets light filters.
type RunSources<'a> = (
    &'a [Seed],
    Option<Lit<'a>>,
    Option<Filling<'a>>,
    &'a Filtering<'a>,
);

fn spread_in<R: Row>(
    cached: &'static LocalKey<RefCell<Option<LightBox<R>>>>,
    (neighbours, missing): (&Neighbourhood, Missing),
    scale: &LevelScale,
    shape: LightShape,
    (seeds, lit, fill, filtering): RunSources<'_>,
) -> (Box<[Plane]>, [u64; 6], Vec<HandOff>) {
    cached.with_borrow_mut(|light_box| {
        let light_box = open_box(light_box, (neighbours, missing), scale);
        let reach = light_box.reach();
        let (lit, later) = match lit {
            Some((lit, later)) => (Some(lit), later),
            None => (None, &[][..]),
        };
        if let Some(lit) = lit {
            fill_rows(light_box.lit_rows_mut(), reach, |index, x, y| {
                Some(lit[index].as_ref()?[x + y * CHUNK])
            });
        }
        // Sky fill sees no light filter, so its seeds run with every filter
        // voxel closed. Filters that delay light by no rounds open again
        // after that, and the others stay closed for the waiting list.
        let filters = filter_rows::<R>(neighbours, reach, filtering.pass);
        for (_, rows) in &filters {
            for (open, filter) in light_box.open_rows_mut().iter_mut().zip(rows) {
                *open &= !*filter;
            }
        }
        let mut joining = match fill {
            Some((seeds, finding, counters)) => {
                let started = Instant::now();
                let rows = seeds.rows(light_box.open_rows_mut(), reach);
                let took = finding + started.elapsed();
                counters.fill_seeded.fetch_add(1, Ordering::Relaxed);
                counters
                    .fill_seed_nanos
                    .fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
                rows
            }
            None => Vec::new(),
        };
        if !later.is_empty() {
            let side = CHUNK + 2 * reach;
            for (rounds, cells) in later {
                let mut rows = vec![R::ZERO; side * side];
                fill_rows(&mut rows, reach, |index, x, y| {
                    Some(cells[index].as_ref()?[x + y * CHUNK])
                });
                joining.push((*rounds as usize, rows));
            }
            joining.sort_by_key(|(round, _)| *round);
        }
        let mut waiting = Waiting::default();
        let mut handing = Vec::new();
        // Only voxel light seeds emissive voxels, and only sky light starts
        // lit, so a sky run passes an emissive filter voxel as any other.
        let glowing = (lit.is_none()
            && filters
                .iter()
                .any(|(meets, _)| *meets == Meets::Pass(Pass::Delay(0))))
        .then(|| glowing_rows::<R>(neighbours, reach))
        .flatten();
        for (meets, mut rows) in filters {
            let delay = match meets {
                Meets::Pass(Pass::Delay(0)) => {
                    // An emissive filter voxel stays closed and waits even
                    // with no delay, since a seed opens its voxel for its own
                    // round only. An open one would close for good after
                    // that round.
                    for (row, (open, filter)) in light_box
                        .open_rows_mut()
                        .iter_mut()
                        .zip(&mut rows)
                        .enumerate()
                    {
                        let glow =
                            glowing.as_ref().map_or(R::ZERO, |glowing| glowing[row]);
                        *open |= *filter & !glow;
                        *filter &= glow;
                    }
                    0
                }
                Meets::Pass(Pass::Delay(delay)) => delay,
                Meets::HandOff(filter) => {
                    handing.push(filter);
                    HAND_OFF + handing.len() as u32 - 1
                }
                // A closed filter stays closed, and nothing watches it.
                Meets::Pass(_) => continue,
            };
            let held = rows.into_iter().enumerate();
            waiting.watch.extend(
                held.filter(|(_, bits)| *bits != R::ZERO)
                    .map(|(row, bits)| (row as u32, delay, bits)),
            );
        }
        waiting.arrivals.extend(
            filtering
                .arrivals
                .iter()
                .map(|&(round, row, z)| (round, row, R::ONE << z as usize)),
        );
        let mut planes = empty_planes(scale.precision());
        let mut faces = [0; 6];
        if waiting.watch.is_empty() && waiting.arrivals.is_empty() {
            light_box.spread(
                seeds,
                lit.is_some(),
                &joining,
                shape,
                scale,
                &mut planes,
                &mut faces,
            );
            return (planes, faces, Vec::new());
        }
        light_box.spread_filtered(
            seeds,
            lit.is_some(),
            &joining,
            shape,
            scale,
            &mut planes,
            &mut faces,
            &mut waiting,
        );
        let mut hand_offs = Vec::new();
        for &(round, filter, row, bits) in &waiting.hand_offs {
            for z in bits_of(bits) {
                hand_offs.push((round, handing[filter as usize], row, z));
            }
        }
        (planes, faces, hand_offs)
    })
}

/// Returns the index of each bit set in `row`.
fn bits_of<R: Row>(row: R) -> impl Iterator<Item = u32> {
    (0..R::BITS as u32 / 32).flat_map(move |word| {
        let mut bits = (row >> (word as usize * 32)).low_u32();
        std::iter::from_fn(move || {
            (bits != 0).then(|| {
                let z = bits.trailing_zeros();
                bits &= bits - 1;
                word * 32 + z
            })
        })
    })
}

/// How a run meets the voxels of one group of light filter rows.
#[derive(Clone, Copy, PartialEq)]
enum Meets {
    /// As a delay, or closed. Filters that meet a run alike share a group.
    Pass(Pass),
    /// As a hand-off at this filter. Each filter where a run hands off has a
    /// group of its own, since what it hands on depends on its colour.
    HandOff(LightFilter),
}

/// Returns the voxels of the light filters of the chunks of `neighbours` as
/// rows of a box of light of `reach`, grouped by how a run meets them, as
/// `pass` says. A box with no filter returns none.
fn filter_rows<R: Row>(
    neighbours: &Neighbourhood,
    reach: usize,
    pass: &dyn Fn(&LightFilter) -> Pass,
) -> Vec<(Meets, Vec<R>)> {
    let meets = |filter: &LightFilter| match pass(filter) {
        Pass::HandOff => Meets::HandOff(*filter),
        pass => Meets::Pass(pass),
    };
    let mut groups: Vec<Meets> = Vec::new();
    for inputs in neighbours.iter().flatten() {
        for (filter, _) in inputs.filters.iter().flat_map(|filters| filters.filters()) {
            if !groups.contains(&meets(filter)) {
                groups.push(meets(filter));
            }
        }
    }
    let side = CHUNK + 2 * reach;
    groups
        .into_iter()
        .map(|group| {
            let mut rows = vec![R::ZERO; side * side];
            fill_rows(&mut rows, reach, |index, x, y| {
                let filters = neighbours[index].as_ref()?.filters.as_ref()?;
                Some(
                    filters
                        .filters()
                        .iter()
                        .filter(|(filter, _)| meets(filter) == group)
                        .fold(0, |held, (_, voxels)| held | voxels.column(x, y)),
                )
            });
            (group, rows)
        })
        .collect()
}

/// Returns the emissive translucent voxels of the chunks of `neighbours` as
/// rows of a box of light of `reach`, or `None` where the box holds none.
/// It reads every emissive voxel of the chunks that hold a light filter.
fn glowing_rows<R: Row>(neighbours: &Neighbourhood, reach: usize) -> Option<Vec<R>> {
    let planes: [Option<Box<Plane>>; 27] = std::array::from_fn(|index| {
        let inputs = neighbours[index].as_ref()?;
        inputs.filters.as_ref()?;
        let mut plane: Option<Box<Plane>> = None;
        for voxel in &inputs.emissive {
            let (x, y, z) = (voxel.x() as usize, voxel.y() as usize, voxel.z() as usize);
            if !inputs.opaque().holds(x, y, z) {
                plane.get_or_insert_with(|| Box::new([0; CHUNK * CHUNK]))
                    [x + y * CHUNK] |= 1 << z;
            }
        }
        plane
    });
    if planes.iter().all(Option::is_none) {
        return None;
    }
    let side = CHUNK + 2 * reach;
    let mut rows = vec![R::ZERO; side * side];
    fill_rows(&mut rows, reach, |index, x, y| {
        Some(planes[index].as_ref()?[x + y * CHUNK])
    });
    Some(rows)
}

/// Returns the box of the thread in `cached` for light at the reach of
/// `scale`, with its open rows filled from `neighbours`. It makes a new box
/// where `cached` holds none of that reach. The positions of `neighbours`
/// that hold nothing read as `missing` says.
fn open_box<'a, R: Row>(
    cached: &'a mut Option<LightBox<R>>,
    (neighbours, missing): (&Neighbourhood, Missing),
    scale: &LevelScale,
) -> &'a mut LightBox<R> {
    if cached
        .as_ref()
        .is_none_or(|light_box| light_box.reach() != scale.reach() as usize)
    {
        *cached = Some(LightBox::new(scale.reach()));
    }
    let light_box = cached.as_mut().expect("a box");
    let reach = light_box.reach();
    fill_rows(light_box.open_rows_mut(), reach, |index, x, y| {
        match (&neighbours[index], missing) {
            (Some(inputs), _) => Some(!inputs.opaque().column(x, y)),
            (None, Missing::Solid) => None,
            (None, Missing::Air) => Some(!0),
        }
    });
    light_box
}

/// Returns, for the seeds of each light colour in `seeded`, whether a run of
/// them in `shape` would light an open voxel of the chunk at the centre of
/// `neighbours`. This is the reach run.
///
/// The positions of `neighbours` that hold nothing read as `missing` says.
/// It runs the rounds of the kernel backwards from the chunk once, for all
/// the light colours together: see [`LightBox::colors_reaching`].
fn colors_reaching(
    neighbours: &Neighbourhood,
    missing: Missing,
    scale: &LevelScale,
    shape: LightShape,
    seeded: &[Vec<Seed>],
) -> Vec<bool> {
    let mut seeds: Vec<(Seed, usize)> = seeded
        .iter()
        .enumerate()
        .flat_map(|(color, seeds)| seeds.iter().map(move |seed| (*seed, color)))
        .collect();
    seeds.sort_by_key(|(seed, _)| seed.start);
    let (seeds, colors): (Vec<Seed>, Vec<usize>) = seeds.into_iter().unzip();
    let mut reaching = vec![false; seeded.len()];
    let last = scale.last_distance(1) as usize;
    let around = (neighbours, missing);
    let run = (&seeds[..], &colors[..], shape, last);
    if scale.reach() <= MAX_ONE_WORD_REACH {
        reach_in(&ONE_WORD_BOX, around, scale, run, &mut reaching);
    } else {
        reach_in(&TWO_WORD_BOX, around, scale, run, &mut reaching);
    }
    reaching
}

fn reach_in<R: Row>(
    cached: &'static LocalKey<RefCell<Option<LightBox<R>>>>,
    around: (&Neighbourhood, Missing),
    scale: &LevelScale,
    (seeds, colors, shape, last): (&[Seed], &[usize], LightShape, usize),
    reaching: &mut [bool],
) {
    cached.with_borrow_mut(|cached| {
        open_box(cached, around, scale)
            .colors_reaching(seeds, colors, shape, last, reaching)
    });
}

/// Returns the emissive voxels whose light could reach the chunk, spreading
/// in `shape`, as seeds in its light box, sorted by their start. Only the
/// emissive voxels for which `keep` returns true count.
fn seeds(
    neighbours: &Neighbourhood,
    scale: &LevelScale,
    shape: LightShape,
    keep: impl Fn(&EmissiveVoxel) -> bool,
) -> Vec<Seed> {
    let reach = scale.reach() as i32;
    let last = scale.last_distance(1) as i32;
    let side = CHUNK_SIZE_I + 2 * reach;
    let mut seeds = Vec::new();
    for (index, inputs) in neighbours.iter().enumerate() {
        let Some(inputs) = inputs else {
            continue;
        };
        let index = index as i32;
        let offset = IVec3::new(index % 3, index / 3 % 3, index / 9) - IVec3::ONE;
        for voxel in &inputs.emissive {
            if !keep(voxel) {
                continue;
            }
            let level = scale.precision().of_whole(voxel.level());
            let Some(start) = scale.start(level) else {
                continue;
            };
            let position = offset * CHUNK_SIZE_I
                + IVec3::new(voxel.x() as i32, voxel.y() as i32, voxel.z() as i32)
                + IVec3::splat(reach);
            if position.cmplt(IVec3::ZERO).any()
                || position.cmpge(IVec3::splat(side)).any()
            {
                continue;
            }
            let outside = (IVec3::splat(reach) - position)
                .max(position - IVec3::splat(reach + CHUNK_SIZE_I - 1))
                .max(IVec3::ZERO);
            if !could_reach(outside, start as i32, last, shape) {
                continue;
            }
            seeds.push(Seed {
                x: position.x as u8,
                y: position.y as u8,
                z: position.z as u8,
                start,
            });
        }
    }
    seeds.sort_by_key(|seed| seed.start);
    seeds
}

/// Whether light from a source `outside` voxels outside the chunk along each
/// axis, starting at step `start`, could reach a voxel of the chunk by round
/// `last`, the last round whose level is above 0, spreading in `shape`.
///
/// The light joins in the round after `start`, so it has `last - start`
/// rounds left. A round of three passes, each even round of round spread,
/// moves light one voxel along every axis. Every other round moves it one
/// face step along one axis. So the light gets there only if the face steps
/// cover what the rounds of three passes leave of each distance.
///
/// For example, with `start` 0 and `last` 14, round spread has 7 rounds of
/// three passes and 7 of face steps. A source 5 voxels outside the chunk along
/// every axis has nothing left after the 7 rounds of three passes, so its
/// light gets there. Diamond spread has 14 face steps, and the source is 15
/// away, so its light doesn't.
fn could_reach(outside: IVec3, start: i32, last: i32, shape: LightShape) -> bool {
    let rounds = last - start;
    let three_pass = match shape {
        LightShape::Round => last / 2 - start / 2,
        LightShape::Diamond => 0,
    };
    let left = (outside - IVec3::splat(three_pass)).max(IVec3::ZERO);
    rounds > 0 && left.element_sum() <= rounds - three_pass
}

/// Fills a box's `rows`, at `x + y × side`, from a `u32` column along z of
/// each chunk around the box's chunk. `column` gives the column of the chunk
/// at neighbour index `index` at its voxel `x` and `y`, or `None` for a chunk
/// that isn't loaded, whose bits stay clear.
fn fill_rows<R: Row>(
    rows: &mut [R],
    reach: usize,
    column: impl Fn(usize, usize, usize) -> Option<u32>,
) {
    let side = CHUNK + 2 * reach;
    let side_mask = if side >= R::BITS {
        !R::ZERO
    } else {
        !(!R::ZERO << side)
    };
    let reach = reach as i32;
    for by in 0..side {
        let wy = by as i32 - reach;
        let (cy, ly) = (
            wy.div_euclid(CHUNK_SIZE_I),
            wy.rem_euclid(CHUNK_SIZE_I) as usize,
        );
        for bx in 0..side {
            let wx = bx as i32 - reach;
            let (cx, lx) = (
                wx.div_euclid(CHUNK_SIZE_I),
                wx.rem_euclid(CHUNK_SIZE_I) as usize,
            );
            let mut row = R::ZERO;
            for cz in -1..=1 {
                let index = neighbour_index(IVec3::new(cx, cy, cz));
                let Some(bits) = column(index, lx, ly) else {
                    continue;
                };
                let bits = R::from_u32(bits);
                let shift = cz * CHUNK_SIZE_I + reach;
                row |= if shift >= 0 {
                    bits << shift as usize
                } else {
                    bits >> (-shift) as usize
                };
            }
            rows[bx + by * side] = row & side_mask;
        }
    }
}

/// Bit planes of level 0 for every voxel of a chunk, one per bit of a level
/// at `precision`.
pub(crate) fn empty_planes(precision: LightPrecision) -> Box<[Plane]> {
    vec![[0; CHUNK * CHUNK]; precision.bits()].into_boxed_slice()
}

/// The level every open voxel of the chunk holds, if they all hold the same.
fn one_level(planes: &[Plane], opaque: &Occupancy) -> Option<u8> {
    let mut level = None;
    for y in 0..CHUNK {
        for x in 0..CHUNK {
            let open = !opaque.column(x, y);
            if open == 0 {
                continue;
            }
            let column = x + y * CHUNK;
            let level = *level.get_or_insert_with(|| {
                let z = open.trailing_zeros();
                planes
                    .iter()
                    .enumerate()
                    .map(|(bit, plane)| ((plane[column] >> z & 1) as u8) << bit)
                    .sum::<u8>()
            });
            for (bit, plane) in planes.iter().enumerate() {
                let want = if level >> bit & 1 == 1 { open } else { 0 };
                if plane[column] & open != want {
                    return None;
                }
            }
        }
    }
    Some(level.unwrap_or(0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::light::fill::CellFill;
    use crate::light::filter::LightFilters;
    use crate::light::inputs::EmissiveVoxel;
    use crate::light::view::{in_world, Missing};
    use crate::prelude::Emission;

    /// A chunk whose voxels are all solid except `open`.
    fn solid_except(open: impl IntoIterator<Item = (usize, usize, usize)>) -> Occupancy {
        let mut occupancy = Occupancy::Full;
        for (x, y, z) in open {
            occupancy.set(x, y, z, false);
        }
        occupancy.normalize();
        occupancy
    }

    fn inputs(
        occupancy: Occupancy,
        emissive: Vec<EmissiveVoxel>,
        columns: ColumnAnswer,
    ) -> Arc<LightInputs> {
        Arc::new(LightInputs {
            filters: None,
            occupancy,
            emissive: emissive.into(),
            columns,
            ring: true,
        })
    }

    fn around(chunks: &[(IVec3, Arc<LightInputs>)]) -> Neighbourhood {
        let mut neighbours: Neighbourhood = Default::default();
        for (offset, inputs) in chunks {
            neighbours[neighbour_index(*offset)] = Some(inputs.clone());
        }
        neighbours
    }

    /// At 16 levels and reach 14, light loses one level per step.
    fn scale() -> LevelScale {
        LevelScale::new(14, LightPrecision::Steps16)
    }

    fn sky_columns() -> ColumnAnswer {
        ColumnAnswer {
            sky: [!0; CHUNK],
            provisional: [0; CHUNK],
            filtered: None,
        }
    }

    #[test]
    fn blocking_direct_sky_on_a_face_changes_only_that_faces_hash() {
        let solve = |occupancy| {
            let centre = inputs(occupancy, Vec::new(), sky_columns());
            let (levels, faces, _) = solve_sky(
                &around(&[(IVec3::ZERO, centre)]),
                Missing::Solid,
                DirectSky::Columns,
                &scale(),
                LightShape::Round,
                None,
                &LightCounters::default(),
            );
            assert_eq!(levels, ChunkLevels::Uniform(15));
            faces
        };
        let air = solve(Occupancy::Open);
        // Every open voxel still gets direct sky, but light can no longer
        // cross the bottom face at the new solid.
        let mut floor = Occupancy::Open;
        floor.set(3, 0, 3, true);
        let blocked = solve(floor);
        for face in Face::ALL {
            let i = face as usize;
            assert_eq!(air[i] != blocked[i], face == Face::NegY, "{face:?}");
        }
    }

    /// The sky component runs that solving sky light for the chunk at the
    /// centre of `neighbours` runs, with its sky light colour.
    fn sky_component_runs(neighbours: &Neighbourhood) -> (u64, ChunkColor) {
        let counters = LightCounters::default();
        let (_, _, color) = solve_sky(
            neighbours,
            Missing::Solid,
            DirectSky::Columns,
            &scale(),
            LightShape::Round,
            None,
            &counters,
        );
        (counters.sky_component_runs.load(Ordering::Relaxed), color)
    }

    /// Returns a column answer of sky in every column, through `filter` in
    /// each, `count` voxels deep, above the chunk.
    fn columns_through(filter: LightFilter, count: f32) -> ColumnAnswer {
        ColumnAnswer {
            filtered: Some(Box::new(crate::light::sky::Filtered {
                columns: [!0; CHUNK],
                drops: [filter.drops().map(|drop| count * drop); CHUNK * CHUNK],
            })),
            ..sky_columns()
        }
    }

    #[test]
    fn sky_light_runs_three_times_only_where_its_box_holds_a_coloured_filter_or_takes_sky_through_one(
    ) {
        let red = LightFilter::dim(0.0).with_color(Color::srgb(1.0, 0.5, 0.5));
        let leaves = LightFilter::dim(1.0);
        // Air with a floor of stone at y = 0, under open sky.
        let floor = || {
            let mut occupancy = Occupancy::Open;
            for x in 0..CHUNK {
                for z in 0..CHUNK {
                    occupancy.set(x, 0, z, true);
                }
            }
            occupancy.normalize();
            occupancy
        };
        let plain = inputs(floor(), Vec::new(), sky_columns());

        let (runs, color) = sky_component_runs(&around(&[(IVec3::ZERO, plain.clone())]));
        assert_eq!((runs, color), (0, ChunkColor::White));

        // A column answer through leaves has no colour.
        let under_leaves = inputs(floor(), Vec::new(), columns_through(leaves, 3.0));
        let (runs, color) = sky_component_runs(&around(&[(IVec3::ZERO, under_leaves)]));
        assert_eq!((runs, color), (0, ChunkColor::White));

        // A neighbour holding red glass puts a coloured filter in the box.
        let glass = Arc::new(LightInputs {
            filters: LightFilters::new(vec![(red, Occupancy::Full)], &Occupancy::Open)
                .map(Arc::new),
            occupancy: Occupancy::Open,
            emissive: Vec::new().into(),
            columns: sky_columns(),
            ring: true,
        });
        let beside = around(&[(IVec3::ZERO, plain), (IVec3::X, glass)]);
        assert_eq!(sky_component_runs(&beside).0, 3);

        // A chunk under red glass takes coloured columns with no filter in
        // its own box.
        let under_red = inputs(floor(), Vec::new(), columns_through(red, 1.0));
        let (runs, color) = sky_component_runs(&around(&[(IVec3::ZERO, under_red)]));
        assert_eq!(runs, 3);
        let ChunkColor::One(packed) = color else {
            panic!("{color:?}")
        };
        let read = unpack(packed);
        assert_eq!(read.red, 1.0);
        assert!(read.green < 0.5 && read.green == read.blue, "{read:?}");
    }

    #[test]
    fn lamp_light_passes_through_a_missing_neighbour_read_as_air() {
        // The chunk is solid but for one open voxel on its +X face, and a lamp
        // ten voxels along that face. The only way between them runs outside
        // the chunk, through the +X neighbour, which isn't loaded.
        let lamp = EmissiveVoxel::new(
            31,
            10,
            20,
            Emitter {
                level: 15,
                material: 0,
            },
        );
        let centre = inputs(
            solid_except([(31, 10, 10)]),
            vec![lamp],
            ColumnAnswer::none(),
        );
        let alone = around(&[(IVec3::ZERO, centre.clone())]);
        let shape = LightShape::Diamond;

        let (air, _) = solve_voxel(
            &alone,
            Missing::Air,
            &scale(),
            shape,
            &LightCounters::default(),
        );
        // One step out of the lamp, ten along z, one step back in.
        assert_eq!(air.at(31, 10, 10), 15 - 12);
        let open_beside = around(&[
            (IVec3::ZERO, centre.clone()),
            (
                IVec3::X,
                inputs(Occupancy::Open, Vec::new(), ColumnAnswer::none()),
            ),
        ]);
        let (open, _) = solve_voxel(
            &open_beside,
            Missing::Solid,
            &scale(),
            shape,
            &LightCounters::default(),
        );
        assert_eq!(air, open);

        let (solid, _) = solve_voxel(
            &alone,
            Missing::Solid,
            &scale(),
            shape,
            &LightCounters::default(),
        );
        assert_eq!(solid, ChunkLevels::Uniform(0));
    }

    #[test]
    fn direct_cells_a_column_answer_marks_light_as_the_column_answer_does() {
        // A floor below y = 4 and a roof at y = 20 over x < 16, under sky in
        // every column. Sky light spreads in under the roof from the side.
        let mut occupancy = Occupancy::Open;
        for x in 0..CHUNK {
            for z in 0..CHUNK {
                for y in 0..4 {
                    occupancy.set(x, y, z, true);
                }
                if x < 16 {
                    occupancy.set(x, 20, z, true);
                }
            }
        }
        let mut centre_cells: Box<Plane> = Box::new([0; CHUNK * CHUNK]);
        for y in 0..CHUNK {
            for x in 0..CHUNK {
                if (x < 16 && y > 20) || (x >= 16 && y >= 4) {
                    centre_cells[x + y * CHUNK] = !0;
                }
            }
        }
        let mut cells: DirectCells = Default::default();
        cells[neighbour_index(IVec3::ZERO)] = Some(centre_cells);
        cells[neighbour_index(IVec3::Y)] = Some(Box::new([!0; CHUNK * CHUNK]));

        let answered = around(&[
            (
                IVec3::ZERO,
                inputs(occupancy.clone(), Vec::new(), sky_columns()),
            ),
            (IVec3::Y, inputs(Occupancy::Open, Vec::new(), sky_columns())),
        ]);
        let unanswered = around(&[
            (
                IVec3::ZERO,
                inputs(occupancy, Vec::new(), ColumnAnswer::none()),
            ),
            (
                IVec3::Y,
                inputs(Occupancy::Open, Vec::new(), ColumnAnswer::none()),
            ),
        ]);
        let counters = LightCounters::default();
        for shape in [LightShape::Round, LightShape::Diamond] {
            let from_columns = solve_sky(
                &answered,
                Missing::Solid,
                DirectSky::Columns,
                &scale(),
                shape,
                None,
                &counters,
            );
            let from_cells = solve_sky(
                &unanswered,
                Missing::Solid,
                DirectSky::Cells(Box::new(cells.clone()), Vec::new()),
                &scale(),
                shape,
                None,
                &counters,
            );
            assert_eq!(from_cells, from_columns);
            // Under the roof, two steps in from its edge.
            assert_eq!(from_cells.0.at(14, 10, 5), 15 - 2);
        }
    }

    #[test]
    fn sky_spreads_from_a_direct_cell_open_toward_a_side() {
        // A tunnel along x at y = 10, z = 10, roofed all along, opening into
        // open air across +X. Its mouth is the one direct cell.
        let tunnel = solid_except((0..CHUNK).map(|x| (x, 10, 10)));
        let neighbours = around(&[
            (
                IVec3::ZERO,
                inputs(tunnel, Vec::new(), ColumnAnswer::none()),
            ),
            (
                IVec3::X,
                inputs(Occupancy::Open, Vec::new(), ColumnAnswer::none()),
            ),
        ]);
        let mut mouth: Box<Plane> = Box::new([0; CHUNK * CHUNK]);
        mouth[31 + 10 * CHUNK] = 1 << 10;
        let mut cells: DirectCells = Default::default();
        cells[neighbour_index(IVec3::ZERO)] = Some(mouth);
        let counters = LightCounters::default();

        let (sky, _, _) = solve_sky(
            &neighbours,
            Missing::Solid,
            DirectSky::Cells(Box::new(cells), Vec::new()),
            &scale(),
            LightShape::Diamond,
            None,
            &counters,
        );

        for steps in 0..CHUNK {
            let expected = if steps > 14 { 0 } else { 15 - steps as u8 };
            assert_eq!(sky.at(31 - steps, 10, 10), expected, "{steps} steps in");
        }
        let (columns, _, _) = solve_sky(
            &neighbours,
            Missing::Solid,
            DirectSky::Columns,
            &scale(),
            LightShape::Diamond,
            None,
            &counters,
        );
        assert_eq!(columns, ChunkLevels::Uniform(0));
    }

    fn settings_with_fill(fill: FillCells) -> LightTaskSettings<u8> {
        LightTaskSettings {
            precision: LightPrecision::Steps16,
            voxel_scale: scale(),
            sky_scale: Some(scale()),
            shape: LightShape::Round,
            routed: false,
            emission: EmissionTable::default(),
            filters: FilterTable::default(),
            counters: Arc::new(LightCounters::default()),
            generation: 0,
            sky_generation: 0,
            emission_generation: 0,
            filter_generation: 0,
            color_generation: 0,
            recolored: Arc::from([]),
            fill: Some(fill),
            skip_unreached_colors: true,
        }
    }

    #[test]
    fn a_solve_that_takes_no_fill_seeds_none_and_a_world_solve_seeds_its_cells() {
        // Each position around the chunk has one sunlit cell of its own.
        let position = IVec3::new(3, -1, 2);
        let fill = FillCells::default();
        let sunlit = |index: usize| 1u64 << index;
        for index in 0..27 {
            let offset = IVec3::new(index % 3, index / 3 % 3, index / 9) - IVec3::ONE;
            fill.write().insert(
                position + offset,
                Arc::new(CellFill {
                    open: !0,
                    direct: sunlit(index as usize),
                    sunlit: sunlit(index as usize),
                    levels: [128; 64],
                }),
            );
        }
        let settings = settings_with_fill(fill);
        let mixed = inputs(solid_except([(0, 0, 0)]), Vec::new(), ColumnAnswer::none());

        let world = seeding(&settings, &mixed, in_world(position), true)
            .expect("a world solve takes its cells' fill");
        let expected: [u64; 27] = std::array::from_fn(sunlit);
        assert_eq!(world.sunlit, expected);
        assert!(world.seeds.is_some());

        assert!(seeding(&settings, &mixed, in_world(position), false).is_none());
    }

    /// Returns a neighbourhood holding only one lamp at `level`, at `position`
    /// in the light box of `reach` around the chunk. Only the chunk position
    /// that holds the lamp has inputs.
    fn lamp_at(position: IVec3, reach: i32, level: u8) -> Neighbourhood {
        let voxel = position - IVec3::splat(reach);
        let chunk = voxel.div_euclid(IVec3::splat(CHUNK_SIZE_I));
        let local = voxel.rem_euclid(IVec3::splat(CHUNK_SIZE_I)).as_uvec3();
        let lamp = EmissiveVoxel::new(
            local.x as u8,
            local.y as u8,
            local.z as u8,
            Emitter { level, material: 0 },
        );
        let held = inputs(Occupancy::Open, vec![lamp], ColumnAnswer::none());
        around(&[(chunk, held)])
    }

    /// Whether light from lamps at `positions` in the light box, each
    /// starting at `start`, reaches a voxel of the chunk when the kernel
    /// spreads it through a box of air.
    fn kernel_reaches(
        positions: &[IVec3],
        start: u8,
        scale: &LevelScale,
        shape: LightShape,
    ) -> bool {
        let seeds: Vec<Seed> = positions
            .iter()
            .map(|position| Seed {
                x: position.x as u8,
                y: position.y as u8,
                z: position.z as u8,
                start,
            })
            .collect();
        let mut air = around(&[]);
        air[neighbour_index(IVec3::ZERO)] =
            Some(inputs(Occupancy::Open, Vec::new(), ColumnAnswer::none()));
        let (planes, _) = spread(&air, Missing::Air, scale, shape, &seeds, None, None);
        planes.iter().flatten().any(|column| *column != 0)
    }

    #[test]
    fn the_cull_keeps_every_lamp_whose_light_reaches_the_chunk() {
        for reach in [14, 17] {
            for precision in [LightPrecision::Steps16, LightPrecision::Steps256] {
                let scale = LevelScale::new(reach, precision);
                for shape in [LightShape::Round, LightShape::Diamond] {
                    let side = CHUNK_SIZE_I + 2 * reach as i32;
                    // The box and the kernel look the same mirrored along
                    // each axis, so one corner of the box stands for all
                    // eight.
                    let half = side / 2;
                    for level in 1..=15 {
                        let Some(start) = scale.start(precision.of_whole(level)) else {
                            continue;
                        };
                        let mut culled = Vec::new();
                        for z in 0..half {
                            for y in 0..half {
                                for x in 0..half {
                                    let position = IVec3::new(x, y, z);
                                    let neighbours =
                                        lamp_at(position, reach as i32, level);
                                    if seeds(&neighbours, &scale, shape, |_| true)
                                        .is_empty()
                                    {
                                        culled.push(position);
                                    }
                                }
                            }
                        }
                        assert!(!culled.is_empty());
                        // Light only adds up, so if all of them together
                        // light nothing, none of them does alone.
                        if !kernel_reaches(&culled, start, &scale, shape) {
                            continue;
                        }
                        let reaching = culled
                            .iter()
                            .find(|position| {
                                kernel_reaches(&[**position], start, &scale, shape)
                            })
                            .expect("one lamp reaches the chunk alone");
                        panic!(
                            "the cull drops a lamp at level {level} at {reaching} in \
                             the box, whose light reaches the chunk at reach {reach}, \
                             {precision:?}, {shape:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_cull_drops_a_lamp_past_a_corner_whose_light_cant_reach_the_chunk() {
        // Five voxels outside the chunk along every axis, the lamp is 15 face
        // steps away, and light from a lamp at level 15 takes only 14.
        let position = IVec3::splat(14 - 5);
        let neighbours = lamp_at(position, 14, 15);

        assert!(seeds(&neighbours, &scale(), LightShape::Diamond, |_| true).is_empty());
        assert!(!kernel_reaches(
            &[position],
            0,
            &scale(),
            LightShape::Diamond
        ));
        // Round spread moves light along every axis at once in its even
        // rounds, so the light gets there.
        assert_eq!(
            seeds(&neighbours, &scale(), LightShape::Round, |_| true).len(),
            1
        );
        assert!(kernel_reaches(&[position], 0, &scale(), LightShape::Round));
    }

    /// A xorshift generator, so the cases are the same every run.
    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: i32) -> i32 {
            (self.next() % n as u64) as i32
        }
    }

    /// Returns a light box of `reach` around the chunk at the origin, holding
    /// two lamps of each of `colors` light colours at random places and
    /// levels. The material of each lamp is the index of its light colour.
    ///
    /// With `walled`, the box also holds a shell around the chunk, five walls
    /// across the box, and scattered solids. The shell has a hole, and each
    /// wall has three. Otherwise the box is air.
    fn random_box(
        random: &mut Random,
        reach: i32,
        colors: u16,
        walled: bool,
    ) -> Neighbourhood {
        let side = CHUNK_SIZE_I + 2 * reach;
        let walls: Vec<(usize, i32, Vec<IVec3>)> = (0..if walled { 5 } else { 0 })
            .map(|_| {
                let holes = (0..3)
                    .map(|_| {
                        IVec3::new(
                            random.below(side),
                            random.below(side),
                            random.below(side),
                        )
                    })
                    .collect();
                (random.below(3) as usize, random.below(side), holes)
            })
            .collect();
        // A shell around the chunk, this many voxels outside it, with a hole
        // of its own.
        let shell = 1 + random.below(5);
        let shell_hole =
            IVec3::new(random.below(side), random.below(side), random.below(side));
        let solid = |random: &mut Random, position: IVec3| {
            let outside = (IVec3::splat(reach) - position)
                .max(position - IVec3::splat(reach + CHUNK_SIZE_I - 1));
            let in_shell = outside.max_element() == shell
                && (shell_hole - position).abs().max_element() > 1;
            walls.iter().any(|(axis, at, holes)| {
                position[*axis] == *at
                    && holes
                        .iter()
                        .all(|hole| (*hole - position).abs().max_element() > 1)
            }) || walled && (in_shell || random.next().is_multiple_of(10))
        };
        let mut lamps: Vec<(IVec3, Emitter)> = Vec::new();
        for material in 0..colors {
            for _ in 0..2 {
                let position = IVec3::new(
                    random.below(side),
                    random.below(side),
                    random.below(side),
                );
                let level = 1 + random.below(15) as u8;
                lamps.push((position - IVec3::splat(reach), Emitter { level, material }));
            }
        }
        let mut neighbours: Neighbourhood = Default::default();
        for (index, held) in neighbours.iter_mut().enumerate() {
            let index = index as i32;
            let offset = IVec3::new(index % 3, index / 3 % 3, index / 9) - IVec3::ONE;
            let corner = offset * CHUNK_SIZE_I;
            let mut occupancy = Occupancy::Open;
            for z in 0..CHUNK {
                for y in 0..CHUNK {
                    for x in 0..CHUNK {
                        let voxel = corner + IVec3::new(x as i32, y as i32, z as i32);
                        if solid(random, voxel + IVec3::splat(reach)) {
                            occupancy.set(x, y, z, true);
                        }
                    }
                }
            }
            let mut emissive = Vec::new();
            for (position, emitter) in &lamps {
                let local = *position - corner;
                if local.cmpge(IVec3::ZERO).all()
                    && local.cmplt(IVec3::splat(CHUNK_SIZE_I)).all()
                {
                    let (x, y, z) =
                        (local.x as usize, local.y as usize, local.z as usize);
                    occupancy.set(x, y, z, true);
                    emissive
                        .push(EmissiveVoxel::new(x as u8, y as u8, z as u8, *emitter));
                }
            }
            occupancy.normalize();
            *held = Some(inputs(occupancy, emissive, ColumnAnswer::none()));
        }
        neighbours
    }

    #[test]
    fn the_reach_run_keeps_exactly_the_colours_whose_light_reaches_the_chunk() {
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        let (mut kept, mut skipped) = (0, 0);
        for reach in [14, 17] {
            for precision in [LightPrecision::Steps16, LightPrecision::Steps256] {
                let scale = LevelScale::new(reach, precision);
                for shape in [LightShape::Round, LightShape::Diamond] {
                    for walled in [false, true] {
                        for case in 0..3 {
                            let neighbours =
                                random_box(&mut random, reach as i32, 8, walled);
                            let open = &centre(&neighbours).occupancy;
                            let seeded: Vec<Vec<Seed>> = (0..8)
                                .map(|color| {
                                    seeds(&neighbours, &scale, shape, |voxel| {
                                        voxel.material() == color
                                    })
                                })
                                .collect();
                            let flooded: Vec<bool> = seeded
                                .iter()
                                .map(|seeds| {
                                    let missing = Missing::Solid;
                                    let (planes, _) = spread(
                                        &neighbours,
                                        missing,
                                        &scale,
                                        shape,
                                        seeds,
                                        None,
                                        None,
                                    );
                                    lights_any(&planes, open)
                                })
                                .collect();
                            let reaching = colors_reaching(
                                &neighbours,
                                Missing::Solid,
                                &scale,
                                shape,
                                &seeded,
                            );
                            assert_eq!(
                                reaching, flooded,
                                "reach {reach}, {precision:?}, {shape:?}, walled {walled}, \
                                 case {case}"
                            );
                            kept += flooded.iter().filter(|lights| **lights).count();
                            skipped += seeded
                                .iter()
                                .zip(&flooded)
                                .filter(|(seeds, lights)| !seeds.is_empty() && !**lights)
                                .count();
                        }
                    }
                }
            }
        }
        // The cases hold both light colours the reach run keeps and light
        // colours it skips although the cull keeps them.
        assert!(kept > 20 && skipped > 20, "kept {kept}, skipped {skipped}");
    }

    /// Returns a chunk of air holding a lamp at level 15 of each of `colors`
    /// light colours, and the emissive list that gives each lamp its light
    /// colour. The material of each lamp is the index of its light colour.
    fn lamps_of_colors(colors: u16) -> (Neighbourhood, EmissionTable<u16>) {
        let mut occupancy = Occupancy::Open;
        let lamps: Vec<EmissiveVoxel> = (0..colors)
            .map(|material| {
                let x = 4 + 3 * material as usize;
                occupancy.set(x, 16, 16, true);
                EmissiveVoxel::new(
                    x as u8,
                    16,
                    16,
                    Emitter {
                        level: 15,
                        material,
                    },
                )
            })
            .collect();
        occupancy.normalize();
        let hues = [
            LinearRgba::RED,
            LinearRgba::GREEN,
            LinearRgba::BLUE,
            LinearRgba::rgb(1.0, 1.0, 0.0),
            LinearRgba::rgb(0.0, 1.0, 1.0),
        ];
        let emission: Vec<(u16, Emission)> = (0..colors)
            .map(|material| {
                (
                    material,
                    Emission::level(15.0).with_color(hues[material as usize]),
                )
            })
            .collect();
        let held = inputs(occupancy, lamps, ColumnAnswer::none());
        (
            around(&[(IVec3::ZERO, held)]),
            EmissionTable::new(&emission),
        )
    }

    #[test]
    fn the_reach_run_runs_only_on_light_boxes_of_four_or_more_colours() {
        for (colors, skip, expected) in [
            (2, true, 0),
            (3, true, 0),
            (4, true, 1),
            (5, true, 1),
            (4, false, 0),
        ] {
            let (neighbours, emission) = lamps_of_colors(colors);
            let counters = LightCounters::default();
            solve_voxel_colors(
                &neighbours,
                Missing::Solid,
                &scale(),
                LightShape::Round,
                &emission,
                skip,
                &counters,
            );
            let runs = counters.reach_runs.load(Ordering::Relaxed);
            assert_eq!(runs, expected, "{colors} colours, skipping {skip}");
        }
    }

    #[test]
    fn skipping_unreached_colours_changes_no_solve_of_a_walled_light_box() {
        let mut random = Random(0x2545_f491_4f6c_dd1d);
        let emission: Vec<(u16, Emission)> = (0..8u16)
            .map(|material| {
                let hue = LinearRgba::rgb(1.0, material as f32 / 8.0, 0.0);
                (material, Emission::level(15.0).with_color(hue))
            })
            .collect();
        let emission = EmissionTable::new(&emission);
        let counters = LightCounters::default();
        for shape in [LightShape::Round, LightShape::Diamond] {
            for _ in 0..3 {
                let neighbours = random_box(&mut random, 14, 8, true);
                let solve = |skip| {
                    let missing = Missing::Solid;
                    solve_voxel_colors(
                        &neighbours,
                        missing,
                        &scale(),
                        shape,
                        &emission,
                        skip,
                        &counters,
                    )
                };
                assert!(solve(true) == solve(false), "{shape:?}");
            }
        }
        assert!(counters.colors_skipped.load(Ordering::Relaxed) > 0);
    }
}
