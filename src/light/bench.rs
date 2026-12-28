//! Just enough of light propagation's internals for the crate's benchmarks:
//! `light_kernels` times the kernel, seeding sky fill and the emissive scan,
//! and `chunk_lifecycle` reports what solving light costs in chunk tasks. Not
//! public API.

use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use bevy::platform::time::Instant;
use bevy::prelude::*;

pub use super::census::ChangeCounts;
use super::color::ChunkColor;
use super::config::{LightPrecision, OpenFill, PathFill, SkyFill};
use super::faces::{Face, FaceHashes};
use super::fill::seed::{CellsAround, Seeding};
use super::fill::{PositionCells, SkyFillField};
use super::inputs::LightInputs;
use super::inputs::Occupancy;
use super::kernel::{LightBox, Plane, Row, Seed, TwoWords, MAX_ONE_WORD_REACH};
use super::levels::LevelScale;
use super::relight::LightWork;
use super::route::LightRoute;
use super::sky::ColumnAnswer;
use super::slot::{border_plane, slot_bytes, texel_bytes, write_shell};
use super::solver::{empty_planes, neighbour_index, solve_sky, solve_voxel, DirectSky};
use super::solver::{relight, ChunkLevels, ChunkLight};
use super::view::{in_world, Missing, Snapshot};
use super::LightSettings;
use crate::chunk::{ChunkData, FillType, CHUNK_SIZE_U, PADDED_CHUNK_SIZE};
use crate::configuration::VoxelWorldConfig;
use crate::prelude::{LightShape, WorldVoxel};

const CHUNK: usize = CHUNK_SIZE_U as usize;

/// A box of one row width.
enum Rows {
    OneWord(LightBox<u64>),
    TwoWord(LightBox<TwoWords>),
}

/// A kernel box filled once, which can be spread again and again.
pub struct KernelBox {
    rows: Rows,
    seeds: Vec<Seed>,
    /// The lit rows, copied into the box before each spread, if it starts lit.
    lit: Option<Vec<u128>>,
    scale: LevelScale,
    planes: Box<[Plane]>,
    faces: [u64; 6],
}

impl KernelBox {
    /// A box for voxel light of `reach`, from 1 to 32. `open` says whether
    /// light passes the voxel at a position in the box, from 0 to
    /// `32 + 2 × reach` on each axis. Each source is a position in the box and
    /// its level.
    pub fn new(
        reach: u32,
        open: impl Fn(IVec3) -> bool,
        sources: &[(IVec3, u8)],
    ) -> Self {
        let scale = LevelScale::new(reach, LightPrecision::Steps16);
        let mut seeds: Vec<Seed> = sources
            .iter()
            .filter_map(|&(position, level)| {
                Some(Seed {
                    x: position.x as u8,
                    y: position.y as u8,
                    z: position.z as u8,
                    start: scale.start(level)?,
                })
            })
            .collect();
        seeds.sort_by_key(|seed| seed.start);
        Self::filled(reach, open, seeds, None)
    }

    /// A box for sky light of `reach`, from 1 to 32, spreading from the open
    /// voxels where `direct` says a position in the box has direct sky.
    pub fn with_direct_sky(
        reach: u32,
        open: impl Fn(IVec3) -> bool,
        direct: impl Fn(IVec3) -> bool,
    ) -> Self {
        let side = 32 + 2 * reach as usize;
        let lit = rows(side, |p| open(p) && direct(p));
        Self::filled(reach, open, Vec::new(), Some(lit))
    }

    fn filled(
        reach: u32,
        open: impl Fn(IVec3) -> bool,
        seeds: Vec<Seed>,
        lit: Option<Vec<u128>>,
    ) -> Self {
        let side = 32 + 2 * reach as usize;
        let open = rows(side, open);
        let rows = if reach <= MAX_ONE_WORD_REACH {
            let mut light_box = LightBox::<u64>::new(reach);
            copy_rows(&open, light_box.open_rows_mut());
            Rows::OneWord(light_box)
        } else {
            let mut light_box = LightBox::<TwoWords>::new(reach);
            copy_rows(&open, light_box.open_rows_mut());
            Rows::TwoWord(light_box)
        };
        Self {
            rows,
            seeds,
            lit,
            scale: LevelScale::new(reach, LightPrecision::Steps16),
            planes: empty_planes(LightPrecision::Steps16),
            faces: [0; 6],
        }
    }

    /// This box spreading light at 256 levels, where it spreads at 16 by
    /// default. Seeds keep the distance they start at.
    pub fn at_256_levels(mut self) -> Self {
        let precision = LightPrecision::Steps256;
        self.scale = LevelScale::new(self.scale.reach(), precision);
        self.planes = empty_planes(precision);
        self
    }

    /// Spreads light through the box in `shape`, hashing the chunk's faces
    /// as every solve does.
    pub fn spread(&mut self, shape: LightShape) {
        match &mut self.rows {
            Rows::OneWord(light_box) => spread_rows(
                light_box,
                &self.seeds,
                self.lit.as_deref(),
                shape,
                &self.scale,
                &mut self.planes,
                &mut self.faces,
            ),
            Rows::TwoWord(light_box) => spread_rows(
                light_box,
                &self.seeds,
                self.lit.as_deref(),
                shape,
                &self.scale,
                &mut self.planes,
                &mut self.faces,
            ),
        }
    }

    /// The face hashes the last spread left, one per face of the chunk.
    pub fn face_hashes(&self) -> [u64; 6] {
        self.faces
    }

    /// The level the last spread left at the chunk's voxel `local`. A voxel
    /// with direct sky reads 0, as the kernel leaves it.
    pub fn level(&self, local: UVec3) -> u8 {
        let column = local.x as usize + local.y as usize * CHUNK;
        self.planes
            .iter()
            .enumerate()
            .map(|(bit, plane)| ((plane[column] >> local.z & 1) as u8) << bit)
            .sum()
    }
}

fn spread_rows<R: Row>(
    light_box: &mut LightBox<R>,
    seeds: &[Seed],
    lit: Option<&[u128]>,
    shape: LightShape,
    scale: &LevelScale,
    planes: &mut [Plane],
    faces: &mut [u64; 6],
) {
    if let Some(lit) = lit {
        copy_rows(lit, light_box.lit_rows_mut());
    }
    light_box.spread(seeds, lit.is_some(), &[], shape, scale, planes, faces);
}

/// The rows of a box `side` voxels on a side, at `x + y × side`, with bit `z`
/// set where `set` holds.
fn rows(side: usize, set: impl Fn(IVec3) -> bool) -> Vec<u128> {
    let mut rows = vec![0; side * side];
    for y in 0..side {
        for x in 0..side {
            for z in 0..side {
                if set(IVec3::new(x as i32, y as i32, z as i32)) {
                    rows[x + y * side] |= 1 << z;
                }
            }
        }
    }
    rows
}

fn copy_rows<R: Row>(from: &[u128], to: &mut [R]) {
    for (to, from) in to.iter_mut().zip(from) {
        *to = R::from_u32(*from as u32)
            | R::from_u32((*from >> 32) as u32) << 32
            | if R::BITS > 64 {
                R::from_u32((*from >> 64) as u32) << 64
                    | R::from_u32((*from >> 96) as u32) << 96
            } else {
                R::ZERO
            };
    }
}

/// Sky fill's field under one of the models of
/// [`SkyFill`](crate::prelude::SkyFill), with its defaults, learned from cell
/// masks the caller works out.
pub struct FillField(SkyFillField);

impl Default for FillField {
    fn default() -> Self {
        Self(SkyFillField::new(&SkyFill::Paths(PathFill::default())))
    }
}

impl FillField {
    /// The field of [`SkyFill::Paths`](crate::prelude::SkyFill::Paths) with
    /// `fill`'s settings.
    pub fn paths(fill: PathFill) -> Self {
        Self(SkyFillField::new(&SkyFill::Paths(fill)))
    }

    /// The field of [`SkyFill::Openness`](crate::prelude::SkyFill::Openness)
    /// with its defaults.
    pub fn openness() -> Self {
        Self(SkyFillField::new(&SkyFill::Openness(OpenFill::default())))
    }

    /// Takes in a position's cells, one bit per 8-voxel cell at
    /// `x + y × 4 + z × 16`: `open` for cells holding no solid voxel, and
    /// `direct` for open cells whose voxels all have direct sky.
    pub fn learn(&mut self, position: IVec3, open: u64, direct: u64) {
        self.0.learn(position, PositionCells { open, direct });
    }

    /// Works through everything learned. Returns how many positions' cells
    /// changed.
    pub fn settle(&mut self) -> usize {
        let mut changed = 0;
        while self.0.has_pending() {
            changed += self.0.update(std::time::Duration::MAX).len();
        }
        changed
    }
}

/// The open rows of a sky light box, at one row width.
enum OpenRows {
    OneWord(Vec<u64>),
    TwoWord(Vec<TwoWords>),
}

/// What a solve seeds sky fill from: the cells of the 27 positions around a
/// chunk, and the open voxels of its box.
pub struct SeedBox {
    around: CellsAround,
    open: OpenRows,
    scale: LevelScale,
}

impl SeedBox {
    /// The seeding of the chunk at `chunk` from `field`, in a sky light box of
    /// `reach`, from 1 to 32. `open` says whether light passes the voxel at a
    /// position in the box, from 0 to `32 + 2 × reach` on each axis.
    pub fn new(
        field: &FillField,
        chunk: IVec3,
        reach: u32,
        open: impl Fn(IVec3) -> bool,
    ) -> Self {
        let around = std::array::from_fn(|index| {
            let index = index as i32;
            let offset = IVec3::new(index % 3, index / 3 % 3, index / 9) - IVec3::ONE;
            field.0.cells(chunk + offset).cloned().map(Arc::new)
        });
        let side = 32 + 2 * reach as usize;
        let open = rows(side, open);
        let open = if reach <= MAX_ONE_WORD_REACH {
            let mut one_word = vec![0; side * side];
            copy_rows(&open, &mut one_word);
            OpenRows::OneWord(one_word)
        } else {
            let mut two_words = vec![TwoWords::ZERO; side * side];
            copy_rows(&open, &mut two_words);
            OpenRows::TwoWord(two_words)
        };
        Self {
            around,
            open,
            scale: LevelScale::new(reach, LightPrecision::Steps16),
        }
    }

    /// Seeds sky fill as a solve does, from the cells around the chunk to the
    /// rows the kernel takes. Returns how many rounds of the kernel it
    /// seeded, 0 for a chunk fill doesn't light.
    pub fn seed(&self) -> usize {
        let reach = self.scale.reach() as usize;
        let Some(seeds) = Seeding::of(&self.around, &self.scale).seeds else {
            return 0;
        };
        match &self.open {
            OpenRows::OneWord(open) => black_box(seeds.rows(open, reach)).len(),
            OpenRows::TwoWord(open) => black_box(seeds.rows(open, reach)).len(),
        }
    }
}

/// A chunk's light and its six face neighbours', for timing what landing
/// does to fill a slot.
pub struct SlotBox {
    light: ChunkLight,
    neighbours: [ChunkLight; 6],
}

impl SlotBox {
    /// The light the last spread of `kernel_box` left, at its precision, in a
    /// chunk whose open voxels `open` says, at positions from -32 to 63
    /// relative to the chunk. Each face neighbour gets the same light, with
    /// its own open voxels.
    pub fn new(kernel_box: &KernelBox, open: impl Fn(IVec3) -> bool) -> Self {
        let precision = kernel_box.scale.precision();
        let chunk = |offset: IVec3| {
            let mut solid: Box<Plane> = Box::new([0; CHUNK * CHUNK]);
            for y in 0..CHUNK {
                for x in 0..CHUNK {
                    for z in 0..CHUNK {
                        let local = IVec3::new(x as i32, y as i32, z as i32);
                        if !open(local + offset * CHUNK as i32) {
                            solid[x + y * CHUNK] |= 1 << z;
                        }
                    }
                }
            }
            ChunkLight {
                inputs: Arc::new(LightInputs {
                    filters: None,
                    occupancy: Occupancy::Mixed(solid),
                    emissive: Default::default(),
                    columns: ColumnAnswer::none(),
                    ring: true,
                }),
                sky: ChunkLevels::Uniform(precision.top()),
                voxel: ChunkLevels::Planes(kernel_box.planes.clone()),
                color: Default::default(),
                sky_color: Default::default(),
                borders: Default::default(),
                precision,
            }
        };
        Self {
            light: chunk(IVec3::ZERO),
            neighbours: Face::ALL.map(|face| chunk(face.offset())),
        }
    }

    /// Turns the chunk's bit planes into a slot's bytes with the table, in
    /// the format of the light's precision.
    pub fn slot_bytes(&self) -> Box<[u8]> {
        slot_bytes(&self.light)
    }

    /// Copies the six face neighbours' border planes into the shell of
    /// `bytes`.
    pub fn shell_planes(&self, bytes: &mut [u8]) {
        for face in Face::ALL {
            let precision = self.light.precision;
            let neighbour = &self.neighbours[face as usize];
            let plane = border_plane(neighbour, face.opposite(), precision);
            write_shell(bytes, face, Some(&plane), texel_bytes(precision));
        }
    }
}

/// Scans a chunk's voxels, 34 on a side with their padding, for its occupancy
/// and, with a non-empty `emission` list of materials and levels, its emissive
/// voxels. Returns how many emissive voxels it found.
pub fn emissive_scan<I: Copy + PartialEq + std::hash::Hash>(
    voxels: &Arc<[WorldVoxel<I>]>,
    emission: &[(I, u8)],
) -> usize {
    debug_assert_eq!(voxels.len(), (PADDED_CHUNK_SIZE as usize).pow(3));
    let mut chunk = ChunkData::new();
    chunk.fill_type = FillType::Mixed;
    chunk.voxels = Some(voxels.clone());
    let emission = super::color::EmissionTable::white(emission);
    LightInputs::of(&chunk, &emission, &Default::default(), ColumnAnswer::none())
        .0
        .emissive
        .len()
}

/// Counts of a lit world's light work so far.
#[derive(Clone, Copy, Debug, Default)]
pub struct LightStats {
    /// Chunks whose voxels were scanned for emissive voxels.
    pub emissive_scans: u64,
    pub solves: u64,
    /// Runs of the kernel for voxel light, one light colour each, on light
    /// boxes holding two or more light colours. A light box of one light
    /// colour takes one run, as in a white world, which this doesn't count.
    pub color_runs: u64,
    /// Reach runs, which find the light colours whose light reaches the
    /// chunk. A solve makes one only with `skip_unreached_colors` on, for a
    /// light box that still holds four or more light colours once the colours
    /// with no seeds are dropped.
    pub reach_runs: u64,
    /// Light colours whose runs a reach run skipped, because no light of that
    /// colour reaches the chunk.
    pub colors_skipped: u64,
    /// Solves of voxel light that spread no light, because no emissive voxel
    /// around the chunk could light it, though some chunk around it held
    /// emissive voxels.
    pub voxel_boxes_culled: u64,
    /// Time spent solving in chunk tasks, summed over them, in milliseconds.
    pub solve_ms: f64,
    /// Time spent reading the world view before solving, summed over chunk
    /// tasks and relight tasks, in milliseconds.
    pub snapshot_ms: f64,
    /// Relight tasks started.
    pub relights: u64,
    /// Of those, the relight tasks started for sub-grid chunks. A new
    /// sub-grid chunk's first solve is one of them.
    #[cfg(feature = "sub_grids")]
    pub sub_grid_relights: u64,
    /// Sub-grid chunks solved in their chunk tasks.
    #[cfg(feature = "sub_grids")]
    pub sub_grid_chunk_solves: u64,
    /// Main-thread time spent landing light and starting relights, in
    /// milliseconds.
    pub main_thread_ms: f64,
    /// The most main-thread time spent landing light and starting relights
    /// in one frame, in milliseconds.
    pub max_frame_ms: f64,
    /// The most time relights ran on the main thread in one frame, in
    /// milliseconds. Relights run there only on WASM.
    pub max_relight_frame_ms: f64,
    /// The longest relight run on the main thread, in milliseconds.
    pub max_relight_ms: f64,
    /// Time chunk tasks spent working out their column answers, summed over
    /// them, in milliseconds.
    pub column_ms: f64,
    /// Chunk tasks that walked the columns above them.
    pub walks: u64,
    /// Voxel lookups those walks made.
    pub walk_lookups: u64,
    /// In a world showing its light, slots given to chunks, counting late ones
    /// and evictions.
    pub slot_allocations: u64,
    /// Slots given to chunks whose faces saw one level, when a neighbour's
    /// border plane stopped matching it.
    pub late_allocations: u64,
    /// Slots given back by chunks whose faces came to see one level.
    pub slots_given_back: u64,
    /// Slots taken from a chunk farther from the camera for a nearer one.
    pub evictions: u64,
    /// Shell planes written alone, after a neighbour's light changed.
    pub plane_writes: u64,
    /// Slots written whole.
    pub full_writes: u64,
    /// Colour shell planes written alone, after the light of a neighbour
    /// changed.
    pub color_plane_writes: u64,
    /// Colour slots written whole.
    pub color_full_writes: u64,
    /// Sky probes started.
    pub probes: u64,
    /// Voxel lookups sky probes made.
    pub probe_lookups: u64,
    /// Sky probes whose mask was thrown away.
    pub probes_discarded: u64,
    /// Chunk positions in the sky record.
    pub record_entries: u64,
    /// Bytes the sky record counts against its cap, leaving out the sky
    /// fill field.
    pub record_bytes: u64,
    /// Bytes the sky fill field counts against the sky record's cap.
    pub field_bytes: u64,
    /// Positions the sky record forgot to stay within its cap.
    pub record_evictions: u64,
    /// Coarse chunks solved in their chunk tasks.
    pub coarse_solves: u64,
    /// Time coarse chunk tasks spent solving light, walks included, summed
    /// over them, in milliseconds.
    pub coarse_solve_ms: f64,
    /// Voxel lookups coarse chunks' walks made.
    pub coarse_lookups: u64,
    /// The bytes coarse chunks keep now as copies of their slots and colour
    /// slots.
    pub coarse_copy_bytes: u64,
    /// The bytes level-0 chunks keep now as copies of the shell planes in
    /// their slots and colour slots.
    pub shell_copy_bytes: u64,
    /// Shell planes and colour shell planes that the main thread built from
    /// the light of a neighbour, rather than taking them from a solve or a
    /// kept copy.
    pub planes_built: u64,
    /// Solves that seeded sky fill.
    pub fill_seeded: u64,
    /// Time solves spent seeding sky fill, in milliseconds.
    pub fill_seed_ms: f64,
    /// Relights started because a sky fill cell changed.
    pub fill_relights: u64,
    /// Of those, the relights that stopped before solving because the
    /// chunk's sky fill seeds hadn't changed.
    pub fill_relights_skipped: u64,
    /// Main-thread time the sky fill field spent updating, in milliseconds.
    pub fill_update_ms: f64,
    /// Main-thread time spent on sky fill in all, in milliseconds.
    pub fill_main_thread_ms: f64,
    /// Fill probes started.
    pub fill_probes: u64,
    /// Voxel lookups fill probes made.
    pub fill_probe_lookups: u64,
    /// Time relight tasks spent, in milliseconds.
    pub relight_ms: f64,
    /// Relight tasks started for light entries.
    pub entry_relights: u64,
    /// Time relight tasks for light entries spent, in milliseconds.
    pub entry_relight_ms: f64,
    /// Light entries in the world view now.
    pub entries: u64,
    /// What the light entries in the world view now keep: their face hashes,
    /// the bit planes of sky light and of voxel light where each isn't one
    /// level, and occupancy where an edit gave them a solid.
    pub entry_bytes: u64,
    /// Hinted air holding no light entry that the world view keeps now.
    pub air_positions: u64,
    /// The most slots chunks held at once.
    pub peak_slots: u64,
    /// Colour slots given to chunks, counting those taken from a farther
    /// chunk.
    pub color_allocations: u64,
    /// Times a larger colour texture replaced one the render world already
    /// had, so the GPU copied the old colours into it.
    pub color_growth_copies: u64,
    /// Chunks needing a slot that have none now.
    pub starved: u64,
    /// What the light of level-0 chunks keeps on the CPU now: the bit planes of
    /// sky light and of voxel light where each isn't one level.
    pub light_bytes: u64,
    /// Level-0 chunks in the world view now with both open and solid voxels.
    pub mixed_chunks: u64,
    /// Walks `light_at` ran on request, where nothing renders.
    pub request_walks: u64,
    /// Voxel lookups those walks made.
    pub request_lookups: u64,
    /// The bytes the cache of those walks' answers holds now.
    pub walk_cache_bytes: u64,
    /// Relight landings that changed the sky light or voxel light level of
    /// some voxel.
    ///
    /// A relight lands when its light is written into the world view, or when
    /// it is found equal to the light already there. Light held back for the
    /// new mesh of a chunk lands when it is released.
    pub landed_changing_levels: u64,
    /// Relight landings that left the levels of every voxel as they were, but
    /// changed the light colour of the voxel light of some voxel.
    pub landed_changing_colors: u64,
    /// Relight landings that left the levels and the light colour of every
    /// voxel as they were.
    pub landed_changing_nothing: u64,
}

/// The light work world `C` has done, or `None` if it has no light.
pub fn light_stats<C: VoxelWorldConfig>(world: &World) -> Option<LightStats> {
    let settings = world.get_resource::<LightSettings<C>>()?;
    let counters = settings.counters();
    let (record_entries, record_bytes, field_bytes, record_evictions) = {
        let record = settings.record.lock().unwrap();
        (
            record.len() as u64,
            record.bytes() as u64,
            record.field_bytes() as u64,
            record.evictions,
        )
    };
    let ms = |nanos: &AtomicU64| nanos.load(Ordering::Relaxed) as f64 / 1e6;
    let route = world.get_resource::<LightRoute<C>>();
    let landed = world
        .get_resource::<LightWork<C>>()
        .map(|work| work.landed)
        .unwrap_or_default();
    let slots = route.map(|route| route.counters).unwrap_or_default();
    let (entries, entry_bytes, air_positions) = {
        let view = settings.view.read();
        let mut entries = 0;
        let mut bytes = 0;
        for chunk in view.chunks.values().filter(|chunk| chunk.is_entry()) {
            entries += 1;
            bytes += size_of::<FaceHashes>();
            let light = &chunk.light;
            for levels in [&light.sky, &light.voxel] {
                if let ChunkLevels::Planes(planes) = levels {
                    bytes += size_of_val(&**planes);
                }
            }
            if let Occupancy::Mixed(columns) = &light.inputs.occupancy {
                bytes += size_of_val(&**columns);
            }
        }
        (entries, bytes as u64, view.air.len() as u64)
    };
    let (light_bytes, mixed_chunks) = {
        let view = settings.view.read();
        let mut bytes = 0;
        let mut mixed = 0;
        for chunk in view.chunks.values().filter(|chunk| !chunk.is_entry()) {
            let light = &chunk.light;
            for levels in [&light.sky, &light.voxel] {
                if let ChunkLevels::Planes(planes) = levels {
                    bytes += size_of_val(&**planes);
                }
            }
            mixed += matches!(light.inputs.occupancy, Occupancy::Mixed(_)) as u64;
        }
        (bytes as u64, mixed)
    };
    Some(LightStats {
        slot_allocations: slots.allocations,
        late_allocations: slots.late_allocations,
        slots_given_back: slots.given_back,
        evictions: slots.evictions,
        planes_built: slots.planes_built + slots.color_planes_built,
        plane_writes: slots.plane_writes,
        full_writes: slots.full_writes,
        color_plane_writes: slots.color_plane_writes,
        color_full_writes: slots.color_full_writes,
        emissive_scans: counters.emissive_scans.load(Ordering::Relaxed),
        solves: counters.solves.load(Ordering::Relaxed),
        color_runs: counters.color_runs.load(Ordering::Relaxed),
        reach_runs: counters.reach_runs.load(Ordering::Relaxed),
        colors_skipped: counters.colors_skipped.load(Ordering::Relaxed),
        voxel_boxes_culled: counters.voxel_boxes_culled.load(Ordering::Relaxed),
        solve_ms: ms(&counters.solve_nanos),
        snapshot_ms: ms(&counters.snapshot_nanos),
        relights: counters.relights.load(Ordering::Relaxed),
        #[cfg(feature = "sub_grids")]
        sub_grid_relights: counters.sub_grid_relights.load(Ordering::Relaxed),
        #[cfg(feature = "sub_grids")]
        sub_grid_chunk_solves: counters.sub_grid_chunk_solves.load(Ordering::Relaxed),
        main_thread_ms: ms(&counters.main_thread_nanos),
        max_frame_ms: ms(&counters.max_frame_nanos),
        max_relight_frame_ms: ms(&counters.max_relight_frame_nanos),
        max_relight_ms: ms(&counters.max_relight_nanos),
        column_ms: ms(&counters.column_nanos),
        walks: counters.walks.walks.load(Ordering::Relaxed),
        walk_lookups: counters.walks.lookups.load(Ordering::Relaxed),
        probes: counters.probes.load(Ordering::Relaxed),
        probe_lookups: counters.probe_lookups.load(Ordering::Relaxed),
        probes_discarded: counters.probes_discarded.load(Ordering::Relaxed),
        record_entries,
        record_bytes,
        field_bytes,
        record_evictions,
        coarse_solves: counters.coarse_solves.load(Ordering::Relaxed),
        coarse_solve_ms: ms(&counters.coarse_nanos),
        coarse_lookups: counters.coarse_lookups.load(Ordering::Relaxed),
        coarse_copy_bytes: route.map_or(0, |route| route.coarse_copy_bytes() as u64),
        shell_copy_bytes: route.map_or(0, |route| route.shell_copy_bytes() as u64),
        fill_seeded: counters.fill_seeded.load(Ordering::Relaxed),
        fill_seed_ms: ms(&counters.fill_seed_nanos),
        fill_relights: counters.fill_relights.load(Ordering::Relaxed),
        fill_relights_skipped: counters.fill_relights_skipped.load(Ordering::Relaxed),
        fill_update_ms: ms(&counters.fill_update_nanos),
        fill_main_thread_ms: ms(&counters.fill_main_thread_nanos),
        fill_probes: counters.fill_probes.load(Ordering::Relaxed),
        fill_probe_lookups: counters.fill_probe_lookups.load(Ordering::Relaxed),
        relight_ms: ms(&counters.relight_nanos),
        entry_relights: counters.entry_relights.load(Ordering::Relaxed),
        entry_relight_ms: ms(&counters.entry_relight_nanos),
        entries,
        entry_bytes,
        air_positions,
        peak_slots: slots.peak_held,
        color_allocations: slots.color_allocations,
        color_growth_copies: slots.color_growth_copies,
        starved: route.map_or(0, |route| route.starved_count() as u64),
        light_bytes,
        mixed_chunks,
        request_walks: counters.requests.walks.load(Ordering::Relaxed),
        request_lookups: counters.requests.lookups.load(Ordering::Relaxed),
        walk_cache_bytes: settings.walks.lock().unwrap().bytes() as u64,
        landed_changing_levels: landed.changed_levels,
        landed_changing_colors: landed.changed_colors,
        landed_changing_nothing: landed.changed_nothing,
    })
}

/// Starts recording the chunks world `C`'s light solves, from now on and
/// until the next call, which forgets those recorded. Does nothing in a world
/// with no light. See [`solved_keys`].
pub fn record_solved_keys<C: VoxelWorldConfig>(world: &World) {
    if let Some(settings) = world.get_resource::<LightSettings<C>>() {
        *settings.counters().solved_keys.lock().unwrap() = Some(Vec::new());
    }
}

/// The keys of the world's chunks whose light was solved since
/// [`record_solved_keys`], one for each solve. Empty if nothing was
/// recorded.
pub fn solved_keys<C: VoxelWorldConfig>(world: &World) -> Vec<crate::chunk::ChunkKey> {
    let Some(settings) = world.get_resource::<LightSettings<C>>() else {
        return Vec::new();
    };
    let keys = settings.counters().solved_keys.lock().unwrap();
    keys.iter()
        .flatten()
        .filter(|key| key.is_world())
        .map(|key| key.key())
        .collect()
}

/// What [`fresh_solve_check`] found.
#[derive(Clone, Debug, Default)]
pub struct FreshSolve {
    /// Chunks and light entries solved again.
    pub checked: usize,
    /// The positions of those whose light differs from the light of the fresh
    /// solve, each on its own grid and paired with whether it is a light
    /// entry.
    pub stale: Vec<(IVec3, bool)>,
    /// How many of those hold the levels of the fresh solve and differ only
    /// in light colour.
    pub colors_only: usize,
}

/// Solves every chunk and light entry in the world view of world `C` again,
/// as a relight would, and compares the light each holds with the light of
/// the fresh solve, voxel by voxel. Levels must match exactly, and the light
/// colours of voxel light and of sky light within one step of their packing.
///
/// In a world whose light has settled, a chunk that differs holds light that
/// some relight it needed never brought.
///
/// A chunk whose emissive voxels were found under an older emission table
/// counts as stale without a solve. The solves count in [`light_stats`] as
/// the solves of the world, so read `light_stats` before calling this.
pub fn fresh_solve_check<C: VoxelWorldConfig>(world: &World) -> FreshSolve {
    let Some(settings) = world.get_resource::<LightSettings<C>>() else {
        return FreshSolve::default();
    };
    let task = &settings.task;
    let held: Vec<_> = settings
        .view
        .read()
        .chunks
        .iter()
        .map(|(key, chunk)| {
            let current = chunk.emission == task.emission_generation;
            (*key, chunk.is_entry(), current, chunk.light.clone())
        })
        .collect();
    let mut found = FreshSolve {
        checked: held.len(),
        stale: Vec::new(),
        colors_only: 0,
    };
    for (key, entry, current, light) in held {
        let fresh = current
            .then(|| relight(task, &settings.view, key, None, None))
            .flatten();
        let Some(fresh) = fresh else {
            found.stale.push((key.position(), entry));
            continue;
        };
        if !same_levels(&light, &fresh.light) {
            found.stale.push((key.position(), entry));
        } else if !same_colors(&light, &fresh.light) {
            found.stale.push((key.position(), entry));
            found.colors_only += 1;
        }
    }
    found
}

/// Returns whether `held` holds the light colours of `fresh` in every open
/// voxel: the light colour where `fresh` has voxel light, and the sky light
/// colour where it has sky light. Each component may differ by up to one
/// step of the packing, 1/127.
fn same_colors(held: &ChunkLight, fresh: &ChunkLight) -> bool {
    same_color_of(&held.color, &fresh.color, &fresh.voxel, fresh)
        && same_color_of(&held.sky_color, &fresh.sky_color, &fresh.sky, fresh)
}

/// Returns whether the colours `held` match the colours `fresh` within one
/// step of the packing, in every open voxel of `light` where `levels` holds
/// light.
fn same_color_of(
    held: &ChunkColor,
    fresh: &ChunkColor,
    levels: &ChunkLevels,
    light: &ChunkLight,
) -> bool {
    if held == fresh {
        return true;
    }
    const STEP: f32 = 1.0 / 127.0 + 1e-5;
    let opaque = light.inputs.opaque();
    (0..CHUNK).all(|z| {
        (0..CHUNK).all(|y| {
            (0..CHUNK).all(|x| {
                if opaque.holds(x, y, z) || levels.at(x, y, z) == 0 {
                    return true;
                }
                let (a, b) = (held.at(x, y, z), fresh.at(x, y, z));
                (a.red - b.red).abs() <= STEP
                    && (a.green - b.green).abs() <= STEP
                    && (a.blue - b.blue).abs() <= STEP
            })
        })
    })
}

/// Returns whether `held` holds the same levels as `fresh`, at the same
/// precision, in every open voxel of the inputs of `fresh`.
fn same_levels(held: &ChunkLight, fresh: &ChunkLight) -> bool {
    if held.precision != fresh.precision {
        return false;
    }
    let opaque = fresh.inputs.opaque();
    let same = |a: &ChunkLevels, b: &ChunkLevels| {
        a == b
            || (0..CHUNK).all(|z| {
                (0..CHUNK).all(|y| {
                    (0..CHUNK)
                        .all(|x| opaque.holds(x, y, z) || a.at(x, y, z) == b.at(x, y, z))
                })
            })
    };
    same(&held.sky, &fresh.sky) && same(&held.voxel, &fresh.voxel)
}

/// Whether world `C` has no relight queued, running or waiting to land.
/// Unlike `VoxelWorld::light_is_settled`, sky probes and fill probes may
/// still run. True in a world with no light.
pub fn relights_are_settled<C: VoxelWorldConfig>(world: &World) -> bool {
    world
        .get_resource::<LightWork<C>>()
        .is_none_or(|work| work.is_settled())
}

/// Turns on counting how often world `C`'s shown light changes after chunks
/// first show it, and why: see [`change_counts`]. Does nothing in a world
/// with no light.
pub fn count_changes<C: VoxelWorldConfig>(world: &mut World) {
    if let Some(mut work) = world.get_resource_mut::<LightWork<C>>() {
        work.census.get_or_insert_with(Default::default);
    }
}

/// The changes to world `C`'s shown light counted since
/// [`count_changes`] turned counting on.
pub fn change_counts<C: VoxelWorldConfig>(world: &World) -> Option<ChangeCounts> {
    let work = world.get_resource::<LightWork<C>>()?;
    work.census.as_ref().map(|census| census.counts)
}

/// Solves sky light and voxel light again for every level-0 chunk with light
/// in world `C`'s streamed voxels, one after another on this thread, from the
/// world view as it is now.
/// Returns how many it solved and the time it took in milliseconds.
pub fn solve_published_serially<C: VoxelWorldConfig>(world: &World) -> (usize, f64) {
    let Some(settings) = world.get_resource::<LightSettings<C>>() else {
        return (0, 0.0);
    };
    let view = settings.view.read();
    let mut boxes = Vec::new();
    for (position, chunk) in view.world_chunks() {
        let mut snapshot = Snapshot::read(&view, in_world(position), Missing::Solid);
        snapshot.neighbours[neighbour_index(IVec3::ZERO)] =
            Some(chunk.light.inputs.clone());
        boxes.push(snapshot.neighbours);
    }
    let task = &settings.task;
    let start = Instant::now();
    for neighbours in &boxes {
        if let Some(sky_scale) = &task.sky_scale {
            black_box(solve_sky(
                neighbours,
                Missing::Solid,
                DirectSky::Columns,
                sky_scale,
                task.shape,
                None,
                &task.counters,
            ));
        }
        black_box(solve_voxel(
            neighbours,
            Missing::Solid,
            &task.voxel_scale,
            task.shape,
            &task.counters,
        ));
    }
    (boxes.len(), start.elapsed().as_secs_f64() * 1000.0)
}
