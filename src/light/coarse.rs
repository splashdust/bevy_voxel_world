//! Light in coarse chunks
//!
//! This module works out the light of coarse chunks: chunks above LOD level
//! 0, and level-0 chunks whose `chunk_data_shape` isn't the default, so that
//! their data voxels aren't world voxels. A coarse chunk solves its light
//! once, in its own chunk task, from its own 32³ cells and their padding. Each
//! cell is `1 << L` voxels wide at LOD level `L`. [`CoarseTask::solve`] runs
//! the same kernel as a level-0 chunk on those cells, and returns a
//! [`CoarseSolved`] for `relight` to land and `route` to show.
//!
//! A coarse chunk reads no neighbour and gives no neighbour anything to read.
//! So **the light of a coarse chunk never relights**: it changes only when the
//! chunk task runs again. A voxel edit outside the chunk and its padding
//! doesn't reach the chunk until then. A coarse chunk takes no part in the
//! world view, the sky record or sky fill.
//!
//! # Changes of settings
//!
//! Three changes of settings solve coarse chunks again from their published
//! voxels on the task pool:
//!
//! - A change of precision solves every coarse chunk.
//! - A change to the emissive list solves each coarse chunk holding a
//!   material whose entry was added, dropped, or given a new level or a new
//!   light colour. This holds in a world whose emissive voxels all give white
//!   too.
//! - A change to the light filter of a translucent material solves each
//!   coarse chunk whose cells hold the material, or whose walk passed it.
//!
//! [`light_is_settled`](crate::prelude::VoxelWorld::light_is_settled) waits
//! for these solves, and the old light shows until the new light lands. No
//! other change of settings reaches a coarse chunk. Making a material
//! translucent or opaque generates the chunks again, so their chunk tasks
//! solve them.
//!
//! To find the chunks that a change reaches, each solve notes the materials
//! of the opaque cells and the filter cells of its chunk, emissive or not,
//! and the translucent materials its walk passed. That costs the solve a
//! little more for each material it notes.
//!
//! # Voxels the generator doesn't have yet
//!
//! Light asks the generator about keys at the LOD level of the chunk it
//! lights. The walk above a coarse chunk is the only part of light that asks
//! above level 0. It reads the keys above the chunk at the level of the
//! chunk, as it reads their fill hints, so the light of a coarse chunk waits
//! for no level-0 voxels. A level-0 chunk with another data shape walks at
//! level 0. Sky probes, sky fill, the walks of level-0 chunk tasks and the
//! relights of voxel edits all ask about level-0 keys.
//!
//! A walk that meets a key the generator answers `NotYet` for leaves the
//! columns under it open, so they show direct sky for now. The chunk notes
//! the positions of those keys in [`CoarseSolved::missing`]. The keys join
//! the wanted data at the level of the chunk, after the walk rows of level-0
//! chunks. Once the generator has every one of them, the chunk solves again
//! from its published voxels, and
//! [`light_is_settled`](crate::prelude::VoxelWorld::light_is_settled) waits
//! for that.
//!
//! # Cells
//!
//! A cell is the data voxel at its middle, which makes the cell open, a
//! filter cell or opaque. Where data voxels are finer than cells, a cell
//! whose middle voxel is translucent keeps its light filter, and a cell
//! whose middle voxel is opaque is open if any data voxel in it is air. What
//! stands for a cell is up to the generator, so a thin pane or canopy shows
//! only where a sample lands on it.
//!
//! Sky light falls down a column of cells from the top of the chunk, through
//! open cells and filter cells, when a walk above the chunk finds that column
//! clear (see [`CoarseWalk`]). Light spreads from there and from the emissive
//! cells as at level 0. Its reach is counted in voxels, so a pool of light
//! keeps its size in voxels as the level rises (see [`LevelScale::coarse`]).
//!
//! # Light filters
//!
//! A filter cell drops light as much as the voxels it stands for: a cell
//! `w` voxels wide drops as `w` voxels of its filter. A round of a coarse
//! chunk crosses `w` voxels, so a run crossing the cell is late by the rounds
//! one voxel of the filter takes at level 0. Direct sky sums the drops of the
//! filters above each cell in levels, in the walk and in the cells, and
//! rounds them once (see [`rounds_in_cells`]). Dropping one voxel of filter
//! per cell instead would let a lake far away pass more light than near.
//!
//! Voxel light meets a filter cell with a colour as at level 0, handing its
//! light on to component runs (see [`color`](super::color)).
//!
//! # Sky light colour
//!
//! A coarse chunk runs sky light three times, once for each colour
//! component, where a filter cell with a colour lies in its cells or its
//! walk passed one. Each cell then mixes the three into its level and its
//! sky light colour, as at level 0 (see [`color`](super::color)). Any other
//! chunk runs sky light once, meeting each filter by its dim, and its sky
//! light stays white. The walk tells a filter with a colour by the drops of
//! a column, which then differ by component.
//!
//! A chunk whose faces see a sky light colour other than white needs a slot,
//! since a tag without one holds no sky light colour. It holds the one sky
//! light colour in the sky entry of the slot, or a colour slot of sky light
//! colour where its faces see more than one. A chunk without a slot shows
//! white sky light. A chunk with a slot and no colour slot of sky light
//! colour shows the most common sky light colour among the cells its faces
//! read, at the sky light level of its tag or brighter.
//!
//! The light is plausible, not exact. A lamp, or a shaft one voxel wide, shows
//! only if the sample of a cell lands on it. The underside of a floating solid
//! goes black in the middle, where only sky fill would light it.
//!
//! The slot of a coarse chunk holds its own cells. Its shell holds the light
//! of its own padding cells, not the border planes of its neighbours. The tag
//! of a coarse chunk with a slot carries its LOD level `L` in bits 24–27, and
//! the shader divides the local positions of the chunk by the cell width,
//! `1 << L`.
//!
//! # Light colour
//!
//! A coarse chunk with an emissive cell whose light colour isn't white spreads
//! voxel light once per light colour among its emissive cells, white
//! included. It then mixes the runs cell by cell, as a level-0 chunk does (see
//! [`color`](super::color)). Materials of one light colour share a run, so the
//! cost grows with the light colours among the emissive cells. Every emissive
//! cell lies in the chunk or its padding, so the light of each colour starts
//! inside the slot of the chunk, and the solve skips no colour. A chunk whose
//! emissive cells all give white solves as it would in a white world.
//!
//! A coarse chunk takes a colour slot when its faces see more than one light
//! colour, among the cells they read and the emissive cells that touch an
//! open cell. Taking a colour slot takes a slot too. The shell of the colour
//! slot holds the colours of the padding cells of the chunk, with its edges
//! and corners left at 0. A chunk with a slot whose faces see one light colour
//! holds that colour in its entry.
//!
//! # Why the fallback takes the colour of the brightest tenth
//!
//! A coarse chunk without a slot, because it needs none or none is free,
//! shows one sky light level, one voxel light level and one light colour on
//! every face. Each level is the brightest level that at least a tenth of the
//! cells its faces read hold or exceed. The colour is the most common light
//! colour among those cells at that voxel light level or brighter. A far
//! chunk then shows the colour of the light that sets its level. The other
//! ways to pick a colour each show one that reads wrong:
//!
//! - Mixing the colours the chunk holds by brightness would turn a red pool
//!   and a blue pool magenta, a colour no lamp gives.
//! - Counting every lit cell would let a large dim pool outvote the bright
//!   pool that sets the level.
//! - Counting only the cells at exactly that level can pick out a thin ring
//!   at the edge of another pool.
//!
//! At a voxel light level of 0 the chunk shows white. A chunk whose faces see
//! several light colours, and which holds a slot but gets no colour slot,
//! holds this same colour in its entry.
//!
//! # References
//!
//! - [Lighting in Cubyz](https://github.com/PixelGuys/Cubyz/blob/master/src/renderer/lighting.zig):
//!   each LOD level spreads its own light, losing more per cell as cells widen.
//! - [The batch propagator of Terasology](https://github.com/MovingBlocks/Terasology/blob/develop/engine/src/main/java/org/terasology/engine/world/propagation/StandardBatchPropagator.java):
//!   it spreads light with a scale, which the LOD chunks of Terasology set so
//!   that light fades faster per cell.

use std::cell::RefCell;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::thread::LocalKey;

use bevy::platform::collections::HashSet;
use bevy::platform::time::Instant;
use bevy::prelude::*;

use super::color::{
    unpack, ComponentMixer, EmissionTable, RunMixer, COMPONENT_COLORS, WHITE,
};
use super::config::{LightPrecision, LightShape};
use super::faces::Face;
use super::filter::{hand_off_rounds, rounds_in_cells, FilterTable, Pass};
use super::kernel::{
    LightBox, Plane, Row, Seed, TwoWords, Waiting, HAND_OFF, MAX_ONE_WORD_REACH,
};
use super::levels::LevelScale;
use super::sky::{Columns, SkyRule, WALK_BUDGET};
use super::slot::{
    cell_index, put_color, put_lamp, put_texel, shell_cell, texel_at, texel_bytes, Seen,
    COLOR_TEXEL_BYTES, SLOT_TEXELS,
};
use super::solver::{empty_planes, LightCounters, LightTaskSettings};

use crate::chunk::{
    ChunkData, ChunkKey, FillType, CHUNK_SIZE_I, CHUNK_SIZE_U, PADDED_CHUNK_SIZE,
};
use crate::configuration::{FillHint, LodLevel, VoxelWorldConfig};
use crate::generator::{SharedGenerator, VoxelRange};
use crate::level_0_reader::ChunkLookups;
use crate::translucency::LightFilter;
use crate::voxel::WorldVoxel;
use crate::voxel_edits::{VoxelEditReader, VoxelEdits};

const CHUNK: usize = CHUNK_SIZE_U as usize;
/// Cells along each side of a coarse chunk with its padding, as in its slot.
const SIDE: usize = CHUNK + 2;
/// A column of cells along z with its padding, bit `z` for the cell at `z`.
const ALL_CELLS: u64 = (1 << SIDE) - 1;

/// Returns the heights the walk above the coarse chunk with `key` spans
/// under `rule`: from the top of the chunk up to, but not including, where
/// the sky rule stops looking.
fn walk_heights(key: ChunkKey, rule: SkyRule) -> (i64, i64) {
    let top = key.min_voxel().y as i64 + key.voxel_extent() as i64;
    let limit = match rule {
        SkyRule::Clearance(chunks) => top + chunks as i64 * CHUNK_SIZE_I as i64,
        SkyRule::Ceiling(chunk) => (chunk as i64 + 1) * CHUNK_SIZE_I as i64,
    }
    .min(i32::MAX as i64);
    (top, limit)
}

/// Returns whether the walk above the coarse chunk with `key` under `rule`
/// may pass a voxel of `range`: the range lies over the columns of the
/// chunk, and between the top of the chunk and where the sky rule stops
/// looking.
///
/// A coarse chunk never relights, so a change of voxels there reaches its
/// light only when the chunk regenerates.
pub(crate) fn walk_passes(key: ChunkKey, rule: SkyRule, range: VoxelRange) -> bool {
    let chunk = VoxelRange::of_chunk(key);
    let (top, limit) = walk_heights(key, rule);
    range.min.x < chunk.max.x
        && chunk.min.x < range.max.x
        && range.min.z < chunk.max.z
        && chunk.min.z < range.max.z
        && (range.min.y as i64) < limit
        && top < range.max.y as i64
}

/// Whether the chunk with `key` and the data shape `data_shape` takes the
/// coarse path for its light.
pub(crate) fn takes_coarse_path(key: ChunkKey, data_shape: UVec3) -> bool {
    key.lod_level > 0 || data_shape != UVec3::splat(PADDED_CHUNK_SIZE)
}

/// A coarse chunk's light, as its task worked it out.
pub(crate) struct CoarseSolved<I> {
    /// The sky light level and voxel light level that the tag of the chunk
    /// holds without a slot. Each is the brightest level that at least a
    /// tenth of the cells its faces read hold or exceed. Where the faces see
    /// one level, it is that level.
    pub levels: (u8, u8),
    /// The precision of its levels and of its slot's format.
    pub precision: LightPrecision,
    /// The bytes of its slot, in a world showing its light, if its faces see
    /// more than one level or a lamp.
    pub bytes: Option<Box<[u8]>>,
    /// The light colour the chunk shows.
    pub color: CoarseColor,
    /// The sky light colour the chunk shows, white in a chunk that ran sky
    /// light once. Its `tag` is always white, since a tag without a slot
    /// holds no sky light colour.
    pub sky_color: CoarseColor,
    /// The materials the light of the chunk read, each once: those of its
    /// opaque cells and its filter cells, and the translucent materials its
    /// walk passed. A change to the emissive list or to the light filters
    /// finds the chunks it reaches by these.
    pub materials: Box<[I]>,
    /// The settings the chunk solved under. Landing compares them with the
    /// settings of the world, to find whether the emissive list or a light
    /// filter changed for one of `materials` while the chunk solved.
    pub settings: Arc<LightTaskSettings<I>>,
    /// The positions of the keys above the chunk whose voxels the walk
    /// couldn't read, because the generator answered `NotYet` for them. The
    /// keys are at the LOD level of the chunk. The chunk solves again once
    /// the generator has them all.
    pub missing: Vec<IVec3>,
}

/// The light colour a coarse chunk shows, as packed light colours.
///
/// In a chunk whose emissive cells all give white, `tag` and `entry` are
/// white and `bytes` is `None`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct CoarseColor {
    /// The colour the tag of the chunk holds without a slot: the most common
    /// light colour among the cells its faces read, counting those at the
    /// voxel light level of the tag or brighter. White where that level is 0.
    pub tag: u16,
    /// The colour the entry of the chunk holds with a slot and no colour
    /// slot: the one light colour its faces see. Where they see several, it
    /// is [`tag`](Self::tag), and where they see none, white.
    pub entry: u16,
    /// The bytes of the colour slot of the chunk, if its faces see more than
    /// one light colour, in a world showing its light.
    pub bytes: Option<Box<[u8]>>,
}

/// Whether a coarse chunk holding `materials`, solved under `old`, needs
/// solving again under `new`.
///
/// It does when the emissive list of `new` makes one of `materials` emissive
/// or no longer emissive, or gives it a different level or packed light
/// colour. When `old` and `new` share `generation`, `emission_generation`
/// and `color_generation`, they hold the same emissive list, and the answer
/// is `false` without a lookup.
pub(crate) fn emission_changed<I: Copy + PartialEq>(
    materials: &[I],
    old: &LightTaskSettings<I>,
    new: &LightTaskSettings<I>,
) -> bool {
    let same_list = old.generation == new.generation
        && old.emission_generation == new.emission_generation
        && old.color_generation == new.color_generation;
    if same_list {
        return false;
    }
    let entry = |settings: &LightTaskSettings<I>, material: I| {
        let emission = &settings.emission;
        emission
            .get(material)
            .map(|emitter| (emitter.level, emission.color(emitter.material)))
    };
    materials
        .iter()
        .any(|material| entry(old, *material) != entry(new, *material))
}

/// Whether a coarse chunk holding `materials`, solved under `old`, needs
/// solving again under `new`, for a change to the light filters.
///
/// It does when `new` gives one of `materials` another light filter, makes
/// it translucent or makes it opaque. When `old` and `new` share
/// `filter_generation`, they hold the same light filters, and the answer is
/// `false` without a lookup.
pub(crate) fn filter_changed<I: Copy + PartialEq>(
    materials: &[I],
    old: &LightTaskSettings<I>,
    new: &LightTaskSettings<I>,
) -> bool {
    old.filter_generation != new.filter_generation
        && materials
            .iter()
            .any(|material| old.filters.get(*material) != new.filters.get(*material))
}

/// Whether a coarse chunk holding `materials`, solved under `old`, needs
/// solving again under `new`: whether the emissive list or the light
/// filters changed for one of `materials`.
pub(crate) fn materials_changed<I: Copy + PartialEq>(
    materials: &[I],
    old: &LightTaskSettings<I>,
    new: &LightTaskSettings<I>,
) -> bool {
    emission_changed(materials, old, new) || filter_changed(materials, old, new)
}

/// A coarse chunk task's part in solving light.
pub(crate) struct CoarseTask<I> {
    pub settings: Arc<LightTaskSettings<I>>,
    /// The walk above the chunk, with sky light on.
    pub walk: Option<CoarseWalk<I>>,
}

impl<I: Copy + PartialEq + 'static> CoarseTask<I> {
    /// Works out the light of the coarse `chunk` from its own cells.
    pub fn solve(self, chunk: &ChunkData<I>) -> CoarseSolved<I> {
        let started = Instant::now();
        let settings = &self.settings;
        let width = 1u32 << chunk.key.lod_level;
        let precision = settings.precision;
        let mut cells = Cells::of(chunk, &settings.emission, &settings.filters);

        let counters = &settings.counters;
        let mut missing = Vec::new();
        let (sky, sky_colors) = match (self.walk, &settings.sky_scale) {
            (Some(walk), Some(sky_scale)) => {
                let mut answer = walk.answer(&cells.top_open(), settings);
                missing = std::mem::take(&mut answer.missing);
                for material in &answer.materials {
                    if !cells.materials.contains(material) {
                        cells.materials.push(*material);
                    }
                }
                let reach = sky_scale.reach();
                let scale = LevelScale::coarse(reach, width, precision);
                let run = |component| {
                    cells.sky_run(
                        &answer,
                        (width, reach),
                        &scale,
                        settings.shape,
                        component,
                    )
                };
                let colored = cells.filters.iter().any(|(filter, _)| filter.is_colored())
                    || answer.passes_color();
                if colored {
                    counters.sky_component_runs.fetch_add(3, Ordering::Relaxed);
                    let runs = [0, 1, 2].map(|component| run(Some(component)));
                    let (levels, colors) = mixed_components(&runs, precision);
                    (levels, Some(colors))
                } else {
                    (run(None), None)
                }
            }
            _ => (vec![0; SLOT_TEXELS], None),
        };
        let colors = cells.light_colors();
        let (voxel, cell_colors) = if cells.lamps.is_empty() {
            (vec![0; SLOT_TEXELS], None)
        } else {
            let reach = settings.voxel_scale.reach();
            let scale = LevelScale::coarse(reach, width, precision);
            if colors.is_empty() {
                let pass = |filter: &LightFilter| Pass::by_dim(filter, reach);
                let run = CellRun {
                    lamps: &cells.lamps,
                    ..cells.run(&pass)
                };
                (spread(&run, &scale, settings.shape).0, None)
            } else {
                let (voxel, cell_colors) = spread_colors(
                    &cells,
                    &colors,
                    (reach, width),
                    &scale,
                    settings.shape,
                    counters,
                );
                (voxel, Some(cell_colors))
            }
        };

        let bytes = cells.slot_bytes(&sky, &voxel, precision);
        let seen = cells.faces_see(
            &bytes,
            precision,
            (cell_colors.as_deref(), sky_colors.as_deref()),
        );
        let color = match &cell_colors {
            None => CoarseColor::default(),
            Some(cell_colors) => CoarseColor {
                tag: seen.fallback,
                entry: match seen.color {
                    Seen::One(color) => color,
                    Seen::Mixed => seen.fallback,
                    Seen::Nothing => WHITE,
                },
                bytes: (settings.routed && seen.color == Seen::Mixed)
                    .then(|| cells.color_slot_bytes(cell_colors)),
            },
        };
        let sky_color = match &sky_colors {
            None => CoarseColor::default(),
            Some(sky_colors) => CoarseColor {
                tag: WHITE,
                entry: match seen.sky_color {
                    Seen::One(color) => color,
                    Seen::Mixed => seen.sky_fallback,
                    Seen::Nothing => WHITE,
                },
                bytes: (settings.routed && seen.sky_color == Seen::Mixed)
                    .then(|| color_bytes(sky_colors)),
            },
        };
        counters.coarse_solves.fetch_add(1, Ordering::Relaxed);
        counters
            .coarse_nanos
            .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        CoarseSolved {
            levels: seen.levels,
            precision,
            bytes: (settings.routed && seen.needs_slot).then_some(bytes),
            color,
            sky_color,
            materials: cells.materials.into_boxed_slice(),
            settings: self.settings,
            missing,
        }
    }
}

/// An emissive cell of a coarse chunk.
#[derive(Clone, Copy)]
struct Lamp {
    /// Where the cell is, in padded cell coordinates.
    cell: UVec3,
    /// The level its material gives off, as a whole level from 0 to 15.
    level: u8,
    /// The packed light colour its material gives off.
    color: u16,
}

/// What the faces of a coarse chunk read from its cells, as
/// [`Cells::faces_see`] works it out.
struct CoarseFacesSee {
    /// The sky light level and voxel light level that the tag of the chunk
    /// holds without a slot.
    levels: (u8, u8),
    needs_slot: bool,
    /// The packed light colours the faces see: the colours of the voxel
    /// light in the cells they read, and the colours of the emissive cells
    /// touching an open cell. It is [`Seen::Nothing`] in a chunk whose
    /// emissive cells all give white.
    color: Seen<u16>,
    /// The light colour the tag holds without a slot, as
    /// [`CoarseColor::tag`] describes.
    fallback: u16,
    /// The packed sky light colours the faces see. It is [`Seen::Nothing`]
    /// in a chunk that ran sky light once.
    sky_color: Seen<u16>,
    /// The most common sky light colour among the cells the faces read, at
    /// the sky light level of the tag or brighter. The entry of a chunk with
    /// a slot and no sky colour slot holds it.
    sky_fallback: u16,
}

/// The light colours of one kind that the faces of a coarse chunk see, with
/// how many of the cells they read hold each colour at each level.
#[derive(Default)]
struct SeenColors {
    seen: Seen<u16>,
    by_color: Vec<(u16, Box<[u32; 256]>)>,
}

impl SeenColors {
    /// Counts a cell read that holds `packed` at `level`.
    fn add(&mut self, packed: u16, level: u8) {
        self.seen = self.seen.join(Seen::One(packed));
        let at = self.by_color.iter().position(|(held, _)| *held == packed);
        let at = at.unwrap_or_else(|| {
            self.by_color.push((packed, Box::new([0; 256])));
            self.by_color.len() - 1
        });
        self.by_color[at].1[level as usize] += 1;
    }

    /// Returns the most common colour among the cells read at `level` or
    /// brighter. A tie goes to the lowest packed colour. At level 0 no cell
    /// counts, and the answer is white.
    fn most_common(&self, level: u8) -> u16 {
        self.by_color
            .iter()
            .map(|(packed, counts)| {
                let count: u32 = counts[level as usize..].iter().sum();
                (count, std::cmp::Reverse(*packed))
            })
            .filter(|(count, _)| *count > 0 && level > 0)
            .max()
            .map_or(WHITE, |(_, packed)| packed.0)
    }
}

/// The voxel light colour of a colour component run: its colour component
/// alone, at 1.
fn component_light(component: usize) -> [f32; 3] {
    let mut light = [0.0; 3];
    light[component] = 1.0;
    light
}

/// The cells of a coarse chunk: which are open, which hold a light filter,
/// which are emissive, and the materials of the cells holding one.
struct Cells<I> {
    /// The cells that aren't opaque, air and filter cells alike, as a column
    /// along z per cell `x`, `y`, at `x + y × 34`, padding included.
    open: Vec<u64>,
    /// Each distinct light filter of the cells, with the cells holding it as
    /// columns in the layout of `open`.
    filters: Vec<(LightFilter, Vec<u64>)>,
    lamps: Vec<Lamp>,
    /// Each material of an opaque cell or a filter cell, once. A chunk that
    /// is opaque through its padding holds none, since it lights no cell
    /// whatever its material.
    materials: Vec<I>,
}

/// One run of the kernel over the cells of a coarse chunk: the cells light
/// passes, its sources, and how it meets each light filter.
#[derive(Clone, Copy)]
struct CellRun<'a> {
    /// The cells that aren't opaque, as [`Cells::open`] holds them.
    open: &'a [u64],
    filters: &'a [(LightFilter, Vec<u64>)],
    pass: &'a dyn Fn(&LightFilter) -> Pass,
    /// The cells that hold the top level before the first round.
    lit: Option<&'a [u64]>,
    /// The cells that join the light at the end of a round, by round, sorted.
    joining: &'a [(u32, Vec<u64>)],
    lamps: &'a [Lamp],
    /// The cells that join the light at the end of a round, as hand-offs of
    /// other runs.
    arrivals: &'a [CellArrival],
}

/// A cell that joins a run at the end of a round, whether or not light
/// reaches it: the round and the cell.
type CellArrival = (u32, UVec3);

/// A cell where a run handed off, as the step first touched it: the round,
/// the light filter of the cell, and the cell.
type CellHandOff = (u32, LightFilter, UVec3);

/// Returns a lamp at each interior cell of a coarse chunk that is
/// `material` throughout, if `emission` says the material gives off light,
/// as a level-0 chunk of one emissive material has an emissive voxel at each
/// of its voxels.
fn uniform_lamps<I: Copy + PartialEq>(
    emission: &EmissionTable<I>,
    material: I,
) -> Vec<Lamp> {
    let Some(emitter) = emission.get(material) else {
        return Vec::new();
    };
    let (level, color) = (emitter.level, emission.color(emitter.material));
    let interior = 1..=CHUNK as u32;
    let mut lamps = Vec::with_capacity(CHUNK * CHUNK * CHUNK);
    for z in interior.clone() {
        for y in interior.clone() {
            for x in interior.clone() {
                lamps.push(Lamp {
                    cell: UVec3::new(x, y, z),
                    level,
                    color,
                });
            }
        }
    }
    lamps
}

impl<I: Copy + PartialEq> Cells<I> {
    /// Returns the cells of `chunk`, reading which voxels emit light from
    /// `emission` and which hold a light filter from `filters`.
    ///
    /// The voxel that stands for a cell makes it open, a filter cell or
    /// opaque. Where data voxels are finer than cells, a cell whose middle
    /// voxel is translucent keeps its filter, even if it holds air too. A
    /// cell whose middle voxel is opaque is open if any voxel in it is air.
    fn of(
        chunk: &ChunkData<I>,
        emission: &EmissionTable<I>,
        filters: &FilterTable<I>,
    ) -> Self {
        let uniform = |open: bool| Self {
            open: vec![if open { ALL_CELLS } else { 0 }; SIDE * SIDE],
            filters: Vec::new(),
            lamps: Vec::new(),
            materials: Vec::new(),
        };
        let voxels = match (&chunk.fill_type, &chunk.voxels) {
            (FillType::Empty, _) => return uniform(true),
            (FillType::Uniform(voxel), _) => {
                return match (voxel, filters.filter_of(voxel)) {
                    (WorldVoxel::Solid(material), Some(filter)) => Self {
                        filters: vec![(filter, vec![ALL_CELLS; SIDE * SIDE])],
                        lamps: uniform_lamps(emission, *material),
                        materials: vec![*material],
                        ..uniform(true)
                    },
                    // A chunk whose padding is opaque too lights no cell.
                    _ => uniform(!voxel.is_solid()),
                };
            }
            (FillType::Mixed, Some(voxels)) => voxels,
            (FillType::Mixed, None) => unreachable!("a mixed chunk stores its voxels"),
        };
        let shape = chunk.data_shape;
        let lod_level = chunk.key.lod_level;
        let ranges: [Vec<CellRange>; 3] = std::array::from_fn(|axis| {
            (0..SIDE)
                .map(|cell| CellRange::of(cell, shape[axis], lod_level))
                .collect()
        });
        let (row, slab) = (shape.x as usize, (shape.x * shape.y) as usize);
        let at = |x: u32, y: u32, z: u32| {
            voxels[x as usize + y as usize * row + z as usize * slab]
        };
        let mut open = vec![0; SIDE * SIDE];
        let mut cell_filters: Vec<(LightFilter, Vec<u64>)> = Vec::new();
        let mut lamps = Vec::new();
        let mut materials = Vec::new();
        // Neighbouring cells mostly hold the same material. Keeping the last
        // material, its filter and what it gives off skips the lookups in
        // `filters` and `emission` for each cell that holds it again.
        type Properties = (Option<LightFilter>, Option<(u8, u16)>);
        let mut last: Option<(I, Properties)> = None;
        let mut properties = |material: I| -> Properties {
            match last {
                Some((held, properties)) if held == material => properties,
                _ => {
                    let emits = emission
                        .get(material)
                        .map(|emitter| (emitter.level, emission.color(emitter.material)));
                    let properties = (filters.get(material), emits);
                    last = Some((material, properties));
                    properties
                }
            }
        };
        let mut noted = None;
        let mut note = |material: I| {
            if noted != Some(material) {
                if !materials.contains(&material) {
                    materials.push(material);
                }
                noted = Some(material);
            }
        };
        let mut filter_at = 0;
        for z in 0..SIDE {
            let rz = &ranges[2][z];
            for y in 0..SIDE {
                let ry = &ranges[1][y];
                for x in 0..SIDE {
                    let rx = &ranges[0][x];
                    let middle = at(rx.middle, ry.middle, rz.middle);
                    let (filter, emits) = match middle {
                        WorldVoxel::Solid(material) => properties(material),
                        _ => (None, None),
                    };
                    if let (Some(filter), WorldVoxel::Solid(material)) = (filter, middle)
                    {
                        note(material);
                        open[x + y * SIDE] |= 1 << z;
                        if let Some((level, color)) = emits {
                            lamps.push(Lamp {
                                cell: UVec3::new(x as u32, y as u32, z as u32),
                                level,
                                color,
                            });
                        }
                        if cell_filters.get(filter_at).map(|(held, _)| *held)
                            != Some(filter)
                        {
                            filter_at = cell_filters
                                .iter()
                                .position(|(held, _)| *held == filter)
                                .unwrap_or_else(|| {
                                    cell_filters.push((filter, vec![0; SIDE * SIDE]));
                                    cell_filters.len() - 1
                                });
                        }
                        cell_filters[filter_at].1[x + y * SIDE] |= 1 << z;
                        continue;
                    }
                    let is_open = !middle.is_solid()
                        || !(rx.single() && ry.single() && rz.single())
                            && (rz.low..=rz.high).any(|dz| {
                                (ry.low..=ry.high).any(|dy| {
                                    (rx.low..=rx.high)
                                        .any(|dx| !at(dx, dy, dz).is_solid())
                                })
                            });
                    if is_open {
                        open[x + y * SIDE] |= 1 << z;
                    } else if let WorldVoxel::Solid(material) = middle {
                        note(material);
                        if let Some((level, color)) = emits {
                            lamps.push(Lamp {
                                cell: UVec3::new(x as u32, y as u32, z as u32),
                                level,
                                color,
                            });
                        }
                    }
                }
            }
        }
        Self {
            open,
            filters: cell_filters,
            lamps,
            materials,
        }
    }

    /// Returns a run over these cells that meets each light filter as
    /// `pass` says, with no source.
    fn run<'a>(&'a self, pass: &'a dyn Fn(&LightFilter) -> Pass) -> CellRun<'a> {
        CellRun {
            open: &self.open,
            filters: &self.filters,
            pass,
            lit: None,
            joining: &[],
            lamps: &[],
            arrivals: &[],
        }
    }

    /// Returns the light filter of the padded cell at `x`, `y`, `z`, or
    /// `None` for an open or opaque cell.
    fn filter_at(&self, x: usize, y: usize, z: usize) -> Option<&LightFilter> {
        self.filters
            .iter()
            .find(|(_, cells)| cells[x + y * SIDE] >> z & 1 == 1)
            .map(|(filter, _)| filter)
    }

    fn is_open(&self, x: usize, y: usize, z: usize) -> bool {
        self.open[x + y * SIDE] >> z & 1 == 1
    }

    /// Returns the packed light colours of the emissive cells, each once and
    /// sorted. Returns none if every emissive cell gives white and no cell
    /// holds a light filter with a colour, so voxel light stays white.
    fn light_colors(&self) -> Vec<u16> {
        let colored_filter = self.filters.iter().any(|(filter, _)| filter.is_colored());
        if !colored_filter && self.lamps.iter().all(|lamp| lamp.color == WHITE) {
            return Vec::new();
        }
        let mut colors: Vec<u16> = Vec::new();
        for lamp in &self.lamps {
            if !colors.contains(&lamp.color) {
                colors.push(lamp.color);
            }
        }
        colors.sort_unstable();
        colors
    }

    /// Returns the bytes of the colour slot of the chunk.
    ///
    /// `colors` holds the packed light colour of the voxel light of each
    /// cell, in slot order. Each cell holds its colour from `colors`, except
    /// that an emissive cell holds the light colour it gives off. The edges
    /// and corners of the shell are left at 0.
    fn color_slot_bytes(&self, colors: &[u16]) -> Box<[u8]> {
        let mut bytes = color_bytes(colors);
        for lamp in &self.lamps {
            put_color(&mut bytes, cell_index(lamp.cell), lamp.color);
        }
        clear_shell_edges(&mut bytes, COLOR_TEXEL_BYTES);
        bytes
    }

    /// The interior columns whose cell in the padding row above the chunk is
    /// open.
    fn top_open(&self) -> Columns {
        let mut top = [0; CHUNK];
        for (x, column) in top.iter_mut().enumerate() {
            let row = self.open[x + 1 + (SIDE - 1) * SIDE];
            *column = (row >> 1) as u32;
        }
        top
    }

    /// Returns the cells with direct sky of colour component `component`,
    /// padding included, given the answer of the walk above the chunk. A
    /// padding column takes the answer of the interior column beside it.
    ///
    /// Direct sky falls down each column the walk found clear to the first
    /// opaque cell. Each cell of a column starts from the drop the walk
    /// summed above it, and adds `width` voxels of the filter of each filter
    /// cell down to itself, its own included. The sum is rounded once, by
    /// [`rounds_in_cells`] for sky light of `reach`. A cell of no rounds is
    /// lit, and a cell of more joins the light at the end of its round, up to
    /// `last`, the reach of the box. A column stops where a filter blocks
    /// the component.
    ///
    /// Where no filter has a colour, every component drops by the dim of the
    /// filters, so any component serves the one run of sky light.
    fn direct_sky(
        &self,
        walk: &WalkAnswer<I>,
        (width, reach, last): (u32, u32, u32),
        component: usize,
    ) -> DirectCells {
        let mut lit = vec![0; SIDE * SIDE];
        let mut joining: Vec<(u32, Vec<u64>)> = Vec::new();
        for z in 0..SIDE {
            let iz = z.clamp(1, CHUNK) - 1;
            for x in 0..SIDE {
                let ix = x.clamp(1, CHUNK) - 1;
                if walk.clear[ix] >> iz & 1 == 0 {
                    continue;
                }
                let mut drop = walk
                    .drops
                    .as_ref()
                    .map_or(0.0, |drops| drops[column(ix, iz)][component]);
                for y in (0..SIDE).rev() {
                    if !self.is_open(x, y, z) {
                        break;
                    }
                    if let Some(filter) = self.filter_at(x, y, z) {
                        drop += filter.drops()[component] * width as f32;
                    }
                    let rounds = rounds_in_cells(drop, reach, width);
                    if rounds == 0 {
                        lit[x + y * SIDE] |= 1 << z;
                        continue;
                    }
                    if rounds > last {
                        break;
                    }
                    let at = match joining.iter().position(|(held, _)| *held == rounds) {
                        Some(at) => at,
                        None => {
                            joining.push((rounds, vec![0; SIDE * SIDE]));
                            joining.len() - 1
                        }
                    };
                    joining[at].1[x + y * SIDE] |= 1 << z;
                }
            }
        }
        joining.sort_by_key(|(rounds, _)| *rounds);
        DirectCells { lit, joining }
    }

    /// Returns the sky light levels of the cells in slot order, from one run
    /// of sky light of `reach` in cells `width` voxels wide.
    ///
    /// With a `component`, it runs the component run of that colour
    /// component: direct sky falls by the drops of that component, and each
    /// filter cell delays the run by the drop of that component, or closes
    /// where the filter blocks it. With none, it runs the one run of a chunk
    /// whose cells and walk hold no filter with a colour, which meets every
    /// filter by its dim.
    fn sky_run(
        &self,
        walk: &WalkAnswer<I>,
        (width, reach): (u32, u32),
        scale: &LevelScale,
        shape: LightShape,
        component: Option<usize>,
    ) -> Vec<u8> {
        let direct =
            self.direct_sky(walk, (width, reach, scale.reach()), component.unwrap_or(0));
        if direct.joining.is_empty() && direct.lit == self.open {
            return lit_levels(&direct.lit, scale.precision().top());
        }
        if direct.joining.is_empty() && direct.lit.iter().all(|column| *column == 0) {
            return vec![0; SLOT_TEXELS];
        }
        let pass = |filter: &LightFilter| match component {
            Some(component) => Pass::of_component(filter, component, reach),
            None => Pass::by_dim(filter, reach),
        };
        let run = CellRun {
            lit: Some(&direct.lit),
            joining: &direct.joining,
            ..self.run(&pass)
        };
        spread(&run, scale, shape).0
    }

    /// The bytes of the chunk's slot, in the format of `precision`: each
    /// cell's sky light and voxel light, a lamp marker in each emissive cell,
    /// and the shell's edges and corners left at 0.
    fn slot_bytes(
        &self,
        sky: &[u8],
        voxel: &[u8],
        precision: LightPrecision,
    ) -> Box<[u8]> {
        let wide = texel_bytes(precision);
        let mut bytes = vec![0; SLOT_TEXELS * wide].into_boxed_slice();
        for (texel, (sky, voxel)) in sky.iter().zip(voxel).enumerate() {
            put_texel(&mut bytes, texel, *sky, *voxel, precision);
        }
        for lamp in &self.lamps {
            put_lamp(&mut bytes, cell_index(lamp.cell), lamp.level, precision);
        }
        clear_shell_edges(&mut bytes, wide);
        bytes
    }

    /// Returns what the faces of the chunk read from `bytes`, a slot in the
    /// format of `precision`, and from `colors` and `sky_colors`.
    ///
    /// `colors` holds the packed light colour of the voxel light of each
    /// cell, in slot order. It is `None` in a chunk whose emissive cells all
    /// give white, and then no light colour is read. `sky_colors` holds the
    /// packed sky light colour of each cell the same way, and is `None` in a
    /// chunk that ran sky light once.
    ///
    /// Faces read the open cells, filter cells included, that touch one of
    /// the opaque cells or filter cells of the chunk by a face, an edge or a
    /// corner, as at level 0, padding included. A chunk with no such cell
    /// reads all its open interior cells. The chunk needs a slot in these
    /// cases:
    ///
    /// - Its faces see more than one level, or more than one light colour.
    /// - Its faces see a sky light colour other than white, which a tag
    ///   without a slot can't hold.
    /// - One of its emissive cells touches an open cell.
    fn faces_see(
        &self,
        bytes: &[u8],
        precision: LightPrecision,
        (colors, sky_colors): (Option<&[u16]>, Option<&[u16]>),
    ) -> CoarseFacesSee {
        let interior = ALL_CELLS & !1 & !(1 << (SIDE - 1));
        // Faces of filter cells need light as those of opaque cells do. A
        // chunk with no filter cell builds no columns of them.
        let filtered: Option<Vec<u64>> = (!self.filters.is_empty()).then(|| {
            (0..SIDE * SIDE)
                .map(|i| {
                    self.filters
                        .iter()
                        .fold(0, |held, (_, cells)| held | cells[i])
                })
                .collect()
        });
        let solid = |x: usize, y: usize| -> u64 {
            if (1..=CHUNK).contains(&x) && (1..=CHUNK).contains(&y) {
                let i = x + y * SIDE;
                let held = filtered.as_ref().map_or(0, |filtered| filtered[i]);
                let column = (!self.open[i] | held) & interior;
                column | column << 1 | column >> 1
            } else {
                0
            }
        };
        let mut sky = [0u32; 256];
        let mut voxel = [0u32; 256];
        let mut seen_colors = SeenColors::default();
        let mut seen_sky_colors = SeenColors::default();
        let mut count = |cells: &dyn Fn(usize, usize) -> u64| {
            let mut any = false;
            for y in 0..SIDE {
                for x in 0..SIDE {
                    let mut bits = cells(x, y);
                    while bits != 0 {
                        let z = bits.trailing_zeros();
                        bits &= bits - 1;
                        let cell = cell_index(UVec3::new(x as u32, y as u32, z));
                        let (sky_level, voxel_level) = texel_at(bytes, cell, precision);
                        sky[sky_level as usize] += 1;
                        voxel[voxel_level as usize] += 1;
                        any = true;
                        if let Some(colors) = colors.filter(|_| voxel_level > 0) {
                            seen_colors.add(colors[cell], voxel_level);
                        }
                        if let Some(colors) = sky_colors.filter(|_| sky_level > 0) {
                            seen_sky_colors.add(colors[cell], sky_level);
                        }
                    }
                }
            }
            any
        };
        let touching = |x: usize, y: usize| -> u64 {
            let edge_x = x == 0 || x == SIDE - 1;
            let edge_y = y == 0 || y == SIDE - 1;
            if edge_x && edge_y {
                return 0;
            }
            let mut near = 0;
            for ny in y.saturating_sub(1)..(y + 2).min(SIDE) {
                for nx in x.saturating_sub(1)..(x + 2).min(SIDE) {
                    near |= solid(nx, ny);
                }
            }
            let mut cells = near & self.open[x + y * SIDE] & ALL_CELLS;
            if edge_x || edge_y {
                cells &= interior;
            }
            cells
        };
        if !count(&touching) {
            count(&|x, y| {
                if (1..=CHUNK).contains(&x) && (1..=CHUNK).contains(&y) {
                    self.open[x + y * SIDE] & interior
                } else {
                    0
                }
            });
        }
        let touches_open = |lamp: &&Lamp| {
            let cell = lamp.cell;
            let (x, y, z) = (cell.x as usize, cell.y as usize, cell.z as usize);
            let inside = |v: usize| (1..=CHUNK).contains(&v);
            if !(inside(x) && inside(y) && inside(z)) {
                return false;
            }
            let around = (0b111u64 << z) >> 1;
            (y - 1..=y + 1).any(|ny| {
                (x - 1..=x + 1).any(|nx| self.open[nx + ny * SIDE] & around != 0)
            })
        };
        let mut lamp = false;
        for touching in self.lamps.iter().filter(touches_open) {
            lamp = true;
            if colors.is_none() {
                break;
            }
            seen_colors.seen = seen_colors.seen.join(Seen::One(touching.color));
        }
        let levels =
            |counts: &[u32; 256]| counts.iter().filter(|count| **count > 0).count();
        let sky_color = seen_sky_colors.seen;
        let needs_slot = lamp
            || levels(&sky) > 1
            || levels(&voxel) > 1
            || seen_colors.seen == Seen::Mixed
            || !matches!(sky_color, Seen::Nothing | Seen::One(WHITE));
        let (sky_tenth, tenth) = (brightest_tenth(&sky), brightest_tenth(&voxel));
        CoarseFacesSee {
            levels: (sky_tenth, tenth),
            needs_slot,
            color: seen_colors.seen,
            fallback: seen_colors.most_common(tenth),
            sky_color,
            sky_fallback: seen_sky_colors.most_common(sky_tenth),
        }
    }
}

/// Returns the bytes of a colour slot holding `colors`, the packed colour of
/// each cell in slot order, with the edges and corners of its shell left at
/// 0.
fn color_bytes(colors: &[u16]) -> Box<[u8]> {
    let mut bytes = vec![0; SLOT_TEXELS * COLOR_TEXEL_BYTES].into_boxed_slice();
    for (texel, color) in colors.iter().enumerate() {
        if *color != WHITE {
            put_color(&mut bytes, texel, *color);
        }
    }
    clear_shell_edges(&mut bytes, COLOR_TEXEL_BYTES);
    bytes
}

/// Sets the edges and corners of the shell to 0 in `bytes`, a slot or a
/// colour slot with `wide` bytes a texel.
fn clear_shell_edges(bytes: &mut [u8], wide: usize) {
    let edge = |v: usize| v == 0 || v == SIDE - 1;
    for y in 0..SIDE {
        for x in 0..SIDE {
            let zs: &[usize] = match (edge(x), edge(y)) {
                (true, true) => &[],
                (true, false) | (false, true) => &[0, SIDE - 1],
                (false, false) => continue,
            };
            let cell = |z: usize| cell_index(UVec3::new(x as u32, y as u32, z as u32));
            let mut clear =
                |z: usize| bytes[cell(z) * wide..(cell(z) + 1) * wide].fill(0);
            if zs.is_empty() {
                (0..SIDE).for_each(&mut clear);
            } else {
                zs.iter().copied().for_each(&mut clear);
            }
        }
    }
}

/// Spreads voxel light through the open cells of the chunk once per light
/// colour in `colors`, each run from the emissive cells of that colour alone,
/// as at level 0.
///
/// Returns two lists in slot order, padding included: the level of each
/// cell, which is the highest level any run gives it, and the packed light
/// colour of its voxel light. A cell that one run lights takes the colour of
/// that run. A cell that several runs light takes their colours, mixed by
/// [`RunMixer`] at their levels. A cell that no run lights holds white.
///
/// A run meets a filter cell with a colour as at level 0: it hands its light
/// on to the component runs of pure red, green and blue, which start from
/// those cells after every colour run (see [`color`](super::color)). The
/// rounds of a hand-off count the cell as `width` voxels of its filter, for
/// voxel light of `reach` counted in voxels. Emissive cells of a pure
/// component colour run inside that component run.
///
/// The cost grows with the light colours in `colors`, plus at most three
/// component runs where a run reached a filter cell with a colour.
fn spread_colors<I: Copy + PartialEq>(
    cells: &Cells<I>,
    colors: &[u16],
    (reach, width): (u32, u32),
    scale: &LevelScale,
    shape: LightShape,
    counters: &LightCounters,
) -> (Vec<u8>, Vec<u16>) {
    let lamps_of = |color: u16| -> Vec<Lamp> {
        cells
            .lamps
            .iter()
            .filter(|lamp| lamp.color == color)
            .copied()
            .collect()
    };
    let run = |light: [f32; 3], lamps: &[Lamp], arrivals: &[CellArrival]| {
        let pass = |filter: &LightFilter| Pass::of_run(filter, light, reach);
        let run = CellRun {
            lamps,
            arrivals,
            ..cells.run(&pass)
        };
        spread(&run, scale, shape)
    };
    // The emissive cells of each component run, and the cells where it joins.
    let mut components: [(Vec<Lamp>, Vec<CellArrival>); 3] = Default::default();
    let mut run_colors = Vec::new();
    let mut runs: Vec<Vec<u8>> = Vec::new();
    for &color in colors {
        if let Some(c) = COMPONENT_COLORS.iter().position(|held| *held == color) {
            components[c].0 = lamps_of(color);
            continue;
        }
        let light = unpack(color).to_f32_array_no_alpha();
        let (levels, hand_offs) = run(light, &lamps_of(color), &[]);
        for (round, filter, cell) in hand_offs {
            let after = hand_off_rounds(&filter, light, reach, width);
            for ((_, arrivals), after) in components.iter_mut().zip(after) {
                if let Some(after) = after {
                    arrivals.push((round + after, cell));
                }
            }
        }
        run_colors.push(color);
        runs.push(levels);
    }
    for (c, (lamps, arrivals)) in components.iter().enumerate() {
        if lamps.is_empty() && arrivals.is_empty() {
            continue;
        }
        if !arrivals.is_empty() {
            counters.component_runs.fetch_add(1, Ordering::Relaxed);
        }
        let (levels, hand_offs) = run(component_light(c), lamps, arrivals);
        debug_assert!(hand_offs.is_empty(), "a component run never hands off");
        run_colors.push(COMPONENT_COLORS[c]);
        runs.push(levels);
    }
    if runs.len() > 1 {
        counters
            .color_runs
            .fetch_add(runs.len() as u64, Ordering::Relaxed);
    }
    let mixer = RunMixer::new(&run_colors, scale.precision());
    let mut levels = vec![0; SLOT_TEXELS];
    let mut packed = vec![WHITE; SLOT_TEXELS];
    for texel in 0..SLOT_TEXELS {
        if let Some((top, color)) = mixer.mix(|run| runs[run][texel]) {
            levels[texel] = top;
            packed[texel] = color;
        }
    }
    (levels, packed)
}

/// Returns the sky light level and the packed sky light colour of each cell
/// in slot order, from the three component runs `runs` of red, green and
/// blue, with levels in steps of `precision`.
///
/// The level of a cell is the highest of the three, and its colour the three
/// mixed by the fixed mixing curve, through a [`ComponentMixer`], as at level
/// 0. A cell that no run lights holds white.
fn mixed_components(
    runs: &[Vec<u8>; 3],
    precision: LightPrecision,
) -> (Vec<u8>, Vec<u16>) {
    let mixer = ComponentMixer::new(precision);
    let mut levels = vec![0; SLOT_TEXELS];
    let mut colors = vec![WHITE; SLOT_TEXELS];
    for texel in 0..SLOT_TEXELS {
        let (top, color) = mixer.mix([runs[0][texel], runs[1][texel], runs[2][texel]]);
        if top > 0 {
            levels[texel] = top;
            colors[texel] = color;
        }
    }
    (levels, colors)
}

/// The brightest level that, with every brighter one, makes up at least a
/// tenth of `counts`, or 0 with nothing counted.
fn brightest_tenth(counts: &[u32; 256]) -> u8 {
    let total: u32 = counts.iter().sum();
    let mut covered = 0;
    for level in (0..256).rev() {
        covered += counts[level];
        if covered > 0 && covered * 10 >= total {
            return level as u8;
        }
    }
    0
}

/// Which data voxels along one axis make up a cell.
struct CellRange {
    /// The data voxel at the cell's middle.
    middle: u32,
    /// The first and last data voxels inside the cell, which are the middle
    /// one alone unless data voxels are finer than cells.
    low: u32,
    high: u32,
}

impl CellRange {
    /// The data voxels of padded cell `cell`, in a chunk at `lod_level` with
    /// `extent` data voxels along the axis.
    fn of(cell: usize, extent: u32, lod_level: u8) -> Self {
        if extent == PADDED_CHUNK_SIZE {
            let cell = cell as u32;
            return Self {
                middle: cell,
                low: cell,
                high: cell,
            };
        }
        let width = 1i32 << lod_level;
        let spacing =
            (CHUNK_SIZE_I << lod_level) as f32 / extent.saturating_sub(2).max(1) as f32;
        // Data voxel `c` covers the voxels from `floor((c - 1) × spacing)`.
        let covering = |offset: i32| {
            let coordinate = ((offset as f32 + 1.0) / spacing).ceil() as i64;
            coordinate.clamp(0, extent as i64 - 1) as u32
        };
        let start = (cell as i32 - 1) * width;
        let middle = covering(start + width / 2);
        if spacing >= width as f32 {
            Self {
                middle,
                low: middle,
                high: middle,
            }
        } else {
            Self {
                middle,
                low: covering(start),
                high: covering(start + width - 1),
            }
        }
    }

    fn single(&self) -> bool {
        self.low == self.high
    }
}

/// Whether the padded cell `cell` of the coarse `chunk` isn't opaque, as its
/// chunk task saw it under the light filters `filters`, so that it holds
/// light: see [`Cells::of`].
pub(crate) fn cell_is_open<I: Copy + PartialEq>(
    chunk: &ChunkData<I>,
    cell: UVec3,
    filters: &FilterTable<I>,
) -> bool {
    let voxels = match (&chunk.fill_type, &chunk.voxels) {
        (FillType::Empty, _) => return true,
        (FillType::Uniform(voxel), _) => return !filters.is_opaque(voxel),
        (FillType::Mixed, Some(voxels)) => voxels,
        (FillType::Mixed, None) => unreachable!("a mixed chunk stores its voxels"),
    };
    let shape = chunk.data_shape;
    let [rx, ry, rz] = std::array::from_fn(|axis| {
        CellRange::of(cell[axis] as usize, shape[axis], chunk.key.lod_level)
    });
    let (row, slab) = (shape.x as usize, (shape.x * shape.y) as usize);
    let at = |x: u32, y: u32, z: u32| {
        &voxels[x as usize + y as usize * row + z as usize * slab]
    };
    !filters.is_opaque(at(rx.middle, ry.middle, rz.middle))
        || (rz.low..=rz.high).any(|z| {
            (ry.low..=ry.high)
                .any(|y| (rx.low..=rx.high).any(|x| !at(x, y, z).is_solid()))
        })
}

/// The level `top` in the `lit` cells and 0 elsewhere, in slot order.
fn lit_levels(lit: &[u64], top: u8) -> Vec<u8> {
    let mut levels = vec![0; SLOT_TEXELS];
    write_bits(&mut levels, lit, top);
    levels
}

/// Writes `level` into `levels`, in slot order, at each cell set in `cells`.
fn write_bits(levels: &mut [u8], cells: &[u64], level: u8) {
    for y in 0..SIDE {
        for x in 0..SIDE {
            let mut bits = cells[x + y * SIDE];
            while bits != 0 {
                let z = bits.trailing_zeros();
                bits &= bits - 1;
                levels[cell_index(UVec3::new(x as u32, y as u32, z))] = level;
            }
        }
    }
}

thread_local! {
    /// Each thread's boxes for coarse chunks, one per row width and reach,
    /// kept apart from level 0's so neither replaces the other's.
    static ONE_WORD_BOXES: RefCell<Vec<LightBox<u64>>> = const { RefCell::new(Vec::new()) };
    static TWO_WORD_BOXES: RefCell<Vec<LightBox<TwoWords>>> = const { RefCell::new(Vec::new()) };
}

/// Spreads sky light or voxel light through the cells of `run`, from its
/// sources. Returns the level of each cell in slot order, padding included,
/// and the cells where the run handed off.
///
/// A filter cell delays light by the rounds of its pass, which counts the
/// cell as `width` voxels of its filter: a round of the chunk crosses
/// `width` voxels, so a cell delays light by the rounds that one voxel of
/// its filter takes at level 0.
fn spread(
    run: &CellRun,
    scale: &LevelScale,
    shape: LightShape,
) -> (Vec<u8>, Vec<CellHandOff>) {
    let (planes, shell, hand_offs) = if scale.reach() <= MAX_ONE_WORD_REACH {
        run_in(&ONE_WORD_BOXES, run, scale, shape)
    } else {
        run_in(&TWO_WORD_BOXES, run, scale, shape)
    };
    let lit = run.lit;
    let mut levels = vec![0; SLOT_TEXELS];
    for y in 0..CHUNK {
        for x in 0..CHUNK {
            let column = x + y * CHUNK;
            let mut reached = planes.iter().fold(0, |any, plane| any | plane[column]);
            while reached != 0 {
                let z = reached.trailing_zeros() as usize;
                reached &= reached - 1;
                let level: u8 = planes
                    .iter()
                    .enumerate()
                    .map(|(bit, plane)| ((plane[column] >> z & 1) as u8) << bit)
                    .sum();
                let cell = UVec3::new(x as u32 + 1, y as u32 + 1, z as u32 + 1);
                levels[cell_index(cell)] = level;
            }
        }
    }
    for face in Face::ALL {
        for v in 0..CHUNK {
            for u in 0..CHUNK {
                let level = shell[face as usize][u + v * CHUNK];
                if level > 0 {
                    levels[cell_index(shell_cell(face, u, v))] = level;
                }
            }
        }
    }
    if let Some(lit) = lit {
        write_bits(&mut levels, lit, scale.precision().top());
    }
    (levels, hand_offs)
}

/// The planes and shell levels of one run, and the cells where it handed
/// off.
type RunLevels = (
    Box<[Plane]>,
    Box<super::kernel::ShellLevels>,
    Vec<CellHandOff>,
);

fn run_in<R: Row>(
    cached: &'static LocalKey<RefCell<Vec<LightBox<R>>>>,
    run: &CellRun,
    scale: &LevelScale,
    shape: LightShape,
) -> RunLevels {
    let CellRun {
        open,
        filters,
        pass,
        lit,
        joining,
        lamps,
        arrivals,
    } = *run;
    cached.with_borrow_mut(|boxes| {
        let reach = scale.reach() as usize;
        let index = match boxes
            .iter()
            .position(|light_box| light_box.reach() == reach)
        {
            Some(index) => index,
            None => {
                boxes.push(LightBox::new(scale.reach()));
                boxes.len() - 1
            }
        };
        let light_box = &mut boxes[index];
        light_box.capture_shell();
        // The box holds the chunk's cells with its padding one cell inside
        // the box's reach.
        let offset = reach - 1;
        let side = CHUNK + 2 * reach;
        let fill = |rows: &mut [R], cells: &[u64]| {
            rows.fill(R::ZERO);
            for y in 0..SIDE {
                for x in 0..SIDE {
                    rows[x + offset + (y + offset) * side] =
                        R::from_u64(cells[x + y * SIDE]) << offset;
                }
            }
        };
        let rows_of = |cells: &[u64]| {
            let mut rows = vec![R::ZERO; side * side];
            fill(&mut rows, cells);
            rows
        };
        fill(light_box.open_rows_mut(), open);
        if let Some(lit) = lit {
            fill(light_box.lit_rows_mut(), lit);
        }
        // A filter cell that delays light is closed, and the waiting list
        // watches it. A lit cell holds the top level, so it stays open.
        let unlit = |row: usize| lit.map_or(u64::MAX, |lit| !lit[row]);
        // An emissive filter cell stays closed and waits even with no delay,
        // since a seed opens its cell for its own round only. An open one
        // would close for good after that round. Only voxel light seeds
        // lamps, and only sky light starts lit.
        let glowing: Option<Vec<u64>> = (lit.is_none() && !lamps.is_empty()).then(|| {
            let mut glowing = vec![0; SIDE * SIDE];
            for lamp in lamps {
                let row = lamp.cell.x as usize + lamp.cell.y as usize * SIDE;
                glowing[row] |= 1 << lamp.cell.z;
            }
            glowing
        });
        let mut waiting = Waiting::<R>::default();
        let mut handing = Vec::new();
        for (filter, cells) in filters {
            let delay = match pass(filter) {
                Pass::Delay(0) if glowing.is_none() => continue,
                Pass::Delay(0) => Some(0),
                Pass::Delay(delay) => Some(delay),
                Pass::HandOff => {
                    handing.push(*filter);
                    Some(HAND_OFF + handing.len() as u32 - 1)
                }
                Pass::Closed => None,
            };
            let closed: Vec<u64> = (0..SIDE * SIDE)
                .map(|row| match (delay, &glowing) {
                    (Some(0), Some(glowing)) => cells[row] & glowing[row],
                    _ => cells[row] & unlit(row),
                })
                .collect();
            let rows = rows_of(&closed);
            for (open, closed) in light_box.open_rows_mut().iter_mut().zip(&rows) {
                *open &= !*closed;
            }
            if let Some(delay) = delay {
                waiting.watch.extend(
                    rows.into_iter()
                        .enumerate()
                        .filter(|(_, bits)| *bits != R::ZERO)
                        .map(|(row, bits)| (row as u32, delay, bits)),
                );
            }
        }
        let cell_row = |cell: UVec3| {
            (cell.x as usize + offset + (cell.y as usize + offset) * side) as u32
        };
        waiting
            .arrivals
            .extend(arrivals.iter().map(|&(round, cell)| {
                (round, cell_row(cell), R::ONE << (cell.z as usize + offset))
            }));
        let joining: Vec<(usize, Vec<R>)> = joining
            .iter()
            .map(|(round, cells)| (*round as usize, rows_of(cells)))
            .collect();
        let mut seeds: Vec<Seed> = lamps
            .iter()
            .filter_map(|lamp| {
                Some(Seed {
                    x: (lamp.cell.x as usize + offset) as u8,
                    y: (lamp.cell.y as usize + offset) as u8,
                    z: (lamp.cell.z as usize + offset) as u8,
                    start: scale.start(scale.precision().of_whole(lamp.level))?,
                })
            })
            .collect();
        seeds.sort_by_key(|seed| seed.start);
        let mut planes = empty_planes(scale.precision());
        let mut faces = [0; 6];
        let mut hand_offs = Vec::new();
        if waiting.watch.is_empty() && waiting.arrivals.is_empty() {
            light_box.spread(
                &seeds,
                lit.is_some(),
                &joining,
                shape,
                scale,
                &mut planes,
                &mut faces,
            );
        } else {
            light_box.spread_filtered(
                &seeds,
                lit.is_some(),
                &joining,
                shape,
                scale,
                &mut planes,
                &mut faces,
                &mut waiting,
            );
            for &(round, filter, row, bits) in &waiting.hand_offs {
                let (row, filter) = (row as usize, handing[filter as usize]);
                let (x, y) = (row % side - offset, row / side - offset);
                for word in 0..R::BITS / 32 {
                    let mut bits = (bits >> (word * 32)).low_u32();
                    while bits != 0 {
                        let z = word * 32 + bits.trailing_zeros() as usize - offset;
                        bits &= bits - 1;
                        let cell = UVec3::new(x as u32, y as u32, z as u32);
                        hand_offs.push((round, filter, cell));
                    }
                }
            }
        }
        let shell = Box::new(*light_box.shell_levels().expect("the shell is captured"));
        (planes, shell, hand_offs)
    })
}

/// The walk above a coarse chunk that finds which of its columns sky light
/// falls into.
///
/// It reads the lookups of the world for the chunks it passes through, at
/// the LOD level of its chunk. Voxel edits come first, since the data of the
/// chunk can't answer for voxels outside it. Its rows start one cell above
/// the padding row of the chunk, and their step doubles every 8 rows. So a
/// thin roof just above is seen, and a thick one far above still is, up to
/// where the sky rule of the world stops looking. Rows in a chunk position
/// whose fill hint says air cost no lookups, and a position whose hint says
/// opaque blocks every column.
///
/// Light filters on the way dim the sky light of a column without blocking
/// it. Each row of a filter adds the drop of the filter times the voxels the
/// step of the row stands for, so a thick lake far above still drops about
/// as much as it would at level 0. A position whose fill hint is a
/// translucent material adds its filter once for each voxel of its height,
/// `32 × width`, and costs no lookups. The drops of a column add up in
/// levels, one sum for each colour component, and the chunk rounds them once
/// with its own filter cells (see [`Cells::direct_sky`]).
///
/// It walks as many columns as [`WALK_BUDGET`] lookups carry: each column
/// alone if it can, and otherwise one column in the middle of each square
/// block of columns, blocks up to 32 wide, answering for the whole block.
pub(crate) struct CoarseWalk<I> {
    /// The voxel at the minimum corner of the chunk.
    min: IVec3,
    width: i32,
    /// The rows of the walk, lowest first.
    rows: Vec<WalkRow>,
    /// The fill hint of each chunk position that rows lie in, lowest first.
    /// It is `Unknown` for a position voxel edits reach.
    regions: Vec<FillHint<I>>,
    /// The voxel edits of the world, if any lie in the positions the walk
    /// passes.
    edits: Option<VoxelEditReader<I>>,
    /// The generator of the world, whose lookups the walk reads.
    generator: SharedGenerator<I>,
}

/// A row of a [`CoarseWalk`].
#[derive(Clone, Copy, Debug)]
struct WalkRow {
    y: i32,
    /// How many voxels of height the row stands for: the distance to the
    /// next row, or to where the walk stops.
    step: i32,
    /// The index of the chunk position holding the row in
    /// [`CoarseWalk::regions`].
    region: usize,
}

/// What a [`CoarseWalk`] found above a coarse chunk.
pub(crate) struct WalkAnswer<I> {
    /// The interior columns sky light falls into, bit `z` of word `x`.
    clear: Columns,
    /// The levels the light filters above the chunk drop the red, green and
    /// blue sky light of each interior column by, at [`column`], or `None`
    /// where they drop none. A component that a filter blocks drops by
    /// infinity.
    drops: Option<Box<[[f32; 3]]>>,
    /// The translucent materials the walk passed, each once.
    materials: Vec<I>,
    /// The positions of the keys whose voxels the walk couldn't read, because
    /// the generator answered `NotYet` for them. The keys are at the LOD level
    /// of the chunk, so each position is aligned to the grid of that level.
    missing: Vec<IVec3>,
}

impl<I> WalkAnswer<I> {
    /// Returns whether some column sky light falls into drops its colour
    /// components by different levels, so that it passed a light filter
    /// with a colour.
    ///
    /// Filters whose colours cancel, such as red over cyan, drop every
    /// component alike, and read as no colour.
    fn passes_color(&self) -> bool {
        let Some(drops) = &self.drops else {
            return false;
        };
        (0..CHUNK).any(|x| {
            (0..CHUNK).any(|z| {
                let [red, green, blue] = drops[column(x, z)];
                self.clear[x] >> z & 1 == 1 && (red != green || red != blue)
            })
        })
    }
}

/// Adds to `drops` the drop of each colour component through `voxels`
/// voxels of `filter`.
fn add_drops(drops: &mut [f32; 3], filter: &LightFilter, voxels: f32) {
    for (drop, by) in drops.iter_mut().zip(filter.drops()) {
        *drop += by * voxels;
    }
}

/// The index of interior column `x`, `z` in the drops of a [`WalkAnswer`].
fn column(x: usize, z: usize) -> usize {
    x * CHUNK + z
}

/// The cells of a coarse chunk that direct sky reaches, as
/// [`Cells::direct_sky`] returns them, in the layout of [`Cells::open`].
struct DirectCells {
    /// The cells direct sky lights at the top level.
    lit: Vec<u64>,
    /// The cells whose direct sky light filters dim, by the round they join
    /// the light at the end of, sorted.
    joining: Vec<(u32, Vec<u64>)>,
}

impl<I: Copy + PartialEq + 'static> CoarseWalk<I> {
    /// Starts the walk above the coarse chunk with `key` under `rule`. It
    /// reads the fill hints of `generator`, the generator of the world, now,
    /// on the main thread.
    pub fn new<C: VoxelWorldConfig<MaterialIndex = I>>(
        key: ChunkKey,
        rule: SkyRule,
        edits: &VoxelEdits<C, I>,
        generator: SharedGenerator<I>,
    ) -> Self {
        let reader = edits.reader();
        let committed = edits.committed();
        let mut edited = false;
        let mut walk = Self::with_hints(
            key,
            rule,
            |above| {
                let reached = committed.reach(above, IVec3::ZERO);
                edited |= reached;
                if reached {
                    FillHint::Unknown
                } else {
                    generator.fill_hint(above)
                }
            },
            generator.clone(),
        );
        walk.edits = edited.then_some(reader);
        walk
    }

    /// Returns the walk above the coarse chunk with `key` under `rule`, with
    /// no voxel edits, reading the fill hint of each chunk position above
    /// from `hint`.
    fn with_hints(
        key: ChunkKey,
        rule: SkyRule,
        mut hint: impl FnMut(ChunkKey) -> FillHint<I>,
        generator: SharedGenerator<I>,
    ) -> Self {
        let width = 1i64 << key.lod_level;
        let span = CHUNK_SIZE_I as i64 * width;
        let min = key.min_voxel();
        let (top, limit) = walk_heights(key, rule);
        let mut regions = Vec::new();
        let mut last_region = None;
        let mut rows: Vec<WalkRow> = Vec::new();
        let (mut y, mut step) = (top + width, width);
        while y < limit {
            let region = (y - top) / span;
            if last_region != Some(region) {
                regions.push(hint(ChunkKey::new(
                    key.position + IVec3::Y * ((region as i32 + 1) * key.extent()),
                    key.lod_level,
                )));
                last_region = Some(region);
            }
            if (rows.len() + 1).is_multiple_of(8) {
                step *= 2;
            }
            rows.push(WalkRow {
                y: y as i32,
                step: step.min(limit - y) as i32,
                region: regions.len() - 1,
            });
            y += step;
        }
        Self {
            min,
            width: width as i32,
            rows,
            regions,
            edits: None,
            generator,
        }
    }

    /// Returns which of the interior columns of the chunk set in `open` sky
    /// light falls into, bit `z` of word `x` as in `open`, with the drops of
    /// the light filters above them, the translucent materials passed, and
    /// the positions of the keys whose voxels the walk couldn't read.
    fn answer(self, open: &Columns, settings: &LightTaskSettings<I>) -> WalkAnswer<I> {
        let filters = &settings.filters;
        let mut materials = Vec::new();
        let mut note = |material: I| {
            if !materials.contains(&material) {
                materials.push(material);
            }
        };
        let mut blocked = false;
        let mut hinted = [0.0; 3];
        for hint in &self.regions {
            let FillHint::Uniform(voxel) = hint else {
                continue;
            };
            match (voxel, filters.filter_of(voxel)) {
                (WorldVoxel::Solid(material), Some(filter)) => {
                    note(*material);
                    let voxels = (CHUNK_SIZE_I * self.width) as f32;
                    add_drops(&mut hinted, &filter, voxels);
                }
                _ => blocked |= voxel.is_solid(),
            }
        }
        let answer = |clear, drops: Vec<[f32; 3]>, materials, missing| WalkAnswer {
            clear,
            drops: drops
                .iter()
                .any(|drop| drop.iter().any(|component| *component > 0.0))
                .then(|| drops.into_boxed_slice()),
            materials,
            missing,
        };
        if blocked {
            return answer([0; CHUNK], Vec::new(), Vec::new(), Vec::new());
        }
        let rows: Vec<(i32, i32)> = self
            .rows
            .iter()
            .filter(|row| self.regions[row.region] == FillHint::Unknown)
            .map(|row| (row.y, row.step))
            .collect();
        let mut drops = vec![hinted; CHUNK * CHUNK];
        if rows.is_empty() {
            return answer(*open, drops, materials, Vec::new());
        }
        let mut block = 1;
        while block < CHUNK
            && blocks_with_open(open, block) * rows.len() > WALK_BUDGET as usize
        {
            block *= 2;
        }

        // The walk reads the world at the LOD level of its chunk, as it reads
        // the fill hints above the chunk. Reading at level 0 would make the
        // light of a coarse chunk wait for level-0 voxels that no chunk in
        // view shows. A level-0 chunk with another data shape walks at level 0.
        let lod_level = self.width.trailing_zeros() as LodLevel;
        let mut lookups = ChunkLookups::at_level(self.generator, lod_level);
        let mut made = 0u64;
        let mut clear_columns = [0; CHUNK];
        let mut missing = HashSet::new();
        let blocks = CHUNK / block;
        let block_mask = if block == CHUNK {
            !0u32
        } else {
            (1u32 << block) - 1
        };
        for bz in 0..blocks {
            for bx in 0..blocks {
                let columns = block_mask << (bz * block);
                let xs = bx * block..(bx + 1) * block;
                if xs.clone().all(|x| open[x] & columns == 0) {
                    continue;
                }
                let middle = IVec3::new(
                    self.min.x + (bx * block + block / 2) as i32 * self.width,
                    0,
                    self.min.z + (bz * block + block / 2) as i32 * self.width,
                );
                // A row the generator doesn't have the voxels of yet leaves
                // the column unsettled rather than open. A coarse chunk has
                // no provisional columns and never relights, so an unsettled
                // column shows direct sky, as a provisional one would, until
                // the chunk solves again once the voxels arrive.
                let mut drop = hinted;
                let clear = rows.iter().all(|&(y, step)| {
                    let at = IVec3::new(middle.x, y, middle.z);
                    made += 1;
                    let edit = self.edits.as_ref().and_then(|edits| edits.get(at));
                    let Some(voxel) = edit.or_else(|| lookups.lookup(at)) else {
                        missing.insert(lookups.key_holding(at).position);
                        return true;
                    };
                    match (voxel, filters.filter_of(&voxel)) {
                        (WorldVoxel::Solid(material), Some(filter)) => {
                            note(material);
                            add_drops(&mut drop, &filter, step as f32);
                            true
                        }
                        _ => !voxel.is_solid(),
                    }
                });
                if clear {
                    for x in xs {
                        clear_columns[x] |= open[x] & columns;
                        for z in bz * block..(bz + 1) * block {
                            drops[column(x, z)] = drop;
                        }
                    }
                }
            }
        }
        settings
            .counters
            .coarse_lookups
            .fetch_add(made, Ordering::Relaxed);
        answer(
            clear_columns,
            drops,
            materials,
            missing.into_iter().collect(),
        )
    }
}

/// How many square blocks `block` columns wide hold a column set in `open`.
fn blocks_with_open(open: &Columns, block: usize) -> usize {
    let blocks = CHUNK / block;
    let mask = if block == CHUNK {
        !0u32
    } else {
        (1u32 << block) - 1
    };
    (0..blocks)
        .map(|bz| {
            (0..blocks)
                .filter(|bx| {
                    (bx * block..(bx + 1) * block)
                        .any(|x| open[x] >> (bz * block) & mask != 0)
                })
                .count()
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generator::generator_fn;
    use crate::light::filter::FilterTable;
    use crate::translucency::LightFilter;

    const STONE: u8 = 1;
    const LAMP: u8 = 2;
    /// Glass that drops light by 2 levels for each voxel crossed.
    const DIM_GLASS: u8 = 3;
    /// Water that drops light by 0.2 levels for each voxel crossed.
    const WATER: u8 = 4;
    /// Red glass that drops light by 1 level for each voxel crossed.
    const RED_GLASS: u8 = 5;
    /// A crystal that drops no light and glows at level 15.
    const CRYSTAL: u8 = 6;

    fn filters() -> FilterTable<u8> {
        FilterTable::new(vec![
            (CRYSTAL, LightFilter::dim(0.0)),
            (DIM_GLASS, LightFilter::dim(2.0)),
            (WATER, LightFilter::dim(0.2)),
            (
                RED_GLASS,
                LightFilter::dim(1.0).with_color(Color::linear_rgb(1.0, 0.3, 0.3)),
            ),
        ])
    }

    /// Settings of a world showing its light at 16 steps, with voxel light
    /// and sky light of reach 14 and lamps of `LAMP` at level 15.
    fn settings() -> Arc<LightTaskSettings<u8>> {
        let precision = LightPrecision::Steps16;
        let filters = filters();
        Arc::new(LightTaskSettings {
            precision,
            voxel_scale: LevelScale::new(14, precision),
            sky_scale: Some(LevelScale::new(14, precision)),
            shape: LightShape::Round,
            routed: true,
            emission: EmissionTable::new(&[
                (LAMP, crate::prelude::Emission::level(15.0)),
                (CRYSTAL, crate::prelude::Emission::level(15.0)),
            ])
            .with_colored_filters(filters.is_colored()),
            filters,
            counters: Arc::new(LightCounters::default()),
            generation: 0,
            sky_generation: 0,
            emission_generation: 0,
            filter_generation: 0,
            color_generation: 0,
            recolored: Arc::from([0]),
            fill: None,
            skip_unreached_colors: true,
        })
    }

    /// The level-1 chunk at the origin, whose padded cells, one data voxel
    /// each, hold what `cell` gives.
    fn chunk(cell: impl Fn(UVec3) -> WorldVoxel<u8>) -> ChunkData<u8> {
        let side = PADDED_CHUNK_SIZE;
        let mut voxels = Vec::new();
        for z in 0..side {
            for y in 0..side {
                for x in 0..side {
                    voxels.push(cell(UVec3::new(x, y, z)));
                }
            }
        }
        ChunkData {
            key: ChunkKey::new(IVec3::ZERO, 1),
            voxels: Some(Arc::from(voxels)),
            fill_type: FillType::Mixed,
            is_empty: false,
            no_opaque: false,
            ..ChunkData::new()
        }
    }

    fn air_generator() -> SharedGenerator<u8> {
        Arc::new(generator_fn(|_| |_| WorldVoxel::Air))
    }

    /// A walk above the chunk at the origin that reads no row, so sky light
    /// falls into every column whose top cell is open.
    fn open_sky() -> CoarseWalk<u8> {
        CoarseWalk {
            min: IVec3::ZERO,
            width: 2,
            rows: Vec::new(),
            regions: Vec::new(),
            edits: None,
            generator: air_generator(),
        }
    }

    fn solve(walk: Option<CoarseWalk<u8>>, chunk: &ChunkData<u8>) -> CoarseSolved<u8> {
        CoarseTask {
            settings: settings(),
            walk,
        }
        .solve(chunk)
    }

    /// The sky light level and voxel light level of the padded cell `cell`,
    /// in steps, from the slot of the chunk, or from its tag where its faces
    /// see one level and it needs no slot.
    fn levels(solved: &CoarseSolved<u8>, cell: UVec3) -> (u8, u8) {
        match solved.bytes.as_deref() {
            Some(bytes) => texel_at(bytes, cell_index(cell), solved.precision),
            None => solved.levels,
        }
    }

    /// The level of light of reach 14 in a level-1 chunk, `rounds` rounds
    /// from a source at the top level.
    fn coarse_level(rounds: u32) -> u8 {
        LevelScale::coarse(14, 2, LightPrecision::Steps16).level(rounds)
    }

    /// Stone below padded cell y = 4, and `material` across the whole chunk
    /// from cell y = `low` to `high`, both included.
    fn layer(material: u8, low: u32, high: u32) -> impl Fn(UVec3) -> WorldVoxel<u8> {
        move |cell| {
            if cell.y < 4 {
                WorldVoxel::Solid(STONE)
            } else if (low..=high).contains(&cell.y) {
                WorldVoxel::Solid(material)
            } else {
                WorldVoxel::Air
            }
        }
    }

    #[test]
    fn a_filter_cell_drops_sky_light_as_much_as_the_voxels_it_stands_for() {
        let solved = solve(Some(open_sky()), &chunk(layer(DIM_GLASS, 20, 20)));

        // A cell 2 voxels wide of glass dropping 2 levels a voxel drops 4
        // levels, 2 rounds of 2 levels each at level 1.
        let (sky, _) = levels(&solved, UVec3::new(16, 19, 16));
        assert_eq!(coarse_level(2), 12);
        assert_eq!(sky, coarse_level(2));
    }

    #[test]
    fn a_column_of_filter_cells_rounds_its_drops_once() {
        let solved = solve(Some(open_sky()), &chunk(layer(WATER, 20, 24)));

        // Each cell of water drops 0.4 levels, a fifth of a round, and five
        // of them drop 2 levels, one round.
        let (sky, _) = levels(&solved, UVec3::new(16, 19, 16));
        assert_eq!(coarse_level(1), 14);
        assert_eq!(sky, coarse_level(1));
    }

    const ALL_COLUMNS: Columns = [u32::MAX; CHUNK];

    /// The walk above the level-1 chunk at the origin, up to 2 chunks above
    /// it, through the voxels `voxel` gives and the fill hints `hint` gives.
    fn walk(
        hint: impl Fn(ChunkKey) -> FillHint<u8>,
        voxel: fn(IVec3) -> WorldVoxel<u8>,
    ) -> CoarseWalk<u8> {
        let generator: SharedGenerator<u8> =
            Arc::new(generator_fn(move |_| move |position| voxel(position)));
        CoarseWalk::with_hints(
            ChunkKey::new(IVec3::ZERO, 1),
            SkyRule::Clearance(4),
            hint,
            generator,
        )
    }

    /// Water from y = 66 to 71, where the walk reads its first three rows,
    /// 2 voxels apart.
    fn water_just_above(position: IVec3) -> WorldVoxel<u8> {
        if (66..72).contains(&position.y) {
            WorldVoxel::Solid(WATER)
        } else {
            WorldVoxel::Air
        }
    }

    #[test]
    fn each_row_of_the_walk_drops_by_its_filter_times_the_voxels_its_step_stands_for() {
        let walk = walk(|_| FillHint::Unknown, water_just_above);
        let answer = walk.answer(&ALL_COLUMNS, &settings());

        assert_eq!(answer.clear, ALL_COLUMNS);
        assert_eq!(answer.materials, vec![WATER]);
        // Three rows of water 2 voxels each: 6 voxels at 0.2 levels each.
        let drops = answer.drops.expect("drops");
        assert!(
            drops.iter().flatten().all(|drop| (drop - 1.2).abs() < 1e-4),
            "{drops:?}"
        );
    }

    /// A fill hint of water for the chunk position just above the chunk at
    /// the origin, and nothing for the others.
    fn water_hint(key: ChunkKey) -> FillHint<u8> {
        if key.position == IVec3::new(0, 2, 0) {
            FillHint::Uniform(WorldVoxel::Solid(WATER))
        } else {
            FillHint::Unknown
        }
    }

    #[test]
    fn a_uniformly_translucent_fill_hint_drops_as_32_cells_of_its_filter() {
        let answer =
            walk(water_hint, |_| WorldVoxel::Air).answer(&ALL_COLUMNS, &settings());

        // 64 voxels of water at 0.2 levels each.
        let drops = answer.drops.expect("drops");
        assert!(
            drops
                .iter()
                .flatten()
                .all(|drop| (drop - 12.8).abs() < 1e-3),
            "{drops:?}"
        );

        let solved = solve(
            Some(walk(water_hint, |_| WorldVoxel::Air)),
            &chunk(layer(STONE, 0, 0)),
        );
        // 12.8 levels are 6.4 rounds of 2 levels each.
        let (sky, _) = levels(&solved, UVec3::new(16, 16, 16));
        assert_eq!(coarse_level(6), 4);
        assert_eq!(sky, coarse_level(6));
    }

    /// Stone through the chunk but for a tunnel along x at cell y = 16 and
    /// z = 16, with a lamp at its end, x = 2, and `material` at x = 6.
    fn tunnel(material: WorldVoxel<u8>) -> ChunkData<u8> {
        chunk(move |cell| match (cell.x, cell.y, cell.z) {
            (2, 16, 16) => WorldVoxel::Solid(LAMP),
            (6, 16, 16) => material,
            (3..=31, 16, 16) => WorldVoxel::Air,
            _ => WorldVoxel::Solid(STONE),
        })
    }

    fn voxel_in_tunnel(solved: &CoarseSolved<u8>, x: u32) -> u8 {
        levels(solved, UVec3::new(x, 16, 16)).1
    }

    #[test]
    fn a_filter_cell_delays_voxel_light_by_the_rounds_of_the_voxels_it_stands_for() {
        let air = solve(None, &tunnel(WorldVoxel::Air));
        let glass = solve(None, &tunnel(WorldVoxel::Solid(DIM_GLASS)));

        // 4 levels of glass are 2 rounds, so the cells past it hold what the
        // tunnel of air holds 2 cells further on.
        for x in [6, 7] {
            assert_ne!(voxel_in_tunnel(&air, x + 2), 0);
            assert_eq!(voxel_in_tunnel(&glass, x), voxel_in_tunnel(&air, x + 2));
        }
        assert_eq!(glass.materials.as_ref(), &[STONE, LAMP, DIM_GLASS]);
    }

    /// The packed light colour of the voxel light of the padded cell `cell`.
    fn color_of(solved: &CoarseSolved<u8>, cell: UVec3) -> LinearRgba {
        let packed = match &solved.color.bytes {
            Some(bytes) => crate::light::slot::color_texel_at(bytes, cell_index(cell)),
            None => solved.color.entry,
        };
        unpack(packed)
    }

    #[test]
    fn a_filter_cell_with_a_colour_hands_voxel_light_on_to_the_component_runs() {
        let settings = settings();
        let solved = CoarseTask {
            settings: settings.clone(),
            walk: None,
        }
        .solve(&tunnel(WorldVoxel::Solid(RED_GLASS)));

        let past = color_of(&solved, UVec3::new(7, 16, 16));
        assert!(past.red > 2.0 * past.green, "{past:?}");
        assert!((past.green - past.blue).abs() < 0.01, "{past:?}");
        assert!(voxel_in_tunnel(&solved, 7) > 0);
        let before = color_of(&solved, UVec3::new(4, 16, 16));
        assert_eq!(before, unpack(WHITE));
        assert!(settings.counters.component_runs.load(Ordering::Relaxed) > 0);
    }

    /// Solves `chunk` under the walk `walk`, and returns the light and the
    /// sky component runs it ran.
    fn solve_counting(
        walk: CoarseWalk<u8>,
        chunk: &ChunkData<u8>,
    ) -> (CoarseSolved<u8>, u64) {
        let settings = settings();
        let solved = CoarseTask {
            settings: settings.clone(),
            walk: Some(walk),
        }
        .solve(chunk);
        let runs = settings.counters.sky_component_runs.load(Ordering::Relaxed);
        (solved, runs)
    }

    /// The sky light colour of the padded cell `cell`.
    fn sky_color_of(solved: &CoarseSolved<u8>, cell: UVec3) -> LinearRgba {
        let packed = match &solved.sky_color.bytes {
            Some(bytes) => crate::light::slot::color_texel_at(bytes, cell_index(cell)),
            None => solved.sky_color.entry,
        };
        unpack(packed)
    }

    fn is_red(color: LinearRgba) -> bool {
        color.red > 2.0 * color.green && (color.green - color.blue).abs() < 0.01
    }

    #[test]
    fn a_coarse_chunk_runs_sky_light_once_where_no_coloured_filter_is_in_its_cells_or_walk(
    ) {
        let (solved, runs) = solve_counting(open_sky(), &chunk(layer(DIM_GLASS, 20, 20)));

        assert_eq!(runs, 0);
        assert_eq!(sky_color_of(&solved, UVec3::new(16, 8, 16)), unpack(WHITE));
        assert!(solved.sky_color.bytes.is_none());
    }

    #[test]
    fn a_coarse_chunk_under_a_coloured_filter_cell_runs_three_sky_runs_and_takes_its_colour(
    ) {
        let (solved, runs) = solve_counting(open_sky(), &chunk(layer(RED_GLASS, 20, 20)));

        assert_eq!(runs, 3);
        let below = UVec3::new(16, 8, 16);
        assert!(levels(&solved, below).0 > 0);
        assert!(
            is_red(sky_color_of(&solved, below)),
            "{:?}",
            sky_color_of(&solved, below)
        );
        // The faces see one sky colour other than white, which only a slot
        // shows.
        assert!(solved.bytes.is_some());
    }

    /// Red glass from y = 66 to 71, just above the chunk at the origin.
    fn red_glass_just_above(position: IVec3) -> WorldVoxel<u8> {
        if (66..72).contains(&position.y) {
            WorldVoxel::Solid(RED_GLASS)
        } else {
            WorldVoxel::Air
        }
    }

    #[test]
    fn a_coarse_chunk_whose_walk_passes_a_coloured_filter_runs_three_sky_runs() {
        let walk = walk(|_| FillHint::Unknown, red_glass_just_above);
        let (solved, runs) = solve_counting(walk, &chunk(layer(STONE, 0, 0)));

        assert_eq!(runs, 3);
        let cell = UVec3::new(16, 16, 16);
        assert!(levels(&solved, cell).0 > 0);
        assert!(is_red(sky_color_of(&solved, cell)));
        assert!(solved.materials.contains(&RED_GLASS));
    }

    /// Stone below padded cell y = 4, and a pane of red glass at cell y = 20
    /// over the cells with x below 17.
    fn half_red(cell: UVec3) -> WorldVoxel<u8> {
        if cell.y < 4 {
            WorldVoxel::Solid(STONE)
        } else if cell.y == 20 && cell.x < 17 {
            WorldVoxel::Solid(RED_GLASS)
        } else {
            WorldVoxel::Air
        }
    }

    #[test]
    fn a_coarse_chunk_keeps_sky_colour_cell_by_cell() {
        let (solved, _) = solve_counting(open_sky(), &chunk(half_red));

        assert!(solved.sky_color.bytes.is_some(), "a sky colour slot");
        let under = UVec3::new(4, 4, 16);
        assert!(
            is_red(sky_color_of(&solved, under)),
            "{:?}",
            sky_color_of(&solved, under)
        );
        assert_eq!(sky_color_of(&solved, UVec3::new(30, 4, 16)), unpack(WHITE));
        // The cell above the glass takes sky light before the glass colours
        // it.
        assert_eq!(sky_color_of(&solved, UVec3::new(4, 24, 16)), unpack(WHITE));
    }

    #[test]
    fn the_faces_of_filter_cells_read_the_open_cells_in_front_of_them() {
        let (solved, _) = solve_counting(open_sky(), &chunk(layer(RED_GLASS, 20, 20)));

        // The top of the glass reads white sky, and the stone under it reads
        // red sky, so the faces see two sky colours.
        assert!(solved.sky_color.bytes.is_some(), "a sky colour slot");
    }

    #[test]
    fn an_emissive_filter_cell_lights_the_cells_around_it() {
        let crystal = UVec3::splat(16);
        let solved = solve(
            None,
            &chunk(|cell| {
                if cell == crystal {
                    WorldVoxel::Solid(CRYSTAL)
                } else if cell.y < 4 {
                    WorldVoxel::Solid(STONE)
                } else {
                    WorldVoxel::Air
                }
            }),
        );
        let (_, beside) = levels(&solved, crystal + UVec3::X);
        assert_eq!(beside, coarse_level(1));
        let uniform = ChunkData {
            fill_type: FillType::Uniform(WorldVoxel::Solid(CRYSTAL)),
            voxels: None,
            ..chunk(|_| WorldVoxel::Air)
        };
        let solved = solve(None, &uniform);
        assert_eq!(levels(&solved, UVec3::splat(16)).1, coarse_level(0));
    }
}
