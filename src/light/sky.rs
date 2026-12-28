//! Direct sky
//!
//! This module works out the column answer of a chunk: the columns sky light
//! enters at its top, and how much the light filters above the chunk drop it
//! in each. A chunk task works its answer out with a [`SkyWalk`], from the
//! fill hints, the [sky record](super::record) and the lookups of the
//! generator of the world. [Sky probes](super::probe) settle what the task
//! leaves open.
//!
//! A world picks its sky rule with [`Sky`](super::config::Sky). With a sky
//! clearance of N chunks, sky light enters the top of a chunk in a column
//! when that column holds no opaque voxel in the N whole chunks straight
//! above. So a shadow ends about N chunks below what casts it, in a flat line
//! on a chunk boundary: the first chunk whose N chunks above no longer reach
//! the opaque voxel gets direct sky across its whole top. Counting whole
//! chunks keeps the answer of a column the same for every voxel of a chunk,
//! and lets answers for chunk positions combine with a plain AND. With a sky
//! ceiling at y, rounded up to the top of its chunk, sky light enters a
//! column holding no opaque voxel up to there, so nothing above the ceiling
//! casts a shadow.
//!
//! # Light filters
//!
//! Direct sky falls from the top of the chunk down to the first opaque voxel
//! in the column, at any distance, and the solver spreads it from there
//! sideways and down. On the way it passes translucent voxels, and each
//! drops it by the levels of its light filter. A column sums the drops of
//! every filter it passes within the window of the sky rule, above the
//! chunk and down to each voxel, and turns the sum into rounds of sky light
//! once. A voxel whose column drops nothing has direct sky at the top level.
//! A voxel whose column drops `k` rounds joins the light at the end of round
//! `k`, as the seeds of sky fill join. Sideways spreading still delays light
//! round by round at each filter voxel.
//!
//! Summing first matters for filters that drop little. Water at `dim(0.2)`
//! drops less than half a round per voxel at any reach, so rounding voxel by
//! voxel would let direct sky through any depth of water at full strength.
//! Summed, 50 voxels of it drop 10 levels.
//!
//! Near a shore, deep water lit from the side can be brighter than from
//! above, since sideways spreading rounds at each voxel. A filter that drops
//! nothing, such as clear glass, keeps the column at full strength. An island
//! of leaves casts a dimmer column below it, which direct sky beside the
//! island fills in sideways.
//!
//! A filter with a colour drops each colour component by its own levels, so
//! a column sums each component on its own. Under red glass with no dim, red
//! keeps its full strength and green and blue join later: see
//! [`color`](super::color).
//!
//! # Settling a column answer
//!
//! A chunk works out its own column answer in its chunk task, settling
//! columns in this order and stopping once every column is settled:
//!
//! 1. Its padding row above it: an opaque voxel there blocks the column.
//! 2. Fill hints of the chunk positions above it, with no lookups. A
//!    `Uniform` air hint counts as clear, and a `Uniform` opaque hint as
//!    blocked. A `Uniform` hint of a translucent material counts as 32 voxels
//!    of its filter in each column. A hint is ignored for a chunk position
//!    holding voxel edits.
//! 3. The sky record: what it holds for the positions above the chunk the
//!    world has already seen, read when the task starts.
//! 4. A walk upward a row at a time through the lookups of the generator,
//!    over the positions the hints and the record leave unknown, if the walk
//!    budget can carry every open column through at least the height of one
//!    chunk. Otherwise the task skips it. A walk can't count the filters of a
//!    position the way the record does, so a position where it meets a
//!    filter stays unknown. The walk skips a position whose voxels the
//!    generator doesn't have yet, so the columns it could block stay
//!    unsettled.
//!
//! When the chunk lands, its answer is checked against the record again,
//! which may have learned more meanwhile. Columns still unsettled then wait
//! for sky probes.
//!
//! A column with an opaque voxel proved above it gets no direct sky. Every
//! other column is provisional and gets direct sky until something proves
//! otherwise, so a column nothing has settled yet shows direct sky, dropped
//! by the filters of the positions known so far. The answer of a chunk
//! decides its direct sky, whatever the chunk above it shows.
//!
//! Sky light reads columns from the lookups of the generator of the world,
//! as well as from loaded chunks, and remembers what it found in the sky
//! record. So it relies on the generator following the determinism rule of
//! `VoxelWorldGenerator`.
//!
//! # References
//!
//! - [Terasology's sunlight regen rule](https://github.com/MovingBlocks/Terasology/blob/develop/engine/src/main/java/org/terasology/engine/world/propagation/light/SunlightRegenPropagationRules.java):
//!   a voxel has sky light when enough open voxels lie straight above it,
//!   wherever the sky really starts. The sky clearance is that rule counted in
//!   whole chunks.
//! - [Minecraft Wiki, "Light"](https://minecraft.wiki/w/Light):
//!   sky light falling straight down at full level to the first solid.
//!   Minecraft ends the column at leaves, which leaves the ground under a
//!   canopy near level 1 or 2. Here a column carries on through them.

use std::sync::atomic::{AtomicU64, Ordering};

use bevy::prelude::*;

use super::config::Sky;
use super::filter::FilterTable;
use super::lookups::level_0_lookup;
use super::record::{ColumnFilters, Recorded};
use crate::chunk::{ChunkData, FillType, CHUNK_SIZE_I, CHUNK_SIZE_U, PADDED_CHUNK_SIZE};
use crate::configuration::FillHint;
use crate::generator::SharedGenerator;

const CHUNK: usize = CHUNK_SIZE_U as usize;
const PADDED: usize = PADDED_CHUNK_SIZE as usize;

/// How many voxel lookups a chunk task's walk may make.
///
/// The walk runs only if this carries every column still open through at
/// least one chunk's height, so at most 343 open columns. Chunks under open
/// sky leave most columns open and skip the walk, showing direct sky
/// provisionally, which is right for them. Chunks under solid ground have
/// only their padding row's gaps open, and a walk through the chunks above
/// settles those.
pub(crate) const WALK_BUDGET: u32 = 11_000;

/// One bit per column of a chunk, bit `z` of word `x`: 128 B.
pub(crate) type Columns = [u32; CHUNK];

/// A value per column of a chunk, at `x × 32 + z`.
pub(crate) type PerColumn<T> = [T; CHUNK * CHUNK];

/// The light filters a chunk takes direct sky through: the columns that pass
/// one above the chunk, and the summed drop of each column in levels, for
/// each colour component.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Filtered {
    /// The columns holding a light filter above the chunk, within the window
    /// of the sky rule, even one that drops nothing.
    pub columns: Columns,
    /// The summed drop of the filters above the chunk in each column, for
    /// red, green and blue. A component that a filter blocks drops by
    /// infinity.
    pub drops: PerColumn<[f32; 3]>,
}

impl Default for Filtered {
    fn default() -> Self {
        Self {
            columns: [0; CHUNK],
            drops: [[0.0; 3]; CHUNK * CHUNK],
        }
    }
}

/// The column answer of a chunk: which of its columns sky light enters at its top,
/// and how much the light filters above the chunk drop it.
#[derive(Clone, Debug, Default)]
pub(crate) struct ColumnAnswer {
    /// The columns sky light enters, proved clear or provisional.
    pub sky: Columns,
    /// The columns among `sky` that nothing has proved clear yet.
    pub provisional: Columns,
    /// The light filters the columns pass above the chunk, or `None` where
    /// none passes one. A provisional column holds only the filters of the
    /// positions known so far.
    pub filtered: Option<Box<Filtered>>,
}

impl PartialEq for ColumnAnswer {
    fn eq(&self, other: &Self) -> bool {
        self.lights_like(other) && self.provisional == other.provisional
    }
}

impl ColumnAnswer {
    /// No column has direct sky, as with sky light off.
    pub fn none() -> Self {
        Self::default()
    }

    fn all_proved() -> Self {
        Self {
            sky: [!0; CHUNK],
            provisional: [0; CHUNK],
            filtered: None,
        }
    }

    pub fn has_sky(&self) -> bool {
        self.sky.iter().any(|column| *column != 0)
    }

    /// Returns the summed drop, in levels, of the light filters the column at
    /// `x`, `z` passes above the chunk, for red, green and blue.
    #[inline]
    pub fn drop_at(&self, x: usize, z: usize) -> [f32; 3] {
        self.filtered
            .as_ref()
            .map_or([0.0; 3], |filtered| filtered.drops[x * CHUNK + z])
    }

    /// Returns whether some column with direct sky passes light filters that
    /// drop its colour components by different levels above the chunk, so
    /// that its direct sky takes a colour.
    ///
    /// Filters whose colours make up for each other, such as red glass above
    /// cyan glass, drop every component alike and give no colour.
    pub fn passes_color(&self) -> bool {
        let Some(filtered) = &self.filtered else {
            return false;
        };
        (0..CHUNK).any(|x| {
            let mut column = self.sky[x] & filtered.columns[x];
            while column != 0 {
                let z = column.trailing_zeros() as usize;
                column &= column - 1;
                let [red, green, blue] = filtered.drops[x * CHUNK + z];
                if red != green || red != blue {
                    return true;
                }
            }
            false
        })
    }

    /// Returns the columns with direct sky that pass no light filter above
    /// the chunk, as sky fill counts clear columns.
    pub fn clear_for_fill(&self) -> Columns {
        match &self.filtered {
            None => self.sky,
            Some(filtered) => std::array::from_fn(|x| self.sky[x] & !filtered.columns[x]),
        }
    }

    /// Returns whether this answer lets the same direct sky into the chunk as
    /// `other`: the same columns, each passing the same filters. Whether a
    /// column is proved doesn't change light.
    pub fn lights_like(&self, other: &Self) -> bool {
        if self.sky != other.sky {
            return false;
        }
        if self.filtered.is_none() && other.filtered.is_none() {
            return true;
        }
        let filtered = |answer: &Self, x: usize| {
            answer
                .filtered
                .as_ref()
                .map_or(0, |filtered| filtered.columns[x])
        };
        (0..CHUNK).all(|x| {
            let sky = self.sky[x];
            if (filtered(self, x) ^ filtered(other, x)) & sky != 0 {
                return false;
            }
            let mut column = sky;
            while column != 0 {
                let z = column.trailing_zeros() as usize;
                column &= column - 1;
                if self.drop_at(x, z) != other.drop_at(x, z) {
                    return false;
                }
            }
            true
        })
    }
}

/// The sky rule as chunk tasks read it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SkyRule {
    /// Sky light enters a column of a chunk holding no opaque voxel in this many chunks
    /// straight above.
    Clearance(u32),
    /// Sky light enters a column of a chunk holding no opaque voxel up to the top of the
    /// chunk at this height, in chunks.
    Ceiling(i32),
}

impl SkyRule {
    /// The rule for `sky`, or `None` with sky light off.
    pub fn of(sky: &Sky) -> Option<Self> {
        match sky {
            Sky::Clearance { chunks } => Some(SkyRule::Clearance(*chunks)),
            Sky::Ceiling { y } => Some(SkyRule::Ceiling(y.div_euclid(CHUNK_SIZE_I))),
            Sky::Off => None,
        }
    }

    /// How many chunk positions straight above the level-0 chunk at height
    /// `chunk_y`, in chunks, a column must be clear in for sky light to enter.
    pub fn window(self, chunk_y: i32) -> u32 {
        match self {
            SkyRule::Clearance(chunks) => chunks,
            SkyRule::Ceiling(top) => {
                (top as i64 - chunk_y as i64).clamp(0, u32::MAX as i64) as u32
            }
        }
    }
}

/// What a fill hint says about the columns of a chunk position, for direct
/// sky.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum HintedColumns {
    Unknown,
    /// Every column holds an opaque voxel.
    Opaque,
    /// No column holds an opaque voxel, and the columns hold these light
    /// filters.
    Clear(ColumnFilters),
}

impl HintedColumns {
    /// What `hint` says under the light filters `filters`, or `Unknown` for a
    /// chunk position voxel edits reach.
    ///
    /// A `Uniform` hint of a translucent material counts as 32 voxels of its
    /// filter in each column.
    pub fn of<I: Copy + PartialEq>(
        hint: FillHint<I>,
        edited: bool,
        filters: &FilterTable<I>,
    ) -> Self {
        match hint {
            FillHint::Uniform(voxel) if !edited => match filters.filter_of(&voxel) {
                Some(filter) => HintedColumns::Clear(ColumnFilters::Uniform(filter)),
                None if voxel.is_solid() => HintedColumns::Opaque,
                None => HintedColumns::Clear(ColumnFilters::None),
            },
            _ => HintedColumns::Unknown,
        }
    }
}

/// A chunk position above a chunk, as its walk reads it.
pub(crate) struct Above<I> {
    hinted: HintedColumns,
    /// What the sky record holds for the position.
    recorded: Option<Recorded>,
    /// The voxel edits in the position, read before the world's lookups.
    edits: Option<crate::voxel_edits::EditBucket<I>>,
}

impl<I> Above<I> {
    /// The position with fill hint `hint`, what the sky record holds for it,
    /// `recorded`, and voxel edits `edits`, under the light filters
    /// `filters`. A hint is ignored where there are edits.
    pub fn new(
        hint: FillHint<I>,
        recorded: Option<Recorded>,
        edits: Option<crate::voxel_edits::EditBucket<I>>,
        filters: &FilterTable<I>,
    ) -> Self
    where
        I: Copy + PartialEq,
    {
        Self {
            hinted: HintedColumns::of(hint, edits.is_some(), filters),
            recorded,
            edits,
        }
    }
}

/// What a chunk task needs to work out its column answer: the positions above
/// it within the sky rule, and the world's lookups to walk them.
pub(crate) struct SkyWalk<I> {
    /// The level-0 chunk the answer is for.
    pub position: IVec3,
    /// How many chunk positions above the chunk a column must be clear in.
    pub window: u32,
    /// The lowest positions of the window, those a walk can reach within its
    /// budget, lowest first.
    pub above: Vec<Above<I>>,
    /// The generator of the world, whose lookups the walk reads.
    pub generator: SharedGenerator<I>,
    /// What the main thread needs to check the answer when the chunk lands.
    pub found: SkyFound,
}

/// What a chunk task found out about its columns besides its column answer,
/// so that the main thread can check the answer against the sky record when
/// the chunk lands.
#[derive(Clone, Debug, Default)]
pub(crate) struct SkyFound {
    /// The columns open in the chunk's padding row above it.
    pub open: Columns,
    /// By position above the chunk, lowest first, whether the answer takes
    /// in its voxels: from a fill hint, the sky record or a walk.
    pub known: Vec<bool>,
    /// The edit stamp of each position above the chunk when the task
    /// started.
    pub edits: Vec<u64>,
    /// The edit stamp of the chunk's own position when the task started.
    pub own_edits: u64,
    /// The sky record's generation when the task started.
    pub generation: u64,
    /// The positions above the chunk the walk found the generator doesn't
    /// have the voxels of yet, lowest first.
    pub missing: Vec<IVec3>,
}

/// How many positions above a chunk a walk can reach within its budget.
pub(crate) fn walkable(window: u32) -> u32 {
    window.min(WALK_BUDGET / (CHUNK_SIZE_U - 1) + 1)
}

/// Counts of sky walk work, for tests and benchmarks.
#[derive(Default)]
pub(crate) struct WalkCounters {
    /// Chunk tasks that walked.
    pub walks: AtomicU64,
    /// Voxel lookups walks made.
    pub lookups: AtomicU64,
}

impl<I: Copy + PartialEq + 'static> SkyWalk<I> {
    /// The column answer of `chunk`, the level-0 chunk the walk is for, under
    /// the light filters `filters`, and what was found on the way.
    pub fn answer(
        mut self,
        chunk: &ChunkData<I>,
        filters: &FilterTable<I>,
        counters: &WalkCounters,
    ) -> (ColumnAnswer, SkyFound) {
        let mut found = std::mem::take(&mut self.found);
        found.known = vec![false; self.above.len()];
        if self.window == 0 {
            found.open = [!0; CHUNK];
            return (ColumnAnswer::all_proved(), found);
        }
        found.open = padding_row(chunk, filters);
        let mut open = found.open;
        if self
            .above
            .iter()
            .any(|above| above.hinted == HintedColumns::Opaque)
        {
            return (ColumnAnswer::none(), found);
        }
        let mut filtered = None;
        for (known, above) in found.known.iter_mut().zip(&self.above) {
            if let Some(recorded) = &above.recorded {
                for (open, opaque) in open.iter_mut().zip(&recorded.opaque) {
                    *open &= !opaque;
                }
                recorded.filters.add_to(&mut filtered);
                *known = true;
            } else if let HintedColumns::Clear(filters) = &above.hinted {
                filters.add_to(&mut filtered);
                *known = true;
            }
        }
        if open.iter().all(|column| *column == 0) {
            return (ColumnAnswer::none(), found);
        }
        let complete = self.above.len() as u32 == self.window;
        if complete && found.known.iter().all(|known| *known) {
            return (proved(open, filtered), found);
        }

        let open_count: u32 = open.iter().map(|column| column.count_ones()).sum();
        if open_count * CHUNK_SIZE_U > WALK_BUDGET {
            return (provisional(open, filtered), found);
        }
        counters.walks.fetch_add(1, Ordering::Relaxed);
        let padding_filtered = padding_holds_filter(chunk, filters);
        let (blocked, lookups) = self.walk(
            &mut open,
            &mut found.known,
            &mut found.missing,
            (filters, padding_filtered),
        );
        counters
            .lookups
            .fetch_add(lookups as u64, Ordering::Relaxed);
        let answer = if blocked || complete && found.known.iter().all(|known| *known) {
            proved(open, filtered)
        } else {
            provisional(open, filtered)
        };
        (answer, found)
    }

    /// Walks the columns still set in `open` upward a row at a time through
    /// the positions not yet `known`, clearing each column an opaque voxel
    /// blocks, until every column is blocked, the window ends or the budget
    /// runs out. Marks each position it walks through whole as known, unless
    /// an open column there holds a light filter.
    ///
    /// A walk reads only the columns still open, so it can't count the
    /// filters of a position as the sky record keeps them. A position whose
    /// open columns hold a filter stays unknown, and a sky probe reads it
    /// whole.
    ///
    /// It reads voxels under the light filters `filters`. `padding_filtered`
    /// says whether the padding row of the chunk, the lowest row of the
    /// position above, holds a light filter.
    ///
    /// A position whose voxels the generator doesn't have yet is skipped and
    /// pushed onto `missing`. It stays unknown, so the columns it could block
    /// stay provisional, and the positions above it can still block them.
    ///
    /// Returns whether every column was blocked, and how many lookups it
    /// made.
    fn walk(
        &self,
        open: &mut Columns,
        known: &mut [bool],
        missing: &mut Vec<IVec3>,
        (filters, padding_filtered): (&FilterTable<I>, bool),
    ) -> (bool, u32) {
        let mut budget = WALK_BUDGET;
        let mut lookups = 0;
        for (index, above) in self.above.iter().enumerate() {
            if known[index] {
                continue;
            }
            let position = self.position + IVec3::new(0, index as i32 + 1, 0);
            let Some(mut lookup) = level_0_lookup(&self.generator, position) else {
                missing.push(position);
                continue;
            };
            let min = position * CHUNK_SIZE_I;
            let mut filtered = false;
            // The chunk's padding row is the first row of the position above.
            let first_row = if index == 0 { 1 } else { 0 };
            for row in first_row..CHUNK {
                for (x, open) in open.iter_mut().enumerate() {
                    let mut column = *open;
                    while column != 0 {
                        let z = column.trailing_zeros() as usize;
                        column &= column - 1;
                        if budget == 0 {
                            return (false, lookups);
                        }
                        budget -= 1;
                        lookups += 1;
                        let at = min + IVec3::new(x as i32, row as i32, z as i32);
                        let voxel = above
                            .edits
                            .as_ref()
                            .and_then(|edits| edits.get(at))
                            .unwrap_or_else(|| lookup(at));
                        if filters.is_opaque(&voxel) {
                            *open &= !(1 << z);
                        } else if filters.filter_of(&voxel).is_some() {
                            filtered = true;
                        }
                    }
                }
                if open.iter().all(|column| *column == 0) {
                    return (true, lookups);
                }
            }
            // The padding row is read from the chunk rather than walked.
            known[index] = !filtered && !(index == 0 && padding_filtered);
        }
        (false, lookups)
    }
}

/// The answer for the columns `sky`, each proved clear, passing the light
/// filters `filtered`.
pub(crate) fn proved(sky: Columns, filtered: Option<Box<Filtered>>) -> ColumnAnswer {
    ColumnAnswer {
        sky,
        provisional: [0; CHUNK],
        filtered,
    }
}

/// The answer for the columns `sky`, none of them proved clear yet, passing
/// the light filters `filtered` of the positions known so far.
pub(crate) fn provisional(sky: Columns, filtered: Option<Box<Filtered>>) -> ColumnAnswer {
    ColumnAnswer {
        sky,
        provisional: sky,
        filtered,
    }
}

/// The columns whose voxel in the padding row of the chunk above it isn't opaque
/// under the light filters `filters`.
pub(crate) fn padding_row<I: Copy + PartialEq>(
    chunk: &ChunkData<I>,
    filters: &FilterTable<I>,
) -> Columns {
    match (&chunk.fill_type, &chunk.voxels) {
        (FillType::Empty, _) => [!0; CHUNK],
        (FillType::Uniform(voxel), _) => {
            if filters.is_opaque(voxel) {
                [0; CHUNK]
            } else {
                [!0; CHUNK]
            }
        }
        (FillType::Mixed, Some(voxels)) => {
            let mut open = [0; CHUNK];
            let top = (PADDED - 1) * PADDED;
            for z in 0..CHUNK {
                let row = 1 + top + (z + 1) * PADDED * PADDED;
                for (x, voxel) in voxels[row..row + CHUNK].iter().enumerate() {
                    open[x] |= (!filters.is_opaque(voxel) as u32) << z;
                }
            }
            open
        }
        (FillType::Mixed, None) => unreachable!("a mixed chunk stores its voxels"),
    }
}

/// Whether a voxel in the padding row of the chunk above it holds a light filter
/// of `filters`.
fn padding_holds_filter<I: Copy + PartialEq>(
    chunk: &ChunkData<I>,
    filters: &FilterTable<I>,
) -> bool {
    if filters.is_empty() {
        return false;
    }
    match (&chunk.fill_type, &chunk.voxels) {
        (FillType::Empty, _) => false,
        (FillType::Uniform(voxel), _) => filters.filter_of(voxel).is_some(),
        (FillType::Mixed, Some(voxels)) => {
            let top = (PADDED - 1) * PADDED;
            (0..CHUNK).any(|z| {
                let row = 1 + top + (z + 1) * PADDED * PADDED;
                voxels[row..row + CHUNK]
                    .iter()
                    .any(|voxel| filters.filter_of(voxel).is_some())
            })
        }
        (FillType::Mixed, None) => unreachable!("a mixed chunk stores its voxels"),
    }
}
