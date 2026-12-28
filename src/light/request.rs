//! Sky light on request
//!
//! This module works out sky light for `light_at` where no light lands: in a
//! coarse chunk of air or of one translucent material, and in hinted air
//! holding no light entry. It walks the column above the asked voxel, along
//! the rows the walk of a coarse chunk takes
//! (see [`CoarseWalk`](super::coarse::CoarseWalk)): starting one cell above
//! the voxel, a cell width apart, doubling the step every 8 rows, up to where
//! the sky rule of the world stops looking. Each row reads the voxel edit
//! there, then the fill hint of the level-0 chunk holding it, then the
//! lookup of the world for that chunk.
//!
//! A row of an opaque voxel closes the column, and the voxel reads no sky
//! light. A row of a light filter adds the drop of each colour component of
//! the filter, times the voxels the step of the row stands for. The voxel
//! then reads the direct sky those drops leave, as a chunk would: see
//! [`direct_sky_through`]. Rows can step past a roof or a pane
//! thinner than the step, so the answer is plausible rather than exact.
//!
//! A walk that reaches a row whose voxels the generator doesn't have yet has
//! no answer. It isn't cached, so the next reading walks again. Its chunk
//! positions don't join the wanted data, since a game reading light shouldn't
//! decide what loads.
//!
//! `light_at` walks on the caller's thread, and its answers go in a
//! [`WalkCache`], so a game reading the same voxel every frame walks it
//! once. With `sub_grids`, the tag map walks the same way in tasks of its
//! own, for hinted air around sub-grids: see
//! [`tag_map`](super::sub_grid::tag_map#hinted-air). The tag map holds
//! hinted air either lit by direct sky or not, so it counts a column lit only
//! where the light filters on the way drop nothing.

use std::sync::atomic::{AtomicU64, Ordering};

use bevy::platform::collections::HashMap;
use bevy::prelude::*;

use super::color::{unpack, ComponentMixer, WHITE};
use super::filter::{rounds_in_cells, FilterTable};
use super::levels::{LevelScale, LightLevels};
use super::sky::SkyRule;
use crate::chunk::{chunk_containing, CHUNK_SIZE_I};
use crate::configuration::FillHint;
use crate::generator::SharedGenerator;
use crate::level_0_reader::ChunkLookups;
use crate::voxel::WorldVoxel;
use crate::voxel_edits::VoxelEditReader;

/// What a walk on request found above a voxel: `None` where an opaque voxel
/// closes the column, or else the levels the light filters on the way drop
/// red, green and blue sky light by. A component a filter blocks drops by
/// infinity.
pub(crate) type ColumnDrops = Option<[f32; 3]>;

/// What [`column_drops`] found above a voxel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum ColumnWalk {
    /// The walk read the column up to the limit of the sky rule, or up to an
    /// opaque voxel.
    Settled(ColumnDrops),
    /// The walk reached a row whose voxels the generator doesn't have yet,
    /// before any opaque row. The drops are those of the light filters on
    /// the rows below that row, as the provisional column of a chunk holds
    /// only the filters of the positions known so far.
    Unsettled([f32; 3]),
}

/// How many walked voxels the cache keeps answers for.
///
/// A game reading the light of its entities each frame needs one answer per
/// entity standing still; one that moves walks again for each voxel it
/// enters. At this size the cache takes at most about 170 KiB. Once it is
/// full it empties and starts again, which costs one walk per voxel still
/// read.
pub(crate) const WALK_CACHE_CAP: usize = 4096;

/// The answers of walks on request, as [`ColumnDrops`], by the voxel and the
/// width of the cells its rows step by.
///
/// Any voxel edit, a `reset_light` and a change of light settings empty it,
/// and move its generation on, so answers worked out elsewhere can tell they
/// may be stale.
#[derive(Default)]
pub(crate) struct WalkCache {
    answers: HashMap<(IVec3, u32), ColumnDrops>,
    generation: u64,
}

impl WalkCache {
    pub fn get(&self, position: IVec3, width: u32) -> Option<ColumnDrops> {
        self.answers.get(&(position, width)).copied()
    }

    pub fn insert(&mut self, position: IVec3, width: u32, drops: ColumnDrops) {
        if self.answers.len() >= WALK_CACHE_CAP {
            self.answers.clear();
        }
        self.answers.insert((position, width), drops);
    }

    /// Empties the cache, for a change that can change any walk's answer.
    pub fn clear(&mut self) {
        self.answers.clear();
        self.generation += 1;
    }

    /// How many times [`clear`](Self::clear) has run. A walk's answer is
    /// stale once this has moved since the walk started.
    #[cfg_attr(not(feature = "sub_grids"), allow(dead_code))]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// The bytes the cache holds now, counting the table's spare room.
    pub fn bytes(&self) -> usize {
        // Each bucket holds an entry and a control byte.
        self.answers.capacity() * (std::mem::size_of::<((IVec3, u32), ColumnDrops)>() + 1)
    }
}

/// How many walks on request ran and how many voxel lookups they made.
#[derive(Default)]
pub(crate) struct RequestCounters {
    pub walks: AtomicU64,
    pub lookups: AtomicU64,
}

/// Returns what sky light meets falling down the column above the voxel at
/// `position` under `rule`, walking rows `width` voxels apart from the voxel
/// up, through the light filters `filters`. `top` is the height just above
/// the chunk holding the voxel, which the clearance of the sky rule counts
/// from.
///
/// The voxel itself isn't read. A row in a chunk position whose fill hint is
/// a translucent material adds the filter of that material, as any row of
/// the material does, and costs no lookup.
///
/// Once the walk reaches a row whose voxels the generator doesn't have yet,
/// before any opaque row, it stops there and returns
/// [`ColumnWalk::Unsettled`] with the drops of the rows below.
#[allow(clippy::too_many_arguments)]
pub(crate) fn column_drops<I: Copy + PartialEq + 'static>(
    position: IVec3,
    width: u32,
    top: i32,
    rule: SkyRule,
    generator: &SharedGenerator<I>,
    edits: &VoxelEditReader<I>,
    filters: &FilterTable<I>,
    counters: &RequestCounters,
) -> ColumnWalk {
    let limit = match rule {
        SkyRule::Clearance(chunks) => top as i64 + chunks as i64 * CHUNK_SIZE_I as i64,
        SkyRule::Ceiling(chunk) => (chunk as i64 + 1) * CHUNK_SIZE_I as i64,
    }
    .min(i32::MAX as i64);
    let mut lookups = ChunkLookups::new(generator.clone());
    let mut made = 0;
    let (mut y, mut step, mut rows) = (position.y as i64, width as i64, 0);
    let mut drops = [0.0; 3];
    let walk = loop {
        y += step;
        if y >= limit {
            break ColumnWalk::Settled(Some(drops));
        }
        rows += 1;
        if rows % 8 == 0 {
            step *= 2;
        }
        // The row stands for the voxels up to the next row.
        let stands_for = step.min(limit - y) as f32;
        let at = IVec3::new(position.x, y as i32, position.z);
        let voxel = match edits.get(at) {
            Some(voxel) => voxel,
            // The edit at the voxel was read first, so the hint speaks for
            // the voxel whatever else is edited there.
            None => match lookups.hint(chunk_containing(at)) {
                FillHint::Uniform(WorldVoxel::Air) => continue,
                FillHint::Uniform(voxel) => voxel,
                FillHint::Unknown => {
                    made += 1;
                    match lookups.lookup(at) {
                        Some(voxel) => voxel,
                        None => break ColumnWalk::Unsettled(drops),
                    }
                }
            },
        };
        match filters.filter_of(&voxel) {
            Some(filter) => {
                for (drop, by) in drops.iter_mut().zip(filter.drops()) {
                    *drop += by * stands_for;
                }
            }
            None if voxel.is_solid() => break ColumnWalk::Settled(None),
            None => {}
        }
    };
    counters.walks.fetch_add(1, Ordering::Relaxed);
    counters.lookups.fetch_add(made, Ordering::Relaxed);
    walk
}

/// Returns the direct sky that `drops`, the levels red, green and blue sky
/// light drop by on the way down a column, leave a voxel in a chunk whose
/// cells are `width` voxels wide, under the sky light scale `scale` of level
/// 0.
///
/// Each component falls by the rounds its drop takes, rounded once (see
/// [`rounds_in_cells`]), and holds the level of light that many rounds from
/// a source, as direct sky joining the light of a chunk does. At `width` 1
/// that is the level-0 scale, and wider cells take the coarse scale of
/// their width. Where the components differ, the voxel takes the brightest
/// as its level and the three mixed by the fixed mixing curve as its sky
/// light colour. For example, sky light of reach 14 under two voxels of
/// leaves at `dim(1.0)` reads 13 in white.
pub(crate) fn direct_sky_through(
    drops: [f32; 3],
    width: u32,
    scale: &LevelScale,
) -> LightLevels {
    let (sky, color) = direct_sky_steps(drops, width, scale);
    let levels = LightLevels::of_steps(sky, 0, scale.precision());
    if color == WHITE {
        return levels;
    }
    levels.with_sky_color(unpack(color))
}

/// Returns the direct sky that [`direct_sky_through`] gives, as the sky
/// level in steps of the precision of `scale` and the packed sky light
/// colour.
pub(crate) fn direct_sky_steps(
    drops: [f32; 3],
    width: u32,
    scale: &LevelScale,
) -> (u8, u16) {
    let (reach, precision) = (scale.reach(), scale.precision());
    let coarse = (width > 1).then(|| LevelScale::coarse(reach, width, precision));
    let scale = coarse.as_ref().unwrap_or(scale);
    let level = |drop: f32| scale.level(rounds_in_cells(drop, reach, width));
    let [red, green, blue] = drops.map(level);
    if red == green && red == blue {
        return (red, WHITE);
    }
    let (top, color) = ComponentMixer::new(precision).mix([red, green, blue]);
    if top == 0 {
        return (0, WHITE);
    }
    (top, color)
}
