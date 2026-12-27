//! Fill hints
//!
//! This module combines a decoded [`HintTable`] with the source part index to
//! find the hint for each level-0 chunk. It derives coarse hints from the
//! chunks below them. The [`geometry`](super::geometry) module defines the
//! chunk positions.
//!
//! Beside them, [`given_hints`] works out from those hints the hint a
//! generator gives each chunk, as `bevy_voxel_world` gives it, stricter at the
//! edge of authored content. It is no rule of the format: what a reader does
//! around these rules, such as which hints it gives its world, or what it
//! keeps from a revision before, is for the reader to decide.

use std::collections::{HashMap, HashSet};

use glam::IVec3;

use super::ObjectRef;
use super::hint_table::{ChunkHint, HintTable};
use super::paletted::{CHUNK_SAMPLES, PaletteEntry};
use super::part_index::{RegionIndex, RegionKey};

/// The hint of a chunk: the entry every voxel of the chunk is, or `None` when
/// the chunk has no hint, being mixed or unknown.
pub type Hint = Option<PaletteEntry>;

/// The hint of a chunk in a region the source doesn't list.
const UNLISTED: Hint = Some(PaletteEntry::Unset);

/// A level-0 region the part index of the source lists, with the hints a
/// table gives its chunks.
pub struct ListedRegion<'a> {
    /// The key of the region, at level 0.
    pub key: RegionKey,
    /// The part of the region, as the part index lists it.
    pub part: ObjectRef,
    /// The hints the table gives the chunks of the region, or `None` when the
    /// table doesn't list it.
    hints: Option<&'a [ChunkHint]>,
    chunks_per_side: i32,
}

impl ListedRegion<'_> {
    /// Returns each chunk of the region, by chunk position, with the hint
    /// the table gives it, or `None` when the table doesn't list the
    /// region, so a reader reads it to find out.
    pub fn chunks(&self) -> impl Iterator<Item = (IVec3, Option<ChunkHint>)> + '_ {
        let n = self.chunks_per_side;
        (0..n.pow(3)).map(move |i| {
            let chunk = self.key.position * n + IVec3::new(i % n, i / n % n, i / (n * n));
            (chunk, self.hints.map(|hints| hints[i as usize]))
        })
    }
}

/// Returns the level-0 regions `index` lists, the part index of the source
/// of a fill-hints section, each with the hints `table` gives its chunks, in
/// a file whose level-0 regions span `region_edge` voxels.
///
/// `table` is a fresh hint table, or `None` when the file has none or its
/// table is stale, so that no chunk of a listed region has a hint. A region
/// the table lists and `index` doesn't is ignored, and a chunk of a region
/// `index` doesn't list is uniformly `Unset`, as [`hint_in`] reads it.
pub fn listed_regions<'a>(
    index: &'a RegionIndex,
    table: Option<&'a HintTable>,
    region_edge: u32,
) -> impl Iterator<Item = ListedRegion<'a>> + 'a {
    let chunks_per_side = (region_edge / CHUNK_SAMPLES) as i32;
    index
        .parts()
        .filter(|(key, _)| key.level == 0)
        .map(move |(key, part)| ListedRegion {
            key,
            part,
            hints: table
                .and_then(|table| table.regions.get(&key.position))
                .map(Vec::as_slice),
            chunks_per_side,
        })
}

/// Returns the hint of the chunk at `chunk` in `hints`, a map of the chunks
/// of one level, where a chunk the map lacks is in unlisted regions only, so
/// uniformly `Unset`.
pub fn hint_in(hints: &HashMap<IVec3, Hint>, chunk: IVec3) -> Hint {
    hints.get(&chunk).copied().unwrap_or(UNLISTED)
}

/// Works out the hints of the chunks at every level up to `coarsest` from
/// `level_0`, the hints of level-0 chunks, by chunk position. A chunk that
/// `level_0` lacks is uniformly `Unset`, as [`hint_in`] reads it.
///
/// A level-`L` chunk is uniform only when every level-0 chunk under it is
/// uniform with the same voxel, and otherwise has no hint. The result holds
/// a map for each level from 0, each with the chunks that have a chunk of
/// `level_0` under them. The cost grows with the chunks of `level_0`, times
/// the levels.
pub fn coarse_hints(
    level_0: HashMap<IVec3, Hint>,
    coarsest: u8,
) -> Vec<HashMap<IVec3, Hint>> {
    let mut levels = vec![level_0];
    for level in 1..=coarsest {
        let finer = levels.last().unwrap();
        let half = 1 << (level - 1);
        let step = IVec3::splat(1 << level);
        let parents: HashSet<IVec3> = finer
            .keys()
            .map(|chunk| chunk.div_euclid(step) * step)
            .collect();
        let coarser = parents
            .into_iter()
            .map(|parent| {
                let mut children = (0..8).map(|i| {
                    let offset = IVec3::new(i & 1, i >> 1 & 1, i >> 2);
                    hint_in(finer, parent + offset * half)
                });
                let first = children.next().unwrap();
                let hint = children
                    .all(|hint| hint == first)
                    .then_some(first)
                    .flatten();
                (parent, hint)
            })
            .collect();
        levels.push(coarser);
    }
    levels
}

/// Works out the given hints of the chunks at every level from `own`, their
/// own hints at every level, as [`coarse_hints`] returns them.
///
/// - **The own hint** of a chunk says whether the chunk itself is uniformly
///   one voxel.
/// - **The given hint** is the hint a generator gives the world. A chunk has
///   one only when it and the 26 chunks beside it at its level all have the
///   same own hint.
///
/// The given hint is stricter because the lookup of a chunk also gives the
/// voxels of a border around it, which the world meshes against. A world
/// that puts a fallback under the file asks only one of the two generators
/// about a chunk the file hints uniform, border included. Beside authored
/// content, a uniform hint would let the fallback answer the border voxels
/// the file holds, or let the file answer as unset the border voxels the
/// fallback holds. With no given hint at the edge of authored content, both
/// generators answer there, voxel by voxel. For the same reason, a world
/// that keeps hinted chunks from spawning never leaves out a chunk whose
/// border meets a face the world shows.
///
/// The own hint of each chunk is read with [`hint_in`], so a chunk that
/// `own` lacks is uniformly `Unset`. The result holds a map for each level
/// of `own`, each with the chunks of that level's map and the chunks beside
/// them, and a chunk a map lacks is beside no chunk of `own`, so its given
/// hint is `Unset`, as [`hint_in`] reads it. The cost grows with the chunks
/// of `own`, times 27.
pub fn given_hints(own: &[HashMap<IVec3, Hint>]) -> Vec<HashMap<IVec3, Hint>> {
    own.iter()
        .enumerate()
        .map(|(level, own)| {
            let step = 1 << level;
            let near: HashSet<IVec3> =
                own.keys().flat_map(|&chunk| beside(chunk, step)).collect();
            near.into_iter()
                .map(|chunk| {
                    (
                        chunk,
                        same(beside(chunk, step).map(|chunk| hint_in(own, chunk))),
                    )
                })
                .collect()
        })
        .collect()
}

/// Returns the chunk at `chunk` and the 26 chunks beside it, at a level
/// whose chunks are `step` chunk positions apart.
fn beside(chunk: IVec3, step: i32) -> impl Iterator<Item = IVec3> {
    (-1..=1).flat_map(move |z| {
        (-1..=1)
            .flat_map(move |y| (-1..=1).map(move |x| chunk + IVec3::new(x, y, z) * step))
    })
}

/// Returns the one hint every hint of `hints` is, or `None` when they differ
/// or any is `None`.
fn same(mut hints: impl Iterator<Item = Hint>) -> Hint {
    let first = hints.next()?;
    hints.all(|hint| hint == first).then_some(first).flatten()
}
