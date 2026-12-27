//! Comparing two revisions of a world file
//!
//! This module holds what a loaded world file works out when it swaps to a
//! new revision: the voxel ranges whose voxels or fill hints changed, which
//! go to every generator on the file as invalidations, and whether the
//! regions decoded for the old revision decode alike under the new one.
//!
//! The comparison uses the hash and size of each part in the index, so it
//! needs no extra fetches. A changed size requires a fresh check even when
//! the hash matches a part that the file holds already.
//!
//! Derived sections, such as the coarse copies, are never compared, but for
//! one. They are built from the voxels, so a change that matters to them
//! changes the voxels too, and the ranges of those voxels reach the far
//! chunks that read the coarse copies. The fields of the manifest and its
//! bounds change no voxel either.
//!
//! The one exception is the `bvw:terrain-columns` section that the kind
//! owners take. It is derived from the terrain's settings and painted maps,
//! whose changes no voxel of the file shows, and a terrain works out its
//! voxels from its regions of columns. The comparison covers the hash and
//! size of those parts too. Each changed, added or removed region of columns
//! gives its footprint at every height, as [`changed_columns`] says.

use std::collections::{HashMap, HashSet};

use bevy::math::IVec3;

use super::delivery::{columns_range, region_range};
use super::format::geometry;
use super::format::manifest::{Manifest, SectionEntry};
use super::format::part_index::{ColumnsKey, RegionKey};
use super::format::ObjectRef;
use super::handle::BoundMaterials;
use super::loader::coarse_section;
use super::voxels::VoxelAnswers;
use crate::prelude::{ChunkKey, VoxelRange};

/// One side of a comparison: a revision, as its manifest, its answers and
/// its bound material table.
pub(crate) struct Compared<'a, I> {
    manifest: &'a Manifest,
    voxels: &'a VoxelAnswers<I>,
    materials: &'a BoundMaterials<I>,
}

impl<'a, I> Compared<'a, I> {
    pub fn new(
        manifest: &'a Manifest,
        voxels: &'a VoxelAnswers<I>,
        materials: &'a BoundMaterials<I>,
    ) -> Self {
        Self {
            manifest,
            voxels,
            materials,
        }
    }

    /// Returns the edge of a level-0 region in voxels.
    fn edge(&self) -> u32 {
        self.manifest.region_edge()
    }

    /// Returns the voxel section of the revision, if it has one it reads.
    fn voxel_section(&self) -> Option<&'a SectionEntry> {
        self.manifest.voxel_section()
    }
}

/// Returns whether `new` encodes or compresses its parts otherwise than
/// `old`, two sections that hold the same content in two revisions.
fn reencoded(old: Option<&SectionEntry>, new: Option<&SectionEntry>) -> bool {
    match (old, new) {
        (Some(old), Some(new)) => {
            old.encoding() != new.encoding() || old.compression() != new.compression()
        }
        _ => false,
    }
}

/// Returns whether a region decoded for `old` decodes the same under `new`,
/// so the new revision can keep it.
///
/// It does when the regions have the same edge, the voxels and their coarse
/// copies the same compression, and the new material table keeps every
/// material ID of the old one. A region that names a removed ID has to fail
/// when it decodes again, so no decoded region is kept then.
///
/// Each side is a manifest and its bound material table, so a staged
/// revision can be compared before it answers for chunks.
pub(crate) fn decodes_alike<I: Copy + Send + Sync + 'static>(
    old: (&Manifest, &BoundMaterials<I>),
    new: (&Manifest, &BoundMaterials<I>),
) -> bool {
    let coarse = |manifest| coarse_section(manifest).map(|(entry, _)| entry);
    let new_ids = new.1.by_id();
    old.0.region_edge() == new.0.region_edge()
        && !reencoded(old.0.voxel_section(), new.0.voxel_section())
        && !reencoded(coarse(old.0), coarse(new.0))
        && old.1.by_id().keys().all(|id| new_ids.contains_key(id))
}

/// Returns the voxel ranges that changed from `old` to `new`.
///
/// - **Voxels.** Each level-0 region that is listed in one revision only,
///   or whose part changed its hash or size, gives its range. A new region edge, or
///   a new encoding or compression of the voxels, gives the range of every
///   region of both revisions.
/// - **Materials.** When a material ID of the old table is removed, or now
///   binds to another index, one range covers every region of both
///   revisions. A new material ID changes nothing, since no voxel named it.
/// - **Fill hints.** Each level-0 chunk whose fill hint, as the generator
///   gives it, changed gives its range, unless a range of its region is
///   given already.
///
/// The cost grows with the listed regions, and with the level-0 chunks that
/// have a fill hint in either revision.
pub(crate) fn changed_ranges<I: Copy + PartialEq + Send + Sync + 'static>(
    old: Compared<I>,
    new: Compared<I>,
) -> Vec<VoxelRange> {
    let (old_index, new_index) = (old.voxels.index(), new.voxels.index());
    let mut ranges = Vec::new();
    let materials_moved = {
        let new_ids = new.materials.by_id();
        old.materials
            .by_id()
            .iter()
            .any(|(id, index)| new_ids.get(id) != Some(index))
    };
    if materials_moved {
        let bounds = [old.voxels.bounds(old.edge()), new.voxels.bounds(new.edge())];
        let everything = bounds
            .into_iter()
            .flatten()
            .reduce(|a, b| VoxelRange::new(a.min.min(b.min), a.max.max(b.max)));
        return everything.into_iter().collect();
    }
    if old.edge() != new.edge() || reencoded(old.voxel_section(), new.voxel_section()) {
        ranges.extend(old_index.keys().map(|key| region_range(key, old.edge())));
        ranges.extend(new_index.keys().map(|key| region_range(key, new.edge())));
        return ranges;
    }

    let edge = new.edge();
    let mut changed: HashSet<RegionKey> = old_index
        .parts()
        .filter(|&(key, part)| new_index.get(&key) != Some(part))
        .map(|(key, _)| key)
        .collect();
    changed.extend(new_index.keys().filter(|key| !old_index.contains(key)));
    ranges.extend(changed.iter().map(|&key| region_range(key, edge)));

    let (old_hints, new_hints) = (old.voxels.hints(), new.voxels.hints());
    let chunks: HashSet<IVec3> = old_hints
        .given_at_level_0()
        .chain(new_hints.given_at_level_0())
        .collect();
    for chunk in chunks {
        let key = ChunkKey::new(chunk, 0);
        let (region, _) = geometry::region_of_chunk(chunk, 0, edge);
        if old_hints.given(key) != new_hints.given(key) && !changed.contains(&region) {
            ranges.push(VoxelRange::of_chunk(key));
        }
    }
    ranges
}

/// Returns the voxel ranges whose regions of columns changed from `old` to
/// `new`, each the region edge of a revision and the regions of columns its
/// `bvw:terrain-columns` section lists, or `None` for a revision with no
/// such section its owners take.
///
/// Each region of columns that is listed on one side only, or whose part
/// changed its hash or size, gives its footprint at every height. A new
/// region edge gives the footprint of every region of columns of both. A
/// section that came or went gives every region of columns it lists.
///
/// The cost grows with the listed regions of columns.
pub(crate) fn changed_columns(
    old: Option<(u32, &HashMap<ColumnsKey, ObjectRef>)>,
    new: Option<(u32, &HashMap<ColumnsKey, ObjectRef>)>,
) -> Vec<VoxelRange> {
    let all = |side: Option<(u32, &HashMap<ColumnsKey, ObjectRef>)>| {
        side.into_iter()
            .flat_map(|(edge, index)| {
                index.keys().map(move |key| columns_range(*key, edge))
            })
            .collect::<Vec<_>>()
    };
    match (old, new) {
        (Some((old_edge, old_index)), Some((new_edge, new_index)))
            if old_edge == new_edge =>
        {
            let mut changed: Vec<ColumnsKey> = old_index
                .iter()
                .filter(|&(key, part)| new_index.get(key) != Some(part))
                .map(|(key, _)| *key)
                .collect();
            changed.extend(new_index.keys().filter(|key| !old_index.contains_key(key)));
            changed
                .into_iter()
                .map(|key| columns_range(key, new_edge))
                .collect()
        }
        (old, new) => {
            let mut ranges = all(old);
            ranges.extend(all(new));
            ranges
        }
    }
}
