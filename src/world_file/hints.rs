//! The fill hints of a world file, at every LOD level
//!
//! This module holds [`FileHints`], which [`VoxelAnswers`] builds once, when
//! the file starts answering, from the part index of the voxels and the hint
//! table. It holds two hints for every chunk:
//!
//! - **The own hint** says whether the chunk itself is uniformly one voxel.
//!   The lookup of a key reads it for each of the 27 chunks it covers, and a
//!   chunk with an own hint is answered from it, with no fetch.
//! - **The given hint** is the hint the generator gives the world. A chunk has
//!   one only when it and the 26 chunks beside it all have the same own hint.
//!   [`fill_hints::given_hints`] works them out from the own hints, and says
//!   why the given hint is stricter.
//!
//! Own hints follow the rules of the format in [`fill_hints`]: level-0 hints
//! come from the table, and the hint of a coarse chunk comes from the level-0
//! chunks under it. With no table, a chunk in a listed region whose part is
//! unchanged since the revision before a reload keeps the own hint it had
//! there, where the rules of the format give it none. A hint naming a material
//! the binding doesn't know is read as no hint.
//!
//! [`VoxelAnswers`]: super::voxels::VoxelAnswers

use std::collections::HashMap;

use bevy::math::IVec3;

use super::format::fill_hints::{self, hint_in, Hint};
use super::format::hint_table::{ChunkHint, HintTable};
use super::format::paletted::PaletteEntry;
use super::format::part_index::RegionIndex;
use crate::prelude::{ChunkKey, MAX_LOD_LEVEL};

/// The own and given hints of the chunks of a world file, by LOD level.
///
/// Each map holds only the chunks of its level near a listed region, so the
/// maps take memory in proportion to the listed chunks.
pub(crate) struct FileHints {
    /// The own hint of each chunk that has a listed region under it, by
    /// level, then by chunk position.
    own: Vec<HashMap<IVec3, Hint>>,
    /// The given hint of each chunk that has a listed region under it or
    /// beside it, by level, then by chunk position.
    given: Vec<HashMap<IVec3, Hint>>,
}

impl FileHints {
    /// Builds the hints of the regions `index` lists, which span
    /// `region_edge` voxels each, from `table`, by the rules of the format in
    /// [`fill_hints`].
    ///
    /// With no table, `carried` gives the part index and the hints of the
    /// revision before a reload, with regions of the same size. A region
    /// whose part is the same in both keeps its own hints from there.
    ///
    /// A hint naming a material ID that `known` refuses is read as no hint,
    /// so the region is fetched, and its decoding decides.
    ///
    /// The cost grows with the listed chunks, times 27 for the given hints.
    pub fn new(
        region_edge: u32,
        index: &RegionIndex,
        table: Option<&HintTable>,
        carried: Option<(&RegionIndex, &FileHints)>,
        known: impl Fn(u32) -> bool,
    ) -> Self {
        let mut level_0 = HashMap::new();
        for region in fill_hints::listed_regions(index, table, region_edge) {
            let kept = carried
                .filter(|(previous, _)| previous.get(&region.key) == Some(region.part))
                .map(|(_, hints)| hints);
            for (chunk, hint) in region.chunks() {
                let hint = match (hint, kept) {
                    (Some(ChunkHint::Uniform(entry)), _) => Some(entry),
                    (Some(ChunkHint::Mixed), _) => None,
                    (None, Some(kept)) => kept.own(ChunkKey::new(chunk, 0)),
                    (None, None) => None,
                };
                let hint = match hint {
                    Some(PaletteEntry::Material(id)) if !known(id) => None,
                    hint => hint,
                };
                level_0.insert(chunk, hint);
            }
        }

        let own = fill_hints::coarse_hints(level_0, MAX_LOD_LEVEL);
        let given = fill_hints::given_hints(&own);
        Self { own, given }
    }

    /// Returns the own hint of the chunk at `key`: whether the chunk itself
    /// is uniformly one entry.
    pub fn own(&self, key: ChunkKey) -> Hint {
        hint_in(&self.own[key.lod_level as usize], key.position)
    }

    /// Returns the given hint of the chunk at `key`: the entry the chunk and
    /// the 26 chunks beside it at its level all are, if they are one.
    pub fn given(&self, key: ChunkKey) -> Hint {
        hint_in(&self.given[key.lod_level as usize], key.position)
    }

    /// Returns the positions of the level-0 chunks that have a listed region
    /// under them or beside them. Every other level-0 chunk is given `Unset`.
    pub fn given_at_level_0(&self) -> impl Iterator<Item = IVec3> + '_ {
        self.given[0].keys().copied()
    }
}
