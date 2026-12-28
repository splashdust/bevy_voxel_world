//! Terrain column sources
//!
//! This module supplies the generator with tiles and hint bounds for each
//! chunk column at a given LOD level. The generator supplies the fill outside
//! the terrain rectangle and applies the hint rule in `fill_hint`.
//!
//! Stored columns read tiles from regions and bounds from tables filled in
//! advance. A tile can be unavailable while a region loads.
//!
//! With `precompute`, live columns can compute every tile on demand. They
//! fill each table slot on first use from the surface bounds over the chunk
//! column.

use bevy_voxel_world::prelude::{ChunkKey, StreamingReach};
use bvw_terrain_core::column::ColumnTile;
use bvw_world_file::part_index::ColumnsKey;

use crate::hints::HintBounds;
use crate::stored::Region;

/// What a source holds of a tile between saying it has it and filling it:
/// for stored columns, the regions of columns the tile reads, so that none
/// goes before the lookup that fills the tile, on another thread, later.
/// Live columns hold nothing, unless they read the tile from stored columns
/// where those are current: then they hold what stored columns hold, and
/// the stored columns that fill it.
#[derive(Clone, Default)]
pub(crate) struct HeldColumns {
    /// Each region of columns the tile reads that its supply holds, by
    /// key.
    pub regions: Vec<(ColumnsKey, Region)>,
    /// The stored columns live columns fill the tile from, where they're
    /// current.
    #[cfg(feature = "precompute")]
    pub stored: Option<std::sync::Arc<dyn ColumnSource>>,
}

/// A tile its source couldn't fill: a region of columns it reads failed
/// for good, and leaves a hole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TileFailed;

/// Where a terrain's generator gets its column tiles.
pub(crate) trait ColumnSource: Send + Sync + 'static {
    /// Returns what the source holds of the tile of the chunk column whose
    /// first column is `first_column`, at LOD level `level`, when it has
    /// it now, and none when it doesn't: the generator answers the chunk's
    /// key `NotYet` while it doesn't.
    ///
    /// The generator asks it on the main thread, so it costs a lookup, not
    /// the work of the tile. A source that always has every tile, as live
    /// columns do, keeps the default.
    fn tile(&self, level: u8, first_column: [i32; 2]) -> Option<HeldColumns> {
        let _ = (level, first_column);
        Some(HeldColumns::default())
    }

    /// Fills every cell of `tile` within the terrain rectangle with its
    /// column's kept inputs, from what [`tile`](Self::tile) held, and
    /// leaves the others holding the fill column. It fails where a region
    /// of columns the tile reads fails for good, and the source then
    /// answers that it doesn't have the tile.
    ///
    /// The generator calls it from a lookup, on a chunk task's thread, once
    /// for each tile it keeps, after [`tile`](Self::tile) said the source
    /// has it.
    fn fill(&self, tile: &mut ColumnTile, held: HeldColumns) -> Result<(), TileFailed>;

    /// Returns the hint bounds of the chunk column whose first column is
    /// `first_column`, at LOD level `level`, over its part within the
    /// terrain rectangle: [`HintBounds::NOTHING`] where no part is.
    ///
    /// A chunk column's hint bounds are there whenever the generator
    /// answers keys: this always answers, never not yet. The generator asks
    /// it from `fill_hint`, many millions of times a stream and mostly on
    /// the main thread, so it costs no more than `fill_hint` can afford
    /// there: a read of a flat table, with no lock and no hash, once the
    /// chunk column's slot is filled.
    fn hint_bounds(&self, level: u8, first_column: [i32; 2]) -> HintBounds;

    /// Takes the chunk keys the generator is asked about, most wanted
    /// first, as the world hands them to it: a source whose regions of
    /// columns are kept resident for the keys that read them, as a world
    /// file's are, passes them on. The others keep the default, which
    /// ignores them.
    fn want(&self, wanted: &[ChunkKey]) {
        let _ = wanted;
    }

    /// Takes the streaming reach of the generator's world, as
    /// [`want`](Self::want) takes its keys.
    fn reach(&self, reach: &StreamingReach) {
        let _ = reach;
    }

    /// Works out the hint bounds of the chunk column whose first column is
    /// `first_column`, at `level`, and fills its slot, unless it's filled
    /// already. Whether this call filled it. Live columns' handle calls it
    /// off the main thread, ahead of the chunks that will ask.
    #[cfg(feature = "precompute")]
    fn fill_hint_bounds(&self, level: u8, first_column: [i32; 2]) -> bool;

    /// Returns the chunk columns whose hint slots are filled, by LOD level
    /// from 0: for each level, the first column of each.
    #[cfg(feature = "precompute")]
    fn hinted_columns(&self) -> Vec<Vec<[i32; 2]>>;

    /// Returns the source's hint tables, where it fills them as they're
    /// asked for, so that a state that follows it can carry over the slots
    /// a change didn't reach. Stored columns fill theirs up front, and
    /// keep the default.
    #[cfg(feature = "precompute")]
    fn hint_tables(&self) -> Option<&crate::hints::HintTables> {
        None
    }

    /// Returns how many hint slots the source has filled, for the tests.
    #[cfg(test)]
    fn filled_hint_slots(&self) -> usize;
}
