//! The level-0 reader
//!
//! This module holds the level-0 reader, which reads the voxels of a grid as
//! the screen shows them up close, and the steps and caches it shares with
//! the other voxel reads of the crate.
//!
//! [`VoxelWorld::get_voxel`](crate::prelude::VoxelWorld::get_voxel) reads the
//! voxel edit, then the finest published chunk covering a position, which can
//! be a coarse chunk sampling it, then the fill hint. The [`Level0Reader`]
//! reads a position as the screen shows it up close instead: the voxel edit,
//! then the published level-0 chunk holding it, then the fill hint of that
//! chunk, then the generator of the world, run on the thread of the caller.
//! Both share the edit step, [`edit_step`], and the hint step, [`hint_step`].
//!
//! Where the generator answers `NotYet` for a chunk position that holds no
//! published level-0 chunk, the reader gives [`NotLoaded`] in place of a
//! voxel. Each caller decides what that means. A lift and a stamp refuse, so
//! neither builds on voxels that aren't there. A fragment check counts the
//! voxel as carrying, so a piece never falls for want of data.
//!
//! With `sub_grids`, a reader of a sub-grid reads its solid voxel edits and
//! air everywhere else, since a sub-grid has no generator.
//!
//! The session of a fragment check also notes the edit stamp of each chunk
//! position the first time it reads there, so the check can tell when what
//! it read has moved on. It reads the generator of the world at the
//! positions whose edits the commits of the check removed, since the
//! published chunk there still shows the removed edit until it regenerates.
//!
//! [`ChunkLookups`] keeps, for one read session, the fill hint and the voxel
//! lookup of each chunk position read, so each runs at most once per chunk
//! position. With light propagation, `column_is_open`, `CoarseWalk` and
//! `relight_edits` make their lookups through it too, on the thread of the
//! caller. `CoarseWalk` alone asks for lookups above level 0, at the LOD
//! level of its chunk.

use std::sync::{Arc, RwLock};

use bevy::platform::collections::HashMap;
#[cfg(feature = "dislodged_fragments")]
use bevy::platform::collections::HashSet;
use bevy::prelude::*;

use crate::chunk::{chunk_containing, ChunkData, ChunkKey};
use crate::chunk_map::ChunkMapData;
use crate::configuration::{FillHint, LodLevel, VoxelWorldConfig};
use crate::generator::{ChunkAnswer, SharedGenerator, VoxelLookupFn};
use crate::voxel::WorldVoxel;
#[cfg(feature = "dislodged_fragments")]
use crate::voxel_edits::EditStamps;
use crate::voxel_edits::VoxelEditReader;

/// The voxel edit at `position`, if it has one: the first step of every
/// voxel read.
#[inline]
pub(crate) fn edit_step<I: Copy + PartialEq>(
    edits: &VoxelEditReader<I>,
    position: IVec3,
) -> Option<WorldVoxel<I>> {
    edits.get(position)
}

/// The voxel `hint` says fills its chunk, if it names one: the step of a
/// voxel read after the published chunks.
///
/// It speaks for a voxel only once the voxel's edit was read, since a fill
/// hint says nothing of edits.
#[inline]
pub(crate) fn hint_step<I>(hint: FillHint<I>) -> Option<WorldVoxel<I>> {
    match hint {
        FillHint::Uniform(voxel) => Some(voxel),
        FillHint::Unknown => None,
    }
}

/// What a fill hint says about a chunk position, without its material.
#[cfg_attr(not(feature = "light_propagation"), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Hinted {
    Unknown,
    Air,
    /// Every voxel of the chunk is solid. Sky fill and the readers that
    /// don't read light filters take that as blocking light. Direct sky reads
    /// a hint of a translucent material as light passing its filter instead,
    /// through `HintedColumns` of the light module.
    Opaque,
}

#[cfg_attr(not(feature = "light_propagation"), allow(dead_code))]
impl Hinted {
    /// What `hint` says, or `Unknown` for a chunk position voxel edits reach.
    pub fn of<I: Copy + PartialEq>(hint: FillHint<I>, edited: bool) -> Self {
        match hint {
            _ if edited => Hinted::Unknown,
            FillHint::Unknown => Hinted::Unknown,
            FillHint::Uniform(voxel) if voxel.is_solid() => Hinted::Opaque,
            FillHint::Uniform(_) => Hinted::Air,
        }
    }
}

/// The fill hint of each level-0 chunk position read in one read session,
/// and the voxel lookup of each chunk read, each asked of the world at most
/// once per position.
///
/// A session asks for its lookups at one LOD level: level 0, or the level
/// that [`at_level`](Self::at_level) gives it. A chunk position the generator
/// answered `NotYet` for stays not loaded for the rest of the session, so the
/// reads of one session agree with each other.
///
/// A lookup runs on the thread of the caller, so its cost grows with the
/// chunk positions looked up and with what the generator of the world does
/// for each. A session is one walk, one commit or one [`Level0Reader`]. It
/// holds a lookup closure per chunk position looked up, so it isn't kept
/// across frames.
pub(crate) struct ChunkLookups<I> {
    generator: SharedGenerator<I>,
    /// The LOD level of the keys the session asks for lookups.
    lod_level: LodLevel,
    hints: HashMap<IVec3, FillHint<I>>,
    /// The lookup of each chunk looked up, by the position of its key, or
    /// `None` where the generator answered `NotYet`.
    lookups: HashMap<IVec3, Option<VoxelLookupFn<I>>>,
}

impl<I: Copy + PartialEq + 'static> ChunkLookups<I> {
    /// Starts a session that asks `generator`, the generator of a world, for
    /// its hints and its lookups at level 0.
    pub fn new(generator: SharedGenerator<I>) -> Self {
        Self::at_level(generator, 0)
    }

    /// Starts a session that asks `generator`, the generator of a world, for
    /// its lookups at LOD level `lod_level`. Its fill hints stay those of
    /// level-0 chunks.
    ///
    /// The walk above a coarse chunk reads at the level of its chunk, so the
    /// light of a coarse chunk waits for no level-0 voxels. At a level above
    /// 0, a lookup gives the voxel that stands for a cell as wide as the
    /// cells of a chunk at that level.
    pub fn at_level(generator: SharedGenerator<I>, lod_level: LodLevel) -> Self {
        Self {
            generator,
            lod_level,
            hints: HashMap::new(),
            lookups: HashMap::new(),
        }
    }

    /// Returns the fill hint of the level-0 chunk at `chunk`.
    pub fn hint(&mut self, chunk: IVec3) -> FillHint<I> {
        let generator = &self.generator;
        *self
            .hints
            .entry(chunk)
            .or_insert_with(|| generator.fill_hint(ChunkKey::new(chunk, 0)))
    }

    /// Returns the voxel the world generates at `position`, from the lookup
    /// of the chunk holding it at the LOD level of the session. Returns
    /// `None` where the generator answered `NotYet` for that chunk.
    pub fn lookup(&mut self, position: IVec3) -> Option<WorldVoxel<I>> {
        let key = self.key_holding(position);
        let generator = &self.generator;
        let lookup = self
            .lookups
            .entry(key.position)
            .or_insert_with(|| match generator.chunk(key) {
                ChunkAnswer::Voxels(lookup) => Some(lookup),
                ChunkAnswer::NotYet => None,
            });
        lookup.as_mut().map(|lookup| lookup(position))
    }

    /// Returns the key that [`lookup`](Self::lookup) asks the generator about
    /// for `position`: the key of the chunk holding it at the LOD level of the
    /// session, whose position is aligned to the grid of that level.
    pub fn key_holding(&self, position: IVec3) -> ChunkKey {
        ChunkKey::containing(position, self.lod_level)
    }
}

/// What the [`Level0Reader`] gives at a position it can't read: the
/// generator has no data there yet, and no level-0 chunk is published there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NotLoaded;

/// Reads the voxels of the world as the screen shows them up close, never
/// from a coarse chunk: the voxel edit, else the voxel in the published
/// level-0 chunk holding the position, else the fill hint of that chunk, else
/// the lookup the generator of the world gives for that chunk, run on the
/// thread of the caller.
///
/// It never waits, so a position far from every camera reads what the
/// world generates there. Where the generator answers `NotYet` and no
/// level-0 chunk is published, a read gives [`NotLoaded`] instead of a
/// voxel. Its cost grows with the chunk positions it reads that hold no
/// published level-0 chunk and no uniform fill hint, each running the
/// generator of the world on the thread of the caller. A position a coarse
/// chunk covers counts among them: the reader looks past the coarse sample
/// to the voxel itself.
///
/// One reader is one read session, such as one lift or one stamp. For each
/// chunk position, it keeps the published chunk, fill hint and lookup from
/// the first read there, so the reads of a session agree with each other,
/// and a chunk published after that read doesn't show.
///
/// A reader of a sub-grid, which has no generator, reads its solid voxel
/// edits, those set since the last commit included, and air everywhere else.
#[cfg_attr(
    not(any(feature = "dislodged_fragments", feature = "sub_grids")),
    allow(dead_code)
)]
pub(crate) struct Level0Reader<C: VoxelWorldConfig> {
    edits: VoxelEditReader<C::MaterialIndex>,
    chunk_map: Arc<RwLock<ChunkMapData<C::MaterialIndex>>>,
    /// The published level-0 chunk at each chunk position read, or `None`
    /// where none was.
    published: HashMap<IVec3, Option<ChunkData<C::MaterialIndex>>>,
    lookups: ChunkLookups<C::MaterialIndex>,
    /// Whether `edits` are a sub-grid's, so that everything but its solid
    /// edits reads air.
    #[cfg(feature = "sub_grids")]
    sub_grid: bool,
    /// What a fragment check's session keeps beside its reads.
    #[cfg(feature = "dislodged_fragments")]
    check: Option<CheckReads<C::MaterialIndex>>,
}

/// What a fragment check's read session keeps beside its reads.
#[cfg(feature = "dislodged_fragments")]
struct CheckReads<I> {
    stamps: EditStamps<I>,
    /// The edit stamp of each chunk position read, from the first read there.
    noted: HashMap<IVec3, u64>,
    /// Positions whose edits were removed, which read the generator of the
    /// world rather than a published chunk.
    cleared: HashSet<IVec3>,
}

#[cfg_attr(
    not(any(feature = "dislodged_fragments", feature = "sub_grids")),
    allow(dead_code)
)]
impl<C: VoxelWorldConfig> Level0Reader<C> {
    /// Starts a read session over the generated layer of `generator`, the
    /// generator of a world, and over the voxel edits `edits` and published
    /// chunks `chunk_map` of that world.
    pub fn new(
        generator: SharedGenerator<C::MaterialIndex>,
        edits: VoxelEditReader<C::MaterialIndex>,
        chunk_map: Arc<RwLock<ChunkMapData<C::MaterialIndex>>>,
    ) -> Self {
        let lookups = ChunkLookups::new(generator);
        Self {
            edits,
            chunk_map,
            published: HashMap::new(),
            lookups,
            #[cfg(feature = "sub_grids")]
            sub_grid: false,
            #[cfg(feature = "dislodged_fragments")]
            check: None,
        }
    }

    /// Starts a read session over a sub-grid of the world of `generator`
    /// whose voxel edits are `edits`.
    #[cfg(feature = "sub_grids")]
    pub fn for_sub_grid(
        generator: SharedGenerator<C::MaterialIndex>,
        edits: VoxelEditReader<C::MaterialIndex>,
        chunk_map: Arc<RwLock<ChunkMapData<C::MaterialIndex>>>,
    ) -> Self {
        Self {
            sub_grid: true,
            ..Self::new(generator, edits, chunk_map)
        }
    }

    /// Starts a read session for a fragment check, as [`new`](Self::new)
    /// makes, that also notes the edit stamps of the chunk positions it reads
    /// from `stamps`. A position in `cleared`, whose edit was removed, reads
    /// the generator of the world in place of the published chunk, which
    /// shows the removed edit until it regenerates.
    #[cfg(feature = "dislodged_fragments")]
    pub fn for_fragment_check(
        generator: SharedGenerator<C::MaterialIndex>,
        edits: VoxelEditReader<C::MaterialIndex>,
        chunk_map: Arc<RwLock<ChunkMapData<C::MaterialIndex>>>,
        stamps: EditStamps<C::MaterialIndex>,
        cleared: HashSet<IVec3>,
    ) -> Self {
        Self {
            check: Some(CheckReads {
                stamps,
                noted: HashMap::new(),
                cleared,
            }),
            ..Self::new(generator, edits, chunk_map)
        }
    }

    /// A read session for a fragment check of a sub-grid, as
    /// [`for_sub_grid`](Self::for_sub_grid) makes, that also notes the edit
    /// stamps of the chunk positions it reads from `stamps`.
    #[cfg(all(feature = "sub_grids", feature = "dislodged_fragments"))]
    pub fn for_sub_grid_fragment_check(
        generator: SharedGenerator<C::MaterialIndex>,
        edits: VoxelEditReader<C::MaterialIndex>,
        chunk_map: Arc<RwLock<ChunkMapData<C::MaterialIndex>>>,
        stamps: EditStamps<C::MaterialIndex>,
    ) -> Self {
        Self {
            sub_grid: true,
            ..Self::for_fragment_check(
                generator,
                edits,
                chunk_map,
                stamps,
                HashSet::new(),
            )
        }
    }

    /// The edit stamp of each chunk position a fragment check's session read
    /// from, noted before its first read there. Empty for any other session.
    #[cfg(feature = "dislodged_fragments")]
    pub fn into_noted_stamps(self) -> HashMap<IVec3, u64> {
        self.check.map(|check| check.noted).unwrap_or_default()
    }

    /// Returns the voxel at `position`, or [`NotLoaded`] where the generator
    /// has no data for it yet and no level-0 chunk is published there.
    pub fn read(
        &mut self,
        position: IVec3,
    ) -> Result<WorldVoxel<C::MaterialIndex>, NotLoaded> {
        let chunk = chunk_containing(position);
        // Noted before the voxel is read, so an edit committed after the read
        // moves the stamp past the noted one.
        #[cfg(feature = "dislodged_fragments")]
        let cleared = self.check.as_mut().is_some_and(|check| {
            let CheckReads {
                stamps,
                noted,
                cleared,
            } = check;
            noted.entry(chunk).or_insert_with(|| stamps.get(chunk));
            cleared.contains(&position)
        });
        #[cfg(not(feature = "dislodged_fragments"))]
        let cleared = false;
        #[cfg(feature = "sub_grids")]
        if self.sub_grid {
            return Ok(crate::sub_grid::solid_at(&self.edits, position));
        }
        if let Some(voxel) = edit_step(&self.edits, position) {
            return Ok(voxel);
        }
        if !cleared {
            if let Some(voxel) = self.published_voxel(chunk, position) {
                return Ok(voxel);
            }
        }
        if let Some(voxel) = hint_step(self.lookups.hint(chunk)) {
            return Ok(voxel);
        }
        self.lookups.lookup(position).ok_or(NotLoaded)
    }

    /// The voxel at `position` in the published level-0 chunk at `chunk`,
    /// if one was published when the session first read there.
    fn published_voxel(
        &mut self,
        chunk: IVec3,
        position: IVec3,
    ) -> Option<WorldVoxel<C::MaterialIndex>> {
        let chunk_map = &self.chunk_map;
        let published = self.published.entry(chunk).or_insert_with(|| {
            chunk_map
                .read()
                .unwrap()
                .get(&ChunkKey::new(chunk, 0))
                .cloned()
        });
        published
            .as_ref()
            .and_then(|data| data.get_voxel_at_world_position(position))
    }
}
