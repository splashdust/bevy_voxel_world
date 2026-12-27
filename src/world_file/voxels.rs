//! Answering for chunks from the voxels of a world file
//!
//! This module holds [`VoxelAnswers`], what a loaded world file answers the
//! world from once its material table is bound, and the part indexes of its
//! voxels and coarse copies and its fill hints are in. It decides which
//! regions a chunk key reads, and builds the lookup of a key from the hints
//! and the decoded regions.
//!
//! # Stored levels
//!
//! A key at LOD level `L` reads the coarsest stored level at or below `L`:
//! a level of the coarse copies, or level 0, which the voxels themselves
//! always store. Every stored level at or below `L` holds exactly the
//! voxels a level-`L` chunk samples, so the key reads the same voxels from
//! any of them, and the coarsest takes the fewest regions. A file whose
//! coarse copies are stale or missing reads every key from level 0, which is
//! exact but may take many more fetches.
//!
//! # The chunks a key reads
//!
//! The lookup of a key reads the chunk and the 26 chunks beside it at its
//! level, since chunks read a border of voxels around them. At the stored
//! level, each of the chunks it reads is one of these:
//!
//! 1. a chunk with an own hint in [`FileHints`] reads as that voxel, with no
//!    fetch. That covers every chunk over regions the part index of the
//!    voxels doesn't list, which are uniformly `Unset`;
//! 2. a chunk in a region the stored level doesn't list is unauthored, and
//!    reads as `Unset`, with no fetch;
//! 3. any other chunk needs its region decoded, and the key waits for data
//!    until every region it needs is.
//!
//! When the stored level is finer than the key, even one padding sample
//! can lie several stored regions away. The generator doesn't know the
//! data shape, so the lookup covers the whole of [`VoxelRange::sampled_by`]
//! at every stored level.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use bevy::math::IVec3;

use super::format::coarse::CoarseIndex;
use super::format::geometry;
use super::format::hint_table::HintTable;
use super::format::paletted::{PaletteEntry, PalettedRegion, CHUNK_SAMPLES};
use super::format::part_index::{RegionIndex, RegionKey};
use super::format::ObjectRef;
use super::hints::FileHints;
use crate::custom_meshing::CHUNK_SIZE_I;
use crate::prelude::{
    ChunkAnswer, ChunkKey, FillHint, StreamingReach, VoxelLookupFn, VoxelRange,
    WorldVoxel, MAX_LOD_LEVEL,
};

/// The voxels of a revision of a world file, as far as they are decoded.
pub(crate) struct VoxelAnswers<I> {
    /// The edge of a level-0 region in voxels.
    region_edge: u32,
    /// How many chunks a region spans on each side.
    chunks_per_side: i32,
    /// The level-0 parts of the voxels.
    index: RegionIndex,
    /// The coarse copies, empty for a file that has none this reader reads,
    /// or `None` while their part index is being fetched. Until then, keys
    /// above level 0 wait for data, and level-0 keys answer as usual.
    coarse: Option<CoarseIndex>,
    /// The material index of the game for each material ID, from the bound table.
    materials: Arc<HashMap<u32, I>>,
    /// The decoded regions, by object reference, so regions with identical
    /// content share one.
    regions: HashMap<ObjectRef, Arc<PalettedRegion>>,
    /// The listed regions of each object, at every stored level, since
    /// regions with identical content share one.
    keys: HashMap<ObjectRef, Vec<RegionKey>>,
    hints: Arc<FileHints>,
}

/// What a lookup reads for one of the 27 chunks of a key read at its own
/// level.
enum ChunkSlot<I> {
    /// A chunk every voxel of which is this one: hinted, or unauthored.
    Uniform(WorldVoxel<I>),
    /// A record of a decoded region, with its palette mapped to the material
    /// index of the game.
    Record {
        region: Arc<PalettedRegion>,
        record: usize,
        palette: Vec<WorldVoxel<I>>,
    },
}

impl<I: Copy + Send + Sync + 'static> VoxelAnswers<I> {
    /// Starts answering from the level-0 regions `index` lists and the
    /// coarse copies `coarse`, with the hints of `hints`, or with none when
    /// the file has no fresh hints it could read. A `coarse` of `None` stands
    /// for coarse copies whose part index is still being fetched, which
    /// [`set_coarse`](Self::set_coarse) gives later.
    ///
    /// Parts of `index` above level 0 are never read, since the voxels store
    /// level 0 only.
    ///
    /// `previous` is what the file answered from before a reload. With no
    /// fresh hints, a region whose part is unchanged since `previous` keeps
    /// the hints it had there, so a revision whose hints went stale hints
    /// only its changed regions `Unknown`.
    pub fn new(
        region_edge: u32,
        mut index: RegionIndex,
        coarse: Option<CoarseIndex>,
        materials: HashMap<u32, I>,
        hints: Option<&HintTable>,
        previous: Option<&Self>,
    ) -> Self {
        let coarse_levels: Vec<RegionKey> =
            index.keys().filter(|key| key.level > 0).collect();
        for key in coarse_levels {
            index.remove(&key);
        }
        let mut keys: HashMap<ObjectRef, Vec<RegionKey>> = HashMap::new();
        let coarse_parts = coarse
            .iter()
            .flat_map(|coarse| &coarse.parts)
            .map(|(&key, &part)| (key, part));
        for (key, part) in index.parts().chain(coarse_parts) {
            keys.entry(part).or_default().push(key);
        }
        let chunks_per_side = (region_edge / CHUNK_SAMPLES) as i32;
        let carried = match (hints, previous) {
            (None, Some(previous)) if previous.chunks_per_side == chunks_per_side => {
                Some((&previous.index, &*previous.hints))
            }
            _ => None,
        };
        let hints = FileHints::new(region_edge, &index, hints, carried, |id| {
            materials.contains_key(&id)
        });
        Self {
            region_edge,
            chunks_per_side,
            index,
            coarse,
            keys,
            materials: Arc::new(materials),
            regions: HashMap::new(),
            hints: Arc::new(hints),
        }
    }

    /// Starts reading the coarse copies `coarse`, once their part index is
    /// in, or is known to be unusable, which an empty index stands for.
    pub fn set_coarse(&mut self, coarse: CoarseIndex) {
        for (&key, part) in &coarse.parts {
            self.keys.entry(*part).or_default().push(key);
        }
        self.coarse = Some(coarse);
    }

    /// Returns the coarsest level at or below `level` that the file stores,
    /// reading level 0 while the part index of the coarse copies isn't in.
    fn stored_level(&self, level: u8) -> u8 {
        self.coarse
            .as_ref()
            .map_or(0, |coarse| coarse.stored_level(level))
    }

    /// Returns the part of the region at `key`, at level 0 or a level of the
    /// coarse copies, or `None` when the region isn't listed.
    fn part_at(&self, key: RegionKey) -> Option<ObjectRef> {
        match key.level {
            0 => self.index.get(&key),
            _ => self.coarse.as_ref()?.parts.get(&key).copied(),
        }
    }

    /// Returns the fill hint of `key` that the generator gives the world:
    /// the given hint of [`FileHints`].
    pub fn fill_hint(&self, key: ChunkKey) -> FillHint<I> {
        match self.hints.given(key) {
            Some(entry) => FillHint::Uniform(voxel_of(&self.materials, entry)),
            None => FillHint::Unknown,
        }
    }

    /// Returns the chunks a lookup for `key` reads, at the level of `key`:
    /// the chunk and the 26 beside it.
    fn read_by(key: ChunkKey) -> impl Iterator<Item = ChunkKey> {
        let step = 1 << key.lod_level;
        (-1..=1).flat_map(move |z| {
            (-1..=1).flat_map(move |y| {
                (-1..=1).map(move |x| {
                    ChunkKey::new(
                        key.position + IVec3::new(x, y, z) * step,
                        key.lod_level,
                    )
                })
            })
        })
    }

    /// Returns the listed regions the lookup for `key` reads, each once with
    /// its part, at the stored level of `key`. These are the regions of the
    /// chunks it reads that have no own hint.
    ///
    /// It walks down from the 27 chunks of the key to the stored level, and
    /// stops at every chunk that has an own hint, or that lies in one region
    /// already read or unlisted. So the cost grows with the regions read,
    /// not with the chunks of the stored level under the key.
    pub fn regions_read_by(&self, key: ChunkKey) -> Vec<(RegionKey, ObjectRef)> {
        if key.lod_level > 0 && self.coarse.is_none() {
            return Vec::new();
        }
        let stored = self.stored_level(key.lod_level);
        // A chunk at this level or finer lies in one region of the stored
        // level.
        let within_one = stored + self.chunks_per_side.trailing_zeros() as u8;
        let mut regions = Vec::new();
        let mut seen = HashSet::new();
        let mut chunks: VecDeque<ChunkKey> = Self::read_by(key).collect();
        while let Some(chunk) = chunks.pop_front() {
            if self.hints.own(chunk).is_some() {
                continue;
            }
            if chunk.lod_level <= within_one {
                let (region, _) =
                    geometry::region_of_chunk(chunk.position, stored, self.region_edge);
                if seen.contains(&region) {
                    continue;
                }
                let Some(part) = self.part_at(region) else {
                    continue;
                };
                if chunk.lod_level == stored {
                    seen.insert(region);
                    regions.push((region, part));
                    continue;
                }
            }
            chunks.extend(chunk.children());
        }
        regions
    }

    /// Returns the regions that list `object` at any stored level.
    pub fn keys_of(&self, object: ObjectRef) -> &[RegionKey] {
        self.keys.get(&object).map_or(&[], Vec::as_slice)
    }

    /// Returns whether `reach` still reaches a key that reads the region at
    /// `region`, at a level whose stored level is that of the region.
    ///
    /// A key that reads the region is at most one chunk away from it, since
    /// a lookup reads only the chunks beside its key. So for each level that
    /// reads the region, up to the coarsest the world plans, it asks the
    /// reach about the region widened by one chunk of that level. The cost
    /// grows with those levels.
    pub fn reached(&self, region: RegionKey, reach: &StreamingReach) -> bool {
        let covered = geometry::region_range(region, self.region_edge);
        let coarsest = reach.coarsest_level().min(MAX_LOD_LEVEL);
        (region.level..=coarsest)
            .take_while(|&level| self.stored_level(level) == region.level)
            .any(|level| {
                let border = IVec3::splat(CHUNK_SIZE_I << level);
                let range = VoxelRange::new(covered.min - border, covered.max + border);
                reach.still_reaches(range, level)
            })
    }

    /// Returns whether `object` is decoded.
    pub fn is_decoded(&self, object: ObjectRef) -> bool {
        self.regions.contains_key(&object)
    }

    /// Returns the objects of the decoded regions.
    pub fn decoded(&self) -> impl Iterator<Item = ObjectRef> + '_ {
        self.regions.keys().copied()
    }

    /// Keeps `region`, decoded from `object`.
    pub fn insert_region(&mut self, object: ObjectRef, region: Arc<PalettedRegion>) {
        self.regions.insert(object, region);
    }

    /// Keeps each region decoded in `previous` whose object this revision
    /// lists too, at any stored level. The caller checks that the regions
    /// decode alike in both.
    pub fn carry_regions(&mut self, previous: &Self) {
        for (object, region) in &previous.regions {
            if self.keys.contains_key(object) {
                self.regions.insert(*object, region.clone());
            }
        }
    }

    /// Returns the level-0 parts of the voxels.
    pub fn index(&self) -> &RegionIndex {
        &self.index
    }

    /// Returns the hints of the chunks.
    pub fn hints(&self) -> &FileHints {
        &self.hints
    }

    /// Drops the decoded region of `object`. A lookup that reads it
    /// keeps its own `Arc` of it.
    pub fn drop_region(&mut self, object: ObjectRef) {
        self.regions.remove(&object);
    }

    /// Returns whether the lookup for `key` reads a level finer than its
    /// own, so takes more regions than coarse copies at its level would.
    pub fn reads_finer(&self, key: ChunkKey) -> bool {
        self.coarse.is_some() && self.stored_level(key.lod_level) < key.lod_level
    }

    /// Returns the voxels of `key`, or `NotYet` while a region they need
    /// isn't decoded. A key above level 0 is `NotYet` too while the part
    /// index of the coarse copies isn't in, since that index decides which
    /// level the key reads.
    ///
    /// The lookup holds an `Arc` of each region it reads. It reads the
    /// sample at each position rounded down to a multiple of the spacing of
    /// the stored level, so a chunk that samples more densely repeats
    /// samples, and one that samples more sparsely skips them. It maps the
    /// palette of each chunk it reads to the material index of the game
    /// once.
    pub fn chunk(&self, key: ChunkKey) -> ChunkAnswer<VoxelLookupFn<I>> {
        if key.lod_level > 0 && self.coarse.is_none() {
            return ChunkAnswer::NotYet;
        }
        let stored = self.stored_level(key.lod_level);
        if stored == key.lod_level {
            self.chunk_at_own_level(key)
        } else {
            self.chunk_at_finer_level(key, stored)
        }
    }

    /// Returns the voxels of `key`, read at its own level: from one slot for
    /// each of the 27 chunks it reads.
    fn chunk_at_own_level(&self, key: ChunkKey) -> ChunkAnswer<VoxelLookupFn<I>> {
        let mut slots = Vec::with_capacity(27);
        for chunk in Self::read_by(key) {
            if let Some(entry) = self.hints.own(chunk) {
                slots.push(ChunkSlot::Uniform(voxel_of(&self.materials, entry)));
                continue;
            }
            let (region_key, within) = geometry::region_of_chunk(
                chunk.position,
                chunk.lod_level,
                self.region_edge,
            );
            let Some(part) = self.part_at(region_key) else {
                slots.push(ChunkSlot::Uniform(WorldVoxel::Unset));
                continue;
            };
            let Some(region) = self.regions.get(&part) else {
                return ChunkAnswer::NotYet;
            };
            let record = region.record_of(within);
            let palette = region
                .palette(record)
                .iter()
                .map(|&entry| voxel_of(&self.materials, entry))
                .collect();
            slots.push(ChunkSlot::Record {
                region: region.clone(),
                record,
                palette,
            });
        }

        let level = key.lod_level;
        let extent = IVec3::splat(key.voxel_extent());
        let first = key.min_voxel() - extent;
        ChunkAnswer::Voxels(Box::new(move |position: IVec3| {
            let chunk = (position - first).div_euclid(extent);
            if chunk.cmplt(IVec3::ZERO).any() || chunk.cmpgt(IVec3::splat(2)).any() {
                return WorldVoxel::Unset;
            }
            match &slots[(chunk.x + 3 * chunk.y + 9 * chunk.z) as usize] {
                ChunkSlot::Uniform(voxel) => *voxel,
                ChunkSlot::Record {
                    region,
                    record,
                    palette,
                } => palette[region.index(*record, geometry::sample_of(position, level))],
            }
        }))
    }

    /// Returns the voxels of `key`, read at the finer stored level `stored`,
    /// from the regions [`regions_read_by`](Self::regions_read_by) gives.
    ///
    /// The chunks of the stored level are too many to give each a slot up
    /// front, so the lookup finds the chunk of each position as it is asked,
    /// and maps a palette the first time it reads a chunk.
    fn chunk_at_finer_level(
        &self,
        key: ChunkKey,
        stored: u8,
    ) -> ChunkAnswer<VoxelLookupFn<I>> {
        let mut held = HashMap::new();
        for (region_key, part) in self.regions_read_by(key) {
            let Some(region) = self.regions.get(&part) else {
                return ChunkAnswer::NotYet;
            };
            held.insert(region_key, region.clone());
        }
        let range = VoxelRange::sampled_by(key);
        let hints = self.hints.clone();
        let materials = self.materials.clone();
        let region_edge = self.region_edge;
        let mut palettes: HashMap<(RegionKey, usize), Vec<WorldVoxel<I>>> =
            HashMap::new();
        ChunkAnswer::Voxels(Box::new(move |position: IVec3| {
            if !range.contains(position) {
                return WorldVoxel::Unset;
            }
            let chunk = ChunkKey::containing(position, stored);
            if let Some(entry) = hints.own(chunk) {
                return voxel_of(&materials, entry);
            }
            // A region missing here is unlisted at the stored level, so
            // unauthored.
            let (region_key, within) =
                geometry::region_of_chunk(chunk.position, stored, region_edge);
            let Some(region) = held.get(&region_key) else {
                return WorldVoxel::Unset;
            };
            let record = region.record_of(within);
            let palette = palettes.entry((region_key, record)).or_insert_with(|| {
                region
                    .palette(record)
                    .iter()
                    .map(|&entry| voxel_of(&materials, entry))
                    .collect()
            });
            palette[region.index(record, geometry::sample_of(position, stored))]
        }))
    }

    /// Returns the voxels of every level-0 region the file lists, or `None`
    /// when it lists none.
    pub fn bounds(&self, region_edge: u32) -> Option<VoxelRange> {
        self.index
            .keys()
            .fold(None, |bounds: Option<VoxelRange>, key| {
                let region = geometry::region_range(key, region_edge);
                Some(match bounds {
                    None => VoxelRange::new(region.min, region.max),
                    Some(bounds) => VoxelRange::new(
                        bounds.min.min(region.min),
                        bounds.max.max(region.max),
                    ),
                })
            })
    }
}

/// Returns the voxel a palette entry stands for. Decoding checked every
/// material ID against the bound table, so each one is in `materials`.
fn voxel_of<I: Copy>(materials: &HashMap<u32, I>, entry: PaletteEntry) -> WorldVoxel<I> {
    match entry {
        PaletteEntry::Unset => WorldVoxel::Unset,
        PaletteEntry::Air => WorldVoxel::Air,
        PaletteEntry::Material(id) => WorldVoxel::Solid(materials[&id]),
    }
}
