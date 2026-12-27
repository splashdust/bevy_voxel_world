//! Regions of columns kept resident
//!
//! This module holds [`RegionsOfColumns`], the handle through which the kind
//! owner of a `bvw:terrain-columns` section reaches the regions of columns
//! the world file keeps resident for it, and [`RegionOfColumns`], what the
//! handle answers for one of them. The loader keeps the regions, and the
//! handle reads them through [`ColumnsSource`], so that it names no material
//! index.

use std::fmt;
use std::sync::Arc;

use bevy::math::IVec2;

use super::format::precomputed_terrain::column_planes::ColumnPlanes;
use super::format::precomputed_terrain::PlaneLists;
use super::format::{Compression, FormatError, ObjectRef};
use super::ColumnsKey;
use crate::prelude::{ChunkKey, StreamingReach};

/// A kind owner's handle to the regions of columns of the
/// `bvw:terrain-columns` section it takes, which its
/// [`install`](super::OwnedSections::install) gets with the section's entry,
/// in [`OwnedSection::columns`](super::OwnedSection::columns).
///
/// The world file keeps the regions of columns resident for the keys and the
/// reach passed on through the handle, never for the keys the file itself is
/// asked about, as the [module docs](super#regions-of-columns) say. So the
/// owner's generator passes on through it the [`want`](Self::want) and the
/// [`reach`](Self::reach) it gets from its world, and asks it for each region
/// of columns with [`region`](Self::region).
///
/// It is cheap to clone, and `Send` and `Sync`, so a generator's chunk tasks
/// can each hold one. It stays valid across reloads, and always answers from
/// the revision the file answers from: each install hands the owner the same
/// handle again.
#[derive(Clone)]
pub struct RegionsOfColumns(pub(crate) Arc<dyn ColumnsSource>);

impl fmt::Debug for RegionsOfColumns {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RegionsOfColumns").finish_non_exhaustive()
    }
}

impl RegionsOfColumns {
    /// Takes the chunk keys the owner's generator is asked about, most
    /// wanted first, in place of the last list passed.
    ///
    /// A wanted key reads the regions of columns under its chunk column and
    /// the 8 chunk columns beside it, at its LOD level, or at the section's
    /// `top_level` for a coarser key. The file fetches the listed ones, and
    /// keeps them while a key passed here reads them.
    pub fn want(&self, wanted: &[ChunkKey]) {
        self.0.want(wanted);
    }

    /// Takes the streaming reach of the owner's world, in place of the last
    /// one. The file keeps a region of columns while the reach still reaches
    /// a key that reads it.
    pub fn reach(&self, reach: &StreamingReach) {
        self.0.reach(reach);
    }

    /// Returns what the file holds of the region of columns `key`, in the
    /// revision it answers from.
    pub fn region(&self, key: ColumnsKey) -> RegionOfColumns {
        self.0.region(key)
    }

    /// Returns the region of columns that a chunk at LOD level `level` reads
    /// the column `column` from: the one holding the column at `level`, or at
    /// the section's `top_level` when `level` is coarser. It returns `None`
    /// while the revision the file answers from has no section for the
    /// handle, as after a reload that removed it.
    ///
    /// `column` gives a column's x and z, as `IVec3::xz` does, and the key
    /// is the one [`WorldFile::columns_at`](super::WorldFile::columns_at)
    /// gives at that level.
    pub fn columns_at(&self, column: IVec2, level: u8) -> Option<ColumnsKey> {
        self.0.columns_at(column, level)
    }

    /// Returns the section's `top_level`, the highest LOD level it keeps, or
    /// `None` while the revision the file answers from has no section for
    /// the handle.
    pub fn top_level(&self) -> Option<u8> {
        self.0.top_level()
    }

    /// Returns the edge of a level-0 region of the file in voxels, which is
    /// the cells on each side of every region of columns, or `None` while
    /// the revision the file answers from has no section for the handle.
    pub fn region_edge(&self) -> Option<u32> {
        self.0.region_edge()
    }
}

/// What the world file holds of one region of columns, as
/// [`RegionsOfColumns::region`] answers.
#[derive(Clone, Debug)]
pub enum RegionOfColumns {
    /// The region of columns is decoded, and kept while a wanted key or the
    /// reach holds it. Identical regions share one `Arc`.
    Resident(Arc<ColumnPlanes>),
    /// In a resident file only: the region of columns is in, as stored, for
    /// the owner to decode.
    Encoded(EncodedColumns),
    /// The region of columns is listed and isn't in yet. It is fetched once
    /// a key passed through [`RegionsOfColumns::want`] reads it.
    NotYet,
    /// The region of columns failed for good: its object is missing, doesn't
    /// match its hash or doesn't decode. A
    /// [`WorldFileError`](super::WorldFileError) reported it, and a reload
    /// fetches it again.
    Failed,
    /// The section's part index doesn't list the region of columns, so it
    /// reads as the terrain fill, and nothing is fetched for it.
    NotListed,
}

/// A region of columns as a resident file keeps it: the part's bytes as
/// stored, and what decoding them needs.
#[derive(Clone)]
pub struct EncodedColumns {
    pub(crate) bytes: Arc<[u8]>,
    pub(crate) decoding: Arc<ColumnsDecoding>,
}

impl fmt::Debug for EncodedColumns {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EncodedColumns")
            .field("bytes", &self.bytes.len())
            .field("decoding", &self.decoding)
            .finish()
    }
}

impl EncodedColumns {
    /// Returns the part's bytes as stored, checked against their hash and
    /// still compressed.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns the name of the section's compression, such as `"deflate"`.
    pub fn compression(&self) -> &str {
        self.decoding.compression.name()
    }

    /// Returns the edge of a level-0 region of the file in voxels, which is
    /// the cells on each side of every region of columns.
    pub fn region_edge(&self) -> u32 {
        self.decoding.region_edge
    }

    /// Returns the planes the part holds, as the section's attributes list
    /// them in the revision the file answers from.
    pub fn lists(&self) -> &PlaneLists {
        &self.decoding.lists
    }

    /// Decompresses and decodes the part, as a streamed file does on the IO
    /// pool. It fails as a region of columns that doesn't decode fails.
    pub fn decode(&self) -> Result<ColumnPlanes, FormatError> {
        self.decoding.decode(self.bytes.to_vec())
    }
}

/// What decoding a part of a `bvw:terrain-columns` section needs, from the
/// section's entry in one revision. Regions decoded alike in two revisions
/// carry over at a reload.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ColumnsDecoding {
    pub region_edge: u32,
    pub compression: Compression,
    pub lists: PlaneLists,
}

impl ColumnsDecoding {
    /// Returns the longest a part can be once decompressed: five bytes, the
    /// longest varint a value takes, for each value of each plane.
    pub fn limit(&self) -> usize {
        let lists = &self.lists;
        let planes = lists.planes.len()
            + lists.fields.len()
            + lists.cue_readings.len()
            + lists.value_maps.len();
        let cells = (self.region_edge as usize).saturating_pow(2);
        cells.saturating_mul(planes).saturating_mul(5)
    }

    /// Decompresses and decodes `stored`, a part's bytes as stored.
    pub fn decode(&self, stored: Vec<u8>) -> Result<ColumnPlanes, FormatError> {
        let bytes = self.compression.decompress(stored, self.limit())?;
        Ok(ColumnPlanes::decode(&bytes, self.region_edge, &self.lists)?)
    }
}

/// What a [`RegionsOfColumns`] reads through: the loaded file, and the
/// demand of the generator the owner is registered on.
pub(crate) trait ColumnsSource: Send + Sync {
    fn want(&self, wanted: &[ChunkKey]);
    fn reach(&self, reach: &StreamingReach);
    fn region(&self, key: ColumnsKey) -> RegionOfColumns;
    fn columns_at(&self, column: IVec2, level: u8) -> Option<ColumnsKey>;
    fn top_level(&self) -> Option<u8>;
    fn region_edge(&self) -> Option<u32>;
}

/// Returns the level a chunk at LOD level `level` reads regions of columns
/// at, in a section that keeps every level up to `top_level`.
pub(crate) fn read_level(level: u8, top_level: u8) -> u8 {
    level.min(top_level)
}

/// Returns the regions of columns the chunk key `key` reads, listed or not,
/// in a file whose level-0 regions span `region_edge` voxels, in a section
/// that keeps every level up to `top_level`: those under its chunk column and
/// the 8 beside it, at its level or at `top_level`. `listed` is called for
/// each, and gives its part when the section lists it.
///
/// A key coarser than `top_level` by many levels spans many regions of
/// columns. `listed_at` then gives the listed regions of that level, which
/// are walked instead when they are fewer.
pub(crate) fn columns_read_by(
    key: ChunkKey,
    region_edge: u32,
    top_level: u8,
    listed: impl Fn(ColumnsKey) -> Option<ObjectRef>,
    listed_at: impl Fn(u8) -> Vec<(ColumnsKey, ObjectRef)>,
    count_at: impl Fn(u8) -> usize,
) -> Vec<(ColumnsKey, ObjectRef)> {
    use super::format::geometry::columns_at;
    let level = read_level(key.lod_level, top_level);
    let extent = key.voxel_extent();
    let origin = key.min_voxel();
    let min = IVec2::new(origin.x, origin.z) - extent;
    let max = min + 3 * extent - 1;
    let (first, last) = (
        columns_at(min, level, region_edge),
        columns_at(max, level, region_edge),
    );
    let span = 1i64 << level;
    let along = |a: i32, b: i32| (i64::from(b) - i64::from(a)) / span + 1;
    let count = along(first.position.x, last.position.x)
        .saturating_mul(along(first.position.y, last.position.y));
    let inside = |columns: ColumnsKey| {
        (first.position.x..=last.position.x).contains(&columns.position.x)
            && (first.position.y..=last.position.y).contains(&columns.position.y)
    };
    if count > count_at(level) as i64 {
        return listed_at(level)
            .into_iter()
            .filter(|(columns, _)| inside(*columns))
            .collect();
    }
    let step = 1usize << level;
    let mut read = Vec::new();
    for z in (first.position.y..=last.position.y).step_by(step) {
        for x in (first.position.x..=last.position.x).step_by(step) {
            let columns = ColumnsKey {
                position: IVec2::new(x, z),
                level,
            };
            if let Some(part) = listed(columns) {
                read.push((columns, part));
            }
        }
    }
    read
}
