//! Regions of columns on a loaded file
//!
//! This module holds [`ColumnsState`], what a revision knows of the
//! regions of columns of the `bvw:terrain-columns` section its kind owners
//! take, and [`ColumnsLink`], what the [`RegionsOfColumns`] handle of an
//! owner reads through.
//!
//! A revision has at most one such section, since a file with two
//! `bvw:terrain` sections is refused, and only the fresh precomputed columns
//! of the one terrain are handed to owners. Every owner that claims the kind
//! takes that one section, so the regions of columns are kept in the
//! revision, once for every world on the file.
//!
//! # Which regions are kept
//!
//! The keys come from the handles, never from the keys the file is asked
//! about: a key reads the regions of columns under its chunk column and the
//! 8 beside it, at its level or at the section's `top_level` for a coarser
//! key, as [`columns_read_by`] gives them. A decoded region of columns stays
//! while a key passed through any handle reads it, or while the reach passed
//! through any handle still reaches a key that reads it. A resident file
//! keeps every listed region of columns as stored instead, and decodes none.

use super::*;
use crate::custom_meshing::CHUNK_SIZE_I;
use crate::prelude::MAX_LOD_LEVEL;
use crate::world_file::columns::{
    columns_read_by, read_level, ColumnsDecoding, ColumnsSource, EncodedColumns,
    RegionOfColumns, RegionsOfColumns,
};
use crate::world_file::format::geometry;
use crate::world_file::format::part_index::ColumnsKey;
use crate::world_file::format::precomputed_terrain::column_planes::ColumnPlanes;
use crate::world_file::format::precomputed_terrain::{
    PlaneLists, COLUMNS_KIND, TOP_LEVEL_ATTRIBUTE,
};

/// Reads the `top_level` attribute of a `bvw:terrain-columns` section: an
/// integer from 0 to 15. It is `None` when the attribute is missing or of
/// another form, which makes the section unreadable, as a stale one.
pub(super) fn top_level_of(entry: &SectionEntry) -> Option<u8> {
    entry
        .attributes()
        .get(TOP_LEVEL_ATTRIBUTE)?
        .as_u64()
        .filter(|&level| level <= 15)
        .map(|level| level as u8)
}

/// What a revision knows of the regions of columns of the
/// `bvw:terrain-columns` section its owners take, once its part index is in.
pub(super) struct ColumnsState {
    /// The ID of the section.
    pub section: u64,
    /// What decoding its parts needs, from its entry in the revision.
    pub decoding: Arc<ColumnsDecoding>,
    pub top_level: u8,
    /// The listed regions of columns, with their parts.
    pub index: HashMap<ColumnsKey, ObjectRef>,
    /// The listed regions of columns, in the order of the part index.
    pub order: Vec<ColumnsKey>,
    /// The listed regions of columns of each object.
    pub keys: HashMap<ObjectRef, Vec<ColumnsKey>>,
    /// How many regions of columns the index lists at each level.
    pub per_level: HashMap<u8, usize>,
    /// The decoded regions of columns, by object reference, so identical ones
    /// share one.
    pub decoded: HashMap<ObjectRef, Arc<ColumnPlanes>>,
    /// In a resident file, the regions of columns as stored, by object reference.
    pub encoded: HashMap<ObjectRef, Arc<[u8]>>,
    /// The objects that failed for good, until a reload.
    pub failed: HashSet<ObjectRef>,
}

impl ColumnsState {
    /// Starts the state of `entry`, a `bvw:terrain-columns` section of
    /// `manifest`, whose part index lists `parts`. It is `None` when the
    /// section's attributes or compression don't read, which the judging of
    /// its owners rules out.
    pub fn new(
        manifest: &Manifest,
        entry: &SectionEntry,
        parts: &[SectionPart],
    ) -> Option<Self> {
        let decoding = ColumnsDecoding {
            region_edge: manifest.region_edge(),
            compression: Compression::named(entry.compression())?,
            lists: PlaneLists::read(entry).ok()?,
        };
        let mut state = Self {
            section: entry.id(),
            decoding: Arc::new(decoding),
            top_level: top_level_of(entry)?,
            index: HashMap::new(),
            order: Vec::new(),
            keys: HashMap::new(),
            per_level: HashMap::new(),
            decoded: HashMap::new(),
            encoded: HashMap::new(),
            failed: HashSet::new(),
        };
        for part in parts {
            let PartKey::Columns(key) = part.key else {
                continue;
            };
            state.index.insert(key, part.object);
            state.order.push(key);
            state.keys.entry(part.object).or_default().push(key);
            *state.per_level.entry(key.level).or_default() += 1;
        }
        Some(state)
    }

    /// Returns what the revision holds of the region of columns `key`.
    pub fn region(&self, key: ColumnsKey) -> RegionOfColumns {
        let Some(part) = self.index.get(&key) else {
            return RegionOfColumns::NotListed;
        };
        if let Some(planes) = self.decoded.get(part) {
            return RegionOfColumns::Resident(planes.clone());
        }
        if let Some(bytes) = self.encoded.get(part) {
            return RegionOfColumns::Encoded(EncodedColumns {
                bytes: bytes.clone(),
                decoding: self.decoding.clone(),
            });
        }
        if self.failed.contains(part) {
            return RegionOfColumns::Failed;
        }
        RegionOfColumns::NotYet
    }

    /// Returns whether `object` needs no further fetch because it arrived
    /// or failed for good.
    pub fn is_done(&self, object: ObjectRef) -> bool {
        self.decoded.contains_key(&object)
            || self.encoded.contains_key(&object)
            || self.failed.contains(&object)
    }

    /// Returns the listed regions of columns the chunk key `key` reads, each
    /// with its part.
    pub fn read_by(&self, key: ChunkKey) -> Vec<(ColumnsKey, ObjectRef)> {
        columns_read_by(
            key,
            self.decoding.region_edge,
            self.top_level,
            |columns| self.index.get(&columns).copied(),
            |level| {
                self.order
                    .iter()
                    .filter(|columns| columns.level == level)
                    .map(|columns| (*columns, self.index[columns]))
                    .collect()
            },
            |level| self.per_level.get(&level).copied().unwrap_or(0),
        )
    }

    /// Returns the region of columns a chunk at LOD level `level` reads the
    /// column `column` from.
    pub fn columns_at(&self, column: IVec2, level: u8) -> ColumnsKey {
        geometry::columns_at(
            column,
            read_level(level, self.top_level),
            self.decoding.region_edge,
        )
    }

    /// Returns whether `reach` still reaches a key that reads the region of
    /// columns `key`.
    ///
    /// A key that reads it is at most one chunk column away from it. Keys of
    /// its own level read it, and below `top_level` only those. At
    /// `top_level`, every coarser level the world plans reads it too, so
    /// the reach is asked about each, as for a region of voxels.
    pub fn reached(&self, key: ColumnsKey, reach: &StreamingReach) -> bool {
        let covered = delivery_columns_range(key, self.decoding.region_edge);
        let last = match key.level == self.top_level {
            true => reach.coarsest_level().min(MAX_LOD_LEVEL).max(key.level),
            false => key.level,
        };
        (key.level..=last).any(|level| {
            let border = IVec3::new(CHUNK_SIZE_I << level, 0, CHUNK_SIZE_I << level);
            let range = VoxelRange::new(covered.min - border, covered.max + border);
            reach.still_reaches(range, level)
        })
    }

    /// Takes over from `previous`, the state of the revision before, each
    /// region of columns that this one lists too: as stored always, and
    /// decoded when both decode alike.
    pub fn carry(&mut self, previous: &Self) {
        let alike = self.decoding == previous.decoding;
        for (object, planes) in &previous.decoded {
            if alike && self.keys.contains_key(object) {
                self.decoded
                    .entry(*object)
                    .or_insert_with(|| planes.clone());
            }
        }
        for (object, bytes) in &previous.encoded {
            if self.keys.contains_key(object) {
                self.encoded.entry(*object).or_insert_with(|| bytes.clone());
            }
        }
    }

    /// Returns the listed objects that aren't in or failed, each once, in the
    /// order of the part index, with the first region of columns listing
    /// each.
    pub fn missing(&self) -> Vec<(ColumnsKey, ObjectRef)> {
        let mut seen = HashSet::new();
        self.order
            .iter()
            .map(|key| (*key, self.index[key]))
            .filter(|(_, part)| !self.is_done(*part) && seen.insert(*part))
            .collect()
    }

    /// Builds the request that decodes the part `part` of the region of
    /// columns `key` on the IO pool, inside its fetch's slot.
    pub fn decoded_request(&self, key: ColumnsKey, part: ObjectRef) -> Request {
        let decoding = self.decoding.clone();
        let section = self.section;
        object_request(
            Piece::Columns(section, part),
            FailedObject::Part {
                section,
                key: PartKey::Columns(key),
                hash: part.hash,
            },
            part.part_path(),
            part,
            Compression::None,
            usize::MAX,
            move |stored| {
                let planes = decoding.decode(stored)?;
                Ok(Fetched::Columns(decoding, part, Arc::new(planes)))
            },
        )
    }

    /// Builds the request that fetches the part `part` of the region of
    /// columns `key` and keeps it as stored, for a resident file.
    pub fn encoded_request(&self, key: ColumnsKey, part: ObjectRef) -> Request {
        Request {
            piece: Piece::EncodedColumns(part),
            object: FailedObject::Part {
                section: self.section,
                key: PartKey::Columns(key),
                hash: part.hash,
            },
            relative: part.part_path(),
            process: Box::new(move |bytes| {
                part.verify(&bytes)?;
                Ok(Fetched::EncodedColumns(part, bytes.into()))
            }),
        }
    }
}

/// Returns the voxels the region of columns `key` covers, at every height.
fn delivery_columns_range(key: ColumnsKey, region_edge: u32) -> VoxelRange {
    super::super::delivery::columns_range(key, region_edge)
}

/// What a [`RegionsOfColumns`] handle reads through: the loaded file, and
/// the demand of the generator its owner is registered on, where its wanted
/// keys and reach go. It holds both weakly, so a handle a game keeps holds
/// no file or generator alive.
pub(super) struct ColumnsLink<I> {
    pub file: Weak<LoadedFile<I>>,
    pub demand: Weak<Mutex<Demand>>,
}

impl<I: Copy + Send + Sync + 'static> ColumnsLink<I> {
    /// Returns the handle of a generator whose demand is `demand`, on `file`.
    pub fn handle(
        file: &Arc<LoadedFile<I>>,
        demand: &Arc<Mutex<Demand>>,
    ) -> RegionsOfColumns {
        RegionsOfColumns(Arc::new(Self {
            file: Arc::downgrade(file),
            demand: Arc::downgrade(demand),
        }))
    }

    /// Runs `read` on the state of the revision the file answers from, or
    /// returns `None` when it has none or the file is gone.
    fn read<R>(&self, read: impl FnOnce(&ColumnsState) -> R) -> Option<R> {
        let file = self.file.upgrade()?;
        let revision = file.revision.read().unwrap();
        revision.columns.as_ref().map(read)
    }
}

impl<I: Copy + Send + Sync + 'static> ColumnsSource for ColumnsLink<I> {
    fn want(&self, wanted: &[ChunkKey]) {
        if let Some(demand) = self.demand.upgrade() {
            let mut demand = demand.lock().unwrap();
            demand.columns_wanted.clear();
            demand.columns_wanted.extend_from_slice(wanted);
        }
    }

    fn reach(&self, reach: &StreamingReach) {
        if let Some(demand) = self.demand.upgrade() {
            demand.lock().unwrap().columns_reach = Some(reach.clone());
        }
    }

    fn region(&self, key: ColumnsKey) -> RegionOfColumns {
        match self.file.upgrade() {
            Some(_) => self
                .read(|columns| columns.region(key))
                .unwrap_or(RegionOfColumns::NotListed),
            None => RegionOfColumns::NotYet,
        }
    }

    fn columns_at(&self, column: IVec2, level: u8) -> Option<ColumnsKey> {
        self.read(|columns| columns.columns_at(column, level))
    }

    fn top_level(&self) -> Option<u8> {
        self.read(|columns| columns.top_level)
    }

    fn region_edge(&self) -> Option<u32> {
        self.read(|columns| columns.decoding.region_edge)
    }
}

/// Returns the handle of `generator` for the owner `owner`, when the owner
/// claims `bvw:terrain-columns`.
pub(super) fn handle_for<I>(
    generator: &OnFile<I>,
    owner: &KindOwner<I>,
) -> Option<RegionsOfColumns> {
    owner
        .kinds()
        .iter()
        .any(|kind| kind == COLUMNS_KIND)
        .then(|| generator.columns.clone())
}

/// Takes the part index `parts` of section `section` into `revision`, when it
/// is the `bvw:terrain-columns` section its owners take, keeping what an
/// earlier read of the same index decoded.
pub(super) fn take_columns_index<I>(
    revision: &mut Revision<I>,
    section: u64,
    parts: &[SectionPart],
) {
    let Some(manifest) = &revision.manifest else {
        return;
    };
    let Some(entry) = section_of(manifest, section) else {
        return;
    };
    if entry.kind() != COLUMNS_KIND || !revision.owned.takes(section) {
        return;
    }
    if revision
        .columns
        .as_ref()
        .is_some_and(|columns| columns.section == section)
    {
        return;
    }
    revision.columns = ColumnsState::new(manifest, entry, parts);
}
