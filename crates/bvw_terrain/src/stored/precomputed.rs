//! In-memory terrain regions
//!
//! This module supplies stored columns directly from a `PrecomputedTerrain`
//! for games that construct a generator with `Terrain::precomputed`.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use bvw_terrain_core::precompute::{Object, PrecomputedTerrain};
use bvw_world_file::materials::MaterialEntry;
use bvw_world_file::part_index::ColumnsKey;
use bvw_world_file::precomputed_terrain::column_planes::ColumnPlanes;
use bvw_world_file::precomputed_terrain::{CueReading, PlaneLists};
use bvw_world_file::{Compression, ObjectHash};

use super::{DecodedRegion, Region, RegionColumns, RegionSupply, StoredSource, Supplied};
use crate::materials::{Binding, MaterialIndexes};
use crate::refusal::TerrainRefusal;
use crate::stored::StoredProblem;
use crate::terrain::{State, Terrain};
use crate::tiles::LruSlots;

/// The maximum number of decoded regions to keep.
///
/// Identical regions share a single entry, including regions that contain
/// only the fill. Memory use grows with the number of cells and retained
/// noise fields. The cache evicts the least recently used region first.
pub const REGION_CACHE_SIZE: usize = 256;

/// The decoded regions of a precomputed terrain, by their object's hash,
/// and what decoding one needs.
struct Decoding {
    region_edge: u32,
    lists: PlaneLists,
    cache: Mutex<LruSlots<ObjectHash, Option<Arc<DecodedRegion>>>>,
}

/// One distinct part of a precomputed terrain's columns, shared by every
/// region of columns that holds it.
struct Part {
    object: Object,
    decoding: Arc<Decoding>,
    /// Whether it failed to decode, so that its regions are failed.
    failed: AtomicBool,
}

impl RegionColumns for Part {
    fn columns(&self) -> Option<Arc<DecodedRegion>> {
        if self.failed.load(Ordering::Relaxed) {
            return None;
        }
        let slot = self
            .decoding
            .cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .slot(self.object.hash());
        let columns = slot.get_or_init(|| self.decode()).clone();
        if columns.is_none() {
            self.failed.store(true, Ordering::Relaxed);
        }
        columns
    }
}

impl Part {
    /// Inflates and decodes the part, on the calling thread.
    fn decode(&self) -> Option<Arc<DecodedRegion>> {
        #[cfg(test)]
        DECODED_HERE.with(|count| count.set(count.get() + 1));
        let decoding = &*self.decoding;
        let bytes = Compression::Deflate
            .decompress(self.object.bytes().to_vec(), usize::MAX)
            .ok()?;
        let planes =
            ColumnPlanes::decode(&bytes, decoding.region_edge, &decoding.lists).ok()?;
        DecodedRegion::of_planes(
            &planes,
            &decoding.lists.fields,
            &decoding.lists.cue_readings,
            &decoding.lists.value_maps,
        )
        .map(Arc::new)
    }
}

#[cfg(test)]
thread_local! {
    /// How many parts precomputed terrains have decoded on this thread,
    /// for the tests.
    static DECODED_HERE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Returns how many parts precomputed terrains have decoded on the calling
/// thread, for the tests.
#[cfg(test)]
pub(crate) fn decoded_here() -> usize {
    DECODED_HERE.with(std::cell::Cell::get)
}

/// A `PrecomputedTerrain` as a region supply: it holds every region, and
/// decodes each in the lookup that first needs it, so it never answers not
/// yet.
pub(crate) struct PrecomputedSupply {
    decoding: Arc<Decoding>,
    top_level: u8,
    /// Each listed region's part, in order of level, then z, then x.
    regions: Vec<(ColumnsKey, Arc<Part>)>,
}

impl PrecomputedSupply {
    /// Returns the supply of `result`'s regions, keeping at most `cache`
    /// decoded regions.
    pub fn new(result: &PrecomputedTerrain, cache: usize) -> Self {
        let decoding = Arc::new(Decoding {
            region_edge: result.region_edge(),
            lists: result.plane_lists().clone(),
            cache: Mutex::new(LruSlots::new(cache)),
        });
        let mut parts: BTreeMap<ObjectHash, Arc<Part>> = BTreeMap::new();
        let regions = result
            .columns()
            .iter()
            .map(|(key, object)| {
                let part = parts.entry(object.hash()).or_insert_with(|| {
                    Arc::new(Part {
                        object: object.clone(),
                        decoding: Arc::clone(&decoding),
                        failed: AtomicBool::new(false),
                    })
                });
                (*key, Arc::clone(part))
            })
            .collect();
        Self {
            decoding,
            top_level: result.top_level(),
            regions,
        }
    }

    /// Returns the supply with the region `key`'s part replaced by one
    /// holding `bytes`, for the tests.
    #[cfg(test)]
    pub fn with_part(mut self, key: ColumnsKey, bytes: Vec<u8>) -> Self {
        let place = self
            .regions
            .iter()
            .position(|(listed, _)| *listed == key)
            .expect("the region is listed");
        self.regions[place].1 = Arc::new(Part {
            object: Object::new(bytes.into()),
            decoding: Arc::clone(&self.decoding),
            failed: AtomicBool::new(false),
        });
        self
    }
}

impl RegionSupply for PrecomputedSupply {
    fn region_edge(&self) -> u32 {
        self.decoding.region_edge
    }

    fn top_level(&self) -> u8 {
        self.top_level
    }

    fn fields(&self) -> &[String] {
        &self.decoding.lists.fields
    }

    fn cue_readings(&self) -> &[CueReading] {
        &self.decoding.lists.cue_readings
    }

    fn value_maps(&self) -> &[String] {
        &self.decoding.lists.value_maps
    }

    fn region(&self, key: ColumnsKey) -> Supplied {
        let order = |key: &ColumnsKey| (key.level, key.position.y, key.position.x);
        match self
            .regions
            .binary_search_by_key(&order(&key), |(listed, _)| order(listed))
        {
            Ok(at) => {
                let part = &self.regions[at].1;
                match part.failed.load(Ordering::Relaxed) {
                    true => Supplied::Failed,
                    false => Supplied::Resident(Region::new(Arc::clone(part) as _)),
                }
            }
            Err(_) => Supplied::NotListed,
        }
    }
}

impl<I: Copy + Send + Sync + 'static> Terrain<I> {
    /// Returns a terrain over the precomputed terrain `result`: a generator
    /// of its own, which goes anywhere in a stack through `with_fallback`,
    /// and gives exactly the voxels that the same settings give over live
    /// columns.
    ///
    /// `bind` gives the game's material index of an entry of the material
    /// table `result` holds, as `WorldFileGenerator::new`'s binding does:
    /// it runs once for each material the settings name, now, never per
    /// voxel. Every ID the settings name is in the table, since the terrain
    /// precompute checked them, but `bind` may leave one unbound, and then
    /// the terrain is refused, naming it. It's also refused when its hint
    /// tables can't be allocated, saying how many bytes they need.
    ///
    /// Its regions of columns are decoded in the lookups that first need
    /// them, into a cache shared by every lookup that keeps the
    /// [`REGION_CACHE_SIZE`] regions used last, so it never answers
    /// `NotYet`. Its hint bounds are read into flat tables now.
    pub fn precomputed(
        result: PrecomputedTerrain,
        bind: impl Fn(&MaterialEntry) -> Option<I> + Send + Sync + 'static,
    ) -> Result<Self, Vec<TerrainRefusal>> {
        let bind: Binding<I> = Arc::new(bind);
        Self::precomputed_with(&result, &bind, REGION_CACHE_SIZE)
    }

    /// Returns a terrain over `result` as [`precomputed`](Self::precomputed)
    /// does, keeping at most `cache` decoded regions.
    pub(crate) fn precomputed_with(
        result: &PrecomputedTerrain,
        bind: &Binding<I>,
        cache: usize,
    ) -> Result<Self, Vec<TerrainRefusal>> {
        Self::stored(
            result,
            bind,
            Box::new(PrecomputedSupply::new(result, cache)),
        )
    }

    /// Returns a terrain over `result`'s settings, material table and hint
    /// bounds, with its regions of columns from `supply`.
    pub(crate) fn stored(
        result: &PrecomputedTerrain,
        bind: &Binding<I>,
        supply: Box<dyn RegionSupply>,
    ) -> Result<Self, Vec<TerrainRefusal>> {
        let settings = result.settings();
        let indexes = MaterialIndexes::bind(settings, result.materials(), bind)?;
        // A part the precompute wrote always decodes. Were it not to, every
        // key would be `Unknown`, which is never wrong, as it is where the
        // result holds no hint bounds.
        let bounds = result.decode_hint_bounds();
        debug_assert!(!matches!(bounds, Some(Err(_))), "{bounds:?}");
        let bounds = bounds.as_ref().and_then(|bounds| bounds.as_ref().ok());
        let source =
            StoredSource::new(settings, supply, bounds).map_err(
                |problem| match problem {
                    StoredProblem::Tables(too_large) => {
                        vec![TerrainRefusal::HintTables {
                            bytes: too_large.bytes,
                        }]
                    }
                    StoredProblem::MissingField(key) => unreachable!(
                        "a precomputed terrain keeps every noise field its settings' \
                     runtime half follows, {key} among them"
                    ),
                    StoredProblem::MissingCue(cue, reading) => unreachable!(
                        "a precomputed terrain keeps every cue reading its settings' \
                     runtime half follows, the {} of {cue} among them",
                        reading.name()
                    ),
                },
            )?;
        let (terrain, _) = Terrain::with_state(State::new(settings, &indexes, source));
        Ok(terrain)
    }
}
