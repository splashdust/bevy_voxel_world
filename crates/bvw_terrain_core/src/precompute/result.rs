//! Precomputed parts
//!
//! This module collects the results of a run as encoded parts of the terrain
//! columns and hint bounds sections.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use bvw_world_file::materials::MaterialTable;
use bvw_world_file::part_index::ColumnsKey;
use bvw_world_file::precomputed_terrain::column_planes::ColumnPlanes;
use bvw_world_file::precomputed_terrain::hint_bounds::HintBounds;
use bvw_world_file::precomputed_terrain::{
    CUE_READINGS_ATTRIBUTE, FIELDS_ATTRIBUTE, MADE_BY_ATTRIBUTE, PLANES_ATTRIBUTE,
    PlaneLists, PlanesError, TOP_LEVEL_ATTRIBUTE, VALUE_MAPS_ATTRIBUTE,
};
use bvw_world_file::{Compression, InflateError, ObjectHash};
use serde_json::{Map, Value};

use super::inputs::InputsHash;
use super::pass::KeptResult;
use super::{Input, Stage};
use crate::column::Clamped;
use crate::settings::TerrainSettings;

/// An object of a world file, as a part is stored: its bytes compressed,
/// their hash as the format hashes objects, and their size.
#[derive(Clone, PartialEq, Eq)]
pub struct Object {
    bytes: Arc<[u8]>,
    hash: ObjectHash,
}

impl Object {
    /// Returns the object of the stored `bytes`.
    pub fn new(bytes: Arc<[u8]>) -> Self {
        let hash = ObjectHash::of(&bytes);
        Self { bytes, hash }
    }

    /// Returns its bytes, as stored, compressed.
    pub fn bytes(&self) -> &Arc<[u8]> {
        &self.bytes
    }

    /// Returns the hash of its bytes, which names it.
    pub fn hash(&self) -> ObjectHash {
        self.hash
    }

    /// Returns how many bytes it is, as stored.
    pub fn size(&self) -> u64 {
        self.bytes.len() as u64
    }
}

impl fmt::Debug for Object {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Object")
            .field("hash", &self.hash)
            .field("size", &self.size())
            .finish()
    }
}

/// The terrain precompute's result: a `bvw:terrain-columns` section's parts,
/// a part per region of columns at each LOD level that meets the terrain
/// rectangle, and a `bvw:terrain-hint-bounds` section's one part, each an
/// [`Object`] compressed with `deflate`, beside both sections' attributes,
/// the passes' kept results, and the settings and material table they were
/// made from.
///
/// Identical parts, such as the many regions that hold only the fill, are
/// kept once, their bytes shared.
///
/// # As a previous result
///
/// It records the hash of what each part read, its inputs, beside the
/// part: of what every column reads, of what each region of columns reads
/// beyond it, and of what the hint bounds read, and each kept result holds
/// its pass's. A run given it as its previous result compares them with its
/// own inputs and works out again only what differs. One put together from
/// a world file's stored parts, by [`from_stored`](Self::from_stored), may
/// lack its columns or its hint bounds, and a run's
/// [result so far](super::Run::result_so_far) may lack both.
#[derive(Clone, Debug)]
pub struct PrecomputedTerrain {
    pub(super) settings: TerrainSettings,
    pub(super) materials: MaterialTable,
    pub(super) region_edge: u32,
    /// The parts, by level, then by z and x, none when it has no columns.
    pub(super) columns: Vec<(ColumnsKey, Object)>,
    /// Beside each part, the hash of what its region read beyond what every
    /// column reads, or none where it isn't known.
    pub(super) region_inputs: Vec<Option<InputsHash>>,
    /// Beside each part, the kept values clamped in its cells within the
    /// rectangle, as the run that worked it out counted them.
    pub(super) region_clamped: Vec<Clamped>,
    /// The hash of what every column read, or none where it isn't known.
    pub(super) columns_inputs: Option<InputsHash>,
    /// The version of `bvw_terrain` that made the columns.
    pub(super) columns_made_by: String,
    pub(super) lists: PlaneLists,
    pub(super) top_level: u8,
    pub(super) hint_bounds: Option<Object>,
    pub(super) bounds_planes: Vec<String>,
    pub(super) hint_bounds_inputs: Option<InputsHash>,
    pub(super) hint_bounds_made_by: String,
    pub(super) kept_results: Vec<KeptResult>,
    pub(super) stored_water: Option<super::RiversResult>,
    pub(super) stored_paint: Option<InputsHash>,
    pub(super) stage_times: Vec<(Stage, StageTime)>,
    pub(super) worked_out: Vec<u64>,
    pub(super) work: Work,
}

/// How long a stage took in the run that last worked it out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageTime {
    /// The time it took. On `wasm32-unknown-unknown`, which has no clock,
    /// it's 0.
    pub time: Duration,
    /// Whether that run worked out the whole stage: for the precomputed
    /// columns' stage, every region of columns.
    pub whole: bool,
}

/// What the run that gave a result worked out, rather than took from its
/// previous result.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Work {
    /// How many passes over the whole world it ran.
    pub passes: usize,
    /// How many regions of columns it worked out, at every level.
    pub regions: usize,
    /// How many level-0 regions of columns it decoded to work out the hint
    /// bounds again.
    pub decoded: usize,
    /// Whether it worked out the hint bounds.
    pub hint_bounds: bool,
}

impl Work {
    /// Returns whether it worked out nothing.
    pub fn is_none(&self) -> bool {
        *self == Self::default()
    }
}

impl PrecomputedTerrain {
    /// Returns a terrain of `input`'s settings that holds nothing: no
    /// columns, no hint bounds and no kept results.
    pub(super) fn nothing(input: &Input) -> Self {
        Self {
            settings: input.settings.clone(),
            materials: input.materials.clone(),
            region_edge: input.region_edge,
            columns: Vec::new(),
            region_inputs: Vec::new(),
            region_clamped: Vec::new(),
            columns_inputs: None,
            columns_made_by: crate::MADE_BY.to_owned(),
            lists: PlaneLists::default(),
            top_level: super::TOP_LEVEL,
            hint_bounds: None,
            bounds_planes: Vec::new(),
            hint_bounds_inputs: None,
            hint_bounds_made_by: crate::MADE_BY.to_owned(),
            kept_results: Vec::new(),
            stored_water: None,
            stored_paint: None,
            stage_times: Vec::new(),
            worked_out: vec![0; usize::from(super::TOP_LEVEL) + 1],
            work: Work::default(),
        }
    }

    /// Returns the settings it was made from: those of the run that gave
    /// it, every part of which read them, or those it was put together
    /// with.
    pub fn settings(&self) -> &TerrainSettings {
        &self.settings
    }

    /// Returns the material table it was made from.
    pub fn materials(&self) -> &MaterialTable {
        &self.materials
    }

    /// Returns the width of a level-0 region of columns, in voxels.
    pub fn region_edge(&self) -> u32 {
        self.region_edge
    }

    /// Returns whether it holds the precomputed columns. A run's finished
    /// result always does.
    pub fn has_columns(&self) -> bool {
        !self.columns.is_empty()
    }

    /// Returns the part of each region of columns, by its key, in order of
    /// level, then along z, then along x: none when it has no columns.
    pub fn columns(&self) -> &[(ColumnsKey, Object)] {
        &self.columns
    }

    /// Returns where the part of the region of columns `key` is listed.
    pub(super) fn place_of(&self, key: ColumnsKey) -> Option<usize> {
        let order = |key: &ColumnsKey| (key.level, key.position.y, key.position.x);
        self.columns
            .binary_search_by_key(&order(&key), |(listed, _)| order(listed))
            .ok()
    }

    /// Returns the part of the region of columns `key`, or none where the
    /// region doesn't meet the rectangle, lies above the top level, or it
    /// has no columns.
    pub fn region(&self, key: ColumnsKey) -> Option<&Object> {
        self.place_of(key).map(|at| &self.columns[at].1)
    }

    /// Returns the hash of what every column read, or none where it has no
    /// columns or they were put together from parts whose inputs aren't
    /// known.
    pub fn columns_inputs(&self) -> Option<InputsHash> {
        self.columns_inputs
    }

    /// Returns the hash of what the region of columns `key` read beyond
    /// what every column read, or none where it isn't listed or isn't
    /// known.
    pub fn region_inputs(&self, key: ColumnsKey) -> Option<InputsHash> {
        self.place_of(key).and_then(|at| self.region_inputs[at])
    }

    /// Returns every distinct part of the columns once, by its hash.
    pub fn objects(&self) -> BTreeMap<ObjectHash, &Object> {
        self.columns
            .iter()
            .map(|(_, object)| (object.hash(), object))
            .collect()
    }

    /// Returns the hint bounds' part, or none where it has none.
    pub fn hint_bounds(&self) -> Option<&Object> {
        self.hint_bounds.as_ref()
    }

    /// Returns the hash of what the hint bounds read, or none where it has
    /// none or their inputs aren't known.
    pub fn hint_bounds_inputs(&self) -> Option<InputsHash> {
        self.hint_bounds_inputs
    }

    /// Returns the passes' kept results, in stage order: none until stream
    /// power and the rivers and lakes pass are built.
    pub fn kept_results(&self) -> &[KeptResult] {
        &self.kept_results
    }

    /// The finished water held by the result, where its water planes are available.
    pub fn rivers_and_lakes(&self) -> Option<super::RiversResult> {
        self.kept_result(super::RIVERS_AND_LAKES)
            .and_then(KeptResult::rivers_and_lakes)
            .or_else(|| self.stored_water.clone())
    }

    /// Whether a stored snapshot with no reusable water pass represents
    /// these exact inputs. The editor can show the stored columns while
    /// the precompute still needs to reconstruct the missing pass.
    pub fn stored_water_matches(
        &self,
        settings: &TerrainSettings,
        materials: &MaterialTable,
        maps: &crate::cue_map::PaintedMaps,
    ) -> bool {
        self.stored_water.is_some() && self.stored_inputs_match(settings, materials, maps)
    }

    /// Returns whether a stored snapshot that cannot rebuild its region
    /// hashes still matches its original settings, material table and
    /// painted maps.
    pub fn stored_inputs_match(
        &self,
        settings: &TerrainSettings,
        materials: &MaterialTable,
        maps: &crate::cue_map::PaintedMaps,
    ) -> bool {
        self.stored_paint.is_some_and(|paint| {
            self.settings == *settings
                && self.materials == *materials
                && paint == super::inputs::stored_paint(settings, maps)
        })
    }

    /// Returns bounds on what the rivers and lakes pass left over the
    /// columns from `least` to `most`, both included, clipped to the
    /// rectangle, from its min/max pyramid: none where the box holds none
    /// of the rectangle's columns, or this result has no pyramid.
    pub fn water_bounds(
        &self,
        least: [i64; 2],
        most: [i64; 2],
    ) -> Option<crate::rivers::Bounds> {
        self.rivers_and_lakes()?.bounds(least, most)
    }

    /// Returns the kept result named `name`.
    pub fn kept_result(&self, name: &str) -> Option<&KeptResult> {
        self.kept_results.iter().find(|kept| kept.name == name)
    }

    /// Returns each stage's time in the run that last worked it out, in
    /// stage order, for the stages that have one: none for parts put
    /// together from stored ones.
    pub fn stage_times(&self) -> &[(Stage, StageTime)] {
        &self.stage_times
    }

    /// Returns what the run that gave it worked out, rather than took from
    /// its previous result: nothing for one put together from stored parts.
    pub fn work(&self) -> Work {
        self.work
    }

    /// Returns the planes the columns' parts hold, as the columns'
    /// `planes`, `fields`, `cue_readings` and `value_maps` attributes list
    /// them.
    pub fn plane_lists(&self) -> &PlaneLists {
        &self.lists
    }

    /// Returns the planes the hint bounds' part holds, as their `planes`
    /// attribute lists them.
    pub fn hint_bounds_planes(&self) -> &[String] {
        &self.bounds_planes
    }

    /// Returns the highest LOD level the columns keep: 15.
    pub fn top_level(&self) -> u8 {
        self.top_level
    }

    /// Returns the version of `bvw_terrain` that made it: that of its
    /// columns, or where it has none, its hint bounds', or where it has
    /// neither, its first kept result's. A run's result was made by
    /// [`MADE_BY`](crate::MADE_BY).
    pub fn made_by(&self) -> &str {
        if self.has_columns() {
            &self.columns_made_by
        } else if self.hint_bounds.is_some() {
            &self.hint_bounds_made_by
        } else {
            self.kept_results
                .first()
                .map_or(crate::MADE_BY, |kept| kept.made_by.as_str())
        }
    }

    /// Returns whether this release made every part it holds, so a run
    /// may take it as a previous result.
    pub fn made_by_this_release(&self) -> bool {
        let this = |made_by: &str| made_by == crate::MADE_BY;
        (!self.has_columns() || this(&self.columns_made_by))
            && (self.hint_bounds.is_none() || this(&self.hint_bounds_made_by))
            && self.kept_results.iter().all(|kept| this(&kept.made_by))
    }

    /// Returns how many of the kept values of the rectangle's columns, each
    /// counted once, didn't fit an `i32` of their steps or were NaN, by
    /// kind, as the runs that worked its level-0 regions out counted them:
    /// none for regions put together from stored parts.
    pub fn clamped(&self) -> Clamped {
        let mut clamped = Clamped::default();
        for ((key, _), counted) in self.columns.iter().zip(&self.region_clamped) {
            if key.level == 0 {
                clamped.add(*counted);
            }
        }
        clamped
    }

    /// Returns how many columns the run that gave it worked out at each LOD
    /// level from 0 to the top level: the cells within the rectangle, as
    /// [`columns_per_level`](super::columns_per_level) counts them, of the
    /// regions it worked out rather than took from its previous result.
    pub fn columns_worked_out(&self) -> &[u64] {
        &self.worked_out
    }

    /// Returns the attributes of the `bvw:terrain-columns` section's entry:
    /// `planes`, `fields`, `cue_readings`, `value_maps`, `top_level` and
    /// `made_by`, or none where it has no columns.
    pub fn columns_attributes(&self) -> Option<Map<String, Value>> {
        if !self.has_columns() {
            return None;
        }
        let strings = |items: &[String]| {
            Value::Array(items.iter().cloned().map(Value::String).collect())
        };
        let mut attributes = Map::new();
        attributes.insert(PLANES_ATTRIBUTE.into(), strings(&self.lists.planes));
        attributes.insert(FIELDS_ATTRIBUTE.into(), strings(&self.lists.fields));
        let cue_readings = self
            .lists
            .cue_readings
            .iter()
            .map(|reading| {
                let mut item = Map::new();
                item.insert("cue".into(), reading.cue.clone().into());
                item.insert("reading".into(), reading.reading.clone().into());
                Value::Object(item)
            })
            .collect();
        attributes.insert(CUE_READINGS_ATTRIBUTE.into(), Value::Array(cue_readings));
        attributes.insert(VALUE_MAPS_ATTRIBUTE.into(), strings(&self.lists.value_maps));
        attributes.insert(TOP_LEVEL_ATTRIBUTE.into(), self.top_level.into());
        attributes.insert(
            MADE_BY_ATTRIBUTE.into(),
            self.columns_made_by.clone().into(),
        );
        Some(attributes)
    }

    /// Returns the attributes of the `bvw:terrain-hint-bounds` section's
    /// entry: `planes` and `made_by`, or none where it has no hint bounds.
    pub fn hint_bounds_attributes(&self) -> Option<Map<String, Value>> {
        self.hint_bounds.as_ref()?;
        let planes = self
            .bounds_planes
            .iter()
            .cloned()
            .map(Value::String)
            .collect();
        let mut attributes = Map::new();
        attributes.insert(PLANES_ATTRIBUTE.into(), Value::Array(planes));
        attributes.insert(
            MADE_BY_ATTRIBUTE.into(),
            self.hint_bounds_made_by.clone().into(),
        );
        Some(attributes)
    }

    /// Decodes the region of columns `key` into its planes of integers,
    /// through `bvw_world_file`'s decoder, on the thread that asks. Each
    /// integer is a whole number of its value's step, which
    /// [`fixed::value`](crate::column::fixed::value) turns into an `f64`
    /// exactly. Gives none where the region isn't listed.
    pub fn decode(
        &self,
        key: ColumnsKey,
    ) -> Option<Result<ColumnPlanes, RegionDecodeError>> {
        let object = self.region(key)?;
        Some(decode_part(object, |bytes| {
            ColumnPlanes::decode(bytes, self.region_edge, &self.lists)
        }))
    }

    /// Decodes the hint bounds' part, through `bvw_world_file`'s decoder,
    /// or gives none where it has none.
    pub fn decode_hint_bounds(&self) -> Option<Result<HintBounds, RegionDecodeError>> {
        let object = self.hint_bounds.as_ref()?;
        Some(decode_part(object, |bytes| {
            HintBounds::decode(bytes, &self.bounds_planes)
        }))
    }
}

/// Inflates `object` and decodes it with `decode`.
fn decode_part<T>(
    object: &Object,
    decode: impl FnOnce(&[u8]) -> Result<T, PlanesError>,
) -> Result<T, RegionDecodeError> {
    let bytes = Compression::Deflate
        .decompress(object.bytes().to_vec(), usize::MAX)
        .map_err(RegionDecodeError::Inflate)?;
    decode(&bytes).map_err(RegionDecodeError::Planes)
}

/// Why a part of a [`PrecomputedTerrain`] doesn't decode, which a part the
/// precompute wrote always does.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegionDecodeError {
    /// It doesn't inflate.
    Inflate(InflateError),
    /// Its planes don't decode.
    Planes(PlanesError),
}

impl fmt::Display for RegionDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Inflate(error) => error.fmt(f),
            Self::Planes(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for RegionDecodeError {}
