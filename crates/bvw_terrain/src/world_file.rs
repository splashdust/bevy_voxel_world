//! Terrain in a world file
//!
//! This module connects `Terrain::new` to the world file loader. The kind
//! owner checks the entries for `bvw:terrain`, `bvw:terrain-hint-bounds` and
//! `bvw:terrain-columns`. It validates the two unkeyed parts against the
//! bound material table and installs a generator that reads resident regions
//! through the owner handle.
//!
//! A reload swaps the hint tables and terrain state in the same frame. If the
//! settings in [`RuntimeReads`] differ, the owner invalidates the whole
//! terrain. Otherwise the loader invalidates only the footprints of changed
//! regions.

use std::sync::{Arc, Mutex, PoisonError, Weak};

use bevy_voxel_world::prelude::{ChunkKey, StreamingReach, VoxelRange};
use bevy_voxel_world::world_file::{
    BoundMaterials, KindOwner, OwnedSection, OwnedSections, RegionOfColumns,
    RegionsOfColumns, WorldFileSection,
};
use bvw_terrain_core::column::{kept_cue_readings, kept_fields, kept_value_maps};
use bvw_terrain_core::settings::{
    CaveCarver, Fill, MaterialRule, Rectangle, SoilLayer, TerrainSeed,
};
use bvw_terrain_core::{AlgorithmVersion, TerrainSettings};
use bvw_world_file::TERRAIN_KIND;
use bvw_world_file::materials::MaterialTable;
use bvw_world_file::part_index::ColumnsKey;
use bvw_world_file::precomputed_terrain::column_planes::{BuiltInPlane, ColumnPlanes};
use bvw_world_file::precomputed_terrain::hint_bounds::HintBounds as StoredBounds;
use bvw_world_file::precomputed_terrain::{
    COLUMNS_KIND, CUE_READINGS_ATTRIBUTE, CueReading, FIELDS_ATTRIBUTE, HINT_BOUNDS_KIND,
    PLANES_ATTRIBUTE, VALUE_MAPS_ATTRIBUTE,
};
use serde_json::{Map, Value};

use crate::hints::HintTables;
use crate::materials::MaterialIndexes;
use crate::stored::{
    DecodedRegion, Region, RegionColumns, RegionSupply, StoredSource, Supplied,
    rectangle_of,
};
use crate::terrain::{Shared, State, Terrain};
use crate::tiles::LruSlots;

/// How many regions of columns a terrain read from a world file keeps
/// decoded, at most, as a precomputed terrain does.
const DECODED_REGIONS: usize = 256;

/// The built-in planes the stored columns read: columns lacking one are
/// stale for this release.
const NEEDED_PLANES: [BuiltInPlane; 8] = [
    BuiltInPlane::Surface,
    BuiltInPlane::Slope,
    BuiltInPlane::DistanceToWater,
    BuiltInPlane::WaterKind,
    BuiltInPlane::WaterLevel,
    BuiltInPlane::Flow,
    BuiltInPlane::CaveShieldFrom,
    BuiltInPlane::CaveShieldTo,
];

impl<I: Copy + Send + Sync + 'static> Terrain<I> {
    /// Returns a terrain with no settings yet, which reads them from a world
    /// file through its kind owner, [`owner`](Self::owner). A game writes
    /// the stack in two steps: it registers the owner on the
    /// `WorldFileGenerator` of the file that holds the terrain's sections,
    /// and places the terrain anywhere in the stack with `with_fallback`:
    ///
    /// ```no_run
    /// # use bevy_voxel_world::prelude::*;
    /// # use bevy_voxel_world::world_file::WorldFileGenerator;
    /// # use bvw_terrain::Terrain;
    /// let terrain = Terrain::new();
    /// let generator = WorldFileGenerator::new("levels/island.bvw", |material| {
    ///     u8::try_from(material.id()).ok()
    /// })
    /// .with_owner(terrain.owner())
    /// .with_fallback(terrain);
    /// ```
    ///
    /// Until its owner installs the file's terrain, it answers every key
    /// `NotYet` and hints `Unknown`. Where the file has no `bvw:terrain`
    /// section, it answers and hints `Unset` everywhere once the file is
    /// ready, so the generators beneath it show.
    #[expect(
        clippy::new_without_default,
        reason = "a terrain without settings is one of a world file, not a default"
    )]
    pub fn new() -> Self {
        let shared = Arc::new(Shared::waiting());
        Self::with_shared(shared)
    }
}

impl<I: Copy + PartialEq + Send + Sync + 'static> Terrain<I> {
    /// Returns the terrain's kind owner, which reads its sections from a
    /// world file: every call gives the one owner, which belongs to the one
    /// generator it's registered on with `WorldFileGenerator::with_owner`.
    ///
    /// It claims `bvw:terrain` and `bvw:terrain-hint-bounds`, and
    /// `bvw:terrain-columns` through its handle to the regions of columns,
    /// and nothing of the painted maps, which a game skips. Its install
    /// replaces whatever the terrain answers from, so it's for a terrain
    /// made by [`new`](Self::new).
    ///
    /// At a reload it installs the new revision inside the swap, its hint
    /// bounds going into the flat tables in that frame. Where what the
    /// terrain reads of the settings changed, or the material indexes they
    /// map to, it invalidates everything, which resets light. Otherwise it
    /// invalidates nothing itself, as after a rename or a change to the
    /// stack: the world file invalidates the footprint of each region of
    /// columns that changed, at every height. A reload that adds or removes
    /// the `bvw:terrain` section invalidates everything.
    pub fn owner(&self) -> KindOwner<I> {
        self.owner_cell()
            .get_or_init(|| {
                KindOwner::new(TerrainOwner {
                    shared: Arc::downgrade(self.shared_state()),
                    columns_fields: Mutex::default(),
                    installed: Mutex::default(),
                })
            })
            .clone()
    }
}

/// A terrain's kind owner.
struct TerrainOwner<I> {
    /// What the terrain shares, which installing replaces.
    shared: Weak<Shared<I>>,
    /// The `fields` and `value_maps` attributes of the
    /// `bvw:terrain-columns` entry judged last, which checking the settings
    /// compares with the noise fields and value maps they follow.
    columns_fields: Mutex<Option<Kept>>,
    /// What the terrain read of the settings it installed last, none where
    /// it installed a file with no terrain or hasn't installed.
    installed: Mutex<Option<RuntimeReads<I>>>,
}

/// The noise fields and the value maps a section of precomputed columns
/// keeps, as its `fields` and `value_maps` attributes list them, in their
/// planes' order.
#[derive(Clone)]
struct Kept {
    fields: Vec<String>,
    cue_readings: Vec<CueReading>,
    value_maps: Vec<String>,
}

impl Kept {
    /// Returns what the section whose attributes are `attributes` keeps.
    fn of(attributes: &Map<String, Value>) -> Self {
        Self {
            fields: strings(attributes, FIELDS_ATTRIBUTE),
            cue_readings: attributes
                .get(CUE_READINGS_ATTRIBUTE)
                .and_then(Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .filter_map(|item| {
                            let item = item.as_object()?;
                            Some(CueReading {
                                cue: item.get("cue")?.as_str()?.to_owned(),
                                reading: item.get("reading")?.as_str()?.to_owned(),
                            })
                        })
                        .collect()
                })
                .unwrap_or_default(),
            value_maps: strings(attributes, VALUE_MAPS_ATTRIBUTE),
        }
    }
}

/// What the runtime half reads of a terrain's settings, beside the
/// precomputed columns, with the game's indexes of the materials they name:
/// what a reload compares, so that it invalidates everything only where
/// one of them changed.
///
/// Names are left out, so a rename invalidates nothing. Everything else of
/// the soil layers, the material rules and the cave carvers is compared,
/// disabled ones included.
#[derive(Debug, PartialEq)]
struct RuntimeReads<I> {
    soil_layers: Vec<SoilLayer>,
    material_rules: Vec<MaterialRule>,
    cave_carvers: Vec<CaveCarver>,
    base_material: u32,
    water_material: u32,
    water_enabled: bool,
    seed: TerrainSeed,
    sea_level: f64,
    rectangle: Rectangle,
    fill: Fill,
    fill_height: f64,
    indexes: MaterialIndexes<I>,
}

impl<I> RuntimeReads<I> {
    /// Returns what the runtime half reads of `settings`, whose materials
    /// map to the game's `indexes`.
    fn of(settings: &TerrainSettings, indexes: MaterialIndexes<I>) -> Self {
        let mut soil_layers = settings.soil_layers.clone();
        soil_layers.iter_mut().for_each(|layer| layer.name.clear());
        let mut material_rules = settings.material_rules.clone();
        material_rules.iter_mut().for_each(|rule| rule.name.clear());
        let mut cave_carvers = settings.cave_carvers.clone();
        cave_carvers
            .iter_mut()
            .for_each(|carver| carver.name.clear());
        Self {
            soil_layers,
            material_rules,
            cave_carvers,
            base_material: settings.base_material,
            water_material: settings.water.material,
            water_enabled: settings.water.enabled,
            seed: settings.seed,
            sea_level: settings.sea_level,
            rectangle: settings.rectangle.clone(),
            fill: settings.fill,
            fill_height: settings.fill_height,
            indexes,
        }
    }
}

/// What the terrain's owner makes of an unkeyed part.
enum Checked {
    /// The settings of a `bvw:terrain` section, with the hint tables over
    /// their rectangle, made as they're checked, since making them can fail
    /// and refuse the file.
    Settings {
        settings: Box<TerrainSettings>,
        /// Taken by the install that first uses them.
        tables: Mutex<Option<HintTables>>,
    },
    /// The hint bounds of a `bvw:terrain-hint-bounds` section.
    HintBounds(StoredBounds),
}

impl<I: Copy + PartialEq + Send + Sync + 'static> OwnedSections<I> for TerrainOwner<I> {
    type Checked = Checked;

    fn kinds(&self) -> Vec<String> {
        [TERRAIN_KIND, HINT_BOUNDS_KIND, COLUMNS_KIND]
            .map(str::to_owned)
            .to_vec()
    }

    fn judge(&self, section: &WorldFileSection) -> Result<(), String> {
        match section.kind() {
            TERRAIN_KIND => {
                version_of(section)?;
                Ok(())
            }
            COLUMNS_KIND => {
                let attributes = section.attributes();
                let planes = strings(attributes, PLANES_ATTRIBUTE);
                if let Some(missing) = NEEDED_PLANES
                    .iter()
                    .find(|plane| !planes.iter().any(|name| name == plane.name()))
                {
                    return Err(format!(
                        "the columns lack the plane {missing}, which this release reads"
                    ));
                }
                *lock(&self.columns_fields) = Some(Kept::of(attributes));
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn check(
        &self,
        part: &[u8],
        section: &WorldFileSection,
        materials: &BoundMaterials<I>,
    ) -> Result<Checked, Vec<String>> {
        match section.kind() {
            TERRAIN_KIND => self.check_settings(part, section, materials),
            HINT_BOUNDS_KIND => {
                let planes = strings(section.attributes(), PLANES_ATTRIBUTE);
                StoredBounds::decode(part, &planes)
                    .map(Checked::HintBounds)
                    .map_err(|error| {
                        vec![format!("the terrain's hint bounds don't decode: {error}")]
                    })
            }
            kind => Err(vec![format!("the terrain's owner reads no part of {kind}")]),
        }
    }

    fn install(
        &self,
        sections: Vec<OwnedSection<Checked>>,
        materials: &BoundMaterials<I>,
    ) -> Vec<VoxelRange> {
        let Some(shared) = self.shared.upgrade() else {
            return Vec::new();
        };
        let (state, reads) = match terrain_of(&sections) {
            // A file with no terrain gives an empty terrain.
            None => (None, None),
            Some(parts) => match parts.state(materials) {
                Some((state, reads)) => (Some(state), Some(reads)),
                // What the file refuses for never reaches an install, so
                // the terrain keeps what it answers from.
                None => return Vec::new(),
            },
        };
        let mut installed = lock(&self.installed);
        let changed = *installed != reads;
        *installed = reads;
        // The new state holds the new hint tables, swapped in with it.
        // Before the first install the terrain answered no key, so nothing
        // is invalidated then.
        match shared.answer_from(state) && changed {
            true => vec![VoxelRange::EVERYTHING],
            false => Vec::new(),
        }
    }
}

impl<I: Copy> TerrainOwner<I> {
    /// Checks the settings of a `bvw:terrain` section with the one checker,
    /// against the bound material table, then the noise fields its columns
    /// keep, then makes its hint tables.
    fn check_settings(
        &self,
        part: &[u8],
        section: &WorldFileSection,
        materials: &BoundMaterials<I>,
    ) -> Result<Checked, Vec<String>> {
        let version = version_of(section).map_err(|reason| vec![reason])?;
        // Every entry of a bound table is bound: one the binding leaves
        // unbound refuses the file before any check.
        let mut table = MaterialTable::default();
        for (entry, _) in materials.iter() {
            let _ = table.insert(entry.clone());
        }
        let settings =
            TerrainSettings::parse(part, version, Some(&table)).map_err(|problems| {
                problems
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<String>>()
            })?;
        if let Some(kept) = &*lock(&self.columns_fields) {
            let missing = |followed: Vec<uuid::Uuid>, held: &[String]| {
                followed
                    .into_iter()
                    .map(|key| key.to_string())
                    .filter(|key| !held.contains(key))
                    .collect::<Vec<String>>()
            };
            let lacking_cues: Vec<String> = kept_cue_readings(&settings)
                .into_iter()
                .filter(|(cue, reading)| {
                    !kept.cue_readings.iter().any(|held| {
                        held.cue == cue.to_string() && held.reading == reading.name()
                    })
                })
                .map(|(cue, reading)| format!("{cue} {}", reading.name()))
                .collect();
            let lacking = [
                ("noise field", missing(kept_fields(&settings), &kept.fields)),
                ("cue reading", lacking_cues),
                (
                    "value map",
                    missing(kept_value_maps(&settings), &kept.value_maps),
                ),
            ];
            if let Some((what, keys)) = lacking.iter().find(|(_, keys)| !keys.is_empty())
            {
                return Err(vec![format!(
                    "the terrain's precomputed columns are stale: they keep no {what} \
                     {}, which the settings follow: open the file in the editor to \
                     precompute them",
                    keys.join(", ")
                )]);
            }
        }
        let [from, to] = rectangle_of(&settings);
        let tables = HintTables::new(from, to)
            .map_err(|too_large| vec![tables_too_large(too_large.bytes)])?;
        Ok(Checked::Settings {
            settings: Box::new(settings),
            tables: Mutex::new(Some(tables)),
        })
    }
}

/// Returns the sentence for hint tables that need `bytes` and couldn't be
/// made, as in "the terrain's hint tables need 63.0 GB, more than this
/// machine can give".
pub(crate) fn tables_too_large(bytes: u64) -> String {
    const GB: u64 = 1_000_000_000;
    const MB: u64 = 1_000_000;
    let size = match bytes {
        bytes if bytes >= GB => {
            let tenths = (bytes + GB / 20) / (GB / 10);
            format!("{}.{} GB", tenths / 10, tenths % 10)
        }
        bytes if bytes >= MB => {
            let tenths = (bytes + MB / 20) / (MB / 10);
            format!("{}.{} MB", tenths / 10, tenths % 10)
        }
        bytes => format!("{bytes} bytes"),
    };
    format!("the terrain's hint tables need {size}, more than this machine can give")
}

/// Returns the algorithm version a `bvw:terrain` section names, or why it
/// can't be used: it names none, or one this release doesn't make.
fn version_of(section: &WorldFileSection) -> Result<AlgorithmVersion, String> {
    let version = AlgorithmVersion::from_attributes(section.attributes())
        .ok_or_else(|| "names no terrain algorithm version".to_owned())?;
    match version.is_made() {
        true => Ok(version),
        false => Err(format!(
            "needs terrain algorithm version {}, this reader makes {}",
            version.0,
            AlgorithmVersion::LATEST.0
        )),
    }
}

/// Returns the strings of the array attribute `name`, or none where it
/// isn't one.
fn strings(attributes: &Map<String, Value>, name: &str) -> Vec<String> {
    attributes
        .get(name)
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

/// The terrain's sections in one install.
struct TerrainParts<'a> {
    settings: &'a TerrainSettings,
    tables: &'a Mutex<Option<HintTables>>,
    bounds: Option<&'a StoredBounds>,
    columns: Option<(&'a RegionsOfColumns, Kept)>,
}

/// Returns the terrain's sections in `sections`, or none where they hold no
/// `bvw:terrain`.
fn terrain_of(sections: &[OwnedSection<Checked>]) -> Option<TerrainParts<'_>> {
    let mut parts: Option<TerrainParts<'_>> = None;
    let mut bounds = None;
    let mut columns = None;
    for section in sections {
        match section.checked.as_deref() {
            Some(Checked::Settings { settings, tables }) => {
                parts = Some(TerrainParts {
                    settings,
                    tables,
                    bounds: None,
                    columns: None,
                });
            }
            Some(Checked::HintBounds(stored)) => bounds = Some(stored),
            None => {
                if let Some(handle) = &section.columns {
                    columns = Some((handle, Kept::of(section.section.attributes())));
                }
            }
        }
    }
    let mut parts = parts?;
    parts.bounds = bounds;
    parts.columns = columns;
    Some(parts)
}

impl TerrainParts<'_> {
    /// Returns what the terrain answers from, with what it reads of the
    /// settings, or none where a section it needs is missing, which the file
    /// refuses for before any install.
    fn state<I: Copy + Send + Sync + 'static>(
        &self,
        materials: &BoundMaterials<I>,
    ) -> Option<(State<I>, RuntimeReads<I>)> {
        let (handle, kept) = self.columns.as_ref()?;
        let bounds = self.bounds?;
        let indexes = MaterialIndexes::of(self.settings, |id| materials.index_of(id))?;
        let [from, to] = rectangle_of(self.settings);
        // The tables checked with the settings, or new ones where an
        // earlier install of the same part took them.
        let tables = match lock(self.tables).take() {
            Some(tables) => tables,
            None => HintTables::new(from, to).ok()?,
        };
        let supply = WorldFileSupply {
            handle: (*handle).clone(),
            region_edge: handle.region_edge()?,
            top_level: handle.top_level()?,
            fields: kept.fields.clone().into(),
            cue_readings: kept.cue_readings.clone().into(),
            value_maps: kept.value_maps.clone().into(),
            decoded: Arc::new(Mutex::new(LruSlots::new(DECODED_REGIONS))),
            failed: Arc::default(),
        };
        let source = StoredSource::with_tables(
            self.settings,
            Box::new(supply),
            tables,
            Some(bounds),
        )
        .ok()?;
        let state = State::new(self.settings, &indexes, source);
        Some((state, RuntimeReads::of(self.settings, indexes)))
    }
}

/// What a region of columns is read from, kept alive while its decoded
/// columns are cached, so that the address that keys them names it alone.
#[derive(Clone)]
enum Held {
    Decoded(Arc<ColumnPlanes>),
    Encoded(bevy_voxel_world::world_file::EncodedColumns),
}

impl Held {
    /// Returns the address that keys its decoded columns.
    fn address(&self) -> usize {
        match self {
            Self::Decoded(planes) => Arc::as_ptr(planes) as usize,
            Self::Encoded(encoded) => encoded.bytes().as_ptr() as usize,
        }
    }
}

/// Decoded regions of columns by the address of what they're read from,
/// each with what it's read from.
type Decoded = LruSlots<usize, (Held, Option<Arc<DecodedRegion>>)>;

/// A world file's regions of columns as a region supply: what the file
/// keeps resident for the keys the terrain passes on through the owner's
/// handle.
struct WorldFileSupply {
    handle: RegionsOfColumns,
    region_edge: u32,
    top_level: u8,
    /// The noise fields the regions keep, in their planes' order.
    fields: Arc<[String]>,
    /// The cue readings the regions keep, in their planes' order.
    cue_readings: Arc<[CueReading]>,
    /// The value maps the regions keep, in their planes' order.
    value_maps: Arc<[String]>,
    decoded: Arc<Mutex<Decoded>>,
    /// The regions whose columns failed to decode in a lookup, which leave
    /// holes from then on.
    failed: Arc<Mutex<Vec<Held>>>,
}

impl RegionSupply for WorldFileSupply {
    fn region_edge(&self) -> u32 {
        self.region_edge
    }

    fn top_level(&self) -> u8 {
        self.top_level
    }

    fn fields(&self) -> &[String] {
        &self.fields
    }

    fn cue_readings(&self) -> &[CueReading] {
        &self.cue_readings
    }

    fn value_maps(&self) -> &[String] {
        &self.value_maps
    }

    fn region(&self, key: ColumnsKey) -> Supplied {
        let held = match self.handle.region(key) {
            RegionOfColumns::Resident(planes) => Held::Decoded(planes),
            RegionOfColumns::Encoded(encoded) => Held::Encoded(encoded),
            RegionOfColumns::NotYet => return Supplied::NotYet,
            RegionOfColumns::Failed => return Supplied::Failed,
            RegionOfColumns::NotListed => return Supplied::NotListed,
        };
        let address = held.address();
        if lock(&self.failed)
            .iter()
            .any(|failed| failed.address() == address)
        {
            return Supplied::Failed;
        }
        Supplied::Resident(Region::new(Arc::new(FileRegion {
            held,
            fields: Arc::clone(&self.fields),
            cue_readings: Arc::clone(&self.cue_readings),
            value_maps: Arc::clone(&self.value_maps),
            decoded: Arc::clone(&self.decoded),
            failed: Arc::clone(&self.failed),
        })))
    }

    fn want(&self, wanted: &[ChunkKey]) {
        self.handle.want(wanted);
    }

    fn reach(&self, reach: &StreamingReach) {
        self.handle.reach(reach);
    }
}

/// One region of columns of a world file, which a tile reads.
struct FileRegion {
    held: Held,
    fields: Arc<[String]>,
    cue_readings: Arc<[CueReading]>,
    value_maps: Arc<[String]>,
    decoded: Arc<Mutex<Decoded>>,
    failed: Arc<Mutex<Vec<Held>>>,
}

impl RegionColumns for FileRegion {
    fn columns(&self) -> Option<Arc<DecodedRegion>> {
        let slot = lock(&self.decoded).slot(self.held.address());
        let (_, columns) = slot.get_or_init(|| {
            let columns = match &self.held {
                Held::Decoded(planes) => DecodedRegion::of_planes(
                    planes,
                    &self.fields,
                    &self.cue_readings,
                    &self.value_maps,
                ),
                Held::Encoded(encoded) => encoded.decode().ok().and_then(|planes| {
                    DecodedRegion::of_planes(
                        &planes,
                        &self.fields,
                        &self.cue_readings,
                        &self.value_maps,
                    )
                }),
            };
            (self.held.clone(), columns.map(Arc::new))
        });
        if columns.is_none() {
            let mut failed = lock(&self.failed);
            let address = self.held.address();
            if !failed.iter().any(|held| held.address() == address) {
                failed.push(self.held.clone());
            }
        }
        columns.clone()
    }
}

/// Locks `mutex`, through a poisoning: everything behind it is whole
/// between calls.
fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
