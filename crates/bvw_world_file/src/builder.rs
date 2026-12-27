//! The from-scratch builder of world files, for tests
//!
//! This module builds a world file from a [`WorldFileContent`] that says what
//! the file holds. Tests build world files in memory with it, and `#[ignore]`
//! tests write the committed fixtures and the example world file of
//! `bevy_voxel_world` with it, through [`write_directory`].
//!
//! It writes nothing itself. The records of the crate write the manifest, the
//! material table, markers parts and part indexes, an
//! [`EditableRegion`] encodes each region part, the derivations work out the
//! fill hints and coarse copies, and [`Compression::compress`] compresses
//! the parts. So the same content always gives the same bytes, and so the
//! same identity, and whatever it builds reads back through the reader of
//! the crate with no refusal and no content report, except a marker its
//! caller hands in malformed.
//!
//! It writes `region_edge` 128 unless told otherwise, and
//! [`WRITER`] as the `writer` of the manifest unless its caller names one. Its
//! fill hints are worked out exactly from the voxels. Its coarse copies are
//! built level by level from the stored level below, starting from the
//! level-0 regions, so they read every voxel of an unlisted region as unset.
//! Both record the section hash of the voxels as their source, and each
//! derived section whose parts its caller gives records those of the
//! sections it names. It writes every `bvw:markers` section as optional,
//! and uncompressed, and its `bvw:images` section as optional, uncompressed
//! and `image/png`, as the page tells writers to.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use glam::{IVec3, UVec3};
use serde_json::{Map, Value};

use super::coarse::build_part;
use super::directory::{
    IoFailure, MANIFEST_PATH, ReplaceManifestError, Step, WorldFileDirectory,
};
use super::hint_table::HintTable;
use super::manifest::{Manifest, SectionContent, SectionEntry, SectionSource};
use super::markers::{self, MarkerRecord, MarkersPart};
use super::materials::{self, MaterialTable, RetiredMaterial, RetiredMaterials};
use super::paletted::{CHUNK_SAMPLES, EditableRegion, PaletteEntry};
use super::part_index::{
    ColumnsIndex, ColumnsKey, FLAT, NameIndex, RegionIndex, RegionKey,
};
use super::{
    COARSE_VOXELS_KIND, Compression, FILL_HINTS_KIND, IMAGES_KIND, ObjectHash, ObjectRef,
    VOXELS_KIND,
};

/// The `writer` the builder writes unless its caller names one: the name
/// and version of the crate.
pub const WRITER: &str = concat!("bvw_world_file ", env!("CARGO_PKG_VERSION"));

/// What a world file the builder builds holds.
pub struct WorldFileContent {
    /// The `writer` of the manifest, or `None` for [`WRITER`].
    pub writer: Option<&'static str>,
    pub region_edge: u32,
    /// The namespaced fields of the manifest.
    pub fields: Vec<(&'static str, Value)>,
    /// The material table as material IDs and names, if the file has one.
    pub materials: Option<Vec<(u32, &'static str)>>,
    /// The fields of material table entries after their ID and name, by
    /// material ID.
    pub material_fields: Vec<(u32, Vec<(&'static str, Value)>)>,
    /// The retired material IDs the material table lists, in this order.
    pub retired: Vec<RetiredMaterial>,
    pub voxels: Option<VoxelsContent>,
    /// The `bvw:fill-hints` section built from the voxels, if the file has
    /// one.
    pub fill_hints: Option<FillHintsContent>,
    /// The `bvw:coarse-voxels` section built from the voxels, if the file
    /// has one.
    pub coarse_voxels: Option<CoarseVoxelsContent>,
    /// The `bvw:markers` sections, listed after the fill hints in this order.
    pub markers: Vec<MarkersContent>,
    /// The `bvw:images` section, listed after the markers, as the name and
    /// the PNG bytes of each image, if the file has one.
    pub images: Option<Vec<(String, Vec<u8>)>>,
    /// The sections whose parts the caller gives as bytes, listed after the
    /// markers and the images in this order.
    pub owned: Vec<OwnedContent>,
    /// The derived sections whose parts the caller gives as bytes, listed
    /// after [`owned`](Self::owned) in this order.
    pub derived: Vec<DerivedContent>,
}

/// A section of a [`WorldFileContent`] whose parts are bytes the builder
/// stores as they are, after compression: a section of a kind of the game,
/// or of a kind of BVW the builder writes from no other field, such as
/// `bvw:terrain`.
pub struct OwnedContent {
    pub kind: &'static str,
    /// The encoding the entry names. The builder never reads the parts, so
    /// they must be in it.
    pub encoding: &'static str,
    pub compression: Compression,
    pub required: bool,
    /// The attributes of the section.
    pub attributes: Vec<(&'static str, Value)>,
    pub parts: OwnedParts,
}

/// A derived section of a [`WorldFileContent`] whose parts the caller gives
/// as bytes, such as a `bvw:terrain-columns` section, built from sections of
/// [`WorldFileContent::owned`].
pub struct DerivedContent {
    pub section: OwnedContent,
    /// The sources of the section, as places in [`WorldFileContent::owned`],
    /// in this order. Each records the section hash of its section as built.
    pub sources: Vec<usize>,
}

/// The parts of an [`OwnedContent`], before compression.
pub enum OwnedParts {
    Unkeyed(Vec<u8>),
    /// A part per region.
    Region(Vec<(RegionKey, Vec<u8>)>),
    /// A part per region of columns.
    Columns(Vec<(ColumnsKey, Vec<u8>)>),
    /// A part per name.
    Name(Vec<(String, Vec<u8>)>),
}

/// A `bvw:markers` section of a [`WorldFileContent`].
pub struct MarkersContent {
    /// The `grid` attribute of the section, or `None` for the grid of the
    /// world.
    pub grid: Option<&'static str>,
    pub parts: MarkersParts,
}

/// The parts of a [`MarkersContent`], each a list of markers as JSON
/// objects, kept in this order. [`marker_json`] writes a marker record as
/// one, and a test that needs a malformed marker writes its JSON by hand.
pub enum MarkersParts {
    Unkeyed(Vec<String>),
    /// A part per region.
    Region(Vec<(RegionKey, Vec<String>)>),
}

/// The `bvw:voxels` section of a [`WorldFileContent`].
pub struct VoxelsContent {
    pub compression: Compression,
    /// The positions of the level-0 regions the section lists.
    pub regions: Vec<IVec3>,
    /// The entry at each level-0 voxel position of a listed region.
    pub voxel: Box<dyn Fn(IVec3) -> PaletteEntry + Send + Sync>,
}

/// The `bvw:fill-hints` section of a [`WorldFileContent`], whose hints the
/// builder works out from the voxels.
pub struct FillHintsContent {
    pub compression: Compression,
    /// The positions of the level-0 regions the table lists, or `None` for
    /// the regions the voxels list. A region the voxels don't list gets the
    /// hints of the voxels at its place all the same.
    pub regions: Option<Vec<IVec3>>,
}

/// The `bvw:coarse-voxels` section of a [`WorldFileContent`], whose copies
/// the builder builds from the voxels.
pub struct CoarseVoxelsContent {
    pub compression: Compression,
    /// The stored levels, as the `levels` attribute writes them, rising.
    pub levels: Vec<u8>,
}

impl Default for WorldFileContent {
    fn default() -> Self {
        Self {
            writer: None,
            region_edge: 128,
            fields: Vec::new(),
            materials: None,
            material_fields: Vec::new(),
            retired: Vec::new(),
            voxels: None,
            fill_hints: None,
            coarse_voxels: None,
            markers: Vec::new(),
            images: None,
            owned: Vec::new(),
            derived: Vec::new(),
        }
    }
}

/// The files of a built world file: the path of each, relative to the
/// directory of the world file, and its bytes.
pub type WrittenFiles = BTreeMap<String, Vec<u8>>;

/// Builds `content` as a world file.
///
/// It panics when the content is something no edit of the records of the crate
/// allows, such as a material named twice or a region edge that isn't a power
/// of two.
pub fn build(content: &WorldFileContent) -> WrittenFiles {
    let mut files = WrittenFiles::new();
    let mut manifest = Manifest::new(content.region_edge).expect("a region edge");
    for (key, value) in &content.fields {
        manifest
            .set_field(key, value.clone())
            .expect("a namespaced manifest field");
    }
    let push = |manifest: &mut Manifest, entry: SectionEntry| -> SectionEntry {
        manifest
            .push_section(entry.clone())
            .expect("a section a reader takes");
        entry
    };
    let next_id = |manifest: &Manifest| manifest.sections().len() as u64 + 1;

    if let Some(table) = material_table(content) {
        let part = store_part(&mut files, Compression::None, table.to_bytes());
        let entry = SectionEntry::new(
            next_id(&manifest),
            materials::KIND,
            "application/json",
            "none",
            true,
            SectionContent::Unkeyed(part),
        );
        push(&mut manifest, entry);
    }

    if let Some(voxels) = &content.voxels {
        let edge = content.region_edge;
        let regions: Vec<(IVec3, EditableRegion)> = voxels
            .regions
            .iter()
            .map(|&position| {
                let key = RegionKey { position, level: 0 };
                (position, sampled_region(edge, key, &voxels.voxel))
            })
            .collect();
        let mut index = RegionIndex::default();
        for (position, region) in &regions {
            let part = store_part(&mut files, voxels.compression, region.encode());
            let key = RegionKey {
                position: *position,
                level: 0,
            };
            index.insert(key, part).expect("a level-0 region key");
        }
        let entry = keyed_entry(
            &mut files,
            next_id(&manifest),
            VOXELS_KIND,
            "bvw:paletted",
            voxels.compression,
            true,
            "region",
            index.to_bytes(),
        );
        let voxels_entry = push(&mut manifest, entry);
        let sources = || vec![SectionSource::new(voxels_entry.id(), voxels_entry.hash())];

        if let Some(hints) = &content.fill_hints {
            let table = match &hints.regions {
                None => HintTable {
                    regions: regions
                        .iter()
                        .map(|(position, region)| (*position, region.chunk_hints()))
                        .collect(),
                },
                Some(listed) => HintTable {
                    regions: listed
                        .iter()
                        .map(|&position| {
                            let key = RegionKey { position, level: 0 };
                            let region = sampled_region(edge, key, &voxels.voxel);
                            (position, region.chunk_hints())
                        })
                        .collect(),
                },
            };
            let part = store_part(&mut files, hints.compression, table.encode());
            let mut entry = SectionEntry::new(
                next_id(&manifest),
                FILL_HINTS_KIND,
                "bvw:hint-table",
                hints.compression.name(),
                false,
                SectionContent::Unkeyed(part),
            );
            entry.set_sources(sources());
            push(&mut manifest, entry);
        }

        if let Some(coarse) = &content.coarse_voxels {
            let mut index = RegionIndex::default();
            let mut below: Vec<(RegionKey, EditableRegion)> = regions
                .iter()
                .map(|(position, region)| {
                    let key = RegionKey {
                        position: *position,
                        level: 0,
                    };
                    (key, region.clone())
                })
                .collect();
            for &level in &coarse.levels {
                let mut keys: Vec<RegionKey> = below
                    .iter()
                    .map(|(key, _)| RegionKey {
                        position: (key.position >> level as i32) << level as i32,
                        level,
                    })
                    .collect();
                keys.sort_by_key(|key| (key.position.z, key.position.y, key.position.x));
                keys.dedup();
                let built: Vec<(RegionKey, EditableRegion)> = keys
                    .into_iter()
                    .filter_map(|key| {
                        let finer = below.iter().map(|(key, region)| (*key, region));
                        Some((key, build_part(key, finer, edge)?))
                    })
                    .collect();
                for (key, part) in &built {
                    let part = store_part(&mut files, coarse.compression, part.encode());
                    index.insert(*key, part).expect("a coarse region key");
                }
                below = built;
            }
            let mut entry = keyed_entry(
                &mut files,
                next_id(&manifest),
                COARSE_VOXELS_KIND,
                "bvw:paletted",
                coarse.compression,
                false,
                "region",
                index.to_bytes(),
            );
            let levels = coarse
                .levels
                .iter()
                .map(|&level| Value::from(level))
                .collect();
            entry.set_attributes(Map::from_iter([(
                "levels".into(),
                Value::Array(levels),
            )]));
            entry.set_sources(sources());
            push(&mut manifest, entry);
        }
    }

    for markers in &content.markers {
        let mut entry = match &markers.parts {
            MarkersParts::Unkeyed(list) => {
                let part = store_part(&mut files, Compression::None, markers_part(list));
                SectionEntry::new(
                    next_id(&manifest),
                    markers::KIND,
                    "application/json",
                    "none",
                    false,
                    SectionContent::Unkeyed(part),
                )
            }
            MarkersParts::Region(parts) => {
                let mut index = RegionIndex::default();
                for (key, list) in parts {
                    let part =
                        store_part(&mut files, Compression::None, markers_part(list));
                    index.insert(*key, part).expect("a region key");
                }
                keyed_entry(
                    &mut files,
                    next_id(&manifest),
                    markers::KIND,
                    "application/json",
                    Compression::None,
                    false,
                    "region",
                    index.to_bytes(),
                )
            }
        };
        if let Some(grid) = markers.grid {
            entry.set_attributes(Map::from_iter([("grid".into(), Value::from(grid))]));
        }
        push(&mut manifest, entry);
    }

    if let Some(images) = &content.images {
        let mut index = NameIndex::default();
        for (name, bytes) in images {
            let part = store_part(&mut files, Compression::None, bytes.clone());
            index.insert(name, part).expect("an image name");
        }
        let entry = keyed_entry(
            &mut files,
            next_id(&manifest),
            IMAGES_KIND,
            "image/png",
            Compression::None,
            false,
            "name",
            index.to_bytes(),
        );
        push(&mut manifest, entry);
    }

    let mut owned_entries = Vec::new();
    for owned in &content.owned {
        let entry = owned_entry(&mut files, next_id(&manifest), owned);
        owned_entries.push(push(&mut manifest, entry));
    }
    for derived in &content.derived {
        let mut entry = owned_entry(&mut files, next_id(&manifest), &derived.section);
        let sources = derived.sources.iter().map(|&place| {
            let source: &SectionEntry = &owned_entries[place];
            SectionSource::new(source.id(), source.hash())
        });
        entry.set_sources(sources.collect());
        push(&mut manifest, entry);
    }

    let writer = content.writer.unwrap_or(WRITER);
    files.insert(MANIFEST_PATH.into(), manifest.to_bytes(writer));
    files
}

/// Returns the entry of section `id` holding `owned`, storing its parts in
/// `files`.
fn owned_entry(files: &mut WrittenFiles, id: u64, owned: &OwnedContent) -> SectionEntry {
    let compression = owned.compression;
    let (kind, encoding, required) = (owned.kind, owned.encoding, owned.required);
    let mut entry = match &owned.parts {
        OwnedParts::Unkeyed(bytes) => {
            let part = store_part(files, compression, bytes.clone());
            SectionEntry::new(
                id,
                kind,
                encoding,
                compression.name(),
                required,
                SectionContent::Unkeyed(part),
            )
        }
        OwnedParts::Region(parts) => {
            let mut index = RegionIndex::default();
            for (key, bytes) in parts {
                let part = store_part(files, compression, bytes.clone());
                index.insert(*key, part).expect("a region key");
            }
            let index = index.to_bytes();
            keyed_entry(
                files,
                id,
                kind,
                encoding,
                compression,
                required,
                "region",
                index,
            )
        }
        OwnedParts::Columns(parts) => {
            let mut index = ColumnsIndex::default();
            for (key, bytes) in parts {
                let part = store_part(files, compression, bytes.clone());
                index
                    .insert(*key, part)
                    .expect("a key of a region of columns");
            }
            let index = index.to_bytes();
            keyed_entry(
                files,
                id,
                kind,
                encoding,
                compression,
                required,
                "columns",
                index,
            )
        }
        OwnedParts::Name(parts) => {
            let mut index = NameIndex::default();
            for (name, bytes) in parts {
                let part = store_part(files, compression, bytes.clone());
                index.insert(name, part).expect("a part name");
            }
            let index = index.to_bytes();
            keyed_entry(
                files,
                id,
                kind,
                encoding,
                compression,
                required,
                "name",
                index,
            )
        }
    };
    if !owned.attributes.is_empty() {
        let attributes = owned
            .attributes
            .iter()
            .map(|(key, value)| (key.to_string(), value.clone()));
        entry.set_attributes(Map::from_iter(attributes));
    }
    entry
}

/// Writes the world file `files` into the directory `root`, making it if
/// need be, by rules 1 and 2 for editors: every object, then the manifest.
/// The old manifest isn't read, so every object skipped has its
/// modification time refreshed.
pub fn write_directory(files: &WrittenFiles, root: &Path) -> Result<(), IoFailure> {
    std::fs::create_dir_all(root).map_err(|error| IoFailure {
        step: Step::CreateDirectory,
        path: root.to_owned(),
        error,
    })?;
    let directory = WorldFileDirectory::new(root);
    for (path, bytes) in files {
        if path != MANIFEST_PATH {
            directory.write_object(path, bytes, &HashSet::new())?;
        }
    }
    match directory.replace_manifest(&files[MANIFEST_PATH]) {
        Ok(()) => Ok(()),
        Err(
            ReplaceManifestError::NotReplaced(failure)
            | ReplaceManifestError::RootNotSynced(failure),
        ) => Err(failure),
    }
}

/// Returns the JSON object of `marker`, as a markers part holds it.
pub fn marker_json(marker: &MarkerRecord) -> String {
    Value::Object(marker.to_json()).to_string()
}

/// Returns the identity of a built world file: the hash of its manifest.
pub fn identity(files: &WrittenFiles) -> ObjectHash {
    ObjectHash::of(&files[MANIFEST_PATH])
}

/// Returns the material table of `content`, its entries by material ID and
/// its retired material IDs as listed, through the record of the crate.
fn material_table(content: &WorldFileContent) -> Option<MaterialTable> {
    let mut materials = content.materials.clone()?;
    materials.sort();
    let entries: Vec<Value> = materials
        .iter()
        .map(|&(id, name)| {
            let mut entry = Map::new();
            entry.insert("id".into(), id.into());
            entry.insert("name".into(), name.into());
            let fields = content
                .material_fields
                .iter()
                .filter(|(of, _)| *of == id)
                .flat_map(|(_, fields)| fields);
            for (key, value) in fields {
                entry.insert(key.to_string(), value.clone());
            }
            Value::Object(entry)
        })
        .collect();
    let table = Value::Object(Map::from_iter([("materials".into(), entries.into())]));
    let mut table =
        MaterialTable::parse(table.to_string().as_bytes()).expect("a material table");
    let mut retired = RetiredMaterials::default();
    for entry in &content.retired {
        retired.push(entry.clone());
    }
    table.set_retired(retired);
    Some(table)
}

/// Returns the bytes of a markers part listing `markers`, each JSON, kept as
/// written when malformed.
fn markers_part(markers: &[String]) -> Vec<u8> {
    let markers = markers
        .iter()
        .map(|marker| serde_json::from_str(marker).expect("a marker as JSON"))
        .collect();
    let part = Value::Object(Map::from_iter([("markers".into(), Value::Array(markers))]));
    MarkersPart::parse(part.to_string().as_bytes())
        .expect("a markers part")
        .to_bytes()
}

/// Returns the region `key` of a file whose level-0 regions span
/// `region_edge` voxels, each sample the entry `voxel` gives at its
/// position.
fn sampled_region(
    region_edge: u32,
    key: RegionKey,
    voxel: &dyn Fn(IVec3) -> PaletteEntry,
) -> EditableRegion {
    let mut region = EditableRegion::empty(region_edge / CHUNK_SAMPLES);
    let spacing = 1 << key.level;
    let origin = key.position * region_edge as i32;
    for z in 0..region_edge {
        for y in 0..region_edge {
            for x in 0..region_edge {
                let sample = UVec3::new(x, y, z);
                region.set(sample, voxel(origin + sample.as_ivec3() * spacing));
            }
        }
    }
    region
}

/// Compresses `bytes` as `compression` says and stores them as a part,
/// returning how the manifest or a part index names it. Identical bytes are
/// stored once.
fn store_part(
    files: &mut WrittenFiles,
    compression: Compression,
    bytes: Vec<u8>,
) -> ObjectRef {
    store(files, compression.compress(bytes), ObjectRef::part_path)
}

/// Stores `bytes` as an object, at the path `path` gives it.
fn store(
    files: &mut WrittenFiles,
    bytes: Vec<u8>,
    path: fn(&ObjectRef) -> String,
) -> ObjectRef {
    let object = ObjectRef {
        hash: ObjectHash::of(&bytes),
        size: bytes.len() as u64,
    };
    files.insert(path(&object), bytes);
    object
}

/// Stores the part index `index` and returns a section entry keyed by it.
#[allow(clippy::too_many_arguments)]
fn keyed_entry(
    files: &mut WrittenFiles,
    id: u64,
    kind: &str,
    encoding: &str,
    compression: Compression,
    required: bool,
    keys: &str,
    index: Vec<u8>,
) -> SectionEntry {
    let index = store(files, index, ObjectRef::index_path);
    let content = SectionContent::Keyed {
        keys: keys.into(),
        layout: FLAT.into(),
        index,
    };
    SectionEntry::new(id, kind, encoding, compression.name(), required, content)
}
