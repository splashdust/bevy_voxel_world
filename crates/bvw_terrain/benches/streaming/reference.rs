use std::{path::Path, time::Instant};

use bvw_terrain::{
    AlgorithmVersion, MaterialTable, PrecomputedTerrain, TerrainSettings,
    precompute::{Input, Options, precompute},
};
use bvw_world_file::{
    ObjectHash, ObjectRef, TERRAIN_KIND,
    directory::WorldFileDirectory,
    manifest::{Manifest, SectionContent, SectionEntry},
};
use serde_json::Map;

use super::cache::{self, COLUMNS_ID, MATERIALS, ReferenceWorld};

const REGION_EDGE: u32 = 128;
const TERRAIN_ID: u64 = 2;

#[derive(Debug, PartialEq, Eq)]
pub(super) enum CacheStatus {
    Written,
    Reused,
}

pub(super) fn reference_materials() -> MaterialTable {
    MaterialTable::parse(MATERIALS).expect("reference materials")
}

pub(super) fn settings(bytes: &[u8], materials: &MaterialTable) -> TerrainSettings {
    TerrainSettings::parse(bytes, AlgorithmVersion::LATEST, Some(materials))
        .unwrap_or_else(|problems| panic!("reference settings refused: {problems:?}"))
}

pub(super) fn prepare(
    root: &Path,
    name: &'static str,
    bytes: &[u8],
    material_bytes: &[u8],
) -> (ReferenceWorld, CacheStatus) {
    let writer = cache::writer(bytes, material_bytes);
    let directory = WorldFileDirectory::new(root.join(name));
    let read = |path: &str| std::fs::read(directory.root().join(path)).ok();
    if let Some(top) = cache::cached_world(read, &writer, |_, _| {}) {
        println!("{name}: reused {}", directory.root().display());
        return (ReferenceWorld { name, top }, CacheStatus::Reused);
    }

    let materials = MaterialTable::parse(material_bytes).expect("reference materials");
    let input = Input {
        settings: settings(bytes, &materials),
        materials,
        painted_maps: Vec::new(),
        region_edge: REGION_EDGE,
    };
    let options = Options::default();
    let start = Instant::now();
    let threads = options.threads;
    let result = precompute(input, options)
        .unwrap_or_else(|problems| panic!("{name} precompute refused: {problems:?}"))
        .wait();
    println!(
        "{name}: precomputed in {:.3?} on {threads} threads",
        start.elapsed()
    );
    write_world_file(&directory, &result, &writer);
    let top = cache::cached_world(read, &writer, |_, _| {})
        .expect("the camera's level-0 column was written");
    (ReferenceWorld { name, top }, CacheStatus::Written)
}

#[allow(
    clippy::disallowed_types,
    reason = "the world-file writer looks up paths in a HashSet"
)]
fn write_world_file(
    directory: &WorldFileDirectory,
    result: &PrecomputedTerrain,
    writer: &str,
) {
    let mut manifest = Manifest::new(result.region_edge()).expect("valid region edge");

    // Content-addressed objects can be shared by both revisions. Replace
    // the manifest only after every object it names is in place.
    let replaced = std::collections::HashSet::new();
    let write = |path: &str, bytes: &[u8]| {
        let cached = directory.root().join(path);
        if std::fs::read(&cached).is_ok_and(|stored| stored != bytes) {
            // A corrupt object cannot serve any revision that names its hash.
            std::fs::remove_file(cached).expect("remove corrupt cache object");
        }
        directory
            .write_object(path, bytes, &replaced)
            .expect("write world-file object");
    };
    let unkeyed = |id, kind, bytes: Vec<u8>| {
        let object = ObjectRef {
            hash: ObjectHash::of(&bytes),
            size: bytes.len() as u64,
        };
        write(&object.part_path(), &bytes);
        SectionEntry::new(
            id,
            kind,
            "application/json",
            "none",
            true,
            SectionContent::Unkeyed(object),
        )
    };
    let materials = unkeyed(
        1,
        bvw_world_file::materials::KIND,
        result.materials().to_bytes(),
    );
    let settings = result.settings();
    let mut terrain = unkeyed(TERRAIN_ID, TERRAIN_KIND, settings.to_bytes());
    terrain.set_attributes(Map::from_iter([(
        AlgorithmVersion::ATTRIBUTE.into(),
        settings.algorithm_version.0.into(),
    )]));

    let sections = result
        .sections(COLUMNS_ID, 4, [&terrain])
        .expect("derived terrain sections");
    for object in &sections.objects {
        write(&object.path, &object.bytes);
    }
    for entry in [materials, terrain, sections.columns, sections.hint_bounds] {
        manifest
            .push_section(entry)
            .expect("add world-file section");
    }
    directory
        .replace_manifest(&manifest.to_bytes(writer))
        .expect("publish world-file manifest");
}
