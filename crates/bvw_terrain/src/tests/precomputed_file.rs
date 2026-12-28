//! A game that precomputes a terrain into a world file
//!
//! The tests write world files from scratch into directories under the
//! system's temporary directory, with `bvw_world_file`'s public manifest,
//! section and encoding pieces and its directory module, never its test
//! builder, and read them back through the two steps from an asset source
//! over that directory.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use bevy::prelude::*;
use bevy_voxel_world::world_file::{PrecomputedState, RefusalReason, WorldFileState};
use bvw_terrain_core::precompute::{
    Input, Options, PaintedCells, PaintedMapCells, PrecomputedTerrain, SectionsProblem,
};
use bvw_terrain_core::problem::{PaintedMapSection, PaintedMapSectionKind};
use bvw_terrain_core::settings::{Fill, PaintedMap, PaintedMapKind};
use bvw_terrain_core::{AlgorithmVersion, TerrainSettings};
use bvw_world_file::directory::WorldFileDirectory;
use bvw_world_file::manifest::{Manifest, SectionContent, SectionEntry};
use bvw_world_file::materials::{KIND as MATERIALS_KIND, MaterialTable};
use bvw_world_file::painted_maps::ValueCells;
use bvw_world_file::painted_maps::{PAINTED_MAP_ATTRIBUTE, VALUE_CELLS, VALUE_MAP_KIND};
use bvw_world_file::part_index::{COLUMNS_KEYS, ColumnsIndex, ColumnsKey, FLAT};
use bvw_world_file::precomputed_terrain::{COLUMNS_KIND, HINT_BOUNDS_KIND, Precomputed};
use bvw_world_file::{Compression, ObjectHash, ObjectRef, TERRAIN_KIND};
use serde_json::{Map, Value};
use uuid::Uuid;

use super::materials;
use super::stored::{
    EDGE, FROM, TO, around_the_surface, assert_same_voxels, chunk_columns, small,
};
use super::world_file::{
    Counts, Kept, add_world, app_reading, reasons_of, two_steps, until_settled,
};
use crate::Terrain;

/// A directory under the system's temporary directory, made empty, and
/// removed with everything in it when dropped.
struct TemporaryDirectory(PathBuf);

impl TemporaryDirectory {
    fn new(what: &str) -> Self {
        static MADE: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "bvw_terrain_test_{what}_{}_{}",
            std::process::id(),
            MADE.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("the temporary directory is made");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TemporaryDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The key of the value map the tests' settings hold.
const MAP: Uuid = Uuid::from_u128(0x7a1e_0000_0000_4000_8000_0000_0000_0077);

/// The IDs of the sections of the tests' world files, in their manifest's
/// order.
const MATERIALS_ID: u64 = 1;
const TERRAIN_ID: u64 = 2;
const MAP_ID: u64 = 3;
const COLUMNS_ID: u64 = 4;
const HINT_BOUNDS_ID: u64 = 5;

/// Returns the small rectangle's settings with a floor, holding a value
/// map.
fn settings() -> TerrainSettings {
    let mut settings = small(Fill::Floor);
    settings.painted_maps.push(PaintedMap {
        key: MAP,
        name: "Moisture".into(),
        enabled: true,
        kind: PaintedMapKind::Values,
        other_fields: Map::new(),
    });
    settings
}

/// Returns the value map's cells: a stroke over the region of cells at the
/// origin, its other regions unpainted.
fn cells() -> Vec<(ColumnsKey, ValueCells)> {
    let places = (EDGE * EDGE) as usize;
    let values: Vec<u16> = (0..places).map(|place| (place % 97) as u16 * 600).collect();
    let high = values.iter().map(|value| (value >> 8) as u8).collect();
    let low = values.iter().map(|value| *value as u8).collect();
    let key = ColumnsKey {
        position: IVec2::ZERO,
        level: bvw_world_file::painted_maps::LEVEL,
    };
    vec![(key, ValueCells::from_planes(EDGE, high, low))]
}

/// Returns the precompute's result for `settings` with `cells` as the
/// value map's, in the section [`MAP_ID`], on 4 threads.
fn precompute(
    settings: TerrainSettings,
    cells: Vec<(ColumnsKey, ValueCells)>,
) -> PrecomputedTerrain {
    let input = Input {
        settings,
        materials: materials(),
        painted_maps: vec![painted_map(MAP_ID, MAP, cells)],
        region_edge: EDGE,
    };
    run(input)
}

/// Returns the precompute's result for `input` on 4 threads.
fn run(input: Input) -> PrecomputedTerrain {
    let options = Options {
        threads: 4,
        ..Options::default()
    };
    bvw_terrain_core::precompute::precompute(input, options)
        .expect("the input is accepted")
        .wait()
}

/// Returns the value map `key`'s cells `cells`, of the section `id`.
fn painted_map(
    id: u64,
    key: Uuid,
    cells: Vec<(ColumnsKey, ValueCells)>,
) -> PaintedMapCells {
    PaintedMapCells {
        section: PaintedMapSection {
            id,
            painted_map: key,
            kind: PaintedMapSectionKind::ValueMap,
        },
        regions: cells
            .into_iter()
            .map(|(key, cells)| (key, PaintedCells::Values(cells)))
            .collect(),
    }
}

/// Writes `bytes`, compressed with `compression`, as a part of the world
/// file `directory`, and returns how a manifest names it.
fn write_part(
    directory: &WorldFileDirectory,
    compression: Compression,
    bytes: Vec<u8>,
) -> ObjectRef {
    write_object(directory, compression.compress(bytes), ObjectRef::part_path)
}

/// Writes `bytes` as an object of the world file `directory`, at the path
/// `path` gives it, and returns how a manifest names it.
fn write_object(
    directory: &WorldFileDirectory,
    bytes: Vec<u8>,
    path: fn(&ObjectRef) -> String,
) -> ObjectRef {
    let object = ObjectRef {
        hash: ObjectHash::of(&bytes),
        size: bytes.len() as u64,
    };
    directory
        .write_object(&path(&object), &bytes, &none_replaced())
        .expect("the object is written");
    object
}

/// Writes the derived sections of `result` into the world file
/// `directory`, whose manifest is `manifest`, made from its `bvw:terrain`
/// section and every painted map section in it, in place of any it holds,
/// then its manifest.
fn write_precomputed(
    directory: &WorldFileDirectory,
    manifest: &mut Manifest,
    result: &PrecomputedTerrain,
) {
    let sources: Vec<SectionEntry> = manifest
        .sections()
        .iter()
        .filter(|entry| [TERRAIN_KIND, VALUE_MAP_KIND].contains(&entry.kind()))
        .cloned()
        .collect();
    let sections = result
        .sections(COLUMNS_ID, HINT_BOUNDS_ID, &sources)
        .expect("the result gives its sections");
    for object in &sections.objects {
        directory
            .write_object(&object.path, &object.bytes, &none_replaced())
            .expect("the object is written");
    }
    for entry in [sections.columns, sections.hint_bounds] {
        match manifest.section(entry.id()) {
            Some(_) => manifest.replace_section(entry).map(|_| ()),
            None => manifest.push_section(entry),
        }
        .expect("the manifest takes the section");
    }
    directory
        .replace_manifest(&manifest.to_bytes("bvw_terrain's tests"))
        .expect("the manifest is written");
}

/// Writes a world file from scratch into `root`: the material table, the
/// settings `result` was made from with their algorithm version, the value
/// map's `cells`, and the precomputed columns and hint bounds of `result`.
fn write_world_file(
    root: &Path,
    result: &PrecomputedTerrain,
    cells: &[(ColumnsKey, ValueCells)],
) -> Manifest {
    let directory = WorldFileDirectory::new(root);
    let mut manifest = Manifest::new(EDGE).expect("a region edge");
    let table = write_part(&directory, Compression::None, result.materials().to_bytes());
    let push = |manifest: &mut Manifest, entry: SectionEntry| {
        manifest
            .push_section(entry)
            .expect("the manifest takes the section");
    };
    push(
        &mut manifest,
        SectionEntry::new(
            MATERIALS_ID,
            MATERIALS_KIND,
            "application/json",
            "none",
            true,
            SectionContent::Unkeyed(table),
        ),
    );
    push(&mut manifest, terrain_entry(&directory, result.settings()));
    let mut index = ColumnsIndex::default();
    for (key, cells) in cells {
        let part = write_part(&directory, Compression::Deflate, cells.encode());
        index
            .insert(*key, part)
            .expect("a key of a region of cells");
    }
    let index = write_object(&directory, index.to_bytes(), ObjectRef::index_path);
    let mut map = SectionEntry::new(
        MAP_ID,
        VALUE_MAP_KIND,
        VALUE_CELLS,
        "deflate",
        false,
        SectionContent::Keyed {
            keys: COLUMNS_KEYS.into(),
            layout: FLAT.into(),
            index,
        },
    );
    map.set_attributes(Map::from_iter([(
        PAINTED_MAP_ATTRIBUTE.into(),
        Value::from(MAP.to_string()),
    )]));
    push(&mut manifest, map);
    write_precomputed(&directory, &mut manifest, result);
    manifest
}

/// Returns the `bvw:terrain` entry of `settings`, its part written into
/// `directory`, its algorithm version as its attribute.
fn terrain_entry(
    directory: &WorldFileDirectory,
    settings: &TerrainSettings,
) -> SectionEntry {
    let part = write_part(directory, Compression::None, settings.to_bytes());
    let mut entry = SectionEntry::new(
        TERRAIN_ID,
        TERRAIN_KIND,
        "application/json",
        "none",
        true,
        SectionContent::Unkeyed(part),
    );
    entry.set_attributes(Map::from_iter([(
        AlgorithmVersion::ATTRIBUTE.into(),
        Value::from(settings.algorithm_version.0),
    )]));
    entry
}

/// Reads what the terrain precompute works from out of the world file at
/// `root`, with its directory reader, as a game does outside BVW's loader:
/// the settings, the material table and every painted map's cells.
fn read_input(root: &Path) -> Input {
    let directory = WorldFileDirectory::new(root);
    let manifest =
        Manifest::parse(&directory.read_manifest().expect("the manifest reads"))
            .expect("the manifest parses");
    let read = |entry: &SectionEntry, object: &ObjectRef, path: String| {
        let bytes = directory
            .read_object(&path, object)
            .expect("the object reads");
        Compression::named(entry.compression())
            .expect("a compression this reader knows")
            .decompress(bytes, 1 << 30)
            .expect("the part inflates")
    };
    let unkeyed = |kind: &str| {
        let entry = manifest
            .sections()
            .iter()
            .find(|entry| entry.kind() == kind)
            .expect("the file holds the section");
        let SectionContent::Unkeyed(part) = entry.content() else {
            panic!("{kind} is unkeyed");
        };
        (entry, read(entry, part, part.part_path()))
    };
    let (_, table) = unkeyed(MATERIALS_KIND);
    let materials = MaterialTable::parse(&table).expect("the table reads");
    let (terrain, settings) = unkeyed(TERRAIN_KIND);
    let version = AlgorithmVersion::from_attributes(terrain.attributes())
        .expect("the section names its algorithm version");
    let settings = TerrainSettings::parse(&settings, version, Some(&materials))
        .expect("the settings read");
    let painted_maps = manifest
        .sections()
        .iter()
        .filter(|entry| entry.kind() == VALUE_MAP_KIND && entry.sources().is_empty())
        .map(|entry| {
            let SectionContent::Keyed { index, .. } = entry.content() else {
                panic!("a painted map is keyed");
            };
            let index = directory
                .read_object(&index.index_path(), index)
                .expect("the index reads");
            let index = ColumnsIndex::parse(&index).expect("the index parses");
            let cells = index
                .parts()
                .map(|(key, part)| {
                    let bytes = read(entry, &part, part.part_path());
                    let cells = ValueCells::decode(&bytes, manifest.region_edge())
                        .expect("the cells decode");
                    (key, cells)
                })
                .collect();
            let key = entry.attributes()[PAINTED_MAP_ATTRIBUTE]
                .as_str()
                .and_then(|key| Uuid::parse_str(key).ok())
                .expect("the section names its painted map");
            painted_map(entry.id(), key, cells)
        })
        .collect();
    Input {
        settings,
        materials,
        painted_maps,
        region_edge: manifest.region_edge(),
    }
}

/// Copies the directory `from`, and everything in it, to `to`.
fn copy_directory(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).expect("the copy is made");
    for entry in std::fs::read_dir(from).expect("the directory lists") {
        let entry = entry.expect("an entry");
        let path = entry.path();
        let target = to.join(entry.file_name());
        if path.is_dir() {
            copy_directory(&path, &target);
        } else {
            std::fs::copy(&path, &target).expect("the file is copied");
        }
    }
}

/// Returns an app reading the world file `name` in `root` through the two
/// steps, resident, run until it's ready or failed, and the terrain it
/// reads.
fn read_through_two_steps(
    root: &Path,
    name: &str,
) -> (App, Terrain<u32>, WorldFileState) {
    let mut app = app_reading(root);
    let kept = Kept::default();
    add_world::<0>(
        &mut app,
        two_steps(name, true, Counts::default(), kept.clone()),
        None,
    );
    app.update();
    let state = until_settled(&mut app, name);
    (app, kept.terrain(), state)
}

/// Asserts that `terrain` gives the voxels and hints `Terrain::precomputed`
/// gives over `result`, at levels 0 and 2, around the surface.
fn assert_reads_as(terrain: &Terrain<u32>, result: PrecomputedTerrain) {
    use bevy_voxel_world::prelude::VoxelWorldGenerator;

    let precomputed = Terrain::precomputed(result, |material| Some(material.id()))
        .expect("the result is accepted");
    for level in [0, 2] {
        for first in chunk_columns(level, FROM, TO) {
            let keys = around_the_surface(&precomputed, level, first);
            assert_same_voxels(terrain, &precomputed, &keys, &format!("level {level}"));
            for key in keys {
                assert_eq!(
                    terrain.fill_hint(key),
                    precomputed.fill_hint(key),
                    "{key:?}"
                );
            }
        }
    }
}

/// The reader must recognize freshly written columns and hint bounds
/// and reproduce the voxels of the precomputed terrain.
#[test]
fn a_world_file_written_from_a_precomputed_terrain_reads_fresh_with_no_refusal() {
    let directory = TemporaryDirectory::new("from_scratch");
    let root = directory.path().join("world");
    let result = precompute(settings(), cells());
    let written = write_world_file(&root, &result, &cells());

    let read = Manifest::parse(
        &WorldFileDirectory::new(&root)
            .read_manifest()
            .expect("the manifest reads"),
    )
    .expect("the manifest parses");
    assert_eq!(read.sections(), written.sections());
    let found = read.precomputed_terrain_for(TERRAIN_ID);
    assert!(
        matches!(
            (found.columns, found.hint_bounds),
            (Precomputed::Fresh(columns), Precomputed::Fresh(bounds))
                if columns.id() == COLUMNS_ID && bounds.id() == HINT_BOUNDS_ID
        ),
        "the precomputed terrain isn't fresh"
    );
    for kind in [COLUMNS_KIND, HINT_BOUNDS_KIND] {
        let entry = read
            .sections()
            .iter()
            .find(|entry| entry.kind() == kind)
            .unwrap();
        let sources: Vec<u64> = entry
            .sources()
            .iter()
            .map(|source| source.section())
            .collect();
        assert_eq!(sources, [TERRAIN_ID, MAP_ID], "{kind}");
    }

    let (_app, terrain, state) = read_through_two_steps(directory.path(), "world");
    assert_eq!(state, WorldFileState::Ready);
    assert_reads_as(&terrain, result);
}

/// The `algorithm_version` attribute is part of the `bvw:terrain`
/// section's hash: the same settings under another version leave the
/// precomputed terrain stale. A terrain entry that names another version
/// than the settings were made under gives no sections.
#[test]
fn the_algorithm_version_is_part_of_the_terrain_sections_hash() {
    let directory = TemporaryDirectory::new("version");
    let result = precompute(settings(), cells());
    let mut manifest = write_world_file(directory.path(), &result, &cells());
    let mut terrain = manifest.section(TERRAIN_ID).unwrap().clone();
    let mut attributes = terrain.attributes().clone();
    attributes.insert(AlgorithmVersion::ATTRIBUTE.into(), Value::from(1));
    terrain.set_attributes(attributes);
    assert_ne!(terrain.hash(), manifest.section(TERRAIN_ID).unwrap().hash());
    manifest.replace_section(terrain.clone()).unwrap();
    let found = manifest.precomputed_terrain_for(TERRAIN_ID);
    assert!(matches!(found.columns, Precomputed::Stale));
    assert!(matches!(found.hint_bounds, Precomputed::Stale));

    let map = manifest.section(MAP_ID).unwrap().clone();
    assert_eq!(
        result
            .sections(COLUMNS_ID, HINT_BOUNDS_ID, [&terrain, &map])
            .unwrap_err(),
        SectionsProblem::AlgorithmVersion {
            named: Some(AlgorithmVersion(1)),
            made: AlgorithmVersion::LATEST,
        }
    );
    let table = manifest.section(MATERIALS_ID).unwrap().clone();
    assert!(matches!(
        result.sections(COLUMNS_ID, HINT_BOUNDS_ID, [&table]),
        Err(SectionsProblem::NotASource {
            section: MATERIALS_ID,
            ..
        })
    ));
}

/// A game that finds a file's columns stale reads the manifest, the
/// settings and the painted maps with the directory reader, outside BVW's
/// loader, precomputes, and writes the result into a copy of the file in a
/// temporary directory, which `WorldFileGenerator` opens like any other.
/// Nothing precomputes the stale file by itself: opening it is refused,
/// naming why.
#[test]
fn a_game_precomputes_a_file_whose_columns_are_stale_into_a_copy() {
    let directory = TemporaryDirectory::new("stale");
    let original = directory.path().join("world");
    let result = precompute(settings(), cells());
    let mut manifest = write_world_file(&original, &result, &cells());

    // The settings change after the columns were precomputed.
    let mut changed = result.settings().clone();
    changed.base_height += 7.0;
    let written = WorldFileDirectory::new(&original);
    manifest
        .replace_section(terrain_entry(&written, &changed))
        .expect("the manifest takes the settings");
    written
        .replace_manifest(&manifest.to_bytes("bvw_terrain's tests"))
        .expect("the manifest is written");

    let (mut app, _, _) = read_through_two_steps(directory.path(), "world");
    let reasons = reasons_of(&mut app, "world");
    assert!(
        matches!(
            &reasons[..],
            [RefusalReason::StalePrecomputedTerrain {
                columns: PrecomputedState::Stale,
                hint_bounds: PrecomputedState::Stale,
                ..
            }]
        ),
        "{reasons:?}"
    );
    assert!(
        reasons[0]
            .to_string()
            .contains("the terrain's precomputed columns and hint bounds are stale"),
        "{}",
        reasons[0]
    );

    let input = read_input(&original);
    assert_eq!(input.settings, changed);
    assert_eq!(input.painted_maps.len(), 1);
    let fresh = run(input);
    let copy = directory.path().join("copy");
    copy_directory(&original, &copy);
    let copied = WorldFileDirectory::new(&copy);
    let mut manifest =
        Manifest::parse(&copied.read_manifest().expect("the copy's manifest reads"))
            .unwrap();
    write_precomputed(&copied, &mut manifest, &fresh);

    let (_app, terrain, state) = read_through_two_steps(directory.path(), "copy");
    assert_eq!(state, WorldFileState::Ready);
    assert_reads_as(&terrain, fresh);
    // The original is as it was.
    let (mut app, _, _) = read_through_two_steps(directory.path(), "world");
    assert_eq!(reasons_of(&mut app, "world").len(), 1);
}

/// Returns the objects that a manifest about to be replaced names, for
/// `WorldFileDirectory::write_object`: none, as every object is new or
/// needs no refreshing.
#[allow(
    clippy::disallowed_types,
    reason = "`write_object` takes a `HashSet`, which it only looks paths up in"
)]
fn none_replaced() -> std::collections::HashSet<String> {
    std::collections::HashSet::new()
}
