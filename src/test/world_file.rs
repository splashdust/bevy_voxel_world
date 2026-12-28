//! Tests of world files in a Bevy app
//!
//! Each test serves a world file from a [`ScriptedSource`], under the
//! source name `bvw-test`, to a `minimal()` world whose generator is a
//! [`WorldFileGenerator`]. It observes the world through chunk states,
//! `get_voxel`, the handle of the world file, its messages, and the reads the
//! source counted.

use std::sync::{Arc, Mutex};

use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;

mod coarse;
mod columns;
mod example_file;
mod fallback;
mod fetching;
mod hints;
mod kind_owners;
mod markers;
mod material_set;
mod owned;
mod reload;
mod resident;
mod saving;
mod sharing;

use super::scripted_source::{ScriptedSource, SOURCE};
use super::{chunk_status_of, spawn_camera, test_plugins, update_until};
use crate::prelude::*;
use crate::world_file::format::builder::{self, VoxelsContent, WorldFileContent};
use crate::world_file::format::fixtures::{
    keep_voxel, read_fixture, BRASS, FIXTURES, LAMP, STONE,
};
use crate::world_file::format::paletted::PaletteEntry;
use crate::world_file::format::part_index::PartIndexProblem;
use crate::world_file::format::refusal::RefusalReason as FormatReason;
use crate::world_file::format::{self, Compression, ObjectHash};
use crate::world_file::{
    ContentProblem, MarkerLocation, Refusal, RefusalReason, SectionBlocker,
    WorldFileError, WorldFileGenerator, WorldFileIdentity, WorldFileMaterial,
    WorldFileProblem, WorldFileReady, WorldFileState, WorldFiles,
};
use serde_json::Value;

/// The material index stone binds to, by name.
const STONE_INDEX: u8 = 1;
/// The material index brass binds to, by name.
const BRASS_INDEX: u8 = 2;

/// A world over the world file `bvw-test://keep`, binding its materials by
/// name, streamed three chunks all around the camera.
#[derive(Resource, Clone, Default)]
struct KeepWorld;

impl VoxelWorldConfig for KeepWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        3
    }

    fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
        ChunkSpawnStrategy::Close
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn generator(&self) -> impl VoxelWorldGenerator<u8> {
        keep_generator()
    }
}

/// Returns the record in the format crate of the marker `id` of class `class`
/// at `location`. An unknown location is a `somewhere` key.
fn record_at(
    id: bevy::asset::uuid::Uuid,
    class: &str,
    location: MarkerLocation,
) -> format::markers::MarkerRecord {
    use format::markers;
    let (location, rotation) = match location {
        MarkerLocation::Voxel(voxel) => (markers::MarkerLocation::Voxel(voxel), None),
        MarkerLocation::Range(range) => (
            markers::MarkerLocation::Range(markers::VoxelRange::new(
                range.min, range.max,
            )),
            None,
        ),
        MarkerLocation::Point { pos, rotation } => (
            markers::MarkerLocation::Point(pos.as_dvec3()),
            rotation.map(|rotation| rotation.as_dquat()),
        ),
        MarkerLocation::Unknown => {
            // No edit gives a marker a location a reader doesn't know, so
            // read one.
            let part = serde_json::json!({
                "markers": [{ "id": id.hyphenated().to_string(), "class": class, "somewhere": {} }]
            });
            let part = markers::MarkersPart::parse(part.to_string().as_bytes()).unwrap();
            return part.markers().next().unwrap().clone();
        }
    };
    let mut record = markers::MarkerRecord::new(id, class, location).unwrap();
    record.set_rotation(rotation).unwrap();
    record
}

/// Returns the generator of [`KeepWorld`].
fn keep_generator() -> WorldFileGenerator<u8> {
    WorldFileGenerator::new("bvw-test://keep", |material| match material.name() {
        "stone" => Some(STONE_INDEX),
        "brass" => Some(BRASS_INDEX),
        _ => None,
    })
}

/// [`KeepWorld`], binding materials by material ID to a `u32` index.
#[derive(Resource, Clone, Default)]
struct KeepWorldById;

impl VoxelWorldConfig for KeepWorldById {
    type MaterialIndex = u32;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        3
    }

    fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
        ChunkSpawnStrategy::Close
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn generator(&self) -> impl VoxelWorldGenerator<u32> {
        WorldFileGenerator::new("bvw-test://keep", |material| Some(material.id()))
    }
}

/// Returns an app of world `C`, with the camera near the origin, reading the
/// world file `files` as `bvw-test://keep`, and the source serving it.
fn app_serving<C: VoxelWorldConfig, P: AsRef<str>>(
    files: impl IntoIterator<Item = (P, Vec<u8>)>,
) -> (App, ScriptedSource) {
    let source = ScriptedSource::default();
    source.insert_world_file("keep", files);
    let mut app = App::new();
    source.register(&mut app);
    app.add_plugins((
        test_plugins(),
        AssetPlugin::default(),
        VoxelWorldPlugin::<C>::minimal(),
    ))
    .add_systems(Startup, spawn_camera::<C>);
    (app, source)
}

fn get_voxel<C: VoxelWorldConfig>(
    app: &mut App,
    position: IVec3,
) -> WorldVoxel<C::MaterialIndex> {
    app.world_mut()
        .run_system_once(move |voxel_world: VoxelWorld<C>| {
            voxel_world.get_voxel(position)
        })
        .unwrap()
}

/// Runs `app` until the level-0 chunks at `chunks` are ready.
fn until_ready<C: VoxelWorldConfig>(app: &mut App, chunks: &[IVec3]) {
    update_until(app, "the chunks to be ready", |app| {
        chunks.iter().all(|&chunk| {
            chunk_status_of::<C>(app, ChunkKey::new(chunk, 0)) == Some(ChunkStatus::Ready)
        })
    });
}

/// Returns the voxel of `keep_voxel` at `position`, bound as [`KeepWorld`]
/// binds.
fn keep_voxel_bound(position: IVec3) -> WorldVoxel {
    match keep_voxel(position) {
        PaletteEntry::Unset => WorldVoxel::Unset,
        PaletteEntry::Air => WorldVoxel::Air,
        PaletteEntry::Material(STONE) => WorldVoxel::Solid(STONE_INDEX),
        PaletteEntry::Material(BRASS) => WorldVoxel::Solid(BRASS_INDEX),
        PaletteEntry::Material(id) => panic!("no material {id} in the fixture"),
    }
}

/// Positions in the chunks at the origin and at `(1, 1, 1)`, covering each
/// kind of voxel the fixture holds.
const SAMPLED: [IVec3; 6] = [
    IVec3::new(3, 3, 3),
    IVec3::new(31, 7, 0),
    IVec3::new(5, 8, 20),
    IVec3::new(40, 40, 40),
    IVec3::new(63, 32, 32),
    IVec3::new(20, 31, 31),
];

#[test]
fn a_world_file_streams_its_authored_voxels_through_the_asset_source() {
    for fixture in ["paletted-none", "paletted-deflate"] {
        let (mut app, _) = app_serving::<KeepWorld, _>(read_fixture(fixture));
        until_ready::<KeepWorld>(&mut app, &[IVec3::ZERO, IVec3::ONE]);
        for position in SAMPLED {
            assert_eq!(
                get_voxel::<KeepWorld>(&mut app, position),
                keep_voxel_bound(position),
                "{fixture} at {position}"
            );
        }
    }
}

#[test]
fn materials_bind_by_material_id_as_well_as_by_name() {
    let (mut app, _) = app_serving::<KeepWorldById, _>(read_fixture("paletted-none"));
    until_ready::<KeepWorldById>(&mut app, &[IVec3::ZERO, IVec3::ONE]);
    assert_eq!(
        get_voxel::<KeepWorldById>(&mut app, IVec3::new(3, 3, 3)),
        WorldVoxel::Solid(STONE)
    );
    assert_eq!(
        get_voxel::<KeepWorldById>(&mut app, IVec3::new(40, 40, 40)),
        WorldVoxel::Solid(BRASS)
    );
}

#[test]
fn unlisted_regions_read_unset_and_are_never_fetched() {
    let (mut app, source) = app_serving::<KeepWorld, _>(read_fixture("paletted-none"));
    // The chunk at x = -1 is in the unlisted region at x = -1.
    until_ready::<KeepWorld>(&mut app, &[IVec3::ZERO, IVec3::new(-1, 0, 0)]);
    assert_eq!(
        get_voxel::<KeepWorld>(&mut app, IVec3::new(-3, 3, 3)),
        WorldVoxel::Unset
    );
    let fixture_files = read_fixture("paletted-none");
    for path in source.all_reads().keys() {
        let relative = path.strip_prefix("keep").unwrap().to_str().unwrap();
        assert!(
            fixture_files.contains_key(relative),
            "{} isn't a file of the world file",
            path.display()
        );
    }
}

#[test]
fn every_file_is_read_once_with_no_meta_requests() {
    let (mut app, source) = app_serving::<KeepWorld, _>(read_fixture("paletted-none"));
    until_ready::<KeepWorld>(&mut app, &[IVec3::ZERO, IVec3::ONE]);
    for _ in 0..10 {
        app.update();
    }
    let files = read_fixture("paletted-none");
    for path in files.keys() {
        assert_eq!(
            source.reads(format!("keep/{path}")),
            1,
            "the reads of {path}"
        );
    }
    assert_eq!(source.all_reads().len(), files.len());
    assert_eq!(source.meta_reads(), 0);
}

/// Builds a world file of two regions at `[-1, 0, 0]` and `[0, 0, 0]` holding
/// the same voxels, so their parts are one object.
fn twin_regions() -> builder::WrittenFiles {
    builder::build(&WorldFileContent {
        materials: Some(vec![(STONE, "stone"), (BRASS, "brass")]),
        voxels: Some(VoxelsContent {
            compression: Compression::Deflate,
            regions: vec![IVec3::new(-1, 0, 0), IVec3::ZERO],
            voxel: Box::new(|position| {
                keep_voxel(position.rem_euclid(IVec3::splat(128)))
            }),
        }),
        ..Default::default()
    })
}

#[test]
fn regions_with_identical_parts_are_fetched_once_and_both_show() {
    let files = twin_regions();
    let parts: Vec<_> = files
        .keys()
        .filter(|path| path.ends_with(".bin"))
        .cloned()
        .collect();
    let (mut app, source) = app_serving::<KeepWorld, _>(files);
    until_ready::<KeepWorld>(&mut app, &[IVec3::ZERO, IVec3::new(-1, 0, 0)]);
    assert_eq!(
        get_voxel::<KeepWorld>(&mut app, IVec3::new(3, 3, 3)),
        WorldVoxel::Solid(STONE_INDEX)
    );
    assert_eq!(
        get_voxel::<KeepWorld>(&mut app, IVec3::new(-3, 3, 3)),
        WorldVoxel::Solid(STONE_INDEX)
    );
    // The material table and the one region part.
    assert_eq!(parts.len(), 2);
    for part in parts {
        assert_eq!(
            source.reads(format!("keep/{part}")),
            1,
            "the reads of {part}"
        );
    }
}

/// What a system saw of the handle when it read `WorldFileReady`.
#[derive(Clone, Debug, PartialEq)]
struct SeenAtReady {
    path: String,
    state: WorldFileState,
    identity: Option<WorldFileIdentity>,
    materials: Vec<(u32, String, u8)>,
    bounds: Option<VoxelRange>,
}

/// Records the handle as each `WorldFileReady` finds it.
fn record_ready(app: &mut App) -> Arc<Mutex<Vec<SeenAtReady>>> {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let record = seen.clone();
    app.add_systems(
        Update,
        move |mut ready: MessageReader<WorldFileReady>, files: WorldFiles<u8>| {
            for message in ready.read() {
                let file = files.get(message.path.clone()).unwrap();
                let materials = file.materials().unwrap();
                record.lock().unwrap().push(SeenAtReady {
                    path: message.path.to_string(),
                    state: file.state(),
                    identity: file.identity(),
                    materials: materials
                        .iter()
                        .map(|(material, index)| {
                            (material.id(), material.name().into(), index)
                        })
                        .collect(),
                    bounds: file.bounds(),
                });
            }
        },
    );
    seen
}

#[test]
fn ready_is_sent_once_and_the_handle_shows_the_file_when_it_is_read() {
    let (mut app, _) = app_serving::<KeepWorld, _>(read_fixture("paletted-none"));
    let seen = record_ready(&mut app);
    update_until(&mut app, "the world file to be ready", |_| {
        !seen.lock().unwrap().is_empty()
    });
    for _ in 0..10 {
        app.update();
    }

    let identity = FIXTURES[1].identity.parse().unwrap();
    let seen = seen.lock().unwrap();
    assert_eq!(
        *seen,
        [SeenAtReady {
            path: format!("{SOURCE}://keep"),
            state: WorldFileState::Ready,
            identity: Some(identity),
            materials: vec![
                (STONE, "stone".into(), STONE_INDEX),
                (BRASS, "brass".into(), BRASS_INDEX)
            ],
            bounds: Some(VoxelRange::new(IVec3::ZERO, IVec3::splat(128))),
        }]
    );
}

#[test]
fn a_world_file_with_no_sections_is_ready_with_no_bounds_and_reads_unset() {
    let (mut app, _) = app_serving::<KeepWorld, _>(read_fixture("format-1"));
    let seen = record_ready(&mut app);
    until_ready::<KeepWorld>(&mut app, &[IVec3::ZERO]);
    assert_eq!(
        get_voxel::<KeepWorld>(&mut app, IVec3::new(3, 3, 3)),
        WorldVoxel::Unset
    );
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].bounds, None);
    assert!(seen[0].materials.is_empty());
}

#[test]
fn the_handle_is_found_by_any_spelling_of_the_path_and_through_the_generator() {
    let (mut app, _) = app_serving::<KeepWorld, _>(read_fixture("paletted-none"));
    app.update();
    let found = app
        .world_mut()
        .run_system_once(|files: WorldFiles<u8>| {
            [
                files
                    .get("bvw-test://keep")
                    .map(|file| file.path().to_string()),
                files
                    .get("bvw-test://./keep")
                    .map(|file| file.path().to_string()),
                files
                    .get("bvw-test://other")
                    .map(|file| file.path().to_string()),
            ]
        })
        .unwrap();
    assert_eq!(
        found,
        [
            Some("bvw-test://keep".into()),
            Some("bvw-test://keep".into()),
            None
        ]
    );
}

#[test]
fn the_generator_gives_the_handle_of_its_file_once_attached() {
    let (mut app, _) = app_serving::<KeepWorld, _>(read_fixture("paletted-none"));
    app.update();
    let mut generator = WorldFileGenerator::new("bvw-test://keep", |_| Some(0u8));
    assert!(generator.world_file().is_none());
    generator.attach(app.world_mut());
    update_until(&mut app, "the world file to be ready", |_| {
        generator.world_file().unwrap().state() == WorldFileState::Ready
    });
    assert_eq!(
        generator
            .world_file()
            .unwrap()
            .materials()
            .unwrap()
            .index_of(BRASS),
        Some(BRASS_INDEX),
        "the generator shares the file the world opened, with its binding"
    );
}

/// Returns the files of the fixture `name`, without those whose path ends
/// with `suffix`.
fn fixture_without(name: &str, suffix: &str) -> builder::WrittenFiles {
    let mut files = read_fixture(name);
    files.retain(|path, _| !path.ends_with(suffix));
    files
}

#[test]
fn voxels_require_the_material_table_even_if_it_says_it_is_optional() {
    let mut files = fixture_without(
        "paletted-none",
        "595a5448919c4e9e7f0d2a9aa3c8bace90bf3b6df0e41f2796606c01f75a05e0.bin",
    );
    edit_manifest(&mut files, |m| sections(m)[0]["required"] = false.into());
    let (mut app, _) = app_serving::<KeepWorld, _>(files);
    let WorldFileState::Failed(WorldFileProblem::ObjectFailed(failure)) =
        until_settled(&mut app)
    else {
        panic!("the voxels loaded without their table");
    };
    assert_eq!(failure.section, Some(1));
}

#[test]
fn a_sectionless_world_may_use_a_region_edge_too_wide_for_paletted_voxels() {
    let files = builder::build(&WorldFileContent {
        region_edge: 32768,
        ..Default::default()
    });
    let (mut app, _) = app_serving::<KeepWorld, _>(files);
    assert_eq!(until_settled(&mut app), WorldFileState::Ready);
}

#[test]
fn every_chunk_waits_for_data_until_the_material_table_is_bound() {
    let table = "595a5448919c4e9e7f0d2a9aa3c8bace90bf3b6df0e41f2796606c01f75a05e0.bin";
    let (mut app, _) =
        app_serving::<KeepWorld, _>(fixture_without("paletted-none", table));
    let far_from_the_region = ChunkKey::new(IVec3::new(-3, 0, 0), 0);
    for _ in 0..30 {
        app.update();
    }
    assert_eq!(
        chunk_status_of::<KeepWorld>(&mut app, far_from_the_region),
        Some(ChunkStatus::Pending)
    );

    let (mut app, _) = app_serving::<KeepWorld, _>(read_fixture("paletted-none"));
    until_ready::<KeepWorld>(&mut app, &[far_from_the_region.position]);
}

#[test]
fn a_chunk_whose_region_is_not_in_waits_for_data_and_is_never_unauthored() {
    let region = "6d7c31f9e886456af68e6c73d9324fa944ab8d91b2f04291dd04fdc679cd16c4.bin";
    let (mut app, _) =
        app_serving::<KeepWorld, _>(fixture_without("paletted-none", region));
    let far_from_the_region = IVec3::new(-3, 0, 0);
    until_ready::<KeepWorld>(&mut app, &[far_from_the_region]);
    for _ in 0..30 {
        app.update();
    }
    assert_eq!(
        chunk_status_of::<KeepWorld>(&mut app, ChunkKey::new(IVec3::ZERO, 0)),
        Some(ChunkStatus::Pending)
    );
}

#[test]
fn an_identity_displays_parses_and_serialises_as_lowercase_hex() {
    let hex = FIXTURES[1].identity;
    let identity: WorldFileIdentity = hex.parse().unwrap();
    assert_eq!(identity.to_string(), hex);
    assert!(hex.to_uppercase().parse::<WorldFileIdentity>().is_err());
    assert!("not hex".parse::<WorldFileIdentity>().is_err());

    let json = serde_json::to_string(&identity).unwrap();
    assert_eq!(json, format!("\"{hex}\""));
    assert_eq!(
        serde_json::from_str::<WorldFileIdentity>(&json).unwrap(),
        identity
    );
}

/// How a [`FileWorld`] binds the materials of its world file.
trait Binding: Send + Sync + 'static {
    fn bind(material: &WorldFileMaterial) -> Option<u8>;
}

/// Binds no material.
struct BindNothing;

impl Binding for BindNothing {
    fn bind(_: &WorldFileMaterial) -> Option<u8> {
        None
    }
}

/// The material index a [`StandIn`] binding gives every material but stone.
const STAND_IN_INDEX: u8 = 9;

/// Binds stone by name, and every other material to a stand-in.
struct StandIn;

impl Binding for StandIn {
    fn bind(material: &WorldFileMaterial) -> Option<u8> {
        match material.name() {
            "stone" => Some(STONE_INDEX),
            _ => Some(STAND_IN_INDEX),
        }
    }
}

/// [`KeepWorld`], binding its materials with `B`.
#[derive(Resource)]
struct FileWorld<B>(std::marker::PhantomData<B>);

impl<B> Clone for FileWorld<B> {
    fn clone(&self) -> Self {
        Self(std::marker::PhantomData)
    }
}

impl<B> Default for FileWorld<B> {
    fn default() -> Self {
        Self(std::marker::PhantomData)
    }
}

impl<B: Binding> VoxelWorldConfig for FileWorld<B> {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        3
    }

    fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
        ChunkSpawnStrategy::Close
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn generator(&self) -> impl VoxelWorldGenerator<u8> {
        WorldFileGenerator::new("bvw-test://keep", B::bind)
    }
}

/// Records every [`WorldFileError`] as it is read.
fn record_errors(app: &mut App) -> Arc<Mutex<Vec<WorldFileError>>> {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let record = seen.clone();
    app.add_systems(Update, move |mut errors: MessageReader<WorldFileError>| {
        record.lock().unwrap().extend(errors.read().cloned());
    });
    seen
}

/// Returns the state of the world file `bvw-test://keep`.
fn state_of(app: &mut App) -> WorldFileState {
    app.world_mut()
        .run_system_once(|files: WorldFiles<u8>| {
            files.get("bvw-test://keep").unwrap().state()
        })
        .unwrap()
}

/// Runs `app` until its world file is no longer loading, and returns its
/// state.
fn until_settled(app: &mut App) -> WorldFileState {
    update_until(app, "the world file to be ready or failed", |app| {
        state_of(app) != WorldFileState::Loading
    });
    state_of(app)
}

/// Returns the refusal of the failed world file of `app`.
fn refusal_of(app: &mut App) -> Refusal {
    match until_settled(app) {
        WorldFileState::Failed(WorldFileProblem::Refused(refusal)) => refusal,
        other => panic!("the world file is {other:?}, not refused"),
    }
}

/// Rewrites the manifest of `files` with `edit`.
fn edit_manifest(files: &mut builder::WrittenFiles, edit: impl FnOnce(&mut Value)) {
    let mut manifest: Value = serde_json::from_slice(&files["manifest.json"]).unwrap();
    edit(&mut manifest);
    files.insert(
        "manifest.json".into(),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    );
}

/// Returns the section entries of a manifest.
fn sections(manifest: &mut Value) -> &mut Vec<Value> {
    manifest["sections"].as_array_mut().unwrap()
}

/// Changes the size of the first part of `kind` without changing the part or
/// its hash. The new index itself still verifies.
fn misstate_part_size(files: &mut builder::WrittenFiles, kind: &str) {
    let mut manifest: Value = serde_json::from_slice(&files["manifest.json"]).unwrap();
    let section = sections(&mut manifest)
        .iter_mut()
        .find(|entry| entry["kind"] == kind)
        .unwrap();
    let index = &mut section["index"];
    let old = index["hash"].as_str().unwrap();
    let mut parts: Value =
        serde_json::from_slice(&files[&format!("objects/{old}.json")]).unwrap();
    let size = &mut parts["parts"][0]["size"];
    *size = (size.as_u64().unwrap() + 1).into();
    let bytes = serde_json::to_vec(&parts).unwrap();
    let hash = ObjectHash::of(&bytes).to_string();
    index["hash"] = hash.clone().into();
    index["size"] = bytes.len().into();
    files.insert(format!("objects/{hash}.json"), bytes);
    files.insert(
        "manifest.json".into(),
        serde_json::to_vec(&manifest).unwrap(),
    );
}

/// Returns the entry of the voxels of the paletted fixtures.
fn voxel_entry(manifest: &mut Value) -> Value {
    sections(manifest)
        .iter()
        .find(|entry| entry["kind"] == "bvw:voxels")
        .unwrap()
        .clone()
}

/// Asserts that the world of `app` shows nothing of its world file: the
/// chunk at the origin and a chunk in an unlisted region both wait for data.
fn assert_waits_for_data<C: VoxelWorldConfig>(app: &mut App) {
    for _ in 0..30 {
        app.update();
    }
    for chunk in [IVec3::ZERO, IVec3::new(-3, 0, 0)] {
        assert_eq!(
            chunk_status_of::<C>(app, ChunkKey::new(chunk, 0)),
            Some(ChunkStatus::Pending),
            "the chunk at {chunk}"
        );
    }
}

#[test]
fn a_refused_file_fails_lists_every_unbound_material_and_answers_no_chunk() {
    let (mut app, _) =
        app_serving::<FileWorld<BindNothing>, _>(read_fixture("paletted-none"));
    let errors = record_errors(&mut app);
    let refusal = refusal_of(&mut app);
    assert_eq!(
        refusal.reasons,
        [
            RefusalReason::UnboundMaterial {
                id: STONE,
                name: "stone".into()
            },
            RefusalReason::UnboundMaterial {
                id: BRASS,
                name: "brass".into()
            },
        ]
    );
    assert_waits_for_data::<FileWorld<BindNothing>>(&mut app);

    let errors = errors.lock().unwrap();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(errors[0].path.to_string(), format!("{SOURCE}://keep"));
    assert_eq!(errors[0].error, WorldFileProblem::Refused(refusal.clone()));
    let shown = errors[0].error.to_string();
    let manifest: Value =
        serde_json::from_slice(&read_fixture("paletted-none")["manifest.json"]).unwrap();
    let writer = manifest["writer"].as_str().unwrap();
    assert!(shown.contains(&format!("written by {writer},")), "{shown}");
    assert!(shown.contains("\"brass\", ID 300"), "{shown}");
}

#[test]
fn a_newer_format_version_is_refused_alone_naming_both_versions_and_the_writer() {
    let mut files = read_fixture("paletted-none");
    edit_manifest(&mut files, |manifest| {
        manifest["format_version"] = 2.into();
        manifest["writer"] = "SomeEditor 3.0".into();
        manifest["hash_algorithm"] = "sha-9".into();
    });
    let (mut app, _) = app_serving::<KeepWorld, _>(files);
    let refusal = refusal_of(&mut app);
    assert_eq!(
        refusal.reasons,
        [RefusalReason::Format(FormatReason::NewerFormat {
            needs: 2,
            reads: 1
        })]
    );
    assert_eq!(
        refusal.to_string(),
        "written by SomeEditor 3.0, refused: The manifest: its `format_version` is 2, newer \
         than the 1 this reader reads"
    );
}

#[test]
fn reasons_from_the_manifest_and_the_binding_collect_into_one_refusal() {
    let grid = "7c9e6679-7425-40de-944b-e07fc1f90ae7";
    let mut files = read_fixture("paletted-none");
    edit_manifest(&mut files, |manifest| {
        let mut elsewhere = voxel_entry(manifest);
        elsewhere["id"] = 3.into();
        elsewhere["attributes"] = serde_json::json!({ "grid": grid });
        sections(manifest).push(elsewhere);
    });
    let (mut app, _) = app_serving::<FileWorld<BindNothing>, _>(files);
    let errors = record_errors(&mut app);
    let refusal = refusal_of(&mut app);
    assert_eq!(
        refusal.reasons,
        [
            RefusalReason::Format(FormatReason::UnusableSection {
                section: 3,
                kind: "bvw:voxels".into(),
                blockers: vec![SectionBlocker::Grid(grid.into())],
            }),
            RefusalReason::UnboundMaterial {
                id: STONE,
                name: "stone".into()
            },
            RefusalReason::UnboundMaterial {
                id: BRASS,
                name: "brass".into()
            },
        ]
    );
    for _ in 0..10 {
        app.update();
    }
    assert_eq!(errors.lock().unwrap().len(), 1);
}

#[test]
fn two_source_voxels_sections_on_the_grid_of_the_world_refuse_the_file() {
    let mut files = read_fixture("paletted-none");
    edit_manifest(&mut files, |manifest| {
        let mut second = voxel_entry(manifest);
        second["id"] = 3.into();
        second["required"] = false.into();
        sections(manifest).push(second);
    });
    let (mut app, _) = app_serving::<KeepWorld, _>(files);
    assert_eq!(
        refusal_of(&mut app).reasons,
        [RefusalReason::Format(FormatReason::TwoVoxelSources {
            grid: None,
            sections: vec![2, 3],
        })]
    );
    assert_waits_for_data::<KeepWorld>(&mut app);
}

#[test]
fn a_binding_that_returns_a_stand_in_loads_the_file() {
    let (mut app, _) =
        app_serving::<FileWorld<StandIn>, _>(read_fixture("paletted-none"));
    until_ready::<FileWorld<StandIn>>(&mut app, &[IVec3::ZERO, IVec3::ONE]);
    assert_eq!(
        get_voxel::<FileWorld<StandIn>>(&mut app, IVec3::new(3, 3, 3)),
        WorldVoxel::Solid(STONE_INDEX)
    );
    assert_eq!(
        get_voxel::<FileWorld<StandIn>>(&mut app, IVec3::new(40, 40, 40)),
        WorldVoxel::Solid(STAND_IN_INDEX)
    );
    assert_eq!(state_of(&mut app), WorldFileState::Ready);
}

#[test]
fn required_true_on_a_section_of_an_owners_kind_reads_as_optional() {
    let mut files = read_fixture("paletted-none");
    edit_manifest(&mut files, |manifest| {
        sections(manifest).push(serde_json::json!({
            "id": 9, "kind": "mygame:weather", "encoding": "mygame:clouds",
            "compression": "zstd", "required": true,
            "part": { "hash": "dcb241cc4d76d7b1b33a6dae3f1ae8e5fcddddf2664271abcdb156364ebd5df7",
                      "size": 1 }
        }));
    });
    let (mut app, _) = app_serving::<KeepWorld, _>(files);
    assert_eq!(until_settled(&mut app), WorldFileState::Ready);
    until_ready::<KeepWorld>(&mut app, &[IVec3::ZERO]);
}

/// Returns the files of the fixture `paletted-none`, with the part index of
/// its voxels listing the region at the origin twice, and with the voxels
/// section `required` or not.
fn with_a_repeated_key(required: bool) -> builder::WrittenFiles {
    let mut files = read_fixture("paletted-none");
    let mut manifest: Value = serde_json::from_slice(&files["manifest.json"]).unwrap();
    let index = voxel_entry(&mut manifest)["index"]["hash"]
        .as_str()
        .unwrap()
        .to_owned();
    let mut parts: Value =
        serde_json::from_slice(&files[&format!("objects/{index}.json")]).unwrap();
    let part = parts["parts"][0].clone();
    parts["parts"].as_array_mut().unwrap().push(part);
    let bytes = serde_json::to_vec(&parts).unwrap();
    let hash = ObjectHash::of(&bytes).to_string();
    let size = bytes.len();
    files.insert(format!("objects/{hash}.json"), bytes);
    edit_manifest(&mut files, |manifest| {
        for entry in sections(manifest) {
            if entry["kind"] == "bvw:voxels" {
                entry["required"] = required.into();
                entry["index"]["hash"] = hash.clone().into();
                entry["index"]["size"] = size.into();
            }
        }
    });
    files
}

#[test]
fn a_malformed_part_index_of_required_voxels_refuses_the_file() {
    let (mut app, _) = app_serving::<KeepWorld, _>(with_a_repeated_key(true));
    let refusal = refusal_of(&mut app);
    assert!(
        matches!(
            refusal.reasons.as_slice(),
            [RefusalReason::Format(FormatReason::MalformedPartIndex {
                section: 2,
                problem: PartIndexProblem::RegionTwice(_),
            })]
        ),
        "{refusal}"
    );
}

#[test]
fn a_malformed_part_index_of_optional_voxels_is_reported_and_the_file_loads_without_them()
{
    let (mut app, _) = app_serving::<KeepWorld, _>(with_a_repeated_key(false));
    let errors = record_errors(&mut app);
    assert_eq!(until_settled(&mut app), WorldFileState::Ready);
    until_ready::<KeepWorld>(&mut app, &[IVec3::ZERO]);
    assert_eq!(
        get_voxel::<KeepWorld>(&mut app, IVec3::new(3, 3, 3)),
        WorldVoxel::Unset
    );
    let errors = errors.lock().unwrap();
    let [error] = errors.as_slice() else {
        panic!("one error, not {errors:?}");
    };
    let WorldFileProblem::Reported(report) = &error.error else {
        panic!("a content report, not {error:?}");
    };
    assert_eq!(report.section, 2);
    assert!(matches!(
        report.problem,
        ContentProblem::MalformedPartIndex(PartIndexProblem::RegionTwice(_))
    ));
}

#[test]
fn the_fields_of_the_manifest_and_of_each_material_are_read_through_the_handle() {
    let (mut app, _) = app_serving::<KeepWorldById, _>(read_fixture("materials"));
    update_until(&mut app, "the world file to be ready", |app| {
        app.world_mut()
            .run_system_once(|files: WorldFiles<u32>| {
                files.get("bvw-test://keep").unwrap().state() == WorldFileState::Ready
            })
            .unwrap()
    });
    let (title, flicker, lamp) = app
        .world_mut()
        .run_system_once(|files: WorldFiles<u32>| {
            let file = files.get("bvw-test://keep").unwrap();
            let materials = file.materials().unwrap();
            let (lamp, _) = materials
                .iter()
                .find(|(material, _)| material.id() == LAMP)
                .unwrap();
            (
                file.fields().unwrap(),
                lamp.field::<bool>("mygame:flicker"),
                (
                    lamp.name().to_owned(),
                    lamp.emission(),
                    lamp.light_color(),
                    lamp.namespaced_fields().len(),
                    lamp.field::<bool>("mygame:absent").is_none(),
                ),
            )
        })
        .unwrap();
    assert!(
        title.is_empty(),
        "the materials fixture has no manifest fields"
    );
    assert!(flicker.unwrap().unwrap());
    assert_eq!(
        lamp,
        ("lamp".into(), Some(12.0), Some([1.0, 0.6, 0.2]), 1, true)
    );

    let (mut app, _) = app_serving::<KeepWorld, _>(read_fixture("format-1"));
    until_settled(&mut app);
    let (title, wrong_type) = app
        .world_mut()
        .run_system_once(|files: WorldFiles<u8>| {
            let file = files.get("bvw-test://keep").unwrap();
            (
                file.field::<String>("mygame:title"),
                file.field::<u32>("mygame:title"),
            )
        })
        .unwrap();
    assert_eq!(title.unwrap().unwrap(), "The Keep");
    assert!(wrong_type.unwrap().is_err());
}

#[test]
fn materials_and_images_load_with_no_error_and_leave_the_binding_alone() {
    for fixture in ["images", "material-looks"] {
        let (mut app, _) = app_serving::<KeepWorldById, _>(read_fixture(fixture));
        let errors = record_errors(&mut app);
        let state = |app: &mut App| {
            app.world_mut()
                .run_system_once(|files: WorldFiles<u32>| {
                    files.get("bvw-test://keep").unwrap().state()
                })
                .unwrap()
        };
        update_until(&mut app, "the world file to settle", |app| {
            state(app) != WorldFileState::Loading
        });
        assert_eq!(state(&mut app), WorldFileState::Ready, "{fixture}");
        let errors = errors.lock().unwrap();
        assert!(errors.is_empty(), "{fixture}: {errors:?}");
        let bound = app
            .world_mut()
            .run_system_once(|files: WorldFiles<u32>| {
                let file = files.get("bvw-test://keep").unwrap();
                let mut bound: Vec<_> = file
                    .materials()
                    .map(|materials| {
                        materials
                            .iter()
                            .map(|(material, index)| (material.name().to_owned(), index))
                            .collect()
                    })
                    .unwrap_or_default();
                bound.sort_by_key(|(_, index)| *index);
                bound
            })
            .unwrap();
        let expected: &[(&str, u32)] = match fixture {
            "images" => &[],
            _ => &[
                ("stone", 0),
                ("grass", 1),
                ("leaves", 2),
                ("glass", 3),
                ("stained glass", 4),
            ],
        };
        let expected: Vec<_> = expected
            .iter()
            .map(|(name, index)| (name.to_string(), *index))
            .collect();
        assert_eq!(bound, expected, "{fixture}");
    }
}

/// The light test: a world over a world file whose lamp suggests light, which
/// gives off light only once the game adopts the suggestion.
#[cfg(feature = "light_propagation")]
mod suggested_light {
    use super::*;
    use crate::world_file::format::fixtures::lamp_fields;

    /// The material index the lamp binds to.
    const LAMP_INDEX: u8 = 3;

    /// Where the world file puts its lamp.
    const LAMP_AT: IVec3 = IVec3::splat(16);

    /// A world over a world file of air with one lamp in it, lit by voxel
    /// light only, with the emissive materials of `emissive`.
    #[derive(Resource, Clone, Default)]
    struct LampFile {
        emissive: Vec<(u8, Emission)>,
    }

    impl VoxelWorldConfig for LampFile {
        type MaterialIndex = u8;
        type ChunkUserBundle = ();

        fn spawning_distance(&self) -> u32 {
            1
        }

        fn generator(&self) -> impl VoxelWorldGenerator<u8> {
            WorldFileGenerator::new("bvw-test://keep", |material| match material.name() {
                "stone" => Some(STONE_INDEX),
                "lamp" => Some(LAMP_INDEX),
                _ => None,
            })
        }

        fn light_propagation(&self) -> Option<LightPropagation> {
            Some(LightPropagation {
                sky: Sky::Off,
                sky_fill: None,
                ..default()
            })
        }

        fn emissive_materials(&self) -> Vec<(u8, Emission)> {
            self.emissive.clone()
        }
    }

    fn lamp_in_air() -> builder::WrittenFiles {
        builder::build(&lamp_in_air_content())
    }

    /// Returns the content of [`lamp_in_air`].
    fn lamp_in_air_content() -> WorldFileContent {
        WorldFileContent {
            materials: Some(vec![(STONE, "stone"), (LAMP, "lamp")]),
            material_fields: vec![(LAMP, lamp_fields())],
            voxels: Some(VoxelsContent {
                compression: Compression::None,
                regions: vec![IVec3::ZERO],
                voxel: Box::new(|position| {
                    if position == LAMP_AT {
                        PaletteEntry::Material(LAMP)
                    } else {
                        PaletteEntry::Air
                    }
                }),
            }),
            ..Default::default()
        }
    }

    /// Runs `app` until the chunk at the origin is ready and the light has
    /// stayed settled for three frames, then returns the voxel light beside
    /// the lamp.
    fn settled_light_beside_the_lamp(app: &mut App) -> f32 {
        let mut settled_frames = 0;
        update_until(app, "the light to settle", |app| {
            let settled = chunk_status_of::<LampFile>(app, ChunkKey::new(IVec3::ZERO, 0))
                == Some(ChunkStatus::Ready)
                && app
                    .world_mut()
                    .run_system_once(|world: VoxelWorld<LampFile>| {
                        world.light_is_settled()
                    })
                    .unwrap();
            settled_frames = if settled { settled_frames + 1 } else { 0 };
            settled_frames >= 3
        });
        app.world_mut()
            .run_system_once(|world: VoxelWorld<LampFile>| {
                world.light_at(LAMP_AT + IVec3::X)
            })
            .unwrap()
            .expect("light beside the lamp")
            .voxel
    }

    #[test]
    fn the_suggested_emission_of_a_file_lights_nothing_until_the_game_adopts_it() {
        let (mut app, _) = app_serving::<LampFile, _>(lamp_in_air());
        assert_eq!(settled_light_beside_the_lamp(&mut app), 0.0);

        let emissive = app
            .world_mut()
            .run_system_once(|files: WorldFiles<u8>| {
                let file = files.get("bvw-test://keep").unwrap();
                file.materials().unwrap().emissive_materials()
            })
            .unwrap();
        assert_eq!(
            emissive,
            [(
                LAMP_INDEX,
                Emission::level(12.0).with_color(Color::linear_rgb(1.0, 0.6, 0.2))
            )]
        );
        app.world_mut().resource_mut::<LampFile>().emissive = emissive;
        assert_eq!(settled_light_beside_the_lamp(&mut app), 11.0);
    }

    #[test]
    fn materials_bound_to_one_index_take_the_emission_of_the_lowest_material_id() {
        // A second lamp, ID 2, bound to the same index, suggests another level.
        let files = builder::build(&WorldFileContent {
            materials: Some(vec![(STONE, "stone"), (2, "lamp"), (LAMP, "lamp7")]),
            material_fields: vec![
                (2, vec![("emission", Value::from(5))]),
                (LAMP, lamp_fields()),
            ],
            ..lamp_in_air_content()
        });
        let (mut app, _) = app_serving::<FileWorld<StandIn>, _>(files);
        assert_eq!(until_settled(&mut app), WorldFileState::Ready);
        let emissive = app
            .world_mut()
            .run_system_once(|files: WorldFiles<u8>| {
                let file = files.get("bvw-test://keep").unwrap();
                file.materials().unwrap().emissive_materials()
            })
            .unwrap();
        assert_eq!(emissive, [(STAND_IN_INDEX, Emission::level(5.0))]);
    }
}
