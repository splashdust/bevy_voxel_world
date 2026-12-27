//! Tests of several worlds on one world file
//!
//! Each test runs two worlds, [`West`] and [`East`], over `bvw-test://keep`
//! in one app, and observes through the reads the source counted and their
//! order that the worlds share one loaded file, and that the file serves the
//! wanted chunks of both and keeps what the reach of either holds.

use std::path::PathBuf;

use super::super::move_cameras;
use super::fetching::{parts_of, table_of};
use super::*;
use crate::world_file::format::builder::WrittenFiles;

/// A world over `bvw-test://keep`, binding as [`KeepWorld`] does, with one
/// fetch in flight at most, so its reads start in the order it asks for them.
#[derive(Resource, Clone, Default)]
struct West;

/// A second world like [`West`].
#[derive(Resource, Clone, Default)]
struct East;

macro_rules! one_fetch_world {
    ($config:ty) => {
        impl VoxelWorldConfig for $config {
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
                keep_generator().max_fetches(1)
            }
        }
    };
}

one_fetch_world!(West);
one_fetch_world!(East);

/// Returns a camera placement looking down at the level-0 chunk at `chunk`.
fn over_chunk(chunk: IVec3) -> Transform {
    let centre = (chunk * 32 + IVec3::splat(16)).as_vec3();
    Transform::from_translation(centre + Vec3::new(0.0, 10.0, 10.0))
        .looking_at(centre, Vec3::Y)
}

/// Returns an app of the worlds [`West`] and [`East`], with the camera of
/// each over its chunk of `cameras`, reading the world file `files` as
/// `bvw-test://keep`, and the source serving it.
fn two_worlds_serving(files: WrittenFiles, cameras: [IVec3; 2]) -> (App, ScriptedSource) {
    let source = ScriptedSource::default();
    source.insert_world_file("keep", files);
    let mut app = App::new();
    source.register(&mut app);
    let [west, east] = cameras;
    app.add_plugins((
        test_plugins(),
        AssetPlugin::default(),
        VoxelWorldPlugin::<West>::minimal(),
        VoxelWorldPlugin::<East>::minimal(),
    ))
    .add_systems(Startup, move |mut commands: Commands| {
        commands.spawn((
            Camera3d::default(),
            over_chunk(west),
            GlobalTransform::from(over_chunk(west)),
            VoxelWorldCamera::<West>::default(),
        ));
        commands.spawn((
            Camera3d::default(),
            over_chunk(east),
            GlobalTransform::from(over_chunk(east)),
            VoxelWorldCamera::<East>::default(),
        ));
    });
    (app, source)
}

#[test]
fn two_worlds_on_one_path_fetch_and_decode_each_object_once() {
    let files = read_fixture("paletted-none");
    let (mut app, source) = two_worlds_serving(files.clone(), [IVec3::ZERO; 2]);
    until_ready::<West>(&mut app, &[IVec3::ZERO, IVec3::ONE]);
    until_ready::<East>(&mut app, &[IVec3::ZERO, IVec3::ONE]);
    for position in SAMPLED {
        assert_eq!(
            get_voxel::<West>(&mut app, position),
            keep_voxel_bound(position)
        );
        assert_eq!(
            get_voxel::<East>(&mut app, position),
            keep_voxel_bound(position)
        );
    }
    for path in files.keys() {
        assert_eq!(
            source.reads(format!("keep/{path}")),
            1,
            "the reads of {path}"
        );
    }
    assert_eq!(source.all_reads().len(), files.len());
}

#[test]
fn two_worlds_share_the_cap_on_fetches_in_flight() {
    let files = cluster_file(&[IVec3::ZERO]);
    let (mut app, source) = two_worlds_serving(files.clone(), [IVec3::ZERO; 2]);
    let table = table_of(&files);
    for part in parts_of(&files, &table) {
        source.hold(part);
    }
    for _ in 0..60 {
        app.update();
    }
    assert_eq!(source.most_held_reads(), 1);
}

/// Builds a world file of one-chunk regions, a square of 7 by 7 at chunk
/// height 0 around each of `centres`. Each region holds one stone voxel at a
/// place of its own, so no two parts are one object.
fn cluster_file(centres: &[IVec3]) -> WrittenFiles {
    let regions = centres
        .iter()
        .flat_map(|&centre| {
            (-3..=3)
                .flat_map(move |z| (-3..=3).map(move |x| centre + IVec3::new(x, 0, z)))
        })
        .collect();
    builder::build(&WorldFileContent {
        region_edge: 32,
        materials: Some(vec![(STONE, "stone"), (BRASS, "brass")]),
        voxels: Some(VoxelsContent {
            compression: Compression::Deflate,
            regions,
            voxel: Box::new(|position| {
                let region = position.div_euclid(IVec3::splat(32));
                let mark =
                    IVec3::new(region.x.rem_euclid(30), 0, region.z.rem_euclid(30));
                if position.rem_euclid(IVec3::splat(32)) == mark {
                    PaletteEntry::Material(STONE)
                } else {
                    PaletteEntry::Air
                }
            }),
        }),
        ..Default::default()
    })
}

#[test]
fn the_wanted_chunks_of_two_worlds_are_served_in_turn() {
    let west = IVec3::new(-20, 0, 0);
    let east = IVec3::new(20, 0, 0);
    let files = cluster_file(&[west, east]);
    // Parts are named by their content, so the parts of the regions around
    // one camera are those of a file holding only those regions.
    let west_file = cluster_file(&[west]);
    let west_parts: Vec<PathBuf> = parts_of(&west_file, &table_of(&west_file))
        .into_iter()
        .map(PathBuf::from)
        .collect();
    let all_parts: Vec<PathBuf> = parts_of(&files, &table_of(&files))
        .into_iter()
        .map(PathBuf::from)
        .collect();
    assert_eq!(all_parts.len(), 2 * west_parts.len());

    let (mut app, source) = two_worlds_serving(files, [west, east]);
    let region_reads = |source: &ScriptedSource| -> Vec<PathBuf> {
        source
            .read_order()
            .into_iter()
            .filter(|path| all_parts.contains(path))
            .collect()
    };
    update_until(&mut app, "30 regions to be read", |_| {
        region_reads(&source).len() >= 30
    });
    let first = &region_reads(&source)[..30];
    let western = first
        .iter()
        .filter(|path| west_parts.contains(path))
        .count();
    // A world that waited for the other to be served would have none of
    // the first 30, since each camera wants 49 regions.
    assert!(
        (3..=27).contains(&western),
        "{western} of the first 30 regions read are around the camera of West"
    );
}

/// Moves the camera of `C` far from the origin, and runs `app` until the
/// chunk of `C` at the origin despawns.
fn leave<C: VoxelWorldConfig>(app: &mut App) {
    move_cameras::<C>(app, over_chunk(IVec3::new(200, 0, 0)));
    update_until(app, "the chunk at the origin to despawn", |app| {
        chunk_status_of::<C>(app, ChunkKey::new(IVec3::ZERO, 0)).is_none()
    });
    for _ in 0..10 {
        app.update();
    }
}

/// Regenerates the chunks of `C` with a new generator from its config, and
/// runs `app` until its chunks around the origin are ready again.
fn regenerate<C: VoxelWorldConfig>(app: &mut App) {
    crate::test::regenerate_from_config::<C>(app);
    until_ready::<C>(app, &[IVec3::ZERO, IVec3::ONE]);
}

#[test]
fn a_region_stays_while_the_reach_of_either_world_reaches_it() {
    const ORIGIN_REGION: &str =
        "keep/objects/6d7c31f9e886456af68e6c73d9324fa944ab8d91b2f04291dd04fdc679cd16c4.bin";
    for west_leaves in [true, false] {
        let (mut app, source) =
            two_worlds_serving(read_fixture("paletted-none"), [IVec3::ZERO; 2]);
        until_ready::<West>(&mut app, &[IVec3::ZERO, IVec3::ONE]);
        until_ready::<East>(&mut app, &[IVec3::ZERO, IVec3::ONE]);
        if west_leaves {
            leave::<West>(&mut app);
            regenerate::<East>(&mut app);
        } else {
            leave::<East>(&mut app);
            regenerate::<West>(&mut app);
        }
        assert_eq!(
            source.reads(ORIGIN_REGION),
            1,
            "the world that stays keeps the region, with West leaving: {west_leaves}"
        );
    }
}

#[test]
fn the_first_binding_wins_and_a_later_one_is_ignored() {
    for attach_when_ready in [false, true] {
        let (mut app, _) = app_serving::<KeepWorld, _>(read_fixture("paletted-none"));
        app.update();
        if attach_when_ready {
            until_ready::<KeepWorld>(&mut app, &[IVec3::ZERO]);
        }
        // This binding gives stone another index, and leaves brass unbound.
        let mut later = WorldFileGenerator::new("bvw-test://keep", |material| {
            (material.name() == "stone").then_some(7u8)
        });
        later.attach(app.world_mut());
        let file = later.world_file().unwrap();
        update_until(&mut app, "the world file to settle", |_| {
            file.state() != WorldFileState::Loading
        });
        assert_eq!(file.state(), WorldFileState::Ready);
        let materials = file.materials().unwrap();
        assert_eq!(
            (materials.index_of(STONE), materials.index_of(BRASS)),
            (Some(STONE_INDEX), Some(BRASS_INDEX)),
            "attached when ready: {attach_when_ready}"
        );
    }
}
