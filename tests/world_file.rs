//! World files loaded end to end
//!
//! These tests read the `paletted-deflate` fixture, from the package of
//! `bvw_world_file`, through the file asset source of Bevy, headless, with only
//! the public API of the crate. One checks that its authored voxels show in a
//! `minimal()` world that streams chunks around a camera. The other, with
//! `sub_grids`, lifts authored voxels out of a `minimal()` world with no
//! camera, which holds the file resident, as a headless server does.

use std::time::{Duration, Instant};

use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;
use bevy_voxel_world::prelude::*;
use bevy_voxel_world::world_file::{WorldFileGenerator, WorldFileState, WorldFiles};
use bvw_world_file::fixtures::fixtures_dir;

#[derive(Resource, Clone, Default)]
struct Keep;

impl VoxelWorldConfig for Keep {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        2
    }

    fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
        ChunkSpawnStrategy::Close
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn generator(&self) -> impl VoxelWorldGenerator<u8> {
        WorldFileGenerator::new("paletted-deflate", |material| match material.name() {
            "stone" => Some(1),
            "brass" => Some(2),
            _ => None,
        })
    }
}

fn get_voxel(app: &mut App, position: IVec3) -> WorldVoxel {
    app.world_mut()
        .run_system_once(move |world: VoxelWorld<Keep>| world.get_voxel(position))
        .unwrap()
}

#[test]
fn a_fixture_loads_end_to_end_through_the_file_asset_source() {
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        AssetPlugin {
            file_path: fixtures_dir().to_string_lossy().into_owned(),
            ..default()
        },
        VoxelWorldPlugin::<Keep>::minimal(),
    ))
    .add_systems(Startup, |mut commands: Commands| {
        let transform = Transform::from_xyz(10.0, 10.0, 10.0);
        commands.spawn((
            Camera3d::default(),
            transform,
            GlobalTransform::from(transform),
            VoxelWorldCamera::<Keep>::default(),
        ));
    });

    let origin = ChunkKey::new(IVec3::ZERO, 0);
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        app.update();
        let ready = app
            .world_mut()
            .run_system_once(move |world: VoxelWorld<Keep>| {
                world.chunk_state(origin) == Some(ChunkStatus::Ready)
            })
            .unwrap();
        if ready {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the chunk at the origin never got ready"
        );
    }

    assert_eq!(
        get_voxel(&mut app, IVec3::new(3, 3, 3)),
        WorldVoxel::Solid(1)
    );
    assert_eq!(get_voxel(&mut app, IVec3::new(3, 20, 3)), WorldVoxel::Air);
    let state = app
        .world_mut()
        .run_system_once(|files: WorldFiles<u8>| {
            files.get("paletted-deflate").map(|file| file.state())
        })
        .unwrap();
    assert_eq!(state, Some(WorldFileState::Ready));
}

/// [`Keep`], holding the whole world file resident, for a world that streams
/// no chunks.
#[cfg(feature = "sub_grids")]
#[derive(Resource, Clone, Default)]
struct Server;

#[cfg(feature = "sub_grids")]
impl VoxelWorldConfig for Server {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn generator(&self) -> impl VoxelWorldGenerator<u8> {
        WorldFileGenerator::new("paletted-deflate", |material| match material.name() {
            "stone" => Some(1),
            "brass" => Some(2),
            _ => None,
        })
        .resident()
    }
}

#[cfg(feature = "sub_grids")]
#[test]
fn a_headless_world_lifts_authored_voxels_from_a_resident_world_file() {
    use bevy_voxel_world::world_file::WorldFileReady;
    use std::sync::{Arc, Mutex};

    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        AssetPlugin {
            file_path: fixtures_dir().to_string_lossy().into_owned(),
            ..default()
        },
        VoxelWorldPlugin::<Server>::minimal(),
    ));
    let ready = Arc::new(Mutex::new(false));
    let heard = ready.clone();
    app.add_systems(
        Update,
        move |mut messages: MessageReader<WorldFileReady>| {
            if messages.read().count() > 0 {
                *heard.lock().unwrap() = true;
            }
        },
    );
    let deadline = Instant::now() + Duration::from_secs(30);
    while !*ready.lock().unwrap() {
        app.update();
        assert!(Instant::now() < deadline, "the world file never got ready");
    }

    // The fixture is stone below y = 8 and air above it, around the origin.
    let (min, max) = (IVec3::new(0, 6, 0), IVec3::new(4, 10, 4));
    let (lifted, seen) = app
        .world_mut()
        .run_system_once(move |mut world: VoxelWorld<Server>| {
            let mut seen = Vec::new();
            let lifted = world.lift(Grid::World, min, max, |position, voxel| {
                seen.push((position, voxel));
                matches!(voxel, WorldVoxel::Solid(_))
            });
            (lifted, seen)
        })
        .unwrap();
    assert!(lifted.is_ok(), "the lift gave {lifted:?}");
    assert_eq!(seen.len(), 64);
    for (position, voxel) in seen {
        let authored = match position.y < 8 {
            true => WorldVoxel::Solid(1),
            false => WorldVoxel::Air,
        };
        assert_eq!(voxel, authored, "the voxel at {position}");
    }

    app.update();
    let left = app
        .world_mut()
        .run_system_once(|world: VoxelWorld<Server>| world.get_voxel(IVec3::new(1, 6, 1)))
        .unwrap();
    assert_eq!(left, WorldVoxel::Air, "the lift left air behind");
}
