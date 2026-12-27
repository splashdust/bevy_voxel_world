use std::collections::HashSet;

use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;

use super::scripted_generator::ScriptedGenerator;
use super::{
    chunk_keys, chunk_status, chunk_status_of, move_cameras, protected_around_origin,
    spawn_camera, test_plugins, update_until,
};
use crate::chunk::CHUNK_SIZE_F;
use crate::prelude::*;

/// Returns solid material 1 below y = 4, and air above it.
fn floor(position: IVec3) -> WorldVoxel {
    if position.y < 4 {
        WorldVoxel::Solid(1)
    } else {
        WorldVoxel::Air
    }
}

/// A world over a [`ScriptedGenerator`] of [`floor`], streamed all around the
/// camera to `spawning_distance` chunks, with at most `cap` chunk tasks
/// running.
#[derive(Resource, Clone)]
struct ScriptedWorld {
    generator: ScriptedGenerator,
    spawning_distance: u32,
    cap: usize,
}

impl Default for ScriptedWorld {
    fn default() -> Self {
        Self {
            generator: ScriptedGenerator::new(floor),
            spawning_distance: 2,
            cap: 64,
        }
    }
}

impl VoxelWorldConfig for ScriptedWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        self.spawning_distance
    }

    fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
        ChunkSpawnStrategy::Close
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn max_active_chunk_threads(&self) -> usize {
        self.cap
    }

    fn generator(&self) -> impl VoxelWorldGenerator<Self::MaterialIndex> {
        self.generator.clone()
    }
}

/// Builds an app of `config`, with the camera in the chunk at the origin.
fn app_of<C: VoxelWorldConfig>(config: C) -> App {
    let mut app = App::new();
    app.add_plugins((test_plugins(), VoxelWorldPlugin::<C>::minimal()))
        .insert_resource(config)
        .add_systems(Startup, spawn_camera::<C>);
    app
}

/// Builds an app of `config`, and returns it with the generator its world
/// reads.
fn scripted_app(config: ScriptedWorld) -> (App, ScriptedGenerator) {
    let generator = config.generator.clone();
    (app_of(config), generator)
}

fn get_voxel<C: VoxelWorldConfig<MaterialIndex = u8>>(
    app: &mut App,
    position: IVec3,
) -> WorldVoxel {
    app.world_mut()
        .run_system_once(move |voxel_world: VoxelWorld<C>| {
            voxel_world.get_voxel(position)
        })
        .unwrap()
}

fn run(app: &mut App, frames: usize) {
    for _ in 0..frames {
        app.update();
    }
}

#[test]
fn a_chunk_the_generator_has_no_voxels_for_stays_pending_and_shows_a_hole_until_they_arrive(
) {
    let (mut app, generator) = scripted_app(ScriptedWorld::default());
    let held = ChunkKey::new(IVec3::ZERO, 0);
    generator.release_all();
    generator.hold(held);

    update_until(
        &mut app,
        "the chunk beside the held one to be ready",
        |app| chunk_status::<ScriptedWorld>(app, IVec3::X) == Some(ChunkStatus::Ready),
    );
    run(&mut app, 20);
    assert_eq!(
        chunk_status_of::<ScriptedWorld>(&mut app, held),
        Some(ChunkStatus::Pending)
    );
    assert_eq!(
        get_voxel::<ScriptedWorld>(&mut app, IVec3::new(5, 1, 5)),
        WorldVoxel::Unset,
        "a chunk waiting for data shows a hole"
    );
    assert_eq!(
        get_voxel::<ScriptedWorld>(&mut app, IVec3::new(37, 1, 5)),
        WorldVoxel::Solid(1)
    );

    generator.release(held);
    update_until(&mut app, "the released chunk to be ready", |app| {
        chunk_status_of::<ScriptedWorld>(app, held) == Some(ChunkStatus::Ready)
    });
    assert_eq!(
        get_voxel::<ScriptedWorld>(&mut app, IVec3::new(5, 1, 5)),
        WorldVoxel::Solid(1)
    );
}

#[test]
fn chunks_waiting_for_data_leave_the_start_slots_to_the_others() {
    // Two chunk tasks at most, and a whole slab of chunks waiting for data
    // between the camera and the chunks on that side.
    let (mut app, generator) = scripted_app(ScriptedWorld {
        spawning_distance: 3,
        cap: 2,
        ..default()
    });
    generator.release_all();
    for y in -3..=3 {
        for z in -3..=3 {
            generator.hold(ChunkKey::new(IVec3::new(1, y, z), 0));
        }
    }

    update_until(&mut app, "chunks two and three away to be ready", |app| {
        [
            IVec3::new(-2, 0, 0),
            IVec3::new(0, -2, 0),
            IVec3::new(0, 0, 3),
            IVec3::new(-3, 0, 0),
        ]
        .into_iter()
        .all(|position| {
            chunk_status::<ScriptedWorld>(app, position) == Some(ChunkStatus::Ready)
        })
    });
    assert_eq!(
        chunk_status::<ScriptedWorld>(&mut app, IVec3::X),
        Some(ChunkStatus::Pending)
    );
}

#[test]
fn an_edit_shows_at_once_over_voxels_the_generator_has_dropped() {
    let (mut app, generator) = scripted_app(ScriptedWorld::default());
    let origin = ChunkKey::new(IVec3::ZERO, 0);
    generator.release_all();
    update_until(&mut app, "the chunk at the origin to be ready", |app| {
        chunk_status_of::<ScriptedWorld>(app, origin) == Some(ChunkStatus::Ready)
    });

    generator.hold(origin);
    let edit = IVec3::new(5, 10, 5);
    app.world_mut()
        .run_system_once(move |mut voxel_world: VoxelWorld<ScriptedWorld>| {
            voxel_world.set_voxel(edit, WorldVoxel::Solid(2));
        })
        .unwrap();
    update_until(&mut app, "the edited chunk to publish the edit", |app| {
        app.world_mut()
            .run_system_once(move |voxel_world: VoxelWorld<ScriptedWorld>| {
                voxel_world
                    .get_chunk_data(origin)
                    .and_then(|data| data.get_voxel_at_world_position(edit))
            })
            .unwrap()
            == Some(WorldVoxel::Solid(2))
    });

    let kept = app
        .world_mut()
        .run_system_once(move |voxel_world: VoxelWorld<ScriptedWorld>| {
            voxel_world
                .get_chunk_data(origin)
                .and_then(|data| data.get_voxel_at_world_position(IVec3::new(5, 1, 5)))
        })
        .unwrap();
    assert_eq!(
        kept,
        Some(WorldVoxel::Solid(1)),
        "the chunk reran on its previous voxels"
    );
}

/// Returns where the camera of the world `C` is, as the world sees it.
fn camera_position<C: VoxelWorldConfig>(app: &mut App) -> Vec3 {
    app.world_mut()
        .query_filtered::<&GlobalTransform, With<VoxelWorldCamera<C>>>()
        .single(app.world())
        .unwrap()
        .translation()
}

#[test]
fn the_generator_is_told_each_frame_of_the_chunks_waiting_for_data_in_start_order() {
    let (mut app, generator) = scripted_app(ScriptedWorld::default());

    update_until(
        &mut app,
        "chunks past the protected radius to wait",
        |app| {
            let _ = app;
            generator.wanted().len() > protected_around_origin().len()
        },
    );
    run(&mut app, 3);

    let calls = generator.want_calls();
    run(&mut app, 4);
    assert_eq!(
        generator.want_calls(),
        calls + 4,
        "want is called once per frame"
    );

    let wanted = generator.wanted();
    let waiting: HashSet<ChunkKey> = chunk_keys::<ScriptedWorld>(&mut app);
    assert_eq!(wanted.iter().copied().collect::<HashSet<_>>(), waiting);
    assert_eq!(wanted.len(), waiting.len(), "no key is wanted twice");

    let camera = camera_position::<ScriptedWorld>(&mut app);
    let distance_squared = |key: ChunkKey| camera.distance_squared(key.centre());
    let protected = protected_around_origin();
    let (first, rest) = wanted.split_at(protected.len());
    assert_eq!(first.iter().copied().collect::<HashSet<_>>(), protected);
    for list in [first, rest] {
        for pair in list.windows(2) {
            assert!(
                distance_squared(pair[0]) <= distance_squared(pair[1]),
                "{} is wanted before {}, which is nearer",
                pair[0],
                pair[1]
            );
        }
    }

    // A chunk the camera leaves behind retires, and is no longer wanted.
    let origin = ChunkKey::new(IVec3::ZERO, 0);
    move_cameras::<ScriptedWorld>(
        &mut app,
        Transform::from_xyz(20.0 * CHUNK_SIZE_F, 10.0, 10.0),
    );
    update_until(&mut app, "the chunk at the origin to retire", |app| {
        chunk_status_of::<ScriptedWorld>(app, origin) != Some(ChunkStatus::Pending)
    });
    assert!(!generator.wanted().contains(&origin));

    // Once every chunk has its voxels, nothing is wanted.
    generator.release_all();
    update_until(&mut app, "nothing to be wanted", |_| {
        generator.wanted().is_empty()
    });
}

/// A world over a [`ScriptedGenerator`] of [`floor`], streamed all around the
/// camera at level 0 within two chunks of it and at level 1 beyond.
///
/// Spawning rays pass through every chunk that isn't opaque throughout, so the
/// chunks under the floor stay in sight of the camera above it, and a split or
/// merge there waits for them.
#[derive(Resource, Clone, Default)]
struct LevelsWorld {
    generator: ScriptedGenerator,
}

impl VoxelWorldConfig for LevelsWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        4
    }

    fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
        ChunkSpawnStrategy::Close
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn spawning_ray_passage(&self) -> RayPassage {
        RayPassage::AnyAir
    }

    fn chunk_lod(
        &self,
        chunk_position: IVec3,
        _previous_lod: Option<LodLevel>,
        camera_position: Vec3,
    ) -> LodLevel {
        let camera_chunk = (camera_position / CHUNK_SIZE_F).floor().as_ivec3();
        if chunk_position.distance_squared(camera_chunk) < 4 {
            0
        } else {
            1
        }
    }

    fn generator(&self) -> impl VoxelWorldGenerator<Self::MaterialIndex> {
        self.generator.clone()
    }
}

/// A level-1 chunk two chunks from the camera at the origin.
const COARSE: ChunkKey = ChunkKey {
    position: IVec3::new(2, -2, 0),
    lod_level: 1,
};

#[test]
fn a_split_and_a_merge_keep_the_old_level_while_the_new_chunks_wait_for_data() {
    let config = LevelsWorld {
        generator: ScriptedGenerator::new(floor),
    };
    let generator = config.generator.clone();
    let mut app = app_of(config);
    let status = |app: &mut App, key| chunk_status_of::<LevelsWorld>(app, key);
    generator.release_all();
    update_until(&mut app, "the coarse chunk to be ready", |app| {
        status(app, COARSE) == Some(ChunkStatus::Ready)
    });

    // Into the coarse chunk, which then wants its children at level 0.
    let children: Vec<ChunkKey> = COARSE.children().collect();
    for &child in &children {
        generator.hold(child);
    }
    move_cameras::<LevelsWorld>(
        &mut app,
        Transform::from_translation((COARSE.position.as_vec3() + 0.5) * CHUNK_SIZE_F),
    );
    update_until(&mut app, "the children to spawn", |app| {
        children.iter().all(|&child| status(app, child).is_some())
    });
    run(&mut app, 20);
    assert_eq!(status(&mut app, COARSE), Some(ChunkStatus::Ready));
    for &child in &children {
        assert_eq!(status(&mut app, child), Some(ChunkStatus::Pending));
    }
    for &child in &children {
        generator.release(child);
    }
    update_until(&mut app, "the coarse chunk to be gone", |app| {
        status(app, COARSE).is_none()
    });

    // Back to the origin, which wants the coarse chunk again in their place.
    generator.hold(COARSE);
    move_cameras::<LevelsWorld>(&mut app, Transform::from_xyz(10.0, 10.0, 10.0));
    update_until(&mut app, "the coarse chunk to spawn", |app| {
        status(app, COARSE).is_some()
    });
    run(&mut app, 20);
    assert_eq!(status(&mut app, COARSE), Some(ChunkStatus::Pending));
    for &child in &children {
        assert_eq!(status(&mut app, child), Some(ChunkStatus::Ready));
    }
    generator.release(COARSE);
    update_until(&mut app, "the children to be gone", |app| {
        children.iter().all(|&child| status(app, child).is_none())
    });
}
