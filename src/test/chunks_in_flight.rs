//! Tests of `lifecycle_bench::in_flight`, the count of a voxel world's chunks
//! in flight that a bench reads to tell when the chunks have stopped moving.

use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;

use super::scripted_generator::ScriptedGenerator;
use super::{
    chunk_keys, chunk_status_of, protected_around_origin, record_chunk_messages,
    recorded, spawn_camera, test_plugins, update_until,
};
use crate::chunk_lifecycle::{ChunkRequests, SpawnRequest};
use crate::grid::GridKey;
use crate::prelude::*;

/// A world over a [`ScriptedGenerator`], streamed all around its camera to
/// two chunks, if it has one, with at most `cap` chunk tasks running.
#[derive(Resource, Clone)]
struct ScriptedWorld {
    generator: ScriptedGenerator,
    cap: usize,
}

impl ScriptedWorld {
    /// A world over `generator` with no cap on its chunk tasks.
    fn new(generator: &ScriptedGenerator) -> Self {
        Self {
            generator: generator.clone(),
            cap: usize::MAX,
        }
    }
}

impl Default for ScriptedWorld {
    /// A world over a generator that has all of its data.
    fn default() -> Self {
        Self::new(&ScriptedGenerator::default())
    }
}

impl VoxelWorldConfig for ScriptedWorld {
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

    fn max_active_chunk_threads(&self) -> usize {
        self.cap
    }

    fn generator(&self) -> impl VoxelWorldGenerator<Self::MaterialIndex> {
        self.generator.clone()
    }
}

/// An app of a world over `generator`, with its camera in the chunk at the
/// origin.
fn streamed_app(generator: &ScriptedGenerator) -> App {
    let mut app = App::new();
    app.add_plugins((test_plugins(), VoxelWorldPlugin::<ScriptedWorld>::minimal()))
        .insert_resource(ScriptedWorld::new(generator))
        .add_systems(Startup, spawn_camera::<ScriptedWorld>);
    app
}

/// An app of `world` with no camera, so it streams no chunk of its own:
/// [`request`] spawns them.
fn unstreamed_app(world: ScriptedWorld) -> App {
    let mut app = App::new();
    app.add_plugins((test_plugins(), VoxelWorldPlugin::<ScriptedWorld>::minimal()))
        .insert_resource(world);
    record_chunk_messages::<ChunkPublished<ScriptedWorld>>(&mut app);
    app.update();
    app
}

/// Asks the world for the chunk at `key`, as the streaming policy does.
fn request(app: &mut App, key: ChunkKey) {
    app.world_mut()
        .resource_mut::<ChunkRequests<ScriptedWorld>>()
        .spawn
        .push(SpawnRequest::streamed(key, None));
}

/// Asks the world for the chunk at `key`, to start ahead of the chunks
/// without priority.
fn request_with_priority(app: &mut App, key: ChunkKey) {
    app.world_mut()
        .resource_mut::<ChunkRequests<ScriptedWorld>>()
        .spawn
        .push(SpawnRequest {
            priority: true,
            ..SpawnRequest::streamed(key, None)
        });
}

/// Asks the world to retire its chunk at `key`, as the streaming policy does.
fn retire(app: &mut App, key: ChunkKey) {
    app.world_mut()
        .resource_mut::<ChunkRequests<ScriptedWorld>>()
        .retire
        .push(GridKey::world(key));
}

/// How many times the world has published a chunk.
fn published(app: &App) -> usize {
    recorded::<ChunkPublished<ScriptedWorld>>(app)
        .keys()
        .count()
}

/// The world's chunks in flight, as `(pending, generating)`.
fn in_flight(app: &App) -> (usize, usize) {
    crate::lifecycle_bench::in_flight::<ScriptedWorld>(app.world())
}

/// What [`in_flight`] reads of a world whose one chunk is in `status`.
fn in_flight_alone(status: Option<ChunkStatus>) -> (usize, usize) {
    match status {
        Some(ChunkStatus::Pending) => (1, 0),
        Some(ChunkStatus::Generating) => (0, 1),
        Some(ChunkStatus::Ready | ChunkStatus::Retiring) | None => (0, 0),
    }
}

/// Whether every chunk of the world but the one at `key` is Ready.
fn all_ready_but(app: &mut App, key: ChunkKey) -> bool {
    let keys = chunk_keys::<ScriptedWorld>(app);
    keys.into_iter().filter(|&other| other != key).all(|other| {
        chunk_status_of::<ScriptedWorld>(app, other) == Some(ChunkStatus::Ready)
    })
}

fn set_voxel(app: &mut App, position: IVec3, voxel: WorldVoxel) {
    app.world_mut()
        .run_system_once(move |mut voxel_world: VoxelWorld<ScriptedWorld>| {
            voxel_world.set_voxel(position, voxel);
        })
        .unwrap();
}

#[test]
fn a_chunk_counts_as_pending_while_the_generator_holds_back_its_key() {
    let generator = ScriptedGenerator::default();
    let held = ChunkKey::new(IVec3::ZERO, 0);
    generator.hold(held);
    let mut app = streamed_app(&generator);

    update_until(
        &mut app,
        "every chunk but the held one to be ready",
        |app| {
            chunk_status_of::<ScriptedWorld>(app, held) == Some(ChunkStatus::Pending)
                && all_ready_but(app, held)
        },
    );
    for _ in 0..10 {
        app.update();
        assert_eq!(in_flight(&app), (1, 0), "the held chunk waits for data");
    }
    assert_eq!(
        chunk_status_of::<ScriptedWorld>(&mut app, held),
        Some(ChunkStatus::Pending)
    );

    // An edit gives the chunk priority, and it still waits for data.
    set_voxel(&mut app, IVec3::new(5, 10, 5), WorldVoxel::Solid(2));
    for _ in 0..10 {
        app.update();
        assert_eq!(
            in_flight(&app),
            (1, 0),
            "the edited chunk waits for data with priority, counted once"
        );
    }

    generator.release(held);
    update_until(&mut app, "the released chunk to be ready", |app| {
        chunk_status_of::<ScriptedWorld>(app, held) == Some(ChunkStatus::Ready)
    });
    assert_eq!(in_flight(&app), (0, 0));
}

#[test]
fn a_chunk_counts_as_generating_from_the_frame_its_task_starts_until_its_result_lands() {
    let generator = ScriptedGenerator::default();
    let key = ChunkKey::new(IVec3::ZERO, 0);
    generator.hold(key);
    let mut app = unstreamed_app(ScriptedWorld::new(&generator));
    request(&mut app, key);
    app.update();
    assert_eq!(in_flight(&app), (1, 0));

    // The task starts in the first frame after the release, and its result
    // lands in a later frame, since finished tasks are collected before tasks
    // start.
    generator.release(key);
    let mut frames_generating = 0;
    update_until(&mut app, "the chunk's result to land", |app| {
        let landed = published(app) > 0;
        if landed {
            assert_eq!(in_flight(app), (0, 0), "a published chunk isn't in flight");
        } else {
            assert_eq!(
                chunk_status_of::<ScriptedWorld>(app, key),
                Some(ChunkStatus::Generating)
            );
            assert_eq!(
                in_flight(app),
                (0, 1),
                "a running task counts as generating"
            );
            frames_generating += 1;
        }
        landed
    });
    assert!(frames_generating > 0, "the chunk was never seen generating");
}

#[test]
fn a_voxel_edit_counts_a_ready_chunk_in_flight_until_its_new_mesh_lands() {
    let generator = ScriptedGenerator::default();
    let key = ChunkKey::new(IVec3::ZERO, 0);
    let mut app = unstreamed_app(ScriptedWorld::new(&generator));
    request(&mut app, key);
    update_until(&mut app, "the chunk to be ready", |app| {
        chunk_status_of::<ScriptedWorld>(app, key) == Some(ChunkStatus::Ready)
    });
    assert_eq!(in_flight(&app), (0, 0));
    let before = published(&app);

    set_voxel(&mut app, IVec3::new(5, 10, 5), WorldVoxel::Solid(2));
    let mut frames_in_flight = 0;
    update_until(&mut app, "the edited chunk to publish again", |app| {
        let status = chunk_status_of::<ScriptedWorld>(app, key);
        let landed = published(app) > before;
        if landed {
            assert_eq!(status, Some(ChunkStatus::Ready));
        } else {
            assert!(
                matches!(status, Some(ChunkStatus::Pending | ChunkStatus::Generating)),
                "the edited chunk is {status:?} before its new mesh lands"
            );
            frames_in_flight += 1;
        }
        assert_eq!(in_flight(app), in_flight_alone(status));
        landed
    });
    assert!(
        frames_in_flight > 0,
        "the edited chunk was never seen in flight"
    );
}

#[test]
fn a_chunk_that_retires_while_queued_with_priority_counts_as_nothing() {
    // A world that starts no chunk task never takes a chunk off its priority
    // queue, so the queue still holds the chunk once it has moved on.
    let mut app = unstreamed_app(ScriptedWorld {
        cap: 0,
        ..ScriptedWorld::default()
    });
    let key = ChunkKey::new(IVec3::ZERO, 0);
    request_with_priority(&mut app, key);
    for _ in 0..3 {
        app.update();
        assert_eq!(
            in_flight(&app),
            (1, 0),
            "the chunk waits for its task to start"
        );
    }

    retire(&mut app, key);
    let mut frames_retiring = 0;
    update_until(&mut app, "the retired chunk to despawn", |app| {
        let status = chunk_status_of::<ScriptedWorld>(app, key);
        assert_eq!(in_flight(app), (0, 0), "the chunk is {status:?}");
        if status == Some(ChunkStatus::Retiring) {
            frames_retiring += 1;
        }
        status.is_none()
    });
    assert!(frames_retiring > 0, "the chunk was never seen retiring");
    for _ in 0..3 {
        app.update();
        assert_eq!(in_flight(&app), (0, 0));
    }
}

#[test]
fn a_streamed_in_world_with_nothing_left_to_do_reports_nothing_in_flight_for_three_frames(
) {
    let generator = ScriptedGenerator::default();
    let mut app = streamed_app(&generator);

    let mut seen_in_flight = false;
    let mut frames_with_nothing = 0;
    update_until(
        &mut app,
        "3 frames in a row with nothing in flight",
        |app| {
            let counts = in_flight(app);
            seen_in_flight |= counts != (0, 0);
            frames_with_nothing = if counts == (0, 0) {
                frames_with_nothing + 1
            } else {
                0
            };
            frames_with_nothing == 3
        },
    );
    assert!(seen_in_flight, "the world never streamed");

    // The world has streamed in: every chunk around the camera is Ready, and
    // nothing more comes.
    let streamed = chunk_keys::<ScriptedWorld>(&mut app);
    assert!(streamed.is_superset(&protected_around_origin()));
    for &key in &streamed {
        assert_eq!(
            chunk_status_of::<ScriptedWorld>(&mut app, key),
            Some(ChunkStatus::Ready),
            "the chunk at {key:?} once nothing is in flight"
        );
    }
    for _ in 0..10 {
        app.update();
        assert_eq!(in_flight(&app), (0, 0));
    }
    assert_eq!(chunk_keys::<ScriptedWorld>(&mut app), streamed);
}

#[cfg(feature = "sub_grids")]
#[test]
fn a_sub_grids_chunk_counts_in_flight_until_its_result_lands() {
    let mut app = unstreamed_app(ScriptedWorld::default());
    let sub_grid = app
        .world_mut()
        .run_system_once(|mut voxel_world: VoxelWorld<ScriptedWorld>| {
            let entity = voxel_world.spawn_sub_grid(Transform::default());
            voxel_world
                .grid_mut(Grid::SubGrid(entity))
                .unwrap()
                .set_voxel(IVec3::new(5, 5, 5), WorldVoxel::Solid(1));
            entity
        })
        .unwrap();
    let key = ChunkKey::new(IVec3::ZERO, 0);

    let mut frames_in_flight = 0;
    update_until(&mut app, "the sub-grid's chunk to be ready", |app| {
        let status = app
            .world_mut()
            .run_system_once(move |voxel_world: VoxelWorld<ScriptedWorld>| {
                voxel_world
                    .grid(Grid::SubGrid(sub_grid))
                    .and_then(|grid| grid.chunk_state(key))
            })
            .unwrap();
        assert_eq!(in_flight(app), in_flight_alone(status));
        if matches!(status, Some(ChunkStatus::Pending | ChunkStatus::Generating)) {
            frames_in_flight += 1;
        }
        status == Some(ChunkStatus::Ready)
    });
    assert!(
        frames_in_flight > 0,
        "the sub-grid's chunk was never seen in flight"
    );
}
