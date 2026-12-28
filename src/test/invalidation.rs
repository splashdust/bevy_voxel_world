//! Tests of invalidation: a generator reports the voxel ranges whose voxels or
//! fill hints changed, and the world regenerates the chunks those ranges
//! reach.

use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;

use super::scripted_generator::ScriptedGenerator;
use super::{chunk_status_of, meshing_app, spawn_camera, test_plugins, update_until};
use crate::chunk::Chunk;
use crate::mesh_cache::MeshRef;
use crate::prelude::*;

/// Returns solid material 1 below y = 4, and air above it.
fn floor(position: IVec3) -> WorldVoxel {
    if position.y < 4 {
        WorldVoxel::Solid(1)
    } else {
        WorldVoxel::Air
    }
}

/// Returns solid material 2 below y = 8, and air above it.
fn higher_floor(position: IVec3) -> WorldVoxel {
    if position.y < 8 {
        WorldVoxel::Solid(2)
    } else {
        WorldVoxel::Air
    }
}

/// A world over a [`ScriptedGenerator`], streamed all around the camera to
/// two chunks.
#[derive(Resource, Clone)]
struct InvalidatedWorld {
    generator: ScriptedGenerator,
}

impl Default for InvalidatedWorld {
    fn default() -> Self {
        let generator = ScriptedGenerator::new(floor);
        generator.release_all();
        Self { generator }
    }
}

impl VoxelWorldConfig for InvalidatedWorld {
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

/// Builds an app of an [`InvalidatedWorld`], and returns it with the generator
/// its world reads.
fn scripted_app() -> (App, ScriptedGenerator) {
    let config = InvalidatedWorld::default();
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

/// Runs `app` until every chunk within one chunk of the origin is Ready.
fn until_ready<C: VoxelWorldConfig>(app: &mut App) {
    update_until(app, "the chunks around the origin to be ready", |app| {
        (-1..=1).all(|x| {
            (-1..=1).all(|y| {
                (-1..=1).all(|z| {
                    chunk_status_of::<C>(app, ChunkKey::new(IVec3::new(x, y, z), 0))
                        == Some(ChunkStatus::Ready)
                })
            })
        })
    });
}

fn run(app: &mut App, frames: usize) {
    for _ in 0..frames {
        app.update();
    }
}

#[test]
fn an_invalidated_range_regenerates_the_chunks_whose_padded_voxels_touch_it() {
    let (mut app, generator) = scripted_app();
    until_ready::<InvalidatedWorld>(&mut app);
    update_until(&mut app, "the chunk two along x to be ready", |app| {
        chunk_status_of::<InvalidatedWorld>(app, ChunkKey::new(IVec3::new(2, 0, 0), 0))
            == Some(ChunkStatus::Ready)
    });

    generator.set_voxels(higher_floor);
    generator.invalidate(VoxelRange::of_chunk(ChunkKey::new(IVec3::ZERO, 0)));
    update_until(&mut app, "the origin chunk to show the new voxels", |app| {
        get_voxel::<InvalidatedWorld>(app, IVec3::new(5, 6, 5)) == WorldVoxel::Solid(2)
    });
    // The chunk beside the origin reads the range in its padding.
    update_until(&mut app, "the chunk beside it to show them", |app| {
        get_voxel::<InvalidatedWorld>(app, IVec3::new(37, 6, 5)) == WorldVoxel::Solid(2)
    });
    run(&mut app, 20);
    assert_eq!(
        get_voxel::<InvalidatedWorld>(&mut app, IVec3::new(69, 1, 5)),
        WorldVoxel::Solid(1),
        "a chunk out of reach of the range keeps its voxels"
    );
}

#[test]
fn the_world_takes_the_invalidations_of_its_generator_once_a_frame() {
    let (mut app, generator) = scripted_app();
    app.update();
    let before = generator.invalidation_calls();
    run(&mut app, 5);
    assert_eq!(generator.invalidation_calls() - before, 5);
}

/// How many `EditsCommitted` messages the world of `C` has written.
#[derive(Resource, Default)]
struct DeltasSent(usize);

fn count_deltas<C: VoxelWorldConfig>(app: &mut App) {
    app.init_resource::<DeltasSent>().add_systems(
        Update,
        |mut sent: ResMut<DeltasSent>, mut messages: MessageReader<EditsCommitted<C>>| {
            sent.0 += messages.read().count();
        },
    );
}

fn set_voxel(app: &mut App, position: IVec3, voxel: WorldVoxel) {
    app.world_mut()
        .run_system_once(move |mut voxel_world: VoxelWorld<InvalidatedWorld>| {
            voxel_world.set_voxel(position, voxel)
        })
        .unwrap();
}

fn edited_chunks(app: &mut App) -> Vec<(IVec3, u64)> {
    app.world_mut()
        .run_system_once(|voxel_world: VoxelWorld<InvalidatedWorld>| {
            voxel_world.edited_chunks()
        })
        .unwrap()
}

#[test]
fn voxel_edits_stay_through_an_invalidation_with_their_sequences_and_no_delta_sent() {
    let (mut app, generator) = scripted_app();
    count_deltas::<InvalidatedWorld>(&mut app);
    until_ready::<InvalidatedWorld>(&mut app);
    let lamp = IVec3::new(5, 6, 5);
    // Once the floor rises, this edit equals the generated voxel under it.
    let same = IVec3::new(9, 6, 5);
    set_voxel(&mut app, lamp, WorldVoxel::Solid(3));
    set_voxel(&mut app, same, WorldVoxel::Solid(2));
    run(&mut app, 3);
    let sequences = edited_chunks(&mut app);
    let sent = app.world().resource::<DeltasSent>().0;

    generator.set_voxels(higher_floor);
    generator.invalidate(VoxelRange::EVERYTHING);
    update_until(&mut app, "the origin chunk to show the new voxels", |app| {
        get_voxel::<InvalidatedWorld>(app, IVec3::new(20, 6, 5)) == WorldVoxel::Solid(2)
    });
    run(&mut app, 5);
    assert_eq!(
        get_voxel::<InvalidatedWorld>(&mut app, lamp),
        WorldVoxel::Solid(3)
    );
    assert_eq!(edited_chunks(&mut app), sequences);
    assert_eq!(
        app.world().resource::<DeltasSent>().0,
        sent,
        "a delta was sent"
    );
    let delta = app
        .world_mut()
        .run_system_once(|voxel_world: VoxelWorld<InvalidatedWorld>| {
            voxel_world.full_delta(IVec3::ZERO)
        })
        .unwrap();
    assert!(
        delta.iter().any(|(position, _)| position == same),
        "the edit equal to its generated voxel is gone"
    );
}

/// Returns the opaque mesh the chunk at `key` shows, if it has one.
fn mesh_of<C: VoxelWorldConfig>(app: &mut App, key: ChunkKey) -> Option<Handle<Mesh>> {
    app.world_mut()
        .query::<(&Chunk<C>, &MeshRef)>()
        .iter(app.world())
        .find(|(chunk, _)| chunk.key == key)
        .and_then(|(_, mesh)| mesh.0.get(crate::meshing::FaceGroup::OPAQUE).cloned())
}

#[test]
fn an_invalidated_chunk_waits_for_data_and_keeps_its_mesh_until_its_new_voxels_land() {
    let config = InvalidatedWorld::default();
    let generator = config.generator.clone();
    let mut app = meshing_app();
    app.add_plugins(VoxelWorldPlugin::with_config(config))
        .add_systems(Startup, spawn_camera::<InvalidatedWorld>);
    let origin = ChunkKey::new(IVec3::ZERO, 0);
    until_ready::<InvalidatedWorld>(&mut app);
    let mesh = mesh_of::<InvalidatedWorld>(&mut app, origin);
    assert!(mesh.is_some(), "the floor shows no mesh");

    generator.set_voxels(higher_floor);
    generator.hold(origin);
    generator.invalidate(VoxelRange::of_chunk(origin));
    run(&mut app, 20);
    assert_eq!(
        chunk_status_of::<InvalidatedWorld>(&mut app, origin),
        Some(ChunkStatus::Pending)
    );
    assert!(
        generator.wanted().contains(&origin),
        "the chunk isn't wanted"
    );
    assert_eq!(mesh_of::<InvalidatedWorld>(&mut app, origin), mesh);
    assert_eq!(
        get_voxel::<InvalidatedWorld>(&mut app, IVec3::new(5, 6, 5)),
        WorldVoxel::Air,
        "the chunk dropped its old voxels before its new ones landed"
    );

    generator.release(origin);
    update_until(&mut app, "the chunk to show its new voxels", |app| {
        chunk_status_of::<InvalidatedWorld>(app, origin) == Some(ChunkStatus::Ready)
    });
    assert_eq!(
        get_voxel::<InvalidatedWorld>(&mut app, IVec3::new(5, 6, 5)),
        WorldVoxel::Solid(2)
    );
    assert_ne!(mesh_of::<InvalidatedWorld>(&mut app, origin), mesh);
}

#[test]
fn a_generating_chunk_publishes_then_regenerates_on_the_new_voxels() {
    let (mut app, generator) = scripted_app();
    let origin = ChunkKey::new(IVec3::ZERO, 0);
    update_until(&mut app, "the origin chunk to be generating", |app| {
        chunk_status_of::<InvalidatedWorld>(app, origin) == Some(ChunkStatus::Generating)
    });
    // The running task reads the old voxels.
    generator.set_voxels(higher_floor);
    generator.invalidate(VoxelRange::of_chunk(origin));
    until_ready::<InvalidatedWorld>(&mut app);
    run(&mut app, 5);
    update_until(&mut app, "the origin chunk to show the new voxels", |app| {
        get_voxel::<InvalidatedWorld>(app, IVec3::new(5, 6, 5)) == WorldVoxel::Solid(2)
    });
}

/// A world over a [`ScriptedGenerator`], streamed around the camera at level 0
/// within two chunks of it and at level 1 beyond.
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

    fn chunk_lod(
        &self,
        chunk_position: IVec3,
        _previous_lod: Option<LodLevel>,
        camera_position: Vec3,
    ) -> LodLevel {
        let camera_chunk = (camera_position / crate::chunk::CHUNK_SIZE_F)
            .floor()
            .as_ivec3();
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

/// Returns the voxel the published data of the chunk at `key` gives at
/// `position`.
fn data_voxel<C: VoxelWorldConfig<MaterialIndex = u8>>(
    app: &mut App,
    key: ChunkKey,
    position: IVec3,
) -> Option<WorldVoxel> {
    app.world_mut()
        .run_system_once(move |voxel_world: VoxelWorld<C>| {
            voxel_world.get_chunk_data(key)
        })
        .unwrap()?
        .get_voxel_at_world_position(position)
}

#[test]
fn an_invalidated_range_regenerates_the_chunks_it_reaches_at_every_level() {
    let config = LevelsWorld {
        generator: ScriptedGenerator::new(floor),
    };
    let generator = config.generator.clone();
    generator.release_all();
    let mut app = app_of(config);
    let coarse = ChunkKey::new(IVec3::new(2, 0, 0), 1);
    let fine = ChunkKey::new(IVec3::ZERO, 0);
    update_until(&mut app, "both levels to be ready", |app| {
        chunk_status_of::<LevelsWorld>(app, coarse) == Some(ChunkStatus::Ready)
            && chunk_status_of::<LevelsWorld>(app, fine) == Some(ChunkStatus::Ready)
    });
    let in_coarse = IVec3::new(66, 6, 2);
    assert_eq!(
        data_voxel::<LevelsWorld>(&mut app, coarse, in_coarse),
        Some(WorldVoxel::Air)
    );

    generator.set_voxels(higher_floor);
    generator.invalidate(VoxelRange::new(
        IVec3::new(-8, 0, -8),
        IVec3::new(160, 8, 8),
    ));
    update_until(&mut app, "the coarse chunk to show the new voxels", |app| {
        data_voxel::<LevelsWorld>(app, coarse, in_coarse) == Some(WorldVoxel::Solid(2))
    });
    update_until(&mut app, "the level-0 chunk to show them", |app| {
        data_voxel::<LevelsWorld>(app, fine, IVec3::new(5, 6, 5))
            == Some(WorldVoxel::Solid(2))
    });
}

#[test]
fn in_a_split_both_the_outgoing_and_the_incoming_chunks_regenerate() {
    let config = LevelsWorld {
        generator: ScriptedGenerator::new(floor),
    };
    let generator = config.generator.clone();
    generator.release_all();
    let mut app = app_of(config);
    let coarse = ChunkKey::new(IVec3::new(2, 0, 0), 1);
    let status = |app: &mut App, key| chunk_status_of::<LevelsWorld>(app, key);
    update_until(&mut app, "the coarse chunk to be ready", |app| {
        status(app, coarse) == Some(ChunkStatus::Ready)
    });

    // Into the coarse chunk, which then wants its children at level 0. One
    // child waits for data, so the coarse chunk stays.
    let children: Vec<ChunkKey> = coarse.children().collect();
    let mut on_the_floor = children
        .iter()
        .copied()
        .filter(|child| child.position.y == 0);
    let (held, incoming) = (on_the_floor.next().unwrap(), on_the_floor.next().unwrap());
    generator.hold(held);
    super::move_cameras::<LevelsWorld>(
        &mut app,
        Transform::from_translation(coarse.centre()),
    );
    update_until(&mut app, "the other children to be ready", |app| {
        children
            .iter()
            .filter(|&&child| child != held)
            .all(|&child| status(app, child) == Some(ChunkStatus::Ready))
    });
    assert_eq!(status(&mut app, coarse), Some(ChunkStatus::Ready));

    generator.set_voxels(higher_floor);
    generator.invalidate(VoxelRange::of_chunk(coarse));
    let in_coarse = IVec3::new(66, 6, 2);
    update_until(
        &mut app,
        "the outgoing chunk to show the new voxels",
        |app| {
            data_voxel::<LevelsWorld>(app, coarse, in_coarse)
                == Some(WorldVoxel::Solid(2))
        },
    );
    let in_child = incoming.min_voxel() + IVec3::new(2, 6, 2);
    update_until(&mut app, "an incoming chunk to show them", |app| {
        data_voxel::<LevelsWorld>(app, incoming, in_child) == Some(WorldVoxel::Solid(2))
    });

    generator.release(held);
    update_until(&mut app, "the coarse chunk to be gone", |app| {
        status(app, coarse).is_none()
    });
    assert_eq!(
        data_voxel::<LevelsWorld>(&mut app, held, held.min_voxel() + IVec3::new(2, 6, 2)),
        Some(WorldVoxel::Solid(2))
    );
}

/// The chunk position two chunks above the camera, past the protected radius.
const HIGH: IVec3 = IVec3::new(0, 2, 0);

/// Hints air in every chunk above the floor.
fn air_above_the_floor(key: ChunkKey) -> FillHint {
    if key.position.y >= 1 {
        FillHint::Uniform(WorldVoxel::Air)
    } else {
        FillHint::Unknown
    }
}

/// Hints as [`air_above_the_floor`] does, but gives no hint at [`HIGH`].
fn air_but_at_high(key: ChunkKey) -> FillHint {
    if key.position == HIGH {
        FillHint::Unknown
    } else {
        air_above_the_floor(key)
    }
}

/// Returns the voxels of [`floor`], with a block of material 4 in the chunk at
/// [`HIGH`].
fn floor_and_block(position: IVec3) -> WorldVoxel {
    if (70..74).contains(&position.y)
        && (4..8).contains(&position.x)
        && (4..8).contains(&position.z)
    {
        WorldVoxel::Solid(4)
    } else {
        floor(position)
    }
}

#[test]
fn hinted_air_inside_an_invalidated_range_spawns_once_its_hint_changes() {
    let (mut app, generator) = scripted_app();
    generator.set_hint(air_above_the_floor);
    update_until(&mut app, "the origin chunk to be ready", |app| {
        chunk_status_of::<InvalidatedWorld>(app, ChunkKey::new(IVec3::ZERO, 0))
            == Some(ChunkStatus::Ready)
    });
    run(&mut app, 30);
    assert_eq!(
        chunk_status_of::<InvalidatedWorld>(&mut app, ChunkKey::new(HIGH, 0)),
        None,
        "the chunk hinted air spawned"
    );

    generator.set_voxels(floor_and_block);
    generator.set_hint(air_but_at_high);
    generator.invalidate(VoxelRange::of_chunk(ChunkKey::new(HIGH, 0)));
    update_until(&mut app, "the block to show", |app| {
        get_voxel::<InvalidatedWorld>(app, IVec3::new(5, 71, 5)) == WorldVoxel::Solid(4)
    });
    assert_eq!(
        chunk_status_of::<InvalidatedWorld>(&mut app, ChunkKey::new(HIGH, 0)),
        Some(ChunkStatus::Ready)
    );
}

fn set_generator<C: VoxelWorldConfig<MaterialIndex = u8>>(
    app: &mut App,
    generator: impl VoxelWorldGenerator<u8>,
) {
    let mut generator = Some(generator);
    app.world_mut()
        .run_system_once(move |mut voxel_world: VoxelWorld<C>| {
            voxel_world.set_generator(generator.take().unwrap())
        })
        .unwrap();
}

#[test]
fn set_generator_regenerates_the_chunks_at_every_level_and_keeps_the_edits() {
    let config = LevelsWorld {
        generator: ScriptedGenerator::new(floor),
    };
    config.generator.release_all();
    let mut app = app_of(config);
    count_deltas::<LevelsWorld>(&mut app);
    let coarse = ChunkKey::new(IVec3::new(2, 0, 0), 1);
    let fine = ChunkKey::new(IVec3::ZERO, 0);
    update_until(&mut app, "both levels to be ready", |app| {
        chunk_status_of::<LevelsWorld>(app, coarse) == Some(ChunkStatus::Ready)
            && chunk_status_of::<LevelsWorld>(app, fine) == Some(ChunkStatus::Ready)
    });
    let lamp = IVec3::new(5, 10, 5);
    app.world_mut()
        .run_system_once(move |mut voxel_world: VoxelWorld<LevelsWorld>| {
            voxel_world.set_voxel(lamp, WorldVoxel::Solid(3))
        })
        .unwrap();
    run(&mut app, 3);
    let sequences = app
        .world_mut()
        .run_system_once(|voxel_world: VoxelWorld<LevelsWorld>| {
            voxel_world.edited_chunks()
        })
        .unwrap();
    let sent = app.world().resource::<DeltasSent>().0;

    set_generator::<LevelsWorld>(&mut app, generator_fn(|_key| higher_floor));
    let in_coarse = IVec3::new(66, 6, 2);
    update_until(&mut app, "the coarse chunk to show the new voxels", |app| {
        data_voxel::<LevelsWorld>(app, coarse, in_coarse) == Some(WorldVoxel::Solid(2))
    });
    update_until(&mut app, "the level-0 chunk to show them", |app| {
        data_voxel::<LevelsWorld>(app, fine, IVec3::new(5, 6, 5))
            == Some(WorldVoxel::Solid(2))
    });
    assert_eq!(
        get_voxel::<LevelsWorld>(&mut app, lamp),
        WorldVoxel::Solid(3)
    );
    let after = app
        .world_mut()
        .run_system_once(|voxel_world: VoxelWorld<LevelsWorld>| {
            voxel_world.edited_chunks()
        })
        .unwrap();
    assert_eq!(after, sequences);
    assert_eq!(
        app.world().resource::<DeltasSent>().0,
        sent,
        "a delta was sent"
    );
}

/// Set by the `attach` of an [`Attaching`] generator.
#[derive(Resource)]
struct Attached;

/// A generator that gives [`higher_floor`] once it is attached, and air
/// before.
struct Attaching {
    attached: bool,
}

impl VoxelWorldGenerator<u8> for Attaching {
    fn chunk(&self, _key: ChunkKey) -> ChunkAnswer<VoxelLookupFn<u8>> {
        if self.attached {
            ChunkAnswer::Voxels(Box::new(higher_floor))
        } else {
            ChunkAnswer::Voxels(Box::new(|_| WorldVoxel::Air))
        }
    }

    fn attach(&mut self, world: &mut World) {
        world.insert_resource(Attached);
        self.attached = true;
    }
}

#[test]
fn set_generator_attaches_the_generator_before_any_chunk_reads_it() {
    let (mut app, _generator) = scripted_app();
    until_ready::<InvalidatedWorld>(&mut app);

    set_generator::<InvalidatedWorld>(&mut app, Attaching { attached: false });
    update_until(&mut app, "the origin chunk to show the new voxels", |app| {
        get_voxel::<InvalidatedWorld>(app, IVec3::new(5, 6, 5)) == WorldVoxel::Solid(2)
    });
    assert!(app.world().contains_resource::<Attached>());
}

#[test]
fn set_generator_drops_the_ranges_the_old_generator_had_not_reported() {
    let (mut app, old) = scripted_app();
    until_ready::<InvalidatedWorld>(&mut app);
    old.invalidate(VoxelRange::EVERYTHING);
    let calls = old.invalidation_calls();
    let new = ScriptedGenerator::default();

    set_generator::<InvalidatedWorld>(&mut app, new.clone());
    run(&mut app, 5);
    assert_eq!(old.invalidation_calls(), calls);
    assert_eq!(new.invalidation_calls(), 5);
}

#[test]
fn set_generator_asks_the_new_generator_for_the_chunks_waiting_for_data() {
    let config = InvalidatedWorld {
        generator: ScriptedGenerator::new(floor),
    };
    let old = config.generator.clone();
    let mut app = app_of(config);
    let origin = ChunkKey::new(IVec3::ZERO, 0);
    update_until(&mut app, "the origin chunk to be wanted", |_| {
        old.wanted().contains(&origin)
    });
    let new = ScriptedGenerator::new(higher_floor);

    set_generator::<InvalidatedWorld>(&mut app, new.clone());
    app.update();
    assert!(
        new.wanted().contains(&origin),
        "the new generator isn't asked"
    );
    assert_eq!(
        chunk_status_of::<InvalidatedWorld>(&mut app, origin),
        Some(ChunkStatus::Pending)
    );
    new.release_all();
    until_ready::<InvalidatedWorld>(&mut app);
    assert_eq!(
        get_voxel::<InvalidatedWorld>(&mut app, IVec3::new(5, 6, 5)),
        WorldVoxel::Solid(2)
    );
}
