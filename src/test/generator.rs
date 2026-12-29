use std::sync::atomic::{AtomicUsize, Ordering};

use bevy::camera::CameraProjection;
use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;

use super::scripted_generator::ScriptedGenerator;
use super::{
    chunk_data, chunk_status, move_cameras, spawn_camera, test_plugins, update_until,
};
use crate::prelude::*;

/// A generator of its own type: solid `material` below `floor` and air above
/// it, with every chunk below y = -32 hinted all of material 7.
struct Floor {
    floor: i32,
    material: u8,
}

impl VoxelWorldGenerator<u8> for Floor {
    fn chunk(&self, _key: ChunkKey) -> ChunkAnswer<VoxelLookupFn<u8>> {
        let (floor, material) = (self.floor, self.material);
        ChunkAnswer::Voxels(Box::new(move |pos| {
            if pos.y < floor {
                WorldVoxel::Solid(material)
            } else {
                WorldVoxel::Air
            }
        }))
    }

    fn fill_hint(&self, key: ChunkKey) -> FillHint<u8> {
        if key.position.y + key.extent() <= -1 {
            FillHint::Uniform(WorldVoxel::Solid(7))
        } else {
            FillHint::Unknown
        }
    }
}

#[derive(Resource, Clone, Default)]
struct StructWorld;

impl VoxelWorldConfig for StructWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        1
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn generator(&self) -> impl VoxelWorldGenerator<Self::MaterialIndex> {
        Floor {
            floor: 3,
            material: 2,
        }
    }
}

/// Runs `C` until the chunk at the origin is published, and returns what
/// `get_voxel` reads at `positions`.
fn voxels_of<C: VoxelWorldConfig<MaterialIndex = u8>>(
    app: &mut App,
    positions: &[IVec3],
) -> Vec<WorldVoxel> {
    let positions = positions.to_vec();
    update_until(app, "the chunk at the origin to be published", |app| {
        chunk_data::<C>(app, IVec3::ZERO).is_some()
    });
    app.world_mut()
        .run_system_once(move |voxel_world: VoxelWorld<C>| {
            positions
                .iter()
                .map(|&position| voxel_world.get_voxel(position))
                .collect::<Vec<_>>()
        })
        .unwrap()
}

fn world_app<C: VoxelWorldConfig>() -> App {
    let mut app = App::new();
    app.add_plugins((test_plugins(), VoxelWorldPlugin::<C>::minimal()))
        .add_systems(Startup, spawn_camera::<C>);
    app
}

#[test]
fn a_struct_generator_gives_the_voxels_and_the_fill_hints_of_the_world() {
    let mut app = world_app::<StructWorld>();
    let voxels = voxels_of::<StructWorld>(
        &mut app,
        // In the published chunk, then far below any chunk.
        &[
            IVec3::new(4, 2, 4),
            IVec3::new(4, 3, 4),
            IVec3::new(0, -5000, 0),
        ],
    );
    assert_eq!(
        voxels,
        [WorldVoxel::Solid(2), WorldVoxel::Air, WorldVoxel::Solid(7)]
    );
}

/// A world whose generator is picked at runtime from its `from_floor` field.
#[derive(Resource, Clone)]
struct ChosenWorld {
    from_floor: bool,
}

impl Default for ChosenWorld {
    fn default() -> Self {
        Self { from_floor: true }
    }
}

impl VoxelWorldConfig for ChosenWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        1
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn generator(&self) -> impl VoxelWorldGenerator<Self::MaterialIndex> {
        let chosen: Box<dyn VoxelWorldGenerator<u8>> = if self.from_floor {
            Box::new(Floor {
                floor: 3,
                material: 5,
            })
        } else {
            Box::new(generator_fn(|_key| |_pos| WorldVoxel::Solid(6)))
        };
        chosen
    }
}

#[test]
fn a_boxed_generator_chosen_at_runtime_gives_the_voxels_of_the_world() {
    let mut app = world_app::<ChosenWorld>();
    let voxels = voxels_of::<ChosenWorld>(&mut app, &[IVec3::new(1, 2, 1)]);
    assert_eq!(voxels, [WorldVoxel::Solid(5)]);

    let mut app = world_app::<ChosenWorld>();
    app.insert_resource(ChosenWorld { from_floor: false });
    let voxels = voxels_of::<ChosenWorld>(&mut app, &[IVec3::new(1, 5, 1)]);
    assert_eq!(voxels, [WorldVoxel::Solid(6)]);
}

/// Stripes of material 1 on every even voxel row, and air between.
fn stripes(_key: ChunkKey) -> impl FnMut(IVec3) -> WorldVoxel + Send + 'static {
    |pos| {
        if pos.y.rem_euclid(2) == 0 {
            WorldVoxel::Solid(1)
        } else {
            WorldVoxel::Air
        }
    }
}

#[derive(Resource, Clone, Default)]
struct NamedFunctionWorld;

impl VoxelWorldConfig for NamedFunctionWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        1
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn generator(&self) -> impl VoxelWorldGenerator<Self::MaterialIndex> {
        generator_fn(stripes).with_fill_hint(|key| {
            if key.position.y >= 10 {
                FillHint::Uniform(WorldVoxel::Solid(3))
            } else {
                FillHint::Unknown
            }
        })
    }
}

#[test]
fn a_generator_from_a_named_function_gives_the_voxels_and_its_added_fill_hints() {
    let mut app = world_app::<NamedFunctionWorld>();
    let voxels = voxels_of::<NamedFunctionWorld>(
        &mut app,
        &[
            IVec3::new(2, 4, 2),
            IVec3::new(2, 5, 2),
            IVec3::new(0, 5001, 0),
        ],
    );
    assert_eq!(
        voxels,
        [WorldVoxel::Solid(1), WorldVoxel::Air, WorldVoxel::Solid(3)]
    );
}

/// How many times `CountedWorld::generator` ran.
static GENERATORS_BUILT: AtomicUsize = AtomicUsize::new(0);

/// The material a `Counted` generator reads from the world in `attach`, and
/// how many times `attach` ran.
#[derive(Resource)]
struct Attached {
    material: u8,
    count: usize,
}

/// A generator that takes its material from the world when attached, so its
/// voxels show that `attach` ran before any chunk task read them.
struct Counted {
    material: Option<u8>,
}

impl VoxelWorldGenerator<u8> for Counted {
    fn chunk(&self, _key: ChunkKey) -> ChunkAnswer<VoxelLookupFn<u8>> {
        let voxel = match self.material {
            Some(material) => WorldVoxel::Solid(material),
            None => WorldVoxel::Air,
        };
        ChunkAnswer::Voxels(Box::new(move |_pos| voxel))
    }

    fn attach(&mut self, world: &mut World) {
        let mut attached = world.resource_mut::<Attached>();
        attached.count += 1;
        self.material = Some(attached.material);
    }
}

#[derive(Resource, Clone, Default)]
struct CountedWorld {
    distance: u32,
}

impl VoxelWorldConfig for CountedWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        1 + self.distance
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn generator(&self) -> impl VoxelWorldGenerator<Self::MaterialIndex> {
        GENERATORS_BUILT.fetch_add(1, Ordering::SeqCst);
        Counted { material: None }
    }
}

#[test]
fn the_generator_is_built_and_attached_once_and_kept_when_the_config_changes() {
    let mut app = world_app::<CountedWorld>();
    app.insert_resource(Attached {
        material: 4,
        count: 0,
    });
    let voxels = voxels_of::<CountedWorld>(&mut app, &[IVec3::new(3, 3, 3)]);
    assert_eq!(voxels, [WorldVoxel::Solid(4)]);

    app.world_mut().resource_mut::<CountedWorld>().distance = 2;
    for _ in 0..5 {
        app.update();
    }
    app.world_mut().resource_mut::<CountedWorld>().distance = 0;
    for _ in 0..5 {
        app.update();
    }

    assert_eq!(GENERATORS_BUILT.load(Ordering::SeqCst), 1);
    assert_eq!(app.world().resource::<Attached>().count, 1);
}

/// A world with the default despawning, whose generator records the streaming
/// reach.
#[derive(Resource, Clone, Default)]
struct ReachWorld {
    generator: ScriptedGenerator,
}

impl VoxelWorldConfig for ReachWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        4
    }

    fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
        ChunkSpawnStrategy::Close
    }

    fn generator(&self) -> impl VoxelWorldGenerator<Self::MaterialIndex> {
        self.generator.clone()
    }
}

fn reach_generator(app: &App) -> ScriptedGenerator {
    app.world().resource::<ReachWorld>().generator.clone()
}

#[test]
fn the_generator_receives_the_streaming_reach_each_frame() {
    let mut app = world_app::<ReachWorld>();
    for _ in 0..3 {
        app.update();
    }
    assert_eq!(reach_generator(&app).reaches(), 3);
    let reach = reach_generator(&app).last_reach().unwrap();
    // The camera sits in the chunk at the origin.
    assert_eq!(
        reach.bounds(),
        Some(VoxelRange::new(IVec3::splat(-4 * 32), IVec3::splat(5 * 32)))
    );
}

#[test]
fn turning_the_camera_round_retires_chunks_but_does_not_change_the_reach() {
    let mut app = App::new();
    app.add_plugins((test_plugins(), VoxelWorldPlugin::<ReachWorld>::minimal()))
        .add_systems(Startup, spawn_seeing_camera);
    // In view of the camera, which looks at the origin from the chunk there,
    // and outside its protected radius.
    let ahead = IVec3::new(-2, 0, -2);
    update_until(&mut app, "the chunk ahead to spawn", |app| {
        chunk_status::<ReachWorld>(app, ahead).is_some()
    });
    let ranges = [
        VoxelRange::of_chunk(ChunkKey::new(ahead, 0)),
        VoxelRange::of_chunk(ChunkKey::new(IVec3::new(2, 0, 2), 0)),
        VoxelRange::of_chunk(ChunkKey::new(IVec3::new(9, 0, 0), 0)),
    ];
    let answers = |app: &App| {
        let reach = reach_generator(app).last_reach().unwrap();
        let levels: Vec<_> = ranges
            .iter()
            .map(|&range| (reach.finest_level_in(range), reach.still_reaches(range, 0)))
            .collect();
        (reach.bounds(), levels)
    };
    let facing = answers(&app);
    assert_eq!(facing.1[0], (Some(0), true));
    assert_eq!(
        facing.1[1],
        (Some(0), true),
        "behind the camera is in reach"
    );
    assert_eq!(facing.1[2], (None, false));

    move_cameras::<ReachWorld>(
        &mut app,
        Transform::from_xyz(10.0, 10.0, 10.0).looking_at(Vec3::splat(20.0), Vec3::Y),
    );
    update_until(&mut app, "the chunk now behind to retire", |app| {
        chunk_status::<ReachWorld>(app, ahead).is_none()
    });

    assert_eq!(answers(&app), facing);
}

/// Spawns a camera like that of `spawn_camera`, with the projection a renderer
/// would give it, so that the world can tell which chunks the camera sees.
fn spawn_seeing_camera(mut commands: Commands) {
    let mut camera = Camera::default();
    camera.computed.clip_from_view = PerspectiveProjection {
        aspect_ratio: 16.0 / 9.0,
        ..default()
    }
    .get_clip_from_view();
    commands.spawn((
        Camera3d::default(),
        camera,
        Transform::from_xyz(10.0, 10.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y),
        VoxelWorldCamera::<ReachWorld>::default(),
    ));
}

/// A world that keeps the default generator.
#[derive(Resource, Clone, Default)]
struct DefaultWorld;

impl VoxelWorldConfig for DefaultWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        1
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }
}

#[test]
fn the_default_generator_gives_unset_voxels_and_no_fill_hints() {
    let mut app = world_app::<DefaultWorld>();
    let voxels = voxels_of::<DefaultWorld>(
        &mut app,
        // In the published chunk, then far below any chunk.
        &[IVec3::new(4, 2, 4), IVec3::new(0, -5000, 0)],
    );
    assert_eq!(voxels, [WorldVoxel::Unset, WorldVoxel::Unset]);
}

#[test]
fn an_inactive_camera_gives_the_generator_a_streaming_reach() {
    let mut app = App::new();
    app.add_plugins((test_plugins(), VoxelWorldPlugin::<ReachWorld>::minimal()));
    app.update();
    assert_eq!(reach_generator(&app).last_reach().unwrap().bounds(), None);

    app.world_mut().spawn((
        Camera {
            is_active: false,
            ..default()
        },
        Camera3d::default(),
        VoxelWorldCamera::<ReachWorld>::default(),
    ));
    app.update();
    let reach = reach_generator(&app).last_reach().unwrap();
    let origin = VoxelRange::of_chunk(ChunkKey::new(IVec3::ZERO, 0));
    assert_eq!(reach.finest_level_in(origin), Some(0));
    assert!(reach.still_reaches(origin, 0));
}
