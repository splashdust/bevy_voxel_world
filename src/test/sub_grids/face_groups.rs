//! Tests of the face groups of sub-grid chunks: their translucent faces draw
//! from children of the chunks, as in the world, land with the opaque meshes
//! in a handover, sort in the frame of the sub-grid, keep the shadow settings
//! of the crate under a `Propagate`, and follow changes of the declaration.

use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;

use crate::chunk_lifecycle::ChunkStateOf;
use crate::prelude::*;
use crate::test::{
    meshing_app, record_chunk_messages, recorded, update_until, DefaultVoxelMaterial,
};

const STONE: u8 = 1;
const LEAVES: u8 = 2;
const GLASS: u8 = 3;
const TINT: u8 = 4;

/// Stone below y = 0, and air above.
fn ground(position: IVec3) -> WorldVoxel {
    if position.y < 0 {
        WorldVoxel::Solid(STONE)
    } else {
        WorldVoxel::Air
    }
}

/// A world of the voxels `voxels` returns, with leaves cutout, glass drawn as
/// `glass` says or opaque where `None`, and tint multiplied, seen from a
/// camera at (10, 10, 10). Once `slow`, it runs two chunk tasks at a time.
///
/// A camera with no render target casts no spawning rays, so only the chunk
/// of the camera and the chunks beside it spawn.
#[derive(Resource, Clone)]
struct HullWorld {
    voxels: fn(IVec3) -> WorldVoxel,
    glass: Option<Translucency>,
    rendering: MaterialRenderSettings,
    slow: bool,
}

impl Default for HullWorld {
    fn default() -> Self {
        Self {
            voxels: ground,
            glass: Some(Translucency::blended()),
            rendering: MaterialRenderSettings::default(),
            slow: false,
        }
    }
}

impl VoxelWorldConfig for HullWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        2
    }

    fn min_despawn_distance(&self) -> u32 {
        2
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn max_active_chunk_threads(&self) -> usize {
        if self.slow {
            2
        } else {
            bevy::tasks::available_parallelism()
        }
    }

    fn generator(&self) -> impl VoxelWorldGenerator<Self::MaterialIndex> {
        let voxels = self.voxels;
        generator_fn(move |_key| voxels)
    }

    fn translucent_materials(&self) -> Vec<(u8, Translucency)> {
        let mut materials = vec![
            (LEAVES, Translucency::cutout()),
            (TINT, Translucency::multiplied()),
        ];
        materials.extend(self.glass.map(|glass| (GLASS, glass)));
        materials
    }

    fn material_render_settings(&self) -> MaterialRenderSettings {
        self.rendering.clone()
    }
}

/// Where the camera of a [`HullWorld`] stands.
const CAMERA: Vec3 = Vec3::new(10.0, 10.0, 10.0);

fn spawn_camera(mut commands: Commands) {
    let transform = Transform::from_translation(CAMERA);
    commands.spawn((
        Camera3d::default(),
        transform,
        GlobalTransform::from(transform),
        VoxelWorldCamera::<HullWorld>::default(),
    ));
}

/// Runs `f` on the voxel world in a system of its own, whose commands apply
/// when it returns.
fn run<T: 'static>(
    app: &mut App,
    mut f: impl FnMut(&mut VoxelWorld<HullWorld>) -> T + Send + Sync + 'static,
) -> T {
    app.world_mut()
        .run_system_once(move |mut voxel_world: VoxelWorld<HullWorld>| {
            f(&mut voxel_world)
        })
        .unwrap()
}

/// Runs `app` until it has chunks, and every chunk has been Ready for a few
/// frames in a row.
fn settle(app: &mut App) {
    let mut frames = 0;
    update_until(app, "every chunk to be ready", |app| {
        let states: Vec<ChunkStatus> = app
            .world_mut()
            .query::<&ChunkStateOf<HullWorld>>()
            .iter(app.world())
            .map(|state| state.status())
            .collect();
        let ready = !states.is_empty()
            && states.iter().all(|status| *status == ChunkStatus::Ready);
        frames = if ready { frames + 1 } else { 0 };
        frames >= 5
    });
}

/// An app of `world` with the default material, settled.
fn settled(world: HullWorld) -> App {
    let mut app = meshing_app();
    app.add_plugins(VoxelWorldPlugin::with_config(world))
        .add_systems(Startup, spawn_camera);
    settle(&mut app);
    app
}

/// Spawns a sub-grid at `transform` holding each of `voxels`, and runs the
/// app until its chunks show.
fn spawn_holding(
    app: &mut App,
    transform: Transform,
    voxels: Vec<(IVec3, u8)>,
) -> Entity {
    let entity = run(app, move |voxel_world| {
        let entity = voxel_world.spawn_sub_grid(transform);
        let mut grid = voxel_world.grid_mut(Grid::SubGrid(entity)).unwrap();
        for (position, material) in &voxels {
            grid.set_voxel(*position, WorldVoxel::Solid(*material));
        }
        entity
    });
    settle(app);
    entity
}

/// The chunk entities of the grid of `sub_grid`, or of the world for `None`.
fn chunks_of(app: &mut App, sub_grid: Option<Entity>) -> Vec<Entity> {
    app.world_mut()
        .query::<(Entity, &Chunk<HullWorld>, Option<&ChildOf>)>()
        .iter(app.world())
        .filter(|(_, chunk, child_of)| match sub_grid {
            None => chunk.grid_key().is_world(),
            Some(sub_grid) => {
                child_of.is_some_and(|child_of| child_of.parent() == sub_grid)
            }
        })
        .map(|(entity, _, _)| entity)
        .collect()
}

/// The alpha mode of the material of `entity`, if it draws a mesh with a
/// material of the world.
fn alpha_mode(app: &App, entity: Entity) -> Option<AlphaMode> {
    app.world().get::<Mesh3d>(entity)?;
    let handle = &app
        .world()
        .get::<MeshMaterial3d<DefaultVoxelMaterial>>(entity)?
        .0;
    let materials = app.world().resource::<Assets<DefaultVoxelMaterial>>();
    Some(materials.get(handle)?.base.alpha_mode)
}

/// The children of `chunk` that draw a mesh, each with the name of the alpha
/// mode of its material, sorted by that name.
fn group_children(app: &mut App, chunk: Entity) -> Vec<(String, Entity)> {
    let children: Vec<Entity> = app
        .world_mut()
        .query_filtered::<(Entity, &ChildOf), With<Mesh3d>>()
        .iter(app.world())
        .filter(|(_, child_of)| child_of.parent() == chunk)
        .map(|(entity, _)| entity)
        .collect();
    let mut groups: Vec<(String, Entity)> = children
        .into_iter()
        .map(|child| {
            let mode = alpha_mode(app, child).expect("a child has no material");
            (format!("{mode:?}"), child)
        })
        .collect();
    groups.sort();
    groups
}

/// The names of the alpha modes the children of the chunks of `sub_grid`
/// draw with, or of the world for `None`, sorted.
fn groups_of(app: &mut App, sub_grid: Option<Entity>) -> Vec<String> {
    let mut groups: Vec<String> = chunks_of(app, sub_grid)
        .into_iter()
        .flat_map(|chunk| group_children(app, chunk))
        .map(|(mode, _)| mode)
        .collect();
    groups.sort();
    groups
}

/// The one child of the chunks of `sub_grid` that draws with `mode`.
fn child_of_mode(app: &mut App, sub_grid: Entity, mode: AlphaMode) -> Entity {
    let name = format!("{mode:?}");
    let found: Vec<Entity> = chunks_of(app, Some(sub_grid))
        .into_iter()
        .flat_map(|chunk| group_children(app, chunk))
        .filter(|(mode, _)| *mode == name)
        .map(|(_, child)| child)
        .collect();
    assert_eq!(found.len(), 1, "children of {name}: {found:?}");
    found[0]
}

/// A sub-grid of a stone frame from (0, 0, 0) to (6, 6, 0), whose inside is a
/// window of glass, with one voxel of leaves and one of tint beside it.
///
/// Stone hides the sides of the glass, so every blended face of the window
/// looks along z or against it.
fn windscreen() -> Vec<(IVec3, u8)> {
    let mut voxels = Vec::new();
    for x in 0..=6 {
        for y in 0..=6 {
            let edge = x == 0 || x == 6 || y == 0 || y == 6;
            voxels.push((IVec3::new(x, y, 0), if edge { STONE } else { GLASS }));
        }
    }
    voxels.push((IVec3::new(9, 0, 0), LEAVES));
    voxels.push((IVec3::new(11, 0, 0), TINT));
    voxels
}

#[test]
fn making_a_material_opaque_runs_the_chunk_tasks_of_sub_grid_chunks_holding_it_again() {
    let mut app = settled(HullWorld::default());
    let sub_grid =
        spawn_holding(&mut app, Transform::from_xyz(2.0, 4.0, 2.0), windscreen());
    assert_eq!(
        groups_of(&mut app, Some(sub_grid)),
        ["Blend", "Mask(0.5)", "Multiply"]
    );
    record_chunk_messages::<ChunkWillRemesh<HullWorld>>(&mut app);
    app.update();
    app.update();

    app.world_mut().resource_mut::<HullWorld>().glass = None;
    update_until(&mut app, "the window to draw opaque", |app| {
        groups_of(app, Some(sub_grid)) == ["Mask(0.5)", "Multiply"]
    });
    let reran = recorded::<ChunkWillRemesh<HullWorld>>(&app)
        .messages
        .iter()
        .any(|(_, message)| message.grid == Grid::SubGrid(sub_grid));
    assert!(reran, "no chunk task of the sub-grid started");
}

#[test]
fn a_change_of_how_a_material_draws_remeshes_the_sub_grid_chunks_holding_it() {
    let mut app = settled(HullWorld::default());
    let sub_grid =
        spawn_holding(&mut app, Transform::from_xyz(2.0, 4.0, 2.0), windscreen());
    record_chunk_messages::<ChunkPublished<HullWorld>>(&mut app);
    app.update();
    app.update();
    let published = |app: &App| {
        recorded::<ChunkPublished<HullWorld>>(app)
            .messages
            .iter()
            .filter(|(_, message)| message.grid == Grid::SubGrid(sub_grid))
            .count()
    };
    let before = published(&app);

    app.world_mut().resource_mut::<HullWorld>().glass = Some(Translucency::cutout());
    update_until(&mut app, "the window to draw cutout", |app| {
        groups_of(app, Some(sub_grid)) == ["Mask(0.5)", "Multiply"]
    });
    for _ in 0..3 {
        app.update();
    }
    assert_eq!(published(&app), before, "a remesh published voxel data");
}

/// The entities whose `Mesh3d` changed in the last frame, as a renderer
/// extracting meshes would see them, and every mesh asset added or modified
/// since the recording started, which a renderer would upload.
#[derive(Resource, Default)]
struct MeshesChanged(Vec<Entity>, Vec<AssetId<Mesh>>);

fn record_changed_meshes(
    mut changed: ResMut<MeshesChanged>,
    meshes: Query<Entity, Changed<Mesh3d>>,
    mut events: MessageReader<AssetEvent<Mesh>>,
) {
    changed.0 = meshes.iter().collect();
    for event in events.read() {
        if let AssetEvent::Added { id } | AssetEvent::Modified { id } = event {
            changed.1.push(*id);
        }
    }
}

/// Runs a frame of `app` with the sub-grid `sub_grid` at `transform`, and
/// returns the entities whose `Mesh3d` changed in that frame.
fn frame_at(app: &mut App, sub_grid: Entity, transform: Transform) -> Vec<Entity> {
    *app.world_mut().get_mut::<Transform>(sub_grid).unwrap() = transform;
    app.update();
    app.world().resource::<MeshesChanged>().0.clone()
}

/// Settles an app of `world` holding the [`windscreen`] in a sub-grid, which
/// records the meshes that change each frame, and returns it with the
/// sub-grid.
fn moving_windscreen(world: HullWorld) -> (App, Entity) {
    let mut app = settled(world);
    app.init_resource::<MeshesChanged>()
        .add_systems(Last, record_changed_meshes);
    let sub_grid =
        spawn_holding(&mut app, Transform::from_xyz(2.0, 4.0, 2.0), windscreen());
    (app, sub_grid)
}

#[test]
fn a_moving_sub_grid_marks_mesh_changed_on_its_blended_children_only() {
    let (mut app, sub_grid) = moving_windscreen(HullWorld::default());
    let glass = child_of_mode(&mut app, sub_grid, AlphaMode::Blend);
    let leaves = child_of_mode(&mut app, sub_grid, AlphaMode::Mask(0.5));
    let tint = child_of_mode(&mut app, sub_grid, AlphaMode::Multiply);
    let handle = app.world().get::<Mesh3d>(glass).unwrap().0.clone();
    app.world_mut().resource_mut::<MeshesChanged>().1.clear();

    for step in 1..=5 {
        let pose = Transform::from_xyz(2.0 + 0.3 * step as f32, 4.0, 2.0)
            .with_rotation(Quat::from_rotation_y(0.1 * step as f32));
        let changed = frame_at(&mut app, sub_grid, pose);
        assert!(changed.contains(&glass), "step {step}: {changed:?}");
        assert!(!changed.contains(&leaves), "step {step}");
        assert!(!changed.contains(&tint), "step {step}");
    }
    let still = *app.world().get::<Transform>(sub_grid).unwrap();
    let changed = frame_at(&mut app, sub_grid, still);
    assert!(!changed.contains(&glass), "marked while still");

    // The window faces two opposite ways, so it never resorts: each mark
    // came from the move, and left the mesh asset as it was, so nothing
    // would upload it again.
    assert_eq!(app.world().get::<Mesh3d>(glass).unwrap().0, handle);
    let uploads = &app.world().resource::<MeshesChanged>().1;
    assert!(!uploads.contains(&handle.id()), "the glass mesh changed");
}

#[test]
fn a_moving_sub_grid_marks_nothing_under_the_fixed_order() {
    let (mut app, sub_grid) = moving_windscreen(HullWorld {
        rendering: MaterialRenderSettings {
            blended_order: BlendedOrder::Fixed,
            ..default()
        },
        ..default()
    });
    let children: Vec<Entity> = chunks_of(&mut app, Some(sub_grid))
        .into_iter()
        .flat_map(|chunk| group_children(&mut app, chunk))
        .map(|(_, child)| child)
        .collect();
    assert!(!children.is_empty());

    for step in 1..=3 {
        let pose = Transform::from_xyz(2.0 + 0.3 * step as f32, 4.0, 2.0);
        let changed = frame_at(&mut app, sub_grid, pose);
        assert!(
            children.iter().all(|child| !changed.contains(child)),
            "step {step}: {changed:?}"
        );
    }
}

#[test]
fn a_moving_sub_grid_marks_its_blended_children_under_oit_on_a_device_that_cant_run_it() {
    // A headless app has no render device, so blended faces sort.
    let (mut app, sub_grid) = moving_windscreen(HullWorld {
        rendering: MaterialRenderSettings {
            blended_order: BlendedOrder::OrderIndependent,
            ..default()
        },
        ..default()
    });
    let glass = child_of_mode(&mut app, sub_grid, AlphaMode::Blend);
    let pose = Transform::from_xyz(2.3, 4.0, 2.0);
    assert!(frame_at(&mut app, sub_grid, pose).contains(&glass));
}

/// A hollow box of glass from (0, 0, 0) to (8, 8, 8), whose blended faces
/// look in all six directions, so its mesh sorts for the camera.
fn glass_box() -> Vec<(IVec3, u8)> {
    let mut voxels = Vec::new();
    for x in 0..=8 {
        for y in 0..=8 {
            for z in 0..=8 {
                let position = IVec3::new(x, y, z);
                let wall = position.cmpeq(IVec3::ZERO) | position.cmpeq(IVec3::splat(8));
                if wall.any() {
                    voxels.push((position, GLASS));
                }
            }
        }
    }
    voxels
}

/// The triangles of the mesh of `child`, in the order they draw, in the frame
/// of the mesh.
fn triangles(app: &App, child: Entity) -> Vec<[Vec3; 3]> {
    let handle = &app.world().get::<Mesh3d>(child).unwrap().0;
    let mesh = app.world().resource::<Assets<Mesh>>().get(handle).unwrap();
    let Some(bevy::mesh::VertexAttributeValues::Float32x3(positions)) =
        mesh.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        panic!("the mesh has no positions");
    };
    let corners: Vec<usize> = mesh.indices().expect("no indices").iter().collect();
    corners
        .as_chunks::<3>()
        .0
        .iter()
        .map(|corners| corners.map(|corner| Vec3::from(positions[corner])))
        .collect()
}

/// The camera of the world in the frame of the mesh of `child`.
fn camera_in_mesh_frame(app: &mut App, child: Entity) -> Vec3 {
    let camera = app
        .world_mut()
        .query_filtered::<&GlobalTransform, With<VoxelWorldCamera<HullWorld>>>()
        .single(app.world())
        .unwrap()
        .translation();
    let mesh_from_world = app
        .world()
        .get::<GlobalTransform>(child)
        .unwrap()
        .affine()
        .inverse();
    mesh_from_world.transform_point3(camera)
}

/// Whether the triangles draw farthest first, by the distance from `camera`
/// to the centre of each triangle.
fn back_to_front(triangles: &[[Vec3; 3]], camera: Vec3) -> bool {
    triangles.windows(2).all(|pair| {
        let [before, after] =
            [&pair[0], &pair[1]].map(|t| ((t[0] + t[1] + t[2]) / 3.0).distance(camera));
        before + 1e-4 >= after
    })
}

#[test]
fn a_turned_sub_grid_sorts_its_glass_for_the_camera_in_the_frame_of_its_grid() {
    let mut app = settled(HullWorld::default());
    let sub_grid = spawn_holding(&mut app, Transform::IDENTITY, glass_box());
    let glass = child_of_mode(&mut app, sub_grid, AlphaMode::Blend);
    let first = triangles(&app, glass);
    assert!(back_to_front(&first, camera_in_mesh_frame(&mut app, glass)));

    // Turned half a turn, the box shows the camera its other side.
    *app.world_mut().get_mut::<Transform>(sub_grid).unwrap() =
        Transform::from_rotation(Quat::from_rotation_y(std::f32::consts::PI));
    app.update();
    let camera = camera_in_mesh_frame(&mut app, glass);
    assert!(!back_to_front(&first, camera));
    update_until(&mut app, "the box to sort for the turned camera", |app| {
        back_to_front(&triangles(app, glass), camera)
    });
}

#[test]
fn a_camera_riding_a_sub_grid_never_resorts_its_glass() {
    let mut app = settled(HullWorld::default());
    let sub_grid = spawn_holding(&mut app, Transform::IDENTITY, glass_box());
    let glass = child_of_mode(&mut app, sub_grid, AlphaMode::Blend);
    let camera = app
        .world_mut()
        .query_filtered::<Entity, With<VoxelWorldCamera<HullWorld>>>()
        .single(app.world())
        .unwrap();
    // A camera on the corner of a voxel would flip between the voxels
    // around it with rounding as the sub-grid moves, so it sits inside one.
    app.world_mut()
        .entity_mut(camera)
        .insert((ChildOf(sub_grid), Transform::from_translation(CAMERA + 0.5)));
    for _ in 0..5 {
        app.update();
    }
    let order = triangles(&app, glass);

    for step in 1..=10 {
        let pose = Transform::from_xyz(3.0 * step as f32, 0.5 * step as f32, 0.0)
            .with_rotation(Quat::from_rotation_y(0.4 * step as f32));
        *app.world_mut().get_mut::<Transform>(sub_grid).unwrap() = pose;
        app.update();
        assert_eq!(triangles(&app, glass), order, "step {step}: it resorted");
    }
}

#[test]
fn adding_and_removing_a_propagated_not_shadow_caster_on_a_sub_grid_leaves_it_on_glass() {
    use bevy::app::{HierarchyPropagatePlugin, Propagate};
    use bevy::light::NotShadowCaster;

    let mut app = settled(HullWorld::default());
    app.add_plugins(HierarchyPropagatePlugin::<NotShadowCaster>::new(Update));
    let sub_grid =
        spawn_holding(&mut app, Transform::from_xyz(2.0, 4.0, 2.0), windscreen());
    let glass = child_of_mode(&mut app, sub_grid, AlphaMode::Blend);
    let leaves = child_of_mode(&mut app, sub_grid, AlphaMode::Mask(0.5));
    let tint = child_of_mode(&mut app, sub_grid, AlphaMode::Multiply);
    let casts_none =
        |app: &App, entity| app.world().get::<NotShadowCaster>(entity).is_some();

    app.world_mut()
        .entity_mut(sub_grid)
        .insert(Propagate(NotShadowCaster));
    app.update();
    app.update();
    assert!(
        casts_none(&app, leaves),
        "the propagate didn't reach the leaves"
    );

    app.world_mut()
        .entity_mut(sub_grid)
        .remove::<Propagate<NotShadowCaster>>();
    app.update();
    app.update();
    assert!(!casts_none(&app, leaves));
    assert!(casts_none(&app, glass));
    assert!(casts_none(&app, tint));
}

/// The `Lifted` messages an app read, each with the frame it arrived in.
#[derive(Resource, Default)]
struct LiftedLog(Vec<(u32, Entity)>);

fn record_lifted(
    mut log: ResMut<LiftedLog>,
    mut lifted: MessageReader<Lifted<HullWorld>>,
    frame: Res<bevy::diagnostic::FrameCount>,
) {
    let frame = frame.0;
    log.0
        .extend(lifted.read().map(|message| (frame, message.sub_grid)));
}

/// What each chunk of every grid shows: by the grid, as the entity of its
/// sub-grid or `None` for the world, and the position of the chunk, the mesh
/// of the chunk and of each child, with the alpha mode it draws with.
type Shown = Vec<(Option<Entity>, IVec3, Vec<(String, AssetId<Mesh>)>)>;

fn shown(app: &mut App) -> Shown {
    let chunks: Vec<(Entity, Option<Entity>, IVec3)> = app
        .world_mut()
        .query::<(Entity, &Chunk<HullWorld>, Option<&ChildOf>)>()
        .iter(app.world())
        .map(|(entity, chunk, child_of)| {
            let grid = (!chunk.grid_key().is_world()).then(|| child_of.unwrap().parent());
            (entity, grid, chunk.key().position)
        })
        .collect();
    let mut shown: Shown = chunks
        .into_iter()
        .map(|(chunk, grid, position)| {
            let mut meshes: Vec<(String, AssetId<Mesh>)> = group_children(app, chunk)
                .into_iter()
                .map(|(mode, child)| {
                    (mode, app.world().get::<Mesh3d>(child).unwrap().id())
                })
                .collect();
            if let Some(mesh) = app.world().get::<Mesh3d>(chunk) {
                meshes.push(("Opaque".to_string(), mesh.id()));
            }
            (grid, position, meshes)
        })
        .filter(|(_, _, meshes)| !meshes.is_empty())
        .collect();
    shown.sort_by_key(|(grid, position, _)| (*grid, position.to_array()));
    shown
}

/// Settles a slow app of `voxels` that records `Lifted`, lifts the solid
/// voxels of the box from `min` inclusive to `max` exclusive out of the
/// world, and runs it until three frames after the lift lands. Returns the
/// app, the sub-grid, the landing frame, and what the chunks showed after
/// each frame from the lift on, with its frame.
fn lift_and_watch(
    voxels: fn(IVec3) -> WorldVoxel,
    min: IVec3,
    max: IVec3,
) -> (App, Entity, u32, Vec<(u32, Shown)>) {
    let mut app = settled(HullWorld {
        voxels,
        slow: true,
        ..default()
    });
    app.init_resource::<LiftedLog>()
        .add_systems(Update, record_lifted);
    let sub_grid = run(&mut app, move |voxel_world| {
        voxel_world
            .lift(Grid::World, min, max, |_, _| true)
            .unwrap()
    });
    let mut frames = Vec::new();
    let mut landed = None;
    update_until(&mut app, "the lift to land", |app| {
        let frame = app.world().resource::<bevy::diagnostic::FrameCount>().0 - 1;
        frames.push((frame, shown(app)));
        landed = landed.or(app.world().resource::<LiftedLog>().0.first().copied());
        landed.is_some_and(|(landing, _)| frame >= landing + 3)
    });
    (app, sub_grid, landed.unwrap().0, frames)
}

/// Glass, leaves, tint and stone in a row on the ground.
fn workbench(position: IVec3) -> WorldVoxel {
    match position {
        IVec3 { x: 12, y: 0, z: 4 } => WorldVoxel::Solid(GLASS),
        IVec3 { x: 13, y: 0, z: 4 } => WorldVoxel::Solid(LEAVES),
        IVec3 { x: 14, y: 0, z: 4 } => WorldVoxel::Solid(TINT),
        IVec3 { x: 15, y: 0, z: 4 } => WorldVoxel::Solid(STONE),
        _ => ground(position),
    }
}

#[test]
fn a_handover_lands_every_face_group_in_the_frame_it_lands_the_opaque_meshes() {
    let (mut app, sub_grid, landing, frames) =
        lift_and_watch(workbench, IVec3::new(12, 0, 4), IVec3::new(16, 1, 5));

    let changed: Vec<u32> = frames
        .windows(2)
        .filter(|pair| pair[0].1 != pair[1].1)
        .map(|pair| pair[1].0)
        .collect();
    assert_eq!(
        changed,
        [landing],
        "frames {:?}",
        frames.first().map(|f| f.0)
    );
    assert_eq!(
        groups_of(&mut app, Some(sub_grid)),
        ["Blend", "Mask(0.5)", "Multiply"]
    );
    assert_eq!(groups_of(&mut app, None), Vec::<String>::new());
}

/// The ground, with a wall of stone along x at z = 20 holding one voxel of
/// glass.
fn window_wall(position: IVec3) -> WorldVoxel {
    let in_wall = position.z == 20
        && (2..=12).contains(&position.x)
        && (0..=8).contains(&position.y);
    match position {
        IVec3 { x: 6, y: 4, z: 20 } => WorldVoxel::Solid(GLASS),
        _ if in_wall => WorldVoxel::Solid(STONE),
        _ => ground(position),
    }
}

#[test]
fn lifting_glass_out_of_a_wall_leaves_no_frame_where_it_shows_in_neither_place() {
    let glass = IVec3::new(6, 4, 20);
    let (mut app, sub_grid, landing, frames) =
        lift_and_watch(window_wall, glass, glass + 1);

    for (frame, shown) in &frames {
        let glass_shown: Vec<Option<Entity>> = shown
            .iter()
            .filter(|(_, _, meshes)| meshes.iter().any(|(mode, _)| mode == "Blend"))
            .map(|(grid, _, _)| *grid)
            .collect();
        let expected = if *frame < landing {
            None
        } else {
            Some(sub_grid)
        };
        assert_eq!(glass_shown, [expected], "frame {frame}, landing {landing}");
    }
    assert_eq!(groups_of(&mut app, None), Vec::<String>::new());
}

/// The ground, with a tree: a trunk of stone at x = z = 24 and a crown of
/// leaves around its top.
fn tree(position: IVec3) -> WorldVoxel {
    let IVec3 { x, y, z } = position;
    if x == 24 && z == 24 && (0..=6).contains(&y) {
        WorldVoxel::Solid(STONE)
    } else if (22..=26).contains(&x) && (5..=8).contains(&y) && (22..=26).contains(&z) {
        WorldVoxel::Solid(LEAVES)
    } else {
        ground(position)
    }
}

#[test]
fn a_felled_tree_keeps_its_translucent_leaves_on_its_sub_grid() {
    let (mut app, sub_grid, _, _) =
        lift_and_watch(tree, IVec3::new(22, 0, 22), IVec3::new(27, 9, 27));

    assert_eq!(groups_of(&mut app, Some(sub_grid)), ["Mask(0.5)"]);
    assert_eq!(groups_of(&mut app, None), Vec::<String>::new());
    // The grid of the sub-grid puts the lowest corner of the tree, at
    // (22, 0, 22) in the world, at (1, 1, 1).
    let leaf = run(&mut app, move |voxel_world| {
        voxel_world
            .grid(Grid::SubGrid(sub_grid))
            .unwrap()
            .get_voxel(IVec3::new(1, 6, 1))
    });
    assert_eq!(leaf, WorldVoxel::Solid(LEAVES));
}
