//! Tests of the order in which the blended faces of a chunk draw, under each
//! `BlendedOrder`. A test reads the index buffer of the mesh of each blended
//! child of a chunk, as the renderer would draw it, and checks that its
//! triangles go back to front for the camera. These tests run in builds with
//! and without `light_propagation`.
//!
//! A headless app has no render device, so it stands for a device that can't
//! run order-independent transparency. A test of the order on a device that
//! can run it says so to the world first.

use std::collections::{HashMap, HashSet};

use bevy::prelude::*;

use super::{chunk_keys, chunk_status_of, meshing_app, move_cameras, update_until};
use crate::prelude::*;

const STONE: u8 = 1;
const GLASS: u8 = 2;
const WATER: u8 = 3;

/// Panes of glass and stone across every chunk: glass at y = 2 and 6, each on
/// stone, so every blended face looks up, from one of two planes.
fn ledges(position: IVec3) -> WorldVoxel {
    match position.y {
        2 | 6 => WorldVoxel::Solid(GLASS),
        1 | 5 => WorldVoxel::Solid(STONE),
        _ => WorldVoxel::Air,
    }
}

/// Sheets of glass across every chunk at y = 2, 6 and 10, in air, so every
/// blended face looks up or down, from one of six planes.
fn sheets(position: IVec3) -> WorldVoxel {
    match position.y {
        2 | 6 | 10 => WorldVoxel::Solid(GLASS),
        _ => WorldVoxel::Air,
    }
}

/// A hollow box of glass in every chunk, with walls at 4 and 12 along each
/// axis, so its blended faces look in all six directions, and from inside it
/// a wall shows through the one in front of it.
fn glass_boxes(position: IVec3) -> WorldVoxel {
    let local = position.rem_euclid(IVec3::splat(32));
    let inside = local.cmpge(IVec3::splat(4)) & local.cmple(IVec3::splat(12));
    let wall = local.cmpeq(IVec3::splat(4)) | local.cmpeq(IVec3::splat(12));
    if inside.all() && wall.any() {
        WorldVoxel::Solid(GLASS)
    } else {
        WorldVoxel::Air
    }
}

/// A tank of glass in every chunk, as in [`glass_boxes`], filled with water,
/// so one blended material sits inside another.
fn glass_tanks(position: IVec3) -> WorldVoxel {
    let local = position.rem_euclid(IVec3::splat(32));
    let inside = local.cmpgt(IVec3::splat(4)) & local.cmplt(IVec3::splat(12));
    match glass_boxes(position) {
        WorldVoxel::Air if inside.all() => WorldVoxel::Solid(WATER),
        voxel => voxel,
    }
}

/// A world of the voxels `voxels` returns, with glass and water blended,
/// drawn in the order `order`, seen from a camera at each of `cameras`.
///
/// A camera with no render target casts no spawning rays, so only the chunk
/// of a camera and the chunks beside it spawn.
#[derive(Resource, Clone)]
struct OrderWorld {
    voxels: fn(IVec3) -> WorldVoxel,
    cameras: Vec<Vec3>,
    order: BlendedOrder,
    /// Whether the cameras are orthographic, looking along -Z.
    orthographic: bool,
}

impl Default for OrderWorld {
    fn default() -> Self {
        Self::of(glass_boxes, Vec3::splat(8.5))
    }
}

impl OrderWorld {
    fn of(voxels: fn(IVec3) -> WorldVoxel, camera: Vec3) -> Self {
        Self {
            voxels,
            cameras: vec![camera],
            order: BlendedOrder::Sorted,
            orthographic: false,
        }
    }

    fn in_order(self, order: BlendedOrder) -> Self {
        Self { order, ..self }
    }
}

impl VoxelWorldConfig for OrderWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        2
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn voxel_lookup_delegate(&self) -> VoxelLookupDelegate<Self::MaterialIndex> {
        let voxels = self.voxels;
        Box::new(move |_, _, _| Box::new(move |position, _| voxels(position)))
    }

    fn translucent_materials(&self) -> Vec<(u8, Translucency)> {
        vec![
            (GLASS, Translucency::blended()),
            (WATER, Translucency::blended()),
        ]
    }

    fn translucent_look(&self) -> TranslucentLook {
        TranslucentLook {
            blended_order: self.order,
            ..default()
        }
    }
}

/// Spawns the cameras of the world. Each camera has its global transform
/// from the start, as it would after a frame of transform propagation.
fn spawn_cameras(world: &mut World) {
    let order = world.resource::<OrderWorld>().clone();
    for camera in order.cameras {
        spawn_camera(
            world,
            Transform::from_translation(camera),
            order.orthographic,
        );
    }
}

/// Spawns a camera of the world at `transform`, with its global transform.
///
/// An orthographic camera gets the render target and projection matrix that
/// Bevy would compute for it, since nothing computes them headless.
fn spawn_camera(world: &mut World, transform: Transform, orthographic: bool) -> Entity {
    let mut entity = world.spawn((
        Camera3d::default(),
        transform,
        GlobalTransform::from(transform),
        VoxelWorldCamera::<OrderWorld>::default(),
    ));
    if orthographic {
        use bevy::camera::CameraProjection;
        let mut projection = OrthographicProjection {
            near: -1000.0,
            ..OrthographicProjection::default_3d()
        };
        projection.update(1280.0, 720.0);
        let mut camera = Camera::default();
        camera.computed.target_info = Some(bevy::camera::RenderTargetInfo {
            physical_size: UVec2::new(1280, 720),
            scale_factor: 1.0,
        });
        camera.computed.clip_from_view = projection.get_clip_from_view();
        entity.insert((camera, Projection::Orthographic(projection)));
    }
    entity.id()
}

fn app_of(world: OrderWorld) -> App {
    let mut app = meshing_app();
    app.add_plugins(VoxelWorldPlugin::with_config(world))
        .add_systems(Startup, spawn_cameras);
    app
}

/// Runs `app` until the same chunks have been Ready for a few frames.
fn settle(app: &mut App) {
    let mut settled = (0, 0);
    update_until(app, "the world to finish streaming", |app| {
        let keys = chunk_keys::<OrderWorld>(app);
        let ready = !keys.is_empty()
            && keys.iter().all(|key| {
                chunk_status_of::<OrderWorld>(app, *key) == Some(ChunkStatus::Ready)
            });
        settled = match ready {
            true if settled.0 == keys.len() => (keys.len(), settled.1 + 1),
            true => (keys.len(), 0),
            false => (0, 0),
        };
        settled.1 >= 5
    });
}

fn settled(world: OrderWorld) -> App {
    let mut app = app_of(world);
    settle(&mut app);
    app
}

fn chunk_entity(app: &mut App, position: IVec3) -> Entity {
    app.world_mut()
        .query::<(Entity, &Chunk<OrderWorld>)>()
        .iter(app.world())
        .find(|(_, chunk)| chunk.key() == ChunkKey::new(position, 0))
        .map(|(entity, _)| entity)
        .unwrap_or_else(|| panic!("no chunk at {position}"))
}

/// The children of `chunk` that draw its blended faces, which are all its
/// children in these worlds.
fn blended_children(app: &mut App, chunk: Entity) -> Vec<Entity> {
    app.world_mut()
        .query_filtered::<(Entity, &ChildOf), With<Mesh3d>>()
        .iter(app.world())
        .filter(|(_, child_of)| child_of.parent() == chunk)
        .map(|(entity, _)| entity)
        .collect()
}

/// The child of `chunk` that draws its blended faces, which is its only
/// child in these worlds.
fn blended_child(app: &mut App, chunk: Entity) -> Option<Entity> {
    let children = blended_children(app, chunk);
    assert!(children.len() <= 1, "a chunk has more than one child");
    children.first().copied()
}

/// The mesh handles of the blended children of the chunk at `position`,
/// ordered by their asset ids.
fn blended_handles(app: &mut App, position: IVec3) -> Vec<Handle<Mesh>> {
    let chunk = chunk_entity(app, position);
    let mut handles: Vec<Handle<Mesh>> = blended_children(app, chunk)
        .into_iter()
        .map(|child| app.world().get::<Mesh3d>(child).unwrap().0.clone())
        .collect();
    handles.sort_by_key(Handle::id);
    handles
}

/// Tells world `app` that its render device can run order-independent
/// transparency, before its first update.
fn on_a_device_that_runs_oit(app: &mut App) {
    app.world_mut()
        .resource_mut::<crate::material_table::WorldMaterials<OrderWorld>>()
        .assume_oit_runs();
}

/// The mesh handle of the blended child of the chunk at `position`.
fn blended_handle(app: &mut App, position: IVec3) -> Handle<Mesh> {
    let chunk = chunk_entity(app, position);
    let child = blended_child(app, chunk).expect("the chunk has no blended child");
    app.world().get::<Mesh3d>(child).unwrap().0.clone()
}

/// The triangles of `handle`, in the order they draw, in world space for a
/// chunk at `position`.
fn triangles(app: &App, handle: &Handle<Mesh>, position: IVec3) -> Vec<[Vec3; 3]> {
    let mesh = app
        .world()
        .resource::<Assets<Mesh>>()
        .get(handle)
        .expect("the blended mesh exists");
    let Some(bevy::mesh::VertexAttributeValues::Float32x3(positions)) =
        mesh.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        panic!("the mesh has no positions");
    };
    let origin = ChunkKey::new(position, 0).world_position() - 1.0;
    let corners: Vec<usize> = mesh.indices().expect("no indices").iter().collect();
    corners
        .as_chunks::<3>()
        .0
        .iter()
        .map(|corners| corners.map(|corner| Vec3::from(positions[corner]) + origin))
        .collect()
}

fn blended_triangles(app: &mut App, position: IVec3) -> Vec<[Vec3; 3]> {
    let handle = blended_handle(app, position);
    triangles(app, &handle, position)
}

fn centroid(triangle: &[Vec3; 3]) -> Vec3 {
    (triangle[0] + triangle[1] + triangle[2]) / 3.0
}

fn normal(triangle: &[Vec3; 3]) -> Vec3 {
    (triangle[1] - triangle[0])
        .cross(triangle[2] - triangle[0])
        .normalize()
}

/// Whether the triangles draw farthest first, by the distance from `camera`
/// to the centre of each triangle.
fn back_to_front(triangles: &[[Vec3; 3]], camera: Vec3) -> bool {
    triangles.windows(2).all(|pair| {
        let [before, after] = [&pair[0], &pair[1]].map(|t| centroid(t).distance(camera));
        before + 1e-4 >= after
    })
}

/// Whether the triangles draw deepest first along the view direction
/// `forward`, by the centre of each triangle.
fn back_to_front_along(triangles: &[[Vec3; 3]], forward: Vec3) -> bool {
    triangles.windows(2).all(|pair| {
        let [before, after] = [&pair[0], &pair[1]].map(|t| centroid(t).dot(forward));
        before + 1e-4 >= after
    })
}

/// Asserts that, among the triangles turned to `camera` that face one way,
/// the one whose plane lies farther from the camera always draws first.
fn assert_planes_back_to_front(triangles: &[[Vec3; 3]], camera: Vec3) {
    let mut last_distance: HashMap<IVec3, f32> = HashMap::new();
    for triangle in triangles {
        let normal = normal(triangle);
        let distance = normal.dot(camera - triangle[0]);
        if distance <= 0.0 {
            continue;
        }
        let way = normal.round().as_ivec3();
        if let Some(&last) = last_distance.get(&way) {
            assert!(
                last + 1e-4 >= distance,
                "from {camera}, a face {distance} away draws after one {last} away"
            );
        }
        last_distance.insert(way, distance);
    }
    assert!(!last_distance.is_empty(), "no face is turned to {camera}");
}

/// Asserts that a world whose blended faces face the ways `voxels` makes
/// them has one order that is back to front from every camera, and never
/// resorts as the camera moves.
fn assert_one_order_for_every_camera(voxels: fn(IVec3) -> WorldVoxel) {
    let cameras = [
        Vec3::new(10.5, 8.5, 10.5),
        Vec3::new(3.2, 4.5, 20.0),
        Vec3::new(28.0, 7.5, 2.0),
        Vec3::new(16.0, 30.0, 16.0),
    ];
    let mut app = settled(OrderWorld::of(voxels, cameras[0]));
    let handle = blended_handle(&mut app, IVec3::ZERO);
    let order = triangles(&app, &handle, IVec3::ZERO);

    for camera in cameras {
        move_cameras::<OrderWorld>(&mut app, Transform::from_translation(camera));
        for _ in 0..10 {
            app.update();
        }
        assert_eq!(blended_handle(&mut app, IVec3::ZERO), handle);
        assert_eq!(triangles(&app, &handle, IVec3::ZERO), order, "it resorted");
        assert_planes_back_to_front(&order, camera);
    }
}

#[test]
fn blended_faces_that_all_face_one_way_draw_back_to_front_from_anywhere_and_never_resort()
{
    assert_one_order_for_every_camera(ledges);
}

#[test]
fn blended_faces_that_face_two_opposite_ways_draw_back_to_front_from_anywhere_and_never_resort(
) {
    assert_one_order_for_every_camera(sheets);
}

#[test]
fn a_chunk_resorts_when_the_camera_moves_to_another_voxel_and_not_within_one() {
    crate::test::warnings::warnings();
    let first = Vec3::new(10.5, 8.5, 8.5);
    let mut app = settled(OrderWorld::of(glass_boxes, first));
    let order = blended_triangles(&mut app, IVec3::ZERO);
    assert!(back_to_front(&order, first));

    // Within the voxel of the camera, the order holds.
    let same_voxel = Vec3::new(10.9, 8.1, 8.7);
    move_cameras::<OrderWorld>(&mut app, Transform::from_translation(same_voxel));
    for _ in 0..10 {
        app.update();
    }
    assert_eq!(
        blended_triangles(&mut app, IVec3::ZERO),
        order,
        "it resorted"
    );

    // Nearer the other wall, the walls draw in another order.
    let other_voxel = Vec3::new(5.5, 8.5, 8.5);
    assert!(!back_to_front(&order, other_voxel));
    move_cameras::<OrderWorld>(&mut app, Transform::from_translation(other_voxel));
    update_until(&mut app, "the chunk to resort", |app| {
        blended_triangles(app, IVec3::ZERO) != order
    });
    assert!(back_to_front(
        &blended_triangles(&mut app, IVec3::ZERO),
        other_voxel
    ));
}

#[test]
fn a_new_chunk_shows_its_blended_faces_sorted_from_its_first_frame() {
    let camera = Vec3::new(5.5, 9.5, 7.5);
    let mut app = app_of(OrderWorld::of(glass_boxes, camera));

    // Every chunk holds the same box, so all but the first find its mesh in
    // the mesh cache.
    let mut seen = HashMap::new();
    let mut steady = 0;
    update_until(&mut app, "every chunk to show its box", |app| {
        for key in chunk_keys::<OrderWorld>(app) {
            let chunk = chunk_entity(app, key.position);
            let Some(child) = blended_child(app, chunk) else {
                continue;
            };
            if seen.contains_key(&key.position) {
                continue;
            }
            let handle = app.world().get::<Mesh3d>(child).unwrap().0.clone();
            let order = triangles(app, &handle, key.position);
            assert!(
                back_to_front(&order, camera),
                "the chunk at {} showed unsorted",
                key.position
            );
            seen.insert(key.position, handle);
        }
        let keys = chunk_keys::<OrderWorld>(app).len();
        steady = if keys > 1 && seen.len() == keys {
            steady + 1
        } else {
            0
        };
        steady > 5
    });

    // A blended mesh that resorts isn't shared, so each chunk draws its own.
    let handles: HashSet<_> = seen.values().map(Handle::id).collect();
    assert_eq!(handles.len(), seen.len());
}

/// The entities below `chunk` that draw a mesh: its children, and the copies
/// of its blended child that each sort for a camera of their own.
fn drawing_entities(app: &App, chunk: Entity) -> Vec<Entity> {
    let world = app.world();
    let mut found = Vec::new();
    let mut below = vec![chunk];
    while let Some(entity) = below.pop() {
        for &child in world.get::<Children>(entity).into_iter().flatten() {
            if world.get::<Mesh3d>(child).is_some() {
                found.push(child);
            }
            below.push(child);
        }
    }
    found
}

/// The triangles of the blended faces of the chunk at `position` that
/// `camera` draws, in the order it draws them. Exactly one mesh of the chunk
/// is in its view.
fn drawn_for(app: &mut App, camera: Entity, position: IVec3) -> Vec<[Vec3; 3]> {
    use bevy::camera::visibility::VisibleEntities;
    let chunk = chunk_entity(app, position);
    let visible = app
        .world()
        .get::<VisibleEntities>(camera)
        .expect("the camera has visible entities")
        .get(std::any::TypeId::of::<Mesh3d>());
    let drawn: Vec<Entity> = drawing_entities(app, chunk)
        .into_iter()
        .filter(|entity| visible.contains(entity))
        .collect();
    assert_eq!(
        drawn.len(),
        1,
        "camera {camera} draws {} blended meshes of the chunk at {position}",
        drawn.len()
    );
    let handle = app.world().get::<Mesh3d>(drawn[0]).unwrap().0.clone();
    triangles(app, &handle, position)
}

/// The middle of the glass box of the chunk at the origin.
const BOX_MIDDLE: Vec3 = Vec3::splat(8.5);
/// Eyes outside the glass box of the chunk at the origin, on either side of
/// it along x, from which its walls draw in different orders.
const WEST: Vec3 = Vec3::new(2.5, 8.5, 8.5);
const EAST: Vec3 = Vec3::new(14.5, 8.5, 8.5);

fn looking_at_the_box(eye: Vec3) -> Transform {
    Transform::from_translation(eye).looking_at(BOX_MIDDLE, Vec3::Y)
}

/// A world of glass boxes, in `order`, seen by perspective cameras at each
/// of `eyes`, each looking at the box of the chunk at the origin.
fn seen_from(
    voxels: fn(IVec3) -> WorldVoxel,
    order: BlendedOrder,
    eyes: &[Vec3],
) -> (App, Vec<Entity>) {
    let mut app = app_of(OrderWorld {
        cameras: Vec::new(),
        ..OrderWorld::of(voxels, Vec3::ZERO).in_order(order)
    });
    let cameras = eyes
        .iter()
        .map(|eye| spawn_camera(app.world_mut(), looking_at_the_box(*eye), false))
        .collect();
    (app, cameras)
}

#[test]
fn each_camera_draws_the_blended_faces_of_a_chunk_sorted_for_its_own_eye() {
    let (mut app, cameras) = seen_from(glass_boxes, BlendedOrder::Sorted, &[WEST, EAST]);
    settle(&mut app);

    update_until(&mut app, "each camera to draw its own order", |app| {
        back_to_front(&drawn_for(app, cameras[0], IVec3::ZERO), WEST)
            && back_to_front(&drawn_for(app, cameras[1], IVec3::ZERO), EAST)
    });
    let west = drawn_for(&mut app, cameras[0], IVec3::ZERO);
    assert!(!back_to_front(&west, EAST), "one order suits both eyes");
}

#[test]
fn an_orthographic_camera_beside_a_perspective_one_draws_its_own_order_by_depth() {
    let (mut app, cameras) = seen_from(glass_boxes, BlendedOrder::Sorted, &[WEST]);
    // In front of the box, looking along -Z, near enough that its distance
    // to each face orders them otherwise.
    let eye = Vec3::new(8.5, 8.5, 14.5);
    let orthographic =
        spawn_camera(app.world_mut(), Transform::from_translation(eye), true);
    settle(&mut app);

    update_until(&mut app, "each camera to draw its own order", |app| {
        back_to_front(&drawn_for(app, cameras[0], IVec3::ZERO), WEST)
            && back_to_front_along(
                &drawn_for(app, orthographic, IVec3::ZERO),
                Vec3::NEG_Z,
            )
    });
    let along = drawn_for(&mut app, orthographic, IVec3::ZERO);
    assert!(!back_to_front(&along, eye), "depth and distance agree here");
}

#[test]
fn with_one_camera_each_chunk_draws_its_blended_faces_from_one_mesh() {
    let (mut app, cameras) = seen_from(glass_boxes, BlendedOrder::Sorted, &[WEST]);
    settle(&mut app);

    for key in chunk_keys::<OrderWorld>(&mut app) {
        let chunk = chunk_entity(&mut app, key.position);
        assert_eq!(
            drawing_entities(&app, chunk).len(),
            1,
            "at {}",
            key.position
        );
    }
    assert!(back_to_front(
        &drawn_for(&mut app, cameras[0], IVec3::ZERO),
        WEST
    ));
}

#[test]
fn meshes_that_never_resort_and_the_fixed_and_order_independent_orders_draw_one_mesh_for_every_camera(
) {
    let eyes = [WEST, EAST];
    type Voxels = fn(IVec3) -> WorldVoxel;
    let cases: [(Voxels, BlendedOrder, usize); 3] = [
        (sheets, BlendedOrder::Sorted, 1),
        (glass_tanks, BlendedOrder::Fixed, 2),
        (glass_tanks, BlendedOrder::OrderIndependent, 1),
    ];
    for (voxels, order, meshes) in cases {
        let (mut app, cameras) = seen_from(voxels, order, &eyes);
        if order == BlendedOrder::OrderIndependent {
            on_a_device_that_runs_oit(&mut app);
        }
        settle(&mut app);
        for _ in 0..5 {
            app.update();
        }

        let chunk = chunk_entity(&mut app, IVec3::ZERO);
        let drawing = drawing_entities(&app, chunk);
        assert_eq!(drawing.len(), meshes, "under {order:?}");
        for camera in cameras {
            let visible = app
                .world()
                .get::<bevy::camera::visibility::VisibleEntities>(camera)
                .unwrap()
                .get(std::any::TypeId::of::<Mesh3d>());
            assert!(
                drawing.iter().all(|entity| visible.contains(entity)),
                "under {order:?}, camera {camera} misses a mesh"
            );
        }
    }
}

#[test]
fn a_camera_gets_its_own_order_while_it_is_active_and_carries_the_camera_component() {
    let (mut app, cameras) = seen_from(glass_boxes, BlendedOrder::Sorted, &[WEST]);
    settle(&mut app);
    let chunk = chunk_entity(&mut app, IVec3::ZERO);
    let meshes = |app: &App| drawing_entities(app, chunk).len();
    assert_eq!(meshes(&app), 1);

    let east = spawn_camera(app.world_mut(), looking_at_the_box(EAST), false);
    update_until(&mut app, "the new camera to draw its own order", |app| {
        back_to_front(&drawn_for(app, east, IVec3::ZERO), EAST)
    });
    assert_eq!(meshes(&app), 2);
    assert!(back_to_front(
        &drawn_for(&mut app, cameras[0], IVec3::ZERO),
        WEST
    ));

    let set_active = |app: &mut App, camera: Entity, active: bool| {
        app.world_mut().get_mut::<Camera>(camera).unwrap().is_active = active;
    };
    set_active(&mut app, east, false);
    update_until(&mut app, "the inactive camera's copy to go", |app| {
        meshes(app) == 1
    });
    set_active(&mut app, east, true);
    update_until(&mut app, "the active camera to draw its own order", |app| {
        meshes(app) == 2 && back_to_front(&drawn_for(app, east, IVec3::ZERO), EAST)
    });

    app.world_mut()
        .entity_mut(east)
        .remove::<VoxelWorldCamera<OrderWorld>>();
    update_until(&mut app, "the uncounted camera's copy to go", |app| {
        meshes(app) == 1
    });
    // A camera that doesn't count draws the one mesh of the chunk.
    drawn_for(&mut app, east, IVec3::ZERO);
    app.world_mut()
        .entity_mut(east)
        .insert(VoxelWorldCamera::<OrderWorld>::default());
    update_until(
        &mut app,
        "the counted camera to draw its own order",
        |app| meshes(app) == 2 && back_to_front(&drawn_for(app, east, IVec3::ZERO), EAST),
    );

    // An entity that carries the camera component but is no camera doesn't
    // count.
    let no_camera = looking_at_the_box(EAST);
    app.world_mut().spawn((
        no_camera,
        GlobalTransform::from(no_camera),
        VoxelWorldCamera::<OrderWorld>::default(),
    ));
    for _ in 0..10 {
        app.update();
    }
    assert_eq!(meshes(&app), 2);

    // The camera that the blended child of the chunk sorts for goes. The
    // other takes the child, with the order of its copy, so it never draws
    // another.
    let visible = |app: &App, camera: Entity| {
        app.world()
            .get::<bevy::camera::visibility::VisibleEntities>(camera)
            .unwrap()
            .get(std::any::TypeId::of::<Mesh3d>())
            .to_vec()
    };
    let child = blended_child(&mut app, chunk).unwrap();
    let (gone, left, eye) = if visible(&app, east).contains(&child) {
        (east, cameras[0], WEST)
    } else {
        (cameras[0], east, EAST)
    };
    app.world_mut().despawn(gone);
    app.update();
    assert_eq!(meshes(&app), 1);
    assert!(visible(&app, left).contains(&child));
    assert!(back_to_front(&drawn_for(&mut app, left, IVec3::ZERO), eye));
}

#[test]
fn an_orthographic_camera_sorts_by_depth_along_its_view_and_a_pan_sorts_nothing_again() {
    use crate::blended_order::ResortStarts;

    // In front of the box of the chunk at the origin, looking along -Z, near
    // enough that its distance to each face orders them otherwise.
    let eye = Vec3::new(8.5, 8.5, 14.5);
    let mut app = settled(OrderWorld {
        orthographic: true,
        ..OrderWorld::of(glass_boxes, eye)
    });
    let order = blended_triangles(&mut app, IVec3::ZERO);
    assert!(back_to_front_along(&order, Vec3::NEG_Z));
    assert!(!back_to_front(&order, eye), "depth and distance agree here");

    // A pan, to another voxel of the chunk and out of it.
    app.init_resource::<ResortStarts<OrderWorld>>();
    for pan in [Vec3::new(3.5, 12.5, 14.5), Vec3::new(-40.0, 8.5, 14.5)] {
        move_cameras::<OrderWorld>(&mut app, Transform::from_translation(pan));
        for _ in 0..10 {
            app.update();
        }
        let started = &app.world().resource::<ResortStarts<OrderWorld>>().children;
        assert!(started.is_empty(), "a pan to {pan} resorted {started:?}");
    }
    assert_eq!(blended_triangles(&mut app, IVec3::ZERO), order);

    // A turn, to look along -X.
    let turned = Transform::from_translation(Vec3::new(20.5, 8.5, 8.5))
        .looking_to(Vec3::NEG_X, Vec3::Y);
    move_cameras::<OrderWorld>(&mut app, turned);
    update_until(&mut app, "the chunk to resort", |app| {
        back_to_front_along(&blended_triangles(app, IVec3::ZERO), Vec3::NEG_X)
    });
}

#[test]
fn in_the_wasm_mode_at_most_one_resort_starts_a_frame_nearest_chunk_first() {
    use crate::blended_order::{ResortStarts, ResortsPerFrame};

    let mut app = app_of(OrderWorld::of(glass_boxes, Vec3::new(8.5, 8.5, 8.5)));
    app.world_mut()
        .resource_mut::<ResortsPerFrame<OrderWorld>>()
        .one_a_frame();
    settle(&mut app);
    let chunks: Vec<IVec3> = chunk_keys::<OrderWorld>(&mut app)
        .into_iter()
        .map(|key| key.position)
        .collect();
    assert!(chunks.len() > 2, "too few chunks");
    let children: HashMap<Entity, IVec3> = chunks
        .iter()
        .map(|&position| {
            let chunk = chunk_entity(&mut app, position);
            let child = blended_child(&mut app, chunk).expect("a blended child");
            (child, position)
        })
        .collect();
    app.init_resource::<ResortStarts<OrderWorld>>();

    // The voxel of the camera, clamped to each chunk, changes for every
    // chunk. Resorts run on the task pool, so a resort that starts later may
    // land first. The test reads the order in which they start instead.
    let camera = Vec3::new(6.5, 9.5, 7.5);
    move_cameras::<OrderWorld>(&mut app, Transform::from_translation(camera));
    let mut started: Vec<IVec3> = Vec::new();
    update_until(&mut app, "every chunk to start a resort", |app| {
        let now = std::mem::take(
            &mut app
                .world_mut()
                .resource_mut::<ResortStarts<OrderWorld>>()
                .children,
        );
        assert!(now.len() <= 1, "{} resorts started in a frame", now.len());
        for child in now {
            let position = children
                .get(&child)
                .unwrap_or_else(|| panic!("a resort started on {child}, a new child"));
            assert!(
                !started.contains(position),
                "the chunk at {position} started a second resort"
            );
            started.push(*position);
        }
        started.len() == chunks.len()
    });
    assert_eq!(started[0], IVec3::ZERO, "the nearest chunk resorted first");
    // Each later resort starts on a chunk no nearer the camera than the one
    // before it.
    let distance = |position: &IVec3| {
        let min = (*position * 32).as_vec3();
        camera.clamp(min, min + 32.0).distance(camera)
    };
    let distances: Vec<f32> = started.iter().map(distance).collect();
    assert!(
        distances.is_sorted(),
        "resorts started out of order: {started:?} at {distances:?}"
    );
    update_until(&mut app, "every chunk to show its resort", |app| {
        chunks
            .iter()
            .all(|&position| back_to_front(&blended_triangles(app, position), camera))
    });
}

/// The cameras the tests of fixed and order-independent orders look from,
/// around the tank of the chunk at the origin, and inside its glass.
const AROUND_THE_TANK: [Vec3; 4] = [
    Vec3::new(8.5, 8.5, 2.5),
    Vec3::new(2.5, 8.5, 9.5),
    Vec3::new(13.5, 2.5, 6.5),
    Vec3::new(7.5, 20.0, 14.5),
];

#[test]
fn under_the_fixed_order_each_blended_material_draws_by_plane_as_a_child_of_its_own_and_never_resorts(
) {
    let mut app = settled(
        OrderWorld::of(glass_tanks, AROUND_THE_TANK[0]).in_order(BlendedOrder::Fixed),
    );
    let handles = blended_handles(&mut app, IVec3::ZERO);
    assert_eq!(handles.len(), 2, "glass and water draw as one child each");
    let orders: Vec<_> = handles
        .iter()
        .map(|handle| triangles(&app, handle, IVec3::ZERO))
        .collect();
    // Every chunk holds the same tank, and shares its meshes.
    assert_eq!(blended_handles(&mut app, IVec3::X), handles);

    for camera in AROUND_THE_TANK {
        move_cameras::<OrderWorld>(&mut app, Transform::from_translation(camera));
        for _ in 0..10 {
            app.update();
        }
        assert_eq!(blended_handles(&mut app, IVec3::ZERO), handles);
        for (handle, order) in handles.iter().zip(&orders) {
            assert_eq!(&triangles(&app, handle, IVec3::ZERO), order, "it resorted");
            assert_planes_back_to_front(order, camera);
        }
    }
}

#[test]
fn under_order_independent_transparency_a_chunk_draws_every_blended_face_in_one_child_and_never_sorts(
) {
    let mut app = app_of(
        OrderWorld::of(glass_tanks, AROUND_THE_TANK[0])
            .in_order(BlendedOrder::OrderIndependent),
    );
    on_a_device_that_runs_oit(&mut app);
    settle(&mut app);
    let handles = blended_handles(&mut app, IVec3::ZERO);
    assert_eq!(handles.len(), 1, "glass and water draw as one child");
    let order = triangles(&app, &handles[0], IVec3::ZERO);
    // A mesh that sorts for a camera is never shared, and this one is.
    assert_eq!(blended_handles(&mut app, IVec3::X), handles);

    for camera in AROUND_THE_TANK {
        move_cameras::<OrderWorld>(&mut app, Transform::from_translation(camera));
        for _ in 0..10 {
            app.update();
        }
        assert_eq!(blended_handles(&mut app, IVec3::ZERO), handles);
        assert_eq!(
            triangles(&app, &handles[0], IVec3::ZERO),
            order,
            "it sorted"
        );
    }
}

#[test]
fn order_independent_transparency_on_a_device_that_cant_run_it_draws_sorted_and_warns_once(
) {
    crate::test::warnings::warnings();
    let first = Vec3::new(10.5, 8.5, 8.5);
    let mut app = settled(
        OrderWorld::of(glass_boxes, first).in_order(BlendedOrder::OrderIndependent),
    );
    let order = blended_triangles(&mut app, IVec3::ZERO);
    assert!(back_to_front(&order, first));

    let other_voxel = Vec3::new(5.5, 8.5, 8.5);
    move_cameras::<OrderWorld>(&mut app, Transform::from_translation(other_voxel));
    update_until(&mut app, "the chunk to resort", |app| {
        blended_triangles(app, IVec3::ZERO) != order
    });
    assert!(back_to_front(
        &blended_triangles(&mut app, IVec3::ZERO),
        other_voxel
    ));
    assert_eq!(
        crate::test::warnings::warned(
            "can't run order-independent transparency, so world \
             bevy_voxel_world::test::blended_order::OrderWorld"
        ),
        1
    );
}

#[test]
fn an_order_independent_camera_with_a_depth_prepass_warns_once() {
    use bevy::core_pipeline::{
        oit::OrderIndependentTransparencySettings, prepass::DepthPrepass,
    };
    crate::test::warnings::warnings();
    let mut app = app_of(
        OrderWorld::of(glass_boxes, AROUND_THE_TANK[0])
            .in_order(BlendedOrder::OrderIndependent),
    );
    on_a_device_that_runs_oit(&mut app);
    app.world_mut().spawn((
        OrderIndependentTransparencySettings::default(),
        DepthPrepass,
    ));
    settle(&mut app);
    app.world_mut().spawn((
        OrderIndependentTransparencySettings::default(),
        DepthPrepass,
    ));
    for _ in 0..5 {
        app.update();
    }
    assert_eq!(
        crate::test::warnings::warned(
            "has a `DepthPrepass`, so the blended faces of world \
             bevy_voxel_world::test::blended_order::OrderWorld"
        ),
        1
    );
}

#[test]
fn a_change_of_blended_order_lands_the_children_of_the_new_order() {
    let camera = Vec3::new(2.5, 8.5, 9.5);
    let mut app = settled(OrderWorld::of(glass_tanks, camera));
    assert_eq!(blended_handles(&mut app, IVec3::ZERO).len(), 1);

    app.world_mut().resource_mut::<OrderWorld>().order = BlendedOrder::Fixed;
    update_until(&mut app, "glass and water to draw apart", |app| {
        blended_handles(app, IVec3::ZERO).len() == 2
    });

    app.world_mut().resource_mut::<OrderWorld>().order = BlendedOrder::Sorted;
    update_until(&mut app, "glass and water to draw together", |app| {
        blended_handles(app, IVec3::ZERO).len() == 1
    });
    settle(&mut app);
    assert!(back_to_front(
        &blended_triangles(&mut app, IVec3::ZERO),
        camera
    ));
}
