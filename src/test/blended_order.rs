//! Tests of the order in which the blended faces of a chunk draw, under the
//! default `BlendedOrder::Sorted`. A test reads the index buffer of the mesh
//! of the blended child of a chunk, as the renderer would draw it, and checks
//! that its triangles go back to front for the camera. These tests run in
//! builds with and without `light_propagation`.

use std::collections::{HashMap, HashSet};

use bevy::asset::AssetEvent;
use bevy::ecs::message::Messages;
use bevy::prelude::*;

use super::{chunk_keys, chunk_status_of, meshing_app, move_cameras, update_until};
use crate::prelude::*;

const STONE: u8 = 1;
const GLASS: u8 = 2;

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

/// A world of the voxels `voxels` returns, with glass blended, seen from a
/// camera at each of `cameras`.
///
/// A camera with no render target casts no spawning rays, so only the chunk
/// of a camera and the chunks beside it spawn.
#[derive(Resource, Clone)]
struct OrderWorld {
    voxels: fn(IVec3) -> WorldVoxel,
    cameras: Vec<Vec3>,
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
        }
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
        vec![(GLASS, Translucency::blended())]
    }
}

/// Spawns the cameras of the world. Each camera has its global transform
/// from the start, as it would after a frame of transform propagation.
fn spawn_cameras(mut commands: Commands, world: Res<OrderWorld>) {
    for &camera in &world.cameras {
        let transform = Transform::from_translation(camera);
        commands.spawn((
            Camera3d::default(),
            transform,
            GlobalTransform::from(transform),
            VoxelWorldCamera::<OrderWorld>::default(),
        ));
    }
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

/// The child of `chunk` that draws its blended faces, which is its only
/// child in these worlds.
fn blended_child(app: &mut App, chunk: Entity) -> Option<Entity> {
    let children: Vec<Entity> = app
        .world_mut()
        .query_filtered::<(Entity, &ChildOf), With<Mesh3d>>()
        .iter(app.world())
        .filter(|(_, child_of)| child_of.parent() == chunk)
        .map(|(entity, _)| entity)
        .collect();
    assert!(children.len() <= 1, "a chunk has more than one child");
    children.first().copied()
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

#[test]
fn with_two_cameras_a_chunk_sorts_for_the_nearer() {
    let near = Vec3::new(5.5, 8.5, 8.5);
    let far = Vec3::new(80.0, 8.5, 8.5);
    let mut app = settled(OrderWorld {
        voxels: glass_boxes,
        cameras: vec![near, far],
    });

    let order = blended_triangles(&mut app, IVec3::ZERO);
    assert!(back_to_front(&order, near));
    assert!(!back_to_front(&order, far));
    let beside_far = blended_triangles(&mut app, IVec3::new(2, 0, 0));
    assert!(back_to_front(&beside_far, far));
}

#[test]
fn in_the_wasm_mode_at_most_one_resort_starts_a_frame_nearest_chunk_first() {
    let mut app = app_of(OrderWorld::of(glass_boxes, Vec3::new(8.5, 8.5, 8.5)));
    app.world_mut()
        .resource_mut::<crate::blended_order::ResortsPerFrame<OrderWorld>>()
        .one_a_frame();
    settle(&mut app);
    let chunks: Vec<IVec3> = chunk_keys::<OrderWorld>(&mut app)
        .into_iter()
        .map(|key| key.position)
        .collect();
    assert!(chunks.len() > 2, "too few chunks");
    let handles: HashMap<IVec3, Handle<Mesh>> = chunks
        .iter()
        .map(|&position| (position, blended_handle(&mut app, position)))
        .collect();
    let mut cursor = app
        .world()
        .resource::<Messages<AssetEvent<Mesh>>>()
        .get_cursor();
    cursor
        .read(app.world().resource::<Messages<AssetEvent<Mesh>>>())
        .count();

    // The voxel of the camera, clamped to each chunk, changes for every
    // chunk.
    let camera = Vec3::new(6.5, 9.5, 7.5);
    move_cameras::<OrderWorld>(&mut app, Transform::from_translation(camera));
    let mut resorted: Vec<IVec3> = Vec::new();
    let mut frames = 0;
    update_until(&mut app, "every chunk to resort", |app| {
        frames += 1;
        let modified: HashSet<AssetId<Mesh>> = cursor
            .read(app.world().resource::<Messages<AssetEvent<Mesh>>>())
            .filter_map(|event| match event {
                AssetEvent::Modified { id } => Some(*id),
                _ => None,
            })
            .collect();
        for &position in &chunks {
            let handle = blended_handle(app, position);
            if !resorted.contains(&position)
                && (handle != handles[&position] || modified.contains(&handle.id()))
            {
                resorted.push(position);
            }
        }
        assert!(
            resorted.len() <= frames,
            "{} chunks resorted in {frames} frames",
            resorted.len()
        );
        resorted.len() == chunks.len()
    });
    assert_eq!(resorted[0], IVec3::ZERO, "the nearest chunk resorted first");
    for position in chunks {
        assert!(back_to_front(
            &blended_triangles(&mut app, position),
            camera
        ));
    }
}
