//! Tests of declaring translucent materials: a translucent voxel is solid to
//! everything but sight and light, and a declaration changes nothing about
//! the voxels a world holds.

use bevy::ecs::system::RunSystemOnce;
use bevy::mesh::VertexAttributeValues;
use bevy::prelude::*;

use super::{
    chunk_keys, chunk_status_of, meshing_app, spawn_camera, test_plugins, update_until,
};
use crate::prelude::*;

const STONE: u8 = 1;
const GLASS: u8 = 2;
/// A translucent material no voxel of [`GlassWorld`] holds.
const UNUSED: u8 = 9;

/// Stone below y = -1, a layer of glass at y = -1 and air above.
#[derive(Resource, Clone, Default)]
struct GlassWorld {
    translucent: Vec<(u8, Translucency)>,
}

impl GlassWorld {
    fn declaring_glass() -> Self {
        Self {
            translucent: vec![(GLASS, Translucency::blended())],
        }
    }
}

fn glass_floor(position: IVec3) -> WorldVoxel {
    match position.y {
        ..-1 => WorldVoxel::Solid(STONE),
        -1 => WorldVoxel::Solid(GLASS),
        _ => WorldVoxel::Air,
    }
}

impl VoxelWorldConfig for GlassWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        2
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn voxel_lookup_delegate(&self) -> VoxelLookupDelegate<Self::MaterialIndex> {
        Box::new(|_, _, _| Box::new(|position, _| glass_floor(position)))
    }

    fn translucent_materials(&self) -> Vec<(u8, Translucency)> {
        self.translucent.clone()
    }
}

/// An app of `world` with a camera, run until every chunk it spawned is
/// Ready.
fn settled(world: GlassWorld) -> App {
    let mut app = meshing_app();
    app.add_plugins(VoxelWorldPlugin::with_config(world))
        .add_systems(Startup, spawn_camera::<GlassWorld>);
    update_until(&mut app, "every chunk to be ready", |app| {
        let keys = chunk_keys::<GlassWorld>(app);
        !keys.is_empty()
            && keys.into_iter().all(|key| {
                chunk_status_of::<GlassWorld>(app, key) == Some(ChunkStatus::Ready)
            })
    });
    app
}

/// The vertex positions of the mesh of each chunk that has one, by chunk
/// position and LOD level.
fn chunk_meshes(app: &mut App) -> Vec<([i32; 3], u8, Vec<[f32; 3]>)> {
    let mut meshes: Vec<([i32; 3], u8, Vec<[f32; 3]>)> = app
        .world_mut()
        .query::<(&Chunk<GlassWorld>, &Mesh3d)>()
        .iter(app.world())
        .map(|(chunk, mesh)| {
            let mesh = app.world().resource::<Assets<Mesh>>().get(&mesh.0).unwrap();
            let Some(VertexAttributeValues::Float32x3(positions)) =
                mesh.attribute(Mesh::ATTRIBUTE_POSITION)
            else {
                panic!("a chunk mesh without positions");
            };
            let key = chunk.key();
            (key.position.to_array(), key.lod_level, positions.clone())
        })
        .collect();
    meshes.sort_by_key(|(position, lod_level, _)| (*position, *lod_level));
    meshes
}

#[test]
fn a_ray_cast_hits_glass_unless_its_filter_skips_the_material() {
    let mut app = settled(GlassWorld::declaring_glass());

    let (hit, skipping_glass) = app
        .world_mut()
        .run_system_once(|voxel_world: VoxelWorld<GlassWorld>| {
            let ray = Ray3d {
                origin: Vec3::new(0.5, 10.0, 0.5),
                direction: Dir3::NEG_Y,
            };
            (
                voxel_world.raycast(ray, &|_| true),
                voxel_world.raycast(ray, &|(_, voxel)| voxel != WorldVoxel::Solid(GLASS)),
            )
        })
        .unwrap();

    assert_eq!(
        hit.map(|hit| (hit.position, hit.voxel)),
        Some((Vec3::new(0.0, -1.0, 0.0), WorldVoxel::Solid(GLASS)))
    );
    assert_eq!(
        skipping_glass.map(|hit| (hit.position, hit.voxel)),
        Some((Vec3::new(0.0, -2.0, 0.0), WorldVoxel::Solid(STONE)))
    );
}

#[test]
fn a_world_declaring_a_translucent_material_it_never_places_spawns_and_meshes_the_same_chunks(
) {
    let declared = GlassWorld {
        translucent: vec![(UNUSED, Translucency::cutout())],
    };

    let mut plain = settled(GlassWorld::default());
    let mut declaring = settled(declared);

    assert_eq!(
        chunk_keys::<GlassWorld>(&mut declaring),
        chunk_keys::<GlassWorld>(&mut plain)
    );
    let meshes = chunk_meshes(&mut plain);
    assert!(!meshes.is_empty());
    assert_eq!(chunk_meshes(&mut declaring), meshes);
}

/// Every edit delta the world `C` committed so far.
#[derive(Resource)]
struct Committed<C>(Vec<EditDelta<u8>>, std::marker::PhantomData<C>);

impl<C> Default for Committed<C> {
    fn default() -> Self {
        Self(Vec::new(), std::marker::PhantomData)
    }
}

/// The receiving world of [`edit_deltas_carry_glass_to_another_world`], which
/// declares glass too.
#[derive(Resource, Clone, Default)]
struct GlassReceiver;

impl VoxelWorldConfig for GlassReceiver {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn translucent_materials(&self) -> Vec<(u8, Translucency)> {
        GlassWorld::declaring_glass().translucent
    }
}

/// Commits glass into a world with no camera, which spawns no chunks, and
/// returns the deltas the commit reported.
fn glass_deltas() -> Vec<EditDelta<u8>> {
    let mut app = App::new();
    app.add_plugins((
        test_plugins(),
        VoxelWorldPlugin::minimal_with_config(GlassWorld::declaring_glass()),
    ))
    .init_resource::<Committed<GlassWorld>>()
    .add_systems(
        Update,
        |mut committed: ResMut<Committed<GlassWorld>>,
         mut messages: MessageReader<EditsCommitted<GlassWorld>>| {
            committed
                .0
                .extend(messages.read().map(|message| message.delta.clone()));
        },
    );
    app.update();
    app.world_mut()
        .run_system_once(|mut voxel_world: VoxelWorld<GlassWorld>| {
            voxel_world.set_voxel(IVec3::new(3, 4, 5), WorldVoxel::Solid(GLASS));
            voxel_world.set_voxels_in(IVec3::new(0, 8, 0), IVec3::new(4, 9, 4), |_| {
                Some(WorldVoxel::Solid(GLASS))
            });
        })
        .unwrap();
    app.update();
    std::mem::take(&mut app.world_mut().resource_mut::<Committed<GlassWorld>>().0)
}

/// Applies `deltas` to a [`GlassReceiver`] and returns what it reads at
/// `positions` once they commit.
fn received(deltas: Vec<EditDelta<u8>>, positions: Vec<IVec3>) -> Vec<WorldVoxel> {
    let mut app = App::new();
    app.add_plugins((test_plugins(), VoxelWorldPlugin::<GlassReceiver>::minimal()));
    app.update();
    let applied: Vec<Result<(), EditGap>> = app
        .world_mut()
        .run_system_once(move |mut voxel_world: VoxelWorld<GlassReceiver>| {
            deltas
                .iter()
                .map(|delta| voxel_world.apply_delta(delta.clone()))
                .collect::<Vec<_>>()
        })
        .unwrap();
    assert!(applied.iter().all(Result::is_ok), "{applied:?}");
    app.update();
    app.world_mut()
        .run_system_once(move |voxel_world: VoxelWorld<GlassReceiver>| {
            positions
                .iter()
                .map(|position| voxel_world.get_voxel(*position))
                .collect::<Vec<_>>()
        })
        .unwrap()
}

#[test]
fn edit_deltas_carry_glass_to_another_world() {
    let deltas = glass_deltas();
    assert!(!deltas.is_empty());

    let read = received(deltas, vec![IVec3::new(3, 4, 5), IVec3::new(2, 8, 1)]);

    assert_eq!(read, vec![WorldVoxel::Solid(GLASS); 2]);
}

#[cfg(feature = "serde")]
#[test]
fn a_saved_delta_of_glass_loads_back() {
    let deltas = glass_deltas();
    let saved = postcard::to_allocvec(&deltas).unwrap();
    let loaded: Vec<EditDelta<u8>> = postcard::from_bytes(&saved).unwrap();
    assert_eq!(loaded, deltas);

    let read = received(loaded, vec![IVec3::new(3, 4, 5), IVec3::new(2, 8, 1)]);

    assert_eq!(read, vec![WorldVoxel::Solid(GLASS); 2]);
}
