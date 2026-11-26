//! Tests of the face groups of a chunk: the faces of cutout, blended and
//! multiplied materials draw from child entities of the chunk, each with the
//! mesh and material of its group. These tests run in builds with and without
//! `light_propagation`.

use std::collections::HashSet;

use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;

use super::{chunk_keys, chunk_status, meshing_app, update_until, DefaultVoxelMaterial};
use crate::prelude::*;

const STONE: u8 = 1;
const LEAVES: u8 = 2;
const GLASS: u8 = 3;
const TINT: u8 = 4;
const WATER: u8 = 5;
#[cfg(feature = "light_propagation")]
const LAMP: u8 = 6;

/// Where [`mixed`] puts a voxel of each translucent kind, on top of the
/// stone in the chunk below the origin.
const LEAVES_AT: IVec3 = IVec3::new(1, -1, 1);
const GLASS_AT: IVec3 = IVec3::new(3, -1, 1);
const TINT_AT: IVec3 = IVec3::new(5, -1, 1);

/// Stone below y = 0, with one voxel of leaves, glass and tint in its top
/// layer, and air above.
fn mixed(position: IVec3) -> WorldVoxel {
    match position {
        LEAVES_AT => WorldVoxel::Solid(LEAVES),
        GLASS_AT => WorldVoxel::Solid(GLASS),
        TINT_AT => WorldVoxel::Solid(TINT),
        _ if position.y < 0 => WorldVoxel::Solid(STONE),
        _ => WorldVoxel::Air,
    }
}

/// The stone of [`mixed`], with one voxel of leaves floating in the chunk at
/// the origin, which holds nothing else.
fn floating_leaves(position: IVec3) -> WorldVoxel {
    if position == IVec3::splat(5) {
        WorldVoxel::Solid(LEAVES)
    } else if position.y < 0 {
        WorldVoxel::Solid(STONE)
    } else {
        WorldVoxel::Air
    }
}

/// Water below y = 0, so the chunks below y = -32 are water throughout.
fn lake(position: IVec3) -> WorldVoxel {
    if position.y < 0 {
        WorldVoxel::Solid(WATER)
    } else {
        WorldVoxel::Air
    }
}

/// Leaves below y = 0, so the chunks below y = -32 are leaves throughout.
fn canopy(position: IVec3) -> WorldVoxel {
    if position.y < 0 {
        WorldVoxel::Solid(LEAVES)
    } else {
        WorldVoxel::Air
    }
}

/// A world of the voxels `voxels` returns, with leaves cutout, glass and water
/// blended and tint multiplied when `declared`, seen from a camera at
/// `camera`.
///
/// A camera with no render target casts no spawning rays, so only the chunk
/// of the camera and the six beside it spawn.
#[derive(Resource, Clone)]
struct FaceWorld {
    voxels: fn(IVec3) -> WorldVoxel,
    declared: bool,
    camera: Vec3,
    #[cfg(feature = "light_propagation")]
    light: Option<LightPropagation>,
}

impl Default for FaceWorld {
    fn default() -> Self {
        Self::of(mixed)
    }
}

impl FaceWorld {
    fn of(voxels: fn(IVec3) -> WorldVoxel) -> Self {
        Self {
            voxels,
            declared: true,
            camera: Vec3::splat(10.0),
            #[cfg(feature = "light_propagation")]
            light: None,
        }
    }
}

impl VoxelWorldConfig for FaceWorld {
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
        if !self.declared {
            return Vec::new();
        }
        vec![
            (LEAVES, Translucency::cutout()),
            (GLASS, Translucency::blended()),
            (TINT, Translucency::multiplied()),
            (WATER, Translucency::blended()),
        ]
    }

    #[cfg(feature = "light_propagation")]
    fn light_propagation(&self) -> Option<LightPropagation> {
        self.light.clone()
    }

    #[cfg(feature = "light_propagation")]
    fn emissive_materials(&self) -> Vec<(u8, Emission)> {
        vec![(LAMP, Emission::level(15.0))]
    }
}

fn spawn_camera(mut commands: Commands, world: Res<FaceWorld>) {
    commands.spawn((
        Camera3d::default(),
        Transform::from_translation(world.camera).looking_to(Vec3::NEG_Y, Vec3::Z),
        VoxelWorldCamera::<FaceWorld>::default(),
    ));
}

/// Runs `app` until the same chunks have been Ready for a few frames.
fn settle(app: &mut App) {
    let mut settled = (0, 0);
    update_until(app, "the world to finish streaming", |app| {
        let keys = chunk_keys::<FaceWorld>(app);
        let ready = !keys.is_empty()
            && keys.iter().all(|key| {
                super::chunk_status_of::<FaceWorld>(app, *key) == Some(ChunkStatus::Ready)
            });
        settled = match ready {
            true if settled.0 == keys.len() => (keys.len(), settled.1 + 1),
            true => (keys.len(), 0),
            false => (0, 0),
        };
        settled.1 >= 5
    });
}

/// An app of `world` with the default material, settled.
fn settled(world: FaceWorld) -> App {
    let mut app = meshing_app();
    app.add_plugins(VoxelWorldPlugin::with_config(world))
        .add_systems(Startup, spawn_camera);
    settle(&mut app);
    app
}

fn chunk_entity(app: &mut App, position: IVec3) -> Entity {
    app.world_mut()
        .query::<(Entity, &Chunk<FaceWorld>)>()
        .iter(app.world())
        .find(|(_, chunk)| chunk.key() == ChunkKey::new(position, 0))
        .map(|(entity, _)| entity)
        .unwrap_or_else(|| panic!("no chunk at {position}"))
}

/// The children of `chunk` that draw a mesh.
fn group_children(app: &mut App, chunk: Entity) -> Vec<Entity> {
    app.world_mut()
        .query_filtered::<(Entity, &ChildOf), With<Mesh3d>>()
        .iter(app.world())
        .filter(|(_, child_of)| child_of.parent() == chunk)
        .map(|(entity, _)| entity)
        .collect()
}

/// Every entity that draws a mesh and isn't a chunk.
fn every_group_child(app: &mut App) -> Vec<Entity> {
    app.world_mut()
        .query_filtered::<Entity, (With<Mesh3d>, Without<Chunk<FaceWorld>>)>()
        .iter(app.world())
        .collect()
}

/// The alpha mode of the material of each child of `chunk`, read by `alpha`
/// from its material `M`.
fn child_alpha_modes<M: Material>(
    app: &mut App,
    chunk: Entity,
    alpha: impl Fn(&M) -> AlphaMode,
) -> Vec<AlphaMode> {
    let children = group_children(app, chunk);
    let materials = app.world().resource::<Assets<M>>();
    children
        .into_iter()
        .map(|child| {
            let handle = &app
                .world()
                .get::<MeshMaterial3d<M>>(child)
                .expect("a child has no material of the world")
                .0;
            alpha(
                materials
                    .get(handle)
                    .expect("the material of a child exists"),
            )
        })
        .collect()
}

fn sorted(mut modes: Vec<AlphaMode>) -> Vec<String> {
    let mut names: Vec<String> =
        modes.drain(..).map(|mode| format!("{mode:?}")).collect();
    names.sort();
    names
}

fn the_three_groups() -> Vec<String> {
    sorted(vec![
        AlphaMode::Mask(0.5),
        AlphaMode::Blend,
        AlphaMode::Multiply,
    ])
}

fn set_voxel(app: &mut App, position: IVec3, voxel: WorldVoxel) {
    app.world_mut()
        .run_system_once(move |mut voxel_world: VoxelWorld<FaceWorld>| {
            voxel_world.set_voxel(position, voxel);
        })
        .unwrap();
}

#[test]
fn a_world_with_no_translucent_material_spawns_no_face_group_children() {
    let mut app = settled(FaceWorld {
        declared: false,
        ..default()
    });

    let chunk = chunk_entity(&mut app, IVec3::NEG_Y);
    assert!(app.world().get::<Mesh3d>(chunk).is_some());
    assert_eq!(every_group_child(&mut app), Vec::<Entity>::new());
}

#[test]
fn a_chunk_with_cutout_blended_and_multiplied_faces_has_one_child_for_each_group() {
    let mut app = settled(FaceWorld::default());

    let chunk = chunk_entity(&mut app, IVec3::NEG_Y);
    assert!(app.world().get::<Mesh3d>(chunk).is_some(), "no opaque mesh");
    let modes = child_alpha_modes::<DefaultVoxelMaterial>(&mut app, chunk, |material| {
        material.base.alpha_mode
    });
    assert_eq!(sorted(modes), the_three_groups());
}

#[test]
fn a_chunk_of_only_leaves_has_a_cutout_child_and_no_opaque_mesh() {
    let mut app = settled(FaceWorld::of(floating_leaves));

    let chunk = chunk_entity(&mut app, IVec3::ZERO);
    assert!(app.world().get::<Mesh3d>(chunk).is_none());
    let modes = child_alpha_modes::<DefaultVoxelMaterial>(&mut app, chunk, |material| {
        material.base.alpha_mode
    });
    assert_eq!(modes, vec![AlphaMode::Mask(0.5)]);
}

#[test]
fn a_chunk_of_uniform_water_with_inner_faces_hidden_has_no_mesh_and_is_ready() {
    // The camera is in the chunk at the surface, so the chunk below it spawns.
    let mut app = settled(FaceWorld {
        camera: Vec3::new(10.0, -20.0, 10.0),
        ..FaceWorld::of(lake)
    });

    let deep = IVec3::new(0, -2, 0);
    assert_eq!(
        chunk_status::<FaceWorld>(&mut app, deep),
        Some(ChunkStatus::Ready)
    );
    let chunk = chunk_entity(&mut app, deep);
    assert!(app.world().get::<Mesh3d>(chunk).is_none());
    assert_eq!(group_children(&mut app, chunk), Vec::<Entity>::new());
    // The surface of the lake shows.
    let surface = chunk_entity(&mut app, IVec3::NEG_Y);
    assert_eq!(group_children(&mut app, surface).len(), 1);
}

#[test]
fn chunks_of_one_cutout_material_throughout_share_one_mesh_handle() {
    // The camera is in a chunk of leaves throughout, among others.
    let mut app = settled(FaceWorld {
        camera: Vec3::new(10.0, -48.0, 10.0),
        ..FaceWorld::of(canopy)
    });

    let deep: Vec<Entity> = chunk_keys::<FaceWorld>(&mut app)
        .into_iter()
        .filter(|key| key.position.y == -2)
        .map(|key| chunk_entity(&mut app, key.position))
        .collect();
    assert!(deep.len() > 1, "too few chunks of leaves throughout");
    let mut meshes = HashSet::new();
    for chunk in deep {
        assert!(app.world().get::<Mesh3d>(chunk).is_none());
        let children = group_children(&mut app, chunk);
        assert_eq!(children.len(), 1, "a chunk of leaves has no cutout child");
        meshes.insert(app.world().get::<Mesh3d>(children[0]).unwrap().0.clone());
    }
    assert_eq!(meshes.len(), 1);
    // Every face shows and looks the same, so each of the 32 layers along
    // each of the 6 directions merges into one quad of 4 vertices.
    let handle = meshes.into_iter().next().unwrap();
    let mesh = app.world().resource::<Assets<Mesh>>().get(&handle).unwrap();
    assert_eq!(mesh.count_vertices(), 6 * 32 * 4);
}

#[test]
fn a_chunk_that_loses_the_last_face_of_a_group_loses_that_child() {
    let mut app = settled(FaceWorld::default());
    let chunk = chunk_entity(&mut app, IVec3::NEG_Y);

    set_voxel(&mut app, LEAVES_AT, WorldVoxel::Air);
    update_until(&mut app, "the cutout child to go", |app| {
        group_children(app, chunk).len() == 2
    });

    let modes = child_alpha_modes::<DefaultVoxelMaterial>(&mut app, chunk, |material| {
        material.base.alpha_mode
    });
    assert_eq!(
        sorted(modes),
        sorted(vec![AlphaMode::Blend, AlphaMode::Multiply])
    );
    assert_eq!(every_group_child(&mut app).len(), 2);
}

#[test]
fn a_standard_material_world_gets_its_variants_with_no_closure() {
    let red = Color::srgb(1.0, 0.0, 0.0);
    let mut app = meshing_app();
    app.init_asset::<StandardMaterial>()
        .add_plugins(
            VoxelWorldPlugin::with_config(FaceWorld::default()).with_material(
                StandardMaterial {
                    base_color: red,
                    ..default()
                },
            ),
        )
        .add_systems(Startup, spawn_camera);
    settle(&mut app);

    let chunk = chunk_entity(&mut app, IVec3::NEG_Y);
    let modes = child_alpha_modes::<StandardMaterial>(&mut app, chunk, |material| {
        assert_eq!(material.base_color, red);
        material.alpha_mode
    });
    assert_eq!(sorted(modes), the_three_groups());
}

#[cfg(feature = "light_propagation")]
mod lit {
    use bevy::mesh::MeshTag;

    use super::*;
    use crate::rendering::VoxelWorldMaterial;

    /// The voxels of [`mixed`], with a lamp in the top layer of stone, whose
    /// light varies across the chunk below the origin, so that the chunk
    /// takes a slot.
    fn mixed_with_lamp(position: IVec3) -> WorldVoxel {
        if position == IVec3::new(8, -1, 8) {
            WorldVoxel::Solid(LAMP)
        } else {
            mixed(position)
        }
    }

    fn lit_world() -> FaceWorld {
        FaceWorld {
            voxels: mixed_with_lamp,
            light: Some(LightPropagation {
                sky_fill: None,
                ..default()
            }),
            ..default()
        }
    }

    fn tag(app: &App, entity: Entity) -> Option<u32> {
        app.world().get::<MeshTag>(entity).map(|tag| tag.value)
    }

    /// Asserts that every child of `chunk` carries the tag of `chunk`.
    fn assert_children_carry_the_tag(app: &mut App, chunk: Entity) {
        let expected = tag(app, chunk);
        assert!(expected.is_some(), "the chunk has no tag");
        for child in group_children(app, chunk) {
            assert_eq!(tag(app, child), expected, "a child of the chunk");
        }
    }

    #[test]
    fn a_lit_chunk_has_one_child_for_each_group_with_the_wrapped_material() {
        let mut app = settled(lit_world());

        let chunk = chunk_entity(&mut app, IVec3::NEG_Y);
        let modes = child_alpha_modes::<VoxelWorldMaterial<DefaultVoxelMaterial>>(
            &mut app,
            chunk,
            |material| material.base.base.alpha_mode,
        );
        assert_eq!(sorted(modes), the_three_groups());
    }

    #[test]
    fn a_lit_world_with_no_translucent_material_spawns_no_face_group_children() {
        let mut app = settled(FaceWorld {
            declared: false,
            ..lit_world()
        });

        let chunk = chunk_entity(&mut app, IVec3::NEG_Y);
        assert!(tag(&app, chunk).is_some());
        assert_eq!(every_group_child(&mut app), Vec::<Entity>::new());
    }

    #[test]
    fn children_carry_the_tag_of_their_chunk_after_every_kind_of_tag_change() {
        let mut app = settled(lit_world());
        let chunk = chunk_entity(&mut app, IVec3::NEG_Y);
        assert_eq!(group_children(&mut app, chunk).len(), 3);
        // The tag set as the chunk shows its mesh.
        assert_children_carry_the_tag(&mut app, chunk);

        // A change of precision takes the slot of the chunk in the frame of
        // the change, and the relight that follows gives the chunk a slot
        // again as its light lands.
        let before = tag(&app, chunk);
        app.world_mut()
            .resource_mut::<FaceWorld>()
            .light
            .as_mut()
            .unwrap()
            .precision = LightPrecision::Steps256;
        app.update();
        assert_ne!(tag(&app, chunk), before, "the change kept the tag");
        assert_children_carry_the_tag(&mut app, chunk);
        let retagged = tag(&app, chunk);
        update_until(&mut app, "the relight to tag the chunk again", |app| {
            assert_children_carry_the_tag(app, chunk);
            tag(app, chunk) != retagged
        });
    }
}
