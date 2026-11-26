//! Tests of the face groups of a chunk: the faces of cutout, blended and
//! multiplied materials draw from child entities of the chunk, each with the
//! mesh and material of its group. These tests run in builds with and without
//! `light_propagation`.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;
use bevy::render::render_resource::AsBindGroup;

use super::{chunk_keys, chunk_status, meshing_app, update_until, DefaultVoxelMaterial};
use crate::prelude::*;
use crate::rendering::VoxelWorldMaterialHandle;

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
/// `camera`. Its blended and multiplied faces cast shadows when
/// `blended_shadows`.
///
/// A camera with no render target casts no spawning rays, so only the chunk
/// of the camera and the six beside it spawn.
#[derive(Resource, Clone)]
struct FaceWorld {
    voxels: fn(IVec3) -> WorldVoxel,
    declared: bool,
    camera: Vec3,
    blended_shadows: bool,
    /// Whether the plugin adds a custom material itself, rather than waiting
    /// for one added by hand.
    init_custom_materials: bool,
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
            blended_shadows: false,
            init_custom_materials: true,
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

    fn translucent_look(&self) -> TranslucentLook {
        TranslucentLook {
            blended_shadows: self.blended_shadows,
            ..default()
        }
    }

    fn init_custom_materials(&self) -> bool {
        self.init_custom_materials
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
fn hiding_a_chunk_of_only_leaves_or_its_parent_hides_its_cutout_child() {
    let mut app = settled(FaceWorld::of(floating_leaves));
    let chunk = chunk_entity(&mut app, IVec3::ZERO);
    let children = group_children(&mut app, chunk);
    assert_eq!(children.len(), 1);
    let child = children[0];
    let parent = app
        .world()
        .get::<ChildOf>(chunk)
        .expect("the chunk has no parent")
        .parent();
    let shown = |app: &App| app.world().get::<InheritedVisibility>(child).unwrap().get();
    let set = |app: &mut App, entity: Entity, visibility: Visibility| {
        *app.world_mut()
            .get_mut::<Visibility>(entity)
            .expect("an entity of the hierarchy has no Visibility") = visibility;
        app.update();
    };
    assert!(shown(&app));

    set(&mut app, chunk, Visibility::Hidden);
    assert!(!shown(&app), "the chunk is hidden but its child shows");
    set(&mut app, chunk, Visibility::Inherited);
    assert!(shown(&app));

    set(&mut app, parent, Visibility::Hidden);
    assert!(!shown(&app), "the parent is hidden but the child shows");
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

/// A custom material of a world, with a tint the tests can tell apart and the
/// alpha mode it draws with.
#[derive(Asset, AsBindGroup, TypePath, Debug, Clone)]
struct PaneMaterial {
    #[uniform(0)]
    tint: LinearRgba,
    alpha_mode: AlphaMode,
}

impl PaneMaterial {
    fn opaque(tint: LinearRgba) -> Self {
        Self {
            tint,
            alpha_mode: AlphaMode::Opaque,
        }
    }
}

impl Material for PaneMaterial {
    fn alpha_mode(&self) -> AlphaMode {
        self.alpha_mode
    }

    fn enable_prepass() -> bool {
        false
    }
}

/// A custom material that no other test gives a world, so that the warnings
/// about it come from one test.
#[derive(Asset, AsBindGroup, TypePath, Debug, Clone)]
struct UnvariedMaterial {
    #[uniform(0)]
    tint: LinearRgba,
}

impl Material for UnvariedMaterial {
    fn enable_prepass() -> bool {
        false
    }
}

/// A distinct tint for each alpha mode of a face group.
fn tint_of(alpha_mode: AlphaMode) -> LinearRgba {
    match alpha_mode {
        AlphaMode::Mask(_) => LinearRgba::RED,
        AlphaMode::Blend => LinearRgba::GREEN,
        AlphaMode::Multiply => LinearRgba::BLUE,
        _ => LinearRgba::WHITE,
    }
}

/// Makes a variant that keeps the tint of the opaque material.
fn same_tint(material: &PaneMaterial, alpha_mode: AlphaMode) -> PaneMaterial {
    PaneMaterial {
        tint: material.tint,
        alpha_mode,
    }
}

/// The material of each child of `chunk`.
fn child_materials<M: Material + Clone>(app: &mut App, chunk: Entity) -> Vec<M> {
    let children = group_children(app, chunk);
    let materials = app.world().resource::<Assets<M>>();
    children
        .into_iter()
        .map(|child| {
            let handle = &app.world().get::<MeshMaterial3d<M>>(child).unwrap().0;
            materials.get(handle).unwrap().clone()
        })
        .collect()
}

/// The tint of the opaque material and of each child of `chunk`, settling
/// for a few frames first so that a change of the material lands.
fn tints_after_a_change(app: &mut App, chunk: Entity) -> (LinearRgba, Vec<LinearRgba>) {
    for _ in 0..3 {
        app.update();
    }
    let handle = app
        .world()
        .get::<MeshMaterial3d<PaneMaterial>>(chunk)
        .unwrap()
        .0
        .clone();
    let opaque = app
        .world()
        .resource::<Assets<PaneMaterial>>()
        .get(&handle)
        .unwrap()
        .tint;
    let children = child_materials::<PaneMaterial>(app, chunk)
        .into_iter()
        .map(|material| material.tint)
        .collect();
    (opaque, children)
}

#[test]
fn the_closure_gets_the_alpha_mode_of_each_group_and_each_child_carries_what_it_returned()
{
    let called = Arc::new(Mutex::new(Vec::new()));
    let calls = called.clone();
    let mut app = meshing_app();
    app.init_asset::<PaneMaterial>()
        .add_plugins(
            VoxelWorldPlugin::with_config(FaceWorld::default())
                .with_material(PaneMaterial::opaque(LinearRgba::WHITE))
                .with_translucent_variants(move |_, alpha_mode| {
                    calls.lock().unwrap().push(alpha_mode);
                    PaneMaterial {
                        tint: tint_of(alpha_mode),
                        alpha_mode,
                    }
                }),
        )
        .add_systems(Startup, spawn_camera);
    settle(&mut app);

    assert_eq!(sorted(called.lock().unwrap().clone()), the_three_groups());
    let chunk = chunk_entity(&mut app, IVec3::NEG_Y);
    let children = child_materials::<PaneMaterial>(&mut app, chunk);
    assert_eq!(
        sorted(children.iter().map(|child| child.alpha_mode).collect()),
        the_three_groups()
    );
    for child in children {
        assert_eq!(child.tint, tint_of(child.alpha_mode));
    }
}

#[test]
fn a_custom_material_without_a_closure_draws_with_its_opaque_material_and_warns_once() {
    super::warnings::warnings();
    let mut app = meshing_app();
    app.init_asset::<UnvariedMaterial>()
        .add_plugins(
            VoxelWorldPlugin::with_config(FaceWorld::default()).with_material(
                UnvariedMaterial {
                    tint: LinearRgba::RED,
                },
            ),
        )
        .add_systems(Startup, spawn_camera);
    settle(&mut app);
    // Glass floating in the chunk beside the camera, which then shows
    // translucent faces of its own.
    set_voxel(&mut app, IVec3::new(40, 5, 5), WorldVoxel::Solid(GLASS));
    let beside = chunk_entity(&mut app, IVec3::X);
    update_until(&mut app, "the glass to show", |app| {
        group_children(app, beside).len() == 1
    });
    for _ in 0..3 {
        app.update();
    }

    let chunk = chunk_entity(&mut app, IVec3::NEG_Y);
    let opaque = &app
        .world()
        .get::<MeshMaterial3d<UnvariedMaterial>>(chunk)
        .unwrap()
        .0
        .clone();
    let children = group_children(&mut app, chunk);
    assert_eq!(children.len(), 3);
    for child in children {
        let material = &app.world().get::<MeshMaterial3d<UnvariedMaterial>>(child);
        assert_eq!(material.map(|material| &material.0), Some(opaque));
    }
    assert_eq!(app.world().resource::<Assets<UnvariedMaterial>>().len(), 1);
    assert_eq!(
        super::warnings::warned("UnvariedMaterial"),
        1,
        "the world warns once"
    );
}

#[test]
fn the_variants_follow_the_opaque_material_when_its_asset_changes() {
    let mut app = meshing_app();
    app.init_asset::<PaneMaterial>()
        .add_plugins(
            VoxelWorldPlugin::with_config(FaceWorld::default())
                .with_material(PaneMaterial::opaque(LinearRgba::RED))
                .with_translucent_variants(same_tint),
        )
        .add_systems(Startup, spawn_camera);
    settle(&mut app);
    let chunk = chunk_entity(&mut app, IVec3::NEG_Y);
    assert_eq!(
        tints_after_a_change(&mut app, chunk),
        (LinearRgba::RED, vec![LinearRgba::RED; 3])
    );

    let handle = app
        .world()
        .resource::<VoxelWorldMaterialHandle<PaneMaterial>>()
        .handle
        .clone();
    app.world_mut()
        .resource_mut::<Assets<PaneMaterial>>()
        .get_mut(&handle)
        .unwrap()
        .tint = LinearRgba::GREEN;

    assert_eq!(
        tints_after_a_change(&mut app, chunk),
        (LinearRgba::GREEN, vec![LinearRgba::GREEN; 3])
    );
    let modes = child_materials::<PaneMaterial>(&mut app, chunk)
        .into_iter()
        .map(|child| child.alpha_mode)
        .collect();
    assert_eq!(sorted(modes), the_three_groups());
}

#[test]
fn the_variants_follow_a_material_added_by_hand_when_its_asset_changes() {
    let mut app = meshing_app();
    app.init_asset::<PaneMaterial>()
        .add_plugins(
            VoxelWorldPlugin::with_config(FaceWorld {
                init_custom_materials: false,
                ..default()
            })
            .with_material(PaneMaterial::opaque(LinearRgba::WHITE))
            .with_translucent_variants(same_tint),
        )
        .add_systems(Startup, spawn_camera);
    let handle = app
        .world_mut()
        .resource_mut::<Assets<PaneMaterial>>()
        .add(PaneMaterial::opaque(LinearRgba::RED));
    app.insert_resource(VoxelWorldMaterialHandle {
        handle: handle.clone(),
    });
    settle(&mut app);
    let chunk = chunk_entity(&mut app, IVec3::NEG_Y);
    assert_eq!(
        tints_after_a_change(&mut app, chunk),
        (LinearRgba::RED, vec![LinearRgba::RED; 3])
    );

    app.world_mut()
        .resource_mut::<Assets<PaneMaterial>>()
        .get_mut(&handle)
        .unwrap()
        .tint = LinearRgba::BLUE;

    assert_eq!(
        tints_after_a_change(&mut app, chunk),
        (LinearRgba::BLUE, vec![LinearRgba::BLUE; 3])
    );
}

mod shadows;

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
    fn the_variants_of_a_lit_custom_material_follow_the_wrapped_material() {
        let mut app = meshing_app();
        app.init_asset::<PaneMaterial>()
            .add_plugins(
                VoxelWorldPlugin::with_config(lit_world())
                    .with_material(PaneMaterial::opaque(LinearRgba::RED))
                    .with_translucent_variants(same_tint),
            )
            .add_systems(Startup, spawn_camera);
        settle(&mut app);
        let chunk = chunk_entity(&mut app, IVec3::NEG_Y);
        let tints = |app: &mut App| {
            for _ in 0..3 {
                app.update();
            }
            child_materials::<VoxelWorldMaterial<PaneMaterial>>(app, chunk)
                .into_iter()
                .map(|material| material.base.tint)
                .collect::<Vec<_>>()
        };
        assert_eq!(tints(&mut app), vec![LinearRgba::RED; 3]);

        // Edits go through the handle of the wrapped material.
        let handle = app
            .world()
            .resource::<VoxelWorldMaterialHandle<VoxelWorldMaterial<PaneMaterial>>>()
            .handle
            .clone();
        app.world_mut()
            .resource_mut::<Assets<VoxelWorldMaterial<PaneMaterial>>>()
            .get_mut(&handle)
            .unwrap()
            .base
            .tint = LinearRgba::GREEN;

        assert_eq!(tints(&mut app), vec![LinearRgba::GREEN; 3]);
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
