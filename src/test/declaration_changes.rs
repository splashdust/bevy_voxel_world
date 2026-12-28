//! Tests of changing the declaration of translucent materials at runtime: a
//! change of how a material draws remeshes the chunks from the voxels and
//! light they have, and making a material translucent or opaque regenerates
//! them. These tests run in builds with and without `light_propagation`.

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;

use super::{
    chunk_data, chunk_keys, chunk_status_of, meshing_app, record_chunk_messages,
    recorded, update_until, DefaultVoxelMaterial,
};
use crate::prelude::*;

const STONE: u8 = 1;
const LEAVES: u8 = 2;
const GLASS: u8 = 3;
const TINT: u8 = 4;
#[cfg(feature = "light_propagation")]
const LAMP: u8 = 6;

const LEAVES_AT: IVec3 = IVec3::new(1, -1, 1);
const GLASS_AT: IVec3 = IVec3::new(3, -1, 1);
const TINT_AT: IVec3 = IVec3::new(5, -1, 1);

/// The chunk below the origin, which holds stone with one voxel of leaves,
/// glass and tint in its top layer.
const SURFACE: IVec3 = IVec3::NEG_Y;

/// A chunk above the camera that holds only air.
const SKY: IVec3 = IVec3::Y;

/// Stone below y = 0, with one voxel of leaves, glass and tint in its top
/// layer, and air above.
fn mixed(position: IVec3) -> WorldVoxel {
    match position {
        LEAVES_AT => WorldVoxel::Solid(LEAVES),
        GLASS_AT => WorldVoxel::Solid(GLASS),
        TINT_AT => WorldVoxel::Solid(TINT),
        #[cfg(feature = "light_propagation")]
        IVec3 { x: 8, y: -1, z: 8 } => WorldVoxel::Solid(LAMP),
        _ if position.y < 0 => WorldVoxel::Solid(STONE),
        _ => WorldVoxel::Air,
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

/// A world of the voxels `voxels` returns, whose leaves, glass and tint draw
/// as declared, or are opaque where `None`, seen from a camera at `camera`.
///
/// A camera with no render target casts no spawning rays, so only the chunk
/// of the camera and the six beside it spawn.
#[derive(Resource, Clone)]
struct DrawWorld {
    voxels: fn(IVec3) -> WorldVoxel,
    leaves: Option<Translucency>,
    glass: Option<Translucency>,
    tint: Option<Translucency>,
    rendering: MaterialRenderSettings,
    camera: Vec3,
    /// While set, meshing the chunk at this position waits.
    hold: Option<(IVec3, Arc<AtomicBool>)>,
    threads: usize,
    #[cfg(feature = "light_propagation")]
    light: Option<LightPropagation>,
}

impl Default for DrawWorld {
    fn default() -> Self {
        Self {
            voxels: mixed,
            leaves: Some(Translucency::cutout()),
            glass: Some(Translucency::blended()),
            tint: Some(Translucency::multiplied()),
            rendering: MaterialRenderSettings::default(),
            camera: Vec3::splat(10.0),
            hold: None,
            threads: usize::MAX,
            #[cfg(feature = "light_propagation")]
            light: None,
        }
    }
}

impl VoxelWorldConfig for DrawWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        2
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn max_active_chunk_threads(&self) -> usize {
        self.threads
    }

    fn generator(&self) -> impl VoxelWorldGenerator<Self::MaterialIndex> {
        let voxels = self.voxels;
        generator_fn(move |_key| voxels)
    }

    fn chunk_meshing_delegate(
        &self,
    ) -> ChunkMeshingDelegate<Self::MaterialIndex, Self::ChunkUserBundle> {
        let (held, hold) = self.hold.clone()?;
        Some(Box::new(
            move |position, lod_level, data, mesh, previous| {
                let mut mesher = default_chunk_meshing_delegate(
                    position, lod_level, data, mesh, previous,
                );
                let hold = (position == held).then(|| hold.clone());
                Box::new(move |input| {
                    while hold
                        .as_ref()
                        .is_some_and(|hold| hold.load(Ordering::Acquire))
                    {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                    mesher(input)
                })
            },
        ))
    }

    fn translucent_materials(&self) -> Vec<(u8, Translucency)> {
        [
            (LEAVES, self.leaves),
            (GLASS, self.glass),
            (TINT, self.tint),
        ]
        .into_iter()
        .filter_map(|(material, translucency)| Some((material, translucency?)))
        .collect()
    }

    fn material_render_settings(&self) -> MaterialRenderSettings {
        self.rendering.clone()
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

fn spawn_camera(mut commands: Commands, world: Res<DrawWorld>) {
    commands.spawn((
        Camera3d::default(),
        Transform::from_translation(world.camera).looking_to(Vec3::NEG_Y, Vec3::Z),
        VoxelWorldCamera::<DrawWorld>::default(),
    ));
}

/// Runs `app` until the same chunks have been Ready for a few frames.
fn settle(app: &mut App) {
    let mut settled = (0, 0);
    update_until(app, "the world to settle", |app| {
        let keys = chunk_keys::<DrawWorld>(app);
        let ready = !keys.is_empty()
            && keys.iter().all(|key| {
                chunk_status_of::<DrawWorld>(app, *key) == Some(ChunkStatus::Ready)
            });
        settled = match ready {
            true if settled.0 == keys.len() => (keys.len(), settled.1 + 1),
            true => (keys.len(), 0),
            false => (0, 0),
        };
        settled.1 >= 5
    });
}

/// An app of `world` with the default material, settled, which records the
/// messages that tell a remesh from a publish from then on.
fn settled(world: DrawWorld) -> App {
    let mut app = meshing_app();
    app.add_plugins(VoxelWorldPlugin::with_config(world))
        .add_systems(Startup, spawn_camera);
    settle(&mut app);
    record_chunk_messages::<ChunkWillRemesh<DrawWorld>>(&mut app);
    record_chunk_messages::<ChunkPublished<DrawWorld>>(&mut app);
    record_chunk_messages::<ChunkWillUpdate<DrawWorld>>(&mut app);
    // A reader added now reads the messages of the last two frames, so they
    // are recorded before a test starts.
    app.update();
    app.update();
    app
}

fn chunk_entity(app: &mut App, position: IVec3) -> Entity {
    app.world_mut()
        .query::<(Entity, &Chunk<DrawWorld>)>()
        .iter(app.world())
        .find(|(_, chunk)| chunk.key() == ChunkKey::new(position, 0))
        .map(|(entity, _)| entity)
        .unwrap_or_else(|| panic!("no chunk at {position}"))
}

/// The alpha mode of each child of `chunk` that draws a mesh, sorted by
/// name. A lit world wraps the default material, so both are read.
fn child_alpha_modes(app: &mut App, chunk: Entity) -> Vec<String> {
    let children: Vec<Entity> = app
        .world_mut()
        .query_filtered::<(Entity, &ChildOf), With<Mesh3d>>()
        .iter(app.world())
        .filter(|(_, child_of)| child_of.parent() == chunk)
        .map(|(entity, _)| entity)
        .collect();
    let world = app.world();
    let mut modes: Vec<String> = children
        .into_iter()
        .map(|child| {
            let mode = world
                .get::<MeshMaterial3d<DefaultVoxelMaterial>>(child)
                .and_then(|material| {
                    world
                        .resource::<Assets<DefaultVoxelMaterial>>()
                        .get(&material.0)
                })
                .map(|material| material.base.alpha_mode);
            #[cfg(feature = "light_propagation")]
            let mode = mode.or_else(|| {
                type Lit = crate::rendering::VoxelWorldMaterial<DefaultVoxelMaterial>;
                let material = world.get::<MeshMaterial3d<Lit>>(child)?;
                let material = world.resource::<Assets<Lit>>().get(&material.0)?;
                Some(material.base.base.alpha_mode)
            });
            format!("{:?}", mode.expect("a child has no material of the world"))
        })
        .collect();
    modes.sort();
    modes
}

fn names(modes: &[AlphaMode]) -> Vec<String> {
    let mut names: Vec<String> = modes.iter().map(|mode| format!("{mode:?}")).collect();
    names.sort();
    names
}

fn change(app: &mut App, change: impl FnOnce(&mut DrawWorld)) {
    change(&mut app.world_mut().resource_mut::<DrawWorld>());
}

/// The frame that the messages of the next update of `app` are recorded in.
fn frame(app: &App) -> u32 {
    app.world().resource::<bevy::diagnostic::FrameCount>().0
}

/// Whether a message `M` about the chunk at `position` arrived in `frame` or
/// later.
fn arrived_after<M: super::ChunkMessage>(app: &App, position: IVec3, frame: u32) -> bool {
    recorded::<M>(app)
        .keys()
        .any(|(at, key)| at >= frame && key == ChunkKey::new(position, 0))
}

/// The voxels of the chunk at `position`, by their hash, and its entity.
fn voxels(app: &mut App, position: IVec3) -> (u64, Entity) {
    let data = chunk_data::<DrawWorld>(app, position).expect("the chunk is published");
    (data.voxels_hash(), data.get_entity())
}

#[test]
fn a_change_of_kind_remeshes_the_chunks_from_their_voxels_with_no_publish() {
    let mut app = settled(DrawWorld::default());
    let chunk = chunk_entity(&mut app, SURFACE);
    let before = voxels(&mut app, SURFACE);
    let start = frame(&app);

    change(&mut app, |world| {
        world.leaves = Some(Translucency::blended())
    });
    update_until(&mut app, "the leaves to draw blended", |app| {
        child_alpha_modes(app, chunk) == names(&[AlphaMode::Blend, AlphaMode::Multiply])
    });
    settle(&mut app);

    assert!(arrived_after::<ChunkWillRemesh<DrawWorld>>(
        &app, SURFACE, start
    ));
    assert!(
        !recorded::<ChunkPublished<DrawWorld>>(&app)
            .keys()
            .any(|(at, _)| at >= start),
        "a remesh published voxel data"
    );
    assert!(
        !recorded::<ChunkWillUpdate<DrawWorld>>(&app)
            .keys()
            .any(|(at, _)| at >= start),
        "a remesh announced an update"
    );
    assert_eq!(voxels(&mut app, SURFACE), before);
    assert_eq!(chunk_entity(&mut app, SURFACE), chunk);
    // A chunk of air has no faces under any declaration.
    assert!(!arrived_after::<ChunkWillRemesh<DrawWorld>>(
        &app, SKY, start
    ));
}

/// A change of the config of a [`DrawWorld`].
type Change = fn(&mut DrawWorld);

#[test]
fn a_change_of_faces_ambient_occlusion_or_blended_order_remeshes() {
    let changes: [(&str, Change); 5] = [
        ("inner faces", |world| {
            world.glass =
                Some(Translucency::blended().with_inner_faces(InnerFaces::Shown));
        }),
        ("back faces", |world| {
            world.glass =
                Some(Translucency::blended().with_back_faces(BackFaces::Hidden));
        }),
        ("casting ambient occlusion", |world| {
            world.leaves = Some(Translucency::cutout().with_casts_ao(false));
        }),
        ("taking ambient occlusion", |world| {
            world.glass = Some(Translucency::blended().with_takes_ao(false));
        }),
        ("blended order", |world| {
            world.rendering.blended_order = BlendedOrder::Fixed;
        }),
    ];
    for (what, make) in changes {
        let mut app = settled(DrawWorld::default());
        let before = voxels(&mut app, SURFACE);
        let start = frame(&app);

        change(&mut app, make);
        update_until(&mut app, "the surface to remesh", |app| {
            arrived_after::<ChunkWillRemesh<DrawWorld>>(app, SURFACE, start)
        });
        settle(&mut app);

        assert!(
            !recorded::<ChunkPublished<DrawWorld>>(&app)
                .keys()
                .any(|(at, _)| at >= start),
            "a change of {what} published voxel data"
        );
        assert_eq!(voxels(&mut app, SURFACE), before, "{what}");
        let chunk = chunk_entity(&mut app, SURFACE);
        assert!(
            app.world().get::<Mesh3d>(chunk).is_some(),
            "a change of {what} left no opaque mesh"
        );
    }
}

#[test]
fn a_change_that_draws_nothing_differently_remeshes_nothing() {
    let mut app = settled(DrawWorld::default());
    let start = frame(&app);

    change(&mut app, |world| {
        world.glass =
            Some(Translucency::blended().with_light_filter(LightFilter::dim(2.0)));
    });
    for _ in 0..5 {
        app.update();
    }

    assert!(
        !recorded::<ChunkWillRemesh<DrawWorld>>(&app)
            .keys()
            .any(|(at, _)| at >= start),
        "a change of light filter remeshed"
    );
}

#[test]
fn a_change_of_blended_order_that_draws_nothing_differently_remeshes_nothing() {
    // Without a device that runs order-independent transparency, blended
    // faces sort under it as under the sorted order.
    let no_oit: Change = |world| {
        world.rendering.blended_order = BlendedOrder::OrderIndependent;
    };
    let fixed: Change = |world| world.rendering.blended_order = BlendedOrder::Fixed;
    for (what, world, make) in [
        (
            "asking for OIT the device can't run",
            DrawWorld::default(),
            no_oit,
        ),
        (
            "a fixed order with no blended material",
            DrawWorld {
                glass: None,
                ..default()
            },
            fixed,
        ),
    ] {
        let mut app = settled(world);
        let start = frame(&app);

        change(&mut app, make);
        for _ in 0..5 {
            app.update();
        }

        assert!(
            !recorded::<ChunkWillRemesh<DrawWorld>>(&app)
                .keys()
                .any(|(at, _)| at >= start),
            "{what} remeshed"
        );
    }
}

#[test]
fn an_edit_that_arrives_during_a_remesh_wins() {
    let hold = Arc::new(AtomicBool::new(false));
    let mut app = settled(DrawWorld {
        hold: Some((SURFACE, hold.clone())),
        ..default()
    });
    let chunk = chunk_entity(&mut app, SURFACE);

    hold.store(true, Ordering::Release);
    change(&mut app, |world| {
        world.leaves = Some(Translucency::blended())
    });
    update_until(&mut app, "the remesh to start", |app| {
        chunk_status_of::<DrawWorld>(app, ChunkKey::new(SURFACE, 0))
            == Some(ChunkStatus::Generating)
    });
    app.world_mut()
        .run_system_once(|mut voxel_world: VoxelWorld<DrawWorld>| {
            voxel_world.set_voxel(TINT_AT, WorldVoxel::Air);
        })
        .unwrap();
    app.update();
    app.update();
    hold.store(false, Ordering::Release);
    settle(&mut app);

    // Had the remesh landed after the edit, the tint would still show.
    let data = chunk_data::<DrawWorld>(&mut app, SURFACE).unwrap();
    assert_eq!(
        data.get_voxel_at_world_position(TINT_AT),
        Some(WorldVoxel::Air)
    );
    assert_eq!(
        child_alpha_modes(&mut app, chunk),
        names(&[AlphaMode::Blend])
    );
}

#[test]
fn the_mesh_cache_hands_back_no_mesh_made_under_an_old_table() {
    // The camera is in a chunk of leaves throughout, among others that share
    // its meshes.
    let shown = Translucency::blended().with_inner_faces(InnerFaces::Shown);
    let mut app = settled(DrawWorld {
        voxels: canopy,
        camera: Vec3::new(10.0, -48.0, 10.0),
        ..default()
    });
    let deep: Vec<Entity> = chunk_keys::<DrawWorld>(&mut app)
        .into_iter()
        .filter(|key| key.position.y == -2)
        .map(|key| chunk_entity(&mut app, key.position))
        .collect();
    assert!(deep.len() > 1, "too few chunks of leaves throughout");

    change(&mut app, |world| world.leaves = Some(shown));
    settle(&mut app);
    // Then back, so the meshes of the first declaration could be found by
    // the voxels alone, had any chunk kept them.
    change(&mut app, |world| {
        world.leaves = Some(Translucency::cutout())
    });
    settle(&mut app);
    change(&mut app, |world| world.leaves = Some(shown));
    settle(&mut app);

    for chunk in deep {
        assert_eq!(
            child_alpha_modes(&mut app, chunk),
            names(&[AlphaMode::Blend]),
            "a chunk of leaves throughout"
        );
    }
}

#[test]
fn making_a_material_translucent_regenerates_nearest_first_and_keeps_the_old_look_until_then(
) {
    let mut app = settled(DrawWorld {
        glass: None,
        threads: 1,
        ..default()
    });
    let camera = DrawWorld::default().camera;
    let chunk = chunk_entity(&mut app, SURFACE);
    let old_mesh = app.world().get::<Mesh3d>(chunk).unwrap().0.clone();
    assert_eq!(
        child_alpha_modes(&mut app, chunk),
        names(&[AlphaMode::Mask(0.5), AlphaMode::Multiply])
    );
    let start = frame(&app);

    change(&mut app, |world| {
        world.glass = Some(Translucency::blended())
    });
    update_until(&mut app, "the glass to draw blended", |app| {
        let mesh = app.world().get::<Mesh3d>(chunk).map(|mesh| mesh.0.clone());
        let modes = child_alpha_modes(app, chunk);
        let new = names(&[AlphaMode::Mask(0.5), AlphaMode::Blend, AlphaMode::Multiply]);
        assert!(mesh.is_some(), "the chunk showed no opaque mesh");
        if mesh.as_ref() == Some(&old_mesh) {
            assert_eq!(
                modes,
                names(&[AlphaMode::Mask(0.5), AlphaMode::Multiply]),
                "the old mesh showed without the old faces"
            );
        }
        modes == new
    });
    settle(&mut app);

    // Regenerating publishes the voxel data again.
    assert!(arrived_after::<ChunkPublished<DrawWorld>>(
        &app, SURFACE, start
    ));
    assert!(!arrived_after::<ChunkWillRemesh<DrawWorld>>(
        &app, SKY, start
    ));
    let distance = |key: ChunkKey| key.centre().distance_squared(camera);
    let started: Vec<f32> = recorded::<ChunkWillRemesh<DrawWorld>>(&app)
        .keys()
        .filter(|(at, _)| *at >= start)
        .map(|(_, key)| distance(key))
        .collect();
    assert!(started.len() > 1, "too few chunks regenerated");
    assert!(
        started.is_sorted(),
        "the chunks didn't regenerate nearest first: {started:?}"
    );
}

/// The positions of the opaque mesh of `chunk`, sorted.
fn opaque_positions(app: &App, chunk: Entity) -> Vec<[u32; 3]> {
    let mesh = app.world().get::<Mesh3d>(chunk).expect("an opaque mesh");
    let mesh = app.world().resource::<Assets<Mesh>>().get(&mesh.0).unwrap();
    let Some(bevy::mesh::VertexAttributeValues::Float32x3(positions)) =
        mesh.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        panic!("the opaque mesh has no positions");
    };
    let mut positions: Vec<[u32; 3]> = positions
        .iter()
        .map(|position| position.map(f32::to_bits))
        .collect();
    positions.sort();
    positions
}

#[test]
fn making_a_material_opaque_regenerates_it_as_stone() {
    let mut app = settled(DrawWorld::default());
    let chunk = chunk_entity(&mut app, SURFACE);
    let start = frame(&app);

    change(&mut app, |world| world.leaves = None);
    update_until(&mut app, "the leaves to draw opaque", |app| {
        child_alpha_modes(app, chunk) == names(&[AlphaMode::Blend, AlphaMode::Multiply])
    });
    settle(&mut app);

    assert!(arrived_after::<ChunkPublished<DrawWorld>>(
        &app, SURFACE, start
    ));
    // The opaque mesh now holds the faces of the leaves, as in a world that
    // never declared them translucent.
    let mut opaque = settled(DrawWorld {
        leaves: None,
        ..default()
    });
    let stone = chunk_entity(&mut opaque, SURFACE);
    assert_eq!(
        opaque_positions(&app, chunk),
        opaque_positions(&opaque, stone)
    );
}

/// Holds the chunk map of `app` for reading, so the data of finished tasks
/// waits in its buffer until the guard drops.
fn hold_chunk_map(
    app: &App,
) -> Arc<std::sync::RwLock<crate::chunk_map::ChunkMapData<u8>>> {
    app.world()
        .resource::<crate::chunk_map::ChunkMap<DrawWorld, u8>>()
        .get_map()
}

#[test]
fn a_remesh_of_a_chunk_whose_newest_voxels_wait_to_publish_meshes_those_voxels() {
    let mut app = settled(DrawWorld::default());
    let chunk = chunk_entity(&mut app, SURFACE);
    let map = hold_chunk_map(&app);
    let reading = map.read().unwrap();
    app.world_mut()
        .run_system_once(|mut voxel_world: VoxelWorld<DrawWorld>| {
            voxel_world.set_voxel(TINT_AT, WorldVoxel::Air);
        })
        .unwrap();
    update_until(&mut app, "the tint to go", |app| {
        child_alpha_modes(app, chunk) == names(&[AlphaMode::Mask(0.5), AlphaMode::Blend])
    });
    let start = frame(&app);
    change(&mut app, |world| {
        world.leaves = Some(Translucency::blended())
    });
    update_until(&mut app, "the surface to remesh", |app| {
        arrived_after::<ChunkWillRemesh<DrawWorld>>(app, SURFACE, start)
            && chunk_status_of::<DrawWorld>(app, ChunkKey::new(SURFACE, 0))
                == Some(ChunkStatus::Ready)
    });
    drop(reading);
    settle(&mut app);

    // Had the remesh read the voxels of the chunk map, the tint would show
    // again.
    assert_eq!(
        child_alpha_modes(&mut app, chunk),
        names(&[AlphaMode::Blend])
    );
}

#[test]
fn a_change_of_kind_remeshes_chunks_whose_first_voxels_wait_to_publish() {
    let mut app = meshing_app();
    app.add_plugins(VoxelWorldPlugin::with_config(DrawWorld::default()))
        .add_systems(Startup, spawn_camera);
    // The chunk map exists from the first frame, whose chunk tasks have only
    // just started.
    app.update();
    let map = hold_chunk_map(&app);
    let reading = map.read().unwrap();
    assert!(reading.is_empty(), "a chunk published in the first frame");
    let mut chunk = None;
    update_until(&mut app, "the surface to show", |app| {
        let found = app
            .world_mut()
            .query::<(Entity, &Chunk<DrawWorld>)>()
            .iter(app.world())
            .find(|(_, held)| held.key() == ChunkKey::new(SURFACE, 0))
            .map(|(entity, _)| entity);
        chunk = found;
        found.is_some_and(|found| {
            child_alpha_modes(app, found)
                == names(&[AlphaMode::Mask(0.5), AlphaMode::Blend, AlphaMode::Multiply])
        })
    });
    let chunk = chunk.unwrap();
    change(&mut app, |world| {
        world.leaves = Some(Translucency::blended())
    });
    for _ in 0..10 {
        app.update();
    }
    drop(reading);
    settle(&mut app);

    assert_eq!(
        child_alpha_modes(&mut app, chunk),
        names(&[AlphaMode::Blend, AlphaMode::Multiply])
    );
}

#[cfg(feature = "light_propagation")]
mod lit {
    use bevy::mesh::MeshTag;

    use super::*;

    fn lit() -> DrawWorld {
        DrawWorld {
            light: Some(LightPropagation {
                sky_fill: None,
                ..default()
            }),
            ..default()
        }
    }

    fn settle_light(app: &mut App) {
        update_until(app, "light to settle", |app| {
            app.world_mut()
                .run_system_once(|voxel_world: VoxelWorld<DrawWorld>| {
                    voxel_world.light_is_settled()
                })
                .unwrap()
        });
    }

    /// The light of the voxels around the translucent voxels of [`mixed`].
    fn light_around(app: &mut App) -> Vec<Option<LightLevels>> {
        app.world_mut()
            .run_system_once(|voxel_world: VoxelWorld<DrawWorld>| {
                [LEAVES_AT, GLASS_AT, TINT_AT]
                    .into_iter()
                    .flat_map(|at| [at, at + IVec3::Y, at + IVec3::X])
                    .map(|position| voxel_world.light_at(position))
                    .collect::<Vec<_>>()
            })
            .unwrap()
    }

    #[test]
    fn making_a_material_opaque_lights_the_world_as_if_it_was_declared_opaque() {
        let mut app = settled(lit());
        settle_light(&mut app);
        change(&mut app, |world| world.glass = None);
        settle(&mut app);
        settle_light(&mut app);

        let mut declared = settled(DrawWorld {
            glass: None,
            ..lit()
        });
        settle_light(&mut declared);
        assert_eq!(light_around(&mut app), light_around(&mut declared));
    }

    #[test]
    fn a_remesh_keeps_the_light_the_slot_and_the_tag_of_the_chunk() {
        let mut app = settled(lit());
        settle_light(&mut app);
        let chunk = chunk_entity(&mut app, SURFACE);
        let positions = [LEAVES_AT + IVec3::Y, IVec3::new(8, 0, 8), GLASS_AT];
        let light_at = |app: &mut App| {
            app.world_mut()
                .run_system_once(move |voxel_world: VoxelWorld<DrawWorld>| {
                    positions.map(|position| voxel_world.light_at(position))
                })
                .unwrap()
        };
        let light = light_at(&mut app);
        let tag = app.world().get::<MeshTag>(chunk).map(|tag| tag.value);
        assert!(tag.is_some(), "the chunk has no tag");
        let start = frame(&app);

        change(&mut app, |world| {
            world.leaves = Some(Translucency::blended())
        });
        update_until(&mut app, "the leaves to draw blended", |app| {
            child_alpha_modes(app, chunk)
                == names(&[AlphaMode::Blend, AlphaMode::Multiply])
        });
        settle(&mut app);

        assert!(arrived_after::<ChunkWillRemesh<DrawWorld>>(
            &app, SURFACE, start
        ));
        assert_eq!(app.world().get::<MeshTag>(chunk).map(|tag| tag.value), tag);
        assert_eq!(light_at(&mut app), light);
    }

    #[test]
    fn a_change_of_tinted_reflections_relights_nothing_and_remeshes_nothing() {
        let red = LightFilter::default().with_color(Color::srgb(1.0, 0.5, 0.5));
        let mut app = settled(DrawWorld {
            glass: Some(Translucency::blended().with_light_filter(red)),
            ..lit()
        });
        settle_light(&mut app);
        let relights = |app: &App| {
            let stats =
                crate::light_bench::light_stats::<DrawWorld>(app.world()).unwrap();
            (stats.relights, stats.solves)
        };
        let before = relights(&app);
        let start = frame(&app);

        change(&mut app, |world| {
            world.light.as_mut().unwrap().rendering.tinted_reflections = false;
        });
        for _ in 0..5 {
            app.update();
        }

        assert_eq!(relights(&app), before);
        assert!(
            !recorded::<ChunkWillRemesh<DrawWorld>>(&app)
                .keys()
                .any(|(at, _)| at >= start),
            "a change of tinted reflections remeshed"
        );
        assert!(app
            .world_mut()
            .run_system_once(|voxel_world: VoxelWorld<DrawWorld>| {
                voxel_world.light_is_settled()
            })
            .unwrap());
    }
}
