//! Tests of material sets
//!
//! This module checks which chunks regenerate, remesh or relight when a
//! world changes its material set. It also checks the textures and colours
//! the world draws with and without `light_propagation`.

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};

use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;

use super::{
    chunk_keys, chunk_status_of, meshing_app, record_chunk_messages, recorded,
    update_until, DefaultVoxelMaterial,
};
use crate::custom_meshing::generate_chunk_mesh;
use bevy::image::{ImageFilterMode, ImageSampler};

use crate::material_table::WorldMaterials;
use crate::materials::{TextureLimits, UNTEXTURED_LAYER};
use crate::prelude::*;

const STONE: u8 = 1;
const GRASS: u8 = 2;
const GLASS: u8 = 3;
/// A material no set in these tests names unless the test says so.
const ORE: u8 = 4;

const GLASS_AT: IVec3 = IVec3::new(3, -1, 1);
const ORE_AT: IVec3 = IVec3::new(5, -1, 5);

/// The chunk below the origin, whose top layer holds grass, one voxel of
/// glass and one of ore. The camera is inside it.
const SURFACE: IVec3 = IVec3::NEG_Y;

/// A chunk beside [`SURFACE`] whose top layer is grass alone.
const BESIDE: IVec3 = IVec3::new(1, -1, 0);

/// Where the camera is: in [`SURFACE`], below its top layer. A camera with no
/// render target casts no spawning rays, so only its chunk and the six beside
/// it spawn: the four beside [`SURFACE`] hold grass over stone, the one above
/// air, and the one below stone throughout, so it shows no faces.
const CAMERA: Vec3 = Vec3::new(10.0, -10.0, 10.0);

/// Stone below y = -1, grass with one voxel of glass and one of ore at
/// y = -1, and air above.
fn ground(position: IVec3) -> WorldVoxel {
    match position {
        GLASS_AT => WorldVoxel::Solid(GLASS),
        ORE_AT => WorldVoxel::Solid(ORE),
        _ if position.y < -1 => WorldVoxel::Solid(STONE),
        _ if position.y == -1 => WorldVoxel::Solid(GRASS),
        _ => WorldVoxel::Air,
    }
}

/// The layers the mapper of a custom mesher gave each material, in the
/// order it asked.
type Mapped = Arc<Mutex<Vec<(u8, [u32; 3])>>>;

/// A world of [`ground`], seen from a camera above the origin. Its config
/// declares glass blended, as a world with no set draws it.
#[derive(Resource, Clone, Default)]
struct MaterialWorld {
    #[cfg(feature = "light_propagation")]
    light: Option<LightPropagation>,
    /// Where set, the world meshes with a mesher of its own, which notes the
    /// layers its mapper gives each material.
    mapped: Option<Mapped>,
    /// While set, meshing the chunk at this position waits.
    hold: Option<(IVec3, Arc<AtomicBool>)>,
    rendering: MaterialRenderSettings,
}

impl VoxelWorldConfig for MaterialWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        2
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn generator(&self) -> impl VoxelWorldGenerator<Self::MaterialIndex> {
        generator_fn(|_key| ground)
    }

    fn translucent_materials(&self) -> Vec<(u8, Translucency)> {
        vec![(GLASS, Translucency::blended())]
    }

    fn chunk_meshing_delegate(
        &self,
    ) -> ChunkMeshingDelegate<Self::MaterialIndex, Self::ChunkUserBundle> {
        if self.mapped.is_none() && self.hold.is_none() {
            return None;
        }
        let (mapped, hold) = (self.mapped.clone(), self.hold.clone());
        Some(Box::new(move |position, _, _, _, _| {
            let mapped = mapped.clone();
            let hold = hold
                .clone()
                .filter(|(held, _)| *held == position)
                .map(|(_, hold)| hold);
            Box::new(move |input: MeshingInput<u8>| {
                while hold
                    .as_ref()
                    .is_some_and(|hold| hold.load(Ordering::Acquire))
                {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                if let Some(mapped) = &mapped {
                    let mut mapped = mapped.lock().unwrap();
                    for material in [STONE, GRASS, GLASS, ORE] {
                        mapped.push((material, (input.texture_index_mapper)(material)));
                    }
                }
                (generate_chunk_mesh(&input), None)
            })
        }))
    }

    fn material_render_settings(&self) -> MaterialRenderSettings {
        self.rendering.clone()
    }

    #[cfg(feature = "light_propagation")]
    fn light_propagation(&self) -> Option<LightPropagation> {
        self.light.clone()
    }
}

fn spawn_camera(mut commands: Commands) {
    commands.spawn((
        Camera3d::default(),
        Transform::from_translation(CAMERA).looking_to(Vec3::NEG_Y, Vec3::Z),
        VoxelWorldCamera::<MaterialWorld>::default(),
    ));
}

/// Runs `app` until the same chunks have been Ready for a few frames.
fn settle(app: &mut App) {
    let mut settled = (0, 0);
    update_until(app, "the world to settle", |app| {
        let keys = chunk_keys::<MaterialWorld>(app);
        let ready = !keys.is_empty()
            && keys.iter().all(|key| {
                chunk_status_of::<MaterialWorld>(app, *key) == Some(ChunkStatus::Ready)
            });
        settled = match ready {
            true if settled.0 == keys.len() => (keys.len(), settled.1 + 1),
            true => (keys.len(), 0),
            false => (0, 0),
        };
        settled.1 >= 5
    });
}

/// Returns green grass, grey stone and blue blended glass. Ore uses the
/// magenta fallback material.
fn materials() -> MaterialSet<u8> {
    let mut materials = MaterialSet::new(FallbackMaterial {
        color: LinearRgba::new(1.0, 0.0, 1.0, 1.0),
        ..default()
    });
    materials.insert(
        STONE,
        VoxelMaterial {
            color: LinearRgba::gray(0.5),
            ..default()
        },
    );
    materials.insert(
        GRASS,
        VoxelMaterial {
            color: LinearRgba::GREEN,
            ..default()
        },
    );
    materials.insert(
        GLASS,
        VoxelMaterial {
            color: LinearRgba::new(0.5, 0.7, 1.0, 0.4),
            translucency: Some(Translucency::blended()),
            ..default()
        },
    );
    materials
}

fn set_materials(app: &mut App, materials: Option<MaterialSet<u8>>) {
    app.world_mut()
        .run_system_once(move |mut voxel_world: VoxelWorld<MaterialWorld>| {
            voxel_world.set_materials(materials.clone());
        })
        .unwrap();
}

/// Returns a settled app that counts chunk tasks after applying `materials`.
fn settled_with(world: MaterialWorld, materials: Option<MaterialSet<u8>>) -> App {
    settled_on(world, None, materials)
}

/// [`settled_with`], on a render device with `limits`, or with none, as a
/// headless app has.
fn settled_on(
    world: MaterialWorld,
    limits: Option<TextureLimits>,
    materials: Option<MaterialSet<u8>>,
) -> App {
    let mut app = meshing_app();
    app.add_plugins(VoxelWorldPlugin::with_config(world));
    if let Some(limits) = limits {
        app.world_mut()
            .resource_mut::<WorldMaterials<MaterialWorld>>()
            .assume_texture_limits(limits);
    }
    app.update();
    // Install the initial materials before the camera starts any mesh tasks.
    // Otherwise an older task can record the config's default layers after
    // a task using the set, even though its mesh is superseded.
    set_materials(&mut app, materials);
    app.update();
    app.world_mut().run_system_once(spawn_camera).unwrap();
    settle(&mut app);
    record_chunk_messages::<ChunkWillRemesh<MaterialWorld>>(&mut app);
    record_chunk_messages::<ChunkPublished<MaterialWorld>>(&mut app);
    // A reader added now reads the messages of the last two frames, so they
    // are dropped before a test starts.
    app.update();
    app.update();
    clear_counts(&mut app);
    app
}

fn settled() -> App {
    settled_with(MaterialWorld::default(), Some(materials()))
}

fn clear_counts(app: &mut App) {
    app.world_mut()
        .resource_mut::<super::Recorded<ChunkWillRemesh<MaterialWorld>>>()
        .messages
        .clear();
    app.world_mut()
        .resource_mut::<super::Recorded<ChunkPublished<MaterialWorld>>>()
        .messages
        .clear();
}

/// What the world redid since the counts were last cleared.
#[derive(Debug, PartialEq, Eq, Default)]
struct Redone {
    /// Chunk tasks started, of any kind.
    tasks: Vec<IVec3>,
    /// Chunk tasks that published voxels, so generated them again.
    publishes: Vec<IVec3>,
}

impl Redone {
    /// The chunks that only remeshed.
    fn remeshes(&self) -> Vec<IVec3> {
        self.tasks
            .iter()
            .filter(|chunk| !self.publishes.contains(chunk))
            .copied()
            .collect()
    }
}

fn redone(app: &App) -> Redone {
    let positions = |keys: Vec<ChunkKey>| {
        let mut positions: Vec<IVec3> =
            keys.into_iter().map(|key| key.position).collect();
        positions.sort_by_key(|position| position.to_array());
        positions
    };
    Redone {
        tasks: positions(
            recorded::<ChunkWillRemesh<MaterialWorld>>(app)
                .keys()
                .map(|(_, key)| key)
                .collect(),
        ),
        publishes: positions(
            recorded::<ChunkPublished<MaterialWorld>>(app)
                .keys()
                .map(|(_, key)| key)
                .collect(),
        ),
    }
}

fn version(app: &App) -> u32 {
    app.world()
        .resource::<WorldMaterials<MaterialWorld>>()
        .table
        .version()
}

/// The colour table every instance of the default material draws.
fn drawn_colour_table(app: &mut App) -> Image {
    let handles: Vec<Handle<DefaultVoxelMaterial>> = app
        .world_mut()
        .query::<&MeshMaterial3d<DefaultVoxelMaterial>>()
        .iter(app.world())
        .map(|material| material.0.clone())
        .collect();
    assert!(
        !handles.is_empty(),
        "nothing draws with the default material"
    );
    let materials = app.world().resource::<Assets<DefaultVoxelMaterial>>();
    let mut tables: Vec<Handle<Image>> = handles
        .iter()
        .map(|handle| {
            materials
                .get(handle)
                .unwrap()
                .extension
                .material_colors
                .clone()
        })
        .collect();
    tables.dedup();
    assert_eq!(
        tables.len(),
        1,
        "the instances draw {} tables",
        tables.len()
    );
    app.world()
        .resource::<Assets<Image>>()
        .get(&tables[0])
        .unwrap()
        .clone()
}

/// The colour of the material slot `slot` in `table`.
fn table_color(table: &Image, slot: u32) -> LinearRgba {
    let texel = slot as usize * 16;
    let bytes = &table.data.as_ref().unwrap()[texel..texel + 16];
    let channel = |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    LinearRgba::new(channel(0), channel(4), channel(8), channel(12))
}

/// The material slot of `material` in the world.
fn slot_of(app: &App, material: u8) -> u32 {
    app.world()
        .resource::<WorldMaterials<MaterialWorld>>()
        .slots
        .slot(material)
}

#[test]
fn a_changed_colour_writes_the_colour_table_only_and_shows_on_the_next_frame() {
    let mut app = settled();
    let version = version(&app);
    let red = LinearRgba::new(0.9, 0.1, 0.1, 1.0);

    let mut changed = materials();
    changed.insert(
        GRASS,
        VoxelMaterial {
            color: red,
            ..default()
        },
    );
    set_materials(&mut app, Some(changed));
    app.update();

    let table = drawn_colour_table(&mut app);
    assert_eq!(table_color(&table, slot_of(&app, GRASS)), red);
    assert_eq!(
        table_color(&table, slot_of(&app, STONE)),
        LinearRgba::gray(0.5)
    );
    assert_eq!(
        table_color(&table, 0),
        LinearRgba::new(1.0, 0.0, 1.0, 1.0),
        "slot 0 holds the fallback material's colour"
    );
    for _ in 0..3 {
        app.update();
    }
    assert_eq!(redone(&app), Redone::default());
    assert_eq!(self::version(&app), version);
}

/// A 2×2 image of `texels`, which repeat a colour for each pixel.
fn image_2x2(pixels: [[u8; 4]; 4]) -> MaterialImage {
    MaterialImage::from_rgba8(2, 2, pixels.concat()).unwrap()
}

fn plain_image(side: u32, pixel: [u8; 4]) -> MaterialImage {
    MaterialImage::from_rgba8(side, side, pixel.repeat((side * side) as usize)).unwrap()
}

/// [`materials()`] with `image` on grass.
fn with_grass_image(image: MaterialImage) -> MaterialSet<u8> {
    let mut materials = materials();
    let image = materials.add_image(image);
    materials.insert(
        GRASS,
        VoxelMaterial {
            texture: FaceImages::all(image),
            color: LinearRgba::GREEN,
            ..default()
        },
    );
    materials
}

/// The voxel textures every instance of the default material draws.
fn drawn_textures(app: &mut App) -> Vec<Handle<Image>> {
    let handles: Vec<Handle<DefaultVoxelMaterial>> = app
        .world_mut()
        .query::<&MeshMaterial3d<DefaultVoxelMaterial>>()
        .iter(app.world())
        .map(|material| material.0.clone())
        .collect();
    let materials = app.world().resource::<Assets<DefaultVoxelMaterial>>();
    let mut textures: Vec<Handle<Image>> = handles
        .iter()
        .map(|handle| {
            materials
                .get(handle)
                .unwrap()
                .extension
                .voxels_texture
                .clone()
        })
        .collect();
    textures.sort_by_key(|handle| handle.id());
    textures.dedup();
    textures
}

/// The one voxel texture every instance draws.
fn drawn_texture(app: &mut App) -> Image {
    let drawn = drawn_textures(app);
    assert_eq!(
        drawn.len(),
        1,
        "the instances draw {} textures",
        drawn.len()
    );
    app.world()
        .resource::<Assets<Image>>()
        .get(&drawn[0])
        .unwrap()
        .clone()
}

/// The texel at `x`, `y` of `layer` of the array texture `image`.
fn texel(image: &Image, layer: u32, x: u32, y: u32) -> [u8; 4] {
    let side = image.texture_descriptor.size.width;
    let at = (((layer * side + y) * side + x) * 4) as usize;
    image.data.as_ref().unwrap()[at..at + 4].try_into().unwrap()
}

/// Runs a few frames, so whatever a set redoes has started.
fn run(app: &mut App) {
    for _ in 0..5 {
        app.update();
    }
}

#[test]
fn a_changed_image_builds_the_array_texture_again_for_every_instance_with_no_remesh() {
    let mut app = settled_with(
        MaterialWorld::default(),
        Some(with_grass_image(plain_image(2, [10, 200, 10, 255]))),
    );
    let before = drawn_textures(&mut app);
    assert_eq!(before.len(), 1);
    let version = version(&app);

    set_materials(
        &mut app,
        Some(with_grass_image(plain_image(2, [200, 10, 10, 255]))),
    );
    run(&mut app);

    let texture = drawn_texture(&mut app);
    assert_ne!(drawn_textures(&mut app), before);
    assert_eq!(texel(&texture, 0, 1, 1), [200, 10, 10, 255]);
    assert_eq!(redone(&app), Redone::default());
    assert_eq!(self::version(&app), version);
}

#[test]
fn the_array_texture_takes_the_largest_side_and_scales_smaller_images_up_by_nearest_neighbour(
) {
    let small = image_2x2([
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 255, 128],
    ]);
    let large = plain_image(8, [7, 7, 7, 255]);
    let mut materials = materials();
    let small = materials.add_image(small);
    let large = materials.add_image(large);
    materials.insert(
        STONE,
        VoxelMaterial {
            texture: FaceImages::all(small),
            ..default()
        },
    );
    materials.insert(
        GRASS,
        VoxelMaterial {
            texture: FaceImages {
                top: Some(large),
                sides: None,
                bottom: Some(small),
            },
            ..default()
        },
    );
    let mut app = settled_with(MaterialWorld::default(), Some(materials));

    let texture = drawn_texture(&mut app);
    let size = texture.texture_descriptor.size;
    assert_eq!((size.width, size.height), (8, 8));
    assert_eq!(size.depth_or_array_layers, 2);
    // Stone came first, so its image takes layer 0, each of its texels
    // covering 4×4 of the layer.
    assert_eq!(texel(&texture, 0, 0, 0), [255, 0, 0, 255]);
    assert_eq!(texel(&texture, 0, 3, 3), [255, 0, 0, 255]);
    assert_eq!(texel(&texture, 0, 4, 0), [0, 255, 0, 255]);
    assert_eq!(texel(&texture, 0, 3, 4), [0, 0, 255, 255]);
    assert_eq!(texel(&texture, 0, 7, 7), [255, 255, 255, 128]);
    assert_eq!(texel(&texture, 1, 5, 2), [7, 7, 7, 255]);
}

#[test]
fn a_custom_mesher_gets_the_layers_of_the_set_and_an_untextured_face_skips_the_sample() {
    let mapped = Arc::new(Mutex::new(Vec::new()));
    let mut materials = with_grass_image(plain_image(2, [10, 200, 10, 255]));
    let stone = materials.add_image(plain_image(4, [90, 90, 90, 255]));
    materials.insert(
        STONE,
        VoxelMaterial {
            texture: FaceImages {
                top: Some(stone),
                sides: None,
                bottom: Some(stone),
            },
            ..default()
        },
    );
    let mut app = settled_with(
        MaterialWorld {
            mapped: Some(mapped.clone()),
            ..default()
        },
        Some(materials),
    );
    let _ = &mut app;

    let mapped = mapped.lock().unwrap();
    let layers = |material| {
        mapped
            .iter()
            .rev()
            .find(|(mapped, _)| *mapped == material)
            .unwrap()
            .1
    };
    // Stone keeps its place ahead of grass when replaced, so its image
    // still takes the first layer.
    assert_eq!(layers(STONE), [0, UNTEXTURED_LAYER, 0]);
    assert_eq!(layers(GRASS), [1, 1, 1]);
    assert_eq!(layers(GLASS), [UNTEXTURED_LAYER; 3]);
    // Ore uses the fallback material, which has no image.
    assert_eq!(layers(ORE), [UNTEXTURED_LAYER; 3]);
}

#[test]
fn a_changed_mapping_remeshes_every_chunk_with_faces_through_the_version() {
    let mut app = settled_with(
        MaterialWorld::default(),
        Some(with_grass_image(plain_image(2, [10, 200, 10, 255]))),
    );
    let version = version(&app);

    // Stone takes the grass image on its top, a layer it didn't draw.
    let mut materials = with_grass_image(plain_image(2, [10, 200, 10, 255]));
    let grass = plain_image(2, [10, 200, 10, 255]).id();
    materials.insert(
        STONE,
        VoxelMaterial {
            texture: FaceImages {
                top: Some(grass),
                ..default()
            },
            ..default()
        },
    );
    set_materials(&mut app, Some(materials));
    settle(&mut app);

    let redone = redone(&app);
    assert!(redone.publishes.is_empty(), "a remesh published voxels");
    assert!(redone.remeshes().contains(&SURFACE));
    assert!(redone.remeshes().contains(&BESIDE));
    assert!(self::version(&app) > version);
}

#[test]
fn a_changed_translucency_setting_remeshes() {
    let mut app = settled();
    let before = version(&app);
    let mut materials = materials();
    materials.insert(
        GLASS,
        VoxelMaterial {
            color: LinearRgba::new(0.5, 0.7, 1.0, 0.4),
            translucency: Some(
                Translucency::blended().with_back_faces(BackFaces::Hidden),
            ),
            ..default()
        },
    );
    set_materials(&mut app, Some(materials));
    settle(&mut app);

    assert_ne!(version(&app), before, "the material table kept its version");
    let redone = redone(&app);
    assert!(redone.publishes.is_empty(), "a remesh published voxels");
    assert!(redone.remeshes().contains(&SURFACE));
}

#[test]
fn a_material_switched_between_opaque_and_translucent_regenerates_every_chunk_with_a_solid_voxel(
) {
    let mut app = settled();
    let mut materials = materials();
    materials.insert(
        GRASS,
        VoxelMaterial {
            translucency: Some(Translucency::cutout()),
            ..default()
        },
    );
    set_materials(&mut app, Some(materials));
    settle(&mut app);

    let redone = redone(&app);
    assert!(redone.publishes.contains(&SURFACE));
    assert!(redone.publishes.contains(&BESIDE));
    assert!(redone.publishes.contains(&IVec3::new(0, -2, 0)));
}

#[test]
fn an_equal_set_redoes_nothing() {
    let mut app = settled_with(
        MaterialWorld::default(),
        Some(with_grass_image(plain_image(2, [10, 200, 10, 255]))),
    );
    let texture = drawn_textures(&mut app);
    let table = drawn_colour_table(&mut app);
    let version = version(&app);

    set_materials(
        &mut app,
        Some(with_grass_image(plain_image(2, [10, 200, 10, 255]))),
    );
    run(&mut app);

    assert_eq!(redone(&app), Redone::default());
    assert_eq!(self::version(&app), version);
    assert_eq!(drawn_textures(&mut app), texture);
    assert_eq!(drawn_colour_table(&mut app).data, table.data);
}

#[test]
fn a_set_that_adds_the_same_pixels_again_redoes_nothing() {
    let mut app = settled_with(
        MaterialWorld::default(),
        Some(with_grass_image(plain_image(2, [10, 200, 10, 255]))),
    );
    let texture = drawn_textures(&mut app);

    // The same pixels, from elsewhere, are the same image.
    let mut materials = with_grass_image(plain_image(2, [10, 200, 10, 255]));
    let again = materials.add_image(plain_image(2, [10, 200, 10, 255]));
    materials.insert(
        GRASS,
        VoxelMaterial {
            texture: FaceImages::all(again),
            color: LinearRgba::GREEN,
            ..default()
        },
    );
    set_materials(&mut app, Some(materials));
    run(&mut app);

    assert_eq!(redone(&app), Redone::default());
    assert_eq!(drawn_textures(&mut app), texture);
}

#[test]
fn a_set_that_adds_an_untextured_opaque_material_no_mesh_holds_redoes_nothing() {
    let mut app = settled();
    let mut materials = materials();
    materials.insert(
        9,
        VoxelMaterial {
            color: LinearRgba::BLUE,
            ..default()
        },
    );
    set_materials(&mut app, Some(materials));
    run(&mut app);

    assert_eq!(redone(&app), Redone::default());
    let table = drawn_colour_table(&mut app);
    assert_eq!(table_color(&table, slot_of(&app, 9)), LinearRgba::BLUE);
}

#[test]
fn a_set_naming_an_index_for_the_first_time_remeshes_only_the_chunks_that_hold_it() {
    let mut app = settled();
    assert_eq!(
        slot_of(&app, ORE),
        0,
        "ore has a slot before a set names it"
    );

    let mut materials = materials();
    materials.insert(
        ORE,
        VoxelMaterial {
            color: LinearRgba::rgb(0.8, 0.6, 0.2),
            ..default()
        },
    );
    set_materials(&mut app, Some(materials));
    settle(&mut app);

    assert_ne!(slot_of(&app, ORE), 0);
    let redone = redone(&app);
    assert_eq!(redone.tasks, vec![SURFACE]);
    assert!(redone.publishes.is_empty(), "a remesh published voxels");
    // The remeshed chunk draws the ore in its own slot.
    let ore_slot = slot_of(&app, ORE);
    assert!(
        opaque_slots(&mut app, SURFACE).contains(&ore_slot),
        "the ore still draws in slot 0"
    );
}

#[test]
fn a_chunk_meshing_while_a_set_names_an_index_for_the_first_time_remeshes_once_it_lands()
{
    let hold = Arc::new(AtomicBool::new(false));
    let mut app = settled_with(
        MaterialWorld {
            hold: Some((SURFACE, hold.clone())),
            ..default()
        },
        Some(materials()),
    );
    hold.store(true, Ordering::Release);
    app.world_mut()
        .run_system_once(|mut voxel_world: VoxelWorld<MaterialWorld>| {
            voxel_world.set_voxel(IVec3::new(8, -1, 8), WorldVoxel::Solid(STONE));
        })
        .unwrap();
    update_until(&mut app, "the surface to mesh", |app| {
        chunk_status_of::<MaterialWorld>(app, ChunkKey::new(SURFACE, 0))
            == Some(ChunkStatus::Generating)
    });

    let mut materials = materials();
    materials.insert(
        ORE,
        VoxelMaterial {
            color: LinearRgba::rgb(0.8, 0.6, 0.2),
            ..default()
        },
    );
    set_materials(&mut app, Some(materials));
    app.update();
    hold.store(false, Ordering::Release);
    settle(&mut app);

    let ore_slot = slot_of(&app, ORE);
    assert!(
        opaque_slots(&mut app, SURFACE).contains(&ore_slot),
        "the ore still draws in slot 0"
    );
}

/// The material slots the opaque mesh of the chunk at `position` holds.
fn opaque_slots(app: &mut App, position: IVec3) -> Vec<u32> {
    let chunk = app
        .world_mut()
        .query::<(Entity, &Chunk<MaterialWorld>)>()
        .iter(app.world())
        .find(|(_, chunk)| chunk.key() == ChunkKey::new(position, 0))
        .map(|(entity, _)| entity)
        .unwrap();
    let mesh = app.world().get::<Mesh3d>(chunk).expect("an opaque mesh");
    let mesh = app.world().resource::<Assets<Mesh>>().get(&mesh.0).unwrap();
    let Some(bevy::mesh::VertexAttributeValues::Uint32(packed)) =
        mesh.attribute(crate::rendering::ATTRIBUTE_MATERIAL_SLOT_AND_AO)
    else {
        panic!("the opaque mesh has no slots");
    };
    let mut slots: Vec<u32> = packed.iter().map(|packed| packed >> 2).collect();
    slots.sort_unstable();
    slots.dedup();
    slots
}

#[test]
fn a_set_with_no_translucent_material_keeps_the_fast_path() {
    let mut materials = materials();
    materials.insert(GLASS, VoxelMaterial::default());
    let app = settled_with(MaterialWorld::default(), Some(materials));
    assert!(app
        .world()
        .resource::<WorldMaterials<MaterialWorld>>()
        .table
        .all_opaque());
}

#[test]
fn none_goes_back_to_the_config_hooks() {
    let mut materials = materials();
    materials.insert(GLASS, VoxelMaterial::default());
    let mut app = settled_with(MaterialWorld::default(), Some(materials));

    set_materials(&mut app, None);
    settle(&mut app);

    // The config declares glass blended.
    let world_materials = app.world().resource::<WorldMaterials<MaterialWorld>>();
    assert!(!world_materials.table.all_opaque());
    assert!(redone(&app).publishes.contains(&SURFACE));
    let table = drawn_colour_table(&mut app);
    assert_eq!(table_color(&table, 0), LinearRgba::WHITE);
    assert_eq!(table_color(&table, slot_of(&app, GRASS)), LinearRgba::WHITE);
}

#[test]
fn a_world_with_a_custom_material_takes_the_translucency_and_warns_once_of_colours() {
    let about = "ignores the set's colours and images";
    super::warnings::warnings();
    let warned_before = super::warnings::warned(about);
    let mut app = meshing_app();
    app.init_asset::<StandardMaterial>()
        .add_plugins(
            VoxelWorldPlugin::with_config(MaterialWorld::default())
                .with_material(StandardMaterial::default()),
        )
        .add_systems(Startup, spawn_camera);
    app.update();
    let mut glass_opaque = materials();
    glass_opaque.insert(GLASS, VoxelMaterial::default());
    set_materials(&mut app, Some(glass_opaque));
    run(&mut app);
    set_materials(&mut app, Some(materials()));
    run(&mut app);

    assert!(!app
        .world()
        .resource::<WorldMaterials<MaterialWorld>>()
        .table
        .all_opaque());
    assert_eq!(super::warnings::warned(about) - warned_before, 1);
}

/// The images the world draws untextured, as `VoxelWorld` answers.
fn untextured(app: &mut App) -> Vec<UntexturedImage> {
    app.world_mut()
        .run_system_once(|voxel_world: VoxelWorld<MaterialWorld>| {
            voxel_world.untextured_images().to_vec()
        })
        .unwrap()
}

/// A world of [`MaterialWorld`] whose custom mesher notes the layers it is
/// given, and the layers it last gave `material`.
fn mapped_world() -> (MaterialWorld, Mapped) {
    let mapped = Arc::new(Mutex::new(Vec::new()));
    let world = MaterialWorld {
        mapped: Some(mapped.clone()),
        ..default()
    };
    (world, mapped)
}

fn layers_of(mapped: &Mapped, material: u8) -> [u32; 3] {
    mapped
        .lock()
        .unwrap()
        .iter()
        .rev()
        .find(|(mapped, _)| *mapped == material)
        .unwrap()
        .1
}

/// [`materials()`] with a distinct one-texel image on each face of stone and
/// grass, then on the sides of glass, then on the top of the fallback material:
/// eight images, in the order of the set.
fn eight_images() -> (MaterialSet<u8>, Vec<MaterialImageId>) {
    let mut materials = materials();
    let ids: Vec<MaterialImageId> = (0..8)
        .map(|shade| materials.add_image(plain_image(1, [shade * 20, 0, 0, 255])))
        .collect();
    for (material, at) in [(STONE, 0), (GRASS, 3)] {
        let mut definition = materials.get(material).unwrap().clone();
        definition.texture = FaceImages {
            top: Some(ids[at]),
            sides: Some(ids[at + 1]),
            bottom: Some(ids[at + 2]),
        };
        materials.insert(material, definition);
    }
    let mut glass = materials.get(GLASS).unwrap().clone();
    glass.texture.sides = Some(ids[6]);
    materials.insert(GLASS, glass);
    let fallback = FallbackMaterial {
        texture: FaceImages {
            top: Some(ids[7]),
            ..FaceImages::NONE
        },
        ..materials.fallback().clone()
    };
    let mut with_fallback = MaterialSet::new(fallback);
    for (material, definition) in materials.iter() {
        with_fallback.insert(material, definition.clone());
    }
    for id in &ids {
        with_fallback.add_image(materials.image(*id).unwrap().clone());
    }
    (with_fallback, ids)
}

#[test]
fn images_past_the_layer_limit_draw_untextured_in_the_sets_order_with_one_warning() {
    // Only this test has a limit of 4, so warnings of tests running beside
    // it don't count.
    let about = "past this render device's limits: MaterialImageId";
    let about_four = "Past this GPU's 4 texture layers";
    super::warnings::warnings();
    let warned_before = warned_of_four(about, about_four);
    let (world, mapped) = mapped_world();
    let (materials, ids) = eight_images();
    let limits = TextureLimits {
        max_layers: 4,
        max_side: 8192,
    };
    let mut app = settled_on(world, Some(limits), Some(materials));

    assert_eq!(layers_of(&mapped, STONE), [0, 1, 2]);
    assert_eq!(
        layers_of(&mapped, GRASS),
        [3, UNTEXTURED_LAYER, UNTEXTURED_LAYER]
    );
    assert_eq!(layers_of(&mapped, GLASS), [UNTEXTURED_LAYER; 3]);
    assert_eq!(layers_of(&mapped, ORE), [UNTEXTURED_LAYER; 3]);
    assert_eq!(
        drawn_texture(&mut app)
            .texture_descriptor
            .size
            .depth_or_array_layers,
        4
    );
    let past = UntexturedReason::PastLayerLimit { max_layers: 4 };
    assert_eq!(
        untextured(&mut app),
        ids[4..]
            .iter()
            .map(|&image| UntexturedImage {
                image,
                reason: past
            })
            .collect::<Vec<_>>()
    );
    assert_eq!(past.to_string(), "Past this GPU's 4 texture layers");

    // The same set again, built anew as an editor does, warns no more.
    let (materials, _) = eight_images();
    set_materials(&mut app, Some(materials));
    run(&mut app);
    assert_eq!(warned_of_four(about, about_four) - warned_before, 1);
}

/// How many warnings so far hold both `about` and `about_four`.
fn warned_of_four(about: &str, about_four: &str) -> usize {
    super::warnings::warnings()
        .lock()
        .unwrap()
        .iter()
        .filter(|message| message.contains(about) && message.contains(about_four))
        .count()
}

/// Six layers make an array that WebGL2 takes for cube maps, so it gets a
/// blank seventh: under a limit of six, the sixth image draws untextured.
#[test]
fn the_layer_limit_counts_the_blank_layer_of_six_square_layers() {
    let (world, mapped) = mapped_world();
    let (materials, ids) = eight_images();
    let limits = TextureLimits {
        max_layers: 6,
        max_side: 8192,
    };
    let mut app = settled_on(world, Some(limits), Some(materials));

    assert_eq!(layers_of(&mapped, GRASS), [3, 4, UNTEXTURED_LAYER]);
    assert_eq!(
        drawn_texture(&mut app)
            .texture_descriptor
            .size
            .depth_or_array_layers,
        5
    );
    let untextured: Vec<MaterialImageId> = untextured(&mut app)
        .iter()
        .map(|image| image.image)
        .collect();
    assert_eq!(untextured, ids[5..]);
}

#[test]
fn an_image_whose_side_after_the_cap_passes_the_device_limit_draws_untextured() {
    let (mut world, mapped) = mapped_world();
    world.rendering.texture_side_cap = 8;
    let mut materials = materials();
    let huge = materials.add_image(plain_image(16, [1, 2, 3, 255]));
    let small = materials.add_image(plain_image(2, [4, 5, 6, 255]));
    materials.insert(
        STONE,
        VoxelMaterial {
            texture: FaceImages::all(huge),
            ..default()
        },
    );
    materials.insert(
        GRASS,
        VoxelMaterial {
            texture: FaceImages::all(small),
            ..default()
        },
    );
    let limits = TextureLimits {
        max_layers: 256,
        max_side: 4,
    };
    let mut app = settled_on(world, Some(limits), Some(materials));

    assert_eq!(layers_of(&mapped, STONE), [UNTEXTURED_LAYER; 3]);
    assert_eq!(layers_of(&mapped, GRASS), [0; 3]);
    let reason = UntexturedReason::SideTooLarge {
        side: 8,
        max_side: 4,
    };
    assert_eq!(
        untextured(&mut app),
        vec![UntexturedImage {
            image: huge,
            reason,
        }]
    );
    assert_eq!(
        reason.to_string(),
        "Side 8 is past this GPU's largest texture side, 4"
    );
}

#[test]
fn a_lower_cap_while_the_world_runs_brings_an_image_back_within_the_device_limit() {
    let (mut world, mapped) = mapped_world();
    world.rendering.texture_side_cap = 8;
    let mut materials = materials();
    let large = materials.add_image(plain_image(8, [1, 2, 3, 255]));
    materials.insert(
        STONE,
        VoxelMaterial {
            texture: FaceImages::all(large),
            ..default()
        },
    );
    let limits = TextureLimits {
        max_layers: 256,
        max_side: 4,
    };
    let mut app = settled_on(world, Some(limits), Some(materials));
    assert_eq!(untextured(&mut app).len(), 1);

    app.world_mut()
        .resource_mut::<MaterialWorld>()
        .rendering
        .texture_side_cap = 4;
    settle(&mut app);

    assert!(untextured(&mut app).is_empty());
    assert_eq!(layers_of(&mapped, STONE), [0; 3]);
    let size = drawn_texture(&mut app).texture_descriptor.size;
    assert_eq!((size.width, size.height), (4, 4));
}

#[test]
fn with_no_render_device_nothing_is_checked_and_the_query_answers_nothing() {
    let (world, mapped) = mapped_world();
    let (materials, _) = eight_images();
    let mut app = settled_on(world, None, Some(materials));

    assert_eq!(
        layers_of(&mapped, ORE),
        [7, UNTEXTURED_LAYER, UNTEXTURED_LAYER]
    );
    assert_eq!(
        drawn_texture(&mut app)
            .texture_descriptor
            .size
            .depth_or_array_layers,
        8
    );
    assert!(untextured(&mut app).is_empty());
}

#[test]
fn the_cap_scales_larger_images_down_so_every_layer_takes_its_side() {
    // Each 2×2 block of the 8×8 image holds one colour, which the 4×4 layer
    // keeps.
    let blocks: Vec<u8> = (0..8u8)
        .flat_map(|y| (0..8u8).flat_map(move |x| [x / 2 * 60, y / 2 * 60, 9, 255]))
        .collect();
    let mut materials = materials();
    let large = materials.add_image(MaterialImage::from_rgba8(8, 8, blocks).unwrap());
    let small = materials.add_image(plain_image(2, [4, 5, 6, 255]));
    materials.insert(
        STONE,
        VoxelMaterial {
            texture: FaceImages::all(large),
            ..default()
        },
    );
    materials.insert(
        GRASS,
        VoxelMaterial {
            texture: FaceImages::all(small),
            ..default()
        },
    );
    let world = MaterialWorld {
        rendering: MaterialRenderSettings {
            texture_side_cap: 4,
            ..default()
        },
        ..default()
    };
    let mut app = settled_with(world, Some(materials));

    let texture = drawn_texture(&mut app);
    let size = texture.texture_descriptor.size;
    assert_eq!((size.width, size.height), (4, 4));
    assert_eq!(texel(&texture, 0, 0, 0), [0, 0, 9, 255]);
    assert_eq!(texel(&texture, 0, 3, 1), [180, 60, 9, 255]);
    assert_eq!(texel(&texture, 0, 2, 3), [120, 180, 9, 255]);
    assert_eq!(texel(&texture, 1, 3, 3), [4, 5, 6, 255]);
}

/// The minifying and magnifying filters of `image`.
fn filters(image: &Image) -> (ImageFilterMode, ImageFilterMode) {
    match &image.sampler {
        ImageSampler::Descriptor(sampler) => (sampler.min_filter, sampler.mag_filter),
        ImageSampler::Default => panic!("the voxel texture has the default sampler"),
    }
}

#[test]
fn a_sets_array_samples_nearest_by_default_and_follows_the_worlds_filtering() {
    let materials = || with_grass_image(plain_image(2, [10, 200, 10, 255]));
    let mut app = settled_with(MaterialWorld::default(), Some(materials()));
    let nearest = ImageFilterMode::Nearest;
    assert_eq!(filters(&drawn_texture(&mut app)), (nearest, nearest));

    app.world_mut()
        .resource_mut::<MaterialWorld>()
        .rendering
        .texture_filtering = ImageFilterMode::Linear;
    run(&mut app);
    let linear = ImageFilterMode::Linear;
    assert_eq!(filters(&drawn_texture(&mut app)), (linear, linear));
}

#[test]
fn material_render_settings_keep_the_default_texture_and_transparency_options() {
    assert_eq!(
        MaterialRenderSettings::default(),
        MaterialRenderSettings {
            texture_filtering: ImageFilterMode::Nearest,
            texture_side_cap: 1024,
            mips: None,
            alpha_to_coverage: false,
            blended_order: BlendedOrder::Sorted,
            blended_shadows: false,
        }
    );
}

#[test]
fn replacing_or_clearing_a_set_keeps_the_worlds_render_settings() {
    let world = MaterialWorld {
        rendering: MaterialRenderSettings {
            texture_filtering: ImageFilterMode::Linear,
            texture_side_cap: 6,
            mips: Some(Mips::Box),
            blended_order: BlendedOrder::Fixed,
            ..default()
        },
        ..default()
    };
    let mut app = settled_with(world, Some(materials()));
    let replacement = with_grass_image(plain_image(8, [10, 200, 10, 255]));
    for set in [Some(replacement), None] {
        let uses_set = set.is_some();
        set_materials(&mut app, set);
        settle(&mut app);
        let texture = drawn_texture(&mut app);
        if uses_set {
            assert_eq!(texture.width(), 4);
            assert_eq!(texture.texture_descriptor.mip_level_count, 3);
        }
        let linear = ImageFilterMode::Linear;
        assert_eq!(filters(&texture), (linear, linear));
        assert_eq!(
            app.world()
                .resource::<WorldMaterials<MaterialWorld>>()
                .blended_order(),
            BlendedOrder::Fixed
        );
    }
}

#[cfg(feature = "light_propagation")]
mod lit {
    use super::*;

    fn lit() -> MaterialWorld {
        MaterialWorld {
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
                .run_system_once(|voxel_world: VoxelWorld<MaterialWorld>| {
                    voxel_world.light_is_settled()
                })
                .unwrap()
        });
    }

    fn relights(app: &App) -> u64 {
        crate::light_bench::light_stats::<MaterialWorld>(app.world())
            .unwrap()
            .relights
    }

    fn settled_lit(materials: MaterialSet<u8>) -> App {
        let mut app = settled_with(lit(), Some(materials));
        settle_light(&mut app);
        clear_counts(&mut app);
        app
    }

    #[test]
    fn a_changed_colour_relights_nothing() {
        let mut app = settled_lit(materials());
        let before = relights(&app);
        let mut changed = materials();
        changed.insert(
            STONE,
            VoxelMaterial {
                color: LinearRgba::RED,
                ..default()
            },
        );
        set_materials(&mut app, Some(changed));
        run(&mut app);

        assert_eq!(relights(&app), before);
        assert_eq!(redone(&app), Redone::default());
    }

    #[test]
    fn a_changed_emission_relights_with_no_remesh() {
        let mut app = settled_lit(materials());
        let before = relights(&app);
        let mut lamp = materials();
        lamp.insert(
            ORE,
            VoxelMaterial {
                emission: 12.0,
                light_color: LinearRgba::rgb(1.0, 0.5, 0.2),
                ..default()
            },
        );
        set_materials(&mut app, Some(lamp));
        settle(&mut app);
        settle_light(&mut app);

        assert!(relights(&app) > before, "a new emission relit nothing");
        let lit_ore = app
            .world_mut()
            .run_system_once(|voxel_world: VoxelWorld<MaterialWorld>| {
                voxel_world.light_at(ORE_AT + IVec3::Y)
            })
            .unwrap();
        assert!(lit_ore.is_some_and(|levels| levels.voxel > 0.0));
        assert!(redone(&app).publishes.is_empty(), "an emission regenerated");
    }

    #[test]
    fn a_changed_light_filter_relights_with_no_remesh() {
        let mut app = settled_lit(materials());
        let before = relights(&app);
        let mut filtered = materials();
        filtered.insert(
            GLASS,
            VoxelMaterial {
                color: LinearRgba::new(0.5, 0.7, 1.0, 0.4),
                translucency: Some(Translucency::blended().with_light_filter(
                    LightFilter::dim(3.0).with_color(Color::srgb(1.0, 0.2, 0.2)),
                )),
                ..default()
            },
        );
        set_materials(&mut app, Some(filtered));
        settle(&mut app);
        settle_light(&mut app);

        assert!(relights(&app) > before, "a new light filter relit nothing");
        assert_eq!(redone(&app).remeshes(), Vec::<IVec3>::new());
        assert!(redone(&app).publishes.is_empty());
    }
}

#[test]
fn a_material_set_can_draw_while_the_config_texture_is_missing() {
    use super::{chunk_materials, MissingTextureWorld};
    let mut app = meshing_app();
    app.add_plugins(VoxelWorldPlugin::with_config(MissingTextureWorld))
        .add_systems(Startup, super::spawn_camera::<MissingTextureWorld>);
    app.update();
    let configured = app
        .world()
        .resource::<crate::voxel_material::LoadingTexture<MissingTextureWorld>>()
        .handle
        .clone();
    app.world_mut()
        .run_system_once(|mut vw: VoxelWorld<MissingTextureWorld>| {
            vw.set_materials(Some(materials()));
        })
        .unwrap();
    update_until(&mut app, "the set to draw a chunk", |app| {
        !chunk_materials::<MissingTextureWorld, DefaultVoxelMaterial>(app).is_empty()
    });
    let chunk =
        chunk_materials::<MissingTextureWorld, DefaultVoxelMaterial>(&mut app)[0].clone();
    let drawn = |app: &App| {
        app.world()
            .resource::<Assets<DefaultVoxelMaterial>>()
            .get(&chunk)
            .unwrap()
            .extension
            .voxels_texture
            .clone()
    };
    assert_ne!(drawn(&app), configured);
    app.world_mut()
        .run_system_once(|mut vw: VoxelWorld<MissingTextureWorld>| vw.set_materials(None))
        .unwrap();
    update_until(&mut app, "the set to release its texture", |app| {
        drawn(app) == configured
    });
}
