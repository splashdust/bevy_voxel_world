//! Builds a material set with images generated in memory and updates it
//! every frame. The bricks cycle through colours without remeshing.
//!
//! - Space swaps the grass texture and rebuilds the texture array.
//! - G switches between opaque and blended glass and regenerates chunks.
//! - U adds a material for ore, which starts out in the magenta fallback
//!   colour. Only the chunk containing ore needs a new mesh.

use bevy::prelude::*;
use bevy_voxel_world::prelude::*;

const GRASS: u8 = 0;
const BRICK: u8 = 1;
const GLASS: u8 = 2;
const ORE: u8 = 3;

#[derive(Resource, Clone, Default)]
struct MaterialWorld;

impl VoxelWorldConfig for MaterialWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();
}

/// What the material set changes with, which the keys switch.
#[derive(Resource, Default)]
struct Choices {
    other_grass: bool,
    opaque_glass: bool,
    ore_named: bool,
}

fn main() {
    App::new()
        .add_plugins(DefaultPlugins)
        .add_plugins(VoxelWorldPlugin::with_config(MaterialWorld))
        .init_resource::<Choices>()
        .add_systems(Startup, (setup, create_voxel_scene))
        .add_systems(Update, (switch_choices, set_materials).chain())
        .run();
}

fn setup(mut commands: Commands) {
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(10.0, 10.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y),
        VoxelWorldCamera::<MaterialWorld>::default(),
    ));
    commands.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(4.0, 8.0, 2.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn(Text::new(
        "Space: swap the grass image\nG: glass opaque or blended\nU: name the ore",
    ));
}

fn create_voxel_scene(mut voxel_world: VoxelWorld<MaterialWorld>) {
    for x in -10..10 {
        for z in -10..10 {
            voxel_world.set_voxel(IVec3::new(x, -1, z), WorldVoxel::Solid(GRASS));
        }
    }
    for x in -3..0 {
        for y in 0..3 {
            voxel_world.set_voxel(IVec3::new(x, y, 0), WorldVoxel::Solid(BRICK));
        }
    }
    for z in 1..4 {
        for y in 0..2 {
            voxel_world.set_voxel(IVec3::new(1, y, z), WorldVoxel::Solid(GLASS));
        }
    }
    voxel_world.set_voxel(IVec3::new(3, 0, -2), WorldVoxel::Solid(ORE));
}

fn switch_choices(keys: Res<ButtonInput<KeyCode>>, mut choices: ResMut<Choices>) {
    if keys.just_pressed(KeyCode::Space) {
        choices.other_grass = !choices.other_grass;
    }
    if keys.just_pressed(KeyCode::KeyG) {
        choices.opaque_glass = !choices.opaque_glass;
    }
    if keys.just_pressed(KeyCode::KeyU) {
        choices.ore_named = !choices.ore_named;
    }
}

/// A square image of `side` pixels, each the colour `pixel` returns for its
/// column and row.
fn image(side: u32, pixel: impl Fn(u32, u32) -> [u8; 4]) -> MaterialImage {
    let texels: Vec<u8> = (0..side * side)
        .flat_map(|at| pixel(at % side, at / side))
        .collect();
    MaterialImage::from_rgba8(side, side, texels).unwrap()
}

/// The world compares this set with the previous one and applies only the
/// changes.
fn set_materials(
    time: Res<Time>,
    choices: Res<Choices>,
    mut voxel_world: VoxelWorld<MaterialWorld>,
) {
    let mut materials = MaterialSet::new(FallbackMaterial {
        color: LinearRgba::new(1.0, 0.0, 1.0, 1.0),
        ..default()
    });

    let grass = match choices.other_grass {
        false => image(16, |x, y| {
            let shade = if (x + y) % 3 == 0 { 140 } else { 110 };
            [40, shade, 30, 255]
        }),
        true => image(8, |x, y| {
            if (x / 2 + y / 2) % 2 == 0 {
                [200, 190, 80, 255]
            } else {
                [120, 160, 60, 255]
            }
        }),
    };
    let dirt = image(16, |x, y| {
        let shade = if (x * 7 + y * 3) % 5 == 0 { 90 } else { 120 };
        [shade, shade * 3 / 4, shade / 2, 255]
    });
    let grass = materials.add_image(grass);
    let dirt = materials.add_image(dirt);
    materials.insert(
        GRASS,
        VoxelMaterial {
            texture: FaceImages {
                top: Some(grass),
                sides: Some(dirt),
                bottom: Some(dirt),
            },
            ..default()
        },
    );

    // The brick material tints a greyscale image.
    let brick = image(16, |x, y| {
        let mortar = y % 8 == 0 || (x + if y / 8 % 2 == 0 { 0 } else { 8 }) % 16 == 0;
        let grey = if mortar { 220 } else { 150 };
        [grey, grey, grey, 255]
    });
    let brick = materials.add_image(brick);
    let hue = (time.elapsed_secs() * 40.0) % 360.0;
    materials.insert(
        BRICK,
        VoxelMaterial {
            texture: FaceImages::all(brick),
            color: Color::hsl(hue, 0.6, 0.6).to_linear(),
            ..default()
        },
    );

    // The glass has no image: it draws in its colour alone.
    materials.insert(
        GLASS,
        VoxelMaterial {
            color: LinearRgba::new(0.4, 0.7, 1.0, 0.35),
            translucency: (!choices.opaque_glass).then(Translucency::blended),
            ..default()
        },
    );

    if choices.ore_named {
        materials.insert(
            ORE,
            VoxelMaterial {
                color: LinearRgba::rgb(1.0, 0.8, 0.2),
                ..default()
            },
        );
    }

    voxel_world.set_materials(Some(materials));
}
