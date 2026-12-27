//! Draws a world from a set of material looks built in code, and changes the
//! set while the world runs.
//!
//! A set holds a look for each material: its images for the top, sides and
//! bottom of a voxel, a colour that multiplies them, its translucency and its
//! emission. Here the images are made in code, not loaded from files, and the
//! world takes a new set each frame:
//!
//! - the colour of the bricks turns through the hues every frame, with no
//!   remesh;
//! - Space swaps the grass between two images, which builds the array
//!   texture of the world again;
//! - G makes the glass opaque or blended, which regenerates the chunks;
//! - U gives ore, a material the set doesn't name at first, a look of its
//!   own, which remeshes only the chunk that holds it. Until then it draws in
//!   the look the set gives unnamed materials, a flat magenta.

use bevy::prelude::*;
use bevy_voxel_world::prelude::*;

const GRASS: u8 = 0;
const BRICK: u8 = 1;
const GLASS: u8 = 2;
const ORE: u8 = 3;

#[derive(Resource, Clone, Default)]
struct LooksWorld;

impl VoxelWorldConfig for LooksWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();
}

/// What the set of looks changes with, which the keys switch.
#[derive(Resource, Default)]
struct Choices {
    other_grass: bool,
    opaque_glass: bool,
    ore_named: bool,
}

fn main() {
    App::new()
        .add_plugins(DefaultPlugins)
        .add_plugins(VoxelWorldPlugin::with_config(LooksWorld))
        .init_resource::<Choices>()
        .add_systems(Startup, (setup, create_voxel_scene))
        .add_systems(Update, (switch_choices, set_looks).chain())
        .run();
}

fn setup(mut commands: Commands) {
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(10.0, 10.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y),
        VoxelWorldCamera::<LooksWorld>::default(),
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

fn create_voxel_scene(mut voxel_world: VoxelWorld<LooksWorld>) {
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
fn image(side: u32, pixel: impl Fn(u32, u32) -> [u8; 4]) -> LookImage {
    let texels: Vec<u8> = (0..side * side)
        .flat_map(|at| pixel(at % side, at / side))
        .collect();
    LookImage::from_rgba8(side, side, texels).unwrap()
}

/// Builds the whole set again each frame, as a game or an editor that keeps
/// its looks elsewhere would. The world compares it with the last one and
/// redoes only what changed.
fn set_looks(
    time: Res<Time>,
    choices: Res<Choices>,
    mut voxel_world: VoxelWorld<LooksWorld>,
) {
    let mut looks = MaterialLooks::new(UnnamedLook {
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
    let grass = looks.add_image(grass);
    let dirt = looks.add_image(dirt);
    looks.insert(
        GRASS,
        MaterialLook {
            texture: FaceImages {
                top: Some(grass),
                sides: Some(dirt),
                bottom: Some(dirt),
            },
            ..default()
        },
    );

    // Bricks are a greyscale image, coloured by the look.
    let brick = image(16, |x, y| {
        let mortar = y % 8 == 0 || (x + if y / 8 % 2 == 0 { 0 } else { 8 }) % 16 == 0;
        let grey = if mortar { 220 } else { 150 };
        [grey, grey, grey, 255]
    });
    let brick = looks.add_image(brick);
    let hue = (time.elapsed_secs() * 40.0) % 360.0;
    looks.insert(
        BRICK,
        MaterialLook {
            texture: FaceImages::all(brick),
            color: Color::hsl(hue, 0.6, 0.6).to_linear(),
            ..default()
        },
    );

    // The glass has no image: it draws in its colour alone.
    looks.insert(
        GLASS,
        MaterialLook {
            color: LinearRgba::new(0.4, 0.7, 1.0, 0.35),
            translucency: (!choices.opaque_glass).then(Translucency::blended),
            ..default()
        },
    );

    if choices.ore_named {
        looks.insert(
            ORE,
            MaterialLook {
                color: LinearRgba::rgb(1.0, 0.8, 0.2),
                ..default()
            },
        );
    }

    voxel_world.set_looks(Some(looks));
}
