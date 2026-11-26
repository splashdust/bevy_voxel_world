//! Tests of the sky light colour of sub-grids: sky behind a red windscreen,
//! the product of the sky colours of the world and of a sub-grid, world
//! voxel light that enclosure tints, and the sky colour the tag map carries.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use bevy::prelude::*;

use super::enclosure::{grid_light, open_sky, settle_light};
use super::sub_grid_filters::{
    cabin_with_windscreen, spawn_voxels, under_windscreen, PURE_RED_GLASS,
};
use super::sub_grid_tags::tags;
use crate::light::route::HAS_SLOT;
use crate::light::LightSettings;
use crate::prelude::*;
use crate::test::light::edits::settle;
use crate::test::light::filters::{translucent, DIM_GLASS, GLASS, RED_GLASS};
use crate::test::light::voxel_light::{app, light_at, LampWorld, LAMP};

/// The sky reach of these scenes.
const SKY_REACH: u8 = 14;

/// The translucent materials of these scenes: those of the filter tests,
/// and glass that passes only red.
fn materials() -> Vec<(u8, Translucency)> {
    let mut materials = translucent();
    materials.push((
        PURE_RED_GLASS,
        Translucency::blended().with_light_filter(
            LightFilter::dim(0.0).with_color(Color::linear_rgb(1.0, 0.0, 0.0)),
        ),
    ));
    materials
}

/// A world of open sky declaring [`materials`].
fn glass_sky() -> LampWorld {
    LampWorld {
        translucent: materials(),
        ..open_sky(SKY_REACH)
    }
}

#[test]
fn sky_behind_a_red_windscreen_is_red_at_full_strength() {
    let mut app = app(glass_sky());
    settle(&mut app, "the world to settle");
    let entity = spawn_voxels(
        &mut app,
        Transform::from_xyz(-5.0, 4.0, -5.0),
        cabin_with_windscreen(PURE_RED_GLASS),
    );
    settle_light(&mut app, "the cabin to settle");

    for light in grid_light(&mut app, entity, &under_windscreen()) {
        assert_eq!(light.sky, 15.0, "{light:?}");
        assert_eq!(
            light.sky_color,
            LinearRgba::rgb(1.0, 0.0, 0.0),
            "red sky: {light:?}"
        );
    }
}

/// Glass that tints light red and drops none of it.
const CLEAR_RED_GLASS: u8 = 11;

/// Glass that tints light blue and drops none of it, as a cathedral window
/// might.
const CLEAR_BLUE_GLASS: u8 = 12;

/// The height of the blue roof of [`under_blue_roof`].
const ROOF: i32 = 24;

/// A world of open sky under a roof of [`CLEAR_BLUE_GLASS`] at [`ROOF`]
/// over x and z from -16 to 15, declaring [`materials`] and the two clear
/// colours of glass.
fn under_blue_roof() -> LampWorld {
    let mut translucent = materials();
    for (material, color) in [
        (CLEAR_RED_GLASS, Color::linear_rgb(1.0, 0.4, 0.4)),
        (CLEAR_BLUE_GLASS, Color::linear_rgb(0.4, 0.4, 1.0)),
    ] {
        translucent.push((
            material,
            Translucency::blended()
                .with_light_filter(LightFilter::dim(0.0).with_color(color)),
        ));
    }
    LampWorld {
        translucent,
        scene: Arc::new(|p: IVec3| {
            let over = (-16..16).contains(&p.x) && (-16..16).contains(&p.z);
            if over && p.y == ROOF {
                WorldVoxel::Solid(CLEAR_BLUE_GLASS)
            } else {
                WorldVoxel::Air
            }
        }),
        ..glass_sky()
    }
}

/// Where the cabins of these scenes stand in the world.
fn cabin_at() -> Transform {
    Transform::from_xyz(-5.0, 4.0, -5.0)
}

#[test]
fn grid_light_at_reports_the_product_of_the_sky_colours_of_the_world_and_the_sub_grid() {
    let mut app = app(under_blue_roof());
    settle(&mut app, "the world to settle");
    let entity =
        spawn_voxels(&mut app, cabin_at(), cabin_with_windscreen(CLEAR_RED_GLASS));
    settle_light(&mut app, "the cabin to settle");
    let grid = app
        .world()
        .get::<SubGrid<LampWorld>>(entity)
        .unwrap()
        .grid();

    for position in under_windscreen() {
        let shown = grid_light(&mut app, entity, &[position])[0];
        let world_voxel = (cabin_at().translation + position.as_vec3() + 0.5)
            .floor()
            .as_ivec3();
        let world = light_at(&mut app, world_voxel).unwrap();
        let own = app
            .world()
            .resource::<LightSettings<LampWorld>>()
            .own_light_at(grid, position)
            .unwrap();
        // Each light alone is tinted: the world blue, the sub-grid red.
        assert_eq!(world.sky_color.blue, 1.0, "{world:?}");
        assert!(world.sky_color.red < 1.0, "{world:?}");
        assert_eq!(own.sky_color.red, 1.0, "{own:?}");
        assert!(own.sky_color.blue < 1.0, "{own:?}");
        let product = LinearRgba::rgb(
            world.sky_color.red * own.sky_color.red,
            world.sky_color.green * own.sky_color.green,
            world.sky_color.blue * own.sky_color.blue,
        );
        assert_eq!(shown.sky_color, product, "at {position}");
        assert_eq!(shown.sky, world.sky.min(own.sky));
    }
}

#[test]
fn a_world_torch_beside_a_red_windscreen_lights_the_cabin_red_where_enclosure_caps_it() {
    let torch = IVec3::new(0, 16, 0);
    for (windscreen, red) in [(PURE_RED_GLASS, true), (GLASS, false)] {
        let mut world = glass_sky();
        world.scene = Arc::new(move |p| match p == torch {
            true => WorldVoxel::Solid(LAMP),
            false => WorldVoxel::Air,
        });
        let mut app = app(world);
        settle(&mut app, "the world to settle");
        let entity =
            spawn_voxels(&mut app, cabin_at(), cabin_with_windscreen(windscreen));
        settle_light(&mut app, "the cabin to settle");

        for light in grid_light(&mut app, entity, &under_windscreen()) {
            assert!(light.voxel > 0.0, "the torch lights the cabin: {light:?}");
            let expected = match red {
                true => LinearRgba::rgb(1.0, 0.0, 0.0),
                false => LinearRgba::WHITE,
            };
            assert_eq!(light.voxel_color, expected, "under {windscreen}: {light:?}");
        }
    }
}

#[test]
fn a_world_lamp_behind_a_windscreen_passing_a_tenth_of_its_colour_reads_as_many_levels_darker_as_that_tenth(
) {
    const GREEN_LAMP: u8 = 13;
    const FAINT_RED_GLASS: u8 = 14;
    let torch = IVec3::new(0, 16, 0);
    let read = |windscreen: u8| {
        let mut world = glass_sky();
        world.translucent.push((
            FAINT_RED_GLASS,
            Translucency::blended().with_light_filter(
                LightFilter::dim(0.0).with_color(Color::linear_rgb(1.0, 0.1, 0.1)),
            ),
        ));
        world.emissive.push((
            GREEN_LAMP,
            Emission::level(15.0).with_color(LinearRgba::GREEN),
        ));
        world.scene = Arc::new(move |p| match p == torch {
            true => WorldVoxel::Solid(GREEN_LAMP),
            false => WorldVoxel::Air,
        });
        let mut app = app(world);
        settle(&mut app, "the world to settle");
        let entity =
            spawn_voxels(&mut app, cabin_at(), cabin_with_windscreen(windscreen));
        settle_light(&mut app, "the cabin to settle");
        grid_light(&mut app, entity, &under_windscreen())
    };
    let (clear, faint) = (read(GLASS), read(FAINT_RED_GLASS));
    for (clear, faint) in clear.iter().zip(&faint) {
        // The windscreen passes about a tenth of green light, as its sky
        // colour shows, which reads as many levels fewer as `log(0.1)` to
        // the base 0.7.
        let passed = faint.sky_color.green;
        assert!((0.09..0.12).contains(&passed), "{faint:?}");
        let drop = passed.log(0.7);
        let expected = (clear.voxel - drop).max(0.0);
        assert!(
            (faint.voxel - expected).abs() < 1e-4,
            "{} behind the faint red windscreen, {} behind clear glass",
            faint.voxel,
            clear.voxel
        );
    }
    assert!(
        faint.iter().any(|light| light.voxel > 0.0),
        "the lamp lights none of the cabin: {faint:?}"
    );
}

/// The tag bit of a chunk whose sky light colour isn't white.
const SKY_COLORED: u32 = 1 << 28;

#[test]
fn a_sub_grid_chunk_under_red_sky_holds_a_slot_and_sets_bit_28_and_one_under_white_sky_sets_none(
) {
    for (windscreen, colored) in [(PURE_RED_GLASS, true), (DIM_GLASS, false)] {
        // The second world declares only colourless filters.
        let world = match colored {
            true => glass_sky(),
            false => LampWorld {
                translucent: translucent()
                    .into_iter()
                    .filter(|(material, _)| *material != RED_GLASS)
                    .collect(),
                ..open_sky(SKY_REACH)
            },
        };
        let mut app = app(world);
        settle(&mut app, "the world to settle");
        let entity =
            spawn_voxels(&mut app, cabin_at(), cabin_with_windscreen(windscreen));
        settle_light(&mut app, "the cabin to settle");

        let tag = tags(&mut app)
            .into_iter()
            .find(|(grid, at, _)| *grid == Some(entity) && *at == IVec3::ZERO)
            .map(|(_, _, tag)| tag)
            .expect("the cabin chunk shows its mesh");
        let light = grid_light(&mut app, entity, &under_windscreen());
        if colored {
            assert_eq!(
                tag & (HAS_SLOT | SKY_COLORED),
                HAS_SLOT | SKY_COLORED,
                "{tag:#x}"
            );
        } else {
            assert_eq!(tag & SKY_COLORED, 0, "{tag:#x}");
            assert!(light
                .iter()
                .all(|light| light.sky_color == LinearRgba::WHITE));
            let runs = app
                .world()
                .resource::<LightSettings<LampWorld>>()
                .task
                .counters
                .sky_component_runs
                .load(Ordering::Relaxed);
            assert_eq!(runs, 0, "white sky light runs once");
        }
    }
}
