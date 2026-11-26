//! Tests of what edits of translucent voxels and changes of light filters
//! relight: each settles on the reference flood, an edit relights only where
//! it can change light, and a change of a light filter at runtime relights
//! the world and refills what the sky record forgot.

use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use bevy::prelude::*;

use super::super::{chunk_materials, DefaultVoxelMaterial};
use super::edits::{framed_update, set_voxels, settle};
use super::filters::{
    assert_matches, drop_of, edits_between, hall, lamps_behind_glass, light_of,
    reference, reference_with, settled_sky, translucent, water_layer, Kind, SceneFn,
    DIM_GLASS, GLASS, OTHER_GLASS, RED_GLASS, WATER,
};
use super::sky_light::{settled, settled_but, sky_light};
use super::voxel_light::{app, light_at, Hold, LampWorld, STONE};
use crate::grid::GridKey;
use crate::light::solver::ChunkLight;
use crate::light::LightSettings;
use crate::prelude::*;
use crate::rendering::VoxelWorldMaterial;
use crate::test::update_until;
use bevy::render::render_resource::AsBindGroup;

/// A cube of dimming glass inside the lamp-lit box at z = 0 to 12 of
/// [`lamps_behind_glass`], beside its lamp.
fn glass_in_a_lit_room(p: IVec3) -> WorldVoxel {
    let cube = (6..9).contains(&p.x) && (12..15).contains(&p.y) && (2..5).contains(&p.z);
    if cube {
        WorldVoxel::Solid(DIM_GLASS)
    } else {
        lamps_behind_glass(p)
    }
}

/// [`hall`] with a cube of dimming glass in the sky light that comes in
/// through its window.
fn glass_in_a_lit_hall(p: IVec3) -> WorldVoxel {
    let cube =
        (19..22).contains(&p.x) && (6..9).contains(&p.y) && (10..13).contains(&p.z);
    if cube {
        WorldVoxel::Solid(DIM_GLASS)
    } else {
        hall(p)
    }
}

/// [`lamps_behind_glass`] with stone in place of its wall of dimming glass.
fn stone_for_dimming_glass(p: IVec3) -> WorldVoxel {
    match lamps_behind_glass(p) {
        WorldVoxel::Solid(DIM_GLASS) => WorldVoxel::Solid(STONE),
        voxel => voxel,
    }
}

/// [`lamps_behind_glass`] with dimming glass in place of its clear glass.
fn dimming_for_clear_glass(p: IVec3) -> WorldVoxel {
    match lamps_behind_glass(p) {
        WorldVoxel::Solid(GLASS) => WorldVoxel::Solid(DIM_GLASS),
        voxel => voxel,
    }
}

/// `scene` with [`OTHER_GLASS`] in place of its clear glass: a swap between
/// two materials of the same filter.
fn other_glass(voxel: WorldVoxel) -> WorldVoxel {
    match voxel {
        WorldVoxel::Solid(GLASS) => WorldVoxel::Solid(OTHER_GLASS),
        voxel => voxel,
    }
}

fn lamps_behind_other_glass(p: IVec3) -> WorldVoxel {
    other_glass(lamps_behind_glass(p))
}

fn hall_of_other_glass(p: IVec3) -> WorldVoxel {
    other_glass(hall(p))
}

/// Settles `before` lit by `kind` at `reach`, edits it into `after` and
/// back, and checks the light against the reference after each.
fn edit_and_undo(
    (before_name, before): (&'static str, SceneFn),
    (after_name, after): (&'static str, SceneFn),
    kind: Kind,
    reach: u8,
) {
    let precision = LightPrecision::Steps16;
    let mut app = settled(LampWorld {
        scene: Arc::new(before),
        light: Some(light_of(kind, reach, precision)),
        translucent: translucent(),
        ..default()
    });
    let when = |what: &str| format!("{what} {after_name} at reach {reach}");
    set_voxels(&mut app, &edits_between(before, after));
    settle(&mut app, "the edit to relight");
    let reference_after = reference(after_name, after, kind, reach, precision, true);
    assert_matches(&mut app, &reference_after, kind, precision, &when("into"));

    set_voxels(&mut app, &edits_between(after, before));
    settle(&mut app, "the undo to relight");
    let reference_before = reference(before_name, before, kind, reach, precision, true);
    assert_matches(
        &mut app,
        &reference_before,
        kind,
        precision,
        &when("back from"),
    );
}

#[test]
fn placing_glass_in_a_lit_room_and_digging_it_out_settles_on_the_reference() {
    for reach in [14, 30] {
        edit_and_undo(
            ("lamps", lamps_behind_glass),
            ("glass in a lit room", glass_in_a_lit_room),
            Kind::Voxel,
            reach,
        );
        edit_and_undo(
            ("hall", hall),
            ("glass in a lit hall", glass_in_a_lit_hall),
            Kind::Sky,
            reach,
        );
    }
}

#[test]
fn swapping_stone_for_glass_and_glass_for_glass_of_another_filter_settles_on_the_reference(
) {
    for reach in [14, 30] {
        edit_and_undo(
            ("stone for dimming glass", stone_for_dimming_glass),
            ("lamps", lamps_behind_glass),
            Kind::Voxel,
            reach,
        );
        edit_and_undo(
            ("lamps", lamps_behind_glass),
            ("dimming for clear glass", dimming_for_clear_glass),
            Kind::Voxel,
            reach,
        );
    }
}

/// The relights the world of `app` has started.
fn relights(app: &App) -> u64 {
    let settings = app.world().resource::<LightSettings<LampWorld>>();
    settings.counters().relights.load(Ordering::Relaxed)
}

#[test]
fn a_swap_between_materials_with_the_same_filter_starts_no_relight() {
    let precision = LightPrecision::Steps16;
    let fill = LightPropagation {
        sky_fill: Some(SkyFill::default()),
        ..sky_light(Sky::default(), 30)
    };
    let cases: [(&str, SceneFn, SceneFn, LightPropagation); 3] = [
        (
            "lamps",
            lamps_behind_glass,
            lamps_behind_other_glass,
            light_of(Kind::Voxel, 14, precision),
        ),
        (
            "hall",
            hall,
            hall_of_other_glass,
            light_of(Kind::Sky, 30, precision),
        ),
        ("hall with sky fill", hall, hall_of_other_glass, fill),
    ];
    for (name, before, after, light) in cases {
        let mut app = settled(LampWorld {
            scene: Arc::new(before),
            light: Some(light),
            translucent: translucent(),
            ..default()
        });
        let edits = edits_between(before, after);
        assert!(!edits.is_empty());
        let started = relights(&app);
        set_voxels(&mut app, &edits);
        settle(&mut app, "the swap to land");
        assert_eq!(relights(&app), started, "in {name}, the swap relit");
        set_voxels(&mut app, &edits_between(after, before));
        settle(&mut app, "the undo to land");
        assert_eq!(relights(&app), started, "in {name}, the undo relit");
    }
}

/// Returns the light that the world view holds for each chunk.
fn view_lights(app: &App) -> HashMap<GridKey, Arc<ChunkLight>> {
    let settings = app.world().resource::<LightSettings<LampWorld>>();
    let view = settings.view.read();
    view.chunks
        .iter()
        .map(|(key, chunk)| (*key, chunk.light.clone()))
        .collect()
}

/// Sets `voxel` at `at` in `app` and returns the last frame on which light
/// changed, frame 0 being the frame that commits the voxel, or `None` if
/// light never changed.
fn frames_to_last_change(app: &mut App, at: IVec3, voxel: WorldVoxel) -> Option<u32> {
    for _ in 0..5 {
        framed_update(app);
    }
    let mut lights = view_lights(app);
    let mut last = None;
    let mut note =
        |app: &App, frame: u32, lights: &mut HashMap<GridKey, Arc<ChunkLight>>| {
            let now = view_lights(app);
            let changed = now.iter().any(|(key, light)| {
                lights.get(key).is_none_or(|old| !old.same_light(light))
            });
            if changed {
                last = Some(frame);
            }
            *lights = now;
        };
    set_voxels(app, &[(at, voxel)]);
    app.update();
    note(app, 0, &mut lights);
    let mut frame = 0;
    while !settled_but(app, None) {
        frame += 1;
        assert!(frame <= 30, "light hasn't settled after setting {voxel:?}");
        framed_update(app);
        note(app, frame, &mut lights);
    }
    last
}

#[test]
fn an_edit_of_a_translucent_voxel_lands_within_2_frames_as_the_same_edit_of_stone_does() {
    // A voxel of lit air beside the lamp, and the voxel of the clear glass
    // wall in front of it.
    let places = [IVec3::new(6, 13, 6), IVec3::new(11, 13, 6)];
    for at in places {
        let mut app = settled(LampWorld {
            scene: Arc::new(lamps_behind_glass),
            light: Some(light_of(Kind::Voxel, 14, LightPrecision::Steps16)),
            translucent: translucent(),
            ..default()
        });
        let was = lamps_behind_glass(at);
        for voxel in [WorldVoxel::Solid(STONE), WorldVoxel::Solid(DIM_GLASS)] {
            for set in [voxel, was] {
                let frames = frames_to_last_change(&mut app, at, set);
                assert!(
                    frames.is_some_and(|frames| frames <= 2),
                    "setting {set:?} at {at} last changed light on frame {frames:?}"
                );
            }
        }
    }
}

/// [`drop_of`] with dimming glass dropping 5 levels for each voxel crossed.
fn darker_dimming_glass(material: u8) -> Option<f32> {
    match material {
        DIM_GLASS => Some(5.0),
        material => drop_of(material),
    }
}

/// [`drop_of`] with water dropping 0.4 levels for each voxel crossed.
fn darker_water(material: u8) -> Option<f32> {
    match material {
        WATER => Some(0.4),
        material => drop_of(material),
    }
}

/// Gives `material` of the world of `app` the light filter `filter`, as a
/// panel would.
fn set_filter(app: &mut App, material: u8, filter: LightFilter) {
    let mut world = app.world_mut().resource_mut::<LampWorld>();
    for (declared, translucency) in world.translucent.iter_mut() {
        if *declared == material {
            *translucency = translucency.with_light_filter(filter);
        }
    }
}

#[test]
fn a_change_of_a_light_filter_relights_and_settles_on_the_reference() {
    let precision = LightPrecision::Steps16;
    for reach in [14, 30] {
        let mut app = settled(LampWorld {
            scene: Arc::new(lamps_behind_glass),
            light: Some(light_of(Kind::Voxel, reach, precision)),
            translucent: translucent(),
            ..default()
        });
        set_filter(&mut app, DIM_GLASS, LightFilter::dim(5.0));
        settle(&mut app, "the filter change to relight");
        let darker = reference_with(
            "lamps behind darker glass",
            lamps_behind_glass,
            Kind::Voxel,
            reach,
            precision,
            darker_dimming_glass,
        );
        let when = format!("after the change at reach {reach}");
        assert_matches(&mut app, &darker, Kind::Voxel, precision, &when);

        set_filter(&mut app, DIM_GLASS, LightFilter::dim(2.0));
        settle(&mut app, "the change back to relight");
        let before = reference(
            "lamps",
            lamps_behind_glass,
            Kind::Voxel,
            reach,
            precision,
            true,
        );
        let when = format!("after the change back at reach {reach}");
        assert_matches(&mut app, &before, Kind::Voxel, precision, &when);
    }
}

/// The positions the sky record of `app` holds a light filter for.
fn recorded_with_filters(app: &App) -> Vec<IVec3> {
    let settings = app.world().resource::<LightSettings<LampWorld>>();
    let record = settings.record.lock().unwrap();
    record.positions_with_filters()
}

#[test]
fn a_change_of_a_light_filter_forgets_the_positions_of_the_sky_record_holding_one_which_refill(
) {
    let precision = LightPrecision::Steps16;
    let mut app = settled_sky(water_layer, 30);
    let water = recorded_with_filters(&app);
    assert!(!water.is_empty(), "the record holds no water to forget");

    set_filter(&mut app, WATER, LightFilter::dim(0.4));
    app.update();
    assert!(
        recorded_with_filters(&app).is_empty(),
        "the record still holds positions of water"
    );
    settle(&mut app, "the filter change to relight");
    let mut refilled = recorded_with_filters(&app);
    refilled.sort_by_key(|p| p.to_array());
    let mut water = water;
    water.sort_by_key(|p| p.to_array());
    assert_eq!(refilled, water, "the forgotten positions didn't refill");
    let darker = reference_with(
        "water layer of darker water",
        water_layer,
        Kind::Sky,
        30,
        precision,
        darker_water,
    );
    assert_matches(&mut app, &darker, Kind::Sky, precision, "after the change");
}

/// [`lamps_behind_glass`] with [`OTHER_GLASS`] in the top half of its wall
/// of clear glass, so two materials share the clear filter.
fn lamps_behind_two_glasses(p: IVec3) -> WorldVoxel {
    match lamps_behind_glass(p) {
        WorldVoxel::Solid(GLASS) if p.y >= 14 => WorldVoxel::Solid(OTHER_GLASS),
        voxel => voxel,
    }
}

/// [`drop_of`] with [`OTHER_GLASS`] dropping 3 levels for each voxel
/// crossed.
fn dimmed_other_glass(material: u8) -> Option<f32> {
    match material {
        OTHER_GLASS => Some(3.0),
        material => drop_of(material),
    }
}

#[test]
fn a_change_of_one_of_two_materials_of_one_filter_settles_on_the_reference() {
    let precision = LightPrecision::Steps16;
    for reach in [14, 30] {
        let mut app = settled(LampWorld {
            scene: Arc::new(lamps_behind_two_glasses),
            light: Some(light_of(Kind::Voxel, reach, precision)),
            translucent: translucent(),
            ..default()
        });
        set_filter(&mut app, OTHER_GLASS, LightFilter::dim(3.0));
        settle(&mut app, "the filter change to relight");
        let dimmed = reference_with(
            "two glasses, one dimmed",
            lamps_behind_two_glasses,
            Kind::Voxel,
            reach,
            precision,
            dimmed_other_glass,
        );
        let when = format!("after the change at reach {reach}");
        assert_matches(&mut app, &dimmed, Kind::Voxel, precision, &when);
    }
}

#[test]
fn a_chunk_task_running_through_a_change_of_a_light_filter_lands_on_the_reference() {
    let precision = LightPrecision::Steps16;
    let _holding = Hold::exclusive();
    // The chunk holding the wall of dimming glass.
    let hold = Hold::new(IVec3::new(0, 0, 0));
    let mut app = app(LampWorld {
        scene: Arc::new(lamps_behind_glass),
        light: Some(light_of(Kind::Voxel, 14, precision)),
        translucent: translucent(),
        hold: Some(hold.clone()),
        ..default()
    });
    update_until(&mut app, "all but the held chunk to settle", |app| {
        settled_but(app, Some(IVec3::ZERO))
    });
    set_filter(&mut app, DIM_GLASS, LightFilter::dim(5.0));
    app.update();
    hold.release();
    settle(&mut app, "the held chunk to land");
    let darker = reference_with(
        "lamps behind darker glass",
        lamps_behind_glass,
        Kind::Voxel,
        14,
        precision,
        darker_dimming_glass,
    );
    assert_matches(
        &mut app,
        &darker,
        Kind::Voxel,
        precision,
        "after the release",
    );
}

type LitMaterial = VoxelWorldMaterial<DefaultVoxelMaterial>;

/// Whether the world of `app` lights in colour, and its chunk materials
/// carry `LIGHT_COLOR` to match.
fn colored(app: &mut App) -> bool {
    let colored = app
        .world()
        .resource::<LightSettings<LampWorld>>()
        .task
        .emission
        .is_colored();
    let handles = chunk_materials::<LampWorld, LitMaterial>(app);
    assert!(!handles.is_empty());
    let materials = app.world().resource::<Assets<LitMaterial>>();
    for handle in handles {
        let material = materials.get(&handle).unwrap();
        assert_eq!(material.extension.bind_group_data().light_color, colored);
    }
    colored
}

#[test]
fn a_first_light_filter_with_a_colour_makes_the_world_coloured_and_its_loss_makes_it_white(
) {
    let colourless = translucent()
        .into_iter()
        .filter(|(material, _)| *material != RED_GLASS)
        .collect();
    let mut app = settled(LampWorld {
        scene: Arc::new(lamps_behind_glass),
        light: Some(light_of(Kind::Voxel, 14, LightPrecision::Steps16)),
        translucent: colourless,
        ..default()
    });
    assert!(!colored(&mut app));

    let red = LightFilter::default().with_color(Color::linear_rgb(1.0, 0.0, 0.0));
    set_filter(&mut app, GLASS, red);
    settle(&mut app, "the coloured glass to relight");
    assert!(colored(&mut app));
    let beyond = light_at(&mut app, IVec3::new(14, 13, 6)).expect("light");
    assert!(beyond.voxel > 0.0);
    assert!(beyond.voxel_color.green < 0.1, "{beyond:?}");

    set_filter(&mut app, GLASS, LightFilter::default());
    settle(&mut app, "the clear glass to relight");
    assert!(!colored(&mut app));
}
