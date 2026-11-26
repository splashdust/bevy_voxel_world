//! Light as it runs on WASM
//!
//! This module turns on the WASM mode of light in a native app. In that mode,
//! relights run on the main thread within the `wasm_relight_budget` of the
//! world each frame, and at most one sky probe starts a frame.
//!
//! Each check of relights runs in three worlds:
//!
//! - A white world.
//! - A world lit by emissive voxels of several light colours. A solve there
//!   runs the kernel once for each light colour, so its relights cost more.
//! - A world of glass in three colours under the sky. A solve whose light box
//!   holds a coloured light filter runs sky light three times, once for each
//!   of red, green and blue, so its relights cost more too.

use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

use bevy::prelude::*;

use super::edits::{
    assert_matches, dig, edited, framed_update, place, reference, set_voxels, settle,
    world,
};
use super::mixing::{assert_on_the_reference, Scene, BLUE_LAMP, GREEN_LAMP, RED_LAMP};
use super::reference::Reference;
use super::sky_colors::{
    assert_matches as assert_sky_matches, reference_filter, translucent, BLUE_GLASS,
    GREEN_GLASS, RED_GLASS,
};
use super::sky_light::{settled_but, sky_light};
use super::voxel_light::{app, LampWorld, STONE};
use crate::light::LightSettings;
use crate::prelude::*;

/// An app of `world` whose light runs as on WASM.
fn main_thread_app(world: LampWorld) -> App {
    let mut app = app(world);
    app.world_mut()
        .resource_mut::<LightSettings<LampWorld>>()
        .main_thread = true;
    app
}

fn counter(app: &App, read: impl Fn(&crate::light::solver::LightCounters) -> u64) -> u64 {
    read(
        app.world()
            .resource::<LightSettings<LampWorld>>()
            .counters(),
    )
}

#[test]
fn a_single_voxel_edits_light_lands_within_2_frames() {
    let mut app = main_thread_app(world());
    settle(&mut app, "the world to stream in");
    for _ in 0..5 {
        framed_update(&mut app);
    }
    let edit = [place(IVec3::new(9, 4, 8))];
    set_voxels(&mut app, &edit);
    // Frame 0, which commits the edit.
    app.update();
    let mut frames = 0;
    while !settled_but(&mut app, None) {
        frames += 1;
        assert!(
            frames <= 2,
            "the light of the edit hasn't landed by frame 2"
        );
        framed_update(&mut app);
    }
    assert_matches(
        &mut app,
        &[IVec3::ZERO],
        &reference(&[IVec3::ZERO], edited(&edit)),
        "after the edit",
    );
}

#[test]
fn a_big_edit_relights_within_the_budget_each_frame_give_or_take_one_relight() {
    let budget = Duration::from_micros(500);
    let mut app = main_thread_app(LampWorld {
        light: Some(LightPropagation {
            wasm_relight_budget: budget,
            ..sky_light(Sky::default(), 30)
        }),
        ..world()
    });
    settle(&mut app, "the world to stream in");
    let relights = counter(&app, |c| c.relights.load(Ordering::Relaxed));

    // Through the cavern's floor where 8 chunks meet, so the edit relights
    // each of them.
    let centre = IVec3::new(32, 2, 32);
    let bomb: Vec<(IVec3, WorldVoxel)> = (-8..=8)
        .flat_map(|z| {
            (-8..=8).flat_map(move |y| (-8..=8).map(move |x| IVec3::new(x, y, z)))
        })
        .filter(|offset| offset.length_squared() <= 64)
        .map(|offset| dig(centre + offset))
        .collect();
    set_voxels(&mut app, &bomb);
    app.update();
    let mut frames = 1;
    while !settled_but(&mut app, None) {
        frames += 1;
        assert!(frames < 1000, "the light of the bomb never settled");
        app.update();
    }

    let started = counter(&app, |c| c.relights.load(Ordering::Relaxed)) - relights;
    let max_frame = counter(&app, |c| c.max_relight_frame_nanos.load(Ordering::Relaxed));
    let longest = counter(&app, |c| c.max_relight_nanos.load(Ordering::Relaxed));
    assert!(started > 1, "the bomb started {started} relights");
    assert!(longest > 0, "no relight ran on the main thread");
    assert!(
        max_frame <= budget.as_nanos() as u64 + longest,
        "relights took {max_frame} ns in a frame, over the budget of {budget:?} \
         and one relight of at most {longest} ns"
    );
    assert_matches(
        &mut app,
        &[IVec3::ZERO],
        &reference(&[IVec3::ZERO], edited(&bomb)),
        "after the bomb",
    );
}

/// Returns stone below y = 0, with a red, a green and a blue lamp on it. Each
/// lamp stands 10 voxels from the origin, where 8 chunks meet.
fn three_colours_on_stone() -> Scene {
    Scene {
        lamps: vec![
            (IVec3::new(-10, 0, 0), RED_LAMP),
            (IVec3::new(10, 0, 0), GREEN_LAMP),
            (IVec3::new(0, 0, -10), BLUE_LAMP),
        ],
        wall: |position| position.y < 0,
        edits: Vec::new(),
    }
}

const COLOURED_REACH: (u8, LightShape, LightPrecision) =
    (14, LightShape::Round, LightPrecision::Steps16);

/// Returns an app of `scene` whose light runs as on WASM, with `budget` as its
/// relight budget for each frame.
fn coloured_main_thread_app(scene: &Scene, budget: Duration) -> App {
    let (reach, shape, precision) = COLOURED_REACH;
    let mut world = LampWorld {
        spawning_distance: 3,
        ..scene.world(reach, shape, precision)
    };
    world.light = world.light.map(|light| LightPropagation {
        wasm_relight_budget: budget,
        ..light
    });
    main_thread_app(world)
}

#[test]
fn a_single_voxel_edits_coloured_light_lands_within_2_frames() {
    let scene = three_colours_on_stone();
    let mut app = coloured_main_thread_app(&scene, Duration::from_millis(4));
    settle(&mut app, "the world to stream in");
    for _ in 0..5 {
        framed_update(&mut app);
    }
    // Place a block on the stone where the light of the green lamp meets the
    // light of the blue lamp.
    let edit = [(IVec3::new(5, 0, 0), WorldVoxel::Solid(STONE))];
    set_voxels(&mut app, &edit);
    app.update();
    let mut frames = 0;
    while !settled_but(&mut app, None) {
        frames += 1;
        assert!(
            frames <= 2,
            "the light of the edit hasn't landed by frame 2"
        );
        framed_update(&mut app);
    }
    let (reach, shape, precision) = COLOURED_REACH;
    assert_on_the_reference(&mut app, &scene.edited(&edit), reach, shape, precision);
}

#[test]
fn a_big_edit_in_coloured_light_relights_within_the_budget_each_frame_give_or_take_one_relight(
) {
    let budget = Duration::from_micros(500);
    let scene = three_colours_on_stone();
    let mut app = coloured_main_thread_app(&scene, budget);
    settle(&mut app, "the world to stream in");
    let relights = counter(&app, |c| c.relights.load(Ordering::Relaxed));

    // Dig a ball out of the stone where 8 chunks meet, between the lamps. The
    // edit then relights each of those chunks in each light colour.
    let centre = IVec3::ZERO;
    let bomb: Vec<(IVec3, WorldVoxel)> = (-8..=8)
        .flat_map(|z| {
            (-8..=8).flat_map(move |y| (-8..=8).map(move |x| IVec3::new(x, y, z)))
        })
        .filter(|offset| offset.length_squared() <= 64)
        .map(|offset| dig(centre + offset))
        .collect();
    set_voxels(&mut app, &bomb);
    app.update();
    let mut frames = 1;
    while !settled_but(&mut app, None) {
        frames += 1;
        assert!(frames < 1000, "the light of the bomb never settled");
        app.update();
    }

    let started = counter(&app, |c| c.relights.load(Ordering::Relaxed)) - relights;
    let max_frame = counter(&app, |c| c.max_relight_frame_nanos.load(Ordering::Relaxed));
    let longest = counter(&app, |c| c.max_relight_nanos.load(Ordering::Relaxed));
    assert!(started > 1, "the bomb started {started} relights");
    assert!(longest > 0, "no relight ran on the main thread");
    assert!(
        max_frame <= budget.as_nanos() as u64 + longest,
        "relights took {max_frame} ns in a frame, over the budget of {budget:?} \
         and one relight of at most {longest} ns"
    );
    let (reach, shape, precision) = COLOURED_REACH;
    assert_on_the_reference(&mut app, &scene.edited(&bomb), reach, shape, precision);
}

/// Returns stone below y = 4, then air, under a roof of coloured glass from
/// y = 12 up to y = 16. The roof is in stripes 4 voxels wide along x of red,
/// green and blue glass.
fn coloured_glass(p: IVec3) -> WorldVoxel {
    let glass = [RED_GLASS, GREEN_GLASS, BLUE_GLASS];
    if p.y < 4 {
        WorldVoxel::Solid(STONE)
    } else if p.y < 12 {
        WorldVoxel::Air
    } else if p.y < 16 {
        WorldVoxel::Solid(glass[p.x.div_euclid(4).rem_euclid(3) as usize])
    } else {
        WorldVoxel::Air
    }
}

/// The sky reach of the world of [`coloured_glass`].
const GLASS_REACH: u8 = 14;

/// Returns an app of [`coloured_glass`] whose light runs as on WASM, with
/// `budget` as its relight budget for each frame.
fn glass_main_thread_app(budget: Duration) -> App {
    main_thread_app(LampWorld {
        scene: Arc::new(coloured_glass),
        light: Some(LightPropagation {
            wasm_relight_budget: budget,
            ..sky_light(Sky::default(), GLASS_REACH)
        }),
        translucent: translucent(),
        ..default()
    })
}

/// Fails unless the sky light of `app` matches the reference flood of
/// [`coloured_glass`] with `edits` set, around the origin.
fn assert_glass_on_the_reference(app: &mut App, edits: &[(IVec3, WorldVoxel)]) {
    let edits: HashMap<IVec3, WorldVoxel> = edits.iter().copied().collect();
    let margin = IVec3::splat(GLASS_REACH as i32 + 1);
    let reference = Reference::colored_sky_light_through(
        15,
        IVec3::splat(-32) - margin,
        IVec3::splat(64) + margin,
        GLASS_REACH as u32,
        LightShape::Round,
        &Sky::default(),
        |p| edits.get(&p).copied().unwrap_or_else(|| coloured_glass(p)),
        reference_filter,
    );
    let tinted =
        assert_sky_matches(app, &reference, LightPrecision::Steps16, "after the edit");
    assert!(tinted > 0, "no voxel holds sky light of a colour");
}

#[test]
fn a_single_voxel_edit_beside_coloured_glass_lands_within_2_frames() {
    let mut app = glass_main_thread_app(Duration::from_millis(4));
    settle(&mut app, "the world to stream in");
    for _ in 0..5 {
        framed_update(&mut app);
    }
    // Dig a voxel out of the top of a blue stripe, so less glass dims the
    // sky light below it.
    let edit = [dig(IVec3::new(9, 15, 9))];
    set_voxels(&mut app, &edit);
    app.update();
    let mut frames = 0;
    while !settled_but(&mut app, None) {
        frames += 1;
        assert!(
            frames <= 2,
            "the light of the edit hasn't landed by frame 2"
        );
        framed_update(&mut app);
    }
    assert_glass_on_the_reference(&mut app, &edit);
}

#[test]
fn a_big_edit_among_coloured_glass_relights_within_the_budget_each_frame_give_or_take_one_relight(
) {
    let budget = Duration::from_micros(500);
    let mut app = glass_main_thread_app(budget);
    settle(&mut app, "the world to stream in");
    let relights = counter(&app, |c| c.relights.load(Ordering::Relaxed));
    let sky_runs = counter(&app, |c| c.sky_component_runs.load(Ordering::Relaxed));

    // Dig a ball through the roof where 4 chunks meet, so each of them
    // relights its sky light in three runs.
    let centre = IVec3::new(0, 14, 0);
    let bomb: Vec<(IVec3, WorldVoxel)> = (-8..=8)
        .flat_map(|z| {
            (-8..=8).flat_map(move |y| (-8..=8).map(move |x| IVec3::new(x, y, z)))
        })
        .filter(|offset| offset.length_squared() <= 64)
        .map(|offset| dig(centre + offset))
        .collect();
    set_voxels(&mut app, &bomb);
    app.update();
    let mut frames = 1;
    while !settled_but(&mut app, None) {
        frames += 1;
        assert!(frames < 1000, "the light of the bomb never settled");
        app.update();
    }

    let started = counter(&app, |c| c.relights.load(Ordering::Relaxed)) - relights;
    let max_frame = counter(&app, |c| c.max_relight_frame_nanos.load(Ordering::Relaxed));
    let longest = counter(&app, |c| c.max_relight_nanos.load(Ordering::Relaxed));
    let three_runs =
        counter(&app, |c| c.sky_component_runs.load(Ordering::Relaxed)) - sky_runs;
    assert!(started > 1, "the bomb started {started} relights");
    assert!(three_runs > 0, "no relight ran sky light in three runs");
    assert!(longest > 0, "no relight ran on the main thread");
    assert!(
        max_frame <= budget.as_nanos() as u64 + longest,
        "relights took {max_frame} ns in a frame, over the budget of {budget:?} \
         and one relight of at most {longest} ns"
    );
    assert_glass_on_the_reference(&mut app, &bomb);
}

#[test]
fn at_most_one_sky_probe_starts_a_frame() {
    let mut app = main_thread_app(LampWorld {
        spawning_distance: 3,
        ..world()
    });
    let mut probes = 0;
    let mut frames = 0;
    while !settled_but(&mut app, None) {
        frames += 1;
        assert!(frames < 5000, "the world never settled");
        app.update();
        let now = counter(&app, |c| c.probes.load(Ordering::Relaxed));
        assert!(
            now - probes <= 1,
            "{} sky probes started in a frame",
            now - probes
        );
        probes = now;
    }
    assert!(probes > 1, "only {probes} sky probes ran");
}
