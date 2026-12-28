//! Tests of light after the generator invalidates a range: light relights
//! around the range, stays unsettled while it does, and settles on the light
//! of a fresh world with the new voxels and the same voxel edits. Only the
//! chunks near a small range solve again, not the loaded world.

use std::sync::{Arc, Mutex};

use bevy::prelude::*;

use super::super::scripted_generator::ScriptedGenerator;
use super::super::LiveValue;
use super::edits::{
    assert_matches, cavern, place, reference, reference_under, set_voxels, settle, world,
};
use super::filters::SceneFn;
use super::sky_light::{light_is_settled, sky_light, spawned};
use super::voxel_light::{app, live_scene, Hold, LampWorld, Scene, STONE};
use crate::light_bench::light_stats;
use crate::prelude::*;

/// Where [`roofed_cavern`] lays its roof.
const ROOF: VoxelRange =
    VoxelRange::new(IVec3::new(-12, 50, -12), IVec3::new(44, 54, 44));

/// Returns the voxels of [`cavern`] under a roof of stone from y = 50 to 54,
/// high over its shaft and its roof hole, in chunk positions above the reach
/// of the padding of the chunk at the origin.
fn roofed_cavern(p: IVec3) -> WorldVoxel {
    if ROOF.contains(p) {
        WorldVoxel::Solid(STONE)
    } else {
        cavern(p)
    }
}

#[test]
fn light_follows_an_invalidated_range_and_settles_on_the_reference_of_the_new_voxels() {
    let scene = LiveValue::new(Arc::new(cavern) as Scene);
    let script = ScriptedGenerator::default();
    let mut app = app(LampWorld {
        scene: live_scene(&scene),
        scripted: Some(script.clone()),
        ..world()
    });
    settle(&mut app, "the world to stream in");
    let edit = place(IVec3::new(2, 10, 3));
    set_voxels(&mut app, &[edit]);
    settle(&mut app, "light to settle after the edit");

    scene.set(Arc::new(roofed_cavern));
    script.invalidate(ROOF);
    app.update();
    assert!(
        !light_is_settled(&mut app),
        "light settled in the frame of the invalidation"
    );
    settle(&mut app, "light to settle after the invalidation");
    let after = reference(&[IVec3::ZERO], |p| {
        if p == edit.0 {
            edit.1
        } else {
            roofed_cavern(p)
        }
    });
    assert_matches(&mut app, &[IVec3::ZERO], &after, "after the invalidation");
}

/// Where [`pillared_cavern`] stands its pillar: on the ground far from the
/// cavern, in the chunk position (3, 1, 0).
const PILLAR: VoxelRange =
    VoxelRange::new(IVec3::new(100, 40, 4), IVec3::new(102, 44, 6));

/// Returns the voxels of [`cavern`] with a small pillar of stone on the ground
/// at [`PILLAR`].
fn pillared_cavern(p: IVec3) -> WorldVoxel {
    if PILLAR.contains(p) {
        WorldVoxel::Solid(STONE)
    } else {
        cavern(p)
    }
}

/// How many solves the light of `app` has run, chunk tasks and relights
/// alike.
fn solves(app: &App) -> u64 {
    light_stats::<LampWorld>(app.world()).unwrap().solves
}

#[test]
fn a_small_range_solves_again_only_the_chunks_near_it_not_the_loaded_world() {
    let scene = LiveValue::new(Arc::new(cavern) as Scene);
    let script = ScriptedGenerator::default();
    let mut app = app(LampWorld {
        scene: live_scene(&scene),
        scripted: Some(script.clone()),
        spawning_distance: 4,
        ..world()
    });
    settle(&mut app, "the world to stream in");
    let loaded = spawned(&mut app).len();
    let before = solves(&app);

    scene.set(Arc::new(pillared_cavern));
    script.invalidate(PILLAR);
    settle(&mut app, "light to settle after the invalidation");
    let solved = solves(&app) - before;
    assert!(loaded > 150, "only {loaded} chunks loaded");
    assert!(solved <= 27, "{solved} solves of {loaded} loaded chunks");
}

/// A world whose generator gives the scene a test swaps in, reporting each
/// swap as an invalidation of the range where the scenes differ.
struct Swapping {
    scene: LiveValue<Scene>,
    script: ScriptedGenerator,
}

impl Swapping {
    fn new(first: SceneFn) -> Self {
        Self {
            scene: LiveValue::new(Arc::new(first) as Scene),
            script: ScriptedGenerator::default(),
        }
    }

    /// `world`, with its voxels from the scene this swaps.
    fn world(&self, world: LampWorld) -> LampWorld {
        LampWorld {
            scene: live_scene(&self.scene),
            scripted: Some(self.script.clone()),
            ..world
        }
    }

    /// Gives `to` in place of `from`, and invalidates the range around
    /// every voxel where they differ.
    fn swap(&self, from: SceneFn, to: SceneFn) {
        self.swap_in(to, range_between(from, to));
    }

    /// Gives `to`, and invalidates `range`.
    fn swap_in(&self, to: SceneFn, range: VoxelRange) {
        self.scene.set(Arc::new(to));
        self.script.invalidate(range);
    }
}

/// The smallest range holding every voxel where `from` and `to` differ,
/// within three chunks of the origin, worked out once per pair.
fn range_between(from: SceneFn, to: SceneFn) -> VoxelRange {
    static RANGES: Mutex<Vec<((usize, usize), VoxelRange)>> = Mutex::new(Vec::new());
    let key = (from as usize, to as usize);
    if let Some((_, range)) = RANGES.lock().unwrap().iter().find(|(k, _)| *k == key) {
        return *range;
    }
    let (mut min, mut max) = (IVec3::MAX, IVec3::MIN);
    for z in -96..128 {
        for y in -96..128 {
            for x in -96..128 {
                let p = IVec3::new(x, y, z);
                if from(p) != to(p) {
                    (min, max) = (min.min(p), max.max(p));
                }
            }
        }
    }
    assert!(min.cmple(max).all(), "the scenes are the same");
    let range = VoxelRange::new(min, max + IVec3::ONE);
    RANGES.lock().unwrap().push((key, range));
    range
}

#[test]
fn a_small_range_settles_on_the_reference() {
    let swapping = Swapping::new(cavern);
    let mut app = app(swapping.world(world()));
    settle(&mut app, "the world to stream in");
    // A stone cap over the shaft, inside the origin chunk.
    swapping.swap(cavern, capped_shaft);
    settle(&mut app, "light to settle with the shaft capped");
    assert_matches(
        &mut app,
        &[IVec3::ZERO],
        &reference(&[IVec3::ZERO], capped_shaft),
        "with the shaft capped",
    );
    swapping.swap(capped_shaft, cavern);
    settle(&mut app, "light to settle with the shaft open");
    assert_matches(
        &mut app,
        &[IVec3::ZERO],
        &reference(&[IVec3::ZERO], cavern),
        "with the shaft open again",
    );
}

/// [`cavern`] with its shaft capped by stone at y = 20 to 22.
fn capped_shaft(p: IVec3) -> WorldVoxel {
    if p.x == 8 && p.z == 8 && (20..22).contains(&p.y) {
        WorldVoxel::Solid(STONE)
    } else {
        cavern(p)
    }
}

#[test]
fn a_range_every_frame_for_many_frames_settles_on_the_reference() {
    let swapping = Swapping::new(cavern);
    let mut app = app(swapping.world(world()));
    settle(&mut app, "the world to stream in");
    // The roof over the cavern and the cap on its shaft come and go, one or
    // both changing every frame.
    let cycle: [SceneFn; 4] = [roofed_cavern, roofed_and_capped, capped_shaft, cavern];
    let mut shown: SceneFn = cavern;
    for frame in 0..40 {
        let next = cycle[frame % cycle.len()];
        swapping.swap(shown, next);
        shown = next;
        app.update();
    }
    settle(&mut app, "light to settle once the ranges stop");
    assert_matches(
        &mut app,
        &[IVec3::ZERO],
        &reference(&[IVec3::ZERO], shown),
        "after a range every frame",
    );
}

/// [`roofed_cavern`] with the shaft of [`capped_shaft`] capped.
fn roofed_and_capped(p: IVec3) -> WorldVoxel {
    if ROOF.contains(p) {
        WorldVoxel::Solid(STONE)
    } else {
        capped_shaft(p)
    }
}

#[test]
fn under_a_sky_ceiling_and_a_sky_clearance_a_range_settles_on_the_reference() {
    for sky in [Sky::Ceiling { y: 100 }, Sky::Clearance { chunks: 1 }] {
        let swapping = Swapping::new(cavern);
        let mut app = app(swapping.world(LampWorld {
            light: Some(sky_light(sky.clone(), 30)),
            ..world()
        }));
        settle(&mut app, "the world to stream in");
        for (from, to) in [
            (cavern as SceneFn, roofed_cavern as SceneFn),
            (roofed_cavern, cavern),
        ] {
            swapping.swap(from, to);
            settle(&mut app, "light to settle after the range");
            assert_matches(
                &mut app,
                &[IVec3::ZERO],
                &reference_under(&sky, &[IVec3::ZERO], to),
                &format!("under {sky:?}"),
            );
        }
    }
}

#[test]
fn a_voxel_edit_beside_a_range_whose_chunks_regenerate_settles_on_the_reference() {
    let _holding = Hold::exclusive();
    // Holds back the chunk task of the chunk above the origin, once armed.
    let hold = Hold::new(IVec3::Y);
    hold.release();
    let swapping = Swapping::new(cavern);
    let mut app = app(swapping.world(LampWorld {
        hold: Some(hold.clone()),
        ..world()
    }));
    settle(&mut app, "the world to stream in");

    hold.released
        .store(false, std::sync::atomic::Ordering::Release);
    swapping.swap(cavern, roofed_cavern);
    for _ in 0..3 {
        app.update();
    }
    // A stone in the shaft, in the chunk below the one regenerating.
    let edit = place(IVec3::new(8, 30, 8));
    set_voxels(&mut app, &[edit]);
    for _ in 0..3 {
        app.update();
    }
    hold.release();
    settle(&mut app, "light to settle after the edit and the range");
    let after = reference(&[IVec3::ZERO], |p| {
        if p == edit.0 {
            edit.1
        } else {
            roofed_cavern(p)
        }
    });
    assert_matches(&mut app, &[IVec3::ZERO], &after, "after the edit");
}

mod filters {
    use bevy::prelude::*;

    use super::super::colored_filters as colored;
    use super::super::edits::settle;
    use super::super::filters::{
        assert_matches, bare_trunk, hall, lamps_behind_an_opening, lamps_behind_glass,
        light_of, low_canopy, reference, tall_canopy, translucent, walled_hall, Kind,
        SceneFn,
    };
    use super::super::voxel_light::{app, LampWorld};
    use super::Swapping;
    use crate::prelude::*;

    #[test]
    fn ranges_through_light_filters_settle_on_the_reference() {
        let precision = LightPrecision::Steps16;
        let cases: [(&'static str, Kind, SceneFn, &'static str, SceneFn); 4] = [
            ("walled hall", Kind::Sky, walled_hall, "hall", hall),
            (
                "lamps behind an opening",
                Kind::Voxel,
                lamps_behind_an_opening,
                "lamps",
                lamps_behind_glass,
            ),
            (
                "bare trunk",
                Kind::Sky,
                bare_trunk,
                "low canopy",
                low_canopy,
            ),
            (
                "low canopy",
                Kind::Sky,
                low_canopy,
                "tall canopy",
                tall_canopy,
            ),
        ];
        for (from_name, kind, from, to_name, to) in cases {
            let swapping = Swapping::new(from);
            let mut app = app(swapping.world(LampWorld {
                light: Some(light_of(kind, 30, precision)),
                translucent: translucent(),
                ..default()
            }));
            settle(&mut app, "the world to stream in");
            for (name, from, to) in [(to_name, from, to), (from_name, to, from)] {
                swapping.swap(from, to);
                settle(&mut app, "light to settle after the range");
                let reference = reference(name, to, kind, 30, precision, true);
                assert_matches(&mut app, &reference, kind, precision, name);
            }
        }
    }

    #[test]
    fn ranges_through_coloured_filters_with_coloured_lamps_settle_on_the_reference() {
        let precision = LightPrecision::Steps16;
        let (from, to): (SceneFn, SceneFn) = (
            colored::lamps_behind_two_panes,
            colored::lamps_behind_red_glass,
        );
        let swapping = Swapping::new(from);
        let mut app = app(swapping.world(colored::world(from, 14, precision)));
        settle(&mut app, "the world to stream in");
        for (name, from, to) in [("red glass", from, to), ("two panes", to, from)] {
            swapping.swap(from, to);
            settle(&mut app, "light to settle after the range");
            let reference = colored::reference(name, to, 14, precision);
            colored::assert_matches(&mut app, &reference, precision, name);
        }
    }
}

mod sky_fill {
    use bevy::prelude::*;

    use super::super::edits::settle;
    use super::super::filters::SceneFn;
    use super::super::sky_fill::{
        assert_matches_reference, filled_with, high_island_world, high_narrow_island,
        openness, paths,
    };
    use super::super::voxel_light::{app, STONE};
    use super::Swapping;
    use crate::prelude::*;

    /// [`high_narrow_island`] with a roof 64 voxels wide, 16 voxels over the
    /// ground.
    fn roofed(p: IVec3) -> WorldVoxel {
        if p.y == 16 && (-24..40).contains(&p.x) && (-24..40).contains(&p.z) {
            WorldVoxel::Solid(STONE)
        } else {
            high_narrow_island(p)
        }
    }

    #[test]
    fn a_range_settles_on_the_reference_under_paths_and_sky_openness() {
        for fill in [paths(), openness()] {
            let swapping = Swapping::new(high_narrow_island);
            let mut app = app(swapping.world(high_island_world(&fill)));
            settle(&mut app, "the world to stream in");
            let scenes: [(SceneFn, SceneFn); 2] =
                [(high_narrow_island, roofed), (roofed, high_narrow_island)];
            for (from, to) in scenes {
                swapping.swap(from, to);
                settle(&mut app, "light to settle after the range");
                assert_matches_reference(
                    &mut app,
                    &[IVec3::ZERO, IVec3::X],
                    to,
                    &filled_with(&fill),
                    &format!("under {fill:?}"),
                );
            }
        }
    }
}

mod hinted_air {
    use std::sync::Arc;

    use bevy::prelude::*;

    use super::super::super::LiveValue;
    use super::super::edits::settle;
    use super::super::hinted_air::{
        assert_light_matches, island, island_reference, AROUND_ISLAND,
    };
    use super::super::reference::Reference;
    use super::super::sky_light::sky_light;
    use super::super::voxel_light::{app, Hints, LampWorld, STONE};
    use super::Swapping;
    use crate::prelude::*;

    /// Stone below y = 0 and air above.
    fn ground(p: IVec3) -> WorldVoxel {
        if p.y < 0 {
            WorldVoxel::Solid(STONE)
        } else {
            WorldVoxel::Air
        }
    }

    /// Hints every chunk position at y = 0 and up as air, except the chunk
    /// position of the island while `island` holds.
    fn hints(island: &LiveValue<bool>) -> Hints {
        let island = island.clone();
        Arc::new(move |position: IVec3| {
            if position.y >= 0 && !(island.get() && position == IVec3::new(2, 1, 0)) {
                FillHint::Uniform(WorldVoxel::Air)
            } else {
                FillHint::Unknown
            }
        })
    }

    /// The voxels of the chunk position of the island, whose voxels and fill
    /// hint change.
    const ISLAND: VoxelRange =
        VoxelRange::new(IVec3::new(64, 32, 0), IVec3::new(96, 64, 32));

    #[test]
    fn a_range_whose_fill_hints_change_settles_on_the_reference() {
        let present = LiveValue::new(true);
        let swapping = Swapping::new(island);
        let mut app = app(swapping.world(LampWorld {
            light: Some(sky_light(Sky::default(), 30)),
            hints: Some(hints(&present)),
            spawning_distance: 3,
            ..default()
        }));
        settle(&mut app, "the world to stream in");

        present.set(false);
        swapping.swap_in(ground, ISLAND);
        settle(&mut app, "light to settle with the island gone");
        let margin = IVec3::splat(31);
        let (min, max) = (
            IVec3::new(0, -32, -32) - margin,
            IVec3::new(128, 96, 64) + margin,
        );
        let bare = (
            Reference::sky_light(
                min,
                max,
                30,
                LightShape::Round,
                &Sky::default(),
                ground,
            ),
            Reference::voxel_light(min, max, 14, LightShape::Round, ground, |_| None),
        );
        assert_light_matches(&mut app, &AROUND_ISLAND, &bare, "with the island gone");

        present.set(true);
        swapping.swap_in(island, ISLAND);
        settle(&mut app, "light to settle with the island back");
        assert_light_matches(
            &mut app,
            &AROUND_ISLAND,
            island_reference(),
            "with the island back",
        );
    }
}
