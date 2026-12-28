//! Tests of light in a world whose generator answers `NotYet`: light never
//! reads voxels the generator doesn't have as open, waits for them, and
//! settles on the reference once they arrive.

use std::sync::Arc;
use std::time::{Duration, Instant};

use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;

use super::super::chunk_status;
use super::super::scripted_generator::ScriptedGenerator;
use super::edits::{assert_matches, reference, set_voxels, settle, world};
use super::sky_light::{light_is_settled, spawned};
use super::voxel_light::{app, light_at, LampWorld, STONE};
use crate::prelude::*;

/// Returns stone below y = 96 and air above, with a sealed cave from y = 4 to
/// 80 and from -12 to 44 along x and z. The roof of the cave, from y = 80 to 96, lies
/// in the chunk positions at y = 2, whose bottom rows are still cave.
fn sealed_cave(p: IVec3) -> WorldVoxel {
    let cave =
        (-12..44).contains(&p.x) && (4..80).contains(&p.y) && (-12..44).contains(&p.z);
    if p.y >= 96 || cave {
        WorldVoxel::Air
    } else {
        WorldVoxel::Solid(STONE)
    }
}

/// The chunk position holding the roof of [`sealed_cave`] above the origin.
const ROOF: IVec3 = IVec3::new(0, 2, 0);

/// Builds a world of [`sealed_cave`] whose generator holds back `held`.
fn held_back(held: &[IVec3]) -> (LampWorld, ScriptedGenerator) {
    let script = ScriptedGenerator::default();
    for position in held {
        script.hold(ChunkKey::new(*position, 0));
    }
    let world = LampWorld {
        scene: Arc::new(sealed_cave),
        scripted: Some(script.clone()),
        ..world()
    };
    (world, script)
}

/// Runs `app` for `frames` frames, failing if light settles in any of them.
fn never_settles(app: &mut App, frames: usize, what: &str) {
    for frame in 0..frames {
        app.update();
        assert!(
            !light_is_settled(app),
            "light settled {what}, at frame {frame}"
        );
    }
}

/// Runs `app` until `done`, for at most 30 seconds.
fn run_until(app: &mut App, what: &str, mut done: impl FnMut(&mut App) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(30);
    app.update();
    while !done(app) {
        assert!(Instant::now() < deadline, "timed out waiting: {what}");
        app.update();
    }
}

#[test]
fn a_sealed_cave_under_a_chunk_the_generator_holds_back_settles_dark_once_it_arrives() {
    let (world, script) = held_back(&[ROOF]);
    let mut app = app(world);
    // Light doesn't count chunk tasks still running, so it reads settled until
    // the chunks under the roof have landed and their light waits for it.
    run_until(
        &mut app,
        "the chunks around the origin to be Ready",
        |app| {
            (-1..=1).all(|y| {
                chunk_status::<LampWorld>(app, IVec3::new(0, y, 0))
                    == Some(ChunkStatus::Ready)
            })
        },
    );
    never_settles(&mut app, 200, "with the roof held back");
    assert!(
        script.wanted().contains(&ChunkKey::new(ROOF, 0)),
        "the roof isn't wanted: {:?}",
        script.wanted()
    );

    script.release_all();
    settle(&mut app, "light to settle once the roof arrives");
    let chunks = [IVec3::ZERO];
    assert_matches(
        &mut app,
        &chunks,
        &reference(&chunks, sealed_cave),
        "once the roof arrived",
    );
}

#[test]
fn the_keys_light_waits_for_follow_the_chunks_waiting_for_data_in_the_wanted_list() {
    let below = IVec3::new(0, -1, 0);
    let (world, script) = held_back(&[ROOF, below]);
    let mut app = app(LampWorld {
        spawning_distance: 1,
        ..world
    });
    run_until(
        &mut app,
        "the roof and the chunk below to be wanted",
        |_| {
            let wanted = script.wanted();
            [ROOF, below]
                .iter()
                .all(|position| wanted.contains(&ChunkKey::new(*position, 0)))
        },
    );
    let spawned = spawned(&mut app);
    assert!(spawned.contains(&below), "the chunk below isn't spawned");
    assert!(!spawned.contains(&ROOF), "the roof is spawned");

    let wanted = script.wanted();
    let at = |position: IVec3| {
        wanted
            .iter()
            .position(|key| *key == ChunkKey::new(position, 0))
            .unwrap()
    };
    assert!(
        at(below) < at(ROOF),
        "the roof, which only light waits for, comes before the chunk below: {wanted:?}"
    );
}

/// Returns stone below y = 0, under a slab of stone in the chunk position
/// (2, 6, 0), far above, which shades the ground under it.
fn ceiling(p: IVec3) -> WorldVoxel {
    let slab =
        (64..96).contains(&p.x) && (200..208).contains(&p.y) && (0..32).contains(&p.z);
    if p.y < 0 || slab {
        WorldVoxel::Solid(STONE)
    } else {
        WorldVoxel::Air
    }
}

/// The chunk position of the slab of [`ceiling`].
const SLAB: IVec3 = IVec3::new(2, 6, 0);

#[test]
fn light_at_is_none_while_its_walk_meets_voxels_the_generator_holds_back() {
    let script = ScriptedGenerator::default();
    script.hold(ChunkKey::new(SLAB, 0));
    let mut app = app(ceiling_world(&script));
    run_until(&mut app, "the ground to spawn", |app| {
        spawned(app).contains(&IVec3::new(0, -1, 0))
    });
    // Hinted air far from any solid, which no light entry holds, so the
    // reading walks the column up through the slab.
    let under_slab = IVec3::new(80, 100, 16);
    for _ in 0..3 {
        app.update();
        assert_eq!(
            light_at(&mut app, under_slab),
            None,
            "with the slab held back"
        );
    }
    // The ground under the slab waits for a sky probe of it, which waits for
    // the generator.
    run_until(&mut app, "the slab to be wanted", |_| {
        script.wanted().contains(&ChunkKey::new(SLAB, 0))
    });
    never_settles(&mut app, 20, "with the slab held back");

    script.release_all();
    assert_eq!(
        light_at(&mut app, under_slab).map(|levels| levels.sky),
        Some(0.0),
        "once the slab arrived"
    );
    settle(&mut app, "light to settle once the slab arrived");
}

/// Returns stone below y = 0 and air above, with a slab of stone 8 voxels
/// thick from y = 72 to 80 over the ground, from -40 to 72 along x and z. Sky
/// fill reaches under the slab from past the loaded chunks.
fn high_slab(p: IVec3) -> WorldVoxel {
    let slab =
        (72..80).contains(&p.y) && (-40..72).contains(&p.x) && (-40..72).contains(&p.z);
    if p.y < 0 || slab {
        WorldVoxel::Solid(STONE)
    } else {
        WorldVoxel::Air
    }
}

#[test]
fn light_waits_for_fill_probes_over_voxels_the_generator_holds_back() {
    // The chunk positions in a ring at the edge of the loaded chunks, where
    // fill probes read past them.
    let ring: Vec<IVec3> = (-3..=3)
        .flat_map(|z| {
            (-2..=4).flat_map(move |y| (-3..=3).map(move |x| IVec3::new(x, y, z)))
        })
        .filter(|p| p.x.abs().max(p.z.abs()) == 3)
        .collect();
    let script = ScriptedGenerator::default();
    for position in &ring {
        script.hold(ChunkKey::new(*position, 0));
    }
    let mut app = app(LampWorld {
        scene: Arc::new(high_slab),
        light: Some(LightPropagation {
            sky: Sky::Ceiling { y: 100 },
            sky_fill: Some(SkyFill::Paths(PathFill::default())),
            ..default()
        }),
        spawning_distance: 3,
        scripted: Some(script.clone()),
        ..default()
    });
    // A position of the ring that no chunk spawned at is wanted for a fill
    // probe.
    run_until(&mut app, "a fill probe of the ring to be wanted", |app| {
        let spawned = spawned(app);
        script
            .wanted()
            .iter()
            .any(|key| ring.contains(&key.position) && !spawned.contains(&key.position))
    });
    never_settles(&mut app, 60, "with the ring held back");

    script.release_all();
    settle(&mut app, "light to settle once the ring arrived");
    assert!(
        script.wanted().is_empty(),
        "{:?} still wanted",
        script.wanted()
    );
}

/// Builds the world of [`ceiling`], with fill hints of air everywhere above
/// the ground but at the slab, over a generator scripted by `script`.
fn ceiling_world(script: &ScriptedGenerator) -> LampWorld {
    LampWorld {
        scene: Arc::new(ceiling),
        hints: Some(Arc::new(|position: IVec3| {
            if position.y >= 0 && position != SLAB {
                FillHint::Uniform(WorldVoxel::Air)
            } else {
                FillHint::Unknown
            }
        })),
        scripted: Some(script.clone()),
        ..world()
    }
}

#[test]
fn clearing_a_dig_through_voxels_the_generator_has_dropped_waits_for_them() {
    let script = ScriptedGenerator::default();
    let mut app = app(ceiling_world(&script));
    settle(&mut app, "the world to stream in");
    let ground = IVec3::new(80, 0, 16);
    let hole: Vec<_> = (200..208)
        .map(|y| (IVec3::new(80, y, 16), WorldVoxel::Air))
        .collect();
    set_voxels(&mut app, &hole);
    settle(&mut app, "light to settle after the dig");
    assert!(
        light_at(&mut app, ground).is_some_and(|levels| levels.direct_sky()),
        "no direct sky under the hole"
    );

    script.hold(ChunkKey::new(SLAB, 0));
    app.world_mut()
        .run_system_once(|mut voxel_world: VoxelWorld<LampWorld>| {
            voxel_world.clear_voxels_in(IVec3::new(80, 200, 16), IVec3::new(81, 208, 17));
        })
        .unwrap();
    never_settles(&mut app, 60, "with the slab held back");

    script.release_all();
    settle(&mut app, "light to settle once the slab arrived");
    assert!(
        light_at(&mut app, ground).is_some_and(|levels| !levels.direct_sky()),
        "direct sky under the slab once the dig is cleared"
    );
}
