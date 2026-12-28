//! Tests of what the tag map answers in hinted air: a light entry's most
//! common level where one exists, and otherwise the column answer
//! `light_at` gives, which lands from a task.

use std::collections::HashMap;
use std::sync::Arc;

use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;

use crate::light::color::{pack, tag_cut, WHITE};
use crate::light::route::LightRoute;
use crate::light::LightSettings;
use crate::prelude::*;
use crate::test::light::edits::settle;
use crate::test::light::mixing::{emissive, RED_LAMP};
use crate::test::light::sky_light::sky_light;
use crate::test::light::voxel_light::{app, light_at, LampWorld, STONE};
use crate::test::scripted_generator::ScriptedGenerator;
use crate::test::update_until;

/// The chunk position of an island 16 voxels thick, two chunk positions
/// above the hinted air under it, within the spawning distance.
const ISLAND: IVec3 = IVec3::new(2, 2, 0);

/// An island like [`ISLAND`] beyond the spawning distance.
const FAR_ISLAND: IVec3 = IVec3::new(4, 2, 0);

/// Hinted air under [`ISLAND`], which no loaded solid touches.
const UNDER: IVec3 = IVec3::new(2, 0, 0);

/// Hinted air right under [`ISLAND`], which holds a light entry.
const BELOW_ISLAND: IVec3 = IVec3::new(2, 1, 0);

/// Hinted air under open sky.
const OPEN: IVec3 = IVec3::new(-2, 0, 0);

/// Hinted air under [`FAR_ISLAND`], beyond the spawning distance.
const FAR_UNDER: IVec3 = IVec3::new(4, 0, 0);

/// Air, apart from the islands at [`ISLAND`] and [`FAR_ISLAND`]: stone
/// filling each one's chunk position from y = 64 to 80.
fn islands(p: IVec3) -> WorldVoxel {
    let chunk = p.div_euclid(IVec3::splat(32));
    let island = (chunk == ISLAND || chunk == FAR_ISLAND) && (64..80).contains(&p.y);
    if island {
        WorldVoxel::Solid(STONE)
    } else {
        WorldVoxel::Air
    }
}

/// A sky-lit world of [`islands`] whose fill hints say every chunk position
/// but the islands' is air. The camera sits in the chunk at the origin, so
/// only chunk positions next to it spawn as air.
fn island_world() -> LampWorld {
    LampWorld {
        scene: Arc::new(islands),
        light: Some(sky_light(Sky::default(), 30)),
        hints: Some(Arc::new(|position: IVec3| {
            if position == ISLAND || position == FAR_ISLAND {
                FillHint::Unknown
            } else {
                FillHint::Uniform(WorldVoxel::Air)
            }
        })),
        spawning_distance: 3,
        ..default()
    }
}

/// An app of [`island_world`], run until the island has streamed in and
/// light has settled.
fn island_app() -> App {
    let mut app = app(island_world());
    settle(&mut app, "the island to stream in");
    app
}

/// Spawns a sub-grid holding two stone voxels in the chunk position
/// `chunk`, whose padded box lies inside it.
fn spawn_body(app: &mut App, chunk: IVec3) -> Entity {
    let at = (chunk * 32 + 10).as_vec3();
    app.world_mut()
        .run_system_once(move |mut voxel_world: VoxelWorld<LampWorld>| {
            let entity = voxel_world.spawn_sub_grid(Transform::from_translation(at));
            let mut grid = voxel_world.grid_mut(Grid::SubGrid(entity)).unwrap();
            for voxel in [IVec3::ZERO, IVec3::splat(2)] {
                grid.set_voxel(voxel, WorldVoxel::Solid(STONE));
            }
            entity
        })
        .unwrap()
}

fn route(app: &App) -> &LightRoute<LampWorld> {
    app.world().resource::<LightRoute<LampWorld>>()
}

/// The tag the tag map holds at `position`.
fn answer(app: &App, position: IVec3) -> Option<u32> {
    route(app).tag_map()?.answer(position)
}

/// The tag of a chunk with no slot showing `levels`, at 16 levels.
fn tag_of(levels: LightLevels) -> u32 {
    levels.sky as u32 | (levels.voxel as u32) << 4
}

/// The tag of open sky with no lamps: sky 15 and voxel 0.
const OPEN_SKY: u32 = 15;

/// What `light_at` reads at the middle voxel of the chunk position `chunk`.
fn middle_light(app: &mut App, chunk: IVec3) -> LightLevels {
    light_at(app, chunk * 32 + 16).expect("light in hinted air")
}

/// Whether the world view holds a light entry at the chunk position
/// `position`.
fn holds_entry(app: &App, position: IVec3) -> bool {
    app.world()
        .resource::<LightSettings<LampWorld>>()
        .view
        .read()
        .get(&position)
        .is_some_and(|chunk| chunk.is_entry())
}

/// How many light entries the world view holds.
fn entries(app: &App) -> usize {
    app.world()
        .resource::<LightSettings<LampWorld>>()
        .view
        .read()
        .world_chunks()
        .filter(|(_, chunk)| chunk.is_entry())
        .count()
}

#[test]
fn hinted_air_answers_its_column_once_the_answer_lands() {
    let mut app = island_app();
    for chunk in [UNDER, OPEN] {
        assert!(!holds_entry(&app, chunk), "{chunk}");
    }
    spawn_body(&mut app, UNDER);
    spawn_body(&mut app, OPEN);
    app.update();
    // No answer has landed in the frame the bodies enter.
    assert_eq!(answer(&app, UNDER), Some(OPEN_SKY));
    assert_eq!(answer(&app, OPEN), Some(OPEN_SKY));

    update_until(&mut app, "the answer under the island", |app| {
        answer(app, UNDER) != Some(OPEN_SKY)
    });
    assert_eq!(middle_light(&mut app, UNDER), LightLevels::new(0, 0));
    assert_eq!(answer(&app, UNDER), Some(tag_of(LightLevels::new(0, 0))));
    for _ in 0..5 {
        app.update();
    }
    assert_eq!(middle_light(&mut app, OPEN), LightLevels::new(15, 0));
    assert_eq!(answer(&app, OPEN), Some(OPEN_SKY));
}

/// Returns the most common sky light level and the most common voxel light
/// level that `light_at` reads among the voxels of the chunk position
/// `chunk`.
///
/// Also returns how many different pairs of a sky light level and a voxel
/// light level the voxels read.
fn most_common_levels(app: &mut App, chunk: IVec3) -> ((u32, u32), usize) {
    // Count how many voxels read each pair of levels.
    let read = app
        .world_mut()
        .run_system_once(move |voxel_world: VoxelWorld<LampWorld>| {
            let mut counts: HashMap<(u32, u32), usize> = HashMap::new();
            for local in crate::test::light::voxel_light::origin_voxels() {
                let levels = voxel_world.light_at(chunk * 32 + local).unwrap();
                *counts
                    .entry((levels.sky as u32, levels.voxel as u32))
                    .or_default() += 1;
            }
            counts
        })
        .unwrap();
    let most_common = |kind: fn(&(u32, u32)) -> u32| {
        let mut by_level: HashMap<u32, usize> = HashMap::new();
        for (levels, count) in &read {
            *by_level.entry(kind(levels)).or_default() += count;
        }
        by_level
            .into_iter()
            .max_by_key(|(level, count)| (*count, *level))
            .unwrap()
            .0
    };
    ((most_common(|l| l.0), most_common(|l| l.1)), read.len())
}

#[test]
fn hinted_air_holding_a_light_entry_answers_its_most_common_level() {
    let mut app = island_app();
    assert!(holds_entry(&app, BELOW_ISLAND));
    spawn_body(&mut app, BELOW_ISLAND);
    app.update();

    let ((sky, voxel), pairs) = most_common_levels(&mut app, BELOW_ISLAND);
    // Sky light reaches in under the island's edges, so the entry isn't one
    // level throughout.
    assert!(pairs > 1, "{pairs}");
    assert_eq!(answer(&app, BELOW_ISLAND), Some(sky | voxel << 4));
}

/// Returns [`islands`] with a red lamp in every voxel of the underside of the
/// island at [`ISLAND`].
fn red_underside(p: IVec3) -> WorldVoxel {
    let chunk = p.div_euclid(IVec3::splat(32));
    if chunk == ISLAND && p.y == 64 {
        WorldVoxel::Solid(RED_LAMP)
    } else {
        islands(p)
    }
}

#[test]
fn hinted_air_holding_a_light_entry_answers_its_most_common_colour() {
    let mut app = app(LampWorld {
        scene: Arc::new(red_underside),
        emissive: emissive(),
        // A voxel reach of 32 puts every voxel of the entry under the island
        // within reach of the lamps.
        light: Some(LightPropagation {
            voxel_reach: 32,
            ..sky_light(Sky::default(), 30)
        }),
        ..island_world()
    });
    settle(&mut app, "the island to stream in");
    assert!(holds_entry(&app, BELOW_ISLAND));
    spawn_body(&mut app, BELOW_ISLAND);
    spawn_body(&mut app, FAR_UNDER);
    app.update();

    let ((sky, voxel), _) = most_common_levels(&mut app, BELOW_ISLAND);
    assert!(voxel > 0, "the red lamps light most of the entry");
    let red = tag_cut(pack(LinearRgba::RED)) << 16;
    assert_ne!(red, 0);
    assert_eq!(answer(&app, BELOW_ISLAND), Some(sky | voxel << 4 | red));
    // The world knows nothing of the hinted air beyond the spawning distance,
    // so the tag map answers open sky in white for it.
    assert_eq!(answer(&app, FAR_UNDER), Some(OPEN_SKY));
}

#[test]
fn a_body_entering_hinted_air_makes_no_light_entry_and_takes_no_slot() {
    let mut app = island_app();
    let (before, allocations) = (entries(&app), route(&app).counters.allocations);
    let body = spawn_body(&mut app, UNDER);
    update_until(&mut app, "the answer under the island", |app| {
        answer(app, UNDER) != Some(OPEN_SKY)
    });
    // Across a chunk boundary into the hinted air beside it.
    app.world_mut()
        .run_system_once(move |mut transforms: Query<&mut Transform>| {
            transforms.get_mut(body).unwrap().translation = Vec3::new(95.0, 10.0, 10.0);
        })
        .unwrap();
    for _ in 0..10 {
        app.update();
    }
    assert!(route(&app).tag_map().unwrap().holds(UNDER + IVec3::X));
    assert_eq!(entries(&app), before);
    assert!(!holds_entry(&app, UNDER) && !holds_entry(&app, UNDER + IVec3::X));
    assert_eq!(route(&app).counters.allocations, allocations);
}

#[test]
fn a_shaft_dug_through_the_island_opens_the_sky_under_it_once_the_answer_lands() {
    let mut app = island_app();
    spawn_body(&mut app, UNDER);
    update_until(&mut app, "the answer under the island", |app| {
        answer(app, UNDER) == Some(tag_of(LightLevels::new(0, 0)))
    });

    // Through the island above the middle voxel of the hinted air.
    let middle = UNDER * 32 + 16;
    app.world_mut()
        .run_system_once(move |mut voxel_world: VoxelWorld<LampWorld>| {
            for y in 64..80 {
                voxel_world.set_voxel(IVec3::new(middle.x, y, middle.z), WorldVoxel::Air);
            }
        })
        .unwrap();
    update_until(&mut app, "the answer under the shaft", |app| {
        answer(app, UNDER) == Some(OPEN_SKY)
    });
    assert_eq!(middle_light(&mut app, UNDER), LightLevels::new(15, 0));
}

#[test]
fn hinted_air_beyond_the_spawning_distance_answers_open_sky() {
    let mut app = island_app();
    spawn_body(&mut app, FAR_UNDER);
    for _ in 0..10 {
        app.update();
    }
    assert_eq!(answer(&app, FAR_UNDER), Some(OPEN_SKY));
    // A walk would find the island above it.
    assert_eq!(middle_light(&mut app, FAR_UNDER), LightLevels::new(0, 0));
}

/// Glass that passes only red light, and drops none of it.
const PURE_RED_GLASS: u8 = 10;

/// Returns [`islands`] with the island at [`ISLAND`] made of
/// [`PURE_RED_GLASS`].
fn red_glass_island(p: IVec3) -> WorldVoxel {
    match islands(p) {
        WorldVoxel::Solid(_) if p.div_euclid(IVec3::splat(32)) == ISLAND => {
            WorldVoxel::Solid(PURE_RED_GLASS)
        }
        voxel => voxel,
    }
}

/// Returns the most common packed sky light colour that `light_at` reads
/// among the voxels with sky light of the chunk position `chunk`.
fn most_common_sky_color(app: &mut App, chunk: IVec3) -> u16 {
    app.world_mut()
        .run_system_once(move |voxel_world: VoxelWorld<LampWorld>| {
            let mut counts: HashMap<u16, usize> = HashMap::new();
            for local in crate::test::light::voxel_light::origin_voxels() {
                let levels = voxel_world.light_at(chunk * 32 + local).unwrap();
                if levels.sky > 0.0 {
                    *counts.entry(pack(levels.sky_color)).or_default() += 1;
                }
            }
            counts
                .into_iter()
                .max_by_key(|(color, count)| (*count, std::cmp::Reverse(*color)))
                .unwrap()
                .0
        })
        .unwrap()
}

/// The sky light colour the tag map holds at `position`.
fn sky_color_answer(app: &App, position: IVec3) -> Option<u16> {
    route(app).tag_map()?.sky_color_answer(position)
}

#[test]
fn hinted_air_under_red_glass_carries_a_red_sky_colour_in_its_entry() {
    let mut app = app(LampWorld {
        scene: Arc::new(red_glass_island),
        translucent: vec![(
            PURE_RED_GLASS,
            Translucency::blended().with_light_filter(
                LightFilter::dim(0.0).with_color(Color::linear_rgb(1.0, 0.0, 0.0)),
            ),
        )],
        ..island_world()
    });
    settle(&mut app, "the island to stream in");
    assert!(holds_entry(&app, BELOW_ISLAND));
    assert!(!holds_entry(&app, UNDER));
    spawn_body(&mut app, BELOW_ISLAND);
    spawn_body(&mut app, UNDER);
    let red = pack(LinearRgba::RED);
    // Under the light entry, its most common sky light colour, and further
    // down, the colour of the filters its column walk passes.
    update_until(&mut app, "the walk under the island", |app| {
        sky_color_answer(app, UNDER) == Some(red)
    });
    assert_eq!(answer(&app, UNDER), Some(OPEN_SKY));
    let below = sky_color_answer(&app, BELOW_ISLAND);
    assert_ne!(below, Some(WHITE));
    assert_eq!(below, Some(most_common_sky_color(&mut app, BELOW_ISLAND)));
    let read = middle_light(&mut app, UNDER);
    assert_eq!((read.sky, read.sky_color), (15.0, LinearRgba::RED));
}

#[test]
fn a_world_without_a_coloured_filter_holds_white_in_every_entry() {
    let mut app = island_app();
    spawn_body(&mut app, BELOW_ISLAND);
    spawn_body(&mut app, UNDER);
    update_until(&mut app, "the walk under the island", |app| {
        answer(app, UNDER) != Some(OPEN_SKY)
    });
    for position in [BELOW_ISLAND, UNDER] {
        assert_eq!(sky_color_answer(&app, position), Some(WHITE), "{position}");
    }
}

/// The chunk position right above [`ISLAND`], which the generator of
/// [`held_above_red_glass`] holds back.
const ABOVE_ISLAND: IVec3 = IVec3::new(2, 3, 0);

/// Returns [`red_glass_island`] with [`ABOVE_ISLAND`] filled with stone.
fn stone_above_red_glass(p: IVec3) -> WorldVoxel {
    if p.div_euclid(IVec3::splat(32)) == ABOVE_ISLAND {
        WorldVoxel::Solid(STONE)
    } else {
        red_glass_island(p)
    }
}

/// An app of [`stone_above_red_glass`] whose generator holds back
/// [`ABOVE_ISLAND`], with a sub-grid in [`UNDER`]. The fill hints say air
/// everywhere but the island and the chunk position above it, so the walk
/// under the island looks up the glass, then reaches voxels the generator
/// doesn't have yet.
fn held_above_red_glass() -> (App, ScriptedGenerator) {
    let script = ScriptedGenerator::default();
    script.hold(ChunkKey::new(ABOVE_ISLAND, 0));
    let mut app = app(LampWorld {
        scene: Arc::new(stone_above_red_glass),
        translucent: vec![(
            PURE_RED_GLASS,
            Translucency::blended().with_light_filter(
                LightFilter::dim(0.0).with_color(Color::linear_rgb(1.0, 0.0, 0.0)),
            ),
        )],
        hints: Some(Arc::new(|position: IVec3| {
            if [ISLAND, FAR_ISLAND, ABOVE_ISLAND].contains(&position) {
                FillHint::Unknown
            } else {
                FillHint::Uniform(WorldVoxel::Air)
            }
        })),
        scripted: Some(script.clone()),
        ..island_world()
    });
    app.update();
    spawn_body(&mut app, UNDER);
    (app, script)
}

/// Runs `app` until `done`, for at most 300 frames.
fn within_frames(app: &mut App, what: &str, mut done: impl FnMut(&App) -> bool) {
    for _ in 0..300 {
        app.update();
        if done(app) {
            return;
        }
    }
    panic!("not within 300 frames: {what}");
}

#[test]
fn hinted_air_under_red_glass_below_held_back_voxels_shows_the_red_of_the_glass() {
    let (mut app, _script) = held_above_red_glass();
    let red = pack(LinearRgba::RED);
    within_frames(&mut app, "the walk under the island", |app| {
        sky_color_answer(app, UNDER) == Some(red)
    });
    // Unsettled, the column shows direct sky through the rows walked so far.
    assert_eq!(answer(&app, UNDER), Some(OPEN_SKY));
}

#[test]
fn hinted_air_below_held_back_voxels_walks_again_once_they_arrive() {
    let (mut app, script) = held_above_red_glass();
    let red = pack(LinearRgba::RED);
    within_frames(&mut app, "the walk under the island", |app| {
        sky_color_answer(app, UNDER) == Some(red)
    });
    script.release(ChunkKey::new(ABOVE_ISLAND, 0));
    within_frames(&mut app, "the walk to find the stone above", |app| {
        answer(app, UNDER) == Some(tag_of(LightLevels::new(0, 0)))
    });
}
