//! Tests of sky light through light filters with a colour: a red glass roof
//! over a room, stained windows in the side of a hall, and a lake of
//! coloured water. Each is held against the reference flood, in level and
//! sky light colour, through the light the world view holds and through
//! `light_at`.
//!
//! Sky fill is off in every test, and voxel light lights nothing.

use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock};

use bevy::prelude::*;
use bevy::render::render_resource::AsBindGroup;

use super::edits::{framed_update, set_voxels};
use super::mixing::STEP;
use super::reference::{RefFilter, Reference};
use super::sky_light::{
    around_origin, chunk_light, levels, settled, settled_but, sky_light, spawned,
};
use super::voxel_light::{app, Hints, Hold, LampWorld, STONE};
use crate::grid::GridKey;
use crate::light::color::{pack, ChunkColor};
use crate::light::material::first_flip_materials;
use crate::light::route::LightRoute;
use crate::light::solver::ChunkLight;
use crate::light::LightSettings;
use crate::prelude::*;
use crate::rendering::VoxelWorldMaterial;
use crate::test::{chunk_materials, update_until, DefaultVoxelMaterial};

/// Red glass that drops no light: `srgb(1.0, 0.5, 0.5)`.
pub(super) const RED_GLASS: u8 = 10;
/// Blue glass that dims light by 1 level.
pub(super) const BLUE_GLASS: u8 = 11;
/// Green glass that dims light by half a level.
pub(super) const GREEN_GLASS: u8 = 12;
/// Pale blue water that dims light by 0.1 levels for each voxel crossed.
const WATER: u8 = 13;
/// Leaves, which dim light by 1 level and have no colour.
const LEAVES: u8 = 14;
/// Clear glass, which drops nothing.
const GLASS: u8 = 15;

/// The dim and the colour of each light filter of these scenes.
fn filter_of(material: u8) -> Option<(f32, Color)> {
    match material {
        RED_GLASS => Some((0.0, Color::srgb(1.0, 0.5, 0.5))),
        BLUE_GLASS => Some((1.0, Color::srgb(0.4, 0.6, 1.0))),
        GREEN_GLASS => Some((0.5, Color::srgb(0.5, 1.0, 0.5))),
        WATER => Some((0.1, Color::srgb(0.55, 0.8, 1.0))),
        LEAVES => Some((1.0, Color::WHITE)),
        GLASS => Some((0.0, Color::WHITE)),
        _ => None,
    }
}

/// The light filters of [`filter_of`] as the reference reads them.
pub(super) fn reference_filter(material: u8) -> Option<RefFilter> {
    filter_of(material).map(|(dim, color)| {
        let color = color.to_linear();
        (dim, [color.red, color.green, color.blue])
    })
}

/// The translucent materials of these scenes, declared as a world declares
/// them.
pub(super) fn translucent() -> Vec<(u8, Translucency)> {
    [RED_GLASS, BLUE_GLASS, GREEN_GLASS, WATER, LEAVES, GLASS]
        .into_iter()
        .map(|material| {
            let (dim, color) = filter_of(material).unwrap();
            (
                material,
                Translucency::blended()
                    .with_light_filter(LightFilter::dim(dim).with_color(color)),
            )
        })
        .collect()
}

type SceneFn = fn(IVec3) -> WorldVoxel;

/// The voxel of the roof of [`red_roof`] that an edit digs out.
const HOLE: IVec3 = IVec3::new(12, 16, 12);

/// Stone ground below y = 4, and a room from x = 0 to 24 and z = 0 to 24,
/// 12 voxels high, walled in stone, under a roof of red glass at y = 16.
fn red_roof(p: IVec3) -> WorldVoxel {
    let footprint = (-1..25).contains(&p.x) && (-1..25).contains(&p.z);
    let inside = (0..24).contains(&p.x) && (0..24).contains(&p.z);
    if p.y < 4 {
        WorldVoxel::Solid(STONE)
    } else if inside && p.y == 16 {
        WorldVoxel::Solid(RED_GLASS)
    } else if footprint && !inside && p.y <= 16 {
        WorldVoxel::Solid(STONE)
    } else {
        WorldVoxel::Air
    }
}

/// A hall of air inside stone up to y = 40, from x = 0 to 24, with three
/// windows two voxels thick in its wall at x = 24 to 26, onto open ground
/// beyond: one of red glass, one of blue and one of green.
fn stained_hall(p: IVec3) -> WorldVoxel {
    let inside =
        (0..24).contains(&p.x) && (4..16).contains(&p.y) && (0..24).contains(&p.z);
    let in_wall = (24..26).contains(&p.x) && (6..12).contains(&p.y);
    let block = p.x < 26 && p.y < 40;
    if p.y < 4 {
        WorldVoxel::Solid(STONE)
    } else if inside {
        WorldVoxel::Air
    } else if in_wall && (2..8).contains(&p.z) {
        WorldVoxel::Solid(RED_GLASS)
    } else if in_wall && (10..15).contains(&p.z) {
        WorldVoxel::Solid(BLUE_GLASS)
    } else if in_wall && (17..22).contains(&p.z) {
        WorldVoxel::Solid(GREEN_GLASS)
    } else if block {
        WorldVoxel::Solid(STONE)
    } else {
        WorldVoxel::Air
    }
}

/// A lake of water 50 voxels deep, from y = -30 to 20, over stone, with a
/// stone shore at x < -8.
fn lake(p: IVec3) -> WorldVoxel {
    if p.y < -30 || p.x < -8 && p.y < 24 {
        WorldVoxel::Solid(STONE)
    } else if p.y < 20 {
        WorldVoxel::Solid(WATER)
    } else {
        WorldVoxel::Air
    }
}

/// The top step of `precision`: 15 at 16 levels, 255 at 256.
fn top_of(precision: LightPrecision) -> u32 {
    match precision {
        LightPrecision::Steps16 => 15,
        LightPrecision::Steps256 => 255,
    }
}

/// The reference light of `scene` at sky reach `reach` and `precision`, over
/// the chunks around the origin, worked out once per case.
fn reference(
    name: &'static str,
    scene: SceneFn,
    reach: u8,
    precision: LightPrecision,
) -> Arc<Reference> {
    type Key = (&'static str, u8, u32);
    static REFERENCES: OnceLock<Mutex<HashMap<Key, Arc<Reference>>>> = OnceLock::new();
    let top = top_of(precision);
    let key = (name, reach, top);
    let references = REFERENCES.get_or_init(Default::default);
    if let Some(reference) = references.lock().unwrap().get(&key) {
        return reference.clone();
    }
    let margin = IVec3::splat(reach as i32 + 1);
    let (min, max) = (IVec3::splat(-32) - margin, IVec3::splat(64) + margin);
    let reference = Arc::new(Reference::colored_sky_light_through(
        top,
        min,
        max,
        reach as u32,
        LightShape::Round,
        &Sky::default(),
        scene,
        reference_filter,
    ));
    references.lock().unwrap().insert(key, reference.clone());
    reference
}

/// The world of `scene`, with sky light at `reach` and `precision`.
fn world(scene: SceneFn, reach: u8, precision: LightPrecision) -> LampWorld {
    LampWorld {
        scene: Arc::new(scene),
        light: Some(LightPropagation {
            precision,
            ..sky_light(Sky::default(), reach)
        }),
        translucent: translucent(),
        ..default()
    }
}

/// The chunks around the origin whose whole 3×3×3 box is spawned in `app`.
fn fully_loaded(app: &mut App) -> Vec<IVec3> {
    let spawned = spawned(app);
    let loaded: Vec<IVec3> = around_origin()
        .into_iter()
        .filter(|chunk| {
            around_origin()
                .iter()
                .all(|offset| spawned.contains(&(*chunk + *offset)))
        })
        .collect();
    assert!(
        loaded.contains(&IVec3::ZERO),
        "the box around the origin isn't loaded"
    );
    loaded
}

/// Fails unless every voxel of the fully loaded chunks around the origin in
/// `app` holds the sky level of `reference` exactly, and its sky light
/// colour within the step of the packing. Returns how many voxels hold sky
/// light of a colour.
pub(super) fn assert_matches(
    app: &mut App,
    reference: &Reference,
    precision: LightPrecision,
    when: &str,
) -> usize {
    let mut wrong_levels = Vec::new();
    let mut wrong_colors = Vec::new();
    let mut tinted = 0;
    for chunk in fully_loaded(app) {
        for (p, levels) in chunk_light(app, chunk).expect("the light of the chunk") {
            let expected = reference.sky_at(p) as u32;
            let read = (levels.sky * top_of(precision) as f32 / 15.0).round() as u32;
            if read != expected {
                wrong_levels.push((p, read, expected));
                continue;
            }
            let color = levels.sky_color.to_f32_array_no_alpha();
            if read == 0 {
                if color != [1.0; 3] {
                    wrong_colors.push((p, color, [1.0; 3]));
                }
                continue;
            }
            let want = reference.sky_color_at(p);
            if color.iter().zip(want).any(|(a, b)| (a - b).abs() > STEP) {
                wrong_colors.push((p, color, want));
            }
            if want.iter().any(|component| *component < 0.99) {
                tinted += 1;
            }
        }
    }
    assert!(
        wrong_levels.is_empty(),
        "{} sky levels differ from the reference {when}, such as {:?}",
        wrong_levels.len(),
        &wrong_levels[..wrong_levels.len().min(8)]
    );
    assert!(
        wrong_colors.is_empty(),
        "{} sky colours differ from the reference {when}, such as {:?}",
        wrong_colors.len(),
        &wrong_colors[..wrong_colors.len().min(8)]
    );
    tinted
}

/// Streams `scene` at `reach` and `precision`, holding back the chunk at
/// `held` until everything else has settled. Then checks every chunk around
/// the origin whose whole box is loaded against the reference.
fn settles_on_the_reference(
    name: &'static str,
    scene: SceneFn,
    reach: u8,
    precision: LightPrecision,
    held: Option<IVec3>,
) {
    let _holding = held.map(|_| Hold::exclusive());
    let reference = reference(name, scene, reach, precision);
    let hold = held.map(Hold::new);
    let mut app = app(LampWorld {
        hold: hold.clone(),
        ..world(scene, reach, precision)
    });
    update_until(&mut app, "all but the held chunk to settle", |app| {
        settled_but(app, held)
    });
    if let Some(hold) = hold {
        hold.release();
        update_until(&mut app, "the held chunk to settle", |app| {
            settled_but(app, None)
        });
    }
    let when = format!("in {name} at reach {reach} and {precision:?}, {held:?} held");
    let tinted = assert_matches(&mut app, &reference, precision, &when);
    assert!(tinted > 0, "no voxel is tinted {when}");
}

/// Runs [`settles_on_the_reference`] at reach 14 and at 30, the default sky
/// reach, at both precisions, under normal streaming, and then with each of
/// `held` held back.
fn settles_in_every_case(name: &'static str, scene: SceneFn, held: &[IVec3]) {
    let reaches = [14, 30];
    for reach in reaches {
        for precision in [LightPrecision::Steps16, LightPrecision::Steps256] {
            settles_on_the_reference(name, scene, reach, precision, None);
        }
    }
    for (i, chunk) in held.iter().enumerate() {
        let reach = reaches[i % reaches.len()];
        let precision = [LightPrecision::Steps16, LightPrecision::Steps256][i % 2];
        settles_on_the_reference(name, scene, reach, precision, Some(*chunk));
    }
}

#[test]
fn a_red_glass_roof_lights_the_room_below_red_as_the_reference_says() {
    settles_in_every_case("red roof", red_roof, &[IVec3::ZERO, IVec3::Y]);
}

#[test]
fn stained_windows_lay_bands_of_their_colours_in_a_hall_as_the_reference_says() {
    settles_in_every_case("stained hall", stained_hall, &[IVec3::ZERO, IVec3::X]);
}

#[test]
fn a_lake_of_coloured_water_gets_bluer_with_depth_as_the_reference_says() {
    settles_in_every_case("lake", lake, &[IVec3::ZERO, IVec3::NEG_Y]);
}

#[test]
fn the_floor_under_a_red_roof_reads_sky_15_in_the_colour_of_the_glass() {
    let glass = Color::srgb(1.0, 0.5, 0.5).to_linear();
    for reach in [14, 30] {
        let mut app = settled(world(red_roof, reach, LightPrecision::Steps16));
        let floor = levels(&mut app, IVec3::new(12, 4, 12));
        assert_eq!(floor.sky, 15.0, "{floor:?}");
        assert!(floor.direct_sky());
        let color = floor.sky_color;
        assert_eq!(color.red, 1.0, "{floor:?}");
        // Green and blue join some rounds late, so they read a level a step
        // of the scale away from the drop of the glass.
        for component in [color.green, color.blue] {
            assert!((component - glass.green).abs() < 0.03, "{floor:?}");
        }
        // Outside, under open sky, the light is white.
        let outside = levels(&mut app, IVec3::new(40, 4, 40));
        assert_eq!(outside.sky_color, LinearRgba::WHITE);
    }
}

#[test]
fn water_takes_more_of_its_colour_the_deeper_light_goes() {
    let mut app = settled(world(lake, 30, LightPrecision::Steps16));
    // One voxel under the surface, five, and thirty.
    let depths = [19, 15, -10].map(|y| levels(&mut app, IVec3::new(16, y, 16)));
    for pair in depths.windows(2) {
        let (above, below) = (pair[0], pair[1]);
        assert!(above.sky > below.sky, "{above:?} {below:?}");
        assert_eq!(below.sky_color.blue, 1.0, "{below:?}");
        let tint = |levels: LightLevels| levels.sky_color.red + levels.sky_color.green;
        assert!(tint(below) < tint(above), "{above:?} {below:?}");
    }
}

#[test]
fn sky_color_is_white_wherever_sky_light_is_0() {
    // At reach 14, sky light through the stained windows of the hall dies
    // out in the air of the hall.
    let mut app = settled(world(stained_hall, 14, LightPrecision::Steps16));
    let mut dark_open = 0;
    for chunk in fully_loaded(&mut app) {
        for (p, levels) in chunk_light(&mut app, chunk).expect("light") {
            if levels.sky == 0.0 {
                dark_open += (stained_hall(p) == WorldVoxel::Air) as u32;
                assert_eq!(levels.sky_color, LinearRgba::WHITE, "at {p}");
            }
        }
    }
    assert!(dark_open > 0, "no voxel of air without sky light");
    // Inside the stone of the ground, through `light_at`.
    let stone = levels(&mut app, IVec3::new(12, 0, 12));
    assert_eq!(stone.sky, 0.0);
    assert_eq!(stone.sky_color, LinearRgba::WHITE);
}

/// Stone ground below y = 4, a canopy of leaves from y = 28 to 31 on stone
/// trunks, and a pane of clear glass beside it: light filters with no
/// colour.
fn colourless(p: IVec3) -> WorldVoxel {
    let canopy =
        (0..40).contains(&p.x) && (28..31).contains(&p.y) && (-12..40).contains(&p.z);
    let trunk = p.x == 20 && p.z == 10 && (4..28).contains(&p.y);
    let pane = (-20..-4).contains(&p.x) && p.y == 20 && (-20..20).contains(&p.z);
    if p.y < 4 || trunk {
        WorldVoxel::Solid(STONE)
    } else if canopy {
        WorldVoxel::Solid(LEAVES)
    } else if pane {
        WorldVoxel::Solid(GLASS)
    } else {
        WorldVoxel::Air
    }
}

/// The sky component runs and the solves that `app` has run so far.
fn sky_runs(app: &App) -> (u64, u64) {
    let counters = app
        .world()
        .resource::<LightSettings<LampWorld>>()
        .counters();
    (
        counters.sky_component_runs.load(Ordering::Relaxed),
        counters.solves.load(Ordering::Relaxed),
    )
}

/// Returns the light that the world view holds for each chunk and light
/// entry.
fn view_lights(app: &App) -> HashMap<GridKey, Arc<ChunkLight>> {
    let settings = app.world().resource::<LightSettings<LampWorld>>();
    let view = settings.view.read();
    view.chunks
        .iter()
        .map(|(key, chunk)| (*key, chunk.light.clone()))
        .collect()
}

#[test]
fn a_world_whose_filters_lack_a_colour_stores_no_sky_colour_and_runs_sky_light_once() {
    let mut app = settled(colourless_world());
    let (component_runs, solves) = sky_runs(&app);
    assert!(solves > 0);
    assert_eq!(component_runs, 0);
    for (key, light) in view_lights(&app) {
        assert_eq!(light.sky_color, ChunkColor::White, "in {key:?}");
    }
    let mut lit = 0;
    for chunk in fully_loaded(&mut app) {
        for (p, levels) in chunk_light(&mut app, chunk).expect("light") {
            assert_eq!(levels.sky_color, LinearRgba::WHITE, "at {p}");
            lit += (levels.sky > 0.0) as u32;
        }
    }
    assert!(lit > 0);
}

#[test]
fn a_world_with_a_coloured_roof_runs_three_sky_runs_where_light_meets_it() {
    let app = settled(world(red_roof, 30, LightPrecision::Steps16));
    let (component_runs, solves) = sky_runs(&app);
    assert!(component_runs > 0);
    assert_eq!(component_runs % 3, 0);
    // Chunks far from the roof run once.
    assert!(
        component_runs < 3 * solves,
        "{component_runs} in {solves} solves"
    );
    let colored = view_lights(&app)
        .values()
        .filter(|light| light.sky_color != ChunkColor::White)
        .count();
    assert!(colored > 0);
}

/// Stone below y = 0, and an island of stone filling the chunk position
/// (2, 1, 0) from y = 32 to 40, with a skylight of red glass through it.
fn red_island(p: IVec3) -> WorldVoxel {
    let island =
        (64..96).contains(&p.x) && (32..40).contains(&p.y) && (0..32).contains(&p.z);
    let skylight = (72..88).contains(&p.x) && (8..24).contains(&p.z);
    if p.y < 0 {
        WorldVoxel::Solid(STONE)
    } else if island && skylight {
        WorldVoxel::Solid(RED_GLASS)
    } else if island {
        WorldVoxel::Solid(STONE)
    } else {
        WorldVoxel::Air
    }
}

/// Hints every chunk position at or above y = 0 whose voxels are all air,
/// all but the position of the island of [`red_island`].
fn red_island_hints() -> Hints {
    Arc::new(|position: IVec3| {
        if position.y >= 0 && position != IVec3::new(2, 1, 0) {
            FillHint::Uniform(WorldVoxel::Air)
        } else {
            FillHint::Unknown
        }
    })
}

#[test]
fn a_light_entry_in_hinted_air_reads_the_sky_colour_of_the_reference() {
    let mut app = settled(LampWorld {
        hints: Some(red_island_hints()),
        spawning_distance: 3,
        ..world(red_island, 30, LightPrecision::Steps16)
    });
    let margin = IVec3::splat(31);
    let (min, max) = (
        IVec3::new(0, -32, -32) - margin,
        IVec3::new(128, 96, 64) + margin,
    );
    let reference = Reference::colored_sky_light_through(
        15,
        min,
        max,
        30,
        LightShape::Round,
        &Sky::default(),
        red_island,
        reference_filter,
    );
    let under = IVec3::new(2, 0, 0);
    let entry = {
        let settings = app.world().resource::<LightSettings<LampWorld>>();
        let view = settings.view.read();
        view.get(&under).is_some_and(|chunk| chunk.is_entry())
    };
    assert!(
        entry,
        "the hinted air under the island holds no light entry"
    );
    let mut tinted = 0;
    for local in super::voxel_light::origin_voxels() {
        let p = under * 32 + local;
        let read = levels(&mut app, p);
        assert_eq!(read.sky, reference.sky_at(p) as f32, "at {p}");
        let want = reference.sky_color_at(p);
        let color = read.sky_color.to_f32_array_no_alpha();
        assert!(
            color.iter().zip(want).all(|(a, b)| (a - b).abs() <= STEP),
            "{color:?} at {p}, where the reference holds {want:?}"
        );
        tinted += want.iter().any(|component| *component < 0.99) as u32;
    }
    assert!(tinted > 0);
}

/// Stone below y = -32, and a layer of [`WATER`] filling the chunk positions
/// at y = 2, from y = 64 to 96.
fn water_sheet(p: IVec3) -> WorldVoxel {
    if p.y < -32 {
        WorldVoxel::Solid(STONE)
    } else if (64..96).contains(&p.y) {
        WorldVoxel::Solid(WATER)
    } else {
        WorldVoxel::Air
    }
}

/// Hints the water of [`water_sheet`] and the air around it, at or above
/// y = 0.
fn water_sheet_hints() -> Hints {
    Arc::new(|position: IVec3| match position.y {
        2 => FillHint::Uniform(WorldVoxel::Solid(WATER)),
        y if y >= 0 => FillHint::Uniform(WorldVoxel::Air),
        _ => FillHint::Unknown,
    })
}

#[test]
fn hinted_air_with_no_light_entry_reads_the_sky_colour_of_the_reference_under_water() {
    let mut app = settled(LampWorld {
        hints: Some(water_sheet_hints()),
        spawning_distance: 2,
        ..world(water_sheet, 14, LightPrecision::Steps16)
    });
    // Far from every spawned chunk, so no light entry holds it.
    let far = IVec3::new(20, 0, 0);
    let entry = {
        let settings = app.world().resource::<LightSettings<LampWorld>>();
        let view = settings.view.read();
        view.get(&far).is_some()
    };
    assert!(!entry, "the hinted air far away is in the world view");
    let (min, max) = (
        far * 32 - IVec3::new(8, 4, 8),
        far * 32 + IVec3::new(40, 4, 40),
    );
    let reference = Reference::colored_sky_light_through(
        15,
        min,
        max,
        14,
        LightShape::Round,
        &Sky::default(),
        water_sheet,
        reference_filter,
    );
    // At y = 0 the rows of the walk on request meet the water exactly at
    // its top and bottom.
    for (x, z) in [(0, 0), (5, 17), (31, 31)] {
        let p = far * 32 + IVec3::new(x, 0, z);
        let read = levels(&mut app, p);
        assert!(reference.sky_at(p) > 0);
        assert_eq!(read.sky, reference.sky_at(p) as f32, "at {p}");
        let want = reference.sky_color_at(p);
        let color = read.sky_color.to_f32_array_no_alpha();
        assert!(
            color.iter().zip(want).all(|(a, b)| (a - b).abs() <= STEP),
            "{color:?} at {p}, where the reference holds {want:?}"
        );
        assert!(want.iter().any(|component| *component < 0.99));
    }
}

/// [`red_roof`] with [`HOLE`] dug out of its roof.
fn red_roof_with_a_hole(p: IVec3) -> WorldVoxel {
    if p == HOLE {
        WorldVoxel::Air
    } else {
        red_roof(p)
    }
}

/// Sets `voxel` at [`HOLE`] in `app` and returns the last frame on which
/// light changed, frame 0 being the frame that commits the voxel.
fn frames_to_last_change(app: &mut App, voxel: WorldVoxel) -> u32 {
    for _ in 0..5 {
        framed_update(app);
    }
    let mut lights = view_lights(app);
    set_voxels(app, &[(HOLE, voxel)]);
    app.update();
    let (mut frame, mut last) = (0, 0);
    while !settled_but(app, None) {
        frame += 1;
        assert!(frame <= 30, "light hasn't settled after setting {voxel:?}");
        framed_update(app);
        let now = view_lights(app);
        let changed = now
            .iter()
            .any(|(key, light)| lights.get(key).is_none_or(|old| !old.same_light(light)));
        if changed {
            last = frame;
        }
        lights = now;
    }
    last
}

#[test]
fn an_edit_beside_coloured_glass_lands_within_2_frames_and_settles_on_the_reference() {
    let precision = LightPrecision::Steps16;
    let reach = 14;
    let mut app = settled(world(red_roof, reach, precision));
    let steps: [(WorldVoxel, &'static str, SceneFn); 2] = [
        (
            WorldVoxel::Air,
            "red roof with a hole",
            red_roof_with_a_hole,
        ),
        (WorldVoxel::Solid(RED_GLASS), "red roof", red_roof),
    ];
    for (voxel, name, scene) in steps {
        let frames = frames_to_last_change(&mut app, voxel);
        assert!(
            frames <= 2,
            "setting {voxel:?} last changed light on frame {frames}"
        );
        let reference = reference(name, scene, reach, precision);
        assert_matches(&mut app, &reference, precision, &format!("in {name}"));
    }
}

/// The tag bit of a chunk with a slot.
const HAS_SLOT: u32 = 1 << 31;

/// The tag bit set on a chunk with a slot whose faces see a sky light colour
/// other than white.
const SKY_COLORED: u32 = 1 << 28;

/// Returns the tag of the chunk at `position`, if it shows its mesh.
fn tag_of(app: &mut App, position: IVec3) -> Option<u32> {
    app.world_mut()
        .query::<(&Chunk<LampWorld>, &bevy::mesh::MeshTag)>()
        .iter(app.world())
        .find(|(chunk, _)| chunk.key() == ChunkKey::new(position, 0))
        .map(|(_, tag)| tag.value)
}

/// Returns the tags of every chunk of `app` that shows its mesh.
fn every_tag(app: &mut App) -> Vec<u32> {
    app.world_mut()
        .query::<&bevy::mesh::MeshTag>()
        .iter(app.world())
        .map(|tag| tag.value)
        .collect()
}

/// Returns `world` settled, once the chunk at the origin shows its mesh.
fn shown(world: LampWorld) -> App {
    let mut app = settled(world);
    update_until(&mut app, "the chunk at the origin to show", |app| {
        tag_of(app, IVec3::ZERO).is_some() && settled_but(app, None)
    });
    app
}

/// Returns the sky entry queued for the slot of the chunk at `position`,
/// which has one, and the tag of the chunk.
fn sky_entry_of(app: &mut App, position: IVec3) -> (u16, u32) {
    let tag = tag_of(app, position).expect("the chunk shows its mesh");
    assert_ne!(tag & HAS_SLOT, 0, "the chunk at {position} has no slot");
    let route = app.world().resource::<LightRoute<LampWorld>>();
    let entry = route
        .queued_sky_entry(tag & 0xFF_FFFF)
        .expect("the sky entry of the slot is queued");
    (entry, tag)
}

/// Returns the packed light colour that `bytes`, a colour slot of the chunk
/// at `chunk`, holds for the voxel at `voxel`.
fn color_at(bytes: &[u8], chunk: IVec3, voxel: IVec3) -> u16 {
    let cell = voxel - chunk * 32 + IVec3::ONE;
    assert!(cell.cmpge(IVec3::ZERO).all() && cell.cmplt(IVec3::splat(34)).all());
    let at = 2 * (cell.z + cell.x * 34 + cell.y * 34 * 34) as usize;
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

#[test]
fn a_chunk_whose_faces_see_red_and_white_sky_sets_bit_28_and_its_sky_entry_names_a_colour_slot(
) {
    let mut app = shown(world(red_roof, 30, LightPrecision::Steps16));
    let (entry, tag) = sky_entry_of(&mut app, IVec3::ZERO);
    assert_eq!(tag & SKY_COLORED, SKY_COLORED, "tag {tag:#x}");
    assert_eq!(entry >> 14, 3, "entry {entry:#x}");
    let route = app.world().resource::<LightRoute<LampWorld>>();
    let bytes = route
        .queued_color_upload(u32::from(entry & 0x3FFF))
        .expect("the bytes of the sky colour slot are queued")
        .to_vec();
    // The floor under the roof holds the colour of the glass. The ground
    // outside the room holds white, which packs to 0, and so does stone.
    let floor = IVec3::new(12, 4, 12);
    let red = pack(levels(&mut app, floor).sky_color);
    assert_ne!(red, 0);
    assert_eq!(color_at(&bytes, IVec3::ZERO, floor), red);
    assert_eq!(color_at(&bytes, IVec3::ZERO, IVec3::new(28, 4, 28)), 0);
    assert_eq!(color_at(&bytes, IVec3::ZERO, IVec3::new(12, 2, 12)), 0);
}

/// Stone below y = 4, and a hall of air from y = 4 to 36 under a roof of red
/// glass, walled in stone, which spans the chunks around the origin.
fn red_hall(p: IVec3) -> WorldVoxel {
    let inside = (-40..72).contains(&p.x) && (-40..72).contains(&p.z);
    if p.y < 4 {
        WorldVoxel::Solid(STONE)
    } else if inside && p.y < 36 {
        WorldVoxel::Air
    } else if inside && p.y == 36 {
        WorldVoxel::Solid(RED_GLASS)
    } else if p.y <= 36 {
        WorldVoxel::Solid(STONE)
    } else {
        WorldVoxel::Air
    }
}

#[test]
fn a_chunk_whose_faces_see_one_sky_colour_holds_it_in_its_sky_entry() {
    let mut app = shown(world(red_hall, 30, LightPrecision::Steps16));
    let (entry, tag) = sky_entry_of(&mut app, IVec3::ZERO);
    assert_eq!(tag & SKY_COLORED, SKY_COLORED, "tag {tag:#x}");
    let red = pack(levels(&mut app, IVec3::new(16, 4, 16)).sky_color);
    assert_ne!(red, 0);
    assert_eq!(entry, red, "entry {entry:#x}");
}

type LitMaterial = VoxelWorldMaterial<DefaultVoxelMaterial>;

/// The world of [`colourless`], which declares only the light filters with
/// no colour: leaves and clear glass.
fn colourless_world() -> LampWorld {
    let mut world = world(colourless, 30, LightPrecision::Steps16);
    world
        .translucent
        .retain(|(material, _)| matches!(*material, LEAVES | GLASS));
    world
}

/// Returns, for each chunk material of the world of `app`, whether it
/// carries the `SKY_COLOR` shader def in its key.
fn sky_color_keys(app: &mut App) -> Vec<bool> {
    let handles = chunk_materials::<LampWorld, LitMaterial>(app);
    let materials = app.world().resource::<Assets<LitMaterial>>();
    handles
        .iter()
        .map(|handle| {
            let material = materials.get(handle).unwrap();
            material.extension.bind_group_data().sky_color
        })
        .collect()
}

#[test]
fn a_world_with_a_coloured_filter_keys_its_materials_with_sky_color() {
    let mut app = shown(world(red_roof, 30, LightPrecision::Steps16));
    let keys = sky_color_keys(&mut app);
    assert!(!keys.is_empty());
    assert!(keys.iter().all(|key| *key));
}

#[test]
fn a_world_whose_filters_lack_a_colour_sets_no_bit_28_and_no_sky_color() {
    let mut app = shown(colourless_world());
    let tags = every_tag(&mut app);
    assert!(tags.iter().any(|tag| tag & HAS_SLOT != 0));
    assert!(tags
        .iter()
        .all(|tag| tag & HAS_SLOT == 0 || tag & SKY_COLORED == 0));
    let keys = sky_color_keys(&mut app);
    assert!(!keys.is_empty());
    assert!(keys.iter().all(|key| !key));
}

/// A lamp material that gives off red light.
const RED_LAMP: u8 = 20;

#[test]
fn a_world_with_coloured_lamps_and_no_coloured_filter_carries_light_color_and_no_sky_color(
) {
    let lamp = IVec3::new(16, 8, 16);
    let mut app = shown(LampWorld {
        scene: Arc::new(move |p| {
            if p == lamp {
                WorldVoxel::Solid(RED_LAMP)
            } else {
                colourless(p)
            }
        }),
        emissive: vec![(
            RED_LAMP,
            Emission::level(15.0).with_color(Color::srgb(1.0, 0.0, 0.0)),
        )],
        ..colourless_world()
    });
    let handles = chunk_materials::<LampWorld, LitMaterial>(&mut app);
    assert!(!handles.is_empty());
    let materials = app.world().resource::<Assets<LitMaterial>>();
    for handle in handles {
        let key = materials.get(&handle).unwrap().extension.bind_group_data();
        assert!(key.light_color);
        assert!(!key.sky_color);
    }
}

#[test]
fn the_first_switch_to_a_coloured_filter_adds_sky_color_and_waits_on_pipelines_once() {
    let mut app = shown(colourless_world());
    assert!(sky_color_keys(&mut app).iter().all(|key| !key));
    let red = LightFilter::default().with_color(Color::srgb(1.0, 0.5, 0.5));
    {
        let mut world = app.world_mut().resource_mut::<LampWorld>();
        for (material, translucency) in world.translucent.iter_mut() {
            if *material == GLASS {
                *translucency = translucency.with_light_filter(red);
            }
        }
    }
    app.update();
    let keys = sky_color_keys(&mut app);
    assert!(!keys.is_empty());
    assert!(keys.iter().all(|key| *key));
    assert!(!first_flip_materials::<LampWorld>(app.world()).is_empty());
    app.update();
    assert!(first_flip_materials::<LampWorld>(app.world()).is_empty());
}

#[test]
fn glass_turned_red_by_a_system_lights_the_floor_under_it_red() {
    let mut start = world(red_roof, 30, LightPrecision::Steps16);
    for (material, translucency) in start.translucent.iter_mut() {
        if *material == RED_GLASS {
            *translucency = translucency.with_light_filter(LightFilter::default());
        }
    }
    start
        .translucent
        .retain(|(material, _)| matches!(*material, RED_GLASS | GLASS));
    let mut app = shown(start);
    let floor = IVec3::new(12, 4, 12);
    assert_eq!(levels(&mut app, floor).sky_color, LinearRgba::WHITE);
    // A game changes its config in a system of `Update`, which runs after
    // `First`, where the world reads its materials again.
    let red = LightFilter::default().with_color(Color::srgb(1.0, 0.5, 0.5));
    app.add_systems(
        Update,
        move |mut world: ResMut<LampWorld>, mut done: Local<bool>| {
            if std::mem::replace(&mut *done, true) {
                return;
            }
            for (material, translucency) in world.translucent.iter_mut() {
                if *material == RED_GLASS {
                    *translucency = translucency.with_light_filter(red);
                }
            }
        },
    );
    app.update();
    update_until(&mut app, "the red glass to relight", |app| {
        settled_but(app, None)
    });
    let red = levels(&mut app, floor);
    assert!(red.sky_color.green < 0.9, "{red:?}");
    let (_, tag) = sky_entry_of(&mut app, IVec3::ZERO);
    assert_eq!(tag & SKY_COLORED, SKY_COLORED, "tag {tag:#x}");
}
