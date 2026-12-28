//! Tests of light through colourless light filters: leaves, clear glass and
//! dimming glass, held against the reference flood, read through the light
//! the world view holds. Sky fill is off unless a test says otherwise.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use bevy::prelude::*;

use super::edits::{set_voxels, settle};
use super::reference::{fill_reference_through, Reference};
use super::sky_light::{
    around_origin, chunk_light, levels, settled, settled_but, sky_light, spawned,
};
use super::voxel_light::{app, light_at, lit, Hints, Hold, LampWorld, LAMP, STONE};
use crate::light::LightSettings;
use crate::prelude::*;
use crate::test::update_until;

pub(super) const LEAVES: u8 = 4;
/// Glass that drops no light.
pub(super) const GLASS: u8 = 5;
/// Glass that drops light by 2 levels for each voxel crossed.
pub(super) const DIM_GLASS: u8 = 6;
/// Glass coloured red that drops red light by 1 level, and green and blue by
/// more.
pub(super) const RED_GLASS: u8 = 7;
/// Water that drops light by 0.2 levels for each voxel crossed.
pub(super) const WATER: u8 = 8;
/// Glass of another texture that drops no light, as [`GLASS`] does.
pub(super) const OTHER_GLASS: u8 = 9;

/// The levels by which each translucent material of these scenes drops light
/// for each voxel crossed.
pub(super) fn drop_of(material: u8) -> Option<f32> {
    match material {
        LEAVES => Some(1.0),
        GLASS | OTHER_GLASS => Some(0.0),
        DIM_GLASS => Some(2.0),
        RED_GLASS => Some(1.0),
        WATER => Some(0.2),
        _ => None,
    }
}

/// The translucent materials of these scenes, declared as a world declares
/// them.
pub(super) fn translucent() -> Vec<(u8, Translucency)> {
    vec![
        (
            LEAVES,
            Translucency::cutout().with_light_filter(LightFilter::dim(1.0)),
        ),
        (GLASS, Translucency::blended()),
        (OTHER_GLASS, Translucency::cutout()),
        (
            DIM_GLASS,
            Translucency::blended().with_light_filter(LightFilter::dim(2.0)),
        ),
        (
            RED_GLASS,
            Translucency::blended().with_light_filter(
                LightFilter::dim(1.0).with_color(Color::linear_rgb(1.0, 0.3, 0.3)),
            ),
        ),
        (
            WATER,
            Translucency::blended().with_light_filter(LightFilter::dim(0.2)),
        ),
    ]
}

pub(super) type SceneFn = fn(IVec3) -> WorldVoxel;

/// Stone ground below y = 4, a stone overhang from y = 20 to 24 over part of
/// it, a canopy of leaves from y = 28 to 31 on stone trunks, and a floating
/// island of leaves.
fn canopy(p: IVec3) -> WorldVoxel {
    let overhang =
        (0..20).contains(&p.x) && (20..24).contains(&p.y) && (-8..24).contains(&p.z);
    let canopy =
        (24..56).contains(&p.x) && (28..31).contains(&p.y) && (-12..40).contains(&p.z);
    let trunk = [(30, 0), (44, 20), (36, 34)]
        .iter()
        .any(|(x, z)| p.x == *x && p.z == *z && (4..28).contains(&p.y));
    let island =
        (-24..-12).contains(&p.x) && (40..46).contains(&p.y) && (-20..-8).contains(&p.z);
    if p.y < 4 || overhang || trunk {
        WorldVoxel::Solid(STONE)
    } else if canopy || island {
        WorldVoxel::Solid(LEAVES)
    } else {
        WorldVoxel::Air
    }
}

/// A hall of air inside stone up to y = 40, from x = 0 to 24, with a window
/// in its wall at x = 24 to 26 onto open ground beyond: a pane of dimming
/// glass behind a pane of clear glass.
pub(super) fn hall(p: IVec3) -> WorldVoxel {
    let inside =
        (0..24).contains(&p.x) && (4..16).contains(&p.y) && (0..24).contains(&p.z);
    let window = (6..12).contains(&p.y) && (8..16).contains(&p.z);
    let block = p.x < 26 && p.y < 40;
    if p.y < 4 {
        WorldVoxel::Solid(STONE)
    } else if inside {
        WorldVoxel::Air
    } else if window && p.x == 24 {
        WorldVoxel::Solid(DIM_GLASS)
    } else if window && p.x == 25 {
        WorldVoxel::Solid(GLASS)
    } else if block {
        WorldVoxel::Solid(STONE)
    } else {
        WorldVoxel::Air
    }
}

/// Two stone boxes in air, each holding a lamp, with a wall facing +x of
/// glass: clear glass for the box at z = 0 to 12, and dimming glass for the
/// one at z = 18 to 30.
pub(super) fn lamps_behind_glass(p: IVec3) -> WorldVoxel {
    let in_box = |z0: i32| {
        (0..12).contains(&p.x) && (8..20).contains(&p.y) && (z0..z0 + 12).contains(&p.z)
    };
    let hollow = |z0: i32| {
        (1..11).contains(&p.x)
            && (9..19).contains(&p.y)
            && (z0 + 1..z0 + 11).contains(&p.z)
    };
    for (z0, glass) in [(0, GLASS), (18, DIM_GLASS)] {
        if p == IVec3::new(4, 13, z0 + 6) {
            return WorldVoxel::Solid(LAMP);
        }
        if hollow(z0) {
            return WorldVoxel::Air;
        }
        if in_box(z0) {
            return WorldVoxel::Solid(if p.x == 11 { glass } else { STONE });
        }
    }
    WorldVoxel::Air
}

/// [`lamps_behind_glass`] with air in place of the clear glass.
pub(super) fn lamps_behind_an_opening(p: IVec3) -> WorldVoxel {
    match lamps_behind_glass(p) {
        WorldVoxel::Solid(GLASS) => WorldVoxel::Air,
        voxel => voxel,
    }
}

/// [`hall`] with stone in place of its glass.
pub(super) fn walled_hall(p: IVec3) -> WorldVoxel {
    match hall(p) {
        WorldVoxel::Solid(GLASS | DIM_GLASS) => WorldVoxel::Solid(STONE),
        voxel => voxel,
    }
}

/// The top step of `precision`: 15 at 16 levels, 255 at 256.
pub(super) fn top_of(precision: LightPrecision) -> u32 {
    match precision {
        LightPrecision::Steps16 => 15,
        LightPrecision::Steps256 => 255,
    }
}

/// What a scene lights: sky light, or voxel light from its lamps.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) enum Kind {
    Sky,
    Voxel,
}

/// The light config of a world lit by `kind` at `reach` and `precision`.
pub(super) fn light_of(
    kind: Kind,
    reach: u8,
    precision: LightPrecision,
) -> LightPropagation {
    match kind {
        Kind::Sky => LightPropagation {
            precision,
            ..sky_light(Sky::default(), reach)
        },
        Kind::Voxel => LightPropagation {
            precision,
            voxel_reach: reach,
            ..lit(LightShape::Round)
        },
    }
}

/// The reference light of `scene` lit by `kind` at `reach` and `precision`,
/// through the filters of [`drop_of`] if `filtered`, over the chunks around
/// the origin, worked out once per case.
pub(super) fn reference(
    name: &'static str,
    scene: SceneFn,
    kind: Kind,
    reach: u8,
    precision: LightPrecision,
    filtered: bool,
) -> Arc<Reference> {
    let drops = if filtered { drop_of } else { |_| None };
    reference_with(name, scene, kind, reach, precision, drops)
}

/// [`reference`] through the filters of `drops`, the levels each
/// translucent material drops for each voxel crossed. Cases are told apart
/// by `name` and by whether `drops` gives glass a filter, so each other set
/// of drops needs a name of its own.
pub(super) fn reference_with(
    name: &'static str,
    scene: SceneFn,
    kind: Kind,
    reach: u8,
    precision: LightPrecision,
    drops: fn(u8) -> Option<f32>,
) -> Arc<Reference> {
    type Key = (&'static str, Kind, u8, u32, bool);
    static REFERENCES: OnceLock<Mutex<HashMap<Key, Arc<Reference>>>> = OnceLock::new();
    let top = top_of(precision);
    let key = (name, kind, reach, top, drops(GLASS).is_some());
    let references = REFERENCES.get_or_init(Default::default);
    if let Some(reference) = references.lock().unwrap().get(&key) {
        return reference.clone();
    }
    let margin = IVec3::splat(reach as i32 + 1);
    let (min, max) = (IVec3::splat(-32) - margin, IVec3::splat(64) + margin);
    let filter = drops;
    let reference = Arc::new(match kind {
        Kind::Sky => Reference::sky_light_through(
            top,
            min,
            max,
            reach as u32,
            LightShape::Round,
            &Sky::default(),
            scene,
            filter,
        ),
        Kind::Voxel => Reference::voxel_light_through(
            top,
            min,
            max,
            reach as u32,
            LightShape::Round,
            scene,
            |material| (material == LAMP).then_some(15.0),
            filter,
        ),
    });
    references.lock().unwrap().insert(key, reference.clone());
    reference
}

/// The chunks around the origin whose whole 3×3×3 box is spawned in `app`.
pub(super) fn fully_loaded(app: &mut App) -> Vec<IVec3> {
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

/// The level `levels` read for `kind`, in steps of `precision`.
pub(super) fn steps(levels: LightLevels, kind: Kind, precision: LightPrecision) -> u32 {
    let level = match kind {
        Kind::Sky => levels.sky,
        Kind::Voxel => levels.voxel,
    };
    (level * top_of(precision) as f32 / 15.0).round() as u32
}

/// Fails unless every voxel of the fully loaded chunks around the origin in
/// `app` holds the light of `reference`.
pub(super) fn assert_matches(
    app: &mut App,
    reference: &Reference,
    kind: Kind,
    precision: LightPrecision,
    when: &str,
) {
    let mut wrong = Vec::new();
    for chunk in fully_loaded(app) {
        for (p, levels) in chunk_light(app, chunk).expect("the light of the chunk") {
            let expected = match kind {
                Kind::Sky => reference.sky_at(p),
                Kind::Voxel => reference.voxel_at(p),
            } as u32;
            let read = steps(levels, kind, precision);
            if read != expected {
                wrong.push((p, read, expected));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} voxels differ from the reference {when}, such as {:?}",
        wrong.len(),
        &wrong[..wrong.len().min(8)]
    );
}

/// Streams `scene` lit by `kind` at `reach` and `precision`, with the
/// translucent materials of [`translucent`] declared, holding back the chunk
/// at `held` until everything else has settled. Then checks every chunk
/// around the origin whose whole box is loaded against the reference.
fn settles_on_the_reference(
    name: &'static str,
    scene: SceneFn,
    kind: Kind,
    reach: u8,
    precision: LightPrecision,
    held: Option<IVec3>,
) {
    let _holding = held.map(|_| Hold::exclusive());
    let reference = reference(name, scene, kind, reach, precision, true);
    let hold = held.map(Hold::new);
    let mut app = app(LampWorld {
        scene: Arc::new(scene),
        light: Some(light_of(kind, reach, precision)),
        translucent: translucent(),
        hold: hold.clone(),
        ..default()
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
    assert_matches(&mut app, &reference, kind, precision, &when);
}

/// Runs [`settles_on_the_reference`] at reach 14 and at the default reach of
/// `kind`, at both precisions, under normal streaming, and then with each of
/// `held` held back.
fn settles_in_every_case(name: &'static str, scene: SceneFn, kind: Kind, held: &[IVec3]) {
    let reaches = [14, 30];
    for reach in reaches {
        for precision in [LightPrecision::Steps16, LightPrecision::Steps256] {
            settles_on_the_reference(name, scene, kind, reach, precision, None);
        }
    }
    for (i, chunk) in held.iter().enumerate() {
        let reach = reaches[i % reaches.len()];
        settles_on_the_reference(
            name,
            scene,
            kind,
            reach,
            LightPrecision::Steps16,
            Some(*chunk),
        );
    }
    settles_on_the_reference(
        name,
        scene,
        kind,
        30,
        LightPrecision::Steps256,
        held.first().copied(),
    );
}

#[test]
fn sky_light_spreads_through_a_canopy_of_leaves_and_an_island_of_leaves_as_the_reference_says(
) {
    settles_in_every_case("canopy", canopy, Kind::Sky, &[IVec3::ZERO, IVec3::X]);
}

#[test]
fn sky_light_comes_through_a_side_window_into_a_hall_as_the_reference_says() {
    settles_in_every_case("hall", hall, Kind::Sky, &[IVec3::ZERO, IVec3::Y]);
}

#[test]
fn a_lamp_lights_the_room_beyond_clear_and_dimming_glass_as_the_reference_says() {
    settles_in_every_case(
        "lamps",
        lamps_behind_glass,
        Kind::Voxel,
        &[IVec3::ZERO, IVec3::X],
    );
}

#[test]
fn a_world_that_declares_no_translucent_material_lights_glass_as_stone() {
    for kind in [Kind::Sky, Kind::Voxel] {
        let (name, scene): (&'static str, SceneFn) = match kind {
            Kind::Sky => ("hall", hall),
            Kind::Voxel => ("lamps", lamps_behind_glass),
        };
        let precision = LightPrecision::Steps16;
        let reference = reference(name, scene, kind, 14, precision, false);
        let mut app = settled(LampWorld {
            scene: Arc::new(scene),
            light: Some(light_of(kind, 14, precision)),
            ..default()
        });
        assert_matches(&mut app, &reference, kind, precision, "with no declaration");
    }
}

#[test]
fn glass_that_drops_nothing_passes_voxel_light_exactly_as_air_does() {
    let world = |scene: SceneFn| LampWorld {
        scene: Arc::new(scene),
        light: Some(light_of(Kind::Voxel, 14, LightPrecision::Steps16)),
        translucent: translucent(),
        ..default()
    };
    let mut glass = settled(world(lamps_behind_glass));
    let mut opening = settled(world(lamps_behind_an_opening));
    let mut lit_glass = 0;
    for chunk in fully_loaded(&mut glass) {
        let through_glass = chunk_light(&mut glass, chunk).expect("light");
        let through_air = chunk_light(&mut opening, chunk).expect("light");
        for ((p, glass_levels), (_, air_levels)) in through_glass.iter().zip(&through_air)
        {
            assert_eq!(glass_levels.voxel, air_levels.voxel, "at {p}");
            if lamps_behind_glass(*p) == WorldVoxel::Solid(GLASS)
                && glass_levels.voxel > 0.0
            {
                lit_glass += 1;
            }
        }
    }
    // The glass itself holds the light leaving it, as the air did.
    assert!(lit_glass > 0);
}

#[test]
fn a_chunk_with_no_light_filter_in_its_light_box_lights_as_without_translucency() {
    let light = light_of(Kind::Sky, 30, LightPrecision::Steps16);
    // A block of dimming glass in the chunks at x = 2, beyond the light boxes
    // of the chunks at x = 0 and below.
    let block = |p: IVec3| {
        (70..74).contains(&p.x) && (4..20).contains(&p.y) && (0..10).contains(&p.z)
    };
    let glass_block = move |p: IVec3| {
        if block(p) {
            WorldVoxel::Solid(DIM_GLASS)
        } else {
            walled_hall(p)
        }
    };
    let stone_block = move |p: IVec3| {
        if block(p) {
            WorldVoxel::Solid(STONE)
        } else {
            walled_hall(p)
        }
    };
    let mut glass = settled(LampWorld {
        scene: Arc::new(glass_block),
        light: Some(light.clone()),
        translucent: translucent(),
        ..default()
    });
    let mut stone = settled(LampWorld {
        scene: Arc::new(stone_block),
        light: Some(light),
        ..default()
    });
    let chunks: Vec<IVec3> = fully_loaded(&mut glass)
        .into_iter()
        .filter(|chunk| chunk.x <= 0)
        .collect();
    for chunk in chunks {
        assert_eq!(
            chunk_light(&mut glass, chunk),
            chunk_light(&mut stone, chunk),
            "in {chunk}"
        );
    }
}

#[test]
fn sky_light_behind_a_coloured_filter_reads_the_level_of_its_dim_alone() {
    let red = |p: IVec3| match hall(p) {
        WorldVoxel::Solid(DIM_GLASS) => WorldVoxel::Solid(RED_GLASS),
        voxel => voxel,
    };
    let leaves = |p: IVec3| match hall(p) {
        WorldVoxel::Solid(DIM_GLASS) => WorldVoxel::Solid(LEAVES),
        voxel => voxel,
    };
    let world = |scene: fn(IVec3) -> WorldVoxel| LampWorld {
        scene: Arc::new(scene),
        light: Some(light_of(Kind::Sky, 30, LightPrecision::Steps16)),
        translucent: translucent(),
        ..default()
    };
    let mut red_app = settled(world(red));
    let mut leaves_app = settled(world(leaves));
    for chunk in fully_loaded(&mut red_app) {
        let red_light = chunk_light(&mut red_app, chunk).expect("light");
        let leaves_light = chunk_light(&mut leaves_app, chunk).expect("light");
        for ((p, red), (_, leaves)) in red_light.iter().zip(&leaves_light) {
            assert_eq!(red.sky, leaves.sky, "at {p}");
        }
    }
}

#[test]
fn with_sky_fill_light_behind_glass_is_never_brighter_than_the_reference() {
    let fill = SkyFill::default();
    for precision in [LightPrecision::Steps16, LightPrecision::Steps256] {
        let light = LightPropagation {
            precision,
            sky_fill: Some(fill.clone()),
            ..sky_light(Sky::default(), 30)
        };
        let mut app = settled(LampWorld {
            scene: Arc::new(hall),
            light: Some(light.clone()),
            translucent: translucent(),
            ..default()
        });
        let known: Vec<IVec3> = {
            let settings = app.world().resource::<LightSettings<LampWorld>>();
            let known = settings.fill_cells.read().keys().copied().collect();
            known
        };
        let chunks = fully_loaded(&mut app);
        let reference = fill_reference_through(
            top_of(precision),
            &chunks,
            &known,
            30,
            LightShape::Round,
            &Sky::default(),
            &fill,
            hall,
            drop_of,
        );
        let mut lit_behind_glass = 0;
        for chunk in chunks {
            for (p, levels) in chunk_light(&mut app, chunk).expect("light") {
                let read = steps(levels, Kind::Sky, precision);
                assert!(
                    read <= reference[&p] as u32,
                    "{read} at {p} is brighter than {} at {precision:?}",
                    reference[&p]
                );
                if p.x < 24 && hall(p) == WorldVoxel::Air && read > 0 {
                    lit_behind_glass += 1;
                }
            }
        }
        assert!(lit_behind_glass > 0, "no light comes in through the window");
    }
}

#[test]
fn light_at_reads_the_light_a_translucent_voxel_holds() {
    let mut app = settled(LampWorld {
        scene: Arc::new(lamps_behind_glass),
        light: Some(light_of(Kind::Voxel, 14, LightPrecision::Steps16)),
        translucent: translucent(),
        ..default()
    });
    // The clear glass beside the lit air inside its box holds what the air
    // beside it would, and stone beside the glass holds nothing.
    let glass = light_at(&mut app, IVec3::new(11, 13, 6)).expect("light");
    let inside = light_at(&mut app, IVec3::new(10, 13, 6)).expect("light");
    assert_eq!(glass.voxel, inside.voxel - 1.0);
    assert_eq!(
        light_at(&mut app, IVec3::new(0, 13, 6))
            .expect("light")
            .voxel,
        0.0
    );
}

/// Every voxel where `from` and `to` differ, with the voxel of `to`, around
/// the origin.
pub(super) fn edits_between(from: SceneFn, to: SceneFn) -> Vec<(IVec3, WorldVoxel)> {
    let mut edits = Vec::new();
    for z in -32..64 {
        for y in -32..64 {
            for x in -32..64 {
                let p = IVec3::new(x, y, z);
                if from(p) != to(p) {
                    edits.push((p, to(p)));
                }
            }
        }
    }
    edits
}

#[test]
fn placing_glass_and_taking_it_out_again_settles_on_the_reference() {
    let cases: [(&'static str, &'static str, Kind, SceneFn, SceneFn); 2] = [
        ("walled hall", "hall", Kind::Sky, walled_hall, hall),
        (
            "lamps behind an opening",
            "lamps",
            Kind::Voxel,
            lamps_behind_an_opening,
            lamps_behind_glass,
        ),
    ];
    for (before_name, glazed_name, kind, before, glazed) in cases {
        let precision = LightPrecision::Steps16;
        let mut app = settled(LampWorld {
            scene: Arc::new(before),
            light: Some(light_of(kind, 30, precision)),
            translucent: translucent(),
            ..default()
        });
        set_voxels(&mut app, &edits_between(before, glazed));
        settle(&mut app, "the glass to relight");
        let reference_glazed = reference(glazed_name, glazed, kind, 30, precision, true);
        assert_matches(
            &mut app,
            &reference_glazed,
            kind,
            precision,
            "with glass placed",
        );

        set_voxels(&mut app, &edits_between(glazed, before));
        settle(&mut app, "the undo to relight");
        let reference_before = reference(before_name, before, kind, 30, precision, true);
        assert_matches(
            &mut app,
            &reference_before,
            kind,
            precision,
            "after the undo",
        );
    }
}

/// A room of stone walls on stone ground, from x and z = 0 to 24 and up to
/// y = 16, under a roof of clear glass.
fn glass_roof(p: IVec3) -> WorldVoxel {
    let room = (0..24).contains(&p.x) && p.y < 17 && (0..24).contains(&p.z);
    let inside =
        (1..23).contains(&p.x) && (4..16).contains(&p.y) && (1..23).contains(&p.z);
    if p.y < 4 {
        WorldVoxel::Solid(STONE)
    } else if inside {
        WorldVoxel::Air
    } else if room && p.y == 16 {
        WorldVoxel::Solid(GLASS)
    } else if room {
        WorldVoxel::Solid(STONE)
    } else {
        WorldVoxel::Air
    }
}

/// Stone ground below y = 4 under a canopy of leaves four voxels thick
/// from y = `low`, over x and z from -8 to 48, on a stone trunk.
fn canopy_at(p: IVec3, low: i32) -> WorldVoxel {
    let over = (-8..48).contains(&p.x) && (-8..48).contains(&p.z);
    let trunk = p.x == 4 && p.z == 4 && (4..low).contains(&p.y);
    if p.y < 4 || trunk {
        WorldVoxel::Solid(STONE)
    } else if over && (low..low + 4).contains(&p.y) {
        WorldVoxel::Solid(LEAVES)
    } else {
        WorldVoxel::Air
    }
}

/// [`canopy_at`] with its leaves from y = 20, in the chunk of the ground.
pub(super) fn low_canopy(p: IVec3) -> WorldVoxel {
    canopy_at(p, 20)
}

/// [`canopy_at`] with its leaves from y = 62, across the top of the chunks
/// above the ground.
pub(super) fn tall_canopy(p: IVec3) -> WorldVoxel {
    canopy_at(p, 62)
}

/// [`low_canopy`] without its leaves.
pub(super) fn bare_trunk(p: IVec3) -> WorldVoxel {
    match low_canopy(p) {
        WorldVoxel::Solid(LEAVES) => WorldVoxel::Air,
        voxel => voxel,
    }
}

/// A lake 50 voxels deep, from y = 4 to 54 over x and z from -40 to 104, on
/// stone ground.
fn deep_lake(p: IVec3) -> WorldVoxel {
    let lake = (-40..104).contains(&p.x) && (-40..104).contains(&p.z);
    if p.y < 4 {
        WorldVoxel::Solid(STONE)
    } else if lake && p.y < 54 {
        WorldVoxel::Solid(WATER)
    } else {
        WorldVoxel::Air
    }
}

/// Stone ground below y = 4, under a layer of water filling the chunk
/// positions at y = 3, from y = 96 to 128.
pub(super) fn water_layer(p: IVec3) -> WorldVoxel {
    if p.y < 4 {
        WorldVoxel::Solid(STONE)
    } else if (96..128).contains(&p.y) {
        WorldVoxel::Solid(WATER)
    } else {
        WorldVoxel::Air
    }
}

/// Settles `scene` lit by sky light at `reach`, with the translucent
/// materials of [`translucent`] declared.
pub(super) fn settled_sky(scene: SceneFn, reach: u8) -> App {
    settled(LampWorld {
        scene: Arc::new(scene),
        light: Some(light_of(Kind::Sky, reach, LightPrecision::Steps16)),
        translucent: translucent(),
        ..default()
    })
}

#[test]
fn a_glass_roof_lights_the_floor_under_it_at_full_strength() {
    settles_in_every_case(
        "glass roof",
        glass_roof,
        Kind::Sky,
        &[IVec3::ZERO, IVec3::Y],
    );
    for reach in [14, 30] {
        let mut app = settled_sky(glass_roof, reach);
        let floor = levels(&mut app, IVec3::new(12, 4, 12));
        assert_eq!(floor.sky, 15.0, "at reach {reach}");
        assert!(floor.direct_sky(), "at reach {reach}");
    }
}

#[test]
fn under_four_leaves_the_floor_takes_the_summed_drop_rounded_once_however_tall_the_trees()
{
    settles_in_every_case("tall canopy", tall_canopy, Kind::Sky, &[IVec3::Y]);
    for scene in [low_canopy as SceneFn, tall_canopy] {
        for reach in [14, 30] {
            let mut app = settled_sky(scene, reach);
            // Four levels dropped once: 4 rounds at reach 14, and 8 rounds
            // at reach 30, each leaving level 11.
            let floor = levels(&mut app, IVec3::new(24, 4, 24));
            assert_eq!(floor.sky, 11.0, "at reach {reach}");
            assert!(!floor.direct_sky(), "at reach {reach}");
        }
    }
}

#[test]
fn under_50_voxels_of_water_direct_sky_drops_10_levels() {
    settles_in_every_case("deep lake", deep_lake, Kind::Sky, &[IVec3::ZERO, IVec3::Y]);
    for reach in [14, 30] {
        let mut app = settled_sky(deep_lake, reach);
        // Each voxel drops 0.2 levels, which alone would round to no round
        // at all. Summed over 50 voxels, the column drops 10 levels.
        let bed = levels(&mut app, IVec3::new(32, 4, 32));
        assert_eq!(bed.sky, 5.0, "at reach {reach}");
        // Two voxels down, 0.4 levels rounds to nothing at reach 14.
        let near_top = levels(&mut app, IVec3::new(32, 52, 32));
        assert_eq!(near_top.sky, if reach == 14 { 15.0 } else { 14.0 });
    }
}

#[test]
fn direct_sky_is_false_under_a_dimmed_column_and_true_under_clear_glass() {
    let mut leaves = settled_sky(low_canopy, 14);
    assert!(!levels(&mut leaves, IVec3::new(24, 4, 24)).direct_sky());
    assert!(levels(&mut leaves, IVec3::new(60, 4, 60)).direct_sky());
    let mut glass = settled_sky(glass_roof, 14);
    assert!(levels(&mut glass, IVec3::new(12, 4, 12)).direct_sky());
}

#[test]
fn a_uniform_translucent_fill_hint_counts_as_32_voxels_of_its_filter_in_each_column() {
    let hints: Hints = Arc::new(|position: IVec3| {
        if position.y == 3 {
            FillHint::Uniform(WorldVoxel::Solid(WATER))
        } else {
            FillHint::Unknown
        }
    });
    for reach in [14, 30] {
        let precision = LightPrecision::Steps16;
        let mut app = settled(LampWorld {
            scene: Arc::new(water_layer),
            light: Some(light_of(Kind::Sky, reach, precision)),
            translucent: translucent(),
            hints: Some(hints.clone()),
            ..default()
        });
        let reference = reference(
            "water layer",
            water_layer,
            Kind::Sky,
            reach,
            precision,
            true,
        );
        assert_matches(
            &mut app,
            &reference,
            Kind::Sky,
            precision,
            "under a hinted layer",
        );
        // 32 voxels at 0.2 levels drop 6.4 levels: 6 rounds at reach 14 and
        // 13 at reach 30, each leaving level 9.
        assert_eq!(
            levels(&mut app, IVec3::new(8, 4, 8)).sky,
            9.0,
            "at reach {reach}"
        );
    }
}

#[test]
fn placing_leaves_under_the_sky_flips_columns_by_their_drop_and_its_undo_flips_them_back()
{
    let precision = LightPrecision::Steps16;
    for reach in [14, 30] {
        let mut app = settled_sky(bare_trunk, reach);
        set_voxels(&mut app, &edits_between(bare_trunk, low_canopy));
        settle(&mut app, "the leaves to relight");
        let leafy =
            reference("canopy edit", low_canopy, Kind::Sky, reach, precision, true);
        assert_matches(&mut app, &leafy, Kind::Sky, precision, "with leaves placed");
        assert_eq!(levels(&mut app, IVec3::new(24, 4, 24)).sky, 11.0);

        set_voxels(&mut app, &edits_between(low_canopy, bare_trunk));
        settle(&mut app, "the undo to relight");
        let bare = reference("bare trunk", bare_trunk, Kind::Sky, reach, precision, true);
        assert_matches(&mut app, &bare, Kind::Sky, precision, "after the undo");
        assert_eq!(levels(&mut app, IVec3::new(24, 4, 24)).sky, 15.0);
    }
}

#[test]
fn forgetting_the_sky_record_under_light_filters_gives_the_same_light() {
    for scene in [tall_canopy as SceneFn, water_layer] {
        let mut normal = settled_sky(scene, 30);
        // The record is emptied every frame, so nothing a chunk or a probe
        // adds stays in it.
        let mut emptied = app(LampWorld {
            scene: Arc::new(scene),
            light: Some(light_of(Kind::Sky, 30, LightPrecision::Steps16)),
            translucent: translucent(),
            ..default()
        });
        emptied.add_systems(Last, |settings: Res<LightSettings<LampWorld>>| {
            settings.record.lock().unwrap().forget_all();
        });
        update_until(&mut emptied, "the world to settle", |app| {
            settled_but(app, None)
        });
        for chunk in fully_loaded(&mut normal) {
            assert_eq!(
                chunk_light(&mut emptied, chunk),
                chunk_light(&mut normal, chunk),
                "in {chunk}"
            );
        }
    }
}

/// Stone ground below y = -40, under a layer of water that fills the chunk
/// positions at y = 1, from y = 32 to 64, over chunks of air.
fn water_over_air(p: IVec3) -> WorldVoxel {
    if p.y < -40 {
        WorldVoxel::Solid(STONE)
    } else if (32..64).contains(&p.y) {
        WorldVoxel::Solid(WATER)
    } else {
        WorldVoxel::Air
    }
}

#[test]
fn making_water_opaque_or_translucent_again_settles_on_the_light_of_a_fresh_world() {
    let with_water = translucent();
    let without_water: Vec<(u8, Translucency)> = translucent()
        .into_iter()
        .filter(|(material, _)| *material != WATER)
        .collect();
    for (from, to) in [
        (with_water.clone(), without_water.clone()),
        (without_water, with_water),
    ] {
        // The chunks of air under the water hold no solid voxel, so they
        // don't generate again, and only the sky record tells them what the
        // water above them is now.
        let world = |translucent| LampWorld {
            scene: Arc::new(water_over_air),
            light: Some(light_of(Kind::Sky, 30, LightPrecision::Steps16)),
            translucent,
            ..default()
        };
        let mut fresh = settled(world(to.clone()));
        let mut app = settled(world(from));
        app.world_mut().resource_mut::<LampWorld>().translucent = to.clone();
        settle(&mut app, "the change of the translucent materials");
        let water = to.iter().any(|(material, _)| *material == WATER);
        for chunk in fully_loaded(&mut fresh) {
            assert_eq!(
                chunk_light(&mut app, chunk),
                chunk_light(&mut fresh, chunk),
                "in {chunk}, with water translucent: {water}"
            );
        }
    }
}
