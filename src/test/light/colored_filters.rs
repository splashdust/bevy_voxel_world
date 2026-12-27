//! Tests of voxel light through light filters with a colour: lamps behind
//! red glass, behind two panes of different colours, and behind filters that
//! block a component or all light. Each is held against the reference flood,
//! in level and colour, through the light the world view holds.
//!
//! Sky light is off in every test, so only voxel light is compared.

use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock};

use bevy::prelude::*;
use bevy::render::render_resource::AsBindGroup;

use super::super::{chunk_materials, DefaultVoxelMaterial};
use super::edits::{framed_update, set_voxels};
use super::mixing::STEP;
use super::reference::{RefFilter, Reference};
use super::sky_light::{around_origin, chunk_light, settled, settled_but, spawned};
use super::voxel_light::{app, light_at, lit, Hold, LampWorld, LAMP, STONE};
use crate::grid::GridKey;
use crate::light::solver::ChunkLight;
use crate::light::LightSettings;
use crate::prelude::*;
use crate::rendering::VoxelWorldMaterial;
use crate::test::update_until;

const GREEN_LAMP: u8 = 4;
/// Red glass that drops no light: `srgb(1.0, 0.5, 0.5)`.
const RED_GLASS: u8 = 10;
/// Pale blue glass that dims light by 1 level.
const BLUE_GLASS: u8 = 11;
/// Yellow glass, which blocks blue light.
const YELLOW_GLASS: u8 = 12;
/// Black glass, which blocks all light.
const BLACK_GLASS: u8 = 13;

/// The dim and the colour, in linear RGB, of each light filter of these
/// scenes.
fn filter_of(material: u8) -> Option<(f32, Color)> {
    match material {
        RED_GLASS => Some((0.0, Color::srgb(1.0, 0.5, 0.5))),
        BLUE_GLASS => Some((1.0, Color::srgb(0.6, 0.8, 1.0))),
        YELLOW_GLASS => Some((0.0, Color::linear_rgb(1.0, 1.0, 0.0))),
        BLACK_GLASS => Some((0.0, Color::BLACK)),
        _ => None,
    }
}

/// The light filters of [`filter_of`] as the reference reads them.
fn reference_filter(material: u8) -> Option<RefFilter> {
    filter_of(material).map(|(dim, color)| {
        let color = color.to_linear();
        (dim, [color.red, color.green, color.blue])
    })
}

/// The translucent materials of these scenes, declared as a world declares
/// them.
fn translucent() -> Vec<(u8, Translucency)> {
    [RED_GLASS, BLUE_GLASS, YELLOW_GLASS, BLACK_GLASS]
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

/// The emissive materials of these scenes: a white lamp and a green lamp,
/// both at level 15.
fn emission(material: u8) -> Option<(f32, LinearRgba)> {
    match material {
        LAMP => Some((15.0, LinearRgba::WHITE)),
        GREEN_LAMP => Some((15.0, LinearRgba::GREEN)),
        _ => None,
    }
}

fn emissive() -> Vec<(u8, Emission)> {
    [LAMP, GREEN_LAMP]
        .into_iter()
        .map(|material| {
            let (level, color) = emission(material).unwrap();
            (material, Emission::level(level).with_color(color))
        })
        .collect()
}

type SceneFn = fn(IVec3) -> WorldVoxel;

/// A stone box in air from `z0` to `z0 + 12`, holding `lamp`, whose wall
/// facing +x is made of `panes`, one voxel thick each, from x = 11 out.
/// Returns `None` outside the box.
fn glass_box(p: IVec3, z0: i32, lamp: u8, panes: &[u8]) -> Option<WorldVoxel> {
    let wall = 11 + panes.len() as i32;
    let in_box = (0..wall).contains(&p.x)
        && (8..20).contains(&p.y)
        && (z0..z0 + 12).contains(&p.z);
    if !in_box {
        return None;
    }
    if p == IVec3::new(4, 13, z0 + 6) {
        return Some(WorldVoxel::Solid(lamp));
    }
    let hollow = (1..11).contains(&p.x)
        && (9..19).contains(&p.y)
        && (z0 + 1..z0 + 11).contains(&p.z);
    if hollow {
        return Some(WorldVoxel::Air);
    }
    let pane = (p.x - 11).max(0) as usize;
    Some(WorldVoxel::Solid(match panes.get(pane) {
        Some(glass) if p.x >= 11 => *glass,
        _ => STONE,
    }))
}

/// A white lamp behind a wall of red glass, and a green lamp behind one
/// beside it.
pub(super) fn lamps_behind_red_glass(p: IVec3) -> WorldVoxel {
    glass_box(p, 0, LAMP, &[RED_GLASS])
        .or_else(|| glass_box(p, 18, GREEN_LAMP, &[RED_GLASS]))
        .unwrap_or(WorldVoxel::Air)
}

/// The reference light of `scene` at `reach` and `precision`, over the
/// chunks around the origin, worked out once per case.
pub(super) fn reference(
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
    let reference = Arc::new(Reference::colored_voxel_light_through(
        top,
        min,
        max,
        reach as u32,
        LightShape::Round,
        scene,
        |material| {
            emission(material)
                .map(|(level, color)| (level, color.to_f32_array_no_alpha()))
        },
        reference_filter,
    ));
    references.lock().unwrap().insert(key, reference.clone());
    reference
}

/// The top step of `precision`: 15 at 16 levels, 255 at 256.
fn top_of(precision: LightPrecision) -> u32 {
    match precision {
        LightPrecision::Steps16 => 15,
        LightPrecision::Steps256 => 255,
    }
}

/// The world of `scene`, with voxel light at `reach` and `precision`.
pub(super) fn world(scene: SceneFn, reach: u8, precision: LightPrecision) -> LampWorld {
    LampWorld {
        scene: Arc::new(scene),
        light: Some(LightPropagation {
            precision,
            voxel_reach: reach,
            ..lit(LightShape::Round)
        }),
        emissive: emissive(),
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
/// `app` holds the level of `reference` exactly, and its light colour within
/// the step of the packing.
pub(super) fn assert_matches(
    app: &mut App,
    reference: &Reference,
    precision: LightPrecision,
    when: &str,
) {
    let mut wrong_levels = Vec::new();
    let mut wrong_colors = Vec::new();
    let mut tinted = 0;
    for chunk in fully_loaded(app) {
        for (p, levels) in chunk_light(app, chunk).expect("the light of the chunk") {
            let expected = reference.voxel_at(p) as u32;
            let read = (levels.voxel * top_of(precision) as f32 / 15.0).round() as u32;
            if read != expected {
                wrong_levels.push((p, read, expected));
                continue;
            }
            if read == 0 {
                continue;
            }
            let color = levels.voxel_color.to_f32_array_no_alpha();
            let want = reference.color_at(p);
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
        "{} levels differ from the reference {when}, such as {:?}",
        wrong_levels.len(),
        &wrong_levels[..wrong_levels.len().min(8)]
    );
    assert!(
        wrong_colors.is_empty(),
        "{} colours differ from the reference {when}, such as {:?}",
        wrong_colors.len(),
        &wrong_colors[..wrong_colors.len().min(8)]
    );
    assert!(tinted > 0, "no voxel is tinted {when}");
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
    assert_matches(&mut app, &reference, precision, &when);
}

/// Runs [`settles_on_the_reference`] at reach 14, the default reach of voxel
/// light, and at reach 30, which takes rows of two words in the kernel, at
/// both precisions, under normal streaming, and then with each of `held`
/// held back.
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
fn a_lamp_behind_red_glass_lights_the_room_beyond_red_as_the_reference_says() {
    settles_in_every_case(
        "red glass",
        lamps_behind_red_glass,
        &[IVec3::ZERO, IVec3::X],
    );
}

/// A white lamp behind a pane of red glass and a pane of pale blue glass,
/// and a green lamp behind the same panes the other way round.
pub(super) fn lamps_behind_two_panes(p: IVec3) -> WorldVoxel {
    glass_box(p, 0, LAMP, &[RED_GLASS, BLUE_GLASS])
        .or_else(|| glass_box(p, 18, GREEN_LAMP, &[BLUE_GLASS, RED_GLASS]))
        .unwrap_or(WorldVoxel::Air)
}

/// A white lamp behind yellow glass, which blocks blue, and one behind black
/// glass, which blocks all light.
fn lamps_behind_blocking_glass(p: IVec3) -> WorldVoxel {
    glass_box(p, 0, LAMP, &[YELLOW_GLASS])
        .or_else(|| glass_box(p, 18, LAMP, &[BLACK_GLASS]))
        .unwrap_or(WorldVoxel::Air)
}

#[test]
fn light_through_two_panes_of_different_colours_takes_both_as_the_reference_says() {
    settles_in_every_case(
        "two panes",
        lamps_behind_two_panes,
        &[IVec3::ZERO, IVec3::X],
    );
}

#[test]
fn a_filter_that_blocks_a_component_and_a_black_one_light_as_the_reference_says() {
    settles_in_every_case(
        "blocking glass",
        lamps_behind_blocking_glass,
        &[IVec3::ZERO, IVec3::X],
    );
}

#[test]
fn yellow_glass_passes_no_blue_and_black_glass_passes_no_light() {
    let mut app = settled(world(
        lamps_behind_blocking_glass,
        14,
        LightPrecision::Steps16,
    ));
    let beyond_yellow = light_at(&mut app, IVec3::new(13, 13, 6)).expect("light");
    assert!(beyond_yellow.voxel > 0.0);
    assert_eq!(beyond_yellow.voxel_color.blue, 0.0, "{beyond_yellow:?}");
    let beyond_black = light_at(&mut app, IVec3::new(13, 13, 24)).expect("light");
    assert_eq!(beyond_black.voxel, 0.0, "{beyond_black:?}");
}

#[test]
fn a_filter_colour_counts_only_by_its_hue_and_saturation_and_not_by_its_alpha() {
    let world_with = |color: Color| LampWorld {
        translucent: vec![(
            RED_GLASS,
            Translucency::blended()
                .with_light_filter(LightFilter::dim(0.0).with_color(color)),
        )],
        ..world(lamps_behind_red_glass, 14, LightPrecision::Steps16)
    };
    // Scaling happens in linear light, so a colour keeps its hue when it is
    // halved in linear light, not in sRGB.
    let mut bright = settled(world_with(Color::linear_rgb(1.0, 0.5, 0.5)));
    let mut dark = settled(world_with(Color::linear_rgba(0.5, 0.25, 0.25, 0.3)));
    for chunk in fully_loaded(&mut bright) {
        assert_eq!(
            chunk_light(&mut bright, chunk),
            chunk_light(&mut dark, chunk),
            "in {chunk}"
        );
    }
}

type LitMaterial = VoxelWorldMaterial<DefaultVoxelMaterial>;

#[test]
fn a_world_of_white_lamps_with_a_coloured_filter_carries_light_color() {
    let mut app = settled(LampWorld {
        emissive: vec![(LAMP, Emission::level(15.0))],
        ..world(lamps_behind_red_glass, 14, LightPrecision::Steps16)
    });
    let handles = chunk_materials::<LampWorld, LitMaterial>(&mut app);
    assert!(!handles.is_empty());
    let materials = app.world().resource::<Assets<LitMaterial>>();
    for handle in handles {
        let material = materials.get(&handle).unwrap();
        assert!(material.extension.bind_group_data().light_color);
    }
    let beyond = light_at(&mut app, IVec3::new(14, 13, 6)).expect("light");
    assert!(beyond.voxel > 0.0);
    assert!(beyond.voxel_color.green < 1.0, "{beyond:?}");
}

/// [`lamps_behind_red_glass`] with the white lamp walled in by stone in
/// front of its glass and the green lamp left out, so no light reaches any
/// red glass.
fn lamp_walled_from_red_glass(p: IVec3) -> WorldVoxel {
    if p.x == 10 && (0..12).contains(&p.z) && (8..20).contains(&p.y) {
        return WorldVoxel::Solid(STONE);
    }
    glass_box(p, 0, LAMP, &[RED_GLASS]).unwrap_or(WorldVoxel::Air)
}

/// The component runs, the runs of every light colour and the solves that
/// `app` has run so far.
fn runs(app: &App) -> (u64, u64, u64) {
    let counters = app
        .world()
        .resource::<LightSettings<LampWorld>>()
        .counters();
    (
        counters.component_runs.load(Ordering::Relaxed),
        counters.color_runs.load(Ordering::Relaxed),
        counters.solves.load(Ordering::Relaxed),
    )
}

#[test]
fn only_a_light_box_where_light_reaches_a_coloured_filter_pays_for_component_runs() {
    let walled = settled(world(
        lamp_walled_from_red_glass,
        14,
        LightPrecision::Steps16,
    ));
    let (component, _, _) = runs(&walled);
    assert_eq!(component, 0);

    let reached = settled(world(lamps_behind_red_glass, 14, LightPrecision::Steps16));
    let (component, color, solves) = runs(&reached);
    assert!(component > 0);
    // Two light colours, and at most the three component runs.
    assert!(color <= solves * (2 + 3), "{color} runs in {solves} solves");
}

/// The voxel of red glass that [`red_glass_with_a_hole`] digs out.
const HOLE: IVec3 = IVec3::new(11, 13, 6);

/// [`lamps_behind_red_glass`] with one voxel of the red glass in front of
/// the white lamp dug out.
fn red_glass_with_a_hole(p: IVec3) -> WorldVoxel {
    if p == HOLE {
        WorldVoxel::Air
    } else {
        lamps_behind_red_glass(p)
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
    let mut app = settled(world(lamps_behind_red_glass, 14, precision));
    let steps: [(WorldVoxel, &'static str, SceneFn); 2] = [
        (
            WorldVoxel::Air,
            "red glass with a hole",
            red_glass_with_a_hole,
        ),
        (
            WorldVoxel::Solid(RED_GLASS),
            "red glass",
            lamps_behind_red_glass,
        ),
    ];
    for (voxel, name, scene) in steps {
        let frames = frames_to_last_change(&mut app, voxel);
        assert!(
            frames <= 2,
            "setting {voxel:?} last changed light on frame {frames}"
        );
        let reference = reference(name, scene, 14, precision);
        assert_matches(&mut app, &reference, precision, &format!("in {name}"));
    }
}
