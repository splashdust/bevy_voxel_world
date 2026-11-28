//! Tests of emissive translucent voxels: crystals that glow and let light
//! through at once. The light of the world view is held against the
//! reference flood, and `light_at` and the slots are read as a game and the
//! shader read them.

use std::sync::Arc;

use bevy::prelude::*;

use super::mixing::{boxed, close, BLUE_LAMP, GREEN_LAMP, RED_LAMP, STEP};
use super::reference::Reference;
use super::sky_light::{chunk_light, settled, settled_but};
use super::voxel_light::{app, light_at, lit, Hold, LampWorld, LAMP, STONE};
use crate::prelude::*;
use crate::test::update_until;

/// A crystal of clear glass that glows blue at level 12.
const CRYSTAL: u8 = 9;
/// A crystal of glass dropping 2 levels for each voxel crossed, which glows
/// magenta at level 9.
const DIM_CRYSTAL: u8 = 10;
/// A crystal of red glass of `linear_rgb(1.0, 0.5, 0.5)` and no dim, which
/// glows magenta at level 12. Red light passes it as air does, blue light
/// passes it late, and white light hands off at it. So would its own
/// magenta light, had it passed the filter.
const RED_CRYSTAL: u8 = 11;

/// Each emissive material of the scenes, with its declared level and light
/// colour in linear RGB.
const EMISSION: [(u8, f32, [f32; 3]); 7] = [
    (LAMP, 15.0, [1.0, 1.0, 1.0]),
    (RED_LAMP, 15.0, [1.0, 0.0, 0.0]),
    (GREEN_LAMP, 15.0, [0.0, 1.0, 0.0]),
    (BLUE_LAMP, 15.0, [0.0, 0.0, 1.0]),
    (CRYSTAL, 12.0, [0.0, 0.0, 1.0]),
    (RED_CRYSTAL, 12.0, [1.0, 0.0, 1.0]),
    (DIM_CRYSTAL, 9.0, [1.0, 0.0, 1.0]),
];

fn emission_of(material: u8) -> Option<(f32, [f32; 3])> {
    EMISSION
        .iter()
        .find(|(emissive, _, _)| *emissive == material)
        .map(|(_, level, color)| (*level, *color))
}

/// The light filter of each translucent material of the scenes: the levels
/// it drops light by for each voxel crossed, and its colour in linear RGB.
fn filter_of(material: u8) -> Option<(f32, [f32; 3])> {
    match material {
        CRYSTAL => Some((0.0, [1.0; 3])),
        DIM_CRYSTAL => Some((2.0, [1.0; 3])),
        RED_CRYSTAL => Some((0.0, [1.0, 0.5, 0.5])),
        _ => None,
    }
}

/// The lamps and crystals of [`crystals_in_a_wall`], with [`CRYSTAL`]
/// standing for the crystal the scene sets in its place.
const SOURCES: [(IVec3, u8); 8] = [
    (IVec3::new(16, 12, 10), CRYSTAL),
    (IVec3::new(16, 20, 22), DIM_CRYSTAL),
    (IVec3::new(11, 12, 10), RED_LAMP),
    // Close enough that its light reaches the crystal before the crystal
    // gives off its own.
    (IVec3::new(14, 12, 10), BLUE_LAMP),
    // Close enough that its light leaves the dim crystal brighter than the
    // crystal glows.
    (IVec3::new(14, 20, 22), GREEN_LAMP),
    (IVec3::new(24, 6, 26), LAMP),
    // A white lamp at the end of the tunnel of [`in_the_block`], whose light
    // reaches the crystal at the bend in a round of three passes.
    (IVec3::new(1, 26, 4), LAMP),
    (IVec3::new(5, 26, 4), CRYSTAL),
];

/// Whether `p` is stone of a block from x = 0 to 8, y = 24 to 32 and z = 0 to
/// 8, through which a tunnel runs along x from its lamp to a crystal, then up
/// out of the block. Light from elsewhere turns the bend only through the
/// crystal.
fn in_the_block(p: IVec3) -> bool {
    let block = (0..8).contains(&p.x) && (24..32).contains(&p.y) && (0..8).contains(&p.z);
    let tunnel = p.z == 4
        && ((2..5).contains(&p.x) && p.y == 26 || p.x == 5 && (27..32).contains(&p.y));
    block && !tunnel
}

/// A stone wall filling the plane x = 16, with two crystals set in it as
/// windows, and the block of [`in_the_block`] with a third crystal inside.
/// Coloured lamps on the side of -x light the side of +x only through the
/// windows, and a white lamp on the side of +x lights the other side only
/// through them. `crystal` takes the place of each [`CRYSTAL`].
fn crystals_in_a_wall(p: IVec3, crystal: u8) -> WorldVoxel {
    if let Some((_, material)) = SOURCES.iter().find(|(source, _)| *source == p) {
        WorldVoxel::Solid(if *material == CRYSTAL {
            crystal
        } else {
            *material
        })
    } else if p.x == 16 || in_the_block(p) {
        WorldVoxel::Solid(STONE)
    } else {
        WorldVoxel::Air
    }
}

fn translucent() -> Vec<(u8, Translucency)> {
    vec![
        (CRYSTAL, Translucency::blended()),
        (
            DIM_CRYSTAL,
            Translucency::blended().with_light_filter(LightFilter::dim(2.0)),
        ),
        (
            RED_CRYSTAL,
            Translucency::blended().with_light_filter(
                LightFilter::dim(0.0).with_color(LinearRgba::rgb(1.0, 0.5, 0.5)),
            ),
        ),
    ]
}

fn emissive() -> Vec<(u8, Emission)> {
    EMISSION
        .iter()
        .map(|(material, level, [r, g, b])| {
            (
                *material,
                Emission::level(*level).with_color(LinearRgba::rgb(*r, *g, *b)),
            )
        })
        .collect()
}

fn top_of(precision: LightPrecision) -> u32 {
    match precision {
        LightPrecision::Steps16 => 15,
        LightPrecision::Steps256 => 255,
    }
}

/// The reference light of [`crystals_in_a_wall`] with `crystal`, in a box
/// that reaches far enough past the sources to hold every voxel their light
/// reaches.
fn reference(crystal: u8, reach: u8, precision: LightPrecision) -> Reference {
    let sources = SOURCES.iter().map(|(source, _)| *source);
    let low = sources.clone().reduce(IVec3::min).unwrap();
    let high = sources.reduce(IVec3::max).unwrap();
    let margin = IVec3::splat(reach as i32 + 2);
    Reference::colored_voxel_light_through(
        top_of(precision),
        low - margin,
        high + margin + IVec3::ONE,
        reach as u32,
        LightShape::Round,
        |p| crystals_in_a_wall(p, crystal),
        emission_of,
        filter_of,
    )
}

/// Streams [`crystals_in_a_wall`] with `crystal` at voxel reach `reach` and
/// `precision`, holding back the chunk at `held` until everything else has
/// settled. Then checks the level and light colour of every voxel of each
/// chunk whose light box is loaded against the reference.
fn settles_on_the_reference(
    crystal: u8,
    reach: u8,
    precision: LightPrecision,
    held: Option<IVec3>,
) {
    let _holding = held.map(|_| Hold::exclusive());
    let reference = reference(crystal, reach, precision);
    // The scene lights the far side of the wall red through the crystal.
    assert!(reference.color_at(IVec3::new(18, 12, 10))[0] > 0.0);
    let hold = held.map(Hold::new);
    let mut app = app(LampWorld {
        scene: Arc::new(move |p| crystals_in_a_wall(p, crystal)),
        light: Some(LightPropagation {
            voxel_reach: reach,
            precision,
            ..lit(LightShape::Round)
        }),
        emissive: emissive(),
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
    let checked = boxed(&mut app);
    assert!(checked.contains(&IVec3::ZERO));
    let mut wrong = Vec::new();
    for chunk in checked {
        for (p, levels) in chunk_light(&mut app, chunk).expect("the light of the chunk") {
            let (level, color) = if reference.holds(p) {
                (reference.read(reference.voxel_at(p)), reference.color_at(p))
            } else {
                (0.0, [1.0; 3])
            };
            let read = levels.voxel_color.to_f32_array_no_alpha();
            if (levels.voxel - level).abs() > 1e-4 || !close(read, color, STEP) {
                wrong.push((p, levels.voxel, read, level, color));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} voxels differ from the reference for crystal {crystal} at reach \
         {reach}, {precision:?}, {held:?} held, such as {:?}",
        wrong.len(),
        &wrong[..wrong.len().min(6)]
    );
}

/// Runs [`settles_on_the_reference`] with `crystal` at reach 14 and 30, at
/// both precisions, under normal streaming and with three chunks held back.
fn settles_in_every_case(crystal: u8) {
    for reach in [14, 30] {
        for precision in [LightPrecision::Steps16, LightPrecision::Steps256] {
            settles_on_the_reference(crystal, reach, precision, None);
        }
    }
    settles_on_the_reference(crystal, 14, LightPrecision::Steps16, Some(IVec3::ZERO));
    settles_on_the_reference(crystal, 30, LightPrecision::Steps16, Some(IVec3::X));
    settles_on_the_reference(crystal, 30, LightPrecision::Steps256, Some(IVec3::NEG_X));
}

#[test]
fn crystals_glow_among_lamps_of_other_colours_and_pass_their_light_as_the_reference_says()
{
    settles_in_every_case(CRYSTAL);
}

#[test]
fn a_red_crystal_glows_unfiltered_and_hands_on_the_light_passing_it_as_the_reference_says(
) {
    settles_in_every_case(RED_CRYSTAL);
}

#[test]
fn light_at_reads_the_glow_of_a_crystal_under_the_sky_and_no_sky() {
    let crystal = IVec3::new(16, 10, 16);
    let mut app = settled(LampWorld {
        scene: Arc::new(move |p| {
            if p == crystal {
                WorldVoxel::Solid(CRYSTAL)
            } else if p.y < 4 {
                WorldVoxel::Solid(STONE)
            } else {
                WorldVoxel::Air
            }
        }),
        light: Some(LightPropagation {
            sky_fill: None,
            ..default()
        }),
        emissive: emissive(),
        translucent: translucent(),
        ..default()
    });
    let above = light_at(&mut app, crystal + IVec3::Y).expect("light");
    assert_eq!(above.sky, 15.0);
    let glow = light_at(&mut app, crystal).expect("light");
    assert_eq!((glow.sky, glow.voxel), (0.0, 12.0));
    assert!(close(
        glow.voxel_color.to_f32_array_no_alpha(),
        [0.0, 0.0, 1.0],
        STEP
    ));
}
