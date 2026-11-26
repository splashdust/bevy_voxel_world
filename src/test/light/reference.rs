//! The reference flood
//!
//! This module works out what light should be by brute force, over a flat
//! array of a whole box of the world with every voxel in it known. It is
//! written from the rules of light propagation alone and shares no code with
//! the solver, so a test can hold the light of the solver against it. It is
//! slow on purpose: every round of spreading visits every voxel.
//!
//! Sky light and voxel light are each worked out from their sources. A source
//! is a voxel and the distance its light starts at, so another kind of
//! source, such as direct sky, adds sources without changing the flood.
//! Voxel light floods once for each light colour.
//!
//! Levels are held in steps, from 0 to `top`. Direct sky holds `top`, which is
//! 15 at 16 steps and 255 at 256 steps.
//!
//! A voxel of a translucent material holds light, and light passes it late.
//! Its light filter drops light by some levels, which each kind of light
//! turns into `round(levels × (reach + 1) / 15)` rounds of its own reach. A
//! voxel that light first reaches in round `d` holds no light until the end
//! of round `d` plus those rounds, and light spreads from it after that. A
//! filter of no rounds passes light as air does.
//!
//! Direct sky falls through translucent voxels and stops at opaque ones. A
//! voxel under translucent voxels sums the levels their filters drop, its
//! own included, over the column the sky rule looks at, and turns the sum
//! into rounds once. Its direct sky joins the light at the end of that
//! round, as a source starting there.
//!
//! A filter with a colour drops each colour component by its own levels: the
//! dim plus `log₀.₇` of that component of the filter colour. Voxel light
//! meets it flood by flood:
//!
//! - A flood whose light colour the filter keeps, such as any flood at a
//!   colourless filter or red light at a red filter, passes it late, by the
//!   drop of the brightest component the filter passes.
//! - Any other flood stops at the filter voxel and hands its light on to the
//!   three component floods, of pure red, green and blue. Component `c` joins
//!   at the filter voxel at the end of round `d + rounds(dim + log₀.₇(L_c ×
//!   T_c))`, for a flood of light colour `L` that first reached the voxel in
//!   round `d`, through a filter of colour `T`, wherever `L_c × T_c` is above
//!   0. The earliest join over all floods wins.
//!
//! The component floods run after every other flood, with no emissive voxel
//! of their own, and mix with the others as any flood does.
//!
//! Sky light floods once for each colour component, never handing off. Each
//! component flood meets every filter as a delay of the drop of its own
//! component, or not at all where the filter colour lacks that component.
//! Direct sky of each component sums the drops of that component down its
//! column, and joins the flood of that component at the round of its sum.
//! The sky level of a voxel is the highest of the three, and its sky colour
//! mixes the three by the same rule as voxel light colours. A world whose
//! filters lack a colour floods the three alike, so its sky colour is white.
//!
//! Sky fill stays colourless: the fill reference reads the filters of a
//! world by their dim alone.
//!
//! A translucent voxel can be emissive too. Its own light leaves it with no
//! filter, as the light of any emissive voxel does, and the voxel holds its
//! own level and light colour. Light from elsewhere meets its filter as at
//! any other filter voxel, except that a filter of no rounds still makes
//! that light wait for the end of the round it reaches the voxel in, so the
//! light spreads on from the next round. Light spreads on from the voxel
//! from the earlier of its own light and the light passing it, and once its
//! own light has left, passing light hands nothing off there.

use bevy::prelude::*;

use crate::prelude::{LightShape, Sky, WorldVoxel};

mod fill;

pub(super) use fill::{
    fill_reference_everywhere, fill_reference_in_steps, fill_reference_through,
};

/// Not reached by any source.
const UNREACHED: u32 = u32::MAX;

/// A light filter as these floods read it: the levels it drops every
/// component by, and its colour in linear RGB.
pub(super) type RefFilter = (f32, [f32; 3]);

/// How one flood meets a voxel.
#[derive(Clone, Copy, PartialEq)]
enum Meets {
    /// Light passes, late by these rounds.
    Delay(u32),
    /// Light never enters.
    Closed,
    /// Light stops and hands on to the component floods.
    HandOff,
}

/// Returns the rounds of light of `reach` that a drop of `levels` takes.
fn rounds_of(levels: f32, reach: u32) -> u32 {
    (levels * (reach + 1) as f32 / 15.0).round() as u32
}

/// Returns how a flood of light colour `light` meets a voxel of `filter`,
/// for light of `reach`.
fn meets(filter: RefFilter, light: [f32; 3], reach: u32) -> Meets {
    let (dim, color) = filter;
    let passed: [f32; 3] = std::array::from_fn(|c| light[c] * color[c]);
    let Some(kept) = brightest_at_1(passed) else {
        return Meets::Closed;
    };
    let keeps_hue = kept
        .iter()
        .zip(light)
        .all(|(kept, light)| (kept - light).abs() < 1e-5);
    if !keeps_hue {
        return Meets::HandOff;
    }
    let brightest = passed[0].max(passed[1]).max(passed[2]);
    Meets::Delay(rounds_of(dim + brightest.log(0.7), reach))
}

/// The voxels of a box of the world and the light worked out in it.
pub(super) struct Reference {
    min: IVec3,
    size: IVec3,
    /// Whether each voxel holds light: it isn't solid, or it is translucent.
    open: Vec<bool>,
    /// Whether each voxel holds a material, translucent or not.
    solid: Vec<bool>,
    /// The rounds by which each translucent voxel delays sky light, 0 for
    /// every other voxel.
    delay: Vec<u32>,
    /// Whether each voxel is emissive and translucent, so light passing it
    /// waits even through a filter of no rounds.
    glows: Vec<bool>,
    /// The rounds by which light filters delay the direct sky of each voxel,
    /// or `None` for a voxel without direct sky within reach. Set only for
    /// sky light.
    direct: Vec<Option<u32>>,
    /// The light filter of each translucent voxel.
    filter: Vec<Option<RefFilter>>,
    /// The declared level of each emissive voxel, rounded to a whole level.
    emissive: Vec<Option<u8>>,
    reach: u32,
    shape: LightShape,
    /// The top step: 15 at 16 levels, 255 at 256.
    pub top: u32,
    /// The voxel light level of every voxel.
    voxel: Vec<u8>,
    /// The sky light level of every voxel.
    sky: Vec<u8>,
    /// The light colour of the voxel light of every voxel, in linear RGB.
    color: Vec<[f32; 3]>,
    /// The colour of the sky light of every voxel, in linear RGB.
    sky_color: Vec<[f32; 3]>,
}

/// Returns `color` scaled so its brightest component is 1, with each negative
/// component read as 0. Returns `None` for black.
fn brightest_at_1(color: [f32; 3]) -> Option<[f32; 3]> {
    let color = color.map(|component| component.max(0.0));
    let brightest = color[0].max(color[1]).max(color[2]);
    (brightest > 0.0).then(|| color.map(|component| component / brightest))
}

/// Returns the light colour that the light colours in `reaching` mix to, each
/// at its level on the 0 to 15 scale.
///
/// [`Reference::colored_voxel_light_in_steps`] describes the mix.
fn mixed(reaching: &[([f32; 3], f32)]) -> [f32; 3] {
    let weight = |level: f32| {
        (0.7f64.powf(15.0 - level as f64) - 0.7f64.powi(14)) / (1.0 - 0.7f64.powi(14))
    };
    let weights: Vec<f64> = reaching.iter().map(|(_, level)| weight(*level)).collect();
    let even = weights.iter().all(|weight| *weight <= 0.0);
    let mut mix = [0.0f64; 3];
    for ((color, _), weight) in reaching.iter().zip(weights) {
        let weight = if even { 1.0 } else { weight.max(0.0) };
        for component in 0..3 {
            mix[component] = mix[component].max(color[component] as f64 * weight);
        }
    }
    let brightest = mix[0].max(mix[1]).max(mix[2]);
    mix.map(|component| (component / brightest) as f32)
}

impl Reference {
    /// Works out voxel light in the box from `min` to `max`, exclusive, of the
    /// world whose voxels `voxel_at` returns. `emission` gives the declared
    /// level of an emissive material.
    ///
    /// Light from outside the box doesn't enter it, so only voxels at least
    /// `reach` inside its faces are sure to be right.
    pub fn voxel_light<I: Copy + PartialEq>(
        min: IVec3,
        max: IVec3,
        reach: u32,
        shape: LightShape,
        voxel_at: impl Fn(IVec3) -> WorldVoxel<I>,
        emission: impl Fn(I) -> Option<f32>,
    ) -> Self {
        Self::voxel_light_in_steps(15, min, max, reach, shape, voxel_at, emission)
    }

    /// [`voxel_light`](Self::voxel_light) with levels in steps up to `top`.
    pub fn voxel_light_in_steps<I: Copy + PartialEq>(
        top: u32,
        min: IVec3,
        max: IVec3,
        reach: u32,
        shape: LightShape,
        voxel_at: impl Fn(IVec3) -> WorldVoxel<I>,
        emission: impl Fn(I) -> Option<f32>,
    ) -> Self {
        Self::colored_voxel_light_in_steps(
            top,
            min,
            max,
            reach,
            shape,
            voxel_at,
            |material| emission(material).map(|level| (level, [1.0; 3])),
        )
    }

    /// Works as [`voxel_light_in_steps`](Self::voxel_light_in_steps), for
    /// emissive voxels that each give off a light colour. `emission` gives the
    /// declared level and the light colour, in linear RGB, of an emissive
    /// material.
    ///
    /// A light colour counts only by its hue and saturation. It is scaled so
    /// its brightest component is 1, and a negative component reads as 0.
    /// Black gives no light.
    ///
    /// Light of each light colour floods on its own. The voxel light level of
    /// a voxel is the highest level among the floods that reach it. The light
    /// colour of the voxel mixes those floods. Each component is the largest,
    /// over the floods, of the flood colour times a weight, and the mix is
    /// then scaled back to a brightest component of 1. A flood at `level`
    /// weighs `(0.7^(15 - level) - 0.7^14) / (1 - 0.7^14)`, which is 1 at
    /// level 15 and 0 at level 1. For example, red light at level 15 and green
    /// light at level 8 weigh 1 and about 0.076, so they mix to red with a
    /// green component of about 0.076.
    ///
    /// Where no weight is above 0, as where every flood reaches at level 1,
    /// each flood weighs 1. An emissive voxel has its own light colour. A
    /// voxel that no light reaches is white.
    pub fn colored_voxel_light_in_steps<I: Copy + PartialEq>(
        top: u32,
        min: IVec3,
        max: IVec3,
        reach: u32,
        shape: LightShape,
        voxel_at: impl Fn(IVec3) -> WorldVoxel<I>,
        emission: impl Fn(I) -> Option<(f32, [f32; 3])>,
    ) -> Self {
        Self::colored_voxel_light_through(
            top,
            min,
            max,
            reach,
            shape,
            voxel_at,
            emission,
            |_| None,
        )
    }

    /// Works as [`voxel_light_in_steps`](Self::voxel_light_in_steps) through
    /// light filters. `filter` gives the levels a translucent material drops
    /// light by, for each voxel of it crossed.
    #[allow(clippy::too_many_arguments)]
    pub fn voxel_light_through<I: Copy + PartialEq>(
        top: u32,
        min: IVec3,
        max: IVec3,
        reach: u32,
        shape: LightShape,
        voxel_at: impl Fn(IVec3) -> WorldVoxel<I>,
        emission: impl Fn(I) -> Option<f32>,
        filter: impl Fn(I) -> Option<f32>,
    ) -> Self {
        Self::colored_voxel_light_through(
            top,
            min,
            max,
            reach,
            shape,
            voxel_at,
            |material| emission(material).map(|level| (level, [1.0; 3])),
            |material| filter(material).map(|dim| (dim, [1.0; 3])),
        )
    }

    /// Works as
    /// [`colored_voxel_light_in_steps`](Self::colored_voxel_light_in_steps)
    /// through light filters that may have a colour. `filter` gives the dim
    /// of a translucent material and its colour in linear RGB. The colour is
    /// scaled so its brightest component is 1, and black blocks all light.
    #[allow(clippy::too_many_arguments)]
    pub fn colored_voxel_light_through<I: Copy + PartialEq>(
        top: u32,
        min: IVec3,
        max: IVec3,
        reach: u32,
        shape: LightShape,
        voxel_at: impl Fn(IVec3) -> WorldVoxel<I>,
        emission: impl Fn(I) -> Option<(f32, [f32; 3])>,
        filter: impl Fn(I) -> Option<RefFilter>,
    ) -> Self {
        let size = max - min;
        let count = (size.x * size.y * size.z) as usize;
        let mut open = Vec::with_capacity(count);
        let mut solid = Vec::with_capacity(count);
        let mut delay = Vec::with_capacity(count);
        let mut glows = Vec::with_capacity(count);
        let mut filters = Vec::with_capacity(count);
        let mut emissive = Vec::with_capacity(count);
        let mut own_color = Vec::with_capacity(count);
        for z in 0..size.z {
            for y in 0..size.y {
                for x in 0..size.x {
                    let voxel = voxel_at(min + IVec3::new(x, y, z));
                    let held = match voxel {
                        WorldVoxel::Solid(material) => filter(material),
                        _ => None,
                    }
                    .map(|(dim, color)| {
                        (dim.max(0.0), brightest_at_1(color).unwrap_or([0.0; 3]))
                    });
                    open.push(!voxel.is_solid() || held.is_some());
                    solid.push(voxel.is_solid());
                    delay.push(held.map_or(0, |(dim, _)| rounds_of(dim, reach)));
                    filters.push(held);
                    let declared = match voxel {
                        WorldVoxel::Solid(material) => emission(material),
                        _ => None,
                    };
                    let (level, color) = match declared {
                        Some((level, color)) => match brightest_at_1(color) {
                            Some(color) => (Some(level.round() as u8), color),
                            None => (Some(0), [1.0; 3]),
                        },
                        None => (None, [1.0; 3]),
                    };
                    glows.push(held.is_some() && level.is_some());
                    emissive.push(level);
                    own_color.push(color);
                }
            }
        }
        let mut reference = Self {
            min,
            size,
            open,
            solid,
            delay,
            glows,
            direct: vec![None; count],
            filter: filters,
            emissive,
            reach,
            shape,
            top,
            voxel: vec![0; count],
            sky: vec![0; count],
            color: vec![[1.0; 3]; count],
            sky_color: vec![[1.0; 3]; count],
        };

        let mut colors: Vec<[f32; 3]> = Vec::new();
        for (level, color) in reference.emissive.iter().zip(&own_color) {
            if level.is_some_and(|level| level > 0) && !colors.contains(color) {
                colors.push(*color);
            }
        }
        // The level of every voxel in the flood of each light colour, and the
        // earliest join of each component flood at each voxel.
        let mut joins: [Vec<u32>; 3] = std::array::from_fn(|_| vec![UNREACHED; count]);
        let mut floods: Vec<([f32; 3], Vec<u8>)> = Vec::new();
        for color in &colors {
            let sources: Vec<(usize, u32)> = (0..count)
                .filter(|&i| own_color[i] == *color)
                .filter_map(|i| {
                    let level = reference.emissive[i]?;
                    reference
                        .start_distance(level as u32 * top / 15)
                        .map(|start| (i, start))
                })
                .collect();
            let (distances, hand_offs) = reference.flood_of(*color, &sources, &[]);
            for (i, round) in hand_offs {
                let (dim, filter) = reference.filter[i].expect("a filter voxel");
                for (c, joins) in joins.iter_mut().enumerate() {
                    let passed = color[c] * filter[c];
                    if passed > 0.0 {
                        let at = round + rounds_of(dim + passed.log(0.7), reach);
                        joins[i] = joins[i].min(at);
                    }
                }
            }
            floods.push((*color, reference.levels_of(&distances)));
        }
        for (c, joins) in joins.iter().enumerate() {
            let joins: Vec<(usize, u32)> = (0..count)
                .filter(|&i| joins[i] != UNREACHED)
                .map(|i| (i, joins[i]))
                .collect();
            if joins.is_empty() {
                continue;
            }
            let mut color = [0.0; 3];
            color[c] = 1.0;
            let (distances, _) = reference.flood_of(color, &[], &joins);
            floods.push((color, reference.levels_of(&distances)));
        }
        for i in 0..count {
            if let Some(level) = reference.emissive[i] {
                reference.voxel[i] = (level as u32 * top / 15) as u8;
                reference.color[i] = if level > 0 { own_color[i] } else { [1.0; 3] };
                continue;
            }
            let reaching: Vec<([f32; 3], f32)> = floods
                .iter()
                .filter(|(_, levels)| levels[i] > 0)
                .map(|(color, levels)| (*color, reference.read(levels[i])))
                .collect();
            let Some(level) = floods.iter().map(|(_, levels)| levels[i]).max() else {
                continue;
            };
            reference.voxel[i] = level;
            if level > 0 {
                reference.color[i] = mixed(&reaching);
            }
        }
        reference
    }

    /// Works out sky light in the box from `min` to `max`, exclusive, of the
    /// world whose voxels `voxel_at` returns, entering under the sky rule
    /// `sky`.
    ///
    /// An open voxel has direct sky, at level 15, when its column holds no
    /// solid from it up to the top of the chunk positions the rule says must
    /// be clear: with a sky clearance of N chunks, up to the top of the Nth
    /// chunk above the voxel's chunk; with a sky ceiling, up to the top of the
    /// chunk holding the ceiling, or of the voxel's own chunk if that is
    /// higher. Light from direct sky then spreads like any other, and voxel
    /// light is 0 everywhere. `voxel_at` is asked about voxels above the box
    /// too.
    ///
    /// Light from outside the box doesn't enter it, so only voxels at least
    /// `reach` inside its faces are sure to be right.
    pub fn sky_light<I: Copy + PartialEq>(
        min: IVec3,
        max: IVec3,
        reach: u32,
        shape: LightShape,
        sky: &Sky,
        voxel_at: impl Fn(IVec3) -> WorldVoxel<I>,
    ) -> Self {
        Self::sky_light_in_steps(15, min, max, reach, shape, sky, voxel_at)
    }

    /// [`sky_light`](Self::sky_light) with levels in steps up to `steps`.
    pub fn sky_light_in_steps<I: Copy + PartialEq>(
        steps: u32,
        min: IVec3,
        max: IVec3,
        reach: u32,
        shape: LightShape,
        sky: &Sky,
        voxel_at: impl Fn(IVec3) -> WorldVoxel<I>,
    ) -> Self {
        Self::sky_light_through(steps, min, max, reach, shape, sky, voxel_at, |_| None)
    }

    /// Works as [`sky_light_in_steps`](Self::sky_light_in_steps) through
    /// light filters. `filter` gives the levels a translucent material drops
    /// light by, for each voxel of it crossed.
    ///
    /// An open voxel has direct sky when no opaque voxel lies in its column
    /// within the rule, and the levels of the filters there, its own
    /// included, sum to fewer rounds than the reach. For example, at reach
    /// 14, four voxels of leaves at `dim(1.0)` delay the direct sky below
    /// them by 4 rounds, so it holds the level of round 4.
    #[allow(clippy::too_many_arguments)]
    pub fn sky_light_through<I: Copy + PartialEq>(
        steps: u32,
        min: IVec3,
        max: IVec3,
        reach: u32,
        shape: LightShape,
        sky: &Sky,
        voxel_at: impl Fn(IVec3) -> WorldVoxel<I>,
        filter: impl Fn(I) -> Option<f32>,
    ) -> Self {
        Self::colored_sky_light_through(
            steps,
            min,
            max,
            reach,
            shape,
            sky,
            voxel_at,
            |material| filter(material).map(|dim| (dim, [1.0; 3])),
        )
    }

    /// Works as [`sky_light_through`](Self::sky_light_through) through light
    /// filters that may have a colour. `filter` gives the dim of a
    /// translucent material and its colour in linear RGB, which is scaled so
    /// its brightest component is 1.
    ///
    /// Each colour component floods on its own. A component drops by the dim
    /// plus `log₀.₇` of that component of the filter colour, and a component
    /// of 0 blocks it. For example, under red glass of `srgb(1.0, 0.5, 0.5)`
    /// with no dim, the red flood has direct sky at full strength, and the
    /// green and blue ones about 4.4 levels later. The floor reads sky 15 in
    /// the mix of the three, which is the red of the glass.
    #[allow(clippy::too_many_arguments)]
    pub fn colored_sky_light_through<I: Copy + PartialEq>(
        steps: u32,
        min: IVec3,
        max: IVec3,
        reach: u32,
        shape: LightShape,
        sky: &Sky,
        voxel_at: impl Fn(IVec3) -> WorldVoxel<I>,
        filter: impl Fn(I) -> Option<RefFilter>,
    ) -> Self {
        let mut reference = Self::colored_voxel_light_through(
            steps,
            min,
            max,
            reach,
            shape,
            &voxel_at,
            |_| None,
            &filter,
        );
        // The levels each component of a material drops, `None` for a
        // component its filter blocks, or `None` for an opaque material.
        let drops_of = |material: I| -> Option<[Option<f64>; 3]> {
            let (dim, color) = filter(material)?;
            let color = brightest_at_1(color).unwrap_or([0.0; 3]);
            Some(color.map(|c| {
                (c > 0.0).then(|| dim.max(0.0) as f64 + (c as f64).ln() / 0.7f64.ln())
            }))
        };
        let size = reference.size;
        let count = reference.open.len();
        // The highest voxel each chunk's column must be clear up to.
        let top = |y: i32| -> Option<i32> {
            let chunk = y.div_euclid(32);
            match sky {
                Sky::Clearance { chunks } => Some((chunk + 1 + *chunks as i32) * 32 - 1),
                Sky::Ceiling { y } => Some((chunk.max(y.div_euclid(32)) + 1) * 32 - 1),
                Sky::Off => None,
            }
        };
        let mut direct: [Vec<Option<u32>>; 3] =
            std::array::from_fn(|_| vec![None; count]);
        if let Some(highest) = top(max.y - 1) {
            for z in 0..size.z {
                for x in 0..size.x {
                    // The lowest opaque voxel at or above the voxel, walking
                    // down, and the levels the filters at or above each
                    // height drop, summed from the highest.
                    let mut opaque_from = i32::MAX;
                    let at = |y: i32| (y - min.y) as usize;
                    // For each component, the summed drop and the count of
                    // voxels blocking it, from the highest down.
                    let mut dropped = vec![[(0.0f64, 0u32); 3]; at(highest + 2)];
                    let mut sum = [(0.0f64, 0u32); 3];
                    for y in (min.y..=highest).rev() {
                        let p = IVec3::new(min.x + x, y, min.z + z);
                        let voxel = voxel_at(p);
                        let drops = match voxel {
                            WorldVoxel::Solid(material) => drops_of(material),
                            _ => None,
                        };
                        if let Some(drops) = drops {
                            for (sum, drop) in sum.iter_mut().zip(drops) {
                                match drop {
                                    Some(drop) => sum.0 += drop,
                                    None => sum.1 += 1,
                                }
                            }
                        }
                        dropped[at(y)] = sum;
                        if voxel.is_solid() && drops.is_none() {
                            opaque_from = y;
                            continue;
                        }
                        let Some(i) = reference.index(p) else {
                            continue;
                        };
                        let window_top = top(y).unwrap();
                        if opaque_from <= window_top {
                            continue;
                        }
                        for (c, direct) in direct.iter_mut().enumerate() {
                            let above = dropped[at(window_top + 1)][c];
                            if sum[c].1 > above.1 {
                                continue;
                            }
                            let levels = sum[c].0 - above.0;
                            let rounds =
                                (levels * (reach + 1) as f64 / 15.0).round() as u32;
                            if rounds <= reach {
                                direct[i] = Some(rounds);
                            }
                        }
                    }
                }
            }
        }
        let mut levels: [Vec<u8>; 3] = Default::default();
        for (c, levels) in levels.iter_mut().enumerate() {
            let sources: Vec<(usize, u32)> = (0..count)
                .filter_map(|i| Some((i, direct[c][i]?)))
                .collect();
            let meets: Vec<Meets> = reference
                .filter
                .iter()
                .map(|filter| match filter {
                    Some((dim, color)) if color[c] > 0.0 => {
                        Meets::Delay(rounds_of(dim + color[c].log(0.7), reach))
                    }
                    Some(_) => Meets::Closed,
                    None => Meets::Delay(0),
                })
                .collect();
            let (distances, _) = reference.flood_through(&sources, &[], &meets);
            *levels = distances
                .iter()
                .enumerate()
                .map(|(i, distance)| match direct[c][i] {
                    _ if !reference.open[i] => 0,
                    Some(0) => steps as u8,
                    Some(rounds) => reference.level((*distance).min(rounds)),
                    None => reference.level(*distance),
                })
                .collect();
        }
        reference.direct = (0..count)
            .map(|i| (0..3).filter_map(|c| direct[c][i]).min())
            .collect();
        let components = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for i in 0..count {
            let level = levels.iter().map(|levels| levels[i]).max().unwrap_or(0);
            reference.sky[i] = level;
            if level == 0 {
                continue;
            }
            let reaching: Vec<([f32; 3], f32)> = components
                .iter()
                .zip(&levels)
                .filter(|(_, levels)| levels[i] > 0)
                .map(|(color, levels)| (*color, reference.read(levels[i])))
                .collect();
            reference.sky_color[i] = mixed(&reaching);
        }
        reference
    }

    /// Works out sky light in the box from `min` to `max`, exclusive, spreading
    /// from the open voxels `direct` says have direct sky, at level 15. Voxel
    /// light is 0 everywhere.
    ///
    /// Light from outside the box doesn't enter it, so only voxels at least
    /// `reach` inside its faces are sure to be right.
    #[cfg(feature = "sub_grids")]
    pub fn sky_from<I: Copy + PartialEq>(
        min: IVec3,
        max: IVec3,
        reach: u32,
        shape: LightShape,
        voxel_at: impl Fn(IVec3) -> WorldVoxel<I>,
        direct: impl Fn(IVec3) -> bool,
    ) -> Self {
        let mut reference =
            Self::voxel_light(min, max, reach, shape, &voxel_at, |_| None);
        let size = reference.size;
        let position = |i: usize| {
            let i = i as i32;
            min + IVec3::new(i % size.x, (i / size.x) % size.y, i / (size.x * size.y))
        };
        let direct: Vec<bool> = (0..reference.open.len())
            .map(|i| reference.open[i] && direct(position(i)))
            .collect();
        let sources: Vec<(usize, u32)> = (0..direct.len())
            .filter(|&i| direct[i])
            .map(|i| (i, 0))
            .collect();
        let distances = reference.flood(&sources);
        reference.sky = distances
            .iter()
            .enumerate()
            .map(|(i, distance)| {
                if direct[i] {
                    reference.top as u8
                } else if !reference.open[i] {
                    0
                } else {
                    reference.level(*distance)
                }
            })
            .collect();
        reference
    }

    /// The voxel light level at `position`, in steps.
    pub fn voxel_at(&self, position: IVec3) -> u8 {
        self.voxel[self.index(position).expect("a position in the box")]
    }

    /// Returns whether `position` lies in the box.
    pub fn holds(&self, position: IVec3) -> bool {
        self.index(position).is_some()
    }

    /// Returns the light colour of the voxel light at `position`, in linear
    /// RGB.
    pub fn color_at(&self, position: IVec3) -> [f32; 3] {
        self.color[self.index(position).expect("a position in the box")]
    }

    /// The sky light level at `position`, in steps.
    pub fn sky_at(&self, position: IVec3) -> u8 {
        self.sky[self.index(position).expect("a position in the box")]
    }

    /// Returns the colour of the sky light at `position`, in linear RGB.
    pub fn sky_color_at(&self, position: IVec3) -> [f32; 3] {
        self.sky_color[self.index(position).expect("a position in the box")]
    }

    /// `steps` read on the 0 to 15 scale `light_at` reads.
    pub fn read(&self, steps: u8) -> f32 {
        steps as f32 * 15.0 / self.top as f32
    }

    fn index(&self, position: IVec3) -> Option<usize> {
        let local = position - self.min;
        if local.cmplt(IVec3::ZERO).any() || local.cmpge(self.size).any() {
            return None;
        }
        Some(
            (local.x + local.y * self.size.x + local.z * self.size.x * self.size.y)
                as usize,
        )
    }

    /// The level light holds `distance` steps from where it starts at the top
    /// step.
    fn level(&self, distance: u32) -> u8 {
        if distance == 0 || distance > self.reach {
            return 0;
        }
        let top = self.top as f32;
        let t = 1.0 - distance as f32 / (self.reach + 1) as f32;
        ((top * t).round()).clamp(1.0, top - 1.0) as u8
    }

    /// The distance at which an emissive voxel at `level`, in steps, starts:
    /// the first one at which light holds no more than its level. `None` if
    /// light within reach is always brighter, or the level is 0.
    fn start_distance(&self, level: u32) -> Option<u32> {
        if level >= self.top {
            return Some(0);
        }
        (1..=self.reach)
            .find(|&distance| self.level(distance) as u32 <= level && level > 0)
    }

    /// The level of each voxel at the distances `distances`, 0 for a voxel
    /// that holds no light.
    fn levels_of(&self, distances: &[u32]) -> Vec<u8> {
        distances
            .iter()
            .enumerate()
            .map(|(i, distance)| {
                if self.open[i] {
                    self.level(*distance)
                } else {
                    0
                }
            })
            .collect()
    }

    /// The distance at which light first reaches each voxel from `sources`,
    /// passing every light filter by its dim alone.
    fn flood(&self, sources: &[(usize, u32)]) -> Vec<u32> {
        let meets: Vec<Meets> = self.delay.iter().map(|k| Meets::Delay(*k)).collect();
        self.flood_through(sources, &[], &meets).0
    }

    /// The distance at which voxel light of light colour `color` first
    /// reaches each voxel from `sources` and `joins`, and the voxels where it
    /// hands off, each with the round light first reached it.
    fn flood_of(
        &self,
        color: [f32; 3],
        sources: &[(usize, u32)],
        joins: &[(usize, u32)],
    ) -> (Vec<u32>, Vec<(usize, u32)>) {
        let meets: Vec<Meets> = self
            .filter
            .iter()
            .map(|filter| match filter {
                Some(filter) => meets(*filter, color, self.reach),
                None => Meets::Delay(0),
            })
            .collect();
        self.flood_through(sources, joins, &meets)
    }

    /// The distance at which light first reaches each voxel from `sources`
    /// and `joins`, meeting each voxel as `meets` says, and the voxels where
    /// it hands off, each with the round light first reached it.
    ///
    /// Light starts at a source's voxel at its distance, then spreads one round
    /// at a time into open voxels. A diamond round is one face step. A round
    /// shape makes every second round three passes instead, along x, then y,
    /// then z, each spreading one step from everything reached so far.
    ///
    /// A translucent voxel that delays light is reached at the end of the
    /// round its delay names, counted from the round a pass first spread
    /// into it, and spreads from the next round on. So is an emissive
    /// translucent voxel whose filter delays light by no rounds. A source
    /// that light reached before its own light starts spreads from the
    /// earlier round. Each of `joins` is a voxel reached at the end of the
    /// round it names, unless light reached it sooner.
    fn flood_through(
        &self,
        sources: &[(usize, u32)],
        joins: &[(usize, u32)],
        meets: &[Meets],
    ) -> (Vec<u32>, Vec<(usize, u32)>) {
        let count = self.open.len();
        let mut distance = vec![UNREACHED; count];
        let mut hand_offs = Vec::new();
        if sources.is_empty() && joins.is_empty() {
            return (distance, hand_offs);
        }
        // When each voxel was reached, as a count of passes, so a pass spreads
        // only from voxels reached before it began.
        let mut reached_at = vec![UNREACHED; count];
        // The round at whose end each delaying voxel is reached, once light
        // has spread into it.
        let mut joins_at = vec![UNREACHED; count];
        for &(i, round) in joins {
            joins_at[i] = joins_at[i].min(round);
        }
        // Whether light has spread into each voxel that delays it or hands off.
        let mut touched = vec![false; count];
        let mut pass = 0;
        for round in 1..=self.reach {
            for &(i, start) in sources {
                if start + 1 == round && reached_at[i] == UNREACHED {
                    reached_at[i] = pass;
                }
            }
            pass += 1;
            let axes: &[usize] = if self.shape == LightShape::Round && round % 2 == 0 {
                &[0, 1, 2]
            } else {
                &[3]
            };
            for &axis in axes {
                for i in 0..count {
                    if !self.open[i] || reached_at[i] != UNREACHED || touched[i] {
                        continue;
                    }
                    let from_before =
                        || self.neighbours(i, axis).any(|n| reached_at[n] < pass);
                    match meets[i] {
                        Meets::Closed => {}
                        Meets::HandOff => {
                            if from_before() {
                                touched[i] = true;
                                hand_offs.push((i, round));
                            }
                        }
                        Meets::Delay(0) if !self.glows[i] => {
                            if from_before() {
                                reached_at[i] = pass;
                                distance[i] = round;
                            }
                        }
                        Meets::Delay(delay) => {
                            if from_before() {
                                touched[i] = true;
                                joins_at[i] = joins_at[i].min(round + delay);
                            }
                        }
                    }
                }
                pass += 1;
            }
            for i in 0..count {
                if joins_at[i] == round && reached_at[i] == UNREACHED {
                    reached_at[i] = pass;
                    distance[i] = round;
                }
            }
        }
        (distance, hand_offs)
    }

    /// The voxels a step from voxel `i` along `axis`, or along every axis for
    /// axis 3.
    fn neighbours(&self, i: usize, axis: usize) -> impl Iterator<Item = usize> + '_ {
        let size = self.size;
        let local = IVec3::new(
            i as i32 % size.x,
            (i as i32 / size.x) % size.y,
            i as i32 / (size.x * size.y),
        );
        let axes = if axis == 3 { 0..3 } else { axis..axis + 1 };
        axes.flat_map(move |axis| {
            [-1, 1].into_iter().map(move |way| {
                let mut step = IVec3::ZERO;
                step[axis] = way;
                local + step
            })
        })
        .filter_map(move |neighbour| self.index(neighbour + self.min))
    }
}
