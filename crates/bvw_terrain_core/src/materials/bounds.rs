//! Material bounds
//!
//! This module bounds the base top over a box of columns and identifies
//! material rules that cannot match there. See [the base
//! top](super#the-base-top).

use uuid::Uuid;

use super::{Materials, Over, beyond_the_cap, cave_floor};
use crate::bound::Bound;
use crate::column::kept_place;
use crate::curve::{BuiltInInput, Input, Reading, Setting};
use crate::settings::{ConditionKind, TerrainSettings};
use crate::surface::KeptBound;

/// Returns the base top over the box `bound` bounds: see
/// [`Materials::base_top_over`].
pub(super) fn base_top_over(
    materials: &Materials,
    bound: &KeptBound,
    water: Option<&crate::rivers::Bounds>,
) -> f64 {
    let surface = bound.surface.kept_surface;
    let slope = bound.surface.kept_slope;
    let inputs = |input: &Input| -> Option<Bound> {
        Some(match input {
            Input::Key(_) | Input::Cue(_) => match kept_place(&materials.kept, input) {
                Some(at) => bound.fields[at],
                // A key that names neither a noise field nor a value map,
                // or a cue reading of no enabled cue map.
                None => Bound::exactly(0.0),
            },
            Input::BuiltIn(input) => match input {
                BuiltInInput::SurfaceHeight => surface,
                BuiltInInput::Slope => slope,
                BuiltInInput::WaterDepth => {
                    water.map_or(Bound::exactly(0.0), |water| water.water_depth)
                }
                BuiltInInput::Flow => {
                    water.map_or(Bound::exactly(0.0), |water| water.flow)
                }
                BuiltInInput::DistanceToWater => water
                    .map_or(Bound::exactly(beyond_the_cap()), |water| {
                        water.distance_to_water
                    }),
                BuiltInInput::HeightAboveWater => {
                    return water.and_then(|water| water.height_above_water);
                }
                _ => Bound::exactly(0.0),
            },
        })
    };
    let of = |setting: &Setting| {
        let with = setting.bound_or_last(&mut { inputs });
        if water.is_none_or(|water| water.height_above_water.is_none()) {
            return with;
        }
        let without = setting.bound_or_last(&mut |input| {
            if matches!(input, Input::BuiltIn(BuiltInInput::HeightAboveWater)) {
                None
            } else {
                inputs(input)
            }
        });
        with.hull(without)
    };
    let ends = |from: &Option<Setting>, to: &Option<Setting>| {
        (from.as_ref().map(of), to.as_ref().map(of))
    };
    let mut total = 0.0;
    for layer in &materials.soil_layers {
        total += of(&layer.thickness).most;
    }
    let mut base_top = surface.least - total;
    for rule in &materials.rules {
        if rule.never || rule.material == materials.base_material {
            continue;
        }
        let mut can = true;
        for range in &rule.column_ranges {
            let Some(x) = inputs(&range.input) else {
                can = false;
                break;
            };
            let (from, to) = ends(&range.from, &range.to);
            can &= may_hold(from, to, Some(x));
        }
        for chance in &rule.chances {
            // No hash falls below a chance of 0 or less.
            can &= of(chance).most > 0.0;
        }
        let mut lowest = f64::NEG_INFINITY;
        let mut raise = |floor: f64| {
            if floor > lowest {
                lowest = floor;
            }
        };
        for range in &rule.voxel_ranges {
            let (from, to) = ends(&range.from, &range.to);
            can &= may_hold(from, to, None);
            match (range.over, from, to) {
                (Over::Height, Some(from), _) => raise(from.least),
                (Over::Depth, _, Some(to)) => raise(surface.least - to.most),
                _ => {}
            }
        }
        let lowest_cave = materials.lowest_cave(surface.least);
        for range in &rule.cave_ranges {
            let (from, to) = ends(&range.from, &range.to);
            can &= may_hold(from, to, None);
            if let Some(to) = to {
                raise(cave_floor(range.over, lowest_cave, to.most));
            }
        }
        if rule.soil.as_ref().is_some_and(|soil| !soil[soil.len() - 1]) {
            raise(surface.least - total);
        }
        if can && lowest < base_top {
            base_top = lowest;
        }
    }
    base_top
}

/// Returns whether a range whose ends lie within `from` and `to`, none for
/// an open end, may hold for an input within `x`, any where it's none.
fn may_hold(from: Option<Bound>, to: Option<Bound>, x: Option<Bound>) -> bool {
    // NaN ends bound nothing, so they may hold.
    let below = |a: f64, b: f64| a < b || a.is_nan() || b.is_nan();
    let from_met = match (from, x) {
        (Some(from), Some(x)) => below(from.least, x.most) || from.least == x.most,
        _ => true,
    };
    let to_met = match (to, x) {
        (Some(to), Some(x)) => below(x.least, to.most),
        _ => true,
    };
    let open = match (from, to) {
        (Some(from), Some(to)) => below(from.least, to.most),
        _ => true,
    };
    from_met && to_met && open
}

/// An enabled material rule that can match nothing, with why: see
/// [`matching_nothing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NoMatch {
    /// The rule's key.
    pub rule: Uuid,
    /// The index among the rule's conditions of the condition the reason
    /// comes from.
    pub condition: usize,
    /// Why it can match nothing.
    pub reason: NoMatchReason,
}

/// Why a material rule can match nothing, as [`matching_nothing`] finds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NoMatchReason {
    /// Its soil layers condition names no soil layer and not the base.
    NamesNoSoilLayer,
    /// The soil layers its soil layers condition names hold no voxels
    /// anywhere, since each is disabled or has a thickness whose bound is at
    /// most 0, and it doesn't name the base.
    SoilLayersHoldNothing,
    /// A range is empty everywhere: its to end's most is at or below its
    /// from end's least.
    EmptyRange,
    /// A range lies outside every value its input takes: for depth, a to
    /// end at or below 0, since every solid voxel has a depth above 0; for
    /// depth below a cave and height above a cave, a to end at or below
    /// 0.5, since neither is ever less; for
    /// the slope, a from end at 90° or above, or a to end at or below 0°;
    /// for a noise field, a from end above 1, or a to end at or below −1.
    OutsideItsInput,
    /// Its nearest water condition names no water kind.
    NamesNoWaterKind,
    /// Its chance's bound is at most 0.
    NoChance,
}

/// Returns each enabled material rule of `settings` that can match nothing,
/// from the settings alone, in the stack's order, bottom first, with the
/// first reason that applies, in [`NoMatchReason`]'s order, and the first
/// condition it comes from.
///
/// Each setting's bound is taken over every value its inputs can take: a
/// noise field's −1..1, a value map's 0..1, a cue's weight and level 0..1
/// and its distance in 0..1,024, the slope's 0..90, the distance to water's
/// 0..8⅓, water depth's and flow's 0 and up, and the surface height and
/// height above water anything at all.
pub fn matching_nothing(settings: &TerrainSettings) -> Vec<NoMatch> {
    let all = Bound {
        least: f64::NEG_INFINITY,
        most: f64::INFINITY,
    };
    let within = |least: f64, most: f64| Bound { least, most };
    let inputs = |input: &Input| -> Option<Bound> {
        Some(match input {
            Input::Key(key) => match is_field(settings, key) {
                true => within(-1.0, 1.0),
                false => within(0.0, 1.0),
            },
            Input::Cue(cue) => match cue.reading {
                Reading::DistanceIn => within(0.0, 1024.0),
                Reading::Weight | Reading::Level => within(0.0, 1.0),
            },
            Input::BuiltIn(input) => match input {
                BuiltInInput::Slope => within(0.0, 90.0),
                BuiltInInput::DistanceToWater => within(0.0, beyond_the_cap()),
                BuiltInInput::WaterDepth | BuiltInInput::Flow => {
                    within(0.0, f64::INFINITY)
                }
                _ => all,
            },
        })
    };
    let of = |setting: &Setting| setting.bound_or_last(&mut { inputs });
    let mut found = Vec::new();
    for rule in settings.material_rules.iter().filter(|rule| rule.enabled) {
        let conditions = &rule.conditions;
        let first = |test: &mut dyn FnMut(&ConditionKind) -> bool| {
            conditions
                .iter()
                .position(|condition| test(&condition.kind))
        };
        let tests: [(NoMatchReason, Test<'_>); 6] = [
            (NoMatchReason::NamesNoSoilLayer, &mut |kind| {
                matches!(kind, ConditionKind::SoilLayers { soil_layers, base: false }
                    if soil_layers.is_empty())
            }),
            (NoMatchReason::SoilLayersHoldNothing, &mut |kind| {
                let ConditionKind::SoilLayers {
                    soil_layers,
                    base: false,
                } = kind
                else {
                    return false;
                };
                !soil_layers.is_empty()
                    && soil_layers.iter().all(|key| {
                        settings
                            .soil_layers
                            .iter()
                            .find(|layer| layer.key == *key)
                            .is_none_or(|layer| {
                                !layer.enabled || of(&layer.thickness).most <= 0.0
                            })
                    })
            }),
            (NoMatchReason::EmptyRange, &mut |kind| {
                let ConditionKind::Range {
                    from: Some(from),
                    to: Some(to),
                    ..
                } = kind
                else {
                    return false;
                };
                let (from, to) = (of(from), of(to));
                to.most <= from.least
            }),
            (NoMatchReason::OutsideItsInput, &mut |kind| {
                let ConditionKind::Range { input, from, to } = kind else {
                    return false;
                };
                let from = from.as_ref().map(|s| of(s).least);
                let to = to.as_ref().map(|s| of(s).most);
                let from_at_least = |end: f64| from.is_some_and(|from| from >= end);
                let from_above = |end: f64| from.is_some_and(|from| from > end);
                let to_at_most = |end: f64| to.is_some_and(|to| to <= end);
                match input {
                    Input::BuiltIn(BuiltInInput::Depth) => to_at_most(0.0),
                    Input::BuiltIn(
                        BuiltInInput::DepthBelowCave | BuiltInInput::HeightAboveCave,
                    ) => to_at_most(0.5),
                    Input::BuiltIn(BuiltInInput::Slope) => {
                        from_at_least(90.0) || to_at_most(0.0)
                    }
                    Input::Key(key) if is_field(settings, key) => {
                        from_above(1.0) || to_at_most(-1.0)
                    }
                    _ => false,
                }
            }),
            (
                NoMatchReason::NamesNoWaterKind,
                &mut |kind| matches!(kind, ConditionKind::NearestWater { water } if water.is_empty()),
            ),
            (NoMatchReason::NoChance, &mut |kind| {
                let ConditionKind::Chance { chance } = kind else {
                    return false;
                };
                of(chance).most <= 0.0
            }),
        ];
        for (reason, test) in tests {
            if let Some(condition) = first(test) {
                found.push(NoMatch {
                    rule: rule.key,
                    condition,
                    reason,
                });
                break;
            }
        }
    }
    found
}

/// A test of a condition, for a reason a rule can match nothing.
type Test<'a> = &'a mut dyn FnMut(&ConditionKind) -> bool;

/// Returns whether `key` names a noise field of `settings`.
fn is_field(settings: &TerrainSettings, key: &Uuid) -> bool {
    settings.noise_fields.iter().any(|field| field.key == *key)
}
