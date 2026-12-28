//! Terrain layers, material rules and flyover shared by the examples.

pub(super) mod flyover;

use bvw_terrain::settings::{
    Blend, Condition, ConditionKind, MaterialRule, NoiseLayer, SoilLayer, StackEntry,
    StackEntryKind,
};
use bvw_terrain::{BuiltInInput, Curve, CurveForm, CurvePoint, Input, Setting};
use serde_json::Map;
use uuid::Uuid;

use super::{DIRT, GRANITE, GRASS, GRAVEL, SAND, SNOW, STRATA};

/// Returns soil layers whose thickness follows height, slope and the
/// continents field.
pub(super) fn soil_layers(continents: Uuid) -> Vec<SoilLayer> {
    let soil_layer = |number: u128, name: &str, material, thickness| SoilLayer {
        key: Uuid::from_u128(number),
        name: name.into(),
        enabled: true,
        material,
        thickness,
        other_fields: Map::new(),
    };
    vec![
        soil_layer(
            20,
            "Snow",
            SNOW,
            curve(
                Input::BuiltIn(BuiltInInput::SurfaceHeight),
                &[(140.0, 0.0), (180.0, 2.0)],
            ),
        ),
        soil_layer(
            21,
            "Topsoil",
            GRASS,
            curve(
                Input::BuiltIn(BuiltInInput::Slope),
                &[(0.0, 3.0), (35.0, 2.0), (50.0, 0.0)],
            ),
        ),
        soil_layer(
            22,
            "Subsoil",
            DIRT,
            over(continents, &[(-1.0, 3.0), (1.0, 6.0)]),
        ),
    ]
}

/// Apply the rules from bottom to top. A later matching rule wins.
pub(super) fn material_rules(continents: Uuid, mountains: Uuid) -> Vec<MaterialRule> {
    let rule = |number: u128, name: &str, material, conditions: Vec<ConditionKind>| {
        MaterialRule {
            key: Uuid::from_u128(number),
            name: name.into(),
            enabled: true,
            material,
            conditions: conditions
                .into_iter()
                .map(|kind| Condition {
                    kind,
                    other_fields: Map::new(),
                })
                .collect(),
            other_fields: Map::new(),
        }
    };
    let in_soil = |numbers: &[u128], base| ConditionKind::SoilLayers {
        soil_layers: numbers.iter().map(|n| Uuid::from_u128(*n)).collect(),
        base,
    };
    let height = |from, to| ConditionKind::Range {
        input: Input::BuiltIn(BuiltInInput::Height),
        from,
        to,
    };
    vec![
        rule(
            34,
            "Strata",
            STRATA,
            vec![
                in_soil(&[], true),
                height(
                    Some(over(continents, &[(-1.0, 20.0), (1.0, 60.0)])),
                    Some(over(continents, &[(-1.0, 28.0), (1.0, 68.0)])),
                ),
            ],
        ),
        rule(
            33,
            "Granite",
            GRANITE,
            vec![
                in_soil(&[], true),
                ConditionKind::Range {
                    input: Input::Key(mountains),
                    from: Some(0.4.into()),
                    to: None,
                },
            ],
        ),
        rule(
            32,
            "Gravel",
            GRAVEL,
            vec![
                in_soil(&[22], false),
                ConditionKind::Chance {
                    chance: 0.15.into(),
                },
            ],
        ),
        rule(
            31,
            "Beach sand",
            SAND,
            vec![
                in_soil(&[21, 22], false),
                height(None, Some(over(continents, &[(-1.0, 2.0), (1.0, 8.0)]))),
            ],
        ),
        rule(
            30,
            "Snow",
            SNOW,
            vec![
                in_soil(&[21], false),
                height(Some(over(mountains, &[(-1.0, 120.0), (1.0, 160.0)])), None),
                ConditionKind::Chance {
                    chance: curve(
                        Input::BuiltIn(BuiltInInput::SurfaceHeight),
                        &[(120.0, 0.1), (170.0, 0.9)],
                    ),
                },
            ],
        ),
    ]
}

/// Builds an enabled noise layer without smoothing.
pub(super) fn layer(
    number: u128,
    name: &str,
    blend: Blend,
    height: Setting,
    opacity: Setting,
) -> StackEntry {
    StackEntry {
        key: Uuid::from_u128(number),
        name: name.into(),
        enabled: true,
        kind: StackEntryKind::NoiseLayer(NoiseLayer {
            height,
            blend,
            smoothness: 0.0.into(),
            opacity,
        }),
        other_fields: Map::new(),
    }
}

/// Returns a curve over the noise field identified by `key`.
pub(super) fn over(key: Uuid, pairs: &[(f64, f64)]) -> Setting {
    curve(Input::Key(key), pairs)
}

/// Builds a curve through the given input and value pairs.
pub(super) fn curve(input: Input, pairs: &[(f64, f64)]) -> Setting {
    Setting::from(Curve {
        input,
        form: CurveForm::Points {
            points: pairs
                .iter()
                .map(|&(input, value)| CurvePoint {
                    input,
                    value: value.into(),
                    other_fields: Map::new(),
                })
                .collect(),
            repeat: false,
        },
        other_fields: Map::new(),
    })
}
