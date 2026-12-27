//! Settings for surface tests: plain stacks to vary, the second golden
//! set, and the stack of the bar-weight reference terrain.

#![allow(dead_code)]

use bvw_terrain_core::settings::{
    Blend, CaveCarver, CaveShape, ColumnPosition, Condition, ConditionKind, Fill,
    MaterialRule, NoiseField, NoiseLayer, Rectangle, SoilLayer, StackEntry,
    StackEntryKind, Style, TerrainSettings,
};
use bvw_terrain_core::{
    AlgorithmVersion, BuiltInInput, Curve, CurveForm, CurvePoint, Input, Setting,
    Terraces, TerrainSeed,
};
use serde_json::Map;
use uuid::Uuid;

use crate::common;
use crate::noise::{field, key, over};

/// Returns a noise layer of `blend`, keyed `number`, enabled.
pub fn layer(
    number: u128,
    blend: Blend,
    height: Setting,
    opacity: Setting,
    smoothness: Setting,
) -> StackEntry {
    StackEntry {
        key: key(number),
        name: format!("Layer {number}"),
        enabled: true,
        kind: StackEntryKind::NoiseLayer(NoiseLayer {
            height,
            blend,
            smoothness,
            opacity,
        }),
        other_fields: Map::new(),
    }
}

/// Returns the rectangle from `from` to `to`.
pub fn rectangle(from: [i64; 2], to: [i64; 2]) -> Rectangle {
    let corner = |[x, z]: [i64; 2]| ColumnPosition {
        x,
        z,
        other_fields: Map::new(),
    };
    Rectangle {
        from: corner(from),
        to: corner(to),
        other_fields: Map::new(),
    }
}

/// Returns the fixture's settings with no noise fields, painted maps, soil
/// layers, material rules or cave carvers, the stack `stack` from the base
/// height `base`, over the rectangle from `from` to `to` with no fill
/// margin and a floor at −40.
pub fn plain(
    base: f64,
    stack: Vec<StackEntry>,
    from: [i64; 2],
    to: [i64; 2],
) -> TerrainSettings {
    let mut settings = common::settings();
    settings.base_height = base;
    settings.noise_fields = Vec::new();
    settings.painted_maps = Vec::new();
    settings.soil_layers = Vec::new();
    settings.material_rules = Vec::new();
    settings.cave_carvers = Vec::new();
    settings.water_guides = Vec::new();
    settings.stack = stack;
    settings.rectangle = rectangle(from, to);
    settings.fill = Fill::Floor;
    settings.fill_height = -40.0;
    settings.fill_margin = 0.0;
    settings
}

/// Returns a curve over the surface below through `pairs`, repeating if
/// `repeat`.
pub fn over_surface_below(pairs: &[(f64, f64)], repeat: bool) -> Setting {
    Setting::from(Curve {
        input: Input::BuiltIn(BuiltInInput::SurfaceBelow),
        form: CurveForm::Points {
            points: pairs
                .iter()
                .map(|&(input, value)| CurvePoint {
                    input,
                    value: value.into(),
                    other_fields: Map::new(),
                })
                .collect(),
            repeat,
        },
        other_fields: Map::new(),
    })
}

/// Returns terraces over the surface below.
pub fn terraces(step_height: Setting, sharpness: Setting) -> Setting {
    Setting::from(Curve {
        input: Input::BuiltIn(BuiltInInput::SurfaceBelow),
        form: CurveForm::Terraces(Terraces {
            step_height,
            sharpness,
            other_fields: Map::new(),
        }),
        other_fields: Map::new(),
    })
}

/// Returns a points curve over the field `key` whose points hold `points`.
pub fn over_points(key: Uuid, points: Vec<(f64, Setting)>) -> Setting {
    Setting::from(Curve {
        input: Input::Key(key),
        form: CurveForm::Points {
            points: points
                .into_iter()
                .map(|(input, value)| CurvePoint {
                    input,
                    value,
                    other_fields: Map::new(),
                })
                .collect(),
            repeat: false,
        },
        other_fields: Map::new(),
    })
}

/// Returns a material rule keyed `number` of the material 10, with a range
/// over `input` from `from`.
pub fn rule(number: u128, input: Input, from: Setting) -> MaterialRule {
    MaterialRule {
        key: key(number),
        name: format!("Rule {number}"),
        enabled: true,
        material: 10,
        conditions: vec![Condition {
            kind: ConditionKind::Range {
                input,
                from: Some(from),
                to: None,
            },
            other_fields: Map::new(),
        }],
        other_fields: Map::new(),
    }
}

/// The three noise fields of the second set: Plains, a warped fBm; Peaks,
/// ridged with both smoothings and a roughness that follows Plains; and
/// Rocks, billow.
pub fn second_fields() -> Vec<NoiseField> {
    let mut plains = field(101, 1_101, Style::Fbm);
    plains.feature_size = 500.0;
    plains.warp_strength = 40.0.into();
    plains.warp_size = 300.0;
    let mut peaks = field(102, 1_102, Style::Ridged);
    peaks.feature_size = 220.0;
    peaks.octaves = 3;
    peaks.roughness = over(plains.key, &[(-0.5, 0.35), (0.5, 0.6)]);
    peaks.valley_smoothing = 0.5.into();
    peaks.slope_smoothing = 0.7.into();
    let mut rocks = field(103, 1_103, Style::Billow);
    rocks.feature_size = 90.0;
    rocks.octaves = 2;
    vec![plains, peaks, rocks]
}

/// Returns the stack of the second set over `fields`, Plains, Peaks and
/// Rocks: every blend, terraces and a repeating curve over the surface
/// below, curves nested in a point, a smoothness that follows a field, and
/// a disabled layer.
pub fn second_stack(fields: &[NoiseField]) -> Vec<StackEntry> {
    let [plains, peaks, rocks] = [0, 1, 2].map(|at| fields[at].key);
    let mut disabled = layer(
        205,
        Blend::Add,
        over(rocks, &[(-1.0, 0.0), (1.0, 1000.0)]),
        1.0.into(),
        0.0.into(),
    );
    disabled.enabled = false;
    vec![
        layer(
            201,
            Blend::Add,
            over(plains, &[(-1.0, -20.0), (0.0, 5.0), (1.0, 40.0)]),
            1.0.into(),
            0.0.into(),
        ),
        layer(
            202,
            Blend::Max,
            over_points(
                peaks,
                vec![
                    (-1.0, 0.0.into()),
                    (0.3, 30.0.into()),
                    (1.0, over(plains, &[(-1.0, 60.0), (1.0, 140.0)])),
                ],
            ),
            over(plains, &[(-0.5, 0.0), (0.5, 1.0)]),
            over(rocks, &[(-1.0, 2.0), (1.0, 10.0)]),
        ),
        disabled,
        layer(
            203,
            Blend::Min,
            over(rocks, &[(-1.0, -10.0), (1.0, 80.0)]),
            0.6.into(),
            5.0.into(),
        ),
        layer(
            204,
            Blend::Replace,
            terraces(8.0.into(), over(rocks, &[(-1.0, 0.3), (1.0, 0.9)])),
            0.7.into(),
            0.0.into(),
        ),
        layer(
            206,
            Blend::Replace,
            over_surface_below(&[(0.0, 0.0), (4.0, 1.0), (10.0, 10.0)], true),
            0.3.into(),
            0.0.into(),
        ),
    ]
}

/// The second set's rectangle: from (−2,147,483,000, −100,013) to
/// (2,147,483,100, 2,147,483,648), whose edges run through chunk columns,
/// and whose columns reach both `i32` limits along z and come near them
/// along x.
pub const SECOND_FROM: [i64; 2] = [-2_147_483_000, -100_013];
pub const SECOND_TO: [i64; 2] = [2_147_483_100, 2_147_483_648];

/// Returns the second set of settings, built for the surface's tests: the
/// fixture's with Plains, Peaks and Rocks, [`second_stack`], the rectangle
/// [`SECOND_FROM`] to [`SECOND_TO`], no fill below a fill height of −60
/// over a fill margin of 48, and a material rule that follows Rocks and
/// Peaks, so a column keeps them.
pub fn build_second_settings() -> TerrainSettings {
    let fields = second_fields();
    let stack = second_stack(&fields);
    let mut settings = plain(3.0, stack, SECOND_FROM, SECOND_TO);
    settings.algorithm_version = AlgorithmVersion::LATEST;
    settings.seed = TerrainSeed(0x0123_4567_89ab_cdef);
    settings.fill = Fill::None;
    settings.fill_height = -60.0;
    settings.fill_margin = 48.0;
    settings.material_rules = vec![rule(
        301,
        Input::Key(fields[2].key),
        over(fields[1].key, &[(-1.0, -0.5), (1.0, 0.5)]),
    )];
    settings.noise_fields = fields;
    settings.other_fields = Map::new();
    settings
}

/// The second set as a world file holds it.
pub const SECOND_SETTINGS: &[u8] = include_bytes!("../fixtures/surface_settings.json");

/// The path the second set is written to when blessing.
pub const SECOND_SETTINGS_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/surface_settings.json"
);

/// Returns the second set, read from its file.
pub fn second_settings() -> TerrainSettings {
    TerrainSettings::parse(
        SECOND_SETTINGS,
        AlgorithmVersion::LATEST,
        Some(&common::materials()),
    )
    .expect("the second set reads")
}

const BAR_WEIGHT: &[u8] = include_bytes!("../../benches/reference/bar-weight.json");
const FULL: &[u8] = include_bytes!("../../benches/reference/full.json");
const REFERENCE_MATERIALS: &[u8] =
    include_bytes!("../../benches/reference/materials.json");

pub fn reference_parts() -> [(&'static str, &'static [u8]); 2] {
    [("bar-weight", BAR_WEIGHT), ("full", FULL)]
}

pub fn reference_materials() -> bvw_world_file::materials::MaterialTable {
    bvw_world_file::materials::MaterialTable::parse(REFERENCE_MATERIALS)
        .expect("the reference materials read")
}

fn reference(bytes: &[u8]) -> TerrainSettings {
    let materials = reference_materials();
    TerrainSettings::parse(bytes, AlgorithmVersion(0), Some(&materials))
        .expect("the reference settings read")
}

/// Returns just the noise stack over the rectangle of the bar-weight reference terrain.
pub fn bar_weight() -> TerrainSettings {
    let mut settings = bar_weight_materials();
    settings.soil_layers.clear();
    settings.material_rules.clear();
    settings
}

/// Returns a soil layer keyed `number`, enabled, of `material` and
/// `thickness`.
pub fn soil_layer(number: u128, material: u32, thickness: Setting) -> SoilLayer {
    SoilLayer {
        key: key(number),
        name: format!("Soil layer {number}"),
        enabled: true,
        material,
        thickness,
        other_fields: Map::new(),
    }
}

/// Returns a material rule keyed `number`, enabled, of `material`, with
/// `conditions`.
pub fn material_rule(
    number: u128,
    material: u32,
    conditions: Vec<ConditionKind>,
) -> MaterialRule {
    MaterialRule {
        key: key(number),
        name: format!("Rule {number}"),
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
}

/// Returns a range over `input` from `from` to `to`, none for an open end.
pub fn range(input: Input, from: Option<Setting>, to: Option<Setting>) -> ConditionKind {
    ConditionKind::Range { input, from, to }
}

/// Returns a range over the built-in input `input`.
pub fn range_over(
    input: BuiltInInput,
    from: Option<Setting>,
    to: Option<Setting>,
) -> ConditionKind {
    range(Input::BuiltIn(input), from, to)
}

/// Returns a soil layers condition naming the soil layers keyed `numbers`,
/// and the base if `base`.
pub fn in_soil(numbers: &[u128], base: bool) -> ConditionKind {
    ConditionKind::SoilLayers {
        soil_layers: numbers.iter().map(|number| key(*number)).collect(),
        base,
    }
}

/// Returns a chance condition of `chance`.
pub fn chance(chance: Setting) -> ConditionKind {
    ConditionKind::Chance { chance }
}

/// Returns a points curve over the built-in input `input` through `pairs`.
pub fn over_built_in(input: BuiltInInput, pairs: &[(f64, f64)]) -> Setting {
    Setting::from(Curve {
        input: Input::BuiltIn(input),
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

/// The fixture's material table's IDs: stone, grass, dirt, sand, snow,
/// gravel, moss and granite.
pub const STONE: u32 = 0;
pub const GRASS: u32 = 10;
pub const DIRT: u32 = 11;
pub const SAND: u32 = 12;
pub const SNOW: u32 = 13;
pub const GRAVEL: u32 = 14;
pub const MOSS: u32 = 15;
pub const GRANITE: u32 = 16;

/// Returns the bar-weight noise stack, its soil layers and its rules for
/// solid ground. Use the existing test material table so tests can combine
/// these settings with materials and columns from the other fixtures.
pub fn bar_weight_materials() -> TerrainSettings {
    let mut settings = reference(BAR_WEIGHT);
    settings
        .stack
        .retain(|entry| matches!(entry.kind, StackEntryKind::NoiseLayer(_)));
    settings.cave_carvers.clear();
    let rules = settings.material_rules.len();
    settings.material_rules.retain(|rule| {
        !rule.conditions.iter().any(|condition| {
            matches!(
                condition.kind,
                ConditionKind::NearestWater { .. }
                    | ConditionKind::Range {
                        input: Input::BuiltIn(
                            BuiltInInput::DistanceToWater
                                | BuiltInInput::HeightAboveWater
                                | BuiltInInput::WaterDepth
                                | BuiltInInput::Flow
                        ),
                        ..
                    }
            )
        })
    });
    assert_eq!(
        rules - settings.material_rules.len(),
        3,
        "bar-weight water rules"
    );

    const WATER: u32 = 20;
    let material = |id| {
        [GRASS, DIRT, STONE, SAND, SNOW, MOSS, GRANITE, GRAVEL, WATER]
            [usize::try_from(id - 1).unwrap()]
    };
    settings.base_material = material(settings.base_material);
    settings.water.material = material(settings.water.material);
    for soil in &mut settings.soil_layers {
        soil.material = material(soil.material);
    }
    for rule in &mut settings.material_rules {
        rule.material = material(rule.material);
    }
    settings
}

/// Returns the materials set, built for the soil layers' and material
/// rules' tests: the second set's surface, fields and rectangle, with soil
/// layers of thickness 0, 1 and a fraction, a disabled one, and ones whose
/// thickness follows a noise field and the slope; and rules over every
/// input the soil layers and material rules read, with open ends, a pinched
/// range whose ends cross, chances, a rule naming the base, a disabled rule
/// and one whose soil layers condition names nothing.
pub fn build_materials_settings() -> TerrainSettings {
    let mut settings = build_second_settings();
    let [plains, peaks, rocks] = [0, 1, 2].map(|at| settings.noise_fields[at].key);
    let mut disabled = soil_layer(503, MOSS, 5.0.into());
    disabled.enabled = false;
    settings.soil_layers = vec![
        soil_layer(501, SNOW, 0.0.into()),
        soil_layer(502, GRASS, 1.0.into()),
        disabled,
        soil_layer(504, DIRT, 1.703125.into()),
        soil_layer(505, SAND, over(peaks, &[(-1.0, 0.5), (1.0, 4.25)])),
        soil_layer(
            506,
            GRAVEL,
            over_built_in(BuiltInInput::Slope, &[(0.0, 3.0), (40.0, 0.25)]),
        ),
    ];
    let mut off = material_rule(613, SNOW, Vec::new());
    off.enabled = false;
    settings.material_rules = vec![
        // Pinched: the ends cross where Plains is high.
        material_rule(
            601,
            GRANITE,
            vec![
                in_soil(&[], true),
                range_over(
                    BuiltInInput::Height,
                    Some(over(plains, &[(-1.0, -30.0), (1.0, 10.0)])),
                    Some(over(plains, &[(-1.0, -10.0), (1.0, -20.0)])),
                ),
            ],
        ),
        material_rule(
            602,
            MOSS,
            vec![
                range_over(BuiltInInput::Depth, Some(6.0.into()), None),
                chance(0.3.into()),
            ],
        ),
        material_rule(
            603,
            STONE,
            vec![
                in_soil(&[502, 504], false),
                range_over(BuiltInInput::Slope, Some(30.0.into()), None),
            ],
        ),
        material_rule(
            604,
            SAND,
            vec![
                in_soil(&[501, 502], false),
                range_over(BuiltInInput::SurfaceHeight, None, Some(0.0.into())),
            ],
        ),
        material_rule(
            605,
            GRANITE,
            vec![
                range(Input::Key(rocks), Some(0.2.into()), None),
                chance(over(rocks, &[(-1.0, 0.0), (1.0, 0.8)])),
            ],
        ),
        material_rule(
            606,
            GRAVEL,
            vec![range_over(
                BuiltInInput::Depth,
                None,
                Some(over_built_in(
                    BuiltInInput::Slope,
                    &[(0.0, 1.5), (60.0, 3.0)],
                )),
            )],
        ),
        material_rule(
            607,
            DIRT,
            vec![
                range_over(BuiltInInput::DistanceToWater, None, Some(9.0.into())),
                chance(0.05.into()),
            ],
        ),
        material_rule(
            608,
            SAND,
            vec![range_over(BuiltInInput::WaterDepth, Some(0.5.into()), None)],
        ),
        material_rule(
            609,
            SAND,
            vec![range_over(
                BuiltInInput::HeightAboveWater,
                None,
                Some(3.0.into()),
            )],
        ),
        material_rule(
            610,
            MOSS,
            vec![
                in_soil(&[505], true),
                range_over(BuiltInInput::Flow, None, Some(1.0.into())),
                range_over(BuiltInInput::Height, None, Some(0.0.into())),
            ],
        ),
        material_rule(
            611,
            GRAVEL,
            vec![range_over(
                BuiltInInput::DepthBelowCave,
                None,
                Some(1.0.into()),
            )],
        ),
        material_rule(
            612,
            SNOW,
            vec![
                range_over(BuiltInInput::HeightAboveCave, Some(2.0.into()), None),
                range_over(BuiltInInput::Height, Some(40.0.into()), None),
                chance(over_built_in(
                    BuiltInInput::SurfaceHeight,
                    &[(40.0, 0.2), (90.0, 1.0)],
                )),
            ],
        ),
        off,
        material_rule(614, GRAVEL, vec![in_soil(&[], false)]),
    ];
    settings
}

/// The materials set as a world file holds it.
pub const MATERIALS_SETTINGS: &[u8] =
    include_bytes!("../fixtures/materials_settings.json");

/// The path the materials set is written to when blessing.
pub const MATERIALS_SETTINGS_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/materials_settings.json"
);

/// Returns the materials set, read from its file.
pub fn materials_settings() -> TerrainSettings {
    TerrainSettings::parse(
        MATERIALS_SETTINGS,
        AlgorithmVersion::LATEST,
        Some(&common::materials()),
    )
    .expect("the materials set reads")
}

/// Returns a cave carver keyed `number`, enabled, of `shape`, with the seed
/// number `number`, `feature_size`, `vertical_stretch` and `octaves`,
/// roughness 0.5, lacunarity 2 and no warp.
pub fn cave_carver(
    number: u128,
    shape: CaveShape,
    feature_size: f64,
    vertical_stretch: f64,
    octaves: u64,
) -> CaveCarver {
    CaveCarver {
        key: key(number),
        name: format!("Carver {number}"),
        enabled: true,
        shape,
        seed: number as u32,
        feature_size,
        vertical_stretch,
        octaves,
        roughness: 0.5,
        lacunarity: 2.0,
        warp_strength: 0.0,
        warp_size: 64.0,
        warp_octaves: 1,
        other_fields: Map::new(),
    }
}

/// Returns the three cave carvers of the bar-weight reference terrain.
pub fn bar_weight_carvers() -> Vec<CaveCarver> {
    reference(BAR_WEIGHT).cave_carvers
}

/// Returns deep caverns, the fourth cave carver of the full reference terrain.
pub fn deep_caverns() -> CaveCarver {
    reference(FULL)
        .cave_carvers
        .into_iter()
        .find(|carver| carver.name == "deep caverns")
        .unwrap()
}

/// Returns the bar-weight reference terrain with its soil layers, material
/// rules and three cave carvers.
pub fn bar_weight_caves() -> TerrainSettings {
    let mut settings = bar_weight_materials();
    settings.cave_carvers = bar_weight_carvers();
    settings
}

/// Returns a points curve over the built-in input `input` through
/// `points`, each value a setting.
pub fn over_points_built_in(input: BuiltInInput, points: Vec<(f64, Setting)>) -> Setting {
    Setting::from(Curve {
        input: Input::BuiltIn(input),
        form: CurveForm::Points {
            points: points
                .into_iter()
                .map(|(input, value)| CurvePoint {
                    input,
                    value,
                    other_fields: Map::new(),
                })
                .collect(),
            repeat: false,
        },
        other_fields: Map::new(),
    })
}

/// Returns the bar-weight reference terrain with its soil layers, material
/// rules and three cave carvers, topped by the stone over caves rule
/// from the full reference terrain.
pub fn bar_weight_cave_rules() -> TerrainSettings {
    let mut settings = bar_weight_caves();
    let mut stone_over_caves = reference(FULL)
        .material_rules
        .into_iter()
        .find(|rule| rule.name == "Stone over caves")
        .unwrap();
    stone_over_caves.material = STONE;
    settings.material_rules.push(stone_over_caves);
    settings
}
