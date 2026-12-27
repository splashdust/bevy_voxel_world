//! Soil layers and material rules: depth and soil layers, the rules and
//! their conditions, the inputs not worked out yet, runs down a column, the
//! coarse cell's topmost voxel, the base top, the rules that can match
//! nothing, and the golden fixtures.

#![cfg(feature = "precompute")]

mod columns;
mod common;
mod golden;
mod near;
mod noise;
mod stacks;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use bvw_terrain_core::caves::{CaveInputs, Caves};
use bvw_terrain_core::column::{KeptColumn, fixed};
use bvw_terrain_core::materials::{
    ColumnMaterials, Materials, NearCaves, NoMatch, NoMatchReason, chance_hash,
    chance_value, matching_nothing, topmost,
};
use bvw_terrain_core::noise::ColumnBox;
use bvw_terrain_core::settings::{ConditionKind, Fill, MaterialRule, TerrainSettings};
use bvw_terrain_core::surface::Surface;
use bvw_terrain_core::{BuiltInInput, CueReading, Input, Reading, Setting, hash};
use serde_json::Map;
use uuid::Uuid;

use noise::{field, key, over};
use stacks::{
    DIRT, GRASS, MOSS, SAND, SNOW, STONE, chance, in_soil, material_rule, over_built_in,
    plain, range, range_over, soil_layer,
};

/// No voxel.
const NONE: [i32; 0] = [];

/// Returns plain settings, flat at 0 over a rectangle around the origin,
/// with `soil_layers` and `rules`, bottom first, over a base of stone.
fn with(
    soil_layers: Vec<bvw_terrain_core::settings::SoilLayer>,
    rules: Vec<MaterialRule>,
) -> TerrainSettings {
    let mut settings = plain(0.0, Vec::new(), [-100, -100], [100, 100]);
    settings.base_material = STONE;
    settings.soil_layers = soil_layers;
    settings.material_rules = rules;
    settings
}

/// Returns the column of `materials` whose kept surface is `surface`, its
/// slope `slope`, and its kept noise fields `fields`.
fn column(
    materials: &Materials,
    surface: f64,
    slope: f64,
    fields: &[f64],
) -> ColumnMaterials {
    let kept = KeptColumn::dry(
        fixed::steps(surface, fixed::HEIGHT),
        fixed::steps(slope, fixed::SLOPE),
    );
    materials.column(&kept, fields)
}

/// Returns the material ID `materials` gives the voxel at height `y` of
/// `column`, at x and z 0.
fn material(materials: &Materials, column: &ColumnMaterials, y: i32) -> u32 {
    materials.choices()
        [materials.choice(column.view(), [0, y, 0], NearCaves::NONE) as usize]
}

/// Returns the material IDs of the solid voxels of `column` from y = 0 up.
fn materials_up(materials: &Materials, column: &ColumnMaterials) -> Vec<u32> {
    let surface = column.view().surface();
    (0..)
        .take_while(|y| f64::from(*y) + 0.5 < surface)
        .map(|y| material(materials, column, y))
        .collect()
}

/// Returns a soil layer keyed `number` of `material` and `thickness`,
/// disabled.
fn disabled_soil(
    number: u128,
    material: u32,
    thickness: f64,
) -> bvw_terrain_core::settings::SoilLayer {
    let mut layer = soil_layer(number, material, thickness.into());
    layer.enabled = false;
    layer
}

#[test]
fn a_voxel_lies_in_the_soil_layer_whose_depths_hold_its_depth() {
    // One 1 thick, one of 0, a disabled one, and one 2.3 thick.
    let settings = with(
        vec![
            soil_layer(1, GRASS, 1.0.into()),
            soil_layer(2, SNOW, 0.0.into()),
            disabled_soil(3, MOSS, 4.0),
            soil_layer(4, DIRT, 2.3.into()),
        ],
        Vec::new(),
    );
    let materials = Materials::new(&settings);
    assert_eq!(materials.choices(), [GRASS, SNOW, DIRT, STONE]);
    assert_eq!(materials.base(), 3);
    for fraction in 0..256 {
        // The surface 10 + fraction/256, in 256ths of a voxel.
        let surface_256 = 2_560 + fraction;
        let surface = f64::from(surface_256) / 256.0;
        let column = column(&materials, surface, 0.0, &[]);
        assert_eq!(column.view().depths(&materials), [1.0, 1.0, 3.3]);
        let mut counts = [0; 4];
        for y in -5..20 {
            if f64::from(y) + 0.5 >= surface {
                continue;
            }
            let layer =
                materials.soil_layer(column.view(), surface - (f64::from(y) + 0.5));
            counts[layer] += 1;
            assert_eq!(
                materials.choice(column.view(), [0, y, 0], NearCaves::NONE),
                layer as u32
            );
            // Depth in 256ths: whole numbers, so the expected layer is
            // counted without rounding. 3.3 voxels is 844.8 of them.
            let depth_256 = surface_256 - 128 - 256 * y;
            let expected = if depth_256 <= 256 {
                0
            } else if depth_256 <= 844 {
                2
            } else {
                3
            };
            assert_eq!(layer, expected, "surface {surface}, y {y}");
        }
        assert_eq!(counts[0], 1, "1 thick holds one voxel: surface {surface}");
        assert_eq!(counts[1], 0, "0 thick holds none");
        let fractional = (0..25)
            .map(|y| surface_256 - 128 - 256 * (y - 5))
            .filter(|depth| 256 < *depth && *depth <= 844)
            .count();
        assert_eq!(counts[2], fractional, "surface {surface}");
        assert!((2..=3).contains(&counts[2]));
    }
}

#[test]
fn a_thickness_follows_its_columns_kept_inputs_once_per_column() {
    let peaks = key(102);
    let settings = with(
        vec![
            soil_layer(
                1,
                SNOW,
                over_built_in(BuiltInInput::SurfaceHeight, &[(10.0, 0.0), (20.0, 2.0)]),
            ),
            soil_layer(
                2,
                GRASS,
                over_built_in(BuiltInInput::Slope, &[(0.0, 3.0), (40.0, 1.0)]),
            ),
            soil_layer(3, DIRT, over(peaks, &[(-1.0, 1.0), (1.0, 5.0)])),
        ],
        Vec::new(),
    );
    let materials = Materials::new(&settings);
    // Plain settings have no noise fields, so a key reads as a value map: 0.
    let column = column(&materials, 20.0, 40.0, &[]);
    assert_eq!(column.view().depths(&materials), [2.0, 3.0, 6.0]);
    let column_flat = self::column(&materials, 25.0, 0.0, &[]);
    assert_eq!(column_flat.view().depths(&materials), [2.0, 5.0, 8.0]);

    // Over the materials set, a tile's cells and each column worked out
    // alone, from its kept inputs, agree bit for bit.
    let settings = stacks::materials_settings();
    let surface = Surface::new(&settings);
    let materials = Materials::new(&settings);
    assert_eq!(materials.kept_inputs(), surface.kept_inputs());
    for (level, first) in [(0u8, [0, 0]), (2, [-128, 4096]), (3, [-2_147_483_008, 512])] {
        let mut tile = surface.empty_tile(level, first);
        surface.work_out_tile(&mut tile);
        let worked = materials.tile(&tile);
        for j in 0..34 {
            for i in 0..34 {
                let at = tile.cell_column([i, j]);
                let Ok(at) = at
                    .map(i32::try_from)
                    .into_iter()
                    .collect::<Result<Vec<_>, _>>()
                else {
                    continue;
                };
                let alone = alone(&surface, &materials, [at[0], at[1]]);
                assert_eq!(
                    worked.column([i, j]),
                    alone.view(),
                    "{at:?} at level {level}"
                );
            }
        }
    }
}

/// Returns the materials of the column `at` of `surface`, worked out alone
/// from its kept inputs, or the fill column's beyond the rectangle.
fn alone(surface: &Surface, materials: &Materials, at: [i32; 2]) -> ColumnMaterials {
    let (kept, fields) = kept(surface, at);
    materials.column(&kept, &fields)
}

/// Returns the kept inputs of the column `at`: its built-in values, and its
/// kept noise fields in voxels' units, the fill column's beyond the
/// rectangle.
fn kept(surface: &Surface, at: [i32; 2]) -> (KeptColumn, Vec<f64>) {
    match surface.column(at) {
        Some(values) => (
            values.kept,
            values
                .kept_fields
                .iter()
                .map(|steps| fixed::value(*steps, fixed::FIELD))
                .collect(),
        ),
        None => (
            surface.fill_column(),
            vec![0.0; surface.kept_inputs().len()],
        ),
    }
}

#[test]
fn rules_are_tested_from_the_top_down_and_the_first_that_holds_wins() {
    let mut disabled = material_rule(13, SNOW, Vec::new());
    disabled.enabled = false;
    let soil = vec![soil_layer(1, GRASS, 2.0.into())];
    let rules = vec![
        material_rule(11, DIRT, Vec::new()),
        material_rule(
            12,
            SAND,
            vec![range_over(BuiltInInput::Height, Some(5.0.into()), None)],
        ),
        disabled,
    ];
    let materials = Materials::new(&with(soil.clone(), rules.clone()));
    assert_eq!(materials.choices(), [GRASS, STONE, DIRT, SAND]);
    let column = column(&materials, 10.0, 0.0, &[]);
    let expected = [DIRT, DIRT, DIRT, DIRT, DIRT, SAND, SAND, SAND, SAND, SAND];
    assert_eq!(materials_up(&materials, &column), expected);

    // Without the rule of no conditions, the soil layer and the base show
    // below the range.
    let materials = Materials::new(&with(soil.clone(), rules[1..].to_vec()));
    let column = self::column(&materials, 10.0, 0.0, &[]);
    let expected = [
        STONE, STONE, STONE, STONE, STONE, SAND, SAND, SAND, SAND, SAND,
    ];
    assert_eq!(materials_up(&materials, &column), expected);
    // Without rules, the soil layer and the base.
    let materials = Materials::new(&with(soil, Vec::new()));
    let column = self::column(&materials, 10.0, 0.0, &[]);
    let expected = [
        STONE, STONE, STONE, STONE, STONE, STONE, STONE, STONE, GRASS, GRASS,
    ];
    assert_eq!(materials_up(&materials, &column), expected);
}

#[test]
fn a_range_holds_from_its_from_up_to_its_to_with_open_ends_left_out() {
    let field_key = key(7);
    let rule = |number, condition| material_rule(number, SAND, vec![condition]);
    let settings_of = |condition: ConditionKind| {
        let mut settings = with(Vec::new(), vec![rule(1, condition)]);
        settings.noise_fields = vec![field(7, 7, bvw_terrain_core::settings::Style::Fbm)];
        settings
    };
    // Which of the voxels 0..10 under a surface of 10 the range holds in,
    // in a column of slope 20 whose field is 0.25.
    let holds = |condition: ConditionKind| -> Vec<i32> {
        let materials = Materials::new(&settings_of(condition));
        let column = column(&materials, 10.0, 20.0, &[0.25]);
        (0..10)
            .filter(|y| material(&materials, &column, *y) == SAND)
            .collect()
    };
    let n = |v: f64| Some(Setting::from(v));
    // Height is y + 0.5.
    assert_eq!(holds(range_over(BuiltInInput::Height, n(7.5), n(8.5))), [7]);
    assert_eq!(holds(range_over(BuiltInInput::Height, n(7.6), n(9.5))), [8]);
    assert_eq!(
        holds(range_over(BuiltInInput::Height, None, n(2.5))),
        [0, 1]
    );
    assert_eq!(
        holds(range_over(BuiltInInput::Height, n(8.5), None)),
        [8, 9]
    );
    // Depth is 10 − (y + 0.5).
    assert_eq!(holds(range_over(BuiltInInput::Depth, n(1.0), n(2.0))), [8]);
    assert_eq!(holds(range_over(BuiltInInput::Depth, None, n(1.5))), [9]);
    assert_eq!(holds(range_over(BuiltInInput::Depth, n(8.5), None)), [0, 1]);
    // The column's: the slope 20, the surface height 10 and the field 0.25.
    let all: Vec<i32> = (0..10).collect();
    assert_eq!(
        holds(range_over(BuiltInInput::Slope, n(20.0), n(21.0))),
        all
    );
    assert_eq!(holds(range_over(BuiltInInput::Slope, None, n(20.0))), NONE);
    assert_eq!(
        holds(range_over(BuiltInInput::SurfaceHeight, n(10.0), None)),
        all
    );
    assert_eq!(
        holds(range_over(BuiltInInput::SurfaceHeight, n(10.1), None)),
        NONE
    );
    assert_eq!(holds(range(Input::Key(field_key), n(0.25), n(0.5))), all);
    assert_eq!(holds(range(Input::Key(field_key), n(-1.0), n(0.25))), NONE);
    // Both ends open: everything.
    assert_eq!(holds(range_over(BuiltInInput::Height, None, None)), all);
    // Ends that meet or cross: nothing.
    assert_eq!(
        holds(range_over(BuiltInInput::Height, n(5.5), n(5.5))),
        NONE
    );
    assert_eq!(holds(range_over(BuiltInInput::Depth, n(5.0), n(2.0))), NONE);
    // Ends over a column's input, evaluated once a column: from 3 at a
    // surface of 10, to 4.5 at a surface of 10, pinching to nothing where
    // the surface is 20.
    let pinch = range_over(
        BuiltInInput::Height,
        Some(over_built_in(
            BuiltInInput::SurfaceHeight,
            &[(10.0, 3.0), (20.0, 10.0)],
        )),
        Some(over_built_in(
            BuiltInInput::SurfaceHeight,
            &[(10.0, 4.5), (20.0, 5.0)],
        )),
    );
    assert_eq!(holds(pinch.clone()), [3]);
    let materials = Materials::new(&settings_of(pinch));
    let high = column(&materials, 20.0, 20.0, &[0.25]);
    assert!(!high.view().possible()[0]);
    assert!((0..20).all(|y| material(&materials, &high, y) == STONE));
}

#[test]
fn a_soil_layers_condition_holds_in_the_soil_layers_it_names() {
    let soil = || {
        vec![
            soil_layer(1, GRASS, 1.0.into()),
            disabled_soil(2, MOSS, 2.0),
            soil_layer(3, DIRT, 2.0.into()),
        ]
    };
    let up = |condition: ConditionKind| {
        let materials =
            Materials::new(&with(soil(), vec![material_rule(9, SAND, vec![condition])]));
        let column = column(&materials, 6.0, 0.0, &[]);
        materials_up(&materials, &column)
    };
    let (s, g, d, b) = (SAND, GRASS, DIRT, STONE);
    assert_eq!(up(in_soil(&[1], false)), [b, b, b, d, d, s]);
    assert_eq!(up(in_soil(&[3], false)), [b, b, b, s, s, g]);
    assert_eq!(up(in_soil(&[1, 3], true)), [s, s, s, s, s, s]);
    assert_eq!(up(in_soil(&[], true)), [s, s, s, d, d, g]);
    // Naming nothing, or a disabled soil layer, never holds.
    assert_eq!(up(in_soil(&[], false)), [b, b, b, d, d, g]);
    assert_eq!(up(in_soil(&[2], false)), [b, b, b, d, d, g]);
    // Two such conditions hold where both do.
    let materials = Materials::new(&with(
        soil(),
        vec![material_rule(
            9,
            SAND,
            vec![in_soil(&[1, 3], false), in_soil(&[3], true)],
        )],
    ));
    let column = column(&materials, 6.0, 0.0, &[]);
    assert_eq!(materials_up(&materials, &column), [b, b, b, s, s, g]);
}

#[test]
fn a_chance_holds_where_the_voxels_hash_with_the_rules_key_falls_below_it() {
    let rule_key = key(0x1234_5678_9abc_def0_0fed_cba9_8765_4321);
    let (high, low) = rule_key.as_u64_pair();
    for position in [[0, 0, 0], [-1, 5, -7], [i32::MAX, i32::MIN, 3]] {
        let [x, y, z] = position;
        let expected = hash(hash(hash(hash(high, low), x), y), z);
        assert_eq!(chance_hash(rule_key, position), expected);
    }
    assert_eq!(chance_value(0), 0.0);
    assert_eq!(chance_value(u64::MAX), 1.0 - 1.0 / 9_007_199_254_740_992.0);
    assert_eq!(chance_value(1 << 11), 1.0 / 9_007_199_254_740_992.0);

    let speckled = |chances: &[(u128, f64)]| -> Vec<Vec<bool>> {
        let rules = chances
            .iter()
            .map(|(number, value)| {
                material_rule(*number, SAND, vec![chance((*value).into())])
            })
            .collect();
        let materials = Materials::new(&with(Vec::new(), rules));
        let column = column(&materials, 1_000.0, 0.0, &[]);
        let mut grid = Vec::new();
        for x in -20..20 {
            for z in -20..20 {
                grid.push(
                    (0..20)
                        .map(|y| {
                            materials.choices()[materials.choice(
                                column.view(),
                                [x, y, z],
                                NearCaves::NONE,
                            ) as usize]
                                == SAND
                        })
                        .collect(),
                );
            }
        }
        grid
    };
    let count = |grid: &[Vec<bool>]| grid.iter().flatten().filter(|s| **s).count();
    assert_eq!(count(&speckled(&[(1, 0.0)])), 0, "chance 0 never holds");
    assert_eq!(
        count(&speckled(&[(1, 1.0)])),
        32_000,
        "chance 1 always does"
    );
    let a = speckled(&[(1, 0.3)]);
    let b = speckled(&[(2, 0.3)]);
    let (in_a, in_b) = (count(&a), count(&b));
    assert!((8_800..10_400).contains(&in_a), "{in_a}");
    assert!((8_800..10_400).contains(&in_b), "{in_b}");
    // Two rules of the same chance and different keys speckle different
    // voxels: about 0.3 of one's lie in the other's.
    let both = a
        .iter()
        .flatten()
        .zip(b.iter().flatten())
        .filter(|(a, b)| **a && **b)
        .count();
    assert!((2_200..3_400).contains(&both), "{both}");
}

#[test]
fn inputs_not_worked_out_yet_read_what_a_terrain_without_them_has() {
    let n = |v: f64| Some(Setting::from(v));
    let value_map = Input::Key(key(0xa1));
    let cue = Input::Cue(CueReading {
        cue: key(0xa2),
        reading: Reading::Weight,
        other_fields: Map::new(),
    });
    let holds = |conditions: Vec<ConditionKind>| {
        let materials =
            Materials::new(&with(Vec::new(), vec![material_rule(1, SAND, conditions)]));
        let column = column(&materials, 10.0, 0.0, &[]);
        let up = materials_up(&materials, &column);
        assert!(up.iter().all(|m| *m == up[0]), "{up:?}");
        up[0] == SAND
    };
    // Value maps and cue readings read 0.
    assert!(holds(vec![range(value_map.clone(), n(0.0), n(0.1))]));
    assert!(!holds(vec![range(value_map, n(0.1), None)]));
    assert!(holds(vec![range(cue.clone(), None, n(0.1))]));
    assert!(!holds(vec![range(cue, n(0.1), None)]));
    // Without cave carvers, the cave inputs are infinite: an open upper end
    // holds, a closed one never.
    for input in [BuiltInInput::DepthBelowCave, BuiltInInput::HeightAboveCave] {
        assert!(holds(vec![range_over(input, n(0.0), None)]));
        assert!(holds(vec![range_over(input, None, None)]));
        assert!(!holds(vec![range_over(input, None, n(1.0e300))]));
        assert!(!holds(vec![range_over(input, n(0.0), n(1.0))]));
    }
    // Every column is dry: water depth and flow 0, distance to water 8⅓.
    assert!(holds(vec![range_over(
        BuiltInInput::WaterDepth,
        n(0.0),
        n(0.01)
    )]));
    assert!(holds(vec![range_over(BuiltInInput::Flow, None, n(1.0))]));
    assert!(!holds(vec![range_over(BuiltInInput::Flow, n(1.0), None)]));
    assert!(holds(vec![range_over(
        BuiltInInput::DistanceToWater,
        n(8.33),
        n(8.34)
    )]));
    assert!(!holds(vec![range_over(
        BuiltInInput::DistanceToWater,
        None,
        n(8.0)
    )]));
    // Height above water has no value: no range over it holds, even open.
    assert!(!holds(vec![range_over(
        BuiltInInput::HeightAboveWater,
        None,
        None
    )]));
    assert!(!holds(vec![range_over(
        BuiltInInput::HeightAboveWater,
        n(-1e300),
        n(1e300)
    )]));
    // Nor does nearest water.
    assert!(!holds(vec![ConditionKind::NearestWater {
        water: vec![
            bvw_terrain_core::settings::WaterKind::Sea,
            bvw_terrain_core::settings::WaterKind::Lake,
            bvw_terrain_core::settings::WaterKind::River,
        ],
    }]));
    // A curve over height above water gives its last point's value.
    let settings = with(
        vec![soil_layer(
            1,
            GRASS,
            over_built_in(BuiltInInput::HeightAboveWater, &[(0.0, 1.0), (10.0, 4.0)]),
        )],
        Vec::new(),
    );
    let materials = Materials::new(&settings);
    let column = column(&materials, 10.0, 0.0, &[]);
    assert_eq!(column.view().depths(&materials), [4.0]);
    // And a curve over distance to water reads 8⅓.
    let settings = with(
        vec![soil_layer(
            1,
            GRASS,
            over_built_in(
                BuiltInInput::DistanceToWater,
                &[(0.0, 1.0), (25.0 / 3.0, 3.0)],
            ),
        )],
        Vec::new(),
    );
    let materials = Materials::new(&settings);
    let column = self::column(&materials, 10.0, 0.0, &[]);
    assert_eq!(column.view().depths(&materials), [3.0]);
}

/// Returns a wet lake column of the surface `surface`, its water level
/// `level`, and `flow`.
fn wet_column(surface: f64, level: f64, flow: i32) -> KeptColumn {
    KeptColumn {
        distance_to_water: 0,
        nearest_water: Some(bvw_terrain_core::settings::WaterKind::Lake),
        water_level: Some(fixed::steps(level, fixed::HEIGHT)),
        flow,
        ..KeptColumn::dry(fixed::steps(surface, fixed::HEIGHT), 0)
    }
}

#[test]
fn water_inputs_and_the_nearest_water_condition_read_the_columns_water() {
    use bvw_terrain_core::settings::WaterKind;
    let n = |v: f64| Some(Setting::from(v));
    let holds = |kept: &KeptColumn, conditions: Vec<ConditionKind>| {
        let mut settings = with(Vec::new(), vec![material_rule(1, SAND, conditions)]);
        settings.water.enabled = true;
        let materials = Materials::new(&settings);
        let column = materials.column(kept, &[]);
        materials.choices()
            [materials.choice(column.view(), [0, 5, 0], NearCaves::NONE) as usize]
            == SAND
    };
    let over = |input, from, to| range_over(input, from, to);
    // A lake column: depth 2.25, distance 0, 2.25 below the water.
    let lake = wet_column(10.0, 12.25, 1_000);
    assert!(holds(
        &lake,
        vec![over(BuiltInInput::WaterDepth, n(2.0), n(3.0))]
    ));
    assert!(!holds(
        &lake,
        vec![over(BuiltInInput::WaterDepth, n(2.5), None)]
    ));
    assert!(holds(
        &lake,
        vec![over(BuiltInInput::Flow, n(1_000.0), None)]
    ));
    assert!(!holds(
        &lake,
        vec![over(BuiltInInput::Flow, None, n(1_000.0))]
    ));
    assert!(holds(
        &lake,
        vec![over(BuiltInInput::DistanceToWater, None, n(0.5))]
    ));
    assert!(holds(
        &lake,
        vec![over(BuiltInInput::HeightAboveWater, n(-3.0), n(-2.0))]
    ));
    let nearest =
        |kinds: Vec<WaterKind>| vec![ConditionKind::NearestWater { water: kinds }];
    assert!(holds(&lake, nearest(vec![WaterKind::Lake])));
    assert!(!holds(
        &lake,
        nearest(vec![WaterKind::Sea, WaterKind::River])
    ));
    // A dry column 4 voxels from a river, whose water stands at 7.
    let bank = KeptColumn {
        distance_to_water: 12,
        nearest_water: Some(WaterKind::River),
        water_level: Some(fixed::steps(7.0, fixed::HEIGHT)),
        ..KeptColumn::dry(fixed::steps(10.0, fixed::HEIGHT), 0)
    };
    assert!(holds(
        &bank,
        vec![over(BuiltInInput::WaterDepth, n(0.0), n(0.01))]
    ));
    assert!(holds(
        &bank,
        vec![over(BuiltInInput::DistanceToWater, n(3.9), n(4.1))]
    ));
    assert!(holds(
        &bank,
        vec![over(BuiltInInput::HeightAboveWater, n(2.9), n(3.1))]
    ));
    assert!(holds(&bank, nearest(vec![WaterKind::River])));
    assert!(!holds(&bank, nearest(vec![WaterKind::Lake])));
    // Beyond the cap, nothing.
    let far = KeptColumn::dry(fixed::steps(10.0, fixed::HEIGHT), 0);
    assert!(!holds(
        &far,
        nearest(vec![WaterKind::Sea, WaterKind::Lake, WaterKind::River])
    ));
    assert!(!holds(
        &far,
        vec![over(BuiltInInput::HeightAboveWater, None, None)]
    ));
    // A wet column's base top lies at or below its highest water voxel,
    // 12, though its surface is 20.3.
    let materials = Materials::new(&with(Vec::new(), Vec::new()));
    let risen = wet_column(20.3, 12.9, 0);
    let view = materials.column(&risen, &[]);
    assert_eq!(view.view().highest_water_voxel(), Some(12));
    assert_eq!(materials.base_top(view.view()), 12.0);
    let dry_view =
        materials.column(&KeptColumn::dry(fixed::steps(20.3, fixed::HEIGHT), 0), &[]);
    assert!(materials.base_top(dry_view.view()) > 12.0);
}

#[test]
fn a_coarse_cells_topmost_voxel_is_its_highest_below_the_surface() {
    let surface = 10.0 + 77.0 / 256.0;
    assert_eq!(topmost(surface, 0, 9), Some(9));
    assert_eq!(topmost(surface, 0, 10), None);
    assert_eq!(topmost(surface, 3, 8), Some(9));
    assert_eq!(topmost(surface, 3, 0), Some(7));
    assert_eq!(topmost(surface, 3, 16), None);
    assert_eq!(topmost(10.5, 3, 8), Some(9));
    assert_eq!(topmost(10.5 + 1.0 / 256.0, 3, 8), Some(10));
    assert_eq!(topmost(-3.25, 2, -8), Some(-5));
    assert_eq!(topmost(-3.25, 2, -4), Some(-4));
    assert_eq!(topmost(-3.25, 2, 0), None);
    assert_eq!(topmost(1e9, 5, 64), Some(95));
    // Near the limits of an i32.
    assert_eq!(topmost(3.0e9, 5, 2_147_483_616), Some(2_147_483_647));
    assert_eq!(topmost(-3.0e9, 5, -2_147_483_648), None);
    assert_eq!(
        topmost(-2_147_483_646.0, 5, -2_147_483_648),
        Some(-2_147_483_647)
    );
    for level in 0..=5u8 {
        for fraction in 0..64 {
            let surface = -7.0 + f64::from(fraction) * 0.25;
            for corner in (-16..16).map(|cell| cell << level) {
                let picked = topmost(surface, level, corner);
                let below = |y: i32| f64::from(y) + 0.5 < surface;
                let expected = (corner..corner + (1 << level)).rev().find(|y| below(*y));
                assert_eq!(picked, expected.filter(|_| below(corner)));
            }
        }
    }
}

/// Returns the shared fixture, the bar-weight terrain with and without
/// caves, and the materials settings for checking runs of voxels.
fn sets() -> [(&'static str, TerrainSettings); 4] {
    [
        ("the fixture", common::settings()),
        ("the bar-weight stack", stacks::bar_weight_materials()),
        ("the bar-weight caves", stacks::bar_weight_cave_rules()),
        ("the materials set", stacks::materials_settings()),
    ]
}

/// Returns, for the cell `cell` of the worked-out `tile` and `worked`, the
/// heights of the topmost voxels of the solid cells of the `count` samples
/// from the height `bottom` up, at `level`.
fn picked(view_surface: f64, level: u8, bottom: i32, count: i32) -> Vec<i32> {
    (0..count)
        .filter_map(|k| topmost(view_surface, level, bottom + (k << level)))
        .collect()
}

#[test]
fn runs_down_a_column_give_each_voxel_the_bits_of_evaluating_it_alone() {
    for (name, settings) in sets() {
        let surface = Surface::new(&settings);
        let materials = Materials::new(&settings);
        let caves = Caves::new(&settings);
        let mut rules_chosen = std::collections::BTreeSet::new();
        for level in 0..=3u8 {
            for first in [[0, 0], [-640, 352], [1_504, -1_984]] {
                let span = 32 << level;
                let first = first.map(|along: i32| along.div_euclid(span) * span);
                let mut tile = surface.empty_tile(level, first);
                surface.work_out_tile(&mut tile);
                let worked = materials.tile(&tile);
                for j in 1..33 {
                    for i in 1..33 {
                        let view = worked.column([i, j]);
                        let at = tile.cell_column([i, j]).map(|c| c as i32);
                        let h = view.surface();
                        // Two chunks' samples, from one under the surface.
                        let bottom = ((h.floor() as i32).div_euclid(span) - 1) * span;
                        let ys = picked(h, level, bottom, 64);
                        let near: Vec<NearCaves> = ys
                            .iter()
                            .map(|y| {
                                near::alone(
                                    &materials,
                                    &caves,
                                    &surface,
                                    view,
                                    [at[0], *y, at[1]],
                                )
                            })
                            .collect();
                        let mut runs = vec![0; ys.len()];
                        materials.column_choices(view, at, &ys, Some(&near), &mut runs);
                        for ((y, run), near) in ys.iter().zip(&runs).zip(&near) {
                            let alone = materials.choice(view, [at[0], *y, at[1]], *near);
                            assert_eq!(
                                *run, alone,
                                "{name}: {at:?}, y {y}, level {level}"
                            );
                            if alone > materials.base() {
                                rules_chosen.insert(alone);
                            }
                        }
                    }
                }
            }
        }
        assert!(rules_chosen.len() >= 3, "{name}: {rules_chosen:?}");
    }
}

#[test]
fn a_columns_base_top_is_its_surface_less_its_soil_lowered_where_a_rule_can_match() {
    let soil = || {
        vec![
            soil_layer(1, GRASS, 2.0.into()),
            soil_layer(2, DIRT, 3.0.into()),
        ]
    };
    let n = |v: f64| Some(Setting::from(v));
    let base_top = |rules: Vec<MaterialRule>, slope: f64| {
        let materials = Materials::new(&with(soil(), rules));
        let column = column(&materials, 20.0, slope, &[]);
        materials.base_top(column.view())
    };
    let rule = |material, conditions| vec![material_rule(1, material, conditions)];
    assert_eq!(base_top(Vec::new(), 0.0), 15.0);
    // A range over height sets its from end.
    let height = range_over(BuiltInInput::Height, n(12.0), n(30.0));
    assert_eq!(base_top(rule(SAND, vec![height.clone()]), 0.0), 12.0);
    // One over depth sets the surface less its to end.
    let depth = range_over(BuiltInInput::Depth, n(1.0), n(8.0));
    assert_eq!(base_top(rule(SAND, vec![depth]), 0.0), 12.0);
    // The highest floor of a rule's conditions is its lowest.
    let both = vec![
        range_over(BuiltInInput::Depth, None, n(8.5)),
        range_over(BuiltInInput::Height, n(11.0), None),
    ];
    assert_eq!(base_top(rule(SAND, both), 0.0), 11.5);
    // A soil layers condition not naming the base sets the surface less the
    // total thickness, so it never lowers it.
    assert_eq!(base_top(rule(SAND, vec![in_soil(&[1], false)]), 0.0), 15.0);
    // No floor: it can match at any depth.
    let anywhere = base_top(rule(SAND, vec![in_soil(&[1], true)]), 0.0);
    assert_eq!(anywhere, f64::NEG_INFINITY);
    assert_eq!(base_top(rule(SAND, Vec::new()), 0.0), f64::NEG_INFINITY);
    let open = range_over(BuiltInInput::Height, None, n(30.0));
    assert_eq!(base_top(rule(SAND, vec![open]), 0.0), f64::NEG_INFINITY);
    // A rule of the base material never lowers it.
    assert_eq!(base_top(rule(STONE, Vec::new()), 0.0), 15.0);
    // Nor does one that can't match in the column.
    let steep = range_over(BuiltInInput::Slope, n(30.0), None);
    assert_eq!(base_top(rule(SAND, vec![steep.clone()]), 0.0), 15.0);
    assert_eq!(base_top(rule(SAND, vec![steep]), 45.0), f64::NEG_INFINITY);
    assert_eq!(base_top(rule(SAND, vec![chance(0.0.into())]), 0.0), 15.0);
    assert_eq!(base_top(rule(SAND, vec![in_soil(&[], false)]), 0.0), 15.0);
    let cave = range_over(BuiltInInput::DepthBelowCave, None, n(1.0));
    assert_eq!(base_top(rule(SAND, vec![cave]), 0.0), 15.0);
    let pinched = range_over(BuiltInInput::Height, n(12.0), n(11.0));
    assert_eq!(base_top(rule(SAND, vec![pinched]), 0.0), 15.0);
    // The lowest of every rule.
    let rules = vec![
        material_rule(1, SAND, vec![height]),
        material_rule(
            2,
            SNOW,
            vec![range_over(BuiltInInput::Height, n(9.0), None)],
        ),
    ];
    assert_eq!(base_top(rules, 0.0), 9.0);
}

/// A range over depth below a cave with a closed upper end sets the lowest
/// cave air can be less the voxels it holds, and one over height above a
/// cave the lowest cave air can be: the surface less the deepest any
/// enabled carver reaches, or the lowest of the carvers' heights where
/// that's higher. An open upper end sets no floor, and without a carver
/// that can carve, no range with a closed one holds.
#[test]
fn a_range_over_a_cave_input_sets_a_floor_where_cave_air_can_be() {
    let n = |v: f64| Some(Setting::from(v));
    let rooms = |openness| {
        stacks::cave_carver(
            1,
            bvw_terrain_core::settings::CaveShape::Rooms {
                style: bvw_terrain_core::settings::Style::Fbm,
                openness,
            },
            64.0,
            1.0,
            1,
        )
    };
    // Carving down to 128 below the surface, at every height.
    let band = || {
        rooms(over_built_in(
            BuiltInInput::Depth,
            &[(0.0, 0.0), (16.0, 0.35), (112.0, 0.35), (128.0, 0.0)],
        ))
    };
    // Carving at every depth, from height -200 up to 60.
    let heights = || {
        rooms(over_built_in(
            BuiltInInput::Height,
            &[(-200.0, 0.0), (-150.0, 0.3), (40.0, 0.3), (60.0, 0.0)],
        ))
    };
    let base_top = |carvers: Vec<_>, condition: ConditionKind, surface: f64| {
        let mut settings = with(
            vec![soil_layer(1, GRASS, 2.0.into())],
            vec![material_rule(1, SAND, vec![condition])],
        );
        settings.cave_carvers = carvers;
        let materials = Materials::new(&settings);
        let column = column(&materials, surface, 0.0, &[]);
        materials.base_top(column.view())
    };
    let below = |from, to| range_over(BuiltInInput::DepthBelowCave, from, to);
    let above = |from, to| range_over(BuiltInInput::HeightAboveCave, from, to);
    // Below 1 holds the one voxel under cave air, and below n, n of them.
    assert_eq!(
        base_top(vec![band()], below(None, n(1.0)), 20.0),
        20.0 - 128.0 - 1.0
    );
    assert_eq!(base_top(vec![band()], below(n(0.0), n(3.0)), 20.0), -111.0);
    // Below 1.6 holds two: 0.5 and 1.5.
    assert_eq!(base_top(vec![band()], below(None, n(1.6)), 20.0), -110.0);
    assert_eq!(base_top(vec![band()], above(None, n(3.0)), 20.0), -108.0);
    // Without a bound on depth, the carvers' lowest height.
    assert_eq!(base_top(vec![heights()], below(None, n(1.0)), 20.0), -201.0);
    assert_eq!(base_top(vec![heights()], above(None, n(2.0)), 20.0), -200.0);
    // The higher of the two, for a carver bounded on both: down to 128
    // below the surface, and from height -50 up.
    let high = over_built_in(BuiltInInput::Height, &[(-50.0, 0.0), (-40.0, 0.3)]);
    let bounded = || {
        vec![rooms(stacks::over_points_built_in(
            BuiltInInput::Depth,
            vec![
                (0.0, 0.0.into()),
                (16.0, high.clone()),
                (112.0, high.clone()),
                (128.0, 0.0.into()),
            ],
        ))]
    };
    assert_eq!(base_top(bounded(), above(None, n(2.0)), 20.0), -50.0);
    assert_eq!(base_top(bounded(), above(None, n(2.0)), 500.0), 372.0);
    // With carvers bounded on neither, cave air can be anywhere.
    let both = || vec![band(), heights()];
    assert_eq!(
        base_top(both(), above(None, n(2.0)), 20.0),
        f64::NEG_INFINITY
    );
    // An open upper end sets no floor.
    assert_eq!(
        base_top(vec![band()], below(n(2.0), None), 20.0),
        f64::NEG_INFINITY
    );
    // Without a carver that can carve, a closed one never holds.
    assert_eq!(base_top(Vec::new(), below(None, n(1.0)), 20.0), 18.0);
    assert_eq!(
        base_top(vec![rooms(0.0.into())], above(None, n(1.0)), 20.0),
        18.0
    );
}

/// The footprints at levels 0 to 2 the base top over a box is checked
/// over, for `settings`.
fn footprints(settings: &TerrainSettings) -> Vec<ColumnBox> {
    let from = [settings.rectangle.from.x, settings.rectangle.from.z]
        .map(|c| c.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32);
    let mut boxes = Vec::new();
    for level in 0..=2u8 {
        let span = 32i64 << level;
        for place in [[0, 0], [-700, 300], [from[0], 40], [from[0] + 300, 1_200]] {
            let least = place.map(|c: i32| i64::from(c).div_euclid(span) * span);
            boxes.push(ColumnBox {
                least: least.map(|c| c as i32),
                most: least.map(|c| (c + span - 1).min(i64::from(i32::MAX)) as i32),
            });
        }
    }
    boxes
}

#[test]
fn no_base_top_over_a_box_lies_above_a_base_top_of_its_columns() {
    let mut lowered = 0;
    for (name, settings) in sets() {
        let surface = Surface::new(&settings);
        let materials = Materials::new(&settings);
        for footprint in footprints(&settings) {
            let Some(bound) = surface.kept_bound(footprint) else {
                continue;
            };
            let over = materials.base_top_over(&bound);
            let mut least = f64::INFINITY;
            // The footprint's columns, a level-0 tile at a time.
            let tiles = |axis: usize| {
                (footprint.least[axis].div_euclid(32)
                    ..=footprint.most[axis].div_euclid(32))
                    .map(|index| index * 32)
            };
            for z in tiles(1) {
                for x in tiles(0) {
                    let mut tile = surface.empty_tile(0, [x, z]);
                    surface.work_out_tile(&mut tile);
                    let worked = materials.tile(&tile);
                    for j in 1..33 {
                        for i in 1..33 {
                            let at = tile.cell_column([i, j]);
                            if !surface.contains(at) {
                                continue;
                            }
                            let base_top = materials.base_top(worked.column([i, j]));
                            if base_top < least {
                                least = base_top;
                            }
                            assert!(
                                over <= base_top,
                                "{name}, {footprint:?}: {over} above {base_top} at {at:?}"
                            );
                        }
                    }
                }
            }
            if least < bound.surface.kept_surface.least - 20.0 {
                lowered += 1;
            }
        }
    }
    assert!(lowered > 0, "some rule lowers a base top");
}

#[test]
fn a_rule_that_can_match_nothing_says_why() {
    let field_key = key(7);
    let n = |v: f64| Some(Setting::from(v));
    let mut settings = with(
        vec![
            soil_layer(1, GRASS, 2.0.into()),
            disabled_soil(2, MOSS, 3.0),
            soil_layer(3, DIRT, over(field_key, &[(-1.0, 0.0), (1.0, -0.0)])),
        ],
        Vec::new(),
    );
    settings.noise_fields = vec![field(7, 7, bvw_terrain_core::settings::Style::Fbm)];
    let mut off = material_rule(99, SAND, vec![in_soil(&[], false)]);
    off.enabled = false;
    settings.material_rules = vec![
        material_rule(1, SAND, vec![in_soil(&[], false)]),
        material_rule(2, SAND, vec![chance(0.5.into()), in_soil(&[2, 3], false)]),
        material_rule(
            3,
            SAND,
            vec![range_over(BuiltInInput::Height, n(10.0), n(5.0))],
        ),
        material_rule(4, SAND, vec![range_over(BuiltInInput::Depth, None, n(0.0))]),
        material_rule(
            5,
            SAND,
            vec![range_over(BuiltInInput::Slope, n(90.0), None)],
        ),
        material_rule(6, SAND, vec![range_over(BuiltInInput::Slope, None, n(0.0))]),
        material_rule(7, SAND, vec![range(Input::Key(field_key), n(1.5), None)]),
        material_rule(8, SAND, vec![range(Input::Key(field_key), None, n(-1.0))]),
        material_rule(9, SAND, vec![in_soil(&[1], false), chance(0.0.into())]),
        material_rule(
            10,
            SAND,
            vec![
                in_soil(&[1, 2], false),
                range_over(BuiltInInput::Height, n(0.0), n(5.0)),
                range_over(BuiltInInput::Slope, n(89.0), None),
                range(Input::Key(field_key), n(0.99), None),
                range_over(BuiltInInput::Depth, None, n(0.01)),
                chance(over(field_key, &[(-1.0, 0.0), (1.0, 0.01)])),
            ],
        ),
        off,
        material_rule(
            13,
            SAND,
            vec![range_over(BuiltInInput::DepthBelowCave, None, n(0.5))],
        ),
        material_rule(
            14,
            SAND,
            vec![range_over(BuiltInInput::HeightAboveCave, n(-3.0), n(0.25))],
        ),
        // Both hold at their least, 0.5.
        material_rule(
            15,
            SAND,
            vec![
                range_over(BuiltInInput::DepthBelowCave, None, n(0.5000001)),
                range_over(BuiltInInput::HeightAboveCave, None, n(0.75)),
            ],
        ),
        // Reasons in the list's order: naming nothing comes before an empty
        // range, whatever the conditions' order.
        material_rule(
            12,
            SAND,
            vec![
                range_over(BuiltInInput::Height, n(10.0), n(5.0)),
                in_soil(&[], false),
            ],
        ),
    ];
    let found = matching_nothing(&settings);
    use NoMatchReason::*;
    let expected = [
        (1, 0, NamesNoSoilLayer),
        (2, 1, SoilLayersHoldNothing),
        (3, 0, EmptyRange),
        (4, 0, OutsideItsInput),
        (5, 0, OutsideItsInput),
        (6, 0, OutsideItsInput),
        (7, 0, OutsideItsInput),
        (8, 0, OutsideItsInput),
        (9, 1, NoChance),
        (13, 0, OutsideItsInput),
        (14, 0, OutsideItsInput),
        (12, 1, NamesNoSoilLayer),
    ]
    .map(|(rule, condition, reason)| NoMatch {
        rule: key(rule),
        condition,
        reason,
    });
    assert_eq!(found, expected);
}

/// Adds the entries of `materials` at `column`, named `name`: its soil
/// layers' depths, its rules' range ends and chances and whether each can
/// match, and each voxel's soil layer, chance hashes and material from 12
/// below its surface up.
fn add_column(
    entries: &mut golden::Entries,
    settings: &TerrainSettings,
    surface: &Surface,
    materials: &Materials,
    name: &str,
    at: [i32; 2],
) {
    if !surface.contains(at.map(i64::from)) && settings.fill == Fill::None {
        entries.integers(format!("{name}: beyond the rectangle"), []);
        return;
    }
    let column = alone(surface, materials, at);
    let view = column.view();
    let caves = Caves::new(settings);
    entries.numbers(
        format!("{name}: depths"),
        view.depths(materials).iter().copied(),
    );
    entries.numbers(
        format!("{name}: ends and chances"),
        view.ends_and_chances(materials).iter().copied(),
    );
    entries.integers(
        format!("{name}: possible"),
        view.possible().iter().map(|can| u64::from(*can)),
    );
    let chanced: Vec<Uuid> = settings
        .material_rules
        .iter()
        .filter(|rule| {
            rule.enabled
                && rule
                    .conditions
                    .iter()
                    .any(|c| matches!(c.kind, ConditionKind::Chance { .. }))
        })
        .map(|rule| rule.key)
        .collect();
    let h = view.surface();
    let top = (h - 0.5).ceil() as i64 - 1;
    let mut voxels = Vec::new();
    for y in (top - 12..=top).filter_map(|y| i32::try_from(y).ok()) {
        if f64::from(y) + 0.5 >= h {
            continue;
        }
        voxels.push(i64::from(y) as u64);
        let depth = h - (f64::from(y) + 0.5);
        voxels.push(materials.soil_layer(view, depth) as u64);
        voxels.extend(
            chanced
                .iter()
                .map(|key| chance_hash(*key, [at[0], y, at[1]])),
        );
        let position = [at[0], y, at[1]];
        let near = near::alone(materials, &caves, surface, view, position);
        let choice = materials.choice(view, position, near);
        voxels.push(u64::from(materials.choices()[choice as usize]));
    }
    entries.integers(format!("{name}: voxels"), voxels);
}

/// Adds the entry of the whole chunk at `level` whose chunk column's first
/// column is `first`, where the surface crosses it at its middle. Each of
/// its columns, x fastest, then z, is written as its runs from the bottom
/// up: the count of runs, then each run's first sample and its material ID,
/// 2⁶² where the carvers carve the cell, and 2⁶³ where the cells aren't
/// solid.
fn add_chunk(
    entries: &mut golden::Entries,
    settings: &TerrainSettings,
    surface: &Surface,
    materials: &Materials,
    name: &str,
    level: u8,
    first: [i32; 2],
) {
    let mut tile = surface.empty_tile(level, first);
    surface.work_out_tile(&mut tile);
    let worked = materials.tile(&tile);
    let span = 32 << level;
    let middle = worked.column([17, 17]).surface();
    let bottom = (middle.floor() as i32).div_euclid(span) * span;
    let caves = Caves::new(settings);
    let inputs = CaveInputs::of_tile(&tile, caves.kept_inputs());
    let min = [first[0], bottom, first[1]];
    let carved = caves.chunk(&inputs, level, min);
    let mut values = Vec::new();
    for j in 1..33u32 {
        for i in 1..33u32 {
            let view = worked.column([i, j]);
            let at = tile.cell_column([i, j]).map(|c| c as i32);
            let mut ys = Vec::new();
            for k in 0..32 {
                if let Some(y) = topmost(view.surface(), level, bottom + (k << level)) {
                    ys.push(y);
                }
            }
            let sample = [i as usize - 1, j as usize - 1];
            let near = near::in_chunk(
                materials, &caves, &inputs, &carved, level, min, sample, view, &ys,
            );
            let mut choices = vec![0; ys.len()];
            materials.column_choices(view, at, &ys, Some(&near), &mut choices);
            let mut cells: Vec<u64> = choices
                .iter()
                .map(|choice| u64::from(materials.choices()[*choice as usize]))
                .collect();
            cells.resize(32, 1 << 63);
            for (k, cell) in cells.iter_mut().enumerate() {
                if carved.carved([i as usize - 1, k, j as usize - 1]) {
                    *cell = 1 << 62;
                }
            }
            let mut runs = Vec::new();
            for (k, cell) in cells.iter().enumerate() {
                if k == 0 || cells[k - 1] != *cell {
                    runs.extend([k as u64, *cell]);
                }
            }
            values.push(runs.len() as u64 / 2);
            values.extend(runs);
        }
    }
    entries.integers(
        format!("{name}: the chunk at level {level} from {first:?} up from {bottom}"),
        values,
    );
}

/// Returns the shared fixture and the materials settings for the golden tests.
fn golden_sets() -> [(&'static str, TerrainSettings); 2] {
    [
        ("the fixture", common::settings()),
        ("the materials set", stacks::materials_settings()),
    ]
}

#[test]
fn the_materials_set_is_written_as_a_world_file_holds_settings() {
    let built = stacks::build_materials_settings();
    assert_eq!(built.check(Some(&common::materials())), []);
    if std::env::var_os(golden::BLESS).is_some() {
        #[cfg(not(target_arch = "wasm32"))]
        std::fs::write(stacks::MATERIALS_SETTINGS_PATH, built.to_bytes()).unwrap();
        return;
    }
    assert_eq!(stacks::materials_settings(), built);
    assert_eq!(stacks::MATERIALS_SETTINGS, built.to_bytes());
}

#[test]
fn the_materials_are_golden() {
    let mut entries = golden::Entries::default();
    for (set, settings) in golden_sets() {
        let surface = Surface::new(&settings);
        let materials = Materials::new(&settings);
        entries.integers(
            format!("{set}: the choices"),
            materials.choices().iter().map(|id| u64::from(*id)),
        );
        for (label, at) in columns::golden_columns(&settings) {
            let name = format!("{set} at {label}");
            add_column(&mut entries, &settings, &surface, &materials, &name, at);
        }
        add_chunk(
            &mut entries,
            &settings,
            &surface,
            &materials,
            set,
            0,
            [0, 0],
        );
        add_chunk(
            &mut entries,
            &settings,
            &surface,
            &materials,
            set,
            3,
            [-512, 768],
        );
    }
    golden::fixture!("materials").check(&entries);
}

/// The Miri subset's: both sets' materials at five of their golden
/// columns, never a chunk.
#[test]
fn miri_the_materials_are_golden_at_a_few_columns() {
    let mut entries = golden::Entries::default();
    for (set, settings) in golden_sets() {
        let surface = Surface::new(&settings);
        let materials = Materials::new(&settings);
        for (label, at) in golden::a_few(columns::golden_columns(&settings)) {
            let name = format!("{set} at {label}");
            add_column(&mut entries, &settings, &surface, &materials, &name, at);
        }
    }
    golden::fixture!("materials").check_some(&entries);
}

// Water in the runtime half: its cells, and rules over the water inputs.

/// Returns the hand-written columns of the water fixtures, by label: a wet
/// column whose surface rises above its highest water voxel's centre, one
/// whose surface lies far below its water, a deep one, a river's and a
/// bank's beside it, and a dry one.
fn water_columns() -> Vec<(String, KeptColumn)> {
    use bvw_terrain_core::settings::WaterKind;
    let steps = |height: f64| fixed::steps(height, fixed::HEIGHT);
    let wet = |surface: f64, level: f64, kind, flow| KeptColumn {
        distance_to_water: 0,
        nearest_water: Some(kind),
        water_level: Some(steps(level)),
        flow,
        ..KeptColumn::dry(steps(surface), 3_000)
    };
    vec![
        ("risen surface".into(), wet(10.1, 10.3, WaterKind::Lake, 0)),
        ("shallow".into(), wet(5.2, 8.4, WaterKind::Lake, 0)),
        ("deep sea".into(), wet(-30.0, 3.5, WaterKind::Sea, 0)),
        ("a river".into(), wet(20.3, 19.9, WaterKind::River, 300_000)),
        (
            "a bank".into(),
            KeptColumn {
                distance_to_water: 7,
                nearest_water: Some(WaterKind::River),
                water_level: Some(steps(19.9)),
                flow: 12,
                ..KeptColumn::dry(steps(21.5), 9_000)
            },
        ),
        ("dry".into(), KeptColumn::dry(steps(7.7), 0)),
    ]
}

/// Adds the entries of the water fixtures for the columns `columns`: each
/// one's kind of cell at every level from 0 to 5 over the heights from −64
/// to 64, and the materials of its solid voxels under rules over each water
/// input and the nearest water condition.
fn add_water(entries: &mut golden::Entries, columns: &[(String, KeptColumn)]) {
    use bvw_terrain_core::materials::cell_kind;
    use bvw_terrain_core::settings::WaterKind;
    let n = |v: f64| Some(Setting::from(v));
    let rules = vec![
        material_rule(
            1,
            SAND,
            vec![range_over(BuiltInInput::WaterDepth, n(0.2), None)],
        ),
        material_rule(
            2,
            MOSS,
            vec![range_over(BuiltInInput::DistanceToWater, n(0.0), n(2.0))],
        ),
        material_rule(
            3,
            SNOW,
            vec![range_over(BuiltInInput::HeightAboveWater, n(0.0), n(3.0))],
        ),
        material_rule(
            4,
            DIRT,
            vec![range_over(BuiltInInput::Flow, n(100.0), None)],
        ),
        material_rule(
            5,
            GRASS,
            vec![ConditionKind::NearestWater {
                water: vec![WaterKind::Sea, WaterKind::Lake],
            }],
        ),
    ];
    let mut settings = with(Vec::new(), rules);
    settings.water.enabled = true;
    let materials = Materials::new(&settings);
    for (label, kept) in columns {
        for level in 0..=5u8 {
            let step = 1i32 << level;
            let kinds = (-64 / step..64 / step)
                .map(|cell| cell_kind(kept, level, cell * step) as u64);
            entries.integers(format!("{label}: the cells at level {level}"), kinds);
        }
        let column = materials.column(kept, &[]);
        let ys = -10..=24;
        let choices: Vec<u64> = ys
            .filter(|y| f64::from(*y) + 0.5 < kept.surface())
            .map(|y| {
                u64::from(
                    materials.choices()[materials.choice(
                        column.view(),
                        [0, y, 0],
                        NearCaves::NONE,
                    ) as usize],
                )
            })
            .collect();
        entries.integers(format!("{label}: the materials under rules"), choices);
        entries.integers(
            format!("{label}: the highest water voxel and base top"),
            [
                kept.highest_water_voxel()
                    .map_or(u64::MAX, |y| i64::from(y) as u64),
                materials.base_top(column.view()).to_bits(),
            ],
        );
    }
}

#[test]
fn the_water_cells_and_rules_are_golden() {
    let mut entries = golden::Entries::default();
    add_water(&mut entries, &water_columns());
    golden::fixture!("water").check(&entries);
}

/// The Miri subset's: two columns' water.
#[test]
fn miri_the_water_cells_and_rules_are_golden_at_a_few_columns() {
    let mut entries = golden::Entries::default();
    let columns = water_columns();
    add_water(&mut entries, &columns[..2]);
    golden::fixture!("water").check_some(&entries);
}
