//! The one checker: everything a reader refuses in a terrain's settings.
//!
//! Each case changes one thing in a copy of the fixture's settings, which
//! are valid, and finds exactly the one problem that change makes.

mod common;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use bvw_terrain_core::settings::{StackEntryKind, WaterGuideKind};
use bvw_terrain_core::{AlgorithmVersion, Setting, TerrainSettings};
use bvw_world_file::materials::MaterialTable;
use serde_json::{Value, json};

const CONTINENTS: &str = "77ec40bc-ed38-4d49-b359-47b82eb1846c";
const MOUNTAINS: &str = "340ae6e4-a87e-437f-acc3-a887c28a5ebd";
const HILLS: &str = "b2f57b3a-2e66-445a-9a63-e3d83e151a89";
const SNOWLINE: &str = "2b3f8618-0b81-4611-a234-82419c6242fd";
const SKETCH: &str = "8d1b8bb6-d59f-4b28-a770-4cb334e519d8";
const SEA: &str = "b335bd66-7b22-472f-9a35-54fe38b34ac1";
const FLATLAND: &str = "a3c3fae7-1566-4927-b0bc-2fb8804f03cd";
const SNOWY: &str = "714894cf-c90b-442c-9c95-6d41c031bada";
const TOPSOIL: &str = "b170fee7-1e7f-4a03-9051-f763d9d163aa";
/// A key no item of the fixture has.
const NOBODY: &str = "00000000-0000-4000-8000-000000000001";

/// A change to the fixture's settings: the value at a JSON pointer, or
/// `None` to remove it.
type Change = (&'static str, Option<Value>);

fn set(pointer: &'static str, value: Value) -> Change {
    (pointer, Some(value))
}

fn remove(pointer: &'static str) -> Change {
    (pointer, None)
}

/// Returns the fixture's settings as JSON, with `changes` made.
fn changed(changes: &[Change]) -> Value {
    let mut json = common::settings_json();
    for (pointer, value) in changes {
        match value {
            Some(value) => {
                let (parent, key) = pointer.rsplit_once('/').unwrap();
                let parent = json
                    .pointer_mut(parent)
                    .unwrap_or_else(|| panic!("the fixture has {parent}"));
                match parent {
                    Value::Object(object) => {
                        object.insert(key.to_owned(), value.clone());
                    }
                    Value::Array(items) => {
                        items[key.parse::<usize>().unwrap()] = value.clone()
                    }
                    _ => panic!("{parent} holds nothing"),
                }
            }
            None => {
                let (parent, key) = pointer.rsplit_once('/').unwrap();
                let parent = json.pointer_mut(parent).unwrap();
                match parent {
                    Value::Object(object) => {
                        object.remove(key).expect("the fixture has the field");
                    }
                    Value::Array(items) => {
                        items.remove(key.parse::<usize>().unwrap());
                    }
                    _ => panic!("{parent} holds nothing"),
                }
            }
        }
    }
    json
}

/// Returns the problems the checker finds in `json`, with `materials`, as
/// sentences.
fn problems_in(json: &Value, materials: Option<&MaterialTable>) -> Vec<String> {
    match TerrainSettings::from_json(json, AlgorithmVersion::LATEST, materials) {
        Ok(_) => Vec::new(),
        Err(problems) => problems.iter().map(ToString::to_string).collect(),
    }
}

#[test]
fn settings_accept_positive_stream_power_spacing_without_needing_a_grid() {
    let spacing = "/stack/4/stream_power/node_spacing";
    let materials = common::materials();
    for positive in [2.5, 0.0_f64.next_up(), 0.000_000_01_f64] {
        let json = changed(&[set(spacing, json!(positive))]);
        let problems = problems_in(&json, Some(&materials));
        assert!(problems.is_empty(), "spacing {positive:e}: {problems:?}");
    }
}

/// Asserts that each case's changes to the fixture's settings make exactly
/// the problem of its sentence, with the fixture's material table.
#[track_caller]
fn assert_refused(cases: &[(&[Change], &str)]) {
    for (changes, sentence) in cases {
        let problems = problems_in(&changed(changes), Some(&common::materials()));
        assert_eq!(problems, [*sentence], "after {changes:?}");
    }
}

/// A points curve over `input` through `(input, value)` points.
fn curve(input: Value, points: &[(f64, Value)]) -> Value {
    let points: Vec<Value> = points
        .iter()
        .map(|(input, value)| json!({"input": input, "value": value}))
        .collect();
    json!({"input": input, "points": points, "repeat": false})
}

/// A curve over `input` that holds the value `value` everywhere.
fn flat(input: &str, value: f64) -> Value {
    curve(json!(input), &[(0.0, json!(value)), (1.0, json!(value))])
}

#[test]
fn the_fixture_has_no_problem_with_its_table_or_without_one() {
    assert_eq!(
        problems_in(&common::settings_json(), Some(&common::materials())),
        [""; 0]
    );
    assert_eq!(problems_in(&common::settings_json(), None), [""; 0]);
    assert!(
        common::settings()
            .check(Some(&common::materials()))
            .is_empty()
    );
    assert!(common::settings().check(None).is_empty());
}

#[test]
fn a_number_out_of_its_range_is_refused() {
    assert_refused(&[
        (
            &[set("/stack/5/opacity", json!(1.4))],
            "noise layer \"Terraces\": opacity 1.4 is outside 0..1",
        ),
        (
            &[set("/stack/1/smoothness", json!(-0.5))],
            "noise layer \"Mountains\": smoothness -0.5 is below 0",
        ),
        (
            &[set("/noise_fields/2/feature_size", json!(0.0))],
            "noise field \"Hills\": feature size 0.0 isn't above 0",
        ),
        (
            &[set("/noise_fields/2/lacunarity", json!(1))],
            "noise field \"Hills\": lacunarity 1 isn't above 1",
        ),
        (
            &[set("/noise_fields/2/octaves", json!(0))],
            "noise field \"Hills\": octaves 0 is below 1",
        ),
        (
            &[set("/fill_margin", json!(-1.0))],
            "the terrain: fill margin -1.0 is below 0",
        ),
        (
            &[set("/water/river_width", json!(0.0))],
            "the water: river width 0.0 isn't above 0",
        ),
        (
            &[set("/painted_maps/0/cues/0/slot", json!(256))],
            "map cue \"Mountains\": slot 256 is outside 1..255",
        ),
        (
            &[set("/painted_maps/0/cues/0/slot", json!(0))],
            "map cue \"Mountains\": slot 0 is outside 1..255",
        ),
        (
            &[set("/painted_maps/0/cues/0/colour/1", json!(300))],
            "map cue \"Mountains\": colour's green 300 is outside 0..255",
        ),
        (
            &[set("/stack/4/gully_filter/jitter", json!(1.5))],
            "erosion step \"Erosion\": gully filter's jitter 1.5 is outside 0..1",
        ),
        (
            &[set("/material_rules/6/conditions/1/chance", json!(2.0))],
            "material rule \"Cave moss\": condition 2's chance 2.0 is outside 0..1",
        ),
        (
            &[set("/water_guides/1/width", json!(0.0))],
            "path guide \"Canal\": width 0.0 isn't above 0",
        ),
        (
            &[set("/cave_carvers/1/vertical_stretch", json!(-1.0))],
            "cave carver \"Tunnels\": vertical stretch -1.0 isn't above 0",
        ),
    ]);
}

#[test]
fn a_range_inside_a_curve_is_checked_at_every_point_at_every_depth() {
    assert_refused(&[
        (
            &[set("/stack/2/opacity/points/1/value", json!(1.2))],
            "noise layer \"Canyons\": opacity 1.2 at point 2 is outside 0..1",
        ),
        (
            &[set(
                "/noise_fields/1/steerings/0/strength/points/2/value/points/1/value",
                json!(1.2),
            )],
            "noise field \"Mountains\": steering 1's strength 1.2 at point 3's point 2 is outside \
             0..1",
        ),
        (
            &[set(
                "/cave_carvers/0/openness/points/2/value/points/0/value",
                json!(-0.1),
            )],
            "cave carver \"Caverns\": openness -0.1 at point 3's point 1 is outside 0..1",
        ),
        (
            &[set(
                "/cave_carvers/0/openness/points/2/value/points/0/value",
                curve(json!("height"), &[(0.0, json!(0.5)), (10.0, json!(7.0))]),
            )],
            "cave carver \"Caverns\": openness 7.0 at point 3's point 1's point 2 is outside 0..1",
        ),
        (
            &[set("/stack/5/height/terraces/step_height", json!(0.0))],
            "noise layer \"Terraces\": height's step height 0.0 isn't above 0",
        ),
        (
            &[set(
                "/stack/5/height/terraces/sharpness/points/1/value",
                json!(1.1),
            )],
            "noise layer \"Terraces\": height's sharpness 1.1 at point 2 is outside 0..1",
        ),
        (
            &[set("/soil_layers/1/thickness/points/2/value", json!(-2.0))],
            "soil layer \"Topsoil\": thickness -2.0 at point 3 is below 0",
        ),
    ]);
}

#[test]
fn a_curve_must_have_points_that_rise() {
    assert_refused(&[
        (
            &[set("/stack/0/height/points", json!([]))],
            "noise layer \"Continents\": height has no points",
        ),
        (
            &[set("/stack/0/height/points/2/input", json!(0.0))],
            "noise layer \"Continents\": height: point 3's input 0.0 isn't above point 2's 0.0",
        ),
        (
            &[set(
                "/stack/6/height/points",
                json!([{"input": 0.0, "value": 0.0}]),
            )],
            "noise layer \"Benches\": height repeats with one point, where a repeating curve \
             needs at least 2",
        ),
        (
            &[set(
                "/stack/6/height/points",
                json!([{"input": 5.0, "value": 0.0}, {"input": 5.0, "value": 1.0}]),
            )],
            "noise layer \"Benches\": height repeats over a period of 0.0, which isn't above 0",
        ),
    ]);
}

/// A repeating points curve over `input` through `(input, value)` points.
fn repeating(input: Value, points: &[(f64, Value)]) -> Value {
    let mut curve = curve(input, points);
    curve["repeat"] = json!(true);
    curve
}

#[test]
fn a_curve_that_climbs_out_of_its_settings_range_is_refused() {
    let weight = json!({"cue": FLATLAND, "reading": "weight"});
    let wobbly = flat(CONTINENTS, 0.25);
    assert_refused(&[
        // Each repeat rises by its last value less its first.
        (
            &[set("/stack/2/opacity/repeat", json!(true))],
            "noise layer \"Canyons\": opacity's curve rises 0.7 each repeat, so it leaves 0..1",
        ),
        (
            &[set("/stack/1/opacity/repeat", json!(true))],
            "noise layer \"Mountains\": opacity's curve falls 0.9 each repeat, so it leaves 0..1",
        ),
        (
            &[set("/soil_layers/0/thickness/repeat", json!(true))],
            "soil layer \"Snow cap\": thickness's curve rises 3.0 each repeat, so it falls below 0",
        ),
        (
            &[set("/stack/4/gully_filter/strength/repeat", json!(true))],
            "erosion step \"Erosion\": gully filter's strength's curve rises 10.0 each repeat, so it \
             falls to 0 or below",
        ),
        // At every depth, and in a terraces curve's own settings.
        (
            &[set(
                "/noise_fields/1/steerings/0/strength/points/2/value/repeat",
                json!(true),
            )],
            // 0.78 less 0.18, in f64.
            "noise field \"Mountains\": steering 1's strength at point 3's curve rises \
             0.6000000000000001 each repeat, so it leaves 0..1",
        ),
        (
            &[set(
                "/stack/5/height/terraces/step_height",
                repeating(json!(HILLS), &[(0.0, json!(6.0)), (1.0, json!(8.0))]),
            )],
            "noise layer \"Terraces\": height's step height's curve rises 2.0 each repeat, so it \
             falls to 0 or below",
        ),
        // Ends that are different curves.
        (
            &[set(
                "/stack/2/opacity",
                repeating(weight.clone(), &[(0.0, wobbly.clone()), (0.5, json!(0.25))]),
            )],
            "noise layer \"Canyons\": opacity's curve doesn't end each repeat at the value it \
             starts with, so it can leave 0..1",
        ),
        // Terraces climb without end.
        (
            &[set(
                "/stack/2/opacity",
                json!({"input": "surface_below", "terraces": {"step_height": 6.0, "sharpness": 0.5}}),
            )],
            "noise layer \"Canyons\": opacity's curve is terraces, whose steps climb without end, \
             so it leaves 0..1",
        ),
        (
            &[set(
                "/stack/5/height/terraces/sharpness",
                json!({"input": HILLS, "terraces": {"step_height": 0.1, "sharpness": 0.5}}),
            )],
            "noise layer \"Terraces\": height's sharpness's curve is terraces, whose steps climb \
             without end, so it leaves 0..1",
        ),
        (
            &[set(
                "/cave_carvers/1/width/points/1/value",
                json!({"input": "height", "terraces": {"step_height": 2.0, "sharpness": 1.0}}),
            )],
            "cave carver \"Tunnels\": width at point 2's curve is terraces, whose steps climb \
             without end, so it falls below 0",
        ),
    ]);
}

#[test]
fn a_curve_that_stays_in_its_settings_range_or_has_none_is_accepted() {
    let weight = json!({"cue": FLATLAND, "reading": "weight"});
    let wobbly = flat(CONTINENTS, 0.25);
    let mut noted = wobbly.clone();
    noted["mygame:note"] = json!("the same curve, with a note");
    for changes in [
        // A repeating curve that ends at the value it starts with.
        &[set(
            "/stack/2/opacity",
            repeating(
                weight.clone(),
                &[(0.0, json!(0.0)), (0.25, json!(0.7)), (0.5, json!(0.0))],
            ),
        )][..],
        // Ends that are the same curve, whatever its user data.
        &[set(
            "/stack/2/opacity",
            repeating(
                weight.clone(),
                &[(0.0, wobbly.clone()), (0.5, noted.clone())],
            ),
        )],
        // Settings with no range take any curve.
        &[set(
            "/stack/0/height",
            json!({"input": CONTINENTS, "terraces": {"step_height": 6.0, "sharpness": 0.5}}),
        )],
        &[set("/stack/0/height/repeat", json!(true))],
        &[set(
            "/noise_fields/2/warp_strength",
            repeating(json!(CONTINENTS), &[(0.0, json!(0.0)), (1.0, json!(8.0))]),
        )],
        &[set(
            "/material_rules/0/conditions/1/from",
            json!({"input": SNOWLINE, "terraces": {"step_height": 6.0, "sharpness": 0.5}}),
        )],
    ] {
        let problems = problems_in(&changed(changes), Some(&common::materials()));
        assert_eq!(problems, [""; 0], "after {changes:?}");
    }
}

#[test]
fn a_noise_field_that_follows_itself_is_refused() {
    let steering = |target: Value| json!({"cue": SEA, "strength": 0.5, "target": target});
    assert_refused(&[
        // Through its own settings.
        (
            &[set("/noise_fields/2/roughness", flat(HILLS, 0.5))],
            "noise field \"Hills\": it follows itself",
        ),
        // Through another noise field's settings: Mountains' roughness
        // follows Continents.
        (
            &[set("/noise_fields/0/roughness", flat(MOUNTAINS, 0.5))],
            "noise field \"Continents\": it follows itself through noise field \"Mountains\"",
        ),
        // Through field steerings.
        (
            &[
                set(
                    "/noise_fields/2/steerings",
                    json!([steering(flat(SNOWLINE, 0.5))]),
                ),
                set(
                    "/noise_fields/3/steerings",
                    json!([steering(flat(HILLS, 0.5))]),
                ),
            ],
            "noise field \"Hills\": it follows itself through noise field \"Snowline\"",
        ),
        // Through both, and a curve nested in a point.
        (
            &[
                set("/noise_fields/2/roughness", flat(SNOWLINE, 0.5)),
                set(
                    "/noise_fields/3/steerings",
                    json!([steering(curve(
                        json!(CONTINENTS),
                        &[(0.0, json!(0.1)), (1.0, flat(HILLS, 0.2))]
                    ))]),
                ),
            ],
            "noise field \"Hills\": it follows itself through noise field \"Snowline\"",
        ),
        // Through three.
        (
            &[
                set("/noise_fields/0/warp_strength", flat(HILLS, 10.0)),
                set("/noise_fields/2/roughness", flat(MOUNTAINS, 0.5)),
            ],
            "noise field \"Continents\": it follows itself through noise fields \"Mountains\" and \
             \"Hills\"",
        ),
    ]);
}

#[test]
fn slope_smoothed_fields_that_follow_one_another_more_than_3_deep_are_refused() {
    // Continents is slope-smoothed, and Mountains' roughness follows it.
    assert_refused(&[(
        &[
            set("/noise_fields/1/slope_smoothing", json!(1.0)),
            set("/noise_fields/2/slope_smoothing", json!(0.5)),
            set("/noise_fields/2/warp_strength", flat(MOUNTAINS, 10.0)),
            set("/noise_fields/3/slope_smoothing", flat(CONTINENTS, 0.5)),
            set("/noise_fields/3/roughness", flat(HILLS, 0.5)),
        ],
        "noise field \"Snowline\": 4 slope-smoothed fields follow one another, but a \
         reader carries 3",
    )]);
}

#[test]
fn slope_smoothed_fields_that_follow_one_another_3_deep_are_accepted() {
    let steering = |target: Value| json!({"cue": SEA, "strength": 0.5, "target": target});
    // Continents is slope-smoothed, and Mountains' roughness follows it.
    let three_deep = [
        set("/noise_fields/1/slope_smoothing", json!(1.0)),
        set("/noise_fields/2/slope_smoothing", json!(0.5)),
        set("/noise_fields/2/roughness", flat(MOUNTAINS, 0.5)),
    ];
    for changes in [
        // Hills' roughness follows Mountains.
        &three_deep[..],
        // A fourth whose valley or slope smoothing, or a steering, follows
        // the third: these take the fields they follow to its own order.
        &[
            three_deep[0].clone(),
            three_deep[1].clone(),
            three_deep[2].clone(),
            set("/noise_fields/3/slope_smoothing", json!(0.5)),
            set("/noise_fields/3/valley_smoothing", flat(HILLS, 0.5)),
        ],
        &[
            three_deep[0].clone(),
            three_deep[1].clone(),
            three_deep[2].clone(),
            set("/noise_fields/3/slope_smoothing", flat(HILLS, 0.5)),
        ],
        &[
            three_deep[0].clone(),
            three_deep[1].clone(),
            three_deep[2].clone(),
            set("/noise_fields/3/slope_smoothing", json!(0.5)),
            set(
                "/noise_fields/3/steerings",
                json!([steering(flat(HILLS, 0.5))]),
            ),
        ],
        // A field without slope smoothing between two adds nothing:
        // Snowline's roughness follows Hills, whose roughness follows
        // Mountains.
        &[
            set("/noise_fields/1/slope_smoothing", json!(1.0)),
            set("/noise_fields/2/roughness", flat(MOUNTAINS, 0.5)),
            set("/noise_fields/3/slope_smoothing", json!(0.5)),
            set("/noise_fields/3/roughness", flat(HILLS, 0.5)),
        ],
        // A slope smoothing of the number 0, written as -0, smooths nothing.
        &[
            three_deep[0].clone(),
            three_deep[1].clone(),
            three_deep[2].clone(),
            set("/noise_fields/3/slope_smoothing", json!(-0.0)),
            set("/noise_fields/3/roughness", flat(HILLS, 0.5)),
        ],
    ] {
        let problems = problems_in(&changed(changes), Some(&common::materials()));
        assert_eq!(problems, [""; 0], "after {changes:?}");
    }
}

#[test]
fn a_field_steering_that_follows_the_field_it_steers_is_refused() {
    assert_refused(&[
        (
            &[set(
                "/noise_fields/0/steerings/0/strength",
                flat(CONTINENTS, 0.5),
            )],
            "noise field \"Continents\": steering 1's strength follows the noise field it steers",
        ),
        (
            &[set(
                "/noise_fields/1/steerings/1/target",
                curve(
                    json!(HILLS),
                    &[(0.0, json!(0.1)), (1.0, flat(MOUNTAINS, 0.2))],
                ),
            )],
            "noise field \"Mountains\": steering 2's target follows the noise field it steers",
        ),
    ]);
}

#[test]
fn a_key_that_names_no_item_or_an_item_of_another_kind_is_refused() {
    assert_refused(&[
        (
            &[set("/stack/0/height/input", json!(NOBODY))],
            "noise layer \"Continents\": height's input names no noise field or value map: \
             00000000-0000-4000-8000-000000000001",
        ),
        (
            &[set("/stack/0/height/input", json!(SKETCH))],
            "noise layer \"Continents\": height's input names cue map \"Sketch\", which isn't a \
             noise field or a value map",
        ),
        (
            &[set("/material_rules/9/conditions/0/input", json!(TOPSOIL))],
            "material rule \"Ridges\": condition 1's input names soil layer \"Topsoil\", which \
             isn't a noise field or a value map",
        ),
        (
            &[set(
                "/material_rules/1/conditions/0/soil_layers/0",
                json!(NOBODY),
            )],
            "material rule \"Shore sand\": condition 1's soil layer 1 names no soil layer: \
             00000000-0000-4000-8000-000000000001",
        ),
        (
            &[set(
                "/material_rules/1/conditions/0/soil_layers/0",
                json!(HILLS),
            )],
            "material rule \"Shore sand\": condition 1's soil layer 1 names noise field \
             \"Hills\", which isn't a soil layer",
        ),
        (
            &[set("/noise_fields/1/steerings/1/cue", json!(NOBODY))],
            "noise field \"Mountains\": steering 2's cue names no map cue: \
             00000000-0000-4000-8000-000000000001",
        ),
        (
            &[set("/noise_fields/1/steerings/1/cue", json!(HILLS))],
            "noise field \"Mountains\": steering 2's cue names noise field \"Hills\", which isn't \
             a map cue",
        ),
        (
            &[set("/stack/2/opacity/input/cue", json!(NOBODY))],
            "noise layer \"Canyons\": opacity's input's cue names no map cue: \
             00000000-0000-4000-8000-000000000001",
        ),
        (
            &[set("/painted_maps/0/outside", json!(SNOWY))],
            "cue map \"Sketch\": outside names map cue \"Snowy\", which isn't one of its own cues",
        ),
        (
            &[set("/painted_maps/0/outside", json!(NOBODY))],
            "cue map \"Sketch\": outside names no cue of its own: \
             00000000-0000-4000-8000-000000000001",
        ),
        // The first item with a key keeps it, and the later one has the
        // problem.
        (
            &[set("/soil_layers/0/key", json!(TOPSOIL))],
            "soil layer \"Topsoil\": key b170fee7-1e7f-4a03-9051-f763d9d163aa is also the key of \
             soil layer \"Snow cap\"",
        ),
        (
            &[set("/painted_maps/0/cues/1/slot", json!(1))],
            "map cue \"Hills\": slot 1 is also the slot of map cue \"Mountains\"",
        ),
    ]);
}

#[test]
fn an_input_a_setting_cant_follow_is_refused_as_an_unknown_value() {
    assert_refused(&[
        (
            &[set("/soil_layers/2/thickness", flat("surface_below", 4.0))],
            "soil layer \"Subsoil\": thickness's input can't be surface below",
        ),
        (
            &[set("/soil_layers/2/thickness", flat("depth", 4.0))],
            "soil layer \"Subsoil\": thickness's input can't be depth",
        ),
        (
            &[set(
                "/material_rules/0/conditions/1/to",
                flat("height", -10.0),
            )],
            "material rule \"Strata\": condition 2's to's input can't be height",
        ),
        (
            &[set(
                "/cave_carvers/0/openness/input",
                json!("depth_below_cave"),
            )],
            "cave carver \"Caverns\": openness's input can't be depth below cave",
        ),
        (
            &[set("/cave_carvers/1/width/input", json!("water_depth"))],
            "cave carver \"Tunnels\": width's input can't be water depth",
        ),
        (
            &[set(
                "/material_rules/6/conditions/0/from",
                flat("height_above_cave", 0.0),
            )],
            "material rule \"Cave moss\": condition 1's from's input can't be height above cave",
        ),
        (
            &[set(
                "/material_rules/6/conditions/0/input",
                json!("surface_below"),
            )],
            "material rule \"Cave moss\": condition 1's input can't be surface below",
        ),
        (
            &[set("/noise_fields/2/roughness", flat("slope", 0.5))],
            "noise field \"Hills\": roughness's input can't be slope",
        ),
        (
            &[set(
                "/noise_fields/1/steerings/1/target",
                flat("surface_height", 0.5),
            )],
            "noise field \"Mountains\": steering 2's target's input can't be surface height",
        ),
        (
            &[set("/stack/4/stream_power/erodibility", flat("flow", 0.5))],
            "erosion step \"Erosion\": stream power's erodibility's input can't be flow",
        ),
        (
            &[set("/stack/0/opacity", flat("height", 0.5))],
            "noise layer \"Continents\": opacity's input can't be height",
        ),
        // Nested in a curve that takes it, a curve still takes only its
        // setting's inputs.
        (
            &[set(
                "/soil_layers/1/thickness/points/0/value",
                flat("surface_below", 2.0),
            )],
            "soil layer \"Topsoil\": thickness's input at point 1 can't be surface below",
        ),
        (
            &[set("/stack/0/height/input", json!("altitude"))],
            "noise layer \"Continents\": height's input \"altitude\" is neither a key, written \
             hyphenated and in lowercase, nor the name of an input",
        ),
    ]);
    // Each takes what the page allows it.
    for (pointer, input) in [
        ("/stack/0/opacity", "surface_below"),
        ("/soil_layers/2/thickness", "flow"),
        ("/cave_carvers/1/width", "height"),
        ("/cave_carvers/1/width", "depth"),
        ("/cave_carvers/1/width", "surface_height"),
        ("/material_rules/6/conditions/0/to", "distance_to_water"),
    ] {
        let json = changed(&[(pointer, Some(flat(input, 0.5)))]);
        assert_eq!(problems_in(&json, None), [""; 0], "{pointer} over {input}");
    }
}

/// A lake guide whose outline runs through `points`.
fn lake(points: &[(f64, f64)]) -> Value {
    let outline: Vec<Value> = points
        .iter()
        .map(|(x, z)| json!({"x": x, "z": z}))
        .collect();
    json!({
        "depth": 5.0,
        "enabled": true,
        "guide": "lake",
        "key": "8d12882e-c632-43df-a2a5-884cc125681c",
        "level": 42.0,
        "name": "Tarn",
        "outline": outline,
    })
}

#[test]
fn a_lake_guides_outline_that_crosses_itself_is_refused() {
    assert_refused(&[
        (
            &[set(
                "/water_guides/2",
                lake(&[
                    (600.0, 600.0),
                    (700.0, 600.0),
                    (620.0, 700.0),
                    (700.0, 680.0),
                ]),
            )],
            "lake guide \"Tarn\": outline crosses itself, where its edges from point 2 and from \
             point 4 meet",
        ),
        // Touching itself at a point of an edge.
        (
            &[set(
                "/water_guides/2",
                lake(&[
                    (0.0, 0.0),
                    (100.0, 0.0),
                    (0.0, 50.0),
                    (100.0, 100.0),
                    (0.0, 100.0),
                ]),
            )],
            "lake guide \"Tarn\": outline crosses itself, where its edges from point 2 and from \
             point 5 meet",
        ),
        // Touching itself at a vertex: repeating a point.
        (
            &[set(
                "/water_guides/2",
                lake(&[
                    (0.0, 0.0),
                    (100.0, 0.0),
                    (50.0, 50.0),
                    (100.0, 100.0),
                    (0.0, 100.0),
                    (50.0, 50.0),
                ]),
            )],
            "lake guide \"Tarn\": outline crosses itself, since its points 3 and 6 are the same",
        ),
        // Doubling back along an edge.
        (
            &[set(
                "/water_guides/2",
                lake(&[(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (100.0, 50.0)]),
            )],
            "lake guide \"Tarn\": outline crosses itself, where its edges from point 2 and from \
             point 3 meet",
        ),
        // The closing edge doubling back along the first.
        (
            &[set(
                "/water_guides/2",
                lake(&[(0.0, 0.0), (100.0, 0.0), (200.0, 0.0)]),
            )],
            "lake guide \"Tarn\": outline crosses itself, where its edges from point 1 and from \
             point 3 meet",
        ),
        // A point that lies exactly on an edge, though f64 arithmetic puts
        // it off it: the edge runs along z = 3x + 1.
        (
            &[set(
                "/water_guides/2",
                lake(&[
                    (1125899906842625.0, 3377699720527876.0),
                    (0.125, 1.375),
                    (0.0, -1.0),
                    (1.0, 4.0),
                    (2.0, 5.0),
                ]),
            )],
            "lake guide \"Tarn\": outline crosses itself, where its edges from point 1 and from \
             point 3 meet",
        ),
        (
            &[set(
                "/water_guides/3/outline",
                json!([{"x": 0.0, "z": 0.0}, {"x": 1.0, "z": 0.0}]),
            )],
            "lake guide \"Pond\": outline has 2 points, fewer than 3",
        ),
        (
            &[set("/water_guides/1/points", json!([{"x": 0.0, "z": 0.0}]))],
            "path guide \"Canal\": points has 1 point, fewer than 2",
        ),
    ]);
}

#[test]
fn an_outline_that_comes_close_to_itself_without_touching_is_accepted() {
    // The third point lies above the edge along z = x by less than f64
    // arithmetic can tell.
    let json = changed(&[set(
        "/water_guides/2",
        lake(&[
            (0.5, 0.5),
            (24.0, 24.0),
            (16.0, 20.0),
            (12.000000000000002, 12.000000000000004),
            (8.0, 12.0),
        ]),
    )]);
    assert_eq!(problems_in(&json, Some(&common::materials())), [""; 0]);
}

#[test]
fn a_missing_field_is_refused() {
    assert_refused(&[
        (
            &[remove("/stack/5/opacity")],
            "noise layer \"Terraces\": opacity is missing",
        ),
        (&[remove("/water/meander")], "the water: meander is missing"),
        (&[remove("/fill")], "the terrain: fill is missing"),
        (&[remove("/water")], "the terrain: water is missing"),
        (
            &[remove("/stack/0/height/points/1/value")],
            "noise layer \"Continents\": height at point 2 is missing",
        ),
        (
            &[remove("/stack/2/opacity/input/reading")],
            "noise layer \"Canyons\": opacity's input's reading is missing",
        ),
        (
            &[remove("/cave_carvers/0/style")],
            "cave carver \"Caverns\": style is missing",
        ),
        (
            &[remove("/water_guides/3/level")],
            "lake guide \"Pond\": level is missing",
        ),
        (
            &[remove("/painted_maps/0/cues/2/colour")],
            "map cue \"Flatland\": colour is missing",
        ),
        (
            &[remove("/material_rules/1/conditions/1/from")],
            "material rule \"Shore sand\": condition 2's from is missing",
        ),
    ]);
}

#[test]
fn a_value_of_the_wrong_type_is_refused() {
    assert_refused(&[
        (
            &[set("/stack/5/opacity", json!("high"))],
            "noise layer \"Terraces\": opacity is `\"high\"`, which isn't a number or a curve",
        ),
        (
            &[set("/stack/0/height/input", json!(5))],
            "noise layer \"Continents\": height's input is `5`, which isn't an input: a key, an \
             input's name or a cue reading",
        ),
        (
            &[set("/water/enabled", json!("yes"))],
            "the water: enabled is `\"yes\"`, which isn't true or false",
        ),
        (
            &[set("/painted_maps/0/cues/0/colour", json!([1, 2]))],
            "map cue \"Mountains\": colour is `[1,2]`, which isn't an array of three integers",
        ),
        (
            &[set("/base_material", json!(-1))],
            "the terrain: base material is `-1`, which isn't a material ID, an integer from 0 to \
             4294967295",
        ),
        (
            &[set("/noise_fields/0/seed", json!(4294967296_u64))],
            "noise field \"Continents\": seed is `4294967296`, which isn't a seed number, an \
             integer from 0 to 4294967295",
        ),
    ]);
}

#[test]
fn a_value_a_reader_doesnt_know_is_refused() {
    let both = json!({
        "input": "surface_below",
        "points": [{"input": 0.0, "value": 0.0}, {"input": 1.0, "value": 1.0}],
        "repeat": false,
        "terraces": {"sharpness": 0.5, "step_height": 4.0},
    });
    assert_refused(&[
        (
            &[set("/noise_fields/0/style", json!("perlin"))],
            "noise field \"Continents\": style \"perlin\" isn't fbm, ridged or billow",
        ),
        (
            &[set("/stack/0/blend", json!("multiply"))],
            "noise layer \"Continents\": blend \"multiply\" isn't add, max, min or replace",
        ),
        (
            &[set("/cave_carvers/1/shape", json!("caves"))],
            "cave carver \"Tunnels\": shape \"caves\" isn't rooms, tunnels or fissures",
        ),
        (
            &[set("/stack/6/height", both)],
            "noise layer \"Benches\": height holds both points and terraces",
        ),
        (
            &[remove("/stack/0/height/points")],
            "noise layer \"Continents\": height holds neither points nor terraces",
        ),
        (
            &[set(
                "/material_rules/6/conditions/1/condition",
                json!("probability"),
            )],
            "material rule \"Cave moss\": condition 2's condition \"probability\" isn't range, \
             soil_layers, nearest_water or chance",
        ),
        (
            &[set("/stack/4/entry", json!("weathering"))],
            "stack entry \"Erosion\": entry \"weathering\" isn't noise_layer or erosion_step",
        ),
        (
            &[set("/water_guides/0/guide", json!("spring"))],
            "water guide \"Spring\": guide \"spring\" isn't source, path or lake",
        ),
        (
            &[set("/material_rules/2/conditions/0/water/1", json!("pond"))],
            "material rule \"Lake and sea beds\": condition 1's water kind 2 \"pond\" isn't sea, \
             lake or river",
        ),
        (
            &[set("/fill", json!("water"))],
            "the terrain: fill \"water\" isn't floor or none",
        ),
        (
            &[set("/painted_maps/2/kind", json!("heights"))],
            "painted map \"Calm\": kind \"heights\" isn't values or cues",
        ),
        // A cue map of a kind a reader doesn't know hides its cues, so
        // nothing is said of the references to them.
        (
            &[set("/painted_maps/0/kind", json!("heights"))],
            "painted map \"Sketch\": kind \"heights\" isn't values or cues",
        ),
        (
            &[set("/stack/2/opacity/input/reading", json!("height"))],
            "noise layer \"Canyons\": opacity's input's reading \"height\" isn't weight, \
             distance_in or level",
        ),
    ]);
}

#[test]
fn a_pair_or_a_rectangle_whose_from_isnt_below_its_to_is_refused() {
    assert_refused(&[
        (
            &[set("/rectangle/to/x", json!(-2048))],
            "the terrain: rectangle's from -2048 isn't below its to -2048 on x",
        ),
        (
            &[set("/stack/4/gully_filter/slopes/from", json!(0.7))],
            "erosion step \"Erosion\": gully filter's slopes' from 0.7 isn't below its to 0.6",
        ),
        (
            &[set("/water/min_width", json!(50.0))],
            "the water: min width 50.0 is above max width 48.0",
        ),
    ]);
}

#[test]
fn a_number_that_isnt_finite_in_settings_built_in_code_is_refused() {
    let mut settings = common::settings();
    let StackEntryKind::NoiseLayer(layer) = &mut settings.stack[5].kind else {
        panic!("entry 6 is a noise layer");
    };
    layer.opacity = Setting::Number(f64::NAN);
    settings.noise_fields[0].feature_size = f64::INFINITY;
    let WaterGuideKind::Lake { level, outline, .. } = &mut settings.water_guides[2].kind
    else {
        panic!("the third guide is a lake");
    };
    *level = Some(f64::NEG_INFINITY);
    outline[1].x = f64::NAN;

    let problems: Vec<String> = settings
        .check(Some(&common::materials()))
        .iter()
        .map(ToString::to_string)
        .collect();

    assert_eq!(
        problems,
        [
            "noise field \"Continents\": feature size inf isn't finite",
            "noise layer \"Terraces\": opacity NaN isn't finite",
            "lake guide \"Tarn\": level -inf isn't finite",
            "lake guide \"Tarn\": point 2's x NaN isn't finite",
        ]
    );
}

#[test]
fn settings_built_in_code_have_the_problems_their_json_has() {
    let mut settings = common::settings();
    let StackEntryKind::NoiseLayer(layer) = &mut settings.stack[5].kind else {
        panic!("entry 6 is a noise layer");
    };
    layer.opacity = Setting::Number(1.4);
    settings.soil_layers[2].material = 99;

    let problems: Vec<String> = settings
        .check(Some(&common::materials()))
        .iter()
        .map(ToString::to_string)
        .collect();

    assert_eq!(
        problems,
        [
            "soil layer \"Subsoil\": material 99 isn't in the material table",
            "noise layer \"Terraces\": opacity 1.4 is outside 0..1",
        ]
    );
    assert_eq!(settings.check(None).len(), 1);
}

/// The fixture's material table, with the material ID 17 retired.
fn table_with_17_retired() -> MaterialTable {
    let mut table: Value = serde_json::from_slice(common::MATERIALS).unwrap();
    table["retired"] = json!([{"id": 17, "name": "clay"}]);
    MaterialTable::parse(&serde_json::to_vec(&table).unwrap()).unwrap()
}

#[test]
fn a_material_id_the_table_doesnt_hold_is_refused() {
    assert_refused(&[
        (
            &[set("/base_material", json!(99))],
            "the terrain: base material 99 isn't in the material table",
        ),
        (
            &[set("/soil_layers/0/material", json!(99))],
            "soil layer \"Snow cap\": material 99 isn't in the material table",
        ),
        (
            &[set("/material_rules/0/material", json!(99))],
            "material rule \"Strata\": material 99 isn't in the material table",
        ),
        (
            &[set("/water/material", json!(99))],
            "the water: material 99 isn't in the material table",
        ),
    ]);

    let retired = changed(&[set("/material_rules/0/material", json!(17))]);
    assert_eq!(
        problems_in(&retired, Some(&table_with_17_retired())),
        ["material rule \"Strata\": material 17 is retired"]
    );

    // Without a table, the checker checks everything else.
    let unknown = changed(&[
        set("/base_material", json!(99)),
        set("/soil_layers/0/material", json!(17)),
        set("/material_rules/0/material", json!(99)),
        set("/water/material", json!(99)),
    ]);
    assert_eq!(problems_in(&unknown, None), [""; 0]);
    let unknown_and_out_of_range = changed(&[
        set("/water/material", json!(99)),
        set("/stack/5/opacity", json!(1.4)),
    ]);
    assert_eq!(
        problems_in(&unknown_and_out_of_range, None),
        ["noise layer \"Terraces\": opacity 1.4 is outside 0..1"]
    );
}

#[test]
fn every_problem_is_listed_in_the_order_of_the_part() {
    let json = changed(&[
        set("/water/meander", json!(-1.0)),
        set("/stack/5/opacity", json!(1.4)),
        remove("/noise_fields/1/style"),
        set("/fill_margin", json!(-1.0)),
        set("/noise_fields/0/octaves", json!(5.5)),
        set("/base_material", json!(99)),
    ]);
    let bytes = serde_json::to_vec(&json).unwrap();

    let problems: Vec<String> = TerrainSettings::parse(
        &bytes,
        AlgorithmVersion::LATEST,
        Some(&common::materials()),
    )
    .unwrap_err()
    .iter()
    .map(ToString::to_string)
    .collect();

    assert_eq!(
        problems,
        [
            "the terrain: base material 99 isn't in the material table",
            "the terrain: fill margin -1.0 is below 0",
            "noise field \"Continents\": octaves is `5.5`, which isn't an integer below 2^53 in \
             magnitude",
            "noise field \"Mountains\": style is missing",
            "noise layer \"Terraces\": opacity 1.4 is outside 0..1",
            "the water: meander -1.0 is below 0",
        ]
    );
}

#[test]
fn bytes_that_arent_json_are_one_problem() {
    let problems =
        TerrainSettings::parse(b"{\"base_height\": ", AlgorithmVersion::LATEST, None)
            .unwrap_err();
    assert_eq!(problems.len(), 1);
    assert!(
        problems[0]
            .to_string()
            .starts_with("the `bvw:terrain` part "),
        "{}",
        problems[0]
    );
    let problems =
        TerrainSettings::parse(b"[]", AlgorithmVersion::LATEST, None).unwrap_err();
    assert_eq!(
        problems.iter().map(ToString::to_string).collect::<Vec<_>>(),
        ["the terrain: the part is `[]`, which isn't a JSON object"]
    );
}

#[test]
fn nothing_is_clamped() {
    // A slope range from 95 degrees, which no slope reaches, and an empty
    // range.
    let json = changed(&[
        set("/material_rules/5/conditions/0/from", json!(95.0)),
        set("/material_rules/0/conditions/1/to", json!(-100.0)),
        set("/material_rules/6/conditions/0/from", json!(5.0)),
        set("/stack/0/height/points/3/value", json!(1e300)),
    ]);
    let settings = TerrainSettings::from_json(
        &json,
        AlgorithmVersion::LATEST,
        Some(&common::materials()),
    )
    .expect("the settings read");
    assert_eq!(Value::Object(settings.to_json()), json);
}

#[test]
fn every_range_of_the_page_is_checked() {
    // One case for each setting the page gives a range, beyond those above.
    assert_refused(&[
        // Below 1.
        (
            &[set("/noise_fields/2/warp_octaves", json!(0))],
            "noise field \"Hills\": warp octaves 0 is below 1",
        ),
        (
            &[set("/cave_carvers/1/octaves", json!(0))],
            "cave carver \"Tunnels\": octaves 0 is below 1",
        ),
        (
            &[set("/cave_carvers/1/warp_octaves", json!(0))],
            "cave carver \"Tunnels\": warp octaves 0 is below 1",
        ),
        (
            &[set("/stack/4/stream_power/steps", json!(0))],
            "erosion step \"Erosion\": stream power's steps 0 is below 1",
        ),
        (
            &[set("/stack/4/gully_filter/octaves", json!(0))],
            "erosion step \"Erosion\": gully filter's octaves 0 is below 1",
        ),
        // At 0 or below.
        (
            &[set("/noise_fields/2/warp_size", json!(0.0))],
            "noise field \"Hills\": warp size 0.0 isn't above 0",
        ),
        (
            &[set("/cave_carvers/1/feature_size", json!(-8.0))],
            "cave carver \"Tunnels\": feature size -8.0 isn't above 0",
        ),
        (
            &[set("/cave_carvers/1/warp_size", json!(0.0))],
            "cave carver \"Tunnels\": warp size 0.0 isn't above 0",
        ),
        (
            &[set("/stack/4/stream_power/node_spacing", json!(0.0))],
            "erosion step \"Erosion\": stream power's node spacing 0.0 isn't above 0",
        ),
        (
            &[set("/stack/4/stream_power/time_step", json!(0.0))],
            "erosion step \"Erosion\": stream power's time step 0.0 isn't above 0",
        ),
        (
            &[set("/stack/4/gully_filter/gully_size", json!(0.0))],
            "erosion step \"Erosion\": gully filter's gully size 0.0 isn't above 0",
        ),
        (
            &[set(
                "/stack/4/gully_filter/strength/points/0/value",
                json!(0.0),
            )],
            "erosion step \"Erosion\": gully filter's strength 0.0 at point 1 isn't above 0",
        ),
        // At 1 or below.
        (
            &[set("/cave_carvers/1/lacunarity", json!(1.0))],
            "cave carver \"Tunnels\": lacunarity 1.0 isn't above 1",
        ),
        (
            &[set("/stack/4/gully_filter/lacunarity", json!(0.5))],
            "erosion step \"Erosion\": gully filter's lacunarity 0.5 isn't above 1",
        ),
        // Below 0.
        (
            &[set("/noise_fields/2/roughness", json!(-0.1))],
            "noise field \"Hills\": roughness -0.1 is below 0",
        ),
        (
            &[set("/cave_carvers/1/roughness", json!(-0.1))],
            "cave carver \"Tunnels\": roughness -0.1 is below 0",
        ),
        (
            &[set("/noise_fields/2/slope_smoothing", json!(-1.0))],
            "noise field \"Hills\": slope smoothing -1.0 is below 0",
        ),
        (
            &[set(
                "/stack/4/stream_power/erodibility/points/0/value",
                json!(-0.001),
            )],
            "erosion step \"Erosion\": stream power's erodibility -0.001 at point 1 is below 0",
        ),
        (
            &[set("/stack/4/stream_power/area_exponent", json!(-0.5))],
            "erosion step \"Erosion\": stream power's area exponent -0.5 is below 0",
        ),
        (
            &[set("/stack/4/stream_power/diffusivity", json!(-2.0))],
            "erosion step \"Erosion\": stream power's diffusivity -2.0 is below 0",
        ),
        (
            &[set("/stack/4/stream_power/uplift", json!(-0.1))],
            "erosion step \"Erosion\": stream power's uplift -0.1 is below 0",
        ),
        (
            &[set("/stack/4/gully_filter/gain", json!(-0.5))],
            "erosion step \"Erosion\": gully filter's gain -0.5 is below 0",
        ),
        (
            &[set("/stack/4/gully_filter/weight", json!(-0.5))],
            "erosion step \"Erosion\": gully filter's weight -0.5 is below 0",
        ),
        (
            &[set(
                "/stack/4/gully_filter/detail/points/1/value",
                json!(-2.0),
            )],
            "erosion step \"Erosion\": gully filter's detail -2.0 at point 2 is below 0",
        ),
        (
            &[set("/stack/4/gully_filter/slope_weight", json!(-0.5))],
            "erosion step \"Erosion\": gully filter's slope weight -0.5 is below 0",
        ),
        (
            &[set("/stack/4/gully_filter/crest_sharpness", json!(-1.5))],
            "erosion step \"Erosion\": gully filter's crest sharpness -1.5 is below 0",
        ),
        // Outside 0..1.
        (
            &[set("/noise_fields/2/valley_smoothing", json!(1.5))],
            "noise field \"Hills\": valley smoothing 1.5 is outside 0..1",
        ),
        (
            &[set("/cave_carvers/0/openness/points/1/value", json!(1.5))],
            "cave carver \"Caverns\": openness 1.5 at point 2 is outside 0..1",
        ),
        (
            &[set("/stack/4/gully_filter/fade_amount", json!(-0.35))],
            "erosion step \"Erosion\": gully filter's fade amount -0.35 is outside 0..1",
        ),
        (
            &[set("/stack/4/gully_filter/wall_softness", json!(1.8))],
            "erosion step \"Erosion\": gully filter's wall softness 1.8 is outside 0..1",
        ),
        // Pairs.
        (
            &[set("/stack/4/gully_filter/fade_heights/to", json!(20.0))],
            "erosion step \"Erosion\": gully filter's fade heights' from 20.0 isn't below its to \
             20.0",
        ),
        // Thickness and width.
        (
            &[set("/soil_layers/2/thickness", json!(-1.0))],
            "soil layer \"Subsoil\": thickness -1.0 is below 0",
        ),
        (
            &[set("/cave_carvers/1/width/points/0/value", json!(-1.0))],
            "cave carver \"Tunnels\": width -1.0 at point 1 is below 0",
        ),
        // The rectangle.
        (
            &[set("/rectangle/from/z", json!(2048))],
            "the terrain: rectangle's from 2048 isn't below its to 2048 on z",
        ),
        // The water.
        (
            &[set("/water/river_start", json!(0.0))],
            "the water: river start 0.0 isn't above 0",
        ),
        (
            &[set("/water/river_depth", json!(0.0))],
            "the water: river depth 0.0 isn't above 0",
        ),
        (
            &[set("/water/min_width", json!(0.0))],
            "the water: min width 0.0 isn't above 0",
        ),
        (
            &[set("/water/max_width", json!(0.0))],
            "the water: max width 0.0 isn't above 0",
        ),
        (
            &[set("/water/width_exponent", json!(-0.5))],
            "the water: width exponent -0.5 is below 0",
        ),
        (
            &[set("/water/depth_exponent", json!(-0.4))],
            "the water: depth exponent -0.4 is below 0",
        ),
        (
            &[set("/water/freeboard", json!(-0.5))],
            "the water: freeboard -0.5 is below 0",
        ),
        (
            &[set("/water/smoothing", json!(-1))],
            "the water: smoothing -1 is outside 0..8",
        ),
        (
            &[set("/water/smoothing", json!(9))],
            "the water: smoothing 9 is outside 0..8",
        ),
        (
            &[set("/water/meander", json!(-1.5))],
            "the water: meander -1.5 is below 0",
        ),
        (
            &[set("/water/meander_length", json!(-14.0))],
            "the water: meander length -14.0 is below 0",
        ),
        (
            &[set("/water/min_meander_length", json!(-24.0))],
            "the water: min meander length -24.0 is below 0",
        ),
        (
            &[set("/water/meander_slope", json!(-0.02))],
            "the water: meander slope -0.02 is below 0",
        ),
        (
            &[set("/water/lake_min_depth", json!(-2.0))],
            "the water: lake min depth -2.0 is below 0",
        ),
        (
            &[set("/water/lake_min_area", json!(-64.0))],
            "the water: lake min area -64.0 is below 0",
        ),
        // Water guides.
        (
            &[set("/water_guides/0/area", json!(-1.0))],
            "source guide \"Spring\": area -1.0 is below 0",
        ),
        (
            &[set("/water_guides/1/flow", json!(-1.0))],
            "path guide \"Canal\": flow -1.0 is below 0",
        ),
        (
            &[set("/water_guides/1/depth", json!(0.0))],
            "path guide \"Canal\": depth 0.0 isn't above 0",
        ),
        (
            &[set("/water_guides/2/depth", json!(0.0))],
            "lake guide \"Tarn\": depth 0.0 isn't above 0",
        ),
        // Field steerings.
        (
            &[set("/noise_fields/1/steerings/1/target", json!(-1.5))],
            "noise field \"Mountains\": steering 2's target -1.5 is outside -1..1",
        ),
        (
            &[set("/noise_fields/1/steerings/1/strength", json!(1.5))],
            "noise field \"Mountains\": steering 2's strength 1.5 is outside 0..1",
        ),
        // Cue maps.
        (
            &[set("/painted_maps/0/edge_softness", json!(0.0))],
            "cue map \"Sketch\": edge softness 0.0 isn't above 0",
        ),
        (
            &[set("/painted_maps/0/wobble_size", json!(0.0))],
            "cue map \"Sketch\": wobble size 0.0 isn't above 0",
        ),
        (
            &[set("/painted_maps/0/wobble_strength", json!(-1.0))],
            "cue map \"Sketch\": wobble strength -1.0 is below 0",
        ),
    ]);
}
