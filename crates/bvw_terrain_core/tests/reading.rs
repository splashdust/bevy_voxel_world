//! Reading a terrain's settings from their JSON, and writing them back.

mod common;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use bvw_terrain_core::problem::Expected;
use bvw_terrain_core::settings::StackEntryKind;
use bvw_terrain_core::{
    AlgorithmVersion, BuiltInInput, CueReading, Curve, CurveForm, CurvePoint, Input,
    Reading, Setting, SettingsFault, Terraces, TerrainSeed, TerrainSettings,
};
use bvw_world_file::manifest::{Manifest, SectionContent};
use serde_json::{Map, Value, json};
use uuid::Uuid;

/// The key of the fixture's noise field Continents.
const CONTINENTS: &str = "77ec40bc-ed38-4d49-b359-47b82eb1846c";
/// The key of the fixture's map cue Flatland, of the cue map Sketch.
const FLATLAND: &str = "a3c3fae7-1566-4927-b0bc-2fb8804f03cd";

fn key(text: &str) -> Uuid {
    Uuid::parse_str(text).unwrap()
}

/// Reads `json` at version 0 with the fixture's material table.
fn read(json: &Value) -> TerrainSettings {
    TerrainSettings::from_json(json, AlgorithmVersion::LATEST, Some(&common::materials()))
        .unwrap_or_else(|problems| panic!("the settings read, but: {problems:#?}"))
}

/// Returns the noise layer of the stack entry at `entry` of `settings`.
fn noise_layer(
    settings: &mut TerrainSettings,
    entry: usize,
) -> &mut bvw_terrain_core::settings::NoiseLayer {
    match &mut settings.stack[entry].kind {
        StackEntryKind::NoiseLayer(layer) => layer,
        StackEntryKind::ErosionStep(_) => panic!("entry {entry} is a noise layer"),
    }
}

#[test]
fn the_fixture_reads_at_its_entrys_algorithm_version_and_writes_back_to_its_bytes() {
    let manifest = Manifest::parse(common::MANIFEST.as_bytes()).unwrap();
    let entry = manifest
        .sections()
        .iter()
        .find(|section| section.kind() == bvw_world_file::TERRAIN_KIND)
        .expect("the fixture has a terrain section");
    let SectionContent::Unkeyed(part) = entry.content() else {
        panic!("the terrain section is unkeyed");
    };
    assert_eq!(part.hash.to_string(), common::SETTINGS_HASH);

    let version = AlgorithmVersion::from_attributes(entry.attributes())
        .expect("the entry names an algorithm version");
    let settings =
        TerrainSettings::parse(common::SETTINGS, version, Some(&common::materials()))
            .unwrap();

    assert_eq!(settings.algorithm_version, AlgorithmVersion(0));
    assert_eq!(settings.to_bytes(), common::SETTINGS);
}

#[test]
fn a_record_keeps_its_unknown_and_namespaced_fields_and_writes_them_back() {
    let mut json = common::settings_json();
    let layer = json.pointer_mut("/stack/0").unwrap();
    layer["blur"] = json!(3);
    layer["mygame:colour"] = json!("red");

    let settings = read(&json);

    let fields = &settings.stack[0].other_fields;
    assert_eq!(fields["mygame:colour"], json!("red"));
    assert_eq!(fields["blur"], json!(3));
    assert_eq!(
        settings.other_fields["mygame:note"],
        json!("Every feature on")
    );
    let written = Value::Object(settings.to_json());
    assert_eq!(written["stack"][0]["blur"], json!(3));
    assert_eq!(written["stack"][0]["mygame:colour"], json!("red"));
    assert_eq!(written, json);
}

#[test]
fn every_record_keeps_its_other_fields() {
    // Each object of the fixture's settings gains a namespaced field.
    fn mark(value: &mut Value) {
        match value {
            Value::Object(object) => {
                for field in object.values_mut() {
                    mark(field);
                }
                object.insert("mygame:mark".into(), json!(true));
            }
            Value::Array(items) => items.iter_mut().for_each(mark),
            _ => {}
        }
    }
    let mut json = common::settings_json();
    mark(&mut json);

    let settings = read(&json);

    assert_eq!(Value::Object(settings.to_json()), json);
}

/// A points curve over `input`, through `points`, that doesn't repeat.
fn points(input: Input, points: Vec<(f64, Setting)>) -> Setting {
    let points = points
        .into_iter()
        .map(|(input, value)| CurvePoint {
            input,
            value,
            other_fields: Map::new(),
        })
        .collect();
    Setting::from(Curve {
        input,
        form: CurveForm::Points {
            points,
            repeat: false,
        },
        other_fields: Map::new(),
    })
}

#[test]
fn a_curve_nested_three_deep_writes_and_reads_back_the_same() {
    let flatland = Input::Cue(CueReading {
        cue: key(FLATLAND),
        reading: Reading::Level,
        other_fields: Map::new(),
    });
    let terraces = Setting::from(Curve {
        input: Input::BuiltIn(BuiltInInput::SurfaceBelow),
        form: CurveForm::Terraces(Terraces {
            step_height: points(
                Input::Key(key(CONTINENTS)),
                vec![(-1.0, 2.0.into()), (1.0, 8.0.into())],
            ),
            sharpness: 0.5.into(),
            other_fields: Map::new(),
        }),
        other_fields: Map::new(),
    });
    let height = points(
        Input::Key(key(CONTINENTS)),
        vec![
            (-1.0, (-40.0).into()),
            (
                1.0,
                points(flatland, vec![(0.0, 10.0.into()), (1.0, terraces)]),
            ),
        ],
    );
    let mut settings = common::settings();
    noise_layer(&mut settings, 0).height = height;

    let bytes = settings.to_bytes();
    let read = TerrainSettings::parse(
        &bytes,
        AlgorithmVersion::LATEST,
        Some(&common::materials()),
    );

    assert_eq!(read, Ok(settings));
    let json: Value = serde_json::from_slice(&bytes).unwrap();
    let deepest = &json["stack"][0]["height"]["points"][1]["value"]["points"][1]["value"];
    assert_eq!(
        deepest["terraces"]["step_height"]["input"],
        json!(CONTINENTS)
    );
}

#[test]
fn an_input_is_a_key_a_built_in_inputs_name_or_a_cue_reading() {
    let mut settings = common::settings();
    let input = |setting: &Setting| match setting {
        Setting::Curve(curve) => curve.input.clone(),
        Setting::Number(_) => panic!("the setting is a curve"),
    };

    assert_eq!(
        input(&noise_layer(&mut settings, 0).height),
        Input::Key(key(CONTINENTS))
    );
    assert_eq!(
        input(&noise_layer(&mut settings, 5).height),
        Input::BuiltIn(BuiltInInput::SurfaceBelow)
    );
    assert_eq!(
        input(&noise_layer(&mut settings, 2).opacity),
        Input::Cue(CueReading {
            cue: key(FLATLAND),
            reading: Reading::Weight,
            other_fields: Map::new(),
        })
    );
    let json = Value::Object(settings.to_json());
    assert_eq!(json["stack"][0]["height"]["input"], json!(CONTINENTS));
    assert_eq!(json["stack"][5]["height"]["input"], json!("surface_below"));
    assert_eq!(
        json["stack"][2]["opacity"]["input"],
        json!({"cue": FLATLAND, "reading": "weight"})
    );
}

#[test]
fn the_terrain_seed_is_sixteen_lowercase_hex_digits() {
    let settings = common::settings();
    assert_eq!(settings.seed, TerrainSeed(0x9e37_79b9_7f4a_7c15));
    assert_eq!(settings.to_json()["seed"], json!("9e3779b97f4a7c15"));

    for seed in [
        "9E3779B97F4A7C15",
        "9e3779b97f4a7c1",
        "0x9e3779b97f4a7c1",
        "9e3779b97f4a7c15 ",
    ] {
        let mut json = common::settings_json();
        json["seed"] = json!(seed);
        let problems = TerrainSettings::from_json(&json, AlgorithmVersion::LATEST, None)
            .expect_err(seed);
        assert_eq!(problems.len(), 1, "{seed}: {problems:#?}");
        assert!(
            matches!(
                problems[0].fault,
                SettingsFault::WrongType {
                    expected: Expected::TerrainSeed,
                    ..
                }
            ),
            "{seed}: {problems:#?}"
        );
    }
}

#[test]
fn keys_are_lowercase_hyphenated_uuids() {
    for written in [
        "77EC40BC-ED38-4D49-B359-47B82EB1846C",
        "77ec40bced384d49b35947b82eb1846c",
        "{77ec40bc-ed38-4d49-b359-47b82eb1846c}",
        "urn:uuid:77ec40bc-ed38-4d49-b359-47b82eb1846c",
    ] {
        let mut json = common::settings_json();
        json["noise_fields"][0]["key"] = json!(written);
        let problems = TerrainSettings::from_json(&json, AlgorithmVersion::LATEST, None)
            .expect_err(written);
        let sentences: Vec<String> = problems.iter().map(ToString::to_string).collect();
        let found = bvw_world_file::field::FoundValue::new(&json!(written));
        assert_eq!(
            sentences,
            [format!(
                "noise field \"Continents\": key is `{found}`, which isn't a key, a UUID written \
                 hyphenated and in lowercase"
            )],
            "{written}"
        );
    }
}

#[test]
fn counts_and_seed_numbers_are_written_as_json_integers() {
    let json = Value::Object(common::settings().to_json());
    let integers = [
        "/base_material",
        "/noise_fields/0/seed",
        "/noise_fields/0/octaves",
        "/noise_fields/0/warp_octaves",
        "/painted_maps/0/seed",
        "/painted_maps/0/cues/0/slot",
        "/painted_maps/0/cues/0/colour/0",
        "/stack/4/seed",
        "/stack/4/stream_power/steps",
        "/stack/4/gully_filter/octaves",
        "/cave_carvers/0/seed",
        "/cave_carvers/0/octaves",
        "/cave_carvers/0/warp_octaves",
        "/water/smoothing",
        "/water/material",
        "/rectangle/from/x",
    ];
    for pointer in integers {
        let value = json.pointer(pointer).unwrap();
        assert!(
            value.is_i64() || value.is_u64(),
            "{pointer} is written as {value}"
        );
    }
}

#[test]
fn a_number_with_a_fraction_or_an_exponent_in_an_integer_field_is_a_problem() {
    let cases = [
        (
            "/noise_fields/0/octaves",
            json!(5.0),
            "noise field \"Continents\": octaves is `5.0`, which isn't an integer below 2^53 in \
             magnitude",
        ),
        (
            "/noise_fields/0/seed",
            json!(1001.5),
            "noise field \"Continents\": seed is `1001.5`, which isn't a seed number, an integer \
             from 0 to 4294967295",
        ),
        (
            "/noise_fields/0/warp_octaves",
            json!(2.0),
            "noise field \"Continents\": warp octaves is `2.0`, which isn't an integer below 2^53 \
             in magnitude",
        ),
        (
            "/stack/4/stream_power/steps",
            json!(2e2),
            "erosion step \"Erosion\": stream power's steps is `200.0`, which isn't an integer \
             below 2^53 in magnitude",
        ),
        (
            "/water/smoothing",
            json!(2.0),
            "the water: smoothing is `2.0`, which isn't an integer below 2^53 in magnitude",
        ),
        (
            "/painted_maps/0/cues/1/slot",
            json!(2.0),
            "map cue \"Hills\": slot is `2.0`, which isn't an integer below 2^53 in magnitude",
        ),
        (
            "/rectangle/to/z",
            json!(9007199254740992_i64),
            "the terrain: rectangle's to's z is `9007199254740992`, which isn't an integer below \
             2^53 in magnitude",
        ),
    ];
    for (pointer, value, sentence) in cases {
        let mut json = common::settings_json();
        *json.pointer_mut(pointer).unwrap() = value;
        let problems = TerrainSettings::from_json(&json, AlgorithmVersion::LATEST, None)
            .expect_err(pointer);
        let sentences: Vec<String> = problems.iter().map(ToString::to_string).collect();
        assert_eq!(sentences, [sentence], "{pointer}");
    }
}

#[test]
fn numbers_come_back_bit_for_bit() {
    let mut settings = common::settings();
    let numbers = [0.1, 1.0 / 3.0, 1e-300];
    settings.base_height = numbers[0];
    settings.sea_level = numbers[1];
    settings.fill_height = numbers[2];

    let read =
        TerrainSettings::parse(&settings.to_bytes(), AlgorithmVersion::LATEST, None)
            .unwrap();

    let back = [read.base_height, read.sea_level, read.fill_height];
    for (number, back) in numbers.iter().zip(back) {
        assert_eq!(number.to_bits(), back.to_bits(), "{number}");
    }
}

#[test]
fn settings_name_their_algorithm_version_and_only_version_0_is_made() {
    assert_eq!(AlgorithmVersion::LATEST, AlgorithmVersion(0));
    assert!(AlgorithmVersion::LATEST.is_made());
    assert!(!AlgorithmVersion(1).is_made());

    let attributes = |value: Value| common::object(json!({ "algorithm_version": value }));
    assert_eq!(
        AlgorithmVersion::from_attributes(&attributes(json!(0))),
        Some(AlgorithmVersion(0))
    );
    assert_eq!(
        AlgorithmVersion::from_attributes(&attributes(json!(7))),
        Some(AlgorithmVersion(7))
    );
    assert_eq!(
        AlgorithmVersion::from_attributes(&attributes(json!(-1))),
        None
    );
    assert_eq!(
        AlgorithmVersion::from_attributes(&attributes(json!(0.5))),
        None
    );
    assert_eq!(AlgorithmVersion::from_attributes(&Map::new()), None);

    // Settings of a version this crate doesn't make still read, for a
    // reader to refuse them by their version.
    let settings =
        TerrainSettings::parse(common::SETTINGS, AlgorithmVersion(1), None).unwrap();
    assert_eq!(settings.algorithm_version, AlgorithmVersion(1));
    assert!(settings.check(None).is_empty());
}
