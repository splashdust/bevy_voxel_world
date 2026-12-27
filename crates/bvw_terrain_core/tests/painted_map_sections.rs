//! The problems with the painted map sections of a world file.

mod common;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use bvw_terrain_core::{
    PaintedMapSection, PaintedMapSectionKind, painted_map_section_problems,
};
use uuid::Uuid;

const SKETCH: &str = "8d1b8bb6-d59f-4b28-a770-4cb334e519d8";
const SNOW: &str = "b91f8861-3923-422f-b0cd-d56a062841e4";
const CALM: &str = "931461b5-dbf6-43dd-8a09-a303beb3a15a";
const NOBODY: &str = "00000000-0000-4000-8000-000000000001";

fn section(id: u64, painted_map: &str, kind: &str) -> PaintedMapSection {
    PaintedMapSection {
        id,
        painted_map: Uuid::parse_str(painted_map).unwrap(),
        kind: PaintedMapSectionKind::of_kind(kind).unwrap(),
    }
}

/// A section of the cells of each of the fixture's painted maps.
fn sections() -> Vec<PaintedMapSection> {
    vec![
        section(3, SKETCH, "bvw:terrain-cue-map"),
        section(4, SNOW, "bvw:terrain-cue-map"),
        section(5, CALM, "bvw:terrain-value-map"),
    ]
}

/// Returns the problems with `sections` beside the fixture's settings, or
/// beside none, as sentences.
fn problems(with_settings: bool, sections: &[PaintedMapSection]) -> Vec<String> {
    let settings = common::settings();
    let settings = with_settings.then_some(&settings);
    painted_map_section_problems(settings, sections)
        .iter()
        .map(ToString::to_string)
        .collect()
}

#[test]
fn a_section_for_each_painted_map_has_no_problem() {
    assert_eq!(problems(true, &sections()), [""; 0]);
    assert_eq!(problems(true, &[]), [""; 0]);
    assert_eq!(problems(false, &[]), [""; 0]);
}

#[test]
fn a_section_naming_no_painted_map_of_the_settings_is_a_problem() {
    let mut sections = sections();
    sections.push(section(6, NOBODY, "bvw:terrain-value-map"));
    assert_eq!(
        problems(true, &sections),
        [
            "section 6 holds the cells of painted map 00000000-0000-4000-8000-000000000001, which \
          the terrain's settings don't have"
        ]
    );
}

#[test]
fn a_section_naming_a_map_of_the_other_kind_is_a_problem() {
    let mut sections = sections();
    sections[2] = section(5, CALM, "bvw:terrain-cue-map");
    sections[0] = section(3, SKETCH, "bvw:terrain-value-map");
    assert_eq!(
        problems(true, &sections),
        [
            "section 3 holds a value map's cells, but cue map \"Sketch\" isn't one",
            "section 5 holds a cue map's cells, but value map \"Calm\" isn't one",
        ]
    );
}

#[test]
fn two_sections_naming_one_map_are_a_problem() {
    let mut sections = sections();
    sections.push(section(7, SKETCH, "bvw:terrain-cue-map"));
    assert_eq!(
        problems(true, &sections),
        ["sections 3 and 7 hold the cells of the same painted map, \
          8d1b8bb6-d59f-4b28-a770-4cb334e519d8"]
    );
}

#[test]
fn painted_map_sections_in_a_file_with_no_terrain_are_a_problem() {
    assert_eq!(
        problems(false, &sections()[..2]),
        [
            "section 3 holds a painted map's cells, but the file has no `bvw:terrain` section",
            "section 4 holds a painted map's cells, but the file has no `bvw:terrain` section",
        ]
    );
}

#[test]
fn a_section_kind_is_named_as_the_manifest_names_it() {
    for kind in [
        PaintedMapSectionKind::CueMap,
        PaintedMapSectionKind::ValueMap,
    ] {
        assert_eq!(PaintedMapSectionKind::of_kind(kind.kind()), Some(kind));
    }
    assert_eq!(PaintedMapSectionKind::of_kind("bvw:terrain"), None);
}
