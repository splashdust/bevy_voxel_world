//! The words of every refusal reason, content problem and decode error
//!
//! Each is a sentence an editor shows its user as it is, so the words of
//! each variant are pinned here, beside one another, as the format changes.

use bvw_world_file::edit::EditRefusal;
use bvw_world_file::field::{BadField, Expected, FoundValue, JsonError};
use bvw_world_file::hint_table::HintTableError;
use bvw_world_file::images::{
    DecodeFault, ImageDecodeError, ImagesSectionClash, UnusableTexture,
};
use bvw_world_file::manifest::{
    ManifestProblem, SectionEntryProblem, SectionName, SourceProblem,
};
use bvw_world_file::markers::{
    MalformedMarker, MarkerFault, MarkerName, MarkersPartError,
};
use bvw_world_file::materials::{
    MaterialEntryProblem, MaterialName, MaterialReading, MaterialTableProblem,
    RetiredEntryProblem, RetiredProblem,
};
use bvw_world_file::painted_maps::CellsError;
use bvw_world_file::paletted::{ChunkFault, PalettedError};
use bvw_world_file::part_index::{
    ColumnsKey, IndexEntryProblem, NameFault, PartIndexProblem, PartKey, RegionKey,
};
use bvw_world_file::refusal::{Refusal, RefusalReason, SectionBlocker};
use bvw_world_file::{FormatError, InflateError, ObjectHash, ObjectMismatch};
use glam::{IVec2, IVec3, UVec3};
use serde_json::json;
use uuid::Uuid;

/// Asserts that each value displays as the words beside it.
fn assert_words<T: std::fmt::Display, W: AsRef<str>>(
    cases: impl IntoIterator<Item = (T, W)>,
) {
    for (value, words) in cases {
        assert_eq!(value.to_string(), words.as_ref());
    }
}

fn field(field: &'static str, expected: Expected, found: serde_json::Value) -> BadField {
    BadField::new(field, expected, Some(&found))
}

const MARKER: &str = "7c9e6679-7425-40de-944b-e07fc1f90ae7";

#[test]
fn a_bad_field_says_it_is_missing_or_what_it_holds_cut_short() {
    assert_words([
        (
            BadField::missing("region_edge", Expected::RegionEdge),
            "its `region_edge` is missing",
        ),
        (
            field("region_edge", Expected::RegionEdge, json!(100)),
            "its `region_edge` is `100`, which isn't a power of two of at least 32",
        ),
        (
            field("class", Expected::String, json!("x".repeat(50))),
            "its `class` is `\"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx…`, which isn't a string",
        ),
    ]);
    assert_words([(FoundValue::new(&json!({ "a": [1, 2] })), "{\"a\":[1,2]}")]);
}

#[test]
fn each_expected_value_has_its_words() {
    assert_words([
        (Expected::String, "a string"),
        (Expected::NonNegativeInteger, "a non-negative integer"),
        (Expected::PositiveInteger, "a positive integer"),
        (Expected::IdOrSize, "an integer from 0 to 9007199254740991"),
        (Expected::Boolean, "true or false"),
        (Expected::Object, "a JSON object"),
        (Expected::Array, "an array"),
        (Expected::Hash, "a BLAKE3 hash in lowercase hex"),
        (Expected::RegionEdge, "a power of two of at least 32"),
        (Expected::MaterialId, "an integer from 0 to 4294967295"),
        (Expected::Level, "an integer from 0 to 30"),
        (Expected::TwoIntegers, "two integers"),
        (Expected::ThreeIntegers, "three integers"),
        (Expected::ThreeFiniteNumbers, "three finite numbers"),
        (Expected::FourFiniteNumbers, "four finite numbers"),
        (Expected::Uuid, "a UUID, hyphenated and in lowercase"),
    ]);
}

#[test]
fn a_part_key_names_its_part() {
    assert_words([
        (PartKey::Unkeyed, "its one part"),
        (PartKey::Name("a.png".into()), "the part \"a.png\""),
        (
            PartKey::Region(RegionKey {
                position: IVec3::new(1, 0, -2),
                level: 0,
            }),
            "the region [1, 0, -2] at level 0",
        ),
        (
            PartKey::Columns(ColumnsKey {
                position: IVec2::new(-8, 16),
                level: 3,
            }),
            "the region of columns [-8, 16] at level 3",
        ),
    ]);
}

#[test]
fn a_malformed_manifest_names_the_manifest_or_its_section_entry() {
    let in_entry = |entry, problem| ManifestProblem::Section { entry, problem };
    assert_words([
        (
            ManifestProblem::NotJson(JsonError {
                line: 3,
                column: 7,
                ends_early: false,
            }),
            "The manifest isn't valid JSON, at line 3, column 7",
        ),
        (
            ManifestProblem::NotJson(JsonError {
                line: 1,
                column: 23,
                ends_early: true,
            }),
            "The manifest ends before its JSON does, at line 1, column 23",
        ),
        (
            ManifestProblem::NotObject,
            "The manifest isn't a JSON object",
        ),
        (
            ManifestProblem::SectionIdTwice(3),
            "The manifest lists section ID 3 twice",
        ),
        (
            ManifestProblem::Field(BadField::missing("sections", Expected::Array)),
            "The manifest: its `sections` is missing",
        ),
        (
            in_entry(SectionName::Id(4), SectionEntryProblem::NotObject),
            "Section 4: it isn't a JSON object",
        ),
        (
            in_entry(
                SectionName::Place(1),
                SectionEntryProblem::Field(BadField::missing("kind", Expected::String)),
            ),
            "Section entry number 2: its `kind` is missing",
        ),
        (
            in_entry(
                SectionName::Id(4),
                SectionEntryProblem::NoContent {
                    part: false,
                    keys: false,
                    index: false,
                },
            ),
            "Section 4: it has neither `part`, nor both `keys` and `index`",
        ),
        (
            in_entry(
                SectionName::Id(4),
                SectionEntryProblem::NoContent {
                    part: false,
                    keys: true,
                    index: false,
                },
            ),
            "Section 4: it has neither `part`, nor both `keys` and `index`: it has `keys` \
             alone",
        ),
        (
            in_entry(
                SectionName::Id(4),
                SectionEntryProblem::NoContent {
                    part: false,
                    keys: false,
                    index: true,
                },
            ),
            "Section 4: it has neither `part`, nor both `keys` and `index`: it has `index` \
             alone",
        ),
        (
            in_entry(
                SectionName::Id(4),
                SectionEntryProblem::NoContent {
                    part: true,
                    keys: true,
                    index: true,
                },
            ),
            "Section 4: it has neither `part`, nor both `keys` and `index`: it has `part` \
             beside them",
        ),
        (
            in_entry(
                SectionName::Id(4),
                SectionEntryProblem::Source {
                    place: 0,
                    problem: SourceProblem::NotObject,
                },
            ),
            "Section 4: in its source number 1, it isn't a JSON object",
        ),
        (
            in_entry(
                SectionName::Id(4),
                SectionEntryProblem::Source {
                    place: 1,
                    problem: SourceProblem::Field(field(
                        "hash",
                        Expected::Hash,
                        json!("x"),
                    )),
                },
            ),
            "Section 4: in its source number 2, its `hash` is `\"x\"`, which isn't a BLAKE3 \
             hash in lowercase hex",
        ),
    ]);
}

#[test]
fn a_malformed_material_table_names_the_table_or_its_material() {
    assert_words([
        (
            MaterialTableProblem::NotJson(JsonError {
                line: 1,
                column: 15,
                ends_early: true,
            }),
            "The material table ends before its JSON does, at line 1, column 15",
        ),
        (
            MaterialTableProblem::Field(BadField::missing("materials", Expected::Array)),
            "The material table: its `materials` is missing",
        ),
        (
            MaterialTableProblem::Entry {
                material: MaterialName::Name("stone".into()),
                problem: MaterialEntryProblem::Field(field(
                    "id",
                    Expected::MaterialId,
                    json!(-1),
                )),
            },
            "Material \"stone\": its `id` is `-1`, which isn't an integer from 0 to 4294967295",
        ),
        (
            MaterialTableProblem::Entry {
                material: MaterialName::Place(2),
                problem: MaterialEntryProblem::NotObject,
            },
            "Material number 3: it isn't a JSON object",
        ),
        (
            MaterialTableProblem::IdTwice(7),
            "The material table lists material ID 7 twice",
        ),
        (
            MaterialTableProblem::NameTwice("stone".into()),
            "The material table lists the material name \"stone\" twice",
        ),
    ]);
}

#[test]
fn a_retired_list_an_editor_can_t_trust_names_the_id_or_the_entry() {
    assert_words([
        (
            RetiredProblem::LiveAndRetired(4),
            "The material table lists material ID 4 as both live and retired, so it is live",
        ),
        (
            RetiredProblem::Entry {
                place: 1,
                problem: RetiredEntryProblem::Field(field(
                    "id",
                    Expected::MaterialId,
                    json!("4"),
                )),
            },
            "Retired material number 2: its `id` is `\"4\"`, which isn't an integer from 0 to 4294967295",
        ),
        (
            RetiredProblem::Entry {
                place: 0,
                problem: RetiredEntryProblem::NotObject,
            },
            "Retired material number 1: it isn't a JSON object",
        ),
        (
            RetiredProblem::NotArray(FoundValue::new(&json!({ "id": 4 }))),
            "The material table: its `retired` is `{\"id\":4}`, which isn't an array, so the material IDs it retired are lost",
        ),
    ]);
}

#[test]
fn a_malformed_part_index_names_its_section_when_known_and_its_entry() {
    let entry = |place, problem| PartIndexProblem::Entry { place, problem };
    let cases = [
        (
            PartIndexProblem::NotJson(JsonError {
                line: 1,
                column: 9,
                ends_early: true,
            }),
            "The part index ends before its JSON does, at line 1, column 9",
            "The part index of section 2 ends before its JSON does, at line 1, column 9",
        ),
        (
            PartIndexProblem::Field(BadField::missing("parts", Expected::Array)),
            "The part index: its `parts` is missing",
            "The part index of section 2: its `parts` is missing",
        ),
        (
            entry(0, IndexEntryProblem::NotObject),
            "Entry number 1 of the part index: it isn't a JSON object",
            "Entry number 1 of the part index of section 2: it isn't a JSON object",
        ),
        (
            entry(
                3,
                IndexEntryProblem::Field(BadField::missing("level", Expected::Level)),
            ),
            "Entry number 4 of the part index: its `level` is missing",
            "Entry number 4 of the part index of section 2: its `level` is missing",
        ),
        (
            entry(0, IndexEntryProblem::NameInRegionIndex),
            "Entry number 1 of the part index: it has a `name`, in an index whose keys are \
             regions",
            "Entry number 1 of the part index of section 2: it has a `name`, in an index whose \
             keys are regions",
        ),
        (
            entry(0, IndexEntryProblem::RegionInNameIndex),
            "Entry number 1 of the part index: it has a `region`, in an index whose keys are \
             names",
            "Entry number 1 of the part index of section 2: it has a `region`, in an index \
             whose keys are names",
        ),
        (
            entry(
                0,
                IndexEntryProblem::Misaligned {
                    position: IVec3::new(1, 0, 0),
                    level: 1,
                },
            ),
            "Entry number 1 of the part index: its `region` [1, 0, 0] isn't a multiple of 2^1, \
             as its `level` of 1 needs",
            "Entry number 1 of the part index of section 2: its `region` [1, 0, 0] isn't a \
             multiple of 2^1, as its `level` of 1 needs",
        ),
        (
            entry(
                0,
                IndexEntryProblem::InvalidName {
                    name: "../a.png".into(),
                    why: NameFault::DotSegment(".."),
                },
            ),
            "Entry number 1 of the part index: its `name` \"../a.png\" has a `..` segment",
            "Entry number 1 of the part index of section 2: its `name` \"../a.png\" has a `..` \
             segment",
        ),
        (
            PartIndexProblem::RegionTwice(RegionKey {
                position: IVec3::new(1, 0, -2),
                level: 0,
            }),
            "The part index lists the region [1, 0, -2] at level 0 twice",
            "The part index of section 2 lists the region [1, 0, -2] at level 0 twice",
        ),
        (
            PartIndexProblem::NameTwice("a.png".into()),
            "The part index lists the part \"a.png\" twice",
            "The part index of section 2 lists the part \"a.png\" twice",
        ),
        (
            entry(0, IndexEntryProblem::RegionInColumnsIndex),
            "Entry number 1 of the part index: it has a `region`, in an index whose keys are \
             regions of columns",
            "Entry number 1 of the part index of section 2: it has a `region`, in an index \
             whose keys are regions of columns",
        ),
        (
            entry(0, IndexEntryProblem::NameInColumnsIndex),
            "Entry number 1 of the part index: it has a `name`, in an index whose keys are \
             regions of columns",
            "Entry number 1 of the part index of section 2: it has a `name`, in an index \
             whose keys are regions of columns",
        ),
        (
            entry(
                0,
                IndexEntryProblem::MisalignedColumns {
                    position: IVec2::new(0, -4),
                    level: 3,
                },
            ),
            "Entry number 1 of the part index: its `columns` [0, -4] isn't a multiple of 2^3, \
             as its `level` of 3 needs",
            "Entry number 1 of the part index of section 2: its `columns` [0, -4] isn't a \
             multiple of 2^3, as its `level` of 3 needs",
        ),
        (
            PartIndexProblem::ColumnsTwice(ColumnsKey {
                position: IVec2::new(-8, 16),
                level: 3,
            }),
            "The part index lists the region of columns [-8, 16] at level 3 twice",
            "The part index of section 2 lists the region of columns [-8, 16] at level 3 twice",
        ),
    ];
    for (problem, alone, in_section) in cases {
        assert_eq!(problem.to_string(), alone);
        assert_eq!(problem.in_section(2).to_string(), in_section);
    }
    assert_words([
        (NameFault::Contains("#"), "contains `#`"),
        (NameFault::EmptySegment, "has an empty segment"),
        (NameFault::DotSegment("."), "has a `.` segment"),
    ]);
}

#[test]
fn a_malformed_marker_is_named_by_its_id_or_its_place() {
    let id = MarkerName::Id(Uuid::parse_str(MARKER).unwrap());
    let malformed = |marker, fault| MalformedMarker { marker, fault };
    assert_words([
        (
            malformed(id, MarkerFault::NotObject),
            "Marker 7c9e6679-7425-40de-944b-e07fc1f90ae7: it isn't a JSON object",
        ),
        (
            malformed(
                MarkerName::Place(2),
                MarkerFault::Field(BadField::missing("id", Expected::Uuid)),
            ),
            "Marker number 3: its `id` is missing",
        ),
        (
            malformed(
                id,
                MarkerFault::Field(field(
                    "voxel",
                    Expected::ThreeIntegers,
                    json!([1, 2]),
                )),
            ),
            "Marker 7c9e6679-7425-40de-944b-e07fc1f90ae7: its `voxel` is `[1,2]`, which isn't \
             three integers",
        ),
        (
            malformed(
                id,
                MarkerFault::EmptyRange {
                    min: IVec3::ZERO,
                    max: IVec3::new(4, 0, 4),
                },
            ),
            "Marker 7c9e6679-7425-40de-944b-e07fc1f90ae7: its `range` is empty, since `max` \
             isn't above `min` on y",
        ),
        (
            malformed(id, MarkerFault::SeveralLocations(vec!["voxel", "point"])),
            "Marker 7c9e6679-7425-40de-944b-e07fc1f90ae7: it has several locations: `voxel` \
             and `point`",
        ),
    ]);
    assert_words([
        (
            MarkersPartError::NotJson(JsonError {
                line: 1,
                column: 2,
                ends_early: false,
            }),
            "The markers part isn't valid JSON, at line 1, column 2",
        ),
        (
            MarkersPartError::Field(BadField::missing("markers", Expected::Array)),
            "The markers part: its `markers` is missing",
        ),
    ]);
}

#[test]
fn a_paletted_part_names_the_chunk_whose_record_is_wrong() {
    let chunk = |fault| PalettedError::Chunk {
        chunk: UVec3::new(1, 0, 3),
        fault,
    };
    assert_words([
        (
            PalettedError::OffsetTablePastEnd {
                table: 256,
                part: 20,
            },
            "The part's offset table runs past its end: the table takes 256 bytes, and the \
             part has 20",
        ),
        (
            chunk(ChunkFault::PastEnd {
                offset: 4096,
                part: 2000,
            }),
            "Chunk [1, 0, 3]: its record, at byte 4096, runs past the part's end at 2000 bytes",
        ),
        (
            chunk(ChunkFault::PaletteLength(0)),
            "Chunk [1, 0, 3]: its palette has 0 entries, outside 1 to 32768",
        ),
        (
            chunk(ChunkFault::PaletteValue(1 << 35)),
            "Chunk [1, 0, 3]: its palette value 34359738368 is past a `u32` material ID",
        ),
        (
            chunk(ChunkFault::UnknownMaterial(7)),
            "Chunk [1, 0, 3]: its palette names material ID 7, which the material table lacks",
        ),
        (
            chunk(ChunkFault::IndexPastPalette {
                sample: UVec3::new(31, 0, 2),
                index: 5,
                palette: 5,
            }),
            "Chunk [1, 0, 3]: the index of its sample [31, 0, 2] is 5, past its palette of 5 \
             entries",
        ),
    ]);
}

#[test]
fn a_hint_table_names_the_region_and_chunk_it_fails_at() {
    assert_words([
        (
            HintTableError::EndsEarly { region: None },
            "The hint table ends before its last hint",
        ),
        (
            HintTableError::EndsEarly {
                region: Some(IVec3::new(-1, 0, 2)),
            },
            "The hint table ends before its last hint, within region [-1, 0, 2]",
        ),
        (
            HintTableError::PositionPastI32(1 << 32),
            "The hint table gives a region position of 4294967296, past an `i32`",
        ),
        (
            HintTableError::HintPastU32 {
                region: IVec3::ZERO,
                chunk: UVec3::new(1, 1, 0),
                hint: 1 << 33,
            },
            "Chunk [1, 1, 0] of region [0, 0, 0] in the hint table: its hint 8589934592 is past \
             a `u32` material ID",
        ),
        (
            HintTableError::RegionTwice(IVec3::ZERO),
            "The hint table lists region [0, 0, 0] twice",
        ),
    ]);
}

#[test]
fn a_part_of_painted_cells_names_its_length_and_the_length_of_its_cells() {
    assert_words([
        (
            CellsError {
                expected: 2048,
                found: 2047,
            },
            "The part is 2047 bytes, where the two planes of its region of columns' 1024 \
             cells take 2048",
        ),
        (
            CellsError {
                expected: 32768,
                found: 0,
            },
            "The part is 0 bytes, where the two planes of its region of columns' 16384 \
             cells take 32768",
        ),
    ]);
}

#[test]
fn an_object_that_fails_its_listing_or_does_not_inflate_says_so() {
    let listed = ObjectHash::of(b"listed");
    let found = ObjectHash::of(b"found");
    assert_words([
        (
            FormatError::Mismatch(ObjectMismatch::Size {
                listed: 13,
                found: 12,
            }),
            "The object is 12 bytes, where its listing says 13".to_string(),
        ),
        (
            FormatError::Mismatch(ObjectMismatch::Hash { listed, found }),
            format!(
                "The object's bytes hash to {found}, where its listing names {listed}"
            ),
        ),
        (
            FormatError::Inflate(InflateError::PastLimit { limit: 1024 }),
            "The part inflates past the 1024 bytes a reader allows it".to_string(),
        ),
        (
            FormatError::Inflate(InflateError::EndsEarly),
            "The part doesn't inflate: its DEFLATE stream ends early".to_string(),
        ),
        (
            FormatError::Inflate(InflateError::Corrupt),
            "The part doesn't inflate: its bytes aren't DEFLATE".to_string(),
        ),
    ]);
}

#[test]
fn each_refusal_reason_names_the_record_and_field() {
    let unusable = RefusalReason::UnusableSection {
        section: 3,
        kind: "bvw:voxels".into(),
        blockers: vec![
            SectionBlocker::Encoding("x".into()),
            SectionBlocker::Compression("y".into()),
            SectionBlocker::Grid("g".into()),
        ],
    };
    assert_words([
        (
            RefusalReason::NewerFormat { needs: 2, reads: 1 },
            "The manifest: its `format_version` is 2, newer than the 1 this reader reads",
        ),
        (
            RefusalReason::MalformedManifest(ManifestProblem::NotObject),
            "The manifest isn't a JSON object",
        ),
        (
            RefusalReason::UnknownHashAlgorithm("sha-9".into()),
            "The manifest: its `hash_algorithm` is \"sha-9\", which this reader doesn't know",
        ),
        (
            unusable.clone(),
            "Section 3 (`bvw:voxels`) is required, and this reader can't use its encoding \
             `x`, its compression `y` or its grid \"g\"",
        ),
        (
            RefusalReason::TwoVoxelSources {
                grid: None,
                sections: vec![2, 5],
            },
            "The grid of the world has the voxels of sections 2 and 5, where it may have one",
        ),
        (
            RefusalReason::TwoVoxelSources {
                grid: Some("g".into()),
                sections: vec![2, 5, 6],
            },
            "The grid \"g\" has the voxels of sections 2, 5 and 6, where it may have one",
        ),
        (
            RefusalReason::TwoTerrainSections {
                sections: vec![2, 5],
            },
            "The file has the terrain settings of sections 2 and 5, where it may have one",
        ),
        (
            RefusalReason::TwoTerrainSections {
                sections: vec![2, 5, 6],
            },
            "The file has the terrain settings of sections 2, 5 and 6, where it may have one",
        ),
        (
            RefusalReason::TwoMaterialTables {
                sections: vec![2, 5],
            },
            "The file has the material tables of sections 2 and 5, where it may have one",
        ),
        (
            RefusalReason::VoxelsWithoutMaterials,
            "The file has voxels and no material table, so its voxels name no material",
        ),
        (
            RefusalReason::TerrainWithoutMaterials,
            "The file has a terrain and no material table, so the terrain's settings name no \
             material",
        ),
        (
            RefusalReason::MalformedMaterialTable(MaterialTableProblem::IdTwice(7)),
            "The material table lists material ID 7 twice",
        ),
        (
            RefusalReason::MalformedPartIndex {
                section: 2,
                problem: PartIndexProblem::NameTwice("a".into()),
            },
            "The part index of section 2 lists the part \"a\" twice",
        ),
        (
            RefusalReason::RegionEdgeTooWide {
                edge: 32768,
                widest: 16384,
            },
            "A `region_edge` of 32768 is wider than the 16384 that `bvw:paletted` can address",
        ),
    ]);
    assert_words([
        (SectionBlocker::Kind("bvw:sky".into()), "its kind `bvw:sky`"),
        (SectionBlocker::Encoding("x".into()), "its encoding `x`"),
        (
            SectionBlocker::Compression("y".into()),
            "its compression `y`",
        ),
        (
            SectionBlocker::KeyType("none".into()),
            "its key type `none`",
        ),
        (
            SectionBlocker::IndexLayout("tree".into()),
            "its part index layout `tree`",
        ),
        (SectionBlocker::Grid("g".into()), "its grid \"g\""),
    ]);
    // A refusal names no writer: a log line adds that.
    let refusal = Refusal::new(
        vec![RefusalReason::VoxelsWithoutMaterials, unusable],
        Some("SomeEditor 3.0".into()),
    );
    assert_eq!(
        refusal.to_string(),
        "Refused: The file has voxels and no material table, so its voxels name no material; \
         Section 3 (`bvw:voxels`) is required, and this reader can't use its encoding `x`, \
         its compression `y` or its grid \"g\""
    );
}

#[test]
fn a_material_reading_names_the_material_the_field_and_what_it_reads_as() {
    assert_words([
        (
            MaterialReading::EmissionIgnored {
                material: "lamp".into(),
                written: FoundValue::new(&json!("bright")),
            },
            "Material \"lamp\": its `emission` is `\"bright\"`, which isn't a number, so it \
             is ignored",
        ),
        (
            MaterialReading::EmissionClamped {
                material: "sun".into(),
                written: 40.0,
                read: 15.0,
            },
            "Material \"sun\": its `emission` of 40 is outside 0 to 15, so it reads as 15",
        ),
        (
            MaterialReading::LightColorIgnored {
                material: "lamp".into(),
                written: FoundValue::new(&json!([1, 2])),
            },
            "Material \"lamp\": its `light_color` is `[1,2]`, which isn't three finite \
             numbers, so it is ignored",
        ),
        (
            MaterialReading::LightColorNegative {
                material: "ember".into(),
                written: [2.0, -1.0, 0.5],
                read: [1.0, 0.0, 0.25],
            },
            "Material \"ember\": its `light_color` [2.0, -1.0, 0.5] has a negative \
             component, which reads as 0",
        ),
    ]);
}

#[test]
fn each_edit_refusal_says_what_the_edit_would_break() {
    assert_words([
        (
            EditRefusal::Refused(vec![RefusalReason::VoxelsWithoutMaterials]),
            "A reader would refuse the file: The file has voxels and no material table, so \
             its voxels name no material",
        ),
        (
            EditRefusal::SectionIdTaken(2),
            "The manifest already has a section 2",
        ),
        (EditRefusal::NoSection(9), "The manifest has no section 9"),
        (
            EditRefusal::SectionIdTooLarge(1 << 53),
            "Section ID 9007199254740992 exceeds the limit of 9007199254740991",
        ),
        (
            EditRefusal::ObjectTooLarge(1 << 53),
            "An object of 9007199254740992 bytes exceeds the limit of 9007199254740991",
        ),
        (
            EditRefusal::RegionEdge(48),
            "A `region_edge` of 48 isn't a power of two of at least 32",
        ),
        (
            EditRefusal::MaterialIdTaken(7),
            "The material table already has material ID 7",
        ),
        (
            EditRefusal::MaterialNameTaken("stone".into()),
            "The material table already has a material \"stone\"",
        ),
        (
            EditRefusal::NoMaterial(3),
            "The material table has no material ID 3",
        ),
        (
            EditRefusal::MarkerIdTaken(Uuid::parse_str(MARKER).unwrap()),
            "The markers part already has a marker 7c9e6679-7425-40de-944b-e07fc1f90ae7",
        ),
        (
            EditRefusal::UnknownLocation,
            "A marker can't be given a location a reader doesn't know",
        ),
        (
            EditRefusal::EmptyRange {
                min: IVec3::ONE,
                max: IVec3::new(2, 1, 2),
            },
            "A marker's `range` from [1, 1, 1] to [2, 1, 2] would hold no voxel",
        ),
        (
            EditRefusal::NotFinite("point"),
            "Its `point` would hold a number that isn't finite",
        ),
        (
            EditRefusal::Level(31),
            "A region's `level` of 31 is above 30",
        ),
        (
            EditRefusal::Misaligned {
                position: IVec3::X,
                level: 1,
            },
            "A region's position [1, 0, 0] isn't a multiple of 2^1, as its `level` of 1 needs",
        ),
        (
            EditRefusal::MisalignedColumns {
                position: IVec2::new(-1, 0),
                level: 1,
            },
            "A region of columns' position [-1, 0] isn't a multiple of 2^1, as its `level` of \
             1 needs",
        ),
        (
            EditRefusal::InvalidName {
                name: "../a.png".into(),
                why: NameFault::DotSegment(".."),
            },
            "The part name \"../a.png\" has a `..` segment",
        ),
        (
            EditRefusal::NotNamespaced("emission".into()),
            "The field `emission` isn't namespaced, as `namespace:name`, so it isn't a game's \
             to set",
        ),
    ]);
}

#[test]
fn a_property_reading_names_the_material_the_field_and_what_is_written() {
    let material = || "glass".to_owned();
    let found = |value| FoundValue::new(&value);
    assert_words([
        (
            MaterialReading::TextureIgnored {
                material: material(),
                written: found(json!("glass.png")),
            },
            "Material \"glass\": its `texture` is `\"glass.png\"`, which isn't a JSON \
             object, so it is ignored and every face draws untextured",
        ),
        (
            MaterialReading::TextureFaceIgnored {
                material: material(),
                field: "texture.top",
                written: found(json!(5)),
            },
            "Material \"glass\": its `texture.top` is `5`, which isn't a string, so it is \
             ignored and the faces it covers draw untextured",
        ),
        (
            MaterialReading::BaseColorIgnored {
                material: material(),
                written: found(json!("red")),
            },
            "Material \"glass\": its `base_color` is `\"red\"`, which isn't three or four \
             finite numbers, so it is ignored and reads as white",
        ),
        (
            MaterialReading::BaseColorClamped {
                material: material(),
                written: found(json!([1.5, 0, 0.5])),
                read: [1.0, 0.0, 0.5, 1.0],
            },
            "Material \"glass\": its `base_color` `[1.5,0,0.5]` has a component outside 0 \
             to 1, so it reads as [1.0, 0.0, 0.5, 1.0]",
        ),
        (
            MaterialReading::TranslucencyIgnored {
                material: material(),
                written: found(json!(true)),
            },
            "Material \"glass\": its `translucency` is `true`, which isn't a JSON object, \
             so it is ignored and the material reads as opaque",
        ),
        (
            MaterialReading::DrawUnknown {
                material: material(),
                written: None,
            },
            "Material \"glass\": its `translucency.draw` is missing, so all of its \
             `translucency` is ignored and it reads as opaque",
        ),
        (
            MaterialReading::DrawUnknown {
                material: material(),
                written: Some(found(json!("frosted"))),
            },
            "Material \"glass\": its `translucency.draw` is `\"frosted\"`, which isn't \
             \"cutout\", \"blended\" or \"multiplied\", so all of its `translucency` is \
             ignored and it reads as opaque",
        ),
        (
            MaterialReading::TranslucencyFlagIgnored {
                material: material(),
                field: "translucency.casts_ao",
                written: found(json!(1)),
                read: false,
            },
            "Material \"glass\": its `translucency.casts_ao` is `1`, which isn't true or \
             false, so it is ignored and reads as its `draw`'s default, false",
        ),
        (
            MaterialReading::LightFilterIgnored {
                material: material(),
                written: found(json!(2)),
            },
            "Material \"glass\": its `translucency.light_filter` is `2`, which isn't a \
             JSON object, so it is ignored and the filter is clear",
        ),
        (
            MaterialReading::DimIgnored {
                material: material(),
                written: found(json!("lots")),
            },
            "Material \"glass\": its `translucency.light_filter.dim` is `\"lots\"`, which \
             isn't a number, so it is ignored and reads as 0",
        ),
        (
            MaterialReading::DimNegative {
                material: material(),
                written: -2.5,
            },
            "Material \"glass\": its `translucency.light_filter.dim` of -2.5 is negative, \
             so it reads as 0",
        ),
        (
            MaterialReading::FilterColorIgnored {
                material: material(),
                written: found(json!("blue")),
            },
            "Material \"glass\": its `translucency.light_filter.color` is `\"blue\"`, \
             which isn't three finite numbers, so it is ignored and reads as white",
        ),
        (
            MaterialReading::FilterColorNegative {
                material: material(),
                written: [2.0, -1.0, 0.5],
                read: [1.0, 0.0, 0.25],
            },
            "Material \"glass\": its `translucency.light_filter.color` [2.0, -1.0, 0.5] \
             has a negative component, which reads as 0",
        ),
    ]);
}

#[test]
fn an_image_that_doesn_t_decode_or_that_a_texture_can_t_use_says_why() {
    let error = |fault| ImageDecodeError {
        image: "trees/oak.png".into(),
        fault,
    };
    assert_words([
        (
            error(DecodeFault::NotPng),
            "Image \"trees/oak.png\" doesn't decode: its bytes aren't a PNG",
        ),
        (
            error(DecodeFault::EndsEarly),
            "Image \"trees/oak.png\" doesn't decode: its bytes end before its PNG does",
        ),
        (
            error(DecodeFault::Malformed),
            "Image \"trees/oak.png\" doesn't decode: its PNG is malformed",
        ),
        (
            error(DecodeFault::PastLimit { limit: 1024 }),
            "Image \"trees/oak.png\" doesn't decode: it takes more than the 1024 bytes a \
             reader allows it",
        ),
    ]);
    assert_words([
        (
            UnusableTexture::NotSquare {
                width: 300,
                height: 200,
            },
            "Not square: 300×200",
        ),
        (
            UnusableTexture::SideNotPowerOfTwo(300),
            "Side 300 isn't a power of two",
        ),
        (
            UnusableTexture::DoesntDecode(DecodeFault::NotPng),
            "Doesn't decode: its bytes aren't a PNG",
        ),
    ]);
    assert_words([
        (
            ImagesSectionClash {
                sections: vec![3, 5],
            },
            "Sections 3 and 5 are each a `bvw:images` section without `sources`, so a \
             reader uses none of them",
        ),
        (
            ImagesSectionClash {
                sections: vec![3, 5, 8],
            },
            "Sections 3, 5 and 8 are each a `bvw:images` section without `sources`, so a \
             reader uses none of them",
        ),
    ]);
}
