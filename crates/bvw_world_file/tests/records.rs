//! Records as read: what a record keeps, how it is written back, and the
//! edits it refuses

use bvw_world_file::ObjectHash;
use bvw_world_file::edit::EditRefusal;
use bvw_world_file::field::FoundValue;
use bvw_world_file::fixtures::{FIXTURES, read_fixture};
use bvw_world_file::manifest::{Manifest, SectionContent, SectionEntry, SectionSource};
use bvw_world_file::markers::{MarkerLocation, MarkerProblem, MarkerRecord, MarkersPart};
use bvw_world_file::materials::{MaterialEntry, MaterialReading, MaterialTable};
use bvw_world_file::part_index::{
    ColumnsIndex, ColumnsKey, IndexEntryProblem, NameIndex, PartIndexProblem,
    RegionIndex, RegionKey,
};
use bvw_world_file::refusal::RefusalReason;
use bvw_world_file::{Compression, ObjectRef};
use glam::{DVec3, IVec2, IVec3};
use serde_json::{Value, json};
use uuid::Uuid;

const HASH: &str = "dcb241cc4d76d7b1b33a6dae3f1ae8e5fcddddf2664271abcdb156364ebd5df7";

fn object(hash: &str, size: u64) -> ObjectRef {
    ObjectRef {
        hash: ObjectHash::parse(hash).unwrap(),
        size,
    }
}

fn some_object(seed: u8) -> ObjectRef {
    ObjectRef {
        hash: ObjectHash::of(&[seed]),
        size: 1,
    }
}

fn region(x: i32, y: i32, z: i32, level: u8) -> RegionKey {
    RegionKey {
        position: IVec3::new(x, y, z),
        level,
    }
}

fn columns(x: i32, z: i32, level: u8) -> ColumnsKey {
    ColumnsKey {
        position: IVec2::new(x, z),
        level,
    }
}

/// Returns the bytes of the part at `path` of `entry`, before compression.
fn part(
    files: &bvw_world_file::builder::WrittenFiles,
    entry: &SectionEntry,
    path: String,
) -> Vec<u8> {
    let stored = files[&path].clone();
    let compression = Compression::named(entry.compression()).unwrap();
    compression.decompress(stored, usize::MAX).unwrap()
}

mod writing_back {
    use super::*;

    #[test]
    fn every_fixture_s_records_written_back_read_as_the_records_read() {
        let mut checked = 0;
        for fixture in FIXTURES {
            let name = fixture.name;
            let files = read_fixture(name);
            let manifest = Manifest::parse(&files["manifest.json"]).unwrap();
            let again = Manifest::parse(&manifest.to_bytes("test")).unwrap();
            assert_eq!(again.writer(), Some("test"));
            assert_eq!(
                again.sections(),
                manifest.sections(),
                "the sections of {name}"
            );
            assert_eq!(again.other_fields(), manifest.other_fields(), "{name}");

            for entry in manifest.sections() {
                match entry.content() {
                    SectionContent::Unkeyed(of) => {
                        let bytes = part(&files, entry, of.part_path());
                        match entry.kind() {
                            "bvw:materials" => {
                                let table = MaterialTable::parse(&bytes).unwrap();
                                let back = MaterialTable::parse(&table.to_bytes());
                                assert_eq!(back.unwrap(), table, "{name}");
                                checked += 1;
                            }
                            "bvw:markers" => {
                                let markers = MarkersPart::parse(&bytes).unwrap();
                                let back = MarkersPart::parse(&markers.to_bytes());
                                assert_eq!(back.unwrap(), markers, "{name}");
                                checked += 1;
                            }
                            _ => {}
                        }
                    }
                    SectionContent::Keyed { keys, index, .. } => {
                        let bytes = &files[&index.index_path()];
                        match keys.as_str() {
                            "region" => {
                                let read = RegionIndex::parse(bytes).unwrap();
                                let back = RegionIndex::parse(&read.to_bytes()).unwrap();
                                assert_eq!(back, read, "{name}");
                                if entry.kind() == "bvw:markers" {
                                    for (_, of) in read.parts() {
                                        let bytes = part(&files, entry, of.part_path());
                                        let markers = MarkersPart::parse(&bytes).unwrap();
                                        let back =
                                            MarkersPart::parse(&markers.to_bytes());
                                        assert_eq!(back.unwrap(), markers, "{name}");
                                    }
                                }
                            }
                            "columns" => {
                                let read = ColumnsIndex::parse(bytes).unwrap();
                                let back = ColumnsIndex::parse(&read.to_bytes()).unwrap();
                                assert_eq!(back, read, "{name}");
                            }
                            _ => {
                                let read = NameIndex::parse(bytes).unwrap();
                                let back = NameIndex::parse(&read.to_bytes()).unwrap();
                                assert_eq!(back, read, "{name}");
                            }
                        }
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 10, "only {checked} records checked");
    }

    #[test]
    fn an_unchanged_section_entry_written_back_has_the_section_hash_it_was_read_with() {
        for fixture in FIXTURES {
            let files = read_fixture(fixture.name);
            let manifest = Manifest::parse(&files["manifest.json"]).unwrap();
            let written: Value =
                serde_json::from_slice(&manifest.to_bytes("test")).unwrap();
            let read: Value = serde_json::from_slice(&files["manifest.json"]).unwrap();
            for (written, read) in written["sections"]
                .as_array()
                .unwrap()
                .iter()
                .zip(read["sections"].as_array().unwrap())
            {
                assert_eq!(
                    bvw_world_file::section_hash::of(written.as_object().unwrap()),
                    bvw_world_file::section_hash::of(read.as_object().unwrap()),
                    "{}",
                    fixture.name
                );
            }
        }
    }

    #[test]
    fn a_number_comes_back_as_the_value_read_not_the_text() {
        let table = MaterialTable::parse(
            br#"{ "materials": [
                  { "id": 1, "name": "a", "emission": 1e2 },
                  { "id": 2, "name": "b", "emission": 0.1000000000000000055511151231257827,
                    "light_color": [2.2250738585072011e-308, 1, 7] }
                ] }"#,
        )
        .unwrap();
        let written = String::from_utf8(table.to_bytes()).unwrap();
        assert!(written.contains("\"emission\": 100.0"), "{written}");
        let back = MaterialTable::parse(written.as_bytes()).unwrap();
        assert_eq!(back, table);
        let light = back.entry(2).unwrap().light_color_as_written().unwrap();
        assert_eq!(
            light[0].as_f64(),
            Some("2.2250738585072011e-308".parse::<f64>().unwrap())
        );
    }

    #[test]
    fn the_caller_names_the_manifest_s_writer() {
        let files = read_fixture("format-1");
        let manifest = Manifest::parse(&files["manifest.json"]).unwrap();
        let written: Value =
            serde_json::from_slice(&manifest.to_bytes("bevy_voxel_world_editor 0.1.0"))
                .unwrap();
        assert_eq!(written["writer"], "bevy_voxel_world_editor 0.1.0");
    }
}

mod other_fields {
    use super::*;

    #[test]
    fn a_manifest_keeps_every_field_it_doesn_t_read_at_every_level() {
        let bytes = format!(
            r#"{{ "format_version": 1, "hash_algorithm": "blake3", "region_edge": 64,
              "comment": "top", "mygame:title": "The Keep",
              "sections": [
                {{ "id": 1, "kind": "bvw:materials", "encoding": "application/json",
                  "compression": "none", "required": true, "note": "entry",
                  "part": {{ "hash": "{HASH}", "size": 9, "mirror": "part" }} }},
                {{ "id": 2, "kind": "bvw:voxels", "encoding": "bvw:paletted",
                  "compression": "deflate", "required": true, "keys": "region",
                  "attributes": {{}},
                  "index": {{ "layout": "flat", "hash": "{HASH}", "size": 9, "mirror": "index" }} }},
                {{ "id": 3, "kind": "bvw:fill-hints", "encoding": "bvw:hint-table",
                  "compression": "deflate", "required": false,
                  "part": {{ "hash": "{HASH}", "size": 9 }},
                  "sources": [ {{ "section": 2, "hash": "{HASH}", "note": "source" }} ] }}
              ] }}"#
        );
        let manifest = Manifest::parse(bytes.as_bytes()).unwrap();
        assert_eq!(manifest.other_fields()["comment"], "top");
        let [materials, voxels, hints] = manifest.sections() else {
            panic!("three sections");
        };
        assert_eq!(materials.other_fields()["note"], "entry");
        assert_eq!(materials.content_other_fields()["mirror"], "part");
        assert_eq!(voxels.content_other_fields()["mirror"], "index");
        assert_eq!(hints.sources()[0].other_fields()["note"], "source");

        let written: Value = serde_json::from_slice(&manifest.to_bytes("test")).unwrap();
        assert_eq!(written["comment"], "top");
        assert_eq!(written["mygame:title"], "The Keep");
        assert_eq!(written["sections"][0]["note"], "entry");
        assert_eq!(written["sections"][0]["part"]["mirror"], "part");
        assert_eq!(written["sections"][1]["attributes"], json!({}));
        assert_eq!(written["sections"][1]["index"]["mirror"], "index");
        assert_eq!(written["sections"][2]["sources"][0]["note"], "source");
        assert_eq!(manifest.namespaced_fields().len(), 1);
    }

    #[test]
    fn a_material_table_keeps_the_fields_it_doesn_t_read_of_the_table_and_each_entry() {
        let table = MaterialTable::parse(
            br#"{ "materials": [ { "id": 0, "name": "stone", "roughness": { "all": 1 },
                                   "mygame:hard": true } ],
                  "retired": [ { "id": 4, "name": "mud" } ], "mygame:v": 2 }"#,
        )
        .unwrap();
        assert_eq!(
            table.other_fields().keys().collect::<Vec<_>>(),
            ["mygame:v"]
        );
        let stone = table.entry(0).unwrap();
        assert_eq!(
            stone.other_fields().keys().collect::<Vec<_>>(),
            ["mygame:hard", "roughness"]
        );
        assert_eq!(
            stone.namespaced_fields().keys().collect::<Vec<_>>(),
            ["mygame:hard"]
        );
        let written: Value = serde_json::from_slice(&table.to_bytes()).unwrap();
        assert_eq!(written["retired"], json!([{ "id": 4, "name": "mud" }]));
        assert_eq!(written["materials"][0]["roughness"], json!({ "all": 1 }));
    }

    #[test]
    fn a_markers_part_keeps_the_fields_it_doesn_t_read_of_the_part_each_marker_and_its_range()
     {
        let part = MarkersPart::parse(
            br#"{ "markers": [
                  { "id": "6fa459ea-ee8a-4ca4-894e-db77e160355e", "class": "trigger",
                    "range": { "min": [0, 0, 0], "max": [1, 1, 1], "shape": "box" },
                    "label": "gate" } ],
                  "version": 3 }"#,
        )
        .unwrap();
        assert_eq!(part.other_fields()["version"], 3);
        let marker = part.markers().next().unwrap();
        assert_eq!(marker.other_fields()["label"], "gate");
        assert_eq!(marker.range_other_fields()["shape"], "box");
        let written: Value = serde_json::from_slice(&part.to_bytes()).unwrap();
        assert_eq!(written["version"], 3);
        assert_eq!(written["markers"][0]["label"], "gate");
        assert_eq!(written["markers"][0]["range"]["shape"], "box");
    }

    #[test]
    fn a_part_index_keeps_the_fields_it_doesn_t_read_of_the_index_and_each_entry() {
        let regions = RegionIndex::parse(
            format!(
                r#"{{ "parts": [ {{ "region": [0, 0, 0], "level": 0, "hash": "{HASH}",
                                    "size": 1, "note": "a" }} ], "mygame:by": "hand" }}"#
            )
            .as_bytes(),
        )
        .unwrap();
        assert_eq!(regions.other_fields()["mygame:by"], "hand");
        let key = region(0, 0, 0, 0);
        assert_eq!(regions.entry_other_fields(&key).unwrap()["note"], "a");
        let written = String::from_utf8(regions.to_bytes()).unwrap();
        assert_eq!(
            written,
            format!(
                r#"{{"mygame:by":"hand","parts":[{{"hash":"{HASH}","level":0,"note":"a","region":[0,0,0],"size":1}}]}}"#
            )
        );

        let names = NameIndex::parse(
            format!(
                r#"{{ "parts": [ {{ "name": "a.png", "hash": "{HASH}", "size": 1,
                                    "note": "b" }} ], "extra": 1 }}"#
            )
            .as_bytes(),
        )
        .unwrap();
        assert_eq!(names.other_fields()["extra"], 1);
        assert_eq!(names.entry_other_fields("a.png").unwrap()["note"], "b");
        let back = NameIndex::parse(&names.to_bytes()).unwrap();
        assert_eq!(back, names);

        let columns_index = ColumnsIndex::parse(
            format!(
                r#"{{ "parts": [ {{ "columns": [0, 0], "level": 0, "hash": "{HASH}",
                                    "size": 1, "note": "c" }} ], "mygame:by": "hand" }}"#
            )
            .as_bytes(),
        )
        .unwrap();
        assert_eq!(columns_index.other_fields()["mygame:by"], "hand");
        let key = columns(0, 0, 0);
        assert_eq!(columns_index.entry_other_fields(&key).unwrap()["note"], "c");
        let written = String::from_utf8(columns_index.to_bytes()).unwrap();
        assert_eq!(
            written,
            format!(
                r#"{{"mygame:by":"hand","parts":[{{"columns":[0,0],"hash":"{HASH}","level":0,"note":"c","size":1}}]}}"#
            )
        );
    }
}

mod material_properties {
    use super::*;

    #[test]
    fn a_material_entry_holds_its_property_fields_as_written_with_every_nested_key() {
        let texture = json!({ "all": "stone.png", "top": "moss", "front": "x.png",
                              "mygame:worn": true });
        let translucency = json!({
            "draw": "blended", "inner_faces": true, "shimmer": 2, "mygame:sound": "clink",
            "light_filter": { "dim": 1, "color": [1, 0.5, 0.5], "haze": 1, "mygame:x": 0 },
        });
        let entry = json!({
            "id": 3, "name": "glass", "texture": texture,
            "base_color": [0.8, 0.9, 1.0, 0.3], "translucency": translucency,
        });
        let bytes = json!({ "materials": [entry] }).to_string();
        let table = MaterialTable::parse(bytes.as_bytes()).unwrap();
        let glass = table.entry(3).unwrap();
        assert_eq!(glass.texture_as_written(), Some(&texture));
        assert_eq!(
            glass.base_color_as_written(),
            Some(&json!([0.8, 0.9, 1.0, 0.3]))
        );
        assert_eq!(glass.translucency_as_written(), Some(&translucency));
        assert!(
            glass.other_fields().is_empty(),
            "{:?}",
            glass.other_fields()
        );
        let written: Value = serde_json::from_slice(&table.to_bytes()).unwrap();
        assert_eq!(written["materials"][0], entry);
    }

    #[test]
    fn the_material_properties_fixture_s_table_encoded_again_gives_its_bytes() {
        let files = read_fixture("material-looks");
        let manifest = Manifest::parse(&files["manifest.json"]).unwrap();
        let entry = manifest
            .sections()
            .iter()
            .find(|entry| entry.kind() == "bvw:materials")
            .unwrap();
        let SectionContent::Unkeyed(of) = entry.content() else {
            panic!("the material table is keyed");
        };
        let bytes = part(&files, entry, of.part_path());
        let table = MaterialTable::parse(&bytes).unwrap();
        let leaves = table
            .entries()
            .iter()
            .find(|e| e.name() == "leaves")
            .unwrap();
        assert_eq!(
            leaves.translucency_as_written(),
            Some(&json!({ "draw": "cutout", "light_filter": { "dim": 1 } }))
        );
        assert_eq!(table.to_bytes(), bytes);
    }

    #[test]
    fn a_property_field_a_reader_can_t_read_is_held_as_written_and_refuses_nothing() {
        let table = MaterialTable::parse(
            br#"{ "materials": [ { "id": 0, "name": "odd", "texture": 3,
                  "base_color": "red", "translucency": { "draw": "frosted" } } ] }"#,
        )
        .unwrap();
        let odd = table.entry(0).unwrap();
        assert_eq!(odd.texture_as_written(), Some(&json!(3)));
        assert_eq!(odd.base_color_as_written(), Some(&json!("red")));
        assert_eq!(
            odd.translucency_as_written(),
            Some(&json!({ "draw": "frosted" }))
        );
    }

    #[test]
    fn a_material_entry_with_no_property_fields_has_none() {
        let stone = MaterialEntry::new(0, "stone");
        assert_eq!(stone.texture_as_written(), None);
        assert_eq!(stone.base_color_as_written(), None);
        assert_eq!(stone.translucency_as_written(), None);
    }
}

mod retired {
    use super::*;
    use bvw_world_file::field::{BadField, Expected};
    use bvw_world_file::materials::{
        RetiredEntryProblem, RetiredMaterial, RetiredMaterials, RetiredProblem,
    };

    fn table(json: Value) -> MaterialTable {
        MaterialTable::parse(json.to_string().as_bytes()).unwrap()
    }

    #[test]
    fn a_table_reads_its_retired_material_ids_with_their_names_and_fields() {
        let table = table(json!({
            "materials": [ { "id": 0, "name": "stone" } ],
            "retired": [
                { "id": 4, "name": "mud", "mygame:footstep": "squelch", "note": 1 },
                { "id": 9 },
            ],
        }));
        let retired = table.retired();
        let ids: Vec<_> = retired.entries().iter().map(|entry| entry.id()).collect();
        assert_eq!(ids, [4, 9]);
        let mud = &retired.entries()[0];
        assert_eq!(mud.name(), Some("mud"));
        assert_eq!(
            mud.other_fields().keys().collect::<Vec<_>>(),
            ["mygame:footstep", "note"]
        );
        assert_eq!(retired.entries()[1].name(), None);
        assert!(retired.contains(9) && !retired.contains(0));
        assert!(table.retired_problems().is_empty());
        assert!(table.other_fields().is_empty());
    }

    #[test]
    fn an_editor_s_getter_reports_a_live_retired_id_an_unreadable_entry_and_a_retired_that_isn_t_an_array()
     {
        let table = table(json!({
            "materials": [ { "id": 0, "name": "stone" }, { "id": 4, "name": "mud" } ],
            "retired": [ { "id": 4 }, { "id": -1, "name": "x" }, 7, { "id": 4 },
                         { "id": 5, "name": 3 }, { "id": 6, "name": "sand" } ],
        }));
        assert_eq!(
            table.retired_problems(),
            [
                RetiredProblem::Entry {
                    place: 1,
                    problem: RetiredEntryProblem::Field(BadField::new(
                        "id",
                        Expected::MaterialId,
                        Some(&json!(-1)),
                    )),
                },
                RetiredProblem::Entry {
                    place: 2,
                    problem: RetiredEntryProblem::NotObject,
                },
                RetiredProblem::Entry {
                    place: 4,
                    problem: RetiredEntryProblem::Field(BadField::new(
                        "name",
                        Expected::String,
                        Some(&json!(3)),
                    )),
                },
                RetiredProblem::LiveAndRetired(4),
            ]
        );
        let retired = table.retired();
        let kept: Vec<_> = retired.kept().iter().map(|kept| kept.value()).collect();
        assert_eq!(
            kept,
            [
                &json!({ "id": -1, "name": "x" }),
                &json!(7),
                &json!({ "id": 5, "name": 3 })
            ]
        );
        assert!(retired.contains(6));

        let lost = self::table(json!({ "materials": [], "retired": { "id": 4 } }));
        assert_eq!(
            lost.retired_problems(),
            [RetiredProblem::NotArray(FoundValue::new(
                &json!({ "id": 4 })
            ))]
        );
        assert!(lost.retired().is_empty());
    }

    #[test]
    fn a_game_s_read_of_a_table_says_nothing_of_its_retired_list() {
        let bytes = json!({
            "materials": [ { "id": 0, "name": "stone" } ],
            "retired": [ { "id": 0 }, "junk" ],
        })
        .to_string();
        let table = MaterialTable::parse(bytes.as_bytes()).unwrap();
        assert!(table.readings().is_empty());
        let not_array = json!({ "materials": [], "retired": 3 }).to_string();
        assert!(MaterialTable::parse(not_array.as_bytes()).is_ok());
    }

    #[test]
    fn a_table_writes_its_retired_list_back_as_read_and_leaves_an_empty_one_out() {
        let as_read = json!([
            { "id": 4, "name": "mud", "mygame:footstep": "squelch", "note": 1 },
            "junk",
        ]);
        let mut table = table(json!({ "materials": [], "retired": as_read }));
        let written = |table: &MaterialTable| -> Value {
            serde_json::from_slice(&table.to_bytes()).unwrap()
        };
        assert_eq!(written(&table)["retired"], as_read);

        let empty = self::table(json!({ "materials": [], "retired": [] }));
        assert_eq!(written(&empty), json!({ "materials": [] }));

        let mut retired = table.retired();
        retired.push(RetiredMaterial::new(9, Some("glass".into())));
        assert_eq!(retired.remove(4).len(), 1);
        table.set_retired(retired);
        assert_eq!(
            written(&table)["retired"],
            json!([{ "id": 9, "name": "glass" }, "junk"])
        );
        table.set_retired(RetiredMaterials::default());
        assert_eq!(written(&table), json!({ "materials": [] }));
    }

    #[test]
    fn a_table_with_no_retired_list_has_retired_nothing() {
        let table = table(json!({ "materials": [] }));
        assert!(table.retired().is_empty());
        assert!(table.retired_problems().is_empty());
    }
}

mod readings {
    use super::*;

    #[test]
    fn what_a_reader_makes_of_a_property_is_a_reading_beside_the_value_as_written() {
        let table = MaterialTable::parse(
            br#"{ "materials": [
                  { "id": 1, "name": "sun", "emission": 40, "light_color": [2, -1, 0] },
                  { "id": 2, "name": "odd", "emission": "bright", "light_color": [1, 2] },
                  { "id": 3, "name": "lamp", "emission": 12, "light_color": [2, 1, 0] }
                ] }"#,
        )
        .unwrap();
        let sun = table.entry(1).unwrap();
        assert_eq!(sun.emission_as_written(), Some(&json!(40)));
        assert_eq!(sun.emission(), Some(15.0));
        assert_eq!(sun.light_color_as_written(), Some(&json!([2, -1, 0])));
        assert_eq!(sun.light_color(), Some([1.0, 0.0, 0.0]));
        let lamp = table.entry(3).unwrap();
        assert_eq!(lamp.light_color(), Some([1.0, 0.5, 0.0]));
        assert_eq!(lamp.readings(), []);
        assert_eq!(
            table.readings(),
            [
                MaterialReading::EmissionClamped {
                    material: "sun".into(),
                    written: 40.0,
                    read: 15.0,
                },
                MaterialReading::LightColorNegative {
                    material: "sun".into(),
                    written: [2.0, -1.0, 0.0],
                    read: [1.0, 0.0, 0.0],
                },
                MaterialReading::EmissionIgnored {
                    material: "odd".into(),
                    written: FoundValue::new(&json!("bright")),
                },
                MaterialReading::LightColorIgnored {
                    material: "odd".into(),
                    written: FoundValue::new(&json!([1, 2])),
                },
            ]
        );
        let written: Value = serde_json::from_slice(&table.to_bytes()).unwrap();
        assert_eq!(written["materials"][0]["emission"], 40);
        assert_eq!(written["materials"][1]["emission"], "bright");
    }

    #[test]
    fn a_point_comes_back_as_the_f64s_written() {
        let part = MarkersPart::parse(
            br#"{ "markers": [ { "id": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
                  "class": "far", "point": [1e300, 0.1, -2.5] } ] }"#,
        )
        .unwrap();
        assert_eq!(part.problems().count(), 0);
        let marker = part.markers().next().unwrap();
        assert_eq!(
            marker.location(),
            MarkerLocation::Point(DVec3::new(1e300, 0.1, -2.5))
        );
    }
}

mod kept_markers {
    use super::*;

    #[test]
    fn a_marker_a_reader_skips_or_reports_stays_in_its_part_written_back() {
        let malformed =
            json!({ "id": "1b4e28ba-2fa1-41d2-883f-0016d3cca427", "class": 5 });
        let first = json!({ "id": "6fa459ea-ee8a-4ca4-894e-db77e160355e", "class": "a",
                            "voxel": [0, 0, 0] });
        let duplicate = json!({ "id": "6fa459ea-ee8a-4ca4-894e-db77e160355e", "class": "b",
                                "voxel": [1, 1, 1] });
        let unknown = json!({ "id": "16fd2706-8baf-433b-82eb-8c7fada847da", "class": "c",
                              "rotated_box": { "centre": [0, 0, 0] } });
        let bytes = serde_json::to_vec(&json!({
            "markers": [malformed, first, duplicate, unknown]
        }))
        .unwrap();
        let part = MarkersPart::parse(&bytes).unwrap();
        assert_eq!(part.markers().count(), 2);
        assert!(matches!(
            part.problems().collect::<Vec<_>>()[..],
            [MarkerProblem::Malformed(_), MarkerProblem::Duplicate(_)]
        ));

        let written: Value = serde_json::from_slice(&part.to_bytes()).unwrap();
        assert_eq!(
            written["markers"],
            json!([malformed, first, duplicate, unknown])
        );
    }
}

mod part_indexes {
    use super::*;

    #[test]
    fn a_region_index_is_written_sorted_by_level_then_z_y_and_x() {
        let mut index = RegionIndex::default();
        for key in [
            region(1, 0, 0, 0),
            region(0, 0, 0, 1),
            region(0, 0, 1, 0),
            region(0, 1, 0, 0),
            region(-1, 0, 0, 0),
        ] {
            index.insert(key, some_object(0)).unwrap();
        }
        let written: Value = serde_json::from_slice(&index.to_bytes()).unwrap();
        let keys: Vec<_> = written["parts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| (entry["level"].clone(), entry["region"].clone()))
            .collect();
        assert_eq!(
            keys,
            [
                (json!(0), json!([-1, 0, 0])),
                (json!(0), json!([1, 0, 0])),
                (json!(0), json!([0, 1, 0])),
                (json!(0), json!([0, 0, 1])),
                (json!(1), json!([0, 0, 0])),
            ]
        );
        // The index lists its regions in the order they were added.
        assert_eq!(index.keys().next(), Some(region(1, 0, 0, 0)));
    }

    #[test]
    fn a_region_removed_and_added_back_gives_the_index_its_old_bytes() {
        let mut index = RegionIndex::default();
        for x in 0..3 {
            index
                .insert(region(x, 0, 0, 0), some_object(x as u8))
                .unwrap();
        }
        let before = index.to_bytes();
        assert_eq!(index.remove(&region(0, 0, 0, 0)), Some(some_object(0)));
        assert_ne!(index.to_bytes(), before);
        index.insert(region(0, 0, 0, 0), some_object(0)).unwrap();
        assert_eq!(index.to_bytes(), before);
    }

    #[test]
    fn a_columns_index_reads_its_regions_of_columns_and_is_written_sorted_by_level_then_z_and_x()
     {
        let entry = |columns: &str, level: u8, size: u64| {
            format!(
                r#"{{"columns":{columns},"level":{level},"hash":"{HASH}","size":{size}}}"#
            )
        };
        let bytes = format!(
            r#"{{"parts":[{},{},{},{}]}}"#,
            entry("[8,-8]", 3, 3),
            entry("[0,0]", 0, 1),
            entry("[-1,2]", 0, 2),
            entry("[0,-32768]", 15, 4)
        );
        let index = ColumnsIndex::parse(bytes.as_bytes()).unwrap();
        assert_eq!(index.len(), 4);
        // The index lists its regions of columns in the order it read them.
        assert_eq!(
            index.keys().collect::<Vec<_>>(),
            [
                columns(8, -8, 3),
                columns(0, 0, 0),
                columns(-1, 2, 0),
                columns(0, -32768, 15)
            ]
        );
        assert_eq!(index.get(&columns(-1, 2, 0)), Some(object(HASH, 2)));
        assert!(index.contains(&columns(8, -8, 3)));
        assert!(!index.contains(&columns(8, -8, 0)));

        let written = String::from_utf8(index.to_bytes()).unwrap();
        let entry = |columns: &str, level: u8, size: u64| {
            format!(
                r#"{{"columns":{columns},"hash":"{HASH}","level":{level},"size":{size}}}"#
            )
        };
        assert_eq!(
            written,
            format!(
                r#"{{"parts":[{},{},{},{}]}}"#,
                entry("[0,0]", 0, 1),
                entry("[-1,2]", 0, 2),
                entry("[8,-8]", 3, 3),
                entry("[0,-32768]", 15, 4)
            )
        );
        assert_eq!(ColumnsIndex::parse(written.as_bytes()).unwrap(), index);
    }

    #[test]
    fn a_name_index_is_written_sorted_by_name_as_json_keys_sort() {
        let mut index = NameIndex::default();
        for name in ["b.png", "\u{e000}", "\u{10000}", "a/c.png"] {
            index.insert(name, some_object(0)).unwrap();
        }
        let written: Value = serde_json::from_slice(&index.to_bytes()).unwrap();
        let names: Vec<_> = written["parts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry["name"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(names, ["a/c.png", "b.png", "\u{10000}", "\u{e000}"]);
    }

    #[test]
    fn a_part_index_gives_every_problem_at_once() {
        let entry = |region: &str, level: u8| {
            format!(r#"{{"region":{region},"level":{level},"size":1,"hash":"{HASH}"}}"#)
        };
        let bytes = format!(
            r#"{{"parts":[{},{},{}]}}"#,
            entry("[1,0,0]", 1),
            entry("[0,0,0]", 0),
            entry("[0,0,1]", 2)
        );
        let problems = RegionIndex::parse(bytes.as_bytes()).unwrap_err();
        assert_eq!(
            problems,
            [
                PartIndexProblem::Entry {
                    place: 0,
                    problem: IndexEntryProblem::Misaligned {
                        position: IVec3::X,
                        level: 1
                    }
                },
                PartIndexProblem::Entry {
                    place: 2,
                    problem: IndexEntryProblem::Misaligned {
                        position: IVec3::Z,
                        level: 2
                    }
                },
            ]
        );
    }
}

mod edits {
    use super::*;

    fn table() -> MaterialTable {
        let mut table = MaterialTable::default();
        table.insert(MaterialEntry::new(0, "stone")).unwrap();
        table.insert(MaterialEntry::new(1, "grass")).unwrap();
        table
    }

    #[test]
    fn a_material_table_refuses_a_name_or_id_another_material_has() {
        let mut table = table();
        assert_eq!(
            table.rename(1, "stone"),
            Err(EditRefusal::MaterialNameTaken("stone".into()))
        );
        assert_eq!(
            table.insert(MaterialEntry::new(0, "dirt")),
            Err(EditRefusal::MaterialIdTaken(0))
        );
        assert_eq!(
            table.insert(MaterialEntry::new(2, "grass")),
            Err(EditRefusal::MaterialNameTaken("grass".into()))
        );
        assert_eq!(table.rename(9, "x"), Err(EditRefusal::NoMaterial(9)));
        assert_eq!(table.rename(1, "turf"), Ok("grass".into()));
        assert_eq!(table.rename(1, "turf"), Ok("turf".into()));
        assert!(MaterialTable::parse(&table.to_bytes()).is_ok());
    }

    #[test]
    fn only_namespaced_fields_are_set_or_removed() {
        let mut table = table();
        let stone = table.entry_mut(0).unwrap();
        assert_eq!(
            stone.set_field("emission", json!(3)),
            Err(EditRefusal::NotNamespaced("emission".into()))
        );
        assert_eq!(stone.set_field("mygame:hard", json!(true)), Ok(None));
        assert_eq!(
            stone.remove_field("name"),
            Err(EditRefusal::NotNamespaced("name".into()))
        );
        let back = MaterialTable::parse(&table.to_bytes()).unwrap();
        assert_eq!(back.entry(0).unwrap().other_fields()["mygame:hard"], true);
    }

    #[test]
    fn a_property_set_is_written_as_the_number_given() {
        let mut table = table();
        let stone = table.entry_mut(0).unwrap();
        stone.set_emission(Some(4.5)).unwrap();
        stone.set_light_color(Some([1.0, 0.5, 0.25])).unwrap();
        assert_eq!(
            stone.set_emission(Some(f64::NAN)),
            Err(EditRefusal::NotFinite("emission"))
        );
        let back = MaterialTable::parse(&table.to_bytes()).unwrap();
        let stone = back.entry(0).unwrap();
        assert_eq!(stone.emission(), Some(4.5));
        assert_eq!(stone.light_color(), Some([1.0, 0.5, 0.25]));
        assert_eq!(back.readings(), []);
    }

    #[test]
    fn a_marker_refuses_a_location_a_reader_would_skip_it_for() {
        let id = Uuid::parse_str("7c9e6679-7425-40de-944b-e07fc1f90ae7").unwrap();
        let empty =
            bvw_world_file::markers::VoxelRange::new(IVec3::ONE, IVec3::new(2, 1, 2));
        assert_eq!(
            MarkerRecord::new(id, "spawn", MarkerLocation::Range(empty)),
            Err(EditRefusal::EmptyRange {
                min: IVec3::ONE,
                max: IVec3::new(2, 1, 2)
            })
        );
        assert_eq!(
            MarkerRecord::new(id, "spawn", MarkerLocation::Unknown),
            Err(EditRefusal::UnknownLocation)
        );
        let mut marker =
            MarkerRecord::new(id, "spawn", MarkerLocation::Voxel(IVec3::ZERO)).unwrap();
        assert_eq!(
            marker.set_location(MarkerLocation::Point(DVec3::INFINITY)),
            Err(EditRefusal::NotFinite("point"))
        );
        let mut part = MarkersPart::default();
        part.insert(marker.clone()).unwrap();
        assert_eq!(part.insert(marker), Err(EditRefusal::MarkerIdTaken(id)));
        let back = MarkersPart::parse(&part.to_bytes()).unwrap();
        assert_eq!(back, part);
        assert_eq!(back.problems().count(), 0);
    }

    #[test]
    fn a_region_index_refuses_a_key_a_reader_would_refuse() {
        let mut index = RegionIndex::default();
        assert_eq!(
            index.insert(region(1, 0, 0, 1), some_object(0)),
            Err(EditRefusal::Misaligned {
                position: IVec3::X,
                level: 1
            })
        );
        assert_eq!(
            index.insert(region(0, 0, 0, 31), some_object(0)),
            Err(EditRefusal::Level(31))
        );
        let mut names = NameIndex::default();
        assert!(matches!(
            names.insert("../a.png", some_object(0)),
            Err(EditRefusal::InvalidName { .. })
        ));
    }

    #[test]
    fn a_columns_index_refuses_a_key_a_reader_would_refuse_and_gives_back_its_old_bytes()
    {
        let mut index = ColumnsIndex::default();
        assert_eq!(
            index.insert(columns(-4, 2, 2), some_object(0)),
            Err(EditRefusal::MisalignedColumns {
                position: IVec2::new(-4, 2),
                level: 2
            })
        );
        assert_eq!(
            index.insert(columns(0, 0, 31), some_object(0)),
            Err(EditRefusal::Level(31))
        );
        assert!(index.is_empty());
        for x in [-1, 0, 1] {
            assert_eq!(index.insert(columns(x, 0, 0), some_object(0)), Ok(None));
        }
        let before = index.to_bytes();
        assert_eq!(
            index.insert(columns(0, 0, 0), some_object(1)),
            Ok(Some(some_object(0)))
        );
        assert_eq!(index.get(&columns(0, 0, 0)), Some(some_object(1)));
        assert_eq!(index.remove(&columns(0, 0, 0)), Some(some_object(1)));
        assert_eq!(index.remove(&columns(0, 0, 0)), None);
        assert_eq!(index.len(), 2);
        index.insert(columns(0, 0, 0), some_object(0)).unwrap();
        assert_eq!(index.to_bytes(), before);
    }

    /// A manifest with a material table and a region-keyed voxels section.
    fn manifest() -> Manifest {
        let mut manifest = Manifest::new(128).unwrap();
        manifest
            .push_section(SectionEntry::new(
                1,
                "bvw:materials",
                "application/json",
                "none",
                true,
                SectionContent::Unkeyed(object(HASH, 9)),
            ))
            .unwrap();
        manifest.push_section(voxels(2)).unwrap();
        manifest
    }

    fn voxels(id: u64) -> SectionEntry {
        SectionEntry::new(
            id,
            "bvw:voxels",
            "bvw:paletted",
            "deflate",
            true,
            SectionContent::Keyed {
                keys: "region".into(),
                layout: "flat".into(),
                index: object(HASH, 9),
            },
        )
    }

    #[test]
    fn a_manifest_refuses_an_edit_a_reader_would_refuse_it_for() {
        let mut manifest = manifest();
        assert_eq!(
            manifest.push_section(voxels(3)),
            Err(EditRefusal::Refused(vec![RefusalReason::TwoVoxelSources {
                grid: None,
                sections: vec![2, 3]
            }]))
        );
        assert_eq!(
            manifest.remove_section(1),
            Err(EditRefusal::Refused(vec![
                RefusalReason::VoxelsWithoutMaterials
            ]))
        );
        assert_eq!(
            manifest.push_section(voxels(1)),
            Err(EditRefusal::SectionIdTaken(1))
        );
        assert_eq!(Manifest::new(48), Err(EditRefusal::RegionEdge(48)));
        assert_eq!(manifest.sections().len(), 2);

        let back = Manifest::parse(&manifest.to_bytes("test")).unwrap();
        assert_eq!(back.refusals(), []);
        assert_eq!(back.sections(), manifest.sections());
    }

    /// A `bvw:terrain` entry of `id`, as every writer writes one.
    fn terrain(id: u64) -> SectionEntry {
        let mut entry = SectionEntry::new(
            id,
            "bvw:terrain",
            "application/json",
            "none",
            true,
            SectionContent::Unkeyed(object(HASH, 9)),
        );
        let attributes = json!({ "algorithm_version": 0 });
        entry.set_attributes(attributes.as_object().unwrap().clone());
        entry
    }

    #[test]
    fn a_manifest_refuses_a_second_source_material_table_before_writing() {
        let mut file = manifest();
        let table = |id| {
            SectionEntry::new(
                id,
                "bvw:materials",
                "application/json",
                "none",
                false,
                SectionContent::Unkeyed(some_object(1)),
            )
        };
        assert!(file.push_section(table(3)).is_err());
        assert!(file.replace_section(table(2)).is_err());
        assert_eq!(file, manifest());
    }

    #[test]
    fn manifest_edits_bound_section_and_source_ids_and_object_sizes() {
        let largest = (1_u64 << 53) - 1;
        let mut file = Manifest::new(32).unwrap();
        let entry = |id, size| {
            SectionEntry::new(
                id,
                "game:items",
                "application/json",
                "none",
                false,
                SectionContent::Unkeyed(object(HASH, size)),
            )
        };
        file.push_section(entry(largest, largest)).unwrap();
        let before = file.clone();
        assert!(file.push_section(entry(largest + 1, 0)).is_err());
        assert!(file.replace_section(entry(largest, largest + 1)).is_err());
        let mut derived = entry(1, 0);
        derived.set_sources(vec![SectionSource::new(largest + 1, some_object(0).hash)]);
        assert!(file.push_section(derived).is_err());
        assert_eq!(file, before);
        let back = Manifest::parse(&file.to_bytes("test")).unwrap();
        assert_eq!(back.sections(), file.sections());
    }

    #[test]
    fn part_indexes_refuse_sizes_at_two_to_the_53() {
        let large = object(HASH, 1 << 53);
        let mut names = NameIndex::default();
        let mut regions = RegionIndex::default();
        let mut planes = ColumnsIndex::default();
        assert!(names.insert("stone.png", large).is_err());
        assert!(regions.insert(region(0, 0, 0, 0), large).is_err());
        assert!(planes.insert(columns(0, 0, 0), large).is_err());
        let index = json!({ "parts": [{
            "name": "stone.png", "hash": HASH, "size": large.size
        }]});
        assert!(NameIndex::parse(index.to_string().as_bytes()).is_err());
    }

    #[test]
    fn a_manifest_refuses_a_second_terrain_and_a_terrain_left_without_a_material_table() {
        let mut manifest = manifest();
        manifest.push_section(terrain(3)).unwrap();
        let two = |sections| {
            EditRefusal::Refused(vec![RefusalReason::TwoTerrainSections { sections }])
        };
        assert_eq!(manifest.push_section(terrain(4)), Err(two(vec![3, 4])));
        assert_eq!(
            manifest.replace_section(terrain(2)).err(),
            Some(two(vec![2, 3]))
        );
        manifest.remove_section(2).unwrap();
        assert_eq!(
            manifest.remove_section(1),
            Err(EditRefusal::Refused(vec![
                RefusalReason::TerrainWithoutMaterials
            ]))
        );
        assert_eq!(manifest.sections().len(), 2);
    }

    #[test]
    fn an_edited_entry_has_the_section_hash_a_reader_finds_and_derived_sections_follow_it()
     {
        let mut manifest = manifest();
        let mut hints = SectionEntry::new(
            3,
            "bvw:fill-hints",
            "bvw:hint-table",
            "deflate",
            false,
            SectionContent::Unkeyed(object(HASH, 9)),
        );
        let source = manifest.section(2).unwrap().hash();
        hints.set_sources(vec![SectionSource::new(2, source)]);
        manifest.push_section(hints).unwrap();
        assert!(manifest.section(3).unwrap().derivation().unwrap().fresh);

        let mut voxels = manifest.section(2).unwrap().clone();
        voxels.set_content(SectionContent::Keyed {
            keys: "region".into(),
            layout: "flat".into(),
            index: some_object(7),
        });
        assert_ne!(voxels.hash(), source);
        manifest.replace_section(voxels).unwrap();
        assert!(!manifest.section(3).unwrap().derivation().unwrap().fresh);

        let back = Manifest::parse(&manifest.to_bytes("test")).unwrap();
        assert_eq!(back.sections(), manifest.sections());
    }
}

mod with_serde {
    use super::*;

    #[test]
    fn a_hash_parses_and_serialises_as_64_lowercase_hex_digits() {
        let hash: ObjectHash = HASH.parse().unwrap();
        assert_eq!(hash.to_string(), HASH);
        assert_eq!(serde_json::to_value(hash).unwrap(), json!(HASH));
        assert_eq!(
            serde_json::from_value::<ObjectHash>(json!(HASH)).unwrap(),
            hash
        );
        let upper = HASH.to_uppercase();
        assert!(upper.parse::<ObjectHash>().is_err());
        assert!(serde_json::from_value::<ObjectHash>(json!(upper)).is_err());
        assert!("dcb2".parse::<ObjectHash>().is_err());
    }

    #[test]
    fn a_material_entry_reads_its_namespaced_fields_as_any_type() {
        let table = MaterialTable::parse(
            br#"{ "materials": [
                  { "id": 7, "name": "lamp", "mygame:flicker": true, "texture": "t" }
                ] }"#,
        )
        .unwrap();
        let lamp = table.entry(7).unwrap();
        assert!(lamp.field::<bool>("mygame:flicker").unwrap().unwrap());
        assert!(lamp.field::<u32>("mygame:flicker").unwrap().is_err());
        assert!(lamp.field::<bool>("mygame:absent").is_none());
        // A field that isn't namespaced doesn't belong to the game.
        assert!(lamp.field::<String>("texture").is_none());
    }
}

#[test]
fn an_explicit_empty_sources_list_keeps_a_section_optional() {
    let bytes = json!({
        "format_version": 1, "hash_algorithm": "blake3", "region_edge": 64,
        "sections": [{
            "id": 1, "kind": "bvw:markers", "encoding": "application/json",
            "compression": "none", "required": true, "sources": [],
            "part": { "hash": HASH, "size": 9 }
        }]
    });
    let manifest = Manifest::parse(&serde_json::to_vec(&bytes).unwrap()).unwrap();
    let section = &manifest.sections()[0];
    assert!(section.is_derived());
    assert!(!section.is_required());
}

#[test]
fn a_manifest_at_format_version_zero_is_refused() {
    let bytes = json!({
        "format_version": 0, "hash_algorithm": "blake3", "region_edge": 64,
        "sections": []
    });
    assert!(Manifest::parse(&serde_json::to_vec(&bytes).unwrap()).is_err());
}

#[test]
fn moving_a_point_to_a_voxel_removes_its_rotation() {
    let mut marker =
        MarkerRecord::new(Uuid::nil(), "chest", MarkerLocation::Point(DVec3::ZERO))
            .unwrap();
    marker.set_rotation(Some(glam::DQuat::IDENTITY)).unwrap();
    assert_eq!(
        marker.set_rotation(Some(glam::DQuat::from_xyzw(0., 0., 0., 2.))),
        Err(EditRefusal::NonUnitRotation)
    );
    assert_eq!(marker.rotation(), Some(glam::DQuat::IDENTITY));
    marker
        .set_location(MarkerLocation::Voxel(IVec3::ZERO))
        .unwrap();
    assert!(!marker.to_json().contains_key("rotation"));
    assert_eq!(
        marker.set_rotation(Some(glam::DQuat::IDENTITY)),
        Err(EditRefusal::RotationWithoutPoint)
    );
}
