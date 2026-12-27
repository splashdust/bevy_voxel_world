//! Tests of the format layer
//!
//! This module holds the golden-bytes tests, written by hand from the pages
//! in `docs/world-file-format/` rather than from the encoders, so that the
//! encoders and the reader can't agree on a wrong layout. It also reads every
//! committed fixture, and what the builder builds from its content, and
//! checks both against that content.

use glam::{DQuat, DVec3, IVec2, IVec3, UVec2, UVec3};
use serde_json::{Value, json};
use uuid::Uuid;

use super::builder::{self, MarkersParts, OwnedParts, WrittenFiles};
use super::coarse::{CoarseIndex, MissingCopies};
use super::derived::{Derivation, DerivedRole};
use super::field::{BadField, Expected, JsonError};
use super::fixtures::{FIXTURES, fixture_dir, read_fixture};
use super::hint_table::{ChunkHint, HintTable, HintTableError};
use super::manifest::{
    Manifest, ManifestProblem, SectionContent, SectionEntryProblem, SectionName,
};
use super::markers::{
    self, MalformedMarker, MarkerFault, MarkerLocation, MarkerName, MarkerProblem,
    MarkersPartError, VoxelRange,
};
use super::materials::{MaterialEntryProblem, MaterialName, MaterialTableProblem};
use super::paletted::{
    ChunkFault, EditableRegion, PaletteEntry, PalettedError, PalettedRegion,
};
use super::part_index::{
    ColumnsIndex, ColumnsKey, IndexEntryProblem, NameFault, NameIndex, PartIndexProblem,
    RegionIndex, RegionKey,
};
use super::precomputed_terrain::column_planes::{BuiltInPlane, PlaneName};
use super::refusal::{RefusalReason, SectionBlocker};
use super::{
    Compression, ObjectHash, ObjectMismatch, ObjectRef, materials, section_hash,
};

/// Encodes a palette varint by hand: 7 bits to a byte, low group first.
fn varint(mut value: u64) -> Vec<u8> {
    let mut bytes = Vec::new();
    loop {
        let low = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            bytes.push(low);
            return bytes;
        }
        bytes.push(low | 0x80);
    }
}

/// Returns the part of the worked example of the page: a region of edge 64
/// holding a chunk of stone under air, one of brass, five of air and one
/// unset.
fn worked_example() -> Vec<u8> {
    let mut part = Vec::new();
    for offset in [
        0x20u32, 0x1023, 0x1026, 0x1026, 0x1026, 0x1026, 0x1026, 0x1028,
    ] {
        part.extend(offset.to_le_bytes());
    }
    part.extend([0x02, 0x02, 0x01]);
    for _ in 0..32 {
        part.extend([0x00; 64]);
        part.extend([0xff; 64]);
    }
    part.extend([0x01, 0xae, 0x02]);
    part.extend([0x01, 0x01]);
    part.extend([0x01, 0x00]);
    part
}

const STONE: PaletteEntry = PaletteEntry::Material(0);
const BRASS: PaletteEntry = PaletteEntry::Material(300);

#[test]
fn the_worked_example_of_the_paletted_page_has_its_hash_and_reads_its_voxels() {
    let part = worked_example();
    assert_eq!(part.len(), 4138);
    assert_eq!(
        ObjectHash::of(&part).to_string(),
        "dcb241cc4d76d7b1b33a6dae3f1ae8e5fcddddf2664271abcdb156364ebd5df7"
    );

    let region = PalettedRegion::decode(part, 2, |id| id == 0 || id == 300).unwrap();
    assert_eq!(region.entry_at(UVec3::new(40, 3, 5)), BRASS);
    assert_eq!(region.entry_at(UVec3::new(7, 20, 2)), PaletteEntry::Air);
    assert_eq!(region.entry_at(UVec3::new(7, 15, 2)), STONE);
    assert_eq!(region.entry_at(UVec3::new(0, 40, 0)), PaletteEntry::Air);
    assert_eq!(region.entry_at(UVec3::new(63, 63, 63)), PaletteEntry::Unset);
}

/// Returns a region of edge 64 with a uniform chunk, a 1-bit chunk and a
/// 16-bit chunk, built by hand from the page, and the entry each of its
/// samples should read as.
///
/// - Chunk 0, at `(0, 0, 0)`, is all material 7: `01 09`.
/// - Chunk 1, at `(1, 0, 0)`, is unset where x is below 16 and air from
///   there: `02 00 01`, then 4096 bytes of `00 00 ff ff` rows.
/// - Chunk 2, at `(0, 1, 0)`, holds materials 0 to 299, sample `i` being
///   material `i mod 300`: `ac 02`, 300 entries, then little-endian `u16`s.
/// - Chunks 3 to 7 are all unset, and share one record, `01 00`.
fn three_widths() -> (Vec<u8>, impl Fn(UVec3) -> PaletteEntry) {
    let uniform = vec![0x01, 0x09];

    let mut one_bit = vec![0x02, 0x00, 0x01];
    for _ in 0..1024 {
        one_bit.extend([0x00, 0x00, 0xff, 0xff]);
    }

    let mut sixteen_bit = varint(300);
    assert_eq!(sixteen_bit, [0xac, 0x02]);
    for id in 0..300 {
        sixteen_bit.extend(varint(id + 2));
    }
    for sample in 0..32768u32 {
        sixteen_bit.extend(((sample % 300) as u16).to_le_bytes());
    }

    let unset = vec![0x01, 0x00];

    let at_uniform = 32;
    let at_one_bit = at_uniform + uniform.len();
    let at_sixteen_bit = at_one_bit + one_bit.len();
    let at_unset = at_sixteen_bit + sixteen_bit.len();
    assert_eq!((at_one_bit, at_sixteen_bit, at_unset), (34, 4133, 70145));

    let mut part = Vec::new();
    for offset in [at_uniform, at_one_bit, at_sixteen_bit] {
        part.extend((offset as u32).to_le_bytes());
    }
    for _ in 3..8 {
        part.extend((at_unset as u32).to_le_bytes());
    }
    for record in [uniform, one_bit, sixteen_bit, unset] {
        part.extend(record);
    }
    assert_eq!(part.len(), 70147);

    let expected = |sample: UVec3| {
        let local = sample % 32;
        match (sample / 32).to_array() {
            [0, 0, 0] => PaletteEntry::Material(7),
            [1, 0, 0] if local.x < 16 => PaletteEntry::Unset,
            [1, 0, 0] => PaletteEntry::Air,
            [0, 1, 0] => {
                PaletteEntry::Material((local.x + 32 * local.y + 1024 * local.z) % 300)
            }
            _ => PaletteEntry::Unset,
        }
    };
    (part, expected)
}

/// Returns every sample position of a region of edge 64.
fn samples_of_edge_64() -> impl Iterator<Item = UVec3> {
    (0..64u32).flat_map(|z| {
        (0..64u32).flat_map(move |y| (0..64u32).map(move |x| UVec3::new(x, y, z)))
    })
}

#[test]
fn a_region_of_a_uniform_a_1_bit_and_a_16_bit_chunk_reads_every_sample() {
    let (part, expected) = three_widths();
    let region = PalettedRegion::decode(part, 2, |id| id < 300 || id == 7).unwrap();
    for sample in samples_of_edge_64() {
        assert_eq!(region.entry_at(sample), expected(sample), "sample {sample}");
    }
}

#[test]
fn chunks_whose_offsets_point_at_one_record_share_its_palette() {
    let (part, _) = three_widths();
    let region = PalettedRegion::decode(part, 2, |_| true).unwrap();
    let records: Vec<_> = (3..8)
        .map(|chunk| region.record_of(UVec3::new(chunk % 2, chunk / 2 % 2, chunk / 4)))
        .collect();
    assert!(records.iter().all(|&record| record == records[0]));
}

#[test]
fn the_encoder_writes_the_hand_built_region_byte_for_byte() {
    let (part, expected) = three_widths();
    let mut region = EditableRegion::empty(2);
    for sample in samples_of_edge_64() {
        region.set(sample, expected(sample));
    }
    assert!(
        region.encode() == part,
        "the encoded region differs from the hand-built one"
    );
}

/// Decodes the hand-built region with `edit` applied to its bytes.
fn decode_edited(
    edit: impl FnOnce(&mut Vec<u8>),
) -> Result<PalettedRegion, PalettedError> {
    let (mut part, _) = three_widths();
    edit(&mut part);
    PalettedRegion::decode(part, 2, |id| id < 300 || id == 7)
}

#[test]
fn a_paletted_part_fails_for_each_reason_its_page_gives_naming_the_chunk() {
    type Edit = Box<dyn FnOnce(&mut Vec<u8>)>;
    let chunk = |x, y, fault| PalettedError::Chunk {
        chunk: UVec3::new(x, y, 0),
        fault,
    };
    let cases: [(&str, Edit, PalettedError); 6] = [
        (
            "an offset table past the end",
            Box::new(|part| part.truncate(20)),
            PalettedError::OffsetTablePastEnd {
                table: 32,
                part: 20,
            },
        ),
        (
            "an offset past the end",
            Box::new(|part| part[0..4].copy_from_slice(&80_000u32.to_le_bytes())),
            chunk(
                0,
                0,
                ChunkFault::PastEnd {
                    offset: 80_000,
                    part: 70_147,
                },
            ),
        ),
        (
            "a record past the end",
            Box::new(|part| part.truncate(70_000)),
            chunk(
                0,
                1,
                ChunkFault::PastEnd {
                    offset: 4133,
                    part: 70_000,
                },
            ),
        ),
        (
            "a palette length of 0",
            Box::new(|part| part[32] = 0x00),
            chunk(0, 0, ChunkFault::PaletteLength(0)),
        ),
        (
            "a palette entry past a u32",
            Box::new(|part| {
                // A uniform record whose one entry is 2^35 + 2.
                part.splice(33..34, [0x82, 0x80, 0x80, 0x80, 0x80, 0x01]);
            }),
            chunk(0, 0, ChunkFault::PaletteValue((1 << 35) + 2)),
        ),
        (
            "an index past the palette",
            Box::new(|part| {
                // The last 16-bit index of chunk 2 becomes 300.
                let last = 70_145 - 2;
                part[last..last + 2].copy_from_slice(&300u16.to_le_bytes());
            }),
            chunk(
                0,
                1,
                ChunkFault::IndexPastPalette {
                    sample: UVec3::splat(31),
                    index: 300,
                    palette: 300,
                },
            ),
        ),
    ];
    for (reason, edit, error) in cases {
        assert_eq!(decode_edited(edit).err(), Some(error), "{reason}");
    }

    let (part, _) = three_widths();
    let without_material_7 = |id| id < 300 && id != 7;
    assert_eq!(
        PalettedRegion::decode(part, 2, without_material_7).err(),
        Some(chunk(0, 0, ChunkFault::UnknownMaterial(7))),
    );
}

#[test]
fn bytes_no_offset_reaches_are_ignored() {
    let region = decode_edited(|part| part.extend([0xff; 10])).unwrap();
    assert_eq!(region.entry_at(UVec3::new(50, 0, 0)), PaletteEntry::Air);
}

/// Builds a region of edge 32 holding one chunk, by hand: its offset table,
/// then a record whose palette is the entries of values `0` to `length - 1`,
/// then `index_bytes`.
fn one_chunk_region(length: u64, index_bytes: Vec<u8>) -> Vec<u8> {
    let mut part = 4u32.to_le_bytes().to_vec();
    part.extend(varint(length));
    for value in 0..length {
        part.extend(varint(value));
    }
    part.extend(index_bytes);
    part
}

/// Returns the entry of palette value `value`, as `one_chunk_region` writes
/// it.
fn entry_of(value: u64) -> PaletteEntry {
    PaletteEntry::from_value(value).unwrap()
}

/// Returns every sample position of a chunk, in sample order.
fn samples_of_a_chunk() -> impl Iterator<Item = (usize, UVec3)> {
    (0..32768u32).map(|i| (i as usize, UVec3::new(i % 32, i / 32 % 32, i / 1024)))
}

#[test]
fn a_2_bit_chunk_reads_the_indices_its_page_packs_into_0x93() {
    let region =
        PalettedRegion::decode(one_chunk_region(4, vec![0x93; 8192]), 1, |_| true)
            .unwrap();
    for (i, sample) in samples_of_a_chunk() {
        assert_eq!(
            region.entry_at(sample),
            entry_of([3, 0, 1, 2][i % 4]),
            "sample {i}"
        );
    }
}

#[test]
fn a_4_bit_chunk_reads_the_indices_its_page_packs_into_0xa5() {
    let region =
        PalettedRegion::decode(one_chunk_region(11, vec![0xa5; 16384]), 1, |_| true)
            .unwrap();
    for (i, sample) in samples_of_a_chunk() {
        assert_eq!(
            region.entry_at(sample),
            entry_of([5, 10][i % 2]),
            "sample {i}"
        );
    }
}

#[test]
fn an_8_bit_chunk_reads_one_index_a_byte() {
    let indices = (0..32768u32).map(|i| (i % 200) as u8).collect();
    let region =
        PalettedRegion::decode(one_chunk_region(200, indices), 1, |_| true).unwrap();
    for (i, sample) in samples_of_a_chunk() {
        assert_eq!(
            region.entry_at(sample),
            entry_of(i as u64 % 200),
            "sample {i}"
        );
    }
}

#[test]
fn an_index_past_a_palette_of_8_fails_although_8_is_a_power_of_two() {
    // At 4 bits, `0x80` packs the indices 0 and 8, and a palette of 8 ends at 7.
    let mut indices = vec![0x10; 16384];
    assert!(
        PalettedRegion::decode(one_chunk_region(8, indices.clone()), 1, |_| true).is_ok()
    );
    indices[16383] = 0x80;
    assert!(PalettedRegion::decode(one_chunk_region(8, indices), 1, |_| true).is_err());
}

#[test]
fn a_manifest_keeps_its_namespaced_fields_and_reads_its_sections() {
    let manifest = Manifest::parse(
        br#"{ "format_version": 1, "hash_algorithm": "blake3", "region_edge": 64,
              "mygame:title": "The Keep", "comment": "ignored",
              "sections": [
                { "id": 2, "kind": "bvw:voxels", "encoding": "bvw:paletted",
                  "compression": "deflate", "required": true, "keys": "region",
                  "index": { "layout": "flat", "size": 126,
                    "hash": "2ed962a5ec28c48ada784a75ebb4118f72d52691f440b2ab8771aad38fdaf460" },
                  "mygame:note": "hand-built" }
              ] }"#,
    )
    .unwrap();
    assert_eq!(manifest.region_edge(), 64);
    assert_eq!(manifest.writer(), None);
    assert_eq!(
        manifest.namespaced_fields().keys().collect::<Vec<_>>(),
        ["mygame:title"]
    );
    assert_eq!(
        manifest.other_fields().keys().collect::<Vec<_>>(),
        ["comment", "mygame:title"],
        "unknown fields are kept beside namespaced ones"
    );
    let [section] = manifest.sections() else {
        panic!("one section");
    };
    assert_eq!((section.id(), section.kind()), (2, "bvw:voxels"));
    assert_eq!(section.compression(), "deflate");
    assert!(section.on_world_grid());
    assert_eq!(
        section.namespaced_fields().keys().collect::<Vec<_>>(),
        ["mygame:note"]
    );
    let SectionContent::Keyed {
        keys,
        layout,
        index,
    } = section.content()
    else {
        panic!("a keyed section");
    };
    assert_eq!(
        (keys.as_str(), layout.as_str(), index.size),
        ("region", "flat", 126)
    );
}

#[test]
fn a_manifest_without_a_skeleton_field_or_of_a_newer_format_is_refused() {
    let newer = br#"{ "format_version": 2, "hash_algorithm": "blake3", "region_edge": 128, "sections": [] }"#;
    assert_eq!(
        Manifest::parse(newer).unwrap_err().reasons,
        [RefusalReason::NewerFormat { needs: 2, reads: 1 }]
    );
    for manifest in [
        &br#"{ "hash_algorithm": "blake3", "region_edge": 128, "sections": [] }"#[..],
        br#"{ "format_version": 1, "region_edge": 128, "sections": [] }"#,
        br#"{ "format_version": 1, "hash_algorithm": "blake3", "region_edge": 100, "sections": [] }"#,
        br#"{ "format_version": 1, "hash_algorithm": "blake3", "region_edge": 128 }"#,
        br#"{ "format_version": 1, "hash_algorithm": "blake3", "region_edge": 128, "sections": [ "#,
    ] {
        assert!(Manifest::parse(manifest).is_err());
    }
}

#[test]
fn each_repeated_section_id_is_reported_once_even_when_the_kinds_differ() {
    let manifest = manifest_of(&[
        &materials_entry(),
        &terrain_entry(1, &[]),
        &materials_entry(),
    ]);
    let refusal = Manifest::parse(manifest.as_bytes()).unwrap_err();
    assert_eq!(
        refusal.reasons,
        [RefusalReason::MalformedManifest(
            ManifestProblem::SectionIdTwice(1)
        )]
    );
}

#[test]
fn the_paletted_decompression_limit_saturates_at_the_target_word_size() {
    for edge in [32, 128, 1024, 2048, 16384, 1 << 31] {
        let chunks = u128::from(edge / 32).pow(3);
        let bytes = chunks * (4 + 3 + 32768 * (5 + 2));
        assert_eq!(
            super::paletted::longest_region_part(edge),
            usize::try_from(bytes).unwrap_or(usize::MAX),
            "region edge {edge}"
        );
    }
}

#[test]
fn only_paletted_voxels_need_a_region_edge_that_can_address_every_chunk() {
    let read = |edge: u32, required: &str| {
        let manifest = format!(
            r#"{{ "format_version": 1, "hash_algorithm": "blake3", "region_edge": {edge},
                  "sections": [{}, {}] }}"#,
            materials_entry(),
            voxels_entry(2, &[("required", required)]),
        );
        Manifest::parse(manifest.as_bytes()).unwrap()
    };
    assert!(read(16384, "true").voxel_section().is_some());
    for edge in [32768, 1 << 31] {
        let mut empty = Manifest::new(edge).unwrap();
        let parsed = Manifest::parse(&empty.to_bytes("test")).unwrap();
        assert_eq!(parsed.region_edge(), edge);
        assert!(parsed.refusals().is_empty());

        let required = read(edge, "true");
        let reason = RefusalReason::RegionEdgeTooWide {
            edge,
            widest: 16384,
        };
        assert_eq!(required.refusals(), std::slice::from_ref(&reason));
        assert!(required.voxel_section().is_none());
        empty
            .push_section(required.section(1).unwrap().clone())
            .unwrap();
        assert_eq!(
            empty.push_section(required.section(2).unwrap().clone()),
            Err(super::edit::EditRefusal::Refused(vec![reason]))
        );

        let optional = read(edge, "false");
        assert!(optional.refusals().is_empty());
        assert!(optional.voxel_section().is_none());
    }
}

#[test]
fn hashes_are_read_only_as_lowercase_hex() {
    let hex = "dcb241cc4d76d7b1b33a6dae3f1ae8e5fcddddf2664271abcdb156364ebd5df7";
    assert_eq!(ObjectHash::parse(hex).unwrap().to_string(), hex);
    assert_eq!(ObjectHash::parse(&hex.to_uppercase()), None);
    assert_eq!(ObjectHash::parse(&hex[1..]), None);
}

#[test]
fn an_object_is_checked_against_its_size_and_hash() {
    let bytes = b"{\"materials\":[{\"id\":0,\"name\":\"stone\"},{\"id\":300,\"name\":\"brass\"}]}";
    let object = ObjectRef {
        hash: ObjectHash::parse(
            "595a5448919c4e9e7f0d2a9aa3c8bace90bf3b6df0e41f2796606c01f75a05e0",
        )
        .unwrap(),
        size: 65,
    };
    assert_eq!(object.verify(bytes), Ok(()));
    assert_eq!(
        object.verify(&bytes[1..]),
        Err(ObjectMismatch::Size {
            listed: 65,
            found: 64
        })
    );
    let mut flipped = bytes.to_vec();
    flipped[10] ^= 1;
    assert_eq!(
        object.verify(&flipped),
        Err(ObjectMismatch::Hash {
            listed: object.hash,
            found: ObjectHash::of(&flipped)
        })
    );
}

#[test]
fn a_material_table_reads_ids_names_and_namespaced_fields() {
    let table = materials::parse(
        br#"{ "materials": [ { "id": 0, "name": "stone" },
              { "id": 7, "name": "lamp", "emission": 12, "mygame:flicker": true } ] }"#,
    )
    .unwrap();
    assert_eq!(
        table
            .entries()
            .iter()
            .map(|entry| (entry.id(), entry.name()))
            .collect::<Vec<_>>(),
        [(0, "stone"), (7, "lamp")]
    );
    assert_eq!(
        table.entries()[1]
            .namespaced_fields()
            .keys()
            .collect::<Vec<_>>(),
        ["mygame:flicker"]
    );
    for malformed in [
        &br#"{ "materials": [ { "id": 0, "name": "a" }, { "id": 0, "name": "b" } ] }"#[..],
        br#"{ "materials": [ { "id": 0, "name": "a" }, { "id": 1, "name": "a" } ] }"#,
        br#"{ "materials": [ { "name": "a" } ] }"#,
        br#"{ "materials": [ { "id": 0, "name": 5 } ] }"#,
    ] {
        assert!(materials::parse(malformed).is_err());
    }
}

#[test]
fn a_region_index_is_malformed_for_a_repeated_key_or_a_misaligned_region() {
    let entry = |region: &str, level: u8| {
        format!(
            "{{\"region\":{region},\"level\":{level},\"size\":1,\
             \"hash\":\"dcb241cc4d76d7b1b33a6dae3f1ae8e5fcddddf2664271abcdb156364ebd5df7\"}}"
        )
    };
    let index = |entries: &[String]| format!("{{\"parts\":[{}]}}", entries.join(","));
    let read = RegionIndex::parse(
        index(&[entry("[0,0,0]", 0), entry("[-2,0,4]", 1)]).as_bytes(),
    )
    .unwrap();
    assert_eq!(read.len(), 2);
    assert!(read.contains(&RegionKey {
        position: IVec3::new(-2, 0, 4),
        level: 1
    }));
    let in_entry = |place, problem| PartIndexProblem::Entry { place, problem };
    let field = |field, expected, found: Option<serde_json::Value>| {
        IndexEntryProblem::Field(BadField::new(field, expected, found.as_ref()))
    };
    for (malformed, problem) in [
        (
            index(&[
                entry("[0,0,0]", 0),
                entry("[0,0,0]", 0),
                entry("[0,0,0]", 0),
            ]),
            PartIndexProblem::RegionTwice(RegionKey {
                position: IVec3::ZERO,
                level: 0,
            }),
        ),
        (
            index(&[entry("[0,0,0]", 0), entry("[1,0,0]", 1)]),
            in_entry(
                1,
                IndexEntryProblem::Misaligned {
                    position: IVec3::X,
                    level: 1,
                },
            ),
        ),
        (
            index(&["{\"name\":\"a.png\",\"hash\":\"x\",\"size\":1}".into()]),
            in_entry(0, IndexEntryProblem::NameInRegionIndex),
        ),
        (
            index(&[entry("[0,0]", 0)]),
            in_entry(
                0,
                field("region", Expected::ThreeIntegers, Some(json!([0, 0]))),
            ),
        ),
        (
            index(&[entry("[0,0,0]", 31)]),
            in_entry(0, field("level", Expected::Level, Some(json!(31)))),
        ),
        (
            index(&["{\"region\":[0,0,0],\"level\":0,\"hash\":\"x\",\"size\":1}".into()]),
            in_entry(0, field("hash", Expected::Hash, Some(json!("x")))),
        ),
        (
            index(&["3".into()]),
            in_entry(0, IndexEntryProblem::NotObject),
        ),
        (
            "{\"parts\":{}}".into(),
            PartIndexProblem::Field(BadField::new(
                "parts",
                Expected::Array,
                Some(&json!({})),
            )),
        ),
        (
            "{\"parts\":".into(),
            PartIndexProblem::NotJson(JsonError {
                line: 1,
                column: 9,
                ends_early: true,
            }),
        ),
    ] {
        assert_eq!(
            RegionIndex::parse(malformed.as_bytes()).err(),
            Some(vec![problem]),
            "{malformed}"
        );
    }
}

#[test]
fn a_name_index_reads_names_as_written_and_is_malformed_for_any_invalid_name() {
    let hash = "dcb241cc4d76d7b1b33a6dae3f1ae8e5fcddddf2664271abcdb156364ebd5df7";
    let entry = |name: &str| {
        format!(
            "{{\"name\":{},\"hash\":\"{hash}\",\"size\":1}}",
            serde_json::Value::from(name)
        )
    };
    let index = |entries: &[String]| format!("{{\"parts\":[{}]}}", entries.join(","));
    let names = [
        "textures/stone.png",
        "Textures/stone.png",
        "a",
        "deep/er/still/x.tar.gz",
        "..hidden/.x",
        "note: ok",
    ];
    let entries: Vec<String> = names.iter().map(|name| entry(name)).collect();
    let read = NameIndex::parse(index(&entries).as_bytes()).unwrap();
    let read: Vec<&str> = read.parts().map(|(name, _)| name).collect();
    assert_eq!(read, names);

    use NameFault::{Contains, DotSegment, EmptySegment};
    for (name, why) in [
        ("", EmptySegment),
        ("/textures/stone.png", EmptySegment),
        ("textures/", EmptySegment),
        ("textures//stone.png", EmptySegment),
        ("./stone.png", DotSegment(".")),
        ("textures/./stone.png", DotSegment(".")),
        ("../stone.png", DotSegment("..")),
        ("textures/../stone.png", DotSegment("..")),
        ("textures/..", DotSegment("..")),
        ("stone.png#label", Contains("#")),
        ("textures\\stone.png", Contains("\\")),
        ("https://example.com/stone.png", Contains("://")),
    ] {
        assert_eq!(
            NameIndex::parse(index(&[entry(name)]).as_bytes()).err(),
            Some(vec![PartIndexProblem::Entry {
                place: 0,
                problem: IndexEntryProblem::InvalidName {
                    name: name.into(),
                    why
                }
            }]),
            "{name:?}"
        );
    }
    let region =
        format!("{{\"region\":[0,0,0],\"level\":0,\"hash\":\"{hash}\",\"size\":1}}");
    let both = format!(
        "{{\"name\":\"a\",\"region\":[0,0,0],\"level\":0,\"hash\":\"{hash}\",\"size\":1}}"
    );
    let in_entry = |place, problem| PartIndexProblem::Entry { place, problem };
    for (malformed, problem) in [
        (
            index(&[entry("a"), entry("a"), entry("a")]),
            PartIndexProblem::NameTwice("a".into()),
        ),
        (
            index(std::slice::from_ref(&region)),
            in_entry(0, IndexEntryProblem::RegionInNameIndex),
        ),
        (
            index(std::slice::from_ref(&both)),
            in_entry(0, IndexEntryProblem::RegionInNameIndex),
        ),
        (
            index(&[format!("{{\"hash\":\"{hash}\",\"size\":1}}")]),
            in_entry(
                0,
                IndexEntryProblem::Field(BadField::missing("name", Expected::String)),
            ),
        ),
    ] {
        assert_eq!(
            NameIndex::parse(malformed.as_bytes()).err(),
            Some(vec![problem]),
            "{malformed}"
        );
    }
    assert_eq!(
        RegionIndex::parse(index(&[both]).as_bytes()).err(),
        Some(vec![in_entry(0, IndexEntryProblem::NameInRegionIndex)])
    );
}

#[test]
fn a_columns_index_is_malformed_for_a_repeated_key_a_misaligned_position_or_a_missing_or_other_key()
 {
    let hash = "dcb241cc4d76d7b1b33a6dae3f1ae8e5fcddddf2664271abcdb156364ebd5df7";
    let entry = |columns: &str, level: u8| {
        format!(
            "{{\"columns\":{columns},\"level\":{level},\"size\":1,\"hash\":\"{hash}\"}}"
        )
    };
    let index = |entries: &[String]| format!("{{\"parts\":[{}]}}", entries.join(","));
    let read = ColumnsIndex::parse(
        index(&[entry("[0,0]", 0), entry("[-2,4]", 1), entry("[-8,8]", 3)]).as_bytes(),
    )
    .unwrap();
    assert_eq!(read.len(), 3);
    assert!(read.contains(&ColumnsKey {
        position: IVec2::new(-2, 4),
        level: 1
    }));
    let in_entry = |place, problem| PartIndexProblem::Entry { place, problem };
    let field = |field, expected, found: Option<serde_json::Value>| {
        IndexEntryProblem::Field(BadField::new(field, expected, found.as_ref()))
    };
    let region =
        format!("{{\"region\":[0,0,0],\"level\":0,\"hash\":\"{hash}\",\"size\":1}}");
    let both = format!(
        "{{\"columns\":[0,0],\"region\":[0,0,0],\"level\":0,\"hash\":\"{hash}\",\"size\":1}}"
    );
    let named = format!(
        "{{\"columns\":[0,0],\"level\":0,\"name\":\"a\",\"hash\":\"{hash}\",\"size\":1}}"
    );
    for (malformed, problem) in [
        (
            index(&[entry("[0,0]", 0), entry("[0,0]", 0), entry("[0,0]", 0)]),
            PartIndexProblem::ColumnsTwice(ColumnsKey {
                position: IVec2::ZERO,
                level: 0,
            }),
        ),
        (
            index(&[entry("[0,0]", 0), entry("[0,-1]", 1)]),
            in_entry(
                1,
                IndexEntryProblem::MisalignedColumns {
                    position: IVec2::new(0, -1),
                    level: 1,
                },
            ),
        ),
        (
            index(&[entry("[4,8]", 3)]),
            in_entry(
                0,
                IndexEntryProblem::MisalignedColumns {
                    position: IVec2::new(4, 8),
                    level: 3,
                },
            ),
        ),
        (
            index(std::slice::from_ref(&region)),
            in_entry(0, IndexEntryProblem::RegionInColumnsIndex),
        ),
        (
            index(std::slice::from_ref(&both)),
            in_entry(0, IndexEntryProblem::RegionInColumnsIndex),
        ),
        (
            index(std::slice::from_ref(&named)),
            in_entry(0, IndexEntryProblem::NameInColumnsIndex),
        ),
        (
            index(&[format!("{{\"level\":0,\"hash\":\"{hash}\",\"size\":1}}")]),
            in_entry(
                0,
                IndexEntryProblem::Field(BadField::missing(
                    "columns",
                    Expected::TwoIntegers,
                )),
            ),
        ),
        (
            index(&[entry("[0,0,0]", 0)]),
            in_entry(
                0,
                field("columns", Expected::TwoIntegers, Some(json!([0, 0, 0]))),
            ),
        ),
        (
            index(&[entry("[0,2147483648]", 0)]),
            in_entry(
                0,
                field(
                    "columns",
                    Expected::TwoIntegers,
                    Some(json!([0, 2147483648u64])),
                ),
            ),
        ),
        (
            index(&[entry("[0,0]", 31)]),
            in_entry(0, field("level", Expected::Level, Some(json!(31)))),
        ),
        (
            index(&["{\"columns\":[0,0],\"level\":0,\"hash\":\"x\",\"size\":1}".into()]),
            in_entry(0, field("hash", Expected::Hash, Some(json!("x")))),
        ),
        (
            index(&["3".into()]),
            in_entry(0, IndexEntryProblem::NotObject),
        ),
        (
            "{\"parts\":{}}".into(),
            PartIndexProblem::Field(BadField::new(
                "parts",
                Expected::Array,
                Some(&json!({})),
            )),
        ),
    ] {
        assert_eq!(
            ColumnsIndex::parse(malformed.as_bytes()).err(),
            Some(vec![problem]),
            "{malformed}"
        );
    }
    // Each problem is given at once.
    assert_eq!(
        ColumnsIndex::parse(
            index(&[
                entry("[1,0]", 1),
                region.clone(),
                entry("[1,0]", 1),
                entry("[2,2]", 1),
                entry("[2,2]", 1)
            ])
            .as_bytes()
        )
        .err(),
        Some(vec![
            in_entry(
                0,
                IndexEntryProblem::MisalignedColumns {
                    position: IVec2::X,
                    level: 1
                }
            ),
            in_entry(1, IndexEntryProblem::RegionInColumnsIndex),
            in_entry(
                2,
                IndexEntryProblem::MisalignedColumns {
                    position: IVec2::X,
                    level: 1
                }
            ),
            PartIndexProblem::ColumnsTwice(ColumnsKey {
                position: IVec2::splat(2),
                level: 1
            }),
        ])
    );
}

/// Writes every fixture into the `fixtures/` of the crate. Fixtures are
/// never rewritten, so run this only to add one, with
/// `cargo test -p bvw_world_file --lib -- --ignored write_the_fixtures`,
/// then pin the identity of the new fixture.
#[test]
#[ignore]
fn write_the_fixtures() {
    for fixture in FIXTURES {
        let dir = fixture_dir(fixture.name);
        if dir.exists() {
            continue;
        }
        let files = builder::build(&(fixture.content)());
        builder::write_directory(&files, &dir).unwrap();
        println!("{}: {}", fixture.name, builder::identity(&files));
    }
}

/// Returns the object `object` of `files`, checked against its hash and size.
fn object<'a>(files: &'a WrittenFiles, path: String, object: &ObjectRef) -> &'a [u8] {
    let bytes = files
        .get(&path)
        .unwrap_or_else(|| panic!("{path} is missing"));
    object.verify(bytes).unwrap();
    bytes
}

#[test]
fn every_fixture_reads_as_the_content_it_was_written_from() {
    for fixture in FIXTURES {
        let name = fixture.name;
        let files = read_fixture(name);
        assert_eq!(
            ObjectHash::of(&files["manifest.json"]).to_string(),
            fixture.identity,
            "the identity of {name}"
        );
        check_reads_as(name, &files, &(fixture.content)());
        check_reads_cleanly(name, &files);
    }
}

#[test]
fn the_content_of_every_fixture_builds_a_file_that_reads_as_that_content() {
    for fixture in FIXTURES {
        let content = (fixture.content)();
        check_reads_as(fixture.name, &builder::build(&content), &content);
    }
}

#[test]
fn the_builder_writes_its_own_name_and_version_as_the_writer_unless_its_caller_names_one()
{
    let writer = |content: &builder::WorldFileContent| {
        let files = builder::build(content);
        let manifest = Manifest::parse(&files["manifest.json"]).unwrap();
        manifest.writer().map(str::to_owned)
    };
    assert_eq!(
        writer(&Default::default()).as_deref(),
        Some(concat!("bvw_world_file ", env!("CARGO_PKG_VERSION")))
    );
    let named = builder::WorldFileContent {
        writer: Some("SomeEditor 2.3"),
        ..Default::default()
    };
    assert_eq!(writer(&named).as_deref(), Some("SomeEditor 2.3"));
}

#[test]
fn whatever_the_builder_builds_reads_back_with_no_refusal_and_no_content_report() {
    for fixture in FIXTURES {
        check_reads_cleanly(fixture.name, &builder::build(&(fixture.content)()));
    }
    // What no fixture holds: region edge 64, fill hints for a region the
    // voxels don't list, coarse copies at levels that skip one, markers on
    // another grid, and a part of a kind of the game unkeyed and by region.
    let region = |x, level| RegionKey {
        position: IVec3::new(x, 0, 0),
        level,
    };
    let content = builder::WorldFileContent {
        region_edge: 64,
        fields: vec![("mygame:title", json!("Tiny"))],
        materials: Some(vec![(1, "stone")]),
        voxels: Some(builder::VoxelsContent {
            compression: Compression::None,
            regions: vec![IVec3::ZERO, IVec3::new(-1, 0, 0)],
            voxel: Box::new(|position| {
                if position.y < 3 {
                    PaletteEntry::Material(1)
                } else {
                    PaletteEntry::Air
                }
            }),
        }),
        fill_hints: Some(builder::FillHintsContent {
            compression: Compression::None,
            regions: Some(vec![IVec3::ZERO, IVec3::new(0, 0, 1)]),
        }),
        coarse_voxels: Some(builder::CoarseVoxelsContent {
            compression: Compression::Deflate,
            levels: vec![1, 3],
        }),
        markers: vec![builder::MarkersContent {
            grid: Some("2c1e9f3a-6b0d-4e7a-9f45-0d6c3b8a1e27"),
            parts: MarkersParts::Region(vec![(
                region(0, 0),
                vec![builder::marker_json(&crate::fixtures::chest_marker())],
            )]),
        }],
        owned: vec![
            builder::OwnedContent {
                kind: "mygame:chests",
                encoding: "application/octet-stream",
                compression: Compression::Deflate,
                required: true,
                attributes: vec![("mygame:note", json!(1))],
                parts: OwnedParts::Unkeyed(b"one".to_vec()),
            },
            builder::OwnedContent {
                kind: "mygame:chests",
                encoding: "application/octet-stream",
                compression: Compression::None,
                required: false,
                attributes: Vec::new(),
                parts: OwnedParts::Region(vec![
                    (region(0, 0), b"near".to_vec()),
                    (region(2, 1), b"far".to_vec()),
                ]),
            },
        ],
        ..Default::default()
    };
    check_reads_cleanly("the content of no fixture", &builder::build(&content));
}

/// Checks that `files`, named `name`, read through the reader of the crate with
/// no refusal and no content report: every object matches its listing and
/// decodes, every record reads with no problem, and every derived section
/// is fresh.
fn check_reads_cleanly(name: &str, files: &WrittenFiles) {
    let manifest = Manifest::parse(&files["manifest.json"])
        .unwrap_or_else(|refusal| panic!("{name} is refused: {refusal}"));
    assert_eq!(manifest.refusals(), [], "{name}");
    let edge = manifest.region_edge();
    // The material IDs of the table, which every material of a region must
    // name.
    let ids: Vec<u32> = manifest
        .sections()
        .iter()
        .filter(|entry| entry.kind() == materials::KIND)
        .flat_map(|entry| {
            let SectionContent::Unkeyed(part) = entry.content() else {
                panic!("{name}: the material table is keyed");
            };
            let table = object(files, part.part_path(), part);
            let table = materials::MaterialTable::parse(table).unwrap();
            table
                .entries()
                .iter()
                .map(|entry| entry.id())
                .collect::<Vec<_>>()
        })
        .collect();
    for entry in manifest.sections() {
        let compression = Compression::named(entry.compression()).unwrap();
        let read = |part: &ObjectRef| {
            let stored = object(files, part.part_path(), part).to_vec();
            compression.decompress(stored, usize::MAX).unwrap()
        };
        let parts: Vec<ObjectRef> = match entry.content() {
            SectionContent::Unkeyed(part) => vec![*part],
            SectionContent::Keyed { keys, index, .. } => {
                let bytes = object(files, index.index_path(), index);
                match keys.as_str() {
                    "name" => {
                        let index = NameIndex::parse(bytes).unwrap();
                        index.parts().map(|(_, part)| part).collect()
                    }
                    "columns" => {
                        let index = ColumnsIndex::parse(bytes).unwrap();
                        index.parts().map(|(_, part)| part).collect()
                    }
                    _ => {
                        let index = RegionIndex::parse(bytes).unwrap();
                        index.parts().map(|(_, part)| part).collect()
                    }
                }
            }
        };
        for part in parts {
            let bytes = read(&part);
            match (entry.kind(), entry.encoding()) {
                (markers::KIND, _) => {
                    let part = markers::MarkersPart::parse(&bytes).unwrap();
                    assert_eq!(part.problems().count(), 0, "{name}");
                }
                // This crate reads no setting, so it checks the JSON alone.
                (crate::TERRAIN_KIND, _) => {
                    serde_json::from_slice::<Value>(&bytes).unwrap();
                }
                (_, "bvw:paletted") => {
                    let known = |id| ids.contains(&id);
                    PalettedRegion::decode(bytes, edge / 32, known).unwrap();
                }
                (_, "bvw:hint-table") => {
                    HintTable::decode(&bytes, edge / 32).unwrap();
                }
                (_, "bvw:cue-cells") => {
                    super::painted_maps::CueCells::decode(&bytes, edge).unwrap();
                }
                (_, "bvw:value-cells") => {
                    super::painted_maps::ValueCells::decode(&bytes, edge).unwrap();
                }
                (_, "bvw:column-planes") => {
                    use super::precomputed_terrain::{
                        PlaneLists, column_planes::ColumnPlanes,
                    };
                    let lists = PlaneLists::read(entry).unwrap();
                    ColumnPlanes::decode(&bytes, edge, &lists).unwrap();
                }
                (_, "bvw:hint-bounds") => {
                    use super::precomputed_terrain::{
                        hint_bounds::HintBounds, planes_of,
                    };
                    HintBounds::decode(&bytes, &planes_of(entry).unwrap()).unwrap();
                }
                (_, "image/png") => {
                    let decoder = png::Decoder::new(std::io::Cursor::new(bytes));
                    let mut reader = decoder.read_info().unwrap();
                    let mut texels = vec![0; reader.output_buffer_size().unwrap()];
                    reader.next_frame(&mut texels).unwrap();
                }
                _ => {}
            }
        }
        if let Some(derivation) = entry.derivation() {
            assert!(derivation.fresh, "{name}: section {} is stale", entry.id());
        }
    }
}

/// Checks that `files`, named `name`, read as `content`.
fn check_reads_as(name: &str, files: &WrittenFiles, content: &builder::WorldFileContent) {
    {
        let manifest = Manifest::parse(&files["manifest.json"]).unwrap();
        assert_eq!(
            manifest.writer(),
            Some(content.writer.unwrap_or(builder::WRITER)),
            "{name}"
        );
        assert_eq!(manifest.region_edge, content.region_edge, "{name}");
        let fields: Vec<_> = content
            .fields
            .iter()
            .map(|(key, value)| (key.to_string(), value.clone()))
            .collect();
        assert_eq!(
            manifest.namespaced_fields().into_iter().collect::<Vec<_>>(),
            fields,
            "{name}"
        );

        let section =
            |kind: &str| manifest.sections.iter().find(|entry| entry.kind == kind);
        let table = section(materials::KIND).map(|entry| {
            let SectionContent::Unkeyed(part) = &entry.content else {
                panic!("{name}: the material table is keyed");
            };
            materials::parse(object(files, part.part_path(), part)).unwrap()
        });
        assert_eq!(
            table
                .as_ref()
                .map(|table| table.retired().entries().to_vec())
                .unwrap_or_default(),
            content.retired,
            "the retired material IDs of {name}"
        );
        let table = table.map(materials::MaterialTable::into_entries);
        let ids_and_names = table.as_ref().map(|table| {
            let mut entries: Vec<_> = table
                .iter()
                .map(|entry| (entry.id, entry.name.as_str()))
                .collect();
            entries.sort();
            entries
        });
        let expected_table = content.materials.clone().map(|mut table| {
            table.sort();
            table
        });
        assert_eq!(
            ids_and_names, expected_table,
            "the material table of {name}"
        );
        for (id, fields) in &content.material_fields {
            let entry = table
                .iter()
                .flatten()
                .find(|entry| entry.id == *id)
                .unwrap();
            let mut read = entry.to_json();
            read.remove("id");
            read.remove("name");
            let fields: serde_json::Map<_, _> = fields
                .iter()
                .map(|(key, value)| (key.to_string(), value.clone()))
                .collect();
            assert_eq!(read, fields, "the fields of material {id} of {name}");
        }

        let markers: Vec<_> = manifest
            .sections
            .iter()
            .filter(|entry| entry.kind == markers::KIND)
            .collect();
        assert_eq!(markers.len(), content.markers.len(), "{name}");
        for (entry, expected) in markers.iter().zip(&content.markers) {
            assert_eq!(entry.grid().as_deref(), expected.grid, "{name}");
            let read = |part: &ObjectRef| {
                let part = markers::parse(object(files, part.part_path(), part)).unwrap();
                assert_eq!(part.problems().count(), 0, "{name}");
                part.markers().map(builder::marker_json).collect::<Vec<_>>()
            };
            match (&entry.content, &expected.parts) {
                (SectionContent::Unkeyed(part), MarkersParts::Unkeyed(expected)) => {
                    assert_eq!(&read(part), expected, "the markers of {name}");
                }
                (SectionContent::Keyed { index, .. }, MarkersParts::Region(expected)) => {
                    let index =
                        RegionIndex::parse(object(files, index.index_path(), index))
                            .unwrap();
                    // The order of the entries of an index is no part of
                    // its content.
                    let order = |(key, _): &(RegionKey, Vec<String>)| {
                        (key.level, key.position.z, key.position.y, key.position.x)
                    };
                    let mut parts: Vec<_> = index
                        .parts()
                        .map(|(key, part)| (key, read(&part)))
                        .collect();
                    parts.sort_by_key(order);
                    let mut expected = expected.clone();
                    expected.sort_by_key(order);
                    assert_eq!(parts, expected, "the marker parts of {name}");
                }
                _ => panic!("{name}: a markers section is keyed other than written"),
            }
        }

        let hints = section("bvw:fill-hints");
        assert_eq!(hints.is_some(), content.fill_hints.is_some(), "{name}");
        if let (Some(hints), Some(expected)) = (hints, &content.fill_hints) {
            let voxels = content.voxels.as_ref().unwrap();
            let source = section("bvw:voxels").unwrap().id;
            assert_eq!(
                manifest.fill_hints_for(source).map(|entry| entry.id),
                Some(hints.id),
                "the fill hints of {name} are fresh"
            );
            let SectionContent::Unkeyed(part) = &hints.content else {
                panic!("{name}: the fill hints are keyed");
            };
            let compression = Compression::named(&hints.compression).unwrap();
            assert_eq!(compression, expected.compression, "{name}");
            let stored = object(files, part.part_path(), part).to_vec();
            let bytes = compression.decompress(stored, usize::MAX).unwrap();
            let n = manifest.region_edge / 32;
            let table = HintTable::decode(&bytes, n).unwrap();
            let regions = expected.regions.as_ref().unwrap_or(&voxels.regions);
            assert_eq!(table.regions.len(), regions.len(), "{name}");
            for region in regions {
                let origin = *region * manifest.region_edge as i32;
                let chunks =
                    (0..n.pow(3)).map(|i| UVec3::new(i % n, i / n % n, i / n / n));
                let expected: Vec<ChunkHint> = chunks
                    .map(|chunk| {
                        let start = origin + (chunk * 32).as_ivec3();
                        let mut entries = (0..32 * 32 * 32).map(|i| {
                            let sample = UVec3::new(i % 32, i / 32 % 32, i / 1024);
                            (voxels.voxel)(start + sample.as_ivec3())
                        });
                        let first = entries.next().unwrap();
                        if entries.all(|entry| entry == first) {
                            ChunkHint::Uniform(first)
                        } else {
                            ChunkHint::Mixed
                        }
                    })
                    .collect();
                assert_eq!(table.regions[region], expected, "{name} at {region}");
            }
        }

        let coarse = section("bvw:coarse-voxels");
        assert_eq!(coarse.is_some(), content.coarse_voxels.is_some(), "{name}");
        if let (Some(coarse), Some(expected)) = (coarse, &content.coarse_voxels) {
            check_coarse_copies(name, &manifest, files, coarse, expected, content);
        }

        let images = section(crate::IMAGES_KIND);
        assert_eq!(images.is_some(), content.images.is_some(), "{name}");
        if let (Some(images), Some(expected)) = (images, &content.images) {
            assert_eq!(
                (
                    images.encoding.as_str(),
                    images.compression.as_str(),
                    images.required
                ),
                ("image/png", "none", false),
                "{name}"
            );
            let SectionContent::Keyed { keys, index, .. } = &images.content else {
                panic!("{name}: the images are unkeyed");
            };
            assert_eq!(keys, "name", "{name}");
            let index =
                NameIndex::parse(object(files, index.index_path(), index)).unwrap();
            let mut parts: Vec<_> = index
                .parts()
                .map(|(key, part)| {
                    let bytes = object(files, part.part_path(), &part).to_vec();
                    (key.to_owned(), bytes)
                })
                .collect();
            parts.sort();
            let mut expected = expected.clone();
            expected.sort();
            assert_eq!(parts, expected, "the images of {name}");
        }

        // The owned content's sections, then the derived ones, are those of
        // the kinds the builder writes from no other field, `bvw:` kinds
        // among them.
        let built_kinds = [
            materials::KIND,
            "bvw:voxels",
            "bvw:fill-hints",
            "bvw:coarse-voxels",
            markers::KIND,
            crate::IMAGES_KIND,
        ];
        let owned: Vec<_> = manifest
            .sections
            .iter()
            .filter(|entry| !built_kinds.contains(&entry.kind.as_str()))
            .collect();
        let expected_sections =
            content.owned.iter().map(|section| (section, None)).chain(
                content
                    .derived
                    .iter()
                    .map(|derived| (&derived.section, Some(&derived.sources))),
            );
        assert_eq!(
            owned.len(),
            content.owned.len() + content.derived.len(),
            "{name}"
        );
        for (entry, (expected, sources)) in owned.iter().zip(expected_sections) {
            // A derived section records the section hash of each of its
            // sources.
            let recorded: Vec<_> = entry
                .sources()
                .iter()
                .map(|source| (source.section(), source.hash()))
                .collect();
            let sources: Vec<_> = sources
                .into_iter()
                .flatten()
                .map(|&place| (owned[place].id, owned[place].hash))
                .collect();
            assert_eq!(recorded, sources, "the sources of {name}");
            assert_eq!(
                (
                    entry.kind.as_str(),
                    entry.encoding.as_str(),
                    entry.compression.as_str(),
                    entry.required
                ),
                (
                    expected.kind,
                    expected.encoding,
                    expected.compression.name(),
                    expected.required
                ),
                "{name}"
            );
            let attributes: serde_json::Map<_, _> = expected
                .attributes
                .iter()
                .map(|(key, value)| (key.to_string(), value.clone()))
                .collect();
            assert_eq!(entry.attributes(), &attributes, "{name}");
            let compression = expected.compression;
            let read = |part: &ObjectRef| {
                let stored = object(files, part.part_path(), part).to_vec();
                compression.decompress(stored, usize::MAX).unwrap()
            };
            match (&entry.content, &expected.parts) {
                (SectionContent::Unkeyed(part), OwnedParts::Unkeyed(expected)) => {
                    assert_eq!(&read(part), expected, "the part of {name}");
                }
                (
                    SectionContent::Keyed { keys, index, .. },
                    OwnedParts::Name(expected),
                ) => {
                    assert_eq!(keys, "name", "{name}");
                    let index =
                        NameIndex::parse(object(files, index.index_path(), index))
                            .unwrap();
                    let parts: Vec<_> = index
                        .parts()
                        .map(|(key, part)| (key.to_owned(), read(&part)))
                        .collect();
                    assert_eq!(&parts, expected, "the parts of {name}");
                }
                (
                    SectionContent::Keyed { keys, index, .. },
                    OwnedParts::Region(expected),
                ) => {
                    assert_eq!(keys, "region", "{name}");
                    let index =
                        RegionIndex::parse(object(files, index.index_path(), index))
                            .unwrap();
                    let mut parts: Vec<_> = index
                        .parts()
                        .map(|(key, part)| (key, read(&part)))
                        .collect();
                    let order = |(key, _): &(RegionKey, Vec<u8>)| {
                        (key.level, key.position.z, key.position.y, key.position.x)
                    };
                    parts.sort_by_key(order);
                    let mut expected = expected.clone();
                    expected.sort_by_key(order);
                    assert_eq!(parts, expected, "the parts of {name}");
                }
                (
                    SectionContent::Keyed { keys, index, .. },
                    OwnedParts::Columns(expected),
                ) => {
                    assert_eq!(keys, "columns", "{name}");
                    let index =
                        ColumnsIndex::parse(object(files, index.index_path(), index))
                            .unwrap();
                    let mut parts: Vec<_> = index
                        .parts()
                        .map(|(key, part)| (key, read(&part)))
                        .collect();
                    // The order of the entries of an index is no part of
                    // its content.
                    let order = |(key, _): &(ColumnsKey, Vec<u8>)| {
                        (key.level, key.position.y, key.position.x)
                    };
                    parts.sort_by_key(order);
                    let mut expected = expected.clone();
                    expected.sort_by_key(order);
                    assert_eq!(parts, expected, "the parts of {name}");
                }
                _ => panic!("{name}: an owned section is keyed other than written"),
            }
        }

        let voxels = section("bvw:voxels");
        assert_eq!(voxels.is_some(), content.voxels.is_some(), "{name}");
        let (Some(voxels), Some(expected)) = (voxels, &content.voxels) else {
            return;
        };
        let SectionContent::Keyed {
            keys,
            layout,
            index,
        } = &voxels.content
        else {
            panic!("{name}: the voxels are unkeyed");
        };
        assert_eq!((keys.as_str(), layout.as_str()), ("region", "flat"));
        let compression = Compression::named(&voxels.compression).unwrap();
        assert_eq!(compression, expected.compression, "{name}");
        let index = RegionIndex::parse(object(files, index.index_path(), index)).unwrap();
        let mut regions: Vec<_> = index
            .keys()
            .map(|key| (key.level, key.position.to_array()))
            .collect();
        regions.sort();
        let mut expected_regions: Vec<_> = expected
            .regions
            .iter()
            .map(|position| (0, position.to_array()))
            .collect();
        expected_regions.sort();
        assert_eq!(regions, expected_regions, "the regions of {name}");

        let table = table.unwrap();
        let edge = manifest.region_edge;
        for (key, part) in index.parts() {
            let stored = object(files, part.part_path(), &part).to_vec();
            let bytes = compression.decompress(stored, usize::MAX).unwrap();
            let region = PalettedRegion::decode(bytes, edge / 32, |id| {
                table.iter().any(|entry| entry.id == id)
            })
            .unwrap();
            let origin = key.position * edge as i32;
            for z in 0..edge {
                for y in 0..edge {
                    for x in 0..edge {
                        let sample = UVec3::new(x, y, z);
                        let voxel = origin + sample.as_ivec3();
                        assert_eq!(
                            region.entry_at(sample),
                            (expected.voxel)(voxel),
                            "{name} at {voxel}"
                        );
                    }
                }
            }
        }
    }
}

/// Checks the coarse copies `coarse` of a fixture against the content
/// `content` it was written from: one part at each stored level over every
/// listed level-0 region, each sample being the voxel at its position, or
/// unset in an unlisted region.
fn check_coarse_copies(
    name: &str,
    manifest: &Manifest,
    files: &WrittenFiles,
    coarse: &super::manifest::SectionEntry,
    expected: &builder::CoarseVoxelsContent,
    content: &builder::WorldFileContent,
) {
    let voxels = content.voxels.as_ref().unwrap();
    let source = manifest
        .sections
        .iter()
        .find(|entry| entry.kind == "bvw:voxels")
        .unwrap();
    let (chosen, levels) = manifest.coarse_copies_for(source.id).unwrap();
    assert_eq!(
        chosen.id, coarse.id,
        "the coarse copies of {name} are fresh"
    );
    assert_eq!(levels, expected.levels, "{name}");
    let compression = Compression::named(&coarse.compression).unwrap();
    assert_eq!(compression, expected.compression, "{name}");
    let SectionContent::Keyed { index, .. } = &coarse.content else {
        panic!("{name}: the coarse copies are unkeyed");
    };
    let index = RegionIndex::parse(object(files, index.index_path(), index)).unwrap();
    let edge = manifest.region_edge as i32;
    let mut keys: Vec<_> = index
        .keys()
        .map(|key| (key.level, key.position.to_array()))
        .collect();
    keys.sort();
    let mut expected_keys: Vec<_> = expected
        .levels
        .iter()
        .flat_map(|&level| {
            voxels.regions.iter().map(move |region| {
                (
                    level,
                    ((*region >> level as i32) << level as i32).to_array(),
                )
            })
        })
        .collect();
    expected_keys.sort();
    expected_keys.dedup();
    assert_eq!(keys, expected_keys, "the coarse regions of {name}");

    let n = manifest.region_edge / 32;
    for (key, part) in index.parts() {
        let stored = object(files, part.part_path(), &part).to_vec();
        let bytes = compression.decompress(stored, usize::MAX).unwrap();
        let region = PalettedRegion::decode(bytes, n, |_| true).unwrap();
        let spacing = 1 << key.level;
        let origin = key.position * edge;
        for z in 0..32 * n {
            for y in 0..32 * n {
                for x in 0..32 * n {
                    let sample = UVec3::new(x, y, z);
                    let voxel = origin + sample.as_ivec3() * spacing;
                    let listed = voxels
                        .regions
                        .contains(&voxel.div_euclid(IVec3::splat(edge)));
                    let entry = if listed {
                        (voxels.voxel)(voxel)
                    } else {
                        PaletteEntry::Unset
                    };
                    assert_eq!(region.entry_at(sample), entry, "{name} at {voxel}");
                }
            }
        }
    }
}

/// Returns the reasons `manifest` is refused for: the skeleton, the hash
/// algorithm, and the sections it lists.
fn refusals(manifest: &str) -> Vec<RefusalReason> {
    match Manifest::parse(manifest.as_bytes()) {
        Ok(manifest) => manifest.refusals(),
        Err(refusal) => refusal.reasons,
    }
}

/// Returns a manifest of format version 1 listing `sections`.
fn manifest_of(sections: &[&str]) -> String {
    format!(
        r#"{{ "format_version": 1, "hash_algorithm": "blake3", "region_edge": 128,
              "sections": [{}] }}"#,
        sections.join(",")
    )
}

const HASH: &str = "dcb241cc4d76d7b1b33a6dae3f1ae8e5fcddddf2664271abcdb156364ebd5df7";

/// Returns a section entry of `id` and `kind`, with `rest` holding its
/// encoding, compression, required and content fields.
fn entry(id: u64, kind: &str, rest: &str) -> String {
    format!(r#"{{ "id": {id}, "kind": "{kind}", {rest} }}"#)
}

fn materials_entry() -> String {
    entry(
        1,
        "bvw:materials",
        &format!(
            r#""encoding": "application/json", "compression": "none", "required": true,
               "part": {{ "hash": "{HASH}", "size": 1 }}"#
        ),
    )
}

/// Returns a `bvw:voxels` entry of `id`, with `changes` replacing its fields.
fn voxels_entry(id: u64, changes: &[(&str, &str)]) -> String {
    let fields = vec![
        ("encoding", r#""bvw:paletted""#.to_string()),
        ("compression", r#""deflate""#.to_string()),
        ("required", "true".to_string()),
        ("keys", r#""region""#.to_string()),
        (
            "index",
            format!(r#"{{ "layout": "flat", "hash": "{HASH}", "size": 1 }}"#),
        ),
    ];
    changed_entry(id, "bvw:voxels", fields, changes)
}

/// Returns a `bvw:terrain` entry of `id`, as every writer writes one, with
/// `changes` replacing its fields.
fn terrain_entry(id: u64, changes: &[(&str, &str)]) -> String {
    let fields = vec![
        ("encoding", r#""application/json""#.to_string()),
        ("compression", r#""none""#.to_string()),
        ("required", "true".to_string()),
        ("attributes", r#"{ "algorithm_version": 0 }"#.to_string()),
        ("part", format!(r#"{{ "hash": "{HASH}", "size": 1 }}"#)),
    ];
    changed_entry(id, "bvw:terrain", fields, changes)
}

/// Returns an entry of `id` and `kind` holding `fields`, with `changes`
/// replacing them or added after them. A change to `null` removes the field.
fn changed_entry<'a>(
    id: u64,
    kind: &str,
    mut fields: Vec<(&'a str, String)>,
    changes: &[(&'a str, &str)],
) -> String {
    for (key, value) in changes {
        match fields.iter_mut().find(|(field, _)| field == key) {
            Some(field) => field.1 = value.to_string(),
            None => fields.push((key, value.to_string())),
        }
    }
    let rest: Vec<String> = fields
        .iter()
        .filter(|(_, value)| value != "null")
        .map(|(key, value)| format!(r#""{key}": {value}"#))
        .collect();
    entry(id, kind, &rest.join(", "))
}

#[test]
fn the_manifest_bounds_section_ids_source_ids_and_object_sizes_below_two_to_the_53() {
    let largest = (1_u64 << 53) - 1;
    let part = json!({ "hash": HASH, "size": largest });
    let mut section: Value = serde_json::from_str(&materials_entry()).unwrap();
    section["id"] = json!(largest);
    section["part"] = part;
    section["sources"] = json!([{ "section": largest, "hash": HASH }]);
    let read = |section: &Value| {
        Manifest::parse(manifest_of(&[&section.to_string()]).as_bytes())
    };
    read(&section).unwrap();
    for field in ["/id", "/part/size", "/sources/0/section"] {
        let mut bad = section.clone();
        *bad.pointer_mut(field).unwrap() = json!(largest + 1);
        assert!(read(&bad).is_err(), "{field}");
    }
    let mut keyed: Value = serde_json::from_str(&voxels_entry(2, &[])).unwrap();
    keyed["index"]["size"] = json!(largest + 1);
    assert!(read(&keyed).is_err());
}

#[test]
fn a_newer_format_version_is_refused_on_the_version_alone() {
    let manifest = r#"{ "format_version": 2, "writer": "SomeEditor 3.0",
                        "hash_algorithm": "sha-9", "sections": "anything" }"#;
    let refusal = Manifest::parse(manifest.as_bytes()).unwrap_err();
    assert_eq!(
        refusal.reasons,
        [RefusalReason::NewerFormat { needs: 2, reads: 1 }]
    );
    assert_eq!(refusal.writer(), Some("SomeEditor 3.0"));
}

#[test]
fn a_manifest_that_is_not_json_is_refused() {
    let not_json = |line, column, ends_early| {
        RefusalReason::MalformedManifest(ManifestProblem::NotJson(JsonError {
            line,
            column,
            ends_early,
        }))
    };
    for (manifest, reason) in [
        ("{ \"format_version\": 1, ", not_json(1, 23, true)),
        ("{ \"format_version\": 1 ]", not_json(1, 23, false)),
        ("", not_json(1, 0, true)),
        (
            "[1, 2]",
            RefusalReason::MalformedManifest(ManifestProblem::NotObject),
        ),
    ] {
        assert_eq!(refusals(manifest), [reason], "{manifest:?}");
    }
}

#[test]
fn every_missing_skeleton_field_and_an_unknown_hash_algorithm_collect_into_one_refusal() {
    let manifest = r#"{ "format_version": 1, "hash_algorithm": "sha-9", "region_edge": 100,
        "sections": [ { "id": 4, "kind": "bvw:markers", "compression": "none",
                        "required": false, "part": { "hash": "x", "size": 1 } },
                      { "kind": "mygame:sky" } ] }"#;
    let malformed = |problem| RefusalReason::MalformedManifest(problem);
    let in_section = |entry, field| {
        malformed(ManifestProblem::Section {
            entry,
            problem: SectionEntryProblem::Field(field),
        })
    };
    assert_eq!(
        refusals(manifest),
        [
            malformed(ManifestProblem::Field(BadField::new(
                "region_edge",
                Expected::RegionEdge,
                Some(&json!(100))
            ))),
            in_section(
                SectionName::Id(4),
                BadField::missing("encoding", Expected::String)
            ),
            in_section(
                SectionName::Id(4),
                BadField::new("part.hash", Expected::Hash, Some(&json!("x")))
            ),
            in_section(
                SectionName::Place(1),
                BadField::missing("id", Expected::IdOrSize)
            ),
            in_section(
                SectionName::Place(1),
                BadField::missing("encoding", Expected::String)
            ),
            in_section(
                SectionName::Place(1),
                BadField::missing("compression", Expected::String)
            ),
            in_section(
                SectionName::Place(1),
                BadField::missing("required", Expected::Boolean)
            ),
            malformed(ManifestProblem::Section {
                entry: SectionName::Place(1),
                problem: SectionEntryProblem::NoContent {
                    part: false,
                    keys: false,
                    index: false
                },
            }),
            RefusalReason::UnknownHashAlgorithm("sha-9".into()),
        ]
    );
}

#[test]
fn a_manifest_without_format_version_or_sections_is_refused() {
    for (manifest, field) in [
        (
            r#"{ "hash_algorithm": "blake3", "region_edge": 128, "sections": [] }"#,
            BadField::missing("format_version", Expected::NonNegativeInteger),
        ),
        (
            r#"{ "format_version": 1, "hash_algorithm": "blake3", "region_edge": 128 }"#,
            BadField::missing("sections", Expected::Array),
        ),
        (
            r#"{ "format_version": 1, "region_edge": 128, "sections": [] }"#,
            BadField::missing("hash_algorithm", Expected::String),
        ),
        (
            r#"{ "format_version": -1, "hash_algorithm": "blake3", "region_edge": 128, "sections": [] }"#,
            BadField::new(
                "format_version",
                Expected::NonNegativeInteger,
                Some(&json!(-1)),
            ),
        ),
    ] {
        assert_eq!(
            refusals(manifest),
            [RefusalReason::MalformedManifest(ManifestProblem::Field(
                field
            ))],
            "{manifest}"
        );
    }
}

#[test]
fn each_required_section_it_cannot_use_is_refused_naming_what_blocks_it() {
    let grid = "7c9e6679-7425-40de-944b-e07fc1f90ae7";
    let cases = [
        (
            entry(
                2,
                "bvw:sky",
                r#""encoding": "x", "compression": "none", "required": true,
                   "part": { "hash": "dcb241cc4d76d7b1b33a6dae3f1ae8e5fcddddf2664271abcdb156364ebd5df7", "size": 1 }"#,
            ),
            vec![SectionBlocker::Kind("bvw:sky".into())],
        ),
        (
            voxels_entry(2, &[("encoding", r#""bvw:octree""#)]),
            vec![SectionBlocker::Encoding("bvw:octree".into())],
        ),
        (
            voxels_entry(2, &[("compression", r#""zstd""#)]),
            vec![SectionBlocker::Compression("zstd".into())],
        ),
        (
            voxels_entry(2, &[("keys", r#""name""#)]),
            vec![SectionBlocker::KeyType("name".into())],
        ),
        (
            voxels_entry(2, &[("keys", r#""columns""#)]),
            vec![SectionBlocker::KeyType("columns".into())],
        ),
        (
            voxels_entry(
                2,
                &[(
                    "index",
                    &format!(r#"{{ "layout": "tree", "hash": "{HASH}", "size": 1 }}"#),
                )],
            ),
            vec![SectionBlocker::IndexLayout("tree".into())],
        ),
        (
            voxels_entry(2, &[("attributes", &format!(r#"{{ "grid": "{grid}" }}"#))]),
            vec![SectionBlocker::Grid(grid.into())],
        ),
        (
            voxels_entry(
                2,
                &[
                    ("compression", r#""zstd""#),
                    ("encoding", r#""bvw:octree""#),
                ],
            ),
            vec![
                SectionBlocker::Encoding("bvw:octree".into()),
                SectionBlocker::Compression("zstd".into()),
            ],
        ),
    ];
    for (section, blockers) in cases {
        let kind = if section.contains("bvw:sky") {
            "bvw:sky"
        } else {
            "bvw:voxels"
        };
        assert_eq!(
            refusals(&manifest_of(&[&materials_entry(), &section])),
            [RefusalReason::UnusableSection {
                section: 2,
                kind: kind.into(),
                blockers,
            }],
            "{section}"
        );
    }
}

#[test]
fn optional_sections_it_cannot_use_and_required_owners_or_derived_sections_are_skipped() {
    let owners = entry(
        3,
        "mygame:sky",
        &format!(
            r#""encoding": "x", "compression": "zstd", "required": true,
               "part": {{ "hash": "{HASH}", "size": 1 }}"#
        ),
    );
    let derived = entry(
        4,
        "bvw:coarse-voxels",
        &format!(
            r#""encoding": "bvw:octree", "compression": "none", "required": true,
               "sources": [{{ "section": 2, "hash": "{HASH}" }}],
               "keys": "region", "index": {{ "layout": "flat", "hash": "{HASH}", "size": 1 }}"#
        ),
    );
    let optional = entry(
        5,
        "bvw:sky",
        &format!(
            r#""encoding": "x", "compression": "none", "required": false,
               "part": {{ "hash": "{HASH}", "size": 1 }}"#
        ),
    );
    let manifest = manifest_of(&[
        &materials_entry(),
        &voxels_entry(2, &[]),
        &owners,
        &derived,
        &optional,
    ]);
    let manifest = Manifest::parse(manifest.as_bytes()).unwrap();
    assert_eq!(manifest.refusals(), []);
    assert_eq!(manifest.read_as_optional(), [3, 4]);
}

#[test]
fn a_part_of_a_columns_keyed_section_can_be_read_and_a_kind_of_bvw_keyed_by_columns_is_blocked()
 {
    let owners = |id: u64, content: &str| {
        entry(
            id,
            "mygame:heights",
            &format!(
                r#""encoding": "x", "compression": "deflate", "required": false, {content}"#
            ),
        )
    };
    let keyed = |keys: &str, layout: &str| {
        format!(
            r#""keys": "{keys}", "index": {{ "layout": "{layout}", "hash": "{HASH}", "size": 1 }}"#
        )
    };
    let manifest = manifest_of(&[
        &materials_entry(),
        &owners(2, &keyed("columns", "flat")),
        &owners(3, &keyed("region", "flat")),
        &owners(4, &keyed("name", "flat")),
        &owners(5, &format!(r#""part": {{ "hash": "{HASH}", "size": 1 }}"#)),
        &owners(6, &keyed("rows", "flat")),
        &owners(7, &keyed("columns", "tree")),
        &voxels_entry(8, &[("keys", r#""columns""#), ("required", "false")]),
    ]);
    let manifest = Manifest::parse(manifest.as_bytes()).unwrap();
    assert_eq!(manifest.refusals(), []);
    let sections = &manifest.sections()[1..];
    let key_types: Vec<_> = sections
        .iter()
        .map(|entry| {
            let content = entry.content();
            (
                content.is_region_keyed(),
                content.is_columns_keyed(),
                content.is_name_keyed(),
            )
        })
        .collect();
    assert_eq!(
        key_types,
        [
            (false, true, false),
            (true, false, false),
            (false, false, true),
            (false, false, false),
            (false, false, false),
            (false, true, false),
            (false, true, false),
        ]
    );
    let read_blockers: Vec<_> =
        sections.iter().map(|entry| entry.read_blockers()).collect();
    assert_eq!(
        read_blockers,
        [
            vec![],
            vec![],
            vec![],
            vec![],
            vec![SectionBlocker::KeyType("rows".into())],
            vec![SectionBlocker::IndexLayout("tree".into())],
            vec![],
        ]
    );
    // A kind of BVW keyed otherwise than its page says is blocked, though its
    // parts can be read as bytes.
    assert_eq!(
        sections[6].blockers(),
        [SectionBlocker::KeyType("columns".into())]
    );
}

#[test]
fn two_source_voxels_sections_on_one_grid_are_refused_naming_the_grid() {
    let grid = "7c9e6679-7425-40de-944b-e07fc1f90ae7";
    let on_grid = format!(r#"{{ "grid": "{grid}" }}"#);
    let derived = format!(r#"[{{ "section": 2, "hash": "{HASH}" }}]"#);
    let manifest = manifest_of(&[
        &materials_entry(),
        &voxels_entry(2, &[]),
        &voxels_entry(3, &[("required", "false")]),
        &voxels_entry(4, &[("sources", &derived), ("required", "false")]),
        &voxels_entry(5, &[("attributes", &on_grid), ("required", "false")]),
        &voxels_entry(6, &[("attributes", &on_grid), ("required", "false")]),
    ]);
    let reasons = refusals(&manifest);
    assert_eq!(
        reasons,
        [
            RefusalReason::TwoVoxelSources {
                grid: None,
                sections: vec![2, 3],
            },
            RefusalReason::TwoVoxelSources {
                grid: Some(grid.into()),
                sections: vec![5, 6],
            },
        ]
    );
}

#[test]
fn voxels_with_no_material_table_are_refused() {
    assert_eq!(
        refusals(&manifest_of(&[&voxels_entry(2, &[("required", "false")])])),
        [RefusalReason::VoxelsWithoutMaterials]
    );
}

#[test]
fn two_source_material_tables_are_refused_in_either_order() {
    let first = materials_entry();
    let second = first
        .replace(r#""id": 1"#, r#""id": 7"#)
        .replace("true", "false");
    for (tables, sections) in [
        ([&first, &second], vec![1, 7]),
        ([&second, &first], vec![7, 1]),
    ] {
        let text = manifest_of(&[tables[0], tables[1], &voxels_entry(2, &[])]);
        let manifest = Manifest::parse(text.as_bytes()).unwrap();
        assert_eq!(
            manifest.refusals(),
            [RefusalReason::TwoMaterialTables { sections }]
        );
        assert!(manifest.material_section().is_none());
    }
}

#[test]
fn a_derived_table_neither_supplies_nor_blocks_the_source_materials() {
    let derived = entry(
        3,
        "bvw:materials",
        &format!(
            r#""encoding": "application/json", "compression": "none", "required": true,
               "sources": [{{ "section": 1, "hash": "{HASH}" }}],
               "part": {{ "hash": "{HASH}", "size": 1 }}"#
        ),
    );
    assert_eq!(
        refusals(&manifest_of(&[&derived, &voxels_entry(2, &[])])),
        [RefusalReason::VoxelsWithoutMaterials]
    );
    assert_eq!(
        refusals(&manifest_of(&[&derived, &terrain_entry(2, &[])])),
        [RefusalReason::TerrainWithoutMaterials]
    );
    for table in [&derived, &derived.replace("application/json", "unknown")] {
        let text = manifest_of(&[table, &materials_entry(), &voxels_entry(2, &[])]);
        let manifest = Manifest::parse(text.as_bytes()).unwrap();
        assert!(manifest.refusals().is_empty());
        assert_eq!(manifest.material_section().unwrap().id(), 1);
    }
}

#[test]
fn a_file_holding_only_a_material_table_and_a_terrain_is_not_refused() {
    assert_eq!(
        refusals(&manifest_of(&[&materials_entry(), &terrain_entry(2, &[])])),
        []
    );
}

#[test]
fn a_terrain_with_no_material_table_is_refused() {
    assert_eq!(
        refusals(&manifest_of(&[&terrain_entry(2, &[])])),
        [RefusalReason::TerrainWithoutMaterials]
    );
}

#[test]
fn two_source_terrain_sections_are_refused_naming_both_whatever_their_grids() {
    let grid = "7c9e6679-7425-40de-944b-e07fc1f90ae7";
    let on_grid = format!(r#"{{ "algorithm_version": 0, "grid": "{grid}" }}"#);
    // A derived terrain section is an alternative encoding of its source, so
    // it isn't a second terrain.
    let derived = format!(r#"[{{ "section": 2, "hash": "{HASH}" }}]"#);
    let manifest = manifest_of(&[
        &materials_entry(),
        &terrain_entry(2, &[]),
        &terrain_entry(3, &[("attributes", &on_grid), ("required", "false")]),
        &terrain_entry(4, &[("sources", &derived), ("required", "false")]),
    ]);
    assert_eq!(
        refusals(&manifest),
        [RefusalReason::TwoTerrainSections {
            sections: vec![2, 3]
        }]
    );
    let manifest = manifest_of(&[
        &materials_entry(),
        &terrain_entry(2, &[]),
        &terrain_entry(5, &[]),
        &terrain_entry(7, &[]),
    ]);
    assert_eq!(
        refusals(&manifest),
        [RefusalReason::TwoTerrainSections {
            sections: vec![2, 5, 7]
        }]
    );
}

#[test]
fn a_material_table_is_required_beside_a_terrain_whatever_it_says() {
    // Optional by its flag, and in an encoding no reader knows.
    let table = entry(
        1,
        "bvw:materials",
        &format!(
            r#""encoding": "x", "compression": "none", "required": false,
               "part": {{ "hash": "{HASH}", "size": 1 }}"#
        ),
    );
    let unusable = RefusalReason::UnusableSection {
        section: 1,
        kind: "bvw:materials".into(),
        blockers: vec![SectionBlocker::Encoding("x".into())],
    };
    assert_eq!(
        refusals(&manifest_of(&[&table, &terrain_entry(2, &[])])),
        [unusable]
    );
    // Without a terrain or voxels, nothing needs the table.
    assert_eq!(refusals(&manifest_of(&[&table])), []);
}

#[test]
fn a_terrain_in_another_encoding_with_keys_or_on_another_grid_cannot_be_used() {
    let grid = "7c9e6679-7425-40de-944b-e07fc1f90ae7";
    let on_grid = format!(r#"{{ "algorithm_version": 0, "grid": "{grid}" }}"#);
    let index = format!(r#"{{ "layout": "flat", "hash": "{HASH}", "size": 1 }}"#);
    let cases = [
        (
            terrain_entry(2, &[("encoding", r#""bvw:terrain-binary""#)]),
            vec![SectionBlocker::Encoding("bvw:terrain-binary".into())],
        ),
        (
            terrain_entry(
                2,
                &[("part", "null"), ("keys", r#""region""#), ("index", &index)],
            ),
            vec![SectionBlocker::KeyType("region".into())],
        ),
        (
            terrain_entry(2, &[("attributes", &on_grid)]),
            vec![SectionBlocker::Grid(grid.into())],
        ),
    ];
    for (section, blockers) in cases {
        assert_eq!(
            refusals(&manifest_of(&[&materials_entry(), &section])),
            [RefusalReason::UnusableSection {
                section: 2,
                kind: "bvw:terrain".into(),
                blockers,
            }],
            "{section}"
        );
    }
}

/// Returns a painted map section entry of `id`, of the kind `kind` in the
/// encoding `encoding`, as every writer writes one, with `changes`
/// replacing its fields.
fn painted_map_entry(
    id: u64,
    kind: &str,
    encoding: &str,
    changes: &[(&str, &str)],
) -> String {
    let fields = vec![
        ("encoding", format!(r#""{encoding}""#)),
        ("compression", r#""none""#.to_string()),
        ("required", "false".to_string()),
        (
            "attributes",
            r#"{ "painted_map": "931461b5-dbf6-43dd-8a09-a303beb3a15a" }"#.to_string(),
        ),
        ("keys", r#""columns""#.to_string()),
        (
            "index",
            format!(r#"{{ "layout": "flat", "hash": "{HASH}", "size": 1 }}"#),
        ),
    ];
    changed_entry(id, kind, fields, changes)
}

#[test]
fn a_painted_map_section_is_read_keyed_by_columns_in_its_kinds_encoding() {
    use super::painted_maps::{CUE_MAP_KIND, VALUE_MAP_KIND};

    let part = format!(r#"{{ "hash": "{HASH}", "size": 1 }}"#);
    for (kind, encoding, other) in [
        (CUE_MAP_KIND, "bvw:cue-cells", "bvw:value-cells"),
        (VALUE_MAP_KIND, "bvw:value-cells", "bvw:cue-cells"),
    ] {
        // Each is required here, so that one a reader can't use refuses the
        // file and says why.
        let required = ("required", "true");
        let usable = painted_map_entry(3, kind, encoding, &[required]);
        let manifest =
            manifest_of(&[&materials_entry(), &terrain_entry(2, &[]), &usable]);
        assert_eq!(refusals(&manifest), [], "{kind}");

        let cases = [
            (
                painted_map_entry(
                    3,
                    kind,
                    encoding,
                    &[required, ("keys", r#""region""#)],
                ),
                SectionBlocker::KeyType("region".into()),
            ),
            (
                painted_map_entry(3, kind, encoding, &[required, ("keys", r#""name""#)]),
                SectionBlocker::KeyType("name".into()),
            ),
            (
                painted_map_entry(
                    3,
                    kind,
                    encoding,
                    &[
                        required,
                        ("keys", "null"),
                        ("index", "null"),
                        ("part", &part),
                    ],
                ),
                SectionBlocker::KeyType("none".into()),
            ),
            (
                painted_map_entry(3, kind, other, &[required]),
                SectionBlocker::Encoding(other.into()),
            ),
        ];
        for (section, blocker) in cases {
            let manifest =
                manifest_of(&[&materials_entry(), &terrain_entry(2, &[]), &section]);
            assert_eq!(
                refusals(&manifest),
                [RefusalReason::UnusableSection {
                    section: 3,
                    kind: kind.into(),
                    blockers: vec![blocker],
                }],
                "{section}"
            );
        }
    }
}

#[test]
fn nothing_in_the_manifest_refuses_a_file_over_its_painted_map_sections() {
    use super::painted_maps::{CUE_MAP_KIND, VALUE_MAP_KIND};

    let fixture = |name: &str| {
        let fixture = FIXTURES.iter().find(|fixture| fixture.name == name);
        (fixture.unwrap().content)()
    };
    let key = |x, z| ColumnsKey {
        position: IVec2::new(x, z),
        level: 3,
    };
    // A section of each kind, naming `map`, with one painted part, as a
    // writer would write it.
    let painted = |map: &'static str| {
        let mut cue_part = vec![0; 2 * 128 * 128];
        cue_part[0] = 1;
        let mut value_part = vec![0; 2 * 128 * 128];
        value_part[128 * 128] = 1;
        [
            (CUE_MAP_KIND, "bvw:cue-cells", cue_part),
            (VALUE_MAP_KIND, "bvw:value-cells", value_part),
        ]
        .map(|(kind, encoding, part)| builder::OwnedContent {
            kind,
            encoding,
            compression: Compression::None,
            required: false,
            attributes: vec![("painted_map", json!(map))],
            parts: OwnedParts::Columns(vec![(key(0, -8), part)]),
        })
    };
    let refusals_of = |content: &builder::WorldFileContent| {
        let files = builder::build(content);
        Manifest::parse(&files["manifest.json"]).unwrap().refusals()
    };

    // Beside a terrain whose settings list no painted map by this key.
    let mut content = fixture("terrain");
    content
        .owned
        .extend(painted("0f8b4c5e-6a8f-4f0e-9d3c-2b1a7e5d4c3b"));
    assert_eq!(refusals_of(&content), []);

    // In a file with no `bvw:terrain` section, with a material table and
    // without one.
    let mut content = fixture("materials");
    content
        .owned
        .extend(painted(crate::fixtures::CALM_VALUE_MAP));
    assert_eq!(refusals_of(&content), []);
    let content = builder::WorldFileContent {
        owned: painted(crate::fixtures::SKETCH_CUE_MAP).into(),
        ..Default::default()
    };
    assert_eq!(refusals_of(&content), []);
}

#[test]
fn a_material_table_lists_every_way_it_is_malformed() {
    let Err(reasons) = materials::parse(
        br#"{ "materials": [ { "id": 0, "name": "a" }, { "id": 0, "name": "b" },
              { "id": 1, "name": "a" }, { "name": "c" }, { "id": 5000000000, "name": "d" },
              { "id": 2, "name": 5 }, 7 ] }"#,
    ) else {
        panic!("a malformed table reads");
    };
    let entry = |material, problem| MaterialTableProblem::Entry { material, problem };
    let field = |field, expected, found: Option<serde_json::Value>| {
        MaterialEntryProblem::Field(BadField::new(field, expected, found.as_ref()))
    };
    assert_eq!(
        reasons,
        [
            MaterialTableProblem::IdTwice(0),
            MaterialTableProblem::NameTwice("a".into()),
            entry(
                MaterialName::Name("c".into()),
                field("id", Expected::MaterialId, None)
            ),
            entry(
                MaterialName::Name("d".into()),
                field("id", Expected::MaterialId, Some(json!(5000000000u64)))
            ),
            entry(
                MaterialName::Place(5),
                field("name", Expected::String, Some(json!(5)))
            ),
            entry(MaterialName::Place(6), MaterialEntryProblem::NotObject),
        ]
        .map(RefusalReason::MalformedMaterialTable)
    );
    for (table, problem) in [
        (
            &br#"{ "materials": "#[..],
            MaterialTableProblem::NotJson(JsonError {
                line: 1,
                column: 15,
                ends_early: true,
            }),
        ),
        (
            br#"{ "materials": {} }"#,
            MaterialTableProblem::Field(BadField::new(
                "materials",
                Expected::Array,
                Some(&json!({})),
            )),
        ),
    ] {
        assert_eq!(
            materials::parse(table).err(),
            Some(vec![RefusalReason::MalformedMaterialTable(problem)])
        );
    }
}

#[test]
fn material_properties_are_read_as_suggestions_with_a_warning_for_each_one_changed() {
    let table = materials::parse(
        br#"{ "materials": [
              { "id": 0, "name": "stone" },
              { "id": 1, "name": "sun", "emission": 40, "light_color": [2.0, 1.0, 0.0] },
              { "id": 2, "name": "ember", "emission": -3, "light_color": [0.5, -1.0, 0.25] },
              { "id": 3, "name": "glow", "emission": 7.5, "light_color": [0, 0, 0] },
              { "id": 4, "name": "odd", "emission": "bright", "light_color": [1, 2] }
            ] }"#,
    )
    .unwrap();
    let read: Vec<_> = table
        .entries()
        .iter()
        .map(|entry| (entry.name(), entry.emission(), entry.light_color()))
        .collect();
    assert_eq!(
        read,
        [
            ("stone", None, None),
            ("sun", Some(15.0), Some([1.0, 0.5, 0.0])),
            ("ember", Some(0.0), Some([1.0, 0.0, 0.5])),
            ("glow", Some(7.5), Some([0.0, 0.0, 0.0])),
            ("odd", None, None),
        ]
    );
    let warned = |name: &str| {
        table
            .readings()
            .iter()
            .filter(|reading| reading.to_string().contains(&format!("\"{name}\"")))
            .count()
    };
    assert_eq!(
        [
            warned("stone"),
            warned("sun"),
            warned("ember"),
            warned("glow"),
            warned("odd")
        ],
        [0, 1, 2, 0, 2]
    );
}

#[test]
fn the_materials_fixture_reads_the_suggestions_of_its_lamp() {
    let files = read_fixture("materials");
    let manifest = Manifest::parse(&files["manifest.json"]).unwrap();
    let SectionContent::Unkeyed(part) = &manifest.sections[0].content else {
        panic!("the material table is keyed");
    };
    let table = materials::parse(object(&files, part.part_path(), part)).unwrap();
    assert_eq!(table.readings(), []);
    let lamp = &table.entries()[1];
    assert_eq!(
        (lamp.id(), lamp.name(), lamp.emission(), lamp.light_color()),
        (7, "lamp", Some(12.0), Some([1.0, 0.6, 0.2]))
    );
    assert_eq!(
        lamp.other_fields()["mygame:flicker"],
        serde_json::Value::Bool(true)
    );
    let stone = &table.entries()[0];
    assert_eq!((stone.emission(), stone.light_color()), (None, None));
}

#[test]
fn the_terrain_fixture_holds_one_required_terrain_whose_part_has_every_top_level_field() {
    let files = read_fixture("terrain");
    let manifest = Manifest::parse(&files["manifest.json"]).unwrap();
    let terrains: Vec<_> = manifest
        .sections
        .iter()
        .filter(|entry| entry.kind == crate::TERRAIN_KIND)
        .collect();
    let [terrain] = terrains[..] else {
        panic!("the fixture holds {} terrain sections", terrains.len());
    };
    assert_eq!(
        (
            terrain.encoding.as_str(),
            terrain.compression.as_str(),
            terrain.required,
            terrain.sources().len(),
        ),
        ("application/json", "none", true, 0)
    );
    assert_eq!(
        Value::Object(terrain.attributes().clone()),
        json!({ "algorithm_version": 0 })
    );
    let SectionContent::Unkeyed(part) = &terrain.content else {
        panic!("the terrain section is keyed");
    };
    let bytes = object(&files, part.part_path(), part);
    let Ok(Value::Object(settings)) = serde_json::from_slice(bytes) else {
        panic!("the part isn't a JSON object");
    };
    // The top level of the page of `bvw:terrain`, each with its JSON type.
    let fields = [
        ("base_height", "number"),
        ("base_material", "integer"),
        ("seed", "string"),
        ("sea_level", "number"),
        ("rectangle", "object"),
        ("fill", "string"),
        ("fill_height", "number"),
        ("fill_margin", "number"),
        ("water", "object"),
        ("noise_fields", "array"),
        ("painted_maps", "array"),
        ("stack", "array"),
        ("soil_layers", "array"),
        ("material_rules", "array"),
        ("cave_carvers", "array"),
        ("water_guides", "array"),
    ];
    let type_of = |value: &Value| match value {
        Value::Number(number) if number.is_u64() || number.is_i64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Object(_) => "object",
        Value::Array(_) => "array",
        _ => "other",
    };
    for (field, expected) in fields {
        let value = settings
            .get(field)
            .unwrap_or_else(|| panic!("`{field}` is missing"));
        assert_eq!(type_of(value), expected, "`{field}`");
    }
    // Written by the JSON part encoder, so its keys are sorted.
    assert_eq!(bytes, crate::encode::json_part(&settings));
}

/// Reads the one section of the kind `kind` in the fixture `name`, checks
/// that it is written as its page tells writers to, beside the material
/// table and the `bvw:terrain` section of the `terrain` fixture, and
/// returns its `painted_map` and each of its parts after decompression, by
/// key, sorted by level, then z, then x.
fn painted_map_fixture(
    name: &str,
    kind: &str,
    encoding: &str,
) -> (Value, u32, Vec<(ColumnsKey, Vec<u8>)>) {
    let files = read_fixture(name);
    let manifest = Manifest::parse(&files["manifest.json"]).unwrap();
    let terrain = read_fixture("terrain");
    let terrain = Manifest::parse(&terrain["manifest.json"]).unwrap();
    let (painted, others): (Vec<_>, Vec<_>) = manifest
        .sections
        .iter()
        .partition(|entry| entry.kind == kind);
    assert_eq!(
        others,
        terrain.sections.iter().collect::<Vec<_>>(),
        "{name}"
    );
    let [section] = painted[..] else {
        panic!("{name} holds {} sections of {kind}", painted.len());
    };
    assert_eq!(
        (
            section.encoding.as_str(),
            section.compression.as_str(),
            section.required,
            section.sources().len(),
        ),
        (encoding, "none", false, 0),
        "{name}"
    );
    let SectionContent::Keyed { keys, index, .. } = &section.content else {
        panic!("{name}: the painted map section is unkeyed");
    };
    assert_eq!(keys, "columns", "{name}");
    let index = ColumnsIndex::parse(object(&files, index.index_path(), index)).unwrap();
    let mut parts: Vec<_> = index
        .parts()
        .map(|(key, part)| (key, object(&files, part.part_path(), &part).to_vec()))
        .collect();
    parts.sort_by_key(|(key, _)| (key.level, key.position.y, key.position.x));

    // A part at the origin, one at a negative position, and one wholly
    // beyond the settings' rectangle.
    let terrain = manifest
        .sections
        .iter()
        .find(|entry| entry.kind == crate::TERRAIN_KIND)
        .unwrap();
    let SectionContent::Unkeyed(part) = &terrain.content else {
        panic!("{name}: the terrain section is keyed");
    };
    let settings: Value =
        serde_json::from_slice(object(&files, part.part_path(), part)).unwrap();
    let corner = |end: &str| {
        let corner = &settings["rectangle"][end];
        let axis = |axis: &str| corner[axis].as_i64().unwrap() as i32;
        IVec2::new(axis("x"), axis("z"))
    };
    let (from, to) = (corner("from"), corner("to"));
    let beyond = |key: &ColumnsKey| {
        let range = super::geometry::columns_range(*key, manifest.region_edge);
        let min = IVec2::new(range.min.x, range.min.z);
        let max = IVec2::new(range.max.x, range.max.z);
        max.cmple(from).any() || min.cmpge(to).any()
    };
    let keys: Vec<_> = parts.iter().map(|(key, _)| *key).collect();
    assert!(keys.iter().any(|key| key.position == IVec2::ZERO), "{name}");
    assert!(
        keys.iter().any(|key| key.position.cmplt(IVec2::ZERO).any()),
        "{name}"
    );
    assert!(keys.iter().any(beyond), "{name}");

    let attributes = Value::Object(section.attributes().clone());
    (attributes, manifest.region_edge, parts)
}

/// Returns the key of the level-3 region of columns at `[x, z]`.
fn level_3(x: i32, z: i32) -> ColumnsKey {
    ColumnsKey {
        position: IVec2::new(x, z),
        level: 3,
    }
}

#[test]
fn the_cue_map_fixture_decodes_every_part_to_its_painted_cells() {
    use super::painted_maps::{CUE_MAP_KIND, CueCell, CueCells};

    let (attributes, edge, parts) =
        painted_map_fixture("terrain-cue-map", CUE_MAP_KIND, "bvw:cue-cells");
    // Sketch, of the `terrain` fixture's settings.
    assert_eq!(
        attributes,
        json!({ "painted_map": "8d1b8bb6-d59f-4b28-a770-4cb334e519d8" })
    );
    let keys: Vec<_> = parts.iter().map(|(key, _)| *key).collect();
    assert_eq!(keys, [level_3(-8, -8), level_3(0, 0), level_3(16, 0)]);

    // Mountains, Hills, Flatland, Lake and Sea are slots 1 to 5.
    let cell = |slot, level| CueCell { slot, level };
    let expected = [
        (level_3(-8, -8), (0, 0), cell(1, 64)),
        (level_3(-8, -8), (127, 127), cell(4, 255)),
        (level_3(0, 0), (0, 0), cell(1, 255)),
        (level_3(0, 0), (1, 0), cell(2, 0)),
        (level_3(0, 0), (64, 32), cell(3, 128)),
        (level_3(16, 0), (0, 0), cell(5, 255)),
        (level_3(16, 0), (127, 127), cell(5, 0)),
    ];
    let mut painted = Vec::new();
    for (key, bytes) in &parts {
        let cells = CueCells::decode(bytes, edge).unwrap();
        assert!(cells.is_painted(), "{key:?}");
        for (i, j) in (0..edge * edge).map(|at| (at % edge, at / edge)) {
            let read = cells.cell(UVec2::new(i, j));
            if read != CueCell::UNPAINTED {
                painted.push((*key, (i, j), read));
            }
        }
    }
    assert_eq!(painted, expected);
}

#[test]
fn the_value_map_fixture_decodes_every_part_to_its_painted_cells() {
    use super::painted_maps::{VALUE_MAP_KIND, ValueCells};

    let (attributes, edge, parts) =
        painted_map_fixture("terrain-value-map", VALUE_MAP_KIND, "bvw:value-cells");
    // Calm, of the `terrain` fixture's settings.
    assert_eq!(
        attributes,
        json!({ "painted_map": "931461b5-dbf6-43dd-8a09-a303beb3a15a" })
    );
    let keys: Vec<_> = parts.iter().map(|(key, _)| *key).collect();
    assert_eq!(keys, [level_3(-8, -8), level_3(0, 0), level_3(16, 0)]);

    let expected = [
        (level_3(-8, -8), (0, 0), 256),
        (level_3(-8, -8), (127, 127), 1),
        (level_3(0, 0), (0, 0), 65535),
        (level_3(0, 0), (1, 0), 1),
        (level_3(0, 0), (64, 32), 32768),
        (level_3(16, 0), (0, 0), 65535),
    ];
    let mut painted = Vec::new();
    for (key, bytes) in &parts {
        let cells = ValueCells::decode(bytes, edge).unwrap();
        assert!(cells.is_painted(), "{key:?}");
        for (i, j) in (0..edge * edge).map(|at| (at % edge, at / edge)) {
            let value = cells.value(UVec2::new(i, j));
            if value != 0 {
                painted.push((*key, (i, j), value));
            }
        }
    }
    assert_eq!(painted, expected);
}

/// Reads the fixture `name`, checks that it holds the sections of the
/// `terrain` fixture, the painted map section of the `terrain-cue-map` and
/// the `terrain-value-map` fixtures, and one section of `kind`, fresh,
/// optional and deflated, in the precomputed terrain's role, built from all
/// three, and returns its manifest, its files and the section's ID.
fn precomputed_fixture(name: &str, kind: &str) -> (Manifest, WrittenFiles, u64) {
    let files = read_fixture(name);
    let manifest = Manifest::parse(&files["manifest.json"]).unwrap();
    let hashes = |fixture: &str| -> Vec<ObjectHash> {
        let files = read_fixture(fixture);
        let manifest = Manifest::parse(&files["manifest.json"]).unwrap();
        manifest
            .sections()
            .iter()
            .map(|entry| entry.hash())
            .collect()
    };
    let [terrain @ .., cue_map] = &hashes("terrain-cue-map")[..] else {
        unreachable!()
    };
    assert_eq!(terrain, hashes("terrain"));
    let value_map = *hashes("terrain-value-map").last().unwrap();
    let sources = [terrain[1], *cue_map, value_map];
    let sections: Vec<_> = manifest
        .sections()
        .iter()
        .map(|entry| entry.hash())
        .collect();
    assert_eq!(
        sections[..4],
        [terrain[0], terrain[1], *cue_map, value_map],
        "{name}"
    );
    let [.., section] = manifest.sections() else {
        unreachable!()
    };
    assert_eq!(
        (
            section.id(),
            section.kind(),
            section.compression(),
            section.is_required(),
            section.derivation(),
        ),
        (
            5,
            kind,
            "deflate",
            false,
            Some(Derivation {
                role: Some(DerivedRole::PrecomputedTerrain),
                fresh: true
            })
        ),
        "{name}"
    );
    let recorded: Vec<_> = section
        .sources()
        .iter()
        .map(|source| (source.section(), source.hash()))
        .collect();
    assert_eq!(
        recorded,
        [2, 3, 4].into_iter().zip(sources).collect::<Vec<_>>()
    );
    assert_eq!(section.blockers(), [], "{name}");
    (manifest, files, 5)
}

#[test]
fn the_columns_fixture_decodes_every_part_to_its_planes() {
    use super::precomputed_terrain::column_planes::ColumnPlanes;
    use super::precomputed_terrain::{COLUMNS_KIND, PlaneLists, Precomputed};

    let (manifest, files, id) = precomputed_fixture("terrain-columns", COLUMNS_KIND);
    let section = manifest.section(id).unwrap();
    assert_eq!(
        Value::Object(section.attributes().clone()),
        json!({
            "planes": [
                "surface", "slope", "distance_to_water", "water_kind", "water_level",
                "flow", "cave_shield_from", "cave_shield_to", "river_offset_x",
                "river_offset_z"
            ],
            "fields": ["2b3f8618-0b81-4611-a234-82419c6242fd"],
            "cue_readings": [
                { "cue": "fbce29fa-fda9-4c92-b328-b15c2f8e467f", "reading": "weight" }
            ],
            "value_maps": ["931461b5-dbf6-43dd-8a09-a303beb3a15a"],
            "top_level": 1,
            "made_by": "0.1.0"
        })
    );
    let found = manifest.precomputed_terrain_for(2);
    assert!(matches!(found.columns, Precomputed::Fresh(entry) if entry.id() == id));
    assert_eq!(found.hint_bounds, Precomputed::Missing);

    let lists = PlaneLists::read(section).unwrap();
    let SectionContent::Keyed { keys, index, .. } = section.content() else {
        panic!("the columns section is unkeyed");
    };
    assert_eq!(keys, "columns");
    let index = ColumnsIndex::parse(object(&files, index.index_path(), index)).unwrap();
    let mut parts: Vec<_> = index
        .parts()
        .map(|(key, part)| {
            let stored = object(&files, part.part_path(), &part).to_vec();
            let bytes = Compression::Deflate.decompress(stored, usize::MAX).unwrap();
            (key, ColumnPlanes::decode(&bytes, 128, &lists).unwrap())
        })
        .collect();
    parts.sort_by_key(|(key, _)| (key.level, key.position.y, key.position.x));
    let key = |x, z, level| ColumnsKey {
        position: IVec2::new(x, z),
        level,
    };
    let keys: Vec<_> = parts.iter().map(|(key, _)| *key).collect();
    assert_eq!(keys, [key(-1, -2, 0), key(0, 0, 0), key(-8, -8, 1)]);

    // Cells, each with its 13 values in the order of the planes: surface,
    // slope, distance to water, water kind, water level, flow, the cave
    // shield's range, the river's offset, Snowline, Mountains' weight and
    // Calm. `A` is absent.
    const A: Option<i32> = None;
    let cells = [
        (
            key(0, 0, 0),
            (0, 0),
            [Some(10240), Some(0), Some(25), Some(0), A, Some(0), A, A],
            [0, 0, -32768, 0, 0],
        ),
        (
            key(0, 0, 0),
            (8, 0),
            [
                Some(10496),
                Some(2048),
                Some(8),
                Some(1),
                Some(0),
                Some(0),
                A,
                A,
            ],
            [0, 0, -32472, 2032, 0],
        ),
        (
            key(0, 0, 0),
            (16, 8),
            [
                Some(10624),
                Some(6144),
                Some(7),
                Some(3),
                Some(2072),
                Some(9),
                Some(4480),
                Some(9600),
            ],
            [0, 0, -32088, 2032, 1016],
        ),
        (
            key(-1, -2, 0),
            (0, 0),
            [
                Some(10240),
                Some(18176),
                Some(25),
                Some(0),
                A,
                Some(0),
                Some(4096),
                Some(9216),
            ],
            [0, 0, 25217, 32512, 127],
        ),
        (
            key(-1, -2, 0),
            (127, 127),
            [
                Some(12272),
                Some(13312),
                Some(16),
                Some(2),
                Some(3072),
                Some(0),
                Some(6128),
                Some(11248),
            ],
            [0, 0, 31313, 32512, 16256],
        ),
        (
            key(-8, -8, 1),
            (0, 0),
            [
                Some(-22528),
                Some(23040),
                Some(25),
                Some(0),
                A,
                Some(0),
                A,
                A,
            ],
            [0, 0, 2, 0, 1016],
        ),
        // A river's column, at x = −2021 and z = −2047, one along x and z
        // from the cell's minimum corner.
        (
            key(-8, -8, 1),
            (13, 0),
            [
                Some(-21680),
                Some(6912),
                Some(10),
                Some(3),
                Some(2076),
                Some(27),
                Some(-27824),
                Some(-22704),
            ],
            [1, 1, 1012, 6604, 1143],
        ),
    ];
    for (key, (i, j), first, rest) in cells {
        let planes = &parts.iter().find(|(part, _)| *part == key).unwrap().1;
        let values: Vec<_> = planes
            .planes()
            .iter()
            .map(|(_, plane)| plane.value(UVec2::new(i, j)))
            .collect();
        let expected: Vec<_> = first.into_iter().chain(rest.map(Some)).collect();
        assert_eq!(values, expected, "cell ({i}, {j}) of {key:?}");
    }
    // Every plane whose values can be absent has some absent, and at level
    // 0 every river offset is 0.
    for (key, planes) in &parts {
        for (name, plane) in planes.planes() {
            let absent = plane.has_absent();
            let can_be =
                matches!(name, PlaneName::BuiltIn(plane) if plane.can_be_absent());
            assert_eq!(absent, can_be, "{name:?} of {key:?}");
        }
    }
    let offsets = |key| {
        let planes = &parts.iter().find(|(part, _)| *part == key).unwrap().1;
        let offset = planes.plane(&BuiltInPlane::RiverOffsetX.into()).unwrap();
        offset.values().iter().any(|value| *value != Some(0))
    };
    assert!(!offsets(key(0, 0, 0)) && !offsets(key(-1, -2, 0)));
    assert!(offsets(key(-8, -8, 1)));
}

#[test]
fn the_hint_bounds_fixture_decodes_to_every_chunk_column_of_the_rectangle_at_two_levels()
{
    use super::precomputed_terrain::hint_bounds::{BoundsPlane, HintBounds};
    use super::precomputed_terrain::{HINT_BOUNDS_KIND, Precomputed, planes_of};

    let (manifest, files, id) =
        precomputed_fixture("terrain-hint-bounds", HINT_BOUNDS_KIND);
    let section = manifest.section(id).unwrap();
    assert_eq!(
        Value::Object(section.attributes().clone()),
        json!({
            "planes": [
                "highest_surface", "lowest_surface", "highest_water_top",
                "lowest_water_top", "base_top"
            ],
            "made_by": "0.1.0"
        })
    );
    let found = manifest.precomputed_terrain_for(2);
    assert!(matches!(found.hint_bounds, Precomputed::Fresh(entry) if entry.id() == id));
    assert_eq!(found.columns, Precomputed::Missing);

    let SectionContent::Unkeyed(part) = section.content() else {
        panic!("the hint bounds section is keyed");
    };
    let stored = object(&files, part.part_path(), part).to_vec();
    let bytes = Compression::Deflate.decompress(stored, usize::MAX).unwrap();
    let bounds = HintBounds::decode(&bytes, &planes_of(section).unwrap()).unwrap();
    let [level_0, level_1] = bounds.levels() else {
        panic!("two levels");
    };
    // The rectangle runs from −2048 to 2048 on both axes: 128 chunk columns
    // of 32 on each side at level 0, and 64 of 64 at level 1.
    assert_eq!(
        (level_0.first(), level_0.counts()),
        (IVec2::splat(-64), UVec2::splat(128))
    );
    assert_eq!(
        (level_1.first(), level_1.counts()),
        (IVec2::splat(-32), UVec2::splat(64))
    );
    let names: Vec<_> = level_0.planes().iter().map(|(name, _)| *name).collect();
    assert_eq!(names, BoundsPlane::ALL);

    // Chunk columns by their position, each with its five bounds.
    const A: Option<i32> = None;
    let level_0_bounds = [
        ((-64, -64), [Some(48), Some(40), Some(0), Some(0), Some(32)]),
        ((-49, 0), [Some(48), Some(40), Some(0), A, Some(32)]),
        ((-2, -1), [Some(59), Some(18), Some(12), Some(12), Some(10)]),
        ((1, 1), [Some(60), Some(21), A, A, Some(13)]),
        ((63, 63), [Some(48), Some(40), A, A, Some(32)]),
    ];
    let level_1_bounds = [
        ((-1, -1), [Some(61), Some(18), Some(12), A, Some(10)]),
        ((0, 0), [Some(61), Some(20), A, A, Some(12)]),
        ((-25, 0), [Some(48), Some(40), Some(0), A, Some(32)]),
        ((-26, 5), [Some(48), Some(40), Some(0), Some(0), Some(32)]),
    ];
    for (level, expected) in [(level_0, &level_0_bounds[..]), (level_1, &level_1_bounds)]
    {
        for &((x, z), bounds) in expected {
            let place = (IVec2::new(x, z) - level.first()).as_uvec2();
            let read =
                BoundsPlane::ALL.map(|name| level.plane(name).unwrap().value(place));
            assert_eq!(
                read,
                bounds,
                "chunk column [{x}, {z}] of {:?}",
                level.first()
            );
        }
    }
}

#[test]
fn a_file_holding_both_precomputed_sections_finds_each_fresh() {
    use super::fixtures::FIXTURES;
    use super::precomputed_terrain::{Precomputed, PrecomputedSections};

    let content =
        |name: &str| (FIXTURES.iter().find(|f| f.name == name).unwrap().content)();
    let mut both = content("terrain-columns");
    both.derived.extend(content("terrain-hint-bounds").derived);
    let files = builder::build(&both);
    check_reads_cleanly("both", &files);
    let manifest = Manifest::parse(&files["manifest.json"]).unwrap();
    let PrecomputedSections {
        columns,
        hint_bounds,
    } = manifest.precomputed_terrain_for(2);
    assert!(matches!(columns, Precomputed::Fresh(entry) if entry.id() == 5));
    assert!(matches!(hint_bounds, Precomputed::Fresh(entry) if entry.id() == 6));
    assert_eq!(manifest.refusals(), []);
}

/// The manifest of the worked example of the envelope page, byte for byte.
const ENVELOPE_EXAMPLE: &str = r#"{
  "format_version": 1,
  "hash_algorithm": "blake3",
  "region_edge": 64,
  "sections": [
    { "id": 1, "kind": "bvw:materials", "encoding": "application/json", "compression": "none",
      "required": true,
      "part": { "hash": "595a5448919c4e9e7f0d2a9aa3c8bace90bf3b6df0e41f2796606c01f75a05e0", "size": 65 } },
    { "id": 2, "kind": "bvw:voxels", "encoding": "bvw:paletted", "compression": "none",
      "required": true, "keys": "region",
      "index": { "layout": "flat", "hash": "2ed962a5ec28c48ada784a75ebb4118f72d52691f440b2ab8771aad38fdaf460", "size": 126 },
      "mygame:note": "hand-built" },
    { "id": 3, "kind": "bvw:fill-hints", "encoding": "bvw:hint-table", "compression": "none",
      "required": false,
      "sources": [{ "section": 2, "hash": "e80c31d2680d9892c25cf1dda839c1fdd271bb92199b07674ac2565adf1d40ed" }],
      "part": { "hash": "c33b2aa57688f4df46bcb9b49da27866d0ae19e076056387ba12fede67b64223", "size": 13 } }
  ]
}
"#;

#[test]
fn the_section_hashes_of_the_envelope_example_are_those_its_page_gives() {
    let entry: serde_json::Value = serde_json::from_str(
        r#"{ "id": 2, "kind": "bvw:voxels", "encoding": "bvw:paletted", "compression": "none",
             "required": true, "keys": "region",
             "index": { "layout": "flat", "hash": "2ed962a5ec28c48ada784a75ebb4118f72d52691f440b2ab8771aad38fdaf460", "size": 126 },
             "mygame:note": "hand-built" }"#,
    )
    .unwrap();
    assert_eq!(
        section_hash::hashed_form(entry.as_object().unwrap()),
        r#"{"compression":"none","encoding":"bvw:paletted","index":{"hash":"2ed962a5ec28c48ada784a75ebb4118f72d52691f440b2ab8771aad38fdaf460","layout":"flat","size":126},"keys":"region","kind":"bvw:voxels","required":true}"#
    );

    let manifest = Manifest::parse(ENVELOPE_EXAMPLE.as_bytes()).unwrap();
    let hashes: Vec<String> = manifest
        .sections
        .iter()
        .map(|entry| entry.hash.to_string())
        .collect();
    assert_eq!(
        hashes,
        [
            "fe3a6f2cc3419df6c328fc9df27817bd95607d4b11db3354bedc9034601f65e4",
            "e80c31d2680d9892c25cf1dda839c1fdd271bb92199b07674ac2565adf1d40ed",
            "8e29f8b6d6e6b632d866890676720986595fb45e44a4e0ea142d1fb1605f51c9",
        ]
    );
}

#[test]
fn the_canonical_form_sorts_keys_by_utf_16_and_writes_numbers_and_strings_as_ecmascript_does()
 {
    let value: serde_json::Value = serde_json::from_str(
        r#"{ "": 1, "𐀀": 2, "b": [1.0, -0.0, 1e21, 1e-7, 0.000001,
             123.456, 1.5e22, 9007199254740993, -12, 100],
             "a": "tab\t quote\" slash\\ nul\u0000 del\u007f é   /",
             "c": { "z": null, "y": true, "x": false } }"#,
    )
    .unwrap();
    assert_eq!(
        section_hash::canonical(&value),
        concat!(
            r#"{"a":"tab\t quote\" slash\\ nul\u0000 del"#,
            "\u{7f} é \u{2028} /\",",
            r#""b":[1,0,1e+21,1e-7,0.000001,123.456,1.5e+22,9007199254740992,-12,100],"#,
            r#""c":{"x":false,"y":true,"z":null},"#,
            "\"\u{10000}\":2,\"\u{e000}\":1}"
        )
    );
}

#[test]
fn the_section_hash_rounds_halfway_values_to_even_as_ecmascript_does() {
    let entry: Value = serde_json::from_str(
        r#"{"id":7,"attributes":{"game:offset":[1000000000000000.25,-1000000000000000.75]}}"#,
    ).unwrap();
    let canonical =
        br#"{"attributes":{"game:offset":[1000000000000000.2,-1000000000000000.8]}}"#;
    assert_eq!(
        section_hash::of(entry.as_object().unwrap()),
        ObjectHash::of(canonical)
    );
}

#[test]
fn the_section_hash_leaves_out_the_id_and_namespaced_fields_but_keeps_namespaced_attributes()
 {
    let hash_of = |entry: &str| {
        let manifest = Manifest::parse(manifest_of(&[entry]).as_bytes()).unwrap();
        manifest.sections[0].hash
    };
    let plain = hash_of(&voxels_entry(2, &[]));
    assert_eq!(plain, hash_of(&voxels_entry(7, &[])));
    assert_eq!(
        plain,
        hash_of(&voxels_entry(2, &[("mygame:note", "\"x\"")]))
    );
    assert_ne!(
        plain,
        hash_of(&voxels_entry(2, &[("compression", "\"none\"")]))
    );
    assert_ne!(
        hash_of(&voxels_entry(2, &[("attributes", r#"{ "mygame:a": 1 }"#)])),
        hash_of(&voxels_entry(2, &[("attributes", r#"{ "mygame:a": 2 }"#)])),
    );
}

/// Returns a derived entry of `id` and `kind`, unkeyed, built from `sources`,
/// each a section ID and the section hash it recorded.
fn derived_entry(id: u64, kind: &str, sources: &[(u64, String)], extra: &str) -> String {
    let encoding = match kind {
        "bvw:fill-hints" => "bvw:hint-table",
        "bvw:coarse-voxels" | "bvw:voxels" => "bvw:paletted",
        "bvw:terrain-columns" => "bvw:column-planes",
        "bvw:terrain-hint-bounds" => "bvw:hint-bounds",
        _ => "x",
    };
    let index = format!(r#"{{ "layout": "flat", "hash": "{HASH}", "size": 1 }}"#);
    let content = match kind {
        "bvw:coarse-voxels" | "bvw:voxels" => {
            format!(r#""keys": "region", "index": {index}"#)
        }
        "bvw:terrain-columns" => format!(r#""keys": "columns", "index": {index}"#),
        _ => format!(r#""part": {{ "hash": "{HASH}", "size": 1 }}"#),
    };
    let sources: Vec<String> = sources
        .iter()
        .map(|(section, hash)| format!(r#"{{ "section": {section}, "hash": "{hash}" }}"#))
        .collect();
    entry(
        id,
        kind,
        &format!(
            r#""encoding": "{encoding}", "compression": "none", "required": false,
               "sources": [{}], {content}{extra}"#,
            sources.join(", ")
        ),
    )
}

#[test]
fn marker_sections_read_the_source_even_when_an_alternative_encoding_is_fresh() {
    use super::manifest::{SectionEntry, SectionSource};

    let mut manifest = Manifest::new(32768).unwrap();
    let marker = |id| {
        SectionEntry::new(
            id,
            markers::KIND,
            "application/json",
            "none",
            false,
            SectionContent::Unkeyed(ObjectRef {
                hash: ObjectHash::of(b"{}"),
                size: 2,
            }),
        )
    };
    let source = marker(1);
    let mut alternative = marker(2);
    alternative.set_sources(vec![SectionSource::new(1, source.hash())]);
    manifest.push_section(source).unwrap();
    manifest.push_section(alternative).unwrap();
    assert!(manifest.section(2).unwrap().derivation().unwrap().fresh);
    assert_eq!(
        manifest
            .marker_sections()
            .map(SectionEntry::id)
            .collect::<Vec<_>>(),
        [1]
    );
}

#[test]
fn a_derived_section_has_a_role_by_its_kind_and_sources_and_is_fresh_while_their_hashes_match()
 {
    let voxels = voxels_entry(2, &[]);
    let voxels_hash = Manifest::parse(manifest_of(&[&voxels]).as_bytes())
        .unwrap()
        .sections[0]
        .hash
        .to_string();
    let current = || vec![(2, voxels_hash.clone())];
    let manifest = manifest_of(&[
        &materials_entry(),
        &voxels,
        &derived_entry(3, "bvw:fill-hints", &current(), ""),
        &derived_entry(4, "bvw:fill-hints", &[(2, HASH.into())], ""),
        &derived_entry(5, "bvw:fill-hints", &[(9, voxels_hash.clone())], ""),
        &derived_entry(6, "bvw:coarse-voxels", &current(), ""),
        &derived_entry(7, "bvw:voxels", &current(), ""),
        &derived_entry(
            8,
            "bvw:fill-hints",
            &[(2, voxels_hash.clone()), (2, voxels_hash.clone())],
            "",
        ),
        &derived_entry(9, "mygame:sky", &current(), ""),
        &derived_entry(10, "bvw:fill-hints", &[(1, HASH.into())], ""),
    ]);
    let manifest = Manifest::parse(manifest.as_bytes()).unwrap();
    let derivations: Vec<_> = manifest
        .sections
        .iter()
        .map(|entry| (entry.id, entry.derivation))
        .collect();
    let derived = |role, fresh| Some(Derivation { role, fresh });
    assert_eq!(
        derivations,
        [
            (1, None),
            (2, None),
            (3, derived(Some(DerivedRole::FillHints), true)),
            (4, derived(Some(DerivedRole::FillHints), false)),
            (5, derived(None, false)),
            (6, derived(Some(DerivedRole::CoarseCopies), true)),
            (7, derived(Some(DerivedRole::AlternativeEncoding), true)),
            (8, derived(None, true)),
            (9, derived(None, true)),
            (10, derived(None, false)),
        ]
    );
    assert_eq!(manifest.fill_hints_for(2).map(|entry| entry.id), Some(3));
}

#[test]
fn the_fill_hints_of_the_voxels_are_the_first_fresh_usable_ones_whatever_grid_they_name()
{
    let voxels = voxels_entry(2, &[]);
    let voxels_hash = Manifest::parse(manifest_of(&[&voxels]).as_bytes())
        .unwrap()
        .sections[0]
        .hash
        .to_string();
    let current = vec![(2, voxels_hash)];
    let other_grid =
        r#", "attributes": { "grid": "7c9e6679-7425-40de-944b-e07fc1f90ae7" }"#;
    let stale = derived_entry(3, "bvw:fill-hints", &[(2, HASH.into())], "");
    let unusable =
        derived_entry(4, "bvw:fill-hints", &current, "").replace("\"none\"", "\"zstd\"");
    let on_another_grid = derived_entry(5, "bvw:fill-hints", &current, other_grid);
    let manifest = manifest_of(&[
        &materials_entry(),
        &voxels,
        &stale,
        &unusable,
        &on_another_grid,
    ]);
    let manifest = Manifest::parse(manifest.as_bytes()).unwrap();
    let chosen = manifest.fill_hints_for(2).unwrap();
    assert_eq!(chosen.id, 5);
    assert_eq!(
        manifest.grid_of(chosen),
        None,
        "it takes the grid of its source"
    );
    assert!(manifest.fill_hints_for(1).is_none());

    let manifest = manifest_of(&[&materials_entry(), &voxels, &stale]);
    let manifest = Manifest::parse(manifest.as_bytes()).unwrap();
    assert!(
        manifest.fill_hints_for(2).is_none(),
        "a stale one is never read"
    );
}

/// Returns the section hashes of the sections of `entries`, by ID, as a
/// derived section records them.
fn section_hashes(entries: &[&str]) -> Vec<(u64, String)> {
    let manifest = Manifest::parse(manifest_of(entries).as_bytes()).unwrap();
    manifest
        .sections()
        .iter()
        .map(|entry| (entry.id(), entry.hash().to_string()))
        .collect()
}

/// Returns the sources of `ids`, recorded with their hashes in `hashes`.
fn sources_of(hashes: &[(u64, String)], ids: &[u64]) -> Vec<(u64, String)> {
    ids.iter()
        .map(|id| {
            hashes
                .iter()
                .find(|(section, _)| section == id)
                .unwrap()
                .clone()
        })
        .collect()
}

/// Returns the derivation of each section of `manifest` but the first
/// `skip`, by ID.
fn derivations(manifest: &str, skip: usize) -> Vec<(u64, Option<Derivation>)> {
    let manifest = Manifest::parse(manifest.as_bytes()).unwrap();
    manifest.sections()[skip..]
        .iter()
        .map(|entry| (entry.id(), entry.derivation()))
        .collect()
}

#[test]
fn the_precomputed_terrain_is_built_from_the_terrain_and_every_painted_map_each_once() {
    use super::painted_maps::{CUE_CELLS, CUE_MAP_KIND, VALUE_CELLS, VALUE_MAP_KIND};
    use super::precomputed_terrain::{COLUMNS_KIND, HINT_BOUNDS_KIND};

    let terrain = terrain_entry(2, &[]);
    let cue_map = painted_map_entry(3, CUE_MAP_KIND, CUE_CELLS, &[]);
    let value_map = painted_map_entry(4, VALUE_MAP_KIND, VALUE_CELLS, &[]);
    let other_value_map = painted_map_entry(
        5,
        VALUE_MAP_KIND,
        VALUE_CELLS,
        &[(
            "attributes",
            r#"{ "painted_map": "8d1b8bb6-d59f-4b28-a770-4cb334e519d8" }"#,
        )],
    );
    let second_terrain = terrain_entry(6, &[]);
    let hashes = section_hashes(&[
        &materials_entry(),
        &terrain,
        &cue_map,
        &value_map,
        &other_value_map,
        &second_terrain,
    ]);
    let sources = |ids: &[u64]| sources_of(&hashes, ids);
    let in_role = |fresh| {
        Some(Derivation {
            role: Some(DerivedRole::PrecomputedTerrain),
            fresh,
        })
    };
    let no_role = |fresh| Some(Derivation { role: None, fresh });

    // No painted map: the terrain alone.
    let manifest = manifest_of(&[
        &materials_entry(),
        &terrain,
        &derived_entry(10, COLUMNS_KIND, &sources(&[2]), ""),
        &derived_entry(11, HINT_BOUNDS_KIND, &sources(&[2]), ""),
        &derived_entry(12, HINT_BOUNDS_KIND, &[(2, HASH.into())], ""),
        &derived_entry(13, COLUMNS_KIND, &sources(&[2, 1]), ""),
        &derived_entry(14, COLUMNS_KIND, &sources(&[2, 2]), ""),
        &derived_entry(15, "bvw:fill-hints", &sources(&[2]), ""),
    ]);
    assert_eq!(
        derivations(&manifest, 2),
        [
            (10, in_role(true)),
            (11, in_role(true)),
            (12, in_role(false)),
            (13, no_role(true)),
            (14, no_role(true)),
            (15, no_role(true)),
        ]
    );

    // Two painted maps, of both kinds, named in any order.
    let manifest = manifest_of(&[
        &materials_entry(),
        &terrain,
        &cue_map,
        &value_map,
        &derived_entry(10, COLUMNS_KIND, &sources(&[2, 3, 4]), ""),
        &derived_entry(11, HINT_BOUNDS_KIND, &sources(&[4, 2, 3]), ""),
        &derived_entry(12, COLUMNS_KIND, &sources(&[2, 3]), ""),
        &derived_entry(13, HINT_BOUNDS_KIND, &sources(&[3, 4]), ""),
        &derived_entry(14, COLUMNS_KIND, &sources(&[2, 3, 4, 1]), ""),
        &derived_entry(15, COLUMNS_KIND, &sources(&[2, 3, 4, 4]), ""),
        &derived_entry(
            16,
            COLUMNS_KIND,
            &[sources(&[2, 3, 4]), vec![(10, HASH.into())]].concat(),
            "",
        ),
        &derived_entry(
            17,
            COLUMNS_KIND,
            &[sources(&[2]), vec![(3, HASH.into())], sources(&[4])].concat(),
            "",
        ),
    ]);
    assert_eq!(
        derivations(&manifest, 4),
        [
            (10, in_role(true)),
            (11, in_role(true)),
            (12, no_role(true)),
            (13, no_role(true)),
            (14, no_role(true)),
            (15, no_role(true)),
            (16, no_role(false)),
            (17, in_role(false)),
        ],
        "one left out, no terrain, the materials, one twice, a derived section"
    );

    // A source that has left the manifest, and a second terrain.
    let manifest = manifest_of(&[
        &materials_entry(),
        &terrain,
        &cue_map,
        &derived_entry(10, COLUMNS_KIND, &sources(&[2, 3, 4]), ""),
        &derived_entry(11, COLUMNS_KIND, &sources(&[2, 3]), ""),
        &second_terrain,
        &derived_entry(12, COLUMNS_KIND, &sources(&[2, 3, 6]), ""),
        &derived_entry(13, HINT_BOUNDS_KIND, &sources(&[6, 3]), ""),
    ]);
    assert_eq!(
        derivations(&manifest, 3),
        [
            (10, no_role(false)),
            (11, in_role(true)),
            (6, None),
            (12, no_role(true)),
            (13, in_role(true)),
        ]
    );

    // A painted map that is itself derived counts as neither a painted map
    // nor a terrain, nor does a derived terrain.
    let derived_cue_map = derived_entry(7, CUE_MAP_KIND, &sources(&[3]), "");
    let derived_terrain = derived_entry(8, "bvw:terrain", &sources(&[2]), "");
    let both = section_hashes(&[&derived_cue_map, &derived_terrain]);
    let manifest = manifest_of(&[
        &materials_entry(),
        &terrain,
        &cue_map,
        &derived_cue_map,
        &derived_terrain,
        &derived_entry(10, COLUMNS_KIND, &sources(&[2, 3]), ""),
        &derived_entry(
            11,
            COLUMNS_KIND,
            &[sources(&[2, 3]), sources_of(&both, &[7])].concat(),
            "",
        ),
        &derived_entry(
            12,
            COLUMNS_KIND,
            &[sources(&[3]), sources_of(&both, &[8])].concat(),
            "",
        ),
    ]);
    assert_eq!(
        derivations(&manifest, 5),
        [
            (10, in_role(true)),
            (11, no_role(true)),
            (12, no_role(true))
        ]
    );
}

#[test]
fn a_precomputed_terrain_section_is_read_in_its_kinds_encoding_and_keys() {
    use super::precomputed_terrain::{COLUMNS_KIND, HINT_BOUNDS_KIND};

    let blockers = |entry: &str| {
        let manifest = Manifest::parse(manifest_of(&[entry]).as_bytes()).unwrap();
        manifest.section(10).unwrap().blockers()
    };
    let sources = [(2, HASH.to_string())];
    let columns = derived_entry(10, COLUMNS_KIND, &sources, "");
    let hint_bounds = derived_entry(10, HINT_BOUNDS_KIND, &sources, "");
    assert_eq!(blockers(&columns), []);
    assert_eq!(blockers(&hint_bounds), []);

    let index =
        format!(r#""index": {{ "layout": "flat", "hash": "{HASH}", "size": 1 }}"#);
    let part = format!(r#""part": {{ "hash": "{HASH}", "size": 1 }}"#);
    let cases = [
        (
            columns.replace("bvw:column-planes", "bvw:hint-bounds"),
            SectionBlocker::Encoding("bvw:hint-bounds".into()),
        ),
        (
            columns.replace(&format!(r#""keys": "columns", {index}"#), &part),
            SectionBlocker::KeyType("none".into()),
        ),
        (
            columns.replace(r#""keys": "columns""#, r#""keys": "region""#),
            SectionBlocker::KeyType("region".into()),
        ),
        (
            hint_bounds.replace("bvw:hint-bounds", "bvw:column-planes"),
            SectionBlocker::Encoding("bvw:column-planes".into()),
        ),
        (
            hint_bounds.replace(&part, &format!(r#""keys": "columns", {index}"#)),
            SectionBlocker::KeyType("columns".into()),
        ),
    ];
    for (entry, blocker) in cases {
        assert_eq!(blockers(&entry), [blocker], "{entry}");
    }
}

#[test]
fn the_precomputed_terrain_takes_the_grid_of_its_terrain_source() {
    use super::painted_maps::{CUE_CELLS, CUE_MAP_KIND};
    use super::precomputed_terrain::{COLUMNS_KIND, HINT_BOUNDS_KIND};

    let terrain_grid = "7c9e6679-7425-40de-944b-e07fc1f90ae7";
    let terrain = terrain_entry(
        2,
        &[(
            "attributes",
            &format!(r#"{{ "algorithm_version": 0, "grid": "{terrain_grid}" }}"#),
        )],
    );
    let cue_map = painted_map_entry(
        3,
        CUE_MAP_KIND,
        CUE_CELLS,
        &[(
            "attributes",
            r#"{ "painted_map": "8d1b8bb6-d59f-4b28-a770-4cb334e519d8",
                 "grid": "f47ac10b-58cc-4372-a567-0e02b2c3d479" }"#,
        )],
    );
    let hashes = section_hashes(&[&terrain, &cue_map]);
    let own_grid =
        r#", "attributes": { "grid": "16fd2706-8baf-433b-82eb-8c7fada847da" }"#;
    let manifest = manifest_of(&[
        &materials_entry(),
        &terrain,
        &cue_map,
        &derived_entry(10, COLUMNS_KIND, &sources_of(&hashes, &[3, 2]), own_grid),
        &derived_entry(11, HINT_BOUNDS_KIND, &sources_of(&hashes, &[3, 2]), ""),
    ]);
    let manifest = Manifest::parse(manifest.as_bytes()).unwrap();
    for id in [10, 11] {
        assert_eq!(
            manifest.grid_of(manifest.section(id).unwrap()).as_deref(),
            Some(terrain_grid),
            "section {id}"
        );
    }
}

#[test]
fn the_precomputed_terrain_of_a_terrain_is_fresh_stale_or_missing() {
    use super::painted_maps::{CUE_CELLS, CUE_MAP_KIND};
    use super::precomputed_terrain::{
        COLUMNS_KIND, HINT_BOUNDS_KIND, Precomputed, PrecomputedSections,
    };

    let terrain = terrain_entry(2, &[]);
    let cue_map = painted_map_entry(3, CUE_MAP_KIND, CUE_CELLS, &[]);
    let hashes = section_hashes(&[&terrain, &cue_map]);
    let current = sources_of(&hashes, &[2, 3]);
    let stale = vec![(2, HASH.to_string()), hashes[1].clone()];
    let lookup = |sections: &[&str]| {
        let mut all = vec![materials_entry(), terrain.clone(), cue_map.clone()];
        all.extend(sections.iter().map(|section| section.to_string()));
        let manifest = Manifest::parse(
            manifest_of(&all.iter().map(String::as_str).collect::<Vec<_>>()).as_bytes(),
        )
        .unwrap();
        let PrecomputedSections {
            columns,
            hint_bounds,
        } = manifest.precomputed_terrain_for(2);
        let answer = |found: Precomputed| match found {
            Precomputed::Fresh(entry) => Some(entry.id()),
            Precomputed::Stale => Some(0),
            Precomputed::Missing => None,
        };
        (answer(columns), answer(hint_bounds))
    };
    // Fresh as `Some(id)`, stale as `Some(0)` and missing as `None`.
    for (kind, other) in [
        (COLUMNS_KIND, HINT_BOUNDS_KIND),
        (HINT_BOUNDS_KIND, COLUMNS_KIND),
    ] {
        let which = |(columns, hint_bounds)| match kind {
            COLUMNS_KIND => columns,
            _ => hint_bounds,
        };
        assert_eq!(which(lookup(&[])), None, "{kind}: none");
        assert_eq!(
            which(lookup(&[&derived_entry(10, other, &current, "")])),
            None,
            "{kind}: only the other kind"
        );
        assert_eq!(
            which(lookup(&[
                &derived_entry(10, kind, &stale, ""),
                &derived_entry(11, kind, &current, ""),
                &derived_entry(12, kind, &current, ""),
            ])),
            Some(11),
            "{kind}: the first fresh one"
        );
        assert_eq!(
            which(lookup(&[&derived_entry(10, kind, &stale, "")])),
            Some(0),
            "{kind}: a stale one"
        );
        assert_eq!(
            which(lookup(&[&derived_entry(
                10,
                kind,
                &sources_of(&hashes, &[2]),
                ""
            )])),
            Some(0),
            "{kind}: fresh, but with a painted map left out"
        );
        assert_eq!(
            which(lookup(&[
                &derived_entry(10, kind, &current, "").replace("\"none\"", "\"zstd\"")
            ])),
            Some(0),
            "{kind}: fresh, but in a compression this reader doesn't know"
        );
        assert_eq!(
            which(lookup(&[&derived_entry(
                10,
                kind,
                &sources_of(&hashes, &[3]),
                ""
            )])),
            None,
            "{kind}: built from a painted map alone"
        );
    }
}

#[test]
fn the_precomputed_terrain_is_fresh_until_a_painted_map_section_changes() {
    use super::painted_maps::{CUE_CELLS, CUE_MAP_KIND};
    use super::precomputed_terrain::{COLUMNS_KIND, HINT_BOUNDS_KIND, Precomputed};

    let terrain = terrain_entry(2, &[]);
    let cue_map = painted_map_entry(3, CUE_MAP_KIND, CUE_CELLS, &[]);
    let hashes = section_hashes(&[&terrain, &cue_map]);
    let current = sources_of(&hashes, &[2, 3]);
    let mut manifest = Manifest::parse(
        manifest_of(&[
            &materials_entry(),
            &terrain,
            &cue_map,
            &derived_entry(10, COLUMNS_KIND, &current, ""),
            &derived_entry(11, HINT_BOUNDS_KIND, &current, ""),
        ])
        .as_bytes(),
    )
    .unwrap();
    let fresh = |manifest: &Manifest| {
        let found = manifest.precomputed_terrain_for(2);
        (
            matches!(found.columns, Precomputed::Fresh(entry) if entry.id() == 10),
            matches!(found.hint_bounds, Precomputed::Fresh(entry) if entry.id() == 11),
        )
    };
    assert_eq!(fresh(&manifest), (true, true));

    // The cue map's index changes: a stroke painted.
    let painted = painted_map_entry(
        3,
        CUE_MAP_KIND,
        CUE_CELLS,
        &[(
            "index",
            r#"{ "layout": "flat", "hash": "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262", "size": 2 }"#,
        )],
    );
    let painted = Manifest::parse(manifest_of(&[&painted]).as_bytes())
        .unwrap()
        .section(3)
        .unwrap()
        .clone();
    manifest.replace_section(painted).unwrap();
    let found = manifest.precomputed_terrain_for(2);
    assert_eq!(found.columns, Precomputed::Stale);
    assert_eq!(found.hint_bounds, Precomputed::Stale);
    assert_eq!(fresh(&manifest), (false, false));
}

#[test]
fn the_lists_of_planes_are_read_from_the_attributes_naming_the_one_that_fails() {
    use super::precomputed_terrain::{
        AttributeProblem, COLUMNS_KIND, CueReading, PlaneLists, planes_of,
    };

    let lists_of = |attributes: &str| {
        let entry = derived_entry(
            10,
            COLUMNS_KIND,
            &[(2, HASH.into())],
            &format!(r#", "attributes": {attributes}"#),
        );
        let manifest = Manifest::parse(manifest_of(&[&entry]).as_bytes()).unwrap();
        let entry = manifest.section(10).unwrap();
        (PlaneLists::read(entry), planes_of(entry))
    };
    let cue = "fbce29fa-fda9-4c92-b328-b15c2f8e467f";
    // Unsorted lists are taken in their order.
    let (lists, planes) = lists_of(&format!(
        r#"{{ "planes": ["slope", "surface", "erosion"], "fields": ["b", "a"],
             "cue_readings": [{{ "cue": "{cue}", "reading": "weight" }},
                              {{ "cue": "{cue}", "reading": "distance_in" }}],
             "value_maps": [], "top_level": 1, "made_by": "0.1.0" }}"#
    ));
    assert_eq!(
        lists,
        Ok(PlaneLists {
            planes: ["slope", "surface", "erosion"].map(String::from).into(),
            fields: ["b", "a"].map(String::from).into(),
            cue_readings: ["weight", "distance_in"]
                .map(|reading| CueReading {
                    cue: cue.into(),
                    reading: reading.into(),
                })
                .into(),
            value_maps: Vec::new(),
        })
    );
    assert_eq!(planes.unwrap(), ["slope", "surface", "erosion"]);

    let every = r#""planes": [], "fields": [], "cue_readings": [], "value_maps": []"#;
    let failure = |attributes: String| lists_of(&attributes).0.unwrap_err().to_string();
    assert_eq!(
        failure(r#"{ "planes": [], "cue_readings": [], "value_maps": [] }"#.into()),
        "its `attributes.fields` is missing"
    );
    assert_eq!(
        failure(format!(
            "{{ {} }}",
            every.replace(r#""planes": []"#, r#""planes": "surface""#)
        )),
        "its `attributes.planes` is `\"surface\"`, which isn't an array of strings"
    );
    assert_eq!(
        failure(format!(
            "{{ {} }}",
            every.replace(r#""value_maps": []"#, r#""value_maps": [1]"#)
        )),
        "its `attributes.value_maps` is `[1]`, which isn't an array of strings"
    );
    assert_eq!(
        failure(format!(
            "{{ {} }}",
            every.replace(
                r#""cue_readings": []"#,
                r#""cue_readings": [{ "cue": "a" }]"#
            )
        )),
        "its `attributes.cue_readings` is `[{\"cue\":\"a\"}]`, which isn't an array of \
         objects, each of a string `cue` and a string `reading`"
    );
    assert_eq!(
        failure(format!(
            "{{ {} }}",
            every.replace(
                r#""planes": []"#,
                r#""planes": ["surface", "slope", "surface"]"#
            )
        )),
        "its `attributes.planes` lists \"surface\" twice"
    );
    assert_eq!(
        failure(format!(
            "{{ {} }}",
            every.replace(
                r#""cue_readings": []"#,
                r#""cue_readings": [{ "cue": "a", "reading": "weight" },
                                    { "reading": "weight", "cue": "a" }]"#
            )
        )),
        "its `attributes.cue_readings` lists { \"cue\": \"a\", \"reading\": \"weight\" } \
         twice"
    );
    assert!(matches!(
        lists_of(r#"{ "fields": [] }"#).1,
        Err(AttributeProblem::Bad(BadField {
            field: "attributes.planes",
            expected: Expected::Strings,
            found: None
        }))
    ));
}

/// The hint table of the worked example of the `bvw:hint-table` page, with
/// `region_edge` 64: region `[0, 0, 0]`, mixed, brass, five of air and one
/// unset, then region `[-1, 0, 2]`, all air.
const HINT_TABLE_EXAMPLE: [u8; 24] = [
    0x02, 0x00, 0x00, 0x00, 0x00, 0xaf, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x01, 0x01,
    0x00, 0x04, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
];

#[test]
fn the_worked_example_of_the_hint_table_page_reads_its_hints() {
    let table = HintTable::decode(&HINT_TABLE_EXAMPLE, 2).unwrap();
    let mut regions: Vec<_> = table.regions.keys().copied().collect();
    regions.sort_by_key(|position| position.to_array());
    assert_eq!(regions, [IVec3::new(-1, 0, 2), IVec3::ZERO]);
    use ChunkHint::{Mixed, Uniform};
    assert_eq!(
        table.regions[&IVec3::ZERO],
        [
            Mixed,
            Uniform(BRASS),
            Uniform(PaletteEntry::Air),
            Uniform(PaletteEntry::Air),
            Uniform(PaletteEntry::Air),
            Uniform(PaletteEntry::Air),
            Uniform(PaletteEntry::Air),
            Uniform(PaletteEntry::Unset),
        ]
    );
    assert_eq!(
        table.regions[&IVec3::new(-1, 0, 2)],
        [Uniform(PaletteEntry::Air); 8]
    );

    let first_region = &HINT_TABLE_EXAMPLE[..13];
    let mut first_alone = vec![0x01];
    first_alone.extend(&first_region[1..]);
    assert_eq!(
        ObjectHash::of(&first_alone).to_string(),
        "c33b2aa57688f4df46bcb9b49da27866d0ae19e076056387ba12fede67b64223"
    );
    assert_eq!(HintTable::decode(&first_alone, 2).unwrap().regions.len(), 1);
}

/// Returns the part of a worked example of the `bvw:cue-cells` or the
/// `bvw:value-cells` page, at `region_edge` 32: 2048 bytes of 0, but for
/// the bytes the page lists at their offsets.
fn cells_example(listed: &[(usize, u8)]) -> Vec<u8> {
    let mut part = vec![0; 2048];
    for &(offset, byte) in listed {
        part[offset] = byte;
    }
    part
}

#[test]
fn the_worked_example_of_the_cue_cells_page_has_its_bytes_and_hash() {
    use super::painted_maps::{CueCell, CueCells};

    let part = cells_example(&[
        (0x000, 0x01),
        (0x045, 0x03),
        (0x3ff, 0xff),
        (0x400, 0x80),
        (0x445, 0xff),
        (0x7ff, 0x40),
    ]);
    assert_eq!(
        ObjectHash::of(&part).to_string(),
        "8d2d27fc465b3da6a61451bf82ccfb9c00a9a9e0a5edd25480dcaf67d1b1e2c3"
    );

    // The cells of the page's table, from planes in row order, x fastest.
    let cells = [((0, 0), 1, 128), ((5, 2), 3, 255), ((31, 31), 255, 64)];
    let (mut slots, mut levels) = (vec![0; 1024], vec![0; 1024]);
    for ((i, j), slot, level) in cells {
        slots[i + 32 * j] = slot;
        levels[i + 32 * j] = level;
    }
    assert_eq!(CueCells::from_planes(32, slots, levels).encode(), part);

    let read = CueCells::decode(&part, 32).unwrap();
    for ((i, j), slot, level) in cells {
        let cell = UVec2::new(i as u32, j as u32);
        assert_eq!(read.cell(cell), CueCell { slot, level }, "cell {cell}");
    }
    assert_eq!(read.cell(UVec2::new(1, 0)), CueCell::UNPAINTED);
    let painted = read.slots().iter().filter(|&&slot| slot != 0).count();
    assert_eq!(painted, 3);

    // The page's region of columns, and the columns its cells cover.
    let region = ColumnsKey {
        position: IVec2::new(-8, 8),
        level: 3,
    };
    let corners = [(0, 0), (5, 2), (31, 31)]
        .map(|(i, j)| super::geometry::cell_column(region, UVec2::new(i, j), 32));
    assert_eq!(
        corners,
        [(-256, 256), (-216, 272), (-8, 504)].map(IVec2::from)
    );
}

#[test]
fn the_worked_example_of_the_value_cells_page_has_its_bytes_and_hash() {
    use super::painted_maps::ValueCells;

    let part = cells_example(&[
        (0x001, 0x01),
        (0x045, 0x12),
        (0x3ff, 0xff),
        (0x400, 0x01),
        (0x445, 0x34),
        (0x7ff, 0xff),
    ]);
    assert_eq!(
        ObjectHash::of(&part).to_string(),
        "48c1a8db4bbf4086244fa7e2a66b82a2c7ebf980f59ff963406e5571beb18a3e"
    );

    // The cells of the page's table, from planes in row order, x fastest.
    let cells = [
        ((0, 0), 1),
        ((1, 0), 256),
        ((5, 2), 4660),
        ((31, 31), 65535),
    ];
    let (mut high, mut low) = (vec![0; 1024], vec![0; 1024]);
    for ((i, j), value) in cells {
        high[i + 32 * j] = (value >> 8) as u8;
        low[i + 32 * j] = (value & 0xff) as u8;
    }
    assert_eq!(ValueCells::from_planes(32, high, low).encode(), part);

    let read = ValueCells::decode(&part, 32).unwrap();
    for ((i, j), value) in cells {
        let cell = UVec2::new(i as u32, j as u32);
        assert_eq!(read.value(cell), value, "cell {cell}");
    }
    assert_eq!(read.value(UVec2::new(2, 0)), 0);
}

/// Returns the part of the worked example of the `bvw:column-planes` page,
/// at `region_edge` 32, written by hand from the page's rows.
fn column_planes_example() -> Vec<u8> {
    let mut part = Vec::new();
    // `surface`: the plane's first value, 68 voxels, as it is, then 31
    // differences of −0.25 voxel; each row after starts 0.125 voxel above
    // the row before.
    part.extend([0x80, 0x90, 0x02]);
    part.extend([0x7f; 31]);
    for _ in 1..32 {
        part.push(0x40);
        part.extend([0x7f; 31]);
    }
    // `water_level`: in each row, 9 absent values, then 64 voxels, then 22
    // of the same.
    for _ in 0..32 {
        part.extend([0x00; 9]);
        part.extend([0x81, 0x80, 0x02]);
        part.extend([0x01; 22]);
    }
    part
}

#[test]
fn the_worked_example_of_the_column_planes_page_has_its_bytes_and_hash() {
    use super::precomputed_terrain::PlaneLists;
    use super::precomputed_terrain::column_planes::{BuiltInPlane, ColumnPlanes};

    let part = column_planes_example();
    assert_eq!(part.len(), 2114);
    assert_eq!(&part[..5], [0x80, 0x90, 0x02, 0x7f, 0x7f]);
    assert_eq!(
        &part[1026..1038],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0x81, 0x80, 0x02]
    );
    assert_eq!(
        ObjectHash::of(&part).to_string(),
        "c6c95c4d885183fb95c828637d458371e2bb99cc3935834853eac557655110fe"
    );

    let lists = PlaneLists {
        planes: vec!["surface".into(), "water_level".into()],
        ..Default::default()
    };
    let read = ColumnPlanes::decode(&part, 32, &lists).unwrap();
    assert_eq!(read.encode(), part);
    let surface = read.plane(&BuiltInPlane::Surface.into()).unwrap();
    let water = read.plane(&BuiltInPlane::WaterLevel.into()).unwrap();
    // The page's table: a value in 1/256 voxel, or absent.
    for ((i, j), surface_at, water_at) in [
        ((0, 0), 17408, None),
        ((1, 0), 17344, None),
        ((8, 0), 16896, None),
        ((9, 0), 16832, Some(16384)),
        ((31, 0), 15424, Some(16384)),
        ((0, 1), 17440, None),
        ((31, 31), 16416, Some(16384)),
    ] {
        let cell = UVec2::new(i, j);
        assert_eq!(surface.value(cell), Some(surface_at), "surface at {cell}");
        assert_eq!(water.value(cell), water_at, "water level at {cell}");
    }
}

/// The part of the worked example of the `bvw:hint-bounds` page.
const HINT_BOUNDS_EXAMPLE: [u8; 26] = [
    0x02, // two levels
    0x03, 0x00, 0x02, 0x01, // level 0: from [-2, 0], 2 by 1
    0x8c, 0x01, 0x0f, // highest_surface 70, 62
    0x7a, 0x05, // lowest_surface 61, 58
    0x00, 0x7f, // highest_water_top absent, 63
    0x00, 0x7d, // lowest_water_top absent, 62
    0x72, 0x05, // base_top 57, 54
    0x01, 0x00, 0x01, 0x01, // level 1: from [-1, 0], 1 by 1
    0x8c, 0x01, // highest_surface 70
    0x74, // lowest_surface 58
    0x7f, // highest_water_top 63
    0x00, // lowest_water_top absent
    0x6c, // base_top 54
];

#[test]
fn the_worked_example_of_the_hint_bounds_page_has_its_bytes_and_hash() {
    use super::precomputed_terrain::hint_bounds::{BoundsPlane, HintBounds};

    assert_eq!(
        ObjectHash::of(&HINT_BOUNDS_EXAMPLE).to_string(),
        "579d11156389e4856aac68f2001db0f4146c1f58124417f92adb1a15dc1e4a35"
    );
    let planes: Vec<String> = [
        "highest_surface",
        "lowest_surface",
        "highest_water_top",
        "lowest_water_top",
        "base_top",
    ]
    .map(String::from)
    .into();
    let read = HintBounds::decode(&HINT_BOUNDS_EXAMPLE, &planes).unwrap();
    assert_eq!(read.encode(), HINT_BOUNDS_EXAMPLE);
    assert_eq!(read.plane_names(), planes);
    let [level_0, level_1] = read.levels() else {
        panic!("two levels");
    };
    assert_eq!(
        (level_0.first(), level_0.counts()),
        (IVec2::new(-2, 0), UVec2::new(2, 1))
    );
    assert_eq!(
        (level_1.first(), level_1.counts()),
        (IVec2::new(-1, 0), UVec2::new(1, 1))
    );
    let values = |level: &super::precomputed_terrain::hint_bounds::HintBoundsLevel| {
        BoundsPlane::ALL.map(|plane| level.plane(plane).unwrap().values().to_vec())
    };
    assert_eq!(
        values(level_0),
        [
            vec![Some(70), Some(62)],
            vec![Some(61), Some(58)],
            vec![None, Some(63)],
            vec![None, Some(62)],
            vec![Some(57), Some(54)],
        ]
    );
    assert_eq!(
        values(level_1),
        [
            vec![Some(70)],
            vec![Some(58)],
            vec![Some(63)],
            vec![None],
            vec![Some(54)],
        ]
    );
}

#[test]
fn a_hint_table_fails_for_a_region_listed_twice_a_material_id_past_u32_or_a_short_end() {
    let mut twice = HINT_TABLE_EXAMPLE.to_vec();
    twice[13..16].copy_from_slice(&[0x00, 0x00, 0x00]);
    let mut past_u32 = vec![0x01, 0x00, 0x00, 0x00];
    past_u32.extend(varint(u64::from(u32::MAX) + 4));
    past_u32.extend([0x02; 7]);
    let mut largest = vec![0x01, 0x00, 0x00, 0x00];
    largest.extend(varint(u64::from(u32::MAX) + 3));
    largest.extend([0x02; 7]);
    let mut past_i32 = vec![0x01];
    past_i32.extend(varint(1 << 33));
    let ends_early = |region| HintTableError::EndsEarly { region };
    for (bytes, error) in [
        (twice, HintTableError::RegionTwice(IVec3::ZERO)),
        (
            past_u32,
            HintTableError::HintPastU32 {
                region: IVec3::ZERO,
                chunk: UVec3::ZERO,
                hint: u64::from(u32::MAX) + 4,
            },
        ),
        (past_i32, HintTableError::PositionPastI32(1 << 32)),
        (
            HINT_TABLE_EXAMPLE[..23].to_vec(),
            ends_early(Some(IVec3::new(-1, 0, 2))),
        ),
        (HINT_TABLE_EXAMPLE[..14].to_vec(), ends_early(None)),
        (Vec::new(), ends_early(None)),
    ] {
        assert_eq!(HintTable::decode(&bytes, 2).err(), Some(error));
    }
    assert_eq!(
        HintTable::decode(&largest, 2).unwrap().regions[&IVec3::ZERO][0],
        ChunkHint::Uniform(PaletteEntry::Material(u32::MAX))
    );
}

/// The markers of the example on the page of `bvw:markers`.
const PAGE_MARKERS: &str = r#"{ "markers": [
  { "id": "7c9e6679-7425-40de-944b-e07fc1f90ae7", "class": "spawn", "point": [10.5, 64.0, -3.5], "rotation": [0, 0.707, 0, 0.707] },
  { "id": "1b4e28ba-2fa1-41d2-883f-0016d3cca427", "class": "chest", "voxel": [12, 63, -4], "mygame:loot": ["rope", "lamp oil"] },
  { "id": "6fa459ea-ee8a-4ca4-894e-db77e160355e", "class": "trigger", "range": { "min": [0, 60, 0], "max": [16, 72, 8] }, "mygame:script": "open_gate" }
] }"#;

fn uuid(text: &str) -> Uuid {
    Uuid::parse_str(text).unwrap()
}

#[test]
fn a_markers_part_reads_the_id_class_location_and_namespaced_fields_of_each_marker() {
    let part = markers::parse(PAGE_MARKERS.as_bytes()).unwrap();
    assert_eq!(part.problems().count(), 0);
    let read: Vec<_> = part
        .markers()
        .map(|marker| {
            (
                marker.id(),
                marker.class(),
                marker.location(),
                marker.rotation(),
                marker
                    .other_fields()
                    .clone()
                    .into_iter()
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    assert_eq!(
        read,
        [
            (
                uuid("7c9e6679-7425-40de-944b-e07fc1f90ae7"),
                "spawn",
                MarkerLocation::Point(DVec3::new(10.5, 64.0, -3.5)),
                Some(DQuat::from_xyzw(0.0, 0.707, 0.0, 0.707)),
                vec![],
            ),
            (
                uuid("1b4e28ba-2fa1-41d2-883f-0016d3cca427"),
                "chest",
                MarkerLocation::Voxel(IVec3::new(12, 63, -4)),
                None,
                vec![(
                    "mygame:loot".to_string(),
                    serde_json::json!(["rope", "lamp oil"])
                )],
            ),
            (
                uuid("6fa459ea-ee8a-4ca4-894e-db77e160355e"),
                "trigger",
                MarkerLocation::Range(VoxelRange::new(
                    IVec3::new(0, 60, 0),
                    IVec3::new(16, 72, 8)
                )),
                None,
                vec![("mygame:script".to_string(), serde_json::json!("open_gate"))],
            ),
        ]
    );
}

/// Returns the markers part holding `markers`, each a JSON object.
fn markers_part(markers: &[&str]) -> String {
    format!(r#"{{ "markers": [{}] }}"#, markers.join(","))
}

#[test]
fn a_marker_with_no_location_key_the_reader_knows_is_kept_with_an_unknown_location() {
    let part = markers::parse(
        markers_part(&[
            r#"{ "id": "7c9e6679-7425-40de-944b-e07fc1f90ae7", "class": "beacon",
                 "rotated_box": { "centre": [0, 0, 0] }, "colour": "red", "mygame:glow": 3 }"#,
        ])
        .as_bytes(),
    )
    .unwrap();
    assert_eq!(part.problems().count(), 0);
    let [marker] = part.markers().collect::<Vec<_>>()[..] else {
        panic!("one marker");
    };
    assert_eq!(marker.location(), MarkerLocation::Unknown);
    assert_eq!(marker.class(), "beacon");
    // The unknown location keeps its key and value, beside the other
    // fields the reader doesn't know.
    assert_eq!(
        marker.other_fields().keys().collect::<Vec<_>>(),
        ["colour", "mygame:glow", "rotated_box"]
    );
    assert_eq!(
        marker.other_fields()["rotated_box"],
        json!({ "centre": [0, 0, 0] })
    );
}

#[test]
fn each_malformed_marker_is_skipped_and_reported_by_its_id_or_place_and_the_others_are_read()
 {
    let good = r#"{ "id": "1b4e28ba-2fa1-41d2-883f-0016d3cca427", "class": "chest", "voxel": [1, 2, 3] }"#;
    let id = r#""id": "7c9e6679-7425-40de-944b-e07fc1f90ae7""#;
    let by_id = MarkerName::Id(uuid("7c9e6679-7425-40de-944b-e07fc1f90ae7"));
    let by_place = MarkerName::Place(1);
    let field = |field, expected, found: Option<serde_json::Value>| {
        MarkerFault::Field(BadField::new(field, expected, found.as_ref()))
    };
    let malformed = [
        (
            format!(r#"{{ {id}, "class": "a", "voxel": [1, 2, 3], "point": [1, 2, 3] }}"#),
            by_id,
            MarkerFault::SeveralLocations(vec!["voxel", "point"]),
        ),
        (
            r#"{ "class": "a", "voxel": [1, 2, 3] }"#.to_string(),
            by_place,
            field("id", Expected::Uuid, None),
        ),
        (
            r#"{ "id": "7C9E6679-7425-40DE-944B-E07FC1F90AE7", "class": "a", "voxel": [1, 2, 3] }"#
                .to_string(),
            by_place,
            field(
                "id",
                Expected::Uuid,
                Some(json!("7C9E6679-7425-40DE-944B-E07FC1F90AE7")),
            ),
        ),
        (
            r#"{ "id": "7c9e6679742540de944be07fc1f90ae7", "class": "a", "voxel": [1, 2, 3] }"#
                .to_string(),
            by_place,
            field(
                "id",
                Expected::Uuid,
                Some(json!("7c9e6679742540de944be07fc1f90ae7")),
            ),
        ),
        (
            r#"{ "id": 7, "class": "a", "voxel": [1, 2, 3] }"#.to_string(),
            by_place,
            field("id", Expected::Uuid, Some(json!(7))),
        ),
        (
            format!(r#"{{ {id}, "voxel": [1, 2, 3] }}"#),
            by_id,
            field("class", Expected::String, None),
        ),
        (
            format!(r#"{{ {id}, "class": 4, "voxel": [1, 2, 3] }}"#),
            by_id,
            field("class", Expected::String, Some(json!(4))),
        ),
        (
            format!(r#"{{ {id}, "class": "a", "voxel": [1.5, 2, 3] }}"#),
            by_id,
            field("voxel", Expected::ThreeIntegers, Some(json!([1.5, 2, 3]))),
        ),
        (
            format!(r#"{{ {id}, "class": "a", "voxel": [1, 2] }}"#),
            by_id,
            field("voxel", Expected::ThreeIntegers, Some(json!([1, 2]))),
        ),
        (
            format!(r#"{{ {id}, "class": "a", "voxel": [1, 2, 4294967296] }}"#),
            by_id,
            field(
                "voxel",
                Expected::ThreeIntegers,
                Some(json!([1, 2, 4294967296u64])),
            ),
        ),
        (
            format!(r#"{{ {id}, "class": "a", "point": [1, "up", 3] }}"#),
            by_id,
            field(
                "point",
                Expected::ThreeFiniteNumbers,
                Some(json!([1, "up", 3])),
            ),
        ),
        (
            format!(r#"{{ {id}, "class": "a", "range": [0, 0, 0] }}"#),
            by_id,
            field("range", Expected::Object, Some(json!([0, 0, 0]))),
        ),
        (
            format!(r#"{{ {id}, "class": "a", "range": {{ "min": [0, 0, 0] }} }}"#),
            by_id,
            field("range.max", Expected::ThreeIntegers, None),
        ),
        (
            format!(
                r#"{{ {id}, "class": "a", "range": {{ "min": [0, 0, 0], "max": [4, 0, 4] }} }}"#
            ),
            by_id,
            MarkerFault::EmptyRange {
                min: IVec3::ZERO,
                max: IVec3::new(4, 0, 4),
            },
        ),
        (
            format!(
                r#"{{ {id}, "class": "a", "range": {{ "min": [0, 0, 0], "max": [4, -1, 4] }} }}"#
            ),
            by_id,
            MarkerFault::EmptyRange {
                min: IVec3::ZERO,
                max: IVec3::new(4, -1, 4),
            },
        ),
        (
            format!(r#"{{ {id}, "class": "a", "point": [1, 2, 3], "rotation": [0, 0, 1] }}"#),
            by_id,
            field("rotation", Expected::FourFiniteNumbers, Some(json!([0, 0, 1]))),
        ),
        (
            format!(
                r#"{{ {id}, "class": "a", "point": [1, 2, 3], "rotation": [0, 0, 1, "w"] }}"#
            ),
            by_id,
            field(
                "rotation",
                Expected::FourFiniteNumbers,
                Some(json!([0, 0, 1, "w"])),
            ),
        ),
        ("[1, 2, 3]".to_string(), by_place, MarkerFault::NotObject),
    ];
    for (marker, name, fault) in malformed {
        let part = markers::parse(markers_part(&[good, &marker, good]).as_bytes())
            .unwrap_or_else(|error| panic!("{marker}: {error}"));
        assert_eq!(
            part.markers()
                .map(|marker| marker.class())
                .collect::<Vec<_>>(),
            ["chest"],
            "{marker}"
        );
        // The good marker is listed twice, so its second copy is reported
        // too.
        assert_eq!(
            part.problems().cloned().collect::<Vec<_>>(),
            [
                MarkerProblem::Malformed(MalformedMarker {
                    marker: name,
                    fault
                }),
                MarkerProblem::Duplicate(uuid("1b4e28ba-2fa1-41d2-883f-0016d3cca427")),
            ],
            "{marker}"
        );
    }
}

#[test]
fn a_repeated_id_in_a_part_keeps_the_first_copy_and_reports_the_others() {
    let part = markers::parse(
        markers_part(&[
            r#"{ "id": "1b4e28ba-2fa1-41d2-883f-0016d3cca427", "class": "chest", "voxel": [1, 2, 3] }"#,
            r#"{ "id": "1b4e28ba-2fa1-41d2-883f-0016d3cca427", "class": "door", "voxel": [1, 2, 3] }"#,
            r#"{ "id": "1b4e28ba-2fa1-41d2-883f-0016d3cca427", "class": "gate", "voxel": [1, 2, 3] }"#,
        ])
        .as_bytes(),
    )
    .unwrap();
    assert_eq!(
        part.markers()
            .map(|marker| marker.class())
            .collect::<Vec<_>>(),
        ["chest"]
    );
    let id = uuid("1b4e28ba-2fa1-41d2-883f-0016d3cca427");
    assert_eq!(
        part.problems().cloned().collect::<Vec<_>>(),
        [MarkerProblem::Duplicate(id), MarkerProblem::Duplicate(id)]
    );
}

#[test]
fn a_marker_problem_displays_as_a_sentence_naming_the_marker() {
    let id = uuid("1b4e28ba-2fa1-41d2-883f-0016d3cca427");
    assert_eq!(
        MarkerProblem::Duplicate(id).to_string(),
        "Marker 1b4e28ba-2fa1-41d2-883f-0016d3cca427: an earlier marker of the part \
         has its ID"
    );
    let malformed = MarkerProblem::Malformed(MalformedMarker {
        marker: MarkerName::Place(2),
        fault: MarkerFault::NotObject,
    });
    assert_eq!(
        malformed.to_string(),
        "Marker number 3: it isn't a JSON object"
    );
}

#[test]
fn a_markers_part_that_is_not_an_object_with_a_markers_array_does_not_decode() {
    let markers_field = |found: Option<serde_json::Value>| {
        MarkersPartError::Field(BadField::new("markers", Expected::Array, found.as_ref()))
    };
    for (bytes, error) in [
        ("{ \"markers\": 3 }", markers_field(Some(json!(3)))),
        ("[]", markers_field(None)),
        ("{}", markers_field(None)),
        (
            "not json",
            MarkersPartError::NotJson(JsonError {
                line: 1,
                column: 2,
                ends_early: false,
            }),
        ),
    ] {
        assert_eq!(
            markers::parse(bytes.as_bytes()).err(),
            Some(error),
            "{bytes}"
        );
    }
}

/// Returns a `bvw:coarse-voxels` entry of `id`, built from `sources`, with
/// the `levels` attribute `levels` unless it is `None`, and `extra` after it.
fn coarse_entry(
    id: u64,
    sources: &[(u64, String)],
    levels: Option<&str>,
    extra: &str,
) -> String {
    let attributes = levels
        .map(|levels| format!(r#", "attributes": {{ "levels": {levels} }}"#))
        .unwrap_or_default();
    derived_entry(
        id,
        "bvw:coarse-voxels",
        sources,
        &format!("{attributes}{extra}"),
    )
}

#[test]
fn the_coarse_copies_of_the_voxels_are_the_first_fresh_usable_ones_with_readable_levels()
{
    let voxels = voxels_entry(2, &[]);
    let voxels_hash = Manifest::parse(manifest_of(&[&voxels]).as_bytes())
        .unwrap()
        .sections[0]
        .hash
        .to_string();
    let current = vec![(2, voxels_hash)];
    let stale = coarse_entry(3, &[(2, HASH.into())], Some("[1]"), "");
    let unknown_compression =
        coarse_entry(4, &current, Some("[1]"), "").replace("\"none\"", "\"zstd\"");
    let no_levels = coarse_entry(5, &current, None, "");
    let level_0 = coarse_entry(6, &current, Some("[0, 2]"), "");
    let not_integers = coarse_entry(7, &current, Some(r#"["2"]"#), "");
    let readable = coarse_entry(8, &current, Some("[4, 2, 2]"), "");
    let parse = |sections: &[&str]| {
        let mut all = vec![materials_entry(), voxels.clone()];
        all.extend(sections.iter().map(|section| section.to_string()));
        let all: Vec<&str> = all.iter().map(String::as_str).collect();
        Manifest::parse(manifest_of(&all).as_bytes()).unwrap()
    };
    let chosen = |manifest: &Manifest| {
        manifest
            .coarse_copies_for(2)
            .map(|(entry, levels)| (entry.id, levels))
    };

    let manifest = parse(&[
        &stale,
        &unknown_compression,
        &no_levels,
        &level_0,
        &not_integers,
        &readable,
    ]);
    assert_eq!(chosen(&manifest), Ok((8, vec![2, 4])));
    assert_eq!(chosen(&parse(&[])), Err(MissingCopies::Absent));
    assert_eq!(chosen(&parse(&[&stale])), Err(MissingCopies::Stale));
    assert_eq!(
        chosen(&parse(&[
            &stale,
            &unknown_compression,
            &no_levels,
            &level_0,
            &not_integers
        ])),
        Err(MissingCopies::Unusable)
    );
}

#[test]
fn a_chunk_reads_the_coarsest_stored_level_at_or_below_its_own_and_parts_at_other_levels_are_left_out()
 {
    let part = ObjectRef {
        hash: ObjectHash::parse(HASH).unwrap(),
        size: 1,
    };
    let key = |level| RegionKey {
        position: IVec3::ZERO,
        level,
    };
    let mut index = RegionIndex::default();
    for level in [2, 3, 4] {
        index.insert(key(level), part).unwrap();
    }
    let coarse = CoarseIndex::new(vec![2, 4], index);
    let stored: Vec<u8> = (0..=6).map(|level| coarse.stored_level(level)).collect();
    assert_eq!(stored, [0, 0, 2, 2, 4, 4, 4]);
    let mut levels: Vec<u8> = coarse.parts.keys().map(|key| key.level).collect();
    levels.sort();
    assert_eq!(levels, [2, 4]);
}
