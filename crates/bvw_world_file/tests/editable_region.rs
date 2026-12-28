//! The editable `bvw:paletted` region: reading and writing its voxels, the
//! records its copies share, and the bytes it encodes to

use bvw_world_file::Compression;
use bvw_world_file::fixtures::{FIXTURES, read_fixture};
use bvw_world_file::manifest::{Manifest, SectionContent};
use bvw_world_file::paletted::{
    CHUNK_SAMPLES, ChunkFault, EditableRegion, PaletteEntry, PalettedError,
    longest_region_part,
};
use bvw_world_file::part_index::RegionIndex;
use glam::UVec3;

const STONE: PaletteEntry = PaletteEntry::Material(0);
const BRASS: PaletteEntry = PaletteEntry::Material(300);

/// Returns the part of the worked example of the `bvw:paletted` page, built
/// by hand from it: a region of edge 64 holding a chunk of stone under air,
/// one of brass, five of air and one unset.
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

fn decode_worked_example() -> EditableRegion {
    EditableRegion::decode(&worked_example(), 2, |id| id == 0 || id == 300).unwrap()
}

/// The offset table of a region of edge 64 whose 8 chunks all point at the
/// record right after it.
fn one_record_table() -> Vec<u8> {
    [0x20u8, 0, 0, 0].repeat(8)
}

#[test]
fn an_empty_region_is_every_voxel_unset_and_encodes_to_one_shared_unset_record() {
    let region = EditableRegion::empty(2);
    assert!(region.is_unset());
    assert_eq!(region.entry(UVec3::new(63, 0, 17)), PaletteEntry::Unset);

    let mut expected = one_record_table();
    expected.extend([0x01, 0x00]);
    assert_eq!(region.encode(), expected);
}

#[test]
fn the_worked_example_decodes_reads_its_voxels_and_encodes_back_untouched() {
    let region = decode_worked_example();
    assert_eq!(region.entry(UVec3::new(40, 3, 5)), BRASS);
    assert_eq!(region.entry(UVec3::new(7, 20, 2)), PaletteEntry::Air);
    assert_eq!(region.entry(UVec3::new(7, 15, 2)), STONE);
    assert_eq!(region.entry(UVec3::new(63, 63, 63)), PaletteEntry::Unset);
    assert!(!region.is_unset());
    assert!(region.encode() == worked_example());
}

#[test]
fn decoding_takes_the_callers_check_of_which_material_ids_exist() {
    let refused = EditableRegion::decode(&worked_example(), 2, |id| id == 0).err();
    assert_eq!(
        refused,
        Some(PalettedError::Chunk {
            chunk: UVec3::new(1, 0, 0),
            fault: ChunkFault::UnknownMaterial(300),
        })
    );
}

#[test]
fn every_region_part_of_the_fixtures_encodes_untouched_to_its_committed_bytes() {
    let mut checked = 0;
    for fixture in FIXTURES {
        let files = read_fixture(fixture.name);
        let manifest = Manifest::parse(&files["manifest.json"]).unwrap();
        let chunks_per_side = manifest.region_edge() / CHUNK_SAMPLES;
        for section in manifest.sections() {
            let SectionContent::Keyed { index, .. } = section.content() else {
                continue;
            };
            if section.encoding() != "bvw:paletted" {
                continue;
            }
            let compression = Compression::named(section.compression()).unwrap();
            let index = RegionIndex::parse(&files[&index.index_path()]).unwrap();
            for (key, object) in index.parts() {
                let stored = files[&object.part_path()].clone();
                let part = compression
                    .decompress(stored, longest_region_part(manifest.region_edge()))
                    .unwrap();
                let region =
                    EditableRegion::decode(&part, chunks_per_side, |_| true).unwrap();
                assert!(
                    region.encode() == part,
                    "{} region {key:?} encodes to other bytes",
                    fixture.name
                );
                checked += 1;
            }
        }
    }
    assert!(checked >= 4, "only {checked} region parts checked");
}

/// Returns the worked example with one brass voxel at the first sample of
/// chunk 2, `(0, 1, 0)`, which is otherwise air: its record is `02`, brass
/// `ae 02`, air `01`, then indices that are all 1 but the first.
fn worked_example_with_brass_in_chunk_2() -> Vec<u8> {
    let mut part = Vec::new();
    for offset in [
        0x20u32, 0x1023, 0x1026, 0x202a, 0x202a, 0x202a, 0x202a, 0x202c,
    ] {
        part.extend(offset.to_le_bytes());
    }
    part.extend([0x02, 0x02, 0x01]);
    for _ in 0..32 {
        part.extend([0x00; 64]);
        part.extend([0xff; 64]);
    }
    part.extend([0x01, 0xae, 0x02]);
    part.extend([0x02, 0xae, 0x02, 0x01, 0xfe]);
    part.extend([0xff; 4095]);
    part.extend([0x01, 0x01]);
    part.extend([0x01, 0x00]);
    part
}

#[test]
fn a_written_voxel_reads_back_and_its_chunk_encodes_from_its_voxels() {
    let mut region = decode_worked_example();
    region.set(UVec3::new(0, 32, 0), BRASS);
    assert_eq!(region.entry(UVec3::new(0, 32, 0)), BRASS);
    assert_eq!(region.entry(UVec3::new(1, 32, 0)), PaletteEntry::Air);
    assert_eq!(region.entry(UVec3::new(32, 32, 0)), PaletteEntry::Air);
    assert!(region.encode() == worked_example_with_brass_in_chunk_2());
}

#[test]
fn a_chunk_painted_back_gives_the_region_its_old_bytes() {
    let mut region = decode_worked_example();
    region.set(UVec3::new(0, 32, 0), BRASS);
    region.set(UVec3::new(5, 3, 1), PaletteEntry::Air);
    region.set(UVec3::new(0, 32, 0), PaletteEntry::Air);
    region.set(UVec3::new(5, 3, 1), STONE);
    assert!(region.encode() == worked_example());
}

#[test]
fn a_copy_shares_every_record_until_written_and_names_the_chunks_that_differ() {
    let region = decode_worked_example();
    let mut copy = region.clone();
    assert_eq!(region.changed_chunks(&copy).count(), 0);

    copy.set(UVec3::new(0, 32, 0), BRASS);
    copy.set(UVec3::new(63, 63, 63), STONE);
    let changed: Vec<UVec3> = region.changed_chunks(&copy).collect();
    assert_eq!(changed, [UVec3::new(0, 1, 0), UVec3::new(1, 1, 1)]);
    assert_eq!(region.entry(UVec3::new(0, 32, 0)), PaletteEntry::Air);
    assert_eq!(copy.entry(UVec3::new(32, 32, 0)), PaletteEntry::Air);
}

#[test]
fn writing_a_voxel_the_entry_it_has_leaves_its_chunk_untouched() {
    let region = decode_worked_example();
    let mut copy = region.clone();
    copy.set(UVec3::new(0, 32, 0), PaletteEntry::Air);
    assert_eq!(region.changed_chunks(&copy).count(), 0);
}

#[test]
fn a_range_that_covers_a_chunk_whole_makes_it_one_uniform_record() {
    let mut region = decode_worked_example();
    region.fill(UVec3::splat(32)..UVec3::splat(64), STONE);

    let mut expected = worked_example();
    let last = expected.len() - 1;
    expected[last] = 0x02;
    assert!(region.encode() == expected);
}

#[test]
fn a_range_over_the_whole_region_makes_every_chunk_one_shared_record() {
    let mut region = decode_worked_example();
    region.fill(UVec3::ZERO..UVec3::splat(64), PaletteEntry::Air);

    let mut expected = one_record_table();
    expected.extend([0x01, 0x01]);
    assert_eq!(region.encode(), expected);

    region.fill(UVec3::ZERO..UVec3::splat(64), PaletteEntry::Unset);
    assert!(region.is_unset());
}

#[test]
fn a_range_writes_every_voxel_inside_it_and_none_outside() {
    let region = EditableRegion::empty(2);
    let mut filled = region.clone();
    filled.fill(UVec3::new(30, 2, 4)..UVec3::new(40, 8, 9), BRASS);
    for z in 0..12 {
        for y in 0..12 {
            for x in 20..50 {
                let inside =
                    (30..40).contains(&x) && (2..8).contains(&y) && (4..9).contains(&z);
                let expected = if inside { BRASS } else { PaletteEntry::Unset };
                assert_eq!(
                    filled.entry(UVec3::new(x, y, z)),
                    expected,
                    "[{x}, {y}, {z}]"
                );
            }
        }
    }
    let changed: Vec<UVec3> = region.changed_chunks(&filled).collect();
    assert_eq!(changed, [UVec3::ZERO, UVec3::X]);
}

#[test]
fn a_range_that_changes_nothing_or_is_empty_leaves_every_chunk_untouched() {
    let region = decode_worked_example();
    let mut copy = region.clone();
    copy.fill(UVec3::new(0, 0, 0)..UVec3::new(32, 16, 32), STONE);
    copy.fill(UVec3::new(32, 0, 0)..UVec3::new(64, 32, 32), BRASS);
    copy.fill(
        UVec3::new(5, 5, 5)..UVec3::new(5, 60, 60),
        PaletteEntry::Unset,
    );
    assert_eq!(region.changed_chunks(&copy).count(), 0);
}

#[test]
fn a_region_written_and_written_back_to_unset_says_it_is_unset() {
    let mut region = EditableRegion::empty(2);
    region.set(UVec3::new(3, 4, 5), STONE);
    region.fill(UVec3::new(0, 0, 0)..UVec3::new(4, 4, 4), BRASS);
    assert!(!region.is_unset());
    region.set(UVec3::new(3, 4, 5), PaletteEntry::Unset);
    region.fill(
        UVec3::new(0, 0, 0)..UVec3::new(4, 4, 4),
        PaletteEntry::Unset,
    );
    assert!(region.is_unset());
}
