//! The derivations a save needs: fill hints from the voxels of a region, a hint
//! table rebuilt from an old one, and coarse parts patched from old ones or
//! built in full from the stored level below

use std::collections::HashMap;

use bvw_world_file::hint_table::{ChunkHint, HintTable};
use bvw_world_file::paletted::{EditableRegion, PaletteEntry};
use bvw_world_file::part_index::{RegionIndex, RegionKey};
use bvw_world_file::{ObjectHash, ObjectRef};
use glam::IVec3;

const STONE: PaletteEntry = PaletteEntry::Material(0);
const BRASS: PaletteEntry = PaletteEntry::Material(300);

/// Returns the part of the worked example of the `bvw:paletted` page, built
/// by hand from it: a region of edge 64 holding a chunk of stone under air,
/// one of brass, five of air and one unset.
fn paletted_worked_example() -> Vec<u8> {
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

/// The hints of the region of the `bvw:paletted` worked example, as the
/// `bvw:hint-table` worked example gives them.
fn worked_example_hints() -> Vec<ChunkHint> {
    let mut hints = vec![ChunkHint::Mixed, ChunkHint::Uniform(BRASS)];
    hints.extend([ChunkHint::Uniform(PaletteEntry::Air); 5]);
    hints.push(ChunkHint::Uniform(PaletteEntry::Unset));
    hints
}

/// Returns an index listing a part at each of `keys`, all one object.
fn index_of(keys: impl IntoIterator<Item = RegionKey>) -> RegionIndex {
    let object = ObjectRef {
        hash: ObjectHash::of(b"part"),
        size: 4,
    };
    let mut index = RegionIndex::default();
    for key in keys {
        index.insert(key, object).unwrap();
    }
    index
}

fn level_0(position: IVec3) -> RegionKey {
    RegionKey { position, level: 0 }
}

mod hint_table {
    use super::*;

    fn uniform(entry: PaletteEntry) -> Vec<ChunkHint> {
        vec![ChunkHint::Uniform(entry); 8]
    }

    #[test]
    fn a_rebuilt_table_replaces_changed_regions_and_keeps_only_what_the_source_lists() {
        let (kept, changed, removed, stray, added) =
            (IVec3::ZERO, IVec3::X, IVec3::Y, IVec3::Z, IVec3::NEG_ONE);
        let old = HintTable {
            regions: HashMap::from([
                (kept, worked_example_hints()),
                (changed, uniform(PaletteEntry::Air)),
                (removed, uniform(STONE)),
                (stray, uniform(BRASS)),
            ]),
        };
        // The source lists the kept, changed and added regions, and a region
        // at level 1, which a hint table never holds.
        let source = index_of([
            level_0(kept),
            level_0(changed),
            level_0(added),
            RegionKey {
                position: IVec3::new(2, 0, 0),
                level: 1,
            },
        ]);
        let rebuilt = old.rebuilt(
            &source,
            [
                (changed, Some(uniform(STONE))),
                (removed, None),
                (added, Some(uniform(BRASS))),
            ],
        );
        assert_eq!(
            rebuilt.regions,
            HashMap::from([
                (kept, worked_example_hints()),
                (changed, uniform(STONE)),
                (added, uniform(BRASS)),
            ])
        );
    }

    #[test]
    fn a_region_left_without_hints_is_left_out_of_the_rebuilt_table() {
        let old = HintTable {
            regions: HashMap::from([(IVec3::ZERO, worked_example_hints())]),
        };
        let source = index_of([level_0(IVec3::ZERO)]);
        let rebuilt = old.rebuilt(&source, [(IVec3::ZERO, None)]);
        assert!(rebuilt.regions.is_empty());
    }

    #[test]
    fn a_table_encodes_to_the_worked_example_of_its_page() {
        let table = HintTable {
            regions: HashMap::from([
                (
                    IVec3::new(-1, 0, 2),
                    vec![ChunkHint::Uniform(PaletteEntry::Air); 8],
                ),
                (IVec3::ZERO, worked_example_hints()),
            ]),
        };
        assert_eq!(
            table.encode(),
            [
                0x02, 0x00, 0x00, 0x00, 0x00, 0xaf, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
                0x01, 0x01, 0x00, 0x04, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
            ]
        );
    }
}

mod region_hints {
    use super::*;
    use bvw_world_file::paletted::PalettedRegion;

    #[test]
    fn the_worked_example_regions_hints_are_those_of_the_hint_table_page() {
        let part = paletted_worked_example();
        let decoded = PalettedRegion::decode(part.clone(), 2, |_| true).unwrap();
        assert_eq!(decoded.chunk_hints(), worked_example_hints());
        let editable = EditableRegion::decode(&part, 2, |_| true).unwrap();
        assert_eq!(editable.chunk_hints(), worked_example_hints());
    }

    #[test]
    fn a_chunk_whose_palette_lists_an_entry_no_sample_uses_can_be_uniform() {
        // One chunk, its palette air then stone, every index 0: all air.
        let mut part = vec![0x04, 0x00, 0x00, 0x00, 0x02, 0x01, 0x02];
        part.extend([0x00; 4096]);
        let uniform = [ChunkHint::Uniform(PaletteEntry::Air)];
        let decoded = PalettedRegion::decode(part.clone(), 1, |_| true).unwrap();
        assert_eq!(decoded.chunk_hints(), uniform);
        let editable = EditableRegion::decode(&part, 1, |_| true).unwrap();
        assert_eq!(editable.chunk_hints(), uniform);

        // One index set to stone makes it mixed.
        part[7 + 100] = 0x01;
        let decoded = PalettedRegion::decode(part, 1, |_| true).unwrap();
        assert_eq!(decoded.chunk_hints(), [ChunkHint::Mixed]);
    }

    #[test]
    fn a_written_chunk_whose_palette_listed_an_unused_entry_is_uniform_once_written_back()
    {
        // One chunk, its palette air then stone, every index 0: all air.
        let mut part = vec![0x04, 0x00, 0x00, 0x00, 0x02, 0x01, 0x02];
        part.extend([0x00; 4096]);
        let mut region = EditableRegion::decode(&part, 1, |_| true).unwrap();
        region.set(glam::UVec3::new(3, 4, 5), BRASS);
        assert_eq!(region.chunk_hints(), [ChunkHint::Mixed]);
        region.set(glam::UVec3::new(3, 4, 5), PaletteEntry::Air);
        assert_eq!(
            region.chunk_hints(),
            [ChunkHint::Uniform(PaletteEntry::Air)]
        );
    }

    #[test]
    fn a_written_chunk_is_uniform_once_every_sample_is_one_entry_again() {
        let mut region = EditableRegion::empty(1);
        region.set(glam::UVec3::new(3, 4, 5), STONE);
        assert_eq!(region.chunk_hints(), [ChunkHint::Mixed]);
        region.set(glam::UVec3::new(3, 4, 5), PaletteEntry::Unset);
        assert_eq!(
            region.chunk_hints(),
            [ChunkHint::Uniform(PaletteEntry::Unset)]
        );
    }
}

mod coarse_parts {
    use super::*;
    use bvw_world_file::coarse::{build_part, patch_part};
    use glam::UVec3;

    fn key(position: IVec3, level: u8) -> RegionKey {
        RegionKey { position, level }
    }

    #[test]
    fn a_level_1_part_is_point_sampled_from_level_0() {
        // Region edge 32: one chunk per region, and a level-1 region spans
        // two level-0 regions on each axis.
        let mut region = EditableRegion::empty(1);
        region.set(UVec3::new(2, 4, 6), STONE);
        region.set(UVec3::new(3, 3, 3), BRASS);
        let mut beside = EditableRegion::empty(1);
        beside.fill(UVec3::ZERO..UVec3::splat(32), PaletteEntry::Air);

        let built = build_part(
            key(IVec3::new(-2, 0, 0), 1),
            [
                (key(IVec3::new(-2, 0, 0), 0), &region),
                (key(IVec3::new(-1, 0, 0), 0), &beside),
            ],
            32,
        )
        .unwrap();
        assert_eq!(built.entry(UVec3::new(1, 2, 3)), STONE);
        // Voxel (3, 3, 3) lies between samples.
        assert_eq!(built.entry(UVec3::new(1, 1, 1)), PaletteEntry::Unset);
        assert_eq!(built.entry(UVec3::new(16, 0, 0)), PaletteEntry::Air);
        assert_eq!(built.entry(UVec3::new(31, 15, 15)), PaletteEntry::Air);
        // Above the two regions, nothing is listed.
        assert_eq!(built.entry(UVec3::new(20, 16, 0)), PaletteEntry::Unset);
    }

    #[test]
    fn a_part_with_nothing_listed_beneath_it_is_not_built() {
        assert!(build_part(key(IVec3::ZERO, 2), [], 32).is_none());
    }

    /// Returns a region of edge 32 whose every voxel is `entry`.
    fn all(entry: PaletteEntry) -> EditableRegion {
        let mut region = EditableRegion::empty(1);
        region.fill(UVec3::ZERO..UVec3::splat(32), entry);
        region
    }

    #[test]
    fn a_patch_samples_again_only_inside_the_changed_regions() {
        let (stone, brass) = (all(STONE), all(BRASS));
        let level_1 = key(IVec3::ZERO, 1);
        let old = build_part(
            level_1,
            [(level_0(IVec3::ZERO), &stone), (level_0(IVec3::X), &stone)],
            32,
        )
        .unwrap();
        let source = index_of([level_0(IVec3::ZERO), level_0(IVec3::X)]);
        let patched =
            patch_part(Some(old), level_1, [(IVec3::X, Some(&brass))], &source, 32)
                .unwrap();
        assert_eq!(patched.entry(UVec3::new(15, 3, 3)), STONE);
        assert_eq!(patched.entry(UVec3::new(16, 3, 3)), BRASS);

        // Removing the region makes its samples unset.
        let source = index_of([level_0(IVec3::ZERO)]);
        let patched =
            patch_part(Some(patched), level_1, [(IVec3::X, None)], &source, 32).unwrap();
        assert_eq!(patched.entry(UVec3::new(15, 3, 3)), STONE);
        assert_eq!(patched.entry(UVec3::new(16, 3, 3)), PaletteEntry::Unset);
    }

    #[test]
    fn a_region_holding_no_sample_at_the_level_leaves_the_part_as_it_is() {
        // At level 6, samples are 64 voxels apart, so the level-0 region at
        // x = 1, voxels 32 to 63, holds none.
        let level_6 = key(IVec3::ZERO, 6);
        let stone = all(STONE);
        let old = build_part(level_6, [(level_0(IVec3::ZERO), &stone)], 32).unwrap();
        let source = index_of([level_0(IVec3::ZERO), level_0(IVec3::X)]);
        let patched = patch_part(
            Some(old.clone()),
            level_6,
            [(IVec3::X, Some(&all(BRASS)))],
            &source,
            32,
        )
        .unwrap();
        assert_eq!(patched.changed_chunks(&old).count(), 0);
        assert_eq!(patched.encode(), old.encode());
    }

    #[test]
    fn a_patch_drops_the_part_once_nothing_beneath_it_is_listed_and_creates_it_for_the_first()
     {
        let level_2 = key(IVec3::new(-4, 0, 0), 2);
        let stone = all(STONE);
        let source = index_of([level_0(IVec3::new(-1, 0, 0))]);
        let created = patch_part(
            None,
            level_2,
            [(IVec3::new(-1, 0, 0), Some(&stone))],
            &source,
            32,
        )
        .unwrap();
        assert_eq!(created.entry(UVec3::new(24, 0, 0)), STONE);
        assert_eq!(created.entry(UVec3::new(23, 0, 0)), PaletteEntry::Unset);

        // A region listed elsewhere doesn't keep it.
        let source = index_of([level_0(IVec3::ZERO)]);
        let dropped = patch_part(
            Some(created),
            level_2,
            [(IVec3::new(-1, 0, 0), None)],
            &source,
            32,
        );
        assert!(dropped.is_none());
    }

    #[test]
    fn chunks_a_patch_doesnt_write_keep_their_records_as_read() {
        // A level-1 part of edge 64 holds 2³ chunks; the level-0 region at
        // the origin lies under its first chunk alone. Its last chunk is a
        // record of another writer: two palette entries, the second unused.
        let mut part = Vec::new();
        for chunk in 0..8u32 {
            part.extend(if chunk < 7 { 0x20u32 } else { 0x22 }.to_le_bytes());
        }
        part.extend([0x01, 0x00]);
        part.extend([0x02, 0x00, 0x01]);
        part.extend([0x00; 4096]);
        let old = EditableRegion::decode(&part, 2, |_| true).unwrap();

        let source = index_of([level_0(IVec3::ZERO), level_0(IVec3::ONE)]);
        let mut stone = EditableRegion::empty(2);
        stone.fill(UVec3::ZERO..UVec3::splat(64), STONE);
        let patched = patch_part(
            Some(old),
            key(IVec3::ZERO, 1),
            [(IVec3::ZERO, Some(&stone))],
            &source,
            64,
        )
        .unwrap();
        let encoded = patched.encode();
        let foreign = [&[0x02u8, 0x00, 0x01][..], &[0x00; 4096]].concat();
        assert!(
            encoded
                .windows(foreign.len())
                .any(|window| window == foreign),
            "the last chunk's record isn't kept as read"
        );
        assert_eq!(patched.entry(UVec3::new(31, 31, 31)), STONE);
        assert_eq!(patched.entry(UVec3::new(32, 0, 0)), PaletteEntry::Unset);
    }
}

/// Patching against full builds, over many generated edits.
mod generated_edits {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;
    use bvw_world_file::coarse::{build_part, patch_part};
    use glam::UVec3;

    /// A small deterministic generator, so a failure repeats.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: u32) -> u32 {
            (self.next() % u64::from(n)) as u32
        }

        fn entry(&mut self) -> PaletteEntry {
            [
                PaletteEntry::Unset,
                PaletteEntry::Air,
                STONE,
                BRASS,
                PaletteEntry::Material(5),
            ][self.below(5) as usize]
        }
    }

    /// The level-0 regions of a grid, by position.
    type Voxels = BTreeMap<[i32; 3], EditableRegion>;

    /// The parts of coarse copies, by key, as encoded.
    type Copies = BTreeMap<(u8, [i32; 3]), Vec<u8>>;

    fn source_of(voxels: &Voxels) -> RegionIndex {
        index_of(voxels.keys().map(|&p| level_0(IVec3::from_array(p))))
    }

    fn above(position: IVec3, level: u8) -> RegionKey {
        let level_i = i32::from(level);
        RegionKey {
            position: (position >> level_i) << level_i,
            level,
        }
    }

    /// Builds every stored level in full, each from the stored level below.
    fn full_build(voxels: &Voxels, levels: &[u8], region_edge: u32) -> Copies {
        let mut finer: BTreeMap<(u8, [i32; 3]), EditableRegion> = voxels
            .iter()
            .map(|(&p, region)| ((0, p), region.clone()))
            .collect();
        let mut copies = Copies::new();
        for &level in levels {
            let keys: BTreeSet<[i32; 3]> = finer
                .keys()
                .map(|&(_, p)| above(IVec3::from_array(p), level).position.to_array())
                .collect();
            let mut built = BTreeMap::new();
            for p in keys {
                let key = RegionKey {
                    position: IVec3::from_array(p),
                    level,
                };
                let parts = finer.iter().map(|(&(level, p), region)| {
                    (
                        RegionKey {
                            position: IVec3::from_array(p),
                            level,
                        },
                        region,
                    )
                });
                let part = build_part(key, parts, region_edge).unwrap();
                copies.insert((level, p), part.encode());
                built.insert((level, p), part);
            }
            finer = built;
        }
        copies
    }

    /// Patches `copies`, fresh for the voxels before the change, for the
    /// level-0 regions at `changed`, decoding each old part from its bytes
    /// and handing in only the changed regions.
    fn patch(
        copies: &Copies,
        voxels: &Voxels,
        changed: &BTreeSet<[i32; 3]>,
        levels: &[u8],
        region_edge: u32,
    ) -> Copies {
        let source = source_of(voxels);
        let mut patched = copies.clone();
        for &level in levels {
            let keys: BTreeSet<[i32; 3]> = changed
                .iter()
                .map(|&p| above(IVec3::from_array(p), level).position.to_array())
                .collect();
            for p in keys {
                let key = RegionKey {
                    position: IVec3::from_array(p),
                    level,
                };
                let old = copies.get(&(level, p)).map(|bytes| {
                    EditableRegion::decode(bytes, region_edge / 32, |_| true).unwrap()
                });
                let regions = changed
                    .iter()
                    .map(|&p| (IVec3::from_array(p), voxels.get(&p)));
                match patch_part(old, key, regions, &source, region_edge) {
                    Some(part) => patched.insert((level, p), part.encode()),
                    None => patched.remove(&(level, p)),
                };
            }
        }
        patched
    }

    /// Makes `saves` saves of 1 to 3 random edits each, in a grid of
    /// `region_edge`, and checks after each that the patched copies are
    /// byte for byte those of the full build.
    fn check(seed: u64, region_edge: u32, levels: &[u8], saves: usize) {
        let mut rng = Rng(seed);
        let n = region_edge / 32;
        let mut voxels = Voxels::new();
        let mut copies = full_build(&voxels, levels, region_edge);
        let mut history: Vec<([i32; 3], EditableRegion)> = Vec::new();
        let (mut added, mut removed, mut painted_back) = (0, 0, 0);
        for _ in 0..saves {
            let mut changed = BTreeSet::new();
            for _ in 0..1 + rng.below(3) {
                let position = [
                    rng.below(4) as i32 - 2,
                    rng.below(2) as i32 - 1,
                    rng.below(4) as i32 - 2,
                ];
                changed.insert(position);
                match rng.below(6) {
                    0 if voxels.contains_key(&position) => {
                        voxels.remove(&position);
                        removed += 1;
                    }
                    1 if !history.is_empty() => {
                        let (at, region) =
                            history[rng.below(history.len() as u32) as usize].clone();
                        changed.insert(at);
                        voxels.insert(at, region);
                        painted_back += 1;
                    }
                    _ => {
                        if !voxels.contains_key(&position) {
                            added += 1;
                        }
                        let region = voxels
                            .entry(position)
                            .or_insert_with(|| EditableRegion::empty(n));
                        let edge = region_edge;
                        for _ in 0..1 + rng.below(4) {
                            let start = UVec3::new(
                                rng.below(edge),
                                rng.below(edge),
                                rng.below(edge),
                            );
                            let size = UVec3::new(
                                1 + rng.below(edge),
                                1 + rng.below(edge),
                                1 + rng.below(edge),
                            );
                            region.fill(start..start + size, rng.entry());
                        }
                        for _ in 0..rng.below(20) {
                            let sample = UVec3::new(
                                rng.below(edge),
                                rng.below(edge),
                                rng.below(edge),
                            );
                            region.set(sample, rng.entry());
                        }
                        history.push((position, region.clone()));
                    }
                }
            }
            copies = patch(&copies, &voxels, &changed, levels, region_edge);
            let built = full_build(&voxels, levels, region_edge);
            assert_eq!(
                copies.keys().collect::<Vec<_>>(),
                built.keys().collect::<Vec<_>>(),
                "seed {seed}: the patched copies list other parts"
            );
            for (key, bytes) in &built {
                assert!(
                    copies[key] == *bytes,
                    "seed {seed}: the patched part {key:?} has other bytes"
                );
            }
        }
        assert!(
            added > 0 && removed > 0 && painted_back > 0,
            "seed {seed} made {added} adds, {removed} removals and {painted_back} \
             paintings back"
        );
    }

    #[test]
    fn patched_copies_are_the_full_builds_at_region_edge_32() {
        // At level 6, samples are 64 voxels apart: regions hold one sample
        // on each axis, or none.
        for seed in 1..=3u64 {
            check(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15), 32, &[1, 2, 6], 30);
        }
    }

    #[test]
    fn patched_copies_are_the_full_builds_at_region_edge_64_with_levels_skipped() {
        check(0x2545_f491_4f6c_dd1d, 64, &[2, 3, 7], 20);
    }
}

/// Full builds against the samples of level 0, and against the fixtures.
mod full_builds {
    use super::*;
    use bvw_world_file::Compression;
    use bvw_world_file::builder::WrittenFiles;
    use bvw_world_file::coarse::build_part;
    use bvw_world_file::fixtures::read_fixture;
    use bvw_world_file::manifest::{Manifest, SectionContent};
    use bvw_world_file::paletted::{PalettedRegion, longest_region_part};
    use glam::UVec3;

    #[test]
    fn every_level_built_from_the_stored_level_below_samples_level_0() {
        // Eight level-0 regions of edge 32 with a voxel pattern that differs
        // at every position, and gaps where no region is listed.
        let positions = [
            IVec3::ZERO,
            IVec3::new(1, 0, 0),
            IVec3::new(-1, 0, 0),
            IVec3::new(0, 1, 1),
            IVec3::new(-3, -1, 2),
            IVec3::new(2, 0, -2),
            IVec3::new(5, 0, 0),
            IVec3::new(-8, 0, 0),
        ];
        let voxel = |at: IVec3| match (at.x * 7 + at.y * 13 + at.z * 3).rem_euclid(5) {
            0 => PaletteEntry::Unset,
            1 => PaletteEntry::Air,
            2 => STONE,
            3 => BRASS,
            _ => PaletteEntry::Material(at.y.rem_euclid(3) as u32 + 10),
        };
        let level_0: Vec<(RegionKey, EditableRegion)> = positions
            .iter()
            .map(|&position| {
                let mut region = EditableRegion::empty(1);
                for i in 0..32 * 32 * 32 {
                    let sample = UVec3::new(i % 32, i / 32 % 32, i / 1024);
                    region.set(sample, voxel(position * 32 + sample.as_ivec3()));
                }
                (level_0(position), region)
            })
            .collect();
        let listed = |at: IVec3| positions.contains(&at.div_euclid(IVec3::splat(32)));

        let mut finer = level_0.clone();
        for level in [1u8, 2, 4, 6] {
            let level_i = i32::from(level);
            let mut keys: Vec<IVec3> = finer
                .iter()
                .map(|(key, _)| (key.position >> level_i) << level_i)
                .collect();
            keys.sort_by_key(|p| p.to_array());
            keys.dedup();
            let built: Vec<(RegionKey, EditableRegion)> = keys
                .into_iter()
                .map(|position| {
                    let key = RegionKey { position, level };
                    let parts = finer.iter().map(|(key, part)| (*key, part));
                    (key, build_part(key, parts, 32).unwrap())
                })
                .collect();
            for (key, part) in &built {
                for i in 0..32 * 32 * 32 {
                    let sample = UVec3::new(i % 32, i / 32 % 32, i / 1024);
                    let at = key.position * 32 + (sample.as_ivec3() << level_i);
                    let expected = if listed(at) {
                        voxel(at)
                    } else {
                        PaletteEntry::Unset
                    };
                    assert_eq!(
                        part.entry(sample),
                        expected,
                        "level {level} region {} sample {sample}",
                        key.position
                    );
                }
            }
            finer = built;
        }
    }

    /// Returns the bytes of the part `object` of a section compressed with
    /// `compression`, decompressed.
    fn part(
        files: &WrittenFiles,
        object: &bvw_world_file::ObjectRef,
        compression: &str,
        region_edge: u32,
    ) -> Vec<u8> {
        Compression::named(compression)
            .unwrap()
            .decompress(
                files[&object.part_path()].clone(),
                longest_region_part(region_edge),
            )
            .unwrap()
    }

    /// Returns the region index of the first section of `kind`, with the
    /// compression of the section.
    fn index<'a>(
        files: &WrittenFiles,
        manifest: &'a Manifest,
        kind: &str,
    ) -> (RegionIndex, &'a str) {
        let section = manifest
            .sections()
            .iter()
            .find(|s| s.kind() == kind)
            .unwrap();
        let SectionContent::Keyed { index, .. } = section.content() else {
            panic!("{kind} isn't keyed");
        };
        (
            RegionIndex::parse(&files[&index.index_path()]).unwrap(),
            section.compression(),
        )
    }

    #[test]
    fn the_hints_of_the_fill_hints_fixtures_voxels_are_its_committed_table() {
        let files = read_fixture("fill-hints");
        let manifest = Manifest::parse(&files["manifest.json"]).unwrap();
        let edge = manifest.region_edge();
        let (voxels, compression) = index(&files, &manifest, "bvw:voxels");
        let hints = voxels.parts().map(|(key, object)| {
            let region = PalettedRegion::decode(
                part(&files, &object, compression, edge),
                edge / 32,
                |_| true,
            )
            .unwrap();
            (key.position, Some(region.chunk_hints()))
        });
        let built = HintTable::default().rebuilt(&voxels, hints);

        let section = manifest
            .sections()
            .iter()
            .find(|s| s.kind() == "bvw:fill-hints")
            .unwrap();
        let SectionContent::Unkeyed(table) = section.content() else {
            panic!("the fill hints are keyed");
        };
        let committed = HintTable::decode(
            &part(&files, table, section.compression(), edge),
            edge / 32,
        )
        .unwrap();
        assert!(!committed.regions.is_empty());
        assert_eq!(built.regions, committed.regions);
    }

    #[test]
    fn the_coarse_voxels_fixtures_copies_built_from_its_level_0_are_its_committed_ones() {
        let files = read_fixture("coarse-voxels");
        let manifest = Manifest::parse(&files["manifest.json"]).unwrap();
        let edge = manifest.region_edge();
        let decode = |object, compression| {
            EditableRegion::decode(
                &part(&files, &object, compression, edge),
                edge / 32,
                |_| true,
            )
            .unwrap()
        };
        let (voxels, compression) = index(&files, &manifest, "bvw:voxels");
        let mut finer: Vec<(RegionKey, EditableRegion)> = voxels
            .parts()
            .map(|(key, object)| (key, decode(object, compression)))
            .collect();
        let (copies, compression) = index(&files, &manifest, "bvw:coarse-voxels");
        let mut checked = 0;
        for level in [1, 2] {
            let mut built = Vec::new();
            for (key, object) in copies.parts().filter(|(key, _)| key.level == level) {
                let parts = finer.iter().map(|(key, part)| (*key, part));
                let part = build_part(key, parts, edge).unwrap();
                let committed = decode(object, compression);
                for i in 0..edge * edge * edge {
                    let sample = UVec3::new(i % edge, i / edge % edge, i / (edge * edge));
                    assert_eq!(part.entry(sample), committed.entry(sample));
                }
                built.push((key, part));
                checked += 1;
            }
            finer = built;
        }
        assert_eq!(checked, 2);
    }
}
