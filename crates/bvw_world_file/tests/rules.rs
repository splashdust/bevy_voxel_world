//! Tests of the rules of the format that a reader applies outside any one
//! encoding: the geometry of regions, regions of columns, chunks and samples,
//! and the reading of fill hints. Each expected value is worked out by hand
//! from the pages in `docs/world-file-format/`.

use glam::{DVec3, IVec2, IVec3, UVec2, UVec3};

use bvw_world_file::geometry::{
    VoxelRange, cell_column, columns_at, columns_of_cell, columns_range, region_at,
    region_of_chunk, region_range, regions_overlapped, sample_of,
};
use bvw_world_file::markers::MarkerLocation;
use bvw_world_file::part_index::{ColumnsKey, RegionKey};

fn key(x: i32, y: i32, z: i32, level: u8) -> RegionKey {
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

mod geometry {
    use super::*;

    /// The voxels of every height over the columns from `min` up to, but not
    /// including, `max`, each `[x, z]`.
    fn over(min: [i32; 2], max: [i32; 2]) -> VoxelRange {
        VoxelRange::new(
            IVec3::new(min[0], i32::MIN, min[1]),
            IVec3::new(max[0], i32::MAX, max[1]),
        )
    }

    #[test]
    fn a_region_of_columns_covers_region_edge_times_two_to_its_level_columns_at_every_height()
     {
        assert_eq!(
            columns_range(columns(-1, -1, 0), 64),
            over([-64, -64], [0, 0])
        );
        assert_eq!(
            columns_range(columns(1, -2, 1), 128),
            over([128, -256], [384, 0])
        );
        assert_eq!(
            columns_range(columns(-8, 8, 3), 128),
            over([-1024, 1024], [0, 2048])
        );
        // A level-15 region of columns of edge 128 spans 4194304 columns.
        assert_eq!(
            columns_range(columns(-32768, 32768, 15), 128),
            over([-4194304, 4194304], [0, 8388608])
        );
    }

    #[test]
    fn the_region_of_columns_at_a_column_is_the_one_whose_range_holds_it() {
        let column = IVec2::new(-1, 300);
        assert_eq!(columns_at(column, 0, 128), columns(-1, 2, 0));
        assert_eq!(columns_at(column, 1, 128), columns(-2, 2, 1));
        assert_eq!(columns_at(column, 3, 128), columns(-8, 0, 3));
        assert_eq!(columns_at(column, 15, 128), columns(-32768, 0, 15));
        assert_eq!(columns_at(IVec2::new(0, -129), 0, 128), columns(0, -2, 0));
        assert_eq!(
            columns_at(IVec2::new(-1, 4194304), 15, 128),
            columns(-32768, 32768, 15)
        );
        assert_eq!(
            columns_at(IVec2::new(-4194305, 4194303), 15, 128),
            columns(-65536, 0, 15)
        );
    }

    #[test]
    fn a_cell_of_a_level_is_in_one_region_of_columns_at_that_level_at_one_place_of_it() {
        // A level-3 region of columns of edge 128 spans 1024 columns, and
        // holds 128² cells of 8 columns a side.
        assert_eq!(
            columns_of_cell(IVec2::new(-1, 130), 3, 128),
            (columns(-8, 8, 3), UVec2::new(127, 2))
        );
        assert_eq!(
            columns_of_cell(IVec2::new(0, 127), 3, 128),
            (columns(0, 0, 3), UVec2::new(0, 127))
        );
        // At level 0, a cell is a column.
        assert_eq!(
            columns_of_cell(IVec2::new(-65, 64), 0, 64),
            (columns(-2, 1, 0), UVec2::new(63, 0))
        );
        assert_eq!(
            columns_of_cell(IVec2::new(0, -1), 15, 128),
            (columns(0, -32768, 15), UVec2::new(0, 127))
        );
    }

    #[test]
    fn the_cell_of_a_region_of_columns_is_the_column_at_its_corner() {
        assert_eq!(
            cell_column(columns(-8, 8, 3), UVec2::new(127, 2), 128),
            IVec2::new(-8, 1040)
        );
        assert_eq!(
            cell_column(columns(-2, 1, 0), UVec2::new(63, 0), 64),
            IVec2::new(-65, 64)
        );
        assert_eq!(
            cell_column(columns(0, -32768, 15), UVec2::new(0, 127), 128),
            IVec2::new(0, -32768)
        );
        assert_eq!(
            cell_column(columns(-32768, 32768, 15), UVec2::new(1, 0), 128),
            IVec2::new(-4194304 + 32768, 4194304)
        );
        // Each cell reads the column at its corner: the cell of a column is the
        // place of its region of columns that reads it, and its range holds
        // it.
        for (column, level) in [
            (IVec2::new(-8, 1040), 3),
            (IVec2::new(-1, -1), 0),
            (IVec2::new(-32768, 65536), 15),
        ] {
            let cell = column >> i32::from(level);
            let (key, place) = columns_of_cell(cell, level, 128);
            assert_eq!(key, columns_at(column, level, 128));
            assert_eq!(cell_column(key, place, 128), column);
        }
    }

    #[test]
    fn a_region_covers_region_edge_times_two_to_its_level_voxels_from_its_position() {
        assert_eq!(
            region_range(key(1, 0, -2, 1), 128),
            VoxelRange::new(IVec3::new(128, 0, -256), IVec3::new(384, 256, 0))
        );
        assert_eq!(
            region_range(key(-1, 0, 0, 0), 64),
            VoxelRange::new(IVec3::new(-64, 0, 0), IVec3::new(0, 64, 64))
        );
    }

    #[test]
    fn a_region_as_wide_as_half_the_grid_ends_at_zero_on_the_negative_side() {
        let edge = 1 << 31;
        let negative = IVec3::splat(i32::MIN);
        let region = key(-1, -1, -1, 0);
        assert_eq!(region_at(IVec3::NEG_ONE, 0, edge), region);
        assert_eq!(
            region_range(region, edge),
            VoxelRange::new(negative, IVec3::ZERO)
        );
        let columns = columns(-1, -1, 0);
        assert_eq!(columns_at(IVec2::NEG_ONE, 0, edge), columns);
        assert_eq!(columns_range(columns, edge), over([i32::MIN; 2], [0; 2]));
        let last = UVec2::splat(edge - 1);
        assert_eq!(columns_of_cell(IVec2::NEG_ONE, 0, edge), (columns, last));
        assert_eq!(cell_column(columns, last, edge), IVec2::NEG_ONE);
        assert_eq!(
            region_of_chunk(IVec3::NEG_ONE, 0, edge),
            (region, UVec3::splat(edge / 32 - 1))
        );
        // A smaller region at a coarser level can span the same voxels.
        let coarse = region_at(IVec3::NEG_ONE, 16, 32768);
        assert_eq!(
            region_range(coarse, 32768),
            VoxelRange::new(negative, IVec3::ZERO)
        );
    }

    #[test]
    fn the_region_at_a_position_is_the_one_whose_range_holds_it() {
        let position = IVec3::new(-1, 5, 300);
        assert_eq!(region_at(position, 0, 128), key(-1, 0, 2, 0));
        assert_eq!(region_at(position, 1, 128), key(-2, 0, 2, 1));
        assert_eq!(region_at(position, 2, 128), key(-4, 0, 0, 2));
    }

    #[test]
    fn a_chunk_position_is_in_one_region_at_its_level_at_one_chunk_of_it() {
        // A level-1 region of edge 128 spans 256 voxels, and holds 4³ chunks
        // of 64 voxels each. A chunk position is its first voxel over 32.
        assert_eq!(
            region_of_chunk(IVec3::new(10, 0, 0), 1, 128),
            (key(2, 0, 0, 1), UVec3::new(1, 0, 0))
        );
        assert_eq!(
            region_of_chunk(IVec3::new(-2, 4, 6), 1, 128),
            (key(-2, 0, 0, 1), UVec3::new(3, 2, 3))
        );
        assert_eq!(
            region_of_chunk(IVec3::new(-1, 3, 0), 0, 64),
            (key(-1, 1, 0, 0), UVec3::new(1, 1, 0))
        );
    }

    #[test]
    fn a_position_reads_the_sample_at_it_rounded_down_to_its_level() {
        assert_eq!(sample_of(IVec3::new(33, -33, 0), 0), UVec3::new(1, 31, 0));
        assert_eq!(sample_of(IVec3::new(-1, 70, 5), 1), UVec3::new(31, 3, 2));
        assert_eq!(sample_of(IVec3::new(255, 0, -256), 3), UVec3::new(31, 0, 0));
    }

    #[test]
    fn a_voxel_or_a_point_overlaps_the_region_holding_it() {
        let voxel = MarkerLocation::Voxel(IVec3::new(-1, 0, 128));
        assert_eq!(
            regions_overlapped(&voxel, 0, 128).collect::<Vec<_>>(),
            [key(-1, 0, 1, 0)]
        );
        let point = MarkerLocation::Point(DVec3::new(127.5, 0.2, -0.1));
        assert_eq!(
            regions_overlapped(&point, 0, 128).collect::<Vec<_>>(),
            [key(0, 0, -1, 0)]
        );
        assert_eq!(
            regions_overlapped(&point, 1, 128).collect::<Vec<_>>(),
            [key(0, 0, -2, 1)]
        );
    }

    #[test]
    fn a_range_overlaps_every_region_it_shares_a_voxel_with() {
        let range =
            |min: IVec3, max: IVec3| MarkerLocation::Range(VoxelRange::new(min, max));
        assert_eq!(
            regions_overlapped(
                &range(IVec3::new(100, 0, 0), IVec3::new(300, 1, 1)),
                0,
                128
            )
            .collect::<Vec<_>>(),
            [key(0, 0, 0, 0), key(1, 0, 0, 0), key(2, 0, 0, 0)]
        );
        assert_eq!(
            regions_overlapped(&range(IVec3::ZERO, IVec3::splat(128)), 0, 128)
                .collect::<Vec<_>>(),
            [key(0, 0, 0, 0)]
        );
        assert_eq!(
            regions_overlapped(
                &range(IVec3::new(-10, 0, 127), IVec3::new(10, 1, 129)),
                1,
                128
            )
            .collect::<Vec<_>>(),
            [key(-2, 0, 0, 1), key(0, 0, 0, 1)]
        );
        assert_eq!(
            regions_overlapped(
                &range(IVec3::new(0, 127, 127), IVec3::new(1, 129, 129)),
                0,
                128
            )
            .collect::<Vec<_>>(),
            [
                key(0, 0, 0, 0),
                key(0, 1, 0, 0),
                key(0, 0, 1, 0),
                key(0, 1, 1, 0)
            ]
        );
    }

    #[test]
    fn an_unknown_location_overlaps_no_region() {
        assert_eq!(
            regions_overlapped(&MarkerLocation::Unknown, 0, 128).count(),
            0
        );
    }
}

mod fill_hints {
    use std::collections::HashMap;

    use bvw_world_file::fill_hints::{
        Hint, coarse_hints, given_hints, hint_in, listed_regions,
    };
    use bvw_world_file::hint_table::{ChunkHint, HintTable};
    use bvw_world_file::paletted::PaletteEntry;
    use bvw_world_file::part_index::RegionIndex;
    use bvw_world_file::{ObjectHash, ObjectRef};

    use super::*;

    fn index(keys: &[RegionKey]) -> RegionIndex {
        let mut index = RegionIndex::default();
        for (i, &key) in keys.iter().enumerate() {
            let part = ObjectRef {
                hash: ObjectHash::of(&[i as u8]),
                size: 1,
            };
            index.insert(key, part).unwrap();
        }
        index
    }

    /// The hints of the level-0 chunks of every listed region, by chunk
    /// position, as `listed_regions` gives them.
    fn level_0(
        index: &RegionIndex,
        table: Option<&HintTable>,
        region_edge: u32,
    ) -> HashMap<IVec3, Option<ChunkHint>> {
        let mut chunks = HashMap::new();
        for region in listed_regions(index, table, region_edge) {
            assert_eq!(index.get(&region.key), Some(region.part));
            for (chunk, hint) in region.chunks() {
                assert!(chunks.insert(chunk, hint).is_none(), "{chunk} given twice");
            }
        }
        chunks
    }

    const AIR: ChunkHint = ChunkHint::Uniform(PaletteEntry::Air);
    const STONE: ChunkHint = ChunkHint::Uniform(PaletteEntry::Material(3));

    #[test]
    fn a_listed_region_has_the_tables_hints_in_chunk_order_and_an_unlisted_one_none() {
        // Regions of edge 64 hold 2³ chunks, in chunk order
        // `cx + 2·cy + 4·cz`.
        let index = index(&[key(0, 0, 0, 0), key(-1, 0, 0, 0)]);
        let mut hints = vec![ChunkHint::Mixed; 8];
        hints[1] = AIR;
        hints[6] = STONE;
        let table = HintTable {
            regions: HashMap::from([
                (IVec3::ZERO, hints),
                // Listed by the table and not by the part index, so ignored.
                (IVec3::new(5, 0, 0), vec![AIR; 8]),
            ]),
        };
        let chunks = level_0(&index, Some(&table), 64);

        assert_eq!(chunks.len(), 16);
        assert_eq!(chunks[&IVec3::new(0, 0, 0)], Some(ChunkHint::Mixed));
        assert_eq!(chunks[&IVec3::new(1, 0, 0)], Some(AIR));
        assert_eq!(chunks[&IVec3::new(0, 1, 1)], Some(STONE));
        // The table doesn't list the region at [-1, 0, 0], so its chunks
        // have no hint, and are read to find out.
        assert_eq!(chunks[&IVec3::new(-2, 0, 0)], None);
        assert_eq!(chunks[&IVec3::new(-1, 1, 1)], None);
        assert!(!chunks.contains_key(&IVec3::new(10, 0, 0)));
    }

    #[test]
    fn without_a_table_every_chunk_of_a_listed_region_has_no_hint() {
        let index = index(&[key(0, 0, 0, 0), key(0, 0, 0, 1)]);
        let chunks = level_0(&index, None, 128);
        // Only level 0 is read: 4³ chunks of the one level-0 region.
        assert_eq!(chunks.len(), 64);
        assert!(chunks.values().all(Option::is_none));
    }

    #[test]
    fn a_chunk_no_hint_map_holds_is_uniformly_unset() {
        let hints = HashMap::from([(IVec3::ZERO, None)]);
        assert_eq!(hint_in(&hints, IVec3::ZERO), None);
        assert_eq!(hint_in(&hints, IVec3::X), Some(PaletteEntry::Unset));
    }

    #[test]
    fn a_coarse_chunk_is_uniform_only_when_every_level_0_chunk_under_it_is_the_same() {
        let air: Hint = Some(PaletteEntry::Air);
        let mut level_0: HashMap<IVec3, Hint> = HashMap::new();
        // The eight level-0 chunks under the level-1 chunk at [0, 0, 0] are
        // air.
        for z in 0..2 {
            for y in 0..2 {
                for x in 0..2 {
                    level_0.insert(IVec3::new(x, y, z), air);
                }
            }
        }
        // Under the level-1 chunk at [2, 0, 0], seven are air and one is
        // mixed.
        for z in 0..2 {
            for y in 0..2 {
                for x in 2..4 {
                    level_0.insert(IVec3::new(x, y, z), air);
                }
            }
        }
        level_0.insert(IVec3::new(3, 1, 1), None);
        // Under the level-1 chunk at [-2, 0, 0], one is air, and the seven
        // its map lacks, in unlisted regions, are uniformly unset.
        level_0.insert(IVec3::new(-1, 0, 0), air);
        // Under the level-1 chunk at [16, 0, 0], one is unset, as are the
        // seven the map lacks.
        level_0.insert(IVec3::new(16, 0, 0), Some(PaletteEntry::Unset));

        let levels = coarse_hints(level_0, 3);

        assert_eq!(levels.len(), 4);
        assert_eq!(hint_in(&levels[1], IVec3::new(0, 0, 0)), air);
        assert_eq!(hint_in(&levels[1], IVec3::new(2, 0, 0)), None);
        assert_eq!(hint_in(&levels[1], IVec3::new(-2, 0, 0)), None);
        assert_eq!(
            hint_in(&levels[1], IVec3::new(16, 0, 0)),
            Some(PaletteEntry::Unset)
        );
        // The level-2 chunk at [0, 0, 0] has air and unset under it.
        assert_eq!(hint_in(&levels[2], IVec3::new(0, 0, 0)), None);
        assert_eq!(
            hint_in(&levels[3], IVec3::new(16, 0, 0)),
            Some(PaletteEntry::Unset)
        );
        // A map holds only the chunks with a chunk of the level-0 map under
        // them.
        assert_eq!(levels[3].len(), 3);
    }

    /// Level-0 own hints of `hint` for every chunk in `min..max` on each
    /// axis.
    fn cube(min: i32, max: i32, hint: Hint) -> HashMap<IVec3, Hint> {
        let mut chunks = HashMap::new();
        for z in min..max {
            for y in min..max {
                for x in min..max {
                    chunks.insert(IVec3::new(x, y, z), hint);
                }
            }
        }
        chunks
    }

    #[test]
    fn a_chunk_has_a_given_hint_only_when_it_and_the_26_chunks_beside_it_share_its_own() {
        let air: Hint = Some(PaletteEntry::Air);
        // A listed region of 4³ chunks, all air but the mixed one at
        // [3, 3, 3].
        let mut level_0 = cube(0, 4, air);
        level_0.insert(IVec3::new(3, 3, 3), None);

        let given = given_hints(&coarse_hints(level_0, 0));

        assert_eq!(given.len(), 1);
        // Every chunk from [0, 0, 0] to [2, 2, 2] is air.
        assert_eq!(hint_in(&given[0], IVec3::new(1, 1, 1)), air);
        // Beside the mixed chunk.
        assert_eq!(hint_in(&given[0], IVec3::new(2, 2, 2)), None);
        // On the region's edge, beside unlisted chunks, which are unset.
        assert_eq!(hint_in(&given[0], IVec3::new(0, 1, 1)), None);
        assert_eq!(hint_in(&given[0], IVec3::new(3, 0, 0)), None);
        // Unlisted, beside the region.
        assert_eq!(hint_in(&given[0], IVec3::new(-1, 1, 1)), None);
        assert_eq!(hint_in(&given[0], IVec3::new(4, 4, 4)), None);
        // Unlisted, and beside no listed chunk: the map lacks it, so it is
        // unset.
        assert_eq!(
            hint_in(&given[0], IVec3::new(-2, 1, 1)),
            Some(PaletteEntry::Unset)
        );
        // The map holds the chunks of the region and the chunks beside it.
        assert_eq!(given[0].len(), 6 * 6 * 6);
    }

    #[test]
    fn at_level_1_the_chunks_beside_a_chunk_are_a_level_1_chunk_apart() {
        let air: Hint = Some(PaletteEntry::Air);
        // 6³ level-0 chunks of air, under the 3³ level-1 chunks from
        // [-2, -2, -2] to [2, 2, 2], two level-0 chunks apart.
        let level_0 = cube(-2, 4, air);

        let given = given_hints(&coarse_hints(level_0, 1));

        assert_eq!(given.len(), 2);
        // The level-1 chunk at the origin, amid level-1 chunks of air.
        assert_eq!(hint_in(&given[1], IVec3::ZERO), air);
        // One beside it, beside the unlisted level-1 chunk at [4, 0, 0].
        assert_eq!(hint_in(&given[1], IVec3::new(2, 0, 0)), None);
        assert_eq!(hint_in(&given[1], IVec3::new(4, 0, 0)), None);
        assert_eq!(
            hint_in(&given[1], IVec3::new(6, 0, 0)),
            Some(PaletteEntry::Unset)
        );
        // The level-1 chunks of air and the level-1 chunks beside them.
        assert_eq!(given[1].len(), 5 * 5 * 5);
        // At level 0, the chunk at the origin is amid chunks of air, and one
        // on the edge isn't.
        assert_eq!(hint_in(&given[0], IVec3::ZERO), air);
        assert_eq!(hint_in(&given[0], IVec3::new(-2, 0, 0)), None);
    }
}

mod limits {
    use bvw_world_file::paletted::longest_region_part;

    #[test]
    fn a_region_part_is_at_most_its_offsets_and_each_chunks_longest_record() {
        // Each chunk takes a 4-byte offset, and a record of at most a 3-byte
        // palette length, 32768 palette entries of at most 5 bytes, and
        // 32768 16-bit indices: 229383 bytes.
        assert_eq!(longest_region_part(32), 229_383);
        assert_eq!(longest_region_part(128), 64 * 229_383);
    }
}
