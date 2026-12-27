//! Fill hints: hint bounds, their slots and tables, and the hint rule

use std::sync::{Arc, Barrier};

use bevy::math::IVec3;
use bevy_voxel_world::prelude::{
    ChunkAnswer, ChunkKey, FillHint, VoxelRange, VoxelWorldGenerator,
    VoxelWorldGeneratorExt, WorldVoxel, generator_fn,
};
use bvw_terrain_core::settings::Fill;

use super::{chunk, filled_hint_slots, hills, hint_bounds, live, plain};
use crate::TerrainRefusal;
use crate::hints::{HintBounds, HintTables, TABLE_LIMIT};

/// The rectangle of these tests, as the fill's tests have it: from
/// (−300, −200) to (260, 330), so no edge lies on a chunk border.
const FROM: [i64; 2] = [-300, -200];
const TO: [i64; 2] = [260, 330];

/// Returns the key of the chunk at `level`, `y` chunks of that level up,
/// whose chunk column holds the level-0 column `column`.
fn chunk_holding(column: [i32; 2], y: i32, level: u8) -> ChunkKey {
    let mut key = ChunkKey::containing(IVec3::new(column[0], 0, column[1]), level);
    key.position.y = y << level;
    key
}

/// Hint bounds of a dry footprint, with the base top at its lowest surface.
fn dry(highest: Option<i32>, lowest: Option<i32>) -> HintBounds {
    HintBounds {
        highest_surface: highest,
        lowest_surface: lowest,
        highest_water_top: None,
        lowest_water_top: None,
        base_top: lowest,
    }
}

/// A slot is empty until its chunk column is asked about, and then holds
/// the highest and lowest kept surface rounded outward to whole voxels,
/// empty water tops, and the base top at the lowest surface. The base
/// height 10.3 keeps 2,637/256, about 10.3008: the highest surface is 11,
/// the lowest 10.
#[test]
fn a_slot_is_filled_when_first_asked_for_with_the_surface_rounded_outward() {
    let (terrain, _) = live(plain(10.3, Vec::new(), [-1000, -1000], [1000, 1000]));
    assert_eq!(filled_hint_slots(&terrain), 0, "no slot is filled up front");

    let key = chunk([0, 0, 0], 0);
    assert_eq!(hint_bounds(&terrain, key), dry(Some(11), Some(10)));
    assert_eq!(filled_hint_slots(&terrain), 1);
    // Another chunk of the same chunk column reads the same slot.
    terrain.fill_hint(chunk([0, 5, 0], 0));
    assert_eq!(filled_hint_slots(&terrain), 1);
    // Another level's chunk column has its own.
    terrain.fill_hint(chunk([0, 0, 0], 3));
    assert_eq!(filled_hint_slots(&terrain), 2);

    // Halfway: a kept surface of exactly 10.5 rounds out to 11 and 10.
    let (terrain, _) = live(plain(10.5, Vec::new(), [-1000, -1000], [1000, 1000]));
    assert_eq!(hint_bounds(&terrain, key), dry(Some(11), Some(10)));
}

/// The hint rule over a flat surface at about 10.3: a chunk from 32 up is
/// air, one from 0 to 32 crosses the surface, and one up to 0 is the base
/// material, at level 0 and at level 3. A chunk wholly at or above 11 is
/// air, and one wholly below 10 stone, by the bounds rounded outward.
#[test]
fn the_hint_rule_hints_air_above_the_highest_surface_and_stone_below_the_base_top() {
    let (terrain, _) = live(plain(10.3, Vec::new(), [-1000, -1000], [1000, 1000]));
    let stone = FillHint::Uniform(WorldVoxel::Solid(0));
    let air = FillHint::Uniform(WorldVoxel::Unset);
    for (y, expected) in [
        (-5, stone),
        (-1, stone),
        (0, FillHint::Unknown),
        (1, air),
        (40, air),
    ] {
        assert_eq!(
            terrain.fill_hint(chunk([0, y, 0], 0)),
            expected,
            "level 0, y {y}"
        );
    }
    for (y, expected) in [(-8, stone), (0, FillHint::Unknown), (8, air)] {
        assert_eq!(
            terrain.fill_hint(chunk([0, y, 0], 3)),
            expected,
            "level 3, y {y}"
        );
    }

    // A surface at 43.7 keeps 44 as its highest and 43 as its lowest: the
    // chunk from 32 to 64 crosses it, and the one from 64 is air.
    let (terrain, _) = live(plain(43.7, Vec::new(), [-1000, -1000], [1000, 1000]));
    assert_eq!(terrain.fill_hint(chunk([0, 1, 0], 0)), FillHint::Unknown);
    assert_eq!(terrain.fill_hint(chunk([0, 2, 0], 0)), air);
    assert_eq!(terrain.fill_hint(chunk([0, 0, 0], 0)), stone);
}

/// Each level from 0 to 15 has a table sized to the chunk columns that
/// meet the rectangle: from (−300, −200) to (260, 330), level 0's chunk
/// columns run from −10 to 8 along x and from −7 to 10 along z, 19 × 18;
/// level 1's from −5 to 4 and from −4 to 5, 10 × 10; level 3's, 256
/// voxels across, from −2 to 1 and from −1 to 1, 4 × 3; and from level 4
/// up to 15, from −1 to 0 along both, 2 × 2, since the rectangle holds the
/// origin.
#[test]
fn each_level_has_a_table_over_the_chunk_columns_that_meet_the_rectangle() {
    let sizes = HintTables::new(FROM, TO).expect("small tables").sizes();
    assert_eq!(sizes.len(), 16, "levels 0 to 15");
    assert_eq!(sizes[0], 19 * 18);
    assert_eq!(sizes[1], 10 * 10);
    assert_eq!(sizes[3], 4 * 3);
    assert_eq!(sizes[4], 2 * 2);
    assert_eq!(sizes[5], 2 * 2);
    assert_eq!(sizes[15], 2 * 2);

    // Every level-0 chunk column of the rectangle has its slot: asking
    // about each fills one more.
    let (terrain, _) = live(plain(10.3, Vec::new(), FROM, TO));
    let mut asked = 0;
    for x in -10..=8 {
        for z in -7..=10 {
            terrain.fill_hint(chunk([x, 0, z], 0));
            asked += 1;
            assert_eq!(filled_hint_slots(&terrain), asked);
        }
    }
}

/// Wholly beyond the rectangle, a chunk column's bounds are the fill
/// column's constants, read with no table: with `floor`, the fill height
/// for both surfaces and the base top, and with `none`, nothing at all, so
/// every chunk there is air. Across the edge, the part within combines
/// with them.
#[test]
fn beyond_the_rectangle_the_bounds_are_the_fill_columns_constants() {
    let air = FillHint::Uniform(WorldVoxel::Unset);
    for fill in [Fill::Floor, Fill::None] {
        let mut settings = plain(10.3, Vec::new(), FROM, TO);
        settings.fill = fill;
        let (terrain, _) = live(settings);
        let wholly_beyond = [0, 3, 6]
            .into_iter()
            .flat_map(|level| {
                [[-5_000, 0], [0, 5_000], [9_000, -9_000]].map(|column| (level, column))
            })
            .chain([(15, [-3_000_000, 0]), (15, [0, 2_100_000])]);
        {
            for (level, column) in wholly_beyond {
                let key = chunk_holding(column, 0, level);
                let expected = match fill {
                    Fill::Floor => dry(Some(-40), Some(-40)),
                    Fill::None => HintBounds::NOTHING,
                };
                assert_eq!(hint_bounds(&terrain, key), expected, "{fill:?}, {key:?}");
            }
        }
        assert_eq!(filled_hint_slots(&terrain), 0, "{fill:?}: no slot is read");

        // Across the edge: the rectangle's corner, at levels 0 and 3.
        for level in [0, 3] {
            let key = chunk_holding([-300, -200], 0, level);
            let expected = match fill {
                Fill::Floor => dry(Some(11), Some(-40)),
                Fill::None => dry(Some(11), None),
            };
            assert_eq!(
                hint_bounds(&terrain, key),
                expected,
                "{fill:?}, level {level}"
            );
        }

        // With `none`, every key wholly beyond is air, however low.
        if fill == Fill::None {
            for y in [-1_000, -2, -1, 0, 1, 1_000] {
                for level in [0, 4] {
                    let key = chunk_holding([-5_000, 3_000], y, level);
                    assert_eq!(terrain.fill_hint(key), air, "{key:?}");
                }
            }
        }
    }
}

/// Threads that race to fill one slot store the same bounds, the bounds a
/// lone fill gives.
#[test]
fn concurrent_fills_of_one_slot_store_the_same_bounds() {
    const THREADS: usize = 16;
    let key = chunk_holding([100, -60], 0, 2);
    let (alone, _) = live(hills(FROM, TO));
    let expected = hint_bounds(&alone, key);

    for _ in 0..8 {
        let (terrain, _) = live(hills(FROM, TO));
        let terrain = Arc::new(terrain);
        let barrier = Arc::new(Barrier::new(THREADS));
        let threads: Vec<_> = (0..THREADS)
            .map(|_| {
                let (terrain, barrier) = (Arc::clone(&terrain), Arc::clone(&barrier));
                std::thread::spawn(move || {
                    barrier.wait();
                    hint_bounds(&terrain, key)
                })
            })
            .collect();
        for thread in threads {
            assert_eq!(thread.join().expect("the thread finishes"), expected);
        }
        assert_eq!(filled_hint_slots(&terrain), 1);
        assert_eq!(hint_bounds(&terrain, key), expected);
    }
}

/// A change through the handle that invalidates everything empties every
/// slot before the world takes the range, and the hints then follow the new
/// settings.
#[test]
fn a_change_that_invalidates_everything_empties_every_slot() {
    let (terrain, handle) = live(plain(10.3, Vec::new(), FROM, TO));
    let crossing = chunk([0, 1, 0], 0);
    assert_eq!(
        terrain.fill_hint(crossing),
        FillHint::Uniform(WorldVoxel::Unset)
    );
    for level in 0..=5 {
        terrain.fill_hint(chunk([0, 0, 0], level));
    }
    assert_eq!(filled_hint_slots(&terrain), 6);

    handle
        .set(plain(50.3, Vec::new(), FROM, TO))
        .expect("the settings are accepted");
    assert_eq!(
        filled_hint_slots(&terrain),
        0,
        "emptied before the range is taken"
    );
    assert_eq!(terrain.take_invalidations(), vec![VoxelRange::EVERYTHING]);
    assert_eq!(terrain.fill_hint(crossing), FillHint::Unknown);
    assert_eq!(hint_bounds(&terrain, crossing), dry(Some(51), Some(50)));
}

/// Under `WithFallback`, beneath a generator that hints `Uniform(Unset)`,
/// the terrain's hints pass through: air, stone and `Unknown` alike.
#[test]
fn beneath_a_generator_that_hints_unset_the_terrains_hints_pass_through() {
    let (terrain, _) = live(plain(10.3, Vec::new(), FROM, TO));
    let expected = [
        (chunk([0, 1, 0], 0), FillHint::Uniform(WorldVoxel::Unset)),
        (
            chunk([0, -1, 0], 0),
            FillHint::Uniform(WorldVoxel::Solid(0)),
        ),
        (chunk([0, 0, 0], 0), FillHint::Unknown),
    ];
    let above = generator_fn(|_: ChunkKey| |_: IVec3| WorldVoxel::<u32>::Unset)
        .with_fill_hint(|_| FillHint::Uniform(WorldVoxel::Unset));
    let stack = above.with_fallback(terrain);
    for (key, hint) in expected {
        assert_eq!(stack.fill_hint(key), hint, "{key:?}");
        assert!(matches!(stack.chunk(key), ChunkAnswer::Voxels(_)));
    }
}

/// The bytes the tables over a rectangle 2²⁰ voxels a side need: at level
/// L, (2¹⁵⁻ᴸ)² chunk columns, so (4¹⁶ − 1)/3 = 1,431,655,765 over levels 0
/// to 15, at 44 bytes a slot.
const SQUARE_OF_2_20_BYTES: u64 = 1_431_655_765 * 44;

/// The tables need about 44 bytes a chunk column at level 0 and a third
/// more for the coarser levels, worked out without allocating them.
#[test]
fn the_tables_say_how_many_bytes_they_need() {
    let side = 1 << 20;
    assert_eq!(
        HintTables::bytes_needed([0, 0], [side, side]),
        SQUARE_OF_2_20_BYTES
    );
    // From (−300, −200) to (260, 330): 342 slots at level 0, 100 at level
    // 1, 30 at level 2 (5 × 6), 12 at level 3, and 4 at each of the 12
    // levels from 4 up.
    let slots = 342 + 100 + 30 + 12 + 4 * 12;
    assert_eq!(HintTables::bytes_needed(FROM, TO), slots * 44);
}

/// Keeps a limit on the bytes hint tables made on this thread may take
/// while it lives.
struct Limit;

impl Limit {
    fn set(bytes: u64) -> Self {
        TABLE_LIMIT.with(|limit| limit.set(bytes));
        Self
    }
}

impl Drop for Limit {
    fn drop(&mut self) {
        TABLE_LIMIT.with(|limit| limit.set(u64::MAX));
    }
}

/// Over a rectangle 2²⁰ voxels a side, hint tables that can't be allocated
/// refuse the settings, saying how many bytes they need, and never panic:
/// `Terrain::live` refuses them, and the handle refuses them and keeps the
/// settings it had.
///
/// An allocation that large may well succeed on a machine that overcommits
/// memory, and then fill it, so the test refuses past a limit of 1 GiB
/// that it sets, through the same path a failed allocation takes.
#[test]
fn tables_that_cant_be_allocated_refuse_the_settings_naming_their_bytes() {
    let side = 1 << 20;
    let refused = vec![TerrainRefusal::HintTables {
        bytes: SQUARE_OF_2_20_BYTES,
    }];
    let (terrain, handle) = live(plain(10.3, Vec::new(), FROM, TO));
    let crossing = chunk([0, 0, 0], 0);
    assert_eq!(terrain.fill_hint(crossing), FillHint::Unknown);

    let _limit = Limit::set(1 << 30);
    let huge = plain(10.3, Vec::new(), [0, 0], [side, side]);
    let result =
        crate::Terrain::<u32>::live(huge.clone(), super::materials(), |m| Some(m.id()));
    assert_eq!(result.err(), Some(refused.clone()));
    assert_eq!(
        refused[0].to_string(),
        "The hint tables over the terrain rectangle need 62992853660 bytes, \
         which couldn't be allocated"
    );

    assert_eq!(handle.set(huge), Err(refused));
    assert!(terrain.take_invalidations().is_empty());
    assert_eq!(handle.settings().rectangle.to.x, TO[0]);
    assert_eq!(terrain.fill_hint(crossing), FillHint::Unknown);
    assert_eq!(hint_bounds(&terrain, crossing), dry(Some(11), Some(10)));
}

/// With the bar-weight terrain's three cave carvers, which reach 128
/// voxels below the surface at most, a chunk below the base top and more
/// than 128 below the lowest surface over its footprint is still rock, and
/// one below the base top within that band isn't hinted. A carver whose
/// width is a number, bounded by neither depth nor height, keeps every
/// chunk below the surface `Unknown`.
#[test]
fn chunks_below_every_carvers_reach_are_rock_and_those_in_reach_are_not() {
    let mut settings = super::stacks::bar_weight_caves();
    settings.material_rules.clear();
    let stone = FillHint::Uniform(WorldVoxel::Solid(0));
    let (terrain, _) = live(settings.clone());
    let (mut rock, mut in_band) = (0, 0);
    for column in [[0, 0], [-700, 300], [96, 900]] {
        let bounds = hint_bounds(&terrain, chunk_holding(column, 0, 0));
        let lowest = i64::from(bounds.lowest_surface.expect("ground"));
        let base_top = i64::from(bounds.base_top.expect("a base top"));
        for y in -24..4 {
            let key = chunk_holding(column, y, 0);
            let top = i64::from(key.min_voxel().y) + 32;
            let hint = terrain.fill_hint(key);
            if top <= base_top && (top as f64) - 0.5 < (lowest - 128) as f64 {
                assert_eq!(hint, stone, "{key:?} below every reach");
                rock += 1;
            } else if top <= base_top && top > lowest - 128 + 1 {
                assert_eq!(hint, FillHint::Unknown, "{key:?} in reach");
                in_band += 1;
            }
        }
    }
    assert!(rock > 0 && in_band > 0, "{rock} {in_band}");

    let mut numeric = settings;
    numeric.cave_carvers[2].shape =
        bvw_terrain_core::settings::CaveShape::Fissures { width: 1.0.into() };
    let (terrain, _) = live(numeric);
    for column in [[0, 0], [-700, 300]] {
        let bounds = hint_bounds(&terrain, chunk_holding(column, 0, 0));
        let lowest = bounds.lowest_surface.expect("ground");
        for level in 0..=5u8 {
            for y in -40..0 {
                let key = chunk_holding(column, y, level);
                let top = key.min_voxel().y + key.voxel_extent();
                if top <= lowest {
                    assert_eq!(terrain.fill_hint(key), FillHint::Unknown, "{key:?}");
                }
            }
        }
    }
}

/// A rule over depth below a cave below 1, in the base, leaves rock hints
/// from 1 voxel below the deepest the carvers reach: over a flat surface
/// at about 32.3, its lowest 32, rooms carving down to 128 below it reach
/// down to about −95.7. Without the rule, the chunk from −128 to −96 lies
/// below that and is hinted stone; with it, the base top is the lowest
/// cave air less 1, about −96.7, rounded down to −97, so that chunk isn't,
/// and the one below it is.
#[test]
fn a_rule_over_depth_below_a_cave_leaves_rock_hints_from_1_below_the_carvers_reach() {
    use super::stacks::{
        GRAVEL, cave_carver, in_soil, material_rule, over_built_in, range_over,
    };
    use bvw_terrain_core::BuiltInInput;
    use bvw_terrain_core::settings::{CaveShape, Style};

    let mut settings = plain(32.3, Vec::new(), [-1000, -1000], [1000, 1000]);
    settings.cave_carvers = vec![cave_carver(
        1,
        CaveShape::Rooms {
            style: Style::Fbm,
            openness: over_built_in(
                BuiltInInput::Depth,
                &[(0.0, 0.0), (16.0, 0.35), (112.0, 0.35), (128.0, 0.0)],
            ),
        },
        64.0,
        1.0,
        1,
    )];
    let stone = FillHint::Uniform(WorldVoxel::Solid(0));
    let (terrain, _) = live(settings.clone());
    assert_eq!(
        hint_bounds(&terrain, chunk([0, 0, 0], 0)).base_top,
        Some(32)
    );
    assert_eq!(terrain.fill_hint(chunk([0, -4, 0], 0)), stone);
    assert_eq!(terrain.fill_hint(chunk([0, -3, 0], 0)), FillHint::Unknown);

    settings.material_rules = vec![material_rule(
        2,
        GRAVEL,
        vec![
            in_soil(&[], true),
            range_over(BuiltInInput::DepthBelowCave, None, Some(1.0.into())),
        ],
    )];
    let (terrain, _) = live(settings);
    assert_eq!(
        hint_bounds(&terrain, chunk([0, 0, 0], 0)).base_top,
        Some(-97)
    );
    assert_eq!(terrain.fill_hint(chunk([0, -4, 0], 0)), FillHint::Unknown);
    assert_eq!(terrain.fill_hint(chunk([0, -5, 0], 0)), stone);
}

/// A fill hint for opaque voxels stops spawning rays without drawing a
/// mesh. The top chunk needs a mesh even at a chunk boundary.
#[test]
fn the_hint_keeps_exposed_top_faces_at_chunk_boundaries() {
    for height in [-256.0, 0.0, 0.25, 0.5, 256.0] {
        let (terrain, _) = live(plain(height, Vec::new(), [-1000, -1000], [1000, 1000]));
        for level in [0, 1, 3] {
            let at =
                |dy| ChunkKey::containing(IVec3::new(0, height as i32 + dy, 0), level);
            assert_eq!(
                terrain.fill_hint(at(-1)),
                FillHint::Unknown,
                "height {height}, level {level}"
            );
            assert_eq!(
                terrain.fill_hint(at(-1 - (32 << level))),
                FillHint::Uniform(WorldVoxel::Solid(0)),
            );
        }
    }
}
