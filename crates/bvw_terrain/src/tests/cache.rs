//! Column tiles shared between lookups, and the cache's bound

use bevy::math::IVec3;

use super::{chunk, hills, live, lookup, plain, tiles_filled};
use crate::TILE_CACHE_SIZE;

/// Every chunk of one chunk column, at one level, reads one tile, worked
/// out by whichever lookup first needs it.
#[test]
fn a_chunk_columns_lookups_share_one_tile() {
    let (terrain, _) = live(hills([-1000, -1000], [1000, 1000]));
    for level in [0, 2] {
        let before = tiles_filled(&terrain);
        let extent = 1 << level;
        let mut lookups: Vec<_> = (-8..8)
            .map(|y| {
                let key = chunk([extent, y * extent, -extent], level);
                (key, lookup(&terrain, key))
            })
            .collect();
        for (key, voxels) in &mut lookups {
            for step in 0..32 {
                voxels(key.min_voxel() + IVec3::splat(step << level));
            }
        }
        assert_eq!(tiles_filled(&terrain) - before, 1, "level {level}");
    }
}

/// Past the bound, the cache drops the tile used least recently: asked
/// again, it's worked out again, while one used since is still kept.
#[test]
fn past_its_bound_the_cache_drops_the_tile_used_least_recently() {
    let (terrain, _) = live(plain(
        5.0,
        Vec::new(),
        [-100_000, -100_000],
        [100_000, 100_000],
    ));
    let ask = |x: i32| {
        let key = chunk([x, 0, 0], 0);
        lookup(&terrain, key)(key.min_voxel());
    };
    for x in 0..TILE_CACHE_SIZE as i32 {
        ask(x);
    }
    assert_eq!(tiles_filled(&terrain), TILE_CACHE_SIZE);
    // The first is used again, so the second is now the least recent.
    ask(0);
    assert_eq!(tiles_filled(&terrain), TILE_CACHE_SIZE);
    ask(TILE_CACHE_SIZE as i32);
    assert_eq!(tiles_filled(&terrain), TILE_CACHE_SIZE + 1);
    ask(0);
    assert_eq!(
        tiles_filled(&terrain),
        TILE_CACHE_SIZE + 1,
        "the first is kept"
    );
    ask(1);
    assert_eq!(
        tiles_filled(&terrain),
        TILE_CACHE_SIZE + 2,
        "the second was dropped"
    );
}
