//! Stored columns from a `PrecomputedTerrain`: the same voxels as live
//! columns, regions not yet in, failed and held, the cache of decoded
//! regions, and the stored hint bounds

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use bevy::math::IVec3;
use bevy_voxel_world::prelude::{
    ChunkAnswer, ChunkKey, VoxelRange, VoxelWorldGenerator, VoxelWorldGeneratorExt,
    WorldVoxel, generator_fn,
};
use bvw_terrain_core::TerrainSettings;
use bvw_terrain_core::precompute::PrecomputedTerrain;
use bvw_terrain_core::settings::Fill;
use bvw_world_file::part_index::ColumnsKey;

use super::stacks::{bar_weight_caves, bar_weight_materials};
use super::{cells, hills, hint_bounds, live, lookup, materials, plain, precomputed};
use crate::hints::chunk_column_size;
use crate::materials::Binding;
use crate::stored::{
    PrecomputedSupply, RegionSupply, StoredSource, Supplied, decoded_here,
};
use crate::{REGION_CACHE_SIZE, Terrain, TerrainRefusal};

/// The small rectangle of the proofs: from (−70, −45) to (90, 75), so no
/// edge lies on a chunk border, and with a region edge of 32 it spans
/// several regions of columns at level 0.
pub(super) const FROM: [i64; 2] = [-70, -45];
pub(super) const TO: [i64; 2] = [90, 75];

/// The region edge of these tests: the least a world file allows.
pub(super) const EDGE: u32 = 32;

/// Returns the bar-weight reference terrain's stack with its soil layers
/// and material rules over the small rectangle, with `fill`, a floor at
/// −40, and a fill margin of 24.
pub(super) fn small(fill: Fill) -> TerrainSettings {
    let mut settings = bar_weight_materials();
    settings.rectangle = super::rectangle(FROM, TO);
    settings.fill = fill;
    settings.fill_margin = 24.0;
    // Nothing reads the rivers and lakes pass's result into voxels yet, and
    // its stage is one these tests don't count.
    settings.water.enabled = false;
    settings
}

/// Returns the binding of each material to its ID.
fn by_id() -> Binding<u32> {
    Arc::new(|material| Some(material.id()))
}

/// Returns a terrain over `result`'s stored columns, binding each material
/// to its ID.
pub(super) fn stored(result: PrecomputedTerrain) -> Terrain<u32> {
    Terrain::precomputed(result, |material| Some(material.id()))
        .expect("the result is accepted")
}

/// Returns the first columns of the chunk columns at `level` that meet the
/// rectangle from `from` to `to`, and those beside them.
pub(super) fn chunk_columns(level: u8, from: [i64; 2], to: [i64; 2]) -> Vec<[i32; 2]> {
    let size = chunk_column_size(level);
    let along = |axis: usize| {
        let first = from[axis].div_euclid(size) - 1;
        let last = (to[axis] - 1).div_euclid(size) + 1;
        (first..=last).map(move |index| (index * size) as i32)
    };
    along(1)
        .flat_map(|z| along(0).map(move |x| [x, z]))
        .collect()
}

/// Returns the key of the chunk at `level` whose chunk column's first
/// column is `first`, `y` chunks of that level up.
fn key(level: u8, first: [i32; 2], y: i32) -> ChunkKey {
    ChunkKey::new(IVec3::new(first[0] / 32, y << level, first[1] / 32), level)
}

/// Returns the chunks of the chunk column at `level` whose first column is
/// `first` from below the base top, or the lowest surface, up past the
/// highest surface, by `live`'s hint bounds.
pub(super) fn around_the_surface(
    live: &Terrain<u32>,
    level: u8,
    first: [i32; 2],
) -> Vec<ChunkKey> {
    let bounds = hint_bounds(live, key(level, first, 0));
    let extent = chunk_column_size(level);
    let highest = i64::from(bounds.highest_surface.unwrap_or(0));
    let lowest = i64::from(
        bounds
            .base_top
            .or(bounds.lowest_surface)
            .unwrap_or(-40)
            .min(-40),
    );
    let (bottom, top) = (
        lowest.div_euclid(extent) - 1,
        highest.div_euclid(extent) + 1,
    );
    (bottom..=top)
        .map(|y| key(level, first, y as i32))
        .collect()
}

/// Asserts that every sample of each of `keys` is the same voxel in
/// `stored` as in `live`, and returns the materials of the solid ones.
pub(super) fn assert_same_voxels(
    stored: &impl VoxelWorldGenerator<u32>,
    live: &impl VoxelWorldGenerator<u32>,
    keys: &[ChunkKey],
    at: &str,
) -> BTreeSet<u32> {
    let mut materials = BTreeSet::new();
    for key in keys {
        let mut stored = lookup(stored, *key);
        let mut live = lookup(live, *key);
        for position in cells(*key) {
            let voxel = stored(position);
            assert_eq!(voxel, live(position), "{at}: {key:?} at {position}");
            if let WorldVoxel::Solid(material) = voxel {
                materials.insert(material);
            }
        }
    }
    materials
}

/// For the same settings, with soil layers and material rules on,
/// `Terrain::precomputed` and `Terrain` over live columns give the same
/// voxels, bit for bit, for every chunk at levels 0 to 5 within the small
/// rectangle and across its edge, from below the base top up past the
/// surface, with a `floor` fill and with `none`.
#[test]
fn stored_columns_give_the_voxels_live_columns_give() {
    for fill in [Fill::Floor, Fill::None] {
        let settings = small(fill);
        let stored = stored(precomputed(settings.clone(), EDGE));
        let (live, _) = live(settings);
        let mut materials = BTreeSet::new();
        for level in 0..=5u8 {
            for first in chunk_columns(level, FROM, TO) {
                let keys = around_the_surface(&live, level, first);
                let at = format!("{fill:?}, level {level}");
                materials.extend(assert_same_voxels(&stored, &live, &keys, &at));
            }
        }
        // The rules show, not the base material alone: the rectangle lies
        // low, where the sand rule takes the soil layers.
        assert!(materials.contains(&12), "{fill:?}: {materials:?}");
        assert!(materials.contains(&0), "{fill:?}: {materials:?}");
    }
}

/// A supply over a precomputed terrain that answers its regions as a test
/// sets: some not yet, some failed, and the top level lower than the
/// terrain's.
struct Gated {
    inner: PrecomputedSupply,
    top_level: u8,
    not_yet: Arc<Mutex<Vec<ColumnsKey>>>,
    failed: Arc<Mutex<Vec<ColumnsKey>>>,
}

impl RegionSupply for Gated {
    fn region_edge(&self) -> u32 {
        self.inner.region_edge()
    }

    fn top_level(&self) -> u8 {
        self.top_level
    }

    fn fields(&self) -> &[String] {
        self.inner.fields()
    }

    fn cue_readings(&self) -> &[bvw_world_file::precomputed_terrain::CueReading] {
        self.inner.cue_readings()
    }

    fn value_maps(&self) -> &[String] {
        self.inner.value_maps()
    }

    fn region(&self, key: ColumnsKey) -> Supplied {
        if self.not_yet.lock().unwrap().contains(&key) {
            return Supplied::NotYet;
        }
        if self.failed.lock().unwrap().contains(&key) {
            return Supplied::Failed;
        }
        self.inner.region(key)
    }
}

/// The regions a test holds back as not yet, and as failed.
#[derive(Clone, Default)]
struct Gates {
    not_yet: Arc<Mutex<Vec<ColumnsKey>>>,
    failed: Arc<Mutex<Vec<ColumnsKey>>>,
}

/// Returns a terrain over `result` whose supply answers as `gates` say,
/// with `top_level` its top level.
fn gated(result: &PrecomputedTerrain, top_level: u8, gates: &Gates) -> Terrain<u32> {
    let supply = Gated {
        inner: PrecomputedSupply::new(result, REGION_CACHE_SIZE),
        top_level,
        not_yet: Arc::clone(&gates.not_yet),
        failed: Arc::clone(&gates.failed),
    };
    Terrain::stored(result, &by_id(), Box::new(supply)).expect("the result is accepted")
}

/// Returns the key of the level-`level` region of columns at region
/// `position`, in level-0 region units.
fn region(position: [i32; 2], level: u8) -> ColumnsKey {
    ColumnsKey {
        position: bevy::math::IVec2::from_array(position),
        level,
    }
}

#[test]
fn stored_tiles_read_their_distinct_regions_in_row_order() {
    let settings = small(Fill::Floor);
    let result = precomputed(settings.clone(), EDGE);
    let source = |settings: &TerrainSettings| {
        let supply = Gated {
            inner: PrecomputedSupply::new(&result, REGION_CACHE_SIZE),
            top_level: 0,
            not_yet: Default::default(),
            failed: Default::default(),
        };
        StoredSource::new(settings, Box::new(supply), None).expect("stored source")
    };
    let rows = |xs: &[i32], zs: &[i32]| {
        zs.iter()
            .flat_map(|&z| xs.iter().map(move |&x| region([x, z], 0)))
            .collect::<Vec<_>>()
    };
    let small = source(&settings);
    assert_eq!(
        small.regions_read(0, [0, 0]),
        rows(&[-1, 0, 1], &[-1, 0, 1])
    );
    assert_eq!(
        small.regions_read(0, [-96, -64]),
        rows(&[-3, -2], &[-2, -1])
    );
    assert_eq!(small.regions_read(0, [64, 64]), rows(&[1, 2], &[1, 2]));
    assert!(small.regions_read(0, [96, 0]).is_empty());

    let mut wider = settings;
    wider.rectangle = super::rectangle([-300, -300], [300, 300]);
    let sparse = [-2, 0, 2, 4, 6, 8];
    assert_eq!(
        source(&wider).regions_read(6, [0, 0]),
        rows(&sparse, &sparse)
    );
}

/// A key coarser than the supply's top level reads the top level, taking
/// every 2^(L − top) cell there: with the top level at 2, keys at levels 3
/// to 5 give live columns' voxels.
#[test]
fn a_key_coarser_than_the_top_level_reads_the_top_level() {
    let settings = small(Fill::Floor);
    let result = precomputed(settings.clone(), EDGE);
    let stored = gated(&result, 2, &Gates::default());
    let (live, _) = live(settings);
    for level in 3..=5u8 {
        for first in chunk_columns(level, FROM, TO) {
            let keys = around_the_surface(&live, level, first);
            assert_same_voxels(&stored, &live, &keys, &format!("level {level}"));
        }
    }
}

/// While a region a tile reads is not yet, its keys answer `NotYet`, and
/// a key whose tile doesn't read it answers; once it's in, they answer as
/// live columns do. A failed region leaves a hole: every key that reads it
/// answers `NotYet`.
#[test]
fn a_key_answers_not_yet_while_a_region_it_reads_is_not_yet_or_failed() {
    let settings = small(Fill::Floor);
    let result = precomputed(settings.clone(), EDGE);
    let gates = Gates::default();
    let stored = gated(&result, 15, &gates);
    let (live, _) = live(settings);
    // The level-0 region at (0, 0) holds the columns from (0, 0) to
    // (32, 32): the chunk column there reads it, and so does the one
    // beside it at (−32, 0) through its padding, but not the one at
    // (−64, 0).
    let reads = [key(0, [0, 0], 0), key(0, [-32, 0], 0), key(0, [32, 32], 0)];
    let apart = key(0, [-64, 0], 0);
    for list in [&gates.not_yet, &gates.failed] {
        *list.lock().unwrap() = vec![region([0, 0], 0)];
        for key in reads {
            assert!(matches!(stored.chunk(key), ChunkAnswer::NotYet), "{key:?}");
        }
        assert!(matches!(stored.chunk(apart), ChunkAnswer::Voxels(_)));
        list.lock().unwrap().clear();
    }
    assert_same_voxels(&stored, &live, &reads, "once it's in");
}

/// A lookup keeps the regions its key read when it answered: a region that
/// goes from the supply before the lookup reads its tile still gives it.
#[test]
fn a_lookup_holds_the_regions_its_key_read() {
    let settings = small(Fill::Floor);
    let result = precomputed(settings.clone(), EDGE);
    let gates = Gates::default();
    let stored = gated(&result, 15, &gates);
    let (live, _) = live(settings);
    let surface = hint_bounds(&live, key(0, [0, 0], 0))
        .lowest_surface
        .unwrap();
    let key = ChunkKey::containing(IVec3::new(5, surface, 5), 0);
    let mut voxels = lookup(&stored, key);
    *gates.not_yet.lock().unwrap() = vec![region([0, 0], 0), region([-1, 0], 0)];
    let mut expected = lookup(&live, key);
    let mut solid = 0;
    for position in cells(key) {
        let voxel = voxels(position);
        assert_eq!(voxel, expected(position), "{position}");
        solid += usize::from(voxel != WorldVoxel::Unset);
    }
    assert!(solid > 0);
    assert!(matches!(stored.chunk(key), ChunkAnswer::NotYet));
}

/// A region whose part doesn't decode fails in the lookup that first reads
/// it: that lookup answers `Unset`, its chunk column is invalidated at
/// every height, and from then on every key that reads it answers
/// `NotYet`, a hole.
#[test]
fn a_region_that_fails_to_decode_leaves_a_hole() {
    let settings = small(Fill::Floor);
    let result = precomputed(settings, EDGE);
    let supply = PrecomputedSupply::new(&result, REGION_CACHE_SIZE)
        .with_part(region([0, 0], 0), vec![1, 2, 3]);
    let stored = Terrain::stored(&result, &by_id(), Box::new(supply))
        .expect("the result is accepted");
    let key = key(0, [0, 0], -1);
    let mut voxels = lookup(&stored, key);
    assert!(cells(key).all(|position| voxels(position) == WorldVoxel::Unset));
    assert_eq!(
        stored.take_invalidations(),
        vec![VoxelRange::new(
            IVec3::new(0, i32::MIN, 0),
            IVec3::new(32, i32::MAX, 32)
        )]
    );
    for key in [key, self::key(0, [-32, 0], 3), self::key(0, [0, -32], 0)] {
        assert!(matches!(stored.chunk(key), ChunkAnswer::NotYet), "{key:?}");
    }
}

/// A cache smaller than one tile's regions still gives the right voxels,
/// only slower. At level 0 a chunk column reads the region under it and
/// the 8 beside it through its padding: the one at (0, 0) and the one at
/// (−32, 0) read 12 regions between them, 6 of them both. The default
/// cache decodes each once, and a cache of 1 decodes the shared ones
/// again.
#[test]
fn a_cache_smaller_than_a_tiles_regions_gives_the_right_voxels() {
    let settings = small(Fill::Floor);
    let result = precomputed(settings.clone(), EDGE);
    let (live, _) = live(settings);
    let keys = [key(0, [0, 0], -1), key(0, [0, 0], 0), key(0, [-32, 0], 0)];
    let mut decoded = Vec::new();
    for cache in [1, REGION_CACHE_SIZE] {
        let stored = Terrain::precomputed_with(&result, &by_id(), cache)
            .expect("the result is accepted");
        let before = decoded_here();
        assert_same_voxels(&stored, &live, &keys, &format!("cache {cache}"));
        decoded.push(decoded_here() - before);
    }
    assert_eq!(decoded[1], 12, "{decoded:?}");
    assert!(decoded[0] > decoded[1], "{decoded:?}");
}

/// The cache keeps decoded regions by their object's hash, so identical
/// regions cost one decoding: every level-0 region of a flat terrain holds
/// the same columns.
#[test]
fn identical_regions_are_decoded_once() {
    let settings = plain(5.0, Vec::new(), [-256, -256], [256, 256]);
    let result = precomputed(settings, EDGE);
    let stored = stored(result);
    let before = decoded_here();
    for x in [-128, -64, 0, 64, 128] {
        let key = key(0, [x, 64], 0);
        lookup(&stored, key)(key.min_voxel());
    }
    assert_eq!(decoded_here() - before, 1);
}

/// Every key answers voxels at once: a precomputed terrain holds every
/// region, and decodes each in the lookup that first needs it.
#[test]
fn a_precomputed_terrain_never_answers_not_yet() {
    let stored = stored(precomputed(small(Fill::None), EDGE));
    for level in 0..=15u8 {
        for column in [FROM, TO, [0, 0]] {
            let position = IVec3::new(column[0] as i32, 0, column[1] as i32);
            let key = ChunkKey::containing(position, level);
            assert!(
                matches!(stored.chunk(key), ChunkAnswer::Voxels(_)),
                "{key:?}"
            );
        }
    }
}

/// The stored hint bounds are read into the tables, `i32::MIN` as nothing:
/// with `none`, a chunk column across the rectangle's edge has no lowest
/// surface and no base top, and one within it has both, as the stored part
/// holds them.
#[test]
fn stored_hint_bounds_fill_the_tables_with_i32_min_as_nothing() {
    let result = precomputed(small(Fill::None), EDGE);
    let part = result
        .decode_hint_bounds()
        .expect("a run holds hint bounds")
        .expect("the part decodes");
    let stored = stored(result);
    let level_0 = &part.levels()[0];
    let value = |plane, [i, j]: [i32; 2]| {
        let first = level_0.first();
        level_0.plane(plane).unwrap().value(bevy::math::UVec2::new(
            (i - first.x) as u32,
            (j - first.y) as u32,
        ))
    };
    use bvw_world_file::precomputed_terrain::hint_bounds::BoundsPlane;
    // (−96, −64) to (−64, −32) crosses the edge; (0, 0) to (32, 32) lies
    // within.
    // The source's own, before the generator hulls them with the fill's.
    let across = stored.shared().state().source().hint_bounds(0, [-96, -64]);
    assert_eq!(value(BoundsPlane::LowestSurface, [-3, -2]), Some(i32::MIN));
    assert_eq!(across.lowest_surface, None);
    assert_eq!(across.base_top, None);
    assert_eq!(
        across.highest_surface,
        value(BoundsPlane::HighestSurface, [-3, -2])
    );
    let within = hint_bounds(&stored, key(0, [0, 0], 0));
    for (plane, bound) in [
        (BoundsPlane::HighestSurface, within.highest_surface),
        (BoundsPlane::LowestSurface, within.lowest_surface),
        (BoundsPlane::BaseTop, within.base_top),
    ] {
        assert!(bound.is_some(), "{plane:?}");
        assert_eq!(bound, value(plane, [0, 0]), "{plane:?}");
    }
    assert_eq!(within.highest_water_top, None);
}

/// Beneath nothing the terrain answers `Unset` where it has nothing: above
/// its surface and beyond the rectangle with `none`, so a generator under
/// it in a stack shows there, and `Air` where a cave carver carves.
#[test]
fn in_a_stack_a_generator_beneath_shows_where_the_terrain_has_nothing() {
    let mut settings = bar_weight_caves();
    settings.rectangle = super::rectangle(FROM, TO);
    settings.fill = Fill::None;
    let terrain = stored(precomputed(settings, EDGE));
    let beneath = generator_fn(|_| |_: IVec3| WorldVoxel::Solid(99u32));
    let stack = terrain.with_fallback(beneath);
    let (mut beyond, mut above, mut terrain_solid, mut air) = (0, 0, 0, 0);
    for first in chunk_columns(0, FROM, TO) {
        for y in -8..4 {
            let key = key(0, first, y);
            let mut voxels = lookup(&stack, key);
            for position in cells(key) {
                let inside = (0..2).all(|axis| {
                    let along = i64::from([position.x, position.z][axis]);
                    FROM[axis] <= along && along < TO[axis]
                });
                match (inside, voxels(position)) {
                    (false, voxel) => {
                        assert_eq!(voxel, WorldVoxel::Solid(99), "{position}");
                        beyond += 1;
                    }
                    (true, WorldVoxel::Solid(99)) => above += 1,
                    (true, WorldVoxel::Solid(_)) => terrain_solid += 1,
                    (true, WorldVoxel::Air) => air += 1,
                    (true, voxel) => panic!("{position}: {voxel:?}"),
                }
            }
        }
    }
    assert!(
        beyond > 0 && above > 0 && terrain_solid > 0,
        "{beyond} {above} {terrain_solid} {air}"
    );
}

/// A binding that leaves a material the settings name unbound refuses the
/// terrain, naming the material.
#[test]
fn an_unbound_material_refuses_a_precomputed_terrain() {
    let result = precomputed(hills(FROM, TO), EDGE);
    let refused = Terrain::<u32>::precomputed(result, |material| {
        (material.id() != 0).then_some(material.id())
    });
    let Err(refusals) = refused else {
        panic!("the terrain is accepted");
    };
    assert_eq!(
        refusals,
        vec![TerrainRefusal::UnboundMaterial {
            id: 0,
            name: materials().entry(0).unwrap().name().to_owned(),
        }]
    );
}

/// `bvw_terrain`'s crate version is the `made_by` the precompute writes, so
/// the two crates' versions can't drift apart.
#[test]
fn the_crate_version_is_made_by() {
    assert_eq!(env!("CARGO_PKG_VERSION"), crate::MADE_BY);
    assert_eq!(precomputed(hills(FROM, TO), EDGE).made_by(), crate::MADE_BY);
}
