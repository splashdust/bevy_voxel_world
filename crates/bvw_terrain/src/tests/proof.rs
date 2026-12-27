//! Checking fill hints against voxels
//!
//! This module checks the hint bounds against exact values. A uniform
//! hint must match every level-0 voxel in the full extent of the chunk.
//!
//! The tests use the shared cave fixture and a reference terrain with
//! deep caverns and no erosion. Moving the positive x edge to 2,148 makes
//! the boundary cut through chunk columns at every level.
//!
//! The square they're checked over runs from (1,536, −512) to
//! (2,560, 512), across that edge. The exact values over a footprint come
//! from every level-0 column of it, worked out tile by tile: the highest
//! and the lowest kept surface, and the lowest per-column base top, each
//! of which is checked against its column's voxels.
//!
//! Each check runs over live columns, over stored columns precomputed from
//! the same settings, and over a world file's terrain written from those
//! stored columns, with the rectangle cropped to (640, −1,408) to
//! (2,148, 1,408) to keep the precompute short: it still holds every
//! column the checks read, each the same, since the fill margin of either
//! set reaches no column the exact values cover.

use std::sync::OnceLock;

use bevy::app::App;
use bevy::math::IVec3;
use bevy_voxel_world::prelude::{ChunkKey, FillHint, VoxelWorldGenerator, WorldVoxel};
use bevy_voxel_world::world_file::WorldFileState;
use bvw_terrain_core::TerrainSettings;
use bvw_terrain_core::caves::{CaveInputs, Caves};
use bvw_terrain_core::materials::{Materials, NearCaves, topmost};
use bvw_terrain_core::surface::Surface;

use super::stacks::{bar_weight_caves, deep_caverns};
use super::world_file::{file_of, terrain_app, until_settled};
use super::{fixture, hint_bounds, live, lookup, precomputed};
use crate::Terrain;
use crate::hints::chunk_column_size;

/// The square's least column, inclusive, and most, exclusive, along x and
/// z.
const SQUARE: [[i32; 2]; 2] = [[1_536, -512], [2_560, 512]];

/// Where the rectangle's +x edge is moved to.
const EDGE: i64 = 2_148;

/// The level-0 chunk columns the exact values cover, along each axis: those
/// under every level-5 chunk column that meets the square, from (1,024,
/// −1,024) to (3,072, 1,024).
const COVERED: [[i32; 2]; 2] = [[1_024 / 32, -1_024 / 32], [3_072 / 32, 1_024 / 32]];

/// Returns the settings named `name` with the rectangle's +x edge at
/// [`EDGE`].
fn settings(name: &str) -> TerrainSettings {
    let mut settings = match name {
        "the fixture" => {
            // Stream power's change reads its whole grid, which the cropped
            // rectangle's isn't, so these checks leave it off: bounds over
            // a change are checked against exact values in
            // `stream_power.rs`.
            let mut settings = fixture();
            for entry in &mut settings.stack {
                if let bvw_terrain_core::settings::StackEntryKind::ErosionStep(step) =
                    &mut entry.kind
                {
                    step.stream_power.enabled = false;
                }
            }
            settings
        }
        "the bar-weight stack" => {
            let mut settings = bar_weight_caves();
            settings.cave_carvers.push(deep_caverns());
            settings.water.enabled = false;
            settings
        }
        _ => unreachable!(),
    };
    settings.rectangle.to.x = EDGE;
    settings
}

/// Returns the settings named `name` with the rectangle cropped to what
/// the checks read, as the stored columns are precomputed over.
fn cropped(name: &str) -> TerrainSettings {
    let mut settings = settings(name);
    settings.rectangle.from.x = 640;
    settings.rectangle.from.z = -1_408;
    settings.rectangle.to.z = 1_408;
    settings
}

/// Returns each terrain the checks run over, for the settings named
/// `name`: over live columns, over stored columns, and read from a world
/// file written from those stored columns, with the app whose world reads
/// it, which the checks keep while they run.
fn terrains(name: &str) -> ([(&'static str, Terrain<u32>); 3], App) {
    let (live, _) = live(settings(name));
    let result = precomputed(cropped(name), 128);
    let (mut app, from_file, _) = terrain_app(&file_of(&result), true, None);
    assert_eq!(until_settled(&mut app, "terrain"), WorldFileState::Ready);
    let stored = Terrain::precomputed(result, |material| Some(material.id()))
        .expect("the result is accepted");
    (
        [
            ("live", live),
            ("stored", stored),
            ("world file", from_file),
        ],
        app,
    )
}

/// The highest and the lowest kept surface over some columns, and the
/// lowest per-column base top, with a column where each is.
#[derive(Clone, Copy, Debug)]
struct Exact {
    most: f64,
    most_at: [i32; 2],
    least: f64,
    least_at: [i32; 2],
    base_top: f64,
    base_top_at: [i32; 2],
}

impl Exact {
    fn hull(self, other: Self) -> Self {
        let (most, most_at) = match other.most > self.most {
            true => (other.most, other.most_at),
            false => (self.most, self.most_at),
        };
        let (least, least_at) = match other.least < self.least {
            true => (other.least, other.least_at),
            false => (self.least, self.least_at),
        };
        let (base_top, base_top_at) = match other.base_top < self.base_top {
            true => (other.base_top, other.base_top_at),
            false => (self.base_top, self.base_top_at),
        };
        Self {
            most,
            most_at,
            least,
            least_at,
            base_top,
            base_top_at,
        }
    }
}

/// How many voxels below its base top a column is checked to hold only the
/// base material.
const BELOW_THE_BASE_TOP: i32 = 48;

/// Every level-0 chunk column of [`COVERED`]'s exact values, x fastest,
/// worked out once a run for each terrain.
fn level_0(name: &str) -> &'static [Exact] {
    static FIXTURE: OnceLock<Vec<Exact>> = OnceLock::new();
    static BAR_WEIGHT: OnceLock<Vec<Exact>> = OnceLock::new();
    let cell = match name {
        "the fixture" => &FIXTURE,
        _ => &BAR_WEIGHT,
    };
    cell.get_or_init(|| {
        let settings = settings(name);
        let surface = Surface::new(&settings);
        let materials = Materials::new(&settings);
        let caves = Caves::new(&settings);
        let base = materials.base();
        let [least, most] = COVERED;
        let mut exact = Vec::new();
        let mut ys = Vec::new();
        let mut choices = Vec::new();
        let mut near = Vec::new();
        for z in least[1]..most[1] {
            for x in least[0]..most[0] {
                let mut tile = surface.empty_tile(0, [x * 32, z * 32]);
                surface.work_out_tile(&mut tile);
                let worked = materials.tile(&tile);
                let inputs = CaveInputs::of_tile(&tile, caves.kept_inputs());
                let mut over: Option<Exact> = None;
                for j in 1..=32 {
                    for i in 1..=32 {
                        let height = tile.column([i, j]).surface();
                        let at = tile.cell_column([i, j]).map(|along| along as i32);
                        let view = worked.column([i, j]);
                        let base_top = materials.base_top(view);
                        // No voxel below the base top is of another
                        // material: the highest whose centre lies below
                        // it, and those beneath it.
                        if base_top.is_finite() {
                            let below = (base_top - 0.5).ceil() as i32 - 1;
                            ys.clear();
                            ys.extend(
                                (below - BELOW_THE_BASE_TOP + 1..=below)
                                    .filter(|y| topmost(height, 0, *y).is_some()),
                            );
                            choices.clear();
                            choices.resize(ys.len(), 0);
                            // Their cave inputs, each voxel's carving
                            // worked out alone.
                            let column = inputs.column(
                                [i as usize - 1, j as usize - 1],
                                caves.kept_inputs(),
                            );
                            near.clear();
                            near.resize(ys.len(), NearCaves::NONE);
                            materials.column_near_caves(
                                view,
                                &ys,
                                &mut |y| caves.carves(&column, [at[0], y, at[1]]),
                                &mut near,
                            );
                            materials.column_choices(
                                view,
                                at,
                                &ys,
                                Some(&near),
                                &mut choices,
                            );
                            assert!(
                                choices.iter().all(|choice| *choice == base),
                                "{name}: {at:?} below its base top {base_top}"
                            );
                        }
                        let column = Exact {
                            most: height,
                            most_at: at,
                            least: height,
                            least_at: at,
                            base_top,
                            base_top_at: at,
                        };
                        over = Some(over.map_or(column, |over| over.hull(column)));
                    }
                }
                exact.push(over.expect("a tile has columns"));
            }
        }
        exact
    })
}

/// Returns the exact values over the footprint of the chunk column at
/// `level` whose first column is `first`.
fn exact(name: &str, level: u8, first: [i32; 2]) -> Exact {
    let level_0 = level_0(name);
    let [least, most] = COVERED;
    let width = (most[0] - least[0]) as usize;
    let span = 1 << level;
    let mut over: Option<Exact> = None;
    for dz in 0..span {
        for dx in 0..span {
            let x = (first[0] / 32 + dx - least[0]) as usize;
            let z = (first[1] / 32 + dz - least[1]) as usize;
            let column = level_0[x + z * width];
            over = Some(over.map_or(column, |over| over.hull(column)));
        }
    }
    over.expect("a footprint has columns")
}

/// The first columns of the chunk columns at `level` that meet the square.
fn chunk_columns(level: u8) -> Vec<[i32; 2]> {
    let size = chunk_column_size(level) as i32;
    let [least, most] = SQUARE;
    let along = |axis: usize| {
        let first = least[axis].div_euclid(size);
        let last = (most[axis] - 1).div_euclid(size);
        (first..=last).map(move |index| index * size)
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

/// Over the chunk columns of the square at levels 0 to 5, no hint bound
/// falls short of the exact value from every level-0 column of the
/// footprint, and every bound is a whole voxel.
#[test]
fn no_hint_bound_falls_short_of_the_exact_value() {
    for name in ["the fixture", "the bar-weight stack"] {
        let (terrains, _app) = terrains(name);
        for (columns, terrain) in terrains {
            no_bound_falls_short(name, columns, &terrain);
        }
    }
}

/// Checks that no hint bound of `terrain` over the settings named `name`,
/// over `columns`, falls short.
fn no_bound_falls_short(name: &str, columns: &str, terrain: &Terrain<u32>) {
    let label = format!("{name}, {columns} columns");
    let (mut across, mut based) = (0, 0);
    for level in 0..=5u8 {
        for first in chunk_columns(level) {
            let bounds = hint_bounds(terrain, key(level, first, 0));
            let exact = exact(name, level, first);
            let at = format!("{label}, level {level}, chunk column at {first:?}");
            let highest = bounds.highest_surface.expect("ground");
            let lowest = bounds.lowest_surface.expect("ground");
            assert!(
                f64::from(highest) >= exact.most,
                "{at}: {bounds:?} {exact:?}"
            );
            assert!(
                f64::from(lowest) <= exact.least,
                "{at}: {bounds:?} {exact:?}"
            );
            // A base top over the box of none lies below every height.
            if let Some(base_top) = bounds.base_top {
                assert!(
                    f64::from(base_top) <= exact.base_top,
                    "{at}: {bounds:?} {exact:?}"
                );
                based += 1;
            }
            assert_eq!(bounds.highest_water_top, None, "{at}");
            assert_eq!(bounds.lowest_water_top, None, "{at}");
            let end = i64::from(first[0]) + chunk_column_size(level);
            if i64::from(first[0]) < EDGE && EDGE < end {
                across += 1;
            }
        }
    }
    assert!(
        across >= 6,
        "{label}: chunk columns across the edge at each level"
    );
    // The fixture's cave moss, on cave floors in every soil layer and the
    // base, can match wherever its tunnels can carve, which is at any
    // depth, so it has no base top.
    match name {
        "the fixture" => {
            assert_eq!(based, 0, "{label}: no chunk column has a base top")
        }
        _ => assert!(based > 0, "{label}: some chunk column has a base top"),
    }
}

/// For keys at levels 0 to 5 from deeper than every carver reaches below
/// the surface up past it, over the chunk columns of the square, every
/// `Uniform` hint agrees with every level-0 voxel of the chunk's whole
/// extent: air above every column's kept surface, stone below every
/// column's base top and out of every carver's reach, and the generator's
/// own level-0 voxel at the column where the surface, or the base top,
/// comes nearest agrees. The fixture has carvers with no bound on their
/// depth or their heights, so none of its chunks is hinted stone; the
/// bar-weight's are, deeper than "deep caverns" reaches, 320 voxels.
#[test]
fn every_uniform_hint_agrees_with_every_level_0_voxel_of_its_chunk() {
    for name in ["the fixture", "the bar-weight stack"] {
        let (terrains, _app) = terrains(name);
        for (columns, terrain) in terrains {
            every_uniform_hint_agrees(name, columns, &terrain);
        }
    }
}

/// Checks that every `Uniform` hint of `terrain` over the settings named
/// `name`, over `columns`, agrees with every level-0 voxel of its chunk.
fn every_uniform_hint_agrees(name: &str, columns: &str, terrain: &Terrain<u32>) {
    let label = format!("{name}, {columns} columns");
    let (mut air, mut stone, mut unknown) = (0, 0, 0);
    for level in 0..=5u8 {
        let extent = chunk_column_size(level);
        for first in chunk_columns(level) {
            let exact = exact(name, level, first);
            let lowest = (exact.least as i64 - DEEPEST).div_euclid(extent) - 2;
            let highest = (exact.most as i64).div_euclid(extent) + 2;
            for y in lowest..=highest {
                let key = key(level, first, y as i32);
                let bottom = key.min_voxel().y;
                let top = bottom + key.voxel_extent();
                let at = format!("{label}, {key:?}: {exact:?}");
                let voxel = |column: [i32; 2], y: i32| {
                    let position = IVec3::new(column[0], y, column[1]);
                    lookup(terrain, ChunkKey::containing(position, 0))(position)
                };
                match terrain.fill_hint(key) {
                    FillHint::Uniform(WorldVoxel::Unset) => {
                        air += 1;
                        // y + 0.5 < h for no voxel from the bottom up.
                        assert!(f64::from(bottom) + 0.5 >= exact.most, "{at}");
                        assert_eq!(
                            voxel(exact.most_at, bottom),
                            WorldVoxel::Unset,
                            "{at}"
                        );
                    }
                    FillHint::Uniform(WorldVoxel::Solid(0)) => {
                        stone += 1;
                        // y + 0.5 < h for every voxel up to the top, and
                        // every one lies below its column's base top,
                        // and deeper than every carver reaches.
                        assert!(f64::from(top) - 0.5 < exact.least, "{at}");
                        assert!(
                            f64::from(top) - 0.5 < exact.least - DEEPEST as f64,
                            "{at}"
                        );
                        assert!(f64::from(top) <= exact.base_top, "{at}");
                        for column in [exact.least_at, exact.base_top_at] {
                            assert_eq!(
                                voxel(column, top - 1),
                                WorldVoxel::Solid(0),
                                "{at}"
                            );
                        }
                    }
                    FillHint::Unknown => unknown += 1,
                    hint => panic!("{at}: hinted {hint:?}"),
                }
            }
        }
    }
    let stone_hinted = name == "the bar-weight stack";
    assert!(
        air > 0 && (stone > 0) == stone_hinted && unknown > 0,
        "{label}: {air} {stone} {unknown}"
    );
}

/// The deepest any carver of either set reaches: "deep caverns", 320
/// voxels below the surface.
const DEEPEST: i64 = 320;

/// A rule bounded by neither height, depth nor soil layers, the
/// bar-weight's granite in the base where mountains is at least 0.4, keeps
/// a chunk column from rock hints exactly where mountains' bound over its
/// footprint reaches 0.4: elsewhere its base top is the bare stack's,
/// whose only base top is its soil layers'.
#[test]
fn a_rule_over_a_noise_field_lowers_the_base_top_only_where_its_bound_reaches() {
    let granite = settings("the bar-weight stack");
    let mut soil = granite.clone();
    soil.material_rules.clear();
    let mut granite_only = granite.clone();
    granite_only
        .material_rules
        .retain(|rule| rule.material == super::stacks::GRANITE);
    assert_eq!(granite_only.material_rules.len(), 1);
    let mountains = granite_only.noise_fields[1].key;
    let surface = Surface::new(&granite_only);
    let at = surface
        .kept_fields()
        .iter()
        .position(|key| *key == mountains)
        .expect("the soil layers and rules keep mountains");
    let (with, _) = live(granite_only);
    let (without, _) = live(soil);
    let (mut reaches, mut short) = (0, 0);
    for level in 0..=3u8 {
        for first in chunk_columns(level) {
            let key = key(level, first, 0);
            let size = chunk_column_size(level) as i32;
            let footprint = bvw_terrain_core::noise::ColumnBox {
                least: first,
                most: first.map(|first| first + (size - 1)),
            };
            let Some(bound) = surface.kept_bound(footprint) else {
                continue;
            };
            let with = hint_bounds(&with, key);
            let without = hint_bounds(&without, key);
            match bound.fields[at].most >= 0.4 {
                true => {
                    reaches += 1;
                    assert_eq!(with.base_top, None, "{key:?}");
                }
                false => {
                    short += 1;
                    assert_eq!(with, without, "{key:?}");
                    assert!(without.base_top.is_some());
                }
            }
        }
    }
    assert!(reaches > 0 && short > 0, "{reaches} {short}");
}
