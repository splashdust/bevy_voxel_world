//! Water in the voxels: the highest water voxel, coarse cells, the bed
//! under them, the padding, river columns, the cave shield and the hint
//! rule's water, over hand-written columns

use std::sync::Arc;

use bevy::math::IVec3;
use bevy_voxel_world::prelude::{ChunkKey, FillHint, WorldVoxel};
use bvw_terrain_core::TerrainSettings;
use bvw_terrain_core::column::{ColumnTile, KeptColumn, fixed};
use bvw_terrain_core::settings::{CaveCarver, CaveShape, SoilLayer, Style, WaterKind};
use serde_json::Map;
use uuid::Uuid;

use super::{chunk, lookup, materials, plain};
use crate::Terrain;
use crate::hints::{HintBounds, Hinted, rule};
use crate::materials::{Binding, MaterialIndexes};
use crate::source::{ColumnSource, HeldColumns, TileFailed};
use crate::terrain::State;
use bvw_terrain_core::caves::CaveReach;

/// Hand-written columns: the column a cell holds, by its LOD level and its
/// minimum corner.
struct Hand<F>(F);

impl<F: Fn(u8, [i64; 2]) -> KeptColumn + Send + Sync + 'static> ColumnSource for Hand<F> {
    fn fill(&self, tile: &mut ColumnTile, _held: HeldColumns) -> Result<(), TileFailed> {
        for j in 0..34 {
            for i in 0..34 {
                let column = tile.cell_column([i, j]);
                tile.set(
                    [i, j],
                    (self.0)(tile.level(), column),
                    &vec![0; tile.fields().len()],
                    Default::default(),
                );
            }
        }
        Ok(())
    }

    fn hint_bounds(&self, _level: u8, _first_column: [i32; 2]) -> HintBounds {
        HintBounds::UNBOUNDED
    }

    fn fill_hint_bounds(&self, _level: u8, _first_column: [i32; 2]) -> bool {
        false
    }

    fn hinted_columns(&self) -> Vec<Vec<[i32; 2]>> {
        Vec::new()
    }

    fn filled_hint_slots(&self) -> usize {
        0
    }
}

fn terrain(
    settings: &TerrainSettings,
    columns: impl Fn(u8, [i64; 2]) -> KeptColumn + Send + Sync + 'static,
) -> Terrain<u32> {
    let bind: Binding<u32> = Arc::new(|entry| Some(entry.id()));
    let indexes = MaterialIndexes::bind(settings, &materials(), &bind)
        .expect("every material binds");
    Terrain::with_state(State::new(settings, &indexes, Hand(columns))).0
}

fn steps(height: f64) -> i32 {
    fixed::steps(height, fixed::HEIGHT)
}

fn dry(surface: f64) -> KeptColumn {
    KeptColumn::dry(steps(surface), 0)
}

fn wet(surface: f64, level: f64) -> KeptColumn {
    KeptColumn {
        distance_to_water: 0,
        nearest_water: Some(WaterKind::Lake),
        water_level: Some(steps(level)),
        ..dry(surface)
    }
}

fn settings() -> TerrainSettings {
    let mut settings = plain(0.0, Vec::new(), [-10_000, -10_000], [10_000, 10_000]);
    settings.water.enabled = true;
    settings
}

fn topsoil(settings: &mut TerrainSettings, material: u32) {
    settings.soil_layers = vec![SoilLayer {
        key: Uuid::from_u128(5),
        name: "Topsoil".into(),
        enabled: true,
        material,
        thickness: 1.0.into(),
        other_fields: Map::new(),
    }];
}

const STONE: u32 = 0;
const GRASS: u32 = 10;

fn water_material(settings: &TerrainSettings) -> WorldVoxel<u32> {
    WorldVoxel::Solid(settings.water.material)
}

/// A voxel above its wet column's surface whose centre lies below the
/// water level is water, and the highest water voxel is water even where
/// the surface rises above its centre.
#[test]
fn level_0_puts_water_above_the_surface_below_the_level_and_at_its_highest_voxel() {
    let settings = settings();
    let water = water_material(&settings);
    // The surface 5.2, the level 8.4: the highest voxel is 7.
    let shallow = terrain(&settings, |_, _| wet(5.2, 8.4));
    let mut voxels = lookup(&shallow, chunk([0, 0, 0], 0));
    let at = |y| IVec3::new(3, y, 4);
    assert_eq!(voxels(at(4)), WorldVoxel::Solid(STONE));
    for y in 5..=7 {
        assert_eq!(voxels(at(y)), water, "y = {y}");
    }
    assert_eq!(voxels(at(8)), WorldVoxel::Unset);
    // The surface 10.1 above the voxel 9's centre, the level 10.3: voxel 9
    // is its highest water voxel.
    let risen = terrain(&settings, |_, _| wet(10.1, 10.3));
    let mut voxels = lookup(&risen, chunk([0, 0, 0], 0));
    assert_eq!(voxels(at(8)), WorldVoxel::Solid(STONE));
    assert_eq!(voxels(at(9)), water);
    assert_eq!(voxels(at(10)), WorldVoxel::Unset);
}

/// A coarse cell is water where level 0 is at its minimum corner or where
/// it holds the highest water voxel, and the solid cell under it takes the
/// bed's material.
#[test]
fn a_coarse_cell_holds_the_highest_water_voxel_and_the_cell_under_it_takes_the_bed() {
    let mut settings = settings();
    topsoil(&mut settings, GRASS);
    let water = water_material(&settings);
    let world = terrain(&settings, |_, _| wet(5.2, 8.4));
    // Level 2: cells of 4 voxels. The highest voxel, 7, is in the cell
    // from 4.
    let mut voxels = lookup(&world, chunk([0, 0, 0], 2));
    let at = |y| IVec3::new(0, y, 0);
    assert_eq!(voxels(at(4)), water);
    assert_eq!(voxels(at(8)), WorldVoxel::Unset);
    // The cell from 0 is under the one that holds it: the bed's material,
    // the topsoil that the voxel 4, just below the surface, has, and not
    // the stone its own topmost voxel 3 has.
    assert_eq!(voxels(at(0)), WorldVoxel::Solid(GRASS));
    // Dry, the same cell takes its topmost voxel's.
    let dry_world = terrain(&settings, |_, _| dry(5.2));
    let mut voxels = lookup(&dry_world, chunk([0, 0, 0], 2));
    assert_eq!(voxels(at(0)), WorldVoxel::Solid(STONE));
    assert_eq!(voxels(at(4)), WorldVoxel::Solid(GRASS));
}

/// Water stays water in the padding, where the terrain holds it; solid
/// ground and air there are `Unset`.
#[test]
fn the_padding_answers_water_where_the_terrain_holds_it_and_unset_elsewhere() {
    let settings = settings();
    let water = water_material(&settings);
    for level in [0u8, 2] {
        let world = terrain(&settings, |_, _| wet(5.2, 8.4));
        let key = ChunkKey::new(IVec3::ZERO, level);
        let mut voxels = lookup(&world, key);
        let step = 1 << level;
        // Beside the chunk, at the water's height and at the ground's.
        let beside = |y| IVec3::new(-step, y, 0);
        assert_eq!(voxels(beside(5)), water, "level {level}");
        assert_eq!(voxels(beside(0)), WorldVoxel::Unset, "level {level}");
        let past = IVec3::new(32 * step, 5, 32 * step);
        assert_eq!(voxels(past), water, "level {level}");
        assert_eq!(voxels(IVec3::new(0, 100, -step)), WorldVoxel::Unset);
    }
}

/// A coarse cell a river runs through takes the river's column, whose
/// water shows where the minimum corner's column is dry.
#[test]
fn a_cell_takes_its_river_columns_water() {
    let settings = settings();
    let water = water_material(&settings);
    let world = terrain(&settings, |level, corner| match (level, corner) {
        (1, [0, 0]) => KeptColumn {
            river_offset: [1, 1],
            ..wet(1.0, 4.4)
        },
        _ => dry(1.0),
    });
    let mut voxels = lookup(&world, chunk([0, 0, 0], 1));
    assert_eq!(voxels(IVec3::new(0, 2, 0)), water);
    assert_eq!(voxels(IVec3::new(2, 2, 0)), WorldVoxel::Unset);
}

/// A carver that carves everything, stopped by the cave shield, ends
/// included.
#[test]
fn the_cave_shield_keeps_its_voxels_solid() {
    let mut settings = settings();
    settings.cave_carvers = vec![CaveCarver {
        key: Uuid::from_u128(9),
        name: "Everything".into(),
        enabled: true,
        shape: CaveShape::Rooms {
            style: Style::Fbm,
            openness: 1.0.into(),
        },
        seed: 1,
        feature_size: 20.0,
        vertical_stretch: 1.0,
        octaves: 1,
        roughness: 0.5,
        lacunarity: 2.0,
        warp_strength: 0.0,
        warp_size: 50.0,
        warp_octaves: 1,
        other_fields: Map::new(),
    }];
    let shielded = terrain(&settings, |_, [x, _]| KeptColumn {
        cave_shield: (x >= 0).then_some([steps(10.0), steps(20.0)]),
        ..dry(40.0)
    });
    let mut voxels = lookup(&shielded, chunk([0, 0, 0], 0));
    // Voxel 9's centre, 9.5, lies below the shield; 10 to 19 lie within it,
    // the ends included; 20's centre, 20.5, lies above.
    assert_eq!(voxels(IVec3::new(3, 9, 3)), WorldVoxel::Air);
    for y in 10..20 {
        assert!(
            matches!(voxels(IVec3::new(3, y, 3)), WorldVoxel::Solid(_)),
            "{y}"
        );
    }
    assert_eq!(voxels(IVec3::new(3, 20, 3)), WorldVoxel::Air);
    // Where the range is empty, the caves carve as before.
    let mut voxels = lookup(&shielded, chunk([-1, 0, 0], 0));
    assert_eq!(voxels(IVec3::new(-3, 15, 3)), WorldVoxel::Air);
    // The ends are inclusive: a range that ends at a voxel's centre keeps it.
    let ends = terrain(&settings, |_, _| KeptColumn {
        cave_shield: Some([steps(10.5), steps(12.5)]),
        ..dry(40.0)
    });
    let mut voxels = lookup(&ends, chunk([0, 0, 0], 0));
    assert_eq!(voxels(IVec3::new(3, 9, 3)), WorldVoxel::Air);
    for y in 10..=12 {
        assert!(
            matches!(voxels(IVec3::new(3, y, 3)), WorldVoxel::Solid(_)),
            "{y}"
        );
    }
    assert_eq!(voxels(IVec3::new(3, 13, 3)), WorldVoxel::Air);
}

/// The hint rule hints a chunk wholly above the surface and wholly below
/// the lowest water top as the water.
#[test]
fn the_hint_rule_hints_water_between_the_surface_and_the_lowest_water_top() {
    let caves = CaveReach {
        deepest: f64::NEG_INFINITY,
        heights: Vec::new(),
    };
    let bounds = HintBounds {
        highest_surface: Some(10),
        lowest_surface: Some(0),
        highest_water_top: Some(50),
        lowest_water_top: Some(40),
        base_top: Some(-5),
    };
    assert_eq!(rule(&bounds, 10, 40, &caves), Hinted::Water);
    assert_eq!(rule(&bounds, 9, 40, &caves), Hinted::Unknown);
    assert_eq!(rule(&bounds, 10, 41, &caves), Hinted::Unknown);
    assert_eq!(rule(&bounds, 50, 82, &caves), Hinted::Air);
    // One dry column leaves no lowest water top.
    let dry = HintBounds {
        lowest_water_top: None,
        ..bounds
    };
    assert_eq!(rule(&dry, 10, 40, &caves), Hinted::Unknown);
}

/// With the sea level above a floor fill, the fill column is sea, and its
/// constant hint bounds carry the sea level as both water tops.
#[test]
fn a_floor_below_the_sea_level_is_sea_beyond_the_rectangle() {
    let mut settings = settings();
    settings.sea_level = 3.5;
    settings.fill_height = -40.0;
    let column = KeptColumn::fill(&settings);
    assert_eq!(column.own_water_level(), Some(steps(3.5)));
    assert_eq!(column.nearest_water, Some(WaterKind::Sea));
    assert_eq!(column.distance_to_water, 0);
    assert_eq!(column.flow, 0);
    assert_eq!(
        column.cave_shield,
        Some([steps(-42.0), steps(5.5)]),
        "from 2 below the fill height to 2 above the sea level"
    );
    let bounds = HintBounds::fill(&settings, -50.0);
    assert_eq!(bounds.highest_water_top, Some(4));
    assert_eq!(bounds.lowest_water_top, Some(3));
    // Water disabled: dry as 13 made it.
    settings.water.enabled = false;
    assert_eq!(
        KeptColumn::fill(&settings),
        KeptColumn::dry(steps(-40.0), 0)
    );
    assert_eq!(HintBounds::fill(&settings, -50.0).highest_water_top, None);
}

// A precomputed world with a sea, lakes and rivers, streamed from its
// stored columns.

use std::collections::BTreeSet;

use bevy_voxel_world::prelude::VoxelWorldGenerator;
use bvw_terrain_core::settings::{Blend, Fill};

use super::stored::stored;
use super::{Level0, layer, noise_field, over, precomputed, rectangle};

const FROM: [i64; 2] = [-90, -70];
const TO: [i64; 2] = [90, 60];

/// Returns hills from −20 to 60 over the sea level 0, with water on, whose
/// sea, lakes and rivers every level shows, with `caves` carvers that carve
/// a great deal, and the fill `fill`.
pub(super) fn water_world(caves: bool, fill: Fill) -> TerrainSettings {
    let mut field = noise_field(1, 7);
    field.feature_size = 48.0;
    field.octaves = 3;
    let height = over(field.key, &[(-1.0, -20.0), (1.0, 60.0)]);
    let mut settings = plain(0.0, vec![layer(2, Blend::Add, height)], FROM, TO);
    settings.noise_fields = vec![field];
    settings.sea_level = 0.0;
    settings.fill = fill;
    settings.fill_height = -40.0;
    settings.rectangle = rectangle(FROM, TO);
    settings.water.enabled = true;
    settings.water.river_start = 60.0;
    settings.water.river_width = 16.0;
    settings.water.river_depth = 60.0;
    settings.water.min_width = 3.0;
    settings.water.max_width = 12.0;
    settings.water.freeboard = 0.5;
    settings.water.lake_min_depth = 2.0;
    settings.water.lake_min_area = 20.0;
    if caves {
        settings.cave_carvers = vec![CaveCarver {
            key: Uuid::from_u128(9),
            name: "Rooms".into(),
            enabled: true,
            shape: CaveShape::Rooms {
                style: Style::Fbm,
                openness: 0.45.into(),
            },
            seed: 3,
            feature_size: 14.0,
            vertical_stretch: 1.0,
            octaves: 2,
            roughness: 0.5,
            lacunarity: 2.0,
            warp_strength: 0.0,
            warp_size: 50.0,
            warp_octaves: 1,
            other_fields: Map::new(),
        }];
    }
    settings
}

/// Returns every water voxel within the rectangle, by level-0 position,
/// scanning heights from `bottom` up to `top`.
fn water_voxels(
    terrain: &Terrain<u32>,
    water: u32,
    (bottom, top): (i32, i32),
) -> BTreeSet<[i32; 3]> {
    let mut level_0 = Level0::new(terrain);
    let mut found = BTreeSet::new();
    for z in FROM[1] as i32..TO[1] as i32 {
        for x in FROM[0] as i32..TO[0] as i32 {
            for y in bottom..top {
                if level_0.voxel(IVec3::new(x, y, z)) == WorldVoxel::Solid(water) {
                    found.insert([x, y, z]);
                }
            }
        }
    }
    found
}

/// At level 0, no water voxel stands beside dry air, and none beside cave
/// air; and the world has its sea, its lakes and its rivers.
#[test]
fn at_level_0_no_water_stands_beside_dry_air_or_cave_air() {
    for caves in [false, true] {
        let settings = water_world(caves, Fill::Floor);
        let water = settings.water.material;
        let terrain = stored(precomputed(settings, 32));
        let found = water_voxels(&terrain, water, (-45, 75));
        assert!(found.len() > 2_000, "{} water voxels", found.len());
        let mut level_0 = Level0::new(&terrain);
        let mut beside_solid = 0;
        // Columns that hold water, and every column beyond the rectangle,
        // whose floor is under the sea: water may step down to lower water,
        // which shows as a fall, with `Unset` above the lower water.
        let wet: BTreeSet<[i32; 2]> = found.iter().map(|[x, _, z]| [*x, *z]).collect();
        let is_wet = |column: [i32; 2]| {
            let within = (FROM[0] as i32..TO[0] as i32).contains(&column[0])
                && (FROM[1] as i32..TO[1] as i32).contains(&column[1]);
            !within || wet.contains(&column)
        };
        for &[x, y, z] in &found {
            for [dx, dy, dz] in [[1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1], [0, -1, 0]]
            {
                let voxel = level_0.voxel(IVec3::new(x + dx, y + dy, z + dz));
                if voxel == WorldVoxel::Unset && dy == 0 && is_wet([x + dx, z + dz]) {
                    continue;
                }
                assert!(
                    voxel != WorldVoxel::Unset && voxel != WorldVoxel::Air,
                    "water at {:?} beside {voxel:?} at {:?}",
                    [x, y, z],
                    [x + dx, y + dy, z + dz]
                );
                beside_solid += usize::from(voxel != WorldVoxel::Solid(water));
            }
            // Above, nothing but water or `Unset`.
            let above = level_0.voxel(IVec3::new(x, y + 1, z));
            assert!(
                above == WorldVoxel::Unset || above == WorldVoxel::Solid(water),
                "{above:?} above water at {:?}",
                [x, y, z]
            );
        }
        assert!(beside_solid > 500, "water meets ground");
    }
}

/// Every cell whose minimum corner's column is wet shows water at its
/// highest water voxel at every LOD level, and every cell a river runs
/// through does.
#[test]
fn every_wet_column_shows_water_at_every_level() {
    let settings = water_world(false, Fill::None);
    let water = settings.water.material;
    let terrain = stored(precomputed(settings, 32));
    let wet: BTreeSet<[i32; 2]> = water_voxels(&terrain, water, (-45, 75))
        .into_iter()
        .map(|[x, _, z]| [x, z])
        .collect();
    assert!(wet.len() > 500, "{} wet columns", wet.len());
    let mut shown = 0;
    for level in 0..=5u8 {
        let step = 1i32 << level;
        let mut checked = std::collections::BTreeMap::new();
        for &[x, z] in &wet {
            let corner = [x.div_euclid(step) * step, z.div_euclid(step) * step];
            // Whether its cell has water in it: some voxel of the cell's
            // column span is water, in the lookup at that level.
            let chunk_key =
                ChunkKey::containing(IVec3::new(corner[0], 0, corner[1]), level);
            let mut hit = false;
            for y in (-45..75i32).step_by(step as usize) {
                let position =
                    IVec3::new(corner[0], y.div_euclid(step) * step, corner[1]);
                let key = ChunkKey::containing(position, level);
                let lookup = checked
                    .entry((key.position.to_array(), level))
                    .or_insert_with(|| lookup(&terrain, key));
                hit |= lookup(position) == WorldVoxel::Solid(water);
            }
            let _ = chunk_key;
            // A wet column that is its cell's minimum corner always shows.
            if corner == [x, z] {
                assert!(hit, "the wet column {:?} at level {level}", [x, z]);
                shown += 1;
            }
        }
    }
    assert!(shown > 1_000, "{shown}");
}

/// Every `Uniform` hint of a chunk around the sea, a lake and a river
/// agrees with every level-0 voxel of its whole extent, at every level.
#[test]
fn every_uniform_hint_agrees_with_every_level_0_voxel_around_the_water() {
    let settings = water_world(true, Fill::Floor);
    let water = settings.water.material;
    let terrain = stored(precomputed(settings, 32));
    let mut level_0 = Level0::new(&terrain);
    let mut counts = [0usize; 2];
    for level in 0..=3u8 {
        let extent = 32i32 << level;
        let size = i64::from(extent);
        let (first, last) = (
            [0, 1].map(|axis| (FROM[axis] - size).div_euclid(size)),
            [0, 1].map(|axis| TO[axis].div_euclid(size)),
        );
        for cz in first[1]..=last[1] {
            for cx in first[0]..=last[0] {
                for y in
                    ((-80i32).div_euclid(extent) - 1)..=(80i32.div_euclid(extent) + 1)
                {
                    let key = ChunkKey::new(
                        IVec3::new((cx * 32) as i32, y << level, (cz * 32) as i32),
                        level,
                    );
                    let FillHint::Uniform(hinted) = terrain.fill_hint(key) else {
                        continue;
                    };
                    counts[usize::from(hinted == WorldVoxel::Solid(water))] += 1;
                    let min = key.min_voxel();
                    // Every voxel of the extent at level 0 and level 1, and
                    // a strided sample of the coarser ones.
                    let stride = match level {
                        0 | 1 => 1,
                        _ => 7,
                    };
                    for dz in (0..extent).step_by(stride) {
                        for dy in (0..extent).step_by(stride) {
                            for dx in (0..extent).step_by(stride) {
                                let position = min + IVec3::new(dx, dy, dz);
                                assert_eq!(
                                    level_0.voxel(position),
                                    hinted,
                                    "level {level}, {key:?} at {position}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(
        counts[0] > 0 && counts[1] > 0,
        "air hints {}, water hints {}",
        counts[0],
        counts[1]
    );
}

#[test]
fn the_landed_water_pass_matches_precomputed_voxels_at_every_level() {
    use bvw_terrain_core::precompute::{Stage, StageResult};

    let settings = water_world(false, Fill::Floor);
    let (live, handle) = super::live(settings.clone());
    let stages = super::stored_live::run(settings, None);
    let water = stages
        .iter()
        .find(|landed| landed.stage == Stage::RiversAndLakes)
        .unwrap();
    handle.take_landed(water.clone()).expect("water lands");
    assert!(!live.take_invalidations().is_empty());
    let result = stages
        .into_iter()
        .find_map(|landed| match landed.result {
            StageResult::Columns(result) => Some(result),
            _ => None,
        })
        .expect("finished columns");
    let stored = stored((*result).clone());
    for level in 0..=5 {
        for [x, z] in [[0, 0], [-1, -1]] {
            let stride = 1 << level;
            for y in [-stride, 0] {
                let key = chunk([x * stride, y, z * stride], level);
                let mut live = lookup(&live, key);
                let mut stored = lookup(&stored, key);
                for position in super::cells(key) {
                    assert_eq!(live(position), stored(position), "{key:?} at {position}");
                }
            }
        }
    }
}

pub(super) fn guided_lake_world() -> TerrainSettings {
    use bvw_terrain_core::settings::{Position, WaterGuide, WaterGuideKind};
    let mut settings = plain(0.0, Vec::new(), [0, 0], [32, 32]);
    settings.water.enabled = true;
    settings.sea_level = -20.0;
    settings.water_guides = vec![WaterGuide {
        key: Uuid::from_u128(31),
        name: "Lake".to_owned(),
        enabled: true,
        kind: WaterGuideKind::Lake {
            outline: [[6.0, 6.0], [25.0, 6.0], [25.0, 25.0], [6.0, 25.0]]
                .map(|[x, z]| Position {
                    x,
                    z,
                    other_fields: Map::new(),
                })
                .to_vec(),
            depth: 10.0,
            level: Some(0.0),
        },
        other_fields: Map::new(),
    }];
    settings
}

#[test]
fn the_stale_lake_stays_level_until_displaced_and_the_provisional_sea_takes_over() {
    use bvw_terrain_core::precompute::Stage;

    let mut settings = guided_lake_world();
    let (terrain, handle) = super::live(settings.clone());
    let sample =
        || bevy::tasks::block_on(handle.water_surface_picture([16, 16], 1, [1, 1])).value;

    let stages = super::stored_live::run(settings.clone(), None);
    handle
        .take_landed(
            stages
                .into_iter()
                .find(|landed| landed.stage == Stage::RiversAndLakes)
                .unwrap(),
        )
        .unwrap();
    let landed = sample();
    let depth = landed.water_depth[0];
    assert!(depth > 3.0);
    settings.base_height += 3.0;
    handle.set(settings.clone()).unwrap();
    let stale = sample();
    assert_eq!(stale.ground.values[0], landed.ground.values[0] + 3.0);
    assert_eq!(stale.water_depth[0], depth - 3.0);

    settings.base_height = -2.0;
    handle.set(settings.clone()).unwrap();
    let deeper = sample();
    assert_eq!(deeper.water_depth[0], depth + 2.0);
    settings.base_height = depth;
    handle.set(settings.clone()).unwrap();
    assert_eq!(sample().water_depth[0], 0.0, "bed meets the lake");
    settings.base_height += 5.0;
    handle.set(settings.clone()).unwrap();
    assert_eq!(sample().water_depth[0], 0.0, "bed above the lake");
    assert_ne!(
        lookup(&terrain, chunk([0, 0, 0], 0))(IVec3::new(16, 5, 16)),
        water_material(&settings)
    );
    settings.sea_level = 40.0;
    handle.set(settings).unwrap();
    let flooded = sample();
    assert_eq!(flooded.ground.values[0] + flooded.water_depth[0], 40.0);
    let mut uniforms = 0;
    for y in -3..=3 {
        let key = chunk([0, y, 0], 0);
        if let FillHint::Uniform(hinted) = terrain.fill_hint(key) {
            assert_ne!(hinted, water_material(&handle.settings()));
            for at in super::cells(key) {
                let min = key.min_voxel();
                if (at - min).cmpge(IVec3::ZERO).all()
                    && (at - min).cmplt(IVec3::splat(32)).all()
                {
                    assert_eq!(lookup(&terrain, key)(at), hinted, "{key:?} at {at}");
                }
            }
            uniforms += 1;
        }
    }
    assert!(uniforms > 0);
}

#[test]
fn the_water_cost_estimates_first_and_uses_the_landed_pass_time() {
    use bvw_terrain_core::precompute::Stage;

    let settings = guided_lake_world();
    let (_, handle) = super::live(settings.clone());
    let cost = || bevy::tasks::block_on(handle.water_cost().expect("water is on")).value;
    assert!(cost().estimated);
    let landed = super::stored_live::run(settings, None)
        .into_iter()
        .find(|landed| landed.stage == Stage::RiversAndLakes)
        .unwrap();
    let time = landed.time.time;
    handle.take_landed(landed).unwrap();
    assert_eq!(
        cost(),
        crate::WaterCost {
            time,
            estimated: false
        }
    );
}

#[test]
fn the_water_review_board_keeps_the_river_in_a_partial_coarse_cell() {
    use bvw_terrain_core::precompute::Stage;
    use bvw_terrain_core::settings::{Position, WaterGuide, WaterGuideKind};
    let mut settings = plain(0.0, Vec::new(), [1, 0], [32, 32]);
    settings.water.enabled = true;
    settings.sea_level = -20.0;
    settings.water.river_start = 100.0;
    settings.water.river_width = 1.0;
    settings.water.min_width = 0.75;
    settings.water.max_width = 1.5;
    settings.water_guides = vec![WaterGuide {
        key: Uuid::from_u128(31),
        name: "Edge river".to_owned(),
        enabled: true,
        kind: WaterGuideKind::Path {
            points: [0.5, 31.5]
                .map(|z| Position {
                    x: 2.5,
                    z,
                    other_fields: Map::new(),
                })
                .to_vec(),
            width: 1.5,
            depth: 8.0,
            flow: 1000.0,
        },
        other_fields: Map::new(),
    }];
    let (_, handle) = super::live(settings.clone());
    let stages = super::stored_live::run(settings.clone(), None);
    let landed = stages
        .iter()
        .find(|landed| landed.stage == Stage::RiversAndLakes)
        .unwrap();
    let pass = match &landed.result {
        bvw_terrain_core::precompute::StageResult::Pass(pass) => {
            pass.rivers_and_lakes().unwrap()
        }
        _ => panic!("a rivers and lakes pass"),
    };
    let cell = [0, 1];
    let river = pass
        .river_column(3, cell)
        .expect("the river crosses the partial cell");
    assert_ne!(river[0], 4);
    handle.take_landed(landed.clone()).unwrap();
    let picture =
        bevy::tasks::block_on(handle.water_surface_picture([4, 12], 8, [1, 1])).value;
    let depth = bevy::tasks::block_on(handle.water_surface_picture(river, 1, [1, 1]))
        .value
        .water_depth[0];
    assert!(depth > 0.0);
    assert_eq!(picture.water_depth[0], depth);
    let columns = stages
        .into_iter()
        .find(|landed| landed.stage == Stage::Columns)
        .unwrap();
    handle.take_landed(columns).unwrap();
    let sample =
        || bevy::tasks::block_on(handle.water_surface_picture([4, 12], 8, [1, 1])).value;
    assert_eq!(sample().water_depth[0], depth);
    settings.base_height += 3.0;
    handle.set(settings).unwrap();
    assert_eq!(sample().water_depth[0], super::expected_depth(depth, 3.0));
}

#[test]
fn the_water_review_levels_outside_the_old_rectangle_keep_the_gradient_in_their_base_hint()
 {
    use bvw_terrain_core::curve::{BuiltInInput, Input};
    use bvw_terrain_core::precompute::Stage;
    use bvw_terrain_core::settings::{
        Condition, ConditionKind, MaterialRule, WaterGuideKind,
    };
    let mut settings = guided_lake_world();
    let WaterGuideKind::Lake { outline, .. } = &mut settings.water_guides[0].kind else {
        unreachable!()
    };
    for point in outline.iter_mut().filter(|point| point.x == 25.0) {
        point.x = 40.0;
    }
    settings.material_rules = vec![MaterialRule {
        key: Uuid::from_u128(42),
        name: "On the slope".into(),
        enabled: true,
        material: GRASS,
        conditions: vec![Condition {
            kind: ConditionKind::Range {
                input: Input::BuiltIn(BuiltInInput::Slope),
                from: Some(0.01.into()),
                to: None,
            },
            other_fields: Map::new(),
        }],
        other_fields: Map::new(),
    }];
    let (terrain, handle) = super::live(settings.clone());
    let landed = super::stored_live::run(settings.clone(), None)
        .into_iter()
        .find(|landed| landed.stage == Stage::RiversAndLakes)
        .unwrap();
    handle.take_landed(landed).unwrap();
    settings.rectangle = rectangle([0, 0], [64, 32]);
    handle.set(settings).unwrap();
    let key = chunk([1, -2, 0], 0);
    let at = IVec3::new(32, -40, 16);
    let voxel = lookup(&terrain, key)(at);
    assert_eq!(voxel, WorldVoxel::Solid(GRASS));
    assert_ne!(
        terrain.fill_hint(key),
        FillHint::Uniform(WorldVoxel::Solid(STONE))
    );
}

#[test]
fn a_noise_edit_keeps_the_lake_level_and_drains_raised_columns() {
    use bvw_terrain_core::precompute::Stage;
    use bvw_terrain_core::settings::StackEntryKind;
    let mut settings = guided_lake_world();
    let mut field = noise_field(1, 7);
    field.feature_size = 8.0;
    settings.stack = vec![layer(
        2,
        Blend::Add,
        over(field.key, &[(-1.0, 0.0), (1.0, 0.0)]),
    )];
    settings.noise_fields = vec![field];
    let (_, handle) = super::live(settings.clone());
    let landed = super::stored_live::run(settings.clone(), None)
        .into_iter()
        .find(|landed| landed.stage == Stage::RiversAndLakes)
        .unwrap();
    handle.take_landed(landed).unwrap();
    let sample =
        || bevy::tasks::block_on(handle.water_surface_picture([0, 0], 1, [32, 32])).value;
    let before = sample();
    let StackEntryKind::NoiseLayer(layer) = &mut settings.stack[0].kind else {
        unreachable!()
    };
    layer.height = over(
        settings.noise_fields[0].key,
        &[(-1.0, 0.0), (0.0, 0.0), (1.0, 80.0)],
    );
    handle.set(settings).unwrap();
    let after = sample();
    let mut changed = 0;
    let mut unchanged = 0;
    let mut dry = 0;
    for (i, &depth) in before
        .water_depth
        .iter()
        .enumerate()
        .filter(|(_, depth)| **depth > 0.0)
    {
        if before.ground.values[i].to_bits() == after.ground.values[i].to_bits() {
            assert_eq!(depth.to_bits(), after.water_depth[i].to_bits());
            unchanged += 1;
        } else {
            let level = before.ground.values[i] + depth;
            let expected = super::expected_depth(level, after.ground.values[i]);
            assert_eq!(after.water_depth[i], expected);
            if expected == 0.0 {
                dry += 1;
            } else {
                changed += 1;
            }
        }
    }
    assert!(
        changed > 0 && unchanged > 0 && dry > 0,
        "wet columns changed {changed}, unchanged {unchanged}, displaced {dry}"
    );
}

pub(super) fn eroded_lake_world() -> TerrainSettings {
    use bvw_terrain_core::settings::StackEntryKind;
    let mut settings = guided_lake_world();
    let mut entry = super::stream_power::step();
    let StackEntryKind::ErosionStep(step) = &mut entry.kind else {
        unreachable!()
    };
    step.stream_power.uplift = 1.0;
    step.stream_power.steps = 4;
    step.stream_power.erodibility = 0.005.into();
    step.gully_filter.enabled = false;
    step.gully_filter.strength = 1.0.into();
    settings.stack.push(entry);
    settings
}

#[test]
fn the_water_review_restoring_a_deleted_erosion_step_keeps_the_water_stale() {
    use bvw_terrain_core::precompute::Stage;

    let settings = eroded_lake_world();
    let (_, handle) = super::live(settings.clone());
    for stage in super::stored_live::run(settings.clone(), None) {
        if stage.stage != Stage::Columns {
            handle.take_landed(stage).unwrap();
        }
    }
    let sample =
        || bevy::tasks::block_on(handle.water_surface_picture([16, 16], 1, [1, 1])).value;
    let original = sample();
    assert!(original.water_depth[0] > 3.0);

    let mut without = settings.clone();
    without.stack.clear();
    handle.set(without).unwrap();
    let deleted = sample();
    assert_ne!(deleted.ground.values, original.ground.values);
    let level = original.ground.values[0] + original.water_depth[0];
    assert_eq!(
        deleted.water_depth[0],
        super::expected_depth(level, deleted.ground.values[0])
    );
    handle.set(settings).unwrap();
    assert_eq!(sample().ground.values, deleted.ground.values);
    assert_eq!(sample().water_depth, deleted.water_depth);
}

#[test]
fn the_default_lake_level_matches_the_pass_after_the_fill_margin() {
    use bvw_terrain_core::precompute::Stage;
    use bvw_terrain_core::settings::WaterGuideKind;

    let mut settings = guided_lake_world();
    settings.base_height = 8.123;
    settings.fill = Fill::Floor;
    settings.fill_height = 0.125;
    settings.fill_margin = 8.;
    let guide = &mut settings.water_guides[0];
    let key = guide.key;
    let WaterGuideKind::Lake { level, .. } = &mut guide.kind else {
        unreachable!()
    };
    *level = None;
    let (_, handle) = super::live(settings.clone());
    let level = || {
        bevy::tasks::block_on(handle.lake_guide_default_level(key))
            .value
            .expect("outline samples the terrain")
    };
    let before = level();
    let water = super::stored_live::run(settings, None)
        .into_iter()
        .find(|landed| landed.stage == Stage::RiversAndLakes)
        .unwrap();
    handle.take_landed(water).unwrap();
    let landed =
        bevy::tasks::block_on(handle.water_surface_picture([15, 15], 1, [1, 1])).value;
    assert!(landed.water_depth[0] > 0.);
    let pass_level = landed.ground.values[0] + 10.;
    assert_eq!(before.to_bits(), pass_level.to_bits());
    assert_eq!(level().to_bits(), before.to_bits());
}
