//! Painted maps' cells handed to live columns: the same voxels as stored
//! columns precomputed from the same cells, a stroke that invalidates the
//! columns it reaches alone, and `NotYet` while a painted map's cells
//! aren't held

use std::sync::Arc;

use bevy::math::{IVec2, IVec3, UVec2};
use bevy::tasks::block_on;
use bevy_voxel_world::prelude::{ChunkAnswer, ChunkKey, VoxelRange, VoxelWorldGenerator};
use bvw_terrain_core::precompute::{PaintedCells, PaintedMapCells};
use bvw_terrain_core::settings::{Blend, Fill, PaintedMap, PaintedMapKind};
use bvw_terrain_core::value_map::{self, ValueMap, Within};
use bvw_terrain_core::{
    Bound, Input, PaintedMapSection, PaintedMapSectionKind, TerrainSettings,
};
use bvw_world_file::geometry::columns_of_cell;
use bvw_world_file::painted_maps::{LEVEL, ValueCells};
use bvw_world_file::part_index::ColumnsKey;
use serde_json::Map;
use uuid::Uuid;

use super::stacks::{GRANITE, rule};
use super::stored::{
    EDGE, FROM, TO, around_the_surface, assert_same_voxels, chunk_columns, small, stored,
};
use super::{
    chunk, filled_hint_slots, hint_bounds, key, layer, lookup, materials, over,
    precomputed_with, tiles_filled,
};
use crate::live::stored_tiles_here;
use crate::{LiveColumns, Terrain};

/// Returns the key of the value map Wetness.
pub(super) fn wetness() -> Uuid {
    key(4_601)
}

/// Returns the small rectangle's settings, with a `floor` fill, and a value
/// map, Wetness, that a noise layer follows, raising the surface by up to
/// 30 voxels, and that a last material rule follows, making granite
/// wherever Wetness reads from 0.3.
pub(super) fn wet() -> TerrainSettings {
    let mut settings = small(Fill::Floor);
    settings.painted_maps.push(PaintedMap {
        key: wetness(),
        name: "Wetness".into(),
        enabled: true,
        kind: PaintedMapKind::Values,
        other_fields: Map::new(),
    });
    settings.stack.push(layer(
        4_602,
        Blend::Add,
        over(wetness(), &[(0.0, 0.0), (1.0, 30.0)]),
    ));
    let mut granite = rule(4_604, Input::Key(wetness()), 0.3.into());
    granite.material = GRANITE;
    settings.material_rules.push(granite);
    settings
}

/// Returns the regions of columns, in a file whose level-0 regions span
/// [`EDGE`] voxels, that hold the cells from `from` to `to`, both
/// included, with what `cell` gives there and 0 in their other cells.
fn regions(
    from: [i64; 2],
    to: [i64; 2],
    cell: impl Fn([i64; 2]) -> u16,
) -> Vec<(ColumnsKey, PaintedCells)> {
    let edge = i64::from(EDGE);
    let mut regions = Vec::new();
    for rj in from[1].div_euclid(edge)..=to[1].div_euclid(edge) {
        for ri in from[0].div_euclid(edge)..=to[0].div_euclid(edge) {
            let first = [ri * edge, rj * edge];
            let mut high = Vec::new();
            let mut low = Vec::new();
            for j in 0..edge {
                for i in 0..edge {
                    let at = [first[0] + i, first[1] + j];
                    let inside =
                        (0..2).all(|axis| from[axis] <= at[axis] && at[axis] <= to[axis]);
                    let [h, l] = if inside { cell(at) } else { 0 }.to_be_bytes();
                    high.push(h);
                    low.push(l);
                }
            }
            let (key, place) = columns_of_cell(
                IVec2::new(first[0] as i32, first[1] as i32),
                LEVEL,
                EDGE,
            );
            assert_eq!(place, UVec2::ZERO);
            let cells = ValueCells::from_planes(EDGE, high, low);
            regions.push((key, PaintedCells::Values(cells)));
        }
    }
    regions
}

/// A painting over most of the small rectangle's cells: values that change
/// from cell to cell, some steep.
fn painting([i, j]: [i64; 2]) -> u16 {
    ((i * 7_919 + j * 104_729).rem_euclid(65_536)) as u16
}

/// The painted cells' least and most cells, both included.
const PAINTED: [[i64; 2]; 2] = [[-8, -5], [10, 8]];

/// Returns the regions of [`painting`] over [`PAINTED`].
pub(super) fn painted() -> Vec<(ColumnsKey, PaintedCells)> {
    regions(PAINTED[0], PAINTED[1], painting)
}

/// Returns the section of Wetness holding `regions`, as a precompute's
/// input takes it.
pub(super) fn section(regions: Vec<(ColumnsKey, PaintedCells)>) -> PaintedMapCells {
    PaintedMapCells {
        section: PaintedMapSection {
            id: 11,
            painted_map: wetness(),
            kind: PaintedMapSectionKind::ValueMap,
        },
        regions,
    }
}

/// Returns a terrain over live columns of `settings`, binding each
/// material to its ID, with its handle, which holds Wetness's cells
/// `regions`, whole.
fn live_painted(
    settings: TerrainSettings,
    regions: Vec<(ColumnsKey, PaintedCells)>,
) -> (Terrain<u32>, LiveColumns<u32>) {
    let (terrain, handle) =
        Terrain::live(settings, materials(), |material| Some(material.id()))
            .expect("the settings are accepted");
    handle.set_painted_map(wetness(), regions);
    handle.settle_painting();
    (terrain, handle)
}

/// Returns every chunk around the surface at `levels` within the small
/// rectangle and across its edge, by `terrain`'s hint bounds.
fn keys(terrain: &Terrain<u32>, levels: std::ops::RangeInclusive<u8>) -> Vec<ChunkKey> {
    levels
        .flat_map(|level| {
            chunk_columns(level, FROM, TO)
                .into_iter()
                .flat_map(move |first| around_the_surface(terrain, level, first))
        })
        .collect()
}

/// For the same settings and the same painted cells of a value map that
/// the surface and a material rule follow, `Terrain` over live columns
/// and `Terrain::precomputed` give the same voxels, bit for bit, for every
/// chunk at levels 0 to 5 within the small rectangle and across its edge,
/// from below the base top up past the surface; and the painting shows.
#[test]
fn live_columns_give_the_voxels_stored_columns_give_with_a_painted_value_map() {
    let stored = stored(precomputed_with(wet(), vec![section(painted())], EDGE));
    let (live, _) = live_painted(wet(), painted());
    let keys = keys(&live, 0..=5);
    let materials = assert_same_voxels(&stored, &live, &keys, "painted");
    assert!(materials.contains(&GRANITE), "{materials:?}");

    // Unpainted, the surface lies lower.
    let (unpainted, _) = live_painted(wet(), Vec::new());
    let highest = |terrain: &Terrain<u32>| {
        hint_bounds(terrain, chunk([0, 0, 0], 0)).highest_surface
    };
    assert!(highest(&unpainted) < highest(&live));
}

/// A stroke, a change of a few cells, invalidates the columns whose
/// readings change, those within the B-spline's 2 cells of them, at every
/// height, and no other: the tiles and the hint slots wholly outside them
/// stand. By the time the range is taken, the terrain gives the voxels and
/// the hint bounds a terrain handed the new cells whole gives.
#[test]
fn a_stroke_invalidates_the_columns_it_reaches_alone() {
    let (terrain, handle) = live_painted(wet(), painted());
    let everywhere = keys(&terrain, 0..=2);
    let stream = |keys: &[ChunkKey]| {
        for key in keys {
            let _ = lookup(&terrain, *key)(key.min_voxel());
        }
    };
    stream(&everywhere);
    let _ = terrain.take_invalidations();
    let (tiles, slots) = (tiles_filled(&terrain), filled_hint_slots(&terrain));

    // The cells from (2, 2) to (3, 3), in the region at the origin.
    let stroke = |[i, j]: [i64; 2]| match (2..=3).contains(&i) && (2..=3).contains(&j) {
        true => 65_535,
        false => painting([i, j]),
    };
    let edge = i64::from(EDGE);
    let changed = regions([0, 0], [edge - 1, edge - 1], |cell| {
        let inside = (0..2)
            .all(|axis| PAINTED[0][axis] <= cell[axis] && cell[axis] <= PAINTED[1][axis]);
        match inside {
            true => stroke(cell),
            false => 0,
        }
    });
    handle.change_painted_map(wetness(), changed);
    handle.settle_painting();

    // Columns from 8·(2 − 2) to 8·(3 + 3), exclusive.
    assert_eq!(
        terrain.take_invalidations(),
        vec![VoxelRange::new(
            IVec3::new(0, i32::MIN, 0),
            IVec3::new(48, i32::MAX, 48)
        )]
    );
    // Some hint slots stand, and so do some tiles: streaming the same
    // chunks again works out fewer tiles than the first time.
    let standing = filled_hint_slots(&terrain);
    assert!(0 < standing && standing < slots, "{standing} of {slots}");
    let before = tiles_filled(&terrain);
    stream(&everywhere);
    let again = tiles_filled(&terrain) - before;
    assert!(0 < again && again < tiles, "{again} of {tiles}");

    let whole = regions(PAINTED[0], PAINTED[1], stroke);
    let (reference, _) = live_painted(wet(), whole);
    assert_same_voxels(&reference, &terrain, &keys(&reference, 0..=5), "stroked");
    for level in 0..=5 {
        for first in chunk_columns(level, FROM, TO) {
            let key = ChunkKey::new(IVec3::new(first[0] / 32, 0, first[1] / 32), level);
            assert_eq!(
                hint_bounds(&terrain, key),
                hint_bounds(&reference, key),
                "{key:?}"
            );
        }
    }
}

/// A stroke's columns grow by the gully filter's reach, 1.5 times its gully
/// size, rounded up, and 8 columns, when an enabled erosion step with the
/// filter on lies above anything that follows the map, and by none where it
/// lies below.
#[test]
fn a_stroke_grows_by_the_gully_filters_reach_where_the_filter_lies_above_the_map() {
    use bvw_terrain_core::settings::StackEntryKind;
    let mut erosion = super::stream_power::step();
    if let StackEntryKind::ErosionStep(step) = &mut erosion.kind {
        step.stream_power.enabled = false;
        step.stream_power.erodibility = 0.006.into();
        step.gully_filter.strength = 12.0.into();
        step.gully_filter.gully_size = 10.0;
    }
    let edge = i64::from(EDGE);
    let changed = regions([0, 0], [edge - 1, edge - 1], |cell| {
        let inside = (0..2)
            .all(|axis| PAINTED[0][axis] <= cell[axis] && cell[axis] <= PAINTED[1][axis]);
        match (
            inside,
            (2..=3).contains(&cell[0]) && (2..=3).contains(&cell[1]),
        ) {
            (true, true) => 65_535,
            (true, false) => painting(cell),
            (false, _) => 0,
        }
    });
    for (above, grown) in [(true, 15 + 8), (false, 0)] {
        let mut settings = wet();
        match above {
            true => settings.stack.push(erosion.clone()),
            false => settings.stack.insert(0, erosion.clone()),
        }
        let (terrain, handle) = live_painted(settings, painted());
        let _ = terrain.take_invalidations();
        handle.change_painted_map(wetness(), changed.clone());
        handle.settle_painting();
        let clamp =
            |at: i64, axis: usize| at.clamp([FROM, TO][0][axis], [FROM, TO][1][axis]);
        // Columns from 8·(2 − 2) to 8·(3 + 3), exclusive, and the reach.
        let (least, most) = (|axis| clamp(-grown, axis), |axis| clamp(48 + grown, axis));
        assert_eq!(
            terrain.take_invalidations(),
            vec![VoxelRange::new(
                IVec3::new(least(0) as i32, i32::MIN, least(1) as i32),
                IVec3::new(most(0) as i32, i32::MAX, most(1) as i32),
            )],
            "above: {above}"
        );
    }
}

/// While the handle doesn't hold the cells of every painted map the
/// settings list, every chunk within the rectangle is `NotYet`; a map
/// handed over with no region counts as held, unpainted, and a change of
/// settings that lists a map not yet held waits again.
#[test]
fn chunks_are_not_yet_until_every_painted_maps_cells_are_held() {
    let (terrain, handle) =
        Terrain::live(wet(), materials(), |material| Some(material.id()))
            .expect("the settings are accepted");
    let key = chunk([0, 0, 0], 0);
    assert!(matches!(terrain.chunk(key), ChunkAnswer::NotYet));
    assert!(matches!(
        terrain.chunk(chunk([0, -1, 0], 0)),
        ChunkAnswer::NotYet
    ));
    assert_eq!(filled_hint_slots(&terrain), 0);

    handle.set_painted_map(wetness(), Vec::new());
    handle.settle_painting();
    assert_eq!(terrain.take_invalidations(), vec![VoxelRange::EVERYTHING]);
    let (unpainted, _) = super::live(wet());
    assert_same_voxels(&unpainted, &terrain, &[key], "held unpainted");

    let mut more = wet();
    more.painted_maps.push(PaintedMap {
        key: key_of_dryness(),
        name: "Dryness".into(),
        enabled: true,
        kind: PaintedMapKind::Values,
        other_fields: Map::new(),
    });
    handle.set(more).expect("the settings are accepted");
    assert!(matches!(terrain.chunk(key), ChunkAnswer::NotYet));
    handle.set_painted_map(key_of_dryness(), Vec::new());
    handle.settle_painting();
    assert!(matches!(terrain.chunk(key), ChunkAnswer::Voxels(_)));
}

/// Returns the key of the value map Dryness.
fn key_of_dryness() -> Uuid {
    key(4_603)
}

/// The spread of a value map is the core's spread of the cells the handle
/// holds, over 0..1, unpainted until they're handed over; there's none for
/// a key the settings hold no value map of.
#[test]
fn a_value_maps_spread_is_of_the_cells_held() {
    let (_, handle) = Terrain::live(wet(), materials(), |material| Some(material.id()))
        .expect("the settings are accepted");
    let rectangle = |settings: &TerrainSettings| {
        let rectangle = &settings.rectangle;
        Within::new(
            [rectangle.from.x, rectangle.from.z],
            [rectangle.to.x, rectangle.to.z],
        )
    };
    let unpainted = block_on(handle.value_map_spread(wetness()).expect("a value map"));
    assert_eq!(
        unpainted.value.range,
        Bound {
            least: 0.0,
            most: 1.0
        }
    );
    assert_eq!(unpainted.value.bins[0], unpainted.value.count);
    assert_eq!(unpainted.value.marks, [0.0, 0.0]);

    handle.set_painted_map(wetness(), painted());
    handle.settle_painting();
    let answer = block_on(handle.value_map_spread(wetness()).expect("a value map"));
    let map = ValueMap::of_regions(painted().iter().map(|(key, cells)| match cells {
        PaintedCells::Values(cells) => (*key, cells),
        PaintedCells::Cues(_) => unreachable!("value cells"),
    }));
    assert_eq!(answer.value, value_map::spread(&map, &rectangle(&wet())));
    assert!(answer.value.marks[1] > 0.0, "{:?}", answer.value.marks);

    assert!(handle.value_map_spread(key_of_dryness()).is_none());
}

/// Over stored columns precomputed from the same cells, a stroke leaves
/// the regions of columns it reaches stale: live columns work their tiles
/// out from the new cells, and read the stored columns elsewhere, so the
/// terrain gives the voxels a terrain handed the new cells whole gives.
#[test]
fn a_stroke_leaves_the_stored_columns_it_reaches_stale() {
    let (terrain, handle) = live_painted(wet(), painted());
    let result = precomputed_with(wet(), vec![section(painted())], EDGE);
    assert_eq!(
        handle.take_stored(Arc::new(result)).expect("taken"),
        crate::Invalidated::Nothing
    );
    // The level-0 chunks near the stroke, from (0, 0), and those far from
    // it, west of −32, in other regions of columns.
    let level_0 = keys(&terrain, 0..=0);
    let near: Vec<ChunkKey> = level_0
        .iter()
        .filter(|key| key.position.x >= 0 && key.position.z >= 0)
        .copied()
        .collect();
    let far: Vec<ChunkKey> = level_0
        .iter()
        .filter(|key| key.position.x < -1)
        .copied()
        .collect();
    let stream = |keys: &[ChunkKey]| {
        let (stored, filled) = (stored_tiles_here(), super::tiles_filled(&terrain));
        for key in keys {
            let _ = lookup(&terrain, *key)(key.min_voxel());
        }
        (
            stored_tiles_here() - stored,
            super::tiles_filled(&terrain) - filled,
        )
    };
    let (stored, filled) = stream(&near);
    assert!(
        0 < filled && stored == filled,
        "{stored} of {filled} read stored"
    );

    let stroke = |[i, j]: [i64; 2]| match (2..=3).contains(&i) && (2..=3).contains(&j) {
        true => 65_535,
        false => painting([i, j]),
    };
    handle.change_painted_map(wetness(), regions(PAINTED[0], PAINTED[1], stroke));
    handle.settle_painting();
    // Near the stroke, the tiles it reached are worked out live; far from
    // it, the stored columns are still read.
    let (stored, filled) = stream(&near);
    assert!(
        0 < filled && stored == 0,
        "{stored} of {filled} read stored"
    );
    let (stored, filled) = stream(&far);
    assert!(
        0 < filled && stored == filled,
        "{stored} of {filled} read stored"
    );

    let (reference, _) = live_painted(wet(), regions(PAINTED[0], PAINTED[1], stroke));
    assert_same_voxels(&reference, &terrain, &keys(&reference, 0..=5), "stroked");
}

/// Returns the key of the cue map Sheen, its one cue, Shiny, and the noise
/// field Mist, which Shiny steers.
fn sheen() -> Uuid {
    key(4_701)
}

fn shiny() -> Uuid {
    key(4_702)
}

fn mist() -> Uuid {
    key(4_705)
}

/// Returns settings over a rectangle wider than a stroke's reach, a cue map,
/// Sheen, with one cue, Shiny, an edge softness of 8 voxels and a wobble of
/// 24; a noise field, Mist, which Shiny steers toward 1; a noise layer that
/// adds up to 30 voxels over Mist; and a last material rule that makes
/// granite where Shiny's weight reads from 0.3.
fn shiny_over_mist() -> TerrainSettings {
    let mut settings = small(Fill::Floor);
    settings.rectangle = super::rectangle([-640, -320], [640, 320]);
    settings.fill_margin = 0.0;
    settings.painted_maps.push(PaintedMap {
        key: sheen(),
        name: "Sheen".into(),
        enabled: true,
        kind: PaintedMapKind::Cues(bvw_terrain_core::settings::CueMap {
            seed: 4_703,
            edge_softness: 8.0,
            wobble_strength: 24.0,
            wobble_size: 200.0,
            outside: None,
            cues: vec![bvw_terrain_core::settings::MapCue {
                key: shiny(),
                name: "Shiny".into(),
                colour: [200, 200, 20],
                slot: 1,
                other_fields: Map::new(),
            }],
        }),
        other_fields: Map::new(),
    });
    let mut field = super::noise_field(4_705, 31);
    field.steerings = vec![bvw_terrain_core::settings::FieldSteering {
        cue: shiny(),
        target: 1.0.into(),
        strength: 1.0.into(),
        other_fields: Map::new(),
    }];
    settings.noise_fields.push(field);
    settings.stack.push(layer(
        4_706,
        Blend::Add,
        over(mist(), &[(-1.0, 0.0), (1.0, 30.0)]),
    ));
    let mut granite = rule(
        4_707,
        Input::Cue(bvw_terrain_core::CueReading {
            cue: shiny(),
            reading: bvw_terrain_core::Reading::Weight,
            other_fields: Map::new(),
        }),
        0.3.into(),
    );
    granite.material = GRANITE;
    settings.material_rules.push(granite);
    settings
}

/// Returns the regions of columns that hold the cue cells from `from` to
/// `to`, both included, with the slot and level `cell` gives there and no
/// cue elsewhere.
fn cue_regions(
    from: [i64; 2],
    to: [i64; 2],
    cell: impl Fn([i64; 2]) -> (u8, u8),
) -> Vec<(ColumnsKey, PaintedCells)> {
    let edge = i64::from(EDGE);
    let mut regions = Vec::new();
    for rj in from[1].div_euclid(edge)..=to[1].div_euclid(edge) {
        for ri in from[0].div_euclid(edge)..=to[0].div_euclid(edge) {
            let first = [ri * edge, rj * edge];
            let mut slots = Vec::new();
            let mut levels = Vec::new();
            for j in 0..edge {
                for i in 0..edge {
                    let at = [first[0] + i, first[1] + j];
                    let inside =
                        (0..2).all(|axis| from[axis] <= at[axis] && at[axis] <= to[axis]);
                    let (slot, level) = if inside { cell(at) } else { (0, 0) };
                    slots.push(slot);
                    levels.push(level);
                }
            }
            let (key, _) = columns_of_cell(
                IVec2::new(first[0] as i32, first[1] as i32),
                LEVEL,
                EDGE,
            );
            regions.push((
                key,
                PaintedCells::Cues(bvw_world_file::painted_maps::CueCells::from_planes(
                    EDGE, slots, levels,
                )),
            ));
        }
    }
    regions
}

/// Shiny painted over a patch of cells, by hand, with a cell or two more.
fn shiny_cells(extra: bool) -> Vec<(ColumnsKey, PaintedCells)> {
    cue_regions([-60, -20], [40, 20], |[i, j]| {
        let patch = (-30..=-10).contains(&i) && (-8..=8).contains(&j);
        let more = extra && (12..=13).contains(&i) && (5..=6).contains(&j);
        match patch || more {
            true => (1, 200),
            false => (0, 0),
        }
    })
}

/// Returns a terrain over live columns of `settings`, whose handle holds
/// Sheen's cells `regions`, whole.
fn live_shiny(
    settings: TerrainSettings,
    regions: Vec<(ColumnsKey, PaintedCells)>,
) -> (Terrain<u32>, LiveColumns<u32>) {
    let (terrain, handle) =
        Terrain::live(settings, materials(), |material| Some(material.id()))
            .expect("the settings are accepted");
    handle.set_painted_map(sheen(), regions);
    handle.settle_painting();
    (terrain, handle)
}

/// Returns the section of Sheen holding `regions`, as a precompute's input
/// takes it.
fn sheen_section(regions: Vec<(ColumnsKey, PaintedCells)>) -> PaintedMapCells {
    PaintedMapCells {
        section: PaintedMapSection {
            id: 12,
            painted_map: sheen(),
            kind: PaintedMapSectionKind::CueMap,
        },
        regions,
    }
}

/// For the same settings and the same cells of a cue map whose cue steers
/// a field that the surface follows, and whose weight a material rule
/// follows, `Terrain` over live columns and `Terrain::precomputed` give the
/// same voxels, bit for bit, at levels 0 to 5, from below the base top up
/// past the surface; and the painting shows.
#[test]
fn live_columns_give_the_voxels_stored_columns_give_with_a_painted_cue_map() {
    let stored = stored(precomputed_with(
        shiny_over_mist(),
        vec![sheen_section(shiny_cells(false))],
        EDGE,
    ));
    let (live, _) = live_shiny(shiny_over_mist(), shiny_cells(false));
    let keys = keys(&live, 0..=5);
    let materials = assert_same_voxels(&stored, &live, &keys, "painted cues");
    assert!(materials.contains(&GRANITE), "{materials:?}");

    // Unpainted, the surface lies lower under the patch.
    let (unpainted, _) = live_shiny(shiny_over_mist(), Vec::new());
    let highest = |terrain: &Terrain<u32>| {
        hint_bounds(terrain, chunk([-6, 0, 0], 0)).highest_surface
    };
    assert!(highest(&unpainted) < highest(&live));
}

/// A stroke on a cue map changes the readings near its cells: the terrain
/// invalidates the columns those changed readings reach, grown by the map's
/// wobble, at every height, and no other, and by the time the range is
/// taken it gives the voxels, and hint bounds no tighter than, of a terrain handed the new
/// cells whole.
#[test]
fn a_stroke_on_a_cue_map_regenerates_only_the_chunks_its_changed_readings_reach() {
    let settings = shiny_over_mist();
    let (terrain, handle) = live_shiny(settings.clone(), shiny_cells(false));
    let everywhere = keys(&terrain, 0..=2);
    let stream = |keys: &[ChunkKey]| {
        for key in keys {
            let _ = lookup(&terrain, *key)(key.min_voxel());
        }
    };
    stream(&everywhere);
    let _ = terrain.take_invalidations();
    let (tiles, slots) = (tiles_filled(&terrain), filled_hint_slots(&terrain));

    handle.change_painted_map(sheen(), shiny_cells(true));
    handle.settle_painting();

    // The readings that changed, worked out as the core does: the cells
    // 12 and 13 along x and 5 and 6 along z, whose readings reach 3 cells
    // of blur and Catmull-Rom's 2 cells of columns, and the wobble's 24
    // voxels and one more.
    use bvw_terrain_core::cue_map::{CueMap, CueReadings};
    let cells = |extra: bool| {
        Arc::new(CueMap::of_regions(shiny_cells(extra).iter().map(
            |(key, cells)| match cells {
                PaintedCells::Cues(cells) => (*key, cells),
                PaintedCells::Values(_) => unreachable!("cue cells"),
            },
        )))
    };
    let before = CueReadings::new(&settings, sheen(), cells(false)).unwrap();
    let (_, changed) = before.rework(cells(true), [[12, 5], [13, 6]]);
    let [least, most] = CueReadings::columns_reading(changed.expect("readings changed"));
    let grow = 24 + 1;
    let range = VoxelRange::new(
        IVec3::new((least[0] - grow) as i32, i32::MIN, (least[1] - grow) as i32),
        IVec3::new(
            (most[0] + 1 + grow) as i32,
            i32::MAX,
            (most[1] + 1 + grow) as i32,
        ),
    );
    assert_eq!(terrain.take_invalidations(), vec![range]);
    // Well inside the rectangle, and a part of it.
    assert!(range.min.x > -640 && range.max.x < 640, "{range:?}");

    let standing = filled_hint_slots(&terrain);
    assert!(0 < standing && standing < slots, "{standing} of {slots}");
    let before = tiles_filled(&terrain);
    stream(&everywhere);
    let again = tiles_filled(&terrain) - before;
    assert!(0 < again && again < tiles, "{again} of {tiles}");

    let (reference, _) = live_shiny(settings, shiny_cells(true));
    assert_same_voxels(
        &reference,
        &terrain,
        &keys(&reference, 0..=5),
        "stroked cues",
    );
    for level in 0..=5 {
        for first in chunk_columns(level, [-640, -320], [640, 320]) {
            let key = ChunkKey::new(IVec3::new(first[0] / 32, 0, first[1] / 32), level);
            let (stood, whole) =
                (hint_bounds(&terrain, key), hint_bounds(&reference, key));
            // A box's bound reads whole cells of a pyramid, so one built
            // from the new cells can be looser than the standing slot
            // beyond the stroke's reach, never tighter: both hold every
            // voxel, which the same voxels above show.
            let inside = |bounds: &crate::hints::HintBounds,
                          other: &crate::hints::HintBounds| {
                other.highest_surface.is_none_or(|most| {
                    bounds.highest_surface.is_none_or(|held| held <= most)
                }) && other.lowest_surface.is_none_or(|least| {
                    bounds.lowest_surface.is_none_or(|held| held >= least)
                })
            };
            assert!(
                inside(&stood, &whole),
                "{key:?}: {stood:?} against {whole:?}"
            );
        }
    }
}

#[test]
fn a_cue_stroke_grows_by_wobble_and_the_gully_filters_reach() {
    use bvw_terrain_core::settings::StackEntryKind;

    let mut erosion = super::stream_power::step();
    let StackEntryKind::ErosionStep(step) = &mut erosion.kind else {
        unreachable!();
    };
    step.stream_power.enabled = false;
    step.stream_power.erodibility = 0.006.into();
    step.gully_filter.strength = 12.0.into();
    step.gully_filter.gully_size = 10.0;

    let mut ranges = Vec::new();
    for above in [false, true] {
        let mut settings = shiny_over_mist();
        let at = if above { settings.stack.len() } else { 0 };
        settings.stack.insert(at, erosion.clone());
        let (terrain, handle) = live_shiny(settings, shiny_cells(false));
        let _ = terrain.take_invalidations();
        handle.change_painted_map(sheen(), shiny_cells(true));
        handle.settle_painting();
        let [range]: [_; 1] = terrain.take_invalidations().try_into().unwrap();
        ranges.push(range);
    }

    // Only the filter above the steered layer adds reach, on top of wobble.
    let [base, grown]: [_; 2] = ranges.try_into().unwrap();
    let pad = IVec3::new(23, 0, 23);
    assert_eq!(grown, VoxelRange::new(base.min - pad, base.max + pad));
}

/// A stroke on a cue map nothing follows invalidates nothing, and changing
/// what the readings are worked out from, here the edge softness, gives the
/// voxels a terrain made with it gives.
#[test]
fn a_cue_map_nothing_follows_changes_no_voxel_and_its_settings_reach_the_readings() {
    let settings = shiny_over_mist();
    let mut unfollowed = settings.clone();
    unfollowed.stack.pop();
    unfollowed.material_rules.pop();
    unfollowed.noise_fields.pop();
    let (terrain, handle) = live_shiny(unfollowed, shiny_cells(false));
    let _ = terrain.take_invalidations();
    handle.change_painted_map(sheen(), shiny_cells(true));
    handle.settle_painting();
    assert_eq!(terrain.take_invalidations(), Vec::<VoxelRange>::new());

    // A softer edge: the readings are worked out again for it.
    let (terrain, handle) = live_shiny(settings.clone(), shiny_cells(true));
    let _ = terrain.take_invalidations();
    let mut softer = settings;
    let PaintedMapKind::Cues(cues) = &mut softer.painted_maps.last_mut().unwrap().kind
    else {
        panic!("a cue map");
    };
    cues.edge_softness = 200.0;
    handle
        .set(softer.clone())
        .expect("the settings are accepted");
    handle.settle_painting();
    assert!(!terrain.take_invalidations().is_empty());
    let (reference, _) = live_shiny(softer, shiny_cells(true));
    assert_same_voxels(&reference, &terrain, &keys(&reference, 0..=3), "softer");
}

/// Returns `settings` with the edge softness of its cue map `softness`.
fn with_softness(settings: &TerrainSettings, softness: f64) -> TerrainSettings {
    let mut softer = settings.clone();
    let PaintedMapKind::Cues(cues) = &mut softer.painted_maps.last_mut().unwrap().kind
    else {
        panic!("a cue map");
    };
    cues.edge_softness = softness;
    softer
}

/// Returns the readings of the cue map Sheen, worked out afresh from
/// `settings` over the cells of `shiny_cells(true)`.
fn fresh_readings(settings: &TerrainSettings) -> bvw_terrain_core::cue_map::CueReadings {
    use bvw_terrain_core::cue_map::{CueMap, CueReadings};
    let cells = Arc::new(CueMap::of_regions(shiny_cells(true).iter().map(
        |(key, cells)| match cells {
            PaintedCells::Cues(cells) => (*key, cells),
            PaintedCells::Values(_) => unreachable!("cue cells"),
        },
    )));
    CueReadings::new(settings, sheen(), cells).expect("an enabled cue map")
}

/// A `set()` that changes the edge softness returns with the readings not
/// worked out: the old ones answer, nothing is invalidated and a rebuild is
/// pending; settled, the readings and the voxels are a fresh terrain's, and
/// the swap invalidates the voxels whose readings changed.
#[test]
fn a_change_of_edge_softness_has_its_readings_worked_out_off_the_calling_thread() {
    let settings = shiny_over_mist();
    let (terrain, handle) = live_shiny(settings.clone(), shiny_cells(true));
    let _ = terrain.take_invalidations();
    let old = fresh_readings(&settings);
    assert_eq!(handle.readings_held(sheen()).as_deref(), Some(&old));

    let softer = with_softness(&settings, 200.0);
    let rebuilt = fresh_readings(&softer);
    assert_ne!(rebuilt, old);
    // The task is held back, so that what `set()` itself does shows.
    let held_back = handle.hold_painting();
    handle
        .set(softer.clone())
        .expect("the settings are accepted");
    assert!(!handle.painting_settled(), "a rebuild is pending");
    assert_eq!(handle.readings_held(sheen()).as_deref(), Some(&old));
    assert_eq!(terrain.take_invalidations(), Vec::<VoxelRange>::new());
    drop(held_back);

    handle.settle_painting();
    assert_eq!(handle.readings_held(sheen()).as_deref(), Some(&rebuilt));
    let invalidated = terrain.take_invalidations();
    assert!(!invalidated.is_empty());
    let (reference, _) = live_shiny(softer, shiny_cells(true));
    assert_same_voxels(&reference, &terrain, &keys(&reference, 0..=3), "rebuilt");
}

/// A later `set()` supersedes a rebuild still pending: two in quick
/// succession end on the second's readings.
#[test]
fn two_quick_changes_of_edge_softness_end_on_the_seconds_readings() {
    let settings = shiny_over_mist();
    let (terrain, handle) = live_shiny(settings.clone(), shiny_cells(true));
    let _ = terrain.take_invalidations();
    let (first, second) = (
        with_softness(&settings, 200.0),
        with_softness(&settings, 152.0),
    );
    let held_back = handle.hold_painting();
    handle.set(first).expect("the settings are accepted");
    handle
        .set(second.clone())
        .expect("the settings are accepted");
    assert!(!handle.painting_settled());
    drop(held_back);
    handle.settle_painting();
    assert_eq!(
        handle.readings_held(sheen()).as_deref(),
        Some(&fresh_readings(&second))
    );
    let (reference, _) = live_shiny(second, shiny_cells(true));
    assert_same_voxels(&reference, &terrain, &keys(&reference, 0..=3), "second");
}

/// A cue reading's spread is of the readings the handle holds, and a noise
/// field's of its steered values.
#[test]
fn spreads_of_a_cue_reading_and_a_steered_field_are_of_the_cells_held() {
    use bvw_terrain_core::Reading;
    use bvw_terrain_core::surface::Sampled;
    let (_, handle) = live_shiny(shiny_over_mist(), shiny_cells(false));
    let weight = block_on(
        handle
            .spread(Sampled::CueReading(shiny(), Reading::Weight))
            .expect("a cue's reading"),
    );
    assert_eq!(
        (weight.value.range.least, weight.value.range.most),
        (0.0, 1.0)
    );
    assert!(weight.value.bins[47] > 0, "{:?}", weight.value.bins);
    let steered = block_on(handle.spread(Sampled::NoiseField(mist())).expect("a field"));
    let (_, empty) = live_shiny(shiny_over_mist(), Vec::new());
    let unsteered = block_on(empty.spread(Sampled::NoiseField(mist())).expect("a field"));
    // Painted, some columns' values are pulled to the steering's target, 1.
    assert!(steered.value.marks[1] > unsteered.value.marks[1] + 0.05);
    assert!(
        handle
            .spread(Sampled::CueReading(Uuid::from_u128(77), Reading::Weight))
            .is_none()
    );
}

#[test]
fn painted_map_pictures_read_the_raw_cells_at_each_pixels_centre() {
    use bvw_world_file::painted_maps::CueCells;

    use crate::PaintedMapPixels;

    let mut settings = wet();
    settings.rectangle.from.x = 0;
    settings.rectangle.from.z = 0;
    settings.rectangle.to.x = 24;
    settings.rectangle.to.z = 8;
    let cue_map = key(4_610);
    let mut json = settings.to_json();
    json["painted_maps"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "key": cue_map, "name": "Sketch", "enabled": false, "kind": "cues",
            "seed": 0, "edge_softness": 160.0, "wobble_strength": 90.0,
            "wobble_size": 520.0, "outside": null, "cues": [
                {"key": key(4_611), "name": "Hill", "colour": [196, 178, 64], "slot": 2},
                {"key": key(4_612), "name": "Lake", "colour": [96, 196, 240], "slot": 9}
            ]
        }));
    let settings = TerrainSettings::from_json(
        &serde_json::Value::Object(json),
        settings.algorithm_version,
        None,
    )
    .unwrap();
    let (_, handle) = live_painted(
        settings,
        regions([0, 0], [1, 0], |[x, _]| if x == 0 { 350 } else { 41_000 }),
    );
    let (region, _) = columns_of_cell(IVec2::ZERO, LEVEL, EDGE);
    let mut slots = vec![0; EDGE as usize * EDGE as usize];
    let mut levels = slots.clone();
    slots[..2].copy_from_slice(&[2, 9]);
    levels[..2].copy_from_slice(&[17, 81]);
    handle.set_painted_map(
        cue_map,
        vec![(
            region,
            PaintedCells::Cues(CueCells::from_planes(EDGE, slots, levels)),
        )],
    );
    handle.settle_painting();

    for (size, values, cues) in [
        ([2, 1], vec![350, 0], vec![(2, 17), (0, 0)]),
        (
            [6, 2],
            [350, 350, 41_000, 41_000, 0, 0].repeat(2),
            [(2, 17), (2, 17), (9, 81), (9, 81), (0, 0), (0, 0)].repeat(2),
        ),
    ] {
        for (map, expected) in [
            (wetness(), PaintedMapPixels::Values(values)),
            (cue_map, PaintedMapPixels::Cues(cues)),
        ] {
            let picture = block_on(handle.painted_map_picture(map, size).unwrap()).value;
            assert_eq!(picture.size, size);
            assert_eq!(picture.pixels, expected);
        }
    }
    assert!(handle.painted_map_picture(key(4_613), [1, 1]).is_none());
}

#[test]
fn the_water_review_successive_strokes_keep_foreign_stored_columns_retired() {
    let mut settings = super::water::guided_lake_world();
    let mut with_paint = wet();
    settings.painted_maps = with_paint.painted_maps;
    settings.stack = vec![with_paint.stack.pop().unwrap()];
    let cells = Vec::new();
    let result = precomputed_with(settings.clone(), vec![section(cells.clone())], EDGE);
    let input = bvw_terrain_core::precompute::Input {
        painted_maps: vec![section(cells.clone())],
        region_edge: EDGE,
        ..super::stored_live::input(settings.clone())
    };
    let foreign =
        super::stored_live::reopen_without_passes(&input, &result, Some("0.0.1-another"));
    let (terrain, handle) = live_painted(settings, cells);
    handle.take_stored(Arc::new(foreign)).unwrap();
    let sample = || block_on(handle.water_surface_picture([16, 16], 1, [1, 1])).value;
    let archived = sample();
    assert!(archived.ground.values[0] < -3.0);

    let stroke = |value| {
        handle.change_painted_map(wetness(), regions([1, 1], [3, 3], |_| value));
        handle.settle_painting();
        sample()
    };
    let first = stroke(32_768);
    assert!(first.ground.values[0] > archived.ground.values[0]);
    let second = stroke(65_535);
    assert!(second.ground.values[0] > first.ground.values[0]);
    let level = archived.ground.values[0] + archived.water_depth[0];
    for picture in [first, second] {
        assert_eq!(
            picture.water_depth[0],
            super::expected_depth(level, picture.ground.values[0])
        );
    }
    terrain.take_invalidations();

    let restored = stroke(0);
    assert_eq!(restored.ground.values, archived.ground.values);
    assert_eq!(restored.water_depth, archived.water_depth);
    assert!(
        terrain
            .take_invalidations()
            .contains(&VoxelRange::EVERYTHING)
    );
}
