//! Value maps' cells painted for the tests: by region of columns at LOD
//! level 3, as a value map's section holds them, and as a precompute's
//! input or a `ValueMap` takes them.

#![allow(dead_code)]

use bvw_terrain_core::cue_map::{CueMap, CueMaps};
use bvw_terrain_core::precompute::{PaintedCells, PaintedMapCells};
use bvw_terrain_core::value_map::{ValueMap, ValueMaps};
use bvw_terrain_core::{PaintedMapSection, PaintedMapSectionKind};
use bvw_world_file::geometry::columns_of_cell;
use bvw_world_file::painted_maps::{CueCells, LEVEL, ValueCells};
use bvw_world_file::part_index::ColumnsKey;
use glam::{IVec2, UVec2};
use std::sync::Arc;
use uuid::Uuid;

/// The key of the fixture's value map, Calm, which a material rule, a noise
/// field's valley smoothing and two entries of the stack follow.
pub const CALM: &str = "931461b5-dbf6-43dd-8a09-a303beb3a15a";

/// Returns [`CALM`]'s key.
pub fn calm() -> Uuid {
    Uuid::parse_str(CALM).expect("a key")
}

/// Returns the regions of columns, in a file whose level-0 regions span
/// `region_edge` voxels, that hold the cells from `from` to `to`, both
/// included, with what `cell` gives there and 0 in their other cells.
pub fn regions(
    region_edge: u32,
    from: [i64; 2],
    to: [i64; 2],
    cell: impl Fn([i64; 2]) -> u16,
) -> Vec<(ColumnsKey, ValueCells)> {
    let edge = i64::from(region_edge);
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
                    let value = if inside { cell(at) } else { 0 };
                    let [h, l] = value.to_be_bytes();
                    high.push(h);
                    low.push(l);
                }
            }
            let (key, place) = columns_of_cell(
                IVec2::new(first[0] as i32, first[1] as i32),
                LEVEL,
                region_edge,
            );
            assert_eq!(place, UVec2::ZERO);
            regions.push((key, ValueCells::from_planes(region_edge, high, low)));
        }
    }
    regions
}

/// Returns the map of `regions`.
pub fn map(regions: &[(ColumnsKey, ValueCells)]) -> ValueMap {
    ValueMap::of_regions(regions.iter().map(|(key, cells)| (*key, cells)))
}

/// Returns the maps of `maps`' regions, by key.
pub fn maps(maps: &[(Uuid, &[(ColumnsKey, ValueCells)])]) -> ValueMaps {
    let mut held = ValueMaps::new();
    for (key, regions) in maps {
        held.insert(*key, Arc::new(map(regions)));
    }
    held
}

/// Returns the value map section `id` of the painted map `key` holding
/// `regions`, as a precompute's input takes it.
pub fn section(
    id: u64,
    key: Uuid,
    regions: &[(ColumnsKey, ValueCells)],
) -> PaintedMapCells {
    PaintedMapCells {
        section: PaintedMapSection {
            id,
            painted_map: key,
            kind: PaintedMapSectionKind::ValueMap,
        },
        regions: regions
            .iter()
            .map(|(key, cells)| (*key, PaintedCells::Values(cells.clone())))
            .collect(),
    }
}

/// A painting of the cells near the origin: values that change from cell
/// to cell, some steep, a few cells unpainted.
pub fn wave([i, j]: [i64; 2]) -> u16 {
    ((i * 7_919 + j * 104_729).rem_euclid(65_536)) as u16
}

/// The key of the fixture's cue map Sketch, which has the example steerings,
/// the Sea as its outside cue and a wobble of 90 voxels.
pub const SKETCH: &str = "8d1b8bb6-d59f-4b28-a770-4cb334e519d8";

/// The key of the fixture's cue map Snow, with one cue, no outside cue and a
/// wobble of 24 voxels.
pub const SNOW: &str = "b91f8861-3923-422f-b0cd-d56a062841e4";

/// Sketch's cues, by slot 1 to 5, and Snow's one.
pub const MOUNTAINS: &str = "fbce29fa-fda9-4c92-b328-b15c2f8e467f";
pub const HILLS: &str = "2d3d17fc-870b-4b63-a281-47b6e1b85af9";
pub const FLATLAND: &str = "a3c3fae7-1566-4927-b0bc-2fb8804f03cd";
pub const LAKE: &str = "4fab1f8c-42cc-4218-b29a-10f2e6dc023f";
pub const SEA: &str = "b335bd66-7b22-472f-9a35-54fe38b34ac1";
pub const SNOWY: &str = "714894cf-c90b-442c-9c95-6d41c031bada";

/// Returns the key `text` names.
pub fn uuid(text: &str) -> Uuid {
    Uuid::parse_str(text).expect("a key")
}

/// Returns the regions of columns, in a file whose level-0 regions span
/// `region_edge` voxels, that hold the cells from `from` to `to`, both
/// included, with the slot and level `cell` gives there and no cue in their
/// other cells.
pub fn cue_regions(
    region_edge: u32,
    from: [i64; 2],
    to: [i64; 2],
    cell: impl Fn([i64; 2]) -> (u8, u8),
) -> Vec<(ColumnsKey, CueCells)> {
    let edge = i64::from(region_edge);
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
            let (key, place) = columns_of_cell(
                IVec2::new(first[0] as i32, first[1] as i32),
                LEVEL,
                region_edge,
            );
            assert_eq!(place, UVec2::ZERO);
            regions.push((key, CueCells::from_planes(region_edge, slots, levels)));
        }
    }
    regions
}

/// Returns the cue map of `regions`.
pub fn cue_map(regions: &[(ColumnsKey, CueCells)]) -> CueMap {
    CueMap::of_regions(regions.iter().map(|(key, cells)| (*key, cells)))
}

/// Returns the cue maps of `maps`' regions, by key.
pub fn cue_maps(maps: &[(Uuid, &[(ColumnsKey, CueCells)])]) -> CueMaps {
    let mut held = CueMaps::new();
    for (key, regions) in maps {
        held.insert(*key, Arc::new(cue_map(regions)));
    }
    held
}

/// Returns the cue map section `id` of the painted map `key` holding
/// `regions`, as a precompute's input takes it.
pub fn cue_section(
    id: u64,
    key: Uuid,
    regions: &[(ColumnsKey, CueCells)],
) -> PaintedMapCells {
    PaintedMapCells {
        section: PaintedMapSection {
            id,
            painted_map: key,
            kind: PaintedMapSectionKind::CueMap,
        },
        regions: regions
            .iter()
            .map(|(key, cells)| (*key, PaintedCells::Cues(cells.clone())))
            .collect(),
    }
}

/// A painting of cues near the origin: patches of each of Sketch's five
/// cues, each in a few levels, with gaps between them.
pub fn patches([i, j]: [i64; 2]) -> (u8, u8) {
    let patch = (i.div_euclid(11) * 3 + j.div_euclid(9) * 5).rem_euclid(9);
    match patch {
        0..=4 => (patch as u8 + 1, ((i * 29 + j * 17).rem_euclid(256)) as u8),
        _ => (0, 0),
    }
}
