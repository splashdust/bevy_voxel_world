//! Cue maps' readings, their bounds over boxes of columns, and the field
//! steerings that follow them.

#![cfg(feature = "precompute")]

mod common;
mod golden;
mod noise;
mod painted;
mod stacks;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use std::sync::Arc;

use bvw_terrain_core::column::{KeptInput, fixed, kept_cue_readings};
use bvw_terrain_core::cue_map::{CueMap, CueMaps, CueReadings, PaintedMaps};
use bvw_terrain_core::noise::{ColumnBox, HessianJet, NoiseFields};
use bvw_terrain_core::settings::{FieldSteering, PaintedMapKind, Style, TerrainSettings};
use bvw_terrain_core::surface::{Sampled, Surface};
use bvw_terrain_core::value_map::{ValueMaps, Within};
use bvw_terrain_core::{CueReading, Curve, CurveForm, CurvePoint, Input, Jet2, Reading};
use bvw_world_file::geometry::columns_of_cell;
use bvw_world_file::painted_maps::LEVEL;
use glam::IVec2;
use serde_json::Map;
use uuid::Uuid;

use noise::field;
use painted::{FLATLAND, HILLS, LAKE, MOUNTAINS, SEA, SKETCH, SNOW, SNOWY, uuid};

/// The width of the level-0 regions of the maps' files.
const REGION_EDGE: u32 = 32;

/// Returns the fixture's settings over the rectangle from (−`half`, −`half`)
/// to (`half`, `half`), with Sketch's edge softness `softness` and no fill
/// margin.
fn settings_over(half: i64, softness: f64) -> TerrainSettings {
    let mut settings = common::settings();
    settings.rectangle = stacks::rectangle([-half; 2], [half; 2]);
    settings.fill_margin = 0.0;
    set_cue_map(&mut settings, SKETCH, |cues| cues.edge_softness = softness);
    settings
}

/// Changes the cue map `map` of `settings` as `change` does.
fn set_cue_map(
    settings: &mut TerrainSettings,
    map: &str,
    change: impl FnOnce(&mut bvw_terrain_core::settings::CueMap),
) {
    let map = settings
        .painted_maps
        .iter_mut()
        .find(|held| held.key == uuid(map))
        .expect("the fixture's cue map");
    let PaintedMapKind::Cues(cues) = &mut map.kind else {
        panic!("a cue map");
    };
    change(cues);
}

/// Returns the painted maps of `settings` holding the cells `regions` give
/// the cue maps they name.
fn painted_of(
    settings: &TerrainSettings,
    maps: &[(
        &str,
        &[(
            bvw_world_file::part_index::ColumnsKey,
            bvw_world_file::painted_maps::CueCells,
        )],
    )],
) -> PaintedMaps {
    let mut cues = CueMaps::new();
    for (key, regions) in maps {
        cues.insert(uuid(key), Arc::new(painted::cue_map(regions)));
    }
    PaintedMaps::of_cells(settings, ValueMaps::new(), &cues)
}

/// A small generator of numbers, the same on every target.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    fn below(&mut self, most: u64) -> u64 {
        self.next() % most
    }
}

/// Returns the readings of Sketch over `regions`' cells.
fn sketch_readings(
    settings: &TerrainSettings,
    regions: &[(
        bvw_world_file::part_index::ColumnsKey,
        bvw_world_file::painted_maps::CueCells,
    )],
) -> CueReadings {
    CueReadings::new(settings, uuid(SKETCH), Arc::new(painted::cue_map(regions)))
        .expect("an enabled cue map")
}

/// What a straightforward worked-out reading of a cue map's cells is: the
/// weight, distance in and level of each cue at a cell, by brute force, with
/// the blur as a convolution with the three box passes' kernel and the
/// distance as the nearest other cell found by looking.
struct Reference {
    /// The cells, from (−`HALF`, −`HALF`), `SIDE` along each axis: slot,
    /// level and whether the rectangle meets them.
    cells: Vec<(u8, u8, bool)>,
    radius: i64,
    outside: Option<u8>,
}

const HALF: i64 = 200;
const SIDE: i64 = 2 * HALF;

impl Reference {
    fn new(
        settings: &TerrainSettings,
        map: &CueMap,
        softness: f64,
        outside: Option<u8>,
    ) -> Self {
        let within = Within::new(
            [settings.rectangle.from.x, settings.rectangle.from.z],
            [settings.rectangle.to.x, settings.rectangle.to.z],
        );
        let mut cells = Vec::new();
        for j in -HALF..HALF {
            for i in -HALF..HALF {
                let (slot, level) = map.cell([i, j]);
                let inside = within.meets([i, j]);
                cells.push(match inside {
                    true => (slot, level, true),
                    false => (0, 0, false),
                });
            }
        }
        let radius = (((softness / 8.0 - 1.0) / 6.0).round() as i64).max(1);
        Self {
            cells,
            radius,
            outside,
        }
    }

    fn cell(&self, [i, j]: [i64; 2]) -> (u8, u8, bool) {
        if !(-HALF..HALF).contains(&i) || !(-HALF..HALF).contains(&j) {
            return (0, 0, false);
        }
        self.cells[((j + HALF) * SIDE + i + HALF) as usize]
    }

    /// The kernel of three box passes of radius r, from −3r to 3r.
    fn kernel(&self) -> Vec<i128> {
        let width = (2 * self.radius + 1) as usize;
        let mut kernel = vec![1i128];
        for _ in 0..3 {
            let mut next = vec![0i128; kernel.len() + width - 1];
            for (at, held) in kernel.iter().enumerate() {
                for step in 0..width {
                    next[at + step] += held;
                }
            }
            kernel = next;
        }
        kernel
    }

    fn blurred(&self, cell: [i64; 2], of: impl Fn([i64; 2]) -> i128) -> i128 {
        let kernel = self.kernel();
        let reach = 3 * self.radius;
        let mut sum = 0;
        for (b, kz) in kernel.iter().enumerate() {
            for (a, kx) in kernel.iter().enumerate() {
                let at = [cell[0] + a as i64 - reach, cell[1] + b as i64 - reach];
                sum += kx * kz * of(at);
            }
        }
        sum
    }

    fn whole(&self) -> i128 {
        ((2 * self.radius + 1) as i128).pow(6)
    }

    fn weight(&self, slot: u8, cell: [i64; 2]) -> f64 {
        let n = self.blurred(cell, |at| i128::from(self.cell(at).0 == slot));
        n as f64 / self.whole() as f64
    }

    fn level(&self, slot: u8, cell: [i64; 2]) -> f64 {
        let n = self.blurred(cell, |at| i128::from(self.cell(at).0 == slot));
        let sum = self.blurred(cell, |at| {
            let (held, level, _) = self.cell(at);
            if held == slot { i128::from(level) } else { 0 }
        });
        match n {
            0 => 0.0,
            n => sum as f64 / (n as f64 * 255.0),
        }
    }

    /// Whether the cell counts as holding the cue for distance in.
    fn holds(&self, slot: u8, cell: [i64; 2]) -> bool {
        let (held, _, inside) = self.cell(cell);
        match inside {
            true => held == slot,
            false => self.outside == Some(slot),
        }
    }

    fn steps(&self, slot: u8, cell: [i64; 2]) -> i128 {
        let voxels = if !self.holds(slot, cell) {
            0.0
        } else {
            let mut nearest: Option<i64> = None;
            for dz in -129..=129i64 {
                for dx in -129..=129i64 {
                    if !self.holds(slot, [cell[0] + dx, cell[1] + dz]) {
                        let squared = dx * dx + dz * dz;
                        nearest = Some(nearest.map_or(squared, |held| held.min(squared)));
                    }
                }
            }
            match nearest {
                None => 1024.0,
                Some(squared) => {
                    let cells = (squared as f64).sqrt() - 0.5;
                    let voxels = if cells > 0.0 { cells * 8.0 } else { 0.0 };
                    if voxels < 1024.0 { voxels } else { 1024.0 }
                }
            }
        };
        (voxels * 256.0).round() as i128
    }

    fn distance(&self, slot: u8, cell: [i64; 2]) -> f64 {
        let sum = self.blurred(cell, |at| self.steps(slot, at));
        sum as f64 / (self.whole() as f64 * 256.0)
    }
}

/// The cells of the reference tests: patches of cues and levels around the
/// origin, whose edge reaches beyond a small rectangle.
fn reference_regions() -> Vec<(
    bvw_world_file::part_index::ColumnsKey,
    bvw_world_file::painted_maps::CueCells,
)> {
    painted::cue_regions(REGION_EDGE, [-70, -60], [66, 62], painted::patches)
}

#[test]
fn the_readings_are_those_of_a_straightforward_worked_out_map() {
    let regions = reference_regions();
    for (softness, outside) in [(8.0, Some(5)), (8.0, None), (160.0, Some(5))] {
        let mut settings = settings_over(256, softness);
        set_cue_map(&mut settings, SKETCH, |cues| {
            cues.outside = outside.map(|_| uuid(SEA));
        });
        // Cells −32 to 31 are the rectangle's.
        let readings = sketch_readings(&settings, &regions);
        let reference =
            Reference::new(&settings, &painted::cue_map(&regions), softness, outside);
        let cues = [MOUNTAINS, HILLS, FLATLAND, LAKE, SEA];
        let mut numbers = Numbers(47);
        let mut cells: Vec<[i64; 2]> = (0..14)
            .map(|_| {
                [
                    numbers.below(150) as i64 - 75,
                    numbers.below(140) as i64 - 70,
                ]
            })
            .collect();
        // Corners and edges of the rectangle's cells, and far outside.
        cells.extend([[-32, -32], [31, 31], [-33, 5], [32, 0], [0, 0], [-100, 100]]);
        for cell in cells {
            for (at, cue) in cues.iter().enumerate() {
                let slot = at as u8 + 1;
                let cue = uuid(cue);
                for (reading, expected) in [
                    (Reading::Weight, reference.weight(slot, cell)),
                    (Reading::Level, reference.level(slot, cell)),
                    (Reading::DistanceIn, reference.distance(slot, cell)),
                ] {
                    let found = readings.at_cell(cue, reading, cell);
                    assert_eq!(
                        found.to_bits(),
                        expected.to_bits(),
                        "{reading:?} of slot {slot} at {cell:?}: {found} against {expected} \
                         with softness {softness} and outside {outside:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn one_maps_weights_add_up_to_at_most_1_and_each_stays_within_0_and_1() {
    let settings = settings_over(256, 160.0);
    let regions = painted::cue_regions(REGION_EDGE, [-50, -50], [50, 50], |[i, j]| {
        // Scattered cells, a sixth of them unpainted.
        let draw = (i.wrapping_mul(73_856_093) ^ j.wrapping_mul(19_349_663))
            .wrapping_mul(2_654_435_761)
            .rem_euclid(256 * 6);
        let slot = (draw / 256) as u8;
        (if slot < 6 { slot } else { 0 }, (draw % 256) as u8)
    });
    let readings = sketch_readings(&settings, &regions);
    let cues = [MOUNTAINS, HILLS, FLATLAND, LAKE, SEA].map(uuid);
    let mut sums = Vec::new();
    for j in -45..45 {
        for i in -45..45 {
            let weights = cues.map(|cue| readings.at_cell(cue, Reading::Weight, [i, j]));
            assert!(weights.iter().all(|weight| (0.0..=1.0).contains(weight)));
            sums.push(weights.iter().sum::<f64>());
        }
    }
    // Each weight is a correctly rounded quotient, so their sum can pass 1
    // only by the rounding of those.
    assert!(sums.iter().all(|sum| *sum <= 1.0 + 1e-12), "{sums:?}");
    assert!(sums.iter().any(|sum| *sum > 0.5));
}

#[test]
fn a_cell_names_its_cue_by_slot_so_reordering_or_naming_cues_changes_no_reading() {
    let settings = settings_over(256, 160.0);
    let regions = reference_regions();
    let first = sketch_readings(&settings, &regions);
    let mut reordered = settings.clone();
    set_cue_map(&mut reordered, SKETCH, |cues| {
        cues.cues.reverse();
        for cue in &mut cues.cues {
            cue.name = format!("{} renamed", cue.name);
        }
    });
    let second = sketch_readings(&reordered, &regions);
    for cue in [MOUNTAINS, HILLS, FLATLAND, LAKE, SEA].map(uuid) {
        for cell in [[0, 0], [-10, 4], [20, -20], [31, 31]] {
            for reading in Reading::ALL {
                assert_eq!(
                    first.at_cell(cue, reading, cell).to_bits(),
                    second.at_cell(cue, reading, cell).to_bits(),
                    "{cue} {reading:?} at {cell:?}"
                );
            }
        }
    }
}

#[test]
fn a_cell_whose_slot_names_no_cue_reads_as_unpainted() {
    let settings = settings_over(256, 160.0);
    let regions = painted::cue_regions(REGION_EDGE, [-20, -20], [20, 20], |_| (9, 200));
    let readings = sketch_readings(&settings, &regions);
    let none = sketch_readings(&settings, &[]);
    for cue in [MOUNTAINS, HILLS, FLATLAND, LAKE, SEA].map(uuid) {
        for reading in Reading::ALL {
            assert_eq!(
                readings.at_cell(cue, reading, [0, 0]).to_bits(),
                none.at_cell(cue, reading, [0, 0]).to_bits()
            );
        }
    }
}

#[test]
fn cells_the_rectangle_doesnt_meet_count_as_unpainted() {
    let settings = settings_over(256, 160.0);
    // Cells −32 to 31 are the rectangle's.
    let past =
        painted::cue_regions(REGION_EDGE, [-70, -60], [66, 62], |[i, j]| {
            match (-32..32).contains(&i) && (-32..32).contains(&j) {
                true => (0, 0),
                false => (1, 255),
            }
        });
    let readings = sketch_readings(&settings, &past);
    let mountains = uuid(MOUNTAINS);
    for cell in [[0, 0], [-32, -32], [31, 5], [-40, 3]] {
        for reading in [Reading::Weight, Reading::Level] {
            assert_eq!(readings.at_cell(mountains, reading, cell), 0.0, "{cell:?}");
        }
    }
    let fields = NoiseFields::with_painted_maps(
        &settings,
        &painted_of(&settings, &[(SKETCH, &past)]),
    );
    assert_eq!(
        fields
            .column::<f64>([-256, 0])
            .cue(mountains, Reading::Weight),
        Some(0.0)
    );
}

#[test]
fn a_disabled_cue_map_reads_as_unpainted_and_works_nothing_out() {
    let mut settings = settings_over(256, 160.0);
    let regions = reference_regions();
    let maps = painted_of(&settings, &[(SKETCH, &regions)]);
    assert!(maps.readings(uuid(SKETCH)).is_some());
    let painted_reading = NoiseFields::with_painted_maps(&settings, &maps)
        .column::<f64>([0, 0])
        .cue(uuid(MOUNTAINS), Reading::Weight);
    set_cue_map(&mut settings, SKETCH, |_| {});
    settings
        .painted_maps
        .iter_mut()
        .find(|map| map.key == uuid(SKETCH))
        .unwrap()
        .enabled = false;
    let disabled = painted_of(&settings, &[(SKETCH, &regions)]);
    assert!(disabled.readings(uuid(SKETCH)).is_none());
    let fields = NoiseFields::with_painted_maps(&settings, &disabled);
    // A disabled map names no cue to read.
    assert_eq!(
        fields
            .column::<f64>([0, 0])
            .cue(uuid(MOUNTAINS), Reading::Weight),
        None
    );
    assert!(painted_reading.is_some());
    // And its steerings don't apply: the fields are those of no map.
    let none = NoiseFields::new(&settings);
    for field in &settings.noise_fields {
        let a = fields.column::<f64>([5, 7]).field(field.key);
        let b = none.column::<f64>([5, 7]).field(field.key);
        assert_eq!(a, b);
    }
}

#[test]
fn a_lone_cell_blurs_into_the_kernel_of_three_box_passes() {
    let settings = settings_over(256, 160.0);
    let regions = painted::cue_regions(REGION_EDGE, [0, 0], [0, 0], |_| (1, 255));
    let readings = sketch_readings(&settings, &regions);
    let mountains = uuid(MOUNTAINS);
    let mut mass = 0.0;
    for j in -12..=12 {
        for i in -12..=12 {
            let weight = readings.at_cell(mountains, Reading::Weight, [i, j]);
            assert_eq!(
                weight.to_bits(),
                readings
                    .at_cell(mountains, Reading::Weight, [-i, -j])
                    .to_bits()
            );
            mass += weight;
        }
    }
    // The blur keeps what it spreads, 3 · 3 · 3 cells of radius 3 each way.
    assert!((mass - 1.0).abs() < 1e-12, "{mass}");
    assert_eq!(readings.at_cell(mountains, Reading::Weight, [10, 0]), 0.0);
    // The level doesn't fade where the weight does.
    assert_eq!(readings.at_cell(mountains, Reading::Level, [7, 0]), 1.0);
}

#[test]
fn distance_in_counts_up_to_1024_voxels_and_beyond_the_rectangle_is_the_outside_cue() {
    // The whole rectangle painted Sea, which is the outside cue: nothing
    // within 1,024 voxels isn't Sea.
    let settings = settings_over(256, 160.0);
    let sea = painted::cue_regions(REGION_EDGE, [-40, -40], [40, 40], |_| (5, 128));
    let readings = sketch_readings(&settings, &sea);
    let sea_cue = uuid(SEA);
    assert_eq!(
        readings.at_cell(sea_cue, Reading::DistanceIn, [0, 0]),
        1024.0
    );
    assert_eq!(
        readings.at_cell(sea_cue, Reading::DistanceIn, [-31, 31]),
        1024.0
    );
    assert_eq!(
        readings.at_cell(sea_cue, Reading::DistanceIn, [-300, 0]),
        1024.0
    );
    // Without an outside cue, the rectangle's edge is a border: the middle
    // of the rectangle is 32 cells, less half, from it.
    let mut open = settings.clone();
    set_cue_map(&mut open, SKETCH, |cues| cues.outside = None);
    let readings = sketch_readings(&open, &sea);
    let middle = readings.at_cell(sea_cue, Reading::DistanceIn, [0, 0]);
    // The blur takes some off the pyramid's peak.
    assert!((200.0..260.0).contains(&middle), "{middle}");
    assert!(readings.at_cell(sea_cue, Reading::DistanceIn, [-31, 0]) < 3.0 * 8.0);
    assert_eq!(
        readings.at_cell(sea_cue, Reading::DistanceIn, [-300, 0]),
        0.0
    );
}

#[test]
fn reworking_within_reach_gives_the_bits_reworking_the_whole_map_gives() {
    let settings = settings_over(256, 160.0);
    let regions = reference_regions();
    let first = sketch_readings(&settings, &regions);
    // Paint a few cells of another region over them.
    let mut cells = (**first.cells()).clone();
    let (key, _) = columns_of_cell(IVec2::new(-32, -32), LEVEL, REGION_EDGE);
    let replacement =
        painted::cue_regions(REGION_EDGE, [-32, -32], [-1, -1], |[i, j]| {
            match (i * j).rem_euclid(5) {
                0 => (3, 220),
                1 => (1, 20),
                _ => (0, 0),
            }
        });
    let changed = cells
        .set_region(key, &replacement[0].1)
        .expect("the cells changed");
    let new_cells = Arc::new(cells);
    let (reworked, found) = first.rework(new_cells.clone(), changed);
    let whole = CueReadings::of_plan(first.plan().clone(), new_cells);
    assert_eq!(reworked, whole);
    let found = found.expect("readings changed");
    let reach = first.plan().reach();
    for axis in 0..2 {
        assert!(found[0][axis] >= changed[0][axis] - reach, "{found:?}");
        assert!(found[1][axis] <= changed[1][axis] + reach, "{found:?}");
    }
    // Nothing changed is nothing found.
    let (again, found) = reworked.rework(reworked.cells().clone(), changed);
    assert_eq!(found, None);
    assert_eq!(again, whole);
}

/// Returns the fixture's fields, with Sketch's and Snow's cells painted over
/// the rectangle from (−`half`, −`half`) to (`half`, `half`).
fn painted_fields(half: i64) -> (TerrainSettings, PaintedMaps, NoiseFields) {
    let settings = settings_over(half, 160.0);
    let cells = half / 8;
    let sketch = painted::cue_regions(
        REGION_EDGE,
        [-cells, -cells],
        [cells, cells],
        painted::patches,
    );
    let snow =
        painted::cue_regions(REGION_EDGE, [-cells, -cells], [cells, cells], |[i, j]| {
            match (i / 13 + j / 6).rem_euclid(3) {
                0 => (1, 200),
                _ => (0, 0),
            }
        });
    let maps = painted_of(&settings, &[(SKETCH, &sketch), (SNOW, &snow)]);
    let fields = NoiseFields::with_painted_maps(&settings, &maps);
    (settings, maps, fields)
}

/// The readings of both maps' cues, as the map they belong to names them.
fn every_reading() -> Vec<(Uuid, Reading)> {
    let mut readings = Vec::new();
    for cue in [MOUNTAINS, HILLS, FLATLAND, LAKE, SEA, SNOWY] {
        for reading in Reading::ALL {
            readings.push((uuid(cue), reading));
        }
    }
    readings
}

#[test]
fn a_tile_gives_each_cell_the_bits_its_column_gives_and_reads_a_reading_once() {
    let (settings, _, fields) = painted_fields(1024);
    let continents = settings.noise_fields[0].key;
    let mountains = settings.noise_fields[1].key;
    for level in 0..=3u8 {
        let size = [7, 5];
        let origin = [-100, 60];
        let mut tile = fields.tile::<HessianJet>(origin, level, size);
        for j in 0..size[1] {
            for i in 0..size[0] {
                let column = [
                    origin[0] + ((i as i32) << level),
                    origin[1] + ((j as i32) << level),
                ];
                let mut alone = fields.column::<HessianJet>(column);
                let bits = |jet: HessianJet| {
                    [
                        jet.value,
                        jet.gradient[0],
                        jet.gradient[1],
                        jet.hessian[0][0],
                        jet.hessian[0][1],
                        jet.hessian[1][1],
                    ]
                    .map(f64::to_bits)
                };
                for (cue, reading) in every_reading() {
                    assert_eq!(
                        bits(tile.cue(cue, reading, [i, j]).unwrap()),
                        bits(alone.cue(cue, reading).unwrap()),
                        "{cue} {reading:?} at {column:?}, level {level}"
                    );
                }
                for key in [continents, mountains] {
                    assert_eq!(
                        bits(tile.field(key, [i, j]).unwrap()),
                        bits(alone.field(key).unwrap()),
                        "{key} at {column:?}, level {level}"
                    );
                }
            }
        }
        for (cue, reading) in every_reading() {
            assert_eq!(tile.cue_evaluations(cue, reading), 1);
        }
    }
    // A column that asks for nothing following a reading doesn't read it.
    let mut column = fields.column::<f64>([0, 0]);
    column.field(settings.noise_fields[2].key);
    assert_eq!(column.cue_evaluations(uuid(MOUNTAINS), Reading::Weight), 0);
}

#[test]
fn a_reading_carries_the_same_bits_whatever_derivatives_are_carried() {
    let (_, _, fields) = painted_fields(1024);
    for column in [[0, 0], [-37, 61], [120, -75], [5, 5], [-500, 300]] {
        for (cue, reading) in every_reading() {
            let plain = fields.column::<f64>(column).cue(cue, reading).unwrap();
            let jet = fields.column::<Jet2>(column).cue(cue, reading).unwrap();
            let hessian = fields
                .column::<HessianJet>(column)
                .cue(cue, reading)
                .unwrap();
            assert_eq!(plain.to_bits(), jet.value.to_bits());
            assert_eq!(plain.to_bits(), hessian.value.to_bits());
            assert_eq!(
                jet.gradient.map(f64::to_bits),
                hessian.gradient.map(f64::to_bits)
            );
        }
    }
}

/// The central difference of `value` over `step` columns, at `column`.
fn central(value: impl Fn([i32; 2]) -> f64, column: [i32; 2], step: i32) -> [f64; 2] {
    let along = |axis: usize| {
        let mut ahead = column;
        let mut behind = column;
        ahead[axis] += step;
        behind[axis] -= step;
        (value(ahead) - value(behind)) / f64::from(2 * step)
    };
    [along(0), along(1)]
}

/// The central difference of `value` at `column`, worked out at steps of 1
/// and 2 columns and extrapolated, which removes its first error term.
fn extrapolated(value: impl Fn([i32; 2]) -> f64, column: [i32; 2]) -> [f64; 2] {
    let (one, two) = (central(&value, column, 1), central(&value, column, 2));
    [0, 1].map(|axis| (4.0 * one[axis] - two[axis]) / 3.0)
}

#[test]
fn a_readings_gradient_is_analytic_through_catmull_rom_and_the_wobble() {
    let (_, _, fields) = painted_fields(1024);
    let mut numbers = Numbers(474_747);
    let mut checked = 0;
    for (cue, reading) in every_reading() {
        for _ in 0..40 {
            let column = [
                numbers.below(900) as i32 - 450,
                numbers.below(900) as i32 - 450,
            ];
            let jet: Jet2 = fields.column(column).cue(cue, reading).unwrap();
            let value =
                |at: [i32; 2]| fields.column::<f64>(at).cue(cue, reading).unwrap();
            // Away from where it's clamped to its range.
            let range = match reading {
                Reading::DistanceIn => 1024.0,
                _ => 1.0,
            };
            let near = [[2, 0], [-2, 0], [0, 2], [0, -2]]
                .map(|[dx, dz]| value([column[0] + dx, column[1] + dz]));
            if jet.value <= 0.0
                || jet.value >= range
                || near.iter().any(|v| *v <= 0.0 || *v >= range)
            {
                continue;
            }
            let measured = extrapolated(value, column);
            // The scale of the readings: distance in is in voxels.
            let scale = match reading {
                Reading::DistanceIn => 1.0,
                _ => 0.06,
            };
            for axis in 0..2 {
                let error = (jet.gradient[axis] - measured[axis]).abs();
                // A column's step is far from a derivative's limit, which a
                // wobble's Jacobian missing would be off by far more than.
                assert!(
                    error < 0.08 * jet.gradient[axis].abs() + scale * 0.05,
                    "{cue} {reading:?} at {column:?}: {:?} against {measured:?}",
                    jet.gradient
                );
            }
            checked += 1;
        }
    }
    assert!(checked > 30, "{checked}");
}

#[test]
fn every_bound_holds_every_reading_and_steered_value_of_the_columns_in_its_box() {
    let (settings, _, fields) = painted_fields(1024);
    let mut numbers = Numbers(474_747);
    let continents = settings.noise_fields[0].key;
    let mountains = settings.noise_fields[1].key;
    for level in 0..=5u32 {
        let size = 32i32 << level;
        for _ in 0..8 {
            let room = (2048 - size).max(1) as u64;
            let least = [
                numbers.below(room) as i32 - 1024,
                numbers.below(room) as i32 - 1024,
            ];
            let columns = ColumnBox {
                least,
                most: [least[0] + size - 1, least[1] + size - 1],
            };
            let mut bounds = Vec::new();
            for (cue, reading) in every_reading() {
                bounds.push((
                    cue,
                    reading,
                    fields.cue_bound(cue, reading, columns).unwrap(),
                ));
            }
            let steered = [continents, mountains]
                .map(|key| (key, fields.bound(key, columns).unwrap()));
            for _ in 0..24 {
                let column = [
                    least[0] + numbers.below(size as u64) as i32,
                    least[1] + numbers.below(size as u64) as i32,
                ];
                for (cue, reading, bound) in &bounds {
                    let jet: Jet2 = fields.column(column).cue(*cue, *reading).unwrap();
                    let at = format!("{cue} {reading:?} at {column:?} in {columns:?}");
                    assert!(bound.value.contains(jet.value), "{at}: {bound:?} {jet:?}");
                    for axis in 0..2 {
                        assert!(
                            bound.gradient[axis].contains(jet.gradient[axis]),
                            "{at}: {bound:?} {jet:?}"
                        );
                    }
                    let [gx, gz] = jet.gradient;
                    assert!((gx * gx + gz * gz).sqrt() <= bound.slope, "{at}: {bound:?}");
                }
                for (key, bound) in &steered {
                    let jet: Jet2 = fields.column(column).field(*key).unwrap();
                    let at = format!("{key} at {column:?} in {columns:?}");
                    assert!(bound.value.contains(jet.value), "{at}: {bound:?} {jet:?}");
                    for axis in 0..2 {
                        assert!(
                            bound.gradient[axis].contains(jet.gradient[axis]),
                            "{at}: {bound:?} {jet:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn the_steered_fields_move_toward_their_targets_where_the_cues_are_painted_through() {
    let settings = settings_over(1024, 160.0);
    let (continents, mountains) =
        (settings.noise_fields[0].key, settings.noise_fields[1].key);
    let unpainted = NoiseFields::new(&settings);
    // Flatland painted through at level 255 over the whole rectangle: on
    // continents, target 0.5 at strength 0.95.
    let flat = painted::cue_regions(REGION_EDGE, [-130, -130], [130, 130], |_| (3, 255));
    let fields = NoiseFields::with_painted_maps(
        &settings,
        &painted_of(&settings, &[(SKETCH, &flat)]),
    );
    for column in [[0, 0], [-300, 200], [400, -250], [70, 70]] {
        let before: f64 = unpainted.column(column).field(continents).unwrap();
        let after: f64 = fields.column(column).field(continents).unwrap();
        let expected = before + 0.95 * (0.5 - before);
        assert!(
            (after - expected).abs() < 1e-9,
            "{after} against {expected}"
        );
        // Hills follows no steering of Flatland, nor any field with one.
        let hills = settings.noise_fields[2].key;
        let before: f64 = unpainted.column(column).field(hills).unwrap();
        let after: f64 = fields.column(column).field(hills).unwrap();
        assert_eq!(before.to_bits(), after.to_bits());
    }
    // The Sea, painted through: continents toward the Sea's target, over the
    // distance in from its edge, and mountains toward −1.
    let sea = painted::cue_regions(REGION_EDGE, [-130, -130], [130, 130], |_| (5, 128));
    let fields = NoiseFields::with_painted_maps(
        &settings,
        &painted_of(&settings, &[(SKETCH, &sea)]),
    );
    for column in [[0, 0], [-300, 200]] {
        let after: f64 = fields.column(column).field(continents).unwrap();
        // Distance in is 1,024 there, so the target is −0.88, at strength 1.
        assert!((after + 0.88).abs() < 1e-9, "{after}");
        let after: f64 = fields.column(column).field(mountains).unwrap();
        assert!(after.abs() <= 1.0);
    }
}

/// Returns a field of Sketch's mountains and hills cues steering it, with the
/// targets and strengths `steerings` give as `(cue, target, strength)`.
fn steered(steerings: &[(&str, f64, f64)]) -> (TerrainSettings, Uuid) {
    let mut settings = settings_over(1024, 160.0);
    let mut steered = field(900, 9_001, Style::Fbm);
    steered.steerings = steerings
        .iter()
        .map(|(cue, target, strength)| FieldSteering {
            cue: uuid(cue),
            target: (*target).into(),
            strength: (*strength).into(),
            other_fields: Map::new(),
        })
        .collect();
    let plain = field(901, 9_001, Style::Fbm);
    settings.noise_fields = vec![steered.clone(), plain];
    (settings, steered.key)
}

#[test]
fn the_steerings_of_one_cue_map_apply_together_and_those_of_different_maps_in_turn() {
    // Mountains and Hills are Sketch's, Snowy is Snow's, named first.
    let (settings, key) = steered(&[
        (SNOWY, 0.8, 0.3),
        (MOUNTAINS, 0.5, 0.5),
        (HILLS, -0.5, 0.25),
    ]);
    let plain = settings.noise_fields[1].key;
    // Mountains against Hills over a border, and Snowy over both.
    let sketch = painted::cue_regions(REGION_EDGE, [-60, -60], [60, 60], |[i, _]| {
        if i < 0 { (1, 255) } else { (2, 255) }
    });
    let snow = painted::cue_regions(REGION_EDGE, [-60, -60], [60, 60], |_| (1, 255));
    let maps = painted_of(&settings, &[(SKETCH, &sketch), (SNOW, &snow)]);
    let fields = NoiseFields::with_painted_maps(&settings, &maps);
    let mut border = 0;
    for x in -40..40 {
        let column = [x, 37];
        let mut at = fields.column::<f64>(column);
        let f = at.field(plain).unwrap();
        let w = |cue: &str, at: &mut bvw_terrain_core::noise::Column<'_, f64>| {
            at.cue(uuid(cue), Reading::Weight).unwrap()
        };
        let (snowy, mountains, hills) =
            (w(SNOWY, &mut at), w(MOUNTAINS, &mut at), w(HILLS, &mut at));
        if mountains > 0.05 && hills > 0.05 {
            border += 1;
        }
        // Snow's map first, on the field; then Sketch's two together.
        let after_snow = f + snowy * 0.3 * (0.8 - f);
        let expected = after_snow
            + mountains * 0.5 * (0.5 - after_snow)
            + hills * 0.25 * (-0.5 - after_snow);
        let found = at.field(key).unwrap();
        assert!(
            (found - expected).abs() < 1e-12,
            "{found} against {expected} at {column:?}"
        );
    }
    assert!(border > 3, "the border has columns with both cues' weights");
}

#[test]
fn a_steered_field_stays_within_1_and_a_steering_follows_other_fields_and_cue_readings() {
    // A steering whose target follows another field and whose strength
    // follows a cue's level, with an extreme target.
    let (mut settings, key) = steered(&[(MOUNTAINS, 3.0, 1.0), (HILLS, -3.0, 1.0)]);
    let other = field(902, 9_002, Style::Ridged);
    settings.noise_fields[0].steerings[0].target = Curve {
        input: Input::Key(other.key),
        form: CurveForm::Points {
            points: vec![
                CurvePoint {
                    input: -1.0,
                    value: (-2.0).into(),
                    other_fields: Map::new(),
                },
                CurvePoint {
                    input: 1.0,
                    value: 2.0.into(),
                    other_fields: Map::new(),
                },
            ],
            repeat: false,
        },
        other_fields: Map::new(),
    }
    .into();
    settings.noise_fields[0].steerings[1].strength = Curve {
        input: Input::Cue(CueReading {
            cue: uuid(HILLS),
            reading: Reading::Level,
            other_fields: Map::new(),
        }),
        form: CurveForm::Points {
            points: vec![CurvePoint {
                input: 0.0,
                value: 0.7.into(),
                other_fields: Map::new(),
            }],
            repeat: false,
        },
        other_fields: Map::new(),
    }
    .into();
    settings.noise_fields.push(other);
    let sketch =
        painted::cue_regions(REGION_EDGE, [-60, -60], [60, 60], painted::patches);
    let maps = painted_of(&settings, &[(SKETCH, &sketch)]);
    let fields = NoiseFields::with_painted_maps(&settings, &maps);
    let mut reached = 0;
    for z in -60..60 {
        for x in -60..60 {
            let value: f64 = fields.column([x * 3, z * 3]).field(key).unwrap();
            assert!((-1.0..=1.0).contains(&value), "{value}");
            reached += usize::from(value.abs() == 1.0);
        }
    }
    assert!(reached > 0, "the extreme targets reach the ends");
}

#[test]
fn a_steered_fields_gradient_is_exact_through_a_chain_of_three_slope_smoothed_fields() {
    // First's warp strength follows second, second's roughness follows
    // third, and third's steering's target follows fourth, which is slope
    // smoothed too: a chain of three that runs through a steering.
    let mut settings = settings_over(1024, 160.0);
    settings.stack.clear();
    settings.soil_layers.clear();
    settings.material_rules.clear();
    settings.cave_carvers.clear();
    let mut fourth = field(23, 3_005, Style::Fbm);
    fourth.feature_size = 800.0;
    fourth.slope_smoothing = 1.5.into();
    fourth.warp_strength = 190.0.into();
    fourth.warp_size = 640.0;
    let mut third = field(22, 3_004, Style::Fbm);
    third.feature_size = 880.0;
    third.slope_smoothing = 1.2.into();
    third.steerings = vec![FieldSteering {
        cue: uuid(MOUNTAINS),
        target: noise::over(fourth.key, &[(-1.0, -0.6), (1.0, 0.9)]),
        strength: 0.8.into(),
        other_fields: Map::new(),
    }];
    let mut second = field(21, 3_003, Style::Fbm);
    second.feature_size = 960.0;
    second.slope_smoothing = 1.0.into();
    second.roughness = noise::over(third.key, &[(-0.5, 0.4), (0.5, 0.6)]);
    let mut first = field(20, 3_002, Style::Fbm);
    first.feature_size = 720.0;
    first.octaves = 5;
    first.slope_smoothing = 1.0.into();
    first.warp_strength = noise::over(second.key, &[(-1.0, 80.0), (1.0, 320.0)]);
    first.warp_size = 560.0;
    first.warp_octaves = 2;
    let first_key = first.key;
    let third_key = third.key;
    settings.noise_fields = vec![first, second, third, fourth];
    assert_eq!(settings.check(Some(&common::materials())), vec![]);
    // Mountains painted in bands that cross the sampled columns.
    let sketch = painted::cue_regions(REGION_EDGE, [-120, -120], [120, 120], |[i, j]| {
        match (i / 7 + j / 5).rem_euclid(2) {
            0 => (1, 255),
            _ => (0, 0),
        }
    });
    let maps = painted_of(&settings, &[(SKETCH, &sketch)]);
    let fields = NoiseFields::with_painted_maps(&settings, &maps);
    for key in [first_key, third_key] {
        let mut worst: f64 = 0.0;
        let mut typical = 0.0;
        let mut samples = Vec::new();
        for sample in 0..120 {
            let column = [sample * 13 - 780, sample * 7 - 420];
            let jet: Jet2 = fields.column(column).field(key).unwrap();
            let value = |at: [i32; 2]| fields.column::<f64>(at).field(key).unwrap();
            let measured = extrapolated(value, column);
            typical += jet.gradient[0].abs() + jet.gradient[1].abs();
            samples.push((column, jet.gradient, measured));
        }
        typical /= samples.len() as f64;
        for (column, gradient, measured) in &samples {
            for axis in 0..2 {
                let error = (gradient[axis] - measured[axis]).abs();
                if error > worst {
                    worst = error;
                }
                assert!(
                    error < 2e-2 * if typical > 1e-3 { typical } else { 1e-3 },
                    "{key} at {column:?}: {gradient:?} against {measured:?}"
                );
            }
        }
    }
}

#[test]
fn a_spread_of_a_cue_reading_covers_its_range_and_a_fields_is_of_its_steered_values() {
    let settings = settings_over(1024, 160.0);
    let sketch =
        painted::cue_regions(REGION_EDGE, [-130, -130], [130, 130], painted::patches);
    let maps = painted_of(&settings, &[(SKETCH, &sketch)]);
    let surface = Surface::with_painted_maps(&settings, &maps);
    let samples = 256 * 256;
    for (reading, most) in [
        (Reading::Weight, 1.0),
        (Reading::Level, 1.0),
        (Reading::DistanceIn, 1024.0),
    ] {
        let spread = surface
            .spread(&Sampled::CueReading(uuid(MOUNTAINS), reading))
            .expect("a cue's reading has a spread");
        assert_eq!((spread.range.least, spread.range.most), (0.0, most));
        assert_eq!(spread.count, samples);
        assert_eq!(spread.bins.iter().sum::<u32>(), samples);
        // Patches cover a part of the rectangle.
        assert!(spread.bins[0] > 0, "{reading:?}");
    }
    assert!(
        surface
            .spread(&Sampled::CueReading(Uuid::from_u128(77), Reading::Weight))
            .is_none()
    );
    // A field's spread is of its steered values: the field painted through
    // with Flatland has them all near its target.
    let flat = painted::cue_regions(REGION_EDGE, [-130, -130], [130, 130], |_| (3, 255));
    let flat_maps = painted_of(&settings, &[(SKETCH, &flat)]);
    let steered = Surface::with_painted_maps(&settings, &flat_maps);
    let continents = settings.noise_fields[0].key;
    let plain = Surface::new(&settings)
        .spread(&Sampled::NoiseField(continents))
        .unwrap();
    let moved = steered.spread(&Sampled::NoiseField(continents)).unwrap();
    assert!(moved.marks[0] > plain.marks[0] + 0.1, "{moved:?} {plain:?}");
}

fn over_mountains(reading: Reading, points: &[(f64, f64)]) -> bvw_terrain_core::Setting {
    Curve {
        input: Input::Cue(CueReading {
            cue: uuid(MOUNTAINS),
            reading,
            other_fields: Map::new(),
        }),
        form: CurveForm::Points {
            points: points
                .iter()
                .map(|&(input, value)| CurvePoint {
                    input,
                    value: value.into(),
                    other_fields: Map::new(),
                })
                .collect(),
            repeat: false,
        },
        other_fields: Map::new(),
    }
    .into()
}

#[test]
fn erosion_and_layer_bounds_follow_cue_readings_directly() {
    use bvw_terrain_core::settings::{Blend, StackEntryKind};

    let mut settings = settings_over(64, 0.0);
    set_cue_map(&mut settings, SKETCH, |cues| cues.wobble_strength = 0.0);
    settings.noise_fields.clear();
    let mut erosion = settings
        .stack
        .iter()
        .find(|entry| matches!(entry.kind, StackEntryKind::ErosionStep(_)))
        .unwrap()
        .clone();
    let StackEntryKind::ErosionStep(step) = &mut erosion.kind else {
        unreachable!()
    };
    step.gully_filter.enabled = false;
    settings.stack = vec![
        stacks::layer(
            9000,
            Blend::Add,
            over_mountains(Reading::Level, &[(0.0, 0.0), (1.0, 40.0)]),
            1.0.into(),
            0.0.into(),
        ),
        erosion,
    ];
    let painting = painted::cue_regions(REGION_EDGE, [-8, -8], [7, 7], |_| (1, 255));
    let maps = painted_of(&settings, &[(SKETCH, &painting)]);
    let surface = Surface::with_painted_maps(&settings, &maps);
    let at = [0, 0];
    let input = over_mountains(Reading::Level, &[(0.0, 0.0), (1.0, 0.05)]);
    let step = settings.stack[1].key;
    assert_eq!(surface.below_step(step, at, &input).unwrap().1, 0.05);
    assert_eq!(
        surface
            .below_step_columns(step, &[at, [2, 2]], &input)
            .unwrap()[0]
            .1,
        0.05
    );
    let sample = surface.column(at).unwrap().kept.surface();
    let bound = surface
        .bound(ColumnBox {
            least: at,
            most: at,
        })
        .unwrap();
    assert!(
        bound.kept_surface.contains(sample),
        "{bound:?} excludes {sample}"
    );
}

#[test]
fn the_gully_filters_varying_settings_follow_cue_readings_directly() {
    use bvw_terrain_core::settings::StackEntryKind;

    let mut settings = settings_over(64, 0.0);
    set_cue_map(&mut settings, SKETCH, |cues| cues.wobble_strength = 0.0);
    for field in &mut settings.noise_fields {
        field.steerings.clear();
    }
    let at = settings
        .stack
        .iter()
        .position(|entry| matches!(entry.kind, StackEntryKind::ErosionStep(_)))
        .unwrap();
    settings.stack.truncate(at + 1);
    let StackEntryKind::ErosionStep(step) = &mut settings.stack[at].kind else {
        unreachable!()
    };
    step.stream_power.enabled = false;
    step.gully_filter.enabled = true;
    step.gully_filter.slopes.from = 0.0;
    step.gully_filter.slopes.to = 0.01;
    step.gully_filter.gully_size = 12.0;
    step.gully_filter.strength = 12.0.into();
    step.gully_filter.weight = 0.5.into();
    step.gully_filter.detail = 1.5.into();
    let painting = painted::cue_regions(REGION_EDGE, [-8, -8], [7, 7], |_| (1, 255));
    let maps = painted_of(&settings, &[(SKETCH, &painting)]);
    let reference = Surface::with_painted_maps(&settings, &maps);
    let columns = ColumnBox {
        least: [-16; 2],
        most: [15; 2],
    };
    for index in 0..3 {
        let mut varied = settings.clone();
        let StackEntryKind::ErosionStep(step) = &mut varied.stack[at].kind else {
            unreachable!()
        };
        let filter = &mut step.gully_filter;
        let (setting, ends) = [
            (&mut filter.strength, (0.0, 12.0)),
            (&mut filter.weight, (1.0, 0.5)),
            (&mut filter.detail, (0.25, 1.5)),
        ]
        .into_iter()
        .nth(index)
        .unwrap();
        *setting = over_mountains(Reading::Level, &[(0.0, ends.0), (1.0, ends.1)]);
        let surface = Surface::with_painted_maps(&varied, &maps);
        let bound = surface.bound(columns).unwrap();
        for z in -16..16 {
            for x in -16..16 {
                let expected = reference.column([x, z]).unwrap().kept.surface();
                assert_eq!(
                    surface.column([x, z]).unwrap().kept.surface(),
                    expected,
                    "setting {index}, column [{x}, {z}]"
                );
                assert!(
                    bound.kept_surface.contains(expected),
                    "{bound:?} excludes {expected}"
                );
            }
        }
    }
}

#[test]
fn kept_distance_uses_voxels_in_tiles_and_rebuilt_hint_bounds() {
    use bvw_terrain_core::caves::CaveInputs;
    use bvw_terrain_core::column::{ColumnTile, KeptColumn};
    use bvw_terrain_core::materials::Materials;
    use bvw_terrain_core::precompute::{Input, Options, precompute};
    use bvw_terrain_core::settings::SoilLayer;
    use bvw_world_file::precomputed_terrain::hint_bounds::BoundsPlane;

    let mut settings = settings_over(32, 1.0);
    set_cue_map(&mut settings, SKETCH, |cues| cues.wobble_strength = 0.0);
    settings.rectangle = stacks::rectangle([0; 2], [32; 2]);
    settings.stack.clear();
    settings.noise_fields.clear();
    settings.cave_carvers.clear();
    settings.material_rules.clear();
    settings.water.enabled = false;
    settings.base_height = 64.0;
    let thickness =
        |scale| over_mountains(Reading::DistanceIn, &[(0.0, 0.0), (32.0, 32.0 * scale)]);
    settings.soil_layers = vec![SoilLayer {
        key: Uuid::from_u128(9000),
        name: "Painted soil".into(),
        enabled: true,
        material: 10,
        thickness: thickness(1.0),
        other_fields: Map::new(),
    }];
    let painting = painted::cue_regions(REGION_EDGE, [0; 2], [3; 2], |_| (1, 255));
    let maps = painted_of(&settings, &[(SKETCH, &painting)]);
    let surface = Surface::with_painted_maps(&settings, &maps);
    let inputs = surface.kept_inputs();
    let mut tile =
        ColumnTile::new(0, [0; 2], inputs.to_vec(), KeptColumn::fill(&settings));
    surface.work_out_tile(&mut tile);
    let materials = Materials::new(&settings);
    let distance = |at| {
        let column = surface.column(at).unwrap();
        f64::from(column.kept_fields[0]) / 256.0
    };
    let middle = distance([16; 2]);
    assert!((2.0..32.0).contains(&middle), "{middle}");
    assert_eq!(
        CaveInputs::of_tile(&tile, inputs)
            .column([16; 2], inputs)
            .fields,
        [middle]
    );
    // The points curve has flat end tangents, so the interior is a cubic.
    let soil_depth = |distance: f64| {
        let t = distance / 32.0;
        32.0 * t * t * (3.0 - 2.0 * t)
    };
    let expected = 64.0 - soil_depth(middle);
    let tile_top = materials.base_top(materials.tile(&tile).column([17; 2]));
    assert!(
        (tile_top - expected).abs() < 1e-10,
        "{tile_top} instead of {expected}"
    );
    let most = (0..32)
        .flat_map(|z| (0..32).map(move |x| [x, z]))
        .map(distance)
        .map(soil_depth)
        .fold(0.0, |most, depth| if depth > most { depth } else { most });
    let run = |settings, previous| {
        precompute(
            Input {
                settings,
                materials: common::materials(),
                painted_maps: vec![painted::cue_section(7, uuid(SKETCH), &painting)],
                region_edge: REGION_EDGE,
            },
            Options {
                threads: 2,
                previous,
                on_thread_start: None,
            },
        )
        .unwrap()
        .wait()
    };
    let base_top = |terrain: &bvw_terrain_core::precompute::PrecomputedTerrain| {
        let bounds = terrain.decode_hint_bounds().unwrap().unwrap();
        bounds.levels()[0]
            .plane(BoundsPlane::BaseTop)
            .unwrap()
            .value(glam::UVec2::ZERO)
    };
    let first = run(settings.clone(), None);
    assert_eq!(base_top(&first), Some((64.0 - most).floor() as i32));
    settings.soil_layers[0].thickness = thickness(2.0);
    let rebuilt = run(settings.clone(), Some(Arc::new(first.clone())));
    assert_eq!(rebuilt.columns(), first.columns());
    assert!(rebuilt.work().decoded > 0);
    assert_eq!(rebuilt.work().regions, 0);
    assert_eq!(base_top(&rebuilt), Some((64.0 - 2.0 * most).floor() as i32));
    assert_eq!(rebuilt.hint_bounds(), run(settings, None).hint_bounds());
}

#[test]
fn a_column_keeps_the_cue_readings_a_rule_follows_rounded_to_their_steps() {
    let mut settings = settings_over(1024, 160.0);
    settings.material_rules.clear();
    settings.soil_layers.clear();
    settings.cave_carvers.clear();
    // A material rule that follows Mountains' distance in and Snowy's
    // weight, so the columns keep them.
    let mut rule = stacks::rule(
        9_001,
        Input::Cue(CueReading {
            cue: uuid(MOUNTAINS),
            reading: Reading::DistanceIn,
            other_fields: Map::new(),
        }),
        100.0.into(),
    );
    rule.conditions.push(bvw_terrain_core::settings::Condition {
        kind: stacks::range(
            Input::Cue(CueReading {
                cue: uuid(SNOWY),
                reading: Reading::Weight,
                other_fields: Map::new(),
            }),
            Some(0.2.into()),
            None,
        ),
        other_fields: Map::new(),
    });
    settings.material_rules.push(rule);
    let kept = kept_cue_readings(&settings);
    // Sorted by cue key, then by the reading's name.
    let expected = [
        (uuid(SNOWY), Reading::Weight),
        (uuid(MOUNTAINS), Reading::DistanceIn),
    ];
    assert_eq!(kept, expected);
    let sketch =
        painted::cue_regions(REGION_EDGE, [-130, -130], [130, 130], painted::patches);
    let snow = painted::cue_regions(REGION_EDGE, [-130, -130], [130, 130], |[i, _]| {
        if i < 0 { (1, 255) } else { (0, 0) }
    });
    let maps = painted_of(&settings, &[(SKETCH, &sketch), (SNOW, &snow)]);
    let surface = Surface::with_painted_maps(&settings, &maps);
    let inputs = surface.kept_inputs();
    let place = |reading: Reading, cue: &str| {
        inputs
            .iter()
            .position(|input| {
                *input
                    == KeptInput::Cue {
                        cue: uuid(cue),
                        reading,
                    }
            })
            .expect("kept")
    };
    // After the noise fields, before the value maps.
    assert!(place(Reading::DistanceIn, MOUNTAINS) >= surface.kept_fields().len());
    assert!(
        place(Reading::Weight, SNOWY) < inputs.len() - surface.kept_value_maps().len()
    );
    let fields = NoiseFields::with_painted_maps(&settings, &maps);
    for column in [[-300, 40], [0, 0], [250, -240], [-60, 400]] {
        let values = surface.column(column).unwrap();
        for (cue, reading, step) in [
            (MOUNTAINS, Reading::DistanceIn, fixed::DISTANCE_IN),
            (SNOWY, Reading::Weight, fixed::FIELD),
        ] {
            let at = place(reading, cue);
            let read: f64 = fields.column(column).cue(uuid(cue), reading).unwrap();
            assert_eq!(
                values.kept_fields[at],
                fixed::steps(read, step),
                "{column:?}"
            );
            assert_eq!(values.fields[at], read, "{column:?}");
        }
    }
    // A reading nothing in the runtime half follows isn't kept.
    let mut unfollowed = settings.clone();
    unfollowed.material_rules.clear();
    assert!(kept_cue_readings(&unfollowed).is_empty());
}

/// One of the golden fixture's sets: settings, the cells of the cue maps
/// they list, and the cells and columns to read.
struct GoldenSet {
    name: &'static str,
    settings: TerrainSettings,
    maps: PaintedMaps,
    cells: Vec<(&'static str, [i64; 2])>,
    columns: Vec<(&'static str, [i64; 2])>,
}

/// Sketch's and Snow's cues, with their names.
const CUES: [(&str, &str); 6] = [
    ("Mountains", MOUNTAINS),
    ("Hills", HILLS),
    ("Flatland", FLATLAND),
    ("Lake", LAKE),
    ("Sea", SEA),
    ("Snowy", SNOWY),
];

/// Snow's cells: bands of Snowy at the levels the cells' places give.
fn bands([i, j]: [i64; 2]) -> (u8, u8) {
    match (i / 13 + j / 6).rem_euclid(3) {
        0 => (1, ((i * 11 + j * 3).rem_euclid(256)) as u8),
        _ => (0, 0),
    }
}

/// The columns of the sets around the origin.
fn around_the_origin() -> Vec<(&'static str, [i64; 2])> {
    vec![
        ("the origin's", [0, 0]),
        ("the cell before the origin's", [-1, -1]),
        ("cell (1, 1)'s corner", [8, 8]),
        ("the column before it", [7, 7]),
        ("cell (0, 0)'s centre", [3, 3]),
        ("a negative column", [-37, -61]),
        ("the rectangle's least corner", [-512, -512]),
        ("the rectangle's most corner", [511, 511]),
        ("past the rectangle", [512, 0]),
        ("far out", [1_000_000, -3_000_000]),
        ("a column inside a patch", [-100, 20]),
        ("a column on a border", [87, 70]),
    ]
}

/// The cells of the sets around the origin.
fn cells_around() -> Vec<(&'static str, [i64; 2])> {
    vec![
        ("the origin", [0, 0]),
        ("the cell before it", [-1, -1]),
        ("the rectangle's least cell", [-64, -64]),
        ("the rectangle's most cell", [63, 63]),
        ("a cell before the rectangle", [-65, 0]),
        ("a cell past it", [64, 40]),
        ("a cell in a patch", [-12, 3]),
        ("a negative cell", [-37, -61]),
        ("a far cell", [100_000, -100_000]),
    ]
}

type Regions = Vec<(
    bvw_world_file::part_index::ColumnsKey,
    bvw_world_file::painted_maps::CueCells,
)>;

fn patches_and_bands() -> (Regions, Regions) {
    (
        painted::cue_regions(REGION_EDGE, [-60, -60], [60, 60], painted::patches),
        painted::cue_regions(REGION_EDGE, [-60, -60], [60, 60], bands),
    )
}

/// A rectangle around the origin with Sketch's Sea as its outside cue.
fn set_with_an_outside_cue() -> GoldenSet {
    let (sketch, snow) = patches_and_bands();
    let settings = settings_over(512, 160.0);
    GoldenSet {
        name: "with an outside cue",
        maps: painted_of(&settings, &[(SKETCH, &sketch), (SNOW, &snow)]),
        settings,
        cells: cells_around(),
        columns: around_the_origin(),
    }
}

/// The same with no outside cue.
fn set_with_no_outside_cue() -> GoldenSet {
    let (sketch, snow) = patches_and_bands();
    let mut settings = settings_over(512, 160.0);
    set_cue_map(&mut settings, SKETCH, |cues| cues.outside = None);
    GoldenSet {
        name: "with no outside cue",
        maps: painted_of(&settings, &[(SKETCH, &sketch), (SNOW, &snow)]),
        settings,
        cells: cells_around(),
        columns: around_the_origin(),
    }
}

/// A small rectangle with Snow alone.
fn set_small() -> GoldenSet {
    let (_, snow) = patches_and_bands();
    let mut settings = settings_over(256, 160.0);
    settings.painted_maps.retain(|map| map.key == uuid(SNOW));
    GoldenSet {
        name: "a small rectangle",
        maps: painted_of(&settings, &[(SNOW, &snow)]),
        settings,
        cells: vec![("the origin", [0, 0]), ("a cell in a band", [-12, 3])],
        columns: vec![
            ("the column before the origin's", [-1, -1]),
            ("a column in a band", [-100, 20]),
        ],
    }
}

/// A rectangle at the corner of the columns an `i32` holds.
fn set_at_the_corner() -> GoldenSet {
    let corner = i64::from(i32::MAX);
    let mut settings = common::settings();
    settings.rectangle =
        stacks::rectangle([corner - 1_023, corner - 1_023], [corner + 1, corner + 1]);
    settings.fill_margin = 0.0;
    let first = (corner - 1_023) / 8;
    let cells = painted::cue_regions(
        REGION_EDGE,
        [first + 4, first + 4],
        [first + 120, first + 120],
        painted::patches,
    );
    GoldenSet {
        name: "the corner of the i32 columns",
        maps: painted_of(&settings, &[(SKETCH, &cells)]),
        settings,
        cells: vec![
            ("the least cell", [first, first]),
            ("a cell in a patch", [first + 30, first + 40]),
            (
                "the most cell",
                [(corner + 1) / 8 - 1, (corner + 1) / 8 - 1],
            ),
        ],
        columns: vec![
            ("the least column", [corner - 1_023, corner - 1_023]),
            (
                "a column in a patch",
                [corner - 1_023 + 300, corner - 1_023 + 340],
            ),
            ("the most column", [corner, corner]),
        ],
    }
}

/// Adds `set`'s entries at its column `column`, labelled `label`: each cue's
/// three readings with their gradient and second derivatives, and the two
/// steered fields.
fn add_golden_column(
    entries: &mut golden::Entries,
    set: &GoldenSet,
    fields: &NoiseFields,
    label: &str,
    column: [i64; 2],
) {
    let at = [column[0] as i32, column[1] as i32];
    let within = Within::new(
        [set.settings.rectangle.from.x, set.settings.rectangle.from.z],
        [set.settings.rectangle.to.x, set.settings.rectangle.to.z],
    );
    if !within.contains(column) {
        // Beyond the rectangle there is nothing to work out.
        return;
    }
    for (name, cue) in CUES {
        if fields
            .column::<f64>(at)
            .cue(uuid(cue), Reading::Weight)
            .is_none()
        {
            continue;
        }
        let mut values = Vec::new();
        for reading in Reading::ALL {
            let plain = fields.column::<f64>(at).cue(uuid(cue), reading).unwrap();
            let jet: Jet2 = fields.column(at).cue(uuid(cue), reading).unwrap();
            let hessian: HessianJet = fields.column(at).cue(uuid(cue), reading).unwrap();
            assert_eq!(plain.to_bits(), jet.value.to_bits());
            values.extend([
                plain,
                jet.gradient[0],
                jet.gradient[1],
                hessian.hessian[0][0],
                hessian.hessian[0][1],
                hessian.hessian[1][1],
            ]);
        }
        entries.numbers(
            format!(
                "{}, {name}'s weight, distance in and level with their derivatives at {label}",
                set.name
            ),
            values,
        );
        let kept = [
            fixed::steps(values_of(fields, at, cue, Reading::Weight), fixed::FIELD),
            fixed::steps(
                values_of(fields, at, cue, Reading::DistanceIn),
                fixed::DISTANCE_IN,
            ),
            fixed::steps(values_of(fields, at, cue, Reading::Level), fixed::FIELD),
        ];
        entries.integers(
            format!("{}, {name}'s kept steps at {label}", set.name),
            kept.map(|steps| u64::from(steps as u32)),
        );
    }
    for field in set.settings.noise_fields.iter().take(2) {
        let jet: Jet2 = fields.column(at).field(field.key).unwrap();
        let hessian: HessianJet = fields.column(at).field(field.key).unwrap();
        entries.numbers(
            format!("{}, {} steered at {label}", set.name, field.name),
            [
                jet.value,
                jet.gradient[0],
                jet.gradient[1],
                hessian.hessian[0][0],
                hessian.hessian[0][1],
                hessian.hessian[1][1],
            ],
        );
    }
}

fn values_of(fields: &NoiseFields, at: [i32; 2], cue: &str, reading: Reading) -> f64 {
    fields.column::<f64>(at).cue(uuid(cue), reading).unwrap()
}

/// Adds `set`'s entries at its cell `cell`, labelled `label`: each cue's
/// readings on the cell grid, with the raw cell beside them.
fn add_golden_cell(
    entries: &mut golden::Entries,
    set: &GoldenSet,
    label: &str,
    cell: [i64; 2],
) {
    for (map, name, cues) in [(SKETCH, "Sketch", &CUES[..5]), (SNOW, "Snow", &CUES[5..])]
    {
        let Some(readings) = set.maps.readings(uuid(map)) else {
            continue;
        };
        let (slot, level) = readings.cells().cell(cell);
        entries.integers(
            format!("{}, {name}'s raw cell at {label}", set.name),
            [u64::from(slot), u64::from(level)],
        );
        let mut values = Vec::new();
        for (_, cue) in cues {
            for reading in Reading::ALL {
                values.push(readings.at_cell(uuid(cue), reading, cell));
            }
        }
        entries.numbers(
            format!("{}, {name}'s readings on the grid at {label}", set.name),
            values,
        );
    }
}

fn golden_entries(sets: &[GoldenSet], only_columns: bool) -> golden::Entries {
    let mut entries = golden::Entries::default();
    for set in sets {
        let fields = NoiseFields::with_painted_maps(&set.settings, &set.maps);
        if !only_columns {
            for (label, cell) in &set.cells {
                add_golden_cell(&mut entries, set, label, *cell);
            }
        }
        for (label, column) in &set.columns {
            add_golden_column(&mut entries, set, &fields, label, *column);
        }
    }
    entries
}

#[test]
fn the_cue_maps_are_golden() {
    let sets = [
        set_with_an_outside_cue(),
        set_with_no_outside_cue(),
        set_small(),
        set_at_the_corner(),
    ];
    golden::fixture!("cue_maps").check(&golden_entries(&sets, false));
}

/// The Miri subset's: the small set's columns, two of its cues' readings
/// and a steered field.
#[test]
fn miri_the_cue_readings_are_golden_at_two_columns() {
    let sets = [set_small()];
    golden::fixture!("cue_maps").check_some(&golden_entries(&sets, true));
}

/// Prints how long one cue reading's bound over a box takes, with the
/// wobble, for boxes from a chunk column at level 0 to one at level 5. Run
/// it with `--ignored --nocapture`, in a release build for a figure to
/// quote.
#[test]
#[ignore = "a timing to read, not a check"]
fn time_one_bound_over_a_box() {
    let (_, _, fields) = painted_fields(1024);
    for level in [0u32, 2, 4, 5] {
        let size = 32i32 << level;
        let runs = 20_000;
        let start = std::time::Instant::now();
        let mut sum = 0.0;
        for run in 0..runs {
            let room = 2048 - size;
            let least = [(run * 37) % room - 1024, (run * 91) % room - 1024];
            let columns = ColumnBox {
                least,
                most: [least[0] + size - 1, least[1] + size - 1],
            };
            let bound = fields
                .cue_bound(uuid(MOUNTAINS), Reading::DistanceIn, columns)
                .unwrap();
            sum += bound.slope;
        }
        println!(
            "one bound over {size} × {size} columns takes {:.3} µs ({sum})",
            start.elapsed().as_secs_f64() * 1e6 / f64::from(runs)
        );
    }
}
