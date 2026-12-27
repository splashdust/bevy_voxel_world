//! Value maps' readings and their bounds over boxes of columns.

#![cfg(feature = "precompute")]

mod common;
mod golden;
mod noise;
mod painted;
mod stacks;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use bvw_terrain_core::column::{fixed, kept_value_maps};
use bvw_terrain_core::noise::{ColumnBox, HessianJet, NoiseFields};
use bvw_terrain_core::surface::Surface;
use bvw_terrain_core::value_map::{ValueMap, ValueMaps, Within};
use bvw_terrain_core::{Jet2, TerrainSettings};
use bvw_world_file::geometry::columns_of_cell;
use bvw_world_file::painted_maps::LEVEL;
use glam::IVec2;

/// The width of the level-0 regions of the maps' files.
const REGION_EDGE: u32 = 32;

/// Returns a map whose cells from `from` to `to`, both included, hold what
/// `cell` gives, and every other cell 0.
fn map_of(from: [i64; 2], to: [i64; 2], cell: impl Fn([i64; 2]) -> u16) -> ValueMap {
    painted::map(&painted::regions(REGION_EDGE, from, to, cell))
}

/// Puts in `map` the regions of columns that hold the cells from `from` to
/// `to`, both included, with what `cell` gives there and 0 in their other
/// cells.
fn paint(
    map: &mut ValueMap,
    from: [i64; 2],
    to: [i64; 2],
    cell: impl Fn([i64; 2]) -> u16,
) {
    for (key, cells) in painted::regions(REGION_EDGE, from, to, cell) {
        map.set_region(key, &cells);
    }
}

/// What a map reads within a rectangle reaching far in every direction.
fn everywhere() -> Within {
    Within::new([-1 << 30, -1 << 30], [1 << 30, 1 << 30])
}

/// Returns the reading of `map` at `column` within `within`.
fn read(map: &ValueMap, within: &Within, column: [i64; 2]) -> Jet2 {
    map.reading::<Jet2>(within, column)
}

#[test]
fn a_map_painted_alike_everywhere_reads_its_cells_value_exactly() {
    let map = map_of([-20, -20], [20, 20], |_| 40_000);
    for column in [[0, 0], [-37, 61], [5, -3], [-60, -60], [60, 60]] {
        let reading = read(&map, &everywhere(), column);
        assert_eq!(reading.value, 40_000.0 / 65_535.0, "at {column:?}");
        assert_eq!(reading.gradient, [0.0, 0.0], "at {column:?}");
    }
}

#[test]
fn a_ramp_of_cells_reads_as_a_straight_line() {
    // Cells rising by 1,000 a cell along x: the B-spline reproduces a
    // straight line, so a column reads 1,000 times its centre's place in
    // cells from cell 0's centre, at 4.
    let map = map_of([-10, -10], [10, 10], |[i, _]| (30_000 + 1_000 * i) as u16);
    for x in -40..40 {
        let reading = read(&map, &everywhere(), [x, 3]);
        let cells = (x as f64 + 0.5 - 4.0) / 8.0;
        let expected = (30_000.0 + 1_000.0 * cells) / 65_535.0;
        assert!((reading.value - expected).abs() < 1e-14, "at {x}");
        let slope = 1_000.0 / 8.0 / 65_535.0;
        assert!((reading.gradient[0] - slope).abs() < 1e-16, "at {x}");
        assert!(reading.gradient[1].abs() < 1e-16, "at {x}");
    }
}

#[test]
fn a_single_cell_painted_full_reads_at_most_four_ninths() {
    let map = map_of([0, 0], [0, 0], |_| u16::MAX);
    let mut most: f64 = 0.0;
    for z in -20..28 {
        for x in -20..28 {
            let value = read(&map, &everywhere(), [x, z]).value;
            assert!((0.0..=4.0 / 9.0).contains(&value), "{value} at {x}, {z}");
            if value > most {
                most = value;
            }
        }
    }
    // Next to its centre, at f = 1/16 along each axis.
    assert!(most > 0.43, "{most}");
}

#[test]
fn a_hard_painted_edge_reads_as_a_ramp_24_voxels_wide() {
    // Cells from 0 up painted full, those below unpainted: the edge lies
    // between cell -1's centre, at -4, and cell 0's, at 4.
    let map = map_of([0, -10], [40, 10], |_| u16::MAX);
    assert_eq!(read(&map, &everywhere(), [-13, 0]).value, 0.0);
    assert_eq!(read(&map, &everywhere(), [12, 0]).value, 1.0);
    let mut last = 0.0;
    for x in -12..12 {
        let value = read(&map, &everywhere(), [x, 0]).value;
        assert!(value > last && value < 1.0, "{value} at {x}");
        last = value;
    }
}

#[test]
fn every_reading_lies_within_0_and_1_with_no_clamp() {
    // Cells that jump between the extremes, the most a B-spline can
    // overshoot by if it could.
    let map = map_of([-8, -8], [8, 8], |[i, j]| {
        if (i + j).rem_euclid(2) == 0 {
            u16::MAX
        } else {
            1
        }
    });
    for z in -80..80 {
        for x in -80..80 {
            let value = read(&map, &everywhere(), [x, z]).value;
            assert!((0.0..=1.0).contains(&value), "{value} at {x}, {z}");
        }
    }
}

#[test]
fn beyond_the_rectangle_a_column_reads_0_and_cells_it_doesnt_meet_count_0() {
    let map = map_of([-20, -20], [20, 20], |_| u16::MAX);
    // Columns 0 to 40 along each axis: cells 0 to 4.
    let within = Within::new([0, 0], [40, 40]);
    assert_eq!(read(&map, &within, [-1, 20]).value, 0.0);
    assert_eq!(read(&map, &within, [40, 20]).value, 0.0);
    assert_eq!(read(&map, &within, [20, 20]).value, 1.0);
    // Column 0 reads cells -1 to 2 along x, and cell -1 counts 0.
    let edge = read(&map, &within, [0, 20]).value;
    assert!(edge > 0.0 && edge < 1.0, "{edge}");
    // So it reads as the same cells with those past the rectangle unpainted.
    let unpainted_past = map_of([0, 0], [4, 4], |_| u16::MAX);
    for column in [[0, 20], [39, 39], [3, 0], [20, 36]] {
        assert_eq!(
            read(&map, &within, column),
            read(&unpainted_past, &everywhere(), column),
            "at {column:?}"
        );
    }
}

#[test]
fn a_column_reads_the_same_bits_whatever_derivatives_it_carries() {
    let map = map_of([-6, -6], [6, 6], |[i, j]| {
        (7_919 * (i * 13 + j * 7)).rem_euclid(65_536) as u16
    });
    for z in -50..50 {
        for x in -50..50 {
            let plain = map.reading::<f64>(&everywhere(), [x, z]);
            let jet = map.reading::<Jet2>(&everywhere(), [x, z]);
            let hessian =
                map.reading::<bvw_terrain_core::noise::HessianJet>(&everywhere(), [x, z]);
            assert_eq!(plain.to_bits(), jet.value.to_bits());
            assert_eq!(jet.value.to_bits(), hessian.value.to_bits());
            assert_eq!(
                jet.gradient.map(f64::to_bits),
                hessian.gradient.map(f64::to_bits)
            );
        }
    }
}

/// A small generator of numbers for random boxes, the same on every target.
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

#[test]
fn a_bound_over_a_box_holds_every_reading_in_it_at_every_level() {
    let mut numbers = Numbers(46);
    // Patches of cells, some steep, some far apart, some unpainted.
    let map = map_of([-90, -70], [130, 110], |[i, j]| {
        let wave = (i * 37 + j * 91).rem_euclid(211) as u16;
        if (i / 9 + j / 7).rem_euclid(3) == 0 {
            0
        } else {
            wave * 300
        }
    });
    let rectangles = [
        everywhere(),
        Within::new([-300, -250], [700, 600]),
        Within::new([5, -3], [61, 40]),
    ];
    for within in &rectangles {
        for level in 0..=5u32 {
            for _ in 0..60 {
                let step = 1i64 << level;
                let least = [
                    numbers.below(1_400) as i64 - 800,
                    numbers.below(1_400) as i64 - 700,
                ];
                let size = [
                    (1 + numbers.below(12) as i64) * step,
                    (1 + numbers.below(12) as i64) * step,
                ];
                let most = [least[0] + size[0] - 1, least[1] + size[1] - 1];
                let columns = ColumnBox {
                    least: least.map(|at| at as i32),
                    most: most.map(|at| at as i32),
                };
                let bound = map.bound(within, columns);
                let mut x = least[0];
                while x <= most[0] {
                    let mut z = least[1];
                    while z <= most[1] {
                        let reading = read(&map, within, [x, z]);
                        let at = format!("{x}, {z} in {columns:?}");
                        assert!(bound.value.contains(reading.value), "{at}: {bound:?}");
                        for axis in 0..2 {
                            assert!(
                                bound.gradient[axis].contains(reading.gradient[axis]),
                                "{at}: {bound:?} {reading:?}"
                            );
                        }
                        let [gx, gz] = reading.gradient;
                        let slope = (gx * gx + gz * gz).sqrt();
                        assert!(slope <= bound.slope, "{at}: {bound:?}");
                        z += step;
                    }
                    x += step;
                }
            }
        }
    }
}

#[test]
fn a_bound_over_unpainted_cells_is_0_and_over_alike_cells_their_value() {
    let map = map_of([0, 0], [100, 100], |_| 30_000);
    let inside = ColumnBox {
        least: [100, 100],
        most: [400, 300],
    };
    let bound = map.bound(&everywhere(), inside);
    assert_eq!(bound.value.least, 30_000.0 / 65_535.0);
    assert_eq!(bound.value.most, 30_000.0 / 65_535.0);
    assert_eq!(bound.slope, 0.0);
    let far = ColumnBox {
        least: [-5_000, 2_000],
        most: [-4_000, 3_000],
    };
    let bound = map.bound(&everywhere(), far);
    assert_eq!((bound.value.least, bound.value.most), (0.0, 0.0));
}

#[test]
fn a_change_of_a_region_reads_as_a_map_of_the_new_cells() {
    let mut map = map_of([-40, -40], [40, 40], |[i, j]| {
        (i * 100 + j * 3 + 20_000) as u16
    });
    let fresh = map_of([-40, -40], [40, 40], |[i, j]| {
        if (0..32).contains(&i) && (0..32).contains(&j) {
            0
        } else {
            (i * 100 + j * 3 + 20_000) as u16
        }
    });
    let (key, _) = columns_of_cell(IVec2::ZERO, LEVEL, REGION_EDGE);
    let changed = map.unpaint_region(key, REGION_EDGE);
    assert_eq!(changed, Some([[0, 0], [31, 31]]));
    assert_eq!(map.unpaint_region(key, REGION_EDGE), None);
    assert_eq!(map, fresh);
}

/// The golden map: a patch of cells around the origin, steep and gentle,
/// and a patch at the corner of the columns an `i32` holds.
fn golden_map() -> ValueMap {
    let wave = painted::wave;
    let mut map = map_of([-12, -12], [12, 12], wave);
    paint(
        &mut map,
        [268_435_452, -268_435_460],
        [268_435_459, -268_435_453],
        wave,
    );
    map
}

/// The rectangles the golden map is read within: every column an `i32`
/// holds, and a small one whose edges cut the patch at the origin.
fn golden_rectangles() -> [(&'static str, Within); 2] {
    [
        (
            "every column",
            Within::new([i64::from(i32::MIN); 2], [i64::from(i32::MAX) + 1; 2]),
        ),
        ("a small rectangle", Within::new([-21, -13], [30, 45])),
    ]
}

/// Returns the columns the golden map is read at, each with its label.
fn golden_columns() -> Vec<(&'static str, [i64; 2])> {
    vec![
        ("[0, 0]", [0, 0]),
        ("[-1, -1]", [-1, -1]),
        ("[32, 32]", [32, 32]),
        ("cell (0, 0)'s centre", [4, 4]),
        ("the column before cell (1, 1)'s corner", [7, 7]),
        ("cell (1, 1)'s corner", [8, 8]),
        ("a negative column", [-37, -61]),
        ("the small rectangle's least corner", [-21, -13]),
        ("the small rectangle's most corner", [29, 44]),
        ("past the small rectangle", [30, 44]),
        ("far out", [1_000_000, -3_000_000]),
        (
            "[2147483647, -2147483648]",
            [i64::from(i32::MAX), i64::from(i32::MIN)],
        ),
        (
            "near the i32 corner",
            [i64::from(i32::MAX) - 21, i64::from(i32::MIN) + 13],
        ),
    ]
}

/// Adds the golden map's entries at `column`, labelled `label`, within
/// `within`, named `rectangle`: its value, its gradient, its second
/// derivatives and its kept steps.
fn add_column(
    entries: &mut golden::Entries,
    map: &ValueMap,
    (rectangle, within): (&str, &Within),
    label: &str,
    column: [i64; 2],
) {
    let value = map.reading::<f64>(within, column);
    let jet = map.reading::<Jet2>(within, column);
    let hessian = map.reading::<HessianJet>(within, column);
    entries.numbers(format!("{rectangle}, at {label}"), [value]);
    entries.numbers(
        format!("{rectangle}, gradient at {label}"),
        [jet.value, jet.gradient[0], jet.gradient[1]],
    );
    entries.numbers(
        format!("{rectangle}, second derivatives at {label}"),
        [
            hessian.hessian[0][0],
            hessian.hessian[0][1],
            hessian.hessian[1][1],
        ],
    );
    entries.integers(
        format!("{rectangle}, kept at {label}"),
        [u64::from(fixed::steps(value, fixed::FIELD) as u32)],
    );
}

#[test]
fn the_golden_map_is_golden() {
    let map = golden_map();
    let mut entries = golden::Entries::default();
    for (rectangle, within) in &golden_rectangles() {
        for (label, column) in golden_columns() {
            add_column(&mut entries, &map, (rectangle, within), label, column);
        }
        for (label, least, most) in [
            ("a chunk at the origin", [0, 0], [31, 31]),
            ("a chunk below the origin", [-32, -32], [-1, -1]),
            ("2,048 × 2,048 columns", [-1024, -1024], [1023, 1023]),
            (
                "a chunk at the i32 limits",
                [i32::MAX - 31, i32::MIN],
                [i32::MAX, i32::MIN + 31],
            ),
            ("the plane", [i32::MIN; 2], [i32::MAX; 2]),
        ] {
            let bound = map.bound(within, ColumnBox { least, most });
            entries.numbers(
                format!("{rectangle}, bound over {label}"),
                [
                    bound.value.least,
                    bound.value.most,
                    bound.gradient[0].least,
                    bound.gradient[0].most,
                    bound.gradient[1].least,
                    bound.gradient[1].most,
                    bound.slope,
                    bound.hessian,
                    bound.third,
                ],
            );
        }
    }
    golden::fixture!("value_maps").check(&entries);
}

/// The Miri subset's: the golden map at two of its columns, within every
/// column.
#[test]
fn miri_the_golden_map_is_golden_at_two_columns() {
    let map = golden_map();
    let mut entries = golden::Entries::default();
    let [(rectangle, within), _] = golden_rectangles();
    for (label, column) in golden_columns() {
        if ["[-1, -1]", "[2147483647, -2147483648]"].contains(&label) {
            add_column(&mut entries, &map, (rectangle, &within), label, column);
        }
    }
    golden::fixture!("value_maps").check_some(&entries);
}

/// Returns the fixture's settings over the rectangle from (−60, −50) to
/// (70, 40), with a fill margin of 12, and their value map Calm painted
/// around the origin, past the rectangle's edge on one side.
fn painted_fixture() -> (TerrainSettings, ValueMaps) {
    let mut settings = common::settings();
    settings.rectangle = stacks::rectangle([-60, -50], [70, 40]);
    settings.fill_margin = 12.0;
    // Cells −9 to 4 along x, columns −72 to 39, and −7 to 3 along z.
    let regions = painted::regions(REGION_EDGE, [-9, -7], [4, 3], painted::wave);
    (settings, painted::maps(&[(painted::calm(), &regions)]))
}

#[test]
fn a_tile_reads_a_value_map_once_and_gives_each_cell_its_columns_bits() {
    let (settings, maps) = painted_fixture();
    let fields = NoiseFields::with_value_maps(&settings, &maps);
    // The noise field whose valley smoothing follows Calm.
    let follower = settings.noise_fields[3].key;
    let calm = painted::calm();
    for level in 0..=3u8 {
        let size = [9, 7];
        let origin = [-41, -30];
        let mut tile = fields.tile::<Jet2>(origin, level, size);
        for j in 0..size[1] {
            for i in 0..size[0] {
                let column = [
                    origin[0] + ((i as i32) << level),
                    origin[1] + ((j as i32) << level),
                ];
                let mut alone = fields.column::<Jet2>(column);
                for key in [calm, follower] {
                    let bits = |jet: Jet2| {
                        [jet.value, jet.gradient[0], jet.gradient[1]].map(f64::to_bits)
                    };
                    assert_eq!(
                        bits(tile.field(key, [i, j]).unwrap()),
                        bits(alone.field(key).unwrap()),
                        "{key} at {column:?}, level {level}"
                    );
                }
            }
        }
        assert_eq!(tile.evaluations(calm), 1, "level {level}");
    }
    // Read alone, it's the map's own reading.
    let map = maps.get(calm).unwrap();
    let within = Within::new([-60, -50], [70, 40]);
    for column in [[0, 0], [-59, -49], [69, 39], [-3, 17]] {
        let at = column.map(i64::from);
        let read: Jet2 = fields.column(column).field(calm).unwrap();
        assert_eq!(read, map.reading::<Jet2>(&within, at), "{column:?}");
    }
    // A column that asks for nothing following Calm doesn't read it.
    let mut column = fields.column::<Jet2>([0, 0]);
    column.field(settings.noise_fields[0].key);
    assert_eq!(column.evaluations(calm), 0);
}

#[test]
fn a_disabled_value_map_and_one_whose_cells_arent_given_read_0() {
    let (mut settings, maps) = painted_fixture();
    let calm = painted::calm();
    let given = NoiseFields::with_value_maps(&settings, &maps);
    let painted: f64 = given.column([4, 4]).field(calm).unwrap();
    assert!(painted > 0.0);
    let none = NoiseFields::new(&settings);
    assert_eq!(none.column::<f64>([4, 4]).field(calm), Some(0.0));
    let map = settings
        .painted_maps
        .iter_mut()
        .find(|map| map.key == calm)
        .unwrap();
    map.enabled = false;
    let disabled = NoiseFields::with_value_maps(&settings, &maps);
    // A disabled map names nothing a column can read.
    assert_eq!(disabled.column::<f64>([4, 4]).field(calm), None);
}

#[test]
fn a_column_keeps_a_value_map_a_material_rule_follows_unblended_in_its_fixed_point() {
    let (settings, maps) = painted_fixture();
    let calm = painted::calm();
    let surface = Surface::with_value_maps(&settings, &maps);
    assert_eq!(surface.kept_value_maps(), [calm]);
    assert_eq!(kept_value_maps(&settings), [calm]);
    let place = surface.kept_inputs().len() - 1;
    let map = maps.get(calm).unwrap();
    let within = Within::new([-60, -50], [70, 40]);
    // Within the fill margin, at the rectangle's edge, as well as inside.
    for column in [[0, 0], [-60, -12], [-55, 3], [5, -5], [69, 0]] {
        let values = surface.column(column).unwrap();
        let reading: f64 = map.reading(&within, column.map(i64::from));
        assert_eq!(values.fields[place], reading, "{column:?}");
        assert_eq!(
            values.kept_fields[place],
            fixed::steps(reading, fixed::FIELD),
            "{column:?}"
        );
    }
    assert!(surface.column([-60, -12]).unwrap().fields[place] > 0.0);
    // The stack follows Calm too, so the surface changes where it's painted.
    let unpainted = Surface::new(&settings);
    assert_ne!(
        surface.column([0, 0]).unwrap().surface,
        unpainted.column([0, 0]).unwrap().surface
    );
    // Columns 65 and on read cells from 6 on along x, all unpainted.
    assert_eq!(
        surface.column([65, -40]).unwrap(),
        unpainted.column([65, -40]).unwrap()
    );
}

#[test]
fn a_tile_keeps_the_bits_each_column_alone_keeps_with_a_value_map() {
    let (settings, maps) = painted_fixture();
    let surface = Surface::with_value_maps(&settings, &maps);
    for level in 0..=2u8 {
        let mut tile = surface.empty_tile(level, [-64, -32]);
        surface.work_out_tile(&mut tile);
        for j in 0..34 {
            for i in 0..34 {
                let [x, z] = tile.cell_column([i, j]);
                let Some(values) = surface.column([x as i32, z as i32]) else {
                    continue;
                };
                assert_eq!(tile.column([i, j]), &values.kept, "{x}, {z}");
                assert_eq!(tile.field_values([i, j]), values.kept_fields, "{x}, {z}");
            }
        }
    }
}

#[test]
fn a_kept_bound_holds_each_kept_value_maps_value_over_a_box() {
    let (settings, maps) = painted_fixture();
    let surface = Surface::with_value_maps(&settings, &maps);
    let place = surface.kept_inputs().len() - 1;
    let mut numbers = Numbers(4_646);
    for _ in 0..40 {
        let least = [
            numbers.below(150) as i32 - 80,
            numbers.below(120) as i32 - 70,
        ];
        let size = [1 + numbers.below(60) as i32, 1 + numbers.below(60) as i32];
        let columns = ColumnBox {
            least,
            most: [least[0] + size[0] - 1, least[1] + size[1] - 1],
        };
        let Some(bound) = surface.kept_bound(columns) else {
            continue;
        };
        for z in columns.least[1]..=columns.most[1] {
            for x in columns.least[0]..=columns.most[0] {
                if let Some(values) = surface.column([x, z]) {
                    let kept = fixed::value(values.kept_fields[place], fixed::FIELD);
                    assert!(bound.fields[place].contains(kept), "{x}, {z}: {bound:?}");
                }
            }
        }
    }
}

#[test]
fn a_value_maps_spread_lies_over_0_to_1_on_a_noise_fields_grid() {
    let within = Within::new([-300, -200], [500, 100]);
    let samples = 256 * 256;
    let unpainted = bvw_terrain_core::value_map::spread(&ValueMap::new(), &within);
    assert_eq!((unpainted.range.least, unpainted.range.most), (0.0, 1.0));
    assert_eq!(unpainted.bins[0], samples);
    assert_eq!(unpainted.marks, [0.0, 0.0]);

    // Painted three quarters full past the whole rectangle: only the
    // columns within 12 of its edge, whose B-spline reaches the cells past
    // it, which count 0, read less.
    let full = map_of([-60, -40], [70, 30], |_| 49_151);
    let spread = bvw_terrain_core::value_map::spread(&full, &within);
    let value = 49_151.0 / 65_535.0;
    assert_eq!(spread.count, samples);
    assert!(spread.bins[35] > samples * 9 / 10, "{:?}", spread.bins);
    assert_eq!(spread.bins[36..], [0; 12]);
    assert_eq!(spread.marks[1], value);

    // Half of it painted: the samples split between the two.
    let half = map_of([-60, -40], [5, 30], |_| u16::MAX);
    let spread = bvw_terrain_core::value_map::spread(&half, &within);
    let (low, high) = (spread.bins[0], spread.bins[47]);
    assert!(low > samples / 3 && high > samples / 3, "{low}, {high}");
    assert_eq!(spread.marks, [0.0, 1.0]);
}

/// Prints how long one bound over a box takes, over a map painted 512 ×
/// 512 cells wide, for boxes from a chunk column at level 0 to one at
/// level 10. Run it in a release build with `--ignored --nocapture`.
#[test]
#[ignore = "a timing to read, not a check"]
fn time_one_bound_over_a_box() {
    let map = map_of([-256, -256], [255, 255], painted::wave);
    let within = everywhere();
    for level in [0, 3, 5, 7, 10] {
        let size = 32i32 << level;
        let runs = 20_000;
        let start = std::time::Instant::now();
        let mut sum = 0.0;
        for run in 0..runs {
            let least = [(run * 37) % 4_096 - 2_048, (run * 91) % 4_096 - 2_048];
            let columns = ColumnBox {
                least,
                most: [least[0] + size - 1, least[1] + size - 1],
            };
            sum += map.bound(&within, columns).slope;
        }
        let elapsed = start.elapsed();
        println!(
            "one bound over {size} × {size} columns takes {:.3} µs ({sum})",
            elapsed.as_secs_f64() * 1e6 / f64::from(runs)
        );
    }
}
