//! What the surface's inputs give over the terrain rectangle: the grid
//! spreads sample on, spreads, pictures and a noise field's warp fold.

#![cfg(feature = "precompute")]

mod common;
mod golden;
mod noise;
mod stacks;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use bvw_terrain_core::Bound;
use bvw_terrain_core::Jet2;
use bvw_terrain_core::Setting;
use bvw_terrain_core::TerrainSeed;
use bvw_terrain_core::hash;
use bvw_terrain_core::noise::NoiseFields;
use bvw_terrain_core::settings::{Blend, StackEntryKind, Style, TerrainSettings};
use bvw_terrain_core::spread::{GRID_EDGE, Grid, SPREAD_BINS, Spread};
use bvw_terrain_core::surface::{Picture, Sampled, Surface};

use noise::{field, key, over};
use stacks::{layer, over_surface_below, plain};

/// Returns settings with two fields, the second warped by a strength that
/// follows the first, and a stack that follows both and the surface below,
/// over the rectangle from `from` to `to`, with a fill margin of 24.
fn settings(from: [i64; 2], to: [i64; 2]) -> TerrainSettings {
    let mut hills = field(1, 3, Style::Fbm);
    hills.feature_size = 90.0;
    let mut ridges = field(2, 5, Style::Ridged);
    ridges.feature_size = 140.0;
    ridges.warp_strength = over(hills.key, &[(-1.0, 10.0), (1.0, 50.0)]);
    ridges.warp_size = 60.0;
    ridges.warp_octaves = 2;
    let stack = vec![
        layer(
            11,
            Blend::Add,
            over(hills.key, &[(-1.0, -20.0), (1.0, 30.0)]),
            1.0.into(),
            0.0.into(),
        ),
        layer(
            12,
            Blend::Max,
            over(ridges.key, &[(-1.0, 0.0), (1.0, 60.0)]),
            0.8.into(),
            5.0.into(),
        ),
        layer(
            13,
            Blend::Add,
            over_surface_below(&[(0.0, 0.0), (40.0, 12.0)], false),
            1.0.into(),
            0.0.into(),
        ),
    ];
    let mut settings = plain(4.0, stack, from, to);
    settings.noise_fields = vec![hills, ridges];
    settings.fill_margin = 24.0;
    settings
}

#[test]
fn a_rectangle_256_or_more_wide_has_256_cells_a_side_each_sampled_within_it() {
    let grid = Grid::new([-1000, 300], [1001, 557]);
    assert_eq!(grid.cells(), [GRID_EDGE, GRID_EDGE]);
    // 2,001 columns along x: cell i covers ⌊2001·i/256⌋ to ⌊2001·(i + 1)/256⌋,
    // and 257 along z: cell 255 covers its last 2.
    for j in 0..GRID_EDGE {
        for i in 0..GRID_EDGE {
            let [x, z] = grid.sample([i, j]);
            let x0 = -1000 + 2001 * i64::from(i) / 256;
            let x1 = -1000 + 2001 * (i64::from(i) + 1) / 256;
            let z0 = 300 + 257 * i64::from(j) / 256;
            let z1 = 300 + 257 * (i64::from(j) + 1) / 256;
            assert!((x0..x1).contains(&x), "cell {i} samples {x} in {x0}..{x1}");
            assert!((z0..z1).contains(&z), "cell {j} samples {z} in {z0}..{z1}");
        }
    }
    assert_eq!(grid.sample([255, 255])[1], 300 + 255 + 1);
    // The samples move within their cells: not every one at a cell's start.
    let starts = (0..GRID_EDGE)
        .filter(|i| grid.sample([*i, 0])[0] == -1000 + 2001 * i64::from(*i) / 256)
        .count();
    assert!(
        starts < 200,
        "{starts} of 256 samples are at their cell's start"
    );
}

#[test]
fn a_side_narrower_than_256_columns_has_a_cell_for_each_column() {
    let grid = Grid::new([10, -40], [110, 1000]);
    assert_eq!(grid.cells(), [100, GRID_EDGE]);
    for i in 0..100 {
        assert_eq!(grid.sample([i, 7])[0], 10 + i64::from(i));
    }
    let samples: Vec<_> = grid.samples().collect();
    assert_eq!(samples.len(), 100 * 256);
    // Row by row along x.
    assert_eq!(samples[1][0], 11);
    assert_eq!(samples[100], grid.sample([0, 1]));
}

#[test]
fn the_samples_stay_where_they_are_whatever_the_terrain_seed() {
    let mut settings = settings([-600, -600], [600, 600]);
    let first: Vec<_> = Surface::new(&settings).grid().samples().collect();
    settings.seed = TerrainSeed(settings.seed.0 ^ 0xdead_beef);
    settings.noise_fields[0].seed += 1;
    let second: Vec<_> = Surface::new(&settings).grid().samples().collect();
    assert_eq!(first, second);
    assert_eq!(
        first,
        Grid::new([-600, -600], [600, 600])
            .samples()
            .collect::<Vec<_>>()
    );
}

#[test]
fn a_spreads_bins_cover_their_lower_end_and_the_last_both() {
    let range = Bound {
        least: 0.0,
        most: 48.0,
    };
    let spread = Spread::of(range, vec![0.0, 0.5, 1.0, 4.999_999, 5.0, 47.5, 48.0]);
    let mut bins = [0; SPREAD_BINS];
    bins[0] = 2;
    bins[1] = 1;
    bins[4] = 1;
    bins[5] = 1;
    bins[47] = 2;
    assert_eq!(spread.bins, bins);
    assert_eq!(spread.count, 7);
    assert_eq!(spread.range, range);
    for bin in 0..SPREAD_BINS {
        assert_eq!(Spread::bin(range, bin as f64), bin.min(47));
    }
    // Over −1..1, each bin's start, worked out as the bins are, lands in it.
    let range = Bound {
        least: -1.0,
        most: 1.0,
    };
    for bin in 0..SPREAD_BINS {
        let start = -1.0 + 2.0 * bin as f64 / 48.0;
        assert_eq!(Spread::bin(range, start), bin);
        assert_eq!(Spread::bin(range, start - 1e-12), bin.saturating_sub(1));
    }
    // A range of one value puts everything in the last bin.
    let one = Spread::of(Bound::exactly(3.0), vec![3.0, 3.0]);
    assert_eq!(one.bins[47], 2);
    let none = Spread::of(range, Vec::new());
    assert_eq!((none.count, none.bins), (0, [0; SPREAD_BINS]));
    assert!(none.marks.iter().all(|mark| mark.is_nan()));
}

#[test]
fn a_spreads_marks_are_the_samples_at_the_2_and_98_percent_ranks() {
    let range = Bound {
        least: 0.0,
        most: 1000.0,
    };
    // 100 samples: ranks 2 and 98.
    let samples: Vec<f64> = (1..=100).rev().map(f64::from).collect();
    assert_eq!(Spread::of(range, samples).marks, [2.0, 98.0]);
    // 101 samples: ⌈2.02⌉ = 3 and ⌈98.98⌉ = 99.
    let samples: Vec<f64> = (1..=101).map(f64::from).collect();
    assert_eq!(Spread::of(range, samples).marks, [3.0, 99.0]);
    // One sample is both marks.
    assert_eq!(Spread::of(range, vec![7.0]).marks, [7.0, 7.0]);
}

/// Checks that `spread` holds `count` samples, all within its range.
fn check(spread: &Spread, count: u32) {
    assert_eq!(spread.count, count);
    assert_eq!(spread.bins.iter().sum::<u32>(), count);
    let [low, high] = spread.marks;
    assert!(spread.range.least <= low && low <= high && high <= spread.range.most);
}

#[test]
fn each_inputs_spread_lies_over_its_range() {
    let settings = settings([-700, -300], [900, 1100]);
    let surface = Surface::new(&settings);
    let n = GRID_EDGE * GRID_EDGE;
    for key in [key(1), key(2)] {
        let spread = surface.spread(&Sampled::NoiseField(key)).expect("a field");
        assert_eq!(
            spread.range,
            Bound {
                least: -1.0,
                most: 1.0
            }
        );
        check(&spread, n);
        // The values cluster well inside the bound.
        assert!(
            spread.marks[0] > -0.9 && spread.marks[1] < 0.9,
            "{:?}",
            spread.marks
        );
    }
    let slope = surface.spread(&Sampled::Slope).expect("the slope");
    assert_eq!(
        slope.range,
        Bound {
            least: 0.0,
            most: 90.0
        }
    );
    check(&slope, n);

    let height = surface
        .spread(&Sampled::SurfaceHeight)
        .expect("the surface");
    // The range is what the samples hold, rounded outward, well within the
    // surface's bounds over the rectangle.
    let (lowest, highest) = surface
        .grid()
        .samples()
        .map(|[x, z]| {
            surface
                .column([x as i32, z as i32])
                .expect("within")
                .kept
                .surface()
        })
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), value| {
            (
                if value < low { value } else { low },
                if value > high { value } else { high },
            )
        });
    assert_eq!(
        height.range,
        Bound {
            least: lowest.floor(),
            most: highest.ceil()
        }
    );
    let bound = surface
        .bound(bvw_terrain_core::noise::ColumnBox {
            least: [-700, -300],
            most: [899, 1099],
        })
        .expect("within")
        .kept_surface;
    assert!(bound.least < height.range.least && height.range.most < bound.most);
    check(&height, n);

    for entry in [key(11), key(12), key(13)] {
        for sampled in [Sampled::SurfaceBelow(entry), Sampled::SurfaceAfter(entry)] {
            let spread = surface.spread(&sampled).expect("an entry");
            check(&spread, n);
        }
    }
    // Below the bottom entry lies the base height alone, and a range of one
    // value is widened by a voxel each side.
    let base = surface
        .spread(&Sampled::SurfaceBelow(key(11)))
        .expect("an entry");
    assert_eq!(
        base.range,
        Bound {
            least: 3.0,
            most: 5.0
        }
    );
    assert_eq!(base.marks, [4.0, 4.0]);
    // What lies below an entry is what lies after the one beneath it.
    assert_eq!(
        surface.spread(&Sampled::SurfaceBelow(key(13))),
        surface.spread(&Sampled::SurfaceAfter(key(12)))
    );
    // Nothing of that key.
    for sampled in [
        Sampled::NoiseField(key(99)),
        Sampled::SurfaceBelow(key(99)),
        Sampled::SurfaceAfter(key(1)),
    ] {
        assert_eq!(surface.spread(&sampled), None);
        assert_eq!(surface.picture(&sampled, [4, 4]), None);
    }
}

#[test]
fn a_spread_samples_one_column_for_each_column_of_a_narrow_rectangle() {
    let settings = settings([0, 0], [40, 30]);
    let spread = Surface::new(&settings)
        .spread(&Sampled::NoiseField(key(1)))
        .expect("a field");
    assert_eq!(spread.count, 40 * 30);
}

#[test]
fn the_surface_after_a_disabled_entry_or_an_erosion_step_is_the_surface_below_it() {
    let mut settings = settings([-200, -200], [200, 200]);
    settings.stack[1].enabled = false;
    let mut erosion = common::settings()
        .stack
        .into_iter()
        .find(|entry| matches!(entry.kind, StackEntryKind::ErosionStep(_)))
        .expect("the fixture has an erosion step");
    erosion.key = key(20);
    settings.stack.insert(2, erosion);
    let surface = Surface::new(&settings);
    for column in Grid::new([-200, -200], [200, 200]).samples().step_by(97) {
        let below = |entry| surface.sample(&Sampled::SurfaceBelow(entry), column);
        let after = |entry| surface.sample(&Sampled::SurfaceAfter(entry), column);
        assert_eq!(after(key(12)), below(key(12)));
        assert_eq!(after(key(20)), below(key(20)));
        assert_eq!(after(key(20)), after(key(11)));
    }
}

/// Returns `settings` with the stack's entries above `entry` taken away,
/// and no fill margin.
fn up_to(settings: &TerrainSettings, entry: uuid::Uuid) -> TerrainSettings {
    let mut cut = settings.clone();
    let at = cut
        .stack
        .iter()
        .position(|e| e.key == entry)
        .expect("an entry");
    cut.stack.truncate(at + 1);
    cut.fill_margin = 0.0;
    cut
}

#[test]
fn every_pixel_has_the_bits_of_its_column_worked_out_alone() {
    let settings = settings([-1500, -900], [1700, 1500]);
    let surface = Surface::new(&settings);
    let size = [64, 48];
    let fields = NoiseFields::new(&settings);
    for key in [key(1), key(2)] {
        let picture = surface
            .picture(&Sampled::NoiseField(key), size)
            .expect("a field");
        assert_eq!(
            picture.range,
            Bound {
                least: -1.0,
                most: 1.0
            }
        );
        assert_eq!(picture.values.len(), 64 * 48);
        for y in 0..48 {
            for x in 0..64 {
                let column = surface.picture_column(size, [x, y]).map(|c| c as i32);
                let alone: Jet2 = fields.column(column).field(key).expect("a field");
                let value = picture.values[y as usize * 64 + x as usize];
                assert_eq!(value.to_bits(), alone.value.to_bits());
            }
        }
    }
    for entry in [key(11), key(12), key(13)] {
        let sampled = Sampled::SurfaceAfter(entry);
        let picture = surface.picture(&sampled, size).expect("an entry");
        assert_eq!(Some(picture.range), surface.range(&sampled));
        let alone = Surface::new(&up_to(&settings, entry));
        for y in 0..48 {
            for x in 0..64 {
                let column = surface.picture_column(size, [x, y]).map(|c| c as i32);
                let expected = alone.column(column).expect("within").surface.value;
                let value = picture.values[y as usize * 64 + x as usize];
                assert_eq!(value.to_bits(), expected.to_bits());
            }
        }
    }
}

#[test]
fn a_pixel_shows_the_column_that_holds_its_centre() {
    // 10 columns over 4 pixels: centres at 1.25, 3.75, 6.25 and 8.75.
    let columns: Vec<_> = (0..4)
        .map(|x| Picture::column([100, -5], [110, 5], [4, 1], [x, 0]))
        .collect();
    assert_eq!(columns, [[101, 0], [103, 0], [106, 0], [108, 0]]);
    // More pixels than columns: neighbours share a column.
    let columns: Vec<_> = (0..4)
        .map(|y| Picture::column([0, 0], [1, 2], [1, 4], [0, y])[1])
        .collect();
    assert_eq!(columns, [0, 0, 1, 1]);
}

#[test]
fn a_warps_fold_bounds_its_strength_times_each_axiss_steepness() {
    let settings = settings([-5000, -5000], [5000, 5000]);
    let surface = Surface::new(&settings);
    assert_eq!(surface.warp_fold(key(1)), None, "the hills have no warp");
    assert_eq!(surface.warp_fold(key(99)), None);
    let fold = surface.warp_fold(key(2)).expect("the ridges are warped");
    let fields = NoiseFields::new(&settings);
    let strength = &settings.noise_fields[1].warp_strength;
    let mut largest: f64 = 0.0;
    for index in 0..20_000u64 {
        let pick = hash(0x5eed, index);
        let column = [
            (pick % 10_000) as i32 - 5000,
            ((pick >> 32) % 10_000) as i32 - 5000,
        ];
        let mut at = fields.column::<Jet2>(column);
        let hills = at.field(key(1)).expect("a field");
        let s: Jet2 = strength.value(&mut |_| hills);
        let moved = at.warp(key(2)).expect("a field");
        for displacement in moved {
            // The displacement is s·w, so ∇w = (∇(s·w) − w·∇s) / s.
            let w = displacement.value / s.value;
            let gradient = [0, 1].map(|axis| {
                (displacement.gradient[axis] - w * s.gradient[axis]) / s.value
            });
            let steepness =
                (gradient[0] * gradient[0] + gradient[1] * gradient[1]).sqrt();
            let folded = s.value.abs() * steepness;
            assert!(
                folded <= fold,
                "{folded} at {column:?} is past the fold {fold}"
            );
            if folded > largest {
                largest = folded;
            }
        }
    }
    // The bound is a bound, not a wild one.
    assert!(
        largest > fold / 4.0,
        "the largest found, {largest}, against {fold}"
    );
}

#[test]
fn a_warps_fold_is_its_strength_times_its_axes_slope_bound() {
    // A constant strength of 30 over one warp octave of 60: each axis's
    // slope is at most the basis's steepest, 2.76, over 60.
    let mut settings = settings([-5000, -5000], [5000, 5000]);
    settings.noise_fields[1].warp_strength = Setting::from(30.0);
    settings.noise_fields[1].warp_octaves = 1;
    let fold = Surface::new(&settings).warp_fold(key(2)).expect("warped");
    let expected = 30.0 * 2.76 / 60.0;
    assert!(
        (fold - expected).abs() < expected * 1e-6,
        "{fold} against {expected}"
    );
}

#[test]
fn the_fixtures_spreads_are_golden() {
    let settings = common::settings();
    let surface = Surface::new(&settings);
    let mut entries = golden::Entries::default();
    let mut add = |name: String, spread: Spread| {
        entries.numbers(
            format!("{name}: range and marks"),
            [
                spread.range.least,
                spread.range.most,
                spread.marks[0],
                spread.marks[1],
            ],
        );
        entries.integers(
            format!("{name}: count and bins"),
            std::iter::once(spread.count)
                .chain(spread.bins)
                .map(u64::from),
        );
    };
    for field in &settings.noise_fields {
        let spread = surface
            .spread(&Sampled::NoiseField(field.key))
            .expect("a field");
        add(format!("the noise field {}", field.name), spread);
    }
    add(
        "the surface height".into(),
        surface
            .spread(&Sampled::SurfaceHeight)
            .expect("the surface"),
    );
    add(
        "the slope".into(),
        surface.spread(&Sampled::Slope).expect("the slope"),
    );
    golden::fixture!("spreads").check(&entries);
}

#[test]
fn the_fixtures_surface_height_ranges_within_a_voxel_of_its_samples() {
    let settings = common::settings();
    let surface = Surface::new(&settings);
    let samples = surface
        .samples(&Sampled::SurfaceHeight)
        .expect("the surface");
    assert_eq!(samples.len(), GRID_EDGE as usize * GRID_EDGE as usize);
    let lowest = samples
        .iter()
        .copied()
        .fold(f64::INFINITY, |a, b| if b < a { b } else { a });
    let highest = samples
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, |a, b| if b > a { b } else { a });
    let range = surface.range(&Sampled::SurfaceHeight).expect("the surface");
    assert!(
        range.least <= lowest && lowest - range.least < 1.0,
        "{range:?} against {lowest}"
    );
    assert!(
        highest <= range.most && range.most - highest < 1.0,
        "{range:?} against {highest}"
    );
    assert_eq!(range.least.fract(), 0.0);
    assert_eq!(range.most.fract(), 0.0);
    // Its spread and its pictures are over the same range.
    assert_eq!(
        surface
            .spread(&Sampled::SurfaceHeight)
            .expect("the surface")
            .range,
        range
    );
    assert_eq!(
        surface
            .picture(&Sampled::SurfaceHeight, [4, 3])
            .expect("the surface")
            .range,
        range
    );
}
