//! The basis every noise field sums octaves of.

#![cfg(feature = "precompute")]

mod golden;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use bvw_terrain_core::noise::{HessianJet, basis};
use bvw_terrain_core::{Jet2, Seed};
use golden::{Entries, fixture};

/// The gradients a corner can take.
const TABLE: [[f64; 2]; 8] = [
    [1.0, 1.0],
    [-1.0, 1.0],
    [1.0, -1.0],
    [-1.0, -1.0],
    [1.0, 0.0],
    [-1.0, 0.0],
    [0.0, 1.0],
    [0.0, -1.0],
];

const SEED: Seed = Seed(0x005e_ed0f_ba5e);

/// The quintic fade.
fn fade(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[test]
fn no_value_lies_outside_plus_or_minus_one_over_many_cells() {
    let steps = 16;
    let mut reached = 0;
    for cell in 0..4096i64 {
        let (i, j) = (cell % 64 - 32, cell / 64 - 32);
        for a in 0..=steps {
            for b in 0..=steps {
                let fraction = [a, b].map(|step| f64::from(step) / f64::from(steps));
                let position = [i as f64 + fraction[0], j as f64 + fraction[1]];
                let value: f64 = basis(SEED, position);
                assert!((-1.0..=1.0).contains(&value), "{value} at {position:?}");
                if value.abs() == 1.0 {
                    // Only the middle of a cell reaches the bound.
                    assert_eq!(fraction, [0.5, 0.5], "{value} at {position:?}");
                    reached += 1;
                }
            }
        }
    }
    // About one cell in 2,048 reaches it, all four of its corners' gradients
    // diagonal and pointing at its middle, or all away from it.
    assert!((1..=8).contains(&reached), "{reached} cells reach ±1");
}

#[test]
fn a_cell_reaches_the_bound_where_its_corners_all_point_at_its_middle() {
    for cell in 0..20_000i64 {
        let (i, j) = (cell % 200 - 100, cell / 200 - 100);
        let corner = |di: i64, dj: i64| {
            let jet: Jet2 = basis(SEED, [(i + di) as f64, (j + dj) as f64]);
            jet.gradient
        };
        // Each corner's gradient dotted with the way to the middle.
        let towards = [
            corner(0, 0)[0] + corner(0, 0)[1],
            -corner(1, 0)[0] + corner(1, 0)[1],
            corner(0, 1)[0] - corner(0, 1)[1],
            -corner(1, 1)[0] - corner(1, 1)[1],
        ];
        let middle: f64 = basis(SEED, [i as f64 + 0.5, j as f64 + 0.5]);
        let expected = match towards {
            [2.0, 2.0, 2.0, 2.0] => 1.0,
            [-2.0, -2.0, -2.0, -2.0] => -1.0,
            _ => {
                assert!(middle.abs() < 1.0, "{middle} in cell ({i}, {j})");
                continue;
            }
        };
        assert_eq!(middle, expected, "in cell ({i}, {j})");
    }
}

#[test]
fn every_corner_is_0_with_a_gradient_of_the_table_even_near_the_i32_limits() {
    let edges = [i64::from(i32::MIN), -1, 0, 1, i64::from(i32::MAX) - 1];
    for &i in &edges {
        for &j in &edges {
            for di in 0..2 {
                for dj in 0..2 {
                    let position = [(i + di) as f64, (j + dj) as f64];
                    let jet: HessianJet = basis(SEED, position);
                    assert_eq!(jet.value, 0.0, "at {position:?}");
                    assert!(TABLE.contains(&jet.gradient), "{jet:?} at {position:?}");
                }
            }
        }
    }
}

#[test]
fn along_a_cell_edge_the_fade_blends_the_corners_ramps() {
    for cell in 0..2000i64 {
        let (i, j) = (cell % 50 - 25, cell / 50 - 20);
        let gradient = |di: i64| {
            let jet: Jet2 = basis(SEED, [(i + di) as f64, j as f64]);
            jet.gradient
        };
        let (left, right) = (gradient(0), gradient(1));
        for step in 1..8 {
            let t = f64::from(step) / 8.0;
            let value: f64 = basis(SEED, [i as f64 + t, j as f64]);
            let expected = (1.0 - fade(t)) * left[0] * t + fade(t) * right[0] * (t - 1.0);
            assert!(
                (value - expected).abs() < 1e-15,
                "{value} against {expected} at {t} in cell ({i}, {j})"
            );
        }
    }
}

/// Returns `f`'s derivatives along x and along z at `p`, by central
/// differences.
fn central<T>(
    f: impl Fn([f64; 2]) -> T,
    p: [f64; 2],
    h: f64,
    part: impl Fn(T) -> f64,
) -> [f64; 2] {
    let at = |dx: f64, dz: f64| part(f([p[0] + dx, p[1] + dz]));
    [
        (at(h, 0.0) - at(-h, 0.0)) / (2.0 * h),
        (at(0.0, h) - at(0.0, -h)) / (2.0 * h),
    ]
}

#[test]
fn the_gradient_and_second_derivatives_match_central_differences() {
    let h = 1e-5;
    for sample in 0..3000u32 {
        let position = [
            f64::from(sample % 61) * 0.613 - 17.3,
            f64::from(sample / 61) * 0.377 - 9.1,
        ];
        let jet: HessianJet = basis(SEED, position);
        let value = central(|p| basis::<f64>(SEED, p), position, h, |v| v);
        let along_x = central(|p| basis::<Jet2>(SEED, p), position, h, |j| j.gradient[0]);
        let along_z = central(|p| basis::<Jet2>(SEED, p), position, h, |j| j.gradient[1]);
        let near = |a: f64, b: f64| (a - b).abs() < 1e-7 * (1.0 + b.abs());
        for axis in 0..2 {
            assert!(
                near(jet.gradient[axis], value[axis]),
                "{jet:?} against {value:?}"
            );
            assert!(
                near(jet.hessian[0][axis], along_x[axis]),
                "{jet:?} against {along_x:?}"
            );
            assert!(
                near(jet.hessian[1][axis], along_z[axis]),
                "{jet:?} against {along_z:?}"
            );
        }
        // The value and gradient keep their bits whatever's carried.
        let plain: f64 = basis(SEED, position);
        let first: Jet2 = basis(SEED, position);
        assert_eq!(plain.to_bits(), jet.value.to_bits());
        assert_eq!(first.value.to_bits(), jet.value.to_bits());
        assert_eq!(
            first.gradient.map(f64::to_bits),
            jet.gradient.map(f64::to_bits)
        );
    }
}

#[test]
fn the_steepest_gradient_and_largest_curvature_are_as_documented() {
    let (mut steepest, mut curvature) = (0.0f64, 0.0f64);
    for sample in 0..40_000u32 {
        let position = [
            f64::from(sample % 200) * 0.0517,
            f64::from(sample / 200) * 0.0517 + 3.0,
        ];
        let jet: HessianJet = basis(SEED, position);
        let [gx, gz] = jet.gradient;
        let length = (gx * gx + gz * gz).sqrt();
        let [[xx, xz], [_, zz]] = jet.hessian;
        let middle = (xx + zz) * 0.5;
        let spread = ((xx - zz) * (xx - zz) * 0.25 + xz * xz).sqrt();
        steepest = if length > steepest { length } else { steepest };
        let norm = middle.abs() + spread;
        curvature = if norm > curvature { norm } else { curvature };
    }
    assert!(steepest <= 2.75 + 1e-12, "{steepest}");
    assert!(curvature <= 12.56, "{curvature}");
    // The samples come near both.
    assert!(steepest > 2.4, "{steepest}");
    assert!(curvature > 10.0, "{curvature}");
}

/// The points within a lattice cell the basis is golden at, from its
/// corner.
const OFFSETS: [(&str, [f64; 2]); 5] = [
    ("corner", [0.0, 0.0]),
    ("half x", [0.5, 0.0]),
    ("half z", [0.0, 0.5]),
    ("middle", [0.5, 0.5]),
    ("off", [0.3125, 0.8125]),
];

/// The seeds the basis is golden with, by name.
const SEEDS: [(&str, Seed); 2] = [("seed 0", Seed(0)), ("seed", SEED)];

/// Adds the basis's entry with `seed` at `offset` past the lattice corner
/// `corner`.
fn add_basis(
    entries: &mut Entries,
    (name, seed): (&str, Seed),
    corner: [f64; 2],
    (label, offset): (&str, [f64; 2]),
) {
    let position = [corner[0] + offset[0], corner[1] + offset[1]];
    let jet: HessianJet = basis(seed, position);
    entries.numbers(
        format!("{name} {label} at {position:?}"),
        [
            jet.value,
            jet.gradient[0],
            jet.gradient[1],
            jet.hessian[0][0],
            jet.hessian[0][1],
            jet.hessian[1][1],
        ],
    );
}

#[test]
fn the_basis_is_golden() {
    let mut entries = Entries::default();
    let limits = [f64::from(i32::MIN), -1.0, 0.0, 1.0, f64::from(i32::MAX)];
    for seed in SEEDS {
        for &i in &limits {
            for &j in &limits {
                for offset in OFFSETS {
                    add_basis(&mut entries, seed, [i, j], offset);
                }
            }
        }
    }
    fixture!("noise_basis").check(&entries);
}

/// The Miri subset's: the basis at the origin, which is a lattice corner,
/// within a cell at negative coordinates, on a cell's edge, and near the
/// `i32` limits.
#[test]
fn miri_the_basis_is_golden_at_a_few_positions() {
    let mut entries = Entries::default();
    let limits = [f64::from(i32::MAX), f64::from(i32::MIN)];
    for seed in SEEDS {
        add_basis(&mut entries, seed, [0.0, 0.0], OFFSETS[0]);
        add_basis(&mut entries, seed, [-1.0, -1.0], OFFSETS[4]);
        add_basis(&mut entries, seed, [1.0, -1.0], OFFSETS[1]);
        add_basis(&mut entries, seed, limits, OFFSETS[3]);
    }
    fixture!("noise_basis").check_some(&entries);
}
