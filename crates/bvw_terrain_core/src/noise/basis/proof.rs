//! Derivative bounds for gradient noise
//!
//! This module derives [`STEEPEST`], [`CURVATURE`] and [`TURNING`] in lattice
//! units. They bound the gradient length, the largest absolute eigenvalue of
//! the Hessian and the norm of the third derivative. For a symmetric
//! trilinear form T, the last norm is the maximum of `abs(T(u, u, u))` over
//! unit vectors u.
//!
//! - **The corners.** Within a cell the basis is a polynomial whose
//!   derivatives are linear in its corners' gradients, so each norm, at a
//!   given position, is convex in them. Every gradient of [`GRADIENTS`]
//!   lies in the square [−1, 1]², so each norm is largest where every
//!   corner takes one of the square's corners, the diagonal gradients: 256
//!   cells. Negating every corner's gradient negates the basis and leaves
//!   each norm as it is, so the 128 whose first corner takes (1, 1) or
//!   (−1, 1) cover the rest.
//! - **The boxes.** For each, the cell is split into boxes. Over a box with
//!   middle c and half a diagonal r, a norm is at most its value at c plus
//!   r times the most the next order's norm is over the box, since each
//!   order's change along a segment is bounded by the next order's norm:
//!   the Hessian's for the gradient, the third derivatives' for the Hessian,
//!   since a symmetric trilinear form's norm is the largest |T(u, u, u)|
//!   (Banach's theorem), and the fourth derivatives' for the third. A box
//!   whose bound isn't below the constant is split in four, down to boxes
//!   2⁻¹⁶ wide, and one still not below it fails the test. Each order's
//!   proof stands alone: none uses another's constant.
//! - **The norms.** At c, each norm comes from the derivatives there. The
//!   third derivatives' is bounded by the sizes of its first and third
//!   harmonics around the circle, (3/4)·√((a + c)² + (b + d)²) plus
//!   (1/4)·√((a − 3c)² + (3b − d)²), where T(u, u, u) is
//!   a·x³ + 3b·x²z + 3c·xz² + d·z³. Over a box, the next order's norm
//!   comes from the derivatives over the box, by interval arithmetic on the
//!   fade and the corners' ramps, and the fourth derivatives' norm is
//!   bounded by |q₀| + 4|q₁| + 6|q₂| + 4|q₃| + |q₄|.
//! - **Rounding.** Every operation on intervals widens its result outward
//!   by 2⁻⁵⁰ of its size and by 2⁻¹⁰⁰⁰, eight times the 2⁻⁵³ of its size by
//!   which an `f64` operation rounds, so even after the widening's own
//!   rounding no interval leaves out a value that exact arithmetic gives. So
//!   the proof never trusts its rounding to fall its way. Boxes are halved
//!   from the unit square, so their ends and middles are exact.
//!
//! The test of the formulas checks the derivatives worked out here against
//! the basis's own, at every gradient of the table.

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use super::{CURVATURE, Corners, GRADIENTS, STEEPEST, TURNING, in_cell};
use crate::noise::taylor::{Taylor, index};

/// 2⁻⁵⁰, by which every operation widens its result, relative to its size.
const WIDENING: f64 = f64::from_bits((1023 - 50) << 52);

/// 2⁻¹⁰⁰⁰, by which every operation widens its result as well, for results
/// near 0.
const TINY: f64 = f64::from_bits((1023 - 1000) << 52);

/// The narrowest a box is split to: 2⁻¹⁶ of a cell.
const DEEPEST: u32 = 16;

/// The reals from `least` to `most`.
#[derive(Clone, Copy, Debug)]
struct Interval {
    least: f64,
    most: f64,
}

impl Interval {
    fn exactly(number: f64) -> Self {
        Self {
            least: number,
            most: number,
        }
    }

    /// The interval from `least` to `most`, worked out in `f64`, widened
    /// past their rounding.
    fn widened(least: f64, most: f64) -> Self {
        Self {
            least: least - (least.abs() * WIDENING + TINY),
            most: most + (most.abs() * WIDENING + TINY),
        }
    }

    fn plus(self, other: Self) -> Self {
        Self::widened(self.least + other.least, self.most + other.most)
    }

    fn minus(self, other: Self) -> Self {
        Self::widened(self.least - other.most, self.most - other.least)
    }

    fn times(self, other: Self) -> Self {
        let products = [
            self.least * other.least,
            self.least * other.most,
            self.most * other.least,
            self.most * other.most,
        ];
        let mut least = products[0];
        let mut most = products[0];
        for product in products {
            if product < least {
                least = product;
            }
            if product > most {
                most = product;
            }
        }
        Self::widened(least, most)
    }

    fn scaled(self, constant: f64) -> Self {
        self.times(Self::exactly(constant))
    }

    fn shifted(self, constant: f64) -> Self {
        self.plus(Self::exactly(constant))
    }

    /// The most the interval's numbers can be in size.
    fn size(self) -> f64 {
        let (least, most) = (self.least.abs(), self.most.abs());
        if least > most { least } else { most }
    }

    /// The squares of the interval's numbers.
    fn squared(self) -> Self {
        let size = self.size();
        let least = match self.least > 0.0 || self.most < 0.0 {
            true => {
                let nearest = self.least.abs();
                let other = self.most.abs();
                let nearest = if nearest < other { nearest } else { other };
                nearest * nearest
            }
            false => 0.0,
        };
        Self::widened(least, size * size)
    }

    /// The square roots of the interval's numbers that are 0 or more.
    fn root(self) -> Self {
        let least = if self.least > 0.0 { self.least } else { 0.0 };
        let most = if self.most > 0.0 { self.most } else { 0.0 };
        Self::widened(least.sqrt(), most.sqrt())
    }

    /// The sizes of the interval's numbers, as an interval from 0.
    fn magnitude(self) -> Self {
        Self {
            least: 0.0,
            most: self.size(),
        }
    }
}

/// The derivatives of the basis: `[a][b]` is ∂ᵃ/∂xᵃ ∂ᵇ/∂zᵇ, for
/// a + b up to 4.
type Derivatives = [[Interval; 5]; 5];

/// Returns the fade's derivatives S, S′, S″, S‴ and S⁗ over `t`, with
/// w = t(t − 1): S′ = 30w², S″ = 60w(2t − 1), S‴ = 60(6w + 1) and
/// S⁗ = 720t − 360.
fn fade(t: Interval) -> [Interval; 5] {
    let w = t.times(t.shifted(-1.0));
    let slope = t.scaled(2.0).shifted(-1.0);
    let cube = t.times(t).times(t);
    [
        cube.times(t.times(t.scaled(6.0).shifted(-15.0)).shifted(10.0)),
        w.squared().scaled(30.0),
        w.times(slope).scaled(60.0),
        w.scaled(6.0).shifted(1.0).scaled(60.0),
        t.scaled(720.0).shifted(-360.0),
    ]
}

/// Returns the derivatives of the basis of a cell whose corners' gradients
/// are `corners` over the fractions `x` and `z` within it.
///
/// The basis is Σ Wᵢ(x)·Vⱼ(z)·rᵢⱼ over the corners (i, j), with W₁ = S,
/// W₀ = 1 − S, V likewise along z, and the ramp
/// rᵢⱼ = gx·(x − i) + gz·(z − j). The ramp is linear, so
/// ∂ᵃ∂ᵇ(W·V·r) = W⁽ᵃ⁾V⁽ᵇ⁾r + a·W⁽ᵃ⁻¹⁾V⁽ᵇ⁾·gx + b·W⁽ᵃ⁾V⁽ᵇ⁻¹⁾·gz.
fn derivatives(corners: &Corners, x: Interval, z: Interval) -> Derivatives {
    let weights = |t: Interval| {
        let s = fade(t);
        let zero = Interval::exactly(0.0);
        let mut from_0 = s.map(|s| zero.minus(s));
        from_0[0] = s[0].scaled(-1.0).shifted(1.0);
        [from_0, s]
    };
    let (along_x, along_z) = (weights(x), weights(z));
    let mut out = [[Interval::exactly(0.0); 5]; 5];
    for (corner, gradient) in corners.iter().enumerate() {
        let (i, j) = (corner & 1, corner >> 1);
        let (w, v) = (along_x[i], along_z[j]);
        let ramp = x
            .shifted(-(i as f64))
            .scaled(gradient[0])
            .plus(z.shifted(-(j as f64)).scaled(gradient[1]));
        for a in 0..5 {
            for b in 0..5 - a {
                let mut term = w[a].times(v[b]).times(ramp);
                if a > 0 {
                    term = term.plus(w[a - 1].times(v[b]).scaled(a as f64 * gradient[0]));
                }
                if b > 0 {
                    term = term.plus(w[a].times(v[b - 1]).scaled(b as f64 * gradient[1]));
                }
                out[a][b] = out[a][b].plus(term);
            }
        }
    }
    out
}

/// Returns a bound on the norm of the derivatives `d` of order `order`,
/// from 1 to 4, as the module's docs say.
fn norm(d: &Derivatives, order: usize) -> f64 {
    let bound = match order {
        1 => d[1][0].squared().plus(d[0][1].squared()).root(),
        2 => {
            let middle = d[2][0].plus(d[0][2]).scaled(0.5);
            let half = d[2][0].minus(d[0][2]).scaled(0.5);
            middle
                .magnitude()
                .plus(half.squared().plus(d[1][1].squared()).root())
        }
        3 => {
            let [a, b, c, e] = [d[3][0], d[2][1], d[1][2], d[0][3]];
            let first = a.plus(c).squared().plus(b.plus(e).squared()).root();
            let third = a
                .minus(c.scaled(3.0))
                .squared()
                .plus(b.scaled(3.0).minus(e).squared())
                .root();
            first.scaled(0.75).plus(third.scaled(0.25))
        }
        _ => {
            let q = [d[4][0], d[3][1], d[2][2], d[1][3], d[0][4]];
            let mut sum = Interval::exactly(0.0);
            for (q, binomial) in q.into_iter().zip([1.0, 4.0, 6.0, 4.0, 1.0]) {
                sum = sum.plus(q.magnitude().scaled(binomial));
            }
            sum
        }
    };
    bound.most
}

/// The cells whose corners take diagonal gradients, the first (1, 1) or
/// (−1, 1): with their negations, every cell of diagonal gradients.
fn diagonal_cells() -> impl Iterator<Item = Corners> {
    let diagonals = &GRADIENTS[..4];
    (0..128).map(move |cell: usize| {
        [
            diagonals[cell & 1],
            diagonals[(cell >> 1) & 3],
            diagonals[(cell >> 3) & 3],
            diagonals[cell >> 5],
        ]
    })
}

/// Proves that the norm of the basis's derivatives of order `order` is
/// below `constant` everywhere, returning how many boxes that took, or
/// the box that couldn't be proven below it.
fn prove(order: usize, constant: f64) -> Result<u64, String> {
    let mut boxes = 0;
    for corners in diagonal_cells() {
        // Each box: its least x and z, and how many times the cell was
        // halved for it.
        let mut stack = vec![(0.0, 0.0, 0)];
        while let Some((x, z, depth)) = stack.pop() {
            boxes += 1;
            let side = f64::from_bits((1023 - u64::from(depth)) << 52);
            let half = side * 0.5;
            let middle = derivatives(
                &corners,
                Interval::exactly(x + half),
                Interval::exactly(z + half),
            );
            let over = derivatives(
                &corners,
                Interval {
                    least: x,
                    most: x + side,
                },
                Interval {
                    least: z,
                    most: z + side,
                },
            );
            // Half the box's diagonal, half·√2, rounded outward.
            let reach = Interval::exactly(2.0).root().scaled(half);
            let bound = Interval::exactly(norm(&middle, order))
                .plus(Interval::exactly(norm(&over, order + 1)).times(reach));
            if bound.most < constant {
                continue;
            }
            if depth == DEEPEST {
                return Err(format!(
                    "order {order}: {} over the box {side} wide at ({x}, {z}) of {corners:?}",
                    bound.most
                ));
            }
            for (dx, dz) in [(0.0, 0.0), (half, 0.0), (0.0, half), (half, half)] {
                stack.push((x + dx, z + dz, depth + 1));
            }
        }
    }
    Ok(boxes)
}

#[test]
fn the_derivatives_here_are_the_basiss_own() {
    // Every gradient of the table at every corner, at positions with every
    // kind of fraction.
    let positions = [0.0, 0.125, 0.3, 0.5, 0.77, 0.999];
    let factorial = [1.0, 1.0, 2.0, 6.0, 24.0];
    for cell in 0..4096_usize {
        let corners: Corners =
            [0, 1, 2, 3].map(|corner| GRADIENTS[(cell >> (3 * corner)) & 7]);
        for (k, &x) in positions.iter().enumerate() {
            let z = positions[(k + cell) % positions.len()];
            let own: Taylor<15> = in_cell(&corners, x, z);
            let here = derivatives(&corners, Interval::exactly(x), Interval::exactly(z));
            for a in 0..5_u8 {
                for b in 0..5 - a {
                    let (a, b) = (usize::from(a), usize::from(b));
                    let expected =
                        own.0[index(a as u8, b as u8)] * factorial[a] * factorial[b];
                    let found = here[a][b];
                    let near = (found.least + found.most) * 0.5;
                    assert!(
                        (near - expected).abs() < 1e-9 && found.most - found.least < 1e-9,
                        "∂{a},{b} at ({x}, {z}) of {corners:?}: {found:?} against {expected}"
                    );
                }
            }
        }
    }
}

#[test]
fn the_basis_constants_are_proven_by_interval_arithmetic() {
    for (order, constant) in [(3, TURNING), (2, CURVATURE), (1, STEEPEST)] {
        match prove(order, constant) {
            Ok(boxes) => {
                println!("order {order} is below {constant}, over {boxes} boxes")
            }
            Err(problem) => panic!("{problem}"),
        }
    }
}
