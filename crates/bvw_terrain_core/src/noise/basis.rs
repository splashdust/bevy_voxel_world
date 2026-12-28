//! Two-dimensional gradient noise
//!
//! This module evaluates Perlin-style gradient noise on an integer lattice.
//! The [`hash`] of each corner c picks a gradient g꜀ from [`GRADIENTS`]. At a
//! position p with fractions (fx, fz) in a cell, the quintic fade S(t) = 6t⁵
//! − 15t⁴ + 10t³ blends the corner ramps g꜀ · (p − c) along each axis.
//!
//! ```text
//! x₀ = r₀₀ + S(fx)·(r₁₀ − r₀₀)
//! x₁ = r₀₁ + S(fx)·(r₁₁ − r₀₁)
//! n  = x₀ + S(fz)·(x₁ − x₀)
//! ```
//!
//! The fade's first and second derivatives are 0 at both ends of a cell, so
//! the basis is C² across cells, and 0 at every corner, where its gradient
//! is the corner's.
//!
//! # The bound
//!
//! Every gradient of the table lies in the square [−1, 1]², so each ramp is
//! at most the corner's distance from p along x plus its distance along z:
//! |g꜀ · (p − c)| ≤ |px − cx| + |pz − cz|. The fade's weights are positive
//! and sum to 1 along each axis, so
//!
//! ```text
//! |n| ≤ h(fx) + h(fz),  h(t) = (1 − S(t))·t + S(t)·(1 − t)
//! ```
//!
//! and h(t) − ½ = (t − ½)·(1 − 2S(t)), which is below 0 everywhere but at
//! t = ½, since S(t) < ½ just where t < ½. So |n| ≤ ½ + ½ = 1, a gradient
//! scale of 1 makes the bound exactly ±1, and it's reached only at the
//! middle of a cell whose four corners all take a diagonal gradient that
//! points at the middle (n = 1) or all away from it (n = −1): one cell in
//! 2,048. Near such a middle the value comes as close to ±1 as the distance
//! from it allows, quadratically. The value is clamped to ±1, so that
//! rounding near such a middle can't pass it by an ulp.
//!
//! # Its steepest gradient and its curvature
//!
//! [`STEEPEST`], [`CURVATURE`] and [`TURNING`] bound the gradient length,
//! the Hessian norm and the norm of the third derivatives in lattice units.
//! These norms are convex in the corner gradients. It therefore suffices
//! to bound cells with diagonal gradients. The `proof` module checks the
//! bounds by interval arithmetic with outward rounding.
//!
//! [`hash`]: fn@crate::hash

use super::taylor::{Taylor, index};
use crate::hash::{Seed, hash};

#[cfg(test)]
mod proof;

/// The gradients a corner can take, in the order its hash picks them by
/// its top three bits: the square's corners, then its edges' middles.
pub(crate) const GRADIENTS: [[f64; 2]; 8] = [
    [1.0, 1.0],
    [-1.0, 1.0],
    [1.0, -1.0],
    [-1.0, -1.0],
    [1.0, 0.0],
    [-1.0, 0.0],
    [0.0, 1.0],
    [0.0, -1.0],
];

/// The most the basis's gradient can be in length, in lattice units.
pub(crate) const STEEPEST: f64 = 2.76;

/// The most the basis's Hessian can be in norm, in lattice units.
pub(crate) const CURVATURE: f64 = 12.7;

/// The most the basis's third derivatives can be in norm, in lattice
/// units.
pub(crate) const TURNING: f64 = 128.0;

/// The gradients of a cell's four corners: (i, j), (i + 1, j), (i, j + 1)
/// and (i + 1, j + 1).
pub(crate) type Corners = [[f64; 2]; 4];

/// Returns the gradient of the lattice corner (i, j) under `seed`: the hash
/// of the seed, i and j picks it.
pub(crate) fn gradient(seed: Seed, i: i64, j: i64) -> [f64; 2] {
    GRADIENTS[(hash(hash(seed.0, i), j) >> 61) as usize]
}

/// Returns the gradients of the corners of cell (i, j) under `seed`.
pub(crate) fn corners(seed: Seed, i: i64, j: i64) -> Corners {
    let (i1, j1) = (i.wrapping_add(1), j.wrapping_add(1));
    [
        gradient(seed, i, j),
        gradient(seed, i1, j),
        gradient(seed, i, j1),
        gradient(seed, i1, j1),
    ]
}

/// Returns the fade's Taylor series along `axis` at `t`: S(t), S′(t),
/// S″(t)/2 and so on, as far as the order carried.
fn fade<const N: usize>(t: f64, axis: usize) -> Taylor<N> {
    // w = t(t − 1), so S′ = 30w², S″/2 = 30w(2t − 1), S‴/6 = 10(6w + 1),
    // S⁗/24 = 15(2t − 1) and S⁽⁵⁾/120 = 6.
    let w = t * (t - 1.0);
    let slope = 2.0 * t - 1.0;
    let series = [
        t * t * t * (t * (t * 6.0 - 15.0) + 10.0),
        30.0 * w * w,
        30.0 * w * slope,
        10.0 * (6.0 * w + 1.0),
        15.0 * slope,
        6.0,
    ];
    let mut terms = [0.0; N];
    for (power, coefficient) in series.into_iter().enumerate() {
        let power = power as u8;
        let term = match axis {
            0 => index(power, 0),
            _ => index(0, power),
        };
        if term < N {
            terms[term] = coefficient;
        }
    }
    Taylor(terms)
}

/// Returns the basis's Taylor series in a cell whose corners' gradients are
/// `corners`, at the fraction `(fx, fz)` within it, over offsets in lattice
/// units.
pub(crate) fn in_cell<const N: usize>(corners: &Corners, fx: f64, fz: f64) -> Taylor<N> {
    let x = Taylor::<N>::variable(fx, 0);
    let z = Taylor::<N>::variable(fz, 1);
    let (x1, z1) = (x - 1.0, z - 1.0);
    let ramp = |g: [f64; 2], x: Taylor<N>, z: Taylor<N>| x * g[0] + z * g[1];
    let r00 = ramp(corners[0], x, z);
    let r10 = ramp(corners[1], x1, z);
    let r01 = ramp(corners[2], x, z1);
    let r11 = ramp(corners[3], x1, z1);
    let (sx, sz) = (fade::<N>(fx, 0), fade::<N>(fz, 1));
    let x0 = r00 + sx * (r10 - r00);
    let x1 = r01 + sx * (r11 - r01);
    let n = x0 + sz * (x1 - x0);
    let value = n.0[0];
    match value {
        _ if value > 1.0 => n.with_value(1.0),
        _ if value < -1.0 => n.with_value(-1.0),
        _ => n,
    }
}

/// Splits `u` into its cell, the floor of it, and its fraction within the
/// cell, which subtracting the floor gives exactly.
pub(crate) fn cell(u: f64) -> (i64, f64) {
    let floor = u.floor();
    (floor as i64, u - floor)
}

/// Returns the basis under `seed` at the position `(u, w)` in lattice
/// units, as a Taylor series over offsets in lattice units.
pub(crate) fn at<const N: usize>(seed: Seed, u: f64, w: f64) -> Taylor<N> {
    let ((i, fx), (j, fz)) = (cell(u), cell(w));
    in_cell(&corners(seed, i, j), fx, fz)
}

/// Returns the basis's series `lattice`, worked out at a position in
/// lattice units, as a series over a column's position, where `du` and `dw`
/// are the lattice coordinates' offsets from that position as series over
/// the column's: each with its value 0.
pub(crate) fn compose<const N: usize>(
    lattice: &Taylor<N>,
    du: Taylor<N>,
    dw: Taylor<N>,
) -> Taylor<N> {
    let value = lattice.0[0];
    if N == 1 {
        return Taylor::from_terms(&[value]);
    }
    let mut out = (du * lattice.0[1] + dw * lattice.0[2]).with_value(value);
    let order = Taylor::<N>::ORDER;
    if order < 2 {
        return out;
    }
    // The powers of du and dw, from the first.
    let mut powers_u = [du; 5];
    let mut powers_w = [dw; 5];
    for power in 2..=order as usize {
        powers_u[power - 1] = powers_u[power - 2] * du;
        powers_w[power - 1] = powers_w[power - 2] * dw;
    }
    for degree in 2..=order {
        let mut sum: Option<Taylor<N>> = None;
        for b in 0..=degree {
            let a = degree - b;
            let coefficient = lattice.0[index(a, b)];
            let term = match (a, b) {
                (_, 0) => powers_u[a as usize - 1] * coefficient,
                (0, _) => powers_w[b as usize - 1] * coefficient,
                _ => powers_u[a as usize - 1] * powers_w[b as usize - 1] * coefficient,
            };
            sum = Some(match sum {
                None => term,
                Some(sum) => sum + term,
            });
        }
        if let Some(sum) = sum {
            out.add_from_degree(degree, &sum);
        }
    }
    out
}
