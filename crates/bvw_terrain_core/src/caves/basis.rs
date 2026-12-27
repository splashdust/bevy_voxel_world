//! Three-dimensional gradient noise
//!
//! This module evaluates Perlin-style noise on a cubic lattice with a quintic
//! fade. In lattice coordinates `(u, v, w)`, the vertical axis is `v`. The
//! top four bits of the [`hash`] of the seed and corner coordinates `i, j, k`
//! select one of the 16 improved Perlin [`GRADIENTS`].
//!
//! For a position p with fractions (fu, fv, fw) in a cell, each corner c
//! supplies a ramp r꜀ = g꜀ · (p − c). The fade S(t) = 6t⁵ − 15t⁴ + 10t³
//! blends these ramps along u, then v, then w.
//!
//! ```text
//! u₀₀ = r₀₀₀ + S(fu)·(r₁₀₀ − r₀₀₀)    (and u₁₀, u₀₁, u₁₁ alike, by v and w)
//! v₀  = u₀₀ + S(fv)·(u₁₀ − u₀₀)       (and v₁ from u₀₁ and u₁₁)
//! n   = v₀ + S(fw)·(v₁ − v₀)
//! ```
//!
//! The basis is n times [`SCALE`], clamped to ±1. The fade's first and
//! second derivatives are 0 at both ends of a cell, so the basis is C²
//! across cells, and 0 at every corner.
//!
//! # The scale
//!
//! At a position p, n is linear in each corner's gradient, with weights
//! w꜀ = Sᵤ·Sᵥ·S_w, each S or 1 − S of its axis's fraction, which are
//! positive and sum to 1. Every gradient has two components of ±1 and one
//! of 0, so the most a corner's ramp can be is the sum of the two largest
//! of |p − c|'s components, T₂(p − c), which the gradient pointing along
//! those two axes toward p reaches. The corners' gradients are independent,
//! so the most n can be at p, over every choice of gradients, is
//!
//! ```text
//! F(p) = Σ꜀ w꜀·T₂(p − c)
//! ```
//!
//! and the least is −F(p), every gradient negated. F's largest value over a
//! cell is [`MAX`], M = 1.036 353 811 211 802 7, at (½, 0.355 257,
//! 0.481 492) and its images under the cube's 48 symmetries: n reaches it
//! where all eight corners take the gradients that point along their two
//! largest offsets toward p. A local search from every point of a grid
//! over the cell finds it, as `the_scale_is_the_most_the_blend_can_be`
//! does. So the basis is n·(1/M), whose bound is ±1, and it's clamped to
//! ±1 so that no rounding, near such a point, passes it by an ulp.
//!
//! # Its partial derivatives
//!
//! [`DERIVATIVE`] bounds each partial derivative of the basis, along any
//! lattice axis, per lattice unit: 3.8/M, about 3.667, which a cave
//! carver's warp fold reads. Along u, at p,
//!
//! ```text
//! ∂n/∂u = Σ꜀ g꜀ · v꜀,   v꜀ = Sᵥ·S_w·(±S′(fu)·(p − c) + Sᵤ·eᵤ)
//! ```
//!
//! with + where c lies on the cell's far side along u, eᵤ the unit vector
//! along u, and Sᵤ the corner's own weight along u. So the most |∂n/∂u| can
//! be at p is Σ꜀ T₂(|v꜀|), over every choice of gradients, as for the
//! value. That's largest at the middle of the cell, at 3.75. A test bounds
//! it over the cell by interval arithmetic that rounds outward, splitting
//! boxes until each one's bound is at most 3.8, the constant before the
//! scale: `the_partial_derivatives_are_proven_by_interval_arithmetic`. The
//! gradients are the same along every axis, so the bound along u is the
//! bound along v and w too, and the cell's reflections along each axis
//! only flip a derivative's sign, so the test bounds one eighth of it.
//!
//! [`hash`]: crate::hash()

use crate::hash::{Seed, hash};

#[cfg(test)]
mod proof;

/// Perlin's 16 improved-noise gradients, in the order the top four bits of
/// a corner's hash pick them: the 12 that point at a cube's edges' middles,
/// then 4 of them again.
pub const GRADIENTS: [[f64; 3]; 16] = [
    [1.0, 1.0, 0.0],
    [-1.0, 1.0, 0.0],
    [1.0, -1.0, 0.0],
    [-1.0, -1.0, 0.0],
    [1.0, 0.0, 1.0],
    [-1.0, 0.0, 1.0],
    [1.0, 0.0, -1.0],
    [-1.0, 0.0, -1.0],
    [0.0, 1.0, 1.0],
    [0.0, -1.0, 1.0],
    [0.0, 1.0, -1.0],
    [0.0, -1.0, -1.0],
    [1.0, 1.0, 0.0],
    [0.0, -1.0, 1.0],
    [-1.0, 1.0, 0.0],
    [0.0, -1.0, -1.0],
];

/// The most the blend can be before the scale, over every position and
/// every choice of gradients: M of the module's § The scale.
pub const MAX: f64 = 1.036_353_811_211_802_7;

/// What the blend is multiplied by, so that the basis's bound is ±1: 1/M.
pub const SCALE: f64 = 1.0 / MAX;

/// The most any partial derivative of the basis can be, along any lattice
/// axis, per lattice unit: 3.8/M. See the module's § Its partial
/// derivatives.
pub const DERIVATIVE: f64 = 3.8 / MAX;

/// The mean horizontal gradient on the zero surface, in lattice units.
///
/// The algorithm version fixes this value. To estimate it, sample points
/// uniformly across the lattice and average the length of the horizontal
/// gradient where the absolute noise value is below 0.001.
///
/// Run the sampling test with the following command.
///
/// ```text
/// cargo test --release -p bvw_terrain_core measure_g0 -- --ignored --nocapture
/// ```
pub const G0: f64 = 0.8607;

/// Returns the gradient of the lattice corner (i, j, k) under `seed`.
pub(crate) fn gradient(seed: Seed, [i, j, k]: [i64; 3]) -> [f64; 3] {
    GRADIENTS[(hash(hash(hash(seed.0, i), j), k) >> 60) as usize]
}

/// Splits `u` into its cell, the floor of it, and its fraction within the
/// cell, which subtracting the floor gives exactly.
pub(crate) fn cell(u: f64) -> (i64, f64) {
    let floor = u.floor();
    (floor as i64, u - floor)
}

/// The fade S(t) = 6t⁵ − 15t⁴ + 10t³.
pub(crate) fn fade(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// Returns the ramp g · d.
fn ramp(g: [f64; 3], d: [f64; 3]) -> f64 {
    g[0] * d[0] + g[1] * d[1] + g[2] * d[2]
}

/// Returns the basis under `seed` at the position `p` in lattice units.
pub fn basis(seed: Seed, p: [f64; 3]) -> f64 {
    let [(i, fu), (j, fv), (k, fw)] = p.map(cell);
    let (i1, j1, k1) = (i.wrapping_add(1), j.wrapping_add(1), k.wrapping_add(1));
    let (gu, gv, gw) = (fu - 1.0, fv - 1.0, fw - 1.0);
    let r = |corner: [i64; 3], d: [f64; 3]| ramp(gradient(seed, corner), d);
    let (su, sv, sw) = (fade(fu), fade(fv), fade(fw));
    let along_u = |j: i64, k: i64, dv: f64, dw: f64| {
        let r0 = r([i, j, k], [fu, dv, dw]);
        let r1 = r([i1, j, k], [gu, dv, dw]);
        r0 + su * (r1 - r0)
    };
    let u00 = along_u(j, k, fv, fw);
    let u10 = along_u(j1, k, gv, fw);
    let u01 = along_u(j, k1, fv, gw);
    let u11 = along_u(j1, k1, gv, gw);
    let v0 = u00 + sv * (u10 - u00);
    let v1 = u01 + sv * (u11 - u01);
    let n = (v0 + sw * (v1 - v0)) * SCALE;
    match n {
        _ if n > 1.0 => 1.0,
        _ if n < -1.0 => -1.0,
        _ => n,
    }
}

/// Returns the basis under `seed` at `p` with its gradient, in lattice
/// units, worked out as the weighted sum of the corners' ramps: for the
/// tests and for measuring [`G0`], which need the gradient. Its value may
/// differ from [`basis()`]'s in the last bits, and it isn't clamped.
pub fn basis_with_gradient(seed: Seed, p: [f64; 3]) -> (f64, [f64; 3]) {
    let cells = p.map(cell);
    let f = cells.map(|(_, f)| f);
    let s = f.map(fade);
    let ds = f.map(|t| 30.0 * t * t * (t - 1.0) * (t - 1.0));
    let mut value = 0.0;
    let mut gradient_sum = [0.0; 3];
    for corner in 0..8u32 {
        let far = [corner & 1 != 0, corner & 2 != 0, corner & 4 != 0];
        let at = [0, 1, 2].map(|axis| cells[axis].0.wrapping_add(i64::from(far[axis])));
        let d = [0, 1, 2].map(|axis| f[axis] - if far[axis] { 1.0 } else { 0.0 });
        let g = gradient(seed, at);
        let r = ramp(g, d);
        let weight = |axis: usize| if far[axis] { s[axis] } else { 1.0 - s[axis] };
        let slope = |axis: usize| if far[axis] { ds[axis] } else { -ds[axis] };
        let w = [weight(0), weight(1), weight(2)];
        value += w[0] * w[1] * w[2] * r;
        for axis in 0..3 {
            let others: f64 = (0..3).filter(|a| *a != axis).map(|a| w[a]).product();
            gradient_sum[axis] += others * (slope(axis) * r + w[axis] * g[axis]);
        }
    }
    (value * SCALE, gradient_sum.map(|g| g * SCALE))
}
