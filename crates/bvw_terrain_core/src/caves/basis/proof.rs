//! Bounds on three-dimensional noise
//!
//! This module derives bounds on the partial derivatives of the cave noise
//! basis and checks its scale.
//!
//! # The derivatives
//!
//! At a position whose fraction within its cell is f, the most |∂n/∂u| can
//! be over every choice of the corners' gradients is Σ꜀ T₂(|v꜀|), where
//! v꜀ = Sᵥ·S_w·(±S′(fu)·(f − c) + Sᵤ·eᵤ) and T₂ is the sum of the two
//! largest of its components' magnitudes: see the basis's module. The test
//! bounds it over every box of fractions by interval arithmetic on S, S′
//! and f − c: S rises over [0, 1], S′ rises to 15/8 at ½ and falls after,
//! and every weight is at least 0. A box whose bound is above 3.8 splits in
//! two across its widest side, down to boxes 2⁻¹⁴ wide, which none needs:
//! the bound is 3.75 at the cell's middle. Reflecting a cell along any
//! axis maps the gradients onto themselves and only flips the derivative's
//! sign, so the boxes cover the eighth [0, ½]³. Every interval operation
//! widens outward by 2⁻⁴⁰ of its size plus 2⁻¹⁰⁰⁰, many times what an
//! `f64` operation rounds by, so the proof never relies on its rounding.

use super::{MAX, fade};

/// An interval of reals.
#[derive(Clone, Copy, Debug)]
struct Interval {
    least: f64,
    most: f64,
}

/// How much each interval operation widens its result, as a fraction of
/// its size.
const WIDEN: f64 = 1.0 / 1_099_511_627_776.0;

impl Interval {
    fn new(least: f64, most: f64) -> Self {
        let size = least.abs() + most.abs();
        let margin = size * WIDEN + 1e-300;
        Self {
            least: least - margin,
            most: most + margin,
        }
    }

    fn plus(self, other: Self) -> Self {
        Self::new(self.least + other.least, self.most + other.most)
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
        Self::new(least, most)
    }

    fn negated(self) -> Self {
        Self {
            least: -self.most,
            most: -self.least,
        }
    }

    fn magnitude(self) -> f64 {
        let (a, b) = (self.least.abs(), self.most.abs());
        if a > b { a } else { b }
    }
}

/// S′(t) = 30t²(t − 1)².
fn fade_slope(t: f64) -> f64 {
    30.0 * t * t * (t - 1.0) * (t - 1.0)
}

/// S over [a, b]: it rises.
fn fade_over(a: f64, b: f64) -> Interval {
    Interval::new(fade(a), fade(b))
}

/// S′ over [a, b] within [0, 1]: it rises to 15/8 at ½ and falls after.
fn fade_slope_over(a: f64, b: f64) -> Interval {
    let (sa, sb) = (fade_slope(a), fade_slope(b));
    let least = if sa < sb { sa } else { sb };
    let most = match a <= 0.5 && 0.5 <= b {
        true => 1.875,
        false if sa > sb => sa,
        false => sb,
    };
    Interval::new(least, most)
}

/// Returns a bound on Σ꜀ T₂(|v꜀|) over the box `[least, most]` of
/// fractions within a cell: the most |∂n/∂u| can be there, before the
/// scale.
fn derivative_bound(least: [f64; 3], most: [f64; 3]) -> f64 {
    let s = [0, 1, 2].map(|axis| fade_over(least[axis], most[axis]));
    let slope = fade_slope_over(least[0], most[0]);
    let mut total = 0.0;
    for corner in 0..8u32 {
        let far = [corner & 1 != 0, corner & 2 != 0, corner & 4 != 0];
        let weight = |axis: usize| match far[axis] {
            true => s[axis],
            false => Interval::new(1.0 - s[axis].most, 1.0 - s[axis].least),
        };
        let d = |axis: usize| {
            let c = if far[axis] { 1.0 } else { 0.0 };
            Interval::new(least[axis] - c, most[axis] - c)
        };
        let signed = match far[0] {
            true => slope,
            false => slope.negated(),
        };
        let across = weight(1).times(weight(2));
        let v = [
            across.times(signed.times(d(0)).plus(weight(0))),
            across.times(signed.times(d(1))),
            across.times(signed.times(d(2))),
        ];
        let mut m = v.map(Interval::magnitude);
        m.sort_by(f64::total_cmp);
        total += m[1] + m[2];
    }
    total * (1.0 + 4.0 * WIDEN)
}

/// Every partial derivative of the basis is at most [`super::DERIVATIVE`]
/// per lattice unit: Σ꜀ T₂(|v꜀|) is at most 3.8 over every box of the
/// eighth of a cell.
#[test]
fn the_partial_derivatives_are_proven_by_interval_arithmetic() {
    let mut boxes = vec![([0.0; 3], [0.5; 3])];
    let mut count = 0;
    while let Some((least, most)) = boxes.pop() {
        count += 1;
        if derivative_bound(least, most) <= 3.8 {
            continue;
        }
        let widths = [0, 1, 2].map(|axis| most[axis] - least[axis]);
        let mut axis = 0;
        for a in 1..3 {
            if widths[a] > widths[axis] {
                axis = a;
            }
        }
        assert!(
            widths[axis] > 1.0 / 16_384.0,
            "the box {least:?}–{most:?} is bounded at {}",
            derivative_bound(least, most)
        );
        let middle = least[axis] + widths[axis] / 2.0;
        let (mut low, mut high) = (most, least);
        low[axis] = middle;
        high[axis] = middle;
        boxes.push((least, low));
        boxes.push((high, most));
    }
    assert!(count > 1, "{count}");
    assert_eq!(super::DERIVATIVE, 3.8 / MAX);
}

/// F(p) = Σ꜀ w꜀·T₂(p − c), the most the blend can be at the fraction `f`
/// over every choice of gradients.
fn most_at(f: [f64; 3]) -> f64 {
    let s = f.map(fade);
    let mut total = 0.0;
    for corner in 0..8u32 {
        let far = [corner & 1 != 0, corner & 2 != 0, corner & 4 != 0];
        let mut weight = 1.0;
        let mut d = [0.0; 3];
        for axis in 0..3 {
            weight *= if far[axis] { s[axis] } else { 1.0 - s[axis] };
            d[axis] = (f[axis] - if far[axis] { 1.0 } else { 0.0 }).abs();
        }
        d.sort_by(f64::total_cmp);
        total += weight * (d[1] + d[2]);
    }
    total
}

/// The scale is 1/M, M the largest the blend can be: a local search from
/// every point of a grid over the cell, by coordinate steps halved to
/// 2⁻⁴⁰, finds no F above M by more than rounding, and finds M itself.
#[test]
fn the_scale_is_the_most_the_blend_can_be() {
    let mut best = 0.0;
    let n = 8;
    for a in 0..=n {
        for b in 0..=n {
            for c in 0..=n {
                let mut f = [a, b, c].map(|i| f64::from(i) / f64::from(n));
                let mut value = most_at(f);
                let mut step = 1.0 / f64::from(2 * n);
                while step > 1.0 / 1_099_511_627_776.0 {
                    let mut moved = false;
                    for axis in 0..3 {
                        for sign in [1.0, -1.0] {
                            let mut g = f;
                            g[axis] = (g[axis] + sign * step).clamp(0.0, 1.0);
                            let tried = most_at(g);
                            if tried > value {
                                (f, value, moved) = (g, tried, true);
                            }
                        }
                    }
                    if !moved {
                        step /= 2.0;
                    }
                }
                if value > best {
                    best = value;
                }
            }
        }
    }
    assert!(best <= MAX * (1.0 + 1e-12), "{best} past {MAX}");
    assert!(best >= MAX * (1.0 - 1e-12), "{best} short of {MAX}");
}
