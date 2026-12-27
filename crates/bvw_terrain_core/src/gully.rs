//! Branching gullies
//!
//! This module cuts gullies into the surface left by stream power. Each
//! octave adds detail at a finer scale than the grid of stream power nodes.
//! A [`Gully`] holds the filter settings. [`Gully::offset`] samples the
//! surface at a column and the surrounding pivots to compute the offset
//! and its approximate gradient.
//!
//! The filter uses operations with results fixed by IEEE 754. Its design
//! draws on published descriptions by Clay John (2018), Fewes (2023) and
//! Rune Skovbo Johansen, and on Phacelle noise (2026).
//!
//! # Octaves
//!
//! Octave o has cells of the gully size divided by lacunarityᵒ, worked out
//! with the crate's [`power`] function, and an amplitude of gainᵒ. A column
//! at (x, z) stands at its centre, (x + 0.5, z + 0.5), in voxels.
//!
//! # Stripes
//!
//! Each cell of an octave's lattice holds one pivot, offset from the
//! cell's centre by up to half a cell times the jitter on each axis, from
//! the integer hash of the erosion step's effective seed, the octave and
//! the cell: [`Gully::pivot`]. A pivot's stripes are a cosine of the
//! distance across its own direction, in cells, so they run along it. A
//! column blends the stripes of the pivots within 1.5 cells of it by the
//! bell (1 − d²/1.5²)³, which falls to 0 there, as a phasor, and normalises
//! the blend: its length is doubled where it's under a half, and otherwise
//! brought to 1.
//!
//! A pivot's direction is the unit uphill direction of the surface below
//! where the pivot stands, [`PivotSlope`], times the slope weight, plus the
//! bends of the coarser octaves' gully walls, which every pivot of the
//! column shares. A pivot stands in the column that holds it, and the
//! surface below is read at that column's centre, so the filter reads whole
//! columns and a tile shares the work of each pivot's column. Each pivot
//! keeping its own direction makes the blend continuous across any crease
//! of the surface below.
//!
//! # Branching
//!
//! Each octave after the first follows the slope bent by the coarser
//! octaves' gully walls, taken as triangle waves: an octave's walls bend
//! the next by −strength · aₒ / Σa · mask · sign · 2π/cell, along its
//! stripes, the sign being the sine of the phase softened by the wall
//! softness, s / √(s² + k²). An octave fades out where its blended
//! direction is shorter than half the slope weight, by a smoothstep, so
//! its stripes don't spin where the slope and the bends cancel.
//!
//! # Masks
//!
//! The slope mask, a smoothstep over the slopes, is read from the slopes at
//! the finest octave's pivots, blended as the stripes are. Each octave's own
//! stripes then give the mask for the next: 1 − (1 − m)^detail, times a crest
//! factor 1 − a + a · easeOut(crest sharpness · |s| / a), where a is the
//! length of the blended phasor, at most 1, and s its sine part. The masks
//! fade the stripes toward the fade target: the surface height mapped over
//! the fade heights to −1 and 1 by a smoothstep, times the fade amount.
//! Flat ground, where the slope mask is 0, keeps its height.
//!
//! # The offset
//!
//! It's (strength / weight) · (Σ aₒ fₒ / Σ aₒ − f₀), where fₒ is octave o's
//! faded stripes and f₀ the fade target before the first octave. A weight
//! of 0 gives no offset. Its gradient is approximate: it drops the
//! derivatives of the blend weights, the masks and the direction, as
//! Johansen's does, keeping the fade target's and each octave's stripes'. It
//! is still a pure function of position.

use crate::Jet2;
use crate::cosine::sin_cos_turns;
use crate::hash::{Seed, hash};
use crate::jet::Jet;
use crate::power::power;
use crate::settings::GullyFilter;

/// How far a pivot reaches, in cells: where its bell falls to 0.
const REACH: f64 = 1.5;

/// The bell's squared reach.
const REACH_SQUARED: f64 = REACH * REACH;

/// An octave's direction fades out below this many times the slope weight.
const SHORT: f64 = 0.5;

/// 2π.
const TAU: f64 = std::f64::consts::TAU;

/// The gully filter's settings, made ready to work offsets out.
#[derive(Clone, Debug)]
pub struct Gully {
    octaves: Vec<Octave>,
    /// The sum of the octaves' amplitudes.
    amplitudes: f64,
    jitter: f64,
    slope_weight: f64,
    slopes: [f64; 2],
    fade_amount: f64,
    crest_sharpness: f64,
    fade_heights: [f64; 2],
    wall_softness: f64,
}

/// One octave of the filter.
#[derive(Clone, Copy, Debug)]
struct Octave {
    /// The octave's seed, from the step's effective seed.
    seed: u64,
    /// The width of the octave's cells, in voxels.
    cell: f64,
    /// The octave's amplitude: gainᵒ.
    amplitude: f64,
}

/// The settings of the filter that vary from column to column: each a
/// number, or a curve over the noise fields and value maps at the column.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Varying {
    /// How deep the gullies cut.
    pub strength: f64,
    /// The gullies against the fade target.
    pub weight: f64,
    /// Above 1, finer gullies reach gentler ground.
    pub detail: f64,
}

/// A pivot: one cell's, of one octave.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Pivot {
    /// The cell, in the octave's lattice.
    pub cell: [i64; 2],
    /// The column that holds the pivot: where the surface below is read.
    pub column: [i64; 2],
}

/// What the surface below gives at a pivot: its unit uphill direction and
/// its slope, in height per voxel. Both are 0 where it's flat.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct PivotSlope {
    /// The unit uphill direction, along x and along z.
    pub direction: [f64; 2],
    /// The slope: the gradient's length.
    pub slope: f64,
}

impl PivotSlope {
    /// Returns what the surface below gives at a pivot, from its gradient:
    /// each part is 0 where the gradient is.
    pub fn of_gradient([x, z]: [f64; 2]) -> Self {
        let slope = (x * x + z * z).sqrt();
        match slope > 0.0 {
            true => Self {
                direction: [x / slope, z / slope],
                slope,
            },
            false => Self::default(),
        }
    }
}

/// The blended stripes of one octave at a column.
#[derive(Clone, Copy, Debug)]
struct Stripes {
    /// The normalised phasor's cosine and sine parts.
    cosine: f64,
    sine: f64,
    /// The blended across-direction, which the walls' bend runs along.
    across: [f64; 2],
    /// The blended length of the direction.
    length: f64,
    /// The blended slope.
    slope: f64,
}

impl Gully {
    /// Returns the filter of `settings`, whose pivots hash from `seed`, the
    /// erosion step's effective seed. Its strength, weight and detail are
    /// no part of it: see [`Varying`].
    pub fn new(settings: &GullyFilter, seed: Seed) -> Self {
        let count = usize::try_from(settings.octaves).unwrap_or(usize::MAX);
        let mut octaves = Vec::new();
        let mut amplitude = 1.0;
        let mut amplitudes = 0.0;
        for index in 0..count {
            let cell = settings.gully_size / power(settings.lacunarity, index as f64);
            octaves.push(Octave {
                seed: seed.derive(index as u32).0,
                cell,
                amplitude,
            });
            amplitudes += amplitude;
            amplitude *= settings.gain;
        }
        Self {
            octaves,
            amplitudes,
            jitter: settings.jitter,
            slope_weight: settings.slope_weight,
            slopes: [settings.slopes.from, settings.slopes.to],
            fade_amount: settings.fade_amount,
            crest_sharpness: settings.crest_sharpness,
            fade_heights: [settings.fade_heights.from, settings.fade_heights.to],
            wall_softness: settings.wall_softness,
        }
    }

    /// Returns how many octaves it has.
    pub fn octaves(&self) -> usize {
        self.octaves.len()
    }

    /// Returns the width of octave `octave`'s cells, in voxels.
    pub fn cell(&self, octave: usize) -> f64 {
        self.octaves[octave].cell
    }

    /// Returns the sum of the octaves' amplitudes.
    pub fn amplitudes(&self) -> f64 {
        self.amplitudes
    }

    /// Returns the amplitude of octave `octave`.
    pub fn amplitude(&self, octave: usize) -> f64 {
        self.octaves[octave].amplitude
    }

    /// Returns the fade amount.
    pub fn fade_amount(&self) -> f64 {
        self.fade_amount
    }

    /// Returns the fade heights.
    pub fn fade_heights(&self) -> [f64; 2] {
        self.fade_heights
    }

    /// Returns where cell `cell` of octave `octave` holds its pivot, in
    /// cells: the cell's centre, offset by up to half a cell times the
    /// jitter along each axis, by the two halves of the hash of the octave's
    /// seed and the cell.
    pub fn pivot(&self, octave: usize, cell: [i64; 2]) -> [f64; 2] {
        let word = hash(hash(self.octaves[octave].seed, cell[0]), cell[1]);
        let along = |part: u64| (part & 0xffff) as f64 / 65_536.0 - 0.5;
        [
            cell[0] as f64 + 0.5 + along(word) * self.jitter,
            cell[1] as f64 + 0.5 + along(word >> 16) * self.jitter,
        ]
    }

    /// Calls `visit` with each pivot of octave `octave` within 1.5 cells of
    /// `position`, in voxels, in a fixed order: along z, then along x.
    pub fn pivots_near(
        &self,
        octave: usize,
        position: [f64; 2],
        visit: &mut impl FnMut(Pivot),
    ) {
        let cell = self.octaves[octave].cell;
        let at = position.map(|along| along / cell);
        let first = at.map(|along| (along - 0.5).floor() as i64);
        for j in -1..=2i64 {
            for i in -1..=2i64 {
                let cell_index = [first[0].saturating_add(i), first[1].saturating_add(j)];
                let pivot = self.pivot(octave, cell_index);
                let (dx, dz) = (at[0] - pivot[0], at[1] - pivot[1]);
                if dx * dx + dz * dz < REACH_SQUARED {
                    visit(Pivot {
                        cell: cell_index,
                        column: pivot.map(|along| (along * cell).floor() as i64),
                    });
                }
            }
        }
    }

    /// Calls `visit` with each pivot of octave `octave` that lies within 1.5
    /// cells of the box of positions from `least` to `most`, in voxels, or
    /// that may, by a hair's width: every pivot within 1.5 cells of any
    /// position of the box. Returns how many cells it looked at, which it
    /// stops at `limit` of, calling `visit` with none, and returning
    /// `limit` + 1, where the box holds more.
    pub fn pivots_reaching(
        &self,
        octave: usize,
        least: [f64; 2],
        most: [f64; 2],
        limit: usize,
        visit: &mut impl FnMut(Pivot),
    ) -> usize {
        let cell = self.octaves[octave].cell;
        let (low, high) = (least.map(|a| a / cell), most.map(|a| a / cell));
        // A pivot lies within its own cell, since the jitter is at most 1.
        let first = [0, 1].map(|axis| (low[axis] - REACH).floor() as i64 - 1);
        let last = [0, 1].map(|axis| (high[axis] + REACH).floor() as i64 + 1);
        let along = |axis: usize| (last[axis] - first[axis] + 1).max(0) as u64;
        let count = along(0).saturating_mul(along(1));
        if count > limit as u64 {
            return limit + 1;
        }
        let reach = REACH_SQUARED * (1.0 + 1e-9);
        for j in first[1]..=last[1] {
            for i in first[0]..=last[0] {
                let pivot = self.pivot(octave, [i, j]);
                let gap = |axis: usize| {
                    let (below, above) =
                        (low[axis] - pivot[axis], pivot[axis] - high[axis]);
                    let gap = if below > above { below } else { above };
                    if gap > 0.0 { gap } else { 0.0 }
                };
                let (dx, dz) = (gap(0), gap(1));
                if dx * dx + dz * dz < reach {
                    visit(Pivot {
                        cell: [i, j],
                        column: pivot.map(|along| (along * cell).floor() as i64),
                    });
                }
            }
        }
        count as usize
    }

    /// Returns the offset the filter adds to `below`, the surface below it
    /// at the column standing at `position`, with its approximate gradient.
    /// `slopes` gives what the surface below gives at each pivot, by its
    /// octave and cell, for every pivot [`pivots_near`](Self::pivots_near)
    /// names.
    pub fn offset(
        &self,
        position: [f64; 2],
        below: Jet2,
        varying: Varying,
        slopes: &impl Fn(usize, [i64; 2]) -> PivotSlope,
    ) -> Jet2 {
        let Varying {
            strength,
            weight,
            detail,
        } = varying;
        let Some(last) = self.octaves.len().checked_sub(1) else {
            return Jet2::constant(0.0);
        };
        if weight <= 0.0 {
            return Jet2::constant(0.0);
        }
        // The fade target: a smoothstep of the surface's height.
        let span = self.fade_heights[1] - self.fade_heights[0];
        let (height, rate) = smooth((below.value - self.fade_heights[0]) / span);
        let amount = self.fade_amount;
        let target = amount * (2.0 * height - 1.0);
        let target_gradient = [
            amount * 2.0 * rate / span * below.gradient[0],
            amount * 2.0 * rate / span * below.gradient[1],
        ];
        let (mut faded, mut faded_gradient) = (target, target_gradient);
        // The slope mask, from the finest octave's pivots' slopes.
        let finest = self.stripes(last, position, [0.0, 0.0], slopes);
        let mut mask =
            smooth((finest.slope - self.slopes[0]) / (self.slopes[1] - self.slopes[0])).0;
        let mut bend = [0.0, 0.0];
        let (mut sum, mut sum_gradient) = (0.0, [0.0, 0.0]);
        let mut norm = 0.0;
        for (index, octave) in self.octaves.iter().enumerate() {
            let stripes = self.stripes(index, position, bend, slopes);
            let fade = self.fade_short(stripes.length);
            let reach = mask * fade;
            let rate_of_phase = TAU / octave.cell;
            let gradient = [
                -stripes.sine * rate_of_phase * stripes.across[0],
                -stripes.sine * rate_of_phase * stripes.across[1],
            ];
            let stripe = stripes.cosine * weight;
            let next = faded + reach * (stripe - faded);
            let next_gradient = [
                faded_gradient[0] + reach * (weight * gradient[0] - faded_gradient[0]),
                faded_gradient[1] + reach * (weight * gradient[1] - faded_gradient[1]),
            ];
            sum += octave.amplitude * next;
            sum_gradient[0] += octave.amplitude * next_gradient[0];
            sum_gradient[1] += octave.amplitude * next_gradient[1];
            norm += octave.amplitude;
            // This octave's walls bend the next octave.
            let sign = self.soft_sign(stripes.sine);
            let wall = -strength * octave.amplitude / self.amplitudes
                * reach
                * sign
                * rate_of_phase;
            bend[0] += wall * stripes.across[0];
            bend[1] += wall * stripes.across[1];
            faded = next;
            faded_gradient = next_gradient;
            // Finer gullies stop at this octave's crests and creases, in
            // proportion to how strong its stripes are: where its pivots
            // disagree, as round a peak, they cancel, and that is no crest.
            let strong =
                (stripes.cosine * stripes.cosine + stripes.sine * stripes.sine).sqrt();
            let strong = if strong > 1.0 { 1.0 } else { strong };
            let sharp = match strong > 1e-12 {
                true => abs(stripes.sine) / strong,
                false => 0.0,
            };
            let crest = 1.0 - strong + strong * ease_out(sharp * self.crest_sharpness);
            mask = (1.0 - power(1.0 - reach, detail)) * crest;
        }
        let scale = strength / weight;
        Jet2 {
            value: scale * (sum / norm - target),
            gradient: [
                scale * (sum_gradient[0] / norm - target_gradient[0]),
                scale * (sum_gradient[1] / norm - target_gradient[1]),
            ],
        }
    }

    /// Returns the blended stripes of octave `octave` at `position`, the
    /// pivots' directions bent by `bend`.
    fn stripes(
        &self,
        octave: usize,
        position: [f64; 2],
        bend: [f64; 2],
        slopes: &impl Fn(usize, [i64; 2]) -> PivotSlope,
    ) -> Stripes {
        let cell = self.octaves[octave].cell;
        let at = position.map(|along| along / cell);
        let first = at.map(|along| (along - 0.5).floor() as i64);
        let (mut cosine, mut sine, mut weights) = (0.0, 0.0, 0.0);
        let (mut across_x, mut across_z, mut lengths, mut slope_sum) =
            (0.0, 0.0, 0.0, 0.0);
        for j in -1..=2i64 {
            for i in -1..=2i64 {
                let cell_index = [first[0].saturating_add(i), first[1].saturating_add(j)];
                let pivot = self.pivot(octave, cell_index);
                let (dx, dz) = (at[0] - pivot[0], at[1] - pivot[1]);
                let squared = dx * dx + dz * dz;
                if squared >= REACH_SQUARED {
                    continue;
                }
                let u = 1.0 - squared / REACH_SQUARED;
                let weight = u * u * u;
                let PivotSlope { direction, slope } = slopes(octave, cell_index);
                let (sx, sz) = (
                    direction[0] * self.slope_weight + bend[0],
                    direction[1] * self.slope_weight + bend[1],
                );
                let length = (sx * sx + sz * sz).sqrt();
                let (ux, uz) = match length > 0.0 {
                    true => (sx / length, sz / length),
                    false => (1.0, 0.0),
                };
                let (tx, tz) = (-uz, ux);
                let (s, c) = sin_cos_turns(dx * tx + dz * tz);
                cosine += weight * c;
                sine += weight * s;
                weights += weight;
                across_x += weight * tx;
                across_z += weight * tz;
                lengths += weight * length;
                slope_sum += weight * slope;
            }
        }
        if weights <= 0.0 {
            return Stripes {
                cosine: 0.0,
                sine: 0.0,
                across: [0.0, 0.0],
                length: 0.0,
                slope: 0.0,
            };
        }
        let (cosine, sine) = (cosine / weights, sine / weights);
        let across = [across_x / weights, across_z / weights];
        let (length, slope) = (lengths / weights, slope_sum / weights);
        let size = (cosine * cosine + sine * sine).sqrt();
        if size <= 1e-12 {
            return Stripes {
                cosine: 0.0,
                sine: 0.0,
                across,
                length,
                slope,
            };
        }
        let normal = if 2.0 * size < 1.0 { 2.0 } else { 1.0 / size };
        Stripes {
            cosine: cosine * normal,
            sine: sine * normal,
            across,
            length,
            slope,
        }
    }

    /// Returns how much of an octave stays where its direction is `length`
    /// long: 1 from half the slope weight up, and a smoothstep of the
    /// length over that below it.
    fn fade_short(&self, length: f64) -> f64 {
        let short = SHORT * self.slope_weight;
        match length >= short {
            true => 1.0,
            false => smooth(length / short).0,
        }
    }

    /// Returns the sign of `sine`, softened by the wall softness k:
    /// s / √(s² + k²), or the plain sign where k is 0.
    fn soft_sign(&self, sine: f64) -> f64 {
        let k = self.wall_softness;
        if k > 0.0 {
            sine / (sine * sine + k * k).sqrt()
        } else if sine > 0.0 {
            1.0
        } else if sine < 0.0 {
            -1.0
        } else {
            0.0
        }
    }

    /// Returns an upper bound on the first octave's slope mask where the
    /// finest octave's pivots have slopes up to `slope`.
    pub fn mask_for(&self, slope: f64) -> f64 {
        smooth((slope - self.slopes[0]) / (self.slopes[1] - self.slopes[0])).0
    }

    /// Returns the most of its reach the offset can have, from 0 to 1, where
    /// the first octave's slope mask is at most `mask` and the detail at
    /// most `detail`: Σ aₒ Pₒ / Σ aₒ, where Pₒ = 1 − Π(1 − mₖ) over the
    /// octaves up to o, and each octave's mask at most 1 − (1 − m)^detail
    /// of the one before's. Each octave's faded stripes step from the one
    /// before's toward the weighted stripes by its mask, so the offset's
    /// size is at most the reach times this.
    pub fn most_of_reach(&self, mask: f64, detail: f64) -> f64 {
        let mut mask = mask;
        let (mut kept, mut sum) = (1.0, 0.0);
        for octave in &self.octaves {
            kept *= 1.0 - mask;
            sum += octave.amplitude * (1.0 - kept);
            mask = match mask >= 1.0 {
                true => 1.0,
                false => (1.0 - power(1.0 - mask, detail)).clamp(0.0, 1.0),
            };
        }
        let most = sum / self.amplitudes;
        if most > 1.0 { 1.0 } else { most }
    }

    /// Returns the most the offset can be in size, with the strength at most
    /// `strength` and the weight at least `weight`, above 0: the greater of
    /// 2 and the weight plus the fade amount, times the strength over the
    /// weight. Each octave's faded stripes lie within the weight of 0 and
    /// the fade target within the fade amount, so the offset, which is the
    /// stripes against the fade target, never reaches past that.
    pub fn reach(&self, strength: f64, weight: f64) -> f64 {
        let size = weight + self.fade_amount;
        let size = if size > 2.0 { size } else { 2.0 };
        strength * size / weight
    }

    /// Returns the most the length of the offset's approximate gradient can
    /// be, with the strength at most `strength`, the weight at least
    /// `weight`, above 0, and the surface below's slope at most `slope`: the
    /// greater of the fade target's gradient and the steepest stripes',
    /// plus the fade target's, times the strength over the weight.
    pub fn gradient_reach(&self, strength: f64, weight: f64, slope: f64) -> f64 {
        let span = self.fade_heights[1] - self.fade_heights[0];
        // A smoothstep rises by at most 1.5 a unit.
        let target = match self.fade_amount > 0.0 {
            true => self.fade_amount * 3.0 / span * slope,
            false => 0.0,
        };
        let finest = match self.octaves.last() {
            Some(octave) => TAU / octave.cell,
            None => 0.0,
        };
        let stripes = weight * finest;
        let steepest = if target > stripes { target } else { stripes };
        strength / weight * (steepest + target)
    }
}

/// Returns the smoothstep of `t` kept within 0..1, with its derivative:
/// 0 up to 0, 1 from 1, and t²(3 − 2t) between, whose derivative is
/// 6t(1 − t).
fn smooth(t: f64) -> (f64, f64) {
    if t <= 0.0 {
        (0.0, 0.0)
    } else if t >= 1.0 {
        (1.0, 0.0)
    } else {
        (t * t * (3.0 - 2.0 * t), 6.0 * t * (1.0 - t))
    }
}

/// Returns 1 − (1 − t)² for `t` kept within 0..1.
fn ease_out(t: f64) -> f64 {
    let u = 1.0 - t.clamp(0.0, 1.0);
    1.0 - u * u
}

/// Returns the absolute value of `x`.
fn abs(x: f64) -> f64 {
    if x < 0.0 { -x } else { x }
}
