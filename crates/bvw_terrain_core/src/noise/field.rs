//! Sampling a noise field
//!
//! This module evaluates one octave across all positions before starting the
//! next. Positions in the same cell share corner hashes. Each position uses
//! the same operations in the same order as a single sample, so the result is
//! independent of the other positions.

use std::collections::BTreeMap;

use uuid::Uuid;

use super::basis::{self, Corners};
use super::taylor::Taylor;
use crate::column::walk;
use crate::curve::{CueReading, Input, Reading, Setting};
use crate::hash::{Seed, hash};
use crate::jet::Jet;
use crate::settings::{NoiseField, Style, TerrainSeed};

/// The rotation from each octave's position to the next one's:
/// [[0.8, −0.6], [0.6, 0.8]].
const ROTATION: [f64; 2] = [0.8, 0.6];

/// How far an octave's offset reaches along each axis, in lattice units.
const OFFSET_REACH: f64 = 256.0;

/// How many octaves' constants a plan works out ahead, beyond which they're
/// worked out as they're reached.
const PLANNED_OCTAVES: u64 = 64;

/// One octave of a noise: its seed, wavelength, rotation and offset, from
/// which its position in lattice units follows.
///
/// At position p, the octave evaluates [`super::basis()`] with seed
/// [`corners`](Self::corners) at R·p / λ + o, where R is the rotation
/// [[c, −s], [s, c]] of [`rotation`](Self::rotation) (c, s), λ the
/// [`wavelength`](Self::wavelength) and o the [`offset`](Self::offset).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Octave {
    /// The octave's seed, derived from its noise's by the octave's index.
    pub seed: Seed,
    /// The seed its lattice corners' gradients are hashed under: its
    /// seed's part 0.
    pub corners: Seed,
    /// Its wavelength: the feature size for the first octave, and each
    /// further one's the previous one's divided by the lacunarity.
    pub wavelength: f64,
    /// The cosine and sine of its rotation against the first octave: each
    /// octave's is the previous one's turned by [[0.8, −0.6], [0.6, 0.8]].
    pub rotation: [f64; 2],
    /// Its offset in lattice units, each component from 0 to 256, hashed
    /// from its seed's parts 1 and 2.
    pub offset: [f64; 2],
}

impl Octave {
    /// Returns the octave at `index` of a noise whose octaves derive their
    /// seeds from `parent`, with this `rotation` and `wavelength`.
    fn new(parent: Seed, index: u64, rotation: [f64; 2], wavelength: f64) -> Self {
        let seed = Seed(hash(parent.0, index));
        let unit = |part: u32| (seed.derive(part).0 >> 11) as f64 / (1u64 << 53) as f64;
        Self {
            seed,
            corners: seed.derive(0),
            wavelength,
            rotation,
            offset: [unit(1) * OFFSET_REACH, unit(2) * OFFSET_REACH],
        }
    }

    /// Returns the matrix that turns a position into lattice units, less the
    /// offset: R / λ.
    fn lattice(&self) -> [[f64; 2]; 2] {
        let [c, s] = self.rotation;
        let wavelength = self.wavelength;
        [
            [c / wavelength, -s / wavelength],
            [s / wavelength, c / wavelength],
        ]
    }
}

/// The octaves of a noise, the first of them worked out ahead.
#[derive(Clone, Debug)]
pub(crate) struct Octaves {
    /// The seed each octave derives its own from by its index.
    parent: Seed,
    /// How many octaves the noise sums.
    count: u64,
    /// What each octave's wavelength is divided by against the previous.
    lacunarity: f64,
    /// The first octaves, with their lattice matrices.
    planned: Vec<(Octave, [[f64; 2]; 2])>,
    /// The rotation and wavelength of the octave after the planned ones.
    next: ([f64; 2], f64),
}

impl Octaves {
    /// Returns the `count` octaves under `parent` whose first wavelength is
    /// `feature_size`.
    pub(crate) fn new(
        parent: Seed,
        count: u64,
        feature_size: f64,
        lacunarity: f64,
    ) -> Self {
        let mut octaves = Self {
            parent,
            count,
            lacunarity,
            planned: Vec::new(),
            next: ([1.0, 0.0], feature_size),
        };
        for index in 0..count.min(PLANNED_OCTAVES) {
            let (rotation, wavelength) = octaves.next;
            let octave = Octave::new(parent, index, rotation, wavelength);
            octaves.planned.push((octave, octave.lattice()));
            octaves.next = octaves.after(rotation, wavelength);
        }
        octaves
    }

    /// Returns the rotation and wavelength of the octave after one of
    /// `rotation` and `wavelength`.
    fn after(&self, [c, s]: [f64; 2], wavelength: f64) -> ([f64; 2], f64) {
        let [rc, rs] = ROTATION;
        (
            [rc * c - rs * s, rs * c + rc * s],
            wavelength / self.lacunarity,
        )
    }

    /// Returns every octave, with its lattice matrix, from the first.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (Octave, [[f64; 2]; 2])> + '_ {
        let mut next = self.next;
        let later = (self.planned.len() as u64..self.count).map(move |index| {
            let (rotation, wavelength) = next;
            let octave = Octave::new(self.parent, index, rotation, wavelength);
            next = self.after(rotation, wavelength);
            (octave, octave.lattice())
        });
        self.planned.iter().copied().chain(later)
    }
}

/// A field's warp: its strength and the octaves of its two axes.
#[derive(Clone, Debug)]
pub(crate) struct Warp {
    /// How far it moves the field's positions.
    pub(crate) strength: Setting,
    /// The octaves of w₁ and of w₂.
    pub(crate) axes: [Octaves; 2],
}

/// One field steering that applies: the cue's weight and the steering's
/// target and strength.
#[derive(Clone, Debug)]
pub(crate) struct Steer {
    /// The cue's weight, as an input.
    pub(crate) weight: Input,
    /// The value it moves the field toward.
    pub(crate) target: Setting,
    /// How far it moves it, times the weight.
    pub(crate) strength: Setting,
}

/// What working out a noise field takes, from its settings.
#[derive(Clone, Debug)]
pub(crate) struct FieldPlan {
    /// The field's key.
    pub(crate) key: Uuid,
    /// How each octave's noise is shaped.
    pub(crate) style: Style,
    /// The first octave's wavelength, the unit of slope smoothing's ∇a.
    pub(crate) feature_size: f64,
    /// Its octaves.
    pub(crate) octaves: Octaves,
    /// Each octave's amplitude against the one before it.
    pub(crate) roughness: Setting,
    /// Its valley smoothing, unless it's the number 0.
    pub(crate) valley: Option<Setting>,
    /// Its slope smoothing, unless it's the number 0.
    pub(crate) slope: Option<Setting>,
    /// Its warp, unless its strength is the number 0.
    pub(crate) warp: Option<Warp>,
    /// The keys its settings follow, in the order they're first followed.
    pub(crate) follows: Vec<Uuid>,
    /// The keys its roughness and its warp strength follow, which shape the
    /// plain sum of its octaves, whose gradient slope smoothing takes.
    pub(crate) in_sum: Vec<Uuid>,
    /// Its field steerings that apply, grouped by cue map in the order the
    /// steerings first name each map, each group in the steerings' order.
    pub(crate) steerings: Vec<Vec<Steer>>,
    /// The cue readings its settings and steerings follow, in the order
    /// they're first followed.
    pub(crate) cue_follows: Vec<(Uuid, Reading)>,
    /// The cue readings its roughness and its warp strength follow.
    pub(crate) cue_in_sum: Vec<(Uuid, Reading)>,
}

/// Returns `setting` unless it's the number 0, where it changes nothing.
fn unless_zero(setting: &Setting) -> Option<Setting> {
    match setting {
        Setting::Number(number) if *number == 0.0 => None,
        setting => Some(setting.clone()),
    }
}

/// Adds each key and each cue reading `setting`'s curves follow to `keys`
/// and `cues`, unless it's there.
fn followed(setting: &Setting, keys: &mut Vec<Uuid>, cues: &mut Vec<(Uuid, Reading)>) {
    walk(setting, &mut |input: &Input| match input {
        Input::Key(key) if !keys.contains(key) => keys.push(*key),
        Input::Cue(reading) if !cues.contains(&(reading.cue, reading.reading)) => {
            cues.push((reading.cue, reading.reading));
        }
        _ => {}
    });
}

impl FieldPlan {
    /// Returns the plan of `field` under the terrain seed `terrain`.
    ///
    /// Its octaves derive their seeds from its effective seed's part 0 by
    /// their index. Its warp's axis a derives its seed from the effective
    /// seed's part 1 by a, and each of the axis's octaves from that by its
    /// index.
    ///
    /// `cue_maps` gives the key of the enabled cue map each map cue belongs
    /// to: a field steering whose cue isn't there doesn't apply.
    pub(crate) fn new(
        field: &NoiseField,
        terrain: TerrainSeed,
        cue_maps: &BTreeMap<Uuid, Uuid>,
    ) -> Self {
        let seed = field.effective_seed(terrain);
        let octaves = Octaves::new(
            seed.derive(0),
            field.octaves,
            field.feature_size,
            field.lacunarity,
        );
        let warp = unless_zero(&field.warp_strength).map(|strength| {
            let axis = |axis: u32| {
                Octaves::new(
                    seed.derive(1).derive(axis),
                    field.warp_octaves,
                    field.warp_size,
                    2.0,
                )
            };
            Warp {
                strength,
                axes: [axis(0), axis(1)],
            }
        });
        let valley = unless_zero(&field.valley_smoothing);
        let slope = unless_zero(&field.slope_smoothing);
        let mut in_sum = Vec::new();
        let mut cue_in_sum = Vec::new();
        followed(&field.roughness, &mut in_sum, &mut cue_in_sum);
        if let Some(warp) = &warp {
            followed(&warp.strength, &mut in_sum, &mut cue_in_sum);
        }
        let mut follows = in_sum.clone();
        let mut cue_follows = cue_in_sum.clone();
        for setting in [&valley, &slope].into_iter().flatten() {
            followed(setting, &mut follows, &mut cue_follows);
        }
        // The steerings of one cue map apply together, and those of
        // different maps one map after another, in the order the list first
        // names each.
        let mut order: Vec<Uuid> = Vec::new();
        let mut steerings: Vec<Vec<Steer>> = Vec::new();
        for steering in &field.steerings {
            let Some(map) = cue_maps.get(&steering.cue) else {
                continue;
            };
            let group = match order.iter().position(|held| held == map) {
                Some(group) => group,
                None => {
                    order.push(*map);
                    steerings.push(Vec::new());
                    order.len() - 1
                }
            };
            let weight = Input::Cue(CueReading {
                cue: steering.cue,
                reading: Reading::Weight,
                other_fields: serde_json::Map::new(),
            });
            if !cue_follows.contains(&(steering.cue, Reading::Weight)) {
                cue_follows.push((steering.cue, Reading::Weight));
            }
            followed(&steering.target, &mut follows, &mut cue_follows);
            followed(&steering.strength, &mut follows, &mut cue_follows);
            steerings[group].push(Steer {
                weight,
                target: steering.target.clone(),
                strength: steering.strength.clone(),
            });
        }
        Self {
            key: field.key,
            style: field.style,
            feature_size: field.feature_size,
            octaves,
            roughness: field.roughness.clone(),
            valley,
            slope,
            warp,
            follows,
            in_sum,
            steerings,
            cue_follows,
            cue_in_sum,
        }
    }

    /// Returns whether the field carries one order of derivatives more
    /// inside it than is asked of it: whether it has slope smoothing.
    pub(crate) fn needs_an_order_more(&self) -> bool {
        self.slope.is_some()
    }
}

/// Lattice corners' gradients kept while an octave is worked out across a
/// tile, so that each cell's are hashed once. A slot holds the last cell
/// that fell in it.
pub(crate) struct CornerCache {
    /// Each slot's cell, the octave it was kept for, and its gradients.
    slots: Vec<(i64, i64, u64, Corners)>,
    /// The octave being worked out, counted from 1.
    octave: u64,
}

impl CornerCache {
    /// How many cells it keeps: 2⁸.
    const SLOT_BITS: u32 = 8;

    /// Returns a cache for a tile of `positions` positions, or none for one
    /// position, which has nothing to share.
    pub(crate) fn for_positions(positions: usize) -> Option<Self> {
        (positions > 1).then(|| Self {
            slots: vec![(0, 0, 0, [[0.0; 2]; 4]); 1 << Self::SLOT_BITS],
            octave: 0,
        })
    }

    /// Starts the next octave, forgetting every cell kept.
    fn next_octave(&mut self) {
        self.octave += 1;
    }

    /// Returns the gradients of cell (i, j)'s corners under `seed`.
    fn corners(&mut self, seed: Seed, i: i64, j: i64) -> Corners {
        let slot = ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (j as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f))
            >> (64 - Self::SLOT_BITS);
        let held = &mut self.slots[slot as usize];
        if held.0 != i || held.1 != j || held.2 != self.octave {
            *held = (i, j, self.octave, basis::corners(seed, i, j));
        }
        held.3
    }
}

/// Returns the gradients of cell (i, j)'s corners under `seed`, from
/// `cache` if there's one.
fn corners_of(cache: &mut Option<CornerCache>, seed: Seed, i: i64, j: i64) -> Corners {
    match cache {
        Some(cache) => cache.corners(seed, i, j),
        None => basis::corners(seed, i, j),
    }
}

/// Starts the next octave in `cache`, if there's one.
fn next_octave(cache: &mut Option<CornerCache>) {
    if let Some(cache) = cache {
        cache.next_octave();
    }
}

/// Returns the value of `octave`, whose lattice matrix is `lattice`, at the
/// position `q`, a series over a column's position.
fn octave_at<const N: usize>(
    octave: &Octave,
    lattice: &[[f64; 2]; 2],
    q: &[Taylor<N>; 2],
    cache: &mut Option<CornerCache>,
) -> Taylor<N> {
    let [x, z] = *q;
    let u = x * lattice[0][0] + z * lattice[0][1] + octave.offset[0];
    let w = x * lattice[1][0] + z * lattice[1][1] + octave.offset[1];
    let ((i, fx), (j, fz)) = (basis::cell(u.value()), basis::cell(w.value()));
    let corners = corners_of(cache, octave.corners, i, j);
    let series = basis::in_cell::<N>(&corners, fx, fz);
    basis::compose(&series, u.with_value(0.0), w.with_value(0.0))
}

/// Returns `n` shaped by `style`: fBm takes n, ridged 2(1 − |n|)² − 1 and
/// billow 2|n| − 1.
fn styled<const N: usize>(style: Style, n: Taylor<N>) -> Taylor<N> {
    match style {
        Style::Fbm => n,
        Style::Ridged => {
            let t = Taylor::constant(1.0) - n.abs();
            t * t * 2.0 - 1.0
        }
        Style::Billow => n.abs() * 2.0 - 1.0,
    }
}

/// Returns the fBm of `octaves`, of roughness 0.5, at each of `positions`:
/// the octaves' sum, each half the amplitude of the one before, divided by
/// the sum of their amplitudes.
pub(crate) fn fbm<const N: usize>(
    octaves: &Octaves,
    positions: &[[Taylor<N>; 2]],
    cache: &mut Option<CornerCache>,
) -> Vec<Taylor<N>> {
    let mut sums = Vec::new();
    let mut amplitude = 1.0;
    let mut total = 1.0;
    for (index, (octave, lattice)) in octaves.iter().enumerate() {
        next_octave(cache);
        if index == 0 {
            sums = positions
                .iter()
                .map(|q| octave_at(&octave, &lattice, q, cache))
                .collect();
            continue;
        }
        amplitude *= 0.5;
        total += amplitude;
        for (sum, q) in sums.iter_mut().zip(positions) {
            *sum = *sum + octave_at(&octave, &lattice, q, cache) * amplitude;
        }
    }
    sums.into_iter().map(|sum| sum / total).collect()
}

/// A field's values at a list of positions, with its warp's displacement.
pub(crate) struct Across<const N: usize> {
    /// The field's value at each position.
    pub(crate) values: Vec<Taylor<N>>,
    /// How far the warp moves each position along x and along z: 0 where
    /// the field has no warp.
    pub(crate) warps: Vec<[Taylor<N>; 2]>,
}

/// What a position carries from octave to octave.
#[derive(Clone, Copy)]
struct Sums<const N: usize> {
    /// The latest octave's amplitude.
    amplitude: Taylor<N>,
    /// The octaves' sum so far, each weighted by its smoothed amplitude.
    sum: Taylor<N>,
    /// The sum of the octaves' amplitudes so far.
    total: Taylor<N>,
    /// The octaves' sum so far, each by its own amplitude unsmoothed, which
    /// a over `total` is.
    plain: Taylor<N>,
}

/// Returns the field of `plan` at each of `positions`, each a column's
/// centre, where `inputs` gives the value of each input of its settings at
/// a position, by the position's index.
///
/// Its octaves sum as [`super`] says, each octave across every position in
/// turn.
pub(crate) fn across<const N: usize>(
    plan: &FieldPlan,
    positions: &[[f64; 2]],
    inputs: &mut impl FnMut(usize, &Input) -> Taylor<N>,
    cache: &mut Option<CornerCache>,
) -> Across<N> {
    let count = positions.len();
    let p: Vec<[Taylor<N>; 2]> = positions
        .iter()
        .map(|&[x, z]| [Taylor::variable(x, 0), Taylor::variable(z, 1)])
        .collect();
    let mut setting = |setting: &Setting| -> Vec<Taylor<N>> {
        (0..count)
            .map(|at| setting.value(&mut |input: &Input| inputs(at, input)))
            .collect()
    };
    let roughness = setting(&plan.roughness);
    let valley = plan.valley.as_ref().map(&mut setting);
    let slope = plan.slope.as_ref().map(&mut setting);
    let zero = Taylor::<N>::constant(0.0);
    let (q, warps) = match &plan.warp {
        None => (p, vec![[zero; 2]; count]),
        Some(warp) => {
            let strength = setting(&warp.strength);
            let [w1, w2] = [0, 1].map(|axis| fbm(&warp.axes[axis], &p, cache));
            let warps: Vec<[Taylor<N>; 2]> = (0..count)
                .map(|at| [strength[at] * w1[at], strength[at] * w2[at]])
                .collect();
            let q = p
                .iter()
                .zip(&warps)
                .map(|(p, d)| [p[0] + d[0], p[1] + d[1]])
                .collect();
            (q, warps)
        }
    };
    let smoothing = valley.is_some() || slope.is_some();
    let one = Taylor::<N>::constant(1.0);
    let mut sums = vec![
        Sums {
            amplitude: one,
            sum: zero,
            total: one,
            plain: zero,
        };
        count
    ];
    for (index, (octave, lattice)) in plan.octaves.iter().enumerate() {
        next_octave(cache);
        for (at, held) in sums.iter_mut().enumerate() {
            let n = styled(plan.style, octave_at(&octave, &lattice, &q[at], cache));
            if index == 0 {
                held.sum = n;
                held.plain = n;
                continue;
            }
            held.amplitude = held.amplitude * roughness[at];
            let mut weight = held.amplitude;
            if smoothing {
                let a = held.plain / held.total;
                if let Some(valley) = &valley {
                    weight = weight * (one - valley[at] * ((one - a) * 0.5));
                }
                if let Some(slope) = &slope {
                    let gx = a.derivative(0) * plan.feature_size;
                    let gz = a.derivative(1) * plan.feature_size;
                    weight = weight / (slope[at] * (gx * gx + gz * gz) + 1.0);
                }
                held.plain = held.plain + held.amplitude * n;
            }
            held.sum = held.sum + weight * n;
            held.total = held.total + held.amplitude;
        }
    }
    let values = sums
        .iter()
        .enumerate()
        .map(|(at, held)| {
            let value = held.sum / held.total;
            match plan.steerings.is_empty() {
                true => value,
                false => steered(plan, value, &mut |input: &Input| inputs(at, input)),
            }
        })
        .collect();
    Across { values, warps }
}

/// Returns `value`, a field's finished value, moved by the field's
/// steerings: one cue map's together, f + Σ w·s·(T − f), and the maps one
/// after another, each on what the ones before it left, and kept within
/// −1..1.
fn steered<const N: usize>(
    plan: &FieldPlan,
    mut value: Taylor<N>,
    inputs: &mut impl FnMut(&Input) -> Taylor<N>,
) -> Taylor<N> {
    for group in &plan.steerings {
        let mut sum: Option<Taylor<N>> = None;
        for steer in group {
            let weight = inputs(&steer.weight);
            // A cue that's nowhere painted near moves nothing, and costs
            // nothing.
            if weight.0.iter().all(|term| *term == 0.0) {
                continue;
            }
            let target = steer.target.value(inputs);
            let strength = steer.strength.value(inputs);
            let term = weight * strength * (target - value);
            sum = Some(match sum {
                None => term,
                Some(sum) => sum + term,
            });
        }
        if let Some(sum) = sum {
            value = value + sum;
        }
    }
    let at = value.0[0];
    if at >= 1.0 {
        Taylor::constant(1.0)
    } else if at <= -1.0 {
        Taylor::constant(-1.0)
    } else {
        value
    }
}
