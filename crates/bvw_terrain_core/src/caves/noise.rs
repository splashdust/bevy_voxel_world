//! Cave noise
//!
//! This module combines octaves of three-dimensional noise and applies the
//! style and warp of a cave carver. All lengths are in voxels.
//!
//! At position p = (x, y, z) with y up, octave m samples R_m·p / λ_m + o_m.
//! The transform R_m rotates x and z and divides y by the vertical stretch.
//! Each [`CaveOctave`] has a wavelength λ_m and an offset o_m derived from
//! the seed on all three axes.

use super::basis::{self, basis};
use crate::hash::{Seed, hash};
use crate::settings::Style;

/// The rotation from each octave's position to the next one's, in the
/// horizontal plane: [[0.8, −0.6], [0.6, 0.8]], the noise fields' matrix.
const ROTATION: [f64; 2] = [0.8, 0.6];

/// How far an octave's offset reaches along each axis, in lattice units.
const OFFSET_REACH: f64 = 256.0;

/// How many octaves' constants a noise works out ahead, beyond which
/// they're worked out as they're reached.
const PLANNED_OCTAVES: u64 = 64;

/// One octave of a cave carver's noise: its seed, wavelength, rotation and
/// offset, from which its position in lattice units follows.
///
/// The octave reads the [basis](basis()) under [`corners`](Self::corners)
/// at (u, v, w), where u = x·(c/λ) + z·(−s/λ) + o₀,
/// v = y·(1/(λ·stretch)) + o₁ and w = x·(s/λ) + z·(c/λ) + o₂, with (c, s)
/// its [`rotation`](Self::rotation), λ its
/// [`wavelength`](Self::wavelength) and o its [`offset`](Self::offset).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CaveOctave {
    /// The octave's seed, derived from its noise's by the octave's index.
    pub seed: Seed,
    /// The seed its lattice corners' gradients are hashed under: its
    /// seed's part 0.
    pub corners: Seed,
    /// Its horizontal wavelength: the feature size for the first octave,
    /// and each further one's the previous one's divided by the lacunarity.
    pub wavelength: f64,
    /// The cosine and sine of its rotation in the horizontal plane against
    /// the first octave: each octave's is the previous one's turned by
    /// [[0.8, −0.6], [0.6, 0.8]].
    pub rotation: [f64; 2],
    /// Its offset in lattice units along u, v and w, each from 0 to 256,
    /// hashed from its seed's parts 1, 2 and 3.
    pub offset: [f64; 3],
    /// The factors that turn a position into lattice units, less the
    /// offset: c/λ, −s/λ, s/λ, c/λ and 1/(λ·stretch).
    factors: [f64; 5],
}

impl CaveOctave {
    /// Returns the octave at `index` of a noise whose octaves derive their
    /// seeds from `parent`, with this `rotation`, `wavelength` and vertical
    /// `stretch`.
    fn new(
        parent: Seed,
        index: u64,
        rotation: [f64; 2],
        wavelength: f64,
        stretch: f64,
    ) -> Self {
        let seed = Seed(hash(parent.0, index));
        let unit = |part: u32| (seed.derive(part).0 >> 11) as f64 / (1u64 << 53) as f64;
        let [c, s] = rotation;
        Self {
            seed,
            corners: seed.derive(0),
            wavelength,
            rotation,
            offset: [
                unit(1) * OFFSET_REACH,
                unit(2) * OFFSET_REACH,
                unit(3) * OFFSET_REACH,
            ],
            factors: [
                c / wavelength,
                -s / wavelength,
                s / wavelength,
                c / wavelength,
                1.0 / (wavelength * stretch),
            ],
        }
    }

    /// Returns the octave's basis value at the position `p`, in voxels.
    pub fn at(&self, [x, y, z]: [f64; 3]) -> f64 {
        let f = &self.factors;
        let o = &self.offset;
        let u = x * f[0] + z * f[1] + o[0];
        let v = y * f[4] + o[1];
        let w = x * f[2] + z * f[3] + o[2];
        basis(self.corners, [u, v, w])
    }

    /// Returns the octave's frequency along x, y and z: the most its
    /// lattice position moves per voxel along each, summed over the
    /// lattice's axes. So a partial derivative of its basis value along an
    /// axis is at most [`basis::DERIVATIVE`] times the frequency along it.
    pub fn frequency(&self) -> [f64; 3] {
        let f = &self.factors;
        [f[0].abs() + f[2].abs(), f[4].abs(), f[1].abs() + f[3].abs()]
    }
}

/// The octaves of a noise, the first of them worked out ahead.
#[derive(Clone, Debug)]
pub(crate) struct CaveOctaves {
    /// The seed each octave derives its own from by its index.
    parent: Seed,
    /// How many octaves the noise sums.
    count: u64,
    /// What each octave's wavelength is divided by against the previous.
    lacunarity: f64,
    /// The vertical stretch.
    stretch: f64,
    /// The first octaves.
    planned: Vec<CaveOctave>,
    /// The rotation and wavelength of the octave after the planned ones.
    next: ([f64; 2], f64),
}

impl CaveOctaves {
    /// Returns the `count` octaves under `parent` whose first wavelength is
    /// `feature_size`, each further one's the previous one's divided by
    /// `lacunarity`, stretched vertically by `stretch`.
    pub(crate) fn new(
        parent: Seed,
        count: u64,
        feature_size: f64,
        lacunarity: f64,
        stretch: f64,
    ) -> Self {
        let mut octaves = Self {
            parent,
            count,
            lacunarity,
            stretch,
            planned: Vec::new(),
            next: ([1.0, 0.0], feature_size),
        };
        for index in 0..count.min(PLANNED_OCTAVES) {
            let (rotation, wavelength) = octaves.next;
            octaves.planned.push(CaveOctave::new(
                parent, index, rotation, wavelength, stretch,
            ));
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

    /// Returns every octave, from the first.
    pub(crate) fn iter(&self) -> impl Iterator<Item = CaveOctave> + '_ {
        let mut next = self.next;
        let later = (self.planned.len() as u64..self.count).map(move |index| {
            let (rotation, wavelength) = next;
            let octave =
                CaveOctave::new(self.parent, index, rotation, wavelength, self.stretch);
            next = self.after(rotation, wavelength);
            octave
        });
        self.planned.iter().copied().chain(later)
    }
}

/// Returns `n` shaped by `style`: fBm takes n, ridged 2(1 − |n|)² − 1 and
/// billow 2|n| − 1.
fn styled(style: Style, n: f64) -> f64 {
    match style {
        Style::Fbm => n,
        Style::Ridged => {
            let t = 1.0 - n.abs();
            t * t * 2.0 - 1.0
        }
        Style::Billow => n.abs() * 2.0 - 1.0,
    }
}

/// Returns the sum of `octaves` at `p`, each shaped by `style`, octave 0
/// of amplitude 1 and each further one's the previous one's times
/// `roughness`, divided by the sum of their amplitudes.
pub(crate) fn summed(
    octaves: &CaveOctaves,
    style: Style,
    roughness: f64,
    p: [f64; 3],
) -> f64 {
    let mut sum = 0.0;
    let mut amplitude = 1.0;
    let mut total = 1.0;
    for (index, octave) in octaves.iter().enumerate() {
        let n = styled(style, octave.at(p));
        if index == 0 {
            sum = n;
            continue;
        }
        amplitude *= roughness;
        sum += amplitude * n;
        total += amplitude;
    }
    sum / total
}

/// A cave carver's warp: its strength and the octaves of its three axes.
#[derive(Clone, Debug)]
pub(crate) struct CaveWarp {
    /// How far it moves the noises' positions, above 0.
    pub(crate) strength: f64,
    /// The octaves of w₁, w₂ and w₃, each an fBm of roughness 0.5 and
    /// lacunarity 2.
    pub(crate) axes: [CaveOctaves; 3],
}

impl CaveWarp {
    /// Returns `p` moved by the warp: p + strength·(w₁(p), w₂(p), w₃(p)).
    pub(crate) fn moved(&self, p: [f64; 3]) -> [f64; 3] {
        let [w1, w2, w3] =
            [0, 1, 2].map(|axis| summed(&self.axes[axis], Style::Fbm, 0.5, p));
        [
            p[0] + self.strength * w1,
            p[1] + self.strength * w2,
            p[2] + self.strength * w3,
        ]
    }

    /// Returns the fold: the strength times the most any partial
    /// derivative of any wᵢ can be per voxel, along any axis.
    pub(crate) fn fold(&self) -> f64 {
        let mut most = 0.0;
        for axis in &self.axes {
            let mut sums = [0.0; 3];
            let mut amplitude = 1.0;
            let mut total = 0.0;
            for (index, octave) in axis.iter().enumerate() {
                if index > 0 {
                    amplitude *= 0.5;
                }
                total += amplitude;
                let frequency = octave.frequency();
                for along in 0..3 {
                    sums[along] += amplitude * frequency[along];
                }
            }
            for sum in sums {
                let steepest = basis::DERIVATIVE * sum / total;
                if steepest > most {
                    most = steepest;
                }
            }
        }
        self.strength * most
    }
}
