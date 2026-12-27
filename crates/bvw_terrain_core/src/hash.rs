//! Terrain seeds and hashing
//!
//! This module derives seeds from stable keys and supplies [`hash`] for
//! choices such as lattice gradients and material probabilities. Fixed-width
//! integers and wrapping arithmetic keep those choices identical on platforms
//! with different pointer widths.
//!
//! # Seeds
//!
//! Seeds derive from stable keys, never from a position in a list, so that
//! renaming, reordering or inserting an item changes no voxel. A noise
//! field, an erosion step, a cave carver and a cue map each have a seed
//! number, and a piece's [effective seed](Seed::effective) is the hash of
//! the terrain seed and that number. Its octaves, axes and other parts each
//! [derive](Seed::derive) a seed from that by their index. So changing the
//! terrain seed changes every piece's seed, and changing a seed number
//! changes only its own piece's.

use crate::settings::{CaveCarver, CueMap, ErosionStep, NoiseField, TerrainSeed};

/// The golden ratio's fraction in 64 bits, which keeps a zero seed and word
/// from hashing to zero.
const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;

/// An odd multiplier that spreads a word's low bits over all 64 before it's
/// mixed in.
const SPREAD: u64 = 0xd6e8_feb8_6659_fd93;

/// Returns the hash of `word` mixed into `seed`.
///
/// A word is read by its value as a 64-bit two's complement integer, so
/// `-1i32`, `-1i64` and `u64::MAX` hash alike, and so do `7u32` and `7i32`.
/// A list of words hashes as a chain, `hash(hash(seed, x), z)`, in a fixed
/// order. The mix is the finaliser of SplitMix64, a bijection on 64 bits.
pub fn hash(seed: u64, word: impl FixedWidth) -> u64 {
    mix(seed.wrapping_add(GOLDEN) ^ word.word().wrapping_mul(SPREAD))
}

/// Mixes the bits of `z`: SplitMix64's finaliser, Stafford's Mix13.
fn mix(z: u64) -> u64 {
    let z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The integers [`hash`] takes: `i32`, `u32`, `i64` and `u64`, whose widths
/// are the same on every platform.
pub trait FixedWidth: sealed::Sealed {
    /// Returns the integer as a 64-bit word: sign-extended if it's signed.
    fn word(self) -> u64;
}

impl FixedWidth for i32 {
    fn word(self) -> u64 {
        i64::from(self) as u64
    }
}

impl FixedWidth for u32 {
    fn word(self) -> u64 {
        u64::from(self)
    }
}

impl FixedWidth for i64 {
    fn word(self) -> u64 {
        self as u64
    }
}

impl FixedWidth for u64 {
    fn word(self) -> u64 {
        self
    }
}

mod sealed {
    /// Keeps [`FixedWidth`](super::FixedWidth) to the four integers it's
    /// implemented for, so that no `usize` reaches the hash.
    pub trait Sealed {}
    impl Sealed for i32 {}
    impl Sealed for u32 {}
    impl Sealed for i64 {}
    impl Sealed for u64 {}
}

/// A seed that a piece of a terrain, or a part of one, draws its noise
/// from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Seed(pub u64);

impl Seed {
    /// Returns the effective seed of a piece of the terrain whose seed
    /// number is `seed_number`: the hash of the terrain seed and that
    /// number.
    pub fn effective(terrain: TerrainSeed, seed_number: u32) -> Self {
        Self(hash(terrain.0, seed_number))
    }

    /// Returns the seed of this seed's part at `index`, such as an octave or
    /// an axis of a warp: the hash of this seed and the index.
    pub fn derive(self, index: u32) -> Self {
        Self(hash(self.0, index))
    }
}

impl NoiseField {
    /// Returns the field's effective seed under the terrain seed `terrain`.
    pub fn effective_seed(&self, terrain: TerrainSeed) -> Seed {
        Seed::effective(terrain, self.seed)
    }
}

impl ErosionStep {
    /// Returns the step's effective seed under the terrain seed `terrain`.
    pub fn effective_seed(&self, terrain: TerrainSeed) -> Seed {
        Seed::effective(terrain, self.seed)
    }
}

impl CaveCarver {
    /// Returns the carver's effective seed under the terrain seed
    /// `terrain`.
    pub fn effective_seed(&self, terrain: TerrainSeed) -> Seed {
        Seed::effective(terrain, self.seed)
    }
}

impl CueMap {
    /// Returns the cue map's effective seed under the terrain seed
    /// `terrain`.
    pub fn effective_seed(&self, terrain: TerrainSeed) -> Seed {
        Seed::effective(terrain, self.seed)
    }
}
