//! Hint table encoding
//!
//! This module reads the one part of a `bvw:fill-hints` section, after
//! decompression, into a [`HintTable`]: the fill hint of each level-0 chunk,
//! region by region. The layout is described in
//! `docs/world-file-format/encodings/bvw-hint-table.md`.
//!
//! An editor writes the table back with [`HintTable::encode`], after working
//! out the hints of the regions that changed with
//! [`PalettedRegion::chunk_hints`](super::paletted::PalettedRegion::chunk_hints)
//! or [`EditableRegion::chunk_hints`](super::paletted::EditableRegion::chunk_hints).

use std::collections::HashMap;
use std::fmt;

use glam::{IVec3, UVec3};

use super::paletted::{PaletteEntry, read_varint, write_varint};
use super::part_index::{RegionIndex, RegionKey};

/// The fill hint a table gives one level-0 chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkHint {
    /// The chunk isn't uniformly one voxel.
    Mixed,
    /// Every voxel of the chunk is this entry.
    Uniform(PaletteEntry),
}

/// A decoded hint table: the hints of the chunks of each level-0 region it
/// lists, by region position.
#[derive(Clone, Debug, Default)]
pub struct HintTable {
    /// The `n³` hints of each region, in chunk order `cx + n·cy + n²·cz`.
    pub regions: HashMap<IVec3, Vec<ChunkHint>>,
}

impl HintTable {
    /// Decodes a table whose regions hold `chunks_per_side³` chunks each.
    ///
    /// The part fails when it lists a region twice, when a hint names a
    /// material ID past `u32`, or when it ends before the last hint of its
    /// last region. A region position past `i32` fails it too. Bytes after
    /// the last region are ignored, as `bvw:paletted` ignores bytes no offset
    /// reaches.
    pub fn decode(bytes: &[u8], chunks_per_side: u32) -> Result<Self, HintTableError> {
        let short = |region| HintTableError::EndsEarly { region };
        let mut at = 0;
        let count = read_varint(bytes, &mut at).ok_or(short(None))?;
        let n = chunks_per_side as usize;
        let chunks = n.pow(3);
        let mut regions = HashMap::new();
        for _ in 0..count {
            let mut axis = || {
                let zigzag = read_varint(bytes, &mut at).ok_or(short(None))?;
                let value = (zigzag >> 1) as i64 ^ -((zigzag & 1) as i64);
                i32::try_from(value).map_err(|_| HintTableError::PositionPastI32(value))
            };
            let position = IVec3::new(axis()?, axis()?, axis()?);
            let mut hints = Vec::with_capacity(chunks);
            for number in 0..chunks {
                let value = read_varint(bytes, &mut at).ok_or(short(Some(position)))?;
                hints.push(match value {
                    0 => ChunkHint::Mixed,
                    value => {
                        ChunkHint::Uniform(PaletteEntry::from_value(value - 1).ok_or(
                            HintTableError::HintPastU32 {
                                region: position,
                                chunk: UVec3::new(
                                    (number % n) as u32,
                                    (number / n % n) as u32,
                                    (number / (n * n)) as u32,
                                ),
                                hint: value,
                            },
                        )?)
                    }
                });
            }
            if regions.insert(position, hints).is_some() {
                return Err(HintTableError::RegionTwice(position));
            }
        }
        Ok(Self { regions })
    }

    /// Returns the table rebuilt for `source`, the part index of the voxels
    /// as they are now, from this table, built for them as they were.
    ///
    /// `changed` gives each level-0 region whose part changed, was added or
    /// was removed since, by position, with its new hints, worked out by
    /// `chunk_hints`, or `None` to leave it out, as for a removed region or
    /// one whose part fails to read. Every other region keeps its hints from
    /// this table, and a region `source` doesn't list at level 0 is dropped.
    ///
    /// So when this table was fresh for the voxels as they were, the result
    /// is the table a full build gives, reading only the changed regions. A
    /// region the old table left out stays out until it changes.
    pub fn rebuilt(
        &self,
        source: &RegionIndex,
        changed: impl IntoIterator<Item = (IVec3, Option<Vec<ChunkHint>>)>,
    ) -> Self {
        let listed = |position: &IVec3| {
            source.contains(&RegionKey {
                position: *position,
                level: 0,
            })
        };
        let mut regions: HashMap<IVec3, Vec<ChunkHint>> = self
            .regions
            .iter()
            .filter(|(position, _)| listed(position))
            .map(|(position, hints)| (*position, hints.clone()))
            .collect();
        for (position, hints) in changed {
            match hints {
                Some(hints) if listed(&position) => regions.insert(position, hints),
                _ => regions.remove(&position),
            };
        }
        Self { regions }
    }

    /// Returns the bytes of the table, before compression.
    ///
    /// Regions are written by z, then y, then x, so the same hints give the
    /// same bytes, whatever order they were added in. The hints of each region
    /// are written as given, which a reader takes as chunk order.
    pub fn encode(&self) -> Vec<u8> {
        let mut positions: Vec<IVec3> = self.regions.keys().copied().collect();
        positions.sort_unstable_by_key(|position| (position.z, position.y, position.x));
        let mut bytes = Vec::new();
        write_varint(&mut bytes, positions.len() as u64);
        for position in positions {
            for axis in position.to_array() {
                write_varint(&mut bytes, ((axis << 1) ^ (axis >> 31)) as u32 as u64);
            }
            for hint in &self.regions[&position] {
                write_varint(
                    &mut bytes,
                    match hint {
                        ChunkHint::Mixed => 0,
                        ChunkHint::Uniform(entry) => entry.value() + 1,
                    },
                );
            }
        }
        bytes
    }
}

/// What keeps a `bvw:hint-table` part from decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum HintTableError {
    /// The table ends before its last hint: within the hints of this
    /// region, or before the position of a region when `None`.
    EndsEarly { region: Option<IVec3> },
    /// The position of a region has this value on an axis, past an `i32`.
    PositionPastI32(i64),
    /// The hint of a chunk is past a `u32` material ID.
    HintPastU32 {
        /// The position of the region.
        region: IVec3,
        /// The position of the chunk in chunks within the region.
        chunk: UVec3,
        /// The hint, as written.
        hint: u64,
    },
    /// The table lists the region at this position twice.
    RegionTwice(IVec3),
}

impl fmt::Display for HintTableError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EndsEarly { region: None } => {
                f.write_str("The hint table ends before its last hint")
            }
            Self::EndsEarly {
                region: Some(region),
            } => write!(
                f,
                "The hint table ends before its last hint, within region {region}"
            ),
            Self::PositionPastI32(value) => write!(
                f,
                "The hint table gives a region position of {value}, past an `i32`"
            ),
            Self::HintPastU32 {
                region,
                chunk,
                hint,
            } => write!(
                f,
                "Chunk {chunk} of region {region} in the hint table: its hint {hint} is past \
                 a `u32` material ID"
            ),
            Self::RegionTwice(region) => {
                write!(f, "The hint table lists region {region} twice")
            }
        }
    }
}
