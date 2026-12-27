//! Paletted voxel encoding
//!
//! This module reads the bytes of a part after decompression into a
//! [`PalettedRegion`]: a region of voxels, chunk by chunk, each chunk with a
//! palette of its own. Decoding checks every record once, so a lookup can
//! read packed indices in place afterwards without checking anything. The
//! layout is described in `docs/world-file-format/encodings/bvw-paletted.md`.
//!
//! An editor reads a part into an [`EditableRegion`] instead, which writes
//! voxels and encodes them back, the same voxels as the same bytes. A game
//! never pays for it: the loader keeps the read-only [`PalettedRegion`].

use std::collections::HashMap;

use glam::UVec3;

use std::fmt;

use super::hint_table::ChunkHint;

mod editable;

pub use editable::EditableRegion;

/// The samples on each side of a chunk, at every LOD level.
pub const CHUNK_SAMPLES: u32 = 32;

/// The samples in a chunk.
const SAMPLES: usize = (CHUNK_SAMPLES * CHUNK_SAMPLES * CHUNK_SAMPLES) as usize;

/// The longest palette a record may have.
const MAX_PALETTE: u64 = 32768;

/// Returns the largest decompressed part size for a region of `region_edge`
/// voxels per side, capped at [`usize::MAX`].
///
/// A reader can use this bound even on a 32-bit target. A region whose
/// largest possible part exceeds the address space can still fit when
/// chunks share a record.
///
/// That is the offset table, then the longest record of each chunk: a
/// 3-byte palette length, 32768 palette entries of at most 5 bytes, and
/// 32768 indices of 16 bits.
pub fn longest_region_part(region_edge: u32) -> usize {
    let side = (region_edge / CHUNK_SAMPLES) as usize;
    let bytes_per_chunk = 4 + 3 + MAX_PALETTE as usize * 5 + SAMPLES * 2;
    side.saturating_pow(3).saturating_mul(bytes_per_chunk)
}

/// What a palette entry stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PaletteEntry {
    /// Unauthored: the file says nothing about the voxel.
    Unset,
    /// Authored emptiness.
    Air,
    /// The material with this material ID.
    Material(u32),
}

impl PaletteEntry {
    /// Returns the entry a palette varint stands for: 0 is `Unset`, 1 is
    /// `Air`, and `id + 2` is the material with material ID `id`.
    pub(crate) fn from_value(value: u64) -> Option<Self> {
        match value {
            0 => Some(Self::Unset),
            1 => Some(Self::Air),
            value => u32::try_from(value - 2).ok().map(Self::Material),
        }
    }

    /// Returns the varint value of the entry: 0 for `Unset`, 1 for `Air`,
    /// and `id + 2` for the material with material ID `id`.
    pub fn value(self) -> u64 {
        match self {
            Self::Unset => 0,
            Self::Air => 1,
            Self::Material(id) => u64::from(id) + 2,
        }
    }
}

/// One decoded `bvw:paletted` part: `n³` chunks of 32³ samples each, where
/// `n` is the region edge over 32.
///
/// It keeps the bytes of the part and reads indices from them in place, so
/// a region costs about its decompressed size. Chunks whose offsets point at
/// one record share that record, and its palette.
pub struct PalettedRegion {
    bytes: Vec<u8>,
    chunks_per_side: u32,
    /// The record of each chunk, by index into `records`, in chunk order.
    chunk_records: Vec<usize>,
    records: Vec<Record>,
}

/// A chunk record, checked.
#[derive(Clone)]
struct Record {
    palette: Vec<PaletteEntry>,
    /// The width of an index in bits: 0, 1, 2, 4, 8 or 16.
    width: u32,
    /// Where the indices start in the part.
    indices: usize,
}

impl PalettedRegion {
    /// Decodes a part holding `chunks_per_side³` chunks.
    ///
    /// The part fails when an offset or a record runs past its end, a palette
    /// length is outside 1 to 32768, a palette entry is not a `u32` material
    /// ID, an index is past the end of its palette, or `has_material` says the
    /// material table lacks a material ID. Bytes no offset reaches are
    /// ignored.
    ///
    /// It costs a pass over every index of each record whose palette length
    /// isn't `2^w` for its index width `w`, since only those can hold an index
    /// past the end. A palette of 8 entries has 4-bit indices, for example,
    /// which reach up to 15.
    pub fn decode(
        bytes: Vec<u8>,
        chunks_per_side: u32,
        has_material: impl Fn(u32) -> bool,
    ) -> Result<Self, PalettedError> {
        let (chunk_records, records) =
            decode_records(&bytes, chunks_per_side, &has_material)?;
        let records = records.into_iter().map(|(_, record)| record).collect();
        Ok(Self {
            bytes,
            chunks_per_side,
            chunk_records,
            records,
        })
    }

    /// Returns the record of the chunk at `chunk`, its position in chunks
    /// within the region. Chunks that share a record give the same one.
    pub fn record_of(&self, chunk: UVec3) -> usize {
        let n = self.chunks_per_side;
        self.chunk_records[(chunk.x + n * chunk.y + n * n * chunk.z) as usize]
    }

    /// Returns the palette of `record`.
    pub fn palette(&self, record: usize) -> &[PaletteEntry] {
        &self.records[record].palette
    }

    /// Returns the palette index of the sample at `sample` in `record`,
    /// where each coordinate of `sample` is below 32.
    pub fn index(&self, record: usize, sample: UVec3) -> usize {
        let record = &self.records[record];
        let sample = (sample.x + CHUNK_SAMPLES * sample.y + 1024 * sample.z) as usize;
        record.index(&self.bytes, sample)
    }

    /// Returns the fill hint of each chunk of the region, in chunk order
    /// `cx + n·cy + n²·cz`, worked out exactly from its voxels, as the
    /// `bvw:hint-table` page asks of a writer.
    ///
    /// A chunk is uniform only when every sample is the same entry. A record
    /// whose palette has more than one entry has its indices read, since
    /// another writer may leave entries no sample uses. Chunks that share a
    /// record are worked out once.
    pub fn chunk_hints(&self) -> Vec<ChunkHint> {
        let hints: Vec<ChunkHint> = self
            .records
            .iter()
            .map(|record| record.hint(&self.bytes))
            .collect();
        self.chunk_records
            .iter()
            .map(|&record| hints[record])
            .collect()
    }

    /// Returns the entry of the sample at `sample`, its position in samples
    /// within the region.
    #[cfg(test)]
    pub fn entry_at(&self, sample: UVec3) -> PaletteEntry {
        let record = self.record_of(sample / CHUNK_SAMPLES);
        self.palette(record)[self.index(record, sample % CHUNK_SAMPLES)]
    }
}

/// Decodes the offset table and every record it reaches, for a part of
/// `chunks_per_side³` chunks, as [`PalettedRegion::decode`] says.
///
/// Returns the record of each chunk in chunk order, by index into the
/// records, and each record with the offset it starts at. Chunks whose
/// offsets are equal share one record.
#[allow(clippy::type_complexity)]
fn decode_records(
    bytes: &[u8],
    chunks_per_side: u32,
    has_material: &impl Fn(u32) -> bool,
) -> Result<(Vec<usize>, Vec<(usize, Record)>), PalettedError> {
    let chunks = chunks_per_side.pow(3) as usize;
    let table = bytes
        .get(..chunks * 4)
        .ok_or(PalettedError::OffsetTablePastEnd {
            table: chunks * 4,
            part: bytes.len(),
        })?;
    let offsets: Vec<usize> = table
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&offset| u32::from_le_bytes(offset) as usize)
        .collect();

    let n = chunks_per_side as usize;
    let mut records = Vec::new();
    let mut record_at = HashMap::new();
    let mut chunk_records = Vec::with_capacity(chunks);
    for (number, offset) in offsets.into_iter().enumerate() {
        let record = match record_at.get(&offset) {
            Some(&record) => record,
            None => {
                let chunk = UVec3::new(
                    (number % n) as u32,
                    (number / n % n) as u32,
                    (number / (n * n)) as u32,
                );
                let record = Record::decode(bytes, offset, has_material)
                    .map_err(|fault| PalettedError::Chunk { chunk, fault })?;
                records.push((offset, record));
                record_at.insert(offset, records.len() - 1);
                records.len() - 1
            }
        };
        chunk_records.push(record);
    }
    Ok((chunk_records, records))
}

impl Record {
    fn decode(
        bytes: &[u8],
        offset: usize,
        has_material: &impl Fn(u32) -> bool,
    ) -> Result<Self, ChunkFault> {
        let past_end = || ChunkFault::PastEnd {
            offset,
            part: bytes.len(),
        };
        let mut at = offset;
        let length = read_varint(bytes, &mut at).ok_or_else(past_end)?;
        if !(1..=MAX_PALETTE).contains(&length) {
            return Err(ChunkFault::PaletteLength(length));
        }
        let mut palette = Vec::with_capacity(length as usize);
        for _ in 0..length {
            let value = read_varint(bytes, &mut at).ok_or_else(past_end)?;
            let entry =
                PaletteEntry::from_value(value).ok_or(ChunkFault::PaletteValue(value))?;
            if let PaletteEntry::Material(id) = entry
                && !has_material(id)
            {
                return Err(ChunkFault::UnknownMaterial(id));
            }
            palette.push(entry);
        }

        let width = index_width(palette.len());
        let index_bytes = 4096 * width as usize;
        if bytes.len() < at + index_bytes {
            return Err(past_end());
        }
        let record = Self {
            palette,
            width,
            indices: at,
        };
        if 1usize << width != record.palette.len() {
            let past_palette = (0..SAMPLES).find_map(|sample| {
                let index = record.index(bytes, sample);
                (index >= record.palette.len()).then_some((sample, index))
            });
            if let Some((sample, index)) = past_palette {
                return Err(ChunkFault::IndexPastPalette {
                    sample: UVec3::new(
                        sample as u32 % CHUNK_SAMPLES,
                        sample as u32 / CHUNK_SAMPLES % CHUNK_SAMPLES,
                        sample as u32 / (CHUNK_SAMPLES * CHUNK_SAMPLES),
                    ),
                    index,
                    palette: record.palette.len(),
                });
            }
        }
        Ok(record)
    }

    /// Returns the fill hint of the record, reading its indices in `bytes` when
    /// its palette has more than one entry.
    fn hint(&self, bytes: &[u8]) -> ChunkHint {
        let first = self.palette[self.index(bytes, 0)];
        let uniform = self.palette.len() == 1
            || (1..SAMPLES)
                .all(|sample| self.palette[self.index(bytes, sample)] == first);
        if uniform {
            ChunkHint::Uniform(first)
        } else {
            ChunkHint::Mixed
        }
    }

    /// Reads the index of `sample`, in sample order `x + 32·y + 1024·z`.
    fn index(&self, bytes: &[u8], sample: usize) -> usize {
        match self.width {
            0 => 0,
            16 => {
                let at = self.indices + 2 * sample;
                u16::from_le_bytes([bytes[at], bytes[at + 1]]) as usize
            }
            width => {
                let bit = sample * width as usize;
                let byte = bytes[self.indices + bit / 8];
                ((u32::from(byte) >> (bit % 8)) & ((1 << width) - 1)) as usize
            }
        }
    }
}

/// What keeps a `bvw:paletted` part from decoding.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PalettedError {
    /// The offset table runs past the end of the part.
    OffsetTablePastEnd {
        /// The bytes the offset table takes.
        table: usize,
        /// The bytes of the part.
        part: usize,
    },
    /// The record of a chunk is wrong. A record that several chunks share
    /// is named by the first of them in chunk order.
    Chunk {
        /// The position of the chunk in chunks within the region.
        chunk: UVec3,
        /// What is wrong with its record.
        fault: ChunkFault,
    },
}

impl fmt::Display for PalettedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OffsetTablePastEnd { table, part } => write!(
                f,
                "The part's offset table runs past its end: the table takes {table} bytes, \
                 and the part has {part}"
            ),
            Self::Chunk { chunk, fault } => write!(f, "Chunk {chunk}: {fault}"),
        }
    }
}

/// What is wrong with the record of a chunk of a `bvw:paletted` part.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ChunkFault {
    /// The record runs past the end of the part.
    PastEnd {
        /// Where the offset of the chunk says the record starts.
        offset: usize,
        /// The bytes of the part.
        part: usize,
    },
    /// The length of the palette is outside 1 to 32768.
    PaletteLength(u64),
    /// A palette value is past a `u32` material ID.
    PaletteValue(u64),
    /// The palette names a material ID that the material table lacks.
    UnknownMaterial(u32),
    /// An index is past the end of the palette.
    IndexPastPalette {
        /// The first sample whose index is past it, its position within the
        /// chunk.
        sample: UVec3,
        /// The index of the sample.
        index: usize,
        /// The length of the palette.
        palette: usize,
    },
}

impl fmt::Display for ChunkFault {
    /// Says what is wrong as a clause, which goes after the name of the chunk.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PastEnd { offset, part } => write!(
                f,
                "its record, at byte {offset}, runs past the part's end at {part} bytes"
            ),
            Self::PaletteLength(length) => {
                write!(f, "its palette has {length} entries, outside 1 to 32768")
            }
            Self::PaletteValue(value) => {
                write!(f, "its palette value {value} is past a `u32` material ID")
            }
            Self::UnknownMaterial(id) => write!(
                f,
                "its palette names material ID {id}, which the material table lacks"
            ),
            Self::IndexPastPalette {
                sample,
                index,
                palette,
            } => write!(
                f,
                "the index of its sample {sample} is {index}, past its palette of {palette} \
                 entries"
            ),
        }
    }
}

/// Returns the narrowest of 0, 1, 2, 4, 8 and 16 bits that holds an index
/// into a palette of `length` entries.
pub(crate) fn index_width(length: usize) -> u32 {
    match length {
        1 => 0,
        2 => 1,
        3..=4 => 2,
        5..=16 => 4,
        17..=256 => 8,
        _ => 16,
    }
}

/// Reads an unsigned LEB128 varint at `at`, and moves `at` past it.
///
/// Returns `None` when the bytes run out first, or when the value doesn't
/// fit in a `u64`.
pub(crate) fn read_varint(bytes: &[u8], at: &mut usize) -> Option<u64> {
    let mut value = 0u64;
    for shift in (0..64).step_by(7) {
        let byte = *bytes.get(*at)?;
        *at += 1;
        let low = u64::from(byte & 0x7f);
        if shift == 63 && low > 1 {
            return None;
        }
        value |= low << shift;
        if byte & 0x80 == 0 {
            return Some(value);
        }
    }
    None
}

/// Writes `value` as an unsigned LEB128 varint, in its shortest form.
pub(crate) fn write_varint(bytes: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        bytes.push((value & 0x7f) as u8 | 0x80);
        value >>= 7;
    }
    bytes.push(value as u8);
}

/// Encodes a chunk record of `palette` and `indices`, one index per sample
/// in sample order, packed at the narrowest width that holds them.
pub(crate) fn encode_record(palette: &[PaletteEntry], indices: &[u16]) -> Vec<u8> {
    let mut record = Vec::new();
    write_varint(&mut record, palette.len() as u64);
    for entry in palette {
        write_varint(&mut record, entry.value());
    }
    let width = index_width(palette.len()) as usize;
    if width == 16 {
        for index in indices {
            record.extend(index.to_le_bytes());
        }
    } else if width > 0 {
        let mut packed = vec![0u8; 4096 * width];
        for (sample, &index) in indices.iter().enumerate() {
            let bit = sample * width;
            packed[bit / 8] |= (index as u8) << (bit % 8);
        }
        record.extend(packed);
    }
    record
}
