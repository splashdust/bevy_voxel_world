//! The editable region
//!
//! This module holds [`EditableRegion`], a `bvw:paletted` region that an
//! editor changes. Its chunks share their records with the region they were
//! cloned from until one is written. A chunk holds either a record, as read
//! or as a fill writes it, or the samples written to it one by one. The
//! record of a written chunk is worked out from its samples when the region
//! is encoded.

use std::borrow::Cow;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use glam::UVec3;

use super::{CHUNK_SAMPLES, PaletteEntry, PalettedError, Record};
use crate::hint_table::ChunkHint;

/// A `bvw:paletted` region an editor changes, at any LOD level: `n³` chunks
/// of 32³ samples each, where `n` is the region edge over 32.
///
/// Each chunk holds its record behind a shared pointer. Cloning a region
/// shares the record of every chunk with the region it came from, until one
/// of them writes that chunk. So two regions tell which chunks differ with one
/// pointer comparison per chunk, reading no sample, through
/// [`changed_chunks`](Self::changed_chunks).
///
/// [`encode`](Self::encode) writes the same voxels as the same bytes. A chunk
/// no write touched keeps its record as read, byte for byte. The record of a
/// touched chunk depends on its voxels alone. So a region the crate wrote,
/// painted and painted back, encodes to its old bytes.
///
/// Positions are samples within the region, from 0 up to `32·n` on each
/// axis. At level `L`, a sample is one every `2^L` voxels.
///
/// The [`PalettedRegion`](super::PalettedRegion) of the loader is the
/// read-only form, which a game reads at its decompressed size.
#[derive(Clone)]
pub struct EditableRegion {
    chunks_per_side: u32,
    /// The record of each chunk, in chunk order `cx + n·cy + n²·cz`.
    chunks: Vec<Arc<Chunk>>,
}

/// What a chunk holds.
#[derive(Clone)]
enum Chunk {
    /// A record, as read or as written by a fill, which reads its indices
    /// in place. Its bytes are what [`EditableRegion::encode`] writes.
    Record {
        /// The bytes of the record, from its palette length to its last index.
        bytes: Box<[u8]>,
        /// The record, checked, with `indices` counted from the start of
        /// `bytes`.
        record: Record,
    },
    /// A chunk written sample by sample, whose record is worked out from its
    /// samples when the region is encoded.
    Samples(Samples),
}

/// The samples of a written chunk, each an index into a palette whose slots
/// are reused once no sample uses them.
#[derive(Clone)]
struct Samples {
    /// The entry of each slot. A slot no sample uses is free.
    palette: Vec<PaletteEntry>,
    /// How many samples use each slot.
    counts: Vec<u32>,
    /// The slot of each entry in use.
    slots: HashMap<PaletteEntry, u16>,
    /// The slots no sample uses.
    free: Vec<u16>,
    /// The slot of each sample, in sample order `x + 32·y + 1024·z`.
    indices: Box<[u16]>,
}

/// The samples in a chunk.
const SAMPLES: usize = super::SAMPLES;

impl EditableRegion {
    /// Returns a region of `chunks_per_side³` chunks with every voxel
    /// `Unset`.
    pub fn empty(chunks_per_side: u32) -> Self {
        let unset = Arc::new(Chunk::uniform(PaletteEntry::Unset));
        Self {
            chunks_per_side,
            chunks: vec![unset; chunks_per_side.pow(3) as usize],
        }
    }

    /// Decodes a part holding `chunks_per_side³` chunks, which fails as
    /// [`PalettedRegion::decode`](super::PalettedRegion::decode) says,
    /// `has_material` saying which material IDs the material table has.
    ///
    /// Each chunk keeps the bytes of its record as read. Chunks whose offsets
    /// point at one record share it.
    pub fn decode(
        bytes: &[u8],
        chunks_per_side: u32,
        has_material: impl Fn(u32) -> bool,
    ) -> Result<Self, PalettedError> {
        let (chunk_records, records) =
            super::decode_records(bytes, chunks_per_side, &has_material)?;
        let records: Vec<Arc<Chunk>> = records
            .into_iter()
            .map(|(offset, mut record)| {
                let end = record.indices + 4096 * record.width as usize;
                record.indices -= offset;
                Arc::new(Chunk::Record {
                    bytes: bytes[offset..end].into(),
                    record,
                })
            })
            .collect();
        Ok(Self {
            chunks_per_side,
            chunks: chunk_records
                .into_iter()
                .map(|record| Arc::clone(&records[record]))
                .collect(),
        })
    }

    /// Returns the chunks on each side of the region.
    pub fn chunks_per_side(&self) -> u32 {
        self.chunks_per_side
    }

    /// Returns the entry of the sample at `sample`.
    pub fn entry(&self, sample: UVec3) -> PaletteEntry {
        self.chunks[self.chunk_number(sample / CHUNK_SAMPLES)]
            .entry(sample_number(sample))
    }

    /// Writes `entry` over the sample at `sample`.
    ///
    /// Writing the entry the sample has leaves its chunk untouched, so the
    /// chunk keeps its record as read, and shared.
    pub fn set(&mut self, sample: UVec3, entry: PaletteEntry) {
        let number = self.chunk_number(sample / CHUNK_SAMPLES);
        let sample = sample_number(sample);
        if self.chunks[number].entry(sample) != entry {
            Arc::make_mut(&mut self.chunks[number])
                .samples_mut()
                .set(sample, entry);
        }
    }

    /// Writes `entry` over every sample from `samples.start` up to, but not
    /// including, `samples.end`, clamped to the region.
    ///
    /// A chunk the range covers whole becomes one uniform record, without its
    /// samples being read, and the chunks it makes share that record. A chunk
    /// whose samples in the range all have `entry` already is left untouched.
    pub fn fill(&mut self, samples: Range<UVec3>, entry: PaletteEntry) {
        let edge = UVec3::splat(self.chunks_per_side * CHUNK_SAMPLES);
        let (min, max) = (samples.start.min(edge), samples.end.min(edge));
        if !min.cmplt(max).all() {
            return;
        }
        let mut uniform: Option<Arc<Chunk>> = None;
        let (first, last) = (min / CHUNK_SAMPLES, (max - 1) / CHUNK_SAMPLES);
        for cz in first.z..=last.z {
            for cy in first.y..=last.y {
                for cx in first.x..=last.x {
                    let chunk = UVec3::new(cx, cy, cz);
                    let start = chunk * CHUNK_SAMPLES;
                    let local =
                        min.max(start) - start..max.min(start + CHUNK_SAMPLES) - start;
                    let number = self.chunk_number(chunk);
                    let held = &mut self.chunks[number];
                    if held.uniform_entry() == Some(entry) {
                        continue;
                    }
                    if local == (UVec3::ZERO..UVec3::splat(CHUNK_SAMPLES)) {
                        *held = Arc::clone(
                            uniform
                                .get_or_insert_with(|| Arc::new(Chunk::uniform(entry))),
                        );
                        continue;
                    }
                    let numbers = || samples_in(local.clone());
                    if numbers().all(|sample| held.entry(sample) == entry) {
                        continue;
                    }
                    let written = Arc::make_mut(held).samples_mut();
                    for sample in numbers() {
                        written.set(sample, entry);
                    }
                }
            }
        }
    }

    /// Returns the position, in chunks within the region, of each chunk
    /// whose record isn't shared with the same chunk of `other`, in chunk
    /// order.
    ///
    /// It compares one pointer per chunk and reads no sample. A chunk that
    /// was written and written back reads as changed, though its voxels
    /// are the same.
    ///
    /// # Panics
    ///
    /// When the regions have other numbers of chunks.
    pub fn changed_chunks<'a>(
        &'a self,
        other: &'a Self,
    ) -> impl Iterator<Item = UVec3> + 'a {
        assert_eq!(
            self.chunks_per_side, other.chunks_per_side,
            "the regions have other numbers of chunks"
        );
        let n = self.chunks_per_side;
        self.chunks
            .iter()
            .zip(&other.chunks)
            .enumerate()
            .filter(|(_, (ours, theirs))| !Arc::ptr_eq(ours, theirs))
            .map(move |(number, _)| {
                let number = number as u32;
                UVec3::new(number % n, number / n % n, number / (n * n))
            })
    }

    /// Returns whether every voxel of the region is `Unset`, from its
    /// palettes of its chunks alone.
    ///
    /// A record as read may list a palette entry no sample uses, so a region
    /// whose records do that answers `false` although every voxel is unset.
    pub fn is_unset(&self) -> bool {
        self.chunks.iter().all(|chunk| chunk.is_unset())
    }

    /// Returns the fill hint of each chunk of the region, in chunk order
    /// `cx + n·cy + n²·cz`, worked out exactly from its voxels, as the
    /// `bvw:hint-table` page asks of a writer.
    ///
    /// A chunk is uniform only when every sample is the same entry. A record
    /// as read whose palette has more than one entry has its indices read,
    /// since another writer may leave entries no sample uses. A written chunk
    /// counts the samples of each entry, so it reads none. Chunks that share
    /// a record are worked out once.
    pub fn chunk_hints(&self) -> Vec<ChunkHint> {
        let mut known: HashMap<*const Chunk, ChunkHint> = HashMap::new();
        self.chunks
            .iter()
            .map(|chunk| {
                *known
                    .entry(Arc::as_ptr(chunk))
                    .or_insert_with(|| chunk.hint())
            })
            .collect()
    }

    /// Returns the bytes of the part, before compression.
    ///
    /// The records follow the offset table in chunk order, and each
    /// byte-identical record is written once, with every chunk that has it
    /// pointing at that one copy, as the page says the writer of BVW does. A
    /// chunk no write touched keeps its record as read and is copied as bytes.
    /// The record of a touched chunk is encoded from its voxels, with its
    /// palette in the order each entry first appears in sample order.
    ///
    /// Compress the part with [`Compression::compress`](crate::Compression::compress),
    /// and hash what that gives.
    pub fn encode(&self) -> Vec<u8> {
        let mut encoded: HashMap<*const Chunk, usize> = HashMap::new();
        let mut records: Vec<Cow<'_, [u8]>> = Vec::new();
        let mut chunk_records = Vec::with_capacity(self.chunks.len());
        for chunk in &self.chunks {
            let record = *encoded.entry(Arc::as_ptr(chunk)).or_insert_with(|| {
                records.push(chunk.record_bytes());
                records.len() - 1
            });
            chunk_records.push(record);
        }

        let table = 4 * self.chunks.len();
        let mut part = vec![0; table];
        let mut offsets: Vec<Option<u32>> = vec![None; records.len()];
        let mut written: HashMap<&[u8], u32> = HashMap::new();
        for (number, record) in chunk_records.into_iter().enumerate() {
            let offset = *offsets[record].get_or_insert_with(|| {
                *written.entry(&records[record]).or_insert_with(|| {
                    let offset = part.len() as u32;
                    part.extend_from_slice(&records[record]);
                    offset
                })
            });
            part[4 * number..4 * number + 4].copy_from_slice(&offset.to_le_bytes());
        }
        part
    }

    fn chunk_number(&self, chunk: UVec3) -> usize {
        let n = self.chunks_per_side;
        (chunk.x + n * chunk.y + n * n * chunk.z) as usize
    }
}

impl Chunk {
    /// Returns a chunk every sample of which is `entry`, as its one-entry
    /// record.
    fn uniform(entry: PaletteEntry) -> Self {
        let mut bytes = vec![0x01];
        super::write_varint(&mut bytes, entry.value());
        let indices = bytes.len();
        Self::Record {
            bytes: bytes.into(),
            record: Record {
                palette: vec![entry],
                width: 0,
                indices,
            },
        }
    }

    /// Returns the samples of the chunk, turning a record into samples first.
    fn samples_mut(&mut self) -> &mut Samples {
        if let Self::Record { bytes, record } = self {
            *self = Self::Samples(Samples::of(bytes, record));
        }
        match self {
            Self::Samples(samples) => samples,
            Self::Record { .. } => unreachable!("the chunk was just made samples"),
        }
    }

    /// Returns the one entry of every sample of the chunk, if it has one,
    /// from its palette alone.
    fn uniform_entry(&self) -> Option<PaletteEntry> {
        match self {
            Self::Record { record, .. } => match record.palette[..] {
                [entry] => Some(entry),
                _ => None,
            },
            Self::Samples(samples) => match samples.slots.len() {
                1 => samples.slots.keys().next().copied(),
                _ => None,
            },
        }
    }

    fn hint(&self) -> ChunkHint {
        match self {
            Self::Record { bytes, record } => record.hint(bytes),
            Self::Samples(_) => match self.uniform_entry() {
                Some(entry) => ChunkHint::Uniform(entry),
                None => ChunkHint::Mixed,
            },
        }
    }

    fn entry(&self, sample: usize) -> PaletteEntry {
        match self {
            Self::Record { bytes, record } => record.palette[record.index(bytes, sample)],
            Self::Samples(samples) => samples.palette[samples.indices[sample] as usize],
        }
    }

    fn is_unset(&self) -> bool {
        match self {
            Self::Record { record, .. } => record
                .palette
                .iter()
                .all(|&entry| entry == PaletteEntry::Unset),
            Self::Samples(samples) => samples
                .palette
                .iter()
                .zip(&samples.counts)
                .all(|(&entry, &count)| count == 0 || entry == PaletteEntry::Unset),
        }
    }

    /// Returns the bytes of the record of the chunk: the bytes of a record as
    /// held, or bytes encoded from written samples.
    fn record_bytes(&self) -> Cow<'_, [u8]> {
        match self {
            Self::Record { bytes, .. } => Cow::Borrowed(bytes),
            Self::Samples(samples) => Cow::Owned(samples.encode()),
        }
    }
}

impl Samples {
    /// Returns the samples of `record`, whose indices are in `bytes`.
    ///
    /// An entry the palette lists twice takes one slot. An entry no sample
    /// uses leaves its slot free, since another writer may list entries a
    /// chunk doesn't use, and the hint of a chunk counts only the entries in
    /// use.
    fn of(bytes: &[u8], record: &Record) -> Self {
        let mut samples = Self {
            palette: Vec::new(),
            counts: Vec::new(),
            slots: HashMap::new(),
            free: Vec::new(),
            indices: Box::default(),
        };
        let slot_of: Vec<u16> = record
            .palette
            .iter()
            .map(|&entry| samples.slot_for(entry))
            .collect();
        samples.indices = (0..SAMPLES)
            .map(|sample| {
                let slot = slot_of[record.index(bytes, sample)];
                samples.counts[slot as usize] += 1;
                slot
            })
            .collect();
        for slot in 0..samples.palette.len() {
            if samples.counts[slot] == 0 {
                samples.slots.remove(&samples.palette[slot]);
                samples.free.push(slot as u16);
            }
        }
        samples
    }

    /// Returns the slot of `entry`, taking a free one or adding one if no
    /// sample uses it yet.
    fn slot_for(&mut self, entry: PaletteEntry) -> u16 {
        if let Some(&slot) = self.slots.get(&entry) {
            return slot;
        }
        let slot = match self.free.pop() {
            Some(slot) => {
                self.palette[slot as usize] = entry;
                slot
            }
            None => {
                self.palette.push(entry);
                self.counts.push(0);
                (self.palette.len() - 1) as u16
            }
        };
        self.slots.insert(entry, slot);
        slot
    }

    fn set(&mut self, sample: usize, entry: PaletteEntry) {
        let old = self.indices[sample];
        self.counts[old as usize] -= 1;
        if self.counts[old as usize] == 0 {
            self.slots.remove(&self.palette[old as usize]);
            self.free.push(old);
        }
        let slot = self.slot_for(entry);
        self.counts[slot as usize] += 1;
        self.indices[sample] = slot;
    }

    /// Encodes the samples as a record, with its palette in the order each
    /// entry first appears in sample order.
    fn encode(&self) -> Vec<u8> {
        let mut palette = Vec::new();
        let mut place: Vec<Option<u16>> = vec![None; self.palette.len()];
        let indices: Vec<u16> = self
            .indices
            .iter()
            .map(|&slot| {
                *place[slot as usize].get_or_insert_with(|| {
                    palette.push(self.palette[slot as usize]);
                    (palette.len() - 1) as u16
                })
            })
            .collect();
        super::encode_record(&palette, &indices)
    }
}

/// Returns the numbers of the samples of a chunk from `local.start` up to,
/// but not including, `local.end`.
fn samples_in(local: Range<UVec3>) -> impl Iterator<Item = usize> {
    (local.start.z..local.end.z).flat_map(move |z| {
        (local.start.y..local.end.y).flat_map(move |y| {
            (local.start.x..local.end.x).map(move |x| sample_number(UVec3::new(x, y, z)))
        })
    })
}

/// Returns the number of a sample within its chunk, in sample order.
fn sample_number(sample: UVec3) -> usize {
    let local = sample % CHUNK_SAMPLES;
    (local.x + CHUNK_SAMPLES * local.y + CHUNK_SAMPLES * CHUNK_SAMPLES * local.z) as usize
}
