//! Coarse copies of the voxels
//!
//! This module finds the `bvw:coarse-voxels` section a reader uses for the
//! voxels of a source section, reads its `levels` attribute, and turns its
//! part index into a [`CoarseIndex`], which says which stored level answers
//! a chunk at each LOD level. The parts themselves are `bvw:paletted`, which
//! [`paletted`](super::paletted) decodes at any level.
//!
//! A reader that finds no usable copies says why in [`MissingCopies`]: a
//! file without them still reads exactly, from finer levels, but far chunks
//! then need many more fetches.
//!
//! A writer builds the copies with [`build_part`], from the stored level below
//! each, or patches the parts of a fresh copy with [`patch_part`] after the
//! voxels change, reading only the level-0 regions that changed. Both are pure:
//! the caller fetches and decodes the parts, and encodes, compresses and hashes
//! what they give. A patched part has the bytes a full build of the same voxels
//! gives, since a chunk the patch doesn't write keeps its record, and a written
//! one is encoded from its samples alone.

use std::collections::HashMap;
use std::fmt;
use std::ops::Range;

use glam::{I64Vec3, IVec3, UVec3};

use super::ObjectRef;
use super::derived::{Derivation, DerivedRole};
use super::manifest::{Manifest, SectionEntry};
use super::paletted::{CHUNK_SAMPLES, EditableRegion, PaletteEntry};
use super::part_index::{RegionIndex, RegionKey};

/// The coarse copies of a source section, with its part index read.
#[derive(Clone, Debug, Default)]
pub struct CoarseIndex {
    /// The stored levels above 0, from finest to coarsest.
    levels: Vec<u8>,
    /// The parts at the stored levels. Parts at any other level are left
    /// out.
    pub parts: HashMap<RegionKey, ObjectRef>,
}

impl CoarseIndex {
    /// Keeps the parts of `index` at the stored levels `levels`.
    ///
    /// A writer lists parts only at the levels `levels` names. A part at any
    /// other level is never read, since no key could be sure of finding the
    /// parts beside it at that level.
    pub fn new(levels: Vec<u8>, index: RegionIndex) -> Self {
        let parts = index
            .parts()
            .filter(|(key, _)| levels.contains(&key.level))
            .collect();
        Self { levels, parts }
    }

    /// Returns the coarsest stored level at or below `level`, which answers
    /// a chunk at `level` exactly. Level 0 is always stored, in the source.
    pub fn stored_level(&self, level: u8) -> u8 {
        self.levels
            .iter()
            .copied()
            .filter(|&stored| stored <= level)
            .max()
            .unwrap_or(0)
    }
}

/// Why a reader reads no coarse copies of a source section.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MissingCopies {
    /// The manifest lists no coarse copies of the section.
    Absent,
    /// Every coarse copy of the section was built from an older revision of
    /// its voxels.
    Stale,
    /// The coarse copies are fresh, and this reader can't use them: their
    /// form is unknown, their `levels` are malformed, or their part index
    /// failed.
    Unusable,
    /// The coarse copies are fresh, and store no copy at this level, which
    /// a chunk reads.
    LacksLevel(u8),
}

impl fmt::Display for MissingCopies {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Absent => "it has no coarse copies of its voxels",
            Self::Stale => "its coarse copies are stale, since its voxels changed after they were built",
            Self::Unusable => "its coarse copies can't be read",
            Self::LacksLevel(level) => {
                return write!(f, "its coarse copies store no copy at level {level}");
            }
        })
    }
}

/// Returns the stored levels the `levels` attribute of `entry` lists, from
/// finest to coarsest, or `None` when the attribute is missing or isn't an
/// array of levels from 1 to 30.
fn levels_of(entry: &SectionEntry) -> Option<Vec<u8>> {
    let mut levels = entry
        .attributes()
        .get("levels")?
        .as_array()?
        .iter()
        .map(|level| {
            level
                .as_u64()
                .and_then(|level| u8::try_from(level).ok())
                .filter(|level| (1..=30).contains(level))
        })
        .collect::<Option<Vec<u8>>>()?;
    levels.sort_unstable();
    levels.dedup();
    Some(levels)
}

impl Manifest {
    /// Returns the coarse copies this reader reads for the voxels of section
    /// `source`, with their stored levels: the first fresh
    /// `bvw:coarse-voxels` section built from it alone, on its grid, in a
    /// form this reader can use. Returns why there are none otherwise.
    pub fn coarse_copies_for(
        &self,
        source: u64,
    ) -> Result<(&SectionEntry, Vec<u8>), MissingCopies> {
        let source_grid = self
            .sections
            .iter()
            .find(|entry| entry.id == source)
            .and_then(SectionEntry::grid);
        let copies: Vec<&SectionEntry> = self
            .sections
            .iter()
            .filter(|entry| {
                matches!(
                    entry.derivation,
                    Some(Derivation {
                        role: Some(DerivedRole::CoarseCopies),
                        ..
                    })
                ) && entry.sources()[0].section == source
            })
            .collect();
        let fresh: Vec<&SectionEntry> = copies
            .iter()
            .copied()
            .filter(|entry| entry.derivation.is_some_and(|derived| derived.fresh))
            .collect();
        if copies.is_empty() {
            return Err(MissingCopies::Absent);
        }
        if fresh.is_empty() {
            return Err(MissingCopies::Stale);
        }
        fresh
            .into_iter()
            .filter(|entry| entry.blockers().is_empty())
            .filter(|entry| self.grid_of(entry) == source_grid)
            .find_map(|entry| Some((entry, levels_of(entry)?)))
            .ok_or(MissingCopies::Unusable)
    }
}

/// Builds the part of the coarse region `key` in full, from `finer`, the
/// parts of the stored level below it that lie beneath it, in a file whose
/// level-0 regions span `region_edge` voxels.
///
/// Level 1 is built from level 0, and each higher level from the stored
/// level below it, which answers it exactly. Each sample is point-sampled,
/// as the `bvw:coarse-voxels` page says: the sample of the finer part at
/// the position of the sample, or `Unset` where no part of `finer` lies, since
/// an unlisted region is all `Unset`. A part of `finer` that doesn't lie
/// beneath `key` is ignored.
///
/// Returns `None` when no part of `finer` lies beneath `key`, since a writer
/// lists a coarse region only when the source lists a level-0 region under
/// it. Encode what it returns with [`EditableRegion::encode`].
///
/// # Panics
///
/// When a part of `finer` isn't at a level below that of `key`.
pub fn build_part<'a>(
    key: RegionKey,
    finer: impl IntoIterator<Item = (RegionKey, &'a EditableRegion)>,
    region_edge: u32,
) -> Option<EditableRegion> {
    let mut part: Option<EditableRegion> = None;
    for (finer_key, finer) in finer {
        assert!(
            finer_key.level < key.level,
            "a coarse part is built from a finer level"
        );
        if !lies_beneath(finer_key, key) {
            continue;
        }
        let part = part
            .get_or_insert_with(|| EditableRegion::empty(region_edge / CHUNK_SAMPLES));
        resample(part, key, finer_key, Some(finer), region_edge);
    }
    part
}

/// Patches `old`, the part of the coarse region `key` in a fresh copy, for
/// the level-0 regions beneath it that changed since, in a file whose
/// level-0 regions span `region_edge` voxels. `old` is `None` when the copy
/// has no part at `key`.
///
/// `changed` gives each level-0 region whose part changed, was added or was
/// removed, by position, with its part as it is now, or `None` when it was
/// removed. Only the samples inside a changed region are sampled again, from
/// its part, or set `Unset` where it was removed, so no unchanged level-0
/// region is read. A changed region that holds no sample at the level of `key`,
/// or doesn't lie beneath `key`, leaves the part as it is. A chunk the patch
/// writes no new voxel to keeps its record as read.
///
/// `source` is the part index of the voxels as they are now. Returns `None`
/// when it lists no level-0 region beneath `key`, so the copy drops the
/// part, and an empty part to patch when `old` is `None` and it lists one,
/// as when the first is added. So patching a fresh copy for every change
/// gives the parts a full build of the voxels as they are now gives, byte
/// for byte, when the copy was written by this crate. It reads every key of
/// `source` to tell whether one lies beneath `key`.
///
/// # Panics
///
/// When `key` is at level 0.
pub fn patch_part<'a>(
    old: Option<EditableRegion>,
    key: RegionKey,
    changed: impl IntoIterator<Item = (IVec3, Option<&'a EditableRegion>)>,
    source: &RegionIndex,
    region_edge: u32,
) -> Option<EditableRegion> {
    assert!(key.level > 0, "a coarse part is above level 0");
    let level_0 = |position| RegionKey { position, level: 0 };
    let listed = source
        .keys()
        .any(|listed| listed.level == 0 && lies_beneath(listed, key));
    if !listed {
        return None;
    }
    let mut part =
        old.unwrap_or_else(|| EditableRegion::empty(region_edge / CHUNK_SAMPLES));
    for (position, region) in changed {
        if lies_beneath(level_0(position), key) {
            resample(&mut part, key, level_0(position), region, region_edge);
        }
    }
    Some(part)
}

/// Returns whether the region `finer`, at a level below that of `key`, lies
/// beneath the region `key`.
fn lies_beneath(finer: RegionKey, key: RegionKey) -> bool {
    let level = i32::from(key.level.min(30));
    (finer.position >> level) << level == key.position
}

/// Samples `part`, the part of the coarse region `key`, again where the
/// finer region `finer_key` lies, from `finer`, its part, or `Unset` when it
/// has none.
fn resample(
    part: &mut EditableRegion,
    key: RegionKey,
    finer_key: RegionKey,
    finer: Option<&EditableRegion>,
    region_edge: u32,
) {
    let edge = i64::from(region_edge);
    let (level, finer_level) = (u32::from(key.level), u32::from(finer_key.level));
    // The first voxel of the finer region, from that of the coarse region.
    let offset = (finer_key.position.as_i64vec3() - key.position.as_i64vec3()) * edge;
    let ceil_samples = |voxel: I64Vec3| {
        let spacing = I64Vec3::splat(1 << level);
        -(-voxel).div_euclid(spacing)
    };
    let within = |samples: I64Vec3| samples.clamp(I64Vec3::ZERO, I64Vec3::splat(edge));
    let samples: Range<UVec3> = within(ceil_samples(offset)).as_uvec3()
        ..within(ceil_samples(offset + (edge << finer_level))).as_uvec3();
    if !samples.start.cmplt(samples.end).all() {
        return;
    }
    let Some(finer) = finer else {
        part.fill(samples, PaletteEntry::Unset);
        return;
    };
    for z in samples.start.z..samples.end.z {
        for y in samples.start.y..samples.end.y {
            for x in samples.start.x..samples.end.x {
                let sample = UVec3::new(x, y, z);
                let voxel = (sample.as_i64vec3() << level) - offset;
                part.set(sample, finer.entry((voxel >> finer_level).as_uvec3()));
            }
        }
    }
}
