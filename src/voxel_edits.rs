//! Every voxel edit of a voxel world, kept until it is cleared or forgotten,
//! and which chunks each voxel edit makes stale.
//!
//! Voxel edits can be set from systems running in parallel, and are committed
//! once a frame. The module reads no Bevy world state, so it can be tested
//! with plain values.
//!
//! The edits of each level-0 chunk live in a [`Bucket`] with the chunk's edit
//! sequence: how many of the chunk's voxel edits have ever changed in a
//! commit. A bucket starts as a map from position to voxel and turns into an
//! array of every voxel in the chunk once it holds many edits, so that setting
//! most of a chunk, as an animation does every frame, costs an array write per
//! voxel rather than a hash map insert. A commit that leaves an array few
//! edits turns it back into a map.
//!
//! A commit reports a [`ChangeSet`] per level-0 chunk whose edits changed: the
//! voxels whose committed edit changed, with their new edits. The chunk
//! lifecycle marks the chunks they reach stale through
//! [`ChangeSet::stale_boxes`], light reads the voxels themselves, and each
//! set becomes the chunk's [`EditDelta`](crate::prelude::EditDelta) in the
//! commit's message.
//!
//! Edit deltas applied from another world join the pending edits in the
//! order they arrive among the voxels set, and assign the chunk's edit
//! sequence rather than count towards it. A full delta marks the chunk's
//! pending bucket replaced: the commit then drops the chunk's committed edits
//! that the bucket lacks, and reports them as removed.
//!
//! A clear takes the same path. It marks the pending bucket of each chunk it
//! reaches replaced, filled with the chunk's committed edits under those set
//! earlier in the frame, less the edits in its box. Forgetting is immediate
//! instead: it drops every bucket with its edit sequence, and hands the
//! removed edits to the next commit apart from its change sets, since no
//! other world hears of them.
//!
//! Buckets are kept by grid and level-0 chunk, and a clear or a forget acts
//! on one grid. The methods that name no grid act on the world's.
//!
//! A sub-grid has no generator, so its edits are exactly its solid voxels.
//! A voxel that isn't solid, set in a sub-grid's pending bucket, removes the
//! edit there: the commit drops the committed edit, if there is one, and
//! reports it removed, without replacing the chunk's other edits. A
//! sub-grid's committed buckets each keep the box around their edits, so
//! the box around all of a sub-grid's solids reads one box per chunk.
//!
//! With the `dislodged_fragments` feature, a world that detects dislodged
//! fragments also records where each change came from, a [`ChangeOrigin`]:
//! a local set or clear, or an applied delta or a forget. Only local changes
//! start a fragment check. A world that doesn't detect them records nothing.

use std::{
    marker::PhantomData,
    sync::{Arc, Mutex, RwLock, RwLockReadGuard},
};

#[cfg(any(feature = "light_propagation", feature = "dislodged_fragments"))]
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(feature = "dislodged_fragments")]
use bevy::platform::collections::HashSet;
use bevy::{math::I64Vec3, platform::collections::HashMap, prelude::*};

use crate::{
    chunk::{chunk_containing, ChunkKey, CHUNK_SIZE_I},
    configuration::LodLevel,
    edits::{
        voxel_index, voxel_local, EditDelta, EditGap, Voxels as DeltaVoxels, CHUNK_VOXELS,
    },
    grid::{GridId, GridKey, GridTable},
    voxel::WorldVoxel,
};

type Voxels<I> = HashMap<IVec3, WorldVoxel<I>>;

/// A bucket holding this many edits turns from a map into an array.
///
/// The array takes the same memory however few edits it holds, and a commit
/// compares every one of its slots; the map takes memory per edit and hashes
/// each read and write. This is about where the two take the same memory, so
/// a chunk with fewer edits stays a map and one with more is as small as an
/// array.
const DENSE_AT: usize = 2048;

/// An array bucket that a commit leaves holding fewer edits than this turns
/// back into a map.
///
/// Only a commit that replaces a chunk's edits, a clear or an applied full
/// delta, can leave fewer. Half of [`DENSE_AT`] keeps a chunk whose edits
/// hover around that count from turning back and forth every commit.
const SPARSE_BELOW: usize = DENSE_AT / 2;

/// A chunk with more changed voxels than this in one commit is marked stale as
/// the one box around them, rather than voxel by voxel.
///
/// Marking voxel by voxel finds exactly the chunks whose padding reaches a
/// changed voxel, but its cost grows with the voxels. The box costs the same
/// however many voxels it holds, and can mark a neighbouring chunk that none
/// of the voxels reach, which then updates for nothing.
const BOXED_AT: usize = 64;

/// The voxel edits of one level-0 chunk, with its edit sequence.
#[derive(Clone)]
pub(crate) struct Bucket<I> {
    /// The chunk's minimum voxel.
    min: IVec3,
    store: Store<I>,
    /// The chunk's edit sequence. Only committed buckets keep it.
    seq: u64,
    /// Whether the commit replaces the chunk's committed edits with this
    /// bucket's, rather than setting this bucket's over them. Only pending
    /// buckets keep it.
    replaced: bool,
    /// The edit sequence that the last edit delta applied since the last
    /// commit assigned. Only pending buckets keep it.
    assigned: Option<Assigned>,
    /// The box around the bucket's edits, both corners inclusive, or `None`
    /// for a bucket with none. Only a sub-grid's committed buckets keep it,
    /// for [`VoxelEdits::solid_bounds_in`].
    #[cfg(feature = "sub_grids")]
    solids: Option<(IVec3, IVec3)>,
    /// What edit deltas applied since the last commit changed, in a world
    /// that records it. Only pending buckets keep it.
    #[cfg(feature = "dislodged_fragments")]
    applied: Option<Box<AppliedVoxels>>,
}

/// What applied edit deltas changed in a pending bucket, so its commit can
/// tell their changes from local ones.
#[cfg(feature = "dislodged_fragments")]
#[derive(Clone, Default)]
struct AppliedVoxels {
    /// The positions an applied delta set that no local set has set since.
    set: HashSet<IVec3>,
    /// Whether an applied full delta replaced the chunk's edits. An edit
    /// removed from the chunk was then removed by that delta, unless a clear
    /// after it covers the position.
    replaced: bool,
    /// The boxes cleared since that full delta, both corners inclusive.
    cleared: Vec<(IVec3, IVec3)>,
}

#[cfg(feature = "dislodged_fragments")]
impl AppliedVoxels {
    /// Whether a local edit made the change to `voxel` at `position`, where
    /// `None` is a removed edit.
    fn is_local<I>(&self, position: IVec3, voxel: &Option<WorldVoxel<I>>) -> bool {
        match voxel {
            Some(_) => !self.set.contains(&position),
            None => {
                !self.replaced
                    || self.cleared.iter().any(|(min, max)| {
                        position.cmpge(*min).all() && position.cmple(*max).all()
                    })
            }
        }
    }
}

/// The edit sequence an applied edit delta assigned to a pending bucket.
#[derive(Clone, Copy)]
struct Assigned {
    /// The delta's edit sequence.
    seq: u64,
    /// How many voxels local sets have changed in the bucket since.
    sets_after: u64,
}

#[derive(Clone)]
enum Store<I> {
    Sparse(Voxels<I>),
    Dense {
        /// `CHUNK_VOXELS` slots, by [`voxel_index`].
        voxels: Box<[Option<WorldVoxel<I>>]>,
        /// How many slots are set.
        count: usize,
    },
}

impl<I> Bucket<I> {
    /// Whether the bucket holds no edit, as one left by a clear does.
    #[inline]
    fn is_empty(&self) -> bool {
        match &self.store {
            Store::Sparse(voxels) => voxels.is_empty(),
            Store::Dense { count, .. } => *count == 0,
        }
    }
}

impl<I: Copy + PartialEq> Bucket<I> {
    fn new(chunk_pos: IVec3) -> Self {
        Self {
            min: chunk_pos * CHUNK_SIZE_I,
            store: Store::Sparse(Voxels::default()),
            seq: 0,
            replaced: false,
            assigned: None,
            #[cfg(feature = "sub_grids")]
            solids: None,
            #[cfg(feature = "dislodged_fragments")]
            applied: None,
        }
    }

    #[inline]
    fn index(&self, position: IVec3) -> usize {
        voxel_index(position - self.min)
    }

    fn position_of(&self, index: usize) -> IVec3 {
        self.min + voxel_local(index)
    }

    #[inline]
    pub fn get(&self, position: IVec3) -> Option<WorldVoxel<I>> {
        match &self.store {
            Store::Sparse(voxels) => voxels.get(&position).copied(),
            Store::Dense { voxels, .. } => voxels[self.index(position)],
        }
    }

    /// Sets the voxel at `position`. Returns whether that changed it.
    #[inline]
    pub fn insert(&mut self, position: IVec3, voxel: WorldVoxel<I>) -> bool {
        if let Store::Sparse(voxels) = &self.store {
            if voxels.len() >= DENSE_AT {
                self.make_dense();
            }
        }
        let index = self.index(position);
        match &mut self.store {
            Store::Sparse(voxels) => voxels.insert(position, voxel) != Some(voxel),
            Store::Dense { voxels, count } => {
                let slot = &mut voxels[index];
                if *slot == Some(voxel) {
                    return false;
                }
                if slot.is_none() {
                    *count += 1;
                }
                *slot = Some(voxel);
                true
            }
        }
    }

    /// Removes the edit at `position`, if there is one.
    fn remove(&mut self, position: IVec3) {
        let index = self.index(position);
        match &mut self.store {
            Store::Sparse(voxels) => {
                voxels.remove(&position);
            }
            Store::Dense { voxels, count } => {
                if voxels[index].take().is_some() {
                    *count -= 1;
                }
            }
        }
    }

    /// The positions of the edits in the box from `min` to `max`, both
    /// inclusive and within the bucket's chunk.
    #[cfg(feature = "sub_grids")]
    fn positions_within(&self, min: IVec3, max: IVec3) -> Vec<IVec3> {
        match &self.store {
            Store::Sparse(voxels) => voxels
                .keys()
                .copied()
                .filter(|position| position.cmpge(min).all() && position.cmple(max).all())
                .collect(),
            Store::Dense { count: 0, .. } => Vec::new(),
            Store::Dense { .. } => box_positions(min, max)
                .filter(|position| self.get(*position).is_some())
                .collect(),
        }
    }

    /// Updates the box around this committed bucket's edits after a commit
    /// made `changes`, replacing the bucket's edits if `replaced`. Edits only
    /// set grow the box; a removal or a replace works it out again from every
    /// edit, so its cost grows with the bucket's edits.
    #[cfg(feature = "sub_grids")]
    fn update_solids(
        &mut self,
        changes: &[(IVec3, Option<WorldVoxel<I>>)],
        replaced: bool,
    ) {
        let grow = |around: Option<(IVec3, IVec3)>, position: IVec3| {
            Some(around.map_or((position, position), |(min, max)| {
                (min.min(position), max.max(position))
            }))
        };
        if !replaced && changes.iter().all(|(_, voxel)| voxel.is_some()) {
            self.solids = changes
                .iter()
                .fold(self.solids, |around, (position, _)| grow(around, *position));
        } else {
            self.solids = self
                .iter()
                .fold(None, |around, (position, _)| grow(around, position));
        }
    }

    /// Removes every edit that isn't solid. Its cost grows with the
    /// bucket's edits.
    #[cfg(feature = "sub_grids")]
    #[cold]
    fn drop_non_solids(&mut self) {
        let gone: Vec<IVec3> = self
            .iter()
            .filter(|(_, voxel)| !voxel.is_solid())
            .map(|(position, _)| position)
            .collect();
        for position in gone {
            self.remove(position);
        }
    }

    /// How many edits the bucket holds.
    #[cfg(feature = "sub_grids")]
    fn len(&self) -> usize {
        match &self.store {
            Store::Sparse(voxels) => voxels.len(),
            Store::Dense { count, .. } => *count,
        }
    }

    /// Sets the voxel at `position` from a local set rather than an applied
    /// delta.
    #[inline]
    fn set(&mut self, position: IVec3, voxel: WorldVoxel<I>) {
        let changed = self.insert(position, voxel);
        self.count_sets(changed as u64);
        self.note_local_set(position);
    }

    /// Notes that a local set, not an applied delta, set the voxel at
    /// `position` last.
    #[inline]
    fn note_local_set(&mut self, _position: IVec3) {
        #[cfg(feature = "dislodged_fragments")]
        if let Some(applied) = &mut self.applied {
            applied.set.remove(&_position);
        }
    }

    /// Counts `changed` voxels changed by local sets towards the edit
    /// sequence the bucket's commit reaches.
    #[inline]
    fn count_sets(&mut self, changed: u64) {
        if let Some(assigned) = &mut self.assigned {
            assigned.sets_after += changed;
        }
    }

    /// Removes every edit in the bucket.
    fn clear(&mut self) {
        match &mut self.store {
            Store::Sparse(voxels) => voxels.clear(),
            Store::Dense { voxels, count } => {
                voxels.fill(None);
                *count = 0;
            }
        }
    }

    /// Whether the bucket holds an edit in the box from `min` to `max`, both
    /// inclusive and within the bucket's chunk.
    fn any_within(&self, min: IVec3, max: IVec3) -> bool {
        match &self.store {
            Store::Sparse(voxels) => voxels
                .keys()
                .any(|position| position.cmpge(min).all() && position.cmple(max).all()),
            Store::Dense { count: 0, .. } => false,
            Store::Dense { .. } => {
                box_positions(min, max).any(|position| self.get(position).is_some())
            }
        }
    }

    /// Removes every edit in the box from `min` to `max`, both inclusive and
    /// within the bucket's chunk. Returns how many it removed.
    fn remove_within(&mut self, min: IVec3, max: IVec3) -> u64 {
        let chunk_max = self.min + CHUNK_SIZE_I - 1;
        if min == self.min && max == chunk_max {
            let count = match &self.store {
                Store::Sparse(voxels) => voxels.len(),
                Store::Dense { count, .. } => *count,
            };
            self.clear();
            return count as u64;
        }
        let bucket_min = self.min;
        match &mut self.store {
            Store::Sparse(voxels) => {
                let before = voxels.len();
                voxels.retain(|position, _| {
                    !(position.cmpge(min).all() && position.cmple(max).all())
                });
                (before - voxels.len()) as u64
            }
            Store::Dense { voxels, count } => {
                let mut removed = 0;
                for position in box_positions(min, max) {
                    if voxels[voxel_index(position - bucket_min)].take().is_some() {
                        removed += 1;
                    }
                }
                *count -= removed;
                removed as u64
            }
        }
    }

    /// Clears the edits in the box from `min` to `max`, both inclusive and
    /// within the bucket's chunk, from this pending bucket. `committed` is the
    /// chunk's committed bucket, if it has one. Called only where one of the
    /// two holds an edit in the box.
    ///
    /// The bucket becomes replaced, holding the committed edits under those
    /// set earlier this frame, so the commit drops the edits in the box from
    /// both. Voxels set after the clear go over it as usual.
    fn clear_within(&mut self, committed: Option<&Bucket<I>>, min: IVec3, max: IVec3) {
        if !self.replaced {
            let committed_store = committed.map_or_else(
                || Store::Sparse(Voxels::default()),
                |committed| committed.store.clone(),
            );
            let earlier = std::mem::replace(&mut self.store, committed_store);
            self.replaced = true;
            let earlier = Bucket {
                store: earlier,
                ..Bucket::new(chunk_containing(self.min))
            };
            for (position, voxel) in earlier.iter() {
                self.insert(position, voxel);
            }
        }
        let removed = self.remove_within(min, max);
        self.count_sets(removed);
        #[cfg(feature = "dislodged_fragments")]
        if let Some(applied) = &mut self.applied {
            applied.set.retain(|position| {
                !(position.cmpge(min).all() && position.cmple(max).all())
            });
            applied.cleared.push((min, max));
        }
    }

    /// Turns a sparse bucket dense, for a region write that will fill it.
    pub fn make_dense(&mut self) {
        if let Store::Sparse(sparse) = &self.store {
            let mut voxels = vec![None; CHUNK_VOXELS].into_boxed_slice();
            let min = self.min;
            for (&position, &voxel) in sparse {
                voxels[voxel_index(position - min)] = Some(voxel);
            }
            let count = sparse.len();
            self.store = Store::Dense { voxels, count };
        }
    }

    /// Whether the bucket is an array holding fewer than [`SPARSE_BELOW`]
    /// edits, which fit a map in less memory.
    fn is_sparse_enough(&self) -> bool {
        matches!(self.store, Store::Dense { count, .. } if count < SPARSE_BELOW)
    }

    /// The edits of `bucket`, as the map they fit in once fewer than
    /// [`SPARSE_BELOW`], else as they are. They move out of a bucket no
    /// reader holds, and are copied out of one a reader does.
    fn compacted_store(bucket: EditBucket<I>) -> Store<I> {
        if bucket.is_sparse_enough() {
            return Store::Sparse(bucket.iter().collect());
        }
        match Arc::try_unwrap(bucket) {
            Ok(bucket) => bucket.store,
            Err(shared) => shared.store.clone(),
        }
    }

    /// Every edit in the bucket.
    pub fn iter(&self) -> Box<dyn Iterator<Item = (IVec3, WorldVoxel<I>)> + '_> {
        match &self.store {
            Store::Sparse(voxels) => Box::new(voxels.iter().map(|(p, v)| (*p, *v))),
            Store::Dense { voxels, .. } => Box::new(
                voxels
                    .iter()
                    .enumerate()
                    .filter_map(|(i, v)| v.map(|v| (self.position_of(i), v))),
            ),
        }
    }

    /// The edits in `pending` that differ from this bucket's.
    fn changes_from(&self, pending: &Bucket<I>) -> Vec<(IVec3, Option<WorldVoxel<I>>)> {
        let mut changes = Vec::new();
        match (&pending.store, &self.store) {
            (
                Store::Dense {
                    voxels: pending, ..
                },
                Store::Dense {
                    voxels: committed, ..
                },
            ) => {
                for (i, (p, c)) in pending.iter().zip(committed.iter()).enumerate() {
                    if let Some(v) = p {
                        if *c != Some(*v) {
                            changes.push((self.position_of(i), Some(*v)));
                        }
                    }
                }
            }
            _ => {
                for (position, voxel) in pending.iter() {
                    if self.get(position) != Some(voxel) {
                        changes.push((position, Some(voxel)));
                    }
                }
            }
        }
        changes
    }

    /// The edits that change when `pending` replaces this bucket's edits:
    /// each edit of this bucket that `pending` lacks, as removed, then each
    /// edit of `pending` that differs from this bucket's.
    fn replaced_by(&self, pending: &Bucket<I>) -> Vec<(IVec3, Option<WorldVoxel<I>>)> {
        let mut changes: Vec<_> = self
            .iter()
            .filter(|&(position, _)| pending.get(position).is_none())
            .map(|(position, _)| (position, None))
            .collect();
        changes.extend(self.changes_from(pending));
        changes
    }
}

/// Every position in the box from `min` to `max`, both inclusive.
fn box_positions(min: IVec3, max: IVec3) -> impl Iterator<Item = IVec3> {
    (min.z..=max.z).flat_map(move |z| {
        (min.y..=max.y)
            .flat_map(move |y| (min.x..=max.x).map(move |x| IVec3::new(x, y, z)))
    })
}

/// The edited voxels of one chunk, shared with the chunk tasks that read them.
pub(crate) type EditBucket<I> = Arc<Bucket<I>>;

/// Edits by grid and level-0 chunk: a key's LOD level is always 0.
type BucketMap<I> = GridTable<IVec3, EditBucket<I>>;

/// Committed edits, by chunk.
type Committed<I> = Arc<RwLock<BucketMap<I>>>;

/// The voxels of one level-0 chunk whose committed edits changed in a commit.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ChangeSet<I> {
    /// The chunk's grid.
    pub grid: GridId,
    /// The level-0 chunk position on the grid.
    pub chunk: IVec3,
    /// Whether the edit sequence before the commit can't be worked out from
    /// the one after it and the voxels' count. That is so where the commit
    /// replaced the chunk's edits rather than changing some of them, and
    /// where an applied edit delta's sequence doesn't match the voxels that
    /// changed: voxels set before the delta committed with it, or the delta
    /// set voxels to the edits already committed. The chunk's message then
    /// carries its full delta.
    pub replaced: bool,
    /// The chunk's edit sequence after the commit.
    pub seq: u64,
    /// Each voxel whose committed edit changed, with its new edit, or `None`
    /// where its edit was removed.
    pub voxels: Vec<(IVec3, Option<WorldVoxel<I>>)>,
    /// Which of `voxels` local edits changed.
    #[cfg(feature = "dislodged_fragments")]
    pub origin: ChangeOrigin,
}

/// Which of a change set's voxels local sets and clears changed, rather than
/// applied edit deltas or a forget.
///
/// Only a world that records it, one that detects dislodged fragments, tells
/// them apart. Any other world reports every commit as `Local`, and every
/// forget as `Elsewhere`.
#[cfg(feature = "dislodged_fragments")]
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ChangeOrigin {
    /// Local edits changed every voxel.
    Local,
    /// Applied edit deltas or a forget changed every voxel.
    Elsewhere,
    /// Whether a local edit changed each voxel, in the order of `voxels`.
    Mixed(Vec<bool>),
}

#[cfg(feature = "dislodged_fragments")]
impl ChangeOrigin {
    /// The origin of `changes`, a pending bucket's commit, given what applied
    /// deltas changed in the bucket.
    fn of<I>(
        changes: &[(IVec3, Option<WorldVoxel<I>>)],
        applied: Option<&AppliedVoxels>,
    ) -> Self {
        let Some(applied) = applied else {
            return Self::Local;
        };
        let local: Vec<bool> = changes
            .iter()
            .map(|(position, voxel)| applied.is_local(*position, voxel))
            .collect();
        if local.iter().all(|&local| local) {
            Self::Local
        } else if local.iter().all(|&local| !local) {
            Self::Elsewhere
        } else {
            Self::Mixed(local)
        }
    }

    /// Whether a local edit changed the `i`th voxel of the change set.
    pub fn is_local(&self, i: usize) -> bool {
        match self {
            Self::Local => true,
            Self::Elsewhere => false,
            Self::Mixed(local) => local[i],
        }
    }
}

impl<I> ChangeSet<I> {
    /// Boxes holding every changed voxel: one box per voxel, or the one box
    /// around them when there are more than [`BOXED_AT`].
    /// [`chunks_including_box`] gives the chunks each box makes stale.
    pub fn stale_boxes(&self) -> impl Iterator<Item = EditedBox> + '_ {
        boxes_holding(self.grid, self.voxels.iter().map(|(position, _)| *position))
    }

    /// Boxes holding every voxel whose edit was removed, in the same way as
    /// [`stale_boxes`](Self::stale_boxes): the chunks they reach show a
    /// removed edit, and regenerate.
    pub fn removed_boxes(&self) -> impl Iterator<Item = EditedBox> + '_ {
        boxes_holding(
            self.grid,
            self.voxels
                .iter()
                .filter(|(_, voxel)| voxel.is_none())
                .map(|(position, _)| *position),
        )
    }
}

/// Boxes on `grid` holding every voxel at `positions`: one box per voxel, or
/// the one box around them when there are more than [`BOXED_AT`].
fn boxes_holding(
    grid: GridId,
    positions: impl Iterator<Item = IVec3> + Clone,
) -> impl Iterator<Item = EditedBox> {
    let many = positions.clone().take(BOXED_AT + 1).count() > BOXED_AT;
    let around = many.then(|| {
        positions.clone().fold(
            EditedBox {
                grid,
                min: IVec3::MAX,
                max: IVec3::MIN,
            },
            |around, position| EditedBox {
                grid,
                min: around.min.min(position),
                max: around.max.max(position),
            },
        )
    });
    let one_by_one = (!many).then_some(positions.map(move |position| EditedBox {
        grid,
        min: position,
        max: position,
    }));
    around.into_iter().chain(one_by_one.into_iter().flatten())
}

/// A box of voxels on `grid`, from `min` to `max`, both inclusive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EditedBox {
    pub grid: GridId,
    pub min: IVec3,
    pub max: IVec3,
}

impl EditedBox {
    /// The box of the world's voxels from `min` to `max`, both inclusive.
    pub fn world(min: IVec3, max: IVec3) -> Self {
        Self {
            grid: GridId::WORLD,
            min,
            max,
        }
    }
}

/// The pending or committed bucket of the level-0 chunk at `key`, made empty
/// first if there is none.
fn bucket_mut<I: Copy + PartialEq>(
    map: &mut BucketMap<I>,
    key: GridKey,
) -> &mut Bucket<I> {
    Arc::make_mut(map.get_or_insert_with(key, || Arc::new(Bucket::new(key.position()))))
}

/// Turns the changes a sub-grid's commit found against its `committed` bucket
/// into the changes to its solids: a voxel set to one that isn't solid
/// removes the committed edit there, and changes nothing where there is none.
#[cfg(feature = "sub_grids")]
#[cold]
fn sub_grid_removals<I: Copy + PartialEq>(
    changes: &mut Vec<(IVec3, Option<WorldVoxel<I>>)>,
    committed: &Bucket<I>,
) {
    changes.retain_mut(|(position, voxel)| match voxel {
        Some(solid) if solid.is_solid() => true,
        Some(_) => {
            *voxel = None;
            committed.get(*position).is_some()
        }
        None => true,
    });
}

/// The box around the sub-grid `grid`'s committed solids in `buckets`, both
/// corners inclusive, or `None` if it has none. It reads the box each bucket
/// keeps, so its cost grows with the grid's chunks holding edits.
#[cfg(feature = "sub_grids")]
fn solids_around<I>(buckets: &BucketMap<I>, grid: GridId) -> Option<(IVec3, IVec3)> {
    buckets
        .grid_entries(grid)
        .filter_map(|(_, bucket)| bucket.solids)
        .reduce(|(low, high), (min, max)| (low.min(min), high.max(max)))
}

/// Drops `grid`'s pending edits, copying the others' only when a reader still
/// holds them.
fn clear_pending<I: Clone>(pending: &mut Arc<BucketMap<I>>, grid: GridId) {
    if let Some(map) = Arc::get_mut(pending) {
        map.clear_grid(grid);
    } else if pending.holds_only(grid) {
        *pending = Arc::default();
    } else {
        let mut map = (**pending).clone();
        map.clear_grid(grid);
        *pending = Arc::new(map);
    }
}

/// Every voxel edit of the voxel world `C`, of every grid.
///
/// Edits set since the last commit are pending: they are readable right away,
/// and only the last voxel set at a position is committed. Committed edits are
/// grouped by grid and level-0 chunk, so a chunk task takes the edits it reads
/// when it starts and holds no lock while it runs.
///
/// The methods that take no grid read and write the world's grid. Light's
/// calls name voxel positions and so read the world's grid too.
///
/// Public only because `VoxelWorld` reads it; this module isn't exported.
#[derive(Resource)]
pub struct VoxelEdits<C, I> {
    /// The edits set since the last commit, by chunk. The map is copied only
    /// when an edit is set while a reader holds it.
    pending: Mutex<Arc<BucketMap<I>>>,
    committed: Committed<I>,
    /// A change set for each chunk that held edits when they were forgotten
    /// since the last commit, every edit it held removed.
    forgotten: Mutex<Vec<ChangeSet<I>>>,
    /// How far every [`edit_stamp`](Self::edit_stamp) runs ahead of its
    /// chunk's edit sequence. Changed only while the committed edits are
    /// locked for writing, so a stamp read with them locked for reading
    /// pairs the epoch with the sequences it belongs to.
    #[cfg(any(feature = "light_propagation", feature = "dislodged_fragments"))]
    forget_epoch: Arc<AtomicU64>,
    /// Whether commits record where each change came from: see
    /// [`ChangeOrigin`].
    #[cfg(feature = "dislodged_fragments")]
    tracks_origin: bool,
    /// The box around each sub-grid's committed solids, both corners
    /// inclusive, for each sub-grid with any. Changed only with the pending
    /// edits locked, by a commit or a dropped grid, so a reader holding that
    /// lock finds it in step with the committed edits.
    #[cfg(feature = "sub_grids")]
    solid_bounds: Mutex<HashMap<GridId, (IVec3, IVec3)>>,
    _marker: PhantomData<C>,
}

impl<C, I> Default for VoxelEdits<C, I> {
    fn default() -> Self {
        Self {
            pending: Mutex::default(),
            committed: Arc::default(),
            forgotten: Mutex::default(),
            #[cfg(feature = "sub_grids")]
            solid_bounds: Mutex::default(),
            #[cfg(any(feature = "light_propagation", feature = "dislodged_fragments"))]
            forget_epoch: Arc::default(),
            #[cfg(feature = "dislodged_fragments")]
            tracks_origin: false,
            _marker: PhantomData,
        }
    }
}

#[cfg(feature = "dislodged_fragments")]
impl<C, I> VoxelEdits<C, I> {
    /// No edits, in a world whose commits record where each change came
    /// from, as a world that detects dislodged fragments needs.
    pub(crate) fn tracking_origins() -> Self {
        Self {
            tracks_origin: true,
            ..default()
        }
    }
}

impl<C, I: Copy + PartialEq> VoxelEdits<C, I> {
    /// Sets the world's voxel at `position`, replacing any voxel set there
    /// since the last commit.
    pub(crate) fn set(&self, position: IVec3, voxel: WorldVoxel<I>) {
        self.set_in(GridId::WORLD, position, voxel);
    }

    /// Sets `grid`'s voxel at `position`, replacing any voxel set there since
    /// the last commit.
    pub(crate) fn set_in(&self, grid: GridId, position: IVec3, voxel: WorldVoxel<I>) {
        let key = GridKey::level_0(grid, chunk_containing(position));
        let mut pending = self.pending.lock().unwrap();
        bucket_mut(Arc::make_mut(&mut pending), key).set(position, voxel);
    }

    /// Sets the world's voxels in the box from `min` inclusive to `max`
    /// exclusive for which `voxel` returns one, as
    /// [`set_region_in`](Self::set_region_in) does for any grid.
    pub(crate) fn set_region(
        &self,
        min: IVec3,
        max: IVec3,
        voxel: impl FnMut(IVec3) -> Option<WorldVoxel<I>>,
    ) {
        self.set_region_in(GridId::WORLD, min, max, voxel);
    }

    /// Sets `grid`'s voxels in the box from `min` inclusive to `max`
    /// exclusive for which `voxel` returns one. A chunk given many voxels
    /// gets a dense bucket up front.
    ///
    /// It works chunk by chunk: it asks `voxel` for a chunk's voxels, then
    /// sets them with the pending edits locked. `voxel` runs unlocked, so it
    /// can read this world's voxels, and other systems setting or reading
    /// voxels don't wait for it.
    pub(crate) fn set_region_in(
        &self,
        grid: GridId,
        min: IVec3,
        max: IVec3,
        mut voxel: impl FnMut(IVec3) -> Option<WorldVoxel<I>>,
    ) {
        if max.cmple(min).any() {
            return;
        }
        // Inclusive from here on, so the chunk holding the highest voxel
        // position needs no position past it.
        let max = max - 1;
        let (chunk_min, chunk_max) = (chunk_containing(min), chunk_containing(max));
        let mut voxels = Vec::new();
        for cz in chunk_min.z..=chunk_max.z {
            for cy in chunk_min.y..=chunk_max.y {
                for cx in chunk_min.x..=chunk_max.x {
                    let chunk = IVec3::new(cx, cy, cz);
                    let chunk_first = chunk * CHUNK_SIZE_I;
                    let lo = chunk_first.max(min);
                    let hi = (chunk_first + (CHUNK_SIZE_I - 1)).min(max);
                    voxels.clear();
                    for z in lo.z..=hi.z {
                        for y in lo.y..=hi.y {
                            for x in lo.x..=hi.x {
                                let position = IVec3::new(x, y, z);
                                if let Some(v) = voxel(position) {
                                    voxels.push((position, v));
                                }
                            }
                        }
                    }
                    self.set_in_chunk(GridKey::level_0(grid, chunk), &voxels);
                }
            }
        }
    }

    /// Sets each of `voxels` in `grid`. It sorts them by chunk, and sets each
    /// chunk's with the pending edits locked once, as
    /// [`set_region_in`](Self::set_region_in) does. A position listed more
    /// than once takes its last voxel.
    #[cfg(feature = "sub_grids")]
    pub(crate) fn set_voxels_in(
        &self,
        grid: GridId,
        voxels: &mut [(IVec3, WorldVoxel<I>)],
    ) {
        voxels.sort_by_key(|(position, _)| chunk_containing(*position).to_array());
        for chunk in
            voxels.chunk_by(|(a, _), (b, _)| chunk_containing(*a) == chunk_containing(*b))
        {
            let key = GridKey::level_0(grid, chunk_containing(chunk[0].0));
            self.set_in_chunk(key, chunk);
        }
    }

    /// Sets `voxels`, all within the level-0 chunk at `key`, with the pending
    /// edits locked. A chunk given many voxels gets a dense bucket up front.
    fn set_in_chunk(&self, key: GridKey, voxels: &[(IVec3, WorldVoxel<I>)]) {
        if voxels.is_empty() {
            return;
        }
        let mut pending = self.pending.lock().unwrap();
        let bucket = bucket_mut(Arc::make_mut(&mut pending), key);
        if voxels.len() >= DENSE_AT {
            bucket.make_dense();
        }
        let mut changed = 0;
        for &(position, v) in voxels {
            changed += bucket.insert(position, v) as u64;
            bucket.note_local_set(position);
        }
        bucket.count_sets(changed);
    }

    /// Clears the edits in the box from `min` inclusive to `max` exclusive:
    /// the next commit removes the committed ones and those set earlier this
    /// frame. A box that is empty or inverted along any axis clears nothing.
    pub(crate) fn clear_region(&self, min: IVec3, max: IVec3) {
        if max.cmple(min).any() {
            return;
        }
        let max = max - 1;
        let (chunk_min, chunk_max) = (chunk_containing(min), chunk_containing(max));
        self.clear_chunks(
            GridId::WORLD,
            |chunk| chunk.cmpge(chunk_min).all() && chunk.cmple(chunk_max).all(),
            |chunk| {
                let chunk_min = chunk * CHUNK_SIZE_I;
                (chunk_min.max(min), (chunk_min + CHUNK_SIZE_I - 1).min(max))
            },
        );
    }

    /// Clears every edit of the world: the next commit removes them all.
    pub(crate) fn clear_all(&self) {
        self.clear_all_in(GridId::WORLD);
    }

    /// Clears every edit of `grid`: the next commit of `grid` removes them
    /// all.
    pub(crate) fn clear_all_in(&self, grid: GridId) {
        self.clear_chunks(
            grid,
            |_| true,
            |chunk| {
                let chunk_min = chunk * CHUNK_SIZE_I;
                (chunk_min, chunk_min + CHUNK_SIZE_I - 1)
            },
        );
    }

    /// Clears the edits of each of `grid`'s chunks holding pending or
    /// committed edits that `reached` accepts, within the box `within` gives
    /// for it, both corners inclusive. Its cost grows with `grid`'s chunks
    /// holding edits.
    fn clear_chunks(
        &self,
        grid: GridId,
        reached: impl Fn(IVec3) -> bool,
        within: impl Fn(IVec3) -> (IVec3, IVec3),
    ) {
        let mut pending = self.pending.lock().unwrap();
        let committed = self.committed.read().unwrap();
        let holds = |bucket: Option<&EditBucket<I>>, (min, max)| {
            bucket.is_some_and(|bucket| bucket.any_within(min, max))
        };
        let mut chunks: Vec<GridKey> = committed
            .grid_keys(grid)
            .chain(pending.grid_keys(grid))
            .filter(|chunk| reached(chunk.position()))
            .filter(|chunk| {
                holds(committed.get(chunk), within(chunk.position()))
                    || holds(pending.get(chunk), within(chunk.position()))
            })
            .collect();
        if chunks.is_empty() {
            return;
        }
        chunks.sort_unstable_by_key(|chunk| chunk.position().to_array());
        chunks.dedup();
        let map = Arc::make_mut(&mut pending);
        for chunk in chunks {
            let (min, max) = within(chunk.position());
            bucket_mut(map, chunk).clear_within(
                committed.get(&chunk).map(|b| &**b),
                min,
                max,
            );
        }
    }

    /// Removes `grid`'s edits in the box from `min` inclusive to `max`
    /// exclusive, one voxel at a time: each committed or pending edit in the
    /// box is set to air, which the commit of a sub-grid takes as removing
    /// it. Unlike a clear, the commit doesn't replace the chunk's edits. Its
    /// cost grows with `grid`'s chunks holding edits and with the edits in
    /// the box, or with the box's voxels in a chunk holding many edits.
    #[cfg(feature = "sub_grids")]
    pub(crate) fn remove_region_in(&self, grid: GridId, min: IVec3, max: IVec3) {
        if max.cmple(min).any() {
            return;
        }
        let max = max - 1;
        let (chunk_min, chunk_max) = (chunk_containing(min), chunk_containing(max));
        let mut pending = self.pending.lock().unwrap();
        let committed = self.committed.read().unwrap();
        let mut chunks: Vec<GridKey> = committed
            .grid_keys(grid)
            .chain(pending.grid_keys(grid))
            .filter(|chunk| {
                chunk.position().cmpge(chunk_min).all()
                    && chunk.position().cmple(chunk_max).all()
            })
            .collect();
        chunks.sort_unstable_by_key(|chunk| chunk.position().to_array());
        chunks.dedup();
        for chunk in chunks {
            let chunk_first = chunk.position() * CHUNK_SIZE_I;
            let (lo, hi) = (
                chunk_first.max(min),
                (chunk_first + CHUNK_SIZE_I - 1).min(max),
            );
            let mut positions: Vec<IVec3> = [committed.get(&chunk), pending.get(&chunk)]
                .into_iter()
                .flatten()
                .flat_map(|bucket| bucket.positions_within(lo, hi))
                .collect();
            if positions.is_empty() {
                continue;
            }
            positions.sort_unstable_by_key(|position| position.to_array());
            positions.dedup();
            let bucket = bucket_mut(Arc::make_mut(&mut pending), chunk);
            for position in positions {
                bucket.set(position, WorldVoxel::Air);
            }
        }
    }

    /// Drops every edit of `grid` at once, pending and committed, with their
    /// edit sequences, and reports nothing: for a sub-grid that is gone. Its
    /// cost grows with every grid's pending edits when a reader still holds
    /// them.
    #[cfg(feature = "sub_grids")]
    pub(crate) fn drop_grid(&self, grid: GridId) {
        let mut pending = self.pending.lock().unwrap();
        clear_pending(&mut pending, grid);
        self.committed.write().unwrap().clear_grid(grid);
        self.solid_bounds.lock().unwrap().remove(&grid);
    }

    /// Drops every edit of the world and every edit sequence at once, pending
    /// edits included. The next commit hands the removed edits to
    /// [`take_forgotten`](Self::take_forgotten) rather than reporting them.
    pub(crate) fn forget(&self) {
        self.forget_in(GridId::WORLD);
    }

    /// Drops every edit of `grid` and every edit sequence at once, as
    /// [`forget`](Self::forget) does for the world. Its cost grows with
    /// `grid`'s chunks holding edits, and with every grid's pending edits when
    /// a reader still holds them.
    pub(crate) fn forget_in(&self, grid: GridId) {
        let mut pending = self.pending.lock().unwrap();
        clear_pending(&mut pending, grid);
        let mut buckets = self.committed.write().unwrap();
        if buckets.is_empty() {
            return;
        }
        let mut forgotten = self.forgotten.lock().unwrap();
        // The new epoch is past every stamp handed out so far: the old epoch
        // plus the largest sequence any chunk reached since. Only the world's
        // edits are stamped, so forgetting another grid leaves the epoch.
        #[cfg(any(feature = "light_propagation", feature = "dislodged_fragments"))]
        if grid == GridId::WORLD {
            if let Some(highest) = buckets.grid_entries(grid).map(|(_, b)| b.seq).max() {
                self.forget_epoch.fetch_add(highest + 1, Ordering::Relaxed);
            }
        }
        // A bucket left empty by a clear removes no voxel a chunk shows.
        for (key, bucket) in buckets
            .drain_grid(grid)
            .filter(|(_, bucket)| !bucket.is_empty())
        {
            forgotten.push(ChangeSet {
                grid,
                chunk: key.position(),
                replaced: true,
                seq: 0,
                voxels: bucket
                    .iter()
                    .map(|(position, _)| (position, None))
                    .collect(),
                #[cfg(feature = "dislodged_fragments")]
                origin: ChangeOrigin::Elsewhere,
            });
        }
    }

    /// A change set for each chunk that held edits when they were forgotten
    /// since this was last called, with every edit it held removed.
    pub(crate) fn take_forgotten(&self) -> Vec<ChangeSet<I>> {
        std::mem::take(&mut self.forgotten.lock().unwrap())
    }

    /// Applies `delta` if it continues from the edit sequence its chunk
    /// reaches this frame: the sequence the last delta applied to the chunk
    /// since the last commit assigned, else the committed one. See
    /// [`VoxelWorld::apply_delta`](crate::prelude::VoxelWorld::apply_delta).
    ///
    /// The delta's voxels join the chunk's pending edits after any set before
    /// them. A full delta first drops the chunk's pending edits and has the
    /// commit replace its committed edits.
    pub(crate) fn apply(&self, delta: EditDelta<I>) -> Result<(), EditGap> {
        self.apply_in(GridId::WORLD, delta)
    }

    /// Applies `delta` to `grid`'s chunk at its chunk position, as
    /// [`apply`](Self::apply) does to the world's. In a sub-grid, the
    /// delta's voxels that aren't solid remove the edit there when they
    /// commit, as a set does.
    pub(crate) fn apply_in(
        &self,
        grid: GridId,
        delta: EditDelta<I>,
    ) -> Result<(), EditGap> {
        let key = GridKey::level_0(grid, delta.chunk);
        let mut pending = self.pending.lock().unwrap();
        let local = match pending.get(&key).and_then(|b| b.assigned) {
            Some(assigned) => assigned.seq,
            None => self.edit_sequence_in(key),
        };
        if !delta.applies_at(local)? {
            return Ok(());
        }
        let bucket = bucket_mut(Arc::make_mut(&mut pending), key);
        if delta.full {
            bucket.clear();
            bucket.replaced = true;
        }
        if delta.len() >= DENSE_AT {
            bucket.make_dense();
        }
        for (position, voxel) in delta.iter() {
            bucket.insert(position, voxel);
        }
        #[cfg(feature = "dislodged_fragments")]
        if self.tracks_origin {
            let applied = bucket.applied.get_or_insert_default();
            if delta.full {
                **applied = AppliedVoxels {
                    replaced: true,
                    ..default()
                };
            }
            applied
                .set
                .extend(delta.iter().map(|(position, _)| position));
        }
        bucket.assigned = Some(Assigned {
            seq: delta.seq,
            sets_after: 0,
        });
        Ok(())
    }

    /// The full delta of the world's level-0 chunk at `chunk`, from its
    /// committed edits: an empty one at sequence 0 for a chunk with no bucket.
    pub(crate) fn full_delta(&self, chunk: IVec3) -> EditDelta<I> {
        self.full_delta_in(GridId::WORLD, chunk)
    }

    /// The full delta of `grid`'s level-0 chunk at `chunk`, as
    /// [`full_delta`](Self::full_delta) gives the world's. Its cost grows
    /// with the chunk's edits.
    pub(crate) fn full_delta_in(&self, grid: GridId, chunk: IVec3) -> EditDelta<I> {
        let buckets = self.committed.read().unwrap();
        let Some(bucket) = buckets.get(&GridKey::level_0(grid, chunk)) else {
            return EditDelta::new(chunk, 0, true, Vec::new());
        };
        match &bucket.store {
            // An array's slots are in index order already, so its voxels go
            // into the delta as they are, with no sorting.
            Store::Dense { voxels, count } => EditDelta {
                chunk,
                seq: bucket.seq,
                full: true,
                voxels: DeltaVoxels::from_slots(voxels, *count),
            },
            Store::Sparse(voxels) => {
                let voxels = voxels
                    .iter()
                    .map(|(position, voxel)| (bucket.index(*position) as u16, *voxel))
                    .collect();
                EditDelta::new(chunk, bucket.seq, true, voxels)
            }
        }
    }

    /// The delta a sub-grid's change set `set`, just committed, travels as:
    /// its full delta where the commit replaced the chunk's edits or left it
    /// fewer solids than the voxels it changed, else the change set's own,
    /// with each removed voxel as air. So a big removal costs the solids
    /// left, not the voxels removed.
    #[cfg(feature = "sub_grids")]
    pub(crate) fn sub_grid_delta(&self, set: &ChangeSet<I>) -> EditDelta<I> {
        let left = self
            .committed
            .read()
            .unwrap()
            .get(&GridKey::level_0(set.grid, set.chunk))
            .map_or(0, |bucket| bucket.len());
        if set.replaced || left < set.voxels.len() {
            self.full_delta_in(set.grid, set.chunk)
        } else {
            EditDelta::from_change_set(set)
        }
    }

    /// Every level-0 chunk position of the world holding committed edits, or
    /// an empty bucket left by removing them, with its edit sequence.
    pub(crate) fn edited_chunks(&self) -> Vec<(IVec3, u64)> {
        self.edited_chunks_in(GridId::WORLD)
    }

    /// Every level-0 chunk position of `grid` holding committed edits, or an
    /// empty bucket left by removing them, with its edit sequence. Its cost
    /// grows with `grid`'s chunks holding edits.
    pub(crate) fn edited_chunks_in(&self, grid: GridId) -> Vec<(IVec3, u64)> {
        let buckets = self.committed.read().unwrap();
        buckets
            .grid_entries(grid)
            .map(|(key, bucket)| (key.position(), bucket.seq))
            .collect()
    }

    /// Whether the sub-grid `grid`'s committed edits hold a solid voxel.
    #[cfg(all(feature = "sub_grids", feature = "light_propagation"))]
    pub(crate) fn holds_solid_in(&self, grid: GridId) -> bool {
        self.solid_bounds.lock().unwrap().contains_key(&grid)
    }

    /// The box around `grid`'s solid edits, pending ones included, both
    /// corners inclusive, or `None` if it has none. For a sub-grid, whose
    /// edits are its solids.
    ///
    /// A sub-grid with no pending edits gives the box its last commit kept,
    /// at no cost that grows. Otherwise a committed chunk with no pending
    /// edits gives the box its commit kept, and a chunk with pending edits is
    /// worked out from them, and also from its committed edits where a
    /// pending one removes a voxel, so the cost grows with the sub-grid's
    /// chunks and with the edits of the chunks edited since the last commit.
    #[cfg(feature = "sub_grids")]
    pub(crate) fn solid_bounds_in(&self, grid: GridId) -> Option<(IVec3, IVec3)> {
        let pending = self.pending.lock().unwrap();
        if pending.grid_keys(grid).next().is_none() {
            return self.solid_bounds.lock().unwrap().get(&grid).copied();
        }
        let committed = self.committed.read().unwrap();
        let mut around: Option<(IVec3, IVec3)> = None;
        let mut grow = |min: IVec3, max: IVec3| {
            around = Some(
                around.map_or((min, max), |(low, high)| (low.min(min), high.max(max))),
            );
        };
        for (key, bucket) in committed.grid_entries(grid) {
            if let (false, Some((min, max))) = (pending.contains(&key), bucket.solids) {
                grow(min, max);
            }
        }
        for (key, bucket) in pending.grid_entries(grid) {
            let mut removes = false;
            for (position, voxel) in bucket.iter() {
                if voxel.is_solid() {
                    grow(position, position);
                } else {
                    removes = true;
                }
            }
            let Some(committed) = committed.get(&key).filter(|_| !bucket.replaced) else {
                continue;
            };
            if !removes {
                if let Some((min, max)) = committed.solids {
                    grow(min, max);
                }
                continue;
            }
            for (position, _) in committed.iter() {
                if bucket.get(position).is_none_or(|voxel| voxel.is_solid()) {
                    grow(position, position);
                }
            }
        }
        around
    }

    /// Returns a reader of the world's edits that works from any thread.
    ///
    /// The reader sees the pending edits as they were when it was made, and the
    /// committed edits as they are at the time of each read.
    pub(crate) fn reader(&self) -> VoxelEditReader<I> {
        self.reader_in(GridId::WORLD)
    }

    /// Returns a reader of `grid`'s edits, as [`reader`](Self::reader) does
    /// for the world.
    pub(crate) fn reader_in(&self, grid: GridId) -> VoxelEditReader<I> {
        VoxelEditReader {
            grid,
            pending: self.pending.lock().unwrap().clone(),
            committed: self.committed.clone(),
        }
    }

    /// Commits the world's pending edits, and leaves other grids' pending.
    /// Returns a change set for each of the world's level-0 chunks whose
    /// committed edits or edit sequence changed.
    #[cfg(test)]
    pub(crate) fn commit(&self) -> Vec<ChangeSet<I>> {
        self.commit_in(GridId::WORLD)
    }

    /// Commits `grid`'s pending edits, and leaves other grids' pending, as
    /// [`commit_all`](Self::commit_all) does for every grid.
    #[cfg(test)]
    pub(crate) fn commit_in(&self, grid: GridId) -> Vec<ChangeSet<I>> {
        self.commit_where(Some(grid), &mut Vec::new())
    }

    /// Commits every grid's pending edits. Returns a change set for each
    /// level-0 chunk of any grid whose committed edits or edit sequence
    /// changed.
    ///
    /// A chunk's edit sequence moves on by the number of voxels in its change
    /// set. Where an edit delta was applied, it takes the delta's sequence
    /// instead, plus the voxels local sets changed after it.
    ///
    /// An edit that sets a voxel to the voxel already committed there changes
    /// nothing. So setting the same voxel every frame, or setting a voxel and
    /// then back, doesn't update its chunk.
    ///
    /// A chunk's committed edits are copied only when a running chunk task
    /// still holds them, and the edits that replace them only when a reader
    /// still holds those.
    ///
    /// Each sub-grid the commit gave its first solid voxel, or took its last
    /// from, is pushed to `flipped`. Telling costs a look at the committed
    /// edits of each sub-grid with pending edits, before and after, which
    /// stops at the first chunk holding a solid.
    pub(crate) fn commit_all(&self, flipped: &mut Vec<GridId>) -> Vec<ChangeSet<I>> {
        self.commit_where(None, flipped)
    }

    /// Commits the pending edits of `grid`, or of every grid for `None`, and
    /// pushes to `flipped` each sub-grid that went from no solid voxel to
    /// some, or back.
    ///
    /// In a sub-grid, which holds only solid voxels, a pending voxel that
    /// isn't solid removes the chunk's committed edit there, if it has one,
    /// with no replace.
    fn commit_where(
        &self,
        grid: Option<GridId>,
        flipped: &mut Vec<GridId>,
    ) -> Vec<ChangeSet<I>> {
        // The pending edits stay locked until they are committed, so a reader
        // made during the commit finds each edit either pending or committed.
        let mut pending = self.pending.lock().unwrap();
        if pending.is_empty() {
            return Vec::new();
        }
        let mut buckets = {
            #[cfg(feature = "trace")]
            let _span = bevy::log::info_span!("wait_voxel_edits_write").entered();
            self.committed.write().unwrap()
        };
        // Taken whole, so a pending bucket no reader holds moves into the
        // committed edits rather than being copied. Other grids' buckets go
        // back.
        let all = std::mem::take(&mut *pending);
        let mut all = Arc::try_unwrap(all).unwrap_or_else(|shared| (*shared).clone());
        let taken = match grid {
            Some(grid) => {
                let taken = all.take_grid(grid);
                if !all.is_empty() {
                    *pending = Arc::new(all);
                }
                taken
            }
            None => all,
        };
        #[cfg(feature = "sub_grids")]
        let sub_grids: Vec<GridId> = taken.sub_grid_ids().collect();
        #[cfg(not(feature = "sub_grids"))]
        let _ = &flipped;
        let mut sets = Vec::new();
        for (key, pending_bucket) in taken.into_entries() {
            let (grid, chunk) = (key.grid(), key.position());
            let empty;
            let committed = match buckets.get(&key) {
                Some(committed) => committed,
                None => {
                    empty = Bucket::new(chunk);
                    &empty
                }
            };
            let replaced = pending_bucket.replaced;
            #[allow(unused_mut)]
            let mut changes = if replaced {
                committed.replaced_by(&pending_bucket)
            } else {
                committed.changes_from(&pending_bucket)
            };
            #[cfg(feature = "sub_grids")]
            if grid != GridId::WORLD {
                sub_grid_removals(&mut changes, committed);
            }
            #[cfg(feature = "dislodged_fragments")]
            let origin = ChangeOrigin::of(&changes, pending_bucket.applied.as_deref());
            let before = committed.seq;
            let counted = before + changes.len() as u64;
            let seq = pending_bucket
                .assigned
                .map_or(counted, |assigned| assigned.seq + assigned.sets_after);
            if changes.is_empty() && seq == before {
                continue;
            }
            let committed = bucket_mut(&mut buckets, key);
            if replaced {
                committed.store = Bucket::compacted_store(pending_bucket);
                // A sub-grid holds only solids, and its replacing bucket can
                // hold air or `Unset` from a set or an applied delta.
                #[cfg(feature = "sub_grids")]
                if grid != GridId::WORLD {
                    committed.drop_non_solids();
                }
            } else {
                if changes.len() >= DENSE_AT {
                    committed.make_dense();
                }
                for &(position, voxel) in &changes {
                    match voxel {
                        Some(voxel) => {
                            committed.insert(position, voxel);
                        }
                        None => committed.remove(position),
                    }
                }
            }
            #[cfg(feature = "sub_grids")]
            if grid != GridId::WORLD {
                committed.update_solids(&changes, replaced);
            }
            committed.seq = seq;
            sets.push(ChangeSet {
                grid,
                chunk,
                // Local sets before an applied delta count towards its
                // voxels but not its sequence, and a delta's voxels equal to
                // the committed edits count towards its sequence but not its
                // voxels. Either way the sequence before can't be worked out
                // from the voxels.
                replaced: replaced || seq != counted,
                seq,
                voxels: changes,
                #[cfg(feature = "dislodged_fragments")]
                origin,
            });
        }
        // Each sub-grid committed keeps its new box, and one whose box came or
        // went went from no solid to some, or back.
        #[cfg(feature = "sub_grids")]
        {
            let mut solid_bounds = self.solid_bounds.lock().unwrap();
            for grid in sub_grids {
                let held_solid = solid_bounds.contains_key(&grid);
                match solids_around(&buckets, grid) {
                    Some(around) => solid_bounds.insert(grid, around),
                    None => solid_bounds.remove(&grid),
                };
                if solid_bounds.contains_key(&grid) != held_solid {
                    flipped.push(grid);
                }
            }
        }
        sets
    }

    /// The edits the chunk task of the world's chunk at `key` reads: those
    /// within the chunk's extent and its padding. `padding` is the chunk's
    /// [`padding_depth`]. A bucket left empty by a clear is left out, so a
    /// chunk whose reach holds no edit reads none.
    ///
    /// [`padding_depth`]: crate::chunk::padding_depth
    #[cfg(test)]
    pub(crate) fn chunk_edits(&self, key: ChunkKey, padding: IVec3) -> ChunkEdits<I> {
        self.chunk_edits_in(GridKey::world(key), padding)
    }

    /// The edits the chunk task of the chunk at `key` reads, from the chunk's
    /// grid, as [`chunk_edits`](Self::chunk_edits) gives them for the world.
    /// Above level 0 its cost grows with the grid's chunks holding edits.
    pub(crate) fn chunk_edits_in(&self, key: GridKey, padding: IVec3) -> ChunkEdits<I> {
        let buckets = self.committed.read().unwrap();
        let (grid, chunk_pos) = (key.grid(), key.position());
        // The padding of a level-0 chunk is at most its extent deep, so it stays
        // within the 27 level-0 chunks around it, whatever the chunk's shape.
        if key.lod_level() == 0 {
            let mut around: [Option<EditBucket<I>>; 27] = std::array::from_fn(|_| None);
            if !buckets.is_empty() {
                for (i, bucket) in around.iter_mut().enumerate() {
                    *bucket = buckets
                        .get(&GridKey::level_0(grid, chunk_pos + around_offset(i)))
                        .filter(|bucket| !bucket.is_empty())
                        .cloned();
                }
            }
            return ChunkEdits {
                chunk_pos,
                buckets: Buckets::Around(around),
            };
        }

        let (min, max) = buckets_read_by(key.key(), padding);
        let within = buckets
            .grid_entries(grid)
            .filter(|(key, bucket)| {
                key.position().cmpge(min).all()
                    && key.position().cmplt(max).all()
                    && !bucket.is_empty()
            })
            .map(|(key, bucket)| (key.position(), bucket.clone()))
            .collect();
        ChunkEdits {
            chunk_pos,
            buckets: Buckets::Within(within),
        }
    }

    /// The committed edits in each of the world's level-0 chunks at
    /// `positions`, in order, or `None` for a chunk with none, a bucket left
    /// empty by a clear included.
    #[cfg(feature = "light_propagation")]
    pub(crate) fn buckets(
        &self,
        positions: impl Iterator<Item = IVec3>,
    ) -> Vec<Option<EditBucket<I>>> {
        self.buckets_in(GridId::WORLD, positions)
    }

    /// The committed edits in each of `grid`'s level-0 chunks at `positions`,
    /// as [`buckets`](Self::buckets) gives the world's.
    #[cfg(feature = "light_propagation")]
    pub(crate) fn buckets_in(
        &self,
        grid: GridId,
        positions: impl Iterator<Item = IVec3>,
    ) -> Vec<Option<EditBucket<I>>> {
        let buckets = self.committed.read().unwrap();
        positions
            .map(|position| {
                buckets
                    .get(&GridKey::level_0(grid, position))
                    .filter(|bucket| !bucket.is_empty())
                    .cloned()
            })
            .collect()
    }

    /// The edit sequence of the world's level-0 chunk at `position`: 0 for a
    /// chunk with no edits.
    #[cfg(test)]
    pub(crate) fn edit_sequence(&self, position: IVec3) -> u64 {
        self.edit_sequence_in(GridKey::level_0(GridId::WORLD, position))
    }

    /// The edit sequence of the level-0 chunk at `key`: 0 for a chunk with
    /// no edits.
    fn edit_sequence_in(&self, key: GridKey) -> u64 {
        let buckets = self.committed.read().unwrap();
        if buckets.is_empty() {
            return 0;
        }
        buckets.get(&key).map_or(0, |bucket| bucket.seq)
    }

    /// A stamp of the voxel edits of the world's level-0 chunk at `position`. Work
    /// that reads the chunk's voxels notes it when it starts, and its result
    /// is stale if the stamp has moved since. A later stamp is larger.
    ///
    /// It is the chunk's edit sequence plus the forget epoch, which every
    /// forget raises past each stamp handed out before it. Forgetting sets
    /// the sequence back to 0, and the epoch keeps the stamp from ever going
    /// back to a value it had, when the chunk's edits may have been
    /// different. A forget moves the stamp of every position, edited or not.
    #[cfg(feature = "light_propagation")]
    pub(crate) fn edit_stamp(&self, position: IVec3) -> u64 {
        self.edit_stamp_in(GridKey::level_0(GridId::WORLD, position))
    }

    /// A stamp of the voxel edits of the level-0 chunk at `key`, as
    /// [`edit_stamp`](Self::edit_stamp) gives the world's. Only a forget of
    /// the world raises the forget epoch.
    #[cfg(any(feature = "light_propagation", feature = "dislodged_fragments"))]
    pub(crate) fn edit_stamp_in(&self, key: GridKey) -> u64 {
        stamp_of(&self.committed, &self.forget_epoch, key)
    }

    /// A reader of `grid`'s [edit stamps](Self::edit_stamp_in) that works
    /// from any thread.
    #[cfg(feature = "dislodged_fragments")]
    pub(crate) fn stamps_in(&self, grid: GridId) -> EditStamps<I> {
        EditStamps {
            committed: self.committed.clone(),
            epoch: self.forget_epoch.clone(),
            grid,
        }
    }

    /// The forget epoch, which moves on at each forget of the world's edits
    /// and at nothing else.
    #[cfg(feature = "dislodged_fragments")]
    pub(crate) fn forget_epoch(&self) -> u64 {
        self.forget_epoch.load(Ordering::Relaxed)
    }

    /// Whether `stamp`, an [`edit_stamp`](Self::edit_stamp) read since the
    /// last forget, is of a chunk whose edit sequence is above 0: one that
    /// holds edits, or did since the last forget.
    #[cfg(feature = "light_propagation")]
    pub(crate) fn stamp_has_edits(&self, stamp: u64) -> bool {
        stamp > self.forget_epoch.load(Ordering::Relaxed)
    }

    /// Whether edits have been set, cleared or forgotten since the last
    /// commit.
    #[cfg(feature = "light_propagation")]
    pub(crate) fn has_pending(&self) -> bool {
        !self.pending.lock().unwrap().is_empty()
            || !self.forgotten.lock().unwrap().is_empty()
    }

    /// Whether `grid` has edits set since the last commit.
    #[cfg(feature = "sub_grids")]
    pub(crate) fn has_pending_in(&self, grid: GridId) -> bool {
        self.pending
            .lock()
            .unwrap()
            .grid_entries(grid)
            .next()
            .is_some()
    }

    /// The committed edits, read once for a frame.
    pub(crate) fn committed(&self) -> CommittedEdits<'_, I> {
        CommittedEdits(self.committed.read().unwrap())
    }
}

/// The edit stamp of the level-0 chunk at `key`: its edit sequence in
/// `committed`, plus `epoch`. The epoch is read with the edits locked, so it
/// pairs with the sequences it belongs to.
#[cfg(any(feature = "light_propagation", feature = "dislodged_fragments"))]
fn stamp_of<I>(committed: &Committed<I>, epoch: &AtomicU64, key: GridKey) -> u64 {
    let buckets = committed.read().unwrap();
    let epoch = epoch.load(Ordering::Relaxed);
    if buckets.is_empty() {
        return epoch;
    }
    epoch + buckets.get(&key).map_or(0, |bucket| bucket.seq)
}

/// Reads one grid's [edit stamps](VoxelEdits::edit_stamp_in) from any
/// thread, as they are at the time of each read.
#[cfg(feature = "dislodged_fragments")]
pub(crate) struct EditStamps<I> {
    committed: Committed<I>,
    epoch: Arc<AtomicU64>,
    grid: GridId,
}

#[cfg(feature = "dislodged_fragments")]
impl<I> EditStamps<I> {
    /// The edit stamp of the grid's level-0 chunk at `chunk`.
    pub fn get(&self, chunk: IVec3) -> u64 {
        let key = GridKey::level_0(self.grid, chunk);
        stamp_of(&self.committed, &self.epoch, key)
    }
}

/// The committed edits, held for reading.
pub(crate) struct CommittedEdits<'a, I>(RwLockReadGuard<'a, BucketMap<I>>);

impl<I> CommittedEdits<'_, I> {
    /// Whether an edit lies in a level-0 chunk that the chunk task of the
    /// world's chunk at `key` reads, within its extent or reached by its
    /// padding.
    ///
    /// Such an edit may change the chunk's voxels, so the chunk's fill hint
    /// can't be trusted. A bucket left empty by a clear holds no edit.
    /// `padding` is the chunk's [`padding_depth`].
    ///
    /// [`padding_depth`]: crate::chunk::padding_depth
    pub fn reach(&self, key: ChunkKey, padding: IVec3) -> bool {
        let buckets = &self.0;
        if buckets.is_empty() {
            return false;
        }
        if key.lod_level == 0 {
            return (0..27).any(|i| {
                buckets
                    .get(&GridKey::level_0(
                        GridId::WORLD,
                        key.position + around_offset(i),
                    ))
                    .is_some_and(|bucket| !bucket.is_empty())
            });
        }
        let (min, max) = buckets_read_by(key, padding);
        buckets.grid_entries(GridId::WORLD).any(|(key, bucket)| {
            key.position().cmpge(min).all()
                && key.position().cmplt(max).all()
                && !bucket.is_empty()
        })
    }
}

impl<I: Copy + PartialEq> CommittedEdits<'_, I> {
    /// Whether `grid` has a committed edit in the box from `min` to `max`,
    /// both inclusive. A sub-grid's committed edits are its solids, since its
    /// commit removes a voxel set to one that isn't solid. Its cost grows
    /// with the level-0 chunks the box reaches into.
    #[cfg(feature = "sub_grids")]
    pub fn holds_edit_within(&self, grid: GridId, min: IVec3, max: IVec3) -> bool {
        let (chunk_min, chunk_max) = (chunk_containing(min), chunk_containing(max));
        box_positions(chunk_min, chunk_max).any(|chunk| {
            let Some(bucket) = self.0.get(&GridKey::level_0(grid, chunk)) else {
                return false;
            };
            let chunk_first = chunk * CHUNK_SIZE_I;
            bucket.any_within(
                chunk_first.max(min),
                (chunk_first + CHUNK_SIZE_I - 1).min(max),
            )
        })
    }

    /// The committed edit at `position` in `grid`, if any.
    #[cfg(all(feature = "sub_grids", feature = "light_propagation"))]
    pub fn get_in(&self, grid: GridId, position: IVec3) -> Option<WorldVoxel<I>> {
        self.0
            .get(&GridKey::level_0(grid, chunk_containing(position)))?
            .get(position)
    }

    /// The committed edits of the level-0 chunk at `key`, if any.
    #[cfg(all(feature = "sub_grids", feature = "light_propagation"))]
    pub fn bucket_in(&self, key: GridKey) -> Option<&EditBucket<I>> {
        self.0.get(&key)
    }
}

/// The offset of the `i`th of the 27 level-0 chunks around a chunk, x varying
/// fastest, as [`Buckets::Around`] stores them.
fn around_offset(i: usize) -> IVec3 {
    let i = i as i32;
    IVec3::new(i % 3, i / 3 % 3, i / 9) - 1
}

/// The level-0 chunk positions whose edits the chunk task of the chunk at
/// `key`, above level 0, reads. Returns `min` inclusive to `max` exclusive on
/// every axis.
///
/// `padding` is how many voxels deep the chunk's padding is along each axis. It
/// reaches that many voxels' worth of level-0 chunks past the extent.
fn buckets_read_by(key: ChunkKey, padding: IVec3) -> (IVec3, IVec3) {
    let padding = (padding + CHUNK_SIZE_I - 1) / CHUNK_SIZE_I;
    (
        key.position - padding,
        key.position + key.extent() + padding,
    )
}

/// The world's chunks at `lod_level` whose padded voxel data includes the
/// voxel at `position`.
///
/// That is the chunk containing the voxel, plus each neighbouring chunk across
/// a face, edge or corner that the voxel lies within `padding` voxels of along
/// each axis. `padding` is the [`padding_depth`] of the chunks at `lod_level`.
///
/// [`padding_depth`]: crate::chunk::padding_depth
#[cfg(test)]
pub(crate) fn chunks_including(
    position: IVec3,
    lod_level: LodLevel,
    padding: IVec3,
) -> impl Iterator<Item = ChunkKey> {
    chunks_including_box(EditedBox::world(position, position), lod_level, padding)
        .map(|key| key.key())
}

/// The chunks at `lod_level` of the box's grid whose padded voxel data
/// includes any voxel of `voxels`. See [`ChunkRange`].
pub(crate) fn chunks_including_box(
    voxels: EditedBox,
    lod_level: LodLevel,
    padding: IVec3,
) -> impl Iterator<Item = GridKey> {
    let range = ChunkRange::including_box(voxels, lod_level, padding);
    let grid = range.grid;
    // Within the chunks holding `i32` voxel positions, so within `i32`.
    let (low, high) = (range.low.as_ivec3(), range.high.as_ivec3());
    let extent = 1 << lod_level;
    (low.z..=high.z).flat_map(move |z| {
        (low.y..=high.y).flat_map(move |y| {
            (low.x..=high.x).map(move |x| {
                GridKey::new(
                    grid,
                    ChunkKey {
                        position: IVec3::new(x, y, z) * extent,
                        lod_level,
                    },
                )
            })
        })
    })
}

/// The chunks of `grid` at one LOD level whose padded voxel data includes any
/// voxel of a box: on each axis, the chunk coordinates from `low` to `high`,
/// both inclusive, counted in chunks of that level. An axis on which `low` is
/// past `high` holds none.
///
/// A chunk at chunk coordinate `c` along an axis holds the padded voxels from
/// `c * E - P` up to but not including `c * E + E + P`, with `E` its voxel
/// extent and `P` its padding depth. The range is worked out in `i64` and
/// kept to the chunks holding `i32` voxel positions, so a box at the edge of
/// the voxel positions overflows nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ChunkRange {
    pub grid: GridId,
    pub low: I64Vec3,
    pub high: I64Vec3,
}

impl ChunkRange {
    /// The chunks at `lod_level` of the box's grid, whose padding is
    /// `padding` deep, whose padded voxel data includes any voxel of
    /// `voxels`.
    pub fn including_box(voxels: EditedBox, lod_level: LodLevel, padding: IVec3) -> Self {
        let EditedBox { grid, min, max } = voxels;
        let extent = I64Vec3::splat((CHUNK_SIZE_I as i64) << lod_level);
        let padding = padding.as_i64vec3();
        let low = (min.as_i64vec3() - padding - extent).div_euclid(extent) + 1;
        let high = (max.as_i64vec3() + padding).div_euclid(extent);
        let first = I64Vec3::splat(i32::MIN as i64).div_euclid(extent);
        let last = I64Vec3::splat(i32::MAX as i64).div_euclid(extent);
        Self {
            grid,
            low: low.max(first),
            high: high.min(last),
        }
    }

    /// How many chunks the range holds, saturating rather than overflowing.
    pub fn chunk_count(&self) -> i64 {
        let size = (self.high - self.low + 1).max(I64Vec3::ZERO);
        size.x.saturating_mul(size.y).saturating_mul(size.z)
    }

    /// Whether the range holds the chunk at `key`, which is at the range's
    /// LOD level.
    pub fn contains(&self, key: GridKey) -> bool {
        let coordinate = (key.position() >> i32::from(key.lod_level())).as_i64vec3();
        key.grid() == self.grid
            && coordinate.cmpge(self.low).all()
            && coordinate.cmple(self.high).all()
    }
}

/// Reads one grid's voxel edits from any thread.
pub(crate) struct VoxelEditReader<I> {
    grid: GridId,
    pending: Arc<BucketMap<I>>,
    committed: Committed<I>,
}

impl<I: Copy + PartialEq> VoxelEditReader<I> {
    pub fn get(&self, position: IVec3) -> Option<WorldVoxel<I>> {
        let chunk = GridKey::level_0(self.grid, chunk_containing(position));
        if let Some(bucket) = self.pending.get(&chunk) {
            if let Some(voxel) = bucket.get(position) {
                return Some(voxel);
            }
            // The commit replaces the committed edits with this bucket's.
            if bucket.replaced {
                return None;
            }
        }
        let buckets = self.committed.read().unwrap();
        buckets.get(&chunk)?.get(position)
    }
}

/// The voxel edits a chunk task reads, taken when it starts: those of the
/// level-0 chunks in its extent and of the ones its padding reaches into.
pub(crate) struct ChunkEdits<I> {
    /// The chunk's minimum corner, in level-0 chunks.
    chunk_pos: IVec3,
    buckets: Buckets<I>,
}

/// The edit buckets a chunk task reads, by level-0 chunk.
enum Buckets<I> {
    /// For a level-0 chunk: by offset from the chunk, x varying fastest.
    Around([Option<EditBucket<I>>; 27]),
    /// For a chunk above level 0: by level-0 chunk position.
    Within(HashMap<IVec3, EditBucket<I>>),
}

impl<I: Copy + PartialEq> ChunkEdits<I> {
    /// Returns no edits, for a task that reads no voxel edits because it
    /// meshes the published voxels of the level-0 chunk at `chunk_pos` again.
    pub fn none(chunk_pos: IVec3) -> Self {
        Self {
            chunk_pos,
            buckets: Buckets::Around(std::array::from_fn(|_| None)),
        }
    }

    pub fn is_empty(&self) -> bool {
        match &self.buckets {
            Buckets::Around(around) => around.iter().all(Option::is_none),
            Buckets::Within(within) => within.is_empty(),
        }
    }

    // Kept out of the chunk task's body: inlined there, it changes how the
    // compiler lays out the task's loop for chunks without edits, which most
    // chunks are, and slows their generation though they never call it.
    #[inline(never)]
    pub fn get(&self, position: IVec3) -> Option<WorldVoxel<I>> {
        let chunk_pos = chunk_containing(position);
        match &self.buckets {
            Buckets::Around(around) => {
                let offset = chunk_pos - self.chunk_pos + 1;
                if offset.cmplt(IVec3::ZERO).any() || offset.cmpgt(IVec3::splat(2)).any()
                {
                    return None;
                }
                let i = (offset.x + offset.y * 3 + offset.z * 9) as usize;
                around[i].as_ref()?.get(position)
            }
            Buckets::Within(within) => within.get(&chunk_pos)?.get(position),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::{padding_depth, PADDED_CHUNK_SIZE};
    use bevy::platform::collections::HashSet;
    use std::sync::atomic::{AtomicU32, Ordering};

    type Edits = VoxelEdits<(), u8>;

    const LAST: i32 = CHUNK_SIZE_I - 1;

    /// The padding depth of a chunk at `lod_level` with the default data shape.
    fn default_padding(lod_level: LodLevel) -> IVec3 {
        padding_depth(UVec3::splat(PADDED_CHUNK_SIZE), lod_level)
    }

    /// Sets one voxel and commits it, returning the voxels that changed.
    fn commit_one(edits: &Edits, position: IVec3, voxel: WorldVoxel) -> Vec<IVec3> {
        edits.set(position, voxel);
        changed_voxels(&edits.commit())
    }

    /// The positions of every voxel in `sets`.
    fn changed_voxels(sets: &[ChangeSet<u8>]) -> Vec<IVec3> {
        sets.iter()
            .flat_map(|set| set.voxels.iter().map(|(position, _)| *position))
            .collect()
    }

    /// The voxels of the chunk at `chunk_pos`, x varying fastest.
    fn every_voxel_of(chunk_pos: IVec3) -> impl Iterator<Item = IVec3> {
        let min = chunk_pos * CHUNK_SIZE_I;
        (0..CHUNK_SIZE_I).flat_map(move |z| {
            (0..CHUNK_SIZE_I).flat_map(move |y| {
                (0..CHUNK_SIZE_I).map(move |x| min + IVec3::new(x, y, z))
            })
        })
    }

    #[test]
    fn a_commit_reports_the_changed_voxels_of_each_chunk_with_their_new_edits() {
        let edits = Edits::default();
        let in_origin = IVec3::new(1, 2, 3);
        let below_origin = IVec3::new(-1, 2, 3);
        edits.set(in_origin, WorldVoxel::Solid(1));
        edits.set(below_origin, WorldVoxel::Air);

        let mut sets = edits.commit();
        sets.sort_by_key(|set| set.chunk.x);

        assert_eq!(sets.len(), 2);
        assert_eq!(sets[0].chunk, IVec3::new(-1, 0, 0));
        assert_eq!(sets[0].voxels, vec![(below_origin, Some(WorldVoxel::Air))]);
        assert_eq!(sets[1].chunk, IVec3::ZERO);
        assert_eq!(
            sets[1].voxels,
            vec![(in_origin, Some(WorldVoxel::Solid(1)))]
        );
        assert!(sets.iter().all(|set| !set.replaced));
    }

    /// An edit delta of the chunk at the origin, setting the voxels at
    /// `positions` to `Solid(1)`.
    fn delta(seq: u64, full: bool, positions: &[IVec3]) -> EditDelta<u8> {
        let voxels = positions
            .iter()
            .map(|&position| (voxel_index(position) as u16, WorldVoxel::Solid(1)))
            .collect();
        EditDelta::new(IVec3::ZERO, seq, full, voxels)
    }

    #[test]
    fn a_full_delta_commits_as_replaced_with_the_edits_it_removed() {
        let edits = Edits::default();
        let (removed, kept, added) = (IVec3::X, IVec3::Y, IVec3::Z);
        edits.set(removed, WorldVoxel::Solid(2));
        edits.set(kept, WorldVoxel::Solid(1));
        edits.commit();

        assert_eq!(edits.apply(delta(10, true, &[kept, added])), Ok(()));
        let sets = edits.commit();

        assert_eq!(
            sets,
            vec![ChangeSet {
                grid: GridId::WORLD,
                chunk: IVec3::ZERO,
                replaced: true,
                seq: 10,
                voxels: vec![(removed, None), (added, Some(WorldVoxel::Solid(1)))],
                // This world doesn't record origins.
                #[cfg(feature = "dislodged_fragments")]
                origin: ChangeOrigin::Local,
            }]
        );
        assert_eq!(
            sets[0].removed_boxes().collect::<Vec<_>>(),
            vec![EditedBox {
                grid: GridId::WORLD,
                min: removed,
                max: removed
            }]
        );
        assert_eq!(edits.reader().get(removed), None);
    }

    #[test]
    fn a_few_removed_edits_reach_only_the_chunks_beside_each_of_them() {
        let edits = Edits::default();
        // Opposite corners of the chunk at the origin.
        let (low, high) = (IVec3::ZERO, IVec3::splat(LAST));
        commit_one(&edits, low, WorldVoxel::Solid(1));
        commit_one(&edits, high, WorldVoxel::Solid(1));

        edits.clear_all();
        let sets = edits.commit();
        let padding = default_padding(0);
        let reached: HashSet<ChunkKey> = sets[0]
            .removed_boxes()
            .flat_map(|removed| {
                chunks_including_box(removed, 0, padding).map(|key| key.key())
            })
            .collect();

        // The eight chunks around each corner, the origin's counted once.
        assert_eq!(reached.len(), 15);
        assert!(!reached.contains(&ChunkKey::new(IVec3::new(1, -1, 0), 0)));
    }

    #[test]
    fn a_clear_commits_as_replaced_with_the_edits_it_removed() {
        let edits = Edits::default();
        let (inside, outside) = (IVec3::new(1, 1, 1), IVec3::new(9, 1, 1));
        edits.set(inside, WorldVoxel::Solid(1));
        edits.set(outside, WorldVoxel::Solid(1));
        edits.commit();

        edits.clear_region(IVec3::ZERO, IVec3::splat(4));
        // The cleared edit is gone from the reader before the commit too.
        assert_eq!(edits.reader().get(inside), None);
        let sets = edits.commit();

        assert_eq!(
            sets,
            vec![ChangeSet {
                grid: GridId::WORLD,
                chunk: IVec3::ZERO,
                replaced: true,
                seq: 3,
                voxels: vec![(inside, None)],
                #[cfg(feature = "dislodged_fragments")]
                origin: ChangeOrigin::Local,
            }]
        );
        assert_eq!(edits.reader().get(outside), Some(WorldVoxel::Solid(1)));
    }

    #[test]
    fn a_clear_in_a_dense_bucket_removes_only_the_edits_in_its_box() {
        let edits = Edits::default();
        let full = IVec3::splat(CHUNK_SIZE_I);
        edits.set_region(IVec3::ZERO, full, |_| Some(WorldVoxel::Solid(1)));
        edits.commit();

        edits.clear_region(IVec3::new(0, 0, 0), IVec3::new(2, 1, 1));
        let sets = edits.commit();

        assert_eq!(changed_voxels(&sets), vec![IVec3::ZERO, IVec3::X]);
        assert_eq!(edits.edit_sequence(IVec3::ZERO), CHUNK_VOXELS as u64 + 2);
        assert_eq!(edits.full_delta(IVec3::ZERO).len(), CHUNK_VOXELS - 2);
    }

    /// Whether the committed bucket of the chunk at `chunk` is an array.
    fn is_dense(edits: &Edits, chunk: IVec3) -> bool {
        matches!(
            edits
                .committed
                .read()
                .unwrap()
                .get(&GridKey::level_0(GridId::WORLD, chunk))
                .unwrap()
                .store,
            Store::Dense { .. }
        )
    }

    #[test]
    fn a_dense_bucket_cleared_of_most_of_its_edits_turns_back_into_a_map() {
        let edits = Edits::default();
        let full = IVec3::splat(CHUNK_SIZE_I);
        edits.set_region(IVec3::ZERO, full, |_| Some(WorldVoxel::Solid(1)));
        edits.commit();
        assert!(is_dense(&edits, IVec3::ZERO));

        // Clearing a few edits keeps the array.
        edits.clear_region(IVec3::ZERO, IVec3::new(2, 1, 1));
        edits.commit();
        assert!(is_dense(&edits, IVec3::ZERO));

        // All but the bottom slab of 32 x 32 voxels.
        edits.clear_region(IVec3::new(0, 1, 0), full);
        edits.commit();
        assert!(!is_dense(&edits, IVec3::ZERO));
        assert_eq!(edits.full_delta(IVec3::ZERO).len(), 32 * 32 - 2);
        assert_eq!(
            edits.reader().get(IVec3::new(5, 0, 5)),
            Some(WorldVoxel::Solid(1))
        );

        edits.clear_all();
        edits.commit();
        assert!(!is_dense(&edits, IVec3::ZERO));
        assert_eq!(edits.full_delta(IVec3::ZERO).len(), 0);
    }

    #[test]
    fn forgetting_hands_on_every_edit_removed_and_reports_none() {
        let edits = Edits::default();
        edits.set(IVec3::ONE, WorldVoxel::Solid(1));
        edits.commit();
        edits.set(IVec3::splat(2), WorldVoxel::Solid(1));

        edits.forget();

        assert!(edits.commit().is_empty());
        assert_eq!(edits.edit_sequence(IVec3::ZERO), 0);
        assert_eq!(edits.reader().get(IVec3::splat(2)), None);
        assert_eq!(
            edits.take_forgotten(),
            vec![ChangeSet {
                grid: GridId::WORLD,
                chunk: IVec3::ZERO,
                replaced: true,
                seq: 0,
                voxels: vec![(IVec3::ONE, None)],
                #[cfg(feature = "dislodged_fragments")]
                origin: ChangeOrigin::Elsewhere,
            }]
        );
        assert!(edits.take_forgotten().is_empty());
    }

    #[cfg(feature = "light_propagation")]
    #[test]
    fn a_forgotten_chunks_edit_stamp_never_returns_to_a_value_it_had() {
        let edits = Edits::default();
        edits.set(IVec3::ONE, WorldVoxel::Solid(1));
        edits.commit();
        let before = edits.edit_stamp(IVec3::ZERO);

        edits.forget();
        assert!(edits.edit_stamp(IVec3::ZERO) > before);
        edits.set(IVec3::ONE, WorldVoxel::Solid(2));
        edits.commit();
        assert_eq!(edits.edit_sequence(IVec3::ZERO), 1);
        assert!(edits.edit_stamp(IVec3::ZERO) > before + 1);
    }

    #[cfg(feature = "light_propagation")]
    #[test]
    fn after_a_forget_every_stamp_is_past_each_stamp_handed_out_before() {
        let edits = Edits::default();
        // Three edits in the chunk at the origin, one in the chunk above it
        // along z.
        let in_z = IVec3::new(0, 0, 32);
        for x in 0..3 {
            edits.set(IVec3::new(x, 0, 0), WorldVoxel::Solid(1));
        }
        edits.set(in_z, WorldVoxel::Solid(1));
        edits.commit();
        let highest = edits
            .edit_stamp(IVec3::ZERO)
            .max(edits.edit_stamp(IVec3::Z));
        assert!(edits.stamp_has_edits(edits.edit_stamp(IVec3::ZERO)));

        edits.forget();
        for chunk in [IVec3::ZERO, IVec3::Z, IVec3::X] {
            assert!(edits.edit_stamp(chunk) > highest, "{chunk}");
            assert!(!edits.stamp_has_edits(edits.edit_stamp(chunk)), "{chunk}");
        }

        // An edit in the chunk along z alone, then a second forget.
        edits.set(in_z, WorldVoxel::Solid(2));
        edits.commit();
        let highest = edits.edit_stamp(IVec3::Z);
        assert!(edits.stamp_has_edits(highest));
        edits.forget();
        assert!(edits.edit_stamp(IVec3::ZERO) > highest);
    }

    #[test]
    fn voxels_set_after_an_applied_delta_move_the_sequence_on_from_it() {
        let edits = Edits::default();
        assert_eq!(
            edits.apply(delta(5, false, &[IVec3::X])),
            Err(EditGap {
                chunk: IVec3::ZERO,
                local: 0,
                received: 5,
            })
        );
        assert_eq!(edits.apply(delta(1, false, &[IVec3::X])), Ok(()));
        edits.set(IVec3::Y, WorldVoxel::Solid(3));

        let sets = edits.commit();
        assert_eq!((sets[0].seq, sets[0].replaced), (2, false));
        assert_eq!(edits.edit_sequence(IVec3::ZERO), 2);
    }

    #[test]
    fn voxels_set_before_an_applied_delta_leave_its_sequence_untold() {
        let edits = Edits::default();
        edits.set(IVec3::Y, WorldVoxel::Solid(3));
        edits.set(IVec3::Z, WorldVoxel::Solid(3));
        assert_eq!(edits.apply(delta(1, false, &[IVec3::X])), Ok(()));

        let sets = edits.commit();
        // Three voxels changed, but the sequence is the delta's, so the
        // sequence before can't be worked out from them.
        assert_eq!(sets[0].voxels.len(), 3);
        assert_eq!((sets[0].seq, sets[0].replaced), (1, true));
    }

    #[cfg(feature = "sub_grids")]
    #[test]
    fn a_sub_grids_bounds_follow_its_commits_and_its_pending_edits_and_go_with_it() {
        let edits = Edits::default();
        let (a, b) = (GridId::new(1), GridId::new(2));
        let (low, far) = (IVec3::new(-3, 2, 5), IVec3::new(70, 4, 1));
        edits.set_in(a, low, WorldVoxel::Solid(1));
        edits.set_in(a, far, WorldVoxel::Solid(1));
        edits.set_in(b, IVec3::ONE, WorldVoxel::Solid(1));
        edits.commit_all(&mut Vec::new());
        assert_eq!(edits.solid_bounds_in(a), Some((low.min(far), low.max(far))));
        assert_eq!(edits.solid_bounds_in(b), Some((IVec3::ONE, IVec3::ONE)));

        // A pending removal shows at once, and the commit keeps it.
        edits.set_in(a, far, WorldVoxel::Air);
        assert_eq!(edits.solid_bounds_in(a), Some((low, low)));
        edits.commit_all(&mut Vec::new());
        assert_eq!(edits.solid_bounds_in(a), Some((low, low)));

        edits.drop_grid(a);
        assert_eq!(edits.solid_bounds_in(a), None);
        assert_eq!(edits.solid_bounds_in(b), Some((IVec3::ONE, IVec3::ONE)));
    }

    #[cfg(feature = "sub_grids")]
    #[test]
    fn a_sub_grid_commits_air_unset_and_a_removed_box_as_removals_without_a_replace() {
        let edits = Edits::default();
        let grid = GridId::new(1);
        let (air, unset, boxed, kept) = (IVec3::X, IVec3::Y, IVec3::Z, IVec3::splat(9));
        for position in [air, unset, boxed, kept] {
            edits.set_in(grid, position, WorldVoxel::Solid(1));
        }
        edits.commit_all(&mut Vec::new());

        edits.set_in(grid, air, WorldVoxel::Air);
        edits.set_in(grid, unset, WorldVoxel::Unset);
        edits.remove_region_in(grid, boxed, boxed + 1);
        // Air where the sub-grid holds nothing removes nothing.
        edits.set_in(grid, IVec3::splat(5), WorldVoxel::Air);
        let mut sets = edits.commit_all(&mut Vec::new());
        sets[0]
            .voxels
            .sort_by_key(|(position, _)| position.to_array());

        assert_eq!(
            sets,
            vec![ChangeSet {
                grid,
                chunk: IVec3::ZERO,
                replaced: false,
                seq: 7,
                voxels: vec![(boxed, None), (unset, None), (air, None)],
                #[cfg(feature = "dislodged_fragments")]
                origin: ChangeOrigin::Local,
            }]
        );
        assert_eq!(edits.edited_chunks_in(grid), vec![(IVec3::ZERO, 7)]);
        assert_eq!(edits.solid_bounds_in(grid), Some((kept, kept)));
    }

    #[cfg(feature = "sub_grids")]
    #[test]
    fn a_full_delta_applied_to_a_sub_grid_commits_only_its_solids() {
        let edits = Edits::default();
        let grid = GridId::new(1);
        let (solid, air, unset) = (IVec3::X, IVec3::Y, IVec3::Z);
        let at = |position: IVec3| voxel_index(position) as u16;
        edits
            .apply_in(
                grid,
                EditDelta::new(
                    IVec3::ZERO,
                    3,
                    true,
                    vec![
                        (at(solid), WorldVoxel::Solid(1)),
                        (at(air), WorldVoxel::Air),
                        (at(unset), WorldVoxel::Unset),
                    ],
                ),
            )
            .unwrap();
        edits.commit_all(&mut Vec::new());

        assert_eq!(
            edits.full_delta_in(grid, IVec3::ZERO),
            EditDelta::new(
                IVec3::ZERO,
                3,
                true,
                vec![(at(solid), WorldVoxel::Solid(1))]
            )
        );
        assert_eq!(edits.solid_bounds_in(grid), Some((solid, solid)));
    }

    #[cfg(feature = "sub_grids")]
    #[test]
    fn a_commit_notes_the_sub_grids_it_fills_or_empties() {
        let edits = Edits::default();
        let (a, b) = (GridId::new(1), GridId::new(2));
        let commit = |edits: &Edits| {
            let mut flipped = Vec::new();
            edits.commit_all(&mut flipped);
            flipped.sort_by_key(|grid| *grid != a);
            flipped
        };
        edits.set_in(a, IVec3::X, WorldVoxel::Solid(1));
        edits.set_in(b, IVec3::X, WorldVoxel::Solid(1));
        edits.set(IVec3::X, WorldVoxel::Solid(1));
        assert_eq!(commit(&edits), vec![a, b], "the first solids");

        edits.set_in(a, IVec3::new(70, 0, 0), WorldVoxel::Solid(1));
        edits.set_in(b, IVec3::X, WorldVoxel::Air);
        assert_eq!(commit(&edits), vec![b], "a second solid, and the last gone");

        edits.set_in(b, IVec3::Y, WorldVoxel::Air);
        edits.set(IVec3::X, WorldVoxel::Air);
        assert_eq!(
            commit(&edits),
            vec![],
            "air in an empty sub-grid, and the world"
        );

        edits.set_in(a, IVec3::X, WorldVoxel::Unset);
        edits.set_in(b, IVec3::Y, WorldVoxel::Solid(1));
        edits.set_in(b, IVec3::Y, WorldVoxel::Air);
        assert_eq!(
            commit(&edits),
            vec![],
            "one of two gone, and set and taken back"
        );
    }

    #[test]
    fn unset_is_an_edit_like_any_other() {
        let edits = Edits::default();
        let position = IVec3::new(4, 4, 4);

        assert_eq!(
            commit_one(&edits, position, WorldVoxel::Unset),
            vec![position]
        );
        assert_eq!(edits.reader().get(position), Some(WorldVoxel::Unset));
    }

    #[test]
    fn the_edit_sequence_counts_every_voxel_whose_edit_changed() {
        let edits = Edits::default();
        assert_eq!(edits.edit_sequence(IVec3::ZERO), 0);

        for x in 0..3 {
            edits.set(IVec3::new(x, 0, 0), WorldVoxel::Solid(1));
        }
        edits.commit();
        assert_eq!(edits.edit_sequence(IVec3::ZERO), 3);

        // The same voxels again change nothing; one new voxel moves it on.
        edits.set(IVec3::ZERO, WorldVoxel::Solid(1));
        edits.set(IVec3::X, WorldVoxel::Solid(2));
        edits.commit();
        assert_eq!(edits.edit_sequence(IVec3::ZERO), 4);
        assert_eq!(edits.edit_sequence(IVec3::X), 0);
    }

    #[test]
    fn a_region_whose_voxels_all_return_none_leaves_no_edits() {
        let edits = Edits::default();
        edits.set_region(IVec3::ZERO, IVec3::splat(CHUNK_SIZE_I), |_| None);

        assert!(edits.commit().is_empty());
        assert!(!edits
            .committed()
            .reach(ChunkKey::new(IVec3::ZERO, 0), default_padding(0)));
    }

    #[test]
    fn an_empty_or_inverted_region_sets_nothing() {
        let edits = Edits::default();
        let set = |min: IVec3, max: IVec3| {
            edits.set_region(min, max, |position| {
                panic!("asked for {position} in an empty box")
            });
        };
        set(IVec3::ZERO, IVec3::ZERO);
        set(IVec3::ZERO, IVec3::new(4, 0, 4));
        set(IVec3::splat(4), IVec3::ZERO);

        assert!(edits.commit().is_empty());
    }

    #[test]
    fn a_region_sets_the_voxels_it_returns_across_chunks() {
        let edits = Edits::default();
        let (min, max) = (IVec3::new(-2, 0, 0), IVec3::new(2, 2, 1));
        edits.set_region(min, max, |position| {
            (position.y == 0).then_some(WorldVoxel::Solid(position.x as u8))
        });

        let mut changed = changed_voxels(&edits.commit());
        changed.sort_by_key(|position| position.x);
        assert_eq!(
            changed,
            (-2..2).map(|x| IVec3::new(x, 0, 0)).collect::<Vec<_>>()
        );
        let reader = edits.reader();
        assert_eq!(
            reader.get(IVec3::new(-1, 0, 0)),
            Some(WorldVoxel::Solid(255))
        );
        assert_eq!(reader.get(IVec3::new(-1, 1, 0)), None);
    }

    #[test]
    fn a_region_reaching_the_highest_voxel_position_sets_it() {
        let edits = Edits::default();
        let top = IVec3::splat(i32::MAX);
        edits.set_region(top - 2, IVec3::MAX, |_| Some(WorldVoxel::Solid(1)));

        let reader = edits.reader();
        assert_eq!(reader.get(top - 1), Some(WorldVoxel::Solid(1)));
        assert_eq!(reader.get(top - 2), Some(WorldVoxel::Solid(1)));
        // `max` is exclusive.
        assert_eq!(reader.get(top), None);
    }

    #[test]
    fn a_region_asks_for_its_voxels_with_the_pending_edits_unlocked() {
        let edits = Edits::default();
        edits.set_region(IVec3::ZERO, IVec3::splat(4), |_| {
            // A lookup of the world's voxels, such as `get_voxel`, locks
            // them too.
            assert!(
                edits.pending.try_lock().is_ok(),
                "the pending edits are locked"
            );
            Some(WorldVoxel::Solid(1))
        });

        assert_eq!(changed_voxels(&edits.commit()).len(), 64);
    }

    #[test]
    fn a_chunk_with_many_edits_keeps_each_of_them() {
        let edits = Edits::default();
        let voxel = |position: IVec3| WorldVoxel::Solid((position.x + position.y) as u8);
        let set: Vec<IVec3> = every_voxel_of(IVec3::ZERO).take(DENSE_AT + 100).collect();
        for &position in &set {
            edits.set(position, voxel(position));
        }

        assert_eq!(edits.commit()[0].voxels.len(), set.len());
        assert_eq!(edits.edit_sequence(IVec3::ZERO), set.len() as u64);
        let reader = edits.reader();
        for &position in &set {
            assert_eq!(reader.get(position), Some(voxel(position)), "{position}");
        }
        let unset = every_voxel_of(IVec3::ZERO).nth(DENSE_AT + 100).unwrap();
        assert_eq!(reader.get(unset), None);
    }

    #[test]
    fn a_region_equal_to_a_few_committed_edits_changes_only_the_others() {
        let edits = Edits::default();
        let (same, other) = (IVec3::new(1, 1, 1), IVec3::new(2, 2, 2));
        for position in [same, other] {
            edits.set(position, WorldVoxel::Solid(1));
        }
        edits.commit();

        // A region over the whole chunk, setting only those two voxels.
        edits.set_region(IVec3::ZERO, IVec3::splat(CHUNK_SIZE_I), |position| {
            (position == same || position == other)
                .then(|| WorldVoxel::Solid(if position == same { 1 } else { 2 }))
        });

        assert_eq!(changed_voxels(&edits.commit()), vec![other]);
        assert_eq!(edits.edit_sequence(IVec3::ZERO), 3);
    }

    #[test]
    fn a_few_voxels_equal_to_a_full_chunk_of_edits_change_only_the_others() {
        let edits = Edits::default();
        edits.set_region(IVec3::ZERO, IVec3::splat(CHUNK_SIZE_I), |_| {
            Some(WorldVoxel::Solid(1))
        });
        edits.commit();

        let other = IVec3::new(2, 2, 2);
        edits.set(IVec3::ONE, WorldVoxel::Solid(1));
        edits.set(other, WorldVoxel::Solid(2));

        assert_eq!(changed_voxels(&edits.commit()), vec![other]);
    }

    #[test]
    fn a_full_chunk_set_again_with_one_voxel_different_changes_that_voxel() {
        let edits = Edits::default();
        let full = IVec3::splat(CHUNK_SIZE_I);
        edits.set_region(IVec3::ZERO, full, |_| Some(WorldVoxel::Solid(1)));
        edits.commit();

        let other = IVec3::new(2, 2, 2);
        edits.set_region(IVec3::ZERO, full, |position| {
            Some(WorldVoxel::Solid(if position == other { 2 } else { 1 }))
        });

        assert_eq!(changed_voxels(&edits.commit()), vec![other]);
    }

    /// The stale boxes of a commit of the first `count` voxels of the slice
    /// z = 7 of the chunk at the origin, x varying fastest.
    fn boxes_for_voxels_in_a_row(count: i32) -> Vec<EditedBox> {
        let edits = Edits::default();
        for i in 0..count {
            edits.set(
                IVec3::new(i % CHUNK_SIZE_I, i / CHUNK_SIZE_I, 7),
                WorldVoxel::Solid(1),
            );
        }
        let sets = edits.commit();
        assert_eq!(sets.len(), 1);
        sets[0].stale_boxes().collect()
    }

    #[test]
    fn a_few_changed_voxels_are_reported_one_by_one() {
        let boxes = boxes_for_voxels_in_a_row(BOXED_AT as i32);
        assert_eq!(boxes.len(), BOXED_AT);
        assert!(boxes.iter().all(|voxels| voxels.min == voxels.max));
    }

    #[test]
    fn many_changed_voxels_are_reported_as_the_box_around_them() {
        assert_eq!(
            boxes_for_voxels_in_a_row(BOXED_AT as i32 + 1),
            vec![EditedBox {
                grid: GridId::WORLD,
                min: IVec3::new(0, 0, 7),
                max: IVec3::new(LAST, 2, 7)
            }]
        );
    }

    /// The level-0 chunks that an edit at `position` makes stale.
    fn stale_after_editing(position: IVec3) -> HashSet<ChunkKey> {
        chunks_including(position, 0, default_padding(0)).collect()
    }

    fn chunks(positions: &[[i32; 3]]) -> HashSet<ChunkKey> {
        positions
            .iter()
            .copied()
            .map(|position| ChunkKey::new(IVec3::from_array(position), 0))
            .collect()
    }

    fn level_1_chunks(positions: &[[i32; 3]]) -> HashSet<ChunkKey> {
        positions
            .iter()
            .copied()
            .map(|position| ChunkKey::new(IVec3::from_array(position), 1))
            .collect()
    }

    #[test]
    fn edits_are_read_back_before_and_after_they_are_committed() {
        let edits = Edits::default();
        let position = IVec3::new(3, -40, 70);
        edits.set(position, WorldVoxel::Solid(2));

        assert_eq!(edits.reader().get(position), Some(WorldVoxel::Solid(2)));
        edits.commit();
        let reader = edits.reader();
        assert_eq!(reader.get(position), Some(WorldVoxel::Solid(2)));
        assert_eq!(reader.get(position + IVec3::X), None);
    }

    #[test]
    fn the_last_voxel_set_is_read_and_committed() {
        let edits = Edits::default();
        edits.set(IVec3::ZERO, WorldVoxel::Solid(1));
        edits.set(IVec3::ZERO, WorldVoxel::Solid(2));

        assert_eq!(edits.reader().get(IVec3::ZERO), Some(WorldVoxel::Solid(2)));
        edits.commit();
        assert_eq!(edits.reader().get(IVec3::ZERO), Some(WorldVoxel::Solid(2)));
    }

    #[test]
    fn a_reader_keeps_the_pending_edits_it_was_made_with() {
        let edits = Edits::default();
        edits.set(IVec3::ZERO, WorldVoxel::Solid(1));
        let reader = edits.reader();
        edits.set(IVec3::ZERO, WorldVoxel::Solid(2));

        assert_eq!(reader.get(IVec3::ZERO), Some(WorldVoxel::Solid(1)));
    }

    #[test]
    fn a_reader_sees_later_edits_once_they_are_committed() {
        let edits = Edits::default();
        let reader = edits.reader();
        edits.set(IVec3::ZERO, WorldVoxel::Solid(1));

        assert_eq!(reader.get(IVec3::ZERO), None);
        edits.commit();
        assert_eq!(reader.get(IVec3::ZERO), Some(WorldVoxel::Solid(1)));
    }

    #[test]
    fn a_reader_made_during_a_commit_sees_each_edit_pending_or_committed() {
        const ROUNDS: u32 = 100_000;
        let edits = VoxelEdits::<(), u32>::default();
        // The last voxel read. The writer commits each edit only once a reader
        // has seen it pending, so a reader made during the commit would notice
        // if the edit went missing.
        let read = AtomicU32::new(0);
        let went_back = std::thread::scope(|scope| {
            scope.spawn(|| {
                for n in 1..=ROUNDS {
                    edits.set(IVec3::ZERO, WorldVoxel::Solid(n));
                    while read.load(Ordering::Acquire) < n {
                        std::thread::yield_now();
                    }
                    edits.commit();
                }
            });

            let mut last = 0;
            let mut went_back = None;
            while last < ROUNDS {
                let n = match edits.reader().get(IVec3::ZERO) {
                    Some(WorldVoxel::Solid(n)) => n,
                    _ => 0,
                };
                if n < last {
                    went_back = Some((last, n));
                    break;
                }
                last = n;
                read.store(n, Ordering::Release);
            }
            // Lets the writer finish if the voxel went back.
            read.store(u32::MAX, Ordering::Release);
            went_back
        });
        assert_eq!(
            went_back, None,
            "the voxel was read as one value, then as an older one"
        );
    }

    #[test]
    fn committing_the_same_voxel_again_changes_nothing() {
        let edits = Edits::default();
        let position = IVec3::new(5, 5, 5);

        assert_eq!(
            commit_one(&edits, position, WorldVoxel::Solid(1)),
            vec![position]
        );
        assert!(commit_one(&edits, position, WorldVoxel::Solid(1)).is_empty());
    }

    #[test]
    fn committing_a_different_voxel_changes_it_again() {
        let edits = Edits::default();
        let position = IVec3::new(5, 5, 5);
        commit_one(&edits, position, WorldVoxel::Solid(1));

        assert_eq!(
            commit_one(&edits, position, WorldVoxel::Solid(2)),
            vec![position]
        );
        assert_eq!(edits.reader().get(position), Some(WorldVoxel::Solid(2)));
    }

    #[test]
    fn setting_a_committed_voxel_and_back_changes_nothing() {
        let edits = Edits::default();
        let position = IVec3::new(5, 5, 5);
        commit_one(&edits, position, WorldVoxel::Solid(1));

        edits.set(position, WorldVoxel::Solid(2));
        edits.set(position, WorldVoxel::Solid(1));
        assert!(edits.commit().is_empty());
    }

    #[test]
    fn an_edit_inside_a_chunk_makes_only_that_chunk_stale() {
        assert_eq!(
            stale_after_editing(IVec3::new(1, 1, LAST - 1)),
            chunks(&[[0, 0, 0]])
        );
    }

    #[test]
    fn an_edit_on_a_face_makes_both_chunks_sharing_it_stale() {
        assert_eq!(
            stale_after_editing(IVec3::new(0, 5, 5)),
            chunks(&[[0, 0, 0], [-1, 0, 0]])
        );
        assert_eq!(
            stale_after_editing(IVec3::new(5, LAST, 5)),
            chunks(&[[0, 0, 0], [0, 1, 0]])
        );
    }

    #[test]
    fn an_edit_on_an_edge_makes_all_four_chunks_sharing_it_stale() {
        assert_eq!(
            stale_after_editing(IVec3::new(5, 0, LAST)),
            chunks(&[[0, 0, 0], [0, -1, 0], [0, 0, 1], [0, -1, 1]])
        );
    }

    #[test]
    fn an_edit_on_a_corner_makes_all_eight_chunks_sharing_it_stale() {
        assert_eq!(
            stale_after_editing(IVec3::ZERO),
            chunks(&[
                [0, 0, 0],
                [-1, 0, 0],
                [0, -1, 0],
                [0, 0, -1],
                [-1, -1, 0],
                [-1, 0, -1],
                [0, -1, -1],
                [-1, -1, -1],
            ])
        );
        assert_eq!(
            stale_after_editing(IVec3::splat(LAST)),
            chunks(&[
                [0, 0, 0],
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
                [1, 1, 0],
                [1, 0, 1],
                [0, 1, 1],
                [1, 1, 1],
            ])
        );
    }

    #[test]
    fn an_edit_at_negative_coordinates_belongs_to_the_chunk_below_zero() {
        // Voxel -1 is the last voxel of chunk -1, next to chunk 0.
        assert_eq!(
            stale_after_editing(IVec3::new(-1, 5, 5)),
            chunks(&[[-1, 0, 0], [0, 0, 0]])
        );
        // Voxel -CHUNK_SIZE is the first voxel of chunk -1, next to chunk -2.
        assert_eq!(
            stale_after_editing(IVec3::new(-CHUNK_SIZE_I, 5, 5)),
            chunks(&[[-1, 0, 0], [-2, 0, 0]])
        );
    }

    #[test]
    fn an_edit_at_the_edge_of_the_voxel_positions_makes_only_its_own_chunk_stale() {
        for corner in [IVec3::MIN, IVec3::MAX] {
            let stale: Vec<ChunkKey> =
                chunks_including(corner, 0, default_padding(0)).collect();
            assert_eq!(stale, vec![ChunkKey::containing(corner, 0)]);
        }
    }

    #[test]
    fn the_chunks_including_every_voxel_position_are_counted_without_overflowing() {
        let range = ChunkRange::including_box(
            EditedBox::world(IVec3::MIN, IVec3::MAX),
            3,
            default_padding(3),
        );
        // Level-3 chunks are 256 voxels wide, so 2^24 of them span an axis.
        assert_eq!(range.low, I64Vec3::splat(-(1 << 23)));
        assert_eq!(range.high, I64Vec3::splat((1 << 23) - 1));
        assert_eq!(range.chunk_count(), i64::MAX);
        for corner in [IVec3::MIN, IVec3::MAX] {
            assert!(range.contains(GridKey::world(ChunkKey::containing(corner, 3))));
        }
    }

    #[test]
    fn an_edit_within_a_data_voxel_of_a_coarse_chunks_face_makes_its_neighbour_stale() {
        // Level-1 chunks are 64 voxels wide and their padding two voxels deep.
        let stale = |x: i32| -> HashSet<ChunkKey> {
            chunks_including(IVec3::new(x, 5, 5), 1, default_padding(1)).collect()
        };
        assert_eq!(stale(2), level_1_chunks(&[[0, 0, 0]]));
        assert_eq!(stale(1), level_1_chunks(&[[0, 0, 0], [-2, 0, 0]]));
        assert_eq!(stale(61), level_1_chunks(&[[0, 0, 0]]));
        assert_eq!(stale(62), level_1_chunks(&[[0, 0, 0], [2, 0, 0]]));
        assert_eq!(stale(65), level_1_chunks(&[[0, 0, 0], [2, 0, 0]]));
        assert_eq!(stale(66), level_1_chunks(&[[2, 0, 0]]));
    }

    #[test]
    fn a_chunk_task_reads_the_edits_its_padding_reaches() {
        let edits = Edits::default();
        let position = IVec3::new(-1, 5, 5);
        commit_one(&edits, position, WorldVoxel::Solid(1));

        for chunk_pos in [IVec3::new(-1, 0, 0), IVec3::ZERO] {
            let chunk_edits =
                edits.chunk_edits(ChunkKey::new(chunk_pos, 0), default_padding(0));
            assert!(!chunk_edits.is_empty());
            assert_eq!(chunk_edits.get(position), Some(WorldVoxel::Solid(1)));
        }
        assert!(edits
            .chunk_edits(ChunkKey::new(IVec3::new(1, 0, 0), 0), default_padding(0))
            .is_empty());
    }

    #[test]
    fn a_coarse_chunk_task_reads_the_edits_in_its_extent_and_padding() {
        let edits = Edits::default();
        let inside = IVec3::new(40, 5, 5);
        let in_padding = IVec3::new(-1, 5, 5);
        let beyond = IVec3::new(200, 5, 5);
        for position in [inside, in_padding, beyond] {
            commit_one(&edits, position, WorldVoxel::Solid(1));
        }

        // Level-0 chunks 0 and 1, with chunks -1 and 2 as padding.
        let chunk_edits =
            edits.chunk_edits(ChunkKey::new(IVec3::ZERO, 1), default_padding(1));
        assert!(!chunk_edits.is_empty());
        assert_eq!(chunk_edits.get(inside), Some(WorldVoxel::Solid(1)));
        assert_eq!(chunk_edits.get(in_padding), Some(WorldVoxel::Solid(1)));
        assert_eq!(chunk_edits.get(beyond), None);

        let farther =
            edits.chunk_edits(ChunkKey::new(IVec3::new(4, 0, 0), 1), default_padding(1));
        assert_eq!(farther.get(beyond), Some(WorldVoxel::Solid(1)));
        assert_eq!(farther.get(inside), None);
        assert!(edits
            .chunk_edits(ChunkKey::new(IVec3::new(8, 0, 0), 1), default_padding(1))
            .is_empty());
    }

    #[test]
    fn an_edit_reaches_the_chunks_whose_tasks_read_it() {
        let edits = Edits::default();
        assert!(!edits
            .committed()
            .reach(ChunkKey::new(IVec3::ZERO, 0), default_padding(0)));

        // In chunk -1, one voxel from chunk 0.
        commit_one(&edits, IVec3::new(-1, 5, 5), WorldVoxel::Solid(1));
        let committed = edits.committed();

        for chunk_pos in [IVec3::new(-1, 0, 0), IVec3::ZERO] {
            assert!(
                committed.reach(ChunkKey::new(chunk_pos, 0), default_padding(0)),
                "{chunk_pos}"
            );
        }
        assert!(
            !committed.reach(ChunkKey::new(IVec3::new(1, 0, 0), 0), default_padding(0))
        );
        // Level-0 chunks 0 and 1, with chunks -1 and 2 as padding.
        assert!(committed.reach(ChunkKey::new(IVec3::ZERO, 1), default_padding(1)));
        assert!(
            committed.reach(ChunkKey::new(IVec3::new(-2, 0, 0), 1), default_padding(1))
        );
        assert!(
            !committed.reach(ChunkKey::new(IVec3::new(2, 0, 0), 1), default_padding(1))
        );
    }

    #[test]
    fn a_chunk_cleared_of_its_edits_reaches_no_chunk_task() {
        let edits = Edits::default();
        commit_one(&edits, IVec3::new(-1, 5, 5), WorldVoxel::Solid(1));
        edits.clear_all();
        edits.commit();
        // The chunk keeps its sequence, so the clear reaches later worlds.
        assert_eq!(edits.edited_chunks(), vec![(IVec3::new(-1, 0, 0), 2)]);

        for key in [ChunkKey::new(IVec3::ZERO, 0), ChunkKey::new(IVec3::ZERO, 1)] {
            let padding = default_padding(key.lod_level);
            assert!(!edits.committed().reach(key, padding), "{key:?}");
            assert!(edits.chunk_edits(key, padding).is_empty(), "{key:?}");
        }
    }

    #[test]
    fn a_chunk_task_keeps_the_edits_it_started_with() {
        let edits = Edits::default();
        let position = IVec3::new(5, 5, 5);
        commit_one(&edits, position, WorldVoxel::Solid(1));
        let started_with =
            edits.chunk_edits(ChunkKey::new(IVec3::ZERO, 0), default_padding(0));

        commit_one(&edits, position, WorldVoxel::Solid(2));

        assert_eq!(started_with.get(position), Some(WorldVoxel::Solid(1)));
        assert_eq!(
            edits
                .chunk_edits(ChunkKey::new(IVec3::ZERO, 0), default_padding(0))
                .get(position),
            Some(WorldVoxel::Solid(2))
        );
    }

    #[test]
    fn the_padding_is_as_deep_as_the_data_voxels_are_apart_along_each_axis() {
        assert_eq!(default_padding(0), IVec3::ONE);
        assert_eq!(default_padding(3), IVec3::splat(8));
        // Denser than one data voxel per voxel still reaches one voxel.
        assert_eq!(padding_depth(UVec3::splat(66), 0), IVec3::ONE);
        assert_eq!(
            padding_depth(UVec3::new(18, 34, 10), 0),
            IVec3::new(2, 1, 4)
        );
        // One data voxel per chunk reaches across the whole chunk next to it.
        assert_eq!(padding_depth(UVec3::splat(3), 1), IVec3::splat(64));
    }

    #[test]
    fn an_edit_within_a_deeper_padding_makes_the_neighbour_stale_along_that_axis_only() {
        let padding = padding_depth(UVec3::new(18, 34, 34), 0);
        let stale = |position: IVec3| -> HashSet<ChunkKey> {
            chunks_including(position, 0, padding).collect()
        };

        assert_eq!(
            stale(IVec3::new(-2, 5, 5)),
            chunks(&[[-1, 0, 0], [0, 0, 0]])
        );
        assert_eq!(stale(IVec3::new(-3, 5, 5)), chunks(&[[-1, 0, 0]]));
        assert_eq!(stale(IVec3::new(1, 5, 5)), chunks(&[[0, 0, 0], [-1, 0, 0]]));
        assert_eq!(stale(IVec3::new(2, 5, 5)), chunks(&[[0, 0, 0]]));
        // Along y the data voxels are still one voxel apart.
        assert_eq!(stale(IVec3::new(5, -2, 5)), chunks(&[[0, -1, 0]]));
    }

    #[test]
    fn a_coarse_chunk_with_sparse_data_reads_edits_past_the_next_level_0_chunk() {
        let edits = Edits::default();
        // Level 2 is 128 voxels wide. With two data voxels inside, they are 64
        // voxels apart, so the padding sits two level-0 chunks past the minimum
        // corner.
        let padding = padding_depth(UVec3::splat(4), 2);
        assert_eq!(padding, IVec3::splat(64));
        let in_padding = IVec3::new(-64, 0, 0);
        commit_one(&edits, in_padding, WorldVoxel::Solid(1));

        let key = ChunkKey::new(IVec3::ZERO, 2);
        assert_eq!(
            edits.chunk_edits(key, padding).get(in_padding),
            Some(WorldVoxel::Solid(1))
        );
        assert!(edits.committed().reach(key, padding));
        assert!(chunks_including(in_padding, 2, padding).any(|stale| stale == key));
        // With the default data shape the padding doesn't reach that far.
        assert!(!edits.committed().reach(key, default_padding(2)));
    }

    /// Whether local edits changed each voxel of `sets`, sorted by position
    /// with x first.
    #[cfg(feature = "dislodged_fragments")]
    fn local_voxels(sets: &[ChangeSet<u8>]) -> Vec<(IVec3, bool)> {
        let mut voxels: Vec<(IVec3, bool)> = sets
            .iter()
            .flat_map(|set| {
                set.voxels
                    .iter()
                    .enumerate()
                    .map(|(i, (position, _))| (*position, set.origin.is_local(i)))
            })
            .collect();
        voxels.sort_by_key(|(position, _)| position.to_array());
        voxels
    }

    #[cfg(feature = "dislodged_fragments")]
    #[test]
    fn a_commit_tells_voxels_set_locally_from_those_an_applied_delta_set() {
        let edits = Edits::tracking_origins();
        let (applied, set_after, overridden) = (IVec3::X, IVec3::Y, IVec3::Z);
        assert_eq!(edits.apply(delta(2, false, &[applied, overridden])), Ok(()));
        edits.set(set_after, WorldVoxel::Solid(2));
        edits.set(overridden, WorldVoxel::Solid(2));

        assert_eq!(
            local_voxels(&edits.commit()),
            vec![(overridden, true), (set_after, true), (applied, false)]
        );
        // A chunk no delta reached commits as local whole.
        edits.set(IVec3::ONE, WorldVoxel::Air);
        assert_eq!(edits.commit()[0].origin, ChangeOrigin::Local);
        assert_eq!(edits.apply(delta(6, false, &[IVec3::splat(3)])), Ok(()));
        assert_eq!(edits.commit()[0].origin, ChangeOrigin::Elsewhere);
    }

    #[cfg(feature = "dislodged_fragments")]
    #[test]
    fn an_edit_a_full_delta_removed_is_local_only_if_cleared_after_it() {
        let edits = Edits::tracking_origins();
        let (dropped, cleared) = (IVec3::X, IVec3::new(9, 0, 0));
        edits.set(dropped, WorldVoxel::Solid(1));
        edits.set(cleared, WorldVoxel::Solid(1));
        edits.commit();

        // The full delta drops both, and the clear after it removes one again.
        assert_eq!(edits.apply(delta(10, true, &[])), Ok(()));
        edits.clear_region(cleared, cleared + 1);

        assert_eq!(
            local_voxels(&edits.commit()),
            vec![(dropped, false), (cleared, true)]
        );
        // A clear with no delta is local.
        edits.set(dropped, WorldVoxel::Solid(1));
        edits.commit();
        edits.clear_all();
        assert_eq!(edits.commit()[0].origin, ChangeOrigin::Local);
    }

    #[cfg(feature = "dislodged_fragments")]
    #[test]
    fn a_world_not_tracking_origins_reports_applied_deltas_as_local() {
        let edits = Edits::default();
        assert_eq!(edits.apply(delta(1, false, &[IVec3::X])), Ok(()));
        assert_eq!(edits.commit()[0].origin, ChangeOrigin::Local);
    }

    #[cfg(feature = "dislodged_fragments")]
    #[test]
    fn forgotten_edits_are_never_local() {
        let edits = Edits::tracking_origins();
        edits.set(IVec3::ONE, WorldVoxel::Solid(1));
        edits.commit();
        edits.forget();
        assert_eq!(edits.take_forgotten()[0].origin, ChangeOrigin::Elsewhere);
    }
}
