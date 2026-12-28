//! Preparing hint bounds
//!
//! This module records which chunk columns have hint bounds and computes new
//! bounds for those columns on a background task.
//!
//! An editor can save the list before a drag and show a coarser view while
//! the settings change. After the drag, the task fills the empty slots before
//! the view refines. The main thread computes any missing bounds on demand.

use std::sync::{Arc, PoisonError};

use bevy::tasks::futures_lite::future::yield_now;
use bevy::tasks::{AsyncComputeTaskPool, Task, TaskPool};

use super::LiveColumns;
use super::queries::Answer;

/// Chunk columns by LOD level, each named by its first column, its least x
/// and z at level 0: what [`LiveColumns::hinted_columns`] lists, and
/// [`LiveColumns::work_out_hint_bounds`] takes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChunkColumns {
    /// For each level from 0, the first columns of its chunk columns.
    levels: Vec<Vec<[i32; 2]>>,
}

impl ChunkColumns {
    /// Returns the chunk columns of `levels`: for each LOD level from 0, the
    /// first column of each of its chunk columns.
    pub fn new(levels: Vec<Vec<[i32; 2]>>) -> Self {
        Self { levels }
    }

    /// Returns the first columns of the chunk columns at `level`.
    pub fn at(&self, level: u8) -> &[[i32; 2]] {
        self.levels
            .get(usize::from(level))
            .map_or(&[], Vec::as_slice)
    }

    /// Returns every chunk column, as its LOD level and its first column,
    /// level by level from 0.
    pub fn iter(&self) -> impl Iterator<Item = (u8, [i32; 2])> + '_ {
        self.levels.iter().enumerate().flat_map(|(level, columns)| {
            columns.iter().map(move |first| (level as u8, *first))
        })
    }

    /// Returns how many chunk columns it names, over every level.
    pub fn len(&self) -> usize {
        self.levels.iter().map(Vec::len).sum()
    }

    /// Returns whether it names none.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// How many chunk columns the task works out between two yields, so that
/// dropping it stops it soon.
const BATCH: usize = 64;

impl<I: Copy + Send + Sync + 'static> LiveColumns<I> {
    /// Returns the chunk columns whose slots the hint tables hold now, by
    /// LOD level: those whose hint bounds have been asked for since the
    /// settings last changed in a way the voxels read.
    ///
    /// An editor lists them as a setting's drag begins, while its view is
    /// still at its own levels, and hands the list to
    /// [`work_out_hint_bounds`](Self::work_out_hint_bounds) after the
    /// release, before the view returns to them.
    pub fn hinted_columns(&self) -> ChunkColumns {
        ChunkColumns::new(self.shared.state().source().hinted_columns())
    }

    /// Returns a task that works out the hint bounds of `columns`, for the
    /// settings the handle holds now, off the main thread on Bevy's async
    /// compute pool, and fills their slots, so `fill_hint` answers their
    /// keys from the tables. It gives how many slots it filled, with the
    /// count of the settings it was made for. Dropping it stops it.
    ///
    /// A slot filled meanwhile, on the main thread or anywhere, is left as
    /// it is, since a bound is a pure function of the chunk column and the
    /// settings. Once the handle lets those settings go, through any change
    /// that empties the slots, the task fills nothing more: neither a slot
    /// that change emptied, nor one for settings the handle no longer
    /// holds, even if the same settings come back later. Chunk columns
    /// beyond the terrain rectangle have no slot, and are passed over.
    ///
    /// An editor calls it after a drag's release, with the chunk columns
    /// [`hinted_columns`](Self::hinted_columns) listed before the drag, and
    /// refines its view once the task is done.
    pub fn work_out_hint_bounds(&self, columns: ChunkColumns) -> Task<Answer<usize>> {
        // The count and the state are taken together, under the lock a
        // change of settings holds.
        let held = self.held.lock().unwrap_or_else(PoisonError::into_inner);
        let count = held.count;
        let state = self.shared.state();
        drop(held);
        let shared = Arc::clone(&self.shared);
        pool().spawn(async move {
            let mut filled = 0;
            for (index, (level, first_column)) in columns.iter().enumerate() {
                if index % BATCH == 0 {
                    yield_now().await;
                }
                if !shared.answers_from(&state) {
                    break;
                }
                if state.source().fill_hint_bounds(level, first_column) {
                    filled += 1;
                }
            }
            Answer {
                count,
                value: filled,
            }
        })
    }
}

/// Returns Bevy's async compute pool, made with its defaults if no app has
/// made it.
fn pool() -> &'static AsyncComputeTaskPool {
    AsyncComputeTaskPool::get_or_init(TaskPool::default)
}
