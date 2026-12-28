//! The refine's two calls: the chunk columns whose hint slots are filled,
//! and the task that fills the slots of chunk columns it's given

use std::collections::BTreeSet;

use bevy::tasks::block_on;
use bevy_voxel_world::prelude::{ChunkKey, VoxelWorldGenerator};

use super::{chunk, filled_hint_slots, hills, live};
use crate::live::worked_out_here;
use crate::{ChunkColumns, LiveColumns, Terrain};

/// The rectangle of these tests, as the hints' tests have it: from
/// (−300, −200) to (260, 330), so no edge lies on a chunk border.
const FROM: [i64; 2] = [-300, -200];
const TO: [i64; 2] = [260, 330];

/// The keys a stream asks the hints of: at levels 0 to 3, chunk columns
/// from 4 before the origin to 3 past it along x and z, at three heights,
/// so some lie wholly beyond the rectangle.
fn streamed_keys() -> Vec<ChunkKey> {
    let mut keys = Vec::new();
    for level in 0..=3u8 {
        for x in -4..4 {
            for z in -4..4 {
                for y in [-2, 0, 3] {
                    keys.push(chunk([x << level, y << level, z << level], level));
                }
            }
        }
    }
    keys
}

/// Returns whether the chunk column of `key` meets the rectangle, from its
/// footprint worked out here.
fn meets_rectangle(key: ChunkKey) -> bool {
    let size = 32i64 << key.lod_level;
    let first = [i64::from(key.min_voxel().x), i64::from(key.min_voxel().z)];
    (0..2).all(|axis| first[axis] < TO[axis] && FROM[axis] < first[axis] + size)
}

/// Asks `terrain` for the hint of every key of a stream.
fn stream(terrain: &Terrain<u32>) {
    for key in streamed_keys() {
        terrain.fill_hint(key);
    }
}

/// The chunk columns of `columns`, as a set of their level and first
/// column.
fn set_of(columns: &ChunkColumns) -> BTreeSet<(u8, [i32; 2])> {
    columns.iter().collect()
}

/// Returns the handle's list, after a stream over the hills, with what
/// the stream asked about within the rectangle.
fn streamed() -> (Terrain<u32>, LiveColumns<u32>, ChunkColumns) {
    let (terrain, handle) = live(hills(FROM, TO));
    stream(&terrain);
    let listed = handle.hinted_columns();
    (terrain, handle, listed)
}

/// The hills of the tests 25 voxels higher: a change that reaches every
/// column, and so empties every slot.
fn raised() -> crate::TerrainSettings {
    let mut settings = hills(FROM, TO);
    settings.base_height += 25.0;
    settings
}

#[test]
fn after_a_stream_the_handle_lists_each_chunk_column_it_hinted_by_level() {
    let (terrain, handle) = live(hills(FROM, TO));
    assert!(handle.hinted_columns().is_empty(), "nothing is asked yet");
    stream(&terrain);

    let listed = handle.hinted_columns();
    let expected: BTreeSet<(u8, [i32; 2])> = streamed_keys()
        .into_iter()
        .filter(|key| meets_rectangle(*key))
        .map(|key| (key.lod_level, [key.min_voxel().x, key.min_voxel().z]))
        .collect();
    // Of the stream's 8 × 8 chunk columns at each level, all 64 meet the
    // rectangle at levels 0 and 1, 6 × 5 at level 2 and 4 × 3 at level 3.
    assert_eq!(expected.len(), 64 + 64 + 30 + 12);
    assert_eq!(set_of(&listed), expected);
    assert_eq!(listed.len(), expected.len(), "each once");
    assert_eq!(listed.len(), filled_hint_slots(&terrain));
    assert!(listed.at(3).contains(&[-256, -256]));
    assert!(listed.at(4).is_empty());
}

#[test]
fn the_task_fills_the_listed_slots_so_fill_hint_works_out_none_on_its_thread() {
    let (terrain, handle, listed) = streamed();
    handle.set(raised()).expect("the settings are accepted");
    assert_eq!(
        filled_hint_slots(&terrain),
        0,
        "the change empties every slot"
    );

    let answer = block_on(handle.work_out_hint_bounds(listed.clone()));
    assert_eq!(answer.count, handle.count());
    assert_eq!(answer.value, listed.len(), "it filled each listed slot");
    assert_eq!(filled_hint_slots(&terrain), listed.len());
    assert_eq!(set_of(&handle.hinted_columns()), set_of(&listed));

    // A terrain of the same settings, which works its bounds out here.
    let (reference, _) = live(raised());
    let mut keys = 0;
    for key in streamed_keys()
        .into_iter()
        .filter(|key| meets_rectangle(*key))
    {
        let before = worked_out_here();
        let hint = terrain.fill_hint(key);
        assert_eq!(worked_out_here(), before, "{key:?} was worked out here");
        let expected = reference.fill_hint(key);
        assert_eq!(hint, expected, "{key:?}");
        keys += 1;
    }
    assert_eq!(
        keys,
        3 * listed.len(),
        "each listed chunk column at 3 heights"
    );
    // The reference's first ask of each chunk column works its bounds out
    // here, so the count counts.
    let (fresh, _) = live(raised());
    let before = worked_out_here();
    fresh.fill_hint(chunk([0, 0, 0], 0));
    assert_eq!(worked_out_here(), before + 1);
}

#[test]
fn a_task_for_settings_the_handle_has_let_go_fills_nothing() {
    let (terrain, handle, listed) = streamed();
    handle.set(raised()).expect("the settings are accepted");

    // Begun for the raised hills, then the hills come back: the task's
    // settings are let go.
    let task = handle.work_out_hint_bounds(listed.clone());
    handle
        .set(hills(FROM, TO))
        .expect("the settings are accepted");
    block_on(task);
    assert_eq!(filled_hint_slots(&terrain), 0);

    // Begun for the hills, then raised and back again: the same settings,
    // but every slot was emptied after the task began.
    let task = handle.work_out_hint_bounds(listed.clone());
    handle.set(raised()).expect("the settings are accepted");
    handle
        .set(hills(FROM, TO))
        .expect("the settings are accepted");
    block_on(task);
    assert_eq!(filled_hint_slots(&terrain), 0);

    // Unhindered, it fills them.
    block_on(handle.work_out_hint_bounds(listed.clone()));
    assert_eq!(filled_hint_slots(&terrain), listed.len());
}

#[test]
fn a_slot_filled_before_the_task_is_left_as_it_is() {
    let (terrain, handle, listed) = streamed();
    handle.set(raised()).expect("the settings are accepted");
    let key = chunk([0, 0, 0], 0);
    let hint = terrain.fill_hint(key);
    let answer = block_on(handle.work_out_hint_bounds(listed.clone()));
    assert_eq!(answer.value, listed.len() - 1, "all but the one filled");
    assert_eq!(terrain.fill_hint(key), hint);
}
