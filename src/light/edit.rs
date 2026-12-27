//! Light after voxel edits
//!
//! This module works out what a voxel edit changes for light, on the main
//! thread in the frame the edit is committed, and starts the relights it
//! needs. Every edit committed in one frame is worked out together, as one
//! change.
//!
//! The inputs of an edited chunk in the world view take in its new voxels at
//! once: its occupancy, its light filters and its emissive voxels. The direct
//! sky of the chunk follows from them. The sky record takes in what the
//! position now holds. Every loaded chunk below whose column answer the edit
//! changes gets its new answer. A column flips when its opaque state or its
//! drop changes:
//!
//! - In a world without light filters, a placed opaque voxel blocks a
//!   column, and a dug one can open it, provisionally if some position above
//!   isn't known.
//! - In a world with light filters, a flip can change the summed drop of
//!   every chunk below, so each chunk below the flipped columns works out its
//!   whole answer again from the fill hints and the sky record. A position
//!   edited while no chunk holds its voxels reads as missing from the
//!   record, and a sky probe reads it again.
//!
//! # What relights
//!
//! A relight ripple then starts at the edited chunks and at the chunks whose
//! direct sky changed. It goes on to neighbours only across faces whose hashes
//! change (see [`relight`](super::relight)). Here a voxel holds light when it
//! holds a level above 0, of sky light or of voxel light of any light colour,
//! since that level is what a chunk stores. Where an edit touches no light,
//! nothing relights:
//!
//! - Placing an opaque voxel, or a translucent voxel in air, relights only if
//!   that voxel held light.
//! - Digging an opaque voxel, or swapping it for a translucent one, relights
//!   only if a voxel beside it held light. So a swap of stone for glass in a
//!   lit wall relights.
//! - Removing a translucent voxel, or swapping it for a voxel of another
//!   light filter, relights if that voxel or a voxel beside it held light.
//!   Light passed it late or dimmed, so light on either side can change.
//! - A swap between two materials that light passes alike relights nothing,
//!   sky fill included: two opaque materials, such as stone and brick, or two
//!   materials of one light filter, such as glass of two textures.
//! - Placing or removing an emissive voxel always relights.
//! - In a world with light colours, swapping one emissive material for
//!   another always relights. The ripple goes on past the chunk because face
//!   hashes are keyed by light colour (see [`faces`](super::faces)).
//! - In a white world, swapping one emissive material for another relights
//!   only if their levels differ. The inputs still take the new material, for
//!   a later change of light colours to find.
//!
//! The ripple compares the face hashes of a solve with those the world view
//! holds. While an earlier ripple is still out, those hashes are about to be
//! replaced. So an edit made then relights every chunk within light reach of
//! the voxels it changed instead, and doesn't look at light to skip any.
//!
//! These relights are urgent. They start at once, ahead of the pool budget,
//! even for chunks being re-meshed, whose chunk tasks skip their own solve.
//! The light of a chunk being re-meshed waits for its new mesh to land.
//!
//! # Edit stamps
//!
//! Light tells whether what it holds for a position is current by the edit
//! stamp of the position, [`VoxelEdits::edit_stamp`]. The stamp is the edit
//! sequence of the chunk plus a forget epoch, which each forget raises past
//! every stamp handed out before it, so the stamp never goes back. The world
//! view, the sky record and running probes each note the stamp their voxels
//! were read at. Light from a chunk task that lands with a smaller stamp than
//! the world view holds is dropped as stale, and equal stamps mean the same
//! voxels.
//!
//! Forgetting sets the edit sequence back to 0. With the sequence alone, the
//! chunk task that regenerates a forgotten chunk would be dropped as stale.
//! The sequence could also come back to a value light noted for different
//! voxels.
//!
//! The epoch moves the stamp of every position, not only those of the
//! forgotten chunks. So after a forget, light treats all it holds as read
//! before the last edit. Each chunk task then solves its light once rather
//! than keep the light the world view holds, and the sky record and running
//! probes start over. A stamp above the epoch,
//! [`VoxelEdits::stamp_has_edits`], marks a position with edits, whose fill
//! hint light ignores.
//!
//! # Removed edits
//!
//! A removed edit leaves the voxel the world generates there. Light looks
//! that voxel up for the chunks that lost a few edits, so that, for instance,
//! a cleared dig closes its columns at once. A commit looks up a few hundred
//! removed voxels at most. The chunks past that, and any chunk that lost more,
//! as a clear or forget of a dense chunk does, have their removed voxels read
//! as unset. That spares the main thread thousands of lookups. Light can then
//! be wrong about those chunks only for a moment: such a chunk regenerates,
//! and its chunk task works out its inputs and solves its light again.
//!
//! An unread voxel may also close a column that the chunks below show sky
//! in, as when a cleared dig through generated solid had opened it. Each of
//! those chunks waits in the [sky probes](super::probe) for the position of
//! the unread voxel, and keeps its direct sky until then. A column that
//! nothing waited on would count as proved clear, and the chunk task of the
//! position above would never close it.
//!
//! A lookup can also find that the generator doesn't have the voxels of a
//! position yet. Light then reads nothing there: the position is left out of
//! the sky record, and each column the commit changed there is unknown. The
//! chunks below that column go provisional and wait for a sky probe of the
//! position, which waits in turn for the generator to have its voxels.
//!
//! A chunk whose edits were replaced relights whole, together with the chunks
//! within reach of the box around its changed voxels. Checking each voxel
//! against the light it held would not pay, since a forget or clear can
//! change every voxel of many chunks at once.
//!
//! An edit is worked out against what light held before the commit, at the
//! stamp after the commit less the number of voxels the commit changed. A
//! commit that replaced the edits of a chunk, as a clear, a forget or an
//! applied full delta does, can't be counted back that way. So light treats
//! that chunk as one it holds nothing for, and the next chunk task of the
//! chunk works out its inputs. That chunk regenerates. A chunk task that
//! regenerates always solves its light rather than keep the light the world
//! view holds, since its voxels can change while its edit stamp doesn't: see
//! [`LightSettings::task_for`](super::LightSettings::task_for).

use std::sync::atomic::Ordering;

use bevy::platform::collections::{HashMap, HashSet};
use bevy::platform::time::Instant;
use bevy::prelude::*;

use super::fill::{cell_bit, open_cells, CELL};
use super::filter::{FilterPlanes, FilterTable};
use super::hinted::air_inputs;
use super::inputs::{is_opaque, uniform_emission, EmissiveVoxel, LightInputs};
use super::probe::SkyProbes;
use super::record::ColumnFilters;
use super::relight::LightWork;
use super::sky::{padding_row, walkable, Columns, SkyRule};
use super::solver::{ChunkLight, LightTaskSettings};
use super::view::{in_world, ViewMaps, ENTRY};
use super::LightSettings;
use crate::chunk::{chunk_containing, ChunkKey, CHUNK_SIZE_I, CHUNK_SIZE_U};
use crate::chunk_lifecycle::ChunkRequests;
use crate::chunk_map::ChunkMap;
use crate::configuration::VoxelWorldConfig;
use crate::generator::{SharedGenerator, WorldGenerator};
use crate::grid::GridId;
use crate::level_0_reader::{edit_step, ChunkLookups, Hinted};
use crate::translucency::LightFilter;
use crate::voxel::WorldVoxel;
use crate::voxel_edits::VoxelEdits;

const CHUNK: usize = CHUNK_SIZE_U as usize;

/// How many chunk positions below an edit a sky ceiling's window is followed
/// down, looking for loaded chunks whose direct sky changed.
const CEILING_DEPTH: i32 = 64;

/// How far from an edit, in voxels, chunks relight for sky fill.
const FILL_RUN_REACH: i32 = 8;

/// How many voxels whose edits were removed one commit looks up, in all. A
/// chunk's removed voxels are looked up together while they fit in what is
/// left; past it, they read as unset.
///
/// The lookups run on the main thread, one per voxel, and a clear or forget
/// of a whole chunk, or of many chunks, would make thousands of them.
const LOOKED_UP_REMOVALS: usize = 256;

/// The six steps to a voxel's face neighbours.
const STEPS: [IVec3; 6] = [
    IVec3::X,
    IVec3::NEG_X,
    IVec3::Y,
    IVec3::NEG_Y,
    IVec3::Z,
    IVec3::NEG_Z,
];

type View = ViewMaps;

/// Takes this frame's committed voxel edits into the light of world `C`, and
/// triggers the relights they call for.
#[allow(clippy::too_many_arguments)]
pub(crate) fn relight_edits<C: VoxelWorldConfig>(
    requests: Res<ChunkRequests<C>>,
    mut work: ResMut<LightWork<C>>,
    settings: Res<LightSettings<C>>,
    edits: Res<VoxelEdits<C, C::MaterialIndex>>,
    mut probes: Option<ResMut<SkyProbes<C>>>,
    generator: Res<WorldGenerator<C>>,
    chunk_map: Res<ChunkMap<C, C::MaterialIndex>>,
) {
    // The world's light holds only the world's voxels. A sub-grid's edits
    // change only its own light, which the sub-grid module works out.
    let world_sets = || {
        requests
            .edited
            .iter()
            .filter(|set| set.grid == GridId::WORLD)
    };
    if world_sets().next().is_none() {
        return;
    }
    #[cfg(feature = "trace")]
    let _span = bevy::log::info_span!("relight_edits").entered();
    // The new edit of each changed voxel, or `None` where its edit was
    // removed. A voxel listed by more than one change set, as by a forget and
    // then a commit, takes the last one's.
    let mut changed: HashMap<IVec3, Option<WorldVoxel<C::MaterialIndex>>> =
        HashMap::new();
    for set in world_sets() {
        changed.extend(set.voxels.iter().copied());
    }
    let mut by_chunk: HashMap<IVec3, Vec<IVec3>> = HashMap::new();
    for p in changed.keys() {
        by_chunk.entry(chunk_containing(*p)).or_default().push(*p);
    }
    // How far each edited chunk's edit stamp moved in this commit, or `None`
    // where the commit replaced the chunk's edits, so the stamp before it
    // can't be told and light takes the path for a chunk it has no inputs
    // for.
    let mut moved: HashMap<IVec3, Option<u64>> = HashMap::new();
    for set in world_sets() {
        let n = moved.entry(set.chunk).or_insert(Some(0));
        *n = n
            .filter(|_| !set.replaced)
            .map(|n| n + set.voxels.len() as u64);
    }
    let sequence_before =
        |position: IVec3| moved[&position].map(|n| edits.edit_stamp(position) - n);
    let started = Instant::now();
    settings.edit_frame.fetch_add(1, Ordering::Relaxed);
    settings.walks.lock().unwrap().clear();
    let quiet = work.is_settled();
    let reader = edits.reader();
    // The world's voxel lookups this commit makes, made at the first.
    let mut lookups: Option<ChunkLookups<C::MaterialIndex>> = None;
    // The chunk positions whose voxels the generator didn't have when this
    // commit looked them up. Light reads nothing there: their record entries
    // are forgotten, and the chunks below wait for sky probes of them.
    let mut missing: HashSet<IVec3> = HashSet::new();
    // A removed edit leaves the voxel the world generates there, which only
    // the world's voxel lookup knows. A chunk's removed voxels are looked up
    // while they fit in what is left of `LOOKED_UP_REMOVALS`.
    let mut generated = HashMap::new();
    let mut lookups_left = LOOKED_UP_REMOVALS;
    for voxels in by_chunk.values() {
        if lookups_left == 0 {
            break;
        }
        let removed: Vec<IVec3> = voxels
            .iter()
            .copied()
            .filter(|p| changed[p].is_none())
            .take(lookups_left + 1)
            .collect();
        if removed.is_empty() || removed.len() > lookups_left {
            continue;
        }
        lookups_left -= removed.len();
        let lookups = made(&mut lookups, &generator.generator);
        for p in removed {
            match lookups.lookup(p) {
                Some(voxel) => {
                    generated.insert(p, voxel);
                }
                None => {
                    missing.insert(chunk_containing(p));
                }
            }
        }
    }
    // The chunks with removed voxels left unread, which may have closed
    // columns that the chunks below them show sky in.
    let unread: HashSet<IVec3> = by_chunk
        .iter()
        .filter(|(_, voxels)| {
            voxels
                .iter()
                .any(|p| changed[p].is_none() && !generated.contains_key(p))
        })
        .map(|(position, _)| *position)
        .collect();
    // The voxel at a changed position, from the change sets rather than the
    // world's edits, so no lock is taken per voxel.
    let voxel = |p: IVec3| match changed.get(&p) {
        Some(Some(voxel)) => *voxel,
        _ => generated.get(&p).copied().unwrap_or(WorldVoxel::Unset),
    };
    let emission = &settings.task.emission;
    let filters = &settings.task.filters;
    let emitter_of =
        |voxel: WorldVoxel<C::MaterialIndex>| uniform_emission(voxel, emission);
    let reach = reach_of(&settings.task);

    let mut relight: HashSet<IVec3> = HashSet::new();
    let mut view = settings.view.write();

    // Which edits touch light, read before any input changes.
    let fill = settings.task.fill.is_some();
    for (position, voxels) in &by_chunk {
        // A chunk whose edits were replaced takes the path for a chunk light
        // holds no inputs for, below. It relights whole, with the chunks
        // within reach of the box around its changed voxels, rather than
        // voxel by voxel: a clear or forget can change every voxel of it.
        if moved[position].is_none() {
            let (min, max) = voxels
                .iter()
                .fold((IVec3::MAX, IVec3::MIN), |(min, max), p| {
                    (min.min(*p), max.max(*p))
                });
            if quiet {
                relight.insert(*position);
            } else {
                relight.extend(within_reach_of_box(min, max, reach));
            }
            if fill {
                relight.extend(within_reach_of_box(min, max, FILL_RUN_REACH));
            }
            continue;
        }
        // What light held the chunk as before the commit, if the world view
        // holds its inputs as of then.
        let held = view
            .get(position)
            .filter(|chunk| Some(chunk.edits) == sequence_before(*position))
            .map(|chunk| chunk.light.inputs.clone());
        for p in voxels {
            let new = Passage::of(&voxel(*p), filters);
            let old = held
                .as_deref()
                .map(|inputs| Passage::in_inputs(inputs, local(*p)));
            // A voxel that light passes as before, and that emits no light
            // before or after, changes no light at all, so it relights
            // nothing, sky fill included.
            if old == Some(new) && emitter_of(voxel(*p)).is_none() && !emits(&view, *p) {
                continue;
            }
            if quiet {
                let touches = match (old, new) {
                    (Some(Passage::Opaque), _) => beside_light(&view, *p),
                    (Some(_), Passage::Opaque) | (Some(Passage::Open), _) => {
                        holds_light(&view, *p)
                    }
                    (Some(Passage::Filtered(_)), _) => {
                        translucent_touches_light(&view, *p)
                    }
                    (None, _)
                        if matches!(new, Passage::Filtered(_))
                            || was_translucent(&view, *p) =>
                    {
                        translucent_touches_light(&view, *p)
                    }
                    (None, _) => touches_light(&view, *p, voxel(*p).is_solid()),
                };
                if touches {
                    relight.insert(*position);
                }
            } else {
                relight.extend(within_reach(*p, reach));
            }
            // Sky fill's seeds run up to 7 voxels from their cell, so a
            // change can move them in the chunks within 8 voxels.
            if fill {
                relight.extend(within_reach(*p, FILL_RUN_REACH));
            }
        }
    }

    // A solid placed in the padding of a chunk of air makes it take sky fill.
    if fill {
        for p in by_chunk
            .values()
            .flatten()
            .filter(|p| voxel(**p).is_solid())
        {
            let own = chunk_containing(*p);
            for position in within_reach(*p, 1).filter(|position| *position != own) {
                let Some(chunk) = view.chunks.get_mut(&in_world(position)) else {
                    continue;
                };
                let inputs = &chunk.light.inputs;
                if inputs.ring
                    || !matches!(inputs.solid(), super::inputs::Occupancy::Open)
                {
                    continue;
                }
                let inputs = LightInputs {
                    ring: true,
                    ..inputs.with_columns(inputs.columns.clone())
                };
                chunk.light = std::sync::Arc::new(ChunkLight {
                    inputs: std::sync::Arc::new(inputs),
                    sky: chunk.light.sky.clone(),
                    voxel: chunk.light.voxel.clone(),
                    color: chunk.light.color.clone(),
                    sky_color: chunk.light.sky_color.clone(),
                    borders: chunk.light.borders.clone(),
                    precision: chunk.light.precision,
                });
                relight.insert(position);
            }
        }
    }

    // The edited chunks' inputs, and the columns whose voxels that block
    // direct sky changed.
    let mut current: HashSet<IVec3> = HashSet::new();
    let mut columns: Vec<(IVec3, usize, usize)> = Vec::new();
    let mut old_blocked = HashMap::new();
    for (position, voxels) in &by_chunk {
        let count = edits.edit_stamp(*position);
        let before = sequence_before(*position);
        if view.is_air(in_world(*position)) {
            // Hinted air's voxels are its hint with the edits over them.
            let old = view.air[&in_world(*position)].inputs.clone();
            let air = air_inputs(*position, &edits, emission, old.columns.clone());
            for p in voxels {
                let local = local(*p);
                let blocked = old.opaque().holds(local.x, local.y, local.z);
                if blocked != is_opaque(&voxel(*p)) {
                    columns.push((*position, local.x, local.z));
                }
            }
            old_blocked.insert(*position, old.opaque().columns_along_y());
            view.air.insert(in_world(*position), air);
            relight.insert(*position);
            current.insert(*position);
            work.fill_touch(in_world(*position));
            continue;
        }
        let chunk = view
            .chunks
            .get_mut(&in_world(*position))
            .filter(|chunk| Some(chunk.edits) == before);
        let Some(chunk) = chunk else {
            // The chunk's next chunk task works out its inputs. Each column
            // holding a changed voxel is listed once.
            let mut listed = [0u32; CHUNK];
            for p in voxels {
                let local = local(*p);
                if listed[local.x] >> local.z & 1 == 0 {
                    listed[local.x] |= 1 << local.z;
                    columns.push((*position, local.x, local.z));
                }
            }
            continue;
        };
        let old = &chunk.light.inputs;
        let mut occupancy = old.occupancy.clone();
        // A world with no translucent material leaves the filters alone, so
        // its edits cost what they cost before.
        let mut planes =
            (!filters.is_empty()).then(|| FilterPlanes::of(old.filters.as_deref()));
        let mut emissive = old.emissive.to_vec();
        for p in voxels {
            let local = local(*p);
            let new = voxel(*p);
            let filter = match new {
                WorldVoxel::Solid(material) => filters.get(material),
                _ => None,
            };
            let opaque = is_opaque(&new) && filter.is_none();
            // A column flips when its opaque state or its drop changes.
            if old.opaque().holds(local.x, local.y, local.z) != opaque
                || planes.is_some() && filter_at(old, local) != filter
            {
                columns.push((*position, local.x, local.z));
            }
            if occupancy.holds(local.x, local.y, local.z) != opaque {
                occupancy.set(local.x, local.y, local.z, opaque);
            }
            if let Some(planes) = planes.as_mut() {
                planes.set(local.x, local.y, local.z, filter);
            }
            let (x, y, z) = (local.x as u8, local.y as u8, local.z as u8);
            let was = emissive
                .iter()
                .position(|emitter| emitter.at() == (x, y, z));
            let now = emitter_of(new).map(|emitter| EmissiveVoxel::new(x, y, z, emitter));
            let before = was.map(|index| emissive[index]);
            if before == now {
                continue;
            }
            // In a white world, a swap between emissive materials of one
            // level changes no light, so it doesn't relight. The inputs still
            // take the new material, for a later change of light colours to
            // find.
            if emission.is_colored()
                || before.map(EmissiveVoxel::level) != now.map(EmissiveVoxel::level)
            {
                relight.insert(*position);
            }
            if let Some(index) = was {
                emissive.swap_remove(index);
            }
            if let Some(emitter) = now {
                emissive.push(emitter);
            }
        }
        occupancy.normalize();
        old_blocked.insert(*position, old.opaque().columns_along_y());
        let filters = planes
            .and_then(|planes| planes.finish(&occupancy))
            .map(std::sync::Arc::new);
        let inputs = LightInputs {
            occupancy,
            filters,
            emissive: emissive.into(),
            columns: old.columns.clone(),
            ring: old.ring,
        };
        chunk.light = std::sync::Arc::new(ChunkLight {
            inputs: std::sync::Arc::new(inputs),
            sky: chunk.light.sky.clone(),
            voxel: chunk.light.voxel.clone(),
            color: chunk.light.color.clone(),
            sky_color: chunk.light.sky_color.clone(),
            borders: chunk.light.borders.clone(),
            precision: chunk.light.precision,
        });
        chunk.edits = count;
        current.insert(*position);
        work.hinted_touch(in_world(*position));
    }

    // The sky record, and the direct sky of the chunks below.
    if let (Some(rule), Some(probes)) = (settings.sky_rule, probes.as_mut()) {
        columns.sort_by_key(|(position, x, z)| (position.to_array(), *x, *z));
        columns.dedup();
        // The columns of each edited chunk holding a voxel the commit made
        // opaque, worked out once per chunk rather than once per column.
        let mut placed_columns: HashMap<IVec3, Columns> = HashMap::new();
        for (position, voxels) in &by_chunk {
            let placed = placed_columns.entry(*position).or_insert([0; CHUNK]);
            for p in voxels.iter().filter(|p| filters.is_opaque(&voxel(**p))) {
                let local = local(*p);
                placed[local.x] |= 1 << local.z;
            }
        }
        let mut record = settings.record.lock().unwrap();
        let mut masks: HashMap<IVec3, Option<Columns>> = HashMap::new();
        // In a world with translucent materials, the light filters of the
        // old entry of each position light holds no voxels for, kept where
        // no edit there can have changed them: no edited voxel lies in a
        // column holding a filter, and none is translucent now. Only the
        // opaque voxels of such a position change, which its lookups tell
        // column by column, so its entry stays exact.
        let mut kept_filters: HashMap<IVec3, ColumnFilters> = HashMap::new();
        let mut flips = Vec::new();
        for (position, x, z) in &columns {
            let mask = masks.entry(*position).or_insert_with(|| {
                if let Some(old) = old_blocked.get(position) {
                    return Some(*old);
                }
                let recorded = sequence_before(*position)
                    .and_then(|before| record.get(*position, before))?;
                if !filters.is_empty() && !current.contains(position) {
                    let filtered = recorded.filters.columns();
                    let untouched = by_chunk[position].iter().all(|p| {
                        let local = local(*p);
                        let translucent = match voxel(*p) {
                            WorldVoxel::Solid(material) => {
                                filters.get(material).is_some()
                            }
                            _ => false,
                        };
                        filtered[local.x] >> local.z & 1 == 0 && !translucent
                    });
                    if untouched {
                        kept_filters.insert(*position, recorded.filters);
                    }
                }
                Some(recorded.opaque)
            });
            let placed = placed_columns[position][*x] >> *z & 1 == 1;
            // Whether the column holds an opaque voxel now, or `None` if
            // nothing tells: at an unloaded position the record doesn't hold,
            // its voxels are left for a sky probe to look up.
            let blocked = if current.contains(position) {
                let blocked =
                    column_blocked_in(view.inputs(in_world(*position)).unwrap(), *x, *z);
                // Removed voxels the generator didn't have read as open in
                // the inputs, so only a solid tells.
                (blocked || !missing.contains(position)).then_some(blocked)
            } else if placed {
                Some(true)
            } else if mask.is_some()
                && (filters.is_empty() || kept_filters.contains_key(position))
            {
                let blocked = column_looked_up(
                    made(&mut lookups, &generator.generator),
                    &reader,
                    *position,
                    *x,
                    *z,
                );
                if blocked.is_none() {
                    missing.insert(*position);
                }
                blocked
            } else {
                None
            };
            let was = mask.map(|mask| mask[*x] >> *z & 1 == 1);
            if let (Some(mask), Some(blocked)) = (mask.as_mut(), blocked) {
                if blocked {
                    mask[*x] |= 1 << *z;
                } else {
                    mask[*x] &= !(1 << *z);
                }
            }
            if was.is_none() || was != blocked {
                flips.push((*position, *x, *z, blocked));
            }
        }
        for (position, mask) in &masks {
            let count = edits.edit_stamp(*position);
            if missing.contains(position) {
                record.forget(*position);
            } else if current.contains(position) {
                let inputs = view.inputs(in_world(*position)).unwrap();
                let open = record.keeps_cells().then(|| open_cells(inputs.solid()));
                let opaque = inputs.opaque().columns_along_y();
                record.insert(*position, &opaque, inputs.column_filters(), open, count);
            } else if !filters.is_empty() && !kept_filters.contains_key(position) {
                // The light filters of a position light holds no voxels for
                // are known only by reading it whole. Its old entry reads as
                // missing from now on, and a sky probe reads it again.
            } else if let Some(mask) = mask {
                // A placed solid closes its cell. A dug voxel may open its
                // cell, which only reading the rest of the cell can tell, so
                // its cells are left unknown.
                let voxels = &by_chunk[position];
                let cells = sequence_before(*position)
                    .and_then(|before| record.cells(*position, before));
                let open = cells.and_then(|cells| {
                    voxels.iter().try_fold(cells.open, |open, p| {
                        let local = local(*p);
                        voxel(*p).is_solid().then(|| {
                            open & !cell_bit(
                                local.x / CELL,
                                local.y / CELL,
                                local.z / CELL,
                            )
                        })
                    })
                });
                let filters = kept_filters.remove(position).unwrap_or_default();
                record.insert(*position, mask, filters, open, count);
            }
        }
        drop(record);

        let status = |view: &View, above: IVec3, x: usize, z: usize| -> Option<bool> {
            if missing.contains(&above) {
                return None;
            }
            let count = edits.edit_stamp(above);
            if let Some(chunk) = view.get(&above).filter(|chunk| chunk.edits == count) {
                return Some(column_blocked_in(&chunk.light.inputs, x, z));
            }
            if let Some(air) = view
                .air
                .get(&in_world(above))
                .filter(|air| air.edits == count)
            {
                return Some(column_blocked_in(&air.inputs, x, z));
            }
            if let Some(recorded) = settings.record.lock().unwrap().get(above, count) {
                return Some(recorded.opaque[x] >> z & 1 == 1);
            }
            let hint = generator.generator.fill_hint(ChunkKey::new(above, 0));
            match Hinted::of(hint, edits.stamp_has_edits(count)) {
                Hinted::Air => Some(false),
                Hinted::Opaque => Some(true),
                Hinted::Unknown => None,
            }
        };
        if !filters.is_empty() {
            let below = answer_below_again(
                columns.iter().copied(),
                rule,
                &mut view,
                probes,
                &mut settings.record.lock().unwrap(),
                (edits.as_ref(), &generator.generator),
                &chunk_map,
            );
            for (below, x, z) in below {
                work.fill_touch(in_world(below));
                if quiet {
                    relight.insert(below);
                } else {
                    relight.extend(within_reach_of_column(below, x, z, reach));
                }
            }
            flips.clear();
        }
        for (position, x, z, blocked) in flips {
            let depth = match rule {
                SkyRule::Clearance(chunks) => chunks as i32,
                SkyRule::Ceiling(top) if position.y <= top => CEILING_DEPTH,
                SkyRule::Ceiling(_) => 0,
            };
            for k in 1..=depth {
                let below = position - IVec3::Y * k;
                // A solid between the edit and this chunk decides its column
                // whatever the edit did.
                if k > 1 && status(&view, below + IVec3::Y, x, z) == Some(true) {
                    break;
                }
                let (entity, inputs) = match view.get(&below) {
                    Some(chunk) => (chunk.entity, &chunk.light.inputs),
                    None => match view.air.get(&in_world(below)) {
                        Some(air) => (ENTRY, &air.inputs),
                        None => continue,
                    },
                };
                let answer = &inputs.columns;
                let has_sky = answer.sky[x] >> z & 1 == 1;
                // A column of a chunk with removed voxels left unread may have
                // closed, so a chunk below showing sky in it waits for the
                // position to be read, keeping its direct sky until then.
                let unsure = blocked.is_none()
                    && (unread.contains(&position) || missing.contains(&position));
                let new = if blocked == Some(true) {
                    if !has_sky {
                        continue;
                    }
                    probes.column_blocked(below, x, z).unwrap_or_else(|| {
                        let mut answer = answer.clone();
                        answer.sky[x] &= !(1 << z);
                        answer.provisional[x] &= !(1 << z);
                        answer
                    })
                } else {
                    if has_sky && !unsure {
                        continue;
                    }
                    let window = rule.window(below.y);
                    let reachable = walkable(window);
                    let found: Vec<Option<bool>> = (1..=reachable as i32)
                        .map(|y| status(&view, below + IVec3::Y * y, x, z))
                        .collect();
                    if found.contains(&Some(true)) {
                        continue;
                    }
                    let known = found.iter().map(Option::is_some).collect();
                    let answer = answer.clone();
                    let new = probes.column_opened(
                        below,
                        entity,
                        (x, z),
                        &answer,
                        known,
                        reachable == window,
                    );
                    if has_sky {
                        continue;
                    }
                    new
                };
                match view.chunks.get_mut(&in_world(below)) {
                    Some(chunk) => {
                        let light = &chunk.light;
                        chunk.light = std::sync::Arc::new(ChunkLight {
                            inputs: std::sync::Arc::new(light.inputs.with_columns(new)),
                            sky: light.sky.clone(),
                            voxel: light.voxel.clone(),
                            color: light.color.clone(),
                            sky_color: light.sky_color.clone(),
                            borders: light.borders.clone(),
                            precision: light.precision,
                        });
                    }
                    None => {
                        let air = view.air.get_mut(&in_world(below)).unwrap();
                        air.inputs = std::sync::Arc::new(air.inputs.with_columns(new));
                    }
                }
                work.fill_touch(in_world(below));
                if quiet {
                    relight.insert(below);
                } else {
                    relight.extend(within_reach_of_column(below, x, z, reach));
                }
            }
        }
    }
    drop(view);

    // A handover waits for the relights its commit starts.
    #[cfg(feature = "sub_grids")]
    if requests.lands_as_handover() {
        work.capture_handover(Some(settings.edit_frame.load(Ordering::Relaxed)));
    }
    // Hinted air holding no light entry passes its relight on.
    for position in relight {
        if by_chunk.contains_key(&position) {
            work.trigger_edited(in_world(position));
        } else {
            work.trigger_urgent(in_world(position));
        }
    }
    #[cfg(feature = "sub_grids")]
    work.capture_handover(None);
    work.add_edit_time(started);
}

/// The voxel at `p`'s place in its chunk.
fn local(p: IVec3) -> UVec3Usize {
    let local = p.rem_euclid(IVec3::splat(CHUNK_SIZE_I));
    UVec3Usize {
        x: local.x as usize,
        y: local.y as usize,
        z: local.z as usize,
    }
}

#[derive(Clone, Copy)]
struct UVec3Usize {
    x: usize,
    y: usize,
    z: usize,
}

/// How light passes a voxel.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Passage {
    /// Light passes it as air.
    Open,
    /// It blocks light.
    Opaque,
    /// Light passes it late, or dimmed, through this light filter.
    Filtered(LightFilter),
}

impl Passage {
    /// Returns how light passes `voxel` in a world of the light filters
    /// `filters`.
    fn of<I: Copy + PartialEq>(voxel: &WorldVoxel<I>, filters: &FilterTable<I>) -> Self {
        match filters.filter_of(voxel) {
            Some(filter) => Passage::Filtered(filter),
            None if voxel.is_solid() => Passage::Opaque,
            None => Passage::Open,
        }
    }

    /// Returns how light passes the voxel at `local` of the chunk with
    /// `inputs`.
    fn in_inputs(inputs: &LightInputs, local: UVec3Usize) -> Self {
        if inputs.opaque().holds(local.x, local.y, local.z) {
            return Passage::Opaque;
        }
        match filter_at(inputs, local) {
            Some(filter) => Passage::Filtered(filter),
            None => Passage::Open,
        }
    }
}

/// Whether a voxel beside `p` holds light or emits it, so that opening the
/// voxel at `p` could change light. Reads the light the world view holds.
fn beside_light(view: &View, p: IVec3) -> bool {
    STEPS.iter().any(|step| {
        let beside = p + *step;
        holds_light(view, beside) || emits(view, beside)
    })
}

/// Whether making the voxel at `p` solid, or open, as `solid` says, could
/// change light: a solid placed where light is, or a voxel dug beside light.
/// Reads the light the world view holds.
fn touches_light(view: &View, p: IVec3, solid: bool) -> bool {
    let was_open = open_light(view, p);
    if solid {
        return was_open == Some(true);
    }
    was_open.is_none()
        && STEPS.iter().any(|step| {
            let beside = p + *step;
            open_light(view, beside).unwrap_or_else(|| emits(view, beside))
        })
}

/// Returns whether the open voxel at `p` holds sky light or voxel light, or
/// `None` if the voxel is solid or its chunk isn't in the view.
///
/// An open voxel of hinted air holding no light entry counts as holding light,
/// since it may hold light that nothing keeps.
fn open_light(view: &View, p: IVec3) -> Option<bool> {
    let local = local(p);
    let Some(chunk) = view.get(&chunk_containing(p)) else {
        let air = view.air.get(&in_world(chunk_containing(p)))?;
        return (!air.inputs.solid().holds(local.x, local.y, local.z)).then_some(true);
    };
    let light = &chunk.light;
    if light.inputs.solid().holds(local.x, local.y, local.z) {
        return None;
    }
    Some(
        light.sky.at(local.x, local.y, local.z) > 0
            || light.voxel.at(local.x, local.y, local.z) > 0,
    )
}

/// Whether the world view holds the voxel at `p` as translucent: solid and
/// not opaque.
fn was_translucent(view: &View, p: IVec3) -> bool {
    let local = local(p);
    view.get(&chunk_containing(p)).is_some_and(|chunk| {
        let inputs = &chunk.light.inputs;
        inputs.solid().holds(local.x, local.y, local.z)
            && !inputs.opaque().holds(local.x, local.y, local.z)
    })
}

/// Whether an edit that places, removes or swaps a translucent voxel at `p`
/// could change light: the voxel or a voxel beside it holds light.
///
/// A translucent voxel lets light through late, so swapping one for an
/// opaque voxel, for air or for another translucent voxel can change light
/// on either side of it, unlike a swap between two opaque voxels.
fn translucent_touches_light(view: &View, p: IVec3) -> bool {
    std::iter::once(p)
        .chain(STEPS.iter().map(|step| p + *step))
        .any(|at| holds_light(view, at) || emits(view, at))
}

/// Whether the voxel at `p` holds sky light or voxel light, opaque voxels
/// holding none. A voxel of hinted air holding no light entry counts as
/// holding light, as in [`open_light`].
fn holds_light(view: &View, p: IVec3) -> bool {
    let local = local(p);
    let Some(chunk) = view.get(&chunk_containing(p)) else {
        return view
            .air
            .get(&in_world(chunk_containing(p)))
            .is_some_and(|air| !air.inputs.solid().holds(local.x, local.y, local.z));
    };
    let light = &chunk.light;
    !light.inputs.opaque().holds(local.x, local.y, local.z)
        && (light.sky.at(local.x, local.y, local.z) > 0
            || light.voxel.at(local.x, local.y, local.z) > 0)
}

/// Whether the voxel at `p` is emissive.
fn emits(view: &View, p: IVec3) -> bool {
    let Some(inputs) = view.inputs(in_world(chunk_containing(p))) else {
        return false;
    };
    let local = local(p);
    inputs
        .emissive
        .iter()
        .any(|emitter| emitter.at() == (local.x as u8, local.y as u8, local.z as u8))
}

/// Whether the column at `x`, `z` of the chunk with `inputs` holds an opaque
/// voxel.
fn column_blocked_in(inputs: &LightInputs, x: usize, z: usize) -> bool {
    (0..CHUNK).any(|y| inputs.opaque().holds(x, y, z))
}

/// Returns the light filter the voxel at `local` of the chunk with `inputs`
/// holds, or `None` where it holds none.
fn filter_at(inputs: &LightInputs, local: UVec3Usize) -> Option<LightFilter> {
    inputs
        .filters
        .as_ref()?
        .filters()
        .iter()
        .find(|(_, voxels)| voxels.holds(local.x, local.y, local.z))
        .map(|(filter, _)| *filter)
}

/// Works out again the column answers of the chunks and hinted air below
/// the columns `flipped`, each a chunk position and a column, in a world
/// with light filters, and gives the new answers to the world view. Returns
/// each chunk position whose direct sky changed, with each of its columns
/// the commit flipped.
///
/// A column that flips can change the summed drop of every chunk below it,
/// and only every position above a chunk tells that sum. So each chunk below
/// works out its whole answer again from the fill hints and the sky record,
/// as a chunk does when it lands, rather than flipping one column. Positions
/// the record doesn't hold leave columns provisional until sky probes read
/// them. The cost grows with the chunks within the sky rule below the
/// flipped columns.
///
/// A loaded chunk reads its padding row from its voxels in `chunk_map`, as a
/// chunk does when it lands, so columns its own padding closes stay closed
/// while the record lacks a position above.
fn answer_below_again<C: VoxelWorldConfig>(
    flipped: impl Iterator<Item = (IVec3, usize, usize)>,
    rule: SkyRule,
    view: &mut View,
    probes: &mut SkyProbes<C>,
    record: &mut super::record::SkyRecord,
    (edits, generator): (
        &VoxelEdits<C, C::MaterialIndex>,
        &SharedGenerator<C::MaterialIndex>,
    ),
    chunk_map: &ChunkMap<C, C::MaterialIndex>,
) -> Vec<(IVec3, usize, usize)> {
    let mut columns: HashMap<IVec3, Vec<(usize, usize)>> = HashMap::new();
    for (position, x, z) in flipped {
        let depth = match rule {
            SkyRule::Clearance(chunks) => chunks as i32,
            SkyRule::Ceiling(top) if position.y <= top => CEILING_DEPTH,
            SkyRule::Ceiling(_) => 0,
        };
        for k in 1..=depth {
            let below = position - IVec3::Y * k;
            if view.get(&below).is_some() || view.air.contains_key(&in_world(below)) {
                columns.entry(below).or_default().push((x, z));
            }
        }
    }
    let mut changed = Vec::new();
    let chunk_map = chunk_map.get_read_lock();
    for (below, flipped) in columns {
        let (entity, inputs) = match view.get(&below) {
            Some(chunk) => (chunk.entity, chunk.light.inputs.clone()),
            None => (ENTRY, view.air[&in_world(below)].inputs.clone()),
        };
        let padding = match chunk_map.get(&ChunkKey::new(below, 0)) {
            Some(data) if entity != ENTRY => padding_row(data, &probes.filters),
            _ => [!0; CHUNK],
        };
        let new = probes.answer_again(below, entity, padding, record, edits, generator);
        if new == inputs.columns {
            continue;
        }
        if !new.lights_like(&inputs.columns) {
            changed.extend(flipped.into_iter().map(|(x, z)| (below, x, z)));
        }
        match view.chunks.get_mut(&in_world(below)) {
            Some(chunk) => {
                let light = &chunk.light;
                chunk.light = std::sync::Arc::new(ChunkLight {
                    inputs: std::sync::Arc::new(light.inputs.with_columns(new)),
                    sky: light.sky.clone(),
                    voxel: light.voxel.clone(),
                    color: light.color.clone(),
                    sky_color: light.sky_color.clone(),
                    borders: light.borders.clone(),
                    precision: light.precision,
                });
            }
            None => {
                let air = view.air.get_mut(&in_world(below)).unwrap();
                air.inputs = std::sync::Arc::new(air.inputs.with_columns(new));
            }
        }
    }
    changed
}

/// Returns the voxel lookups in `lookups`, made from `generator`, the
/// generator of the world, if there are none yet.
fn made<'a, I: Copy + PartialEq + 'static>(
    lookups: &'a mut Option<ChunkLookups<I>>,
    generator: &SharedGenerator<I>,
) -> &'a mut ChunkLookups<I> {
    lookups.get_or_insert_with(|| ChunkLookups::new(generator.clone()))
}

/// Returns whether the column at `x`, `z` of the chunk position `position`
/// holds an opaque voxel, looked up through `lookups` and voxel edits
/// `edits`: at most 32 lookups.
///
/// Returns `None` when the generator doesn't have the voxels of the position
/// and no voxel edit in the column is opaque.
fn column_looked_up<I: Copy + PartialEq + 'static>(
    lookups: &mut ChunkLookups<I>,
    edits: &crate::voxel_edits::VoxelEditReader<I>,
    position: IVec3,
    x: usize,
    z: usize,
) -> Option<bool> {
    let min = position * CHUNK_SIZE_I;
    let mut known = true;
    for y in 0..CHUNK_SIZE_I {
        let at = min + IVec3::new(x as i32, y, z as i32);
        match edit_step(edits, at).or_else(|| lookups.lookup(at)) {
            Some(voxel) if is_opaque(&voxel) => return Some(true),
            Some(_) => {}
            None => known = false,
        }
    }
    known.then_some(false)
}

/// Returns how far, in voxels, a change can move light under `settings`: the
/// longer of the sky light reach and the voxel light reach.
pub(super) fn reach_of<I>(settings: &LightTaskSettings<I>) -> i32 {
    settings
        .sky_scale
        .as_ref()
        .map_or(0, |scale| scale.reach())
        .max(settings.voxel_scale.reach()) as i32
}

/// The chunk positions whose light a change at the voxel `p` can reach: those
/// whose box, `reach` past each face, holds it.
pub(super) fn within_reach(p: IVec3, reach: i32) -> impl Iterator<Item = IVec3> {
    within_reach_of_box(p, p, reach)
}

/// The chunk positions whose light a change at any voxel of the box from
/// `min` to `max` can reach: those whose box, `reach` past each face, holds a
/// voxel of it. The box is within one chunk, both corners inclusive.
pub(super) fn within_reach_of_box(
    min: IVec3,
    max: IVec3,
    reach: i32,
) -> impl Iterator<Item = IVec3> {
    let chunk = chunk_containing(min);
    let (low, high) = (min - chunk * CHUNK_SIZE_I, max - chunk * CHUNK_SIZE_I);
    let range = move |axis: usize| {
        let low = if low[axis] < reach { -1 } else { 0 };
        let high = if high[axis] >= CHUNK_SIZE_I - reach {
            1
        } else {
            0
        };
        low..=high
    };
    range(2).flat_map(move |z| {
        range(1).flat_map(move |y| range(0).map(move |x| chunk + IVec3::new(x, y, z)))
    })
}

/// The chunk positions whose light a change of direct sky in the column at
/// `x`, `z` of the chunk at `position` can reach.
fn within_reach_of_column(
    position: IVec3,
    x: usize,
    z: usize,
    reach: i32,
) -> impl Iterator<Item = IVec3> {
    let column = position * CHUNK_SIZE_I + IVec3::new(x as i32, 0, z as i32);
    (-1..=1).flat_map(move |y| {
        within_reach(column, reach)
            .filter(move |chunk| chunk.y == position.y)
            .map(move |chunk| chunk + IVec3::Y * y)
    })
}
