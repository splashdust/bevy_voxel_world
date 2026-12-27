//! Hinted air
//!
//! This module lights hinted air: chunk positions whose fill hint says
//! `Uniform(Air)`, which the streaming policy doesn't spawn outside the
//! protected radius.
//!
//! Light reads hinted air as what its hint says, not as a neighbour that
//! isn't loaded: every voxel open, with the voxel edits over it, and its own
//! direct sky, worked out like a chunk's from the fill hints and the sky
//! record above it. A column nothing has proved clear shows direct sky until a
//! sky probe disproves it, as in a chunk. So light crosses hinted air in a
//! solver's box, and hinting air only saves work. A `Uniform` solid hint
//! already reads right, as a neighbour that isn't loaded reads solid.
//!
//! The world view keeps the inputs of the hinted air around each loaded chunk
//! and light entry, the positions their solves read. A chunk task's start
//! adds those around its chunk, so its first solve reads them.
//!
//! A light entry holds the light of hinted air where a face can read it: it
//! is made where a loaded chunk's solid touches hinted air by a face, an
//! edge or a corner, and dropped once none does. It has no voxels, entity,
//! mesh or slot, but to light it's a chunk: it's solved in relight tasks,
//! takes arrivals, ripples and every other relight, and the chunks beside it
//! read its light through their shells. A chunk retiring in hinted air that a
//! loaded solid still touches leaves a light entry with its light, since its
//! voxels are the same, and a chunk spawning where a light entry is takes its
//! place.
//!
//! Hinted air holding no light entry has no light of its own to compare, so
//! relights that would stop there pass on through it instead: see
//! `LightWork::pass_on`. A ripple passed on this way can miss a chunk in two
//! ways, and the light landing of a chunk task makes up for each:
//!
//! - A relight passed on while a chunk task runs misses the chunk of that
//!   task. So the light landing of a chunk task beside such air relights its
//!   chunk again if anything it read through the air changed meanwhile: see
//!   [`changed_across_air`].
//! - A chunk can arrive in the air itself before a ripple into that air
//!   lands. The light of the chunk may already hold the change, so the relight
//!   the ripple starts for it changes nothing and goes no further. So a chunk
//!   arriving in hinted air relights the chunks beside it, and passes on
//!   through the air beside it.

use std::sync::Arc;

use bevy::platform::collections::HashSet;
use bevy::prelude::*;

use super::color::{ChunkColor, EmissionTable};
use super::config::LightPrecision;
use super::faces::{Face, FaceHashes};
use super::inputs::{is_opaque, uniform_emission, EmissiveVoxel, LightInputs, Occupancy};
use super::probe::{air_answer, replace_columns, SkyProbes};
use super::record::SkyRecord;
use super::relight::LightWork;
use super::route::LightRoute;
use super::sky::{ColumnAnswer, SkyRule};
use super::solver::{
    neighbour_index, ChunkLevels, ChunkLight, LightTaskSettings, Neighbourhood,
};
use super::view::{in_world, AirInputs, ViewChunk, ViewMaps, ENTRY};
use super::LightSettings;
use crate::chunk::{ChunkKey, CHUNK_SIZE_I, CHUNK_SIZE_U};
use crate::configuration::{FillHint, VoxelWorldConfig};
use crate::generator::{SharedGenerator, VoxelWorldGenerator, WorldGenerator};
use crate::grid::GridKey;
use crate::voxel_edits::VoxelEdits;

const CHUNK: usize = CHUNK_SIZE_U as usize;

/// Returns whether the fill hint of the level-0 chunk position `position`
/// says its voxels are all air.
pub(crate) fn is_hinted_air<I: Copy + PartialEq + 'static>(
    generator: &dyn VoxelWorldGenerator<I>,
    position: IVec3,
) -> bool {
    matches!(
        generator.fill_hint(ChunkKey::new(position, 0)),
        FillHint::Uniform(voxel) if !voxel.is_solid()
    )
}

/// The inputs of the hinted air at `position`: every voxel open, with the
/// voxel edits over it, under the emissive list `emission`, and the column
/// answer `columns`.
pub(crate) fn air_inputs<C: VoxelWorldConfig>(
    position: IVec3,
    edits: &VoxelEdits<C, C::MaterialIndex>,
    emission: &EmissionTable<C::MaterialIndex>,
    columns: ColumnAnswer,
) -> AirInputs {
    let count = edits.edit_stamp(position);
    let mut occupancy = Occupancy::Open;
    let mut emissive = Vec::new();
    if edits.stamp_has_edits(count) {
        if let Some(bucket) = edits.buckets(std::iter::once(position)).pop().flatten() {
            let min = position * CHUNK_SIZE_I;
            for (at, voxel) in bucket.iter() {
                let local = (at - min).as_uvec3();
                let (x, y, z) = (local.x as usize, local.y as usize, local.z as usize);
                occupancy.set(x, y, z, is_opaque(&voxel));
                if let Some(emitter) = uniform_emission(voxel, emission) {
                    emissive.push(EmissiveVoxel::new(x as u8, y as u8, z as u8, emitter));
                }
            }
            occupancy.normalize();
        }
    }
    AirInputs {
        inputs: Arc::new(LightInputs {
            filters: None,
            occupancy,
            emissive: emissive.into(),
            columns,
            ring: false,
        }),
        edits: count,
    }
}

/// Whether a solid voxel of a chunk whose solid voxels are `solid` touches,
/// by a face, an edge or a corner, a voxel of the chunk position `offset`
/// from it, one of its 26 neighbours.
pub(crate) fn solid_touches(solid: &Occupancy, offset: IVec3) -> bool {
    match solid {
        Occupancy::Open => false,
        Occupancy::Full => true,
        Occupancy::Mixed(_) => {
            let range = |d: i32| match d {
                1 => CHUNK - 1..CHUNK,
                -1 => 0..1,
                _ => 0..CHUNK,
            };
            let z: u32 = match offset.z {
                1 => 1 << (CHUNK - 1),
                -1 => 1,
                _ => !0,
            };
            range(offset.y).any(|y| range(offset.x).any(|x| solid.column(x, y) & z != 0))
        }
    }
}

/// The 26 chunk positions around `position`.
pub(crate) fn around(position: IVec3) -> impl Iterator<Item = IVec3> {
    (-1..=1).flat_map(move |z| {
        (-1..=1).flat_map(move |y| {
            (-1..=1)
                .map(move |x| IVec3::new(x, y, z))
                .filter(|offset| *offset != IVec3::ZERO)
                .map(move |offset| position + offset)
        })
    })
}

/// Whether a loaded chunk's solid touches the chunk position `position`.
pub(crate) fn touched(view: &ViewMaps, position: IVec3) -> bool {
    around(position).any(|neighbour| {
        view.get(&neighbour).is_some_and(|chunk| {
            !chunk.is_entry()
                && solid_touches(chunk.light.inputs.solid(), position - neighbour)
        })
    })
}

/// Whether a loaded chunk or a light entry lies around `position`, so its
/// solve may read hinted air there.
fn read_around(view: &ViewMaps, position: IVec3) -> bool {
    around(position).any(|neighbour| view.contains_key(&neighbour))
}

/// The light hinted air with `inputs` is known to hold, with no light entry,
/// in steps of `precision`: direct sky, and nothing else.
pub(crate) fn known_light(
    inputs: &Arc<LightInputs>,
    precision: LightPrecision,
) -> ChunkLight {
    let sky = match inputs.direct_sky() {
        None => ChunkLevels::Uniform(0),
        Some(_) if inputs.all_open_direct() => ChunkLevels::Uniform(precision.top()),
        Some(direct) => {
            ChunkLevels::Planes(vec![*direct; precision.bits()].into_boxed_slice())
        }
    };
    ChunkLight {
        inputs: inputs.clone(),
        sky,
        voxel: ChunkLevels::Uniform(0),
        color: ChunkColor::White,
        sky_color: ChunkColor::White,
        borders: Default::default(),
        precision,
    }
}

/// Adds the inputs of the hinted air around `position` that the world view
/// doesn't hold yet, with column answers from the fill hints and `record`,
/// under `rule`, or none with sky light off. Returns where it added them.
pub(crate) fn add_air_around<C: VoxelWorldConfig>(
    view: &mut ViewMaps,
    position: IVec3,
    generator: &SharedGenerator<C::MaterialIndex>,
    edits: &VoxelEdits<C, C::MaterialIndex>,
    task: &LightTaskSettings<C::MaterialIndex>,
    rule: Option<SkyRule>,
    mut record: Option<&mut SkyRecord>,
) -> Vec<IVec3> {
    let (emission, filters) = (&task.emission, &task.filters);
    let mut added = Vec::new();
    for neighbour in around(position) {
        if view.contains_key(&neighbour)
            || view.air.contains_key(&in_world(neighbour))
            || !is_hinted_air(generator.as_ref(), neighbour)
        {
            continue;
        }
        let columns = match (rule, record.as_deref_mut()) {
            (Some(rule), Some(record)) => {
                air_answer((rule, filters), neighbour, record, edits, generator)
            }
            _ => ColumnAnswer::none(),
        };
        let air = air_inputs(neighbour, edits, emission, columns);
        view.air.insert(in_world(neighbour), air);
        added.push(neighbour);
    }
    added
}

/// Keeps the hinted air of world `C` and its light entries in line with the
/// loaded chunks: adds the hinted air around chunks that landed, makes and
/// drops light entries where loaded solids came to touch hinted air or stopped
/// touching it, forgets hinted air no solve reads any more, and lets the
/// world's sky probes settle the columns of hinted air added since the last
/// frame.
pub(crate) fn follow<C: VoxelWorldConfig>(
    mut work: ResMut<LightWork<C>>,
    settings: Res<LightSettings<C>>,
    mut probes: Option<ResMut<SkyProbes<C>>>,
    mut route: Option<ResMut<LightRoute<C>>>,
    generator: Res<WorldGenerator<C>>,
    edits: Res<VoxelEdits<C, C::MaterialIndex>>,
) {
    let mut added: Vec<IVec3> = std::mem::take(&mut *settings.new_air.lock().unwrap());
    let landed = work.take_hinted_touched();
    if added.is_empty() && landed.is_empty() {
        return;
    }
    #[cfg(feature = "trace")]
    let _span = bevy::log::info_span!("follow_hinted_air").entered();
    let mut record = settings.sky_rule.map(|_| settings.record.lock().unwrap());
    let mut relight = Vec::new();
    let mut forgotten = Vec::new();
    {
        let mut view = settings.view.write();
        let view = &mut *view;
        let mut seen = HashSet::new();
        for position in landed {
            if !seen.insert(position) {
                continue;
            }
            // A chunk retiring in hinted air may leave a light entry, whose
            // solves read the air around it too.
            if view.contains_key(&position) {
                let new = add_air_around(
                    view,
                    position,
                    &generator.generator,
                    &edits,
                    &settings.task,
                    settings.sky_rule,
                    record.as_deref_mut(),
                );
                // Its last solve read the new air as a neighbour that isn't
                // loaded.
                if !new.is_empty() {
                    relight.push(position);
                }
                added.extend(new);
            }
            let mut dropped = Vec::new();
            for neighbour in around(position).chain(std::iter::once(position)) {
                if view.is_air(in_world(neighbour)) && touched(view, neighbour) {
                    let air = view.air.remove(&in_world(neighbour)).unwrap();
                    make_entry(
                        view,
                        &mut work,
                        neighbour,
                        air,
                        settings.task.emission_generation,
                        settings.task.precision,
                    );
                    added.extend(add_air_around(
                        view,
                        neighbour,
                        &generator.generator,
                        &edits,
                        &settings.task,
                        settings.sky_rule,
                        record.as_deref_mut(),
                    ));
                } else if view.get(&neighbour).is_some_and(ViewChunk::is_entry)
                    && !touched(view, neighbour)
                {
                    let entry = view.chunks.remove(&in_world(neighbour)).unwrap();
                    view.air.insert(
                        in_world(neighbour),
                        AirInputs {
                            inputs: entry.light.inputs.clone(),
                            edits: entry.edits,
                        },
                    );
                    work.forget_entry(in_world(neighbour));
                    if let Some(route) = route.as_mut() {
                        route.entry_dropped(in_world(neighbour));
                    }
                    dropped.push(neighbour);
                }
            }
            let near = std::iter::once(position)
                .chain(dropped)
                .flat_map(|centre| around(centre).chain(std::iter::once(centre)))
                .collect::<HashSet<IVec3>>();
            for neighbour in near {
                if view.is_air(in_world(neighbour)) && !read_around(view, neighbour) {
                    view.air.remove(&in_world(neighbour));
                    forgotten.push(neighbour);
                }
            }
        }
    }
    for position in forgotten {
        if let Some(probes) = probes.as_mut() {
            probes.forget(position, ENTRY);
        }
        work.fill_touch(in_world(position));
    }
    for position in added {
        // Air a chunk has landed in since is the chunk's to answer for.
        let current = {
            let view = settings.view.read();
            let hinted = view.is_air(in_world(position))
                || view.get(&position).is_some_and(ViewChunk::is_entry);
            hinted
                .then(|| view.inputs(in_world(position)).cloned())
                .flatten()
        };
        let Some(inputs) = current else {
            continue;
        };
        if let (Some(probes), Some(record)) = (probes.as_mut(), record.as_mut()) {
            let answer =
                probes.answer_air(position, record, &edits, &generator.generator);
            if answer != inputs.columns {
                replace_columns(&settings.view, position, ENTRY, answer.clone());
                if !answer.lights_like(&inputs.columns) {
                    relight.push(position);
                }
            }
        }
        work.fill_touch(in_world(position));
    }
    drop(record);
    for position in relight {
        work.trigger(in_world(position));
    }
}

/// Makes a light entry of the hinted air `air` at `position`, and queues its
/// first solve. Until that lands, it holds direct sky where its column answer
/// lets sky light in, and no other light.
fn make_entry<C: VoxelWorldConfig>(
    view: &mut ViewMaps,
    work: &mut LightWork<C>,
    position: IVec3,
    air: AirInputs,
    emission: u64,
    precision: LightPrecision,
) {
    let inputs = Arc::new(LightInputs {
        ring: true,
        ..air.inputs.with_columns(air.inputs.columns.clone())
    });
    let light = Arc::new(known_light(&inputs, precision));
    let version = work.next_version();
    view.chunks.insert(
        in_world(position),
        ViewChunk {
            entity: ENTRY,
            light,
            faces: FaceHashes {
                sky: [0; 6],
                voxel: [0; 6],
            },
            version,
            edits: air.edits,
            emission,
            fill_seeds: None,
        },
    );
    work.add_entry(in_world(position));
}

/// Whether the inputs of a chunk, light entry or hinted air that the chunk at
/// `key` reaches through hinted air holding no light entry, within the 3×3×3
/// around it on its grid, are other than those its solve `read`.
///
/// A face neighbour's change shows in the light versions a solve compares
/// against, but one beyond hinted air changes no face neighbour's light, and
/// a relight passed on through the air while the chunk's task ran found no
/// chunk there to relight.
pub(crate) fn changed_across_air(
    view: &ViewMaps,
    key: GridKey,
    read: &Neighbourhood,
) -> bool {
    let offset = |at: GridKey| at.position() - key.position();
    let within = |at: GridKey| offset(at).abs().max_element() <= 1;
    let mut next: Vec<GridKey> = Face::ALL
        .iter()
        .map(|face| key + face.offset())
        .filter(|beside| view.is_air(*beside))
        .collect();
    let mut seen: HashSet<GridKey> = next.iter().copied().collect();
    seen.insert(key);
    let mut checked = next.clone();
    while let Some(air) = next.pop() {
        for face in Face::ALL {
            let beside = air + face.offset();
            if !within(beside) || !seen.insert(beside) {
                continue;
            }
            checked.push(beside);
            if view.is_air(beside) {
                next.push(beside);
            }
        }
    }
    checked.into_iter().any(|at| {
        let was = &read[neighbour_index(offset(at))];
        match (view.inputs(at), was) {
            (Some(now), Some(was)) => !Arc::ptr_eq(now, was),
            (now, was) => now.is_some() != was.is_some(),
        }
    })
}

/// Whether the arriving light `light` of a chunk passes on into the hinted
/// air with `inputs` across `face`: its light reaches an open voxel there
/// whose neighbour isn't direct sky, or it carries voxel light there.
pub(crate) fn passes_into_air(
    light: &ChunkLight,
    inputs: &Arc<LightInputs>,
    face: Face,
) -> bool {
    let known = known_light(inputs, light.precision);
    let back = face.opposite();
    (0..CHUNK).any(|u| {
        (0..CHUNK).any(|v| {
            let (fx, fy, fz) = face.voxel(u, v);
            let (tx, ty, tz) = back.voxel(u, v);
            if light.inputs.opaque().holds(fx, fy, fz)
                || inputs.opaque().holds(tx, ty, tz)
            {
                return false;
            }
            light.voxel.at(fx, fy, fz) > 0
                || light.sky.at(fx, fy, fz) > 0
                    && known.sky.at(tx, ty, tz) < light.precision.top()
        })
    })
}
