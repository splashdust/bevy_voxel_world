//! Light after an invalidation
//!
//! This module relights around the voxel ranges a generator invalidated,
//! rather than the whole world.
//!
//! A voxel edit knows its new voxels when it commits, and works out what
//! they change for light at once (see [`edit`](super::edit)). An
//! invalidation knows only its ranges: the new voxels arrive as the chunks
//! the ranges reach regenerate. So light relights around the ranges a few
//! frames after an edit would, as those chunks land:
//!
//! - The sky record forgets the level-0 chunk positions the ranges touch,
//!   and raises its generation. Sky probes, fill probes and the sky walks of
//!   chunk tasks that read the record before, perhaps from the old voxels,
//!   are thrown away as they land, and run again. That costs what is in
//!   flight, not what is loaded.
//! - The running sky probes of those positions are dropped at once.
//! - Every loaded chunk and hinted air below the footprint of the ranges,
//!   within the sky window, works out its column answer again from its padding
//!   row, the fill hints and the record. A column now reading a forgotten
//!   position goes provisional and waits for a sky probe of it, which reads the
//!   new voxels. The chunks whose direct sky changed relight.
//! - The regenerated chunks always solve, and as their light lands it
//!   ripples to the chunks beside them, through the relight ripple. Coarse
//!   chunks whose sky walk passes a range regenerate too: see
//!   [`coarse_walks_passing`](super::LightSettings::coarse_walks_passing).
//! - With sky fill, the sky fill field forgets the cells of the positions, and
//!   learns them again from the regenerated chunks and from fill probes.
//!
//! Nothing else relights at the invalidation itself: a relight now would
//! read the old inputs the world view holds for the chunks still
//! regenerating, and be thrown away. So the cost grows with the chunks the
//! ranges reach and the columns below them, not with the loaded world.
//!
//! Only [`VoxelRange::EVERYTHING`], which a new generator gives, still resets
//! the light of the whole world: see `probe::reset_light`.

use bevy::prelude::*;

use super::probe::SkyProbes;
use super::relight::LightWork;
use super::sky::{walkable, SkyRule};
use super::view::{in_world, ENTRY};
use super::LightSettings;
use crate::chunk::{chunk_containing, ChunkKey};
use crate::chunk_map::ChunkMap;
use crate::configuration::VoxelWorldConfig;
use crate::generator::{SharedGenerator, VoxelRange};
use crate::voxel_edits::VoxelEdits;

/// The level-0 chunk positions that invalidated voxel ranges touch, as boxes
/// of chunk positions, both corners inclusive.
pub(crate) struct Touched {
    boxes: Vec<(IVec3, IVec3)>,
}

impl Touched {
    /// The chunk positions holding a voxel of any of `ranges`. Empty ranges
    /// touch nothing.
    pub fn of(ranges: &[VoxelRange]) -> Self {
        let boxes = ranges
            .iter()
            .filter(|range| range.min.cmplt(range.max).all())
            .map(|range| {
                (
                    chunk_containing(range.min),
                    chunk_containing(range.max - IVec3::ONE),
                )
            })
            .collect();
        Self { boxes }
    }

    /// Whether the chunk position `position` is touched.
    pub fn contains(&self, position: IVec3) -> bool {
        self.boxes
            .iter()
            .any(|(min, max)| position.cmpge(*min).all() && position.cmple(*max).all())
    }

    /// How many positions the boxes hold, counting a position in two boxes
    /// twice, and saturating.
    pub fn count(&self) -> u64 {
        self.boxes
            .iter()
            .map(|(min, max)| {
                let size = (max.as_i64vec3() - min.as_i64vec3() + 1).as_u64vec3();
                size.x.saturating_mul(size.y).saturating_mul(size.z)
            })
            .fold(0, u64::saturating_add)
    }

    /// Every touched position, once for each box holding it.
    pub fn positions(&self) -> impl Iterator<Item = IVec3> + '_ {
        self.boxes.iter().flat_map(|(min, max)| {
            (min.z..=max.z).flat_map(move |z| {
                (min.y..=max.y)
                    .flat_map(move |y| (min.x..=max.x).map(move |x| IVec3::new(x, y, z)))
            })
        })
    }

    /// Whether the column answer of the level-0 chunk position `position`
    /// reads a touched position, under the sky rule `rule`: one in its
    /// column, within the positions above it that its answer takes in.
    fn read_by(&self, position: IVec3, rule: SkyRule) -> bool {
        let reach = walkable(rule.window(position.y)) as i64;
        self.boxes.iter().any(|(min, max)| {
            let inside = position.x >= min.x
                && position.x <= max.x
                && position.z >= min.z
                && position.z <= max.z;
            let lowest = (min.y as i64).max(position.y as i64 + 1);
            inside && lowest <= max.y as i64 && lowest - position.y as i64 <= reach
        })
    }

    /// The level-0 chunk positions whose column answers may read a touched
    /// position under `rule`, below the boxes and within the deepest window
    /// the rule has, or `None` if there are more than `cap` of them.
    fn below(&self, rule: SkyRule, cap: u64) -> Option<Vec<IVec3>> {
        let depth = match rule {
            SkyRule::Clearance(chunks) => walkable(chunks),
            SkyRule::Ceiling(_) => walkable(u32::MAX),
        } as i64;
        let mut count = 0u64;
        for (min, max) in &self.boxes {
            let area =
                (max.x as i64 - min.x as i64 + 1) * (max.z as i64 - min.z as i64 + 1);
            let height = max.y as i64 - min.y as i64 + depth;
            count = count.saturating_add(area.saturating_mul(height) as u64);
            if count > cap {
                return None;
            }
        }
        let mut below = Vec::new();
        for (min, max) in &self.boxes {
            let lowest = (min.y as i64 - depth).max(i32::MIN as i64) as i32;
            for z in min.z..=max.z {
                for x in min.x..=max.x {
                    for y in lowest..max.y {
                        below.push(IVec3::new(x, y, z));
                    }
                }
            }
        }
        below.sort_unstable_by_key(|position| position.to_array());
        below.dedup();
        Some(below)
    }
}

/// Relights around `ranges`, which the generator invalidated this frame, as
/// the module docs say. Every range must be smaller than
/// [`VoxelRange::EVERYTHING`], which resets light instead.
#[allow(clippy::too_many_arguments)]
pub(crate) fn relight_around<C: VoxelWorldConfig>(
    ranges: &[VoxelRange],
    settings: &LightSettings<C>,
    work: &mut LightWork<C>,
    probes: Option<&mut SkyProbes<C>>,
    chunk_map: &ChunkMap<C, C::MaterialIndex>,
    edits: &VoxelEdits<C, C::MaterialIndex>,
    generator: &SharedGenerator<C::MaterialIndex>,
) {
    let (Some(rule), Some(probes)) = (settings.sky_rule, probes) else {
        return;
    };
    #[cfg(feature = "trace")]
    let _span = bevy::log::info_span!("relight_around_invalidations").entered();
    let touched = Touched::of(ranges);
    let mut record = settings.record.lock().unwrap();
    record.forget_changed(&touched);
    probes.drop_probes(&touched);

    // The loaded chunks, light entries and hinted air whose column answers
    // read a touched position.
    let below: Vec<(IVec3, Entity)> = {
        let view = settings.view.read();
        let loaded = (view.chunks.len() + view.air.len()) as u64;
        let at = |position: IVec3| {
            view.get(&position)
                .map(|chunk| chunk.entity)
                .or_else(|| view.air.contains_key(&in_world(position)).then_some(ENTRY))
                .map(|entity| (position, entity))
        };
        match touched.below(rule, loaded) {
            Some(positions) => positions
                .into_iter()
                .filter(|position| touched.read_by(*position, rule))
                .filter_map(at)
                .collect(),
            None => view
                .world_chunks()
                .map(|(position, chunk)| (position, chunk.entity))
                .chain(view.world_air().map(|(position, _)| (position, ENTRY)))
                .filter(|(position, _)| touched.read_by(*position, rule))
                .collect(),
        }
    };
    let chunk_map = chunk_map.get_read_lock();
    for (position, entity) in below {
        let Some(current) = settings
            .view
            .read()
            .inputs(in_world(position))
            .map(|inputs| inputs.columns.clone())
        else {
            continue;
        };
        let answer = if entity == ENTRY {
            probes.answer_air(position, &mut record, edits, generator)
        } else {
            let Some(data) = chunk_map.get(&ChunkKey::new(position, 0)) else {
                continue;
            };
            let padding = super::sky::padding_row(data, &probes.filters);
            probes.answer_again(position, entity, padding, &mut record, edits, generator)
        };
        if answer != current {
            super::probe::replace_columns(
                &settings.view,
                position,
                entity,
                answer.clone(),
            );
            if !answer.lights_like(&current) {
                work.trigger_column(in_world(position));
            }
        }
    }
}
