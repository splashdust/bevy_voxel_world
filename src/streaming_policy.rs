//! Streaming policy
//!
//! This module decides which chunks to spawn or retire at each LOD level.
//! The policy reads snapshots of the cameras and a lookup of the chunks.
//! Tests can supply both without a Bevy world.

use std::{collections::VecDeque, sync::Arc};

use bevy::{
    camera::primitives::{Aabb, Frustum},
    math::Affine3A,
    platform::collections::{hash_map::Entry, HashMap, HashSet},
    prelude::*,
    shape::{HalfSpace, ViewFrustum},
};
use rand::{Rng, RngExt};

use crate::{
    blended_order::is_orthographic,
    chunk::{
        chunk_containing, ChunkData, ChunkKey, CHUNK_SIZE_F, CHUNK_SIZE_I, MAX_LOD_LEVEL,
    },
    configuration::{
        CameraView, ChunkDespawnStrategy, ChunkSpawnStrategy, FillHint, LodLevel,
        ViewProjection, VoxelWorldConfig,
    },
    generator::{VoxelRange, VoxelWorldGenerator},
    material_table::{MaterialTable, Seen},
    voxel::WorldVoxel,
};

pub(crate) mod passages;

pub(crate) use passages::Passages;

/// What the streaming policy needs to know about one camera.
///
/// The view and projection matrices are kept apart, as in Bevy's camera, so
/// that points far from the origin keep their precision.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CameraSnapshot {
    position: Vec3,
    /// The level-0 chunk the camera is in. Computed once, since every chunk's
    /// distance to the camera is measured from it.
    chunk_position: IVec3,
    world_from_view: Affine3A,
    view_from_world: Affine3A,
    clip_from_view: Mat4,
    view_from_clip: Mat4,
    /// The view frustum, in view space, with no margin.
    frustum: Frustum,
    /// In physical pixels; zero while the camera has no render target.
    viewport_size: UVec2,
    /// What `chunk_lod_for_view` is told of the camera.
    view: CameraView,
}

impl CameraSnapshot {
    pub fn new(
        world_from_view: Affine3A,
        clip_from_view: Mat4,
        viewport_size: UVec2,
    ) -> Self {
        let position: Vec3 = world_from_view.translation.into();
        Self {
            position,
            chunk_position: chunk_containing(position.floor().as_ivec3()),
            world_from_view,
            view_from_world: world_from_view.inverse(),
            clip_from_view,
            view_from_clip: clip_from_view.inverse(),
            frustum: view_frustum(&clip_from_view, 0.0),
            viewport_size,
            view: CameraView {
                position,
                projection: projection_of(&clip_from_view, viewport_size),
            },
        }
    }

    /// Snapshots a Bevy camera.
    pub fn of(camera: &Camera, transform: &GlobalTransform) -> Self {
        Self::new(
            transform.affine(),
            camera.clip_from_view(),
            camera.physical_viewport_size().unwrap_or_default(),
        )
    }

    /// Where the camera spawns and keeps chunks, and what it adds to the
    /// streaming reach, for a world spawning chunks `spawning_distance` chunks
    /// away.
    pub fn reach(&self, spawning_distance: i32) -> CameraReach {
        let spawning_distance_squared = spawning_distance.pow(2);
        let (view_box, reach_squared) = match self.view.projection {
            ViewProjection::Perspective => (None, spawning_distance_squared),
            ViewProjection::Orthographic { half_size, .. } => {
                let centre = Vec2::new(
                    -self.clip_from_view.w_axis.x / self.clip_from_view.x_axis.x,
                    -self.clip_from_view.w_axis.y / self.clip_from_view.y_axis.y,
                );
                let view_box = ViewBox {
                    view_from_world: self.view_from_world,
                    centre: centre.extend(0.0),
                    half_size: half_size
                        .extend((spawning_distance * CHUNK_SIZE_I) as f32),
                };
                // The farthest corner of the box from the eye, in chunks, and
                // the most the position of a chunk can differ from where it
                // lies, since positions count whole chunks from the chunk of
                // the eye.
                let corner = (centre.abs() + half_size)
                    .extend(view_box.half_size.z)
                    .length()
                    / CHUNK_SIZE_F;
                let radius = corner + 2.0 * HALF_DIAGONAL;
                let reach_squared = (radius * radius).ceil() as i32;
                (Some(view_box), reach_squared.max(spawning_distance_squared))
            }
        };
        CameraReach {
            view: self.view,
            chunk_position: self.chunk_position,
            view_box,
            spawning_distance_squared,
            reach_squared,
        }
    }

    /// Returns the ray through `point` in physical pixels from the top left
    /// corner of the viewport. A camera without a render target has no rays.
    fn viewport_ray(&self, point: Vec2) -> Option<Ray3d> {
        if self.viewport_size.cmpeq(UVec2::ZERO).any() {
            return None;
        }
        let mut ndc = point / self.viewport_size.as_vec2() * 2.0 - Vec2::ONE;
        ndc.y = -ndc.y;
        self.ray_at_ndc(ndc)
    }

    /// Returns the ray from the near plane at the given NDC coordinates.
    fn ray_at_ndc(&self, ndc: Vec2) -> Option<Ray3d> {
        // A perspective camera projects depth zero to infinity.
        let near = self.view_from_clip.project_point3a(ndc.extend(1.0).into());
        let far = self
            .view_from_clip
            .project_point3a(ndc.extend(f32::EPSILON).into());
        let origin = self.world_from_view.transform_point3a(near).into();
        let direction = self.world_from_view.transform_vector3a(far - near).into();
        Dir3::new(direction)
            .ok()
            .map(|direction| Ray3d { origin, direction })
    }

    fn world_to_ndc(&self, point: Vec3) -> Option<Vec3> {
        let view_point = self.view_from_world.transform_point3a(point.into());
        let ndc = self.clip_from_view.project_point3a(view_point);
        (!ndc.is_nan()).then_some(ndc.into())
    }

    /// Returns whether the chunk contains the camera, or whether its box meets
    /// the view frustum. `ndc_margin` widens the view on every side, in NDC
    /// units.
    ///
    /// The test is conservative. The box counts as seen unless all of it lies
    /// outside one plane of the frustum. So a chunk that the edge of the view
    /// cuts through is seen, however little of it is in view. A chunk just
    /// outside a corner of the view, which no single plane cuts off, is seen
    /// too.
    fn sees_chunk(&self, key: ChunkKey, ndc_margin: f32) -> bool {
        let chunk_min = key.world_position();
        let chunk_max = chunk_min + Vec3::splat(key.voxel_extent() as f32);

        let cam_pos = self.position;
        if cam_pos.cmpge(chunk_min).all() && cam_pos.cmple(chunk_max).all() {
            return true;
        }

        let widened;
        let frustum = if ndc_margin == 0.0 {
            &self.frustum
        } else {
            widened = view_frustum(&self.clip_from_view, ndc_margin);
            &widened
        };
        // The box is taken into view space as `world_to_ndc` takes a point, so
        // that chunks far from the origin keep their precision.
        frustum.intersects_obb(
            &Aabb::from_min_max(chunk_min, chunk_max),
            &self.view_from_world,
            true,
            true,
        )
    }

    /// Returns the NDC coordinates of a point in view. `ndc_margin` widens
    /// the view on every side in NDC units.
    fn visible_ndc(&self, point: Vec3, ndc_margin: f32) -> Option<Vec3> {
        let limit = 1.0 + ndc_margin;
        let ndc = self.world_to_ndc(point)?;
        (ndc.x.abs() <= limit
            && ndc.y.abs() <= limit
            && ndc.z >= -ndc_margin
            && ndc.z <= limit)
            .then_some(ndc)
    }

    /// Returns a spawning ray to test visibility near `point`.
    ///
    /// An orthographic view can cut a strip between all the samples of a
    /// chunk. The nearest point of the viewport then gives a ray through the
    /// strip even when the sample lies past the far plane.
    fn ray_towards(&self, point: Vec3) -> Option<Ray3d> {
        let pixel = match self.view.projection {
            ViewProjection::Perspective => self.visible_ndc(point, 0.0)?.truncate(),
            ViewProjection::Orthographic { .. } => self
                .world_to_ndc(point)?
                .truncate()
                .clamp(Vec2::NEG_ONE, Vec2::ONE),
        };
        self.ray_at_ndc(pixel)
    }
}

/// Returns the view frustum, in view space, of a camera whose projection is
/// `clip_from_view`. Its planes bound the points whose NDC lie in view, with
/// the view widened on every side by `ndc_margin` in NDC units, as
/// [`CameraSnapshot::visible_ndc`] widens it.
///
/// Each plane is a sum of rows of `clip_from_view`. Bevy builds its own
/// frustum, `ViewFrustum::from_clip_from_world`, from the same rows, but bounds
/// NDC depth at -1 where this one bounds it at 1. Bevy reverses depth, so NDC
/// depth is 1 at the near plane and 0 at the far plane. Depth -1 lies behind
/// the eye of a perspective camera, and past the far plane of an orthographic
/// one. So the frustum of Bevy has no near plane, and a chunk behind the near
/// plane of an orthographic camera would count as seen.
///
/// The perspective projection of Bevy puts the far plane at infinity, so the
/// row for the far plane has no normal. The near plane then stands in for the
/// far plane. Every point of the frustum lies inside the near plane already, so
/// the stand-in cuts off nothing.
fn view_frustum(clip_from_view: &Mat4, ndc_margin: f32) -> Frustum {
    let [x, y, depth, w] = [0, 1, 2, 3].map(|row| clip_from_view.row(row));
    let limit = 1.0 + ndc_margin;
    let near = HalfSpace::new(w * limit - depth);
    let far = depth + w * ndc_margin;
    let far = if far.truncate() == Vec3::ZERO {
        near
    } else {
        HalfSpace::new(far)
    };
    Frustum(ViewFrustum {
        half_spaces: [
            HalfSpace::new(w * limit + x),
            HalfSpace::new(w * limit - x),
            HalfSpace::new(w * limit + y),
            HalfSpace::new(w * limit - y),
            near,
            far,
        ],
    })
}

/// What the streaming policy needs to know about a chunk key.
///
/// The occupancy counts opaque voxels only. Spawning rays see through air and
/// translucent voxels alike, so a chunk of glass and water is `Open`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Occupancy {
    /// No chunk exists here.
    Missing,
    /// A chunk exists here, but its voxels aren't published yet.
    Unpublished,
    /// A chunk exists here and none of its published voxels is opaque.
    Open,
    /// A chunk exists here and its published voxels are opaque in places. The
    /// passages say which pairs of its faces its air and translucent voxels
    /// join.
    Mixed(Passages),
    /// A chunk exists here and its published voxels are all opaque.
    Opaque,
}

impl Occupancy {
    /// Whether a chunk exists here with its voxels published.
    fn is_published(self) -> bool {
        matches!(
            self,
            Occupancy::Open | Occupancy::Mixed(_) | Occupancy::Opaque
        )
    }

    /// The occupancy of a chunk with published `data`.
    pub fn of_data<I>(data: &ChunkData<I>) -> Self {
        if data.all_opaque {
            Occupancy::Opaque
        } else if data.no_opaque {
            Occupancy::Open
        } else {
            Occupancy::Mixed(data.passages)
        }
    }

    /// Whether a ray that comes into a chunk with this occupancy by `entry`
    /// sees out of it by `exit`. A ray that starts in the chunk has no `entry`,
    /// and sees out by any face.
    ///
    /// An opaque chunk blocks the ray, and so does a chunk whose air and
    /// translucent voxels don't join the two faces. A chunk that is missing or
    /// not yet published lets the ray through here, and the caller decides
    /// whether the ray goes on.
    #[inline]
    fn lets_through(self, entry: Option<Face>, exit: Face) -> bool {
        match self {
            Occupancy::Opaque => false,
            Occupancy::Mixed(passages) => {
                entry.is_none_or(|entry| passages.joins(entry, exit))
            }
            Occupancy::Missing | Occupancy::Unpublished | Occupancy::Open => true,
        }
    }

    /// This occupancy, with the passages of a chunk opaque in places joining
    /// every pair of faces.
    fn joining_every_face(self) -> Self {
        match self {
            Occupancy::Mixed(_) => Occupancy::Mixed(Passages::ALL),
            occupancy => occupancy,
        }
    }
}

/// What the fill hint of a missing chunk tells the streaming policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hint {
    /// The chunk will be air or opaque throughout once published, with this
    /// occupancy. The hint can stand in for the chunk, so it needn't spawn.
    StandsIn(Occupancy),
    /// The chunk will be one translucent material throughout. Rays see
    /// through it as through an open chunk, but it still spawns and
    /// generates, since it has faces to draw and light to solve.
    Translucent,
}

impl Hint {
    /// The occupancy the chunk will have once published.
    fn occupancy(self) -> Occupancy {
        match self {
            Hint::StandsIn(occupancy) => occupancy,
            Hint::Translucent => Occupancy::Open,
        }
    }
}

/// What the streaming policy needs to know about the chunks that exist and the
/// voxel edits.
pub(crate) trait ChunkLookup {
    /// The finest chunk covering the level-0 chunk at `chunk_position`, and its
    /// occupancy. Returns `None` when no chunk covers it.
    fn covering(&self, chunk_position: IVec3) -> Option<(ChunkKey, Occupancy)>;

    /// Whether a published chunk blocks this particular straight ray.
    fn blocks_ray(&self, _key: ChunkKey, _origin: Vec3, _direction: Vec3) -> bool {
        false
    }

    /// The occupancy of the chunk at `key`.
    fn occupancy(&self, key: ChunkKey) -> Occupancy;

    /// Whether the chunk at `key` exists and has been chosen for despawning. It
    /// still reports its occupancy, but it is about to stop covering its extent.
    fn is_retiring(&self, key: ChunkKey) -> bool;

    /// The coarsest LOD level of any chunk, or 0 when no chunks exist.
    fn coarsest_level(&self) -> LodLevel;

    /// Whether a voxel edit lies in the extent of the chunk at `key`, or in the
    /// level-0 chunks its padding samples.
    fn edits_reach(&self, key: ChunkKey) -> bool;
}

/// The most chunks that have not been spawned yet that one spawning ray queues
/// before it stops.
///
/// Two covers the next chunk along the ray, and one behind it in case the first
/// turns out to be air. A larger value spawns more chunks hidden behind opaque
/// ones, wherever a ray reaches opaque voxels before their chunk is published.
const RAY_LOOKAHEAD: usize = 2;

/// The most rays cast in one frame, as a multiple of `spawning_rays`.
///
/// Rays beyond `spawning_rays` are cast only while the chunk lifecycle could
/// start more chunks than the rays have found.
const MAX_RAYS_PER_SPAWNING_RAY: usize = 16;

/// How far an extra ray may land from an earlier ray that found chunks, as a
/// fraction of the viewport size.
///
/// At the far end of the view a chunk covers around a hundredth of the
/// viewport, so this is a few chunks either way.
const RAY_JITTER: f32 = 1.0 / 16.0;

/// The margin past the spawning distance, squared and in chunks, before a chunk
/// is retired.
///
/// It leaves a thin band where existing chunks are kept but none are spawned.
const RETIRE_MARGIN_SQUARED: i32 = 1;

/// The chunks to spawn and retire this frame.
#[derive(Debug, Default)]
pub(crate) struct StreamingPlan {
    pub spawn: Vec<ChunkKey>,
    pub retire: Vec<ChunkKey>,
}

/// Plans the spawns and retirements of this frame.
///
/// `chunks` are the chunks that exist, and `lookup` gives the occupancy of any
/// chunk key. `generator` is the generator of the world, which gives the fill
/// hints, and `materials` tells which materials a fill hint can be seen
/// through. `wanted` is how many chunks the chunk lifecycle could start right
/// away beyond those already Pending.
///
/// `points` holds where the spawning rays of each camera go next, and carries
/// it from one plan to the next. `rng` picks the camera of each ray, and the
/// points of the extra rays cast near earlier hits. `flood` holds what the
/// flood fill of `Close` spawning keeps from one plan to the next.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_for<C: VoxelWorldConfig>(
    config: &C,
    generator: &dyn VoxelWorldGenerator<C::MaterialIndex>,
    materials: &MaterialTable<C::MaterialIndex>,
    cameras: &[CameraSnapshot],
    chunks: impl IntoIterator<Item = ChunkKey>,
    lookup: &impl ChunkLookup,
    wanted: usize,
    points: &mut RayPoints,
    flood: &mut FloodMemory,
    rng: &mut impl Rng,
) -> StreamingPlan {
    let mut plan = StreamingPlan::default();
    if cameras.is_empty() {
        return plan;
    }
    let planner = Planner::new(config, generator, materials, cameras, lookup);

    plan.spawn = planner.chunks_to_spawn(wanted, points, flood, rng);
    let coarsest_existing = lookup.coarsest_level();
    if planner.coarsest == 0 && coarsest_existing == 0 {
        // Only range and view can retire chunks in a world with one level.
        for key in chunks {
            if planner.out_of_range_or_view(key) {
                plan.retire.push(key);
            }
        }
    } else {
        let mut replacements = match config.chunk_spawn_strategy() {
            ChunkSpawnStrategy::Close => Replacements::Flood(flood),
            ChunkSpawnStrategy::CloseAndInView => {
                let mut spawning = HashSet::new();
                for &key in &plan.spawn {
                    spawning.insert(key);
                    // A split can check a whole region before its children.
                    for level in key.lod_level + 1..coarsest_existing {
                        spawning.insert(ChunkKey::containing_chunk(key.position, level));
                    }
                }
                Replacements::Rays(spawning)
            }
        };
        for key in chunks {
            if planner.retires(key, &mut replacements) {
                plan.retire.push(key);
            }
        }
    }

    plan
}

/// Each spawning strategy handles missing replacements differently.
enum Replacements<'a> {
    /// A missing replacement can start the next flood fill.
    Flood(&'a mut FloodMemory),
    /// A spawning ray has already found a chunk in each of these extents.
    /// The chunk lookup will see the new chunks only next frame.
    Rays(HashSet<ChunkKey>),
}

/// Runs [`plan_for`] with the generator of `config` built afresh, for the
/// unit tests of the policy, which run without an app.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn plan<C: VoxelWorldConfig>(
    config: &C,
    materials: &MaterialTable<C::MaterialIndex>,
    cameras: &[CameraSnapshot],
    chunks: impl IntoIterator<Item = ChunkKey>,
    lookup: &impl ChunkLookup,
    wanted: usize,
    points: &mut RayPoints,
    flood: &mut FloodMemory,
    rng: &mut impl Rng,
) -> StreamingPlan {
    let generator = crate::generator::WorldGenerator::of(config);
    plan_for(
        config,
        generator.as_ref(),
        materials,
        cameras,
        chunks,
        lookup,
        wanted,
        points,
        flood,
        rng,
    )
}

/// One frame's view of the configuration, the cameras and the chunks that
/// exist, and the rules that follow from them.
struct Planner<'a, C: VoxelWorldConfig, L> {
    config: &'a C,
    generator: &'a dyn VoxelWorldGenerator<C::MaterialIndex>,
    materials: &'a MaterialTable<C::MaterialIndex>,
    cameras: &'a [CameraSnapshot],
    /// Where each of `cameras` spawns and keeps chunks.
    reaches: Vec<CameraReach>,
    lookup: &'a L,
    /// The protected radius, squared.
    protected_distance_squared: i32,
    /// Whether chunks out of view are spawned only inside the protected radius.
    /// True with `CloseAndInView` spawning, and also with `FarAwayOrOutOfView`
    /// despawning, since a chunk spawned out of view would retire right away.
    in_view_only: bool,
    /// The coarsest LOD level the policy plans. See [`coarsest_planned`].
    coarsest: LodLevel,
}

impl<'a, C: VoxelWorldConfig, L: ChunkLookup> Planner<'a, C, L> {
    fn new(
        config: &'a C,
        generator: &'a dyn VoxelWorldGenerator<C::MaterialIndex>,
        materials: &'a MaterialTable<C::MaterialIndex>,
        cameras: &'a [CameraSnapshot],
        lookup: &'a L,
    ) -> Self {
        let spawning_distance = config.spawning_distance() as i32;
        let in_view_only = config.chunk_spawn_strategy()
            == ChunkSpawnStrategy::CloseAndInView
            || config.chunk_despawn_strategy()
                == ChunkDespawnStrategy::FarAwayOrOutOfView;

        let reaches: Vec<CameraReach> = cameras
            .iter()
            .map(|camera| camera.reach(spawning_distance))
            .collect();
        let coarsest = coarsest_planned(&reaches, config);

        Self {
            config,
            generator,
            materials,
            cameras,
            reaches,
            lookup,
            protected_distance_squared: (config.min_despawn_distance() as i32).pow(2),
            in_view_only,
            coarsest,
        }
    }

    /// Returns the level `chunk_lod_for_view` wants for the chunk. See
    /// [`asked`].
    fn asked(&self, key: ChunkKey, previous: Option<LodLevel>) -> LodLevel {
        asked(&self.reaches, key, previous, self.config, self.reaching())
    }

    /// Whether a camera reaches a chunk, for which levels the chunk is asked
    /// at: the chunk is in the range of the camera, or in its protected
    /// radius.
    fn reaching(&self) -> impl Fn(&CameraReach, ChunkKey) -> bool + Copy + '_ {
        |camera, key| {
            camera.holds(key, Range::Keep)
                || camera.is_within(key, self.protected_distance_squared)
        }
    }

    /// Whether the chunk is the one wanted at its position.
    fn wants(&self, key: ChunkKey, previous: Option<LodLevel>) -> bool {
        if key.lod_level > self.coarsest {
            return false;
        }
        if key.lod_level > 0 && self.asked(key, previous) < key.lod_level {
            return false;
        }
        key.lod_level == self.coarsest || {
            let parent = key.parent();
            self.asked(parent, previous) < parent.lod_level
        }
    }

    /// Returns the key of the chunk wanted at a level-0 chunk position. See
    /// [`wanted_key`].
    fn wanted_key(&self, chunk_position: IVec3, previous: Option<LodLevel>) -> ChunkKey {
        wanted_key(
            &self.reaches,
            self.coarsest,
            chunk_position,
            previous,
            self.config,
            self.reaching(),
        )
    }

    /// The key of the chunk wanted at a level-0 chunk position, given what
    /// covers the position now.
    fn wanted_key_at(&self, chunk_position: IVec3) -> ChunkKey {
        if self.coarsest == 0 {
            return ChunkKey::new(chunk_position, 0);
        }
        let previous = self
            .lookup
            .covering(chunk_position)
            .map(|(key, _)| key.lod_level);
        self.wanted_key(chunk_position, previous)
    }

    // --- Fill hints ---------------------------------------------------------

    /// What the fill hint of a missing chunk says of it.
    ///
    /// Returns `None` when the world gives no hint, or when a voxel edit
    /// reaches the chunk, since the hint doesn't know about voxel edits. A hint
    /// of a solid voxel takes one lookup in the material table.
    fn hinted(&self, key: ChunkKey) -> Option<Hint> {
        let FillHint::Uniform(voxel) = self.generator.fill_hint(key) else {
            return None;
        };
        if self.lookup.edits_reach(key) {
            return None;
        }
        Some(match voxel {
            WorldVoxel::Solid(material) => {
                if self.materials.all_opaque()
                    || self.materials.get(material).seen == Seen::Opaque
                {
                    Hint::StandsIn(Occupancy::Opaque)
                } else {
                    Hint::Translucent
                }
            }
            _ => Hint::StandsIn(Occupancy::Open),
        })
    }

    /// Whether the fill hint of a missing chunk is used instead of spawning it.
    ///
    /// Such a chunk is never spawned, and covers its extent just as a published
    /// chunk would. This holds when the hint is of air or of an opaque voxel,
    /// and the chunk is outside the protected radius of every camera. Chunks
    /// inside the protected radius spawn whatever their fill hint. A chunk
    /// hinted translucent spawns too, and is waited for as a chunk with no
    /// hint is.
    fn hint_stands_for(&self, key: ChunkKey) -> bool {
        matches!(self.hinted(key), Some(Hint::StandsIn(_))) && !self.is_protected(key)
    }

    // --- Range and view -----------------------------------------------------

    /// Whether the chunk is in the `range` of a camera, as
    /// [`CameraReach::holds`] decides.
    fn in_range_of_any_camera(&self, key: ChunkKey, range: Range) -> bool {
        self.reaches.iter().any(|camera| camera.holds(key, range))
    }

    /// Whether the nearest point of the chunk is within the protected radius
    /// of a camera.
    fn is_protected(&self, key: ChunkKey) -> bool {
        self.reaches
            .iter()
            .any(|camera| camera.is_within(key, self.protected_distance_squared))
    }

    /// Whether no camera sees the chunk and it is outside every camera's
    /// protected radius.
    fn out_of_view_and_unprotected(&self, key: ChunkKey) -> bool {
        !self.is_protected(key)
            && !self
                .cameras
                .iter()
                .any(|camera| camera.sees_chunk(key, 0.0))
    }

    /// Why the policy wants no chunk at the key, if it wants none.
    ///
    /// The spawn stage takes no chunk this rejects, spawning rays count none as
    /// found, and the retire checks count its region as covered. One test for
    /// all three keeps them from drifting apart. A ray that counted a chunk the
    /// spawn stage then dropped would stop the extra rays of the frame, though
    /// the spawn budget went unfilled.
    ///
    /// A chunk is out of view when the view frustum of no camera meets its box,
    /// as [`CameraSnapshot::sees_chunk`] tests it. So a chunk that the edge of
    /// a view cuts through is in view, however little of it shows.
    ///
    /// It is kept out of line, because spawning rays call it from their walk.
    /// Inlined there, it slows every step of the walk, though it runs only at
    /// missing chunks.
    #[inline(never)]
    fn unwanted(&self, key: ChunkKey) -> Option<Unwanted> {
        if !self.in_range_of_any_camera(key, Range::Spawn) {
            Some(Unwanted::OutOfRange)
        } else if self.in_view_only && self.out_of_view_and_unprotected(key) {
            Some(Unwanted::OutOfView)
        } else {
            None
        }
    }

    /// Whether the policy wants no chunk at the key, as
    /// [`unwanted`](Self::unwanted) decides.
    fn unwanted_region(&self, key: ChunkKey) -> bool {
        self.unwanted(key).is_some()
    }

    // --- Retiring -----------------------------------------------------------

    /// Returns whether an existing chunk retires this frame.
    ///
    /// A chunk in range and in view waits for its replacements during a
    /// split or merge. Otherwise a hole would open where the chunk was.
    fn retires(&self, key: ChunkKey, replacements: &mut Replacements) -> bool {
        self.out_of_range_or_view(key)
            || (!self.wants(key, Some(key.lod_level)) && self.covered(key, replacements))
    }

    /// Returns whether range or view alone lets the chunk retire.
    fn out_of_range_or_view(&self, key: ChunkKey) -> bool {
        if !self.in_range_of_any_camera(key, Range::Keep) {
            return true;
        }
        self.config.chunk_despawn_strategy() == ChunkDespawnStrategy::FarAwayOrOutOfView
            && self.out_of_view_and_unprotected(key)
    }

    /// Returns whether a replacement covers the extent of `key`.
    ///
    /// A published chunk above `key` counts only if the policy wants it.
    /// Another chunk waiting for a replacement could retire in the same frame.
    /// A fill hint that stands for a missing chunk always covers its extent.
    /// Otherwise the finer chunks must cover the extent between them.
    fn covered(&self, key: ChunkKey, replacements: &mut Replacements) -> bool {
        for lod_level in key.lod_level + 1..=self.coarsest {
            let above = ChunkKey::containing_chunk(key.position, lod_level);
            let occupancy = self.lookup.occupancy(above);
            if occupancy == Occupancy::Missing && self.hint_stands_for(above) {
                return true;
            }
            if self.wants(above, Some(key.lod_level)) {
                return match occupancy {
                    Occupancy::Missing => self.skips_missing(above, replacements),
                    _ => occupancy.is_published() && !self.lookup.is_retiring(above),
                };
            }
        }
        key.lod_level > 0
            && key
                .children()
                .all(|child| self.covered_below(child, key.lod_level, replacements))
    }

    /// Returns whether `key` or finer chunks cover the part of `key` that
    /// the cameras still need. The chunk at level `retiring` covers it now.
    ///
    /// A spawned chunk must publish even when it has a fill hint. A Retiring
    /// chunk no longer counts because it will disappear next frame.
    fn covered_below(
        &self,
        key: ChunkKey,
        retiring: LodLevel,
        replacements: &mut Replacements,
    ) -> bool {
        let occupancy = self.lookup.occupancy(key);
        if occupancy.is_published() && !self.lookup.is_retiring(key) {
            return true;
        }
        if self.unwanted_region(key) {
            return true;
        }
        let missing = occupancy == Occupancy::Missing;
        if missing && self.hint_stands_for(key) {
            return true;
        }
        if key.lod_level == 0 || self.asked(key, Some(retiring)) >= key.lod_level {
            return missing && self.skips_missing(key, replacements);
        }
        // A single visibility check can skip an entire buried region.
        if missing
            && matches!(replacements, Replacements::Rays(_))
            && self.skips_missing(key, replacements)
        {
            return true;
        }
        key.children()
            .all(|child| self.covered_below(child, retiring, replacements))
    }

    /// Returns whether a missing replacement can be skipped.
    ///
    /// The flood fill stops at existing chunks. A change of view can put a
    /// missing replacement behind them. The next flood fill starts at that
    /// position too, subject to the usual level and spawn limits.
    ///
    /// With rays alone, a hidden chunk may never spawn. A ray that actually
    /// found a replacement takes precedence over the samples in [`Self::hidden`].
    fn skips_missing(&self, key: ChunkKey, replacements: &mut Replacements) -> bool {
        match replacements {
            Replacements::Flood(memory) => {
                memory.seeds.push(key.position);
                false
            }
            Replacements::Rays(spawning) => !spawning.contains(&key) && self.hidden(key),
        }
    }

    /// Returns whether no camera can reach the missing chunk with a spawning ray.
    ///
    /// The centre and corners sample the chunk. A narrow opening between
    /// samples can go unnoticed until a spawning ray finds it. Only rays
    /// that enter the chunk within the spawning distance count.
    fn hidden(&self, key: ChunkKey) -> bool {
        if self.is_protected(key) {
            return false;
        }
        // The corners lie one voxel inside the chunk to avoid shared faces.
        let min = key.world_position() + Vec3::ONE;
        let size = key.voxel_extent() as f32 - 2.0;
        self.cameras
            .iter()
            .zip(&self.reaches)
            .all(|(camera, reach)| {
                if reach.view_box.is_some() && !camera.sees_chunk(key, 0.0) {
                    return true;
                }
                std::iter::once(key.centre())
                    .chain((0..8).map(|corner| {
                        min + Vec3::new(
                            (corner & 1) as f32,
                            ((corner >> 1) & 1) as f32,
                            (corner >> 2) as f32,
                        ) * size
                    }))
                    .all(|point| {
                        !camera
                            .ray_towards(point)
                            .is_some_and(|ray| self.ray_reaches(reach, ray, key))
                    })
            })
    }

    /// Returns whether a ray can pass through this crossing.
    ///
    /// The chunk behind a missing one can have a different extent during a
    /// split or merge. Only the voxels at the level the ray crosses can block
    /// the ray inside that extent.
    fn lets_ray_through(
        &self,
        crossing: &Crossing,
        occupancy: Occupancy,
        origin: Vec3,
        direction: Vec3,
    ) -> bool {
        occupancy.lets_through(crossing.entry, crossing.exit)
            && !(self.config.occlude_spawning_rays()
                && matches!(crossing.occupancy, Occupancy::Mixed(_))
                && self.lookup.blocks_ray(crossing.key, origin, direction))
    }

    /// Returns whether the clipped spawning ray enters `target` before a
    /// published chunk or a fill hint blocks it.
    ///
    /// An unpublished chunk only pauses spawning. It may let the ray through
    /// once it publishes.
    fn ray_reaches(&self, reach: &CameraReach, ray: Ray3d, target: ChunkKey) -> bool {
        let Some((origin, length)) = reach.clip_ray(ray) else {
            return false;
        };
        let direction = *ray.direction;
        let mut reached = false;
        self.walk(origin, direction, length, |crossing| {
            if ChunkKey::containing_chunk(crossing.chunk_position, target.lod_level)
                == target
            {
                reached = true;
                return false;
            }
            let occupancy = match crossing.occupancy {
                Occupancy::Missing => self
                    .hinted(crossing.key)
                    .map_or(crossing.behind, Hint::occupancy),
                occupancy => occupancy,
            };
            self.lets_ray_through(crossing, occupancy, origin, direction)
        });
        reached
    }

    // --- Spawning -----------------------------------------------------------

    /// The settings and cameras of this plan, as the flood memory compares
    /// them from plan to plan.
    fn flood_inputs(&self) -> (FloodSettings, Vec<FloodCamera>) {
        let settings = FloodSettings {
            spawning_distance: self.config.spawning_distance() as i32,
            protected_distance_squared: self.protected_distance_squared,
            in_view_only: self.in_view_only,
            coarsest: self.coarsest,
        };
        let cameras = self
            .cameras
            .iter()
            .map(|camera| FloodCamera {
                position: camera.position,
                view: (self.in_view_only
                    || matches!(
                        camera.view.projection,
                        ViewProjection::Orthographic { .. }
                    ))
                .then_some((
                    camera.world_from_view,
                    camera.clip_from_view,
                    camera.viewport_size,
                )),
            })
            .collect();
        (settings, cameras)
    }

    fn chunks_to_spawn(
        &self,
        wanted: usize,
        points: &mut RayPoints,
        memory: &mut FloodMemory,
        rng: &mut impl Rng,
    ) -> Vec<ChunkKey> {
        let config = self.config;
        let cameras = self.cameras;
        let spawn_strategy = config.chunk_spawn_strategy();
        let flood = spawn_strategy == ChunkSpawnStrategy::Close;
        let (settings, flood_cameras) = self.flood_inputs();
        memory.start(flood, settings, flood_cameras);
        let camera_positions: Vec<CameraPosition> =
            cameras.iter().map(CameraPosition::from).collect();

        let mut spawn = Vec::new();
        let mut visited = HashSet::new();
        // Every chunk queued so far, so a ray can tell whether it found a chunk
        // that nothing else had queued.
        let mut queued = HashSet::new();
        let mut chunks_deque =
            VecDeque::with_capacity(config.spawning_rays() * RAY_LOOKAHEAD);

        // The cube of chunks within the protected radius of each camera is
        // queued first, nearest chunks first, so they spawn before any other.
        let protected_distance = config.min_despawn_distance() as i32;
        let mut protected_offsets = Vec::new();
        for x in -protected_distance..=protected_distance {
            for y in -protected_distance..=protected_distance {
                for z in -protected_distance..=protected_distance {
                    protected_offsets.push(IVec3::new(x, y, z));
                }
            }
        }
        protected_offsets.sort_by_key(|offset| offset.length_squared());
        for offset in protected_offsets {
            for camera in cameras {
                let key = self.wanted_key_at(camera.chunk_position + offset);
                if queued.insert(key) {
                    chunks_deque.push_back(key);
                }
            }
        }

        // Each frame, `spawning_rays` rays are cast through the viewports, each
        // through a camera picked at random and the next of its `points`. While
        // the chunk lifecycle could start more chunks than the rays have found,
        // extra rays are cast, up to `MAX_RAYS_PER_SPAWNING_RAY` times as many,
        // until `spawning_rays` rays in a row find nothing. A ray that stops at
        // an unpublished chunk finds nothing, so once every ray does, the chunks
        // found so far must publish before more can be found.
        //
        // Missing chunks tend to lie in patches of the view, such as the sky
        // above a distant hill, so every other extra ray is cast at random near
        // a point where an earlier ray found chunks this frame. The other extra
        // rays take the next of `points`, as the first rays do.
        let base_rays = config.spawning_rays();
        let max_rays = base_rays.saturating_mul(MAX_RAYS_PER_SPAWNING_RAY);
        let m = config.spawning_ray_margin();
        let mut rays = 0;
        let mut found = 0;
        let mut misses = 0;
        let mut hits: Vec<(usize, Vec2)> = Vec::new();
        while rays < base_rays
            || (found < wanted && misses < base_rays && rays < max_rays)
        {
            rays += 1;
            let (camera_index, point) =
                if rays > base_rays && !hits.is_empty() && rng.random() {
                    let (camera_index, hit) = hits[rng.random_range(0..hits.len())];
                    let jitter = Vec2::new(
                        rng.random_range(-1.0..=1.0),
                        rng.random_range(-1.0..=1.0),
                    ) * cameras[camera_index].viewport_size.as_vec2()
                        * RAY_JITTER;
                    (camera_index, hit + jitter)
                } else {
                    let camera_index = rng.random_range(0..cameras.len());
                    let area = (cameras[camera_index].viewport_size + m * 2).as_vec2();
                    let point = points.next(camera_index) * area - m as f32;
                    (camera_index, point)
                };

            let found_by_ray = self.queue_chunks_intersecting_ray_from_point(
                camera_index,
                point,
                &mut chunks_deque,
                &mut queued,
            );
            if found_by_ray == 0 {
                misses += 1;
            } else {
                misses = 0;
                found += found_by_ray;
                hits.push((camera_index, point));
            }
        }

        // The flood fill also starts where its memory says: around voxel edits,
        // where the spawn cap stopped it last time, and at the stale crossed
        // chunks it crosses again. The seeds queue after the chunks queued so
        // far, and before the neighbours queued from here on. A seed looks up
        // the chunk wanted at it only once the flood fill takes it, since the
        // spawn cap can stop the flood fill before any seed.
        let first_seed = chunks_deque.len();
        let mut seeds = if flood {
            VecDeque::from(
                memory.take_seeds(RECROSSED_PER_PLAN, |key| self.unwanted_region(key)),
            )
        } else {
            VecDeque::new()
        };

        // Then, when we have a queue of chunks, we can set them up for spawning.
        // `taken` counts the chunks taken from the queue and the seeds, which
        // are also the first chunks queued. Each chunk whose neighbours this
        // plan queues is kept with whether a fill hint stands for it, and with
        // how many chunks had been queued once its neighbours were.
        let mut taken = 0;
        let mut spread = Vec::new();
        let mut capped = false;
        loop {
            let seed = if taken >= first_seed {
                seeds.front().copied()
            } else {
                None
            };
            if seed.is_none() && chunks_deque.is_empty() {
                break;
            }
            if spawn.len() >= config.max_spawn_per_frame() {
                capped = true;
                break;
            }
            taken += 1;
            let key = match seed {
                Some(position) => {
                    seeds.pop_front();
                    self.wanted_key_at(position)
                }
                None => chunks_deque.pop_front().expect("a chunk is queued"),
            };
            if !visited.insert(key) {
                continue;
            }

            if self.unwanted_region(key) {
                continue;
            }

            if self.lookup.occupancy(key) != Occupancy::Missing {
                continue;
            }
            let hinted = self.hint_stands_for(key);
            if !hinted {
                spawn.push((
                    StartOrder::of(key, &camera_positions, config.min_despawn_distance()),
                    key,
                ));
            }

            if !flood {
                continue;
            }
            // The flood fill continues past chunks whose fill hint is used
            // instead of spawning them, but only past those it hasn't crossed
            // before.
            if hinted && !memory.cross(key) {
                continue;
            }

            // If we get here, we queue the neighbors, at whatever level is
            // wanted where they are.
            let extent = key.extent();
            for x in -1..=1 {
                for y in -1..=1 {
                    for z in -1..=1 {
                        let offset = IVec3::new(x, y, z);
                        if offset == IVec3::ZERO {
                            continue;
                        }
                        chunks_deque.push_back(
                            self.wanted_key_at(key.position + offset * extent),
                        );
                    }
                }
            }
            spread.push((key, hinted, taken + chunks_deque.len() + seeds.len()));
        }

        // Where the spawn cap stopped the flood fill, the chunks still queued
        // were never taken. The next flood fill starts from the seeds this one
        // didn't take, and again at each chunk whose neighbours weren't all
        // taken:
        //
        // - A crossed chunk is forgotten, and the next flood fill starts from
        //   it.
        // - A spawned chunk would stop the next flood fill, so that flood fill
        //   starts from the neighbours of the chunk instead.
        if capped {
            for (key, hinted, queued) in spread {
                if queued > taken {
                    if hinted {
                        memory.uncross(key);
                    } else {
                        memory.seed_around(key);
                    }
                }
            }
            memory.seeds.extend(seeds);
        }

        // In start order, which is the order the chunks spawn in.
        spawn.sort_by_key(|&(order, _)| order);
        spawn.into_iter().map(|(_, key)| key).collect()
    }

    /// Shoots a ray from the given point and queues yet unpublished chunks.
    /// Returns how many were added to the queue.
    ///
    /// The ray is first clipped to where the camera spawns chunks, as
    /// [`CameraReach::clip_ray`] does, so it marches only there, wherever the
    /// near plane lies.
    ///
    /// The ray visits every chunk it crosses, through [`walk`](Self::walk).
    /// Far from the camera, where `chunk_lod` asks for large chunks, the chunks
    /// it crosses are large too, so the ray crosses open air in a few steps.
    ///
    /// The ray passes through chunks of air and translucent voxels, such as
    /// glass, leaves and water. It stops at a chunk that is opaque throughout,
    /// because nothing behind it can be seen. It also stops at a chunk that is
    /// spawned but not yet published, because what lies behind it is unknown
    /// until it has generated. As a result, chunks spawn from the camera
    /// outwards as the chunks in front of them publish, and chunks hidden
    /// behind opaque ones are rarely spawned.
    ///
    /// In a chunk that is opaque in places, the ray goes on only when the air
    /// and translucent voxels of the chunk join the face the ray leaves by to
    /// the face it came in by, as [`Occupancy::lets_through`] decides. The ray
    /// sees out of the chunk only along such voxels, so it can't see out by any
    /// other face. That check lets a ray out of its starting chunk by any
    /// face. With `occlude_spawning_rays`, the ray must also have a straight
    /// path through the chunk's voxels, including in its starting chunk.
    ///
    /// When the ray reaches a chunk that has not been spawned yet, it queues it
    /// and continues. It queues at most `RAY_LOOKAHEAD` such chunks, then stops.
    /// It queues only chunks the spawn stage takes, as
    /// [`unwanted`](Self::unwanted) decides:
    ///
    /// - At a chunk beyond the spawning distance past the camera, the ray stops
    ///   when there is one camera. Before the ray passes its camera, or with
    ///   more cameras, a chunk further along can be in range, so the ray goes
    ///   on as past a queued chunk, but queues and counts nothing.
    /// - At a chunk out of view, where only chunks in view spawn, the ray goes
    ///   on in the same way.
    ///
    /// A chunk with a fill hint of air or of an opaque voxel is never queued.
    /// The ray passes through a chunk hinted air and stops at a chunk hinted
    /// opaque, just as if the chunk existed. A world that hints the air above
    /// its terrain therefore lets the ray reach the terrain in one go.
    ///
    /// A chunk hinted to be one translucent material throughout must still
    /// spawn, since it has faces to draw. The ray queues it without counting it
    /// against `RAY_LOOKAHEAD`, and passes through it as through air, whether
    /// it is missing or spawned but not yet published. So the floor of a deep
    /// hinted lake is reached in one go too.
    fn queue_chunks_intersecting_ray_from_point(
        &self,
        camera_index: usize,
        point: Vec2,
        queue: &mut VecDeque<ChunkKey>,
        queued: &mut HashSet<ChunkKey>,
    ) -> usize {
        let camera = &self.cameras[camera_index];
        let Some(ray) = camera.viewport_ray(point) else {
            return 0;
        };
        let Some((origin, length)) = self.reaches[camera_index].clip_ray(ray) else {
            return 0;
        };
        let direction = *ray.direction;
        let mut found = 0;
        let mut lookahead = RAY_LOOKAHEAD;
        self.walk(origin, direction, length, |crossing| {
            let mut occupancy = crossing.occupancy;
            if occupancy == Occupancy::Missing {
                let hint = self.hinted(crossing.key);
                if let Some(Hint::StandsIn(hinted)) = hint {
                    occupancy = hinted;
                } else {
                    match self.unwanted(crossing.key) {
                        // Past the camera, the chunks further along lie further
                        // out still from it. With one camera, none of them is
                        // in range.
                        Some(Unwanted::OutOfRange)
                            if self.cameras.len() == 1
                                && passed(
                                    crossing.chunk_position,
                                    camera.position,
                                    direction,
                                ) =>
                        {
                            return false
                        }
                        // Before the ray passes its camera, as a ray that
                        // starts behind it does, the chunks further along come
                        // nearer. With more cameras, a chunk further along can
                        // be in range of another one. Either way the ray goes
                        // on.
                        Some(Unwanted::OutOfRange) => {}
                        // A ray in view crosses only chunks the view test
                        // sees. A ray through the spawning ray margin, outside
                        // the view, can cross a chunk out of view. The chunks
                        // further along that ray can still be in view.
                        Some(Unwanted::OutOfView) => {}
                        None => {
                            if queued.insert(crossing.key) {
                                queue.push_back(crossing.key);
                                found += 1;
                            }
                        }
                    }
                    if hint == Some(Hint::Translucent) {
                        // The ray sees through the chunk, so it goes on as
                        // through air, with its lookahead whole.
                        occupancy = Occupancy::Open;
                    } else {
                        // What lies behind a missing chunk is unknown, queued
                        // or not, so the ray goes only so far past known ones.
                        lookahead -= 1;
                        if lookahead == 0 {
                            return false;
                        }
                        occupancy = crossing.behind;
                    }
                }
            }
            // Only a world with translucent materials reads the hint of an
            // unpublished chunk, so a world without them walks as it would
            // with no such hints.
            if occupancy == Occupancy::Unpublished
                && !self.materials.all_opaque()
                && self.hinted(crossing.key) == Some(Hint::Translucent)
            {
                occupancy = Occupancy::Open;
            }
            match occupancy {
                Occupancy::Missing | Occupancy::Open => true,
                // Past a chunk with opaque voxels, the next one is likely opaque.
                Occupancy::Mixed(_) => {
                    lookahead = lookahead.min(1);
                    self.lets_ray_through(crossing, occupancy, origin, direction)
                }
                Occupancy::Opaque | Occupancy::Unpublished => false,
            }
        });
        found
    }

    /// Walks a ray from `origin` along `direction` through every chunk it
    /// crosses, for `length` voxels. Calls `visit` with each chunk in turn, and
    /// stops early when `visit` returns false.
    ///
    /// Each chunk is the one wanted where the ray enters it, as
    /// [`chunk_along_ray`](Self::chunk_along_ray) finds it. The next chunk is
    /// found across the face the ray leaves by, in integer chunk positions.
    /// Stepping along the ray a chunk length at a time instead skips the
    /// chunks whose corners the ray clips. Finding the next chunk from a point
    /// a little past the face can, far from the origin, round back into the
    /// chunk the ray leaves.
    fn walk(
        &self,
        origin: Vec3,
        direction: Vec3,
        length: f32,
        visit: impl FnMut(&Crossing) -> bool,
    ) {
        // A segment crosses at most `length / CHUNK_SIZE` faces along each
        // axis, plus one, so this ends the walk however rounding goes.
        let max_steps = 3 * (length / CHUNK_SIZE_F).ceil() as usize + 4;
        let ray = WalkedRay::new(origin, direction);
        if self.coarsest == 0 {
            self.walk_level_0(&ray, length, max_steps, visit);
        } else {
            self.walk_levels(&ray, length, max_steps, visit);
        }
    }

    /// Walks `ray` as [`walk`](Self::walk) does, while only level 0 is
    /// planned.
    ///
    /// Every chunk the ray crosses is then a level-0 chunk, so the ray enters
    /// each chunk after the first by the face opposite the one it left the
    /// last by. Spawning rays take this walk every frame in a world without
    /// LOD levels, so it carries nothing that only chunks of other levels
    /// need.
    fn walk_level_0(
        &self,
        ray: &WalkedRay,
        length: f32,
        max_steps: usize,
        mut visit: impl FnMut(&Crossing) -> bool,
    ) {
        let mut chunk_position = chunk_containing(ray.origin.floor().as_ivec3());
        // How far along the ray it crosses the next face of the chunk on each
        // axis.
        let mut next_faces = ray.next_faces(chunk_position);
        let mut entry = None;
        for _ in 0..max_steps {
            let key = ChunkKey::new(chunk_position, 0);
            let (t_exit, exit) = ray.nearest(next_faces);
            let crossing = Crossing {
                chunk_position,
                key,
                occupancy: self.lookup.occupancy(key),
                behind: Occupancy::Open,
                entry,
                exit,
            };
            if !visit(&crossing) || t_exit >= length {
                return;
            }
            let along = axis_mask(exit.axis());
            chunk_position += IVec3::from(along) * ray.step;
            next_faces = Vec3::select(along, next_faces + ray.face_spacing, next_faces);
            entry = Some(exit.opposite());
        }
    }

    /// Walks `ray` as [`walk`](Self::walk) does, while chunks of more than one
    /// level are planned.
    fn walk_levels(
        &self,
        ray: &WalkedRay,
        length: f32,
        max_steps: usize,
        mut visit: impl FnMut(&Crossing) -> bool,
    ) {
        let (origin, direction) = (ray.origin, ray.direction);
        let mut chunk_position = chunk_containing(origin.floor().as_ivec3());
        // How far along the ray it crosses the next face of a level-0 chunk on
        // each axis, from the level-0 chunk at `chunk_position`.
        let mut next_faces = ray.next_faces(chunk_position);
        // The face the ray crossed into `chunk_position` by, and where that
        // face lies along its axis, in voxels.
        let mut crossed: Option<(Face, i32)> = None;
        for _ in 0..max_steps {
            let (key, occupancy, behind) = self.chunk_along_ray(chunk_position);
            let min = key.min_voxel();
            let extent = key.voxel_extent();
            // While a split or merge is under way, the chunk wanted here can
            // reach back past the face the ray crossed. The ray is then already
            // inside the chunk, and enters by none of its faces.
            let entry = crossed.and_then(|(face, plane)| {
                let side =
                    component(min, face.axis()) + extent * i32::from(face.is_high());
                (side == plane).then_some(face)
            });
            let fine = key.lod_level == 0;
            let (t_exit, exit) = if fine {
                ray.nearest(next_faces)
            } else {
                ray.nearest(ray.faces(min + IVec3::from(ray.high) * extent))
            };
            let crossing = Crossing {
                chunk_position,
                key,
                occupancy,
                behind,
                entry,
                exit,
            };
            if !visit(&crossing) || t_exit >= length {
                return;
            }

            let along = axis_mask(exit.axis());
            let plane = component(min, exit.axis()) + extent * i32::from(exit.is_high());
            crossed = Some((exit.opposite(), plane));
            if fine {
                // The next level-0 chunk along the exit axis, whose far face
                // on that axis lies one chunk further along the ray.
                chunk_position += IVec3::from(along) * ray.step;
                next_faces =
                    Vec3::select(along, next_faces + ray.face_spacing, next_faces);
            } else {
                // The next chunk lies across the exit face, level with the
                // point where the ray leaves.
                let leaving = origin + direction * t_exit;
                let level = chunk_containing(leaving.floor().as_ivec3())
                    .clamp(key.position, key.position + (key.extent() - 1));
                let across = IVec3::select(
                    ray.high,
                    key.position + key.extent(),
                    key.position - 1,
                );
                chunk_position = level + IVec3::from(along) * (across - level);
                next_faces = ray.next_faces(chunk_position);
            }
        }
    }

    /// What a ray finds at the level-0 chunk at `chunk_pos`.
    ///
    /// Returns the key of the chunk wanted there, its occupancy, and the
    /// occupancy of the chunk covering the position now, if any. While the
    /// wanted chunk is missing, the last one decides whether the ray goes on.
    fn chunk_along_ray(&self, chunk_pos: IVec3) -> (ChunkKey, Occupancy, Occupancy) {
        let covering = self.lookup.covering(chunk_pos);
        let key = self.wanted_key(chunk_pos, covering.map(|(key, _)| key.lod_level));
        let occupancy = match covering {
            Some((covering, occupancy)) if covering == key => occupancy,
            // Wanted coarser than the finest chunk here: it may exist.
            Some((covering, _)) if key.lod_level > covering.lod_level => {
                self.lookup.occupancy(key)
            }
            _ => Occupancy::Missing,
        };
        // The covering chunk has another extent than the wanted one, so its
        // faces aren't the faces the ray crosses, and the ray passes it by any.
        let behind = covering.map_or(Occupancy::Open, |(_, occupancy)| {
            occupancy.joining_every_face()
        });
        (key, occupancy, behind)
    }
}

// --- LOD levels -------------------------------------------------------------
//
// The LOD level at a position is chosen from the top down. Starting from the
// coarsest chunk containing the position, a chunk is split while `chunk_lod`
// wants a finer level for it than it has.
//
// `chunk_lod` never wants finer detail farther away. So the chunk wanted at a
// position is the coarsest one, up to the coarsest level planned, for which
// `chunk_lod` wants its own level or coarser. That holds for a chunk but not
// for its parent exactly when the chunk is the wanted one.
//
// These functions go by the reaches of the cameras alone, so the planner and
// the streaming reach share them.

/// The `chunk_lod_for_view` of a config, behind a trait object so that
/// [`StreamingReach`] needn't name the config type.
pub(crate) trait LodChooser: Send + Sync + 'static {
    /// Calls `chunk_lod_for_view`.
    fn lod_of(
        &self,
        chunk_position: IVec3,
        previous: Option<LodLevel>,
        view: &CameraView,
    ) -> LodLevel;
}

impl<C: VoxelWorldConfig> LodChooser for C {
    fn lod_of(
        &self,
        chunk_position: IVec3,
        previous: Option<LodLevel>,
        view: &CameraView,
    ) -> LodLevel {
        self.chunk_lod_for_view(chunk_position, previous, view)
    }
}

/// Returns the coarsest LOD level the policy plans, which is the level
/// `chunk_lod_for_view` wants at the edge of the streaming reach of each
/// camera, along the six axes from the camera.
fn coarsest_planned(
    cameras: &[CameraReach],
    lod: &(impl LodChooser + ?Sized),
) -> LodLevel {
    let mut coarsest = 0;
    for camera in cameras {
        let radius = camera.reach_radius();
        for axis in [
            IVec3::X,
            IVec3::Y,
            IVec3::Z,
            IVec3::NEG_X,
            IVec3::NEG_Y,
            IVec3::NEG_Z,
        ] {
            let far_chunk = camera.chunk_position + axis * radius;
            coarsest = coarsest.max(lod.lod_of(far_chunk, None, &camera.view));
        }
    }
    coarsest.min(MAX_LOD_LEVEL)
}

/// Returns the level `chunk_lod_for_view` wants for the chunk: the finest any
/// camera that `reaching` says reaches the chunk wants, or, when none does,
/// the level the nearest camera wants.
///
/// Each camera is asked about whichever level-0 chunk of the chunk lies nearest
/// it. `previous` is the level of the chunk covering that position now, passed
/// on as the `previous_lod`. Under a `chunk_lod` that goes by distance alone,
/// the finest level is that of the nearest camera, so perspective cameras get
/// the levels they got when only the nearest camera was asked.
///
/// The cost is a call for each camera reaching the chunk. Panics when there
/// are no cameras.
fn asked(
    cameras: &[CameraReach],
    key: ChunkKey,
    previous: Option<LodLevel>,
    lod: &(impl LodChooser + ?Sized),
    reaching: impl Fn(&CameraReach, ChunkKey) -> bool,
) -> LodLevel {
    let ask = |camera: &CameraReach| {
        lod.lod_of(
            nearest_chunk(key, camera.chunk_position),
            previous,
            &camera.view,
        )
    };
    cameras
        .iter()
        .filter(|camera| reaching(camera, key))
        .map(ask)
        .min()
        .unwrap_or_else(|| {
            let nearest = cameras
                .iter()
                .min_by_key(|camera| camera.chunks_squared_to(key))
                .expect("the policy plans with at least one camera");
            ask(nearest)
        })
}

/// Returns the key of the chunk wanted at a level-0 chunk position, at
/// `coarsest` or finer. `previous` is the level of the chunk covering the
/// position now. See [`asked`] for `reaching`.
fn wanted_key(
    cameras: &[CameraReach],
    coarsest: LodLevel,
    chunk_position: IVec3,
    previous: Option<LodLevel>,
    lod: &(impl LodChooser + ?Sized),
    reaching: impl Fn(&CameraReach, ChunkKey) -> bool + Copy,
) -> ChunkKey {
    let mut lod_level = 0;
    while lod_level < coarsest {
        let above = ChunkKey::containing_chunk(chunk_position, lod_level + 1);
        if asked(cameras, above, previous, lod, reaching) < above.lod_level {
            break;
        }
        lod_level += 1;
    }
    ChunkKey::containing_chunk(chunk_position, lod_level)
}

/// Where the spawning rays of each camera go through its viewport, carried
/// from one plan to the next.
///
/// The points of a camera follow the R2 sequence over its viewport and the
/// margin around it. Each point of the sequence lands in about the largest
/// gap that the points before it left. So the rays of one frame cover the
/// view evenly, and each frame fills the gaps the frames before it left.
/// Random points leave some gaps open for many frames, and with them the
/// chunks that no ray finds.
///
/// Each camera has a sequence of its own, so that its rays spread evenly
/// whichever cameras the other rays pick. The sequences follow the order of
/// the cameras the plan gets. A camera added or taken away moves the others
/// onto other sequences, which only starts their spread afresh.
#[derive(Default)]
pub(crate) struct RayPoints {
    /// The index of the next point of each camera.
    next: Vec<u64>,
}

impl RayPoints {
    /// The next point of the camera at `camera_index`, in the unit square.
    fn next(&mut self, camera_index: usize) -> Vec2 {
        if self.next.len() <= camera_index {
            self.next.resize(camera_index + 1, 0);
        }
        let index = self.next[camera_index];
        self.next[camera_index] += 1;
        r2_point(index)
    }
}

/// The plastic ratio, the real root of `x³ = x + 1`, which spaces the points of
/// the R2 sequence.
const PLASTIC_RATIO: f64 = 1.324_717_957_244_746;

/// Point `index` of the R2 sequence, in the unit square.
///
/// Point `i` is `(frac(0.5 + i / g), frac(0.5 + i / g²))`, where `g` is
/// `PLASTIC_RATIO`. Points 0, 1 and 2 are about (0.5, 0.5), (0.25, 0.07) and
/// (0.01, 0.64).
///
/// The index grows by the rays of every frame. In `f32`, `i / g` keeps too few
/// bits below the point within minutes of play. The points then fall on a
/// coarse grid. In `f64` they stay apart for years.
fn r2_point(index: u64) -> Vec2 {
    let i = index as f64;
    Vec2::new(
        (0.5 + i / PLASTIC_RATIO).fract() as f32,
        (0.5 + i / (PLASTIC_RATIO * PLASTIC_RATIO)).fract() as f32,
    )
}

/// How many stale crossed chunks one plan crosses again: see [`FloodMemory`].
///
/// Crossing a chunk again costs what the flood fill spent on the chunk when it
/// first crossed it, which is a `chunk_lod` call and a chunk lookup for each of
/// its 26 neighbours. So this bounds what a moving camera costs the flood fill
/// each frame. The flood fill crosses every stale chunk in range again within
/// as many plans as those chunks number, divided by this.
const RECROSSED_PER_PLAN: usize = 512;

/// What the flood fill of `Close` spawning keeps from one plan to the next.
///
/// The flood fill crosses the missing chunks that a fill hint stands for, so as
/// to reach the chunks past them, but never spawns them. Those chunks stay
/// missing, so a flood fill that started afresh each plan would cross every
/// one of them within the spawning distance, every frame. Instead the memory
/// keeps the hinted chunks the flood fill has crossed, and the flood fill stops
/// at them, since it took the chunks around them when it crossed them. Its cost
/// then grows with what changed, not with the chunks a fill hint stands for.
///
/// What the flood fill found around a crossed chunk holds until one of these
/// changes it:
///
/// - A camera moves, or its view changes when the view decides the range
///   or which chunks spawn. Which chunks are in range or in view, and at
///   which level, can then change anywhere, so
///   every crossed chunk turns stale. Each plan crosses the oldest stale ones
///   again, `RECROSSED_PER_PLAN` of them, so the cost of a moving camera is
///   bounded. Until then the flood fill still stops at a stale chunk. The
///   spawning rays find the chunks in view in the meantime. A stale chunk now
///   out of range is forgotten as the plans reach it, without counting
///   against `RECROSSED_PER_PLAN`.
/// - A voxel edit decides whether the fill hint of a chunk it reaches stands,
///   so the next flood fill starts from the chunks around each edited chunk.
/// - The spawn cap stops the flood fill before it takes the chunks around one
///   it crossed. That chunk is forgotten, and the next flood fill starts there.
/// - The configuration or the materials of the world change, or the game asks
///   every chunk to regenerate. Each can change any fill hint, so the world
///   then calls [`forget`](Self::forget).
///
/// A chunk that spawns or despawns changes nothing the flood fill found. A
/// spawned chunk only stops the flood fill. The policy retires a chunk only
/// beyond the spawning distance, or once the chunks wanted in its place cover
/// it, and which chunks are wanted changes with the cameras.
#[derive(Default)]
pub(crate) struct FloodMemory {
    /// What the last plan decided its range, view and levels from. A change
    /// clears the memory.
    settings: Option<FloodSettings>,
    /// The cameras of the last plan. A change makes every crossed chunk stale.
    cameras: Vec<FloodCamera>,
    /// How many times `cameras` changed. A crossed chunk is stale when it was
    /// last crossed in an earlier era than this one.
    era: u64,
    /// Each hinted chunk the flood fill has crossed, with the era in which it
    /// last crossed the chunk.
    crossed: HashMap<ChunkKey, u64>,
    /// The chunks of `crossed` in the order they were crossed, oldest first,
    /// each with the era it was crossed in. An entry whose era no longer
    /// matches `crossed` is left over from a chunk forgotten since, and is
    /// dropped when it comes up.
    order: VecDeque<(ChunkKey, u64)>,
    /// The level-0 chunk positions the next flood fill starts from, beside the
    /// protected radius and the spawning rays.
    seeds: Vec<IVec3>,
}

/// The settings of a plan that decide which chunks the flood fill crosses.
#[derive(Clone, Copy, PartialEq)]
struct FloodSettings {
    spawning_distance: i32,
    protected_distance_squared: i32,
    in_view_only: bool,
    coarsest: LodLevel,
}

/// What the flood fill depends on of one camera: its position, and its view
/// when only chunks in view spawn or its orthographic view decides the range.
#[derive(Clone, Copy, PartialEq)]
struct FloodCamera {
    position: Vec3,
    view: Option<(Affine3A, Mat4, UVec2)>,
}

impl FloodMemory {
    /// Starts the next flood fill at every crossed chunk too. Its hint may
    /// have changed, and chunks spawned since can block the way back to it.
    pub fn forget(&mut self) {
        let mut previous = std::mem::take(self);
        self.seeds = previous.seeds;
        self.seeds.reserve(previous.crossed.len());
        // Take each key once, in crossing order, even if an earlier crossing
        // of the same key is still in the queue.
        for (key, era) in previous.order {
            if previous.crossed.get(&key) == Some(&era) {
                previous.crossed.remove(&key);
                self.seeds.push(key.position);
            }
        }
    }

    /// Has the next flood fill start from the level-0 chunks around each of
    /// `edited`, whose voxel edits changed.
    ///
    /// The edits of a level-0 chunk reach the chunks that contain it, and the
    /// chunks beside it whose padding samples it. So the flood fill starts
    /// from the 27 level-0 chunks around it, and takes the chunks wanted at
    /// each of those.
    pub fn note_edited(&mut self, edited: impl IntoIterator<Item = IVec3>) {
        for chunk in edited {
            for x in -1..=1 {
                for y in -1..=1 {
                    for z in -1..=1 {
                        self.seeds.push(chunk + IVec3::new(x, y, z));
                    }
                }
            }
        }
    }

    /// Readies the memory for a plan with `settings` and `cameras`. Without a
    /// flood fill, as with `CloseAndInView` spawning, it keeps nothing.
    fn start(&mut self, flood: bool, settings: FloodSettings, cameras: Vec<FloodCamera>) {
        if !flood {
            *self = Self::default();
            return;
        }
        if self.settings != Some(settings) {
            self.forget();
            self.settings = Some(settings);
        } else if self.cameras != cameras {
            self.era += 1;
        }
        self.cameras = cameras;
    }

    /// Records that the flood fill crosses the hinted chunk at `key`. Returns
    /// false when it crossed the chunk before, stale or not, so that the flood
    /// fill stops there.
    fn cross(&mut self, key: ChunkKey) -> bool {
        match self.crossed.entry(key) {
            Entry::Occupied(_) => false,
            Entry::Vacant(entry) => {
                entry.insert(self.era);
                self.order.push_back((key, self.era));
                true
            }
        }
    }

    /// Forgets the crossed chunk at `key`, and has the next flood fill start
    /// from it.
    fn uncross(&mut self, key: ChunkKey) {
        self.crossed.remove(&key);
        self.seeds.push(key.position);
    }

    /// Has the next flood fill start from the chunks around the chunk at
    /// `key`, which this plan spawns before the flood fill took all of its
    /// neighbours. The chunk then exists, and would stop a flood fill that
    /// started from it.
    fn seed_around(&mut self, key: ChunkKey) {
        let extent = key.extent();
        for x in -1..=1 {
            for y in -1..=1 {
                for z in -1..=1 {
                    let offset = IVec3::new(x, y, z);
                    if offset != IVec3::ZERO {
                        self.seeds.push(key.position + offset * extent);
                    }
                }
            }
        }
    }

    /// Takes the positions this flood fill starts from: the seeds left by the
    /// last plan, and those of up to `stale` stale crossed chunks, oldest
    /// first, which it forgets so as to cross them again. Each position comes
    /// once.
    ///
    /// The seeds left by the last plan count against `stale`. Under the spawn
    /// cap a plan may take none of its seeds, and the next plan gets them
    /// back. Without the count, each such plan would add `stale` more seeds.
    ///
    /// What `unwanted` rejects, such as the chunks a moving camera left out of
    /// range, is dropped, since the flood fill would skip it anyway:
    ///
    /// - A seed goes when `unwanted` rejects the chunk at the coarsest level
    ///   that holds it. Every chunk wanted at the seed lies inside that chunk,
    ///   so `unwanted` rejects each of them too. Kept, such seeds would pile
    ///   up for as long as the spawn cap holds.
    /// - A stale chunk is forgotten on the way without a seed, and doesn't
    ///   count against `stale`. Counted, those chunks would hold back the
    ///   stale chunks still in range, and on a fast flight the memory would
    ///   grow without bound.
    fn take_seeds(
        &mut self,
        stale: usize,
        unwanted: impl Fn(ChunkKey) -> bool,
    ) -> Vec<IVec3> {
        let coarsest = self.settings.map_or(0, |settings| settings.coarsest);
        let mut seeds = std::mem::take(&mut self.seeds);
        let mut seen = HashSet::new();
        seeds.retain(|&position| {
            seen.insert(position)
                && !unwanted(ChunkKey::containing_chunk(position, coarsest))
        });
        let mut left = stale.saturating_sub(seeds.len());
        while let Some(&(key, era)) = self.order.front() {
            if self.crossed.get(&key) == Some(&era) {
                // The order runs from older eras to newer ones, so every
                // chunk from here on is as fresh as this one.
                if era == self.era {
                    break;
                }
                if !unwanted(key) {
                    if left == 0 {
                        break;
                    }
                    if seen.insert(key.position) {
                        seeds.push(key.position);
                    }
                    left -= 1;
                }
                self.crossed.remove(&key);
            }
            self.order.pop_front();
        }
        seeds
    }
}

/// Why the policy wants no chunk at a key, as [`Planner::unwanted`] finds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Unwanted {
    /// The chunk is beyond the spawning distance of every camera.
    OutOfRange,
    /// The chunk is out of view of every camera and outside the protected
    /// radius of each, while only chunks in view spawn.
    OutOfView,
}

/// One chunk a ray crosses, as [`Planner::walk`] visits it.
struct Crossing {
    /// The level-0 chunk where the ray enters the chunk.
    chunk_position: IVec3,
    /// The key of the chunk wanted at `chunk_position`.
    key: ChunkKey,
    /// The occupancy of the chunk at `key`.
    occupancy: Occupancy,
    /// The occupancy of the chunk covering `chunk_position` now, which
    /// decides whether the ray goes on while the chunk at `key` is missing.
    behind: Occupancy,
    /// The face of the chunk at `key` the ray enters by. It is `None` in the
    /// chunk the ray starts in, and in a chunk that reaches back past the face
    /// the ray crossed, as a chunk can while a split or merge is under way.
    entry: Option<Face>,
    /// The face of the chunk at `key` the ray leaves by.
    exit: Face,
}

/// One of the six faces of a chunk.
///
/// Face `2 * axis` is on the low side of the axis and face `2 * axis + 1` on
/// the high side, so the faces run `-x`, `+x`, `-y`, `+y`, `-z`, `+z`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Face(u8);

impl Face {
    /// The face on the high side of `axis` when `high` is set, and on the low
    /// side otherwise.
    pub(crate) fn new(axis: usize, high: bool) -> Self {
        Self(2 * axis as u8 + high as u8)
    }

    /// The face across the chunk from this one. A ray that leaves a chunk by
    /// a face enters the next chunk by the opposite face.
    fn opposite(self) -> Self {
        Self(self.0 ^ 1)
    }

    /// The axis the face is across: 0 for x, 1 for y and 2 for z.
    fn axis(self) -> usize {
        (self.0 >> 1) as usize
    }

    /// Whether the face is on the high side of its axis.
    fn is_high(self) -> bool {
        self.0 & 1 == 1
    }
}

/// A ray as [`Planner::walk`] follows it, with what each step needs to find
/// where the ray leaves a chunk.
///
/// The axis a ray leaves a chunk by changes from step to step in no order a
/// branch predicts well. So a step picks everything that depends on the axis
/// with arithmetic and masks, never with a branch on the axis.
///
/// Each step also waits on the one before it, for the chunk to look up next.
/// Across level-0 chunks, the walk keeps how far along the ray the next face
/// on each axis lies, and moves the one it crosses on by a chunk. That keeps
/// the wait to a few instructions, where working the faces out again from the
/// chunk takes several times as long.
struct WalkedRay {
    origin: Vec3,
    direction: Vec3,
    /// The reciprocal of each component of the direction, so that a step
    /// multiplies rather than divides.
    inverse: Vec3,
    /// Whether the ray moves towards the high side of each axis.
    high: BVec3,
    /// `high` as bits, bit 0 for x.
    high_bits: u32,
    /// Whether the ray moves along each axis at all.
    moving: BVec3,
    /// The step from one level-0 chunk to the next along each axis.
    step: IVec3,
    /// How far along the ray the faces of level-0 chunks lie apart on each
    /// axis.
    face_spacing: Vec3,
}

impl WalkedRay {
    fn new(origin: Vec3, direction: Vec3) -> Self {
        let inverse = direction.recip();
        let high = direction.cmpgt(Vec3::ZERO);
        // A component too small to have a finite reciprocal counts as no
        // movement at all.
        let moving = inverse.is_finite_mask();
        Self {
            origin,
            direction,
            inverse,
            high,
            high_bits: high.bitmask(),
            moving,
            step: IVec3::select(high, IVec3::ONE, IVec3::NEG_ONE),
            face_spacing: Vec3::select(
                moving,
                CHUNK_SIZE_F * inverse.abs(),
                Vec3::INFINITY,
            ),
        }
    }

    /// How far along the ray it reaches the plane of `sides` on each axis,
    /// in voxels. The ray never reaches a plane on an axis it doesn't move
    /// along.
    #[inline]
    fn faces(&self, sides: IVec3) -> Vec3 {
        Vec3::select(
            self.moving,
            (sides.as_vec3() - self.origin) * self.inverse,
            Vec3::INFINITY,
        )
    }

    /// How far along the ray it leaves the level-0 chunk at `chunk_position`
    /// by the face it heads for on each axis.
    #[inline]
    fn next_faces(&self, chunk_position: IVec3) -> Vec3 {
        self.faces((chunk_position + IVec3::from(self.high)) * CHUNK_SIZE_I)
    }

    /// The nearest of the faces the ray reaches at `faces`, as the distance
    /// along the ray and the face. Where it reaches two at once, the face of
    /// the lower axis is nearest.
    #[inline]
    fn nearest(&self, faces: Vec3) -> (f32, Face) {
        let y_first = usize::from(faces.y < faces.x);
        let t_xy = faces.x.min(faces.y);
        let z_first = usize::from(faces.z < t_xy);
        let axis = y_first + z_first * (2 - y_first);
        let high = self.high_bits >> axis & 1 == 1;
        (t_xy.min(faces.z), Face::new(axis, high))
    }
}

/// True along `axis` and false along the other two.
#[inline]
fn axis_mask(axis: usize) -> BVec3 {
    BVec3::new(axis == 0, axis == 1, axis == 2)
}

/// The component of `v` along `axis`, picked with a mask rather than by
/// indexing, which branches on the axis.
#[inline]
fn component(v: IVec3, axis: usize) -> i32 {
    (v * IVec3::from(axis_mask(axis))).element_sum()
}

/// The level-0 chunk of the chunk at `key` nearest to `chunk_position`.
#[inline]
fn nearest_chunk(key: ChunkKey, chunk_position: IVec3) -> IVec3 {
    // A level-0 chunk is its own nearest chunk. This runs for every existing
    // chunk every frame, so it skips the clamp there.
    if key.lod_level == 0 {
        return key.position;
    }
    chunk_position.clamp(key.position, key.position + (key.extent() - 1))
}

// --- Camera reach -----------------------------------------------------------

/// How a camera with the projection `clip_from_view` and a viewport of
/// `viewport_size` physical pixels projects.
///
/// Bevy computes the projection matrix once the camera has a render target,
/// and until then it is the identity, which looks orthographic. A camera with
/// no viewport is therefore taken as perspective.
fn projection_of(clip_from_view: &Mat4, viewport_size: UVec2) -> ViewProjection {
    if viewport_size.cmpeq(UVec2::ZERO).any() || !is_orthographic(clip_from_view) {
        return ViewProjection::Perspective;
    }
    // An orthographic projection maps the view rectangle onto -1 to 1.
    let half_size =
        Vec2::new(1.0 / clip_from_view.x_axis.x, 1.0 / clip_from_view.y_axis.y).abs();
    ViewProjection::Orthographic {
        half_size,
        world_units_per_pixel: half_size.x * 2.0 / viewport_size.x as f32,
    }
}

/// Which of the two ranges a camera spawns and keeps chunks in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Range {
    /// Where chunks spawn.
    Spawn,
    /// Where chunks stay once spawned: a little wider, so that a chunk at
    /// the edge doesn't retire and spawn again as the camera moves to and fro.
    Keep,
}

/// The margin past the view box of an orthographic camera, in voxels, before a
/// chunk retires. See [`Range::Keep`].
const RETIRE_MARGIN_VOXELS: f32 = CHUNK_SIZE_F / 2.0;

/// Where one camera spawns and keeps chunks, and what it adds to the
/// streaming reach. [`CameraSnapshot::reach`] builds it.
///
/// A perspective camera spawns chunks within the spawning distance around it,
/// and its streaming reach is that sphere.
///
/// An orthographic camera spawns chunks in its view box: its view rectangle
/// around the eye, the spawning distance deep on either side along its view
/// direction. So it fills what it shows, however far it is zoomed out. Its
/// streaming reach is the sphere around that box, and at least the spawning
/// distance, so that the view never narrows the reach. A box that turns with
/// the camera would.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CameraReach {
    view: CameraView,
    /// The level-0 chunk the camera is in.
    chunk_position: IVec3,
    /// The view box of an orthographic camera; `None` for a perspective camera.
    view_box: Option<ViewBox>,
    spawning_distance_squared: i32,
    /// The squared radius of the streaming reach, in chunks.
    reach_squared: i32,
}

impl CameraReach {
    /// Whether the chunk at `key` is in the `range` of the camera.
    #[inline]
    fn holds(&self, key: ChunkKey, range: Range) -> bool {
        match &self.view_box {
            None => {
                let margin = match range {
                    Range::Spawn => 0,
                    Range::Keep => RETIRE_MARGIN_SQUARED,
                };
                self.chunks_squared_to(key) <= self.spawning_distance_squared + margin
            }
            Some(view_box) => {
                let margin = match range {
                    Range::Spawn => 0.0,
                    Range::Keep => RETIRE_MARGIN_VOXELS,
                };
                view_box.overlaps(key, margin)
            }
        }
    }

    /// Whether the chunk at `key` is within `distance_squared` chunks of the
    /// camera.
    #[inline]
    fn is_within(&self, key: ChunkKey, distance_squared: i32) -> bool {
        self.chunks_squared_to(key) <= distance_squared
    }

    /// The squared distance, in chunks, from the chunk of the camera to the
    /// nearest level-0 chunk of the chunk at `key`.
    #[inline]
    fn chunks_squared_to(&self, key: ChunkKey) -> i32 {
        nearest_chunk(key, self.chunk_position).distance_squared(self.chunk_position)
    }

    /// The radius of the streaming reach, in whole chunks.
    fn reach_radius(&self) -> i32 {
        (self.reach_squared as f32).sqrt().ceil() as i32
    }

    /// Clips a spawning ray of the camera to where it spawns chunks. Returns
    /// where the clipped ray starts, and its length, or `None` when the ray
    /// misses it.
    ///
    /// The ray of a perspective camera is clipped to the sphere of the spawning
    /// distance, as [`clip_to_reach`] does. The ray of an orthographic camera
    /// runs along its view direction, and is clipped to the depth of its view
    /// box, so that it starts at the first chunk that can spawn. A ray that
    /// started farther back would spend its lookahead on chunks out of range.
    fn clip_ray(&self, ray: Ray3d) -> Option<(Vec3, f32)> {
        let Some(view_box) = &self.view_box else {
            let reach = (self.spawning_distance_squared as f32).sqrt() * CHUNK_SIZE_F;
            return clip_to_reach(ray, self.view.position, reach);
        };
        let origin = view_box.view_from_world.transform_point3(ray.origin);
        let direction = view_box.view_from_world.transform_vector3(*ray.direction);
        let depth = view_box.half_size.z;
        if direction.z.abs() <= f32::EPSILON {
            return (origin.z.abs() <= depth).then_some((ray.origin, 2.0 * depth));
        }
        let (a, b) = (
            (depth - origin.z) / direction.z,
            (-depth - origin.z) / direction.z,
        );
        let (enter, exit) = (a.min(b).max(0.0), a.max(b));
        // Lengths in view space are lengths in the world, the view transform
        // being a rotation and a translation.
        (exit > enter).then(|| (ray.origin + *ray.direction * enter, exit - enter))
    }
}

/// The view box of an orthographic camera, in view space.
#[derive(Clone, Copy, Debug)]
struct ViewBox {
    view_from_world: Affine3A,
    centre: Vec3,
    /// Half the view rectangle, and the spawning distance as deep, in voxels.
    half_size: Vec3,
}

impl ViewBox {
    /// Whether the chunk at `key` overlaps the box widened by `margin` voxels
    /// on every side.
    ///
    /// The chunk is taken as the box around it in view space, which is the
    /// chunk itself when the camera looks along an axis.
    #[inline]
    fn overlaps(&self, key: ChunkKey, margin: f32) -> bool {
        let half_extent = key.voxel_extent() as f32 / 2.0;
        let centre = self.view_from_world.transform_point3(key.centre());
        let matrix = self.view_from_world.matrix3;
        let half_in_view = Vec3::new(
            matrix.row(0).abs().element_sum(),
            matrix.row(1).abs().element_sum(),
            matrix.row(2).abs().element_sum(),
        ) * half_extent;
        (centre - self.centre)
            .abs()
            .cmplt(self.half_size + half_in_view + margin)
            .all()
    }
}

// --- Start order ------------------------------------------------------------

/// A camera's position, as [`StartOrder`] measures distances from it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CameraPosition {
    position: Vec3,
    /// The level-0 chunk the camera is in.
    chunk_position: IVec3,
}

impl CameraPosition {
    #[inline]
    pub fn new(position: Vec3) -> Self {
        Self {
            position,
            chunk_position: chunk_containing(position.floor().as_ivec3()),
        }
    }
}

impl From<&CameraSnapshot> for CameraPosition {
    fn from(camera: &CameraSnapshot) -> Self {
        Self {
            position: camera.position,
            chunk_position: camera.chunk_position,
        }
    }
}

/// A chunk's place in the order chunks spawn and their chunk tasks start in.
///
/// Chunks within a camera's protected radius come first, nearest first. The
/// rest follow by their size on screen, largest first. Size on screen goes as
/// extent over distance, so a chunk at level `L` ranks the same as a chunk at
/// level `L - 1` half as far away. In a world with several LOD levels, far
/// coarse chunks therefore fill in alongside near fine ones, not after them.
///
/// It is a single integer, because every Pending chunk is ordered every frame.
/// The value is the squared distance from the nearest camera to the chunk's
/// centre, divided by the chunk's squared extent. That non-negative `f32` is
/// stored as its bits, which sort in the same order as the float. The sign bit
/// is set for chunks outside the protected radius, so they sort last.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct StartOrder(u32);

impl StartOrder {
    /// The start order of the chunk at `key`. `protected_distance` is the
    /// protected radius in chunks, as `min_despawn_distance` gives it.
    #[inline]
    pub fn of(
        key: ChunkKey,
        cameras: &[CameraPosition],
        protected_distance: u32,
    ) -> Self {
        let centre = key.centre();
        let extent = key.voxel_extent() as f32;
        let distance_squared = cameras
            .iter()
            .map(|camera| camera.position.distance_squared(centre))
            .fold(f32::INFINITY, f32::min);
        let distance_squared_in_extents = distance_squared / (extent * extent);
        debug_assert!(distance_squared_in_extents.is_sign_positive());

        // A chunk inside the protected radius has a level-0 chunk within that
        // radius of the camera's, so its centre is at most half its diagonal
        // plus the radius away, in extents. That cheap check runs first, and
        // only chunks passing it take the exact test.
        let protected_distance_squared = (protected_distance as i32).pow(2);
        let near_enough = (HALF_DIAGONAL + protected_distance as f32).powi(2);
        let protected = distance_squared_in_extents <= near_enough
            && cameras.iter().any(|camera| {
                nearest_chunk(key, camera.chunk_position)
                    .distance_squared(camera.chunk_position)
                    <= protected_distance_squared
            });
        Self(distance_squared_in_extents.to_bits() | ((!protected as u32) << 31))
    }
}

/// Clips `ray` to the reach of the camera: the sphere of radius `reach` around
/// `eye`. Returns where the clipped ray starts, and its length, or `None` when
/// the ray misses the reach.
///
/// A ray starts on the near plane, which can lie anywhere, even behind the
/// eye. Clipping makes where the ray marches independent of the near plane.
/// The near plane of a perspective camera usually lies just in front of its
/// eye, so its rays start there, and march out to the reach.
fn clip_to_reach(ray: Ray3d, eye: Vec3, reach: f32) -> Option<(Vec3, f32)> {
    let to_eye = eye - ray.origin;
    let along = to_eye.dot(*ray.direction);
    let off_ray_squared = to_eye.length_squared() - along * along;
    let half_chord_squared = reach * reach - off_ray_squared;
    if half_chord_squared <= 0.0 {
        return None;
    }
    let half_chord = half_chord_squared.sqrt();
    let enter = (along - half_chord).max(0.0);
    let exit = along + half_chord;
    (exit > enter).then(|| (ray.origin + *ray.direction * enter, exit - enter))
}

/// Whether a ray along `direction` that enters the level-0 chunk at
/// `chunk_position` has passed `eye`: the centre of the chunk lies ahead of
/// the eye along the ray.
fn passed(chunk_position: IVec3, eye: Vec3, direction: Vec3) -> bool {
    let centre = (chunk_position.as_vec3() + 0.5) * CHUNK_SIZE_F;
    (centre - eye).dot(direction) > 0.0
}

/// Half the diagonal of a cube of side 1 (`√3 / 2`, rounded up).
const HALF_DIAGONAL: f32 = 0.87;

// --- Streaming reach --------------------------------------------------------

/// Where the streaming policy of a world wants chunks, and at which LOD
/// level, going by the distance from its cameras alone.
///
/// The world hands one to its generator each frame, through
/// [`VoxelWorldGenerator::reach`]. A generator asks it about the voxel ranges
/// its data covers, to hold data for places the world may soon show, and to
/// drop data the world has moved away from:
///
/// - [`finest_level_in`](Self::finest_level_in) tells whether a range is in
///   reach, and at which level;
/// - [`still_reaches`](Self::still_reaches) tells whether something held
///   over a range should stay;
/// - [`bounds`](Self::bounds) gives a range around everything in reach, to
///   walk a grid of ranges by;
/// - [`distance_to`](Self::distance_to) tells how far a range is from the
///   nearest camera, to load what is nearest first.
///
/// # What the reach covers
///
/// A range is in reach when part of it is within
/// [`spawning_distance`](crate::prelude::VoxelWorldConfig::spawning_distance)
/// chunks of a perspective camera, and the level wanted there is the finest
/// that [`chunk_lod_for_view`](crate::prelude::VoxelWorldConfig::chunk_lod_for_view)
/// gives for the cameras reaching it, which by default calls
/// [`chunk_lod`](crate::prelude::VoxelWorldConfig::chunk_lod). Only the
/// distance counts. The view of a camera, fill hints, solid chunks that hide
/// others, and which chunks exist don't narrow the reach. So under the
/// default
/// [`FarAwayOrOutOfView`](crate::prelude::ChunkDespawnStrategy::FarAwayOrOutOfView)
/// despawning, the chunks behind a camera retire when the camera turns round,
/// but the reach stays the same, and so does what a generator holds by it.
///
/// An orthographic camera spawns chunks across its view rectangle, the
/// spawning distance deep on either side, so its reach grows with how wide
/// it shows: it is the sphere around that box, and never less than the
/// spawning distance. The sphere doesn't turn with the camera, so the view
/// still doesn't narrow the reach.
///
/// Something held leaves the reach later than it entered:
///
/// - only once it is past the reach plus the margin that chunks get before
///   they retire;
/// - or only once just levels coarser than the held level are wanted, as
///   `chunk_lod` judges with the held level as its `previous_lod`. So the
///   hysteresis a game builds into `chunk_lod` applies to the reach too.
///
/// While the world has no camera, it hands over the reach of the last frame
/// that had one, just as its chunks stay. Before any camera, nothing is in
/// reach.
///
/// # Building one
///
/// Only a world builds a streaming reach, from its own cameras. A generator
/// fed by a server can forward the reach it receives to the server, as the
/// interest area of its client. A clone is cheap, so a generator can keep the
/// reach of the last frame.
#[derive(Clone)]
pub struct StreamingReach {
    cameras: Vec<CameraReach>,
    lod: Arc<dyn LodChooser>,
    /// The coarsest level planned. See [`coarsest_planned`].
    coarsest: LodLevel,
}

impl StreamingReach {
    /// Builds the reach of the world with `config`, for `cameras`.
    pub(crate) fn new<C: VoxelWorldConfig>(
        config: Arc<C>,
        cameras: &[CameraSnapshot],
    ) -> Self {
        let spawning_distance = config.spawning_distance() as i32;
        let cameras: Vec<CameraReach> = cameras
            .iter()
            .map(|camera| camera.reach(spawning_distance))
            .collect();
        Self {
            coarsest: coarsest_planned(&cameras, config.as_ref()),
            cameras,
            lod: config,
        }
    }

    /// Returns the finest LOD level wanted anywhere in `range`, or `None`
    /// when the range is out of reach.
    ///
    /// Level 0 is the finest. For example, with a `chunk_lod` that wants
    /// level 0 near the camera and level 2 far off, a range reaching from the
    /// camera to far away gets level 0.
    pub fn finest_level_in(&self, range: VoxelRange) -> Option<LodLevel> {
        self.finest_within(range, 0, None)
    }

    /// Returns whether something held at `level` over `range` stays in
    /// reach. It leaves once this returns false.
    ///
    /// See [What the reach covers](Self#what-the-reach-covers) for why
    /// something held stays a little longer than
    /// [`finest_level_in`](Self::finest_level_in) would keep it.
    pub fn still_reaches(&self, range: VoxelRange, level: LodLevel) -> bool {
        self.finest_within(range, RETIRE_MARGIN_SQUARED, Some(level))
            .is_some_and(|finest| finest <= level)
    }

    /// Returns a voxel range that covers everything in reach, or `None` when
    /// the world has no camera.
    ///
    /// The range is the smallest voxel range around the cameras that covers
    /// everything in reach, so it covers corners out of reach too. A generator walks it to find the ranges of its own data that
    /// could be in reach, then asks [`finest_level_in`](Self::finest_level_in)
    /// about each.
    pub fn bounds(&self) -> Option<VoxelRange> {
        self.cameras
            .iter()
            .map(|camera| {
                let reach = IVec3::splat(camera.reach_radius());
                VoxelRange::new(
                    (camera.chunk_position - reach)
                        .saturating_mul(IVec3::splat(CHUNK_SIZE_I)),
                    (camera.chunk_position + reach + 1)
                        .saturating_mul(IVec3::splat(CHUNK_SIZE_I)),
                )
            })
            .reduce(|a, b| VoxelRange::new(a.min.min(b.min), a.max.max(b.max)))
    }

    /// Returns the coarsest LOD level the world plans for its cameras now.
    /// The world wants no chunk coarser than this.
    ///
    /// A generator that stores its data at several levels can ask the reach
    /// about each level up to this one, and skip the coarser levels, which no
    /// chunk reads.
    pub fn coarsest_level(&self) -> LodLevel {
        self.coarsest
    }

    /// Returns the distance in voxels from the nearest camera to `range`, or
    /// `None` when the world has no camera or the range is empty.
    ///
    /// A camera inside the range is at distance 0. A generator that loads
    /// data for several ranges in reach can load the nearest first. The cost
    /// grows with the cameras, whatever the size of the range.
    pub fn distance_to(&self, range: VoxelRange) -> Option<f32> {
        if range.max.cmple(range.min).any() {
            return None;
        }
        let (min, max) = (range.min.as_vec3(), range.max.as_vec3());
        self.cameras
            .iter()
            .map(|camera| {
                let eye = camera.view.position;
                eye.clamp(min, max).distance(eye)
            })
            .reduce(f32::min)
    }

    /// Returns the finest level wanted in `range` within the reach of each
    /// camera widened by `margin_squared` chunks, with `previous` passed on to
    /// `chunk_lod_for_view`.
    ///
    /// `chunk_lod_for_view` never wants finer detail farther from a camera,
    /// so the finest level is the one wanted at the level-0 chunk of the range
    /// nearest some camera. The cost grows with the square of the cameras,
    /// whatever the size of the range.
    fn finest_within(
        &self,
        range: VoxelRange,
        margin_squared: i32,
        previous: Option<LodLevel>,
    ) -> Option<LodLevel> {
        if range.max.cmple(range.min).any() {
            return None;
        }
        let first = chunk_containing(range.min);
        let last = chunk_containing(range.max - 1);
        let within = |camera: &CameraReach, offset_squared: i64| {
            offset_squared <= i64::from(camera.reach_squared + margin_squared)
        };
        self.cameras
            .iter()
            .filter_map(|camera| {
                let nearest = camera.chunk_position.clamp(first, last);
                let offset = (nearest - camera.chunk_position).as_i64vec3();
                within(camera, offset.length_squared()).then(|| {
                    wanted_key(
                        &self.cameras,
                        self.coarsest,
                        nearest,
                        previous,
                        self.lod.as_ref(),
                        |camera, key| {
                            let nearest = nearest_chunk(key, camera.chunk_position);
                            let offset = (nearest - camera.chunk_position).as_i64vec3();
                            within(camera, offset.length_squared())
                        },
                    )
                    .lod_level
                })
            })
            .min()
    }
}

impl std::fmt::Debug for StreamingReach {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamingReach")
            .field(
                "cameras",
                &self
                    .cameras
                    .iter()
                    .map(|camera| camera.view)
                    .collect::<Vec<_>>(),
            )
            .field("coarsest", &self.coarsest)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::CHUNK_SIZE_F;
    use crate::prelude::{generator_fn, VoxelWorldGenerator, VoxelWorldGeneratorExt};
    use crate::translucency::Translucency;
    use bevy::{camera::CameraProjection, platform::collections::HashMap};
    use rand::{rngs::StdRng, SeedableRng};
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    #[derive(Resource, Clone, Debug)]
    struct TestWorld {
        spawning_distance: u32,
        min_despawn_distance: u32,
        /// `CloseAndInView` spawning when set, `Close` otherwise.
        spawn_in_view: bool,
        occlude_rays: bool,
        /// `FarAwayOrOutOfView` despawning when set, `FarAway` otherwise.
        despawn_out_of_view: bool,
        max_spawn_per_frame: usize,
        spawning_rays: usize,
        /// The LOD level of chunks nearer than each distance, in chunks, and of
        /// those farther than every distance.
        lod_bands: Vec<(i32, LodLevel)>,
        far_lod: LodLevel,
        /// Whether `chunk_lod` keeps the level a position has.
        sticky_lod: bool,
        /// The level an orthographic camera wants across all it shows, in
        /// place of the level of `chunk_lod`.
        orthographic_lod: Option<LodLevel>,
        /// The fill hints of particular chunks, and of every other chunk.
        hinted: HashMap<ChunkKey, FillHint<u8>>,
        hint_elsewhere: FillHint<u8>,
        hint_rule: Option<fn(ChunkKey) -> FillHint<u8>>,
        /// How many fill hints were asked for.
        hint_calls: Arc<AtomicUsize>,
        /// The materials the world declares translucent.
        translucent: Vec<(u8, Translucency)>,
    }

    impl Default for TestWorld {
        fn default() -> Self {
            Self {
                spawning_distance: 3,
                min_despawn_distance: 1,
                spawn_in_view: false,
                occlude_rays: false,
                despawn_out_of_view: false,
                max_spawn_per_frame: 10_000,
                spawning_rays: 100,
                lod_bands: Vec::new(),
                far_lod: 0,
                sticky_lod: false,
                orthographic_lod: None,
                hinted: HashMap::new(),
                hint_elsewhere: FillHint::Unknown,
                hint_rule: None,
                hint_calls: Arc::default(),
                translucent: Vec::new(),
            }
        }
    }

    impl VoxelWorldConfig for TestWorld {
        type MaterialIndex = u8;
        type ChunkUserBundle = ();

        fn spawning_distance(&self) -> u32 {
            self.spawning_distance
        }

        fn min_despawn_distance(&self) -> u32 {
            self.min_despawn_distance
        }

        fn occlude_spawning_rays(&self) -> bool {
            self.occlude_rays
        }

        fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
            if self.spawn_in_view {
                ChunkSpawnStrategy::CloseAndInView
            } else {
                ChunkSpawnStrategy::Close
            }
        }

        fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
            if self.despawn_out_of_view {
                ChunkDespawnStrategy::FarAwayOrOutOfView
            } else {
                ChunkDespawnStrategy::FarAway
            }
        }

        fn max_spawn_per_frame(&self) -> usize {
            self.max_spawn_per_frame
        }

        fn spawning_rays(&self) -> usize {
            self.spawning_rays
        }

        fn chunk_lod(
            &self,
            chunk_position: IVec3,
            previous_lod: Option<LodLevel>,
            camera_position: Vec3,
        ) -> LodLevel {
            if self.sticky_lod {
                if let Some(previous) = previous_lod {
                    return previous;
                }
            }
            let camera_chunk = chunk_containing(camera_position.floor().as_ivec3());
            let distance_squared = chunk_position.distance_squared(camera_chunk);
            self.lod_bands
                .iter()
                .find(|(within, _)| distance_squared < within * within)
                .map_or(self.far_lod, |(_, lod_level)| *lod_level)
        }

        fn chunk_lod_for_view(
            &self,
            chunk_position: IVec3,
            previous_lod: Option<LodLevel>,
            view: &CameraView,
        ) -> LodLevel {
            match (view.projection, self.orthographic_lod) {
                (ViewProjection::Orthographic { .. }, Some(lod_level)) => lod_level,
                _ => self.chunk_lod(chunk_position, previous_lod, view.position),
            }
        }

        fn generator(&self) -> impl VoxelWorldGenerator<u8> {
            let (hinted, hint_elsewhere) = (self.hinted.clone(), self.hint_elsewhere);
            let (rule, calls) = (self.hint_rule, self.hint_calls.clone());
            generator_fn(|_| |_| WorldVoxel::Unset).with_fill_hint(move |key| {
                calls.fetch_add(1, Ordering::Relaxed);
                rule.map_or_else(
                    || hinted.get(&key).copied().unwrap_or(hint_elsewhere),
                    |rule| rule(key),
                )
            })
        }

        fn translucent_materials(&self) -> Vec<(u8, Translucency)> {
            self.translucent.clone()
        }
    }

    /// Far enough from the origin that no test position is negative, and the
    /// corner of a level-1 chunk.
    const C: IVec3 = IVec3::splat(10);

    /// A camera at the centre of `chunk`, looking along `direction`.
    fn camera(chunk: IVec3, direction: Vec3) -> CameraSnapshot {
        let position = (chunk.as_vec3() + 0.5) * CHUNK_SIZE_F;
        let world_from_view = Transform::from_translation(position)
            .looking_to(direction, Vec3::Y)
            .compute_affine();
        let projection = PerspectiveProjection {
            aspect_ratio: 16.0 / 9.0,
            ..default()
        };
        CameraSnapshot::new(
            world_from_view,
            projection.get_clip_from_view(),
            UVec2::new(1280, 720),
        )
    }

    /// A chunk opaque in places, whose air joins every pair of faces.
    const MIXED: Occupancy = Occupancy::Mixed(Passages::ALL);

    /// The key of the level-0 chunk at `position`.
    fn existing(position: IVec3) -> ChunkKey {
        ChunkKey::new(position, 0)
    }

    /// The chunks that exist, with what is at each.
    type Occupied = HashMap<ChunkKey, Occupancy>;

    impl ChunkLookup for Occupied {
        // A wall across the ray, even when the air connects around it.
        fn blocks_ray(&self, key: ChunkKey, _: Vec3, _: Vec3) -> bool {
            self.occupancy(key) == MIXED
        }

        fn covering(&self, chunk_position: IVec3) -> Option<(ChunkKey, Occupancy)> {
            (0..=MAX_LOD_LEVEL).find_map(|lod_level| {
                let key = ChunkKey::containing_chunk(chunk_position, lod_level);
                self.get(&key).map(|occupancy| (key, *occupancy))
            })
        }

        fn occupancy(&self, key: ChunkKey) -> Occupancy {
            self.get(&key).copied().unwrap_or(Occupancy::Missing)
        }

        fn is_retiring(&self, _key: ChunkKey) -> bool {
            false
        }

        fn coarsest_level(&self) -> LodLevel {
            self.keys().map(|key| key.lod_level).max().unwrap_or(0)
        }

        fn edits_reach(&self, _key: ChunkKey) -> bool {
            false
        }
    }

    /// The chunks that exist, and the chunks that voxel edits reach.
    struct WithEdits<'a> {
        occupied: &'a Occupied,
        edited: Vec<ChunkKey>,
    }

    impl ChunkLookup for WithEdits<'_> {
        fn covering(&self, chunk_position: IVec3) -> Option<(ChunkKey, Occupancy)> {
            self.occupied.covering(chunk_position)
        }

        fn occupancy(&self, key: ChunkKey) -> Occupancy {
            self.occupied.occupancy(key)
        }

        fn is_retiring(&self, key: ChunkKey) -> bool {
            self.occupied.is_retiring(key)
        }

        fn coarsest_level(&self) -> LodLevel {
            self.occupied.coarsest_level()
        }

        fn edits_reach(&self, key: ChunkKey) -> bool {
            self.edited.contains(&key)
        }
    }

    /// Level-0 chunks at `positions`, all with `occupancy`.
    fn level_0(
        positions: impl IntoIterator<Item = IVec3>,
        occupancy: Occupancy,
    ) -> Occupied {
        positions
            .into_iter()
            .map(|position| (existing(position), occupancy))
            .collect()
    }

    /// Plans with `occupied` as the only chunks that exist, with no chunks
    /// wanted beyond what `spawning_rays` rays find.
    fn plan_with(
        config: &TestWorld,
        cameras: &[CameraSnapshot],
        occupied: &Occupied,
    ) -> StreamingPlan {
        plan_wanting(config, cameras, occupied, 0)
    }

    fn plan_wanting(
        config: &TestWorld,
        cameras: &[CameraSnapshot],
        occupied: &Occupied,
        wanted: usize,
    ) -> StreamingPlan {
        plan(
            config,
            &MaterialTable::of_config(config, 0),
            cameras,
            occupied.keys().copied(),
            occupied,
            wanted,
            &mut RayPoints::default(),
            &mut FloodMemory::default(),
            &mut StdRng::seed_from_u64(1),
        )
    }

    /// Every chunk position within `distance` chunks of `center`.
    fn within(center: IVec3, distance: i32) -> HashSet<IVec3> {
        let range = -distance..=distance;
        let mut positions = HashSet::new();
        for x in range.clone() {
            for y in range.clone() {
                for z in range.clone() {
                    let offset = IVec3::new(x, y, z);
                    if offset.length_squared() <= distance.pow(2) {
                        positions.insert(center + offset);
                    }
                }
            }
        }
        positions
    }

    /// The positions a plan spawns, checking none is spawned twice and all are
    /// at level 0.
    fn spawned(plan: &StreamingPlan) -> HashSet<IVec3> {
        let positions: HashSet<_> = plan.spawn.iter().map(|key| key.position).collect();
        assert_eq!(
            positions.len(),
            plan.spawn.len(),
            "a chunk was spawned twice"
        );
        assert!(
            plan.spawn.iter().all(|key| key.lod_level == 0),
            "a chunk above level 0 spawned: {:?}",
            plan.spawn
        );
        positions
    }

    #[test]
    fn nothing_is_planned_without_cameras() {
        let plan = plan_with(
            &TestWorld::default(),
            &[],
            &level_0([C], Occupancy::Unpublished),
        );

        assert!(plan.spawn.is_empty());
        assert!(plan.retire.is_empty());
    }

    #[test]
    fn the_flood_fill_spawns_every_chunk_within_spawning_distance() {
        let plan = plan_with(
            &TestWorld::default(),
            &[camera(C, Vec3::NEG_Z)],
            &Occupied::new(),
        );

        assert_eq!(spawned(&plan), within(C, 3));
    }

    #[test]
    fn chunks_that_exist_are_not_spawned_again() {
        let plan = plan_with(
            &TestWorld::default(),
            &[camera(C, Vec3::NEG_Z)],
            &level_0(within(C, 1), Occupancy::Open),
        );

        let expected: HashSet<_> =
            within(C, 3).difference(&within(C, 1)).copied().collect();
        assert_eq!(spawned(&plan), expected);
    }

    #[test]
    fn in_view_spawning_skips_chunks_behind_the_camera_outside_the_protected_radius() {
        let config = TestWorld {
            spawn_in_view: true,
            despawn_out_of_view: true,
            ..default()
        };

        let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &Occupied::new());

        let first = spawned(&plan);
        assert!(
            within(C, 1).is_subset(&first),
            "chunks in the protected radius spawn"
        );
        // Queued as part of the cube around the camera, but outside the
        // protected radius.
        assert!(
            !first.contains(&(C + IVec3::ONE)),
            "a chunk behind the camera does not spawn"
        );

        // Once the chunks around the camera are published, rays pass through them.
        let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &air_around(C));

        assert!(
            spawned(&plan).contains(&(C + IVec3::new(0, 0, -2))),
            "a chunk ahead of the camera spawns"
        );
    }

    /// A camera at `position` with the default perspective of Bevy, a 45°
    /// vertical field of view at 16:9, facing `heading` degrees round from −z
    /// towards −x, and pitched `pitch` degrees up.
    fn posed_camera(position: Vec3, heading: f32, pitch: f32) -> CameraSnapshot {
        let rotation = Quat::from_euler(
            EulerRot::YXZ,
            heading.to_radians(),
            pitch.to_radians(),
            0.0,
        );
        let world_from_view = Transform::from_translation(position)
            .with_rotation(rotation)
            .compute_affine();
        let projection = PerspectiveProjection {
            aspect_ratio: 16.0 / 9.0,
            ..default()
        };
        CameraSnapshot::new(
            world_from_view,
            projection.get_clip_from_view(),
            UVec2::new(1280, 720),
        )
    }

    /// A camera near a corner of chunk (0, 0, 0), 4.4 voxels below its top,
    /// facing −z and pitched `down` degrees down.
    fn corner_camera(down: f32) -> CameraSnapshot {
        posed_camera(Vec3::new(0.5, 27.6, 0.5), 0.0, -down)
    }

    /// The diagonal neighbour of the chunk of [`corner_camera`], ahead of the
    /// camera and to its left, outside the protected radius. Looking 15° down,
    /// the edge of the view cuts through this chunk, with neither its centre
    /// nor any of its corners in view.
    const CUT_BY_THE_VIEW: IVec3 = IVec3::new(-1, 0, -1);

    #[test]
    fn in_view_spawning_spawns_a_chunk_the_edge_of_the_view_cuts_through() {
        let config = TestWorld {
            spawn_in_view: true,
            ..default()
        };

        let plan = plan_with(&config, &[corner_camera(15.0)], &Occupied::new());

        assert!(
            spawned(&plan).contains(&CUT_BY_THE_VIEW),
            "the chunk the view cuts through does not spawn: {:?}",
            plan.spawn
        );
    }

    /// The diagonal neighbour of the chunk of [`corner_camera`], behind the
    /// camera and to its left, outside the protected radius.
    const BEHIND_THE_CORNER_CAMERA: IVec3 = IVec3::new(-1, 0, 1);

    #[test]
    fn looking_farther_down_the_chunk_still_spawns_and_chunks_behind_the_camera_do_not() {
        let config = TestWorld {
            spawn_in_view: true,
            ..default()
        };

        for down in [15.0, 40.0] {
            let plan = plan_with(&config, &[corner_camera(down)], &Occupied::new());

            let spawned = spawned(&plan);
            assert!(
                spawned.contains(&CUT_BY_THE_VIEW),
                "{down}° down, the chunk in view does not spawn"
            );
            assert!(
                !spawned.contains(&BEHIND_THE_CORNER_CAMERA),
                "{down}° down, the chunk behind the camera spawns"
            );
        }
    }

    #[test]
    fn out_of_view_despawning_keeps_a_chunk_the_edge_of_the_view_cuts_through() {
        let config = TestWorld {
            despawn_out_of_view: true,
            ..default()
        };

        let plan = plan_with(
            &config,
            &[corner_camera(15.0)],
            &level_0(
                [CUT_BY_THE_VIEW, BEHIND_THE_CORNER_CAMERA],
                Occupancy::Unpublished,
            ),
        );

        assert_eq!(plan.retire, vec![existing(BEHIND_THE_CORNER_CAMERA)]);
    }

    /// From 400 poses anywhere in a chunk, facing any way and pitched from 70°
    /// down to 30° up, a camera sees every chunk within the spawning distance
    /// that has a point in view. The volume of each chunk is sampled at 5
    /// points along each axis, its faces included.
    #[test]
    fn a_camera_sees_every_chunk_with_a_point_in_view() {
        // Far enough out for thin slivers of chunks at the edges of the view.
        let spawning_distance = 7;
        let mut rng = StdRng::seed_from_u64(400);
        for pose in 0..400 {
            let position = Vec3::new(
                rng.random_range(0.0..CHUNK_SIZE_F),
                rng.random_range(0.0..CHUNK_SIZE_F),
                rng.random_range(0.0..CHUNK_SIZE_F),
            );
            let heading = rng.random_range(0.0..360.0);
            let pitch = rng.random_range(-70.0..=30.0);
            let camera = posed_camera(position, heading, pitch);

            for chunk in within(IVec3::ZERO, spawning_distance) {
                let key = existing(chunk);
                if camera.sees_chunk(key, 0.0) {
                    continue;
                }
                let min = key.world_position();
                let step = CHUNK_SIZE_F / 4.0;
                for x in 0..5 {
                    for y in 0..5 {
                        for z in 0..5 {
                            let point =
                                min + Vec3::new(x as f32, y as f32, z as f32) * step;
                            assert!(
                                camera.visible_ndc(point, 0.0).is_none(),
                                "pose {pose}, at {position} facing {heading}° and \
                                 pitched {pitch}°: chunk {chunk} has {point} in view \
                                 and isn't seen"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_margin_widens_the_view_in_which_a_camera_sees_chunks() {
        let camera = camera(C, Vec3::NEG_Z);
        // Ahead of the camera and three chunks to its right, outside the view.
        let beside = existing(C + IVec3::new(3, 0, -1));
        // The point of the chunk nearest the view lies on its far left edge,
        // level with the camera. It lies at 2.26 in NDC, so a margin of 1.5
        // brings it into view.
        let nearest = beside.world_position() + Vec3::Y * CHUNK_SIZE_F / 2.0;
        assert!(camera.visible_ndc(nearest, 1.5).is_some());

        assert!(!camera.sees_chunk(beside, 0.0), "seen without a margin");
        assert!(camera.sees_chunk(beside, 1.5), "not seen with a margin");
    }

    #[test]
    fn chunks_retire_beyond_spawning_distance_plus_a_margin() {
        let kept = C + IVec3::new(3, 1, 0);
        let retired = C + IVec3::new(3, 1, 1);

        let plan = plan_with(
            &TestWorld::default(),
            &[camera(C, Vec3::NEG_Z)],
            &level_0([C, kept, retired], Occupancy::Unpublished),
        );

        assert_eq!(plan.retire, vec![existing(retired)]);
    }

    /// Plans for a camera at `C` looking along -z, with chunks behind it just
    /// inside and just outside the protected radius, and one ahead of it.
    fn plan_with_chunks_behind_the_camera(config: &TestWorld) -> (StreamingPlan, IVec3) {
        let protected = C + IVec3::new(0, 0, 1);
        let unprotected = C + IVec3::new(0, 0, 2);
        let ahead = C + IVec3::new(0, 0, -2);

        let plan = plan_with(
            config,
            &[camera(C, Vec3::NEG_Z)],
            &level_0([C, protected, unprotected, ahead], Occupancy::Unpublished),
        );
        (plan, unprotected)
    }

    #[test]
    fn out_of_view_despawning_retires_chunks_out_of_view_outside_the_protected_radius() {
        let config = TestWorld {
            despawn_out_of_view: true,
            ..default()
        };

        let (plan, unprotected) = plan_with_chunks_behind_the_camera(&config);

        assert_eq!(plan.retire, vec![existing(unprotected)]);
    }

    #[test]
    fn far_away_despawning_keeps_chunks_out_of_view() {
        let (plan, _) = plan_with_chunks_behind_the_camera(&TestWorld::default());

        assert!(plan.retire.is_empty(), "retired {:?}", plan.retire);
    }

    #[test]
    fn a_chunk_the_plan_spawns_is_not_retired_by_the_next_plan() {
        let mut rng = StdRng::seed_from_u64(48);
        for case in 0..200 {
            let config = TestWorld {
                spawning_distance: rng.random_range(1..=4),
                min_despawn_distance: rng.random_range(0..=2),
                spawn_in_view: rng.random(),
                despawn_out_of_view: rng.random(),
                lod_bands: vec![(rng.random_range(1..=3), 0)],
                far_lod: rng.random_range(0..=2),
                ..default()
            };
            let cameras: Vec<_> = (0..rng.random_range(1..=2))
                .map(|_| {
                    let chunk = C + IVec3::new(
                        rng.random_range(-4..=4),
                        rng.random_range(-4..=4),
                        rng.random_range(-4..=4),
                    );
                    let direction = Vec3::new(
                        rng.random_range(-1.0..=1.0),
                        rng.random_range(-0.5..=0.5),
                        rng.random_range(-1.0..=1.0),
                    );
                    camera(chunk, direction.try_normalize().unwrap_or(Vec3::NEG_Z))
                })
                .collect();

            let first = plan_with(&config, &cameras, &Occupied::new());
            let occupied = first
                .spawn
                .iter()
                .map(|key| (*key, Occupancy::Unpublished))
                .collect();
            let next = plan_with(&config, &cameras, &occupied);

            assert!(
                next.retire.is_empty(),
                "case {case}, {config:?}: retired chunks it had just spawned: {:?}",
                next.retire
            );
        }
    }

    #[test]
    fn each_camera_spawns_and_keeps_its_own_chunks() {
        let config = TestWorld {
            spawning_distance: 2,
            ..default()
        };
        let a = C;
        let b = C + IVec3::new(20, 0, 0);
        let near_b = b + IVec3::X;
        let between = a + IVec3::new(5, 0, 0);

        let plan = plan_with(
            &config,
            &[camera(a, Vec3::NEG_Z), camera(b, Vec3::NEG_Z)],
            &level_0([near_b, between], Occupancy::Unpublished),
        );

        let mut expected: HashSet<_> =
            within(a, 2).union(&within(b, 2)).copied().collect();
        expected.remove(&near_b);
        assert_eq!(spawned(&plan), expected);
        assert_eq!(plan.retire, vec![existing(between)]);
    }

    #[test]
    fn at_most_max_spawn_per_frame_chunks_spawn_nearest_the_cameras_first() {
        let config = TestWorld {
            max_spawn_per_frame: 14,
            ..default()
        };
        let a = C;
        let b = C + IVec3::new(20, 0, 0);

        let plan = plan_with(
            &config,
            &[camera(a, Vec3::NEG_Z), camera(b, Vec3::NEG_Z)],
            &Occupied::new(),
        );

        let expected: HashSet<_> = within(a, 1).union(&within(b, 1)).copied().collect();
        assert_eq!(spawned(&plan), expected);
    }

    /// A chunk whose centre is at negative coordinates on every axis.
    const NEGATIVE: IVec3 = IVec3::splat(-1);

    #[test]
    fn a_camera_in_negative_coordinates_protects_its_own_chunk() {
        let config = TestWorld {
            spawn_in_view: true,
            ..default()
        };

        let plan = plan_with(&config, &[camera(NEGATIVE, Vec3::NEG_Z)], &Occupied::new());

        let spawned = spawned(&plan);
        let missing: Vec<_> = within(NEGATIVE, 1).difference(&spawned).copied().collect();
        assert!(
            missing.is_empty(),
            "protected chunks did not spawn: {missing:?}"
        );
    }

    #[test]
    fn rays_find_chunks_ahead_of_a_camera_in_negative_coordinates() {
        let config = TestWorld {
            spawn_in_view: true,
            ..default()
        };

        let plan = plan_with(
            &config,
            &[camera(NEGATIVE, Vec3::NEG_Z)],
            &air_around(NEGATIVE),
        );

        assert!(spawned(&plan).contains(&(NEGATIVE + IVec3::new(0, 0, -2))));
    }

    /// An orthographic camera at the centre of `chunk`, looking along
    /// `direction`, `width` chunks across, with its near plane `behind` voxels
    /// behind it.
    fn orthographic_camera(
        chunk: IVec3,
        direction: Vec3,
        width: f32,
        behind: f32,
    ) -> CameraSnapshot {
        let position = (chunk.as_vec3() + 0.5) * CHUNK_SIZE_F;
        let world_from_view = Transform::from_translation(position)
            .looking_to(direction, Vec3::Y)
            .compute_affine();
        let mut projection = OrthographicProjection {
            near: -behind,
            far: behind,
            scaling_mode: bevy::camera::ScalingMode::FixedHorizontal {
                viewport_width: width * CHUNK_SIZE_F,
            },
            ..OrthographicProjection::default_3d()
        };
        projection.update(1280.0, 720.0);
        CameraSnapshot::new(
            world_from_view,
            projection.get_clip_from_view(),
            UVec2::new(1280, 720),
        )
    }

    #[test]
    fn rays_of_an_orthographic_camera_with_a_distant_near_plane_spawn_across_its_view() {
        let config = TestWorld {
            spawning_distance: 4,
            spawn_in_view: true,
            ..default()
        };
        let camera = orthographic_camera(C, Vec3::NEG_Z, 6.0, 10_000.0);

        let plan = plan_with(&config, &[camera], &air_around(C));

        let spawned = spawned(&plan);
        let reach = in_rectangle(C, 6.0, 4);
        assert!(
            spawned.iter().all(|position| reach.contains(position)),
            "a chunk outside the view box spawned: {spawned:?}"
        );
        // Beyond the protected radius, to either side of the eye.
        for side in [IVec3::new(-2, 0, 0), IVec3::new(2, 0, 0)] {
            assert!(
                spawned.iter().any(|position| (*position - C).x == side.x),
                "nothing spawned {side} chunks to the side: {spawned:?}"
            );
        }
    }

    /// Every level-0 chunk an orthographic camera at the centre of `chunk`,
    /// looking along -Z, reaches when `width` chunks across with a 16:9 view:
    /// its view rectangle, `depth` chunks deep on either side.
    fn in_rectangle(chunk: IVec3, width: f32, depth: i32) -> HashSet<IVec3> {
        let half = Vec2::new(width, width * 9.0 / 16.0) * 0.5;
        let mut positions = HashSet::new();
        let reach = half.ceil().as_ivec2();
        for x in -reach.x..=reach.x {
            for y in -reach.y..=reach.y {
                for z in -depth..=depth {
                    // The chunk spans offsets x - 0.5 to x + 0.5 from the eye.
                    let near =
                        (Vec2::new(x as f32, y as f32).abs() - 0.5).max(Vec2::ZERO);
                    if near.cmplt(half).all() {
                        positions.insert(chunk + IVec3::new(x, y, z));
                    }
                }
            }
        }
        positions
    }

    #[test]
    fn an_orthographic_camera_spawns_across_a_view_wider_than_the_spawning_distance() {
        let config = TestWorld {
            spawning_distance: 2,
            ..default()
        };
        let camera = orthographic_camera(C, Vec3::NEG_Z, 16.0, 10_000.0);
        let rectangle = in_rectangle(C, 16.0, 2);

        let mut occupied = air_around(C);
        let mut spawned_in = HashSet::new();
        for _ in 0..20 {
            let plan = plan_wanting(&config, &[camera], &occupied, 10_000);
            for position in spawned(&plan) {
                spawned_in.insert(position);
                occupied.insert(existing(position), Occupancy::Open);
            }
        }

        let outside = spawned_in.difference(&rectangle).count();
        assert_eq!(outside, 0, "chunks outside the rectangle spawned");
        let missing = rectangle
            .iter()
            .filter(|position| !occupied.contains_key(&existing(**position)))
            .count();
        assert_eq!(missing, 0, "chunks in the rectangle never spawned");
    }

    #[test]
    fn an_orthographic_camera_keeps_chunks_across_its_view() {
        let config = TestWorld {
            spawning_distance: 2,
            ..default()
        };
        let camera = orthographic_camera(C, Vec3::NEG_Z, 16.0, 10_000.0);
        let kept = [
            IVec3::new(7, 0, 0),
            IVec3::new(-7, 4, 2),
            IVec3::new(0, 0, -2),
        ];
        let retired = [
            IVec3::new(10, 0, 0),
            IVec3::new(0, 6, 0),
            IVec3::new(0, 0, 4),
        ];
        let occupied = level_0(
            kept.iter().chain(&retired).map(|offset| C + *offset),
            Occupancy::Open,
        );

        let plan = plan_with(&config, &[camera], &occupied);

        for offset in kept {
            assert!(
                !plan.retire.contains(&existing(C + offset)),
                "{offset} retired"
            );
        }
        for offset in retired {
            assert!(
                plan.retire.contains(&existing(C + offset)),
                "{offset} stayed"
            );
        }
    }

    /// Runs `check` with a planner over `cameras`, with no chunks.
    fn with_planner(
        config: &TestWorld,
        cameras: &[CameraSnapshot],
        check: impl FnOnce(&Planner<TestWorld, Occupied>),
    ) {
        let generator = crate::generator::WorldGenerator::of(config);
        let materials = MaterialTable::of_config(config, 0);
        let lookup = Occupied::default();
        check(&Planner::new(
            config,
            generator.as_ref(),
            &materials,
            cameras,
            &lookup,
        ));
    }

    #[test]
    fn a_camera_is_told_orthographic_from_its_projection_matrix() {
        let perspective = camera(C, Vec3::NEG_Z);
        let orthographic = orthographic_camera(C, Vec3::NEG_Z, 16.0, 100.0);

        assert_eq!(perspective.view.projection, ViewProjection::Perspective);
        assert_eq!(perspective.view.world_units_per_pixel(), None);
        let ViewProjection::Orthographic {
            half_size,
            world_units_per_pixel,
        } = orthographic.view.projection
        else {
            panic!("not orthographic: {:?}", orthographic.view);
        };
        // 16 chunks of 32 voxels across 1280 pixels, at 16:9.
        assert!((half_size - Vec2::new(256.0, 144.0)).abs().max_element() < 1e-3);
        assert!((world_units_per_pixel - 0.4).abs() < 1e-6);
    }

    #[test]
    fn a_camera_without_a_viewport_is_perspective() {
        // The matrix Bevy gives is the identity until the camera has a
        // render target.
        let camera = CameraSnapshot::new(Affine3A::IDENTITY, Mat4::IDENTITY, UVec2::ZERO);

        assert_eq!(camera.view.projection, ViewProjection::Perspective);
    }

    #[test]
    fn a_chunk_takes_the_finest_level_any_camera_reaching_it_wants() {
        let config = TestWorld {
            spawning_distance: 4,
            lod_bands: vec![(2, 0)],
            far_lod: 2,
            orthographic_lod: Some(0),
            ..default()
        };
        let perspective = camera(C, Vec3::NEG_Z);
        // Its rectangle, 32 chunks across, takes in the surroundings of the
        // perspective camera, though it is farther from them.
        let orthographic =
            orthographic_camera(C + 10 * IVec3::X, Vec3::NEG_Z, 32.0, 10_000.0);
        let chunk = existing(C + 4 * IVec3::X);

        with_planner(&config, &[perspective], |planner| {
            assert_eq!(planner.asked(chunk, None), 2);
        });
        with_planner(&config, &[perspective, orthographic], |planner| {
            assert_eq!(planner.asked(chunk, None), 0);
        });
    }

    #[test]
    fn a_coarser_camera_nearer_a_chunk_does_not_coarsen_it() {
        let config = TestWorld {
            spawning_distance: 4,
            lod_bands: vec![(3, 0)],
            far_lod: 1,
            orthographic_lod: Some(2),
            ..default()
        };
        let perspective = camera(C, Vec3::NEG_Z);
        let orthographic =
            orthographic_camera(C + 3 * IVec3::X, Vec3::NEG_Z, 16.0, 10_000.0);
        // Two chunks from the perspective camera, one from the orthographic.
        let chunk = existing(C + 2 * IVec3::X);

        with_planner(&config, &[perspective, orthographic], |planner| {
            assert_eq!(planner.asked(chunk, None), 0);
        });
    }

    #[test]
    fn a_level_uniform_across_an_orthographic_view_stays_uniform() {
        let config = TestWorld {
            spawning_distance: 2,
            lod_bands: vec![(2, 0)],
            far_lod: 2,
            orthographic_lod: Some(1),
            ..default()
        };
        let camera = orthographic_camera(C, Vec3::NEG_Z, 16.0, 10_000.0);

        with_planner(&config, &[camera], |planner| {
            for position in in_rectangle(C, 16.0, 2) {
                assert_eq!(
                    planner.wanted_key_at(position),
                    ChunkKey::containing_chunk(position, 1),
                    "at {}",
                    position - C
                );
            }
        });
    }

    /// The chunks around a camera's chunk, published as air, so rays pass out
    /// through them.
    fn air_around(chunk: IVec3) -> Occupied {
        level_0(within(chunk, 1), Occupancy::Open)
    }

    #[test]
    fn rays_walk_through_published_chunks_with_air_and_stop_at_the_others() {
        let config = TestWorld {
            spawning_distance: 4,
            spawn_in_view: true,
            ..default()
        };
        let ahead = C + IVec3::new(0, 0, -2);
        let behind_it = C + IVec3::new(0, 0, -3);

        for (occupancy, walks_through) in [
            (Occupancy::Open, true),
            (MIXED, true),
            (Occupancy::Opaque, false),
            (Occupancy::Unpublished, false),
        ] {
            let mut occupied = air_around(C);
            occupied.insert(existing(ahead), occupancy);

            let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &occupied);

            assert_eq!(
                spawned(&plan).contains(&behind_it),
                walks_through,
                "the chunk behind a {occupancy:?} chunk"
            );
        }
    }

    /// The level-0 chunks a segment passes through before its end, sampled
    /// every hundredth of a voxel. A segment that only clips a chunk can pass
    /// between samples.
    fn sampled_chunks(origin: Vec3, direction: Vec3, length: f32) -> HashSet<IVec3> {
        let samples = (length * 100.0) as usize;
        (0..samples)
            .map(|i| {
                let point = origin + direction * (length * i as f32 / samples as f32);
                chunk_containing(point.floor().as_ivec3())
            })
            .collect()
    }

    /// Random segments from points in the chunk at `C`, then segments along
    /// axes and diagonals from its corner.
    fn segments(rng: &mut StdRng) -> Vec<(Vec3, Vec3)> {
        let corner = C.as_vec3() * CHUNK_SIZE_F;
        let mut segments: Vec<(Vec3, Vec3)> = (0..300)
            .filter_map(|_| {
                let mut random = || rng.random_range(-1.0..1.0f32);
                let direction =
                    Vec3::new(random(), random(), random()).try_normalize()?;
                let offset = Vec3::new(random(), random(), random()) * 0.5 + 0.5;
                Some((corner + offset * CHUNK_SIZE_F, direction))
            })
            .collect();
        for direction in [
            Vec3::X,
            Vec3::NEG_Y,
            Vec3::new(1.0, 1.0, 0.0).normalize(),
            Vec3::new(-1.0, 1.0, 1.0).normalize(),
        ] {
            segments.push((corner, direction));
        }
        segments
    }

    #[test]
    fn a_walk_visits_every_chunk_a_ray_crosses_one_face_at_a_time() {
        let config = TestWorld::default();
        let cameras = [camera(C, Vec3::NEG_Z)];
        let occupied = Occupied::new();
        let materials = MaterialTable::of_config(&config, 0);
        let generator = crate::generator::WorldGenerator::of(&config);
        let planner =
            Planner::new(&config, generator.as_ref(), &materials, &cameras, &occupied);
        let length = 6.0 * CHUNK_SIZE_F;

        for (origin, direction) in segments(&mut StdRng::seed_from_u64(3)) {
            let mut visited = Vec::new();
            planner.walk(origin, direction, length, |crossing| {
                visited.push((crossing.chunk_position, crossing.entry, crossing.exit));
                true
            });

            assert_eq!(visited[0].1, None, "the first chunk has no entry face");
            for pair in visited.windows(2) {
                let ((from, _, exit), (to, entry, _)) = (pair[0], pair[1]);
                let mut step = IVec3::ZERO;
                step[exit.axis()] = if exit.is_high() { 1 } else { -1 };
                assert_eq!(
                    to - from,
                    step,
                    "the walk from {origin} along {direction} left {from} by {exit:?} for {to}"
                );
                assert_eq!(
                    entry,
                    Some(exit.opposite()),
                    "the walk entered {to} by {entry:?}"
                );
            }
            let visited: HashSet<IVec3> =
                visited.into_iter().map(|(chunk, _, _)| chunk).collect();
            for chunk in sampled_chunks(origin, direction, length) {
                assert!(
                    visited.contains(&chunk),
                    "the walk from {origin} along {direction} missed {chunk}"
                );
            }
        }
    }

    #[test]
    fn a_walk_crosses_coarse_chunks_whole() {
        let config = TestWorld {
            spawning_distance: 12,
            lod_bands: vec![(2, 0), (4, 1)],
            far_lod: 2,
            ..default()
        };
        let cameras = [camera(C, Vec3::NEG_Z)];
        let occupied = Occupied::new();
        let materials = MaterialTable::of_config(&config, 0);
        let generator = crate::generator::WorldGenerator::of(&config);
        let planner =
            Planner::new(&config, generator.as_ref(), &materials, &cameras, &occupied);
        let length = 12.0 * CHUNK_SIZE_F;

        for (origin, direction) in segments(&mut StdRng::seed_from_u64(4)) {
            let mut visited = Vec::new();
            planner.walk(origin, direction, length, |crossing| {
                visited.push(crossing.key);
                true
            });

            assert!(
                visited.iter().any(|key| key.lod_level == 2),
                "the walk from {origin} along {direction} met no level-2 chunk"
            );
            for chunk in sampled_chunks(origin, direction, length) {
                assert!(
                    visited
                        .iter()
                        .any(|key| ChunkKey::containing_chunk(chunk, key.lod_level)
                            == *key),
                    "the walk from {origin} along {direction} missed {chunk}"
                );
            }
        }
    }

    /// The six faces of a chunk: `-x`, `+x`, `-y`, `+y`, `-z` and `+z`.
    const FACES: [Face; 6] = [Face(0), Face(1), Face(2), Face(3), Face(4), Face(5)];

    #[test]
    fn rays_leave_a_chunk_solid_in_places_only_by_a_face_its_air_joins_to_the_one_they_came_in_by(
    ) {
        let config = TestWorld {
            spawning_distance: 4,
            spawn_in_view: true,
            ..default()
        };
        let ahead = C + IVec3::new(0, 0, -2);
        let behind_it = C + IVec3::new(0, 0, -3);
        // The camera looks along -z from the middle of its chunk, so every ray
        // that reaches the chunk behind enters the chunk ahead by its +z face
        // and leaves it by its -z face.
        let [low_x, high_x, low_y, high_y, low_z, high_z] = FACES;

        for (passages, walks_through) in [
            (Passages::touching(&[high_z, low_z]), true),
            (Passages::ALL, true),
            (
                Passages::touching(&[high_z, low_x, high_x, low_y, high_y]),
                false,
            ),
            (Passages::touching(&[low_x, low_z]), false),
        ] {
            let mut occupied = air_around(C);
            occupied.insert(existing(ahead), Occupancy::Mixed(passages));

            let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &occupied);

            assert_eq!(
                spawned(&plan).contains(&behind_it),
                walks_through,
                "the chunk behind a chunk with {passages:?}"
            );
        }
    }

    #[test]
    fn the_ray_points_of_a_camera_spread_evenly_and_carry_on_from_plan_to_plan() {
        let mut points = RayPoints::default();
        let mut first = Vec::new();
        for i in 0..100 {
            first.push(points.next(0));
            if i % 3 == 0 {
                points.next(1);
            }
        }

        // The rays of another camera don't move this camera on.
        let mut alone = RayPoints::default();
        let first_alone: Vec<_> = (0..100).map(|_| alone.next(0)).collect();
        assert_eq!(first, first_alone);
        // Each cell of a 5 by 5 grid over the viewport holds about as many of
        // the first 100 points as the others.
        let mut cells = [0; 25];
        for point in &first {
            let cell = (point * 5.0).as_uvec2().min(UVec2::splat(4));
            cells[(cell.x + 5 * cell.y) as usize] += 1;
        }
        assert!(
            cells.iter().all(|&count| (2..=6).contains(&count)),
            "{cells:?}"
        );
        // The next plan carries on where this one stopped.
        assert_eq!(points.next(0), r2_point(100));
        // Points far into the sequence still differ from their neighbours.
        let late = 1 << 40;
        assert!(r2_point(late).distance(r2_point(late + 1)) > 0.1);
    }

    /// The chunks a ray from the camera at `C` through `point` queues, and how
    /// many it counts as found.
    fn queued_by_ray(
        config: &TestWorld,
        occupied: &Occupied,
        point: Vec2,
    ) -> (Vec<ChunkKey>, usize) {
        let cameras = [camera(C, Vec3::NEG_Z)];
        let materials = MaterialTable::of_config(config, 0);
        let generator = crate::generator::WorldGenerator::of(config);
        let planner =
            Planner::new(config, generator.as_ref(), &materials, &cameras, occupied);
        let mut queue = VecDeque::new();
        let found = planner.queue_chunks_intersecting_ray_from_point(
            0,
            point,
            &mut queue,
            &mut HashSet::new(),
        );
        (queue.into(), found)
    }

    /// `config`, and `config` with every missing chunk hinted to be glass,
    /// which a ray sees through.
    fn with_and_without_glass_hints(config: TestWorld) -> [TestWorld; 2] {
        let glass = TestWorld {
            hint_elsewhere: FillHint::Uniform(WorldVoxel::Solid(GLASS)),
            translucent: vec![(GLASS, Translucency::blended())],
            ..config.clone()
        };
        [config, glass]
    }

    #[test]
    fn a_ray_counts_no_chunk_beyond_the_spawning_distance() {
        // Near enough that a ray through a corner of the viewport crosses a
        // chunk beyond the spawning distance before it ends.
        let config = TestWorld {
            spawning_distance: 2,
            ..default()
        };
        let distance = config.spawning_distance as i32;
        // Air out to the spawning distance, and nothing beyond.
        let occupied = level_0(within(C, distance), Occupancy::Open);
        let cameras = [camera(C, Vec3::NEG_Z)];
        let materials = MaterialTable::of_config(&config, 0);
        let generator = crate::generator::WorldGenerator::of(&config);
        let planner =
            Planner::new(&config, generator.as_ref(), &materials, &cameras, &occupied);
        let length = (distance * CHUNK_SIZE_I) as f32;
        let corner = [Vec2::ZERO, Vec2::new(1280.0, 0.0), Vec2::new(0.0, 720.0)]
            .into_iter()
            .find(|&point| {
                let ray = cameras[0].viewport_ray(point).unwrap();
                let mut beyond = false;
                planner.walk(ray.origin, *ray.direction, length, |crossing| {
                    beyond |=
                        crossing.chunk_position.distance_squared(C) > distance.pow(2);
                    true
                });
                beyond
            })
            .expect("a ray through a corner crosses a chunk beyond the distance");

        for config in with_and_without_glass_hints(config) {
            let (queued, found) = queued_by_ray(&config, &occupied, corner);

            assert_eq!(
                (queued, found),
                (Vec::new(), 0),
                "hinted {:?}",
                config.hint_elsewhere
            );
        }
    }

    #[test]
    fn where_only_chunks_in_view_spawn_a_ray_counts_no_chunk_out_of_view() {
        // A point far to the left of the viewport, whose ray crosses only
        // chunks out of view past the air around the camera.
        let point = Vec2::new(-2000.0, 360.0);
        let occupied = air_around(C);

        for anywhere in with_and_without_glass_hints(default()) {
            let in_view = TestWorld {
                spawn_in_view: true,
                ..anywhere.clone()
            };
            let (queued, found) = queued_by_ray(&in_view, &occupied, point);
            let (queued_anywhere, _) = queued_by_ray(&anywhere, &occupied, point);

            let hint = anywhere.hint_elsewhere;
            assert_eq!((queued, found), (Vec::new(), 0), "hinted {hint:?}");
            assert!(
                !queued_anywhere.is_empty(),
                "the ray reaches no missing chunk, hinted {hint:?}"
            );
        }
    }

    #[test]
    fn a_wall_can_stop_a_spawning_ray_even_when_all_faces_connect() {
        let mut config = TestWorld {
            spawning_distance: 6,
            spawn_in_view: true,
            ..default()
        };
        let mut occupied = air_around(C);
        occupied.insert(existing(ahead(2)), MIXED);
        let hidden = |config: &TestWorld| {
            let cameras = [camera(C, Vec3::NEG_Z)];
            let materials = MaterialTable::of_config(config, 0);
            let generator = crate::generator::WorldGenerator::of(config);
            Planner::new(config, generator.as_ref(), &materials, &cameras, &occupied)
                .hidden(existing(ahead(3)))
        };
        assert!(!hidden(&config));
        let centre = Vec2::new(640., 360.);
        assert_eq!(
            queued_by_ray(&config, &occupied, centre).0,
            [existing(ahead(3))]
        );

        config.occlude_rays = true;
        assert!(hidden(&config));
        assert_eq!(queued_by_ray(&config, &occupied, centre), (vec![], 0));
        occupied.insert(existing(ahead(2)), Occupancy::Open);
        assert!(queued_by_ray(&config, &occupied, centre)
            .0
            .contains(&existing(ahead(3))));
    }

    #[test]
    fn the_chunk_a_ray_starts_in_lets_it_out_by_any_face() {
        let config = TestWorld {
            spawning_distance: 4,
            spawn_in_view: true,
            ..default()
        };
        let mut occupied = air_around(C);
        occupied.insert(existing(C), Occupancy::Mixed(Passages::NONE));

        let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &occupied);

        // Outside the protected radius, so only a ray out of the camera chunk
        // spawns it.
        assert!(spawned(&plan).contains(&(C + IVec3::new(0, 0, -2))));
    }

    #[test]
    fn rays_spawn_two_chunks_past_the_published_ones_and_one_past_a_solid_one() {
        let config = TestWorld {
            spawning_distance: 6,
            spawn_in_view: true,
            ..default()
        };
        let ahead = |distance: i32| C + IVec3::new(0, 0, -distance);

        // What is two chunks ahead, and how far ahead the farthest spawn is.
        for (occupancy, farthest) in
            [(Occupancy::Missing, 3), (Occupancy::Open, 4), (MIXED, 3)]
        {
            let mut occupied = air_around(C);
            if occupancy != Occupancy::Missing {
                occupied.insert(existing(ahead(2)), occupancy);
            }

            let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &occupied);

            let spawned = spawned(&plan);
            assert!(
                spawned.contains(&ahead(farthest)),
                "{occupancy:?} two chunks ahead: {farthest} ahead did not spawn"
            );
            assert!(
                !spawned.contains(&ahead(farthest + 1)),
                "{occupancy:?} two chunks ahead: {} ahead spawned",
                farthest + 1
            );
        }
    }

    // --- Fill hints ---------------------------------------------------------

    /// The chunk `distance` chunks ahead of a camera at `C` looking along -z.
    fn ahead(distance: i32) -> IVec3 {
        C + IVec3::new(0, 0, -distance)
    }

    /// Spawning in view to six chunks, with the chunk two ahead of the camera
    /// hinted to be `voxel` throughout.
    fn hinting_two_ahead(voxel: WorldVoxel) -> TestWorld {
        TestWorld {
            spawning_distance: 6,
            spawn_in_view: true,
            hinted: [(existing(ahead(2)), FillHint::Uniform(voxel))]
                .into_iter()
                .collect(),
            ..default()
        }
    }

    #[test]
    fn rays_walk_through_a_chunk_hinted_empty_and_stop_at_one_hinted_solid_spawning_neither(
    ) {
        for (voxel, walks_through) in [
            (WorldVoxel::Air, true),
            (WorldVoxel::Unset, true),
            (WorldVoxel::Solid(1), false),
        ] {
            let config = hinting_two_ahead(voxel);

            let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &air_around(C));

            let spawned = spawned(&plan);
            assert!(
                !spawned.contains(&ahead(2)),
                "the chunk hinted {voxel:?} spawned"
            );
            // The two chunks past the hinted one, as past a published one.
            for distance in [3, 4] {
                assert_eq!(
                    spawned.contains(&ahead(distance)),
                    walks_through,
                    "{distance} chunks ahead, past a chunk hinted {voxel:?}"
                );
            }
            assert!(
                !spawned.contains(&ahead(5)),
                "past a chunk hinted {voxel:?}"
            );
        }
    }

    const STONE: u8 = 1;
    const GLASS: u8 = 2;

    /// [`hinting_two_ahead`] in a world that declares glass translucent.
    fn hinting_two_ahead_with_glass(voxel: WorldVoxel) -> TestWorld {
        TestWorld {
            translucent: vec![(GLASS, Translucency::blended())],
            ..hinting_two_ahead(voxel)
        }
    }

    #[test]
    fn rays_spawn_a_chunk_hinted_translucent_and_two_past_it() {
        let config = hinting_two_ahead_with_glass(WorldVoxel::Solid(GLASS));

        let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &air_around(C));

        let spawned = spawned(&plan);
        // The hinted chunk spawns, and the ray goes on as through air, with
        // its lookahead whole.
        for distance in [2, 3, 4] {
            assert!(
                spawned.contains(&ahead(distance)),
                "{distance} chunks ahead did not spawn"
            );
        }
        assert!(!spawned.contains(&ahead(5)));
    }

    #[test]
    fn a_hint_of_an_opaque_material_stands_in_beside_translucent_ones() {
        let config = hinting_two_ahead_with_glass(WorldVoxel::Solid(STONE));

        let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &air_around(C));

        let spawned = spawned(&plan);
        assert!(!spawned.contains(&ahead(2)));
        assert!(!spawned.contains(&ahead(3)));
    }

    #[test]
    fn rays_pass_an_unpublished_chunk_only_when_it_is_hinted_translucent() {
        for (voxel, walks_through) in [
            (WorldVoxel::Solid(GLASS), true),
            (WorldVoxel::Solid(STONE), false),
            (WorldVoxel::Air, false),
        ] {
            let config = hinting_two_ahead_with_glass(voxel);
            let mut occupied = air_around(C);
            occupied.insert(existing(ahead(2)), Occupancy::Unpublished);

            let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &occupied);

            assert_eq!(
                spawned(&plan).contains(&ahead(3)),
                walks_through,
                "past an unpublished chunk hinted {voxel:?}"
            );
        }
    }

    #[test]
    fn chunks_hinted_translucent_hide_nothing_behind_them() {
        let far = ChunkKey::new(C - IVec3::Z * 6, 1);
        let config = TestWorld {
            spawn_in_view: true,
            spawning_rays: 1,
            spawning_distance: 8,
            far_lod: 1,
            hinted: [(far, FillHint::Unknown)].into_iter().collect(),
            translucent: vec![(GLASS, Translucency::blended())],
            ..default()
        };
        let glass = TestWorld {
            hint_elsewhere: FillHint::Uniform(WorldVoxel::Solid(GLASS)),
            ..config.clone()
        };
        let stone = TestWorld {
            hint_elsewhere: FillHint::Uniform(WorldVoxel::Solid(STONE)),
            ..config
        };
        let occupied = Occupied::new();
        let cameras = [camera(C, Vec3::NEG_Z)];
        let hidden = |config: &TestWorld| {
            let materials = MaterialTable::of_config(config, 0);
            let generator = crate::generator::WorldGenerator::of(config);
            Planner::new(config, generator.as_ref(), &materials, &cameras, &occupied)
                .hidden(far)
        };

        assert!(!hidden(&glass), "glass hid the chunk");
        assert!(hidden(&stone), "stone left the chunk in sight");
        assert!(plan_with(&glass, &cameras, &occupied).spawn.contains(&far));
        assert!(!plan_with(&stone, &cameras, &occupied).spawn.contains(&far));
    }

    #[test]
    fn a_chunk_a_voxel_edit_reaches_spawns_whatever_its_hint() {
        let config = hinting_two_ahead(WorldVoxel::Air);
        let occupied = air_around(C);
        let lookup = WithEdits {
            occupied: &occupied,
            edited: vec![existing(ahead(2))],
        };

        let plan = plan(
            &config,
            &MaterialTable::of_config(&config, 0),
            &[camera(C, Vec3::NEG_Z)],
            occupied.keys().copied(),
            &lookup,
            0,
            &mut RayPoints::default(),
            &mut FloodMemory::default(),
            &mut StdRng::seed_from_u64(1),
        );

        assert!(spawned(&plan).contains(&ahead(2)));
    }

    #[test]
    fn where_every_chunk_is_hinted_only_the_protected_radius_spawns() {
        let config = TestWorld {
            hint_elsewhere: FillHint::Uniform(WorldVoxel::Air),
            ..default()
        };

        let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &Occupied::new());

        assert_eq!(spawned(&plan), within(C, 1));
    }

    #[test]
    fn the_flood_fill_continues_through_hinted_chunks_without_spawning_them() {
        // Behind the camera, where no ray goes, a wall of hinted chunks two
        // chunks back, which only the flood fill crosses.
        let wall: Vec<IVec3> = (-3..=3)
            .flat_map(|x| (-3..=3).map(move |y| C + IVec3::new(x, y, 2)))
            .collect();
        let config = TestWorld {
            hinted: wall
                .iter()
                .map(|&position| (existing(position), FillHint::Uniform(WorldVoxel::Air)))
                .collect(),
            ..default()
        };

        let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &Occupied::new());

        let spawned = spawned(&plan);
        assert!(
            spawned.contains(&(C + IVec3::new(0, 0, 3))),
            "behind the wall"
        );
        assert!(wall.iter().all(|position| !spawned.contains(position)));
    }

    #[test]
    fn a_coarse_chunk_retires_once_the_finer_chunks_replacing_it_are_published_or_hinted()
    {
        let config = TestWorld {
            hint_elsewhere: FillHint::Uniform(WorldVoxel::Air),
            ..two_levels()
        };
        let parent = parent_at_c();
        let protected: Vec<_> = parent
            .children()
            .filter(|child| child.position.distance_squared(C) <= 1)
            .collect();
        assert_eq!(protected.len(), 4);

        // The level-1 chunk is published; level 0 is wanted here. Of its
        // children only those in the protected radius spawn, and until they
        // publish the parent stays.
        let mut occupied: Occupied = [(parent, Occupancy::Open)].into_iter().collect();
        let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &occupied);
        assert_eq!(spawned(&plan), within(C, 1));
        assert!(plan.retire.is_empty(), "retired {:?}", plan.retire);

        for child in &protected {
            occupied.insert(*child, Occupancy::Open);
        }
        let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &occupied);
        assert!(
            parent.children().all(|child| !plan.spawn.contains(&child)),
            "spawned {:?}",
            plan.spawn
        );
        assert_eq!(plan.retire, vec![parent]);
    }

    #[test]
    fn chunks_are_merged_at_once_when_the_coarser_chunk_wanted_in_their_place_is_hinted()
    {
        let config = TestWorld {
            spawning_distance: 5,
            far_lod: 1,
            hint_elsewhere: FillHint::Uniform(WorldVoxel::Air),
            ..default()
        };
        // Outside the protected radius, so the parent isn't spawned for being
        // close to the camera.
        let parent = ChunkKey::new(C + IVec3::new(2, 0, 0), 1);
        let children: Vec<_> = parent.children().collect();

        let occupied: Occupied = children.iter().map(|child| (*child, MIXED)).collect();
        let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &occupied);

        assert!(!plan.spawn.contains(&parent), "spawned {:?}", plan.spawn);
        let retired: HashSet<_> = plan.retire.iter().copied().collect();
        assert_eq!(retired, children.iter().copied().collect());
    }

    #[test]
    fn more_rays_are_cast_while_more_chunks_are_wanted() {
        let config = TestWorld {
            spawning_distance: 8,
            spawn_in_view: true,
            spawning_rays: 4,
            ..default()
        };
        let air = level_0(within(C, 5), Occupancy::Open);
        let camera = camera(C, Vec3::NEG_Z);

        let unwanted = plan_wanting(&config, &[camera], &air, 0);
        let wanted = plan_wanting(&config, &[camera], &air, 1000);

        assert!(
            spawned(&unwanted).len() <= 4 * RAY_LOOKAHEAD,
            "{} rays found {} chunks",
            config.spawning_rays,
            unwanted.spawn.len()
        );
        assert!(
            spawned(&wanted).len() > 2 * unwanted.spawn.len(),
            "wanting more found {} chunks, not wanting {}",
            wanted.spawn.len(),
            unwanted.spawn.len()
        );
        assert!(
            spawned(&wanted).len() <= 4 * MAX_RAYS_PER_SPAWNING_RAY * RAY_LOOKAHEAD,
            "{} chunks found with at most {} rays",
            wanted.spawn.len(),
            4 * MAX_RAYS_PER_SPAWNING_RAY
        );
    }

    #[test]
    fn spawns_are_listed_in_the_protected_radius_first_then_nearest_a_camera_first() {
        let a = camera(C, Vec3::NEG_Z);
        let b = camera(C + IVec3::new(20, 0, 0), Vec3::NEG_Z);
        let config = TestWorld::default();

        let plan = plan_with(&config, &[a, b], &Occupied::new());

        let protected_distance_squared = (config.min_despawn_distance as i32).pow(2);
        let order: Vec<(bool, f32)> = plan
            .spawn
            .iter()
            .map(|key| {
                let unprotected = [a, b].iter().all(|camera| {
                    key.position.distance_squared(camera.chunk_position)
                        > protected_distance_squared
                });
                let centre = key.centre();
                let distance =
                    a.position.distance(centre).min(b.position.distance(centre));
                (unprotected, distance)
            })
            .collect();
        assert!(order.iter().filter(|(unprotected, _)| *unprotected).count() > 2);
        assert!(order.iter().filter(|(unprotected, _)| !unprotected).count() > 2);
        assert!(order.windows(2).all(|pair| pair[0] <= pair[1]), "{order:?}");
    }

    #[test]
    fn chunks_start_within_the_protected_radius_first_then_largest_on_screen() {
        let cameras = [CameraPosition::new((C.as_vec3() + 0.5) * CHUNK_SIZE_F)];
        let order = |key: ChunkKey| StartOrder::of(key, &cameras, 2);

        // Two chunks from the camera, at the edge of the protected radius.
        let protected = ChunkKey::new(C + IVec3::new(2, 0, 0), 0);
        // Level 5, 32 chunks on a side, 22 chunks away: a chunk 1.4 times its
        // extent away, which looks larger than the level-0 chunk 3 chunks away.
        let coarse = ChunkKey::containing_chunk(C + IVec3::new(32, 0, 0), 5);
        let fine = ChunkKey::new(C + IVec3::new(3, 0, 0), 0);
        // Level 1, 2 chunks on a side, 6.5 chunks away: 3.3 extents.
        let middling = ChunkKey::containing_chunk(C + IVec3::new(6, 0, 0), 1);
        let far = ChunkKey::new(C + IVec3::new(0, 0, -4), 0);

        let mut keys = vec![far, middling, fine, coarse, protected];
        keys.sort_by_key(|&key| order(key));
        assert_eq!(keys, vec![protected, coarse, fine, middling, far]);
    }

    // --- LOD levels ---------------------------------------------------------

    /// Level 0 nearer than 3 chunks, level 1 beyond.
    fn two_levels() -> TestWorld {
        TestWorld {
            spawning_distance: 5,
            lod_bands: vec![(3, 0)],
            far_lod: 1,
            ..default()
        }
    }

    /// The level-1 chunk around `C`, and its eight level-0 children.
    fn parent_at_c() -> ChunkKey {
        ChunkKey::containing_chunk(C, 1)
    }

    #[test]
    fn chunks_spawn_at_the_level_chunk_lod_wants_where_they_are() {
        let plan = plan_with(&two_levels(), &[camera(C, Vec3::NEG_Z)], &Occupied::new());

        assert!(plan.spawn.contains(&existing(C)), "level 0 at the camera");
        let far = C + IVec3::new(4, 0, 0);
        assert!(
            plan.spawn.contains(&ChunkKey::containing_chunk(far, 1)),
            "level 1 four chunks away: {:?}",
            plan.spawn
        );
        assert!(!plan.spawn.contains(&existing(far)));

        // The spawned chunks tile the space within the spawning distance.
        let mut covered: HashMap<IVec3, ChunkKey> = HashMap::new();
        for key in &plan.spawn {
            for x in 0..key.extent() {
                for y in 0..key.extent() {
                    for z in 0..key.extent() {
                        let position = key.position + IVec3::new(x, y, z);
                        if let Some(other) = covered.insert(position, *key) {
                            panic!("{key} and {other} overlap at {position}");
                        }
                    }
                }
            }
        }
        for position in within(C, 5) {
            assert!(covered.contains_key(&position), "{position} is not covered");
        }
    }

    #[test]
    fn range_is_measured_to_the_nearest_point_of_a_chunk() {
        let config = TestWorld {
            spawning_distance: 3,
            lod_bands: vec![(2, 0)],
            far_lod: 2,
            ..default()
        };
        // Four chunks wide; its nearest point is two chunks from the camera and
        // its centre four.
        let near_corner = ChunkKey::new(IVec3::new(12, 8, 8), 2);
        let far_corner = ChunkKey::new(IVec3::new(16, 8, 8), 2);

        let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &Occupied::new());
        assert!(
            plan.spawn.contains(&near_corner),
            "the chunk whose corner is in range spawns: {:?}",
            plan.spawn
        );
        assert!(!plan.spawn.contains(&far_corner));

        let occupied: Occupied = [near_corner, far_corner]
            .into_iter()
            .map(|key| (key, Occupancy::Open))
            .collect();
        let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &occupied);
        assert_eq!(plan.retire, vec![far_corner]);
    }

    #[test]
    fn a_chunk_is_split_once_the_finer_chunks_wanted_in_its_place_are_published() {
        let config = two_levels();
        let parent = parent_at_c();
        let children: Vec<_> = parent.children().collect();

        // The level-1 chunk is published; level 0 is wanted here.
        let mut occupied: Occupied = [(parent, Occupancy::Open)].into_iter().collect();
        let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &occupied);
        for child in &children {
            assert!(
                plan.spawn.contains(child),
                "{child} spawns: {:?}",
                plan.spawn
            );
        }
        assert!(plan.retire.is_empty(), "retired {:?}", plan.retire);

        // One child isn't published yet.
        for (i, child) in children.iter().enumerate() {
            let occupancy = if i == 3 {
                Occupancy::Unpublished
            } else {
                Occupancy::Open
            };
            occupied.insert(*child, occupancy);
        }
        let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &occupied);
        assert!(
            children.iter().all(|child| !plan.spawn.contains(child)),
            "spawned {:?}",
            plan.spawn
        );
        assert!(plan.retire.is_empty(), "retired {:?}", plan.retire);

        // Every child is published.
        occupied.insert(children[3], MIXED);
        let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &occupied);
        assert_eq!(plan.retire, vec![parent]);
    }

    #[test]
    fn extending_the_far_plane_during_a_split_reaches_children_behind_spawned_ones() {
        let parent = parent_at_c();
        let eye = C + IVec3::Z * 2;
        let mut occupied = level_0([eye], Occupancy::Open);
        occupied.insert(parent, MIXED);
        let mut config = TestWorld {
            despawn_out_of_view: true,
            min_despawn_distance: 0,
            spawning_rays: 0,
            max_spawn_per_frame: 1,
            hint_elsewhere: FillHint::Uniform(WorldVoxel::Air),
            ..default()
        };
        for key in parent.children() {
            if key.position.z > C.z {
                occupied.insert(key, Occupancy::Unpublished);
            } else {
                config.hinted.insert(key, FillHint::Unknown);
            }
        }
        let materials = MaterialTable::of_config(&config, 0);
        let mut memory = FloodMemory::default();
        let mut frame = |occupied: &Occupied, depth| {
            plan(
                &config,
                &materials,
                &[orthographic_camera(eye, Vec3::NEG_Z, 4.0, depth)],
                occupied.keys().copied(),
                occupied,
                0,
                &mut RayPoints::default(),
                &mut memory,
                &mut StdRng::seed_from_u64(1),
            )
        };
        let shallow = frame(&occupied, 24.0);
        assert!(shallow.spawn.is_empty());
        assert!(!shallow.retire.contains(&parent));

        // The near children publish as the far ones come into view.
        for child in parent.children().filter(|key| key.position.z > C.z) {
            occupied.insert(child, Occupancy::Opaque);
        }
        for _ in 0..10 {
            let plan = frame(&occupied, 96.0);
            assert!(plan.spawn.len() <= 1);
            if plan.retire.contains(&parent) {
                assert!(parent
                    .children()
                    .all(|key| occupied.occupancy(key).is_published()));
                return;
            }
            for key in plan.spawn {
                assert!(config.hinted.contains_key(&key));
                occupied.insert(key, Occupancy::Open);
            }
        }
        panic!("the parent still covers its children");
    }

    #[test]
    fn a_diagonal_view_waits_only_for_children_the_clipped_rays_reach() {
        let config = TestWorld {
            spawn_in_view: true,
            spawning_distance: 3,
            spawning_rays: 0,
            ..default()
        };
        let forward = (Vec3::X + Vec3::Z).normalize();
        let across = (Vec3::X - Vec3::Z).normalize();
        let position = Vec3::new(3.5, 0.5, 3.5) - 3.5 * forward - 0.5 * across;
        let transform = Transform::from_translation(position * CHUNK_SIZE_F)
            .looking_to(forward, Vec3::Y);
        let mut projection = OrthographicProjection {
            near: 0.0,
            far: 5.0 * CHUNK_SIZE_F,
            ..OrthographicProjection::default_3d()
        };
        projection.update(0.2 * CHUNK_SIZE_F, 0.2 * CHUNK_SIZE_F);
        let camera = CameraSnapshot::new(
            transform.compute_affine(),
            projection.get_clip_from_view(),
            UVec2::splat(100),
        );
        // The view crosses the parent diagonally. The rays end before x = 3
        // even though the view box overlaps the child at (3, 0, 3).
        let parent = ChunkKey::new(IVec3::new(2, 0, 2), 1);
        let mut occupied = level_0([parent.position], MIXED);
        occupied.insert(parent, MIXED);
        let partial = plan_with(&config, &[camera], &occupied);
        assert!(!partial.retire.contains(&parent));
        occupied.insert(existing(parent.position + IVec3::Z), MIXED);
        let complete = plan_with(&config, &[camera], &occupied);
        assert!(complete.retire.contains(&parent));
    }

    #[test]
    fn only_a_wall_in_front_of_the_near_plane_hides_a_replacement() {
        let camera = orthographic_camera(C, Vec3::NEG_Z, 0.5, 96.0);
        let child = existing(C - IVec3::Z * 3);
        let parent = child.parent();
        for rays in [0, 1] {
            let config = TestWorld {
                spawn_in_view: true,
                spawning_rays: rays,
                spawning_distance: 6,
                hint_elsewhere: FillHint::Uniform(WorldVoxel::Air),
                hinted: [(child, FillHint::Unknown)].into_iter().collect(),
                ..default()
            };
            let with_wall = |z| {
                let mut occupied = level_0([C + IVec3::Z * z], Occupancy::Opaque);
                occupied.insert(parent, MIXED);
                plan_with(&config, &[camera], &occupied)
            };
            let behind = with_wall(4);
            assert!(!behind.retire.contains(&parent));
            assert_eq!(behind.spawn.contains(&child), rays > 0);
            let in_front = with_wall(2);
            assert!(!in_front.spawn.contains(&child));
            assert!(in_front.retire.contains(&parent));
        }
    }

    #[test]
    fn a_merge_waits_for_a_chunk_a_ray_found_through_a_small_opening() {
        let eye = IVec3::new(9, 9, 10);
        let camera = orthographic_camera(eye, Vec3::NEG_Z, 8.0, 512.0);
        let parent = ChunkKey::new(IVec3::new(8, 8, 0), 2);
        let child = ChunkKey::new(parent.position, 1);
        let config = TestWorld {
            spawn_in_view: true,
            spawning_rays: 1,
            spawning_distance: 12,
            min_despawn_distance: 0,
            lod_bands: vec![(5, 0)],
            far_lod: 2,
            hinted: [(parent, FillHint::Unknown)].into_iter().collect(),
            hint_elsewhere: FillHint::Uniform(WorldVoxel::Air),
            ..default()
        };
        // The opening lines up with the centre of the viewport. The wall
        // hides the centre and corners of the parent.
        let mut occupied = Occupied::new();
        for x in 8..12 {
            for y in 8..12 {
                if (x, y) != (eye.x, eye.y) {
                    occupied.insert(existing(IVec3::new(x, y, 9)), Occupancy::Opaque);
                }
            }
        }
        occupied.insert(child, MIXED);

        let first = plan_with(&config, &[camera], &occupied);
        assert!(first.spawn.contains(&parent));
        assert!(!first.retire.contains(&child));
        occupied.insert(parent, Occupancy::Unpublished);
        assert!(!plan_with(&config, &[camera], &occupied)
            .retire
            .contains(&child));
        occupied.insert(parent, MIXED);
        assert!(plan_with(&config, &[camera], &occupied)
            .retire
            .contains(&child));
    }

    #[test]
    fn a_finer_chunk_the_policy_does_not_want_counts_as_covered() {
        let config = TestWorld {
            spawning_distance: 2,
            lod_bands: vec![(4, 0)],
            far_lod: 1,
            ..default()
        };
        // Level 0 is wanted everywhere in range; of this chunk's children, only
        // the one at its near corner is within the spawning distance.
        let parent = ChunkKey::new(C + IVec3::new(2, 0, 0), 1);
        let near_child = ChunkKey::new(C + IVec3::new(2, 0, 0), 0);

        let occupied: Occupied = [(parent, Occupancy::Open)].into_iter().collect();
        let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &occupied);
        assert!(plan.spawn.contains(&near_child));
        assert!(
            parent
                .children()
                .filter(|child| plan.spawn.contains(child))
                .count()
                == 1,
            "only the child in range spawns: {:?}",
            plan.spawn
        );
        assert!(plan.retire.is_empty(), "retired {:?}", plan.retire);

        let occupied: Occupied =
            [(parent, Occupancy::Open), (near_child, Occupancy::Open)]
                .into_iter()
                .collect();
        let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &occupied);
        assert_eq!(plan.retire, vec![parent]);
    }

    /// Level 0 nearer than 3 chunks, level 1 nearer than 6, level 2 beyond.
    fn three_levels() -> TestWorld {
        TestWorld {
            spawning_distance: 12,
            lod_bands: vec![(3, 0), (6, 1)],
            far_lod: 2,
            ..default()
        }
    }

    #[test]
    fn a_chunk_stays_until_the_finer_chunks_it_is_waiting_for_are_published() {
        let config = three_levels();
        // A corner of a level-2 chunk, which is also a corner of a level-1 chunk.
        let at_camera = IVec3::splat(20);
        let cameras = [camera(at_camera, Vec3::NEG_Z)];
        let parent = ChunkKey::containing_chunk(at_camera, 2);
        let child = ChunkKey::containing_chunk(at_camera, 1);

        // The camera moved while the level-1 chunks generated, so level 0 is
        // now wanted around it. The level-1 chunks cover their parent, but the
        // parent doesn't cover the level-1 chunk around the camera, since the
        // policy wants neither.
        let mut occupied: Occupied = parent.children().map(|k| (k, MIXED)).collect();
        occupied.insert(parent, MIXED);

        let is_covered = |occupied: &Occupied, position: IVec3| {
            (0..=MAX_LOD_LEVEL).any(|lod_level| {
                occupied
                    .get(&ChunkKey::containing_chunk(position, lod_level))
                    .is_some_and(|occupancy| occupancy.is_published())
            })
        };

        let mut unpublished: Vec<ChunkKey> = Vec::new();
        let mut child_retired_at = None;
        for frame in 0..10 {
            let plan = plan_with(&config, &cameras, &occupied);
            if frame == 0 {
                assert!(plan.retire.contains(&parent), "{:?}", plan.retire);
                assert!(!plan.retire.contains(&child), "{:?}", plan.retire);
            }
            if child_retired_at.is_none() && plan.retire.contains(&child) {
                child_retired_at = Some(frame);
            }
            for key in plan.retire {
                occupied.remove(&key);
            }
            for x in 0..parent.extent() {
                for y in 0..parent.extent() {
                    for z in 0..parent.extent() {
                        let position = parent.position + IVec3::new(x, y, z);
                        assert!(
                            is_covered(&occupied, position),
                            "frame {frame}: a hole opened at {position}"
                        );
                    }
                }
            }
            for key in unpublished.drain(..) {
                occupied.insert(key, MIXED);
            }
            for key in plan.spawn {
                occupied.insert(key, Occupancy::Unpublished);
                unpublished.push(key);
            }
        }
        assert!(
            child_retired_at.is_some(),
            "the level-1 chunk retires once level 0 is published"
        );

        // With the camera still, the chunks have settled.
        let settled = plan_with(&config, &cameras, &occupied);
        assert!(settled.spawn.is_empty(), "spawned {:?}", settled.spawn);
        assert!(settled.retire.is_empty(), "retired {:?}", settled.retire);
    }

    /// The chunks that exist, and the ones among them that are retiring.
    struct WithRetiring<'a> {
        occupied: &'a Occupied,
        retiring: Vec<ChunkKey>,
    }

    impl ChunkLookup for WithRetiring<'_> {
        fn covering(&self, chunk_position: IVec3) -> Option<(ChunkKey, Occupancy)> {
            self.occupied.covering(chunk_position)
        }

        fn occupancy(&self, key: ChunkKey) -> Occupancy {
            self.occupied.occupancy(key)
        }

        fn is_retiring(&self, key: ChunkKey) -> bool {
            self.retiring.contains(&key)
        }

        fn coarsest_level(&self) -> LodLevel {
            self.occupied.coarsest_level()
        }

        fn edits_reach(&self, key: ChunkKey) -> bool {
            self.occupied.edits_reach(key)
        }
    }

    fn plan_with_retiring(
        config: &TestWorld,
        occupied: &Occupied,
        retiring: ChunkKey,
    ) -> StreamingPlan {
        let lookup = WithRetiring {
            occupied,
            retiring: vec![retiring],
        };
        // The retiring chunk is left out, as its fate is already decided.
        plan(
            config,
            &MaterialTable::of_config(config, 0),
            &[camera(C, Vec3::NEG_Z)],
            occupied.keys().copied().filter(|key| *key != retiring),
            &lookup,
            0,
            &mut RayPoints::default(),
            &mut FloodMemory::default(),
            &mut StdRng::seed_from_u64(1),
        )
    }

    #[test]
    fn a_retiring_parent_does_not_cover_the_chunks_it_would_replace() {
        let config = TestWorld {
            far_lod: 1,
            ..default()
        };
        let parent = parent_at_c();
        let mut occupied: Occupied =
            parent.children().map(|child| (child, MIXED)).collect();
        occupied.insert(parent, MIXED);

        let plan = plan_with_retiring(&config, &occupied, parent);

        assert!(plan.retire.is_empty(), "retired {:?}", plan.retire);
    }

    #[test]
    fn a_retiring_child_does_not_cover_its_parent() {
        let config = two_levels();
        let parent = parent_at_c();
        let children: Vec<_> = parent.children().collect();
        let mut occupied: Occupied =
            children.iter().map(|child| (*child, MIXED)).collect();
        occupied.insert(parent, MIXED);

        let plan = plan_with_retiring(&config, &occupied, children[0]);

        assert!(plan.retire.is_empty(), "retired {:?}", plan.retire);
    }

    // --- Chunks hidden behind solid ones ---------------------------------------

    /// Level 0 nearer than 30 chunks and level 2 beyond, with spawning in view.
    fn near_level_0_in_view() -> TestWorld {
        TestWorld {
            spawning_distance: 40,
            spawn_in_view: true,
            lod_bands: vec![(30, 0)],
            far_lod: 2,
            spawning_rays: 200,
            ..default()
        }
    }

    /// A level-2 chunk whose top row, row 11, has a surface, with solid chunks
    /// below it, and a camera above it looking down.
    fn chunk_below_camera() -> (ChunkKey, CameraSnapshot) {
        (
            ChunkKey::new(IVec3::new(8, 8, 8), 2),
            camera(
                IVec3::new(10, 20, 10),
                Vec3::new(0.02, -1.0, 0.01).normalize(),
            ),
        )
    }

    /// Air above row 11, a surface in it, and chunks that are `below` under
    /// it, except for the shaft of chunks in `opening`, whose air joins every
    /// face.
    fn surface_with_opening(
        key: ChunkKey,
        opening: Option<IVec2>,
        below: Occupancy,
    ) -> Occupancy {
        let in_opening = opening
            .is_some_and(|opening| key.lod_level == 0 && key.position.xz() == opening);
        if key.position.y >= 12 {
            Occupancy::Open
        } else if key.position.y + key.extent() <= 11 && !in_opening {
            below
        } else {
            MIXED
        }
    }

    /// What lies under the surface: opaque chunks, and chunks whose air runs
    /// along their top, out to their sides but not down to their bottom.
    fn below_the_surface() -> [Occupancy; 2] {
        let [low_x, high_x, _, high_y, low_z, high_z] = FACES;
        let sealed = Passages::touching(&[high_y, low_x, high_x, low_z, high_z]);
        [Occupancy::Opaque, Occupancy::Mixed(sealed)]
    }

    /// Plans `frames` frames in which every spawned chunk publishes at once and
    /// every retired chunk goes away, until `coarse` retires. Returns the frame
    /// it retired in, if it did.
    fn run_until_retired(
        occupied: &mut Occupied,
        coarse: ChunkKey,
        cameras: &[CameraSnapshot],
        opening: Option<IVec2>,
        below: Occupancy,
        frames: usize,
    ) -> Option<usize> {
        let config = near_level_0_in_view();
        let mut points = RayPoints::default();
        let mut rng = StdRng::seed_from_u64(7);
        for frame in 0..frames {
            let keys: Vec<_> = occupied.keys().copied().collect();
            let plan = plan(
                &config,
                &MaterialTable::of_config(&config, 0),
                cameras,
                keys,
                &*occupied,
                1000,
                &mut points,
                &mut FloodMemory::default(),
                &mut rng,
            );
            for key in plan.spawn {
                occupied.insert(key, surface_with_opening(key, opening, below));
            }
            let retired = plan.retire.contains(&coarse);
            for key in plan.retire {
                occupied.remove(&key);
            }
            if retired {
                return Some(frame);
            }
        }
        None
    }

    #[test]
    fn a_coarse_chunk_retires_without_waiting_for_finer_chunks_hidden_behind_solid_ones()
    {
        for below in below_the_surface() {
            let (coarse, camera) = chunk_below_camera();
            let cameras = [camera];
            let mut occupied: Occupied =
                [(coarse, surface_with_opening(coarse, None, below))]
                    .into_iter()
                    .collect();

            let retired =
                run_until_retired(&mut occupied, coarse, &cameras, None, below, 400);

            assert!(
                retired.is_some(),
                "the coarse chunk over {below:?} never retired"
            );
            let row = |y: i32| {
                (8..12)
                    .flat_map(|x| (8..12).map(move |z| IVec3::new(x, y, z)))
                    .filter(|&position| occupied.contains_key(&existing(position)))
                    .count()
            };
            assert_eq!(row(11), 16, "the surface is published at level 0");
            assert_eq!(row(9), 0, "a chunk is spawned behind a row of {below:?}");

            // With the camera still, the chunks have settled.
            let config = near_level_0_in_view();
            let mut points = RayPoints::default();
            let mut rng = StdRng::seed_from_u64(8);
            for _ in 0..50 {
                let keys: Vec<_> = occupied.keys().copied().collect();
                let plan = plan(
                    &config,
                    &MaterialTable::of_config(&config, 0),
                    &cameras,
                    keys,
                    &occupied,
                    1000,
                    &mut points,
                    &mut FloodMemory::default(),
                    &mut rng,
                );
                assert!(plan.retire.is_empty(), "retired {:?}", plan.retire);
                assert!(
                    !plan.spawn.contains(&coarse),
                    "the coarse chunk over {below:?} spawned again"
                );
                for key in plan.spawn {
                    assert!(
                        key.position.y >= 10,
                        "{key} spawned behind a row of {below:?}"
                    );
                    occupied.insert(key, surface_with_opening(key, None, below));
                }
            }
        }
    }

    #[test]
    fn a_coarse_chunk_waits_for_finer_chunks_seen_through_an_opening_in_the_solid_ones() {
        for below in below_the_surface() {
            let (coarse, camera) = chunk_below_camera();
            let cameras = [camera];
            let opening = IVec2::new(10, 10);
            let below_opening = existing(IVec3::new(10, 9, 10));
            // Rows 10 and 11 are published, with the opening in row 10.
            let mut occupied: Occupied = [(coarse, MIXED)].into_iter().collect();
            for y in 10..12 {
                for x in 8..12 {
                    for z in 8..12 {
                        let key = existing(IVec3::new(x, y, z));
                        occupied
                            .insert(key, surface_with_opening(key, Some(opening), below));
                    }
                }
            }

            let plan_now = plan_with(&near_level_0_in_view(), &cameras, &occupied);
            assert!(
                !plan_now.retire.contains(&coarse),
                "retired with a chunk visible through the opening in {below:?} still missing"
            );

            // A chunk beside the shaft under the opening shows only through a
            // patch of the view a few pixels across. The coarse chunk waits
            // for a ray to fall in that patch, which can take many hundreds of
            // frames.
            let retired = run_until_retired(
                &mut occupied,
                coarse,
                &cameras,
                Some(opening),
                below,
                2000,
            );
            assert!(
                retired.is_some(),
                "the coarse chunk over {below:?} never retired"
            );
            assert!(
                occupied.contains_key(&below_opening),
                "the coarse chunk retired before the chunk below the opening in {below:?} spawned"
            );
        }
    }

    #[test]
    fn a_chunk_in_the_protected_radius_is_waited_for_even_behind_solid_ones() {
        let config = TestWorld {
            min_despawn_distance: 2,
            ..two_levels()
        };
        let parent = parent_at_c();
        // Every chunk but one of the children is solid, around the missing one.
        let missing = parent.children().next().unwrap();
        let mut occupied: Occupied = within(C, 4)
            .into_iter()
            .map(|position| (existing(position), Occupancy::Opaque))
            .collect();
        occupied.remove(&missing);
        occupied.insert(parent, MIXED);

        let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &occupied);

        assert!(!plan.retire.contains(&parent), "retired {:?}", plan.retire);
    }

    #[test]
    fn a_chunk_retires_when_the_coarser_chunk_wanted_in_its_place_is_hidden() {
        let config = TestWorld {
            spawning_distance: 12,
            far_lod: 1,
            spawn_in_view: true,
            min_despawn_distance: 0,
            ..default()
        };
        let cam = IVec3::new(10, 10, 20);
        let cameras = [camera(cam, Vec3::NEG_Z)];
        // Level 0 chunks, with a wall of level-1 solid chunks between them and
        // the camera, and the parent wanted in their place missing.
        let parent = ChunkKey::new(IVec3::new(10, 10, 8), 1);
        let child = parent.children().next().unwrap();
        let mut occupied: Occupied = [(child, MIXED)].into_iter().collect();
        for x in (0..20).step_by(2) {
            for y in (0..20).step_by(2) {
                occupied
                    .insert(ChunkKey::new(IVec3::new(x, y, 14), 1), Occupancy::Opaque);
            }
        }

        let plan = plan_with(&config, &cameras, &occupied);
        assert!(plan.retire.contains(&child), "retired {:?}", plan.retire);

        // With the wall gone, the camera can see the parent, so it is waited for.
        occupied.retain(|key, _| *key == child);
        let plan = plan_with(&config, &cameras, &occupied);
        assert!(!plan.retire.contains(&child), "retired {:?}", plan.retire);
    }

    #[test]
    fn chunks_are_merged_once_the_coarser_chunk_wanted_in_their_place_is_published() {
        let config = TestWorld {
            far_lod: 1,
            ..default()
        };
        let parent = parent_at_c();
        let children: Vec<_> = parent.children().collect();

        // The level-0 chunks are published; level 1 is wanted everywhere.
        let mut occupied: Occupied =
            children.iter().map(|child| (*child, MIXED)).collect();
        let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &occupied);
        assert!(plan.spawn.contains(&parent), "spawned {:?}", plan.spawn);
        assert!(plan.retire.is_empty(), "retired {:?}", plan.retire);

        occupied.insert(parent, Occupancy::Unpublished);
        let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &occupied);
        assert!(plan.retire.is_empty(), "retired {:?}", plan.retire);

        occupied.insert(parent, MIXED);
        let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &occupied);
        let retired: HashSet<_> = plan.retire.iter().copied().collect();
        assert_eq!(retired, children.iter().copied().collect());
    }

    #[test]
    fn chunk_lod_is_told_the_level_a_position_has() {
        let config = TestWorld {
            sticky_lod: true,
            ..two_levels()
        };
        let parent = parent_at_c();

        // Level 0 would be wanted here, but `chunk_lod` keeps the level the
        // chunk has, so nothing replaces it.
        let occupied: Occupied = [(parent, Occupancy::Open)].into_iter().collect();
        let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &occupied);
        assert!(
            plan.spawn
                .iter()
                .all(|key| ChunkKey::containing_chunk(key.position, 1) != parent),
            "spawned inside the kept chunk: {:?}",
            plan.spawn
        );
        assert!(plan.retire.is_empty(), "retired {:?}", plan.retire);
    }

    #[test]
    fn rays_find_chunks_at_the_level_wanted_where_they_are() {
        let config = TestWorld {
            spawning_distance: 6,
            spawn_in_view: true,
            lod_bands: vec![(2, 0)],
            far_lod: 1,
            ..default()
        };

        let plan = plan_with(&config, &[camera(C, Vec3::NEG_Z)], &air_around(C));

        // Two chunks ahead is beyond the level-0 band, but the level-1 chunk
        // there reaches back to one chunk ahead, so it is split.
        let ahead = C + IVec3::new(0, 0, -2);
        assert!(plan.spawn.contains(&existing(ahead)), "{:?}", plan.spawn);
        // The level-1 chunk four chunks ahead is all beyond the band.
        let far_ahead = C + IVec3::new(0, 0, -4);
        assert!(
            plan.spawn
                .contains(&ChunkKey::containing_chunk(far_ahead, 1)),
            "the level-1 chunk four chunks ahead spawns: {:?}",
            plan.spawn
        );
        assert!(!plan.spawn.contains(&existing(far_ahead)));
    }

    // --- Streaming reach ----------------------------------------------------

    /// Returns the streaming reach of `config` for cameras at the centres of
    /// `cameras`.
    fn reach_of(config: TestWorld, cameras: &[IVec3]) -> StreamingReach {
        let cameras: Vec<_> = cameras
            .iter()
            .map(|&chunk| camera(chunk, Vec3::NEG_Z))
            .collect();
        StreamingReach::new(Arc::new(config), &cameras)
    }

    fn chunk_at(position: IVec3) -> VoxelRange {
        VoxelRange::of_chunk(existing(position))
    }

    /// Returns a world with level 0 within two chunks of the camera, and
    /// level 1 beyond.
    fn two_bands() -> TestWorld {
        TestWorld {
            spawning_distance: 4,
            lod_bands: vec![(2, 0)],
            far_lod: 1,
            ..default()
        }
    }

    #[test]
    fn the_reach_holds_the_spawning_distance_at_the_level_chunk_lod_wants() {
        let reach = reach_of(two_bands(), &[C]);

        assert_eq!(reach.finest_level_in(chunk_at(C)), Some(0));
        assert_eq!(reach.finest_level_in(chunk_at(C + IVec3::X)), Some(0));
        assert_eq!(reach.finest_level_in(chunk_at(C + 3 * IVec3::X)), Some(1));
        assert_eq!(reach.finest_level_in(chunk_at(C + 4 * IVec3::Y)), Some(1));
        assert_eq!(
            reach.finest_level_in(chunk_at(C + IVec3::new(4, 1, 0))),
            None
        );
        assert_eq!(reach.finest_level_in(chunk_at(C + 50 * IVec3::X)), None);
    }

    #[test]
    fn the_finest_level_in_a_range_is_the_finest_anywhere_in_it() {
        let reach = reach_of(two_bands(), &[C]);
        let voxel = |chunk: IVec3| chunk * CHUNK_SIZE_I;

        // From three chunks out to far beyond the spawning distance.
        let far = VoxelRange::new(voxel(C + 3 * IVec3::X), voxel(C + 100 * IVec3::ONE));
        assert_eq!(reach.finest_level_in(far), Some(1));
        // From far behind the camera to three chunks ahead of it.
        let through =
            VoxelRange::new(voxel(C - 100 * IVec3::ONE), voxel(C + 3 * IVec3::ONE));
        assert_eq!(reach.finest_level_in(through), Some(0));
        assert_eq!(reach.finest_level_in(VoxelRange::EVERYTHING), Some(0));
    }

    #[test]
    fn an_empty_range_is_out_of_reach() {
        let reach = reach_of(two_bands(), &[C]);
        let at_camera = C * CHUNK_SIZE_I;

        assert_eq!(
            reach.finest_level_in(VoxelRange::new(at_camera, at_camera)),
            None
        );
        assert!(!reach.still_reaches(VoxelRange::new(at_camera, at_camera), 1));
    }

    #[test]
    fn something_held_leaves_only_past_the_retire_margin() {
        let reach = reach_of(
            TestWorld {
                spawning_distance: 3,
                ..default()
            },
            &[C],
        );

        // Squared distances of 10 and 11 chunks, past the spawning distance
        // of 3 and either side of the retire margin of 1.
        let in_margin = chunk_at(C + IVec3::new(3, 1, 0));
        let past_margin = chunk_at(C + IVec3::new(3, 1, 1));
        assert_eq!(reach.finest_level_in(in_margin), None);
        assert!(reach.still_reaches(in_margin, 0));
        assert!(!reach.still_reaches(past_margin, 0));
        assert!(reach.still_reaches(chunk_at(C), 0));
    }

    #[test]
    fn something_held_leaves_once_only_coarser_levels_are_wanted() {
        let reach = reach_of(two_bands(), &[C]);
        let level_1_band = chunk_at(C + 3 * IVec3::X);

        assert!(!reach.still_reaches(level_1_band, 0));
        assert!(reach.still_reaches(level_1_band, 1));
        assert!(reach.still_reaches(level_1_band, 2));
    }

    #[test]
    fn the_leaving_test_asks_chunk_lod_about_the_held_level() {
        let reach = reach_of(
            TestWorld {
                sticky_lod: true,
                ..two_bands()
            },
            &[C],
        );
        let level_1_band = chunk_at(C + 3 * IVec3::X);

        // `chunk_lod` keeps the level it is told is held, so level 0 stays.
        assert_eq!(reach.finest_level_in(level_1_band), Some(1));
        assert!(reach.still_reaches(level_1_band, 0));
    }

    #[test]
    fn the_reach_answers_for_the_nearest_of_several_cameras() {
        let other = C + 20 * IVec3::X;
        let reach = reach_of(two_bands(), &[C, other]);

        assert_eq!(reach.finest_level_in(chunk_at(other + IVec3::Y)), Some(0));
        assert_eq!(reach.finest_level_in(chunk_at(C + 10 * IVec3::X)), None);
    }

    #[test]
    fn the_bounds_cover_the_spawning_distance_around_every_camera() {
        let other = C + IVec3::new(20, -5, 0);
        let reach = reach_of(two_bands(), &[C, other]);

        assert_eq!(
            reach.bounds(),
            Some(VoxelRange::new(
                IVec3::new(6, 1, 6) * CHUNK_SIZE_I,
                IVec3::new(35, 15, 15) * CHUNK_SIZE_I,
            ))
        );
    }

    #[test]
    fn an_orthographic_cameras_reach_covers_its_view_box() {
        let config = TestWorld {
            spawning_distance: 2,
            lod_bands: vec![(3, 0)],
            far_lod: 1,
            ..default()
        };
        let perspective =
            StreamingReach::new(Arc::new(config.clone()), &[camera(C, Vec3::NEG_Z)]);
        let camera = orthographic_camera(C, Vec3::NEG_Z, 16.0, 10_000.0);
        let reach = StreamingReach::new(Arc::new(config), &[camera]);

        // Each chunk the camera spawns is in reach, the farthest corner too.
        let bounds = reach.bounds().unwrap();
        for position in in_rectangle(C, 16.0, 2) {
            let range = chunk_at(position);
            assert!(
                reach.finest_level_in(range).is_some(),
                "{} out of reach",
                position - C
            );
            assert!(
                bounds.min.cmple(range.min).all() && bounds.max.cmpge(range.max).all(),
                "{} out of bounds",
                position - C
            );
        }
        // Eight chunks off to the side, which a perspective camera doesn't reach.
        let side = chunk_at(C + 8 * IVec3::X);
        assert_eq!(perspective.finest_level_in(side), None);
        assert_eq!(reach.distance_to(side), Some(7.5 * CHUNK_SIZE_F));
        // The levels out there are planned for.
        assert_eq!(perspective.coarsest_level(), 0);
        assert_eq!(reach.coarsest_level(), 1);
    }

    #[test]
    fn a_narrow_orthographic_view_still_reaches_the_spawning_distance() {
        let camera = orthographic_camera(C, Vec3::NEG_Z, 1.0, 10_000.0);
        let reach = StreamingReach::new(Arc::new(two_bands()), &[camera]);

        assert!(reach.finest_level_in(chunk_at(C + 4 * IVec3::X)).is_some());
        assert!(reach.finest_level_in(chunk_at(C + 4 * IVec3::Y)).is_some());
    }

    #[test]
    fn with_no_camera_nothing_is_in_reach() {
        let reach = reach_of(two_bands(), &[]);

        assert_eq!(reach.bounds(), None);
        assert_eq!(reach.finest_level_in(VoxelRange::EVERYTHING), None);
        assert!(!reach.still_reaches(VoxelRange::EVERYTHING, 0));
    }

    // --- The flood memory -----------------------------------------------------

    /// A small world of general content, in rows of chunks along y: rock below
    /// row 8, a band of mixed chunks in rows 8 and 9, air above, and floating
    /// mixed chunks in row 12 over the first two of every four chunks along x
    /// and z. Its fill hints declare every chunk, at any level, that is all
    /// air or all rock, as `IslandsLodWorld` of the bench does.
    fn floating_chunks(key: ChunkKey) -> FillHint<u8> {
        let reaches_columns = |min: i32, extent: i32| {
            extent >= 4 || (min..min + extent).any(|chunk| chunk.rem_euclid(4) < 2)
        };
        let (min, extent) = (key.position, key.extent());
        let (bottom, top) = (min.y, min.y + extent);
        if top <= 8 {
            return FillHint::Uniform(WorldVoxel::Solid(1));
        }
        let band = bottom < 10 && top > 8;
        let floating = bottom <= 12
            && top > 12
            && reaches_columns(min.x, extent)
            && reaches_columns(min.z, extent);
        if band || floating {
            FillHint::Unknown
        } else {
            FillHint::Uniform(WorldVoxel::Air)
        }
    }

    /// The occupancy a chunk of `config` publishes with: that of its fill hint,
    /// or opaque in places where it has none.
    fn published(config: &TestWorld, key: ChunkKey) -> Occupancy {
        match config.generator().fill_hint(key) {
            FillHint::Uniform(WorldVoxel::Solid(_)) => Occupancy::Opaque,
            FillHint::Uniform(_) => Occupancy::Open,
            FillHint::Unknown => MIXED,
        }
    }

    /// Streams `config` with a camera at each of `path` in turn, then for
    /// `rest` plans more at the last one. Each spawned chunk publishes at once,
    /// and each retired chunk goes. With `remember`, one flood memory carries
    /// from plan to plan; without it, each plan floods afresh, as before the
    /// memory. Returns the chunks that exist at the end.
    fn stream(
        config: &TestWorld,
        path: &[Vec<CameraSnapshot>],
        rest: usize,
        remember: bool,
    ) -> HashSet<ChunkKey> {
        let materials = MaterialTable::of_config(config, 0);
        let mut occupied = Occupied::new();
        let mut points = RayPoints::default();
        let mut memory = FloodMemory::default();
        let mut rng = StdRng::seed_from_u64(3);
        let last = path.last().expect("a path");
        for cameras in path.iter().chain(std::iter::repeat_n(last, rest)) {
            if !remember {
                memory = FloodMemory::default();
            }
            let keys: Vec<_> = occupied.keys().copied().collect();
            let plan = plan(
                config,
                &materials,
                cameras,
                keys,
                &occupied,
                1000,
                &mut points,
                &mut memory,
                &mut rng,
            );
            for key in plan.spawn {
                occupied.insert(key, published(config, key));
            }
            for key in plan.retire {
                occupied.remove(&key);
            }
        }
        occupied.into_keys().collect()
    }

    /// Plans with `memory` for a camera at `C` looking along -z, with
    /// `occupied` as the chunks that exist, and counts the fill hints the plan
    /// asked for.
    fn plan_counting_hints(
        config: &TestWorld,
        occupied: &Occupied,
        memory: &mut FloodMemory,
    ) -> (StreamingPlan, usize) {
        config.hint_calls.store(0, Ordering::Relaxed);
        let plan = plan(
            config,
            &MaterialTable::of_config(config, 0),
            &[camera(C, Vec3::NEG_Z)],
            occupied.keys().copied(),
            occupied,
            0,
            &mut RayPoints::default(),
            memory,
            &mut StdRng::seed_from_u64(1),
        );
        (plan, config.hint_calls.load(Ordering::Relaxed))
    }

    #[test]
    fn with_the_cameras_still_the_flood_fill_crosses_each_hinted_chunk_once() {
        let config = TestWorld {
            spawning_distance: 6,
            spawning_rays: 1,
            hint_elsewhere: FillHint::Uniform(WorldVoxel::Air),
            ..default()
        };
        let mut memory = FloodMemory::default();
        let (first, first_hints) =
            plan_counting_hints(&config, &Occupied::new(), &mut memory);
        let occupied: Occupied = first
            .spawn
            .iter()
            .map(|&key| (key, Occupancy::Open))
            .collect();

        let (second, second_hints) = plan_counting_hints(&config, &occupied, &mut memory);

        assert!(second.spawn.is_empty(), "spawned {:?}", second.spawn);
        assert!(
            second_hints * 20 < first_hints,
            "the second plan asked for {second_hints} fill hints, the first {first_hints}"
        );
    }

    #[test]
    fn forgetting_hints_reaches_a_chunk_beyond_the_spawned_camera_chunk() {
        let mut config = TestWorld {
            min_despawn_distance: 0,
            spawning_rays: 0,
            hint_elsewhere: FillHint::Uniform(WorldVoxel::Air),
            ..default()
        };
        let mut memory = FloodMemory::default();
        let (first, _) = plan_counting_hints(&config, &Occupied::new(), &mut memory);
        assert_eq!(first.spawn, vec![existing(C)]);
        let occupied = [(existing(C), Occupancy::Open)].into_iter().collect();

        let changed = existing(C + IVec3::X * 2);
        config.hinted.insert(changed, FillHint::Unknown);
        memory.forget();
        let (second, _) = plan_counting_hints(&config, &occupied, &mut memory);

        assert_eq!(second.spawn, vec![changed]);
    }

    #[test]
    fn zooming_out_an_orthographic_camera_reaches_past_previously_crossed_air() {
        let far = existing(C + IVec3::X * 4);
        let config = TestWorld {
            min_despawn_distance: 0,
            spawning_rays: 0,
            hint_elsewhere: FillHint::Uniform(WorldVoxel::Air),
            hinted: [(far, FillHint::Unknown)].into_iter().collect(),
            ..default()
        };
        let narrow = orthographic_camera(C, Vec3::NEG_Z, 6.0, 10_000.0);
        let wide = orthographic_camera(C, Vec3::NEG_Z, 10.0, 10_000.0);

        let streamed = stream(&config, &[vec![narrow], vec![wide]], 1, true);

        assert!(streamed.contains(&far));
    }

    #[test]
    fn a_voxel_edit_spawns_a_hinted_chunk_the_flood_fill_crossed_before() {
        let config = TestWorld {
            spawning_distance: 6,
            hint_elsewhere: FillHint::Uniform(WorldVoxel::Air),
            ..default()
        };
        // Behind the camera, where no ray goes.
        let edited = existing(C + IVec3::new(0, 0, 3));
        let mut memory = FloodMemory::default();
        let (first, _) = plan_counting_hints(&config, &Occupied::new(), &mut memory);
        assert!(!first.spawn.contains(&edited));
        let occupied: Occupied = first
            .spawn
            .iter()
            .map(|&key| (key, Occupancy::Open))
            .collect();
        let lookup = WithEdits {
            occupied: &occupied,
            edited: vec![edited],
        };

        memory.note_edited([edited.position]);
        let second = plan(
            &config,
            &MaterialTable::of_config(&config, 0),
            &[camera(C, Vec3::NEG_Z)],
            occupied.keys().copied(),
            &lookup,
            0,
            &mut RayPoints::default(),
            &mut memory,
            &mut StdRng::seed_from_u64(1),
        );

        assert_eq!(second.spawn, vec![edited]);
    }

    #[test]
    fn a_moving_camera_still_spawns_out_of_view_chunks_past_hinted_ones_it_crossed() {
        // Behind the camera, where no ray goes, and out of range until the
        // camera backs towards it, a chunk with no hint in hinted air. The
        // flood fill crossed the hinted chunks around it before it came into
        // range, and more of them than one plan crosses again.
        let far = C + IVec3::new(0, 0, 9);
        let config = TestWorld {
            spawning_distance: 8,
            hint_elsewhere: FillHint::Uniform(WorldVoxel::Air),
            hinted: [(existing(far), FillHint::Unknown)].into_iter().collect(),
            ..default()
        };
        assert!(within(C, 8).len() > 2 * RECROSSED_PER_PLAN);
        let path: Vec<_> = [0, 0, 1, 2]
            .map(|z| vec![camera(C + IVec3::new(0, 0, z), Vec3::NEG_Z)])
            .to_vec();

        let rest = within(C, 8).len() / RECROSSED_PER_PLAN + 1;
        let streamed = stream(&config, &path, rest, true);

        assert!(streamed.contains(&existing(far)));
    }

    #[test]
    fn under_a_spawn_cap_the_flood_fill_still_spawns_every_chunk_past_hinted_ones() {
        let uncapped = TestWorld {
            spawning_distance: 6,
            hint_rule: Some(floating_chunks),
            ..default()
        };
        let capped = TestWorld {
            max_spawn_per_frame: 5,
            ..uncapped.clone()
        };
        let path = vec![vec![camera(C, Vec3::NEG_Z)]];

        let remembered = stream(&capped, &path, 200, true);

        // A flood fill afresh each plan stops at the chunks spawned since the
        // last plan, so under the cap it loses the band chunks below those it
        // spawned first. The memory starts again where the cap stopped it, so
        // it spawns what one plan without the cap spawns.
        let afresh_capped = stream(&capped, &path, 200, false);
        let afresh_uncapped = stream(&uncapped, &path, 200, false);
        assert!(
            remembered.is_superset(&afresh_capped),
            "missing {:?}",
            afresh_capped.difference(&remembered).collect::<Vec<_>>()
        );
        assert_eq!(remembered, afresh_uncapped);
    }

    /// Solid below y = 5, mixed from 5 to 10, and air above. The band chunks
    /// from y = 6 to 8 touch no chunk that a fill hint stands for.
    fn thick_band(key: ChunkKey) -> FillHint<u8> {
        let (bottom, top) = (key.position.y, key.position.y + key.extent());
        if top <= 5 {
            FillHint::Uniform(WorldVoxel::Solid(1))
        } else if bottom < 10 {
            FillHint::Unknown
        } else {
            FillHint::Uniform(WorldVoxel::Air)
        }
    }

    #[test]
    fn under_a_spawn_cap_the_flood_fill_still_spawns_chunks_it_reaches_only_past_spawned_ones(
    ) {
        let uncapped = TestWorld {
            spawning_distance: 6,
            hint_rule: Some(thick_band),
            ..default()
        };
        let capped = TestWorld {
            max_spawn_per_frame: 5,
            ..uncapped.clone()
        };
        let path = vec![vec![camera(C, Vec3::NEG_Z)]];

        // The cap stops the flood fill after the first band chunks it spawns.
        // Those chunks stop the next flood fill, so it starts from their
        // neighbours instead.
        let remembered = stream(&capped, &path, 400, true);

        let afresh_uncapped = stream(&uncapped, &path, 1, false);
        assert_eq!(remembered, afresh_uncapped);
    }

    #[test]
    fn the_flood_memory_streams_the_chunks_a_flood_fill_afresh_each_plan_streams() {
        let lod = TestWorld {
            spawning_distance: 8,
            lod_bands: vec![(3, 0), (6, 1)],
            far_lod: 2,
            hint_rule: Some(floating_chunks),
            ..default()
        };
        let in_view = TestWorld {
            despawn_out_of_view: true,
            ..lod.clone()
        };
        // Flying along x, turning, and two cameras apart.
        let flying: Vec<_> = (0..12)
            .map(|x| vec![camera(C + IVec3::new(x, 0, 0), Vec3::NEG_Z)])
            .collect();
        let turning: Vec<_> = (0..12)
            .map(|step| {
                let angle = step as f32 * 0.5;
                let direction = Vec3::new(angle.sin(), -0.2, -angle.cos());
                vec![camera(C, direction)]
            })
            .collect();
        let two: Vec<_> = (0..12)
            .map(|x| {
                vec![
                    camera(C + IVec3::new(x, 0, 0), Vec3::NEG_Z),
                    camera(C + IVec3::new(-6, 2, 4), Vec3::X),
                ]
            })
            .collect();

        for (config, path, name) in [
            (&lod, &flying, "flying"),
            (&lod, &turning, "turning"),
            (&lod, &two, "two cameras"),
            (&in_view, &flying, "flying, in view only"),
            (&in_view, &turning, "turning, in view only"),
        ] {
            let remembered = stream(config, path, 60, true);
            let afresh = stream(config, path, 60, false);

            let missing: Vec<_> = afresh.difference(&remembered).collect();
            let extra: Vec<_> = remembered.difference(&afresh).collect();
            assert!(
                missing.is_empty() && extra.is_empty(),
                "{name}: missing {missing:?}, extra {extra:?}"
            );
        }
    }
}
