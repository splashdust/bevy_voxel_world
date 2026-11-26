//! Blended order
//!
//! This module keeps the blended faces of each chunk drawing back to front,
//! under `BlendedOrder::Sorted`. A blended face shows what drew before it
//! through it, so a pane has to draw after every pane behind it. Bevy sorts
//! blended entities by the centre of their bounds, never the triangles inside
//! one mesh, so the order inside the blended mesh of a chunk comes from the
//! index buffer that this module writes.
//!
//! The chunk task classifies the blended mesh it makes with [`order_blended`]:
//!
//! - A mesh whose faces all face one way, or two opposite ways, takes one
//!   order that holds from every camera position: back to front by plane
//!   within each way. Of two faces turned to the camera that face the same
//!   way, the one whose plane lies farther back draws first. Two faces that
//!   face opposite ways and are both turned to the camera lie on opposite
//!   sides of the camera along their normal, so they never cover each other.
//!   Such a mesh never sorts
//!   again, and the mesh cache shares it as it shares opaque meshes.
//! - Any other mesh keeps its [`BlendedTriangles`], and sorts by the squared
//!   distance from the camera to the centre of each triangle. Sorting by
//!   triangle rather than by face or quad works for the meshes of any mesher.
//!
//! The first sort runs in the chunk task, for the nearest camera as it stood
//! when the task started, so a new chunk shows sorted from its first frame.
//! After that, the blended child of the chunk carries [`Resorts`], and
//! [`resort_blended_faces`] sorts it again in a task whenever the voxel of
//! the nearest camera, clamped to the box of the chunk, changes. The child
//! keeps its old order until the new one lands.
//!
//! A mesh that resorts can't be shared, since each chunk holding it sorts it
//! for a camera of its own. The mesh cache still holds it, with its
//! triangles, so a chunk holding the same voxels skips meshing. Such a chunk
//! copies the cached mesh at its first sort, and the copy goes with the
//! child.

use std::{marker::PhantomData, sync::Arc};

use bevy::{
    math::Affine3A,
    mesh::{Indices, PrimitiveTopology, VertexAttributeValues},
    prelude::*,
    tasks::{futures_lite::future, AsyncComputeTaskPool, Task},
};

use crate::{configuration::VoxelWorldConfig, voxel_world::VoxelWorldCamera};

/// How close the unit normals of two triangles must be, as a dot product
/// from 1, to count as facing the same way.
const SAME_WAY: f32 = 1e-4;

/// The triangles of a blended mesh that resorts, read once when the mesh is
/// made so that each resort reads only these.
///
/// A resort costs a sort of the triangles of the mesh, so it grows with the
/// blended faces of the chunk.
#[derive(Debug)]
pub(crate) struct BlendedTriangles {
    /// The vertex indices of each triangle, in the order the mesher made them.
    triangles: Vec<[u32; 3]>,
    /// The centre of each triangle, in the frame of the mesh.
    centres: Vec<Vec3>,
}

impl BlendedTriangles {
    /// Returns the index buffer that draws the triangles back to front for a
    /// camera at `camera`, in the frame of the mesh.
    pub fn sorted_for(&self, camera: Vec3) -> Vec<u32> {
        let mut order: Vec<(f32, u32)> = self
            .centres
            .iter()
            .enumerate()
            .map(|(at, centre)| (centre.distance_squared(camera), at as u32))
            .collect();
        order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        order
            .into_iter()
            .flat_map(|(_, at)| self.triangles[at as usize])
            .collect()
    }
}

/// Classifies the blended mesh `mesh`, and returns its triangles when the
/// mesh resorts.
///
/// A mesh whose faces face at most one way or two opposite ways takes its
/// order by plane, and the function returns `None`. Any other mesh keeps its
/// order until it is sorted. A mesh that isn't a list of triangles with
/// positions is left as it is.
pub(crate) fn order_blended(mesh: &mut Mesh) -> Option<Arc<BlendedTriangles>> {
    if mesh.primitive_topology() != PrimitiveTopology::TriangleList {
        return None;
    }
    let Some(VertexAttributeValues::Float32x3(positions)) =
        mesh.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        return None;
    };
    let corners: Vec<u32> = match mesh.indices() {
        Some(indices) => indices.iter().map(|index| index as u32).collect(),
        None => (0..positions.len() as u32).collect(),
    };
    let triangles: Vec<[u32; 3]> = corners.as_chunks::<3>().0.to_vec();
    let points =
        |triangle: &[u32; 3]| triangle.map(|at| Vec3::from(positions[at as usize]));
    let centres: Vec<Vec3> = triangles
        .iter()
        .map(|triangle| points(triangle).iter().sum::<Vec3>() / 3.0)
        .collect();
    let normals: Vec<Vec3> = triangles
        .iter()
        .map(|triangle| {
            let [a, b, c] = points(triangle);
            (b - a).cross(c - a).normalize_or_zero()
        })
        .collect();

    if faces_one_way_or_two_opposite(&normals) {
        let mut order: Vec<(f32, usize)> = normals
            .iter()
            .zip(&centres)
            .map(|(normal, centre)| normal.dot(*centre))
            .enumerate()
            .map(|(at, plane)| (plane, at))
            .collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        let indices = order
            .into_iter()
            .flat_map(|(_, at)| triangles[at])
            .collect();
        mesh.insert_indices(Indices::U32(indices));
        return None;
    }

    Some(Arc::new(BlendedTriangles { triangles, centres }))
}

/// Whether every one of `normals` faces one way, or the way opposite it. A
/// zero normal, of a triangle with no area, faces no way.
fn faces_one_way_or_two_opposite(normals: &[Vec3]) -> bool {
    let mut first = None;
    normals
        .iter()
        .filter(|normal| **normal != Vec3::ZERO)
        .all(|normal| {
            let first = *first.get_or_insert(*normal);
            first.dot(*normal).abs() >= 1.0 - SAME_WAY
        })
}

/// Returns the voxel of `camera`, clamped to the box of a chunk whose voxels
/// span `extent` along each axis, both in the frame of the mesh of the chunk.
///
/// A chunk mesh puts the corner of the first voxel of the chunk at (1, 1, 1),
/// so for a level-0 chunk of 32 voxels a camera at (40.5, 3.2, -7.0) has the
/// voxel (32, 3, 1).
pub(crate) fn camera_voxel(camera: Vec3, extent: i32) -> IVec3 {
    camera
        .floor()
        .as_ivec3()
        .clamp(IVec3::ONE, IVec3::splat(extent))
}

/// Returns the squared distance from `camera` to the box of a chunk whose
/// voxels span `extent` along each axis, both in the frame of the mesh.
fn distance_squared_to_box(camera: Vec3, extent: i32) -> f32 {
    camera.distance_squared(camera.clamp(Vec3::ONE, Vec3::splat(1.0 + extent as f32)))
}

/// Returns the camera nearest the box of a chunk whose voxels span `extent`,
/// with its squared distance, from cameras in the frame of the mesh.
fn nearest(cameras: impl Iterator<Item = Vec3>, extent: i32) -> Option<(Vec3, f32)> {
    cameras
        .map(|camera| (camera, distance_squared_to_box(camera, extent)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
}

/// Returns the camera of `cameras`, in world space, nearest a chunk whose
/// mesh frame `mesh_from_world` maps world space into, in that frame.
pub(crate) fn nearest_camera(
    cameras: &[Vec3],
    mesh_from_world: Affine3A,
    extent: i32,
) -> Option<Vec3> {
    let local = cameras
        .iter()
        .map(|camera| mesh_from_world.transform_point3(*camera));
    nearest(local, extent).map(|(camera, _)| camera)
}

/// The sort a chunk task gave the blended mesh of its chunk, which the
/// blended child of the chunk takes as it shows.
///
/// It sits on the chunk entity from publishing until the material is
/// assigned.
#[derive(Component)]
pub(crate) struct FirstSort {
    /// The voxel of the camera the mesh was sorted for, clamped to the chunk.
    pub camera_voxel: IVec3,
    /// The index buffer of that order.
    pub indices: Vec<u32>,
    /// Whether the chunk task made the shown mesh itself, which then holds
    /// this order already, and the child may write to it.
    pub owns_mesh: bool,
}

impl FirstSort {
    /// Returns the sort of `triangles` for a camera at `camera`, in the frame
    /// of the mesh of a chunk `extent` voxels wide, as the order of a mesh
    /// the chunk doesn't own yet.
    pub fn new(triangles: &BlendedTriangles, camera: Vec3, extent: i32) -> Self {
        Self {
            camera_voxel: camera_voxel(camera, extent),
            indices: triangles.sorted_for(camera),
            owns_mesh: false,
        }
    }
}

/// Keeps the blended mesh of a chunk sorted for the nearest camera of world
/// `C`. It sits on the blended child of a chunk whose blended mesh resorts.
#[derive(Component)]
pub(crate) struct Resorts<C> {
    triangles: Arc<BlendedTriangles>,
    /// How many level-0 voxels the chunk spans along each axis.
    extent: i32,
    /// The clamped voxel of the camera the shown order was sorted for, or
    /// `None` before the first sort.
    sorted_for: Option<IVec3>,
    /// Whether the mesh of the child is its own, and not the one in the mesh
    /// cache, so that a resort may write to it.
    owns_mesh: bool,
    /// A sort waiting to be written to the mesh.
    landing: Option<(IVec3, Vec<u32>)>,
    task: Option<Task<(IVec3, Vec<u32>)>>,
    _marker: PhantomData<C>,
}

impl<C> Resorts<C> {
    /// Returns the resorts of a child that shows a mesh with `triangles` of a
    /// chunk `extent` voxels wide, which the chunk task sorted as `first`
    /// says.
    pub fn new(
        triangles: Arc<BlendedTriangles>,
        extent: i32,
        first: Option<&FirstSort>,
    ) -> Self {
        let (sorted_for, owns_mesh, landing) = match first {
            Some(first) if first.owns_mesh => (Some(first.camera_voxel), true, None),
            Some(first) => (
                None,
                false,
                Some((first.camera_voxel, first.indices.clone())),
            ),
            None => (None, false, None),
        };
        Self {
            triangles,
            extent,
            sorted_for,
            owns_mesh,
            landing,
            task: None,
            _marker: PhantomData,
        }
    }

    /// Writes `indices`, sorted for the clamped camera voxel `voxel`, to the
    /// mesh of the child. A child that shows the cached mesh gets a copy of
    /// its own first.
    fn land(
        &mut self,
        (voxel, indices): (IVec3, Vec<u32>),
        mesh: &mut Mesh3d,
        meshes: &mut Assets<Mesh>,
    ) {
        self.sorted_for = Some(voxel);
        if self.owns_mesh {
            if let Some(mut owned) = meshes.get_mut(&mesh.0) {
                owned.insert_indices(Indices::U32(indices));
            }
        } else if let Some(cached) = meshes.get(&mesh.0) {
            let mut copy = cached.clone();
            copy.insert_indices(Indices::U32(indices));
            mesh.0 = meshes.add(copy);
            self.owns_mesh = true;
        }
    }
}

/// How many resorts of world `C` may start in one frame.
///
/// In the WASM mode, at most one starts a frame, as the WASM build runs its
/// tasks on the main thread. It has no setting: tests switch it.
#[derive(Resource)]
pub(crate) struct ResortsPerFrame<C>(usize, PhantomData<C>);

impl<C> Default for ResortsPerFrame<C> {
    fn default() -> Self {
        let per_frame = if cfg!(target_arch = "wasm32") { 1 } else { 4 };
        Self(per_frame, PhantomData)
    }
}

impl<C> ResortsPerFrame<C> {
    /// Lets one resort start a frame, as on WASM.
    #[cfg(test)]
    pub fn one_a_frame(&mut self) {
        self.0 = 1;
    }
}

/// Writes the resorts that landed to the blended meshes of world `C`, then
/// starts resorts for the children whose clamped camera voxel changed,
/// nearest first.
///
/// Each child sorts for the camera nearest its chunk. It runs after
/// transforms propagate, so it reads where the cameras and chunks are this
/// frame, and a resort that lands shows in the same frame. Finding the
/// children due costs a check per blended child that resorts and camera.
pub(crate) fn resort_blended_faces<C: VoxelWorldConfig>(
    mut children: Query<(Entity, &mut Resorts<C>, &mut Mesh3d, &GlobalTransform)>,
    cameras: Query<&GlobalTransform, With<VoxelWorldCamera<C>>>,
    mut meshes: ResMut<Assets<Mesh>>,
    per_frame: Res<ResortsPerFrame<C>>,
) {
    #[cfg(feature = "trace")]
    let _span = bevy::log::info_span!("resort_blended_faces").entered();
    for (_, mut resorts, mut mesh, _) in &mut children {
        if let Some(task) = &mut resorts.task {
            if let Some(sorted) = future::block_on(future::poll_once(task)) {
                resorts.task = None;
                resorts.landing = Some(sorted);
            }
        }
        if let Some(landing) = resorts.landing.take() {
            resorts.land(landing, &mut mesh, &mut meshes);
        }
    }

    let cameras: Vec<Vec3> = cameras.iter().map(GlobalTransform::translation).collect();
    let mut due: Vec<(f32, Entity, Vec3)> = children
        .iter()
        .filter(|(_, resorts, _, _)| resorts.task.is_none())
        .filter_map(|(entity, resorts, _, transform)| {
            let mesh_from_world = transform.affine().inverse();
            let local = cameras
                .iter()
                .map(|camera| mesh_from_world.transform_point3(*camera));
            let (camera, distance) = nearest(local, resorts.extent)?;
            (resorts.sorted_for != Some(camera_voxel(camera, resorts.extent)))
                .then_some((distance, entity, camera))
        })
        .collect();
    due.sort_by(|a, b| a.0.total_cmp(&b.0));

    let pool = AsyncComputeTaskPool::get();
    for (_, entity, camera) in due.into_iter().take(per_frame.0) {
        let Ok((_, mut resorts, _, _)) = children.get_mut(entity) else {
            continue;
        };
        let triangles = Arc::clone(&resorts.triangles);
        let voxel = camera_voxel(camera, resorts.extent);
        resorts.task =
            Some(pool.spawn(async move { (voxel, triangles.sorted_for(camera)) }));
    }
}

/// Marks `Mesh3d` changed on every blended child of the chunks of each
/// sub-grid of world `C` whose pose changed this frame, while blended faces
/// sort.
///
/// Bevy sorts blended entities by the centre each had when it was last
/// queued, and queues an entity again only when it becomes visible or its
/// mesh or material changes, never when it only moves. Without the mark, the
/// glass of a moving sub-grid would keep drawing in the order of the place it
/// left. The mark queues the child again, and leaves the mesh asset alone, so
/// nothing is uploaded again. Cutout and multiplied faces give the same
/// result in any order, so their children aren't marked.
///
/// It runs after transforms propagate, so a sub-grid inside a moving
/// sub-grid counts as moving too. Its cost grows with the chunks of the
/// sub-grids that moved.
#[cfg(feature = "sub_grids")]
#[allow(clippy::type_complexity)]
pub(crate) fn requeue_moved_blended_faces<C: VoxelWorldConfig>(
    world_materials: Res<crate::material_table::WorldMaterials<C>>,
    moved: Query<
        &Children,
        (With<crate::sub_grid::SubGrid<C>>, Changed<GlobalTransform>),
    >,
    chunks: Query<
        &crate::voxel_world_internal::GroupChildren,
        With<crate::chunk::Chunk<C>>,
    >,
    mut meshes: Query<&mut Mesh3d>,
) {
    use crate::{meshing::FaceGroup, translucency::BlendedOrder};
    if world_materials.look.blended_order != BlendedOrder::Sorted {
        return;
    }
    for children in &moved {
        let blended = children
            .iter()
            .filter_map(|chunk| chunks.get(chunk).ok())
            .filter_map(|groups| groups.of(FaceGroup::BLENDED));
        for child in blended {
            if let Ok(mut mesh) = meshes.get_mut(child) {
                mesh.set_changed();
            }
        }
    }
}
