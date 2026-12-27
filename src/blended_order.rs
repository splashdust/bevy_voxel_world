//! Blended order
//!
//! This module orders the blended faces of each chunk in the order of the
//! world, `BlendedOrder`, and mostly keeps them drawing back to front under
//! the default `BlendedOrder::Sorted`. A blended face shows what drew before it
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
//!   Such a mesh never sorts again, and the mesh cache shares it as it shares
//!   opaque meshes.
//! - Any other mesh keeps its [`BlendedTriangles`], and sorts by the squared
//!   distance from the camera to the centre of each triangle, or, for an
//!   orthographic camera, by depth along its view direction, as
//!   [`SortCamera`] says. Sorting by triangle rather than by face or quad
//!   works for the meshes of any mesher.
//!
//! The first sort runs in the chunk task, for the nearest camera as it stood
//! when the task started, so a new chunk shows sorted from its first frame.
//! After that, the blended child of the chunk carries [`Resorts`], and
//! [`resort_blended_faces`] sorts it again in a task whenever the voxel of
//! its camera, clamped to the box of the chunk, changes, or, for an
//! orthographic camera, its view direction. The child keeps its old order
//! until the new one lands.
//!
//! # A copy for each camera
//!
//! One index buffer holds one order, and the cameras of a world see a chunk
//! from different places. So blended faces sort for each camera that counts:
//! one that is active and carries `VoxelWorldCamera`. The blended child sorts
//! for the counted camera nearest its chunk, and [`follow_sort_cameras`]
//! gives it a [`SortCopy`] for each other counted camera, a child of its own
//! that sorts for that camera. [`keep_sort_copies_to_their_cameras`] then
//! takes each copy out of the view of every camera but its own, and the
//! blended child out of the views of the cameras with a copy, after Bevy
//! finds what each view sees. The `RenderLayers` of the game stay its own.
//! A camera that doesn't count draws the blended child, sorted for another
//! camera.
//!
//! A world with one camera has no copies. A mesh that never sorts again
//! holds for every camera, so it has none either. Each copy costs the
//! vertices of the mesh again, and a resort of its own as its camera moves.
//!
//! A mesh that resorts can't be shared, since each chunk holding it sorts it
//! for a camera of its own. The mesh cache still holds it, with its
//! triangles, so a chunk holding the same voxels skips meshing. Such a chunk
//! copies the cached mesh at its first sort, and the copy goes with the
//! child. So does a [`SortCopy`] at its first sort.
//!
//! # The other orders
//!
//! - Under `BlendedOrder::Fixed`, the material table gives each blended
//!   material a face group of its own, so each draws from a child of its
//!   own. The chunk task orders each such mesh with [`order_by_plane`], and
//!   the mesh never sorts again. Bevy sorts the children by their centres,
//!   which is wrong only where one material sits inside another.
//! - Under `BlendedOrder::OrderIndependent`, every blended face of a chunk
//!   draws from one child, in the order of the mesher. The fragment shaders
//!   hand each fragment to `oit_draw`, and Bevy sorts the fragments of each
//!   pixel. On a device that can't run it, the world sorts as under
//!   `BlendedOrder::Sorted`: `WorldMaterials::blended_order` says which order
//!   is in use.
//!
//! Neither order classifies or sorts blended meshes, so their meshes are
//! shared through the mesh cache.

use std::{any::TypeId, cmp::Ordering, marker::PhantomData, sync::Arc};

use bevy::{
    camera::visibility::VisibleEntities,
    ecs::entity::{EntityHashMap, EntityHashSet},
    math::Affine3A,
    mesh::{Indices, MeshTag, PrimitiveTopology, VertexAttributeValues},
    prelude::*,
    tasks::{futures_lite::future, AsyncComputeTaskPool, Task},
};

use bevy::core_pipeline::{
    oit::OrderIndependentTransparencySettings, prepass::DepthPrepass,
};

use crate::{
    configuration::VoxelWorldConfig, material_table::WorldMaterials,
    translucency::BlendedOrder, voxel_world::VoxelWorldCamera,
};

/// How close the unit normals of two triangles must be, as a dot product
/// from 1, to count as facing the same way.
const SAME_WAY: f32 = 1e-4;

/// The step to which [`order_by_plane`] rounds each component of a unit
/// normal, so that triangles of one flat face, whose normals differ only by
/// rounding, count as facing one way.
const WAY_STEP: f32 = 1e-3;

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
    /// Returns the index buffer that draws the triangles back to front for
    /// `camera`, in the frame of the mesh.
    pub fn sorted_for(&self, camera: &SortCamera) -> Vec<u32> {
        let mut order: Vec<(f32, u32)> = self
            .centres
            .iter()
            .enumerate()
            .map(|(at, centre)| (camera.depth(*centre), at as u32))
            .collect();
        order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        order
            .into_iter()
            .flat_map(|(_, at)| self.triangles[at as usize])
            .collect()
    }
}

/// A camera as the blended faces of a chunk sort for it, in some frame: world
/// space, or the frame of the mesh of a chunk.
///
/// A perspective camera sorts by the squared distance from its eye to the
/// centre of each triangle, and sorts again whenever the voxel of its eye,
/// clamped to the chunk, changes. An orthographic camera sees every point
/// along parallel lines, so it sorts by depth along its view direction, and
/// sorts again only when that direction changes: panning and zooming it sort
/// nothing again.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SortCamera {
    /// Where the camera is. A chunk sorts for the camera whose eye is nearest
    /// it, of either kind.
    pub eye: Vec3,
    /// The unit view direction of an orthographic camera, `None` for a
    /// perspective one.
    forward: Option<Vec3>,
}

/// What a blended mesh that resorts was last sorted for, so that it sorts
/// again only when this changes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum SortedAt {
    /// The voxel of the eye of a perspective camera, clamped to the chunk.
    Voxel(IVec3),
    /// The view direction of an orthographic camera.
    Direction(Vec3),
}

impl SortCamera {
    /// A perspective camera with its eye at `eye`.
    pub fn perspective(eye: Vec3) -> Self {
        Self { eye, forward: None }
    }

    /// An orthographic camera at `eye`, looking along `forward`.
    pub fn orthographic(eye: Vec3, forward: Vec3) -> Self {
        Self {
            eye,
            forward: Some(forward.normalize()),
        }
    }

    /// The camera `camera` at `transform`, in world space.
    ///
    /// It is told orthographic from its projection matrix, whose last row is
    /// (0, 0, 0, 1) for an orthographic projection. Bevy computes the matrix
    /// only once the camera has a render target, and until then it is the
    /// identity, so a camera without one sorts as a perspective camera.
    pub fn of(camera: &Camera, transform: &GlobalTransform) -> Self {
        let eye = transform.translation();
        let computed = camera.computed.target_info.is_some();
        if computed && is_orthographic(&camera.clip_from_view()) {
            Self::orthographic(eye, *transform.forward())
        } else {
            Self::perspective(eye)
        }
    }

    /// The camera in the frame that `frame_from_world` maps world space into.
    pub fn in_frame(&self, frame_from_world: Affine3A) -> Self {
        Self {
            eye: frame_from_world.transform_point3(self.eye),
            forward: self
                .forward
                .map(|forward| frame_from_world.transform_vector3(forward).normalize()),
        }
    }

    /// How far back `point` lies from the camera: blended faces draw from the
    /// deepest first.
    fn depth(&self, point: Vec3) -> f32 {
        match self.forward {
            Some(forward) => point.dot(forward),
            None => point.distance_squared(self.eye),
        }
    }

    /// What a mesh of a chunk whose voxels span `extent` along each axis is
    /// sorted at when it sorts for this camera, in the frame of the mesh.
    pub fn sorted_at(&self, extent: i32) -> SortedAt {
        match self.forward {
            Some(forward) => SortedAt::Direction(forward),
            None => SortedAt::Voxel(camera_voxel(self.eye, extent)),
        }
    }
}

/// Whether `clip_from_view` is an orthographic projection: its last row is
/// (0, 0, 0, 1), so it doesn't divide by depth.
pub(crate) fn is_orthographic(clip_from_view: &Mat4) -> bool {
    clip_from_view.row(3) == Vec4::W
}

/// The triangles of a mesh, with the centre and unit normal of each.
struct MeshTriangles {
    triangles: Vec<[u32; 3]>,
    centres: Vec<Vec3>,
    normals: Vec<Vec3>,
}

impl MeshTriangles {
    /// Reads the triangles of `mesh`, or returns `None` for a mesh that isn't
    /// a list of triangles with positions.
    fn of(mesh: &Mesh) -> Option<Self> {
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
        let centres = triangles
            .iter()
            .map(|triangle| points(triangle).iter().sum::<Vec3>() / 3.0)
            .collect();
        let normals = triangles
            .iter()
            .map(|triangle| {
                let [a, b, c] = points(triangle);
                (b - a).cross(c - a).normalize_or_zero()
            })
            .collect();
        Some(Self {
            triangles,
            centres,
            normals,
        })
    }

    /// Returns the plane of each triangle: how far it lies along its normal.
    fn planes(&self) -> impl Iterator<Item = f32> + '_ {
        self.normals
            .iter()
            .zip(&self.centres)
            .map(|(normal, centre)| normal.dot(*centre))
    }

    /// Writes the triangles to `mesh` in the order of ascending `key`.
    fn write_sorted_by<K: PartialOrd>(&self, mesh: &mut Mesh, key: impl Fn(usize) -> K) {
        let mut order: Vec<usize> = (0..self.triangles.len()).collect();
        order.sort_by(|a, b| key(*a).partial_cmp(&key(*b)).unwrap_or(Ordering::Equal));
        let indices = order
            .into_iter()
            .flat_map(|at| self.triangles[at])
            .collect();
        mesh.insert_indices(Indices::U32(indices));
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
    let triangles = MeshTriangles::of(mesh)?;
    if faces_one_way_or_two_opposite(&triangles.normals) {
        let planes: Vec<f32> = triangles.planes().collect();
        triangles.write_sorted_by(mesh, |at| planes[at]);
        return None;
    }
    Some(Arc::new(BlendedTriangles {
        triangles: triangles.triangles,
        centres: triangles.centres,
    }))
}

/// Orders the blended mesh `mesh` of one material for `BlendedOrder::Fixed`:
/// the triangles that face one way draw back to front by plane, one way
/// after another.
///
/// Of two faces that face the same way and are both turned to the camera,
/// the one whose plane lies farther back draws first, from every camera
/// position. Faces of different ways keep one order whatever the camera, so
/// they can draw in the wrong order where they cover each other. Panes of
/// one material blend alike in either order, so that shows only where the
/// faces differ in colour or alpha.
///
/// Normals count as one way when they round to the same multiple of
/// [`WAY_STEP`] along each axis. A mesh that isn't a list of triangles with
/// positions is left as it is.
pub(crate) fn order_by_plane(mesh: &mut Mesh) {
    let Some(triangles) = MeshTriangles::of(mesh) else {
        return;
    };
    let ways: Vec<[i32; 3]> = triangles
        .normals
        .iter()
        .map(|normal| (*normal / WAY_STEP).round().as_ivec3().to_array())
        .collect();
    let planes: Vec<f32> = triangles.planes().collect();
    triangles.write_sorted_by(mesh, |at| (ways[at], planes[at]));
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

/// Returns the camera whose eye is nearest the box of a chunk whose voxels
/// span `extent`, with its squared distance, from cameras in the frame of
/// the mesh.
fn nearest(
    cameras: impl Iterator<Item = SortCamera>,
    extent: i32,
) -> Option<(SortCamera, f32)> {
    cameras
        .map(|camera| (camera, distance_squared_to_box(camera.eye, extent)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
}

/// Returns the camera of `cameras`, in world space, nearest a chunk whose
/// mesh frame `mesh_from_world` maps world space into, in that frame.
pub(crate) fn nearest_camera(
    cameras: &[SortCamera],
    mesh_from_world: Affine3A,
    extent: i32,
) -> Option<SortCamera> {
    let local = cameras
        .iter()
        .map(|camera| camera.in_frame(mesh_from_world));
    nearest(local, extent).map(|(camera, _)| camera)
}

/// The sort a chunk task gave the blended mesh of its chunk, which the
/// blended child of the chunk takes as it shows.
///
/// It sits on the chunk entity from publishing until the material is
/// assigned.
#[derive(Component)]
pub(crate) struct FirstSort {
    /// What the mesh was sorted at.
    pub sorted_at: SortedAt,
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
    pub fn new(triangles: &BlendedTriangles, camera: &SortCamera, extent: i32) -> Self {
        Self {
            sorted_at: camera.sorted_at(extent),
            indices: triangles.sorted_for(camera),
            owns_mesh: false,
        }
    }
}

/// Keeps a blended mesh of a chunk sorted for one camera of world `C`. It
/// sits on the blended child of a chunk whose blended mesh resorts, and on
/// each of its [`SortCopy`]s.
#[derive(Component)]
pub(crate) struct Resorts<C> {
    triangles: Arc<BlendedTriangles>,
    /// How many level-0 voxels the chunk spans along each axis.
    extent: i32,
    /// The camera the mesh sorts for, or `None` while no camera counts. A
    /// blended child takes the counted camera nearest its chunk, and keeps it
    /// while it counts.
    camera: Option<Entity>,
    /// Whether the child took this mesh since [`follow_sort_cameras`] last
    /// saw it, so that its copies are made again from the new mesh.
    fresh: bool,
    /// What the shown order was sorted at, or `None` before the first sort.
    sorted_at: Option<SortedAt>,
    /// Whether the mesh of the child is its own, and not the one in the mesh
    /// cache, so that a resort may write to it.
    owns_mesh: bool,
    /// A sort waiting to be written to the mesh.
    landing: Option<(SortedAt, Vec<u32>)>,
    task: Option<Task<(SortedAt, Vec<u32>)>>,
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
        let (sorted_at, owns_mesh, landing) = match first {
            Some(first) if first.owns_mesh => (Some(first.sorted_at), true, None),
            Some(first) => (None, false, Some((first.sorted_at, first.indices.clone()))),
            None => (None, false, None),
        };
        Self {
            triangles,
            extent,
            camera: None,
            fresh: true,
            sorted_at,
            owns_mesh,
            landing,
            task: None,
            _marker: PhantomData,
        }
    }

    /// Returns the resorts of a copy of the blended child that `of` keeps
    /// sorted, for `camera`. The copy shows the mesh of the child until its
    /// first sort lands.
    fn copy_for(of: &Self, camera: Entity) -> Self {
        Self {
            triangles: Arc::clone(&of.triangles),
            extent: of.extent,
            camera: Some(camera),
            fresh: false,
            sorted_at: None,
            owns_mesh: false,
            landing: None,
            task: None,
            _marker: PhantomData,
        }
    }

    /// Takes the order of `copy`, sorted for the camera this mesh now sorts
    /// for, with its sort in flight, as the copy goes.
    fn take_over(&mut self, copy: &mut Self) {
        self.sorted_at = copy.sorted_at;
        self.owns_mesh = copy.owns_mesh;
        self.landing = copy.landing.take();
        self.task = copy.task.take();
    }

    /// Writes `indices`, sorted at `sorted_at`, to the mesh of the child. A
    /// child that shows the cached mesh gets a copy of its own first.
    fn land(
        &mut self,
        (sorted_at, indices): (SortedAt, Vec<u32>),
        mesh: &mut Mesh3d,
        meshes: &mut Assets<Mesh>,
    ) {
        self.sorted_at = Some(sorted_at);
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

/// A copy of the blended child of a chunk whose mesh resorts, sorted for
/// `camera` and drawn by it alone. It is a child of the blended child, so it
/// moves, hides and despawns with it.
#[derive(Component)]
pub(crate) struct SortCopy<C> {
    camera: Entity,
    _marker: PhantomData<C>,
}

/// The [`SortCopy`]s of a blended child, each with its camera.
#[derive(Component)]
pub(crate) struct SortCopies<C> {
    copies: Vec<(Entity, Entity)>,
    _marker: PhantomData<C>,
}

impl<C> SortCopies<C> {
    /// The copies of the child.
    pub fn entities(&self) -> impl Iterator<Item = Entity> + '_ {
        self.copies.iter().map(|&(_, copy)| copy)
    }
}

/// The cameras of world `C`, each with its entity.
type WorldCameras<'w, 's, C> = Query<
    'w,
    's,
    (Entity, &'static Camera, &'static GlobalTransform),
    With<VoxelWorldCamera<C>>,
>;

/// A blended child of world `C` whose mesh resorts, or that has copies.
type SortingFilter<C> = Or<(With<Resorts<C>>, With<SortCopies<C>>)>;

/// Whether world `C` has a blended mesh that resorts, or copies of one left
/// to take away, for [`follow_sort_cameras`] to follow.
pub(crate) fn sorts_blended_meshes<C: VoxelWorldConfig>(
    sorting: Query<(), SortingFilter<C>>,
) -> bool {
    !sorting.is_empty()
}

/// The cameras of world `C` that blended faces sort for, each with its
/// entity: those that are active.
fn counted_cameras<C: VoxelWorldConfig>(
    cameras: &WorldCameras<C>,
) -> Vec<(Entity, SortCamera)> {
    cameras
        .iter()
        .filter(|(_, camera, _)| camera.is_active)
        .map(|(entity, camera, transform)| (entity, SortCamera::of(camera, transform)))
        .collect()
}

/// Gives each blended child of world `C` whose mesh resorts a copy for each
/// counted camera but its own, and takes copies away as cameras stop
/// counting: a camera counts while it is active and carries
/// `VoxelWorldCamera<C>`.
///
/// - A child takes the counted camera nearest its chunk as its own, and keeps
///   it while it counts. When it stops, the child takes the nearest counted
///   camera left, with the order of the copy for that camera, and the copy
///   goes.
/// - A child that took a new mesh gets its copies made again from it, and one
///   whose mesh no longer resorts loses them.
/// - A new copy shows the mesh of the child until its first sort lands, as
///   the camera saw it before.
///
/// Copies cast no shadow, since the child casts the shadow of its faces for
/// every light. Its cost is a check per blended child that resorts and
/// counted camera.
#[allow(clippy::type_complexity)]
pub(crate) fn follow_sort_cameras<C: VoxelWorldConfig, M: Material>(
    mut commands: Commands,
    cameras: WorldCameras<C>,
    mut children: Query<
        (
            Entity,
            &mut Resorts<C>,
            &mut Mesh3d,
            &MeshMaterial3d<M>,
            &ChildOf,
            Option<&mut SortCopies<C>>,
            Option<&MeshTag>,
        ),
        Without<SortCopy<C>>,
    >,
    mut copies: Query<(&mut Resorts<C>, &Mesh3d), With<SortCopy<C>>>,
    chunks: Query<&GlobalTransform>,
    abandoned: Query<(Entity, &SortCopies<C>), Without<Resorts<C>>>,
) {
    #[cfg(feature = "trace")]
    let _span = bevy::log::info_span!("follow_sort_cameras").entered();
    for (child, held) in &abandoned {
        for copy in held.entities() {
            commands.entity(copy).try_despawn();
        }
        commands.entity(child).remove::<SortCopies<C>>();
    }

    let counted = counted_cameras(&cameras);
    let counts = |camera: Entity| counted.iter().any(|(entity, _)| *entity == camera);
    for (child, mut resorts, mut mesh, material, chunk, held, tag) in &mut children {
        let before: &[(Entity, Entity)] = held.as_ref().map_or(&[], |held| &held.copies);
        let mut kept = before.to_vec();
        if resorts.fresh {
            resorts.fresh = false;
            for (_, copy) in kept.drain(..) {
                commands.entity(copy).try_despawn();
            }
        }

        if !resorts.camera.is_some_and(counts) {
            // The child sits at the origin of its chunk. A child that
            // appeared this frame has no global transform yet, but its chunk
            // does.
            let chunk = chunks.get(chunk.parent()).copied().unwrap_or_default();
            let mesh_from_world = chunk.affine().inverse();
            let nearest = counted
                .iter()
                .map(|(entity, camera)| {
                    let eye = camera.in_frame(mesh_from_world).eye;
                    (*entity, distance_squared_to_box(eye, resorts.extent))
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(entity, _)| entity);
            if resorts.camera != nearest {
                resorts.camera = nearest;
            }
            let copied = kept.iter().position(|(camera, _)| Some(*camera) == nearest);
            if let Some(at) = copied {
                let (_, copy) = kept.remove(at);
                if let Ok((mut copy_resorts, copy_mesh)) = copies.get_mut(copy) {
                    resorts.take_over(&mut copy_resorts);
                    mesh.0 = copy_mesh.0.clone();
                }
                commands.entity(copy).try_despawn();
            }
        }

        let own = resorts.camera;
        kept.retain(|&(camera, copy)| {
            let wanted = counts(camera) && Some(camera) != own;
            if !wanted {
                commands.entity(copy).try_despawn();
            }
            wanted
        });
        for &(camera, _) in &counted {
            if Some(camera) == own || kept.iter().any(|(held, _)| *held == camera) {
                continue;
            }
            let mut copy = commands.spawn((
                SortCopy::<C> {
                    camera,
                    _marker: PhantomData,
                },
                Resorts::copy_for(&resorts, camera),
                Mesh3d(mesh.0.clone()),
                MeshMaterial3d(material.0.clone()),
                Transform::IDENTITY,
                ChildOf(child),
                crate::voxel_world_internal::no_shadow(),
            ));
            if let Some(tag) = tag {
                copy.insert(MeshTag::new(tag.value));
            }
            kept.push((camera, copy.id()));
        }

        if kept[..] != *before {
            match held {
                Some(mut held) => held.copies = kept,
                None => {
                    commands.entity(child).insert(SortCopies::<C> {
                        copies: kept,
                        _marker: PhantomData,
                    });
                }
            }
        }
    }
}

/// Keeps each [`SortCopy`] of world `C` from every view but that of its
/// camera, and the blended child it copies from that view.
///
/// It runs after Bevy finds the entities each view sees, and takes them out
/// of the `VisibleEntities` of the view, which the renderer draws from. The
/// `RenderLayers` of the game stay as they are. A camera that doesn't count
/// draws the blended child, and none of its copies. Its cost is a check per
/// view and copy, and per entity each view sees.
pub(crate) fn keep_sort_copies_to_their_cameras<C: VoxelWorldConfig>(
    copies: Query<(Entity, &SortCopy<C>, &ChildOf)>,
    mut views: Query<(Entity, &mut VisibleEntities)>,
    mut kept_from_view: Local<EntityHashSet>,
) {
    for (view, mut visible) in &mut views {
        kept_from_view.clear();
        kept_from_view.extend(copies.iter().map(|(copy, sort_copy, child_of)| {
            if sort_copy.camera == view {
                child_of.parent()
            } else {
                copy
            }
        }));
        visible
            .get_mut(TypeId::of::<Mesh3d>())
            .retain(|entity| !kept_from_view.contains(entity));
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

/// The blended children of world `C` whose resorts started, in the order they
/// started.
///
/// Resorts run on the task pool, so one that starts later may land first.
/// Tests of the order of resorts read this record instead of the order in
/// which meshes change. A test inserts it, and nothing records without it.
#[cfg(test)]
#[derive(Resource)]
pub(crate) struct ResortStarts<C> {
    pub children: Vec<Entity>,
    _marker: PhantomData<C>,
}

#[cfg(test)]
impl<C> Default for ResortStarts<C> {
    fn default() -> Self {
        Self {
            children: Vec::new(),
            _marker: PhantomData,
        }
    }
}

/// Writes the resorts that landed to the blended meshes of world `C`, then
/// starts resorts for the meshes where the [`SortedAt`] of their camera
/// changed, nearest first: the clamped voxel of a perspective camera, or the
/// view direction of an orthographic one.
///
/// Each mesh sorts for its own camera, which [`follow_sort_cameras`] gives
/// it. It runs after transforms propagate, so it reads where the cameras and
/// chunks are this frame, and a resort that lands shows in the same frame.
/// Finding the meshes due costs a check per blended mesh that resorts.
pub(crate) fn resort_blended_faces<C: VoxelWorldConfig>(
    mut children: Query<(Entity, &mut Resorts<C>, &mut Mesh3d, &GlobalTransform)>,
    cameras: WorldCameras<C>,
    mut meshes: ResMut<Assets<Mesh>>,
    per_frame: Res<ResortsPerFrame<C>>,
    #[cfg(test)] mut starts: Option<ResMut<ResortStarts<C>>>,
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

    let cameras: EntityHashMap<SortCamera> =
        counted_cameras(&cameras).into_iter().collect();
    let mut due: Vec<(f32, Entity, SortCamera)> = children
        .iter()
        .filter(|(_, resorts, _, _)| resorts.task.is_none())
        .filter_map(|(entity, resorts, _, transform)| {
            let camera = cameras.get(&resorts.camera?)?;
            let camera = camera.in_frame(transform.affine().inverse());
            let distance = distance_squared_to_box(camera.eye, resorts.extent);
            (resorts.sorted_at != Some(camera.sorted_at(resorts.extent)))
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
        let sorted_at = camera.sorted_at(resorts.extent);
        resorts.task =
            Some(pool.spawn(async move { (sorted_at, triangles.sorted_for(&camera)) }));
        #[cfg(test)]
        if let Some(starts) = &mut starts {
            starts.children.push(entity);
        }
    }
}

/// Warns once when world `C` asks for order-independent transparency that
/// can't draw as it should:
///
/// - on a device that can't run it, where its blended faces sort instead;
/// - with a camera that has both `OrderIndependentTransparencySettings` and a
///   `DepthPrepass`. Bevy then tests blended fragments against the depth of
///   the prepass, and the default material writes none, so blended faces
///   show through opaque walls.
///
/// The system runs only when [`blended_order_may_warn`] says so.
pub(crate) fn warn_of_blended_order<C: VoxelWorldConfig>(
    materials: Res<WorldMaterials<C>>,
    prepass_cameras: Query<
        (),
        (
            With<OrderIndependentTransparencySettings>,
            With<DepthPrepass>,
        ),
    >,
    mut warned: Local<(bool, bool)>,
) {
    let (of_device, of_prepass) = &mut *warned;
    if materials.lacks_oit() && !*of_device {
        *of_device = true;
        warn!(
            "The render device can't run order-independent transparency, so world \
             {} draws its blended faces back to front, as under \
             `BlendedOrder::Sorted`.",
            std::any::type_name::<C>(),
        );
    }
    if materials.blended_order() == BlendedOrder::OrderIndependent
        && !*of_prepass
        && !prepass_cameras.is_empty()
    {
        *of_prepass = true;
        warn!(
            "A camera with `OrderIndependentTransparencySettings` has a \
             `DepthPrepass`, so the blended faces of world {} show through \
             opaque voxels, since the default material writes no depth in the \
             prepass. Remove the `DepthPrepass` from the camera.",
            std::any::type_name::<C>(),
        );
    }
}

/// A camera that has just gained `OrderIndependentTransparencySettings` or a
/// `DepthPrepass`, and now has both.
type NewPrepassCamera = (
    With<OrderIndependentTransparencySettings>,
    With<DepthPrepass>,
    Or<(
        Added<OrderIndependentTransparencySettings>,
        Added<DepthPrepass>,
    )>,
);

/// Returns whether [`warn_of_blended_order`] may have something new to warn
/// of: the materials of world `C` changed, which hold the blended order and
/// what the device can run, or a camera gained
/// `OrderIndependentTransparencySettings` and a `DepthPrepass`.
///
/// The warnings depend on nothing else, so the system runs once for each
/// such change, and a world that never asks for order-independent
/// transparency pays only this check each frame.
pub(crate) fn blended_order_may_warn<C: VoxelWorldConfig>(
    materials: Res<WorldMaterials<C>>,
    new_prepass_cameras: Query<(), NewPrepassCamera>,
) -> bool {
    materials.is_changed() || !new_prepass_cameras.is_empty()
}

/// Marks `Mesh3d` changed on every blended child, and its [`SortCopy`]s, of the chunks of each
/// sub-grid of world `C` whose pose changed this frame, while blended faces
/// sort: under `BlendedOrder::Sorted`, or order-independent transparency on a
/// device that can't run it.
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
///
/// It runs only while some chunk has `GroupChildren`, since a chunk without
/// translucent faces has no blended child to mark. A sub-grid that moved
/// while the system waited still reads as changed on its next run.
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
    sort_copies: Query<&SortCopies<C>>,
    mut meshes: Query<&mut Mesh3d>,
) {
    use crate::{meshing::FaceGroup, translucency::BlendedOrder};
    if world_materials.blended_order() != BlendedOrder::Sorted {
        return;
    }
    for children in &moved {
        let blended = children
            .iter()
            .filter_map(|chunk| chunks.get(chunk).ok())
            .filter_map(|groups| groups.of(FaceGroup::BLENDED));
        for child in blended {
            let copies = sort_copies
                .get(child)
                .into_iter()
                .flat_map(SortCopies::entities);
            for drawn in std::iter::once(child).chain(copies) {
                if let Ok(mut mesh) = meshes.get_mut(drawn) {
                    mesh.set_changed();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::camera::CameraProjection;

    /// Triangles whose centres lie at `centres`, each its own triangle.
    fn triangles_at(centres: &[Vec3]) -> BlendedTriangles {
        BlendedTriangles {
            triangles: (0..centres.len() as u32)
                .map(|at| [3 * at, 3 * at + 1, 3 * at + 2])
                .collect(),
            centres: centres.to_vec(),
        }
    }

    /// The centres of `triangles` in the order the index buffer `indices`
    /// draws them.
    fn drawn(triangles: &BlendedTriangles, indices: &[u32]) -> Vec<Vec3> {
        indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|triangle| triangles.centres[triangle[0] as usize / 3])
            .collect()
    }

    /// Triangles in front of, beside and behind an eye at the origin that
    /// looks along -Z, where depth and distance disagree.
    fn around_the_eye() -> BlendedTriangles {
        triangles_at(&[
            Vec3::new(0.0, 0.0, 5.0),
            Vec3::new(30.0, 0.0, -2.0),
            Vec3::new(0.0, 0.0, -10.0),
        ])
    }

    #[test]
    fn an_orthographic_camera_sorts_by_depth_along_its_view_direction() {
        let triangles = around_the_eye();
        let camera = SortCamera::orthographic(Vec3::ZERO, Vec3::NEG_Z);

        let order = drawn(&triangles, &triangles.sorted_for(&camera));

        assert_eq!(
            order,
            [
                Vec3::new(0.0, 0.0, -10.0),
                Vec3::new(30.0, 0.0, -2.0),
                Vec3::new(0.0, 0.0, 5.0),
            ]
        );
    }

    #[test]
    fn a_perspective_camera_sorts_by_distance_from_its_eye() {
        let triangles = around_the_eye();
        let camera = SortCamera::perspective(Vec3::ZERO);

        let order = drawn(&triangles, &triangles.sorted_for(&camera));

        assert_eq!(
            order,
            [
                Vec3::new(30.0, 0.0, -2.0),
                Vec3::new(0.0, 0.0, -10.0),
                Vec3::new(0.0, 0.0, 5.0),
            ]
        );
    }

    /// A camera with a render target of 1280 × 720, whose projection Bevy has
    /// computed as `projection`, at `transform`.
    fn camera_of(projection: impl CameraProjection) -> Camera {
        let mut camera = Camera::default();
        camera.computed.target_info = Some(bevy::camera::RenderTargetInfo {
            physical_size: UVec2::new(1280, 720),
            scale_factor: 1.0,
        });
        camera.computed.clip_from_view = projection.get_clip_from_view();
        camera
    }

    #[test]
    fn a_camera_is_told_orthographic_from_its_projection_matrix() {
        let transform = GlobalTransform::from(
            Transform::from_xyz(1.0, 2.0, 3.0).looking_to(Vec3::NEG_Y, Vec3::Z),
        );
        let mut orthographic = OrthographicProjection {
            near: -1000.0,
            ..OrthographicProjection::default_3d()
        };
        orthographic.update(1280.0, 720.0);

        let ortho = SortCamera::of(&camera_of(orthographic), &transform);
        let perspective =
            SortCamera::of(&camera_of(PerspectiveProjection::default()), &transform);
        // Before Bevy computes the projection, which takes a render target, the
        // matrix is the identity: the camera sorts as a perspective one.
        let uncomputed = SortCamera::of(&Camera::default(), &transform);

        assert_eq!(ortho.eye, Vec3::new(1.0, 2.0, 3.0));
        let forward = ortho.forward.expect("the camera sorts as orthographic");
        assert!(
            forward.abs_diff_eq(Vec3::NEG_Y, 1e-6),
            "it looks along {forward}"
        );
        assert_eq!(
            perspective,
            SortCamera::perspective(Vec3::new(1.0, 2.0, 3.0))
        );
        assert_eq!(
            uncomputed,
            SortCamera::perspective(Vec3::new(1.0, 2.0, 3.0))
        );
    }

    #[test]
    fn an_orthographic_camera_sorts_again_only_when_its_view_direction_changes() {
        let at = |eye: Vec3, forward: Vec3| {
            SortCamera::orthographic(eye, forward).sorted_at(32)
        };
        let first = at(Vec3::new(8.5, 8.5, 8.5), Vec3::NEG_Z);

        // A pan, to another voxel of the chunk and out of it.
        assert_eq!(at(Vec3::new(20.5, 3.5, 8.5), Vec3::NEG_Z), first);
        assert_eq!(at(Vec3::new(-400.0, 90.0, 8.5), Vec3::NEG_Z), first);
        // A turn.
        assert_ne!(at(Vec3::new(8.5, 8.5, 8.5), Vec3::NEG_X), first);
    }

    #[test]
    fn a_perspective_camera_sorts_again_when_its_clamped_voxel_changes() {
        let at = |eye: Vec3| SortCamera::perspective(eye).sorted_at(32);

        assert_eq!(at(Vec3::new(8.5, 8.5, 8.5)), at(Vec3::new(8.9, 8.1, 8.7)));
        assert_ne!(at(Vec3::new(8.5, 8.5, 8.5)), at(Vec3::new(9.5, 8.5, 8.5)));
        // Outside the chunk, only the voxel it clamps to counts.
        assert_eq!(at(Vec3::new(8.5, 8.5, 50.0)), at(Vec3::new(8.5, 8.5, 90.0)));
    }
}
