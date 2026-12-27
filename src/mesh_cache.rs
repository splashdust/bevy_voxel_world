use std::{
    marker::PhantomData,
    sync::{Arc, RwLock, Weak},
};

use bevy::{platform::collections::HashMap, prelude::*};
use weak_table::WeakValueHashMap;

use crate::{
    blended_order::BlendedTriangles, meshing::FaceGroup, prelude::VoxelWorldConfig,
};

/// The mesh handles of one chunk, one for each face group that has faces.
///
/// Every chunk holding the same voxels shares one `GroupMeshes`. Its chunks
/// draw the same handles in every face group but one: a blended mesh that
/// resorts, which each chunk copies at its first sort.
///
/// The meshes note the materials they drew in material slot 0 for want of a
/// slot, by their hashes, so a world that gives one of them a slot remeshes
/// only the chunks that show it. Chunks share meshes only under one version
/// of the material table, under which every material keeps its slot.
#[derive(Debug)]
pub(crate) struct GroupMeshes(
    Vec<(FaceGroup, Handle<Mesh>)>,
    Option<Arc<BlendedTriangles>>,
    Box<[u64]>,
);

impl GroupMeshes {
    /// Returns the meshes of each group in `meshes`, where `blended` holds the
    /// triangles of the blended mesh when that mesh resorts, and
    /// `missing_slots` the hashes of the materials drawn in slot 0 for want of
    /// a slot.
    pub fn new(
        meshes: Vec<(FaceGroup, Handle<Mesh>)>,
        blended: Option<Arc<BlendedTriangles>>,
        missing_slots: Box<[u64]>,
    ) -> Self {
        Self(meshes, blended, missing_slots)
    }

    /// Returns whether the meshes drew any material of `materials`, by their
    /// hashes, in slot 0 for want of a slot.
    pub fn lack_slots_of(&self, materials: &[u64]) -> bool {
        self.2.iter().any(|material| materials.contains(material))
    }

    /// Returns the triangles of the blended mesh when that mesh resorts.
    pub fn blended_triangles(&self) -> Option<&Arc<BlendedTriangles>> {
        self.1.as_ref()
    }

    /// Returns each group other than the opaque one with its mesh.
    pub fn translucent(&self) -> impl Iterator<Item = (FaceGroup, &Handle<Mesh>)> {
        self.0
            .iter()
            .filter(|(group, _)| *group != FaceGroup::OPAQUE)
            .map(|(group, mesh)| (*group, mesh))
    }

    /// Returns the mesh of `group`, or `None` when the chunk has no faces in
    /// it.
    pub fn get(&self, group: FaceGroup) -> Option<&Handle<Mesh>> {
        self.0
            .iter()
            .find_map(|(held, mesh)| (*held == group).then_some(mesh))
    }
}

/// Keeps the meshes of a chunk alive while the chunk entity shows them. The
/// weak map that looks up cached meshes drops the meshes no chunk holds.
#[derive(Component)]
pub(crate) struct MeshRef(pub Arc<GroupMeshes>);

pub(crate) type WeakMeshMap = WeakValueHashMap<u64, Weak<GroupMeshes>>;

// TODO: Refactor this out of MeshCache. This is a bit of an afterthough, since user bundles are added via
// the meshing delegate function, which only runs if there's no chached mesh for the chunk. Hence the need
// to cache the user bundle here as well.
type UserBundleMap<UB> = HashMap<u64, UB>;

/// MeshCache uses a weak map to keep track of mesh handles generated for a certain configuration of voxels.
/// Using this map, we can avoid generating the same mesh multiple times, and reusing mesh handles
/// should allow Bevy to automatically batch draw identical chunks (large flat areas for example)
#[derive(Resource, Clone)]
pub(crate) struct MeshCache<C: VoxelWorldConfig> {
    mesh_handles: Arc<RwLock<WeakMeshMap>>,
    user_bundes: Arc<RwLock<UserBundleMap<C::ChunkUserBundle>>>,
    _marker: std::marker::PhantomData<C>,
}

impl<C: VoxelWorldConfig> MeshCache<C> {
    pub fn apply_buffers(&self, insert_buffer: &mut MeshCacheInsertBuffer<C>) {
        if insert_buffer.is_empty() {
            return;
        }

        if let (Ok(mut mesh_handles), Ok(mut user_bundles)) =
            (self.mesh_handles.try_write(), self.user_bundes.try_write())
        {
            for (voxels, mesh, user_bundle) in insert_buffer.drain(..) {
                mesh_handles.insert(voxels, mesh);
                if let Some(user_bundle) = user_bundle {
                    user_bundles.insert(voxels, user_bundle);
                }
            }
            mesh_handles.remove_expired();
            //user_bundles.remove_expired();
        }
    }

    pub fn get_mesh_handle(&self, voxels_hash: &u64) -> Option<Arc<GroupMeshes>> {
        #[cfg(feature = "trace")]
        let _span = bevy::log::info_span!("wait_mesh_cache_read").entered();
        self.mesh_handles.read().unwrap().get(voxels_hash)
    }

    pub fn get_mesh_map(&self) -> Arc<RwLock<WeakMeshMap>> {
        self.mesh_handles.clone()
    }

    pub fn get_user_bundle(&self, voxels_hash: &u64) -> Option<C::ChunkUserBundle> {
        #[cfg(feature = "trace")]
        let _span = bevy::log::info_span!("wait_mesh_cache_read").entered();
        self.user_bundes.read().unwrap().get(voxels_hash).cloned()
    }
}

impl<C: VoxelWorldConfig> Default for MeshCache<C> {
    fn default() -> Self {
        Self {
            mesh_handles: Arc::new(RwLock::new(WeakMeshMap::with_capacity_and_hasher(
                2000,
                Default::default(),
            ))),
            user_bundes: Arc::new(RwLock::new(UserBundleMap::with_capacity(2000))),
            _marker: std::marker::PhantomData,
        }
    }
}

type MeshHandleRef = Arc<GroupMeshes>;

#[derive(Resource, Deref, DerefMut)]
pub(crate) struct MeshCacheInsertBuffer<C: VoxelWorldConfig>(
    #[deref] Vec<(u64, MeshHandleRef, Option<C::ChunkUserBundle>)>,
    PhantomData<C>,
);

impl<C: VoxelWorldConfig> Default for MeshCacheInsertBuffer<C> {
    fn default() -> Self {
        Self(Vec::with_capacity(1000), PhantomData)
    }
}
