use std::hash::Hash;
use std::sync::Arc;

use crate::chunk::{ChunkData, ChunkKey, PADDED_CHUNK_SIZE};
#[cfg(feature = "dislodged_fragments")]
use crate::dislodged_fragments::FragmentDetection;
#[cfg(feature = "light_propagation")]
use crate::light::config::{Emission, LightPropagation};
use crate::meshing::{generate_chunk_mesh, ChunkMeshes, MeshingInput};
use crate::translucency::{Translucency, TranslucentLook};
use crate::voxel::WorldVoxel;
use bevy::image::ImageFilterMode;
use bevy::prelude::*;

pub type VoxelLookupFn<I = u8> =
    Box<dyn FnMut(IVec3, Option<WorldVoxel<I>>) -> WorldVoxel<I> + Send + Sync>;
/// How coarsely a chunk samples the voxel world, from 0 up to
/// [`MAX_LOD_LEVEL`].
///
/// A level-0 chunk is `CHUNK_SIZE` voxels on a side and samples every voxel. A
/// chunk at level `L` is `CHUNK_SIZE << L` voxels on a side and contains the
/// eight level `L - 1` chunks in that space. With the default
/// [`chunk_data_shape`](VoxelWorldConfig::chunk_data_shape) it holds as many
/// samples as a level-0 chunk, one every `1 << L` voxels.
///
/// [`MAX_LOD_LEVEL`]: crate::prelude::MAX_LOD_LEVEL
pub type LodLevel = u8;
/// Makes the voxel lookup function for one chunk.
///
/// It is given the position of the chunk in level-0 chunks, its LOD level,
/// and the previous data of the chunk if it was generated before.
///
/// # Above level 0
///
/// At LOD level `L`, the voxel a lookup returns stands for a cell `1 << L`
/// voxels wide, for meshing and for light. So a pane of glass or a canopy
/// one voxel thick shows far away only where a lookup lands on it. A
/// generator that wants thin glass and canopies to last far away thickens
/// them at the levels it is given. A cell of a translucent material dims
/// light as much as the voxels it stands for.
///
/// The padding of a chunk is the ring of voxels just outside it, which the
/// mesher reads to decide the faces at its border. A face of a translucent
/// voxel beside `Unset` shows, so padding left `Unset` gives a translucent
/// voxel at the border its outer face, as a skirt. A generator that wants no
/// skirt returns the translucent voxel in the padding too.
pub type VoxelLookupDelegate<I = u8> =
    Box<dyn Fn(IVec3, LodLevel, Option<ChunkData<I>>) -> VoxelLookupFn<I> + Send + Sync>;

pub type TextureIndexMapperFn<I = u8> = Arc<dyn Fn(I) -> [u32; 3] + Send + Sync>;

#[inline]
pub const fn padded_chunk_shape(interior: UVec3) -> UVec3 {
    UVec3::new(interior.x + 2, interior.y + 2, interior.z + 2)
}

#[inline]
pub const fn padded_chunk_shape_uniform(edge: u32) -> UVec3 {
    UVec3::splat(edge + 2)
}

/// Meshes one chunk, returning its meshes and an optional bundle to insert on
/// the chunk entity.
///
/// See [`VoxelWorldConfig::chunk_meshing_delegate`].
pub type ChunkMeshingFn<I, UB> =
    Box<dyn FnMut(MeshingInput<I>) -> (ChunkMeshes, Option<UB>) + Send + Sync>;
pub type ChunkMeshingDelegate<I, UB> = Option<
    Box<
        dyn Fn(
                IVec3,
                LodLevel,
                UVec3,
                UVec3,
                Option<ChunkData<I>>,
            ) -> ChunkMeshingFn<I, UB>
            + Send
            + Sync,
    >,
>;

#[derive(Default, PartialEq, Eq)]
pub enum ChunkDespawnStrategy {
    /// Despawn chunks that are further than `spawning_distance` away from the camera
    /// or outside of the viewport. Chunks within `min_despawn_distance` of the
    /// camera are kept, even when they are outside of the viewport.
    #[default]
    FarAwayOrOutOfView,

    /// Only despawn chunks that are further than `spawning_distance` away from the camera.
    FarAway,
}

/// What a world knows about a chunk's voxels before the chunk is generated.
///
/// See [`VoxelWorldConfig::chunk_fill_hint`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FillHint<I = u8> {
    /// Nothing is known, so the chunk must be generated to find out.
    #[default]
    Unknown,
    /// Every voxel in the chunk is this one. `Uniform(WorldVoxel::Air)` means
    /// the chunk is empty, and `Uniform(WorldVoxel::Unset)` means the same.
    Uniform(WorldVoxel<I>),
}

#[derive(Default, PartialEq, Eq)]
pub enum ChunkSpawnStrategy {
    /// Spawn chunks that are within `spawning_distance` of the camera
    /// and also inside the viewport.
    #[default]
    CloseAndInView,

    /// Spawn chunks that are within `spawning_distance` of the camera, regardless of whether
    /// they are in the viewport or not. With the `FarAwayOrOutOfView` despawn strategy,
    /// chunks outside of the viewport are still only spawned within `min_despawn_distance`,
    /// since they would be despawned right away. If this strategy is used a flood fill will
    /// be used to find unspawned chunks and therefore it might make sense to lower the
    /// `spawning_rays` option. The flood fill crosses the chunks that a
    /// [`chunk_fill_hint`](VoxelWorldConfig::chunk_fill_hint) stands for without
    /// spawning them: see there for what that costs.
    Close,
}

/// How a spawning ray passes through a chunk that is opaque in places.
///
/// A ray sees through air, and through the voxels of the materials that
/// [`VoxelWorldConfig::translucent_materials`] declares. See
/// [`VoxelWorldConfig::spawning_ray_passage`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RayPassage {
    /// The ray leaves the chunk only by a face that the air and translucent
    /// voxels of the chunk join to the face the ray came in by. They join
    /// through voxels that share a face.
    ///
    /// This suits a mesh that draws each voxel as a block. A camera then sees
    /// through a chunk only along air and translucent voxels that share
    /// faces, so the rule never stops a ray before a chunk the camera could
    /// see.
    #[default]
    FaceJoined,
    /// As `FaceJoined`, but air and translucent voxels also join through
    /// voxels that share only an edge or a corner, and through the voxels
    /// just past the faces of the chunk.
    ///
    /// This suits a mesh that draws its surface between voxel samples, where
    /// air can show between voxels that share only an edge or a corner. It
    /// spawns more chunks hidden behind opaque voxels than `FaceJoined`, and
    /// costs each chunk task more.
    CornerJoined,
    /// The ray passes through every chunk that isn't opaque throughout, by any
    /// face.
    ///
    /// This suits a mesh that shows what lies past voxels of a material the
    /// world doesn't declare translucent, such as a mesh that draws some
    /// voxels smaller than a block. The other rules stop a ray at each such
    /// voxel. This rule spawns the most chunks hidden behind opaque voxels,
    /// and costs the chunk tasks nothing.
    AnyAir,
}

/// `bevy_voxel_world` configuation structs need to implement this trait
pub trait VoxelWorldConfig: Resource + Default + Clone {
    /// The type used to index materials. A value of this type will be stored in each voxel,
    /// so it's a good idea to keep it small.
    type MaterialIndex: Copy + Hash + PartialEq + Eq + Default + Send + Sync;

    /// A bundle of components that the meshing delegate gives a chunk as it
    /// meshes it, from the return value of `chunk_meshing_delegate`. Set it
    /// to `()` if you don't use it.
    ///
    /// The bundle goes on the chunk entity alone. The faces of translucent
    /// materials draw from child entities of the chunk, which don't carry
    /// it. A component that the drawing of those faces must see too, such as
    /// `RenderLayers`, reaches the children when the bundle holds it as
    /// `Propagate(RenderLayers::layer(1))` and the app adds
    /// `HierarchyPropagatePlugin::<RenderLayers>`.
    type ChunkUserBundle: Bundle + Clone;

    /// Maximum distance in chunks to spawn chunks, depending on the [`ChunkSpawnStrategy`]
    fn spawning_distance(&self) -> u32 {
        10
    }

    /// Distance in chunks around the camera within which chunks are spawned and never
    /// despawned, whether or not they are in view, regardless of the [`ChunkSpawnStrategy`]
    /// and [`ChunkDespawnStrategy`].
    fn min_despawn_distance(&self) -> u32 {
        1
    }

    /// Strategy for despawning chunks
    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::default()
    }

    /// Strategy for spawning chunks
    fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
        ChunkSpawnStrategy::default()
    }

    /// Maximum number of chunks spawned in a frame.
    ///
    /// Chunks within `min_despawn_distance` of a camera spawn first, nearest
    /// first. The others follow largest on screen first, ranked by their
    /// distance divided by their extent, so a coarse chunk far away ranks the
    /// same as a fine chunk nearby.
    fn max_spawn_per_frame(&self) -> usize {
        10000
    }

    /// Number of rays to cast when spawning chunks.
    ///
    /// A ray passes through generated chunks it can see through, as
    /// [`spawning_ray_passage`](Self::spawning_ray_passage) decides, and
    /// through missing chunks whose [fill hint](Self::chunk_fill_hint) says
    /// they are air. It spawns the first chunks past them. So chunks spawn
    /// from the camera outwards as the chunks in front of them are generated.
    ///
    /// Voxels of a material that
    /// [`translucent_materials`](Self::translucent_materials) declares don't
    /// stop a ray, so the chunks behind glass and the floor of a deep lake
    /// spawn. No setting makes a ray stop at them.
    ///
    /// The rays of a frame go through points spread evenly over each viewport
    /// and its [margin](Self::spawning_ray_margin). The points of each frame
    /// fall in the gaps the frames before it left, so over a few frames the
    /// rays cover the whole view finely.
    ///
    /// More rays find the chunks in view sooner, and spawn more chunks per
    /// frame. The time the rays take grows with their number.
    fn spawning_rays(&self) -> usize {
        100
    }

    /// How a spawning ray passes through a chunk that is opaque in places.
    ///
    /// A ray passes through chunks of air and translucent voxels, and stops at
    /// chunks that are opaque throughout (see
    /// [`spawning_rays`](Self::spawning_rays)). In a chunk that is opaque in
    /// places, the ray sees out only by the faces that the air and translucent
    /// voxels inside the chunk join to the face the ray came in by. A ray that
    /// passed through every such chunk would spawn every chunk behind the
    /// walls of a cave, though no camera sees them.
    ///
    /// The default, [`RayPassage::FaceJoined`], suits a mesh that draws voxels
    /// as blocks. Pick [`RayPassage::CornerJoined`] for a mesh that draws its
    /// surface between voxel samples, and [`RayPassage::AnyAir`] for a mesh
    /// that shows what lies past voxels the world doesn't declare translucent.
    ///
    /// Each chunk task works out which faces the air and translucent voxels of
    /// its chunk join, once its voxels are generated. The cost grows with the
    /// voxels of the chunk, and `CornerJoined` costs more than `FaceJoined`. A
    /// chunk whose own voxels are all air or translucent costs next to
    /// nothing, and so does one whose own voxels are all opaque under
    /// `FaceJoined`. A chunk keeps what its task worked out until the chunk
    /// generates again, so a change of rule reaches the chunks that exist as
    /// they regenerate.
    fn spawning_ray_passage(&self) -> RayPassage {
        RayPassage::default()
    }

    /// What the world knows about the voxels of the chunk at `key` before it is
    /// generated.
    ///
    /// Returns [`FillHint::Uniform`] when every voxel in the chunk is the same,
    /// and [`FillHint::Unknown`] otherwise, which is the default. Hints are an
    /// optional speed-up: the world works fully without them, and a hint never
    /// fills a chunk's data.
    ///
    /// Spawning rays pass through missing chunks hinted air and stop at missing
    /// chunks hinted opaque, and spawn neither. A world that hints where it is
    /// air and where it is opaque therefore streams only the chunks in
    /// between. Its rays reach those chunks, up to the spawning distance, in one
    /// frame instead of finding them chunk by chunk. Where no chunk covers a
    /// voxel, [`get_voxel`](crate::prelude::VoxelWorld::get_voxel) and
    /// [`raycast`](crate::prelude::VoxelWorld::raycast) answer from the hint of
    /// the voxel's level-0 chunk.
    ///
    /// A chunk hinted to be one translucent material throughout still spawns
    /// and generates, since it has faces to draw. Spawning rays pass through it
    /// as through air, before and after it spawns, so every chunk of a hinted
    /// lake spawns along with the floor below it.
    ///
    /// Chunks within `min_despawn_distance` of a camera spawn whatever their
    /// hint, and are generated through the voxel lookup delegate like any other.
    /// In debug builds, a generated chunk whose voxels disagree with its hint
    /// logs a warning, once per world. A chunk reached by a voxel edit, within
    /// the chunk or in the level-0 chunks its padding samples, is treated as
    /// `Unknown`, since the hint doesn't know about voxel edits.
    ///
    /// This is called for every missing chunk a spawning ray passes through. In
    /// a world with translucent materials, it is also called for every chunk a
    /// ray reaches that is spawned but not yet published. Keep it cheap: a few
    /// comparisons on the key, not a noise sample.
    ///
    /// With [`ChunkSpawnStrategy::Close`], the flood fill also crosses the
    /// hinted chunks within the spawning distance without spawning them, so as
    /// to reach the chunks past them. It calls this for each chunk around a
    /// hinted chunk it crosses. The flood fill remembers the hinted chunks it
    /// has crossed:
    ///
    /// - While the cameras stay still, it crosses each hinted chunk once.
    /// - While a camera moves, it crosses a bounded number of them again each
    ///   frame. A chunk past them that no spawning ray reaches, such as one
    ///   out of view, may then spawn some frames later.
    /// - When the config resource changes, as Bevy detects changes, it crosses
    ///   every hinted chunk afresh. A system that takes the config by `ResMut`
    ///   every frame therefore has it cross every hinted chunk every frame.
    ///
    /// The hint must hold at every LOD level: a chunk above level 0 is uniform
    /// only when its whole extent is.
    fn chunk_fill_hint(&self, _key: ChunkKey) -> FillHint<Self::MaterialIndex> {
        FillHint::Unknown
    }

    /// How far outside of the viewports spawning rays should get cast. Higher values will
    /// will reduce the likelyhood of chunks popping in, but will also increase cpu load.
    fn spawning_ray_margin(&self) -> u32 {
        25
    }

    /// Debugging aids
    fn debug_draw_chunks(&self) -> bool {
        false
    }

    /// A function that maps voxel materials to texture coordinates.
    /// The input is the material index, and the output is a slice of three indexes into an array texture.
    /// The three values correspond to the top, sides and bottom of the voxel. For example,
    /// if the slice is `[1,2,2]`, the top will use texture index 1 and the sides and bottom will use texture
    /// index 2.
    ///
    /// With the `sub_grids` feature it maps the voxels of sub-grids' chunks
    /// too, with no word of which grid they are on.
    ///
    /// A world given a set of material looks by
    /// [`VoxelWorld::set_looks`](crate::prelude::VoxelWorld::set_looks) takes
    /// this from the set instead, until it is given `None`.
    fn texture_index_mapper(&self) -> TextureIndexMapperFn<Self::MaterialIndex> {
        Arc::new(|_mat| [0, 0, 0])
    }

    /// A function that returns a function that returns true if a voxel exists at the given position
    ///
    /// The delegate will be called every time a new chunk needs to be computed. The delegate should
    /// return a function that can be called to check if a voxel exists at a given position. This function
    /// needs to be thread-safe, since chunk computation happens on a separate thread.
    ///
    /// With sky light on, a lookup must return the same voxel for a position every
    /// time: see `Sky` in the `light_propagation` feature.
    fn voxel_lookup_delegate(&self) -> VoxelLookupDelegate<Self::MaterialIndex> {
        Box::new(|_, _, _| Box::new(|_, _| WorldVoxel::Unset))
    }

    /// Makes the meshing function of one chunk, for a mesher of your own.
    ///
    /// The delegate is called with the position of the chunk in level-0
    /// chunks, its LOD level, its data and mesh shapes, and its previous data
    /// if the chunk was generated before. The function it returns runs on a
    /// thread of the task pool, so it may take as long as it needs.
    ///
    /// The function gets a [`MeshingInput`] and returns [`ChunkMeshes`], with
    /// an optional bundle to insert on the chunk entity. A mesher whose faces
    /// are all opaque returns `(mesh.into(), None)`. A mesher that adds to the
    /// built-in mesher calls
    /// [`generate_chunk_mesh`](crate::custom_meshing::generate_chunk_mesh) with
    /// the input. The faces a mesher shows should follow the face rules in
    /// [`MeshingInput::materials`], so that they agree with the rest of the
    /// world.
    ///
    /// The function builds the mesh as for a level-0 chunk, with the corner of
    /// the first voxel of the chunk at (1, 1, 1), just inside the padding. The
    /// crate scales the mesh of a chunk above level 0 up to the extent of the
    /// chunk. Only positions are scaled, and other attributes are left as
    /// built. A mesher whose texture coordinates advance by one per voxel
    /// should scale them by `1 << lod_level` itself, as `generate_chunk_mesh`
    /// does, so that the texture stays the same size at every level.
    ///
    /// With the `sub_grids` feature, the delegate meshes the chunks of
    /// sub-grids too. The chunk of a sub-grid is at level 0. The delegate gets
    /// its position on the grid of the sub-grid, and isn't told which grid it
    /// is on. A chunk holding the same voxels then meshes the same in any
    /// grid, and the grids share its mesh.
    fn chunk_meshing_delegate(
        &self,
    ) -> ChunkMeshingDelegate<Self::MaterialIndex, Self::ChunkUserBundle> {
        None
    }

    /// A tuple of the path to the texture and the number of indexes in the texture. `None` if no texture is used.
    ///
    /// A world given a set of material looks by
    /// [`VoxelWorld::set_looks`](crate::prelude::VoxelWorld::set_looks) takes
    /// this from the set instead, until it is given `None`.
    fn voxel_texture(&self) -> Option<(String, u32)> {
        None
    }

    /// Custom material will not get initialized if this returns false. When this is false,
    /// `VoxelWorldMaterialHandle` needs to be manually added with a reference to the material handle.
    /// All worlds with the same material type that return false share that handle.
    ///
    /// This can be used for example if you need to wait for a texture image to load before
    /// the material can be used.
    fn init_custom_materials(&self) -> bool {
        true
    }

    /// The LOD level the chunk at `chunk_position`, in level-0 chunks, should
    /// have for the camera at `camera_position`. Defaults to `0` for all chunks.
    ///
    /// The streaming policy picks the level at a position from the top down.
    /// Starting from the coarsest chunk containing the position, it splits a
    /// chunk while this function asks for a finer level than the chunk has. It
    /// asks about the chunk's level-0 chunk nearest the camera, so each chunk is
    /// as coarse as its nearest point allows. The coarsest level in use is what
    /// this returns at the spawning distance.
    ///
    /// When a position's level changes, the chunks at the new level spawn first,
    /// and the old ones retire once the new ones cover them. The levels overlap
    /// briefly instead of leaving a hole. A new chunk hidden from every camera
    /// behind opaque chunks isn't waited for, since it may never spawn. Chunks
    /// generate largest on screen first, so far coarse chunks fill in alongside
    /// near fine ones.
    ///
    /// The level must not get finer with distance: for one camera and one
    /// `previous_lod`, a chunk farther from the camera than another must get a
    /// level at least as coarse. The streaming policy relies on this to call the
    /// function for only a few chunks.
    ///
    /// `previous_lod` is the level of the chunk covering the position now, or
    /// `None` when no chunk covers it yet. Implementors can use it to add
    /// hysteresis. While a split or merge is under way, it is the finer of the
    /// two levels.
    fn chunk_lod(
        &self,
        _chunk_position: IVec3,
        _previous_lod: Option<LodLevel>,
        _camera_position: Vec3,
    ) -> LodLevel {
        0
    }

    /// The padded shape of the voxel data generated for a chunk at the given LOD
    /// level.
    ///
    /// The default is the padded `CHUNK_SIZE` cube at every level, so a chunk at
    /// level `L` samples the world every `1 << L` voxels. A larger shape at a
    /// level samples its chunks more densely.
    fn chunk_data_shape(&self, _lod_level: LodLevel) -> UVec3 {
        UVec3::splat(PADDED_CHUNK_SIZE)
    }

    /// The padded shape that chunks at the given LOD level are meshed at. The
    /// default is the padded `CHUNK_SIZE` cube at every level.
    ///
    /// The built-in mesher meshes at most a padded 64 voxels along each axis.
    /// It resamples a larger shape down to 64, and the world warns once,
    /// naming the level. A larger shape needs a
    /// [`chunk_meshing_delegate`](Self::chunk_meshing_delegate) of your own.
    fn chunk_meshing_shape(&self, _lod_level: LodLevel) -> UVec3 {
        UVec3::splat(PADDED_CHUNK_SIZE)
    }

    /// Maximum number of chunk tasks that may run at once.
    ///
    /// Chunk tasks start in the order chunks spawn in (see
    /// [`max_spawn_per_frame`](Self::max_spawn_per_frame)). Only as many start
    /// at a time as keep the task pool busy until the next frame. A cap below
    /// that holds chunks back further, leaving room on the pool for other work.
    fn max_active_chunk_threads(&self) -> usize {
        usize::MAX
    }

    /// Whether chunk entities should be parented to the world root entity.
    ///
    /// Parenting makes it easy to transform or hide the entire voxel world at once,
    /// but it also forces Bevy's transform propagation system to walk the entire
    /// hierarchy whenever chunks spawn/despawn. Worlds with large numbers of chunks
    /// streaming into and out of view will perform better without a world_root.
    fn attach_chunks_to_root(&self) -> bool {
        true
    }

    fn init_root(&self, mut _commands: Commands, _root: Entity) {}

    /// The world's light propagation settings, or `None` for no light, the
    /// default.
    ///
    /// Whether this returns `None` is read once at plugin build. See
    /// [`LightPropagation`] for what light does and when each setting applies.
    #[cfg(feature = "light_propagation")]
    fn light_propagation(&self) -> Option<LightPropagation> {
        None
    }

    /// The materials whose voxels give off light, and how much. Empty by
    /// default, and then no chunk looks for light sources among its voxels.
    ///
    /// Relights on change. A change to the level of a material, or a material
    /// added or dropped, relights like a change of reach: every chunk with a
    /// solid looks for its emissive voxels again, in a relight task on the
    /// task pool. The neighbours of such a chunk then relight again where its
    /// emissive voxels changed.
    ///
    /// Each [`Emission`] can give its light a colour. A change of colour alone
    /// changes no level, so it relights fewer chunks: only those that hold an
    /// emissive voxel of a recoloured material, or have one in the 26 chunks
    /// around them. They relight nearest the camera first, and show their old
    /// light until the new light lands. Two colours that are the same once
    /// [`Emission::with_color`] scales them give the same light, so a change
    /// from one to the other relights nothing.
    ///
    /// Either kind of change also solves again, on the task pool, each chunk
    /// above LOD level 0 that holds a changed material. Such a chunk shows its
    /// old light until then.
    ///
    /// Up to 8,192 emissive materials can each have a light colour of their
    /// own. A world declaring more warns once, and gives each material past
    /// the 8,192nd the light colour of the earlier material nearest its own.
    ///
    /// The first time a running world switches between emissive materials
    /// that are all white and emissive materials with another colour, its
    /// chunk shaders compile for the new case, and that frame waits for them.
    /// A later switch waits only for shaders that haven't compiled for the new
    /// case yet, such as those of a camera added since.
    ///
    /// Used only by a world whose
    /// [`light_propagation`](Self::light_propagation) returns a config.
    #[cfg(feature = "light_propagation")]
    ///
    /// A world given a set of material looks by
    /// [`VoxelWorld::set_looks`](crate::prelude::VoxelWorld::set_looks) takes
    /// this from the set instead, until it is given `None`.
    fn emissive_materials(&self) -> Vec<(Self::MaterialIndex, Emission)> {
        Vec::new()
    }

    /// The materials whose voxels let light and sight through, and how each one
    /// draws. Empty by default, and then every solid voxel is opaque and the
    /// world does no work for translucency.
    ///
    /// A translucent voxel shows the faces of the voxels beside it, as air does,
    /// and its own faces draw with the alpha of its texture: see [`Translucency`]
    /// for how each draws and which faces show. Spawning rays pass translucent
    /// voxels, so chunks seen through glass or water spawn. In every other way a
    /// translucent voxel is solid. Ray casts hit it, unless the filter of the ray
    /// cast skips its material, and edits, edit deltas, fill hints and dislodged
    /// fragments treat it as any solid voxel.
    ///
    /// A material listed twice takes its first entry. A material can be emissive
    /// and translucent at once, such as a glowing crystal. The light it gives off
    /// leaves it unfiltered, and light from elsewhere passing through it takes its
    /// light filter.
    ///
    /// Only a world with light propagation reads light filters. Any other world
    /// draws translucent faces as declared and ignores the filters.
    ///
    /// # Changes
    ///
    /// The list is read again each time the config changes, and each change
    /// redoes only what it needs:
    ///
    /// - A change of light filter alone relights every chunk that holds a solid
    ///   voxel, as a change of sky reach does. Sky light also forgets the light
    ///   filters it remembers of chunk positions that aren't loaded, and reads
    ///   those positions again as it needs them.
    /// - A change of how a material draws, such as cutout to blended, its inner
    ///   faces or its ambient occlusion, meshes the chunks again from the voxels
    ///   and light they already have.
    /// - Making a material translucent or opaque generates the chunks that hold a
    ///   solid voxel again, which also meshes and relights them.
    ///
    /// Each change works through the chunks nearest the camera first, and each
    /// chunk shows its old look until its new one lands. So the time a change
    /// takes to land everywhere grows with the number of loaded chunks.
    ///
    /// The first time a running world switches between light filters that are all
    /// colourless and light filters with a colour, its chunk shaders compile for
    /// the new case, and that frame waits for them.
    ///
    /// A world given a set of material looks by
    /// [`VoxelWorld::set_looks`](crate::prelude::VoxelWorld::set_looks) takes
    /// this from the set instead, until it is given `None`.
    fn translucent_materials(&self) -> Vec<(Self::MaterialIndex, Translucency)> {
        Vec::new()
    }

    /// How the translucent faces of the world draw. The defaults suit most worlds.
    ///
    /// Read again each time the config changes. See [`TranslucentLook`] for what
    /// each setting does, and what a change of it redoes.
    fn translucent_look(&self) -> TranslucentLook {
        TranslucentLook::default()
    }

    /// How the default material samples the voxel texture of the world, whether
    /// it comes from [`voxel_texture`](Self::voxel_texture) or from a set of
    /// material looks: `Nearest`, the default, keeps each texel sharp, and
    /// `Linear` blends between them. It sets the minifying and magnifying
    /// filters, in place of any sampler the image of the texture has. A custom
    /// material samples its own textures, and ignores it.
    ///
    /// Read again each time the config changes. A change builds the voxel
    /// texture again, with no remesh.
    fn texture_filtering(&self) -> ImageFilterMode {
        ImageFilterMode::Nearest
    }

    /// The largest side of a layer of the array texture the world builds from
    /// a set of material looks, 1024 by default. A larger image is scaled
    /// down to it by averaging, so one large image doesn't make every layer
    /// large. A cap that isn't a power of two counts as the power of two
    /// below it.
    ///
    /// Read again each time the config changes. A change builds the array
    /// texture again. The [`material_looks`](crate::material_looks) module
    /// docs say what happens to images past the limits of the render device.
    fn texture_side_cap(&self) -> u32 {
        1024
    }

    /// The world's settings for finding dislodged fragments, or `None` for
    /// no detection, the default.
    ///
    /// Whether this returns `None` is read once at plugin build, and a world
    /// that returns `None` gets no detection systems. The settings themselves
    /// are read at each check, so they can change while the game runs.
    ///
    /// With detection on, each commit of local voxel edits that leaves a
    /// voxel cleared, dug, or set to a material in
    /// [`non_carrying`](FragmentDetection::non_carrying) starts a check of
    /// what that cut off. A few frames later, a
    /// [`FragmentDislodged`](crate::prelude::FragmentDislodged) arrives for
    /// each dislodged fragment. Applied edit deltas, forgets and
    /// regenerating chunks never start a check. A game without sub-grids
    /// turns a fragment into debris by setting air wherever
    /// [`contains`](crate::prelude::FragmentDislodged::contains) holds. With
    /// `sub_grids`, sub-grids are checked too, and the crate can lift each
    /// fragment itself, with `FragmentDetection::auto_lift`.
    ///
    /// A check's cost grows with its [`limit`](FragmentDetection::limit) and
    /// with how many separate pieces a commit's digs touch, and a sub-grid's
    /// check grows with the sub-grid's size. A region edited
    /// in every frame holds its check back until the edits stop. In a
    /// multiplayer game, opt in only the authority's world, so that clients
    /// never disagree about what fell.
    #[cfg(feature = "dislodged_fragments")]
    fn detect_dislodged_fragments(
        &self,
    ) -> Option<FragmentDetection<Self::MaterialIndex>> {
        None
    }
}

/// Makes the meshing function of the built-in mesher, which meshes with
/// [`generate_chunk_mesh`].
pub fn default_chunk_meshing_delegate<I: Copy + Eq + std::hash::Hash, UB: Bundle>(
    _pos: IVec3,
    _lod_level: LodLevel,
    _data_shape: UVec3,
    _mesh_shape: UVec3,
    _previous_data: Option<ChunkData<I>>,
) -> ChunkMeshingFn<I, UB> {
    Box::new(|input| (generate_chunk_mesh(&input), None))
}

/// A predefined world config that can be used instead of creating your own
/// config struct. Mostly used for test and examples that don't need config.
#[derive(Resource, Clone, Default)]
pub struct DefaultWorld;

impl DefaultWorld {}

impl VoxelWorldConfig for DefaultWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn texture_index_mapper(
        &self,
    ) -> Arc<dyn Fn(Self::MaterialIndex) -> [u32; 3] + Send + Sync> {
        Arc::new(|mat| match mat {
            0 => [0, 0, 0],
            1 => [1, 1, 1],
            2 => [2, 2, 2],
            3 => [3, 3, 3],
            _ => [0, 0, 0],
        })
    }
}
