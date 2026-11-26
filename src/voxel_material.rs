use std::marker::PhantomData;

use bevy::image::{
    CompressedImageFormats, ImageAddressMode, ImageSampler, ImageType,
    TextureReinterpretationError,
};
use bevy::{
    asset::{uuid_handle, RenderAssetUsages},
    mesh::{MeshVertexAttribute, MeshVertexBufferLayoutRef, VertexAttributeDescriptor},
    pbr::{
        ExtendedMaterial, MaterialExtension, MaterialExtensionKey,
        MaterialExtensionPipeline, MeshPipelineKey,
    },
    prelude::*,
    reflect::TypePath,
    render::render_resource::{
        AsBindGroup, FragmentState, RenderPipelineDescriptor,
        SpecializedMeshPipelineError, TextureViewDescriptor, TextureViewDimension,
        VertexFormat,
    },
    shader::{Shader, ShaderDefVal, ShaderRef},
};

use crate::configuration::VoxelWorldConfig;
use crate::material_table::WorldMaterials;
use crate::plugin::WorldMaterial;
use crate::texture_mips::with_mips;
use crate::translucency::Mips;

/// Keeps track of the loading status of the image used for the voxel texture of
/// world `C`, and of the mips built from it. Only worlds with the default
/// material have one.
#[derive(Resource)]
pub(crate) struct LoadingTexture<C> {
    pub is_loaded: bool,
    /// The image the default material samples. It is the loaded texture
    /// until the world first turns mips on, and from then on an image the
    /// world holds alone, built from `source`.
    pub handle: Handle<Image>,
    pub layers: u32,
    /// A copy of the loaded texture on the CPU, taken when the world first
    /// builds an image of its own. Holding the copy rather than the loaded
    /// image keeps one texture of the world on the GPU.
    source: Option<Image>,
    /// The mips of the image of `handle`, with the cutout layers they were
    /// built for, or `None` for an image without mips.
    built: Option<(Mips, Vec<u32>)>,
    _world: PhantomData<C>,
}

impl<C> LoadingTexture<C> {
    pub fn new(is_loaded: bool, handle: Handle<Image>, layers: u32) -> Self {
        Self {
            is_loaded,
            handle,
            layers,
            source: None,
            built: None,
            _world: PhantomData,
        }
    }
}

/// A material that samples the voxel texture of a world with the default
/// material, so mips can point it at another image.
pub(crate) trait VoxelTextureMaterial: Material {
    fn voxels_texture_mut(&mut self) -> &mut Handle<Image>;
}

impl VoxelTextureMaterial for DefaultVoxelMaterial {
    fn voxels_texture_mut(&mut self) -> &mut Handle<Image> {
        &mut self.extension.voxels_texture
    }
}

#[cfg(feature = "light_propagation")]
impl VoxelTextureMaterial
    for crate::light::material::VoxelWorldMaterial<DefaultVoxelMaterial>
{
    fn voxels_texture_mut(&mut self) -> &mut Handle<Image> {
        &mut self.base.extension.voxels_texture
    }
}

/// Builds a new voxel texture for world `C` when the mips its translucent
/// look asks for differ from those of the texture it draws, and points every
/// instance of the default material at it.
///
/// The mips of a texture depend on the kind in `TranslucentLook::mips` and on
/// the layers that cutout materials map to, so a change of either builds
/// again. Each build makes a new image, since Bevy writes only the top level
/// when an image keeps its descriptor. Turning mips off builds an image
/// without them from the copy of the loaded texture.
///
/// A texture that `with_mips` can't read keeps drawing without mips, and the
/// world warns once.
pub(crate) fn follow_mips<C: VoxelWorldConfig, M: VoxelTextureMaterial>(
    config: Res<C>,
    world_materials: Res<WorldMaterials<C>>,
    mut texture: ResMut<LoadingTexture<C>>,
    mut images: ResMut<Assets<Image>>,
    world_material: Res<WorldMaterial<C, M>>,
    mut materials: ResMut<Assets<M>>,
) {
    if !texture.is_loaded {
        return;
    }
    let wanted = world_materials.look.mips.map(|kind| {
        let mapper = config.texture_index_mapper();
        let mut layers: Vec<u32> = world_materials
            .table
            .cutout_materials()
            .into_iter()
            .flat_map(|material| mapper(material))
            .collect();
        layers.sort_unstable();
        layers.dedup();
        (kind, layers)
    });
    if wanted == texture.built {
        return;
    }

    let texture = &mut *texture;
    if texture.source.is_none() {
        let Some(loaded) = images.get(&texture.handle) else {
            return;
        };
        texture.source = Some(loaded.clone());
    }
    let source = texture.source.as_ref().expect("the source was just copied");
    let image = match &wanted {
        None => source.clone(),
        Some((kind, layers)) => {
            let is_cutout = |layer| layers.binary_search(&layer).is_ok();
            match with_mips(source, is_cutout, *kind) {
                Ok(image) => image,
                Err(err) => {
                    warn_once!("The voxel texture gets no mips: {err}");
                    texture.built = wanted;
                    return;
                }
            }
        }
    };
    texture.built = wanted;
    texture.handle = images.add(image);
    for instance in world_material.instances() {
        if let Some(mut material) = materials.get_mut(instance) {
            *material.voxels_texture_mut() = texture.handle.clone();
        }
    }
}

/// The crate's chunk shader, the default material's vertex and fragment
/// shader.
///
/// Its vertex shader returns the outputs the [`rendering`](crate::rendering)
/// module docs list, so a custom material can keep it and bring only a
/// fragment shader. Its fragment shader picks each face's top, side or bottom
/// texture from the face's local normal, so a voxel's top texture stays on its
/// own top however its chunk turns.
pub const VOXEL_TEXTURE_SHADER_HANDLE: Handle<Shader> =
    uuid_handle!("df1398dc-56ad-4cd7-9bc2-7678cab2f144");

/// The shader module with the vertex input and output of chunk meshes, imported
/// as `bevy_voxel_world::voxel_io`.
///
/// Its `VoxelVertex` reads the attributes at the locations `vertex_layout`
/// gives them, and its `VoxelVertexOutput` is what the crate's vertex shader
/// returns, with the fields and spaces the `rendering` module docs list. A
/// custom material that keeps the crate's vertex shader can take a
/// `VoxelVertexOutput` in its fragment shader.
pub(crate) const VOXEL_IO_SHADER_HANDLE: Handle<Shader> =
    uuid_handle!("6f0e7d43-1b8a-4c52-9d3e-a2b4c6d8e0f1");

/// The prepass and shadow shader of the cutout variants of the default
/// material, which masks by the texture array.
const MASKED_PREPASS_SHADER_HANDLE: Handle<Shader> =
    uuid_handle!("3c8a1f52-7d4e-4b9a-a6e1-0f2d5c7b9e48");

/// Adds the crate's shaders to `shaders`.
pub(crate) fn add_shaders(shaders: &mut Assets<Shader>) {
    // An embedded path gives the module its import path.
    let voxel_io = Shader::from_wesl(
        include_str!("shaders/voxel_io.wesl"),
        "embedded://bevy_voxel_world/voxel_io.wesl",
    );
    shaders
        .insert(VOXEL_IO_SHADER_HANDLE.id(), voxel_io)
        .unwrap();
    let masked_prepass = Shader::from_wesl(
        include_str!("shaders/masked_prepass.wesl"),
        "embedded://bevy_voxel_world/masked_prepass.wesl",
    );
    shaders
        .insert(MASKED_PREPASS_SHADER_HANDLE.id(), masked_prepass)
        .unwrap();
    #[cfg(feature = "light_propagation")]
    crate::light::material::add_light_shader(shaders);
}

pub const ATTRIBUTE_TEX_INDEX: MeshVertexAttribute =
    MeshVertexAttribute::new("TextureIndex", 989640910, VertexFormat::Uint32x3);

pub fn vertex_layout() -> Vec<VertexAttributeDescriptor> {
    vec![
        Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
        Mesh::ATTRIBUTE_NORMAL.at_shader_location(1),
        Mesh::ATTRIBUTE_UV_0.at_shader_location(2),
        //Mesh::ATTRIBUTE_TANGENT.at_shader_location(4),
        Mesh::ATTRIBUTE_COLOR.at_shader_location(5),
        //Mesh::ATTRIBUTE_JOINT_INDEX.at_shader_location(6),
        //Mesh::ATTRIBUTE_JOINT_WEIGHT.at_shader_location(7),
        ATTRIBUTE_TEX_INDEX.at_shader_location(8),
    ]
}
/// The extension of the default material: the texture array of the world.
///
/// The `MaterialExtension` impl keeps the prepass and shadows that
/// `MaterialExtension` turns on by default. The `Material` impl, which turns
/// the prepass off, doesn't apply to the extended material.
#[derive(Asset, AsBindGroup, Debug, Clone, Default, TypePath)]
#[bind_group_data(StandardVoxelMaterialKey)]
pub(crate) struct StandardVoxelMaterial {
    #[texture(100, dimension = "2d_array")]
    #[sampler(101)]
    pub voxels_texture: Handle<Image>,
    /// Whether the material draws cutout faces, whose prepass and shadows then
    /// mask by the texture array. It reaches `specialize` through
    /// [`StandardVoxelMaterialKey`].
    pub cutout: bool,
}

/// The part of [`StandardVoxelMaterial`] that picks its pipeline.
///
/// Bevy gives `specialize` this key and not the material. The mesh key alone
/// can't tell cutout faces from blended ones in a shadow pass, where both may
/// discard.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct StandardVoxelMaterialKey {
    cutout: bool,
}

impl From<&StandardVoxelMaterial> for StandardVoxelMaterialKey {
    fn from(material: &StandardVoxelMaterial) -> Self {
        Self {
            cutout: material.cutout,
        }
    }
}

impl Material for StandardVoxelMaterial {
    fn enable_prepass() -> bool {
        false
    }
}

impl MaterialExtension for StandardVoxelMaterial {
    fn fragment_shader() -> ShaderRef {
        VOXEL_TEXTURE_SHADER_HANDLE.into()
    }

    fn vertex_shader() -> ShaderRef {
        VOXEL_TEXTURE_SHADER_HANDLE.into()
    }

    /// Gives the main pass the vertex layout of the crate, and the prepass of
    /// cutout faces the masking prepass shader.
    ///
    /// The prepass of opaque, blended and multiplied faces keeps the shader of
    /// `StandardMaterial`, so a blended face that casts a shadow casts a full
    /// one. The deferred prepass keeps the shader of `StandardMaterial` too,
    /// since the default material draws forward.
    ///
    /// Cutout faces under alpha to coverage with MSAA reach the prepass with
    /// `BLEND_ALPHA_TO_COVERAGE` instead of `MAY_DISCARD`. The prepass of Bevy
    /// then never discards, and has no fragment stage at all where it writes
    /// only depth. Those faces take the masking shader too, with a fragment
    /// stage of its own where Bevy gives none, so a depth prepass shows what
    /// lies behind their holes.
    fn specialize(
        _pipeline: &MaterialExtensionPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        layout: &MeshVertexBufferLayoutRef,
        key: MaterialExtensionKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        let prepass = descriptor
            .vertex
            .shader_defs
            .contains(&ShaderDefVal::Bool("PREPASS_PIPELINE".into(), true));
        if !prepass {
            descriptor.vertex.buffers = vec![layout.0.get_layout(&vertex_layout())?];
            return Ok(());
        }
        let may_discard = key.mesh_key.intersects(
            MeshPipelineKey::MAY_DISCARD | MeshPipelineKey::BLEND_ALPHA_TO_COVERAGE,
        );
        let masks = key.bind_group_data.cutout
            && may_discard
            && !key.mesh_key.contains(MeshPipelineKey::DEFERRED_PREPASS);
        if !masks {
            return Ok(());
        }
        let shader_defs = descriptor.vertex.shader_defs.clone();
        let fragment = descriptor.fragment.get_or_insert_with(|| FragmentState {
            shader_defs,
            ..default()
        });
        fragment.shader = MASKED_PREPASS_SHADER_HANDLE;
        descriptor.vertex.shader = MASKED_PREPASS_SHADER_HANDLE;
        descriptor.vertex.buffers = vec![layout.0.get_layout(&masked_prepass_layout())?];
        Ok(())
    }
}

/// The attributes the masking prepass shader reads, at the locations
/// [`vertex_layout`] gives them.
fn masked_prepass_layout() -> Vec<VertexAttributeDescriptor> {
    vec![
        Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
        Mesh::ATTRIBUTE_NORMAL.at_shader_location(1),
        Mesh::ATTRIBUTE_UV_0.at_shader_location(2),
        ATTRIBUTE_TEX_INDEX.at_shader_location(8),
    ]
}

/// The material of worlds that don't call `with_material`.
pub(crate) type DefaultVoxelMaterial =
    ExtendedMaterial<StandardMaterial, StandardVoxelMaterial>;

/// Makes the default material of world `C`, ready to be added as an asset.
///
/// The material samples the world's voxel texture, or the built-in texture if
/// the world has none. Chunks wait for a voxel texture loaded from a file until
/// `prepare_texture` has made it an array texture.
pub(crate) fn default_material<C: VoxelWorldConfig>(
    app: &mut App,
    config: &C,
) -> DefaultVoxelMaterial {
    let loading_texture: LoadingTexture<C> = match config.voxel_texture() {
        Some((img_path, layers)) => {
            let asset_server = app.world().resource::<AssetServer>();
            LoadingTexture::new(false, asset_server.load(img_path), layers)
        }
        None => {
            let mut image = Image::from_buffer(
                include_bytes!("shaders/default_texture.png"),
                ImageType::MimeType("image/png"),
                CompressedImageFormats::default(),
                false,
                ImageSampler::Default,
                RenderAssetUsages::default(),
            )
            .unwrap();
            prepare_voxel_texture(&mut image, 4)
                .expect("default voxel texture should be a valid 4-layer array texture");
            let handle = app.world_mut().resource_mut::<Assets<Image>>().add(image);
            LoadingTexture::new(true, handle, 0)
        }
    };

    let material = ExtendedMaterial {
        base: StandardMaterial {
            reflectance: 0.05,
            metallic: 0.05,
            perceptual_roughness: 0.95,
            ..default()
        },
        extension: StandardVoxelMaterial {
            voxels_texture: loading_texture.handle.clone(),
            cutout: false,
        },
    };

    app.insert_resource(loading_texture);
    app.add_systems(Update, prepare_texture::<C>);
    material
}

pub(crate) fn prepare_texture<C: VoxelWorldConfig>(
    asset_server: Res<AssetServer>,
    mut loading_texture: ResMut<LoadingTexture<C>>,
    mut images: ResMut<Assets<Image>>,
) {
    if loading_texture.is_loaded
        || !matches!(
            asset_server.get_load_state(loading_texture.handle.clone().id()),
            Some(bevy::asset::LoadState::Loaded)
        )
    {
        return;
    }

    let mut image = images.get_mut(&loading_texture.handle).unwrap();
    if let Err(err) = prepare_voxel_texture(&mut image, loading_texture.layers) {
        warn_once!("Failed to prepare voxel texture as a texture array: {err}");
    }

    loading_texture.is_loaded = true;
}

pub(crate) fn prepare_voxel_texture(
    image: &mut Image,
    texture_layers: u32,
) -> Result<(), TextureReinterpretationError> {
    set_repeat_sampler(image);
    // Worlds with the same texture path share one image, so another world may
    // already have made it an array texture, perhaps with a blank layer from
    // `add_layer_if_cube_compatible`.
    let layers = image.texture_descriptor.size.depth_or_array_layers;
    let is_array =
        texture_layers > 1 && (layers == texture_layers || layers == texture_layers + 1);
    if !is_array {
        image.reinterpret_stacked_2d_as_array(texture_layers)?;
        add_layer_if_cube_compatible(image);
    }
    image.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        ..default()
    });

    Ok(())
}

/// Adds a blank layer to an array texture whose layers are square and a
/// multiple of six in number.
///
/// wgpu's OpenGL backend, which WebGL2 runs on, takes such a texture for an
/// array of cube maps. WebGL2 has no cube map arrays, so the texture would
/// sample black, and so would every chunk. The blank layer comes after the
/// last tile, so no texture index reaches it.
fn add_layer_if_cube_compatible(image: &mut Image) {
    let size = image.texture_descriptor.size;
    if size.width != size.height || !size.depth_or_array_layers.is_multiple_of(6) {
        return;
    }
    let Some(data) = image.data.as_mut() else {
        return;
    };
    let layer_bytes = data.len() / size.depth_or_array_layers as usize;
    data.resize(data.len() + layer_bytes, 0);
    image.texture_descriptor.size.depth_or_array_layers += 1;
}

pub(crate) fn set_repeat_sampler(image: &mut Image) {
    let descriptor = image.sampler.get_or_init_descriptor();
    descriptor.address_mode_u = ImageAddressMode::Repeat;
    descriptor.address_mode_v = ImageAddressMode::Repeat;
    descriptor.address_mode_w = ImageAddressMode::Repeat;
}
