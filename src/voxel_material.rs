use std::marker::PhantomData;

use bevy::image::{
    CompressedImageFormats, ImageAddressMode, ImageFilterMode, ImageSampler, ImageType,
    TextureReinterpretationError,
};
use bevy::render::renderer::RenderDevice;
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
        AsBindGroup, Extent3d, FragmentState, RenderPipelineDescriptor,
        SpecializedMeshPipelineError, TextureDimension, TextureFormat,
        TextureViewDescriptor, TextureViewDimension, VertexFormat,
    },
    shader::{Shader, ShaderDefVal, ShaderRef},
};

use crate::configuration::VoxelWorldConfig;
use crate::material_table::WorldMaterials;
use crate::materials::{
    usable_layers, MaterialImage, MaterialImageId, PreparedMaterialSet, UNTEXTURED_LAYER,
};
use crate::plugin::WorldMaterial;
use crate::texture_mips::{scaled_down, with_mips};
use crate::translucency::Mips;

/// Keeps track of the loading status of the image used for the voxel texture of
/// world `C`, and of the images built from it or from its material set.
/// Only worlds with the default material have one.
#[derive(Resource)]
pub(crate) struct LoadingTexture<C> {
    /// Whether the configured texture is ready, independent of the set.
    is_loaded: bool,
    /// The image the default material samples. A world that needs mips,
    /// different filtering or a material set builds its own image from
    /// the loaded texture or from the images of the set.
    pub handle: Handle<Image>,
    /// The loaded texture, until the world copies it to `source`.
    loaded: Option<Handle<Image>>,
    pub layers: u32,
    /// A copy of the loaded texture on the CPU, taken when the world first
    /// builds an image from it. Holding the copy rather than the loaded image
    /// keeps one texture of the world on the GPU.
    source: Option<Image>,
    /// What the image of `handle` was built from: the images of a set of
    /// materials, in the order of its layers, with the cap on the side
    /// of a layer, or `None` for the loaded texture; its mips, with the cutout
    /// layers they were built for, or `None` for an image without mips; and
    /// its filtering.
    built: Built,
    _world: PhantomData<C>,
}

/// What a voxel texture was built from: see [`LoadingTexture`].
type Built = (
    Option<(Vec<MaterialImageId>, u32)>,
    Option<(Mips, Vec<u32>)>,
    ImageFilterMode,
);

impl<C> LoadingTexture<C> {
    /// An active set supplies its own texture even while the config loads.
    pub fn ready(&self) -> bool {
        self.is_loaded || self.built.0.is_some()
    }

    /// The texture of `handle`, of `layers` stacked layers, which samples by
    /// `filtering` once it's loaded and prepared.
    pub fn new(
        is_loaded: bool,
        handle: Handle<Image>,
        layers: u32,
        filtering: ImageFilterMode,
    ) -> Self {
        Self {
            is_loaded,
            loaded: Some(handle.clone()),
            handle,
            layers,
            source: None,
            built: (None, None, filtering),
            _world: PhantomData,
        }
    }
}

/// A material that samples the voxel texture and the colour table of a world
/// with the default material, so mips and a grown table can point it at
/// another image.
pub(crate) trait VoxelTextureMaterial: Material {
    fn voxels_texture_mut(&mut self) -> &mut Handle<Image>;
    fn material_colors_mut(&mut self) -> &mut Handle<Image>;
}

impl VoxelTextureMaterial for DefaultVoxelMaterial {
    fn voxels_texture_mut(&mut self) -> &mut Handle<Image> {
        &mut self.extension.voxels_texture
    }

    fn material_colors_mut(&mut self) -> &mut Handle<Image> {
        &mut self.extension.material_colors
    }
}

#[cfg(feature = "light_propagation")]
impl VoxelTextureMaterial
    for crate::light::material::VoxelWorldMaterial<DefaultVoxelMaterial>
{
    fn voxels_texture_mut(&mut self) -> &mut Handle<Image> {
        &mut self.base.extension.voxels_texture
    }

    fn material_colors_mut(&mut self) -> &mut Handle<Image> {
        &mut self.base.extension.material_colors
    }
}

/// How many material slots a row of a colour table holds.
const COLOR_TABLE_WIDTH: usize = 256;

/// The colour of each material slot of world `C`, which the default material
/// multiplies its texture by, alpha included. Only worlds with the default
/// material have one.
///
/// The colours reach the shader through the colour table, a small
/// `Rgba32Float` texture that holds the slots in order, row after row,
/// [`COLOR_TABLE_WIDTH`] to a row. A change of colour writes the table again
/// and reaches the screen on the next frame, with no remesh, since a mesh
/// holds only the slot of each face. Every slot is white until its colour is
/// set, so a world whose colours are never set draws its texture as it is.
#[derive(Resource)]
pub(crate) struct MaterialColors<C> {
    /// The colour of each slot. The slots past its end are white.
    colors: Vec<LinearRgba>,
    /// The colour table every instance of the default material reads. It is
    /// written in place while the slots fit in it, and replaced by a larger
    /// one when they don't.
    pub handle: Handle<Image>,
    _world: PhantomData<C>,
}

impl<C> MaterialColors<C> {
    /// White colours, in a table added to `images`.
    fn new(images: &mut Assets<Image>) -> Self {
        Self {
            colors: Vec::new(),
            handle: images.add(color_table(&[])),
            _world: PhantomData,
        }
    }

    /// Sets the colour of the material slot `slot`.
    #[cfg(test)]
    pub fn set(&mut self, slot: u32, color: LinearRgba) {
        let slot = slot as usize;
        if slot >= self.colors.len() {
            self.colors.resize(slot + 1, LinearRgba::WHITE);
        }
        self.colors[slot] = color;
    }
}

/// Gives the material slots of world `C` the colours of its material set,
/// or white with no set. It changes `MaterialColors` only where a
/// colour differs, so a set that changes no colour writes no colour table.
pub(crate) fn follow_material_colors<C: VoxelWorldConfig>(
    world_materials: Res<WorldMaterials<C>>,
    mut colors: ResMut<MaterialColors<C>>,
) {
    let wanted = world_materials.slot_colors();
    if colors.colors != wanted {
        colors.colors = wanted;
    }
}

/// A colour table of `colors`, with every slot after them white, in as few
/// rows as hold them, and at least one.
fn color_table(colors: &[LinearRgba]) -> Image {
    let rows = colors.len().div_ceil(COLOR_TABLE_WIDTH).max(1);
    let slots = rows * COLOR_TABLE_WIDTH;
    let mut data = Vec::with_capacity(slots * 16);
    for slot in 0..slots {
        let color = colors.get(slot).copied().unwrap_or(LinearRgba::WHITE);
        for channel in color.to_f32_array() {
            data.extend_from_slice(&channel.to_le_bytes());
        }
    }
    Image::new(
        Extent3d {
            width: COLOR_TABLE_WIDTH as u32,
            height: rows as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba32Float,
        RenderAssetUsages::default(),
    )
}

/// Writes the colours of world `C` into its colour table, in place while
/// they fit, so the materials keep their bind groups. Colours past the table
/// make a larger one, and point every instance of the default material at
/// it, as [`follow_mips`] does for the voxel texture.
pub(crate) fn write_material_colors<C: VoxelWorldConfig, M: VoxelTextureMaterial>(
    mut colors: ResMut<MaterialColors<C>>,
    mut images: ResMut<Assets<Image>>,
    world_material: Res<WorldMaterial<C, M>>,
    mut materials: ResMut<Assets<M>>,
) {
    let table = color_table(&colors.colors);
    if let Some(mut image) = images.get_mut(&colors.handle) {
        if image.texture_descriptor.size == table.texture_descriptor.size {
            image.data = table.data;
            return;
        }
    }
    let handle = images.add(table);
    // The new handle needs no second write.
    colors.bypass_change_detection().handle = handle.clone();
    for instance in world_material.instances() {
        if let Some(mut material) = materials.get_mut(instance) {
            *material.material_colors_mut() = handle.clone();
        }
    }
}

/// Rebuilds the texture for world `C` when its images, mip levels, layer
/// cap or filtering change. All instances of the default material use the
/// new texture.
///
/// The mips of a texture depend on the kind in `MaterialRenderSettings::mips` and on
/// the layers that cutout materials map to, so a change of either builds
/// again. Each build makes a new image, since Bevy writes only the top level
/// when an image keeps its descriptor. Turning mips off builds an image
/// without them from the copy of the loaded texture.
///
/// A world with a material set builds its texture from the images
/// of the set instead: see [`material_array`]. A change of colour alone keeps the
/// texture.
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
    let mut bind = |handle: &Handle<Image>| {
        for instance in world_material.instances() {
            if let Some(mut material) = materials.get_mut(instance) {
                *material.voxels_texture_mut() = handle.clone();
            }
        }
    };
    let set = world_materials.active_set.as_deref();
    if set.is_none() && !texture.is_loaded {
        // Clearing a set while the config is still loading must also
        // detach its array from existing instances.
        if texture.built.0.is_some() {
            texture.handle = texture.loaded.clone().expect("the config is loading");
            texture.built = (None, None, ImageFilterMode::Nearest);
            bind(&texture.handle);
        }
        return;
    }
    let mips = world_materials.rendering.mips.map(|kind| {
        let mapper = world_materials.texture_index_mapper(&config);
        let mut layers: Vec<u32> = world_materials
            .table
            .cutout_materials()
            .into_iter()
            .flat_map(|material| mapper(material))
            .filter(|&layer| layer != UNTEXTURED_LAYER)
            .collect();
        layers.sort_unstable();
        layers.dedup();
        (kind, layers)
    });
    let side_cap = world_materials.rendering.texture_side_cap;
    let wanted: Built = (
        set.map(|set| (set.layer_images.clone(), side_cap)),
        mips,
        world_materials.rendering.texture_filtering,
    );
    if wanted == texture.built {
        return;
    }

    let texture = &mut *texture;
    let array;
    let source = match set {
        Some(set) => {
            array = material_array(set, side_cap);
            &array
        }
        None => {
            if texture.source.is_none() {
                let Some(loaded) = texture
                    .loaded
                    .as_ref()
                    .and_then(|loaded| images.get(loaded))
                else {
                    return;
                };
                texture.source = Some(loaded.clone());
                texture.loaded = None;
            }
            texture.source.as_ref().expect("the source was just copied")
        }
    };
    let mut image = match &wanted.1 {
        None => source.clone(),
        Some((kind, layers)) => {
            let is_cutout = |layer| layers.binary_search(&layer).is_ok();
            match with_mips(source, is_cutout, *kind) {
                Ok(image) => image,
                Err(err) => {
                    warn_once!("The voxel texture gets no mips: {err}");
                    source.clone()
                }
            }
        }
    };
    set_filtering(&mut image, wanted.2);
    texture.built = wanted;
    texture.handle = images.add(image);
    bind(&texture.handle);
}

/// Builds the array texture of a material set: one layer for each
/// image, in the order of [`PreparedMaterialSet::layer_images`], each at the side of
/// the largest image, or `side_cap` if that is smaller, with smaller images
/// scaled up by nearest neighbour and larger ones scaled down by averaging.
///
/// Every side, `side_cap` included, is a power of two, so the scaling
/// repeats each texel a whole number of times, or averages whole blocks. The
/// array has at least two layers, the second blank where the set has fewer
/// images, since the OpenGL backend of wgpu makes a texture of one layer a
/// plain 2D texture. A set with no image gets two blank layers of one texel,
/// which no face samples.
pub(crate) fn material_array<I: Copy + Eq + std::hash::Hash>(
    prepared: &PreparedMaterialSet<I>,
    side_cap: u32,
) -> Image {
    let images: Vec<&MaterialImage> = prepared
        .layer_images
        .iter()
        .map(|id| {
            prepared
                .set
                .image(*id)
                .expect("each layer's image is in the set")
        })
        .collect();
    let side = images
        .iter()
        .map(|image| image.side().min(side_cap))
        .max()
        .unwrap_or(1) as usize;
    let layers = images.len().max(2);
    let mut data = vec![0u8; side * side * 4 * layers];
    for (layer, image) in images.iter().enumerate() {
        let layer_data =
            &mut data[layer * side * side * 4..(layer + 1) * side * side * 4];
        let image_side = image.side() as usize;
        if image_side > side {
            layer_data.copy_from_slice(&scaled_down(image.texels(), image_side, side));
            continue;
        }
        let scale = side / image_side;
        let texels = image.texels();
        for y in 0..side {
            for x in 0..side {
                let from = ((y / scale) * image_side + x / scale) * 4;
                let to = (y * side + x) * 4;
                layer_data[to..to + 4].copy_from_slice(&texels[from..from + 4]);
            }
        }
    }
    let mut image = Image::new(
        Extent3d {
            width: side as u32,
            height: side as u32,
            depth_or_array_layers: layers as u32,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    add_layer_if_cube_compatible(&mut image);
    set_repeat_sampler(&mut image);
    image.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        ..default()
    });
    image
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

/// The material slot and ambient occlusion of a vertex, packed into one `u32`:
/// the ambient occlusion level in the low 2 bits, from 0, the darkest, to 3,
/// none, and the [material slot](crate::prelude::MaterialSlots) in the rest.
///
/// The mesher of the crate writes it in place of a vertex colour. The vertex
/// shader of the crate unpacks the ambient occlusion to the grey vertex
/// colour it outputs, 0.1, 0.3, 0.5 or 1.0 by level, and the slot to
/// `material_slot`.
pub const ATTRIBUTE_MATERIAL_SLOT_AND_AO: MeshVertexAttribute =
    MeshVertexAttribute::new("MaterialSlotAndAo", 1702734217, VertexFormat::Uint32);

/// The attributes of the mesher of the crate, at the shader locations the
/// vertex shader of the crate reads them from: the position at 0, the normal
/// at 1, the texture coordinates at 2, [`ATTRIBUTE_TEX_INDEX`] at 8 and
/// [`ATTRIBUTE_MATERIAL_SLOT_AND_AO`] at 9.
///
/// A mesh with a vertex colour, from a mesher of its own, takes
/// `Mesh::ATTRIBUTE_COLOR` at location 5 in place of
/// `ATTRIBUTE_MATERIAL_SLOT_AND_AO`, as [`vertex_layout_with_color`] gives.
/// The vertex shader of the crate passes the colour on, and draws its faces
/// in material slot 0. The default material picks the layout that fits each
/// mesh. A custom material that keeps the vertex shader of the crate, and
/// draws the vertex colours of a mesher, gives that layout in its
/// `specialize`.
pub fn vertex_layout() -> Vec<VertexAttributeDescriptor> {
    vec![
        Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
        Mesh::ATTRIBUTE_NORMAL.at_shader_location(1),
        Mesh::ATTRIBUTE_UV_0.at_shader_location(2),
        ATTRIBUTE_TEX_INDEX.at_shader_location(8),
        ATTRIBUTE_MATERIAL_SLOT_AND_AO.at_shader_location(9),
    ]
}

/// The attributes of a mesh with a vertex colour, at the shader locations the
/// vertex shader of the crate reads them from: [`vertex_layout`] with
/// `Mesh::ATTRIBUTE_COLOR` at location 5 in place of
/// [`ATTRIBUTE_MATERIAL_SLOT_AND_AO`].
pub fn vertex_layout_with_color() -> Vec<VertexAttributeDescriptor> {
    vec![
        Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
        Mesh::ATTRIBUTE_NORMAL.at_shader_location(1),
        Mesh::ATTRIBUTE_UV_0.at_shader_location(2),
        Mesh::ATTRIBUTE_COLOR.at_shader_location(5),
        ATTRIBUTE_TEX_INDEX.at_shader_location(8),
    ]
}

/// The layout of the vertex shader of the crate that fits `layout`: with the
/// vertex colour where the mesh has one, as Bevy then sets the
/// `VERTEX_COLORS` shader def the shader reads it under.
fn layout_of(layout: &MeshVertexBufferLayoutRef) -> Vec<VertexAttributeDescriptor> {
    if layout.0.contains(Mesh::ATTRIBUTE_COLOR) {
        vertex_layout_with_color()
    } else {
        vertex_layout()
    }
}

/// The extension of the default material: the texture array and the colour
/// table of the world.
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
    /// The colour table of the world, read by `textureLoad` with no sampler.
    /// See [`MaterialColors`].
    #[texture(102, sample_type = "float", filterable = false)]
    pub material_colors: Handle<Image>,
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
            descriptor.vertex.buffers = vec![layout.0.get_layout(&layout_of(layout))?];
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
        descriptor.vertex.buffers =
            vec![layout.0.get_layout(&masked_prepass_layout(layout))?];
        Ok(())
    }
}

/// The attributes the masking prepass shader reads from a mesh of `layout`,
/// at the locations [`vertex_layout`] gives them: all but the vertex colour,
/// which a prepass doesn't read.
fn masked_prepass_layout(
    layout: &MeshVertexBufferLayoutRef,
) -> Vec<VertexAttributeDescriptor> {
    let mut attributes = layout_of(layout);
    attributes.retain(|attribute| attribute.id != Mesh::ATTRIBUTE_COLOR.id);
    attributes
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
    let filtering = config.material_render_settings().texture_filtering;
    let loading_texture: LoadingTexture<C> = match config.voxel_texture() {
        Some((img_path, layers)) => {
            let asset_server = app.world().resource::<AssetServer>();
            LoadingTexture::new(
                false,
                asset_server.load(img_path),
                layers,
                ImageFilterMode::Nearest,
            )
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
            prepare_voxel_texture(&mut image, 4, None)
                .expect("default voxel texture should be a valid 4-layer array texture");
            set_filtering(&mut image, filtering);
            let handle = app.world_mut().resource_mut::<Assets<Image>>().add(image);
            LoadingTexture::new(true, handle, 0, filtering)
        }
    };

    let colors =
        MaterialColors::<C>::new(&mut app.world_mut().resource_mut::<Assets<Image>>());
    let material = ExtendedMaterial {
        base: StandardMaterial {
            reflectance: 0.05,
            metallic: 0.05,
            perceptual_roughness: 0.95,
            ..default()
        },
        extension: StandardVoxelMaterial {
            voxels_texture: loading_texture.handle.clone(),
            material_colors: colors.handle.clone(),
            cutout: false,
        },
    };

    app.insert_resource(loading_texture);
    app.insert_resource(colors);
    app.add_systems(Update, prepare_texture::<C>);
    material
}

/// Makes the voxel texture of world `C` an array that fits the layer limit
/// of the render device once the image has loaded.
pub(crate) fn prepare_texture<C: VoxelWorldConfig>(
    asset_server: Res<AssetServer>,
    mut loading_texture: ResMut<LoadingTexture<C>>,
    mut images: ResMut<Assets<Image>>,
    device: Option<Res<RenderDevice>>,
) {
    if loading_texture.is_loaded
        || !matches!(
            loading_texture
                .loaded
                .as_ref()
                .and_then(|loaded| asset_server.get_load_state(loaded.id())),
            Some(bevy::asset::LoadState::Loaded)
        )
    {
        return;
    }

    let Some(loaded) = loading_texture.loaded.clone() else {
        return;
    };
    let mut image = images.get_mut(&loaded).unwrap();
    let layers = loading_texture.layers;
    let max_layers = device.map(|device| device.limits().max_texture_array_layers);
    match prepare_voxel_texture(&mut image, layers, max_layers) {
        Ok(kept) if kept < layers => warn!(
            "The voxel texture of world {} has {layers} layers, past this render \
             device's {} texture layers, so layers {kept} to {} are dropped.",
            std::any::type_name::<C>(),
            max_layers.unwrap_or_default(),
            layers - 1,
        ),
        Ok(_) => {}
        Err(err) => {
            warn_once!("Failed to prepare voxel texture as a texture array: {err}");
        }
    }
    // Every world loading this path shares the asset. Keep its sampler
    // fixed. follow_mips builds a private image for any other filter.
    set_filtering(&mut image, ImageFilterMode::Nearest);

    loading_texture.is_loaded = true;
}

/// Makes `image`, of `texture_layers` square layers stacked from top to
/// bottom, an array texture, and returns how many of the layers it keeps.
///
/// With `max_layers`, the `max_texture_array_layers` of the render device, it
/// keeps only the layers that fit, counting the blank layer that
/// [`add_layer_if_cube_compatible`] may add, and drops the rest, since an
/// array past the limit would fail the validation of wgpu and quit the app.
pub(crate) fn prepare_voxel_texture(
    image: &mut Image,
    texture_layers: u32,
    max_layers: Option<u32>,
) -> Result<u32, TextureReinterpretationError> {
    set_repeat_sampler(image);
    let kept = max_layers.map_or(texture_layers, |max_layers| {
        texture_layers.min(usable_layers(max_layers))
    });
    // Worlds with the same texture path share one image, so another world may
    // already have made it an array texture, perhaps with a blank layer from
    // `add_layer_if_cube_compatible`.
    let layers = image.texture_descriptor.size.depth_or_array_layers;
    let is_array = texture_layers > 1 && (layers == kept || layers == kept + 1);
    if !is_array {
        image.reinterpret_stacked_2d_as_array(texture_layers)?;
        if kept < texture_layers {
            if let Some(data) = image.data.as_mut() {
                let layer_bytes = data.len() / texture_layers as usize;
                data.truncate(layer_bytes * kept as usize);
            }
            image.texture_descriptor.size.depth_or_array_layers = kept;
        }
        add_layer_if_cube_compatible(image);
    }
    image.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        ..default()
    });

    Ok(kept)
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

/// Makes `image` sample by `filtering` when minified and magnified.
fn set_filtering(image: &mut Image, filtering: ImageFilterMode) {
    let descriptor = image.sampler.get_or_init_descriptor();
    descriptor.min_filter = filtering;
    descriptor.mag_filter = filtering;
}

pub(crate) fn set_repeat_sampler(image: &mut Image) {
    let descriptor = image.sampler.get_or_init_descriptor();
    descriptor.address_mode_u = ImageAddressMode::Repeat;
    descriptor.address_mode_v = ImageAddressMode::Repeat;
    descriptor.address_mode_w = ImageAddressMode::Repeat;
}
