//! Voxel materials
//!
//! This module defines the materials a world draws. A [`MaterialSet`] maps
//! indices to [`VoxelMaterial`] definitions and stores their images.
//! Each material can have a tint, translucency, emission and separate
//! images for the top, sides and bottom of a voxel.
//! Indices missing from the set use its [`FallbackMaterial`].
//!
//! Build a [`MaterialImage`] from RGBA pixels in memory, then use
//! [`MaterialSet::add_image`] to get the [`MaterialImageId`] for
//! [`FaceImages`]. The world builds a texture array from the images in use.
//!
//! # Replacing materials
//!
//! Pass `Some(set)` to [`VoxelWorld::set_materials`] to override four
//! configuration methods for a world, or `None` to restore them.
//!
//! - [`voxel_texture`](crate::prelude::VoxelWorldConfig::voxel_texture)
//! - [`texture_index_mapper`](crate::prelude::VoxelWorldConfig::texture_index_mapper)
//! - [`translucent_materials`](crate::prelude::VoxelWorldConfig::translucent_materials)
//! - `emissive_materials` (with `light_propagation`)
//!
//! The config still supplies [`MaterialRenderSettings`] and light settings.
//!
//! [`VoxelWorld::set_materials`]: crate::prelude::VoxelWorld::set_materials
//!
//! # Updating a set
//!
//! The world compares the new set with the previous one and updates only
//! what changed.
//!
//! - Changing a colour updates the colour table on the next frame without
//!   starting any chunk tasks.
//! - Changing an image rebuilds the texture array.
//! - Changing texture layer assignments or how a translucent material draws
//!   remeshes every chunk containing solid voxels.
//! - Changing emission or a light filter triggers a relight.
//! - Switching between opaque and translucent regenerates every chunk
//!   containing solid voxels.
//! - Adding an index for the first time remeshes only the chunks whose
//!   meshes used the fallback material for that index.
//!
//! Identical sets need no updates. The pixels of an image determine its
//! [`MaterialImageId`], so adding the same pixels under a different name
//! or from another file reuses the same image.
//!
//! # The array texture
//!
//! The world gives each image one layer when a material first uses it.
//! It visits materials in insertion order and faces in the order top,
//! sides, bottom. The [`FallbackMaterial`] comes last.
//!
//! The largest image determines the side length of every layer. The world
//! scales smaller images up by nearest neighbour. Each side is a power of
//! two, so each texel fills a whole number of pixels. A face with no image
//! or a missing image draws in its colour alone through [`UNTEXTURED_LAYER`].
//!
//! # Texture limits
//!
//! [`texture_side_cap`](MaterialRenderSettings::texture_side_cap) limits the
//! side of each layer to 1024 pixels by default. Larger images shrink by
//! averaging their texels. [`texture_filtering`](MaterialRenderSettings::texture_filtering)
//! controls sampling and defaults to nearest neighbour.
//!
//! The world checks the limits of the render device before building the
//! array. Faces draw in their colour alone in two cases.
//!
//! - The image still exceeds `max_texture_dimension_2d` after scaling.
//! - Earlier images have filled `max_texture_array_layers`. Adding images
//!   at the end of a set preserves the layers of earlier images.
//!
//! The array always has at least two layers because OpenGL treats a single
//! layer as a plain 2D texture. A multiple of six layers gets a blank layer
//! so WebGL2 won't treat the array as cube maps. The blank layer counts
//! towards the limit.
//!
//! The world logs a warning when the list of untextured images changes.
//! [`VoxelWorld::untextured_images`](crate::prelude::VoxelWorld::untextured_images)
//! returns the list with an [`UntexturedReason`] for each image. Headless
//! apps without a render device skip these checks.
//!
//! # Worlds with a custom material
//!
//! A world with a custom Bevy material uses the translucency, emission and
//! texture layer assignments of the set. The shader receives the layers
//! through `tex_idx`. The custom material supplies its own textures and
//! colours. The world warns once if the set provides any that it ignores.

use std::hash::{BuildHasher, Hash};
use std::sync::Arc;

use bevy::color::LinearRgba;
use bevy::platform::collections::HashMap;
use bevy::platform::hash::FixedHasher;

use crate::configuration::TextureIndexMapperFn;
#[cfg(feature = "light_propagation")]
use crate::light::config::Emission;
use crate::translucency::{BlendedOrder, Mips, Translucency};
use bevy::image::ImageFilterMode;
use bevy::reflect::Reflect;

/// How the world draws textures and translucent faces.
///
/// Return these settings from
/// [`VoxelWorldConfig::material_render_settings`](crate::prelude::VoxelWorldConfig::material_render_settings).
/// The settings apply to the whole world, even when you replace its materials.
#[derive(Clone, PartialEq, Debug, Reflect)]
pub struct MaterialRenderSettings {
    /// How the default material samples textures. The default,
    /// `ImageFilterMode::Nearest`, keeps texels sharp. `ImageFilterMode::Linear`
    /// blends neighbouring texels.
    ///
    /// This overrides both filters of the image sampler. Changing the filter
    /// rebuilds the texture without remeshing. Custom materials use their own
    /// samplers.
    pub texture_filtering: ImageFilterMode,

    /// The largest side of a texture layer built from a material set, in
    /// pixels. The default is 1024. The world rounds the cap down to a power
    /// of two, with a minimum of one pixel.
    ///
    /// Larger images shrink to fit so one large image can't make every layer
    /// large. Changing the cap rebuilds the array texture.
    pub texture_side_cap: u32,

    /// How to generate mip levels for the texture array of the default
    /// material. The default is `None`, which disables mipmaps.
    ///
    /// Without mips, a far cutout face samples its texture sparsely, so
    /// distant leaves shimmer as the camera moves. With mips, every layer of
    /// the texture gets mip levels. The variant picks how the layers that
    /// cutout materials use shrink, and every other layer averages its
    /// texels.
    ///
    /// The crate builds the levels on the CPU, once when the texture loads.
    /// It builds them again, as a new texture, when this setting changes, and
    /// when the texture layers of the cutout materials change. That work grows
    /// with the size of the texture, and the levels take a third more GPU
    /// memory than the texture alone. The texture needs 8-bit RGBA texels, as
    /// a PNG file gives. A texture in another format draws without mips, and
    /// the world logs a warning once.
    ///
    /// A custom material brings its own textures and mips, and ignores this.
    pub mips: Option<Mips>,

    /// Whether cutout faces draw with alpha to coverage, which smooths the
    /// edges of their holes. The default is `false`, with a cutoff at alpha 0.5.
    ///
    /// Alpha to coverage needs MSAA on the camera. With every camera at
    /// `Msaa::Off`, cutout faces draw as with the cutoff, and the world logs a
    /// warning once. A custom material gets `AlphaMode::AlphaToCoverage` from
    /// its [`with_translucent_variants`](crate::prelude::VoxelWorldPlugin::with_translucent_variants)
    /// closure. A change makes new material instances for cutout faces, with
    /// no remesh.
    pub alpha_to_coverage: bool,

    /// The order in which blended faces draw, so that a pane behind another
    /// shows through it. [`BlendedOrder::Sorted`] by default.
    ///
    /// A change meshes every chunk that holds a solid voxel again, from the
    /// voxels and light it has, nearest the camera first. Multiplied faces
    /// give the same result in any order, and ignore it.
    pub blended_order: BlendedOrder,

    /// Whether blended and multiplied faces cast shadows from the lights of
    /// Bevy. `false` by default.
    ///
    /// A shadow map holds only depth, so glass that casts a shadow casts a
    /// full one, as stone does. Cutout faces always cast shadows, with the
    /// holes of their texture. A change shows on the next frame.
    pub blended_shadows: bool,
}

impl Default for MaterialRenderSettings {
    fn default() -> Self {
        Self {
            texture_filtering: ImageFilterMode::Nearest,
            texture_side_cap: 1024,
            mips: None,
            alpha_to_coverage: false,
            blended_order: BlendedOrder::Sorted,
            blended_shadows: false,
        }
    }
}

impl MaterialRenderSettings {
    /// Rounds the cap down to the largest power of two it allows.
    pub(crate) fn normalized(mut self) -> Self {
        self.texture_side_cap = 1 << self.texture_side_cap.max(1).ilog2();
        self
    }
}

/// The texture layer a face with no image draws with: the shader of the
/// default material then skips sampling the array texture, and draws the face
/// in the colour of its material alone. The masking prepass of cutout faces
/// skips it too.
///
/// The shader of a custom material can read `tex_idx` and test for it.
pub const UNTEXTURED_LAYER: u32 = u32::MAX;

/// A square texture image with a power-of-two side, decoded in memory as
/// 8-bit sRGB RGBA texels.
///
/// An image is known by its content, through its [`MaterialImageId`], so two
/// images with the same texels are one image wherever they come from. The
/// texels are shared, so cloning an image costs a reference count.
#[derive(Clone, Debug)]
pub struct MaterialImage {
    side: u32,
    texels: Arc<[u8]>,
    id: MaterialImageId,
}

/// What a [`MaterialImage`] is known by: a hash of its side and its texels.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct MaterialImageId(u64);

/// Why [`MaterialImage::from_rgba8`] can't take an image.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum MaterialImageError {
    /// The image isn't square.
    NotSquare { width: u32, height: u32 },
    /// The image is square, but its side isn't a power of two.
    SideNotPowerOfTwo { side: u32 },
    /// The texels aren't 4 bytes for each pixel of the image.
    WrongLength { expected: usize, found: usize },
}

impl std::fmt::Display for MaterialImageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotSquare { width, height } => {
                write!(f, "Not square: {width}×{height}")
            }
            Self::SideNotPowerOfTwo { side } => {
                write!(f, "Side {side} isn't a power of two")
            }
            Self::WrongLength { expected, found } => write!(
                f,
                "The texels take {found} bytes, where RGBA8 takes {expected}"
            ),
        }
    }
}

impl std::error::Error for MaterialImageError {}

impl MaterialImage {
    /// Returns the image of `texels`, `width` by `height` pixels of 8-bit
    /// sRGB RGBA, row by row from the top left, or why a texture can't use
    /// it.
    pub fn from_rgba8(
        width: u32,
        height: u32,
        texels: impl Into<Arc<[u8]>>,
    ) -> Result<Self, MaterialImageError> {
        let texels = texels.into();
        if width != height {
            return Err(MaterialImageError::NotSquare { width, height });
        }
        if !width.is_power_of_two() {
            return Err(MaterialImageError::SideNotPowerOfTwo { side: width });
        }
        let expected = width as usize * height as usize * 4;
        if texels.len() != expected {
            return Err(MaterialImageError::WrongLength {
                expected,
                found: texels.len(),
            });
        }
        let id = MaterialImageId(FixedHasher.hash_one((width, &*texels)));
        Ok(Self {
            side: width,
            texels,
            id,
        })
    }

    /// Returns what the image is known by.
    pub fn id(&self) -> MaterialImageId {
        self.id
    }

    /// Returns the side of the image, in pixels.
    pub fn side(&self) -> u32 {
        self.side
    }

    /// Returns the texels of the image, 8-bit sRGB RGBA, row by row.
    pub fn texels(&self) -> &[u8] {
        &self.texels
    }
}

/// Why a world draws an image of its material set untextured, on
/// its render device: see
/// [`VoxelWorld::untextured_images`](crate::prelude::VoxelWorld::untextured_images).
///
/// It reads as the editor shows it, such as "Past this GPU's 256 texture
/// layers".
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum UntexturedReason {
    /// The images that take layers before it fill the most layers the array
    /// textures of the device hold, `max_texture_array_layers`.
    PastLayerLimit { max_layers: u32 },
    /// Its side, after the cap of the world, is past the largest side the 2D
    /// textures of the device take, `max_texture_dimension_2d`.
    SideTooLarge { side: u32, max_side: u32 },
}

impl std::fmt::Display for UntexturedReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PastLayerLimit { max_layers } => {
                write!(f, "Past this GPU's {max_layers} texture layers")
            }
            Self::SideTooLarge { side, max_side } => write!(
                f,
                "Side {side} is past this GPU's largest texture side, {max_side}"
            ),
        }
    }
}

/// An image of the material set of a world that the world draws
/// untextured on its render device, and why.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct UntexturedImage {
    pub image: MaterialImageId,
    pub reason: UntexturedReason,
}

/// The limits of a render device that the array texture of a world must fit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct TextureLimits {
    /// The `max_texture_array_layers` of the device.
    pub max_layers: u32,
    /// The `max_texture_dimension_2d` of the device.
    pub max_side: u32,
}

/// Returns how many square layers an array texture holds within a limit of
/// `max_layers`, counting the blank layer that six layers, or a multiple of
/// six, get.
pub(crate) fn usable_layers(max_layers: u32) -> u32 {
    if max_layers.is_multiple_of(6) {
        max_layers - 1
    } else {
        max_layers
    }
}

/// The image of each face of a voxel: its top, its sides and its bottom.
/// A face with no image draws in the colour of its material alone.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct FaceImages {
    pub top: Option<MaterialImageId>,
    pub sides: Option<MaterialImageId>,
    pub bottom: Option<MaterialImageId>,
}

impl FaceImages {
    /// No image on any face.
    pub const NONE: Self = Self {
        top: None,
        sides: None,
        bottom: None,
    };

    /// `image` on every face.
    pub fn all(image: MaterialImageId) -> Self {
        Self {
            top: Some(image),
            sides: Some(image),
            bottom: Some(image),
        }
    }

    /// The images of the top, the sides and the bottom, in the order of
    /// `tex_idx`.
    fn faces(&self) -> [Option<MaterialImageId>; 3] {
        [self.top, self.sides, self.bottom]
    }
}

/// The textures, colour, translucency and emission of one material index.
///
/// The default is an opaque white material with no texture, which gives off
/// no light.
#[derive(Clone, PartialEq, Debug)]
pub struct VoxelMaterial {
    /// The image of each face, from the images of the set.
    pub texture: FaceImages,
    /// The colour that multiplies the texture, alpha included, in linear
    /// RGBA. A face with no image draws in this colour alone. White by
    /// default.
    pub color: LinearRgba,
    /// How the material lets light and sight through, with its light filter,
    /// or `None` for an opaque material. See [`Translucency`].
    pub translucency: Option<Translucency>,
    /// The level of light the material gives off, from 0 to 15, as
    /// `Emission::level` takes it. 0 gives off none.
    pub emission: f32,
    /// The colour of the light the material gives off, as
    /// `Emission::with_color` takes it. White by default.
    pub light_color: LinearRgba,
}

impl Default for VoxelMaterial {
    fn default() -> Self {
        Self {
            texture: FaceImages::NONE,
            color: LinearRgba::WHITE,
            translucency: None,
            emission: 0.0,
            light_color: LinearRgba::WHITE,
        }
    }
}

/// The texture and colour used for material indices missing from a set.
///
/// The fallback is always opaque and emits no light. By default it is
/// white with no texture. Use a colour like magenta to make missing
/// materials easy to spot.
#[derive(Clone, PartialEq, Debug)]
pub struct FallbackMaterial {
    /// The image of each face, from the images of the set.
    pub texture: FaceImages,
    /// The colour that multiplies the texture, in linear RGBA.
    pub color: LinearRgba,
}

impl Default for FallbackMaterial {
    fn default() -> Self {
        Self {
            texture: FaceImages::NONE,
            color: LinearRgba::WHITE,
        }
    }
}

/// Maps material indices to [`VoxelMaterial`] definitions and stores their
/// images. Other indices use the [`FallbackMaterial`] of the set.
///
/// Apply the set with
/// [`VoxelWorld::set_materials`](crate::prelude::VoxelWorld::set_materials).
/// Materials keep their insertion order, which determines the order of
/// layers in the [texture array](crate::materials#the-array-texture).
///
/// ```
/// # use bevy::prelude::*;
/// # use bevy_voxel_world::prelude::*;
/// let grass = MaterialImage::from_rgba8(1, 1, vec![60, 160, 40, 255]).unwrap();
/// let mut materials = MaterialSet::<u8>::new(FallbackMaterial {
///     color: LinearRgba::new(1.0, 0.0, 1.0, 1.0),
///     ..default()
/// });
/// let grass = materials.add_image(grass);
/// materials.insert(1, VoxelMaterial {
///     texture: FaceImages::all(grass),
///     ..default()
/// });
/// materials.insert(2, VoxelMaterial {
///     color: LinearRgba::new(0.5, 0.7, 1.0, 0.4),
///     translucency: Some(Translucency::blended()),
///     ..default()
/// });
/// ```
#[derive(Clone, Debug)]
pub struct MaterialSet<I> {
    entries: Vec<(I, VoxelMaterial)>,
    /// The position of each material in `entries`.
    places: HashMap<I, usize>,
    images: HashMap<MaterialImageId, MaterialImage>,
    fallback: FallbackMaterial,
}

impl<I: Copy + Eq + Hash> Default for MaterialSet<I> {
    fn default() -> Self {
        Self::new(FallbackMaterial::default())
    }
}

impl<I: Copy + Eq + Hash> MaterialSet<I> {
    /// Creates an empty set that uses `fallback` for every undefined index.
    pub fn new(fallback: FallbackMaterial) -> Self {
        Self {
            entries: Vec::new(),
            places: HashMap::default(),
            images: HashMap::default(),
            fallback,
        }
    }

    /// Adds `image` and returns its ID for use in [`FaceImages`]. Adding the
    /// same texels again returns the same ID.
    pub fn add_image(&mut self, image: MaterialImage) -> MaterialImageId {
        let id = image.id();
        self.images.entry(id).or_insert(image);
        id
    }

    /// Defines the index `material`. Replacing an existing entry
    /// preserves its position in the set.
    pub fn insert(&mut self, material: I, definition: VoxelMaterial) {
        match self.places.get(&material) {
            Some(&at) => self.entries[at].1 = definition,
            None => {
                self.places.insert(material, self.entries.len());
                self.entries.push((material, definition));
            }
        }
    }

    /// Returns the definition of `material`, or `None` if absent.
    pub fn get(&self, material: I) -> Option<&VoxelMaterial> {
        self.places.get(&material).map(|&at| &self.entries[at].1)
    }

    /// Returns each index and its material in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = (I, &VoxelMaterial)> {
        self.entries
            .iter()
            .map(|(material, definition)| (*material, definition))
    }

    /// Returns the fallback for indices absent from the set.
    pub fn fallback(&self) -> &FallbackMaterial {
        &self.fallback
    }

    /// Returns the image `id` names, if the set holds it.
    pub fn image(&self, id: MaterialImageId) -> Option<&MaterialImage> {
        self.images.get(&id)
    }

    /// Returns whether both sets have identical materials in the same
    /// order, the same [`FallbackMaterial`] and the same images.
    fn same_as(&self, other: &Self) -> bool {
        self.entries == other.entries
            && self.fallback == other.fallback
            && self.images.len() == other.images.len()
            && self.images.keys().all(|id| other.images.contains_key(id))
    }
}

/// A material set as a world draws it: the set, with the layer of
/// each image in the array texture of the world worked out.
pub(crate) struct PreparedMaterialSet<I> {
    pub set: MaterialSet<I>,
    /// The images of the array texture, in the order of its layers.
    pub layer_images: Vec<MaterialImageId>,
    /// The images that draw untextured on the render device, in the order of
    /// the set.
    pub untextured: Vec<UntexturedImage>,
    /// The limits of the device, and the cap on the side of a layer, that the
    /// layers were worked out for.
    fitted_to: (Option<TextureLimits>, u32),
    /// The layers of each material the set names, top, sides and bottom.
    layers: HashMap<I, [u32; 3]>,
    /// The layers of every other material.
    fallback_layers: [u32; 3],
    /// Maps each material to its layers, for meshers.
    pub mapper: TextureIndexMapperFn<I>,
}

impl<I: Copy + Eq + Hash + Send + Sync + 'static> PreparedMaterialSet<I> {
    /// Works out the layers of `set`: each image the set holds takes the next
    /// layer at the first face that uses it, in the order of the set, with the
    /// [`FallbackMaterial`] last.
    ///
    /// On a render device with `limits`, an image whose side, capped at
    /// `side_cap`, is past the largest 2D side, and every image past the
    /// layer limit, take no layer, and draw untextured.
    pub fn new(
        set: MaterialSet<I>,
        limits: Option<TextureLimits>,
        side_cap: u32,
    ) -> Self {
        let mut layer_images = Vec::new();
        let mut untextured = Vec::new();
        let mut layer_of: HashMap<MaterialImageId, u32> = HashMap::default();
        let mut layers_of = |texture: &FaceImages| {
            texture.faces().map(|image| {
                let Some(image) = image.and_then(|image| set.images.get(&image)) else {
                    return UNTEXTURED_LAYER;
                };
                *layer_of.entry(image.id()).or_insert_with(|| {
                    let side = image.side().min(side_cap);
                    let reason = limits.and_then(|limits| {
                        if side > limits.max_side {
                            Some(UntexturedReason::SideTooLarge {
                                side,
                                max_side: limits.max_side,
                            })
                        } else if layer_images.len() as u32
                            >= usable_layers(limits.max_layers)
                        {
                            Some(UntexturedReason::PastLayerLimit {
                                max_layers: limits.max_layers,
                            })
                        } else {
                            None
                        }
                    });
                    if let Some(reason) = reason {
                        untextured.push(UntexturedImage {
                            image: image.id(),
                            reason,
                        });
                        return UNTEXTURED_LAYER;
                    }
                    layer_images.push(image.id());
                    layer_images.len() as u32 - 1
                })
            })
        };
        let layers: HashMap<I, [u32; 3]> = set
            .iter()
            .map(|(material, definition)| (material, layers_of(&definition.texture)))
            .collect();
        let fallback_layers = layers_of(&set.fallback.texture);
        let mapper_layers = layers.clone();
        let mapper: TextureIndexMapperFn<I> = Arc::new(move |material| {
            mapper_layers
                .get(&material)
                .copied()
                .unwrap_or(fallback_layers)
        });
        Self {
            set,
            layer_images,
            untextured,
            fitted_to: (limits, side_cap),
            layers,
            fallback_layers,
            mapper,
        }
    }

    /// Returns the layers `material` draws with: its own if the set names it,
    /// or else those of [`FallbackMaterial`].
    pub fn layers(&self, material: I) -> [u32; 3] {
        self.layers
            .get(&material)
            .copied()
            .unwrap_or(self.fallback_layers)
    }

    /// Returns whether some material other than those of `added` draws with
    /// other layers in `self` than in `old`, or every material the sets
    /// don't name does. The materials of `added` use [`FallbackMaterial`]
    /// until their chunks remesh, which the world asks of them alone.
    pub fn layers_differ(&self, old: &Self, added: &[I]) -> bool {
        if self.fallback_layers != old.fallback_layers {
            return true;
        }
        self.layers
            .keys()
            .chain(old.layers.keys())
            .filter(|material| !added.contains(material))
            .any(|&material| self.layers(material) != old.layers(material))
    }

    /// Returns the colour `material` draws in: its own if the set names it,
    /// or else that of [`FallbackMaterial`].
    pub fn color(&self, material: I) -> LinearRgba {
        self.set
            .get(material)
            .map_or(self.set.fallback.color, |definition| definition.color)
    }

    /// Returns each translucent material of the set, in the order of the set.
    pub fn translucent_materials(&self) -> Vec<(I, Translucency)> {
        self.set
            .iter()
            .filter_map(|(material, definition)| {
                Some((material, definition.translucency?))
            })
            .collect()
    }

    /// Returns each emissive material of the set, in the order of the set.
    #[cfg(feature = "light_propagation")]
    pub fn emissive_materials(&self) -> Vec<(I, Emission)> {
        self.set
            .iter()
            .filter(|(_, definition)| definition.emission > 0.0)
            .map(|(material, definition)| {
                (
                    material,
                    Emission::level(definition.emission)
                        .with_color(definition.light_color),
                )
            })
            .collect()
    }

    /// Returns whether the set gives a material a colour other than white, or
    /// a face an image, which a world with a custom material ignores.
    pub fn colors_or_images(&self) -> bool {
        !self.layer_images.is_empty()
            || self.set.fallback.color != LinearRgba::WHITE
            || self
                .set
                .iter()
                .any(|(_, definition)| definition.color != LinearRgba::WHITE)
    }

    /// Returns whether `set` is the same as the set of `self`, with its
    /// layers worked out for the same `limits` and `side_cap`.
    pub fn holds(
        &self,
        set: &MaterialSet<I>,
        limits: Option<TextureLimits>,
        side_cap: u32,
    ) -> bool {
        self.fitted_to == (limits, side_cap) && self.set.same_as(set)
    }
}
