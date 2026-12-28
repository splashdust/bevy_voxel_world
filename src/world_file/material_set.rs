//! Adopting the materials of a world file
//!
//! This module builds [`FileMaterials`] from the bound material table and
//! images of each revision. [`AdoptedMaterials`] follows one file for a
//! world and applies each new set through `set_materials` once its images
//! are ready.

use std::sync::{Arc, Mutex};

use bevy::asset::AssetPath;
use bevy::color::{Color, LinearRgba};
use bevy::prelude::*;

use super::delivery::PartObject;
use super::format::images::UnusableTexture;
use super::format::material_properties::{self, FaceImageNames};
use super::handle::BoundMaterials;
use super::loader::WorldFileRegistry;
use super::{world_file_path, WorldFileMaterial};
use crate::chunk_lifecycle::ChunkRequests;
use crate::materials::{
    FaceImages, FallbackMaterial, MaterialImage, MaterialSet, VoxelMaterial,
};
use crate::prelude::VoxelWorldConfig;
use crate::translucency::{BackFaces, InnerFaces, LightFilter, Translucency};

/// The most memory decoding one image of a world file takes, in bytes: the
/// buffers of the PNG decoder, and the texels of the image, each. An 8192²
/// image, the largest side most devices take, fits.
pub(crate) const IMAGE_LIMIT: usize = 1 << 28;

/// What became of an image part that a texture of the file names, once its
/// fetch is over.
#[derive(Clone)]
pub(crate) enum FetchedImage {
    /// The image, decoded, which a texture can use.
    Usable(MaterialImage),
    /// The bytes of the image, which a texture can't use, for this reason.
    Unusable(UnusableTexture),
}

/// What the loaded file knows of each image a texture of its revision
/// names, when it builds the material set for that revision.
pub(crate) enum NamedImage<'a> {
    /// The images section has no part of this name, or the file has no
    /// images section a reader uses.
    Missing,
    /// The part failed for good.
    Failed,
    /// The fetched part.
    Fetched(&'a FetchedImage),
}

/// The materials and images suggested by one revision of a file. Each
/// world that adopts them supplies its own fallback material.
pub(crate) struct FileMaterials<I> {
    /// The definition of each bound material index, in the order of the
    /// lowest material ID bound to each.
    entries: Vec<(I, VoxelMaterial)>,
    images: Vec<MaterialImage>,
}

impl<I: Copy + PartialEq> FileMaterials<I> {
    /// Builds voxel materials from the table and resolves texture names
    /// through `image`. One warning lists missing textures. Another names
    /// entries that share an index, even if their properties agree. The
    /// entry with the lowest material ID supplies the properties.
    ///
    /// `path` names the file in the warnings, and `clash` is the warning of
    /// a file with several images sections, of which none is used.
    pub fn build<'a>(
        path: &AssetPath<'static>,
        materials: &BoundMaterials<I>,
        image: impl Fn(&str) -> NamedImage<'a>,
        clash: Option<String>,
    ) -> Self {
        let mut by_id: Vec<_> = materials.iter().collect();
        by_id.sort_by_key(|(material, _)| material.id());
        let mut entries: Vec<(I, VoxelMaterial, &WorldFileMaterial)> = Vec::new();
        let mut images: Vec<MaterialImage> = Vec::new();
        let mut untextured = Vec::new();
        let mut conflicts = Vec::new();
        for (material, index) in by_id {
            let mut face = |name: &Option<String>| {
                let name = name.as_ref()?;
                let why = match image(name) {
                    NamedImage::Fetched(FetchedImage::Usable(image)) => {
                        if !images.iter().any(|held| held.id() == image.id()) {
                            images.push(image.clone());
                        }
                        return Some(image.id());
                    }
                    NamedImage::Fetched(FetchedImage::Unusable(reason)) => {
                        reason.to_string()
                    }
                    NamedImage::Missing => "the file has no image of that name".into(),
                    NamedImage::Failed => "it failed to load".into(),
                };
                let note = format!("{:?} names {name:?}, and {why}", material.name());
                if !untextured.contains(&note) {
                    untextured.push(note);
                }
                None
            };
            let FaceImageNames { top, sides, bottom } = material.texture();
            let voxel = VoxelMaterial {
                texture: FaceImages {
                    top: face(&top),
                    sides: face(&sides),
                    bottom: face(&bottom),
                },
                ..voxel_material(material)
            };
            match entries.iter().find(|(chosen, ..)| *chosen == index) {
                Some((_, _, winner)) => conflicts.push(format!(
                    "{:?} (ID {}) uses the properties of {:?} (ID {})",
                    material.name(),
                    material.id(),
                    winner.name(),
                    winner.id()
                )),
                None => entries.push((index, voxel, material)),
            }
        }
        if let Some(clash) = clash {
            warn!("world file {path}: {clash}, so every texture draws untextured");
        }
        if !untextured.is_empty() {
            warn!(
                "world file {path}: faces draw untextured where a material's texture \
                 can't use its image: {}",
                untextured.join("; ")
            );
        }
        if !conflicts.is_empty() {
            warn!(
                "world file {path}: several materials are bound to one material \
                 index, and the lowest material ID supplies its properties: {}",
                conflicts.join(", ")
            );
        }
        Self {
            entries: entries
                .into_iter()
                .map(|(index, voxel, _)| (index, voxel))
                .collect(),
            images,
        }
    }
}

impl<I: Copy + Eq + std::hash::Hash> FileMaterials<I> {
    /// Returns a set with `fallback` for indices absent from the file.
    pub fn set(&self, fallback: FallbackMaterial) -> MaterialSet<I> {
        let mut set = MaterialSet::new(fallback);
        for image in &self.images {
            set.add_image(image.clone());
        }
        for (index, voxel) in &self.entries {
            set.insert(*index, voxel.clone());
        }
        set
    }
}

/// Returns the untextured voxel material with the colours, translucency
/// and emission from the file.
fn voxel_material(material: &WorldFileMaterial) -> VoxelMaterial {
    let translucency = material.translucency().map(translucency_of);
    let [red, green, blue, alpha] = material.base_color();
    // A reader ignores the alpha of an opaque material.
    let alpha = if translucency.is_some() { alpha } else { 1.0 };
    let [r, g, b] = material.light_color().unwrap_or([1.0; 3]);
    VoxelMaterial {
        texture: FaceImages::NONE,
        color: LinearRgba::new(red, green, blue, alpha),
        translucency,
        emission: material.emission().unwrap_or(0.0),
        light_color: LinearRgba::rgb(r, g, b),
    }
}

/// Returns the translucency of the crate that a `translucency` of the format
/// reads as, every field as read.
fn translucency_of(read: material_properties::Translucency) -> Translucency {
    let drawn = match read.draw {
        material_properties::Draw::Cutout => Translucency::cutout(),
        material_properties::Draw::Blended => Translucency::blended(),
        material_properties::Draw::Multiplied => Translucency::multiplied(),
    };
    let [r, g, b] = read.light_filter.color;
    drawn
        .with_inner_faces(match read.inner_faces {
            true => InnerFaces::Shown,
            false => InnerFaces::Hidden,
        })
        .with_back_faces(match read.back_faces {
            true => BackFaces::Shown,
            false => BackFaces::Hidden,
        })
        .with_casts_ao(read.casts_ao)
        .with_takes_ao(read.takes_ao)
        .with_light_filter(
            LightFilter::dim(read.light_filter.dim)
                .with_color(Color::linear_rgb(r, g, b)),
        )
}

/// Returns the image names the textures of `materials` give, each once.
pub(crate) fn named_images<I: Copy>(materials: &BoundMaterials<I>) -> Vec<String> {
    let mut names = Vec::new();
    for (material, _) in materials.iter() {
        let FaceImageNames { top, sides, bottom } = material.texture();
        for name in [top, sides, bottom].into_iter().flatten() {
            if !names.contains(&name) {
                names.push(name);
            }
        }
    }
    names
}

/// The images fetched for adopted materials, by part and compression.
#[derive(Default)]
pub(crate) struct MaterialImages {
    /// Whether any world requested the materials of this file. Only then
    /// does the loader fetch their images.
    pub adopted: bool,
    pub held: std::collections::HashMap<PartObject, FetchedImage>,
}

/// The adoption of the materials of a world file by world `C`, set with
/// [`VoxelWorld::adopt_materials`](crate::prelude::VoxelWorld::adopt_materials).
#[derive(Resource)]
pub(crate) struct AdoptedMaterials<C: VoxelWorldConfig> {
    adoption: Mutex<Option<Adoption<C::MaterialIndex>>>,
}

impl<C: VoxelWorldConfig> Default for AdoptedMaterials<C> {
    fn default() -> Self {
        Self {
            adoption: Mutex::new(None),
        }
    }
}

/// The file a world takes materials from.
struct Adoption<I> {
    path: AssetPath<'static>,
    fallback: FallbackMaterial,
    /// The last materials applied to the world, used to detect a new revision.
    given: Option<Arc<FileMaterials<I>>>,
}

impl<C: VoxelWorldConfig> AdoptedMaterials<C> {
    /// Switches to the materials at `path`, with `fallback` for any
    /// index absent from the file.
    pub fn adopt(&self, path: impl Into<AssetPath<'static>>, fallback: FallbackMaterial) {
        *self.adoption.lock().unwrap() = Some(Adoption {
            path: world_file_path(path),
            fallback,
            given: None,
        });
    }

    /// Requests images from the loaded file. Applies the materials to the
    /// world once per revision when the images are ready.
    pub fn follow(
        adopted: Res<Self>,
        registry: Res<WorldFileRegistry<C::MaterialIndex>>,
        requests: Res<ChunkRequests<C>>,
    ) {
        let mut adoption = adopted.adoption.lock().unwrap();
        let Some(adoption) = adoption.as_mut() else {
            return;
        };
        let Some(file) = registry.get(&adoption.path) else {
            return;
        };
        file.adopt_materials();
        let Some(entries) = file.material_set() else {
            return;
        };
        if adoption
            .given
            .as_ref()
            .is_some_and(|given| Arc::ptr_eq(given, &entries))
        {
            return;
        }
        requests.set_materials(Some(entries.set(adoption.fallback.clone())));
        adoption.given = Some(entries);
    }
}
