//! Adopting the material looks of a world file
//!
//! This module holds what a world that adopts the material looks of a world
//! file runs on: [`FileLooks`], the looks a revision of the file suggests,
//! built from its bound material table and the images the loaded file
//! fetched for it, and [`AdoptedLooks`], the adoption of one world, which a
//! system of the world follows each frame, handing the world the looks of
//! each revision through `set_looks` once its images are in.

use std::sync::{Arc, Mutex};

use bevy::asset::AssetPath;
use bevy::color::{Color, LinearRgba};
use bevy::prelude::*;

use super::delivery::PartObject;
use super::format::images::UnusableTexture;
use super::format::looks::{self as format_looks, FaceImageNames};
use super::handle::BoundMaterials;
use super::loader::WorldFileRegistry;
use super::{world_file_path, WorldFileMaterial};
use crate::chunk_lifecycle::ChunkRequests;
use crate::material_looks::{
    FaceImages, LookImage, MaterialLook, MaterialLooks, UnnamedLook,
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
    Usable(LookImage),
    /// The bytes of the image, which a texture can't use, for this reason.
    Unusable(UnusableTexture),
}

/// What the loaded file knows of each image a texture of its revision
/// names, when it builds the looks of that revision.
pub(crate) enum NamedImage<'a> {
    /// The images section has no part of this name, or the file has no
    /// images section a reader uses.
    Missing,
    /// The part failed for good.
    Failed,
    /// The fetched part.
    Fetched(&'a FetchedImage),
}

/// The material looks a revision of a world file suggests, by the material
/// index of each entry, with the images their textures use. Every world that
/// adopts the looks of the file builds its set of material looks from these,
/// with its own unnamed look.
pub(crate) struct FileLooks<I> {
    /// The look of each material index the table binds, in the order of the
    /// lowest material ID bound to each.
    looks: Vec<(I, MaterialLook)>,
    images: Vec<LookImage>,
}

impl<I: Copy + PartialEq> FileLooks<I> {
    /// Builds the looks of `materials`, with the image names of each entry
    /// resolved through `image`. It logs one warning listing what draws
    /// untextured, and one naming the entries bound to an index that another
    /// entry with a lower material ID gives its look, whether their looks
    /// agree or not.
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
        let mut looks: Vec<(I, MaterialLook, &WorldFileMaterial)> = Vec::new();
        let mut images: Vec<LookImage> = Vec::new();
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
            let look = MaterialLook {
                texture: FaceImages {
                    top: face(&top),
                    sides: face(&sides),
                    bottom: face(&bottom),
                },
                ..look_of(material)
            };
            match looks.iter().find(|(chosen, ..)| *chosen == index) {
                Some((_, _, winner)) => conflicts.push(format!(
                    "{:?} (ID {}) takes the look of {:?} (ID {})",
                    material.name(),
                    material.id(),
                    winner.name(),
                    winner.id()
                )),
                None => looks.push((index, look, material)),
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
                 index, and the lowest material ID gives the look: {}",
                conflicts.join(", ")
            );
        }
        Self {
            looks: looks
                .into_iter()
                .map(|(index, look, _)| (index, look))
                .collect(),
            images,
        }
    }
}

impl<I: Copy + Eq + std::hash::Hash> FileLooks<I> {
    /// Returns the set of material looks of these looks, with `unnamed` for
    /// every index they don't name.
    pub fn set(&self, unnamed: UnnamedLook) -> MaterialLooks<I> {
        let mut set = MaterialLooks::new(unnamed);
        for image in &self.images {
            set.add_image(image.clone());
        }
        for (index, look) in &self.looks {
            set.insert(*index, look.clone());
        }
        set
    }
}

/// Returns the look `material` suggests, untextured: its base colour, its
/// translucency, its emission and its light colour, as the format crate
/// reads them.
fn look_of(material: &WorldFileMaterial) -> MaterialLook {
    let translucency = material.translucency().map(translucency_of);
    let [red, green, blue, alpha] = material.base_color();
    // A reader ignores the alpha of an opaque material.
    let alpha = if translucency.is_some() { alpha } else { 1.0 };
    let [r, g, b] = material.light_color().unwrap_or([1.0; 3]);
    MaterialLook {
        texture: FaceImages::NONE,
        color: LinearRgba::new(red, green, blue, alpha),
        translucency,
        emission: material.emission().unwrap_or(0.0),
        light_color: LinearRgba::rgb(r, g, b),
    }
}

/// Returns the translucency of the crate that a `translucency` of the format
/// reads as, every field as read.
fn translucency_of(read: format_looks::Translucency) -> Translucency {
    let drawn = match read.draw {
        format_looks::Draw::Cutout => Translucency::cutout(),
        format_looks::Draw::Blended => Translucency::blended(),
        format_looks::Draw::Multiplied => Translucency::multiplied(),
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

/// The images a loaded file fetched for the looks of the worlds that adopt
/// them, by part and compression.
#[derive(Default)]
pub(crate) struct LookImages {
    /// Whether a world adopts the looks of the file. Until one does, the file
    /// fetches no image.
    pub adopted: bool,
    pub held: std::collections::HashMap<PartObject, FetchedImage>,
}

/// The adoption of the material looks of a world file by world `C`, set with
/// [`VoxelWorld::adopt_looks`](crate::prelude::VoxelWorld::adopt_looks).
#[derive(Resource)]
pub(crate) struct AdoptedLooks<C: VoxelWorldConfig> {
    adoption: Mutex<Option<Adoption<C::MaterialIndex>>>,
}

impl<C: VoxelWorldConfig> Default for AdoptedLooks<C> {
    fn default() -> Self {
        Self {
            adoption: Mutex::new(None),
        }
    }
}

/// The adoption by a world of the looks of the world file at `path`.
struct Adoption<I> {
    path: AssetPath<'static>,
    unnamed: UnnamedLook,
    /// The looks the world was last given, by which those of a new revision
    /// are told apart.
    given: Option<Arc<FileLooks<I>>>,
}

impl<C: VoxelWorldConfig> AdoptedLooks<C> {
    /// Has the world adopt the looks of the world file at `path`, with
    /// `unnamed` for every index they don't name, in place of any file it
    /// adopted before.
    pub fn adopt(&self, path: impl Into<AssetPath<'static>>, unnamed: UnnamedLook) {
        *self.adoption.lock().unwrap() = Some(Adoption {
            path: world_file_path(path),
            unnamed,
            given: None,
        });
    }

    /// Has the loaded file the world adopts fetch its images, and gives the
    /// world the looks of each revision of the file once they are built, once
    /// for each revision.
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
        file.adopt_looks();
        let Some(looks) = file.looks() else {
            return;
        };
        if adoption
            .given
            .as_ref()
            .is_some_and(|given| Arc::ptr_eq(given, &looks))
        {
            return;
        }
        requests.set_looks(Some(looks.set(adoption.unnamed.clone())));
        adoption.given = Some(looks);
    }
}
