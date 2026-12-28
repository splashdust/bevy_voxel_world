//! The images of adopted materials
//!
//! This module fetches the images a bound material table names when a world
//! adopts the materials of a file. Each fetch task decodes one image from
//! the `bvw:images` section. The cache keeps decoded images by part and
//! compression while the current revision uses them.
//!
//! The file builds [`FileMaterials`] when all images have loaded or failed
//! permanently. Worlds keep their previous materials until then.
//!
//! Image fetches follow the initial reads and pulls and precede region
//! fetches. A temporary failure delays the switch while the loader retries.
//! An invalid image or a permanent failure leaves faces untextured.

use super::*;
use crate::materials::MaterialImage;
use crate::world_file::format::images::{self, decode_texture};
use crate::world_file::material_set::{
    named_images, FetchedImage, FileMaterials, NamedImage, IMAGE_LIMIT,
};

/// The next fetch needed for the materials of the current revision.
pub(super) enum ImageNeed {
    /// The part index of the images section, which lists the images.
    Index(u64),
    /// The image part of `name` in section `section`.
    Image {
        section: u64,
        name: String,
        object: PartObject,
    },
}

/// Returns the readable images section or a warning for conflicting sections.
pub(super) fn images_section(
    manifest: &Manifest,
) -> (Option<&SectionEntry>, Option<String>) {
    match images::used_section(manifest) {
        Ok(section) => (
            section.filter(|entry| {
                entry.content().is_name_keyed() && entry.read_blockers().is_empty()
            }),
            None,
        ),
        Err(clash) => (None, Some(clash.to_string())),
    }
}

impl<I: Copy + PartialEq + Send + Sync + 'static> LoadedFile<I> {
    /// Enables image fetching when a world adopts the materials of this file.
    pub fn adopt_materials(&self) {
        self.loading.lock().unwrap().images.adopted = true;
    }

    /// Returns the materials of the current revision once the images are ready.
    pub fn material_set(&self) -> Option<Arc<FileMaterials<I>>> {
        self.revision.read().unwrap().material_set.clone()
    }

    /// Builds the adopted materials when all images are ready. Until then,
    /// returns outstanding fetches and marks those still needed in flight.
    pub(super) fn follow_images(&self) -> Vec<ImageNeed> {
        let mut loading = self.loading.lock().unwrap();
        if !loading.images.adopted {
            return Vec::new();
        }
        let revision = self.revision.read().unwrap();
        let failed = matches!(revision.state, WorldFileState::Failed(_));
        let (Some(manifest), Some(materials), None, false) = (
            &revision.manifest,
            &revision.materials,
            &revision.material_set,
            failed,
        ) else {
            return Vec::new();
        };
        let (section, clash) = images_section(manifest);
        let names = named_images(materials);
        // The part of each name, or `None` for a name the section lacks.
        let mut parts: Vec<(String, Option<PartObject>)> = Vec::new();
        if let (Some(section), false) = (section, names.is_empty()) {
            match revision.parts.get(&section.id()) {
                Some(SectionParts::Listed(listed)) => {
                    for name in &names {
                        let key = PartKey::Name(name.clone());
                        let part = listed.iter().find(|part| part.key == key);
                        parts.push((
                            name.clone(),
                            part.map(|part| PartObject::of(section, part.object)),
                        ));
                    }
                }
                Some(SectionParts::Failed(_) | SectionParts::Malformed(_)) => {
                    parts.extend(names.iter().map(|name| (name.clone(), None)));
                }
                None => return vec![ImageNeed::Index(section.id())],
            }
        } else {
            parts.extend(names.iter().map(|name| (name.clone(), None)));
        }

        let needs: Vec<ImageNeed> = parts
            .iter()
            .filter_map(|(name, object)| {
                let object = (*object)?;
                let resolved = loading.images.held.contains_key(&object)
                    || loading.failed.contains(&Piece::Image(object));
                (!resolved).then(|| ImageNeed::Image {
                    section: section.unwrap().id(),
                    name: name.clone(),
                    object,
                })
            })
            .collect();
        let wanted: HashSet<PartObject> =
            parts.iter().filter_map(|(_, object)| *object).collect();
        for fetch in &loading.in_flight {
            if let Piece::Image(object) = fetch.piece {
                fetch
                    .needed
                    .store(wanted.contains(&object), Ordering::Relaxed);
            }
        }
        if !needs.is_empty() {
            return needs;
        }

        loading
            .images
            .held
            .retain(|object, _| wanted.contains(object));
        let loading = &*loading;
        let image = |name: &str| {
            let Some((_, Some(object))) = parts.iter().find(|(named, _)| named == name)
            else {
                return NamedImage::Missing;
            };
            match loading.images.held.get(object) {
                Some(fetched) => NamedImage::Fetched(fetched),
                None => NamedImage::Failed,
            }
        };
        let material_set =
            Arc::new(FileMaterials::build(&self.path, materials, image, clash));
        let identity = revision.identity;
        drop(revision);
        let mut revision = self.revision.write().unwrap();
        if revision.identity == identity {
            revision.material_set = Some(material_set);
        }
        Vec::new()
    }
}

/// Builds the request of `object`, the image part of `name` in `section`,
/// which decodes it as a texture.
pub(super) fn image_request(
    section: &SectionEntry,
    name: String,
    part: PartObject,
) -> Request {
    let object = part.object;
    object_request(
        Piece::Image(part),
        FailedObject::Part {
            section: section.id(),
            key: PartKey::Name(name.clone()),
            hash: object.hash,
        },
        object.part_path(),
        object,
        part.compression,
        IMAGE_LIMIT,
        move |bytes| {
            let image = match decode_texture(&name, &bytes, IMAGE_LIMIT) {
                Ok(image) => {
                    let side = image.width();
                    match MaterialImage::from_rgba8(side, side, image.into_texels()) {
                        Ok(image) => FetchedImage::Usable(image),
                        Err(error) => {
                            unreachable!("a checked texture is usable: {error}")
                        }
                    }
                }
                Err(reason) => FetchedImage::Unusable(reason),
            };
            Ok(Fetched::Image(part, image))
        },
    )
}
