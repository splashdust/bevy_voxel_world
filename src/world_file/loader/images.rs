//! The images of adopted material looks
//!
//! This module fetches and decodes the images that the material looks of a
//! loaded file use, once a world adopts those looks. The file fetches every
//! image part that a texture of its bound material table names, from the
//! `bvw:images` section a reader uses, and decodes each in its fetch task,
//! through the format crate. It holds each decoded image by its part
//! and compression, so a revision that names the same part fetches nothing, and it
//! lets an image go once no texture of the revision it answers from names it.
//!
//! Once every image named is in, or failed for good, the file builds the
//! [`FileLooks`] of the revision, which the worlds that adopt them take. A
//! swap to a new revision starts again from its table, and the worlds keep
//! the looks they have until those of the new revision are built.
//!
//! Images are fetched after the up-front pieces and the pulls, and before
//! every region. A part that fails in passing is retried, and holds the
//! looks back. One that fails for good, or whose bytes a texture can't use,
//! draws untextured.

use super::*;
use crate::material_looks::LookImage;
use crate::world_file::format::images::{self, decode_texture};
use crate::world_file::looks::{
    named_images, FetchedImage, FileLooks, NamedImage, IMAGE_LIMIT,
};

/// What the looks of the revision the file answers from need fetched next.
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

/// The images section of a manifest that the looks read names in, if it's
/// one this reader can read the parts of, or else the warning of a file with
/// several.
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
    /// Notes that a world adopts the looks of the file, so that it fetches
    /// their images.
    pub fn adopt_looks(&self) {
        self.loading.lock().unwrap().images.adopted = true;
    }

    /// Returns the looks of the revision the file answers from, once every
    /// image they name is in.
    pub fn looks(&self) -> Option<Arc<FileLooks<I>>> {
        self.revision.read().unwrap().looks.clone()
    }

    /// Builds the looks of the revision the file answers from, once a world
    /// adopts them and every image they name is in. Until then, returns what
    /// they still need fetched, and tells each image fetch in flight whether
    /// they still need it.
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
            &revision.looks,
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
        let looks = Arc::new(FileLooks::build(&self.path, materials, image, clash));
        let identity = revision.identity;
        drop(revision);
        let mut revision = self.revision.write().unwrap();
        if revision.identity == identity {
            revision.looks = Some(looks);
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
                    match LookImage::from_rgba8(side, side, image.into_texels()) {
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
