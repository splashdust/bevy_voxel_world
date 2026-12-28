//! Kind owners
//!
//! This module holds [`OwnedSections`], what a game implements to read the
//! sections of a kind itself, and [`KindOwner`], what it registers on a
//! generator with
//! [`WorldFileGenerator::with_owner`](super::WorldFileGenerator::with_owner).
//! The loader calls each owner through the erased form a [`KindOwner`]
//! keeps, since every owner checks its parts into a type of its own.

use std::any::Any;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use bevy::asset::AssetPath;

use super::columns::RegionsOfColumns;
use super::format::{images, markers, materials, VOXELS_KIND};
use super::handle::{BoundMaterials, WorldFileSection};
use crate::prelude::VoxelRange;

/// The kinds the world file reads itself, which no kind owner can claim.
pub(crate) const READ_BY_BVW: [&str; 6] = [
    VOXELS_KIND,
    "bvw:coarse-voxels",
    "bvw:fill-hints",
    materials::KIND,
    markers::KIND,
    images::KIND,
];

/// What a game implements to read the sections of its kinds itself, for the
/// world of the generator it registers them on: a kind owner, once
/// [`KindOwner::new`] makes one.
///
/// The world file calls it, for each revision of the file:
///
/// 1. [`judge`](Self::judge), for each section of its kinds, once the
///    manifest is read;
/// 2. [`check`](Self::check), for the unkeyed part of each section it judged
///    usable, on the IO task pool, once the part and the bound material table
///    are in;
/// 3. [`install`](Self::install), once, with every section of its kinds it
///    judged usable and their checked parts: when the file becomes ready,
///    before [`WorldFileReady`](super::WorldFileReady), and again inside the
///    swap of every reload.
///
/// The file answers no key until every owner on it has installed. The
/// [module docs](super#kind-owners) say what an owner's answers do to the
/// file.
pub trait OwnedSections<I>: Send + Sync + 'static {
    /// The owner's own reading of an unkeyed part, which
    /// [`check`](Self::check) gives and [`install`](Self::install) takes.
    type Checked: Send + Sync + 'static;

    /// Returns the kinds it claims, such as `"mygame:chests"` or
    /// `"bvw:terrain"`. The world file calls it once, when
    /// [`KindOwner::new`] takes the owner.
    fn kinds(&self) -> Vec<String>;

    /// Judges a section of its kinds from its entry in the manifest, such as
    /// from an attribute naming a version, and returns whether it can use
    /// the section, or a sentence saying why not, such as "needs terrain
    /// algorithm version 1, this reader makes 0".
    ///
    /// A section it can't use is never checked or installed. A required
    /// section it can't use refuses the file.
    fn judge(&self, section: &WorldFileSection) -> Result<(), String>;

    /// Checks `part`, the bytes of the unkeyed part of `section`, decompressed,
    /// against the bound material table of the file, and returns its own
    /// reading of them, or every problem it found, each a sentence.
    ///
    /// It runs on the IO task pool, never on the main thread, unless the
    /// app has a single thread, as on the web.
    fn check(
        &self,
        part: &[u8],
        section: &WorldFileSection,
        materials: &BoundMaterials<I>,
    ) -> Result<Self::Checked, Vec<String>>;

    /// Takes in a revision of the file: every section of its kinds it judged
    /// usable, in the order of the manifest, each with its checked part when
    /// it is unkeyed. Returns the voxel ranges whose voxels or fill hints the
    /// revision changed for the owner, which its world regenerates.
    ///
    /// A section of its kinds that the revision no longer holds comes as no
    /// section, so the owner learns that it is gone. An unchanged part keeps its
    /// checked value while its material table and, for terrain settings, the
    /// attributes of its precomputed columns are unchanged.
    fn install(
        &self,
        sections: Vec<OwnedSection<Self::Checked>>,
        materials: &BoundMaterials<I>,
    ) -> Vec<VoxelRange>;
}

/// One section of an owner's kinds, as [`OwnedSections::install`] takes it.
pub struct OwnedSection<C> {
    /// The section, as [`WorldFile::sections`](super::WorldFile::sections)
    /// shows it.
    pub section: WorldFileSection,
    /// The value [`OwnedSections::check`] gave its unkeyed part, or `None`
    /// for a keyed section, whose parts the owner reads itself.
    pub checked: Option<Arc<C>>,
    /// For a `bvw:terrain-columns` section, the handle to its regions of
    /// columns, which the world file keeps resident for the owner. It is the
    /// same handle at every install. `None` for a section of any other kind.
    pub columns: Option<RegionsOfColumns>,
}

/// One section of an owner's kinds, as the loader hands it to an erased
/// owner: the section, the value its check gave, and its handle.
pub(crate) type Handed = (WorldFileSection, Option<Checked>, Option<RegionsOfColumns>);

/// A kind owner: an [`OwnedSections`] of the game, ready to register on a
/// generator with
/// [`WorldFileGenerator::with_owner`](super::WorldFileGenerator::with_owner).
///
/// It is cheap to clone, and its clones are one owner, which belongs to the
/// one generator it is registered on.
pub struct KindOwner<I>(Arc<Owner<I>>);

/// The one owner every clone of a [`KindOwner`] shares.
struct Owner<I> {
    /// Its identity, unique in the process.
    id: u64,
    kinds: Vec<String>,
    sections: Box<dyn Erased<I>>,
    /// The path of the world file of the generator it is registered on.
    registered: Mutex<Option<AssetPath<'static>>>,
}

impl<I> Clone for KindOwner<I> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<I> fmt::Debug for KindOwner<I> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KindOwner")
            .field("kinds", &self.0.kinds)
            .finish_non_exhaustive()
    }
}

/// The value an owner's check gave a part, as the loader keeps it.
pub(crate) type Checked = Arc<dyn Any + Send + Sync>;

impl<I: Copy + 'static> KindOwner<I> {
    /// Makes a kind owner of `sections`, asking it for its kinds once.
    pub fn new(sections: impl OwnedSections<I>) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        Self(Arc::new(Owner {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            kinds: sections.kinds(),
            sections: Box::new(Typed(sections)),
            registered: Mutex::new(None),
        }))
    }
}

impl<I> KindOwner<I> {
    /// Returns the kinds the owner claims.
    pub fn kinds(&self) -> &[String] {
        &self.0.kinds
    }

    /// Returns the identity every clone of the owner shares.
    pub(crate) fn id(&self) -> u64 {
        self.0.id
    }

    /// Notes that the owner is registered on the generator of the world file
    /// at `path`.
    ///
    /// # Panics
    ///
    /// Panics when it is registered on a generator already, naming the paths
    /// of both.
    pub(crate) fn register(&self, path: &AssetPath<'static>) {
        let mut registered = self
            .0
            .registered
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(first) = registered.clone() {
            drop(registered);
            panic!(
                "a kind owner of {} is registered on a generator of the world file {first} \
                 already, and an owner belongs to one generator, so it can't be registered \
                 on a generator of the world file {path} too",
                self.0.kinds.join(", "),
            );
        }
        *registered = Some(path.clone());
    }

    /// Notes that the generator the owner was registered on is gone, so that
    /// another can take it.
    pub(crate) fn release(&self) {
        *self
            .0
            .registered
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
    }

    pub(crate) fn judge(&self, section: &WorldFileSection) -> Result<(), String> {
        self.0.sections.judge(section)
    }

    pub(crate) fn check(
        &self,
        part: &[u8],
        section: &WorldFileSection,
        materials: &BoundMaterials<I>,
    ) -> Result<Checked, Vec<String>> {
        self.0.sections.check(part, section, materials)
    }

    pub(crate) fn install(
        &self,
        sections: Vec<Handed>,
        materials: &BoundMaterials<I>,
    ) -> Vec<VoxelRange> {
        self.0.sections.install(sections, materials)
    }
}

/// An [`OwnedSections`] whose checked values are erased, so that the owners
/// of one generator can sit in one list.
trait Erased<I>: Send + Sync {
    fn judge(&self, section: &WorldFileSection) -> Result<(), String>;

    fn check(
        &self,
        part: &[u8],
        section: &WorldFileSection,
        materials: &BoundMaterials<I>,
    ) -> Result<Checked, Vec<String>>;

    fn install(
        &self,
        sections: Vec<Handed>,
        materials: &BoundMaterials<I>,
    ) -> Vec<VoxelRange>;
}

/// An [`OwnedSections`], erased.
struct Typed<S>(S);

impl<I, S: OwnedSections<I>> Erased<I> for Typed<S> {
    fn judge(&self, section: &WorldFileSection) -> Result<(), String> {
        self.0.judge(section)
    }

    fn check(
        &self,
        part: &[u8],
        section: &WorldFileSection,
        materials: &BoundMaterials<I>,
    ) -> Result<Checked, Vec<String>> {
        let checked = self.0.check(part, section, materials)?;
        Ok(Arc::new(checked))
    }

    fn install(
        &self,
        sections: Vec<Handed>,
        materials: &BoundMaterials<I>,
    ) -> Vec<VoxelRange> {
        let sections = sections
            .into_iter()
            .map(|(section, checked, columns)| OwnedSection {
                section,
                columns,
                checked: checked.map(|checked| {
                    checked.downcast::<S::Checked>().unwrap_or_else(|_| {
                        unreachable!("a value this owner's check gave")
                    })
                }),
            })
            .collect();
        self.0.install(sections, materials)
    }
}
