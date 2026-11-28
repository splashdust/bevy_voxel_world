//! Material table
//!
//! This module builds the one table of material properties that every part of
//! the crate reads: [`MaterialTable`] holds what each declared material is,
//! [`MaterialLookup`] reads it along a run of voxels, and [`WorldMaterials`]
//! keeps the table of a world, built again from its config on each change.
//! Only this module calls `translucent_materials` and `emissive_materials`,
//! so every reader sees the same answer for a material.
//!
//! # What neighbours see, and how a voxel draws
//!
//! The properties of a material come in two parts that are kept apart:
//!
//! - [`Seen`] is what the neighbours of a voxel see of it: either an opaque
//!   voxel, which blocks light, sight and the faces beside it, or a voxel
//!   that lets light and sight through, with a light filter. Streaming, light
//!   and the face rules of the mesher read this part.
//! - [`Drawn`] is how the faces of the voxel itself draw: its kind, its inner
//!   and back faces, and its ambient occlusion. Only meshing reads this part.
//!
//! A voxel that fills only part of its cell would be seen through in places
//! and still draw opaque faces, so the two parts never fold into one.
//!
//! # Lookups
//!
//! `MaterialIndex` is a hashable key, not an index into an array, so a lookup
//! hashes it. Voxels of one material come in runs, so a [`MaterialLookup`]
//! keeps the answer for the last material and hashes again only where the
//! material changes. A world that declares no translucent material has a
//! table that [`all_opaque`](MaterialTable::all_opaque) says so of, and a
//! reader then takes the path it takes for opaque voxels, with no lookups.

use std::sync::Arc;

use bevy::core_pipeline::oit::resolve::is_oit_supported;
use bevy::platform::collections::HashMap;
use bevy::prelude::*;
use bevy::render::renderer::{RenderAdapter, RenderDevice};

use crate::chunk_lifecycle::{ChunkRequests, TaskKind};
use crate::configuration::VoxelWorldConfig;
#[cfg(feature = "light_propagation")]
use crate::light::config::Emission;
use crate::meshing::FaceGroup;
use crate::translucency::{
    BackFaces, BlendedOrder, InnerFaces, LightFilter, Translucency, TranslucentKind,
    TranslucentLook,
};

/// What the neighbours of a voxel see of it.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Seen {
    /// Blocks light, sight and the faces beside it.
    Opaque,
    /// Lets light and sight through, and drops the light by the filter.
    Through(LightFilter),
}

/// How the faces of a translucent voxel draw.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Drawn {
    pub kind: TranslucentKind,
    pub inner_faces: InnerFaces,
    pub back_faces: BackFaces,
    pub casts_ao: bool,
    pub takes_ao: bool,
    /// The face group its faces go in. Under `BlendedOrder::Fixed` each
    /// blended material has a group of its own.
    pub group: FaceGroup,
}

/// What the table holds for one material. A material that the world
/// declares neither translucent nor emissive has [`MaterialProperties::OPAQUE`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct MaterialProperties {
    pub seen: Seen,
    /// How its faces draw, or `None` for opaque faces.
    pub drawn: Option<Drawn>,
    /// The light it gives off, or `None` if it isn't emissive.
    #[cfg(feature = "light_propagation")]
    pub emission: Option<Emission>,
}

impl MaterialProperties {
    /// The properties of a material the world declares nothing about.
    pub const OPAQUE: Self = Self {
        seen: Seen::Opaque,
        drawn: None,
        #[cfg(feature = "light_propagation")]
        emission: None,
    };

    /// Returns whether a voxel of the material darkens the faces around it
    /// with ambient occlusion. Every opaque voxel does.
    pub fn casts_ao(&self) -> bool {
        self.drawn.is_none_or(|drawn| drawn.casts_ao)
    }

    /// Returns whether the faces of the material take the ambient occlusion
    /// of the voxels around them. Every opaque face does.
    pub fn takes_ao(&self) -> bool {
        self.drawn.is_none_or(|drawn| drawn.takes_ao)
    }

    /// Returns whether the material is translucent and hides the faces
    /// between two of its voxels.
    pub fn hides_inner_faces(&self) -> bool {
        self.drawn
            .is_some_and(|drawn| drawn.inner_faces == InnerFaces::Hidden)
    }

    /// Returns whether the material is translucent and shows the back of each
    /// face beside air or `Unset`.
    pub fn shows_back_faces(&self) -> bool {
        self.drawn
            .is_some_and(|drawn| drawn.back_faces == BackFaces::Shown)
    }

    fn translucent(translucency: Translucency, group: FaceGroup) -> Self {
        Self {
            seen: Seen::Through(translucency.light_filter),
            drawn: Some(Drawn {
                kind: translucency.kind,
                inner_faces: translucency.inner_faces,
                back_faces: translucency.back_faces,
                casts_ao: translucency.casts_ao,
                takes_ao: translucency.takes_ao,
                group,
            }),
            #[cfg(feature = "light_propagation")]
            emission: None,
        }
    }
}

/// The properties of every material a world declares, with a version.
#[derive(Debug)]
pub(crate) struct MaterialTable<I> {
    materials: HashMap<I, MaterialProperties>,
    /// Whether any material is translucent.
    translucent: bool,
    /// Counts the changes to the table, and to the blended order of the
    /// world, since the world started. The mesh cache is keyed by it, so it
    /// never hands back meshes made under an older declaration.
    version: u32,
}

#[allow(dead_code, reason = "streaming, meshing and light read the table")]
impl<I: Copy + Eq + std::hash::Hash> MaterialTable<I> {
    /// Returns the table of the declared lists, at `version`.
    ///
    /// A material listed twice in one list takes its first entry. A material
    /// in both lists is translucent and emissive at once. Under `order`
    /// [`BlendedOrder::Fixed`], each blended material that doesn't multiply
    /// gets a face group of its own, numbered in the order of the list.
    fn new(
        translucent: Vec<(I, Translucency)>,
        #[cfg(feature = "light_propagation")] emissive: Vec<(I, Emission)>,
        order: BlendedOrder,
        version: u32,
    ) -> Self {
        let mut materials: HashMap<I, MaterialProperties> = HashMap::default();
        let mut blended_materials = 0;
        for (material, translucency) in translucent {
            if materials.contains_key(&material) {
                continue;
            }
            let group = match translucency.kind {
                TranslucentKind::Cutout => FaceGroup::CUTOUT,
                TranslucentKind::Multiplied => FaceGroup::MULTIPLIED,
                TranslucentKind::Blended if order == BlendedOrder::Fixed => {
                    blended_materials += 1;
                    FaceGroup::blended_material(blended_materials - 1)
                }
                TranslucentKind::Blended => FaceGroup::BLENDED,
            };
            materials.insert(
                material,
                MaterialProperties::translucent(translucency, group),
            );
        }
        let any_translucent = !materials.is_empty();
        #[cfg(feature = "light_propagation")]
        for (material, emission) in emissive {
            let properties = materials
                .entry(material)
                .or_insert(MaterialProperties::OPAQUE);
            if properties.emission.is_none() {
                properties.emission = Some(emission);
            }
        }
        Self {
            materials,
            translucent: any_translucent,
            version,
        }
    }

    /// Returns the table of a world that declares the translucent materials
    /// of `translucent` and no emissive one.
    #[cfg(test)]
    pub fn of_translucent(translucent: Vec<(I, Translucency)>) -> Self {
        Self::new(
            translucent,
            #[cfg(feature = "light_propagation")]
            Vec::new(),
            BlendedOrder::Sorted,
            0,
        )
    }

    /// Returns the table of the lists that `config` declares, at `version`.
    pub(crate) fn of_config<C: VoxelWorldConfig<MaterialIndex = I>>(
        config: &C,
        version: u32,
    ) -> Self {
        Self::new(
            config.translucent_materials(),
            #[cfg(feature = "light_propagation")]
            config.emissive_materials(),
            config.translucent_look().blended_order,
            version,
        )
    }

    /// Returns whether every solid voxel of the world is opaque, so a reader
    /// can take the path it takes with no translucent material.
    pub fn all_opaque(&self) -> bool {
        !self.translucent
    }

    /// Returns the number of changes made to the table, and to the blended
    /// order of the world, since the world started.
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Returns the kind of chunk task every chunk holding a solid voxel needs
    /// once the table `old` is replaced by this one, or `None` if no chunk
    /// needs one.
    ///
    /// - A material made translucent or opaque changes the opacity counts of
    ///   the chunks, which only generating works out, so the chunks
    ///   regenerate.
    /// - A material that draws in another way, with the same opacity, changes
    ///   only meshes, so the chunks remesh.
    ///
    /// A change of light filter or of emission alone changes no mesh, and
    /// light follows it on its own.
    pub(crate) fn redo_after(&self, old: &Self) -> Option<TaskKind> {
        let materials = self.materials.keys().chain(old.materials.keys());
        let mut redo = None;
        for &material in materials {
            let (new, old) = (self.get(material), old.get(material));
            if (new.seen == Seen::Opaque) != (old.seen == Seen::Opaque) {
                return Some(TaskKind::Regenerate);
            }
            if new.drawn != old.drawn {
                redo = Some(TaskKind::Remesh);
            }
        }
        redo
    }

    /// Returns the properties of `material`.
    pub fn get(&self, material: I) -> MaterialProperties {
        self.materials
            .get(&material)
            .copied()
            .unwrap_or(MaterialProperties::OPAQUE)
    }

    /// Returns each translucent material with its light filter, the list
    /// that light reads.
    ///
    /// A translucent material that is also emissive is in the list, so light
    /// from elsewhere passes its voxels through their filter. Light finds
    /// its emissive voxels from the emission table as it finds any others.
    #[cfg(feature = "light_propagation")]
    pub fn light_filters(&self) -> Vec<(I, LightFilter)> {
        self.materials
            .iter()
            .filter_map(|(material, properties)| match properties.seen {
                Seen::Through(filter) => Some((*material, filter)),
                _ => None,
            })
            .collect()
    }

    /// Returns every cutout material, the materials whose texture layers
    /// shrink by the mips the world picks.
    pub fn cutout_materials(&self) -> Vec<I> {
        self.materials
            .iter()
            .filter(|(_, properties)| {
                properties
                    .drawn
                    .is_some_and(|drawn| drawn.kind == TranslucentKind::Cutout)
            })
            .map(|(material, _)| *material)
            .collect()
    }

    /// Returns a lookup that reads runs of voxels from this table.
    pub fn lookup(&self) -> MaterialLookup<'_, I> {
        MaterialLookup {
            table: self,
            last: None,
        }
    }
}

/// Reads the [`MaterialTable`] for one voxel after another, keeping the
/// answer for the last material so a run of one material hashes it once.
#[allow(dead_code, reason = "streaming, meshing and light read the table")]
pub(crate) struct MaterialLookup<'a, I> {
    table: &'a MaterialTable<I>,
    last: Option<(I, MaterialProperties)>,
}

#[allow(dead_code, reason = "streaming, meshing and light read the table")]
impl<I: Copy + Eq + std::hash::Hash> MaterialLookup<'_, I> {
    /// Returns the properties of `material`.
    #[inline]
    pub fn get(&mut self, material: I) -> MaterialProperties {
        if let Some((last, properties)) = self.last {
            if last == material {
                return properties;
            }
        }
        let properties = self.table.get(material);
        self.last = Some((material, properties));
        properties
    }
}

/// The material table and the translucent look of the world `C`, built from
/// its config at plugin build and again on each change of the config.
///
/// Chunk tasks take the table by `Arc`, so a task keeps the table it started
/// with while a newer one replaces it here.
#[derive(Resource)]
pub(crate) struct WorldMaterials<C: VoxelWorldConfig> {
    pub table: Arc<MaterialTable<C::MaterialIndex>>,
    pub look: TranslucentLook,
    /// Whether the render device can run order-independent transparency, or
    /// `None` before [`find_oit_support`](Self::find_oit_support) has looked.
    oit_runs: Option<bool>,
}

impl<C: VoxelWorldConfig> WorldMaterials<C> {
    /// Returns the materials of `config`, at version 0.
    pub fn new(config: &C) -> Self {
        Self {
            table: Arc::new(MaterialTable::of_config(config, 0)),
            look: config.translucent_look(),
            oit_runs: None,
        }
    }

    /// Returns the order the blended faces of the world draw in.
    ///
    /// It is the order of the look, except that order-independent
    /// transparency on a device that can't run it draws as
    /// [`BlendedOrder::Sorted`]. Until the device is known, it also counts as
    /// one that can't.
    pub fn blended_order(&self) -> BlendedOrder {
        self.draws_in(self.look.blended_order)
    }

    /// Returns the order blended faces draw in when the world asks for
    /// `order`, on the device of the world.
    fn draws_in(&self, order: BlendedOrder) -> BlendedOrder {
        match order {
            BlendedOrder::OrderIndependent if self.oit_runs != Some(true) => {
                BlendedOrder::Sorted
            }
            order => order,
        }
    }

    /// Returns whether the world asks for order-independent transparency on
    /// a device known to lack it.
    pub fn lacks_oit(&self) -> bool {
        self.look.blended_order == BlendedOrder::OrderIndependent
            && self.oit_runs == Some(false)
    }

    /// Notes whether the render device can run order-independent
    /// transparency, by the check Bevy makes before it loads it. An app with
    /// no render device, such as a headless one, can't.
    ///
    /// It runs before the first chunk task starts, so the first chunks
    /// already sort or not as the device allows.
    pub fn find_oit_support(
        mut materials: ResMut<Self>,
        adapter: Option<Res<RenderAdapter>>,
        device: Option<Res<RenderDevice>>,
    ) {
        if materials.oit_runs.is_some() {
            return;
        }
        let runs = match (adapter, device) {
            (Some(adapter), Some(device)) => is_oit_supported(&adapter, &device, false),
            _ => false,
        };
        materials.oit_runs = Some(runs);
    }

    /// Lets the world draw as if its device could run order-independent
    /// transparency, as a headless test app has no device.
    #[cfg(test)]
    pub fn assume_oit_runs(&mut self) {
        self.oit_runs = Some(true);
    }

    /// Reads the lists and the look of the config again, replaces the table
    /// with a newer version where its materials or the blended order
    /// changed, and asks the chunks whose meshes or opacity counts changed
    /// to remesh or regenerate.
    ///
    /// A config change that leaves the materials alone, such as a change of
    /// spawning distance, keeps the version, so nothing keyed by it redoes
    /// its work. A change of the blended order remeshes only where it changes
    /// the order faces draw in, in a world with a blended material. The
    /// other look settings change materials and textures, not meshes, so
    /// they keep the version too.
    pub fn follow(
        config: Res<C>,
        mut materials: ResMut<Self>,
        requests: Option<ResMut<ChunkRequests<C>>>,
    ) {
        let version = materials.table.version;
        let table = MaterialTable::of_config(&*config, version.wrapping_add(1));
        let look = config.translucent_look();
        let mut redo = table.redo_after(&materials.table);
        let blends = table.materials.values().any(|properties| {
            properties
                .drawn
                .is_some_and(|drawn| matches!(drawn.kind, TranslucentKind::Blended))
        });
        if blends && materials.draws_in(look.blended_order) != materials.blended_order() {
            // A remesh is the least a chunk redoes, so an owed regenerate
            // meshes under the new order too.
            redo = Some(redo.unwrap_or(TaskKind::Remesh));
        }
        if redo.is_some() || table.materials != materials.table.materials {
            materials.table = Arc::new(table);
        }
        if look != materials.look {
            materials.look = look;
        }
        if let (Some(redo), Some(mut requests)) = (redo, requests) {
            requests.redo_every_chunk(redo);
        }
    }
}
