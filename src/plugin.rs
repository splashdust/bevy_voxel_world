use std::any::{Any, TypeId};
use std::marker::PhantomData;
use std::sync::Arc;

#[cfg(feature = "light_propagation")]
use bevy::render::render_resource::AsBindGroup;
use bevy::{asset::load_internal_asset, ecs::system::EntityCommands, prelude::*};

use crate::{
    blended_order::{
        blended_order_may_warn, resort_blended_faces, warn_of_blended_order,
        ResortsPerFrame,
    },
    chunk::Chunk,
    chunk_lifecycle::ChunkLifecycle,
    configuration::{DefaultWorld, VoxelWorldConfig},
    edits::EditsCommitted,
    generator::WorldGenerator,
    material_table::{DrawnLooks, UntexturedImages, WorldMaterials},
    meshing::FaceGroup,
    translucency::TranslucentLook,
    voxel_material::{
        add_shaders, default_material, follow_look_colors, follow_mips, prepare_texture,
        write_material_colors, DefaultVoxelMaterial, LoadingTexture, MaterialColors,
        VoxelTextureMaterial, VOXEL_TEXTURE_SHADER_HANDLE,
    },
    voxel_world::*,
    voxel_world_internal::{GroupChildren, Internals, SpawnMeshes},
};

/// The handle of a custom material of type `M`.
///
/// A world whose `VoxelWorldConfig::init_custom_materials` returns false gives
/// its chunks this handle, which you add yourself. All such worlds with material
/// type `M` share it.
///
/// For any other world with a custom material, `VoxelWorldPlugin` creates the
/// material and adds this handle for you to read. The chunks of that world keep
/// the material created for them, and if several such worlds have material type
/// `M`, this is the handle of the last plugin built.
///
/// With the `light_propagation` feature, a lit world that shows its light
/// gives its chunks `VoxelWorldMaterial<M>`, its material wrapped in the
/// crate's light bindings, and adds `VoxelWorldMaterialHandle` of that type,
/// whose `.base` is the world's material. A lit world whose material is added
/// by hand wraps a copy of the material named here and adds the copy's handle
/// the same way, so later edits go through that handle.
#[derive(Resource)]
pub struct VoxelWorldMaterialHandle<M: Material> {
    pub handle: Handle<M>,
}

/// Makes the material that a face group of translucent faces draws with,
/// from the opaque material of a world and the alpha mode of the group.
pub(crate) type VariantFn<M> = Arc<dyn Fn(&M, AlphaMode) -> M + Send + Sync>;

/// Returns the alpha mode each face group of translucent faces draws with,
/// in the order of [`FaceGroup::variant_index`], with `cutout` for cutout
/// faces.
fn variant_alpha_modes(cutout: AlphaMode) -> [AlphaMode; 3] {
    [cutout, AlphaMode::Blend, AlphaMode::Multiply]
}

/// Returns the alpha mode cutout faces draw with under `look`.
fn cutout_alpha_mode(look: &TranslucentLook) -> AlphaMode {
    if look.alpha_to_coverage {
        AlphaMode::AlphaToCoverage
    } else {
        AlphaMode::Mask(0.5)
    }
}

/// Returns how to make the variants of material `M` when `M` is exactly
/// `StandardMaterial`: a clone with the alpha mode of the group. Returns
/// `None` for any other material, whose translucent faces draw with the
/// opaque material.
pub(crate) fn standard_material_variant<M: Material>() -> Option<VariantFn<M>> {
    (TypeId::of::<M>() == TypeId::of::<StandardMaterial>()).then(|| {
        let variant: VariantFn<M> = Arc::new(|material: &M, alpha_mode| {
            let mut variant = material.clone();
            if let Some(standard) =
                (&mut variant as &mut dyn Any).downcast_mut::<StandardMaterial>()
            {
                standard.alpha_mode = alpha_mode;
            }
            variant
        });
        variant
    })
}

/// The material the chunks of world `C` get, and what else they get with it.
#[derive(Resource)]
pub(crate) struct WorldMaterial<C, M: Material> {
    /// The material handle. A world that doesn't init its custom material has
    /// none until `VoxelWorldMaterialHandle<M>` is added, and then follows it.
    pub handle: Option<Handle<M>>,
    /// Makes the materials of the face groups of translucent faces, or `None`
    /// when those faces draw with `handle`.
    pub make_variant: Option<VariantFn<M>>,
    /// The materials of the face groups of translucent faces, in the order of
    /// [`FaceGroup::variant_index`], with the material they were made from.
    /// They are made the first time a chunk shows translucent faces, so a
    /// world without them holds only its opaque material.
    variants: Option<(AssetId<M>, [Handle<M>; 3])>,
    /// The alpha mode cutout faces draw with, which the translucent look of
    /// the world sets.
    cutout_mode: AlphaMode,
    /// Whether the world has warned that its translucent faces draw with the
    /// opaque material, for want of `make_variant`.
    warned_of_no_variants: bool,
    /// Inserts extra components on a chunk entity alongside its `Mesh3d` and
    /// `MeshMaterial3d`. It inserts nothing unless something sets it for this
    /// world.
    pub insert_chunk_components: fn(&mut EntityCommands),
    _world: PhantomData<C>,
}

impl<C, M: Material> WorldMaterial<C, M> {
    fn new(handle: Option<Handle<M>>, make_variant: Option<VariantFn<M>>) -> Self {
        Self {
            handle,
            make_variant,
            variants: None,
            cutout_mode: AlphaMode::Mask(0.5),
            warned_of_no_variants: false,
            insert_chunk_components: |_| {},
            _world: PhantomData,
        }
    }

    /// Returns the material the faces of `group` draw with, making the
    /// variants of the opaque material if they aren't made from it yet.
    /// Returns `None` while the opaque material is still loading.
    ///
    /// Without `make_variant`, translucent faces draw with the opaque
    /// material, and the first of them logs a warning.
    pub(crate) fn of_group(
        &mut self,
        group: FaceGroup,
        materials: Option<&mut Assets<M>>,
    ) -> Option<Handle<M>> {
        let handle = self.handle.as_ref()?;
        let Some(at) = group.variant_index() else {
            return Some(handle.clone());
        };
        let Some(make_variant) = &self.make_variant else {
            if !self.warned_of_no_variants {
                self.warned_of_no_variants = true;
                warn!(
                    "The material {} of world {} has no translucent variants, so \
                     its cutout, blended and multiplied faces draw as opaque. \
                     Give `VoxelWorldPlugin::with_translucent_variants` a closure \
                     that makes the material in an alpha mode.",
                    std::any::type_name::<M>(),
                    std::any::type_name::<C>(),
                );
            }
            return Some(handle.clone());
        };
        let materials = materials?;
        if self
            .variants
            .as_ref()
            .is_none_or(|(made_from, _)| *made_from != handle.id())
        {
            let opaque = materials.get(handle)?.clone();
            let variants = variant_alpha_modes(self.cutout_mode)
                .map(|alpha_mode| materials.add(make_variant(&opaque, alpha_mode)));
            self.variants = Some((handle.id(), variants));
        }
        self.variants
            .as_ref()
            .map(|(_, variants)| variants[at].clone())
    }

    /// Makes the variants again when the opaque material they were made from
    /// changes, so that edits to it reach translucent faces too.
    ///
    /// Each variant keeps its handle, so the children that draw it need no
    /// change. In a lit world the crate also edits the opaque material as the
    /// light textures change. The variants then get the same edit twice,
    /// which costs one more preparation of their bind groups.
    ///
    /// The system runs only once the variants are made. Its first run may
    /// read edits from the frames just before, which makes the variants once
    /// more from the same opaque material and changes nothing drawn.
    fn follow_opaque_material(
        world_material: Res<Self>,
        mut changes: MessageReader<AssetEvent<M>>,
        mut materials: ResMut<Assets<M>>,
    ) where
        C: Send + Sync + 'static,
    {
        let (Some((made_from, variants)), Some(make_variant)) =
            (&world_material.variants, &world_material.make_variant)
        else {
            changes.clear();
            return;
        };
        let changed = changes
            .read()
            .filter(|change| change.is_modified(*made_from))
            .count()
            > 0;
        if !changed {
            return;
        }
        let Some(opaque) = materials.get(*made_from).cloned() else {
            return;
        };
        let alpha_modes = variant_alpha_modes(world_material.cutout_mode);
        for (variant, alpha_mode) in variants.iter().zip(alpha_modes) {
            if let Some(mut material) = materials.get_mut(variant) {
                *material = make_variant(&opaque, alpha_mode);
            }
        }
    }

    /// Returns the opaque material and each variant made from it.
    pub(crate) fn instances(&self) -> impl Iterator<Item = &Handle<M>> {
        let variants = self.variants.iter().flat_map(|(_, variants)| variants);
        self.handle.iter().chain(variants)
    }

    /// Makes a new cutout variant when the alpha mode of cutout faces
    /// changes, and gives it to every cutout child of the world.
    ///
    /// The meshes stay, so the change needs no remesh. The blended and
    /// multiplied variants stay too. A world whose variants aren't made yet
    /// makes them in the new mode when a chunk first shows translucent
    /// faces.
    ///
    /// The system sets the material of each child in place instead of
    /// through commands. A system with commands that runs before
    /// `assign_material` makes Bevy put a sync point between them, and every
    /// frame waits at that point, in every world.
    fn follow_alpha_to_coverage(
        world_materials: Res<WorldMaterials<C>>,
        mut world_material: ResMut<Self>,
        materials: Option<ResMut<Assets<M>>>,
        chunks: Query<&GroupChildren, With<Chunk<C>>>,
        mut drawn: Query<&mut MeshMaterial3d<M>>,
    ) where
        C: VoxelWorldConfig,
    {
        let mode = cutout_alpha_mode(&world_materials.look);
        if world_material.cutout_mode == mode {
            return;
        }
        let (Some(mut materials), Some(make_variant)) =
            (materials, world_material.make_variant.clone())
        else {
            world_material.cutout_mode = mode;
            return;
        };
        let Some((made_from, _)) = &world_material.variants else {
            world_material.cutout_mode = mode;
            return;
        };
        // An opaque material that isn't loaded leaves the mode to apply, so
        // the system runs again next frame.
        let Some(opaque) = materials.get(*made_from).cloned() else {
            return;
        };
        world_material.cutout_mode = mode;
        let cutout = materials.add(make_variant(&opaque, mode));
        if let (Some(at), Some((_, variants))) = (
            FaceGroup::CUTOUT.variant_index(),
            world_material.variants.as_mut(),
        ) {
            variants[at] = cutout.clone();
        }
        for children in &chunks {
            let child = children.of(FaceGroup::CUTOUT);
            if let Some(mut material) = child.and_then(|child| drawn.get_mut(child).ok())
            {
                material.0 = cutout.clone();
            }
        }
    }

    /// Takes the handle of `VoxelWorldMaterialHandle<M>`, for a world whose
    /// material is added by hand.
    fn follow_hand_added_material(
        mut world_material: ResMut<Self>,
        hand_added: Option<Res<VoxelWorldMaterialHandle<M>>>,
    ) where
        C: Send + Sync + 'static,
    {
        let Some(hand_added) = hand_added else {
            return;
        };
        if world_material.handle.as_ref() != Some(&hand_added.handle) {
            world_material.handle = Some(hand_added.handle.clone());
        }
    }
}

/// Sets up giving the chunks of world `C` material `M`.
///
/// With no `handle`, the chunks wait for a handle: with `follow_hand_added`,
/// the one `VoxelWorldMaterialHandle<M>` names, which worlds naming the same
/// handle share; without it, one the caller sets on `WorldMaterial<C, M>`.
pub(crate) fn add_material_path<C: VoxelWorldConfig, M: Material>(
    app: &mut App,
    handle: Option<Handle<M>>,
    make_variant: Option<VariantFn<M>>,
    follow_hand_added: bool,
) {
    let assign_material = Internals::<C>::assign_material::<M>;
    if handle.is_some() || !follow_hand_added {
        app.add_systems(Update, assign_material);
    } else {
        app.add_systems(
            Update,
            (
                WorldMaterial::<C, M>::follow_hand_added_material,
                assign_material,
            )
                .chain(),
        );
    }
    app.add_systems(
        Update,
        (
            // A world that has shown no translucent face has no variants to
            // follow, so the system waits for them without a task each frame.
            WorldMaterial::<C, M>::follow_opaque_material
                .run_if(resource_exists::<Assets<M>>)
                .run_if(|world_material: Res<WorldMaterial<C, M>>| {
                    world_material.variants.is_some()
                }),
            WorldMaterial::<C, M>::follow_alpha_to_coverage.run_if(
                |materials: Res<WorldMaterials<C>>,
                 world_material: Res<WorldMaterial<C, M>>| {
                    world_material.cutout_mode != cutout_alpha_mode(&materials.look)
                },
            ),
            warn_of_alpha_to_coverage_without_msaa::<C>.run_if(
                |materials: Res<WorldMaterials<C>>| materials.look.alpha_to_coverage,
            ),
        )
            .before(assign_material),
    );
    app.insert_resource(WorldMaterial::<C, M>::new(handle, make_variant));
    app.add_systems(
        Update,
        Internals::<C>::follow_blended_shadows
            .run_if(resource_changed::<WorldMaterials<C>>),
    );
    // Only a chunk with translucent faces has group children to copy its
    // tag to. The system finds the tags changed since it last ran, so the
    // frames it skips lose nothing.
    app.add_systems(
        Last,
        Internals::<C>::mirror_mesh_tags.run_if(any_with_component::<GroupChildren>),
    );
    // Before transforms propagate, so a copy made for a camera has its
    // transform and visibility in the frame it appears, and before the
    // resorts start, which read the camera of each mesh.
    app.add_systems(
        PostUpdate,
        crate::blended_order::follow_sort_cameras::<C, M>
            .run_if(crate::blended_order::sorts_blended_meshes::<C>)
            .before(TransformSystems::Propagate),
    );
}

/// Warns once when cutout faces of world `C` should draw with alpha to
/// coverage, but every camera of the world has MSAA off.
///
/// Bevy draws alpha to coverage without MSAA as a cutoff at alpha 0.5, so
/// nothing else needs doing. A world with no camera yet waits for one.
fn warn_of_alpha_to_coverage_without_msaa<C: VoxelWorldConfig>(
    cameras: Query<Option<&Msaa>, With<VoxelWorldCamera<C>>>,
    mut warned: Local<bool>,
) {
    if *warned || cameras.is_empty() {
        return;
    }
    // A camera without `Msaa` takes the default of Bevy, which has MSAA.
    if cameras.iter().any(|msaa| msaa != Some(&Msaa::Off)) {
        return;
    }
    *warned = true;
    warn!(
        "World {} draws cutout faces with alpha to coverage, which needs MSAA, \
         but every camera has `Msaa::Off`. Cutout faces draw with a cutoff at \
         alpha 0.5 instead. Give a camera MSAA, or turn off \
         `TranslucentLook::alpha_to_coverage`.",
        std::any::type_name::<C>(),
    );
}

/// Makes a variant of the default material with the alpha mode of a group.
fn default_material_variant(
    material: &DefaultVoxelMaterial,
    alpha_mode: AlphaMode,
) -> DefaultVoxelMaterial {
    let mut variant = material.clone();
    variant.base.alpha_mode = alpha_mode;
    variant.extension.cutout =
        matches!(alpha_mode, AlphaMode::Mask(_) | AlphaMode::AlphaToCoverage);
    variant
}

/// Sets up giving the chunks of world `C` the default material, wrapped in
/// the crate's light bindings if the world shows its light.
fn add_default_material_path<C: VoxelWorldConfig>(app: &mut App, config: &C) {
    let material = default_material::<C>(app, config);
    #[cfg(feature = "light_propagation")]
    if let Some(light) = config.light_propagation().filter(|light| light.shown) {
        crate::light::material::add_lit_material_path::<C, _>(
            app,
            Some(material),
            Some(Arc::new(default_material_variant)),
            config,
            &light,
        );
        add_mips::<C, crate::light::material::VoxelWorldMaterial<DefaultVoxelMaterial>>(
            app,
        );
        add_material_colors::<
            C,
            crate::light::material::VoxelWorldMaterial<DefaultVoxelMaterial>,
        >(app);
        return;
    }
    if app
        .get_added_plugins::<MaterialPlugin<DefaultVoxelMaterial>>()
        .is_empty()
    {
        app.add_plugins(MaterialPlugin::<DefaultVoxelMaterial>::default());
    }
    let handle = app
        .world_mut()
        .resource_mut::<Assets<DefaultVoxelMaterial>>()
        .add(material);
    add_material_path::<C, DefaultVoxelMaterial>(
        app,
        Some(handle),
        Some(Arc::new(default_material_variant)),
        false,
    );
    add_mips::<C, DefaultVoxelMaterial>(app);
    add_material_colors::<C, DefaultVoxelMaterial>(app);
}

/// Sets up writing the material colours of world `C`, whose default material
/// has type `M`, into its colour table whenever they change.
///
/// The colours follow the set of material looks of the world, so a change of
/// colour reaches the table in the frame the world takes the set.
fn add_material_colors<C: VoxelWorldConfig, M: VoxelTextureMaterial>(app: &mut App) {
    app.insert_resource(DrawnLooks::<C>::new(false));
    app.add_systems(
        Update,
        (
            follow_look_colors::<C>.run_if(resource_changed::<WorldMaterials<C>>),
            write_material_colors::<C, M>.run_if(resource_changed::<MaterialColors<C>>),
        )
            .chain()
            .before(Internals::<C>::assign_material::<M>),
    );
}

/// Sets up the mips of the voxel texture of world `C`, whose default
/// material has type `M`.
///
/// The mips land in the frame the texture loads, before chunks first get
/// their material, so a world with mips on never draws without them.
///
/// The system runs when the config, the look or the texture changes. The
/// look lives in `WorldMaterials<C>`, which follows a config that a system
/// changed in `Update` only in `PostUpdate`. So a change of the config alone
/// would run the system while it still reads the old look.
fn add_mips<C: VoxelWorldConfig, M: VoxelTextureMaterial>(app: &mut App) {
    app.add_systems(
        Update,
        follow_mips::<C, M>
            .run_if(
                |config: Res<C>,
                 materials: Res<WorldMaterials<C>>,
                 texture: Res<LoadingTexture<C>>| {
                    config.is_changed() || materials.is_changed() || texture.is_changed()
                },
            )
            .after(prepare_texture::<C>)
            .before(Internals::<C>::assign_material::<M>),
    );
}

/// Sets up giving the chunks of world `C` its custom material `material`.
///
/// A world that inits its custom material adds it and inserts its handle; any
/// other waits for `VoxelWorldMaterialHandle<M>` to be added by hand.
fn add_custom_material_path<C: VoxelWorldConfig, M: Material>(
    app: &mut App,
    config: &C,
    material: &M,
    make_variant: Option<VariantFn<M>>,
) {
    let handle = config.init_custom_materials().then(|| {
        let handle = app
            .world_mut()
            .resource_mut::<Assets<M>>()
            .add(material.clone());
        app.insert_resource(VoxelWorldMaterialHandle {
            handle: handle.clone(),
        });
        handle
    });
    let make_variant = make_variant.or_else(standard_material_variant);
    add_material_path::<C, M>(app, handle, make_variant, true);
    app.insert_resource(DrawnLooks::<C>::new(true));
}

/// [`add_custom_material_path`], wrapping the material in the crate's light
/// bindings if the world shows its light.
#[cfg(feature = "light_propagation")]
fn add_custom_material_path_or_lit<C: VoxelWorldConfig, M: Material>(
    app: &mut App,
    config: &C,
    material: &M,
    make_variant: Option<VariantFn<M>>,
) where
    <crate::light::material::VoxelWorldMaterial<M> as AsBindGroup>::Data:
        PartialEq + Eq + std::hash::Hash + Clone,
{
    let Some(light) = config.light_propagation().filter(|light| light.shown) else {
        add_custom_material_path(app, config, material, make_variant);
        return;
    };
    app.insert_resource(DrawnLooks::<C>::new(true));
    let base = config.init_custom_materials().then(|| material.clone());
    let handle = crate::light::material::add_lit_material_path::<C, M>(
        app,
        base,
        make_variant.or_else(standard_material_variant),
        config,
        &light,
    );
    if let Some(handle) = handle {
        app.insert_resource(VoxelWorldMaterialHandle { handle });
    }
}

/// The main plugin for the voxel world. This plugin sets up the voxel world and its dependencies.
/// The type parameter `C` is used to differentiate between different voxel worlds with different configs.
pub struct VoxelWorldPlugin<C, M = StandardMaterial>
where
    C: VoxelWorldConfig,
    M: Material,
{
    spawn_meshes: bool,
    use_custom_material: bool,
    config: C,
    material: M,
    translucent_variants: Option<VariantFn<M>>,
}

impl<C> VoxelWorldPlugin<C, StandardMaterial>
where
    C: VoxelWorldConfig,
{
    pub fn with_config(config: C) -> Self {
        Self {
            config,
            spawn_meshes: true,
            use_custom_material: false,
            material: StandardMaterial::default(),
            translucent_variants: None,
        }
    }

    pub fn minimal() -> Self {
        Self {
            spawn_meshes: false,
            use_custom_material: false,
            config: C::default(),
            material: StandardMaterial::default(),
            translucent_variants: None,
        }
    }

    /// [`minimal`](Self::minimal) with `config` in place of the default.
    #[cfg(test)]
    pub(crate) fn minimal_with_config(config: C) -> Self {
        Self {
            config,
            ..Self::minimal()
        }
    }
}

impl<C, M> VoxelWorldPlugin<C, M>
where
    C: VoxelWorldConfig,
    M: Material,
{
    /// Use this to tell `bevy_voxel_world` to use a custom material. This can be any material that
    /// implements `bevy::pbr::Material`. You can use this to create custom shaders for your voxel
    /// world. You can set this up like any other material in Bevy.
    ///
    /// `bevy_voxel_world` will add the material as an asset, so you can query for it later using
    /// `Res<Assets<MyCustomVoxelMaterialType>>`.
    pub fn with_material<CustomMaterial: Material>(
        self,
        material: CustomMaterial,
    ) -> VoxelWorldPlugin<C, CustomMaterial> {
        VoxelWorldPlugin {
            spawn_meshes: self.spawn_meshes,
            use_custom_material: true,
            config: self.config,
            material,
            translucent_variants: None,
        }
    }

    /// Gives the crate a closure that makes the custom material of the world
    /// in an alpha mode, so that translucent faces draw with your shader.
    ///
    /// The faces of cutout, blended and multiplied materials draw from meshes
    /// of their own, and each way of drawing needs a material in its own alpha
    /// mode. The closure gets the material of
    /// [`with_material`](Self::with_material) and one of these modes:
    ///
    /// - `AlphaMode::Mask(0.5)` for cutout faces, or
    ///   `AlphaMode::AlphaToCoverage` when the
    ///   [`TranslucentLook`](crate::prelude::TranslucentLook) of the world
    ///   turns on `alpha_to_coverage`;
    /// - `AlphaMode::Blend` for blended faces;
    /// - `AlphaMode::Multiply` for multiplied faces.
    ///
    /// The closure returns the material those faces draw with, usually a copy
    /// of your material whose `Material::alpha_mode` returns the mode. The
    /// crate calls it the first time a chunk shows translucent faces. It calls
    /// it again each time the material of the world changes, so the variants
    /// follow your edits, for a material added by hand through
    /// [`VoxelWorldMaterialHandle`] too. The variants take an edit one frame
    /// after the material does, since the crate learns of the edit from the
    /// asset events of that frame. A change of `alpha_to_coverage` calls it
    /// once more for cutout faces.
    ///
    /// A world whose material is `StandardMaterial` needs no closure, since
    /// the crate copies the material and sets its `alpha_mode`. Any other
    /// material without a closure draws translucent faces as opaque faces,
    /// and the world logs a warning once. A world with the default material
    /// ignores the closure. The `rendering` module says what the crate
    /// shaders do in each alpha mode, which your shader can follow.
    ///
    /// ```
    /// # use bevy::prelude::*;
    /// # use bevy::render::render_resource::AsBindGroup;
    /// # use bevy_voxel_world::prelude::*;
    /// #[derive(Asset, AsBindGroup, TypePath, Clone)]
    /// struct MyMaterial {
    ///     alpha_mode: AlphaMode,
    /// }
    ///
    /// impl Material for MyMaterial {
    ///     fn alpha_mode(&self) -> AlphaMode {
    ///         self.alpha_mode
    ///     }
    /// }
    ///
    /// let plugin = VoxelWorldPlugin::default()
    ///     .with_material(MyMaterial {
    ///         alpha_mode: AlphaMode::Opaque,
    ///     })
    ///     .with_translucent_variants(|material, alpha_mode| MyMaterial {
    ///         alpha_mode,
    ///         ..material.clone()
    ///     });
    /// ```
    pub fn with_translucent_variants(
        mut self,
        make_variant: impl Fn(&M, AlphaMode) -> M + Send + Sync + 'static,
    ) -> Self {
        self.translucent_variants = Some(Arc::new(make_variant));
        self
    }
}

impl Default for VoxelWorldPlugin<DefaultWorld, StandardMaterial> {
    fn default() -> Self {
        Self {
            spawn_meshes: true,
            use_custom_material: false,
            config: DefaultWorld,
            material: StandardMaterial::default(),
            translucent_variants: None,
        }
    }
}

#[cfg(not(feature = "light_propagation"))]
impl<C, M> Plugin for VoxelWorldPlugin<C, M>
where
    C: VoxelWorldConfig,
    M: Material,
{
    fn build(&self, app: &mut App) {
        self.build_world(app, add_custom_material_path::<C, M>);
    }
}

/// With light, a world's custom material `M` may be wrapped in the crate's
/// light bindings, and the wrapped material's bind group data must be
/// hashable like any material's. That holds when `M`'s is, and is `Copy`.
#[cfg(feature = "light_propagation")]
impl<C, M> Plugin for VoxelWorldPlugin<C, M>
where
    C: VoxelWorldConfig,
    M: Material,
    <crate::light::material::VoxelWorldMaterial<M> as AsBindGroup>::Data:
        PartialEq + Eq + std::hash::Hash + Clone,
{
    fn build(&self, app: &mut App) {
        self.build_world(app, add_custom_material_path_or_lit::<C, M>);
    }
}

impl<C, M> VoxelWorldPlugin<C, M>
where
    C: VoxelWorldConfig,
    M: Material,
{
    /// Builds the world, setting up a custom material with
    /// `add_custom_material_path` if it has one.
    fn build_world(
        &self,
        app: &mut App,
        add_custom_material_path: fn(&mut App, &C, &M, Option<VariantFn<M>>),
    ) {
        app.init_resource::<C>()
            .insert_resource(ConfigCopy(Arc::new(self.config.clone())))
            .insert_resource(WorldMaterials::new(&self.config))
            .init_resource::<UntexturedImages<C>>()
            .add_systems(
                First,
                (ConfigCopy::<C>::follow, WorldMaterials::<C>::follow)
                    .run_if(resource_changed::<C>),
            )
            // A config changed by a system in `Update` reaches `First` only
            // in the next frame. The light settings follow the config in
            // `PostUpdate` of this frame, and read the material table, so the
            // table follows it here too.
            .add_systems(
                PostUpdate,
                WorldMaterials::<C>::follow.run_if(resource_changed::<C>),
            )
            // A config inserted after the plugin replaces the one it was built
            // with, so the copy and the materials follow it before any startup
            // system runs.
            .add_systems(
                PreStartup,
                (
                    ConfigCopy::<C>::follow,
                    WorldGenerator::<C>::install,
                    WorldMaterials::<C>::follow,
                    WorldMaterials::<C>::find_oit_support,
                    Internals::<C>::setup,
                )
                    .chain(),
            )
            .insert_resource(SpawnMeshes::<C>::new(self.spawn_meshes))
            .add_systems(
                PreUpdate,
                (
                    // A set of material looks is taken before finished tasks
                    // are collected, which catches those that meshed before
                    // a material got its slot.
                    WorldMaterials::<C>::take_looks,
                    ChunkLifecycle::<C>::forget_despawned_chunks,
                    Internals::<C>::commit_voxel_edits,
                    WorldGenerator::<C>::switch
                        .run_if(|generator: Res<WorldGenerator<C>>| generator.has_next()),
                    WorldGenerator::<C>::take_invalidations,
                    // Finished tasks are published before the chunks are streamed, so
                    // spawning rays see this frame's results, and before tasks start,
                    // so a chunk whose task finished gets its follow-up task, and the
                    // task pool its next tasks, without waiting for the next frame.
                    ChunkLifecycle::<C>::collect_chunk_tasks,
                    (
                        ChunkLifecycle::<C>::flush_chunk_map_buffers,
                        ChunkLifecycle::<C>::flush_mesh_cache_buffers,
                    ),
                    Internals::<C>::stream_chunks,
                    ChunkLifecycle::<C>::apply_requests,
                    // Starting tasks needs the chunks spawned above. No other step
                    // depends on an earlier step's commands, so this is the only sync
                    // point the set needs.
                    ApplyDeferred,
                    ChunkLifecycle::<C>::start_chunk_tasks,
                    // Flushing again removes the despawned chunks from the chunk map
                    // this frame.
                    (
                        ChunkLifecycle::<C>::despawn_retired_chunks,
                        ChunkLifecycle::<C>::flush_chunk_map_buffers,
                    )
                        .chain(),
                )
                    .chain_ignore_deferred()
                    .in_set(VoxelWorldSet::<C>::default()),
            )
            .add_systems(
                PreUpdate,
                WorldGenerator::<C>::hand_over_wanted_and_reach
                    .after(ChunkLifecycle::<C>::start_chunk_tasks)
                    .in_set(VoxelWorldSet::<C>::default()),
            )
            .add_message::<ChunkWillSpawn<C>>()
            .add_message::<ChunkPublished<C>>()
            .add_message::<ChunkWillDespawn<C>>()
            .add_message::<ChunkWillRemesh<C>>()
            .add_message::<ChunkWillUpdate<C>>()
            .add_message::<EditsCommitted<C>>();

        // Each system here runs only while it has something to do, so a world
        // that never makes a sub-grid pays a run condition per system and
        // frame.
        #[cfg(feature = "sub_grids")]
        {
            use crate::sub_grid::handover::Handovers;
            use crate::sub_grid::{Stamped, SubGrids};
            let in_use = |sub_grids: Res<SubGrids<C>>| sub_grids.in_use();
            app.add_message::<crate::sub_grid::Lifted<C>>()
                .add_message::<Stamped<C>>();
            app.add_message::<crate::edits::SubGridEditsCommitted<C>>();
            app.add_systems(
                PreUpdate,
                (
                    // Before the lifecycle forgets despawned chunk entities:
                    // a sub-grid's chunks despawn with its entity, and only
                    // this system fires their `ChunkWillDespawn`, which it
                    // can't once they have left the chunk index.
                    SubGrids::<C>::forget_despawned
                        .run_if(in_use)
                        .before(ChunkLifecycle::<C>::forget_despawned_chunks)
                        .before(Internals::<C>::commit_voxel_edits),
                    // A commit spawns and retires sub-grids' chunks in place of
                    // the streaming policy.
                    SubGrids::<C>::plan_chunks
                        .run_if(in_use)
                        .after(Internals::<C>::commit_voxel_edits)
                        .before(ChunkLifecycle::<C>::apply_requests),
                    // After the handovers land and form, so a lift's
                    // `Lifted` and a stamp's `Stamped` arrive in the frame
                    // their chunks publish.
                    (
                        Handovers::<C>::write_landed.run_if(Handovers::<C>::has_landed),
                        crate::sub_grid::move_stamped_children::<C>
                            .run_if(on_message::<Stamped<C>>),
                    )
                        .chain()
                        .after(ChunkLifecycle::<C>::apply_requests),
                )
                    .in_set(VoxelWorldSet::<C>::default()),
            )
            .add_systems(
                PostUpdate,
                (
                    SubGrids::<C>::snapshot_poses
                        .run_if(in_use)
                        .after(TransformSystems::Propagate),
                    // The despawns apply within `PostUpdate`, so a sub-grid
                    // despawned in the frame its handover lands is never
                    // drawn. A system ordered after `apply_despawns` would
                    // wait for a sync point, so none is.
                    (
                        Handovers::<C>::despawn_landed
                            .run_if(Handovers::<C>::has_despawns),
                        Handovers::<C>::apply_despawns
                            .run_if(Handovers::<C>::has_despawning),
                    )
                        .chain()
                        .after(SubGrids::<C>::snapshot_poses),
                ),
            );
        }

        // Spawning of meshes is optional, mainly to simplify testing.
        // This makes voxel_world work with a MinimalPlugins setup.
        if self.spawn_meshes {
            app.init_resource::<ResortsPerFrame<C>>()
                .add_systems(
                    PostUpdate,
                    resort_blended_faces::<C>
                        .run_if(any_with_component::<crate::blended_order::Resorts<C>>)
                        .after(TransformSystems::Propagate),
                )
                .add_systems(
                    PostUpdate,
                    crate::blended_order::keep_sort_copies_to_their_cameras::<C>
                        .run_if(any_with_component::<crate::blended_order::SortCopy<C>>)
                        .after(
                            bevy::camera::visibility::VisibilitySystems::CheckVisibility,
                        ),
                )
                .add_systems(
                    Update,
                    warn_of_blended_order::<C>.run_if(blended_order_may_warn::<C>),
                );
            #[cfg(feature = "sub_grids")]
            app.add_systems(
                PostUpdate,
                crate::blended_order::requeue_moved_blended_faces::<C>
                    .run_if(|sub_grids: Res<crate::sub_grid::SubGrids<C>>| {
                        sub_grids.in_use()
                    })
                    .run_if(any_with_component::<GroupChildren>)
                    .after(TransformSystems::Propagate),
            );
            load_internal_asset!(
                app,
                VOXEL_TEXTURE_SHADER_HANDLE,
                "shaders/voxel_texture.wesl",
                Shader::from_wesl
            );
            add_shaders(&mut app.world_mut().resource_mut::<Assets<Shader>>());

            if self.use_custom_material {
                add_custom_material_path(
                    app,
                    &self.config,
                    &self.material,
                    self.translucent_variants.clone(),
                );
            } else {
                add_default_material_path(app, &self.config);
            }
        }

        #[cfg(feature = "light_propagation")]
        crate::light::build(app, &self.config);

        #[cfg(feature = "dislodged_fragments")]
        crate::dislodged_fragments::build(app, &self.config);

        #[cfg(feature = "world_file")]
        crate::world_file::build::<C>(app);

        app.insert_resource(self.config.clone());
    }
}
