//! Pixel checks of the shadows of translucent faces, rendered offscreen.
//!
//! Three slabs, one voxel thick, float above a floor of stone under a sun
//! that shines down at 45 degrees. One slab is stone, one is leaves, whose
//! texture has a square hole in the middle of each voxel, and one is glass.
//! A camera looks straight down at the floor where their shadows fall.
//!
//! It needs a GPU, so `cargo test` skips it (`test = false`) and a maintainer
//! runs it by hand on native:
//!
//! ```text
//! cargo test --release --test translucency_render
//! ```
//!
//! It checks three pictures:
//!
//! - By default, the shadow of the leaves has holes, lit as the open floor
//!   is, and the glass casts no shadow. The half of the stone slab mapped
//!   past the texture array draws white and casts a full shadow.
//! - Once the world turns `blended_shadows` on, the glass casts a full
//!   shadow, as the stone does, two frames after the change.
//! - Once the world turns `blended_shadows` off again and takes a set of
//!   materials built in code, the leaves are textured from the image of
//!   the set, whose holes still mask their shadow. The glass is an
//!   untextured red pane, which casts no shadow and shows the floor through
//!   it by the alpha of its colour.
//!
//! It exits with a failure if a check fails. With a directory as its argument,
//! it also saves each picture there.

use bevy::{
    camera::RenderTarget,
    core_pipeline::tonemapping::{DebandDither, Tonemapping},
    light::{CascadeShadowConfigBuilder, DirectionalLightShadowMap},
    pbr::{
        SpecializedMaterialPipelineCache, SpecializedPrepassMaterialPipelineCache,
        SpecializedShadowMaterialPipelineCache,
    },
    platform::collections::HashSet,
    prelude::*,
    render::{
        render_resource::{
            CachedPipelineState, PipelineCache, TextureFormat, TextureUsages,
        },
        view::screenshot::{save_to_disk, Screenshot, ScreenshotCaptured},
        Render, RenderApp, RenderSystems,
    },
    window::ExitCondition,
};
use bevy_voxel_world::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

const STONE: u8 = 0;
const LEAVES: u8 = 1;
const GLASS: u8 = 2;
/// The left half of the stone slab maps past the three layers. Its cutout
/// must draw and cast a solid shadow, even though the last layer is glass.
const DROPPED: u8 = 3;

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;

/// The height of the bottom of each slab above the floor.
const SLAB_HEIGHT: i32 = 6;
/// The corner of each slab with the least x and z, which spans 8 voxels along
/// both.
const STONE_SLAB: IVec3 = IVec3::new(-16, SLAB_HEIGHT, 0);
const LEAVES_SLAB: IVec3 = IVec3::new(0, SLAB_HEIGHT, 0);
const GLASS_SLAB: IVec3 = IVec3::new(16, SLAB_HEIGHT, 0);
/// The direction the sun shines in. At 45 degrees, the shadow of a slab falls
/// on the floor as far along z as the slab is high.
const SUN: Vec3 = Vec3::new(0.0, -1.0, 1.0);

#[derive(Resource, Clone, Default)]
struct ShadowWorld {
    blended_shadows: bool,
}

fn voxel(position: IVec3) -> WorldVoxel {
    if position.y < 0 {
        return WorldVoxel::Solid(STONE);
    }
    for (corner, material) in [
        (STONE_SLAB, STONE),
        (LEAVES_SLAB, LEAVES),
        (GLASS_SLAB, GLASS),
    ] {
        let inside = position - corner;
        if inside.y == 0 && (0..8).contains(&inside.x) && (0..8).contains(&inside.z) {
            let dropped = material == STONE && inside.x < 4;
            return WorldVoxel::Solid(if dropped { DROPPED } else { material });
        }
    }
    WorldVoxel::Air
}

impl VoxelWorldConfig for ShadowWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        3
    }

    fn generator(&self) -> impl VoxelWorldGenerator<Self::MaterialIndex> {
        generator_fn(|_key| voxel)
    }

    fn voxel_texture(&self) -> Option<(String, u32)> {
        Some(("translucency_check_texture.png".into(), 3))
    }

    fn texture_index_mapper(&self) -> TextureIndexMapperFn<Self::MaterialIndex> {
        Arc::new(|material| [material as u32; 3])
    }

    fn translucent_materials(&self) -> Vec<(u8, Translucency)> {
        vec![
            (DROPPED, Translucency::cutout()),
            (LEAVES, Translucency::cutout()),
            (GLASS, Translucency::blended()),
        ]
    }

    fn material_render_settings(&self) -> MaterialRenderSettings {
        MaterialRenderSettings {
            blended_shadows: self.blended_shadows,
            ..default()
        }
    }
}

/// What the checks have done so far.
#[derive(Resource)]
struct Plan {
    target: Handle<Image>,
    directory: Option<std::path::PathBuf>,
    frame: u32,
    /// The last frame with a chunk not yet ready or a pipeline not compiled.
    last_unready_frame: u32,
    /// The frame `blended_shadows` was turned on in, once it has been.
    turned_on_at: Option<u32>,
    /// The frame the world took its material set in, once it has.
    materials_at: Option<u32>,
    /// Pictures taken so far, and whether a picture is still on its way.
    taken: u32,
    waiting: bool,
    failed: bool,
}

fn main() -> AppExit {
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: None,
                exit_condition: ExitCondition::DontExit,
                ..default()
            })
            .disable::<bevy::winit::WinitPlugin>()
            .add(bevy::app::ScheduleRunnerPlugin::run_loop(
                std::time::Duration::from_secs_f64(1.0 / 60.0),
            )),
    )
    .insert_resource(DirectionalLightShadowMap { size: 4096 })
    .add_plugins(VoxelWorldPlugin::with_config(ShadowWorld::default()))
    .add_systems(Startup, setup)
    .add_systems(Update, run_checks);
    let renderer_ready = RendererReady::default();
    app.insert_resource(renderer_ready.clone());
    app.sub_app_mut(RenderApp)
        .insert_resource(renderer_ready)
        .add_systems(Render, follow_renderer_ready.in_set(RenderSystems::Cleanup));
    app.run()
}

fn setup(mut commands: Commands, mut images: ResMut<Assets<Image>>) {
    let mut image =
        Image::new_target_texture(WIDTH, HEIGHT, TextureFormat::Rgba8UnormSrgb, None);
    image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
    let target = images.add(image);
    commands.spawn((
        Camera3d::default(),
        RenderTarget::Image(target.clone().into()),
        Tonemapping::None,
        DebandDither::Disabled,
        Transform::from_xyz(4.0, 40.0, 10.0)
            .looking_at(Vec3::new(4.0, 0.0, 10.0), Vec3::NEG_Z),
        VoxelWorldCamera::<ShadowWorld>::default(),
    ));
    commands.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::default().looking_to(SUN, Vec3::Y),
        CascadeShadowConfigBuilder {
            num_cascades: 1,
            maximum_distance: 80.0,
            ..default()
        }
        .build(),
    ));
    commands.insert_resource(GlobalAmbientLight {
        brightness: 600.0,
        ..default()
    });
    commands.insert_resource(Plan {
        target,
        directory: std::env::args().nth(1).map(Into::into),
        frame: 0,
        last_unready_frame: 0,
        turned_on_at: None,
        materials_at: None,
        taken: 0,
        waiting: false,
        failed: false,
    });
}

/// Judges a picture of the shadows: a line to print on a pass, or why it
/// failed.
type Judge = fn(&Shadows) -> Result<String, String>;

/// Waits for the world to settle, judges the default shadows, turns
/// `blended_shadows` on, and judges the shadows two frames later. Then turns
/// it off, gives the world [`set_materials`], and judges the picture once the
/// world has settled again.
#[allow(clippy::too_many_arguments)]
fn run_checks(
    mut commands: Commands,
    mut plan: ResMut<Plan>,
    mut world: ResMut<ShadowWorld>,
    cameras: Query<(&Camera, &GlobalTransform), With<VoxelWorldCamera<ShadowWorld>>>,
    chunks: Query<&Chunk<ShadowWorld>>,
    mut voxel_world: VoxelWorld<ShadowWorld>,
    renderer_ready: Res<RendererReady>,
    mut exit: MessageWriter<AppExit>,
) {
    plan.frame += 1;
    let frame = plan.frame;
    let unready = !renderer_ready.0.load(Ordering::Relaxed)
        || chunks.is_empty()
        || chunks.iter().any(|chunk| {
            voxel_world.chunk_state(chunk.key()) != Some(ChunkStatus::Ready)
        });
    if unready {
        plan.last_unready_frame = frame;
    }
    if plan.waiting {
        return;
    }
    let due = match (plan.taken, plan.turned_on_at) {
        (0, _) => frame - plan.last_unready_frame >= 60,
        (1, None) => {
            world.blended_shadows = true;
            plan.turned_on_at = Some(frame);
            return;
        }
        (1, Some(at)) => frame == at + 2,
        (2, _) if plan.materials_at.is_none() => {
            world.blended_shadows = false;
            voxel_world.set_materials(Some(set_materials()));
            plan.materials_at = Some(frame);
            plan.last_unready_frame = frame;
            return;
        }
        (2, _) => frame - plan.last_unready_frame >= 60,
        _ => {
            if plan.failed {
                println!("Some checks FAILED");
            } else {
                println!("All checks passed");
            }
            exit.write(if plan.failed {
                AppExit::error()
            } else {
                AppExit::Success
            });
            return;
        }
    };
    if !due {
        return;
    }
    if frame > 3600 {
        println!("FAIL: the world never settled");
        exit.write(AppExit::error());
        return;
    }

    plan.waiting = true;
    let (camera, global) = cameras.single().unwrap();
    let (camera, global) = (camera.clone(), *global);
    let (name, file, judge): (_, _, Judge) = match plan.taken {
        0 => ("default shadows", "shadows_default.png", default_shadows),
        1 => ("blended shadows", "shadows_blended.png", blended_shadows),
        _ => (
            "a set of materials",
            "shadows_materials.png",
            material_shadows,
        ),
    };
    let mut screenshot = commands.spawn(Screenshot::image(plan.target.clone()));
    if let Some(directory) = &plan.directory {
        std::fs::create_dir_all(directory).unwrap();
        screenshot.observe(save_to_disk(directory.join(file)));
    }
    screenshot.observe(
        move |captured: On<ScreenshotCaptured>, mut plan: ResMut<Plan>| {
            let result = Shadows::of(&captured.image, &camera, &global)
                .and_then(|shadows| judge(&shadows));
            match result {
                Ok(note) => println!("PASS {name}: {note}"),
                Err(note) => {
                    println!("FAIL {name}: {note}");
                    plan.failed = true;
                }
            }
            plan.taken += 1;
            plan.waiting = false;
        },
    );
}

/// The brightness of the floor in a picture: in the open, and at points
/// spread over the middle of the shadow of each slab.
struct Shadows {
    open: u8,
    /// The colour of the open floor, and of the floor seen through the top
    /// of the glass.
    open_color: [u8; 3],
    through_glass: [u8; 3],
    dropped: u8,
    textured: u8,
    stone: Vec<u8>,
    leaves: Vec<u8>,
    glass: Vec<u8>,
}

impl Shadows {
    fn of(
        image: &Image,
        camera: &Camera,
        global: &GlobalTransform,
    ) -> Result<Self, String> {
        let shadow = |corner: IVec3| -> Result<Vec<u8>, String> {
            // The shadow spans z from SLAB_HEIGHT to SLAB_HEIGHT + 8. Its
            // middle keeps clear of the soft edges and of the floor the slab
            // hides from the camera.
            let mut samples = Vec::new();
            for i in 0..24 {
                for j in 0..16 {
                    let x = corner.x as f32 + 1.5 + i as f32 * 0.21;
                    let z = (SLAB_HEIGHT + 3) as f32 + j as f32 * 0.25;
                    samples.push(brightness_at(
                        image,
                        camera,
                        global,
                        Vec3::new(x, 0.0, z),
                    )?);
                }
            }
            Ok(samples)
        };
        let top = (SLAB_HEIGHT + 1) as f32;
        Ok(Self {
            open: brightness_at(image, camera, global, Vec3::new(12.0, 0.0, 20.0))?,
            open_color: color_at(image, camera, global, Vec3::new(12.0, 0.0, 20.0))?,
            through_glass: color_at(
                image,
                camera,
                global,
                Vec3::new(GLASS_SLAB.x as f32 + 4.0, top, GLASS_SLAB.z as f32 + 2.0),
            )?,
            dropped: brightness_at(image, camera, global, Vec3::new(-14., top, 2.))?,
            textured: brightness_at(image, camera, global, Vec3::new(-10., top, 2.))?,
            stone: shadow(STONE_SLAB)?,
            leaves: shadow(LEAVES_SLAB)?,
            glass: shadow(GLASS_SLAB)?,
        })
    }

    /// The brightness halfway between the shadow of the stone and the open
    /// floor.
    fn midpoint(&self) -> Result<u8, String> {
        let stone = *self.stone.iter().max().unwrap();
        if stone as u32 + 20 > self.open as u32 {
            return Err(format!(
                "the shadow of the stone ({stone}) is no darker than the open floor ({})",
                self.open
            ));
        }
        Ok(((stone as u32 + self.open as u32) / 2) as u8)
    }
}

/// Returns the share of `samples` brighter than `midpoint`.
fn lit_share(samples: &[u8], midpoint: u8) -> f32 {
    samples.iter().filter(|&&b| b > midpoint).count() as f32 / samples.len() as f32
}

/// The hole in each voxel of leaves covers a quarter of its face, so about a
/// quarter of the shadow of the leaves is lit. The glass casts no shadow.
fn default_shadows(shadows: &Shadows) -> Result<String, String> {
    // A dropped layer draws white and the neighbouring stone draws grey.
    // midpoint also checks that the whole slab casts a shadow.
    if shadows.dropped <= shadows.textured {
        return Err(format!(
            "dropped layer {}, grey stone {}",
            shadows.dropped, shadows.textured
        ));
    }
    leaves_and_glass(shadows)
}

fn leaves_and_glass(shadows: &Shadows) -> Result<String, String> {
    let midpoint = shadows.midpoint()?;
    let leaves = lit_share(&shadows.leaves, midpoint);
    let glass = lit_share(&shadows.glass, midpoint);
    let note = format!(
        "open floor {}, lit share under leaves {leaves:.2}, under glass {glass:.2}",
        shadows.open
    );
    if !(0.1..=0.45).contains(&leaves) {
        return Err(format!("the shadow of the leaves has no holes: {note}"));
    }
    if glass < 0.99 {
        return Err(format!("the glass casts a shadow: {note}"));
    }
    Ok(note)
}

/// Under `blended_shadows`, the glass shades the floor as the stone does.
fn blended_shadows(shadows: &Shadows) -> Result<String, String> {
    let midpoint = shadows.midpoint()?;
    let glass = lit_share(&shadows.glass, midpoint);
    let note = format!("lit share under glass {glass:.2}");
    if glass > 0.01 {
        return Err(format!("the glass casts no full shadow: {note}"));
    }
    Ok(note)
}

/// Returns the brightest channel at the pixel `point` projects to.
fn brightness_at(
    image: &Image,
    camera: &Camera,
    global: &GlobalTransform,
    point: Vec3,
) -> Result<u8, String> {
    let [r, g, b] = color_at(image, camera, global, point)?;
    Ok(r.max(g).max(b))
}

/// Returns the sRGB colour of the pixel `point` projects to.
fn color_at(
    image: &Image,
    camera: &Camera,
    global: &GlobalTransform,
    point: Vec3,
) -> Result<[u8; 3], String> {
    let data = image.data.as_ref().ok_or("no pixels")?;
    let at = camera
        .world_to_viewport(global, point)
        .map_err(|error| format!("{point} isn't in view: {error:?}"))?;
    let (x, y) = (at.x as usize, at.y as usize);
    if x >= WIDTH as usize || y >= HEIGHT as usize {
        return Err(format!("{point} isn't in view"));
    }
    let index = (y * WIDTH as usize + x) * 4;
    Ok([data[index], data[index + 1], data[index + 2]])
}

/// The material set of the world for the third picture, built in
/// code: grey stone, leaves whose image has a square hole in the middle, a
/// quarter of its area, and an untextured red pane of glass with a colour
/// whose alpha lets most of the floor show through.
fn set_materials() -> MaterialSet<u8> {
    let side = 16;
    let texels: Vec<u8> = (0..side * side)
        .flat_map(|at| {
            let (x, y) = (at % side, at / side);
            let hole = (4..12).contains(&x) && (4..12).contains(&y);
            if hole {
                [0, 0, 0, 0]
            } else {
                [40, 120, 30, 255]
            }
        })
        .collect();
    let mut materials = MaterialSet::new(FallbackMaterial::default());
    let leaves =
        materials.add_image(MaterialImage::from_rgba8(side, side, texels).unwrap());
    materials.insert(DROPPED, VoxelMaterial::default());
    materials.insert(
        STONE,
        VoxelMaterial {
            color: LinearRgba::gray(0.5),
            ..default()
        },
    );
    materials.insert(
        LEAVES,
        VoxelMaterial {
            texture: FaceImages::all(leaves),
            translucency: Some(Translucency::cutout()),
            ..default()
        },
    );
    materials.insert(
        GLASS,
        VoxelMaterial {
            color: LinearRgba::new(1.0, 0.0, 0.0, 0.3),
            translucency: Some(Translucency::blended()),
            ..default()
        },
    );
    materials
}

/// Under the material set, the shadow of the leaves still has the holes of
/// the image of the set, the glass casts no shadow, and the floor shows
/// through the glass, tinted red.
fn material_shadows(shadows: &Shadows) -> Result<String, String> {
    let note = leaves_and_glass(shadows)?;
    let [r, g, b] = shadows.through_glass;
    let open = shadows.open_color;
    let note = format!(
        "{note}, open floor {open:?}, floor through the glass {:?}",
        shadows.through_glass
    );
    if g < 15 || (g as u32) * 10 < (open[1] as u32) * 4 {
        return Err(format!("the floor doesn't show through the glass: {note}"));
    }
    if r < g.saturating_add(15) || r < b.saturating_add(15) {
        return Err(format!("the glass isn't red: {note}"));
    }
    Ok(note)
}

/// Whether every pipeline but those Bevy specializes for the meshes of a
/// material has compiled, shared between the main and the render world.
#[derive(Resource, Clone, Default)]
struct RendererReady(Arc<AtomicBool>);

/// Sets [`RendererReady`] in each frame.
fn follow_renderer_ready(
    ready: Res<RendererReady>,
    pipelines: Res<PipelineCache>,
    main_pass: Res<SpecializedMaterialPipelineCache>,
    prepass: Res<SpecializedPrepassMaterialPipelineCache>,
    shadows: Res<SpecializedShadowMaterialPipelineCache>,
) {
    let mut materials: HashSet<usize> = main_pass
        .values()
        .flat_map(|view| view.values().map(|id| id.id()))
        .collect();
    materials.extend(
        prepass
            .values()
            .flat_map(|view| view.values().map(|(_, id, _)| id.id())),
    );
    materials.extend(
        shadows
            .values()
            .flat_map(|view| view.values().map(|(id, _, _)| id.id())),
    );
    let compiled = pipelines.pipelines().enumerate().all(|(id, pipeline)| {
        materials.contains(&id) || matches!(pipeline.state, CachedPipelineState::Ok(_))
    });
    ready.0.store(compiled, Ordering::Relaxed);
}
