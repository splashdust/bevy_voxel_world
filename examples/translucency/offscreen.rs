//! The shots and audit modes
//!
//! This module renders the example offscreen, to check that every place
//! shows what the panel says it does.
//!
//! Both modes take a picture from each place with every setting at its
//! default, once the world has settled: every chunk is Ready, light has
//! settled in a lit world, and every pipeline has compiled but those Bevy
//! specializes for the material of a mesh. A lit build also
//! takes one of the west front at night. The shots mode saves them and stops.
//!
//! The audit mode then changes each setting to each of its other options,
//! one at a time, for each material where the setting means something. It
//! takes a picture from the place the panel names for that setting, and
//! prints what share of its pixels differs from the default picture of that
//! place. A pixel differs when one of its components moves by
//! [`PIXEL_SHOWS`] or more. At the end, it lists each change that alters
//! less than [`SHOWS`] of the picture. Such a setting needs a change to the
//! world or to its place.

use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

use bevy::{
    camera::RenderTarget,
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

use crate::{
    add_world, camera_transform,
    scene::Place,
    settings::{Glass, Settings, Tab, SETTINGS},
    TranslucencyWorld,
};

/// The share of a picture a change must alter to count as showing there.
const SHOWS: f32 = 0.01;

/// How far one component of a pixel, out of 255, must move for the pixel to
/// count as changed.
const PIXEL_SHOWS: u8 = 8;

/// Frames the world must stay settled before a picture is taken.
const QUIET_FRAMES: u32 = 30;

/// The size of the pictures.
const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Shots,
    Audit,
}

/// A picture to take: the settings to take it under, and the place to take
/// it from.
struct Step {
    settings: Settings,
    place: Place,
    /// The name of its file, without the extension.
    name: String,
    /// What it changes, and the index of the step whose picture it is
    /// compared with, or `None` for a default picture.
    change: Option<(String, usize)>,
}

#[derive(Resource)]
struct Plan {
    steps: Vec<Step>,
    step: usize,
    camera: Entity,
    target: Handle<Image>,
    directory: Option<PathBuf>,
    frame: u32,
    last_busy: u32,
    /// Whether a picture is on its way.
    waiting: bool,
    /// The pixels of each picture, by step, kept for the default pictures
    /// only.
    pixels: Vec<Option<Vec<u8>>>,
    /// The changes that barely show at their place, and the share they
    /// alter.
    unseen: Vec<(String, f32)>,
}

pub fn run(mode: Mode) {
    let directory = std::env::args().nth(2).map(PathBuf::from);
    if mode == Mode::Shots && directory.is_none() {
        println!("shots needs a directory to save the pictures in");
        return;
    }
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
    );
    add_world(&mut app);
    let steps = steps(mode);
    app.insert_resource(Plan {
        pixels: vec![None; steps.len()],
        steps,
        step: 0,
        camera: Entity::PLACEHOLDER,
        target: Handle::default(),
        directory,
        frame: 0,
        last_busy: 0,
        waiting: false,
        unseen: Vec::new(),
    })
    .add_systems(Startup, setup)
    .add_systems(Update, take_pictures);
    let renderer_ready = RendererReady::default();
    app.insert_resource(renderer_ready.clone());
    app.sub_app_mut(RenderApp)
        .insert_resource(renderer_ready)
        .add_systems(Render, follow_renderer_ready.in_set(RenderSystems::Cleanup));
    app.run();
}

/// A name for a file: lower case, with dashes for spaces.
fn slug(text: &str) -> String {
    text.to_lowercase().replace([' ', '.'], "-")
}

/// The default picture of each place, then, for the audit, each option of
/// each setting that isn't its default, for each material it means
/// something for.
fn steps(mode: Mode) -> Vec<Step> {
    let mut steps: Vec<Step> = Place::ALL
        .into_iter()
        .map(|place| Step {
            settings: Settings::default(),
            place,
            name: format!("{}-{}", place.key(), slug(place.name())),
            change: None,
        })
        .collect();
    // The west front at night, where the windows glow outwards.
    if Tab::ALL.contains(&Tab::Light) {
        let mut settings = Settings::default();
        settings.light.night = true;
        steps.push(Step {
            settings,
            place: Place::WestFront,
            name: format!(
                "{}-{}-night",
                Place::WestFront.key(),
                slug(Place::WestFront.name())
            ),
            change: None,
        });
    }
    if mode == Mode::Shots {
        return steps;
    }
    let base_of = |place: Place| Place::ALL.iter().position(|of| *of == place).unwrap();
    // Only the settings of the tabs this build shows.
    for setting in SETTINGS
        .iter()
        .filter(|setting| Tab::ALL.contains(&setting.tab))
    {
        // A setting of the world is the same for every material, so it runs
        // once.
        let glasses: &[Glass] = if setting.of_material() {
            &Glass::ALL
        } else {
            &[Glass::Leaves]
        };
        for &glass in glasses {
            let defaults = Settings::default();
            if !setting.shown(&defaults, glass) {
                continue;
            }
            for option in 0..setting.options.len() {
                if option == setting.get(&defaults, glass) {
                    continue;
                }
                let mut settings = defaults.clone();
                setting.set(&mut settings, glass, option);
                let place = setting.place_for(glass);
                let what = if setting.of_material() {
                    format!(
                        "{} of {} = {}",
                        setting.label,
                        glass.label().to_lowercase(),
                        setting.options[option]
                    )
                } else {
                    format!("{} = {}", setting.label, setting.options[option])
                };
                steps.push(Step {
                    settings,
                    place,
                    name: format!("audit-{}", slug(&what.replace(" = ", "-"))),
                    change: Some((what, base_of(place))),
                });
            }
        }
    }
    steps
}

/// Spawns the camera that takes the pictures, at the place of the first.
fn setup(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut plan: ResMut<Plan>,
) {
    let mut image =
        Image::new_target_texture(WIDTH, HEIGHT, TextureFormat::Rgba8UnormSrgb, None);
    image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
    plan.target = images.add(image);
    plan.camera = commands
        .spawn((
            Camera3d::default(),
            RenderTarget::Image(plan.target.clone().into()),
            camera_transform(plan.steps[0].place),
            VoxelWorldCamera::<TranslucencyWorld>::default(),
        ))
        .id();
}

/// Whether the world is still busy: a chunk isn't Ready, or light hasn't
/// settled.
fn busy(
    voxel_world: &VoxelWorld<TranslucencyWorld>,
    chunks: &Query<&Chunk<TranslucencyWorld>>,
) -> bool {
    #[cfg(feature = "light_propagation")]
    if !voxel_world.light_is_settled() {
        return true;
    }
    chunks.is_empty()
        || chunks
            .iter()
            .any(|chunk| voxel_world.chunk_state(chunk.key()) != Some(ChunkStatus::Ready))
}

/// Waits for the world to settle under each step, takes its picture, and
/// compares it with the default picture of its place.
#[allow(clippy::too_many_arguments)]
fn take_pictures(
    mut commands: Commands,
    mut plan: ResMut<Plan>,
    mut world: ResMut<TranslucencyWorld>,
    mut transforms: Query<&mut Transform>,
    chunks: Query<&Chunk<TranslucencyWorld>>,
    voxel_world: VoxelWorld<TranslucencyWorld>,
    renderer_ready: Res<RendererReady>,
    mut exit: MessageWriter<AppExit>,
) {
    plan.frame += 1;
    let frame = plan.frame;
    if !renderer_ready.0.load(Ordering::Relaxed) || busy(&voxel_world, &chunks) {
        plan.last_busy = frame;
    }
    if plan.waiting || frame - plan.last_busy < QUIET_FRAMES {
        return;
    }
    if plan.step == plan.steps.len() {
        if !plan.unseen.is_empty() {
            println!("audit: these barely show at their place:");
            for (what, share) in &plan.unseen {
                println!("  {what} ({:.1}%)", share * 100.0);
            }
        } else if plan.steps.iter().any(|step| step.change.is_some()) {
            println!("audit: every change shows at its place");
        }
        exit.write(AppExit::Success);
        return;
    }
    let step = &plan.steps[plan.step];
    // Settle the world under the settings and at the place of the step
    // first.
    if world.settings != step.settings {
        world.settings = step.settings.clone();
        plan.last_busy = frame;
        return;
    }
    let wanted = camera_transform(step.place);
    if let Ok(mut transform) = transforms.get_mut(plan.camera) {
        if *transform != wanted {
            *transform = wanted;
            plan.last_busy = frame;
            return;
        }
    }
    let name = step.name.clone();
    plan.waiting = true;
    let mut screenshot = commands.spawn(Screenshot::image(plan.target.clone()));
    if let Some(directory) = &plan.directory {
        std::fs::create_dir_all(directory).expect("the picture directory can be made");
        screenshot.observe(save_to_disk(directory.join(format!("{name}.png"))));
    }
    screenshot.observe(|captured: On<ScreenshotCaptured>, mut plan: ResMut<Plan>| {
        let index = plan.step;
        let pixels = captured.image.data.clone().unwrap_or_default();
        match plan.steps[index].change.clone() {
            None => {
                println!("shot: {}", plan.steps[index].name);
                plan.pixels[index] = Some(pixels);
            }
            Some((what, base)) => {
                let share = plan.pixels[base]
                    .as_ref()
                    .map_or(0.0, |base| changed_share(base, &pixels));
                let place = plan.steps[index].place;
                println!(
                    "audit: {what}: {:.1}% of {} changes",
                    share * 100.0,
                    place.name()
                );
                if share < SHOWS {
                    plan.unseen
                        .push((format!("{what} at {}", place.name()), share));
                }
            }
        }
        plan.step += 1;
        plan.waiting = false;
    });
}

/// The share of pixels that differ between two pictures of the same size.
fn changed_share(a: &[u8], b: &[u8]) -> f32 {
    let pixels = a.len().min(b.len()) / 4;
    let changed = a
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0)
        .filter(|(a, b)| {
            a.iter()
                .zip(b.iter())
                .take(3)
                .any(|(a, b)| a.abs_diff(*b) >= PIXEL_SHOWS)
        })
        .count();
    changed as f32 / pixels.max(1) as f32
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
