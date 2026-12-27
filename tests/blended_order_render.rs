//! Pixel checks that, under `BlendedOrder::Sorted`, each of two cameras draws
//! the blended faces of a chunk in its own order, rendered offscreen.
//!
//! A hollow box of glass sits in one chunk: its west wall red, its east wall
//! blue, and its other walls faintly white, so its blended faces face all six
//! ways and sort again as cameras move. One camera looks at it from the west
//! and one from the east. Seen in the right order, the near wall draws last,
//! so the west camera sees the box mostly red and the east camera mostly
//! blue.
//!
//! It needs a GPU, so `cargo test` skips it (`test = false`) and a maintainer
//! runs it by hand on native:
//!
//! ```text
//! cargo test --release --test blended_order_render
//! ```
//!
//! It takes the picture of each camera alone, with the other inactive, then
//! the pictures of both cameras with both active. It checks that the picture
//! of each camera with both active matches its picture alone. It exits with a
//! failure if a check fails. With a directory as its argument, it also saves
//! each picture there.

use bevy::{
    camera::RenderTarget,
    core_pipeline::tonemapping::{DebandDither, Tonemapping},
    prelude::*,
    render::{
        render_resource::{TextureFormat, TextureUsages},
        view::screenshot::{save_to_disk, Screenshot, ScreenshotCaptured},
    },
    window::ExitCondition,
};
use bevy_voxel_world::prelude::*;

const RED: u8 = 1;
const BLUE: u8 = 2;
const CLEAR: u8 = 3;

const SIDE: u32 = 256;

/// The corners of the box, which spans 9 voxels along each axis.
const LOW: i32 = 4;
const HIGH: i32 = 12;
const MIDDLE: Vec3 = Vec3::splat(8.5);
const WEST: Vec3 = Vec3::new(-14.0, 8.5, 8.5);
const EAST: Vec3 = Vec3::new(31.0, 8.5, 8.5);

#[derive(Resource, Clone, Default)]
struct BoxWorld;

fn voxel(position: IVec3) -> WorldVoxel {
    let inside = position.cmpge(IVec3::splat(LOW)) & position.cmple(IVec3::splat(HIGH));
    if !inside.all() {
        return WorldVoxel::Air;
    }
    match position {
        IVec3 { x: LOW, .. } => WorldVoxel::Solid(RED),
        IVec3 { x: HIGH, .. } => WorldVoxel::Solid(BLUE),
        _ if position.cmpeq(IVec3::splat(LOW)).any()
            || position.cmpeq(IVec3::splat(HIGH)).any() =>
        {
            WorldVoxel::Solid(CLEAR)
        }
        _ => WorldVoxel::Air,
    }
}

impl VoxelWorldConfig for BoxWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        2
    }

    fn voxel_lookup_delegate(&self) -> VoxelLookupDelegate<Self::MaterialIndex> {
        Box::new(|_, _, _| Box::new(|position, _| voxel(position)))
    }
}

/// Untextured glass: red, blue and faintly white.
fn looks() -> MaterialLooks<u8> {
    let mut looks = MaterialLooks::new(UnnamedLook::default());
    for (index, color) in [
        (RED, LinearRgba::new(1.0, 0.0, 0.0, 0.6)),
        (BLUE, LinearRgba::new(0.0, 0.0, 1.0, 0.6)),
        (CLEAR, LinearRgba::new(1.0, 1.0, 1.0, 0.1)),
    ] {
        looks.insert(
            index,
            MaterialLook {
                color,
                translucency: Some(Translucency::blended()),
                ..default()
            },
        );
    }
    looks
}

/// Which cameras are active for a picture, and the pictures taken.
#[derive(Resource)]
struct Plan {
    cameras: [Entity; 2],
    targets: [Handle<Image>; 2],
    directory: Option<std::path::PathBuf>,
    frame: u32,
    /// The last frame with a chunk not ready, or a change of cameras.
    last_unready_frame: u32,
    /// The step reached: 0 and 1 take the picture of each camera alone, 2
    /// both.
    step: usize,
    waiting: usize,
    /// The picture of each camera alone, then with both active.
    alone: [Option<Image>; 2],
    together: [Option<Image>; 2],
}

fn main() {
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
    .add_plugins(VoxelWorldPlugin::with_config(BoxWorld))
    .add_systems(Startup, setup)
    .add_systems(Update, run_checks);
    app.run();
}

fn setup(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut voxel_world: VoxelWorld<BoxWorld>,
) {
    voxel_world.set_looks(Some(looks()));
    let targets = [(); 2].map(|_| {
        let mut image =
            Image::new_target_texture(SIDE, SIDE, TextureFormat::Rgba8UnormSrgb, None);
        image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
        images.add(image)
    });
    let cameras = [WEST, EAST].map(|eye| {
        commands
            .spawn((
                Camera3d::default(),
                Camera {
                    is_active: false,
                    ..default()
                },
                Tonemapping::None,
                DebandDither::Disabled,
                Transform::from_translation(eye).looking_at(MIDDLE, Vec3::Y),
                VoxelWorldCamera::<BoxWorld>::default(),
            ))
            .id()
    });
    for (camera, target) in cameras.iter().zip(&targets) {
        commands
            .entity(*camera)
            .insert(RenderTarget::Image(target.clone().into()));
    }
    commands.insert_resource(GlobalAmbientLight {
        brightness: 2000.0,
        ..default()
    });
    commands.insert_resource(Plan {
        cameras,
        targets,
        directory: std::env::args().nth(1).map(Into::into),
        frame: 0,
        last_unready_frame: 0,
        step: 0,
        waiting: 0,
        alone: [None, None],
        together: [None, None],
    });
}

/// Turns the cameras of each step on, waits for the world to settle, and
/// takes the pictures of the step. Once all are taken, judges them and exits.
fn run_checks(
    mut commands: Commands,
    mut plan: ResMut<Plan>,
    mut cameras: Query<&mut Camera>,
    chunks: Query<&Chunk<BoxWorld>>,
    voxel_world: VoxelWorld<BoxWorld>,
    mut exit: MessageWriter<AppExit>,
) {
    plan.frame += 1;
    let frame = plan.frame;
    if frame > 3600 {
        println!("FAIL: the world never settled");
        exit.write(AppExit::error());
        return;
    }
    let active = match plan.step {
        0 => [true, false],
        1 => [false, true],
        2 => [true, true],
        _ => {
            exit.write(judge(&plan));
            return;
        }
    };
    for (camera, active) in plan.cameras.into_iter().zip(active) {
        let mut camera = cameras.get_mut(camera).unwrap();
        if camera.is_active != active {
            camera.is_active = active;
            plan.last_unready_frame = frame;
        }
    }
    let unready = chunks.is_empty()
        || chunks.iter().any(|chunk| {
            voxel_world.chunk_state(chunk.key()) != Some(ChunkStatus::Ready)
        });
    if unready {
        plan.last_unready_frame = frame;
    }
    if plan.waiting > 0 || frame - plan.last_unready_frame < 90 {
        return;
    }

    let step = plan.step;
    for (at, _) in active.iter().enumerate().filter(|(_, active)| **active) {
        plan.waiting += 1;
        let mut screenshot = commands.spawn(Screenshot::image(plan.targets[at].clone()));
        if let Some(directory) = &plan.directory {
            std::fs::create_dir_all(directory).unwrap();
            let side = ["west", "east"][at];
            let when = if step == 2 { "together" } else { "alone" };
            screenshot
                .observe(save_to_disk(directory.join(format!("{side}_{when}.png"))));
        }
        screenshot.observe(
            move |captured: On<ScreenshotCaptured>, mut plan: ResMut<Plan>| {
                let image = Some(captured.image.clone());
                if step == 2 {
                    plan.together[at] = image;
                } else {
                    plan.alone[at] = image;
                }
                plan.waiting -= 1;
                if plan.waiting == 0 {
                    plan.step += 1;
                }
            },
        );
    }
}

/// Checks that each camera sees the colour of the near wall in the middle of
/// its picture alone, and that its picture with both cameras matches it.
fn judge(plan: &Plan) -> AppExit {
    let mut failed = false;
    for (at, (side, near)) in [("west", 0), ("east", 2)].into_iter().enumerate() {
        let (Some(alone), Some(together)) = (&plan.alone[at], &plan.together[at]) else {
            println!("FAIL {side}: a picture is missing");
            failed = true;
            continue;
        };
        let middle = alone.get_color_at(SIDE / 2, SIDE / 2).unwrap().to_srgba();
        let channels = [middle.red, middle.green, middle.blue];
        let differing = differing_pixels(alone, together);
        if channels[near] <= channels[2 - near] + 0.1 {
            println!(
                "FAIL {side}: alone, the middle of the box is {channels:?}, not mostly \
                 its near wall's colour"
            );
            failed = true;
        } else if differing > 0 {
            println!(
                "FAIL {side}: {differing} pixels differ between its picture alone and \
                 with both cameras"
            );
            failed = true;
        } else {
            println!(
                "PASS {side}: the middle of the box is {channels:?} alone, and its \
                 picture with both cameras matches"
            );
        }
    }
    if failed {
        println!("Some checks FAILED");
        AppExit::error()
    } else {
        println!("All checks passed");
        AppExit::Success
    }
}

/// How many pixels of `a` and `b` differ by more than 2 in a channel.
fn differing_pixels(a: &Image, b: &Image) -> usize {
    let (Some(a), Some(b)) = (&a.data, &b.data) else {
        return usize::MAX;
    };
    a.as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0)
        .filter(|(a, b)| a.iter().zip(*b).any(|(a, b)| a.abs_diff(*b) > 2))
        .count()
}
