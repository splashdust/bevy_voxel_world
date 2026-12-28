//! The check of order-independent transparency: a world set to
//! `BlendedOrder::OrderIndependent` draws its blended faces through the
//! OIT of Bevy as a sorted world draws them.
//!
//! This module renders a lit world that holds a tank of red glass filled with
//! blue water, seen from outside, against a grey clear colour. It takes one
//! picture under `BlendedOrder::Sorted`. Then it gives the camera
//! `OrderIndependentTransparencySettings`, sets the world to
//! `BlendedOrder::OrderIndependent`, and takes a second picture once the
//! chunks have meshed again. The two must match on nearly every pixel, and
//! the tank must show. The second picture draws through `oit_draw` in the
//! fragment shader of the crate, so the check fails if that shader doesn't
//! compile. With `material=standard`, it runs on the lit PBR shader of the
//! crate, with panes at half alpha, so the water shows through the glass.
//!
//! It runs on native only, as WebGL2 has no OIT.

use bevy::core_pipeline::oit::OrderIndependentTransparencySettings;

use super::*;

const GLASS: u8 = 1;
const WATER: u8 = 2;

/// The clear colour behind the tank, in linear light.
const BEHIND: f32 = 0.5;

/// The most pixels, as a share of the picture, that may differ between the
/// two pictures, for the fragments that the two orders blend differently
/// where faces meet at an edge.
const DIFFERING: f32 = 0.01;

/// A tank of glass, walls from -4 to 4 along each axis, filled with water,
/// with air everywhere else.
#[derive(Resource, Clone, Default)]
struct TankWorld {
    order: BlendedOrder,
}

impl VoxelWorldConfig for TankWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        2
    }

    fn generator(&self) -> impl VoxelWorldGenerator<Self::MaterialIndex> {
        generator_fn(|_key| {
            |position: IVec3| {
                let inside = position.abs().cmple(IVec3::splat(4)).all();
                let wall = position.abs().cmpeq(IVec3::splat(4)).any();
                match (inside, wall) {
                    (true, true) => WorldVoxel::Solid(GLASS),
                    (true, false) => WorldVoxel::Solid(WATER),
                    _ => WorldVoxel::Air,
                }
            }
        })
    }

    fn translucent_materials(&self) -> Vec<(u8, Translucency)> {
        vec![
            (GLASS, Translucency::blended()),
            (WATER, Translucency::blended()),
        ]
    }

    fn material_render_settings(&self) -> MaterialRenderSettings {
        MaterialRenderSettings {
            blended_order: self.order,
            ..default()
        }
    }

    fn light_propagation(&self) -> Option<LightPropagation> {
        Some(LightPropagation::default())
    }
}

/// Where the check is: settling, taking the sorted picture, or taking the
/// picture under OIT.
#[derive(Resource)]
struct TankCheck {
    target: Handle<Image>,
    camera: Entity,
    frame: u32,
    /// The last frame on which the renderer, a chunk or light was busy.
    last_busy_frame: u32,
    /// The frame the world switched to OIT, once it has.
    oit_since: Option<u32>,
    waiting: bool,
    pictures: Vec<Image>,
}

/// Runs the check of order-independent transparency, and exits with a
/// failure if it fails.
pub(super) fn check_oit_part() {
    let standard = arguments()
        .iter()
        .any(|argument| argument == "material=standard");
    let world = TankWorld::default();
    let mut app = App::new();
    app.insert_resource(ClearColor(Color::linear_rgb(BEHIND, BEHIND, BEHIND)))
        .add_plugins(plugins_without_window());
    if standard {
        app.add_plugins(VoxelWorldPlugin::with_config(world).with_material(
            StandardMaterial {
                base_color: Color::srgba(0.9, 0.2, 0.2, 0.5),
                ..default()
            },
        ));
    } else {
        app.add_plugins(VoxelWorldPlugin::with_config(world));
    }
    app.add_systems(Startup, setup_tank_check)
        .add_systems(Update, run_tank_check);
    let renderer_ready = RendererReady::default();
    app.insert_resource(renderer_ready.clone());
    app.sub_app_mut(RenderApp)
        .insert_resource(renderer_ready)
        .add_systems(Render, follow_renderer_ready.in_set(RenderSystems::Cleanup));
    app.run();
}

fn setup_tank_check(mut commands: Commands, mut images: ResMut<Assets<Image>>) {
    let mut image =
        Image::new_target_texture(WIDTH, HEIGHT, TextureFormat::Rgba8UnormSrgb, None);
    image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
    let target = images.add(image);
    // OIT needs MSAA off, and both pictures take the same anti-aliasing.
    let camera = commands
        .spawn((
            Camera3d::default(),
            RenderTarget::Image(target.clone().into()),
            Msaa::Off,
            Tonemapping::None,
            DebandDither::Disabled,
            Transform::from_xyz(9.0, 7.0, 13.0).looking_at(Vec3::ZERO, Vec3::Y),
            VoxelWorldCamera::<TankWorld>::default(),
        ))
        .id();
    // The sun of the other checks lights faces past 1.0, which an LDR
    // picture clamps before blending in the sorted picture, and after
    // blending under OIT. So only ambient light lights the tank.
    commands.insert_resource(GlobalAmbientLight {
        color: Color::srgb(0.98, 0.95, 0.82),
        brightness: 600.0,
        affects_lightmapped_meshes: true,
    });
    commands.insert_resource(TankCheck {
        target,
        camera,
        frame: 0,
        last_busy_frame: 0,
        oit_since: None,
        waiting: false,
        pictures: Vec::new(),
    });
}

/// Takes the sorted picture once the world has settled, then switches the
/// camera and the world to OIT, takes the second picture once the world has
/// settled again, and judges the two.
#[allow(clippy::too_many_arguments)]
fn run_tank_check(
    mut commands: Commands,
    mut check: ResMut<TankCheck>,
    mut config: ResMut<TankWorld>,
    mut cameras: Query<&mut Camera3d>,
    chunks: Query<&Chunk<TankWorld>>,
    voxel_world: VoxelWorld<TankWorld>,
    renderer_ready: Res<RendererReady>,
    mut exit: MessageWriter<AppExit>,
) {
    check.frame += 1;
    let frame = check.frame;
    let busy = !renderer_ready.0.load(Ordering::Relaxed)
        || chunks.is_empty()
        || chunks.iter().any(|chunk| {
            voxel_world.chunk_state(chunk.key()) != Some(ChunkStatus::Ready)
        })
        || !voxel_world.light_is_settled();
    if busy {
        check.last_busy_frame = frame;
    }
    if check.waiting {
        return;
    }
    if frame >= 3600 {
        report!("FAIL order-independent tank: the world never settled");
        exit.write(AppExit::error());
        return;
    }
    match check.pictures.len() {
        0 if frame - check.last_busy_frame < 60 => return,
        1 => {
            let Some(oit_since) = check.oit_since else {
                // Bevy sets the depth texture of an OIT camera up when its
                // `Camera3d` changes.
                commands
                    .entity(check.camera)
                    .insert(OrderIndependentTransparencySettings::default());
                if let Ok(mut camera) = cameras.get_mut(check.camera) {
                    camera.set_changed();
                }
                config.order = BlendedOrder::OrderIndependent;
                check.oit_since = Some(frame);
                check.last_busy_frame = frame;
                return;
            };
            if frame - oit_since < 30 || frame - check.last_busy_frame < 60 {
                return;
            }
        }
        2 => {
            let result = judge_tank(&check.pictures[0], &check.pictures[1]);
            match &result {
                Ok(note) => report!("PASS order-independent tank: {note}"),
                Err(note) => report!("FAIL order-independent tank: {note}"),
            }
            exit.write(if result.is_ok() {
                AppExit::Success
            } else {
                AppExit::error()
            });
            return;
        }
        _ => {}
    }
    check.waiting = true;
    commands
        .spawn(Screenshot::image(check.target.clone()))
        .observe(
            |captured: On<ScreenshotCaptured>, mut check: ResMut<TankCheck>| {
                check.pictures.push(captured.image.clone());
                check.waiting = false;
            },
        );
}

/// Whether the picture under OIT, `oit`, matches the sorted picture,
/// `sorted`, on all but [`DIFFERING`] of its pixels, and the tank shows in
/// both.
fn judge_tank(sorted: &Image, oit: &Image) -> Result<String, String> {
    let sorted = sorted.data.as_ref().ok_or("no pixels")?;
    let oit = oit.data.as_ref().ok_or("no pixels")?;
    let pixels = |data: &[u8]| -> Vec<[u8; 4]> { data.as_chunks::<4>().0.to_vec() };
    let (sorted, oit) = (pixels(sorted), pixels(oit));
    let grey = {
        let encoded = Color::linear_rgb(BEHIND, 0.0, 0.0).to_srgba().red;
        (encoded * 255.0).round() as u8
    };
    let tank = sorted
        .iter()
        .filter(|pixel| pixel[..3].iter().any(|channel| channel.abs_diff(grey) > 2))
        .count();
    if tank < sorted.len() / 20 {
        return Err(format!(
            "the tank covers only {tank} of {} pixels",
            sorted.len()
        ));
    }
    let differing = sorted
        .iter()
        .zip(&oit)
        .filter(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) > 3))
        .count();
    let share = differing as f32 / sorted.len() as f32;
    if share > DIFFERING {
        return Err(format!(
            "{differing} of {} pixels differ between the sorted picture and OIT",
            sorted.len()
        ));
    }
    Ok(format!(
        "{differing} of {} pixels differ, the tank covering {tank}",
        sorted.len()
    ))
}
