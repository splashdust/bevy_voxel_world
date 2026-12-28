//! The check of tinted reflections: a polished floor under coloured glass
//! reflects the environment map in the colour of the glass while
//! `tinted_reflections` is on, and white while it is off.
//!
//! This module renders two lit worlds, each of a stone floor and a room
//! walled in stone under a roof of glass, as the check of sky light colour
//! does. Both cameras carry a white environment map, and the ambient light is
//! 0, so the floors show the environment map alone.
//!
//! - The polished world draws with a white, metallic and smooth
//!   `StandardMaterial` on the lit PBR shader of the crate. Its floor shows
//!   little but the reflections of the environment map.
//! - The textured world, beside it, draws with the default material of the
//!   crate. It is there so that the default chunk shader also compiles with
//!   an environment map, with and without `SKY_COLOR`. Its picture must hold
//!   no pixel of the clear colour.
//!
//! The roofs start clear, so neither world carries `SKY_COLOR`, and the
//! polished floor must be grey. Then the glass turns red. Once both worlds
//! have settled, the polished floor must be red. Then `tinted_reflections`
//! turns off, and a few frames later the polished floor must be grey again.
//! Last, it turns back on, and the floor must be red as before.

use super::*;

const STONE: u8 = 1;
const GLASS: u8 = 2;

/// The colour the glass turns, which drops no light.
const RED: Color = Color::srgb(1.0, 0.5, 0.5);

/// How far along x the textured world lies from the polished one.
const TEXTURED_OFFSET: i32 = 64;

/// A stone floor below y = 0 from x and z = -8 to 40, and a room from x and
/// z = 4 to 28, 10 voxels high, walled in stone under a roof of glass. With
/// `TEXTURED`, everything lies `TEXTURED_OFFSET` voxels further along x. The
/// glass is red once `red` is set.
#[derive(Resource, Clone)]
struct RoomWorld<const TEXTURED: bool> {
    red: bool,
    tinted: bool,
}

impl<const TEXTURED: bool> Default for RoomWorld<TEXTURED> {
    fn default() -> Self {
        Self {
            red: false,
            tinted: true,
        }
    }
}

impl<const TEXTURED: bool> RoomWorld<TEXTURED> {
    /// The middle of the floor of the room.
    fn floor() -> Vec3 {
        let x = if TEXTURED { TEXTURED_OFFSET } else { 0 };
        Vec3::new(16.0 + x as f32, 0.0, 16.0)
    }
}

impl<const TEXTURED: bool> VoxelWorldConfig for RoomWorld<TEXTURED> {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        2
    }

    fn generator(&self) -> impl VoxelWorldGenerator<Self::MaterialIndex> {
        let offset = if TEXTURED { TEXTURED_OFFSET } else { 0 };
        generator_fn(move |_key| {
            move |p: IVec3| {
                let x = p.x - offset;
                let footprint = (3..29).contains(&x) && (3..29).contains(&p.z);
                let inside = (4..28).contains(&x) && (4..28).contains(&p.z);
                let floor = (-8..40).contains(&x) && (-8..40).contains(&p.z);
                if p.y < 0 && floor {
                    WorldVoxel::Solid(STONE)
                } else if inside && p.y == 10 {
                    WorldVoxel::Solid(GLASS)
                } else if footprint && !inside && (0..=10).contains(&p.y) {
                    WorldVoxel::Solid(STONE)
                } else {
                    WorldVoxel::Air
                }
            }
        })
    }

    fn translucent_materials(&self) -> Vec<(u8, Translucency)> {
        let filter = if self.red {
            LightFilter::default().with_color(RED)
        } else {
            LightFilter::default()
        };
        vec![(GLASS, Translucency::blended().with_light_filter(filter))]
    }

    fn light_propagation(&self) -> Option<LightPropagation> {
        Some(LightPropagation {
            sky_fill: None,
            rendering: LightRenderSettings {
                tinted_reflections: self.tinted,
                ..default()
            },
            ..default()
        })
    }
}

type PolishedWorld = RoomWorld<false>;
type TexturedWorld = RoomWorld<true>;

/// The steps of the check, in order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Step {
    Clear,
    Red,
    Off,
    On,
}

impl Step {
    fn next(self) -> Option<Step> {
        match self {
            Step::Clear => Some(Step::Red),
            Step::Red => Some(Step::Off),
            Step::Off => Some(Step::On),
            Step::On => None,
        }
    }
}

/// Where the check is, and the pictures it took.
#[derive(Resource)]
struct ReflectionCheck {
    polished: Handle<Image>,
    textured: Handle<Image>,
    frame: u32,
    /// The last frame on which the renderer, a chunk or light was busy.
    last_busy_frame: u32,
    step: Step,
    /// The frame the current step began.
    step_since: u32,
    /// How many pictures of the current step are still on their way.
    waiting: u32,
    /// The pictures of the polished floor and of the textured floor, one pair
    /// for each step done.
    pictures: Vec<(Step, Option<Image>, Option<Image>)>,
}

/// Runs the check of tinted reflections, and exits with a failure if it
/// fails.
pub(super) fn check_reflections_part() {
    let mut app = App::new();
    app.insert_resource(ClearColor(Color::srgb(0.0, 0.0, 1.0)))
        .add_plugins(plugins_without_window())
        .add_plugins(
            VoxelWorldPlugin::with_config(PolishedWorld::default()).with_material(
                StandardMaterial {
                    base_color: Color::WHITE,
                    metallic: 1.0,
                    perceptual_roughness: 0.2,
                    ..default()
                },
            ),
        )
        .add_plugins(VoxelWorldPlugin::with_config(TexturedWorld::default()))
        .add_systems(Startup, setup_reflection_check)
        .add_systems(Update, run_reflection_check);
    let renderer_ready = RendererReady::default();
    app.insert_resource(renderer_ready.clone());
    app.sub_app_mut(RenderApp)
        .insert_resource(renderer_ready)
        .add_systems(Render, follow_renderer_ready.in_set(RenderSystems::Cleanup));
    app.run();
}

fn setup_reflection_check(mut commands: Commands, mut images: ResMut<Assets<Image>>) {
    let mut target = || {
        let mut image =
            Image::new_target_texture(WIDTH, HEIGHT, TextureFormat::Rgba8UnormSrgb, None);
        image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
        images.add(image)
    };
    let polished = target();
    let textured = target();
    let environment =
        EnvironmentMapLight::solid_color(&mut images, Color::WHITE).with_intensity(600.0);
    let camera = |target: &Handle<Image>, floor: Vec3| {
        (
            Camera3d::default(),
            RenderTarget::Image(target.clone().into()),
            Tonemapping::None,
            DebandDither::Disabled,
            environment.clone(),
            Transform::from_translation(floor + Vec3::new(0.0, 6.0, 0.5))
                .looking_at(floor, Vec3::Y),
        )
    };
    commands.spawn((
        camera(&polished, PolishedWorld::floor()),
        VoxelWorldCamera::<PolishedWorld>::default(),
    ));
    commands.spawn((
        camera(&textured, TexturedWorld::floor()),
        VoxelWorldCamera::<TexturedWorld>::default(),
    ));
    commands.insert_resource(GlobalAmbientLight {
        color: Color::WHITE,
        brightness: 0.0,
        affects_lightmapped_meshes: true,
    });
    commands.insert_resource(ReflectionCheck {
        polished,
        textured,
        frame: 0,
        last_busy_frame: 0,
        step: Step::Clear,
        step_since: 0,
        waiting: 0,
        pictures: Vec::new(),
    });
}

/// Whether world `C` has chunks, every one of them ready, and settled light.
fn world_busy<C: VoxelWorldConfig>(
    chunks: &Query<&Chunk<C>>,
    voxel_world: &VoxelWorld<C>,
) -> bool {
    chunks.is_empty()
        || chunks
            .iter()
            .any(|chunk| voxel_world.chunk_state(chunk.key()) != Some(ChunkStatus::Ready))
        || !voxel_world.light_is_settled()
}

/// Takes the pictures of each step once both worlds have settled, or, for a
/// change of `tinted_reflections` alone, a few frames after the change. Then
/// makes the change of the next step, and judges the pictures after the last.
#[allow(clippy::too_many_arguments)]
fn run_reflection_check(
    mut commands: Commands,
    mut check: ResMut<ReflectionCheck>,
    mut polished: ResMut<PolishedWorld>,
    mut textured: ResMut<TexturedWorld>,
    polished_chunks: Query<&Chunk<PolishedWorld>>,
    textured_chunks: Query<&Chunk<TexturedWorld>>,
    polished_world: VoxelWorld<PolishedWorld>,
    textured_world: VoxelWorld<TexturedWorld>,
    renderer_ready: Res<RendererReady>,
    mut exit: MessageWriter<AppExit>,
) {
    check.frame += 1;
    let frame = check.frame;
    let busy = !renderer_ready.0.load(Ordering::Relaxed)
        || world_busy(&polished_chunks, &polished_world)
        || world_busy(&textured_chunks, &textured_world);
    if busy {
        check.last_busy_frame = frame;
    }
    if frame >= 7200 {
        report!("FAIL tinted reflections: the worlds never settled");
        exit.write(AppExit::error());
        return;
    }
    if check.waiting > 0 {
        return;
    }
    if check
        .pictures
        .last()
        .is_some_and(|(step, ..)| *step == check.step)
    {
        // The pictures of this step are in: move on to the next.
        let Some(next) = check.step.next() else {
            let results = judge_reflections(&check);
            let failed = results.iter().any(Result::is_err);
            for result in results {
                match result {
                    Ok(note) => report!("PASS {note}"),
                    Err(note) => report!("FAIL {note}"),
                }
            }
            exit.write(if failed {
                AppExit::error()
            } else {
                AppExit::Success
            });
            return;
        };
        match next {
            Step::Red => {
                polished.red = true;
                textured.red = true;
            }
            Step::Off | Step::On => {
                polished.tinted = next == Step::On;
                textured.tinted = next == Step::On;
            }
            Step::Clear => unreachable!(),
        }
        check.step = next;
        check.step_since = frame;
        return;
    }
    let ready = match check.step {
        Step::Clear | Step::Red => {
            frame - check.last_busy_frame >= 60 && frame - check.step_since > 60
        }
        // A change of render settings relights nothing, so the world stays settled.
        Step::Off | Step::On => frame - check.step_since >= 3 && !busy,
    };
    if !ready {
        return;
    }
    let step = check.step;
    check.pictures.push((step, None, None));
    check.waiting = 2;
    for (target, is_polished) in [
        (check.polished.clone(), true),
        (check.textured.clone(), false),
    ] {
        commands.spawn(Screenshot::image(target)).observe(
            move |captured: On<ScreenshotCaptured>,
                  mut check: ResMut<ReflectionCheck>| {
                let image = Some(captured.image.clone());
                let pair = check.pictures.last_mut().unwrap();
                if is_polished {
                    pair.1 = image;
                } else {
                    pair.2 = image;
                }
                check.waiting -= 1;
            },
        );
    }
}

/// The mean of each sRGB channel over the square at the middle of `image`,
/// which sees only the floor of the room.
fn floor_color(image: Option<&Image>) -> [f32; 3] {
    let Some(data) = image.and_then(|image| image.data.as_ref()) else {
        return [0.0; 3];
    };
    let mut sum = [0.0; 3];
    let half = 48;
    for y in HEIGHT / 2 - half..HEIGHT / 2 + half {
        for x in WIDTH / 2 - half..WIDTH / 2 + half {
            let at = ((y * WIDTH + x) * 4) as usize;
            for c in 0..3 {
                sum[c] += data[at + c] as f32;
            }
        }
    }
    sum.map(|total| total / (4 * half * half) as f32)
}

/// How many pixels of `image` hold the blue clear colour.
fn clear_pixels(image: Option<&Image>) -> usize {
    image
        .and_then(|image| image.data.as_ref())
        .map_or(usize::MAX, |data| {
            data.as_chunks::<4>()
                .0
                .iter()
                .filter(|pixel| pixel[0] < 8 && pixel[1] < 8 && pixel[2] > 247)
                .count()
        })
}

/// Whether `color` reads red: red well above green and blue, and bright.
fn is_red(color: [f32; 3]) -> bool {
    color[0] > 20.0 && color[0] > 1.5 * color[1] && color[0] > 1.5 * color[2]
}

/// Whether `color` reads grey or near it: green and blue within a tenth of
/// red, and bright. The diffuse part of the environment map still takes the
/// colour of the glass, so a floor under red glass with white reflections
/// reads a little red.
fn is_grey(color: [f32; 3]) -> bool {
    color[0] > 20.0 && color[1] >= 0.9 * color[0] && color[2] >= 0.9 * color[0]
}

/// A test of the colour of a floor.
type ColorTest = fn([f32; 3]) -> bool;

/// Judges the pictures of `check`, a result for each check.
fn judge_reflections(check: &ReflectionCheck) -> Vec<Result<String, String>> {
    let mut results = Vec::new();
    let picture = |step: Step| {
        check
            .pictures
            .iter()
            .find(|(at, ..)| *at == step)
            .map(|(_, polished, textured)| (polished.as_ref(), textured.as_ref()))
            .unwrap_or((None, None))
    };
    let expected: [(Step, &str, ColorTest); 4] = [
        (
            Step::Clear,
            "a polished floor under a clear roof reflects grey",
            is_grey,
        ),
        (
            Step::Red,
            "a polished floor under a red roof reflects red",
            is_red,
        ),
        (
            Step::Off,
            "with tinted reflections off, the floor under the red roof reflects grey",
            is_grey,
        ),
        (
            Step::On,
            "with tinted reflections on again, the floor reflects red",
            is_red,
        ),
    ];
    for (step, name, holds) in expected {
        let (polished, textured) = picture(step);
        let color = floor_color(polished);
        results.push(if holds(color) {
            Ok(format!("{name}: {color:?}"))
        } else {
            Err(format!("{name}: it reads {color:?}"))
        });
        let name = format!("the textured floor draws at step {step:?}");
        results.push(match clear_pixels(textured) {
            0 => Ok(name),
            count => Err(format!("{name}: {count} pixels of the clear colour")),
        });
    }
    results
}
