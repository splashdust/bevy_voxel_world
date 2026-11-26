//! The check of multiplied faces: a pane of multiplied voxels draws its tint
//! unlit, so that it multiplies what is behind it by its colour however the
//! scene is lit.
//!
//! This module renders a lit world that holds only a pane, against a grey
//! clear colour, once under the sun and ambient light of the other checks and
//! once with both at zero. A pane that drew lit would turn black in the dark
//! picture. The picture through the pane must match in both, and differ from
//! the clear colour. With `material=standard`, the pane draws with plain
//! `StandardMaterial` on the lit PBR shader of the crate, whose base colour
//! the check knows, so it also checks each channel of the picture.

use super::*;

const PANE: u8 = 1;

/// The base colour of the pane under `material=standard`.
const PANE_COLOR: Color = Color::srgb(0.95, 0.10, 0.08);

/// The clear colour behind the pane, in linear light.
const BEHIND: f32 = 0.5;

/// The half side of the square of pixels at the middle of the picture that
/// the check reads, all of them on the pane.
const PATCH: u32 = 32;

/// A pane eight voxels wide and tall, one voxel thick, at z = 0 around the
/// origin, drawn multiplied, with air everywhere else.
#[derive(Resource, Clone, Default)]
struct PaneWorld;

impl VoxelWorldConfig for PaneWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        2
    }

    fn voxel_lookup_delegate(&self) -> VoxelLookupDelegate<Self::MaterialIndex> {
        Box::new(|_, _, _| {
            Box::new(|position, _| {
                let in_pane = position.z == 0
                    && (-4..4).contains(&position.x)
                    && (-4..4).contains(&position.y);
                if in_pane {
                    WorldVoxel::Solid(PANE)
                } else {
                    WorldVoxel::Air
                }
            })
        })
    }

    fn translucent_materials(&self) -> Vec<(u8, Translucency)> {
        vec![(PANE, Translucency::multiplied())]
    }

    fn light_propagation(&self) -> Option<LightPropagation> {
        Some(LightPropagation::default())
    }
}

/// Where the check is: settling, taking the picture under light, or taking
/// the dark picture.
#[derive(Resource)]
struct PaneCheck {
    target: Handle<Image>,
    frame: u32,
    /// The last frame on which the renderer, a chunk or light was busy.
    last_busy_frame: u32,
    /// The frame the lights went out, once they have.
    dark_since: Option<u32>,
    waiting: bool,
    pictures: Vec<Image>,
}

/// Runs the check of multiplied faces, and exits with a failure if it fails.
pub(super) fn check_multiplied_part() {
    let standard = arguments()
        .iter()
        .any(|argument| argument == "material=standard");
    let mut app = App::new();
    app.insert_resource(ClearColor(Color::linear_rgb(BEHIND, BEHIND, BEHIND)))
        .add_plugins(plugins_without_window());
    if standard {
        app.add_plugins(VoxelWorldPlugin::with_config(PaneWorld).with_material(
            StandardMaterial {
                base_color: PANE_COLOR,
                ..default()
            },
        ));
    } else {
        app.add_plugins(VoxelWorldPlugin::with_config(PaneWorld));
    }
    app.add_systems(Startup, setup_pane_check)
        .add_systems(Update, run_pane_check);
    let renderer_ready = RendererReady::default();
    app.insert_resource(renderer_ready.clone());
    app.sub_app_mut(RenderApp)
        .insert_resource(renderer_ready)
        .add_systems(Render, follow_renderer_ready.in_set(RenderSystems::Cleanup));
    app.run();
}

fn setup_pane_check(mut commands: Commands, mut images: ResMut<Assets<Image>>) {
    let mut image =
        Image::new_target_texture(WIDTH, HEIGHT, TextureFormat::Rgba8UnormSrgb, None);
    image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
    let target = images.add(image);
    commands.spawn((
        Camera3d::default(),
        RenderTarget::Image(target.clone().into()),
        Tonemapping::None,
        DebandDither::Disabled,
        Transform::from_xyz(0.0, 0.0, 6.0).looking_at(Vec3::new(0.0, 0.0, 1.0), Vec3::Y),
        VoxelWorldCamera::<PaneWorld>::default(),
    ));
    add_lights(&mut commands);
    commands.insert_resource(PaneCheck {
        target,
        frame: 0,
        last_busy_frame: 0,
        dark_since: None,
        waiting: false,
        pictures: Vec::new(),
    });
}

/// Takes the picture under light once the world has settled, then puts the
/// lights out and takes the dark picture, and judges the two.
fn run_pane_check(
    mut commands: Commands,
    mut check: ResMut<PaneCheck>,
    mut suns: Query<&mut DirectionalLight>,
    mut ambient: ResMut<GlobalAmbientLight>,
    chunks: Query<&Chunk<PaneWorld>>,
    voxel_world: VoxelWorld<PaneWorld>,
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
    match check.pictures.len() {
        0 if frame - check.last_busy_frame < 60 => {
            if frame >= 3600 {
                report!("FAIL multiplied pane: the world never settled");
                exit.write(AppExit::error());
            }
            return;
        }
        1 => {
            let Some(dark_since) = check.dark_since else {
                for mut sun in &mut suns {
                    sun.illuminance = 0.0;
                }
                ambient.brightness = 0.0;
                check.dark_since = Some(frame);
                return;
            };
            if frame - dark_since < 10 {
                return;
            }
        }
        2 => {
            let result = judge_pane(&check.pictures[0], &check.pictures[1]);
            match &result {
                Ok(note) => report!("PASS multiplied pane: {note}"),
                Err(note) => report!("FAIL multiplied pane: {note}"),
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
            |captured: On<ScreenshotCaptured>, mut check: ResMut<PaneCheck>| {
                check.pictures.push(captured.image.clone());
                check.waiting = false;
            },
        );
}

/// The pixels of the square at the middle of `image`, as bytes in sRGB.
fn patch(image: &Image) -> Result<Vec<[u8; 4]>, String> {
    let data = image.data.as_ref().ok_or("no pixels")?;
    let mut pixels = Vec::new();
    for y in HEIGHT / 2 - PATCH..HEIGHT / 2 + PATCH {
        for x in WIDTH / 2 - PATCH..WIDTH / 2 + PATCH {
            let at = ((y * WIDTH + x) * 4) as usize;
            pixels.push(data[at..at + 4].try_into().unwrap());
        }
    }
    Ok(pixels)
}

/// The byte a linear channel value is stored as in an sRGB picture.
fn srgb_byte(linear: f32) -> u8 {
    let encoded = Color::linear_rgb(linear, 0.0, 0.0).to_srgba().red;
    (encoded * 255.0).round() as u8
}

/// Whether the pane looks the same in the picture under light, `lit`, and
/// in the dark picture, `dark`, and tints the grey behind it. Under
/// `material=standard`, each channel must be the grey behind it times the
/// base colour, since the pane has alpha 1.
fn judge_pane(lit: &Image, dark: &Image) -> Result<String, String> {
    let (lit, dark) = (patch(lit)?, patch(dark)?);
    let differs = |a: &[u8; 4], b: &[u8; 4]| (0..3).any(|c| a[c].abs_diff(b[c]) > 1);
    let changed = lit.iter().zip(&dark).filter(|(a, b)| differs(a, b)).count();
    if changed > 0 {
        return Err(format!(
            "{changed} of {} pixels of the pane change when the lights go out",
            lit.len()
        ));
    }
    let grey = srgb_byte(BEHIND);
    let untinted = lit
        .iter()
        .filter(|pixel| pixel[..3].iter().all(|channel| channel.abs_diff(grey) <= 1))
        .count();
    if untinted > 0 {
        return Err(format!(
            "{untinted} of {} pixels show the grey behind the pane untinted",
            lit.len()
        ));
    }
    let black = lit.iter().filter(|pixel| pixel[..3] == [0, 0, 0]).count();
    if black > 0 {
        return Err(format!("{black} of {} pixels are black", lit.len()));
    }
    let middle = lit[lit.len() / 2 + PATCH as usize];
    if arguments()
        .iter()
        .any(|argument| argument == "material=standard")
    {
        let base = PANE_COLOR.to_linear();
        let expected = [base.red, base.green, base.blue].map(|c| srgb_byte(BEHIND * c));
        let off = lit
            .iter()
            .filter(|pixel| (0..3).any(|c| pixel[c].abs_diff(expected[c]) > 2))
            .count();
        if off > 0 {
            return Err(format!(
                "{off} of {} pixels differ from {expected:?}, such as {middle:?}",
                lit.len()
            ));
        }
    }
    Ok(format!(
        "the pane draws {:?} over grey {grey} under light and in the dark",
        &middle[..3]
    ))
}
