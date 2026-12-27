//! The checks of light from a set of material looks: the emission of a lamp
//! and the light filter of a pane come from the set of the world, and follow
//! a new set while the world runs.
//!
//! This module renders a lit world with sky light off: a sealed room of
//! stone, split by a wall of glass, with a lamp on the floor on one side of
//! the wall. The camera looks down at the floor on the other side, so every
//! bit of light it sees passed the glass. Every material draws in its colour
//! alone, with no image, through the default material of the crate: the
//! floor is grey, and the glass nearly clear. The world takes three sets in
//! turn, each once it has settled under the last:
//!
//! - a white lamp behind clear glass, which lights the floor grey;
//! - the same lamp behind glass with a red light filter, which lights it red;
//! - a green lamp behind clear glass, which lights it green.

use super::*;

const STONE: u8 = 1;
const GLASS: u8 = 2;
const LAMP: u8 = 3;

/// The floor of the room is y = 0, its roof y = 10, and its walls from x and
/// z = 4 to 28. The glass wall stands at x = 16.
const LAMP_AT: IVec3 = IVec3::new(13, 1, 16);

/// Stone below y = 1 and around the room, glass at x = 16 inside it, and the
/// lamp on the floor.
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
            Box::new(|p, _| {
                let inside = (4..28).contains(&p.x)
                    && (4..28).contains(&p.z)
                    && (1..10).contains(&p.y);
                if p == LAMP_AT {
                    WorldVoxel::Solid(LAMP)
                } else if inside && p.x == 16 {
                    WorldVoxel::Solid(GLASS)
                } else if inside {
                    WorldVoxel::Air
                } else if (-4..14).contains(&p.y)
                    && (0..32).contains(&p.x)
                    && (0..32).contains(&p.z)
                {
                    WorldVoxel::Solid(STONE)
                } else {
                    WorldVoxel::Air
                }
            })
        })
    }

    fn light_propagation(&self) -> Option<LightPropagation> {
        Some(LightPropagation {
            sky: Sky::Off,
            sky_fill: None,
            ..default()
        })
    }
}

/// The set of looks of the world at step `step`: 0 a white lamp behind clear
/// glass, 1 behind red glass, 2 a green lamp behind clear glass.
fn looks_at(step: usize) -> MaterialLooks<u8> {
    let mut looks = MaterialLooks::new(UnnamedLook::default());
    looks.insert(
        STONE,
        MaterialLook {
            color: LinearRgba::gray(0.6),
            ..default()
        },
    );
    let filter = match step {
        1 => LightFilter::default().with_color(Color::srgb(1.0, 0.3, 0.3)),
        _ => LightFilter::default(),
    };
    looks.insert(
        GLASS,
        MaterialLook {
            color: LinearRgba::new(1.0, 1.0, 1.0, 0.1),
            translucency: Some(Translucency::blended().with_light_filter(filter)),
            ..default()
        },
    );
    looks.insert(
        LAMP,
        MaterialLook {
            emission: 15.0,
            light_color: match step {
                2 => LinearRgba::GREEN,
                _ => LinearRgba::WHITE,
            },
            ..default()
        },
    );
    looks
}

/// Where the check is, and the pictures it took.
#[derive(Resource)]
struct PaneCheck {
    target: Handle<Image>,
    frame: u32,
    /// The last frame on which the renderer, a chunk or light was busy.
    last_busy_frame: u32,
    /// The set the world was last given.
    step: usize,
    waiting: bool,
    /// The picture of each step, once taken.
    pictures: Vec<Image>,
}

/// Runs the checks of light from a set of material looks, and exits with a
/// failure if one fails.
pub(super) fn check_looks_part() {
    let mut app = App::new();
    app.add_plugins(plugins_without_window())
        .add_plugins(VoxelWorldPlugin::with_config(PaneWorld))
        .add_systems(Startup, setup_pane_check)
        .add_systems(Update, run_pane_check);
    let renderer_ready = RendererReady::default();
    app.insert_resource(renderer_ready.clone());
    app.sub_app_mut(RenderApp)
        .insert_resource(renderer_ready)
        .add_systems(Render, follow_renderer_ready.in_set(RenderSystems::Cleanup));
    app.run();
}

fn setup_pane_check(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut voxel_world: VoxelWorld<PaneWorld>,
) {
    let mut image =
        Image::new_target_texture(WIDTH, HEIGHT, TextureFormat::Rgba8UnormSrgb, None);
    image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
    let target = images.add(image);
    commands.spawn((
        Camera3d::default(),
        RenderTarget::Image(target.clone().into()),
        Tonemapping::None,
        DebandDither::Disabled,
        Transform::from_xyz(20.0, 7.0, 16.5)
            .looking_at(Vec3::new(20.0, 1.0, 16.5), Vec3::Z),
        VoxelWorldCamera::<PaneWorld>::default(),
    ));
    commands.insert_resource(GlobalAmbientLight {
        color: Color::WHITE,
        brightness: 0.0,
        affects_lightmapped_meshes: true,
    });
    voxel_world.set_looks(Some(looks_at(0)));
    commands.insert_resource(PaneCheck {
        target,
        frame: 0,
        last_busy_frame: 0,
        step: 0,
        waiting: false,
        pictures: Vec::new(),
    });
}

/// Takes a picture of each step once the world has settled under its set,
/// then gives the world the next set. Judges the pictures after the last.
fn run_pane_check(
    mut commands: Commands,
    mut check: ResMut<PaneCheck>,
    chunks: Query<&Chunk<PaneWorld>>,
    mut voxel_world: VoxelWorld<PaneWorld>,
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
    if frame >= 7200 {
        report!("FAIL light from a set of looks: the world never settled");
        exit.write(AppExit::error());
        return;
    }
    if check.waiting {
        return;
    }
    if check.pictures.len() == 3 {
        let results = judge_panes(&check.pictures);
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
    }
    if check.pictures.len() > check.step {
        check.step += 1;
        voxel_world.set_looks(Some(looks_at(check.step)));
        check.last_busy_frame = frame;
        return;
    }
    if frame - check.last_busy_frame < 60 {
        return;
    }
    check.waiting = true;
    commands
        .spawn(Screenshot::image(check.target.clone()))
        .observe(
            move |captured: On<ScreenshotCaptured>, mut check: ResMut<PaneCheck>| {
                check.pictures.push(captured.image.clone());
                check.waiting = false;
            },
        );
}

/// The mean of each sRGB channel over the square at the middle of `image`,
/// which sees only the floor past the glass.
fn floor_color(image: &Image) -> [f32; 3] {
    let Some(data) = image.data.as_ref() else {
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

/// Judges the picture of each step, a result for each.
fn judge_panes(pictures: &[Image]) -> Vec<Result<String, String>> {
    let [white, red, green] = [0, 1, 2].map(|at| floor_color(&pictures[at]));
    let spread = |c: [f32; 3]| {
        c.iter().fold(0.0f32, |most, v| most.max(*v))
            - c.iter().fold(255.0f32, |least, v| least.min(*v))
    };
    let check = |name: &str, passed: bool, color: [f32; 3]| {
        if passed {
            Ok(format!("{name}: {color:?}"))
        } else {
            Err(format!("{name}: it reads {color:?}"))
        }
    };
    vec![
        check(
            "a white lamp from a set lights the floor past clear glass grey",
            spread(white) <= 4.0 && white[0] > 20.0,
            white,
        ),
        check(
            "a red light filter from a new set colours the floor red",
            red[0] > 1.5 * red[1] && red[0] > 1.5 * red[2] && red[0] > 20.0,
            red,
        ),
        check(
            "a green lamp from a new set lights the floor green",
            green[1] > 1.5 * green[0] && green[1] > 1.5 * green[2] && green[1] > 20.0,
            green,
        ),
    ]
}
