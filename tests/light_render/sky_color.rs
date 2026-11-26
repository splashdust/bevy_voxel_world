//! The checks of sky light colour: the floor of a room under a glass roof
//! takes the colour of the glass, and the switch that first gives the glass
//! a colour keeps every chunk drawing.
//!
//! This module renders a lit world of a stone floor and a room walled in
//! stone under a roof of glass, against a blue clear colour, lit by white
//! ambient light alone. Its material is a white `StandardMaterial`, so the
//! floor shows the colour of the light alone. The camera looks down at the floor of the room,
//! which fills the picture. The floor lies in the chunk below the room, so
//! its faces read the sky light colours of the room through the shell of
//! their colour slot.
//!
//! The roof starts clear, so the world has no light filter with a colour and
//! its materials don't carry `SKY_COLOR`. Once the world has settled, the
//! floor must be grey. The glass then turns red, and the shaders compile for
//! `SKY_COLOR`. From then on the check takes a picture as soon as the one
//! before it has come back, so it sees most frames but not every one. None
//! of those pictures may hold a pixel of the clear colour. Once the world has
//! settled again, the floor must be red.

use super::*;

const STONE: u8 = 1;
const GLASS: u8 = 2;

/// The colour the glass turns, which drops no light.
const RED: Color = Color::srgb(1.0, 0.5, 0.5);

/// Stone below y = 0, and a room from x and z = 4 to 28, 10 voxels high,
/// walled in stone under a roof of glass. The glass is red once `red` is set.
#[derive(Resource, Clone, Default)]
struct RoofWorld {
    red: bool,
}

impl VoxelWorldConfig for RoofWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        2
    }

    fn voxel_lookup_delegate(&self) -> VoxelLookupDelegate<Self::MaterialIndex> {
        Box::new(|_, _, _| {
            Box::new(|p, _| {
                let footprint = (3..29).contains(&p.x) && (3..29).contains(&p.z);
                let inside = (4..28).contains(&p.x) && (4..28).contains(&p.z);
                if p.y < 0 {
                    WorldVoxel::Solid(STONE)
                } else if inside && p.y == 10 {
                    WorldVoxel::Solid(GLASS)
                } else if footprint && !inside && p.y <= 10 {
                    WorldVoxel::Solid(STONE)
                } else {
                    WorldVoxel::Air
                }
            })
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
            ..default()
        })
    }
}

/// Where the check is, and the pictures it took.
#[derive(Resource)]
struct RoofCheck {
    target: Handle<Image>,
    frame: u32,
    /// The last frame on which the renderer, a chunk or light was busy.
    last_busy_frame: u32,
    /// The frame the glass turned red, once it has.
    red_since: Option<u32>,
    waiting: bool,
    /// The picture of the clear roof, once taken.
    clear: Option<Image>,
    /// The pictures taken from the frame the glass turned red on.
    after: Vec<Image>,
    /// Whether the last picture was taken once the world settled again.
    settled_again: bool,
}

/// Runs the checks of sky light colour, and exits with a failure if one
/// fails.
pub(super) fn check_sky_color_part() {
    let mut app = App::new();
    app.insert_resource(ClearColor(Color::srgb(0.0, 0.0, 1.0)))
        .add_plugins(plugins_without_window())
        .add_plugins(
            VoxelWorldPlugin::with_config(RoofWorld::default())
                .with_material(StandardMaterial::default()),
        )
        .add_systems(Startup, setup_roof_check)
        .add_systems(Update, run_roof_check);
    let renderer_ready = RendererReady::default();
    app.insert_resource(renderer_ready.clone());
    app.sub_app_mut(RenderApp)
        .insert_resource(renderer_ready)
        .add_systems(Render, follow_renderer_ready.in_set(RenderSystems::Cleanup));
    app.run();
}

fn setup_roof_check(mut commands: Commands, mut images: ResMut<Assets<Image>>) {
    let mut image =
        Image::new_target_texture(WIDTH, HEIGHT, TextureFormat::Rgba8UnormSrgb, None);
    image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
    let target = images.add(image);
    commands.spawn((
        Camera3d::default(),
        RenderTarget::Image(target.clone().into()),
        Tonemapping::None,
        DebandDither::Disabled,
        Transform::from_xyz(16.0, 6.0, 16.5)
            .looking_at(Vec3::new(16.0, 0.0, 16.0), Vec3::Y),
        VoxelWorldCamera::<RoofWorld>::default(),
    ));
    commands.insert_resource(GlobalAmbientLight {
        color: Color::WHITE,
        brightness: 600.0,
        affects_lightmapped_meshes: true,
    });
    commands.insert_resource(RoofCheck {
        target,
        frame: 0,
        last_busy_frame: 0,
        red_since: None,
        waiting: false,
        clear: None,
        after: Vec::new(),
        settled_again: false,
    });
}

/// Takes the picture of the clear roof once the world has settled, turns the
/// glass red and takes a picture of every frame from then on, until the world
/// has settled again. Then judges the pictures.
#[allow(clippy::too_many_arguments)]
fn run_roof_check(
    mut commands: Commands,
    mut check: ResMut<RoofCheck>,
    mut world: ResMut<RoofWorld>,
    chunks: Query<&Chunk<RoofWorld>>,
    voxel_world: VoxelWorld<RoofWorld>,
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
        report!("FAIL sky light colour: the world never settled");
        exit.write(AppExit::error());
        return;
    }
    if check.waiting {
        return;
    }
    let settled = frame - check.last_busy_frame >= 60;
    if check.clear.is_none() && !settled {
        return;
    }
    if check.clear.is_some() && check.red_since.is_none() {
        world.red = true;
        check.red_since = Some(frame);
    }
    if check.settled_again {
        let result = judge_roof(&check);
        let failed = result.iter().any(Result::is_err);
        for result in result {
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
    let last = check.red_since.is_some_and(|since| frame - since > 60) && settled;
    check.waiting = true;
    commands
        .spawn(Screenshot::image(check.target.clone()))
        .observe(
            move |captured: On<ScreenshotCaptured>, mut check: ResMut<RoofCheck>| {
                let image = captured.image.clone();
                if check.clear.is_none() {
                    check.clear = Some(image);
                } else {
                    check.after.push(image);
                    check.settled_again = last;
                }
                check.waiting = false;
            },
        );
}

/// The mean of each sRGB channel over the square at the middle of `image`,
/// which sees only the floor of the room.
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

/// How many pixels of `image` hold the blue clear colour.
fn clear_pixels(image: &Image) -> usize {
    image.data.as_ref().map_or(usize::MAX, |data| {
        data.as_chunks::<4>()
            .0
            .iter()
            .filter(|pixel| pixel[0] < 8 && pixel[1] < 8 && pixel[2] > 247)
            .count()
    })
}

/// Judges the pictures of `check`, a result for each check.
fn judge_roof(check: &RoofCheck) -> Vec<Result<String, String>> {
    let mut results = Vec::new();
    let clear = check.clear.as_ref().map(floor_color).unwrap_or_default();
    let grey = clear.iter().fold(0.0f32, |most, c| most.max(*c))
        - clear.iter().fold(255.0f32, |least, c| least.min(*c));
    let name = "the floor under a clear roof is grey";
    results.push(if grey <= 3.0 && clear[0] > 20.0 {
        Ok(format!("{name}: {clear:?}"))
    } else {
        Err(format!("{name}: it reads {clear:?}"))
    });

    let name = "every chunk draws from the frame the glass turns red";
    let missing: Vec<(usize, usize)> = check
        .after
        .iter()
        .map(clear_pixels)
        .enumerate()
        .filter(|(_, count)| *count > 0)
        .collect();
    results.push(match (check.after.is_empty(), missing.first()) {
        (true, _) => Err(format!("{name}: no picture was taken")),
        (false, None) => Ok(format!("{name}: {} pictures", check.after.len())),
        (false, Some((at, count))) => Err(format!(
            "{name}: picture {at} of {} shows {count} pixels of the clear colour",
            check.after.len()
        )),
    });

    let red = check.after.last().map(floor_color).unwrap_or_default();
    let name = "the floor under a red roof takes the colour of the glass";
    results.push(
        if red[0] > 1.5 * red[1] && red[0] > 1.5 * red[2] && red[0] > 20.0 {
            Ok(format!("{name}: {red:?}"))
        } else {
            Err(format!("{name}: it reads {red:?}"))
        },
    );
    results
}
