//! Pixel checks of light propagation, rendered offscreen in a lit world of
//! hills, caves and sealed rooms, with lamps underground.
//!
//! It needs a GPU, so `cargo test` skips it (`test = false`) and a maintainer
//! runs it by hand:
//!
//! ```text
//! cargo test --release --features light_propagation --test light_render
//! ```
//!
//! Arguments go after `--`. With none, or with `check`, it renders fixed
//! cameras offscreen and checks the pictures:
//!
//! - With sky light off, a lamp declared below the top level still glows, less
//!   than one at the top level.
//! - With sky light off, a sun with no shadow map leaves the lamp room as it
//!   was with the shadow map.
//! - With sky light off, under the default voxel falloff, the lamp's pool of
//!   light on the lamp room's floor fades to black at its edge, where a
//!   falloff whose level 1 isn't black ends it in a step.
//! - In a sealed pocket with no lamp in reach, with sky light on and sky fill
//!   off, every pixel is exactly black, with no tonemapping, with and without
//!   the sun's shadow map, and still after a change to 256 levels at runtime.
//!   It stays exactly black with sky fill on under sky openness.
//! - In the worlds `chunk_lifecycle` compares the models of sky fill on,
//!   under paths and then under sky openness, a shot under each floating
//!   island height, at overhangs and an arch, into cave mouths and inside a
//!   building is taken for a person to judge, and each shot of a cave or a
//!   room sealed from the sky is exactly black.
//! - Each change to the render settings shows on the frame after it's made, and the glow
//!   still scales with each lamp's declared level.
//! - A sealed pocket stays exactly black at minimum brightness 0 under every
//!   kind of level curve, with entry 0 set above 0.
//! - Stepped light renders the lamp room and the overhang, as smoothed light
//!   does.
//! - A slot given to another chunk the frame after it's freed never shows the
//!   other chunk's light: two lamps in rooms carved deep in the rock switch on
//!   and off in turn, so their chunks take and give back the same slot, while
//!   every frame of the dark room beside one of them stays black.
//!
//! - In a world coloured from startup, with sky light off, sealed rooms each
//!   lit by a red, a green, a blue or a white lamp, each with a closet of
//!   another light colour in its chunk, so that the chunk takes a colour slot:
//!   - every chunk draws from the first frame every chunk is ready and Bevy
//!     has compiled its own pipelines, which the red room's picture shows by
//!     holding no pixel of the blue clear colour;
//!   - a red lamp's pool shows exactly 0 green and blue, a green one's 0 red
//!     and blue, and a blue one's 0 red and green;
//!   - `tinted_glow` tints the green lamp's own faces on the next frame, and
//!     leaves the white lamp's glow as it was;
//!   - where a red and a green lamp's pools meet on grey stone, each pixel's
//!     brightest channel matches the same room lit by two white lamps, so
//!     mixing never darkens;
//!   - those rooms' chunks take colour slots, and the colour texture grows
//!     to hold them at least once after the GPU has it, so the pictures
//!     read colours it copied into the grown texture. wgpu's GL backend
//!     copies only a 3D texture's first layer, so on GL the route writes
//!     the grown texture again instead.
//! - In a world whose colour rooms' lamps are white until it has settled,
//!   with sky light off, giving the lamps their colours draws every chunk in
//!   the red room's picture, which holds no pixel of the blue clear colour,
//!   in the frame they change and in each frame after it. The red lamp's pool
//!   then settles to exactly 0 green and blue.
//! - With the `sub_grids` feature, in a world coloured from startup with sky
//!   light off, a tilted plate of a sub-grid hangs over the floor of a room
//!   that spans a boundary between two of the world's chunks, lit by a red
//!   lamp on one side of the boundary and a green lamp on the other. Along
//!   the plate's top face, which lies off the world's grid, the colour turns
//!   from red to green with no step anywhere, the chunk boundary included.
//! - A pane of multiplied voxels in front of a grey clear colour draws its
//!   tint unlit: the picture through it is the same under the sun and in the
//!   dark, and is neither the grey nor black.
//! - The floor of a room under a clear glass roof is grey. Once the glass
//!   turns red, every chunk draws in the frame the shaders compile for
//!   `SKY_COLOR` and in each frame after it, and the floor takes the colour
//!   of the glass.
//! - Under a white environment map and no ambient light, a polished floor
//!   under a roof of glass reflects grey while the glass is clear. Once the
//!   glass turns red, it reflects red. With `tinted_reflections` off it
//!   reflects grey again, and red once the setting is back on. A second world
//!   beside it, on the default material, draws in each of those steps.
//! - In a sealed room split by a wall of glass, with sky light off, a lamp
//!   whose emission comes from the material set of the world lights
//!   the floor past the glass grey. A new set giving the glass a red light
//!   filter colours the floor red, and another giving the lamp green light
//!   lights it green.
//! - On native, a tank of glass filled with water draws the same under
//!   `BlendedOrder::OrderIndependent`, through the order-independent
//!   transparency of Bevy, as under `BlendedOrder::Sorted`.
//!
//! The lamp room's checks run with sky light off because the room spans a
//! chunk boundary with more open columns than a chunk's walk can settle, so
//! its lower chunk shows direct sky until a sky probe disproves it.
//!
//! It exits with a failure if a check fails. With a directory after `check`,
//! it also saves each picture there. `check-sky-off`, `check-sky-on`,
//! `check-sky-openness`, `check-fill-paths`, `check-fill-openness`,
//! `check-color`, `check-first-flip`, `check-multiplied`, `check-sky-color`,
//! `check-reflections`, `check-materials`, `check-oit` (on native) and, with `sub_grids`,
//! `check-sub-grid` each run one part of the checks. The sub-grid check runs
//! with
//!
//! ```text
//! cargo test --release --features light_propagation,sub_grids --test light_render -- check-sub-grid
//! ```
//!
//! In the browser, `check` can't start processes of its own, so each part
//! runs from its own page load: `?check-sky-off`, `?check-sky-on`,
//! `?check-sky-openness`, `?check-fill-paths`, `?check-fill-openness`,
//! `?check-color`, `?check-first-flip`, `?check-multiplied`,
//! `?check-sky-color`, `?check-reflections`, `?check-materials` and
//! `?check-sub-grid`. Each
//! logs `PASS` or `FAIL` per check and a last line saying whether all passed.
//!
//! With the argument `budget`, it measures what voxel edits cost: once the
//! world has settled, it digs single voxels and then a ball of radius 8 at the
//! surface, and logs for each how many frames its light took to land and
//! settle, and the most time relights took in one frame. On WASM relights run
//! on the main thread, within the world's `wasm_relight_budget` each frame.
//!
//! A `sky_reach=N` argument sets the world's sky reach, 30 by default on
//! native and 16 on WASM, as a WASM application should use. A
//! `material=standard` argument gives the world plain `StandardMaterial` in
//! place of the crate's default material, so the checks run on the crate's
//! lit PBR shader.
//!
//! On WASM it takes its arguments from the page address's query, split at
//! `&`, and draws into the page's canvas whose id is `bevy`. Build it with
//! `cargo test --no-run --release --features light_propagation --test
//! light_render --target wasm32-unknown-unknown`, run `wasm-bindgen --target
//! web` on the `light_render-*.wasm` file in
//! `target/wasm32-unknown-unknown/release/deps`, and serve a page that loads
//! it. Its output goes to the browser's console.

use bevy::{
    camera::RenderTarget,
    core_pipeline::tonemapping::{DebandDither, Tonemapping},
    light::CascadeShadowConfigBuilder,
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
use noise::{NoiseFn, Perlin};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[path = "../benches/common/fill_worlds.rs"]
mod fill_worlds;

use fill_worlds::FILL_SCENES;

/// Writes a line of the checks' output: to standard output on native, and to
/// the browser's console on WASM.
macro_rules! report {
    ($($line:tt)*) => {{
        #[cfg(not(target_arch = "wasm32"))]
        println!($($line)*);
        #[cfg(target_arch = "wasm32")]
        info!($($line)*);
    }};
}

const GRASS: u8 = 0;
const DIRT: u8 = 1;
const STONE: u8 = 2;
const LAMP: u8 = 3;
const DIM_LAMP: u8 = 4;
/// The lamps of the colour rooms, emissive only in the colour checks' world.
const RED_LAMP: u8 = 5;
const GREEN_LAMP: u8 = 6;
const BLUE_LAMP: u8 = 7;
const WHITE_LAMP: u8 = 8;

/// The level the dim lamp is declared at.
const DIM_LEVEL: f32 = 8.0;

// --- The scene ---------------------------------------------------------------

/// Noise caves stop here, and everything below is rock.
const CAVE_FLOOR: i32 = -480;

/// A box, minimum inclusive and maximum exclusive.
#[derive(Clone, Copy)]
struct Bounds {
    min: [i32; 3],
    max: [i32; 3],
}

impl Bounds {
    const fn new(min: [i32; 3], max: [i32; 3]) -> Self {
        Self { min, max }
    }

    fn contains(&self, x: i32, y: i32, z: i32) -> bool {
        (0..3).all(|axis| {
            let value = [x, y, z][axis];
            value >= self.min[axis] && value < self.max[axis]
        })
    }
}

struct Ellipsoid {
    centre: [f64; 3],
    radii: [f64; 3],
}

impl Ellipsoid {
    fn contains(&self, x: i32, y: i32, z: i32) -> bool {
        let d = |value: i32, axis: usize| {
            (value as f64 + 0.5 - self.centre[axis]) / self.radii[axis]
        };
        let (dx, dy, dz) = (d(x, 0), d(y, 1), d(z, 2));
        dx * dx + dy * dy + dz * dz < 1.0
    }
}

/// A disc of ground at one height, blended into the rolling hills.
struct Plateau {
    x: f64,
    z: f64,
    flat: f64,
    blend: f64,
    height: f64,
}

/// A cavern under a hill, lit from above through a shaft one voxel wide.
const SHAFT: (i32, i32) = (-320, 0);
const SHAFT_TOP: i32 = 120;
const CAVERN_ROOF: i32 = SHAFT_TOP - 100;
const CAVERN: Ellipsoid = Ellipsoid {
    centre: [-319.5, -10.0, 0.5],
    radii: [70.0, 30.0, 70.0],
};

/// A sealed pocket two voxels below the grass.
const POCKET_TOP: i32 = 48;
const POCKET: Bounds =
    Bounds::new([-326, POCKET_TOP - 8, 122], [-314, POCKET_TOP - 2, 134]);

/// A sealed room lit only by its lamps.
const LAMP_ROOM: Bounds = Bounds::new([300, -40, -340], [340, -20, -300]);
/// The lamps on its floor.
const BRIGHT_LAMP_AT: IVec3 = IVec3::new(320, -41, -320);
const DIM_LAMP_AT: IVec3 = IVec3::new(332, -41, -310);

/// An overhang: a slab sticking out of a mesa.
const MESA: Bounds = Bounds::new([-48, 32, 290], [48, 84, 340]);
const SLAB: Bounds = Bounds::new([-48, 72, 340], [48, 84, 404]);

/// The colour rooms, sealed in the rock below the cave floor, each in a chunk
/// of its own, by the material of its lamp and of its closet's lamp.
const COLOR_ROOMS: [(u8, IVec3, u8); 4] = [
    (RED_LAMP, IVec3::new(0, -18, 0), GREEN_LAMP),
    (GREEN_LAMP, IVec3::new(2, -18, 0), RED_LAMP),
    (BLUE_LAMP, IVec3::new(4, -18, 0), RED_LAMP),
    (WHITE_LAMP, IVec3::new(6, -18, 0), RED_LAMP),
];
/// Each colour room, in its chunk's voxels.
const COLOR_ROOM: Bounds = Bounds::new([8, 4, 8], [24, 14, 24]);
/// The lamp on each colour room's floor, in its chunk's voxels.
const COLOR_LAMP: IVec3 = IVec3::new(16, 4, 22);
/// A closet one voxel big, sealed from its colour room, and the lamp beside
/// it, in its chunk's voxels. Its lamp has another light colour than the
/// room's, so the chunk's faces see two light colours and it takes a colour
/// slot.
const CLOSET: IVec3 = IVec3::new(1, 1, 1);
const CLOSET_LAMP: IVec3 = IVec3::new(2, 1, 1);

/// The mixing rooms, built as the colour rooms are: one lit by a red and a
/// green lamp, and its twin lit by two white lamps in the same places.
const MIX_ROOMS: [(IVec3, [u8; 2]); 2] = [
    (IVec3::new(8, -18, 0), [RED_LAMP, GREEN_LAMP]),
    (IVec3::new(10, -18, 0), [WHITE_LAMP, WHITE_LAMP]),
];
/// The two lamps on each mixing room's floor, in its chunk's voxels, close
/// enough that their pools overlap across the floor.
const MIX_LAMPS: [IVec3; 2] = [IVec3::new(10, 4, 16), IVec3::new(22, 4, 16)];

/// The sub-grid room, sealed in the rock beside the mixing rooms, built as
/// they are but two chunks long along x, so that it spans the boundary
/// between its chunk and the chunk east of it. Its voxels are given from its
/// chunk's minimum corner.
const SUB_GRID_ROOM_CHUNK: IVec3 = IVec3::new(12, -18, 0);
const SUB_GRID_ROOM: Bounds = Bounds::new([8, 4, 1], [56, 24, 31]);
/// The sub-grid room's lamps on its floor, a red one west of the chunk
/// boundary at x = 32 and a green one east of it, close enough that their
/// pools meet across it.
const SUB_GRID_LAMPS: [(IVec3, u8); 2] = [
    (IVec3::new(23, 4, 16), RED_LAMP),
    (IVec3::new(39, 4, 16), GREEN_LAMP),
];
/// The size of the plate of stone the sub-grid check hangs in the sub-grid
/// room, in voxels.
const PLATE: IVec3 = IVec3::new(16, 1, 6);

const PLATEAUS: [Plateau; 4] = [
    Plateau {
        x: -319.5,
        z: 0.5,
        flat: 20.0,
        blend: 120.0,
        height: SHAFT_TOP as f64,
    },
    Plateau {
        x: 320.5,
        z: -320.5,
        flat: 64.0,
        blend: 150.0,
        height: 40.0,
    },
    Plateau {
        x: 0.0,
        z: 360.0,
        flat: 90.0,
        blend: 170.0,
        height: 32.0,
    },
    // Last, so that it wins inside the cavern hill's blend.
    Plateau {
        x: -320.0,
        z: 128.0,
        flat: 16.0,
        blend: 56.0,
        height: POCKET_TOP as f64,
    },
];

/// No noise caves here, so that the placed spaces stay as sealed as placed.
const QUIET: [Bounds; 4] = [
    Bounds::new([-406, -56, -86], [-234, 36, 86]),
    Bounds::new([-336, CAVERN_ROOF, -16], [-304, SHAFT_TOP + 8, 16]),
    Bounds::new([-342, 24, 112], [-298, 60, 144]),
    Bounds::new([284, -56, -356], [356, -4, -284]),
];

/// What voxel is where: a pure function of position.
struct Scene {
    hills: Perlin,
    region: Perlin,
    big: Perlin,
    worm_a: Perlin,
    worm_b: Perlin,
}

impl Scene {
    fn new() -> Self {
        Self {
            hills: Perlin::new(11),
            region: Perlin::new(19),
            big: Perlin::new(23),
            worm_a: Perlin::new(37),
            worm_b: Perlin::new(41),
        }
    }

    /// The height of the ground: voxels below it are underground.
    fn surface(&self, x: i32, z: i32) -> i32 {
        let (fx, fz) = (x as f64, z as f64);
        let mut height = 32.0
            + self.hills.get([fx / 160.0, fz / 160.0]) * 18.0
            + self.hills.get([fx / 47.0, fz / 47.0]) * 4.0;
        for plateau in &PLATEAUS {
            let distance = (fx - plateau.x).hypot(fz - plateau.z);
            let t = ((distance - plateau.flat) / (plateau.blend - plateau.flat))
                .clamp(0.0, 1.0);
            let t = t * t * (3.0 - 2.0 * t);
            height = plateau.height + (height - plateau.height) * t;
        }
        height.floor() as i32
    }

    fn noise_cave(&self, x: i32, y: i32, z: i32) -> bool {
        let (fx, fy, fz) = (x as f64, y as f64, z as f64);
        if self.region.get([fx / 220.0, fy / 160.0, fz / 220.0]) < -0.05 {
            return false;
        }
        if self.big.get([fx / 72.0, fy / 48.0, fz / 72.0]) > 0.42 {
            return true;
        }
        let at = [fx / 36.0, fy / 28.0, fz / 36.0];
        self.worm_a.get(at).abs() < 0.04 && self.worm_b.get(at).abs() < 0.04
    }

    fn open(&self, x: i32, y: i32, z: i32, surface: i32) -> bool {
        if y >= surface {
            return !(MESA.contains(x, y, z) || SLAB.contains(x, y, z));
        }
        if (x == SHAFT.0 && z == SHAFT.1 && y >= CAVERN_ROOF - 1)
            || CAVERN.contains(x, y, z)
            || POCKET.contains(x, y, z)
            || LAMP_ROOM.contains(x, y, z)
        {
            return true;
        }
        y >= CAVE_FLOOR
            && !QUIET.iter().any(|quiet| quiet.contains(x, y, z))
            && self.noise_cave(x, y, z)
    }

    fn voxel(&self, position: IVec3) -> WorldVoxel {
        let IVec3 { x, y, z } = position;
        let surface = self.surface(x, z);
        for (lamp, chunk, closet_lamp) in COLOR_ROOMS {
            let local = position - chunk * 32;
            if local == COLOR_LAMP {
                return WorldVoxel::Solid(lamp);
            }
            if local == CLOSET_LAMP {
                return WorldVoxel::Solid(closet_lamp);
            }
            if local == CLOSET || COLOR_ROOM.contains(local.x, local.y, local.z) {
                return WorldVoxel::Air;
            }
        }
        let local = position - SUB_GRID_ROOM_CHUNK * 32;
        if let Some((_, lamp)) = SUB_GRID_LAMPS.iter().find(|(at, _)| *at == local) {
            return WorldVoxel::Solid(*lamp);
        }
        if SUB_GRID_ROOM.contains(local.x, local.y, local.z) {
            return WorldVoxel::Air;
        }
        for (chunk, lamps) in MIX_ROOMS {
            let local = position - chunk * 32;
            if let Some(at) = MIX_LAMPS.iter().position(|lamp| *lamp == local) {
                return WorldVoxel::Solid(lamps[at]);
            }
            if COLOR_ROOM.contains(local.x, local.y, local.z) {
                return WorldVoxel::Air;
            }
        }
        if self.open(x, y, z, surface) {
            return WorldVoxel::Air;
        }
        WorldVoxel::Solid(if position == BRIGHT_LAMP_AT {
            LAMP
        } else if position == DIM_LAMP_AT {
            DIM_LAMP
        } else if y >= surface {
            STONE
        } else if y + 1 >= surface {
            GRASS
        } else if y + 4 >= surface {
            DIRT
        } else {
            STONE
        })
    }
}

// --- The world ---------------------------------------------------------------

/// How far apart along x the sky fill worlds lie for their pixel checks.
const FILL_WORLD_SPACING: i32 = 4096;

/// Where the sky fill world `index` of `FILL_SCENES` puts its origin: in the
/// middle of its stretch of x, so the worlds beside it are out of reach of
/// its pixel checks' cameras.
fn fill_world_at(index: usize) -> IVec3 {
    IVec3::X * (index as i32 * FILL_WORLD_SPACING + FILL_WORLD_SPACING / 2)
}

/// The voxel at `position` in the sky fill worlds, laid out one after the
/// other along x from 0, grass on top of stone.
fn fill_world_voxel(position: IVec3) -> WorldVoxel {
    let stretch = position.x.div_euclid(FILL_WORLD_SPACING);
    let index = stretch.rem_euclid(FILL_SCENES.len() as i32) as usize;
    let local =
        position - IVec3::X * (stretch * FILL_WORLD_SPACING + FILL_WORLD_SPACING / 2);
    let scene = FILL_SCENES[index];
    if !scene.solid(local) {
        WorldVoxel::Air
    } else if scene.solid(local + IVec3::Y) {
        WorldVoxel::Solid(STONE)
    } else {
        WorldVoxel::Solid(GRASS)
    }
}

#[derive(Resource, Clone)]
struct CaveWorld {
    /// For the pixel checks: with sky light, but no sky fill, or with no sky
    /// light.
    check_sky: Option<bool>,
    /// For the pixel checks: with sky light and sky fill under sky openness.
    check_openness: bool,
    /// For the pixel checks of the sky fill worlds: with sky light and sky
    /// fill under this model, over the worlds laid out by [`fill_world_at`]
    /// in place of the caves.
    check_fill: Option<SkyFill>,
    /// For the pixel checks of light colour: the colour rooms' lamps are
    /// emissive, in their colours.
    check_color: bool,
    /// For the check of the first flip: the colour rooms' lamps are white
    /// until the check gives them their colours.
    white_lamps: bool,
    /// For the check of sub-grid faces: a sub-grid's plate hangs in the
    /// sub-grid room, at [`plate_pose`].
    check_sub_grid: bool,
    /// How far sky light spreads past where it falls.
    sky_reach: u8,
    /// How light looks. The pixel checks change it while running.
    rendering: LightRenderSettings,
    /// How many levels light holds. The pixel checks change it while running.
    precision: LightPrecision,
}

impl Default for CaveWorld {
    fn default() -> Self {
        Self {
            check_sky: None,
            check_openness: false,
            check_fill: None,
            check_color: false,
            white_lamps: false,
            check_sub_grid: false,
            sky_reach: sky_reach(),
            rendering: LightRenderSettings::default(),
            precision: LightPrecision::default(),
        }
    }
}

/// The sky reach from a `sky_reach=N` argument, else 16 on WASM and the
/// default of 30 elsewhere.
fn sky_reach() -> u8 {
    arguments()
        .iter()
        .find_map(|argument| argument.strip_prefix("sky_reach=")?.parse().ok())
        .unwrap_or(if cfg!(target_arch = "wasm32") { 16 } else { 30 })
}

/// The arguments: those on the command line after the program's
/// name, or on WASM the page address's query split at `&`.
fn arguments() -> Vec<String> {
    #[cfg(not(target_arch = "wasm32"))]
    let arguments = std::env::args().skip(1).collect();
    #[cfg(target_arch = "wasm32")]
    let arguments = web_sys::window()
        .and_then(|window| window.location().search().ok())
        .unwrap_or_default()
        .trim_start_matches('?')
        .split('&')
        .filter(|argument| !argument.is_empty())
        .map(String::from)
        .collect();
    arguments
}

/// The plugins of an app with no window of its own on native. In the browser
/// the app draws into the page's canvas with the id `bevy`, since WebGL2
/// needs one to render at all.
fn plugins_without_window() -> bevy::app::PluginGroupBuilder {
    #[cfg(not(target_arch = "wasm32"))]
    let plugins = DefaultPlugins
        .set(WindowPlugin {
            primary_window: None,
            exit_condition: ExitCondition::DontExit,
            ..default()
        })
        .disable::<bevy::winit::WinitPlugin>()
        .add(bevy::app::ScheduleRunnerPlugin::run_loop(
            std::time::Duration::from_secs_f64(1.0 / 60.0),
        ));
    #[cfg(target_arch = "wasm32")]
    let plugins = DefaultPlugins.set(WindowPlugin {
        primary_window: Some(Window {
            canvas: Some("#bevy".into()),
            ..default()
        }),
        exit_condition: ExitCondition::DontExit,
        ..default()
    });
    plugins
}

impl VoxelWorldConfig for CaveWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        8
    }

    fn generator(&self) -> impl VoxelWorldGenerator<Self::MaterialIndex> {
        let generator: Box<dyn VoxelWorldGenerator<u8>> = if self.check_fill.is_some() {
            Box::new(generator_fn(|_key| fill_world_voxel))
        } else {
            Box::new(generator_fn(|_key| {
                let scene = Scene::new();
                move |position| scene.voxel(position)
            }))
        };
        generator
    }

    fn texture_index_mapper(
        &self,
    ) -> std::sync::Arc<dyn Fn(Self::MaterialIndex) -> [u32; 3] + Send + Sync> {
        std::sync::Arc::new(|material| match material {
            GRASS => [0, 1, 1],
            DIRT => [1, 1, 1],
            STONE => [2, 2, 2],
            _ => [3, 3, 3],
        })
    }

    fn light_propagation(&self) -> Option<LightPropagation> {
        let light = LightPropagation {
            sky_reach: self.sky_reach,
            rendering: self.rendering.clone(),
            precision: self.precision,
            ..default()
        };
        Some(match self.check_sky {
            _ if self.check_fill.is_some() => LightPropagation {
                sky_fill: self.check_fill.clone(),
                ..light
            },
            _ if self.check_openness => LightPropagation {
                sky_fill: Some(SkyFill::Openness(OpenFill::default())),
                ..light
            },
            None => light,
            Some(true) => LightPropagation {
                sky_fill: None,
                ..light
            },
            Some(false) => LightPropagation {
                sky: Sky::Off,
                sky_fill: None,
                ..light
            },
        })
    }

    fn emissive_materials(&self) -> Vec<(Self::MaterialIndex, Emission)> {
        let mut emissive = vec![
            (LAMP, Emission::level(15.0)),
            (DIM_LAMP, Emission::level(DIM_LEVEL)),
        ];
        if self.check_color && self.white_lamps {
            let lamp = Emission::level(15.0);
            emissive.extend(
                [RED_LAMP, GREEN_LAMP, BLUE_LAMP, WHITE_LAMP]
                    .map(|lamp_at| (lamp_at, lamp)),
            );
        } else if self.check_color {
            let lamp = Emission::level(15.0);
            emissive.extend([
                (RED_LAMP, lamp.with_color(LinearRgba::RED)),
                (GREEN_LAMP, lamp.with_color(LinearRgba::GREEN)),
                (BLUE_LAMP, lamp.with_color(LinearRgba::BLUE)),
                (WHITE_LAMP, lamp),
            ]);
        }
        emissive
    }
}

// --- The cameras -------------------------------------------------------------

struct FixedCamera {
    position: Vec3,
    look_at: Vec3,
}

const fn camera(position: [f32; 3], look_at: [f32; 3]) -> FixedCamera {
    FixedCamera {
        position: Vec3::from_array(position),
        look_at: Vec3::from_array(look_at),
    }
}

const LAMP_ROOM_CAMERA: FixedCamera =
    camera([306.0, -30.0, -332.0], [320.5, -40.0, -319.5]);
/// Looks along the lamp room's floor from the bright lamp out to where its
/// pool of light ends, short of the room's west wall.
const POOL_EDGE_CAMERA: FixedCamera =
    camera([322.0, -27.0, -319.5], [307.0, -40.0, -319.5]);
const POCKET_CAMERA: FixedCamera = camera([-324.5, 43.0, 124.0], [-316.0, 42.0, 132.0]);

/// Looks under the slab sticking out of the mesa, at the mesa's shaded face.
const OVERHANG_CAMERA: FixedCamera = camera([0.0, 44.0, 396.0], [0.0, 42.0, 340.0]);
/// Looks at the mesa's sunlit face and the ground below it.
const SUNLIT_FACE_CAMERA: FixedCamera = camera([20.0, 60.0, 250.0], [0.0, 40.0, 290.0]);
/// Looks past the slab from the side the sun shines in from, at ground whose
/// sky light falls off beside the slab and the cave mouths beyond it.
const DRIP_LINE_CAMERA: FixedCamera = camera([90.0, 50.0, 372.0], [30.0, 34.0, 372.0]);

/// A camera in the colour room of chunk `x` along x, looking away from its
/// lamp, so it sees only the lamp's pool.
const fn pool_camera(x: f32) -> FixedCamera {
    camera(
        [x * 32.0 + 16.5, -566.0, 20.0],
        [x * 32.0 + 16.5, -571.0, 9.0],
    )
}

const RED_POOL_CAMERA: FixedCamera = pool_camera(0.0);
const GREEN_POOL_CAMERA: FixedCamera = pool_camera(2.0);
const BLUE_POOL_CAMERA: FixedCamera = pool_camera(4.0);

/// A camera in the colour room of chunk `x` along x, looking at its lamp.
const fn lamp_camera(x: f32) -> FixedCamera {
    camera(
        [x * 32.0 + 16.5, -567.0, 10.0],
        [x * 32.0 + 16.5, -571.0, 22.5],
    )
}

const GREEN_LAMP_CAMERA: FixedCamera = lamp_camera(2.0);
const WHITE_LAMP_CAMERA: FixedCamera = lamp_camera(6.0);

/// A camera in the mixing room of chunk `x` along x, looking down at the
/// floor between its lamps.
const fn mix_camera(x: f32) -> FixedCamera {
    camera(
        [x * 32.0 + 16.0, -563.0, 9.0],
        [x * 32.0 + 16.0, -572.0, 16.5],
    )
}

const MIX_CAMERA: FixedCamera = mix_camera(8.0);
const WHITE_MIX_CAMERA: FixedCamera = mix_camera(10.0);

/// Where the sub-grid check's plate hangs: its middle over the chunk
/// boundary of the sub-grid room, eight voxels over its floor, tilted about
/// x and z so that its faces lie off the world's grid.
fn plate_pose() -> Transform {
    let middle = (SUB_GRID_ROOM_CHUNK * 32).as_vec3() + Vec3::new(31.0, 12.0, 16.0);
    let rotation = Quat::from_rotation_z(0.25) * Quat::from_rotation_x(0.2);
    Transform::from_translation(middle - rotation * (PLATE.as_vec3() / 2.0))
        .with_rotation(rotation)
}

/// Looks down at the plate's top face from high up at the sub-grid room's end
/// nearest z = 0.
const SUB_GRID_CAMERA: FixedCamera = camera(
    [12.0 * 32.0 + 31.0, -18.0 * 32.0 + 23.0, 2.0],
    [12.0 * 32.0 + 31.0, -18.0 * 32.0 + 12.0, 16.0],
);

fn transform_of(camera: &FixedCamera) -> Transform {
    Transform::from_translation(camera.position).looking_at(camera.look_at, Vec3::Y)
}

fn add_lights(commands: &mut Commands) {
    commands.spawn((
        DirectionalLight {
            color: Color::srgb(0.98, 0.95, 0.82),
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(0.0, 0.0, 0.0)
            .looking_at(Vec3::new(-0.15, -0.1, 0.15), Vec3::Y),
        CascadeShadowConfigBuilder::default().build(),
    ));
    commands.insert_resource(GlobalAmbientLight {
        color: Color::srgb(0.98, 0.95, 0.82),
        brightness: 600.0,
        affects_lightmapped_meshes: true,
    });
}

// After `report!`, which a module declared earlier can't use.
#[path = "light_render/materials.rs"]
mod materials;
#[path = "light_render/multiplied.rs"]
mod multiplied;
#[cfg(not(target_arch = "wasm32"))]
#[path = "light_render/oit.rs"]
mod oit;
#[path = "light_render/reflections.rs"]
mod reflections;
#[path = "light_render/sky_color.rs"]
mod sky_color;

fn main() {
    match arguments().first().map(String::as_str) {
        None | Some("check") => check(),
        Some("check-sky-off") => check_part(false, false),
        Some("check-sky-on") => check_part(true, false),
        Some("check-sky-openness") => check_part(true, true),
        Some("check-fill-paths") => {
            check_fill_part("paths", SkyFill::Paths(PathFill::default()))
        }
        Some("check-fill-openness") => {
            check_fill_part("openness", SkyFill::Openness(OpenFill::default()))
        }
        Some("check-color") => check_color_part(),
        Some("check-first-flip") => check_first_flip_part(),
        Some("check-multiplied") => multiplied::check_multiplied_part(),
        Some("check-materials") => materials::check_materials_part(),
        Some("check-sky-color") => sky_color::check_sky_color_part(),
        Some("check-reflections") => reflections::check_reflections_part(),
        #[cfg(not(target_arch = "wasm32"))]
        Some("check-oit") => oit::check_oit_part(),
        Some("check-sub-grid") => check_sub_grid_part(),
        Some("budget") => budget(),
        Some(other) => {
            eprintln!(
                "unknown argument {other:?}: expected check, check-sky-off, check-sky-on, \
                 check-sky-openness, check-fill-paths, check-fill-openness, check-color, \
                 check-first-flip, check-multiplied, check-sky-color, check-reflections, \
                 check-materials, check-oit, \
                 check-sub-grid or budget"
            );
            std::process::exit(2);
        }
    }
}

// --- The pixel checks --------------------------------------------------------

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;

/// One check: whether sky light is on, where the camera stands, whether the
/// sun has a shadow map, and what it asserts of the picture, given the
/// picture of an earlier check.
struct Check {
    name: &'static str,
    file: &'static str,
    sky: bool,
    camera: &'static FixedCamera,
    shadow_maps: bool,
    /// The file of the earlier check whose picture the judge gets.
    earlier: Option<&'static str>,
    judge: Judge,
    /// Whether it switches the slot lamps while judging a picture each frame.
    switches_lamps: bool,
    /// The render settings for this picture.
    rendering: fn() -> LightRenderSettings,
    /// Whether it takes the picture on the frame after applying the settings,
    /// without waiting for the world to settle. The camera and the sun must
    /// be as the check before left them.
    next_frame: bool,
    /// How many levels light holds for the picture.
    precision: LightPrecision,
    /// Whether it takes the picture on the first frame every chunk is ready
    /// and [`RendererReady`] is set, without waiting for light to settle. The
    /// camera must be where the app starts it.
    first_ready: bool,
    /// Whether, once the world has settled with the colour rooms' lamps
    /// white, it gives them their colours and judges a picture of each frame
    /// from that frame on.
    flips_color: bool,
}

type Judge =
    fn(&Image, &Camera, &GlobalTransform, Option<&Image>) -> Result<String, String>;

/// A check with the default render settings that waits for the world to settle.
const fn settled_check(
    name: &'static str,
    file: &'static str,
    sky: bool,
    camera: &'static FixedCamera,
    shadow_maps: bool,
    earlier: Option<&'static str>,
    judge: Judge,
) -> Check {
    Check {
        name,
        file,
        sky,
        camera,
        shadow_maps,
        earlier,
        judge,
        switches_lamps: false,
        rendering: LightRenderSettings::default,
        next_frame: false,
        precision: LightPrecision::Steps16,
        first_ready: false,
        flips_color: false,
    }
}

/// A check that sets `rendering`, with the camera and the sun as the check before
/// left them, and judges the picture of the next frame.
const fn rendering_check(
    name: &'static str,
    file: &'static str,
    sky: bool,
    camera: &'static FixedCamera,
    earlier: Option<&'static str>,
    judge: Judge,
    rendering: fn() -> LightRenderSettings,
) -> Check {
    Check {
        name,
        file,
        sky,
        camera,
        shadow_maps: true,
        earlier,
        judge,
        switches_lamps: false,
        rendering,
        next_frame: true,
        precision: LightPrecision::Steps16,
        first_ready: false,
        flips_color: false,
    }
}

/// The settings with both falloffs and the sun following `curve`, with its entry
/// for level 0 set to 1, which the crate reads as 0, and minimum brightness 0.
fn curve_rendering(curve: LevelCurve) -> LightRenderSettings {
    let mut table = [0.0; 16];
    for (level, entry) in table.iter_mut().enumerate() {
        *entry = curve.at(level as f32);
    }
    table[0] = 1.0;
    let curve = LevelCurve::from_table(table);
    LightRenderSettings {
        sky_falloff: curve.clone(),
        voxel_falloff: curve.clone(),
        sun: SunGate::ByLevel(curve),
        minimum_brightness: 0.0,
        ..default()
    }
}

const CHECKS: [Check; 25] = [
    settled_check(
        "a lamp declared below the top level still glows, scaled by its level",
        "lamp_room.png",
        false,
        &LAMP_ROOM_CAMERA,
        true,
        None,
        dim_lamp_glows,
    ),
    rendering_check(
        "a change of voxel brightness shows on the next frame",
        "look_voxel_brightness.png",
        false,
        &LAMP_ROOM_CAMERA,
        Some("lamp_room.png"),
        differs_from_earlier,
        || LightRenderSettings {
            voxel_brightness: 250.0,
            ..default()
        },
    ),
    rendering_check(
        "a change of voxel falloff shows on the next frame",
        "look_voxel_falloff.png",
        false,
        &LAMP_ROOM_CAMERA,
        Some("lamp_room.png"),
        differs_from_earlier,
        || LightRenderSettings {
            voxel_falloff: LevelCurve::linear(),
            ..default()
        },
    ),
    rendering_check(
        "stepped light renders the lamp room, on the next frame",
        "look_stepped.png",
        false,
        &LAMP_ROOM_CAMERA,
        Some("lamp_room.png"),
        differs_from_earlier,
        || LightRenderSettings {
            smoothing: LightSmoothing::Stepped,
            ..default()
        },
    ),
    rendering_check(
        "a minimum brightness shows on the next frame",
        "look_minimum_brightness.png",
        false,
        &LAMP_ROOM_CAMERA,
        Some("lamp_room.png"),
        differs_from_earlier,
        || LightRenderSettings {
            minimum_brightness: 0.05,
            ..default()
        },
    ),
    rendering_check(
        "a change of glow shows on the next frame, still scaled by each lamp's level",
        "look_emissive_glow.png",
        false,
        &LAMP_ROOM_CAMERA,
        Some("lamp_room.png"),
        glow_changes_and_scales,
        || LightRenderSettings {
            emissive_glow: 2.0,
            ..default()
        },
    ),
    settled_check(
        "a sun with no shadow map leaves propagated shade as it was",
        "lamp_room_no_shadow_map.png",
        false,
        &LAMP_ROOM_CAMERA,
        false,
        Some("lamp_room.png"),
        matches_earlier,
    ),
    settled_check(
        "under the default voxel falloff, a pool fades to black at its edge",
        "pool_edge.png",
        false,
        &POOL_EDGE_CAMERA,
        true,
        None,
        pool_fades_out,
    ),
    rendering_check(
        "under a falloff whose level 1 isn't black, a pool ends in a step",
        "pool_edge_step.png",
        false,
        &POOL_EDGE_CAMERA,
        None,
        pool_ends_in_a_step,
        || LightRenderSettings {
            voxel_falloff: LevelCurve::exponential(0.7),
            ..default()
        },
    ),
    settled_check(
        "a sealed pocket with no light in reach is exactly black",
        "sealed_pocket.png",
        true,
        &POCKET_CAMERA,
        true,
        None,
        pocket_is_black,
    ),
    rendering_check(
        "a sealed pocket stays exactly black under a flat curve",
        "pocket_flat_curve.png",
        true,
        &POCKET_CAMERA,
        None,
        pocket_is_black,
        || curve_rendering(LevelCurve::from_fn(|_| 1.0)),
    ),
    rendering_check(
        "a sealed pocket stays exactly black under the linear curve",
        "pocket_linear_curve.png",
        true,
        &POCKET_CAMERA,
        None,
        pocket_is_black,
        || curve_rendering(LevelCurve::linear()),
    ),
    rendering_check(
        "a sealed pocket stays exactly black under the gamma curve",
        "pocket_gamma_curve.png",
        true,
        &POCKET_CAMERA,
        None,
        pocket_is_black,
        || curve_rendering(LevelCurve::gamma(2.2)),
    ),
    rendering_check(
        "a sealed pocket stays exactly black under a slow exponential curve, stepped",
        "pocket_exponential_curve.png",
        true,
        &POCKET_CAMERA,
        None,
        pocket_is_black,
        || LightRenderSettings {
            smoothing: LightSmoothing::Stepped,
            ao: LightAo::BaseColor,
            ..curve_rendering(LevelCurve::exponential(0.95))
        },
    ),
    // After the rendering checks, which judge the next frame and so can't follow a
    // change of precision: chunks show flat light until they relight.
    Check {
        precision: LightPrecision::Steps256,
        ..settled_check(
            "at 256 levels a sealed pocket is exactly black",
            "sealed_pocket_256.png",
            true,
            &POCKET_CAMERA,
            true,
            None,
            pocket_is_black,
        )
    },
    Check {
        name: "a slot given to another chunk the frame after it's freed never shows the other chunk's light",
        file: "slot_room.png",
        sky: true,
        camera: &SLOT_ROOM_CAMERA,
        shadow_maps: true,
        earlier: None,
        judge: pocket_is_black,
        switches_lamps: true,
        rendering: LightRenderSettings::default,
        next_frame: false,
        precision: LightPrecision::Steps16,
        first_ready: false,
        flips_color: false,
    },
    settled_check(
        "a sun with no shadow map leaves a sealed pocket exactly black",
        "sealed_pocket_no_shadow_map.png",
        true,
        &POCKET_CAMERA,
        false,
        None,
        pocket_is_black,
    ),
    settled_check(
        "smoothed light renders the overhang",
        "overhang.png",
        true,
        &OVERHANG_CAMERA,
        true,
        None,
        renders,
    ),
    rendering_check(
        "stepped light renders the overhang, on the next frame",
        "overhang_stepped.png",
        true,
        &OVERHANG_CAMERA,
        Some("overhang.png"),
        renders_and_differs,
        || LightRenderSettings {
            smoothing: LightSmoothing::Stepped,
            ..default()
        },
    ),
    rendering_check(
        "turning ambient occlusion off shows on the next frame",
        "overhang_ao_off.png",
        true,
        &OVERHANG_CAMERA,
        Some("overhang.png"),
        renders_and_differs,
        || LightRenderSettings {
            ao: LightAo::Off,
            ..default()
        },
    ),
    rendering_check(
        "a change of sky falloff shows on the next frame",
        "overhang_sky_falloff.png",
        true,
        &OVERHANG_CAMERA,
        Some("overhang.png"),
        renders_and_differs,
        || LightRenderSettings {
            sky_falloff: LevelCurve::gamma(2.2),
            ..default()
        },
    ),
    settled_check(
        "smoothed light renders the sunlit face of the mesa",
        "sunlit_face.png",
        true,
        &SUNLIT_FACE_CAMERA,
        true,
        None,
        renders,
    ),
    rendering_check(
        "ambient occlusion on the base colour shows on the next frame",
        "sunlit_face_ao_base_color.png",
        true,
        &SUNLIT_FACE_CAMERA,
        Some("sunlit_face.png"),
        renders_and_differs,
        || LightRenderSettings {
            ao: LightAo::BaseColor,
            ..default()
        },
    ),
    settled_check(
        "smoothed light renders the overhang's drip line",
        "drip_line.png",
        true,
        &DRIP_LINE_CAMERA,
        true,
        None,
        renders,
    ),
    rendering_check(
        "a sun following sky light by level shows on the next frame",
        "drip_line_sun_by_level.png",
        true,
        &DRIP_LINE_CAMERA,
        Some("drip_line.png"),
        renders_and_differs,
        || LightRenderSettings {
            sun: SunGate::ByLevel(LevelCurve::linear()),
            ..default()
        },
    ),
];

/// The checks of light colour, in a world coloured from startup with sky
/// light off.
const COLOR_CHECKS: [Check; 10] = [
    Check {
        first_ready: true,
        ..settled_check(
            "a world coloured from startup draws every chunk from its first frame",
            "color_startup.png",
            false,
            &RED_POOL_CAMERA,
            true,
            None,
            only_red,
        )
    },
    settled_check(
        "a red lamp's pool shows exactly 0 green and blue",
        "color_red.png",
        false,
        &RED_POOL_CAMERA,
        true,
        None,
        only_red,
    ),
    settled_check(
        "a green lamp's pool shows exactly 0 red and blue",
        "color_green.png",
        false,
        &GREEN_POOL_CAMERA,
        true,
        None,
        only_green,
    ),
    settled_check(
        "a blue lamp's pool shows exactly 0 red and green",
        "color_blue.png",
        false,
        &BLUE_POOL_CAMERA,
        true,
        None,
        only_blue,
    ),
    settled_check(
        "a green lamp's own faces glow in their base colour",
        "color_green_glow.png",
        false,
        &GREEN_LAMP_CAMERA,
        true,
        None,
        green_lamp_untinted,
    ),
    rendering_check(
        "tinted glow tints a green lamp's own faces on the next frame",
        "color_green_glow_tinted.png",
        false,
        &GREEN_LAMP_CAMERA,
        Some("color_green_glow.png"),
        green_lamp_tinted,
        || LightRenderSettings {
            tinted_glow: true,
            ..default()
        },
    ),
    settled_check(
        "a white lamp's own faces glow",
        "color_white_glow.png",
        false,
        &WHITE_LAMP_CAMERA,
        true,
        None,
        renders,
    ),
    rendering_check(
        "tinted glow leaves a white lamp's glow as it was",
        "color_white_glow_tinted.png",
        false,
        &WHITE_LAMP_CAMERA,
        Some("color_white_glow.png"),
        matches_earlier,
        || LightRenderSettings {
            tinted_glow: true,
            ..default()
        },
    ),
    settled_check(
        "two white lamps light the white mixing room",
        "color_mix_white.png",
        false,
        &WHITE_MIX_CAMERA,
        true,
        None,
        renders,
    ),
    settled_check(
        "red and green pools mixing never darken",
        "color_mix.png",
        false,
        &MIX_CAMERA,
        true,
        Some("color_mix_white.png"),
        mixing_never_darkens,
    ),
];

/// The checks of a running world's first flip to light colour, in a world
/// whose colour rooms' lamps start white, with sky light off.
const FIRST_FLIP_CHECKS: [Check; 2] = [
    Check {
        flips_color: true,
        ..settled_check(
            "a running world that turns coloured draws every chunk from the frame it turns",
            "first_flip.png",
            false,
            &RED_POOL_CAMERA,
            true,
            None,
            draws_every_chunk,
        )
    },
    settled_check(
        "a red lamp's pool shows exactly 0 green and blue after the first flip",
        "first_flip_red.png",
        false,
        &RED_POOL_CAMERA,
        true,
        None,
        only_red,
    ),
];

/// The check of sub-grid faces, in a world coloured from startup with sky
/// light off.
const SUB_GRID_CHECKS: [Check; 1] = [settled_check(
    "a tilted sub-grid over coloured world light blends colour off the grid with no seam",
    "sub_grid_faces.png",
    false,
    &SUB_GRID_CAMERA,
    true,
    None,
    plate_blends_without_a_seam,
)];

/// The checks run with sky fill on under sky openness.
const OPENNESS_CHECKS: [Check; 1] = [settled_check(
    "a sealed pocket under sky openness is exactly black",
    "sealed_pocket_openness.png",
    true,
    &POCKET_CAMERA,
    true,
    None,
    pocket_is_black,
)];

/// The pictures of the checks so far, by file.
#[derive(Resource, Default)]
struct Pictures(std::collections::HashMap<&'static str, Image>);

// --- The slot check's rooms --------------------------------------------------
//
// Below the cave floor everything is rock. The check carves two rooms there,
// in the same place in two chunks that aren't neighbours. The dark room has
// no lamp, and its chunk has a lamp of its own in a sealed cell one voxel big
// behind its wall, so the chunk needs a slot only while that lamp is on. The
// lit room's lamp lights its room, so its chunk needs a slot only while that
// lamp is on. The lamps switch in turn, so each chunk takes the slot the
// other just gave back. Had the dark room's chunk read the lit room's bytes
// for a frame, its walls would show the lamp's light.

/// The chunk holding the dark room.
const DARK_CHUNK: IVec3 = IVec3::new(0, -20, 0);
/// The chunk holding the lit room, three chunks along x.
const LIT_CHUNK: IVec3 = IVec3::new(3, -20, 0);
/// Each room, in its chunk's voxels.
const ROOM: Bounds = Bounds::new([4, 4, 4], [28, 28, 28]);
/// The lamp in the lit room, in its chunk's voxels.
const LIT_LAMP: IVec3 = IVec3::new(16, 4, 16);
/// The sealed cell behind the dark room's wall, and its lamp.
const SEALED_CELL: IVec3 = IVec3::new(1, 1, 1);
const SEALED_LAMP: IVec3 = IVec3::new(2, 1, 1);
/// Frames between switching the lamps, and frames judged in all.
const SWITCH_EVERY: u32 = 3;
const SWITCHED_FRAMES: u32 = 90;

const SLOT_ROOM_CAMERA: FixedCamera = camera([16.0, -624.0, 6.0], [16.0, -626.0, 27.0]);

fn carve_slot_rooms(voxel_world: &mut VoxelWorld<CaveWorld>) {
    for chunk in [DARK_CHUNK, LIT_CHUNK] {
        for x in ROOM.min[0]..ROOM.max[0] {
            for y in ROOM.min[1]..ROOM.max[1] {
                for z in ROOM.min[2]..ROOM.max[2] {
                    voxel_world
                        .set_voxel(chunk * 32 + IVec3::new(x, y, z), WorldVoxel::Air);
                }
            }
        }
    }
    voxel_world.set_voxel(DARK_CHUNK * 32 + SEALED_CELL, WorldVoxel::Air);
}

/// Switches on the lit room's lamp and off the sealed one, or the other way.
fn switch_lamps(voxel_world: &mut VoxelWorld<CaveWorld>, lit_room: bool) {
    let lamp = |on: bool| {
        if on {
            WorldVoxel::Solid(LAMP)
        } else {
            WorldVoxel::Solid(STONE)
        }
    };
    voxel_world.set_voxel(
        LIT_CHUNK * 32 + LIT_LAMP,
        if lit_room {
            lamp(true)
        } else {
            WorldVoxel::Air
        },
    );
    voxel_world.set_voxel(DARK_CHUNK * 32 + SEALED_LAMP, lamp(!lit_room));
}

/// Whether Bevy has compiled every pipeline that draws no chunk, in both the
/// main world and the render world.
///
/// Bevy loads its own shaders in the background, so in the first frames its
/// mesh preprocessing pipelines can still be waiting on them, and then no
/// mesh draws at all, whatever its material.
#[derive(Resource, Clone, Default)]
struct RendererReady(Arc<AtomicBool>);

/// What a check reads to tell whether world `C` is drawn: whether the
/// renderer is ready, and the chunks of the world.
#[derive(bevy::ecs::system::SystemParam)]
struct Drawn<'w, 's, C: VoxelWorldConfig> {
    renderer_ready: Res<'w, RendererReady>,
    chunks: Query<'w, 's, &'static Chunk<C>>,
}

impl<C: VoxelWorldConfig> Drawn<'_, '_, C> {
    /// Returns whether the renderer is ready and the world has chunks, each of
    /// them `ready`.
    fn all(&self, ready: impl Fn(&Chunk<C>) -> bool) -> bool {
        self.renderer_ready.0.load(Ordering::Relaxed)
            && !self.chunks.is_empty()
            && self.chunks.iter().all(ready)
    }
}

/// Sets [`RendererReady`] once every pipeline but those Bevy specialized for
/// a material's meshes has compiled.
fn follow_renderer_ready(
    ready: Res<RendererReady>,
    pipelines: Res<PipelineCache>,
    main_pass: Res<SpecializedMaterialPipelineCache>,
    prepass: Res<SpecializedPrepassMaterialPipelineCache>,
    shadows: Res<SpecializedShadowMaterialPipelineCache>,
) {
    if ready.0.load(Ordering::Relaxed) {
        return;
    }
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

#[derive(Resource)]
struct CheckPlan {
    target: Handle<Image>,
    /// The checks this run makes, in order.
    checks: Vec<&'static Check>,
    next: usize,
    moved_at_frame: u32,
    /// The last frame on which a chunk wasn't Ready or light hadn't settled.
    last_busy_frame: u32,
    /// The last frame on which a chunk wasn't Ready, or none was spawned, or
    /// Bevy hadn't compiled its own pipelines.
    last_unready_frame: u32,
    frame: u32,
    waiting: bool,
    failed: bool,
    /// Frames judged so far while switching the slot lamps.
    switched: u32,
    /// Pictures of the switching frames not yet judged, and how many failed.
    shots_out: u32,
    shots_failed: u32,
    /// Whether the check of the first flip has given the colour rooms' lamps
    /// their colours, which `follow_plan_settings` gives the world.
    lamps_colored: bool,
    /// Where to save the pictures, if anywhere.
    directory: Option<std::path::PathBuf>,
    /// The light settings for this check, which `follow_plan_settings` gives the
    /// world.
    rendering: LightRenderSettings,
    /// The precision the current check wants, which `follow_plan_settings` gives
    /// the world.
    precision: LightPrecision,
}

/// Runs the checks with sky light off, then with it on, then with sky fill
/// under sky openness, then those of the sky fill worlds under each model,
/// each in a page load of its own in the browser.
#[cfg(target_arch = "wasm32")]
fn check() {
    error!(
        "in the browser, run ?check-sky-off, ?check-sky-on, ?check-sky-openness, \
         ?check-fill-paths, ?check-fill-openness, ?check-color, ?check-first-flip, \
         ?check-multiplied, ?check-sky-color, ?check-reflections, ?check-materials and \
         ?check-sub-grid, each in a page load"
    );
}

/// Runs the checks with sky light off, then with it on, then with sky fill
/// under sky openness, then those of the sky fill worlds under each model,
/// each in a process of its own, since a world's sky rule is read once.
#[cfg(not(target_arch = "wasm32"))]
fn check() {
    let mut failed = false;
    let mut parts = vec![
        "sky-off",
        "sky-on",
        "sky-openness",
        "fill-paths",
        "fill-openness",
        "color",
        "first-flip",
        "multiplied",
        "sky-color",
        "reflections",
        "materials",
        "oit",
    ];
    if cfg!(feature = "sub_grids") {
        parts.push("sub-grid");
    }
    for sky in parts {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .arg(format!("check-{sky}"))
            .args(std::env::args().skip(2))
            .status()
            .unwrap();
        failed |= !status.success();
    }
    if failed {
        std::process::exit(1);
    }
}

/// Runs the checks with sky light on or off, or those with sky fill under sky
/// openness.
fn check_part(sky: bool, openness: bool) {
    let checks: Vec<&'static Check> = if openness {
        OPENNESS_CHECKS.iter().collect()
    } else {
        CHECKS.iter().filter(|check| check.sky == sky).collect()
    };
    run_check_app(
        CaveWorld {
            check_sky: Some(sky),
            check_openness: openness,
            ..default()
        },
        checks,
    );
}

/// Runs the checks of the sky fill worlds with sky fill under `fill`, named
/// `model` in the checks and their files.
fn check_fill_part(model: &'static str, fill: SkyFill) {
    run_check_app(
        CaveWorld {
            check_sky: Some(true),
            check_fill: Some(fill),
            ..default()
        },
        fill_checks(model),
    );
}

/// Runs the checks of light colour, in a world coloured from startup with
/// sky light off. The clear colour is blue, so a chunk that doesn't draw shows
/// as blue in the red room.
fn check_color_part() {
    run_check_app(
        CaveWorld {
            check_sky: Some(false),
            check_color: true,
            ..default()
        },
        COLOR_CHECKS.iter().collect(),
    );
}

/// Runs the checks of a running world's first flip to light colour, with sky
/// light off. The clear colour is blue, so a chunk that doesn't draw shows as
/// blue in the red room.
fn check_first_flip_part() {
    run_check_app(
        CaveWorld {
            check_sky: Some(false),
            check_color: true,
            white_lamps: true,
            ..default()
        },
        FIRST_FLIP_CHECKS.iter().collect(),
    );
}

/// Runs the check of sub-grid faces, in a world coloured from startup with
/// sky light off. Without the `sub_grids` feature it fails, since the world
/// can't hold a sub-grid.
fn check_sub_grid_part() {
    if !cfg!(feature = "sub_grids") {
        report!("FAIL check-sub-grid needs the sub_grids feature");
        std::process::exit(1);
    }
    run_check_app(
        CaveWorld {
            check_sky: Some(false),
            check_color: true,
            check_sub_grid: true,
            ..default()
        },
        SUB_GRID_CHECKS.iter().collect(),
    );
}

fn run_check_app(world: CaveWorld, checks: Vec<&'static Check>) {
    let check_color = world.check_color;
    let check_sub_grid = world.check_sub_grid;
    let white_lamps = world.white_lamps;
    let clear = if world.check_color {
        Color::srgb(0.0, 0.0, 1.0)
    } else {
        ClearColor::default().0
    };
    let mut app = App::new();
    app.insert_resource(ClearColor(clear))
        .add_plugins(plugins_without_window());
    if arguments()
        .iter()
        .any(|argument| argument == "material=standard")
    {
        app.add_plugins(
            VoxelWorldPlugin::with_config(world)
                .with_material(StandardMaterial::default()),
        );
    } else {
        app.add_plugins(VoxelWorldPlugin::with_config(world));
    }
    app.init_resource::<Pictures>()
        .add_systems(
            Startup,
            move |commands: Commands, images: ResMut<Assets<Image>>| {
                setup_check(commands, images, checks.clone())
            },
        )
        .add_systems(Update, (run_checks, follow_plan_settings).chain());
    let renderer_ready = RendererReady::default();
    app.insert_resource(renderer_ready.clone());
    app.sub_app_mut(RenderApp)
        .insert_resource(renderer_ready)
        .add_systems(Render, follow_renderer_ready.in_set(RenderSystems::Cleanup));
    // The sub-grid check's camera never reaches the colour rooms.
    if check_color && !white_lamps && !check_sub_grid {
        app.add_systems(Update, colour_rooms_take_colour_slots.before(run_checks));
    }
    #[cfg(feature = "sub_grids")]
    if check_sub_grid {
        app.add_systems(Update, spawn_plate.before(run_checks));
    }
    app.run();
}

/// Spawns the sub-grid check's plate of stone at [`plate_pose`], once.
#[cfg(feature = "sub_grids")]
fn spawn_plate(mut voxel_world: VoxelWorld<CaveWorld>, mut spawned: Local<bool>) {
    if std::mem::replace(&mut *spawned, true) {
        return;
    }
    let plate = voxel_world.spawn_sub_grid(plate_pose());
    let mut grid = voxel_world.grid_mut(Grid::SubGrid(plate)).unwrap();
    for x in 0..PLATE.x {
        for z in 0..PLATE.z {
            grid.set_voxel(IVec3::new(x, 0, z), WorldVoxel::Solid(STONE));
        }
    }
}

/// Once every check has judged its picture, checks that chunks took a colour
/// slot at least once for each colour room and the red and green mixing
/// room, so that the colour checks read light colours from colour slots, and
/// that the colour texture grew by copying at least once.
/// Only the chunks near the camera are loaded, so each room's chunk takes
/// one as the camera reaches it.
fn colour_rooms_take_colour_slots(world: &mut World, mut done: Local<bool>) {
    let plan = world.resource::<CheckPlan>();
    if *done || plan.next != plan.checks.len() || plan.waiting {
        return;
    }
    *done = true;
    let stats = bevy_voxel_world::light_bench::light_stats::<CaveWorld>(world);
    let taken = stats.as_ref().map_or(0, |stats| stats.color_allocations);
    let wanted = COLOR_ROOMS.len() as u64 + 1;
    let name = "the colour rooms and the mixing room take colour slots";
    if taken >= wanted {
        report!("PASS {name}: {taken} taken");
    } else {
        report!("FAIL {name}: {taken} taken, of {wanted}");
        world.resource_mut::<CheckPlan>().failed = true;
    }
    let copies = stats.map_or(0, |stats| stats.color_growth_copies);
    let name = "the colour texture grows by copying its colours on the GPU";
    if copies > 0 {
        report!("PASS {name}: {copies} times");
    } else {
        report!("FAIL {name}: it never did, so the colour checks didn't cover it");
        world.resource_mut::<CheckPlan>().failed = true;
    }
}

/// A check of each shot of each sky fill world under the model named
/// `model`: one asserting exact black where the shot sees only a space
/// sealed from the sky, and one taking the picture for a person to judge
/// elsewhere.
fn fill_checks(model: &'static str) -> Vec<&'static Check> {
    let mut checks = Vec::new();
    for (index, scene) in FILL_SCENES.into_iter().enumerate() {
        let origin = fill_world_at(index).as_vec3();
        for shot in scene.shots() {
            let camera: &'static FixedCamera = Box::leak(Box::new(FixedCamera {
                position: shot.at + origin,
                look_at: shot.target + origin,
            }));
            let check = settled_check(
                leak(format!(
                    "{} {} under {model}{}",
                    scene.name(),
                    shot.name,
                    if shot.sealed { " is exactly black" } else { "" }
                )),
                leak(format!("fill_{model}_{}_{}.png", scene.name(), shot.name)),
                true,
                camera,
                true,
                None,
                if shot.sealed {
                    pocket_is_black
                } else {
                    lit_share
                },
            );
            checks.push(&*Box::leak(Box::new(check)));
        }
    }
    checks
}

fn leak(text: String) -> &'static str {
    Box::leak(text.into_boxed_str())
}

/// Passes, noting how many of `image`'s pixels aren't black and the mean of
/// their brightest channels, for a picture a person judges.
fn lit_share(
    image: &Image,
    _: &Camera,
    _: &GlobalTransform,
    _: Option<&Image>,
) -> Result<String, String> {
    let data = image.data.as_ref().ok_or("no pixels")?;
    let pixels = data.as_chunks::<4>().0;
    let brightest: Vec<u8> = pixels
        .iter()
        .map(|pixel| pixel[0].max(pixel[1]).max(pixel[2]))
        .collect();
    let lit = brightest.iter().filter(|level| **level > 0).count();
    let mean =
        brightest.iter().map(|level| *level as f64).sum::<f64>() / pixels.len() as f64;
    Ok(format!(
        "{lit} of {} pixels lit, mean brightest channel {mean:.1}",
        pixels.len()
    ))
}

/// Gives the world the render settings the current check wants.
fn follow_plan_settings(plan: Res<CheckPlan>, mut world: ResMut<CaveWorld>) {
    if plan.lamps_colored && world.white_lamps {
        world.white_lamps = false;
    }
    if world.rendering != plan.rendering {
        world.rendering = plan.rendering.clone();
    }
    if world.precision != plan.precision {
        world.precision = plan.precision;
    }
}

fn setup_check(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    checks: Vec<&'static Check>,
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
        transform_of(checks[0].camera),
        VoxelWorldCamera::<CaveWorld>::default(),
    ));
    add_lights(&mut commands);
    commands.insert_resource(CheckPlan {
        target,
        checks,
        next: 0,
        moved_at_frame: 0,
        last_busy_frame: 0,
        last_unready_frame: 0,
        frame: 0,
        waiting: false,
        failed: false,
        switched: 0,
        shots_out: 0,
        shots_failed: 0,
        lamps_colored: false,
        directory: arguments()
            .get(1)
            .filter(|argument| !argument.contains('='))
            .map(Into::into),
        rendering: LightRenderSettings::default(),
        precision: LightPrecision::Steps16,
    });
}

/// Moves to each check's camera, waits for the world to settle there, and
/// judges a screenshot.
fn run_checks(
    mut commands: Commands,
    mut plan: ResMut<CheckPlan>,
    mut cameras: Query<
        (&mut Transform, &Camera, &GlobalTransform),
        With<VoxelWorldCamera<CaveWorld>>,
    >,
    mut suns: Query<&mut DirectionalLight>,
    drawn: Drawn<CaveWorld>,
    mut voxel_world: VoxelWorld<CaveWorld>,
    mut exit: MessageWriter<AppExit>,
) {
    plan.frame += 1;
    let frame = plan.frame;
    let unready =
        !drawn.all(|chunk| chunk_status(&voxel_world, chunk) == Some(ChunkStatus::Ready));
    if unready {
        plan.last_unready_frame = frame;
    }
    if unready || !voxel_world.light_is_settled() {
        plan.last_busy_frame = frame;
    }
    if plan.waiting {
        return;
    }
    let Some(check) = plan.checks.get(plan.next).copied() else {
        if plan.next == plan.checks.len() {
            plan.next += 1;
            if plan.failed {
                report!("Some checks FAILED");
            } else {
                report!("All checks passed");
            }
        }
        exit.write(if plan.failed {
            AppExit::error()
        } else {
            AppExit::Success
        });
        return;
    };
    let (mut transform, camera, global) = cameras.single_mut().unwrap();
    let wanted = transform_of(check.camera);
    let shadow_maps_wrong = suns
        .iter()
        .any(|sun| sun.shadow_maps_enabled != check.shadow_maps);
    let rendering = (check.rendering)();
    if *transform != wanted
        || shadow_maps_wrong
        || plan.rendering != rendering
        || plan.precision != check.precision
    {
        *transform = wanted;
        plan.rendering = rendering;
        plan.precision = check.precision;
        for mut sun in &mut suns {
            sun.shadow_maps_enabled = check.shadow_maps;
        }
        plan.moved_at_frame = frame;
        if check.switches_lamps {
            carve_slot_rooms(&mut voxel_world);
            switch_lamps(&mut voxel_world, true);
        }
        return;
    }
    if check.flips_color && plan.switched > 0 {
        flip_and_judge(&mut commands, &mut plan, check.name);
        return;
    }
    if check.switches_lamps && plan.switched > 0 {
        switch_and_judge(&mut commands, &mut plan, &mut voxel_world, check.name);
        return;
    }
    let waited = frame - plan.moved_at_frame;
    let quiet = frame - plan.last_busy_frame.max(plan.moved_at_frame);
    // A change in rendering shows on the next frame, with no waiting, and a check of
    // the first frame every chunk is ready waits for nothing more.
    let ready = check.first_ready && plan.last_unready_frame < frame;
    if !check.next_frame && !ready && !(quiet >= 60 && waited >= 120) {
        if waited >= 3600 {
            report!("FAIL {}: the world never settled", check.name);
            plan.failed = true;
            plan.next += 1;
        }
        return;
    }

    if check.flips_color {
        flip_and_judge(&mut commands, &mut plan, check.name);
        return;
    }
    if check.switches_lamps {
        switch_and_judge(&mut commands, &mut plan, &mut voxel_world, check.name);
        return;
    }

    plan.waiting = true;
    let (camera, global) = (camera.clone(), *global);
    let (name, file, earlier, judge) =
        (check.name, check.file, check.earlier, check.judge);
    let mut screenshot = commands.spawn(Screenshot::image(plan.target.clone()));
    if let Some(directory) = &plan.directory {
        std::fs::create_dir_all(directory).unwrap();
        screenshot.observe(save_to_disk(directory.join(check.file)));
    }
    screenshot.observe(
        move |captured: On<ScreenshotCaptured>,
              mut plan: ResMut<CheckPlan>,
              mut pictures: ResMut<Pictures>| {
            let earlier = earlier.and_then(|file| pictures.0.get(file));
            match judge(&captured.image, &camera, &global, earlier) {
                Ok(note) => report!("PASS {name}: {note}"),
                Err(note) => {
                    report!("FAIL {name}: {note}");
                    plan.failed = true;
                }
            }
            pictures.0.insert(file, captured.image.clone());
            plan.waiting = false;
            plan.next += 1;
        },
    );
}

/// Where `chunk` is in the chunk lifecycle, in its own grid.
fn chunk_status(
    voxel_world: &VoxelWorld<CaveWorld>,
    chunk: &Chunk<CaveWorld>,
) -> Option<ChunkStatus> {
    #[cfg(feature = "sub_grids")]
    return voxel_world.grid(chunk.grid())?.chunk_state(chunk.key());
    #[cfg(not(feature = "sub_grids"))]
    voxel_world.chunk_state(chunk.key())
}

/// Whether `image` matches the earlier check's picture, within one step of
/// rounding in each channel.
fn matches_earlier(
    image: &Image,
    _: &Camera,
    _: &GlobalTransform,
    earlier: Option<&Image>,
) -> Result<String, String> {
    let data = image.data.as_ref().ok_or("no pixels")?;
    let earlier = earlier
        .and_then(|earlier| earlier.data.as_ref())
        .ok_or("no earlier picture")?;
    let differing = data
        .iter()
        .zip(earlier)
        .filter(|(now, before)| now.abs_diff(**before) > 1)
        .count();
    if differing == 0 {
        Ok(format!("{} pixels as before", data.len() / 4))
    } else {
        Err(format!("{differing} channels differ by more than 1"))
    }
}

/// Switches the slot lamps every few frames and judges a picture of every
/// frame black, then moves on once every picture is judged.
fn switch_and_judge(
    commands: &mut Commands,
    plan: &mut CheckPlan,
    voxel_world: &mut VoxelWorld<CaveWorld>,
    name: &'static str,
) {
    if plan.switched < SWITCHED_FRAMES {
        if plan.switched.is_multiple_of(SWITCH_EVERY) {
            let lit_room = (plan.switched / SWITCH_EVERY) % 2 == 1;
            switch_lamps(voxel_world, lit_room);
        }
        plan.switched += 1;
        plan.shots_out += 1;
        let frame = plan.switched;
        commands
            .spawn(Screenshot::image(plan.target.clone()))
            .observe(
                move |captured: On<ScreenshotCaptured>, mut plan: ResMut<CheckPlan>| {
                    plan.shots_out -= 1;
                    if let Err(note) = pocket_is_black(
                        &captured.image,
                        &Camera::default(),
                        &GlobalTransform::default(),
                        None,
                    ) {
                        report!("  frame {frame}: {note}");
                        plan.shots_failed += 1;
                    }
                },
            );
        return;
    }
    if plan.shots_out > 0 {
        return;
    }
    if plan.shots_failed == 0 {
        report!("PASS {name}: {SWITCHED_FRAMES} frames black");
    } else {
        report!(
            "FAIL {name}: {} of {SWITCHED_FRAMES} frames weren't black",
            plan.shots_failed
        );
        plan.failed = true;
    }
    plan.next += 1;
}

/// Whether `image` differs from the earlier check's picture in at least 0.1% of
/// its channels by more than one step of rounding.
fn differs_from_earlier(
    image: &Image,
    _: &Camera,
    _: &GlobalTransform,
    earlier: Option<&Image>,
) -> Result<String, String> {
    let data = image.data.as_ref().ok_or("no pixels")?;
    let earlier = earlier
        .and_then(|earlier| earlier.data.as_ref())
        .ok_or("no earlier picture")?;
    let differing = data
        .iter()
        .zip(earlier)
        .filter(|(now, before)| now.abs_diff(**before) > 1)
        .count();
    let note = format!("{differing} channels differ by more than 1");
    if differing * 1000 >= data.len() {
        Ok(note)
    } else {
        Err(note)
    }
}

/// How many frames the check of the first flip judges, from the frame of the
/// flip on.
const FLIPPED_FRAMES: u32 = 30;

/// Gives the colour rooms' lamps their colours, and judges a picture of that
/// frame and of each frame after it, until [`FLIPPED_FRAMES`] are judged.
fn flip_and_judge(commands: &mut Commands, plan: &mut CheckPlan, name: &'static str) {
    if plan.switched < FLIPPED_FRAMES {
        plan.lamps_colored = true;
        plan.switched += 1;
        plan.shots_out += 1;
        let frame = plan.switched;
        let mut screenshot = commands.spawn(Screenshot::image(plan.target.clone()));
        if frame == 1 {
            if let Some(directory) = &plan.directory {
                std::fs::create_dir_all(directory).unwrap();
                screenshot.observe(save_to_disk(directory.join("first_flip_frame.png")));
            }
        }
        screenshot.observe(
            move |captured: On<ScreenshotCaptured>, mut plan: ResMut<CheckPlan>| {
                plan.shots_out -= 1;
                if let Err(note) = draws_every_chunk(
                    &captured.image,
                    &Camera::default(),
                    &GlobalTransform::default(),
                    None,
                ) {
                    report!("  frame {frame}: {note}");
                    plan.shots_failed += 1;
                }
            },
        );
        return;
    }
    if plan.shots_out > 0 {
        return;
    }
    if plan.shots_failed == 0 {
        report!("PASS {name}: {FLIPPED_FRAMES} frames drew every chunk");
    } else {
        report!(
            "FAIL {name}: {} of {FLIPPED_FRAMES} frames showed the clear colour",
            plan.shots_failed
        );
        plan.failed = true;
    }
    plan.switched = 0;
    plan.shots_failed = 0;
    plan.next += 1;
}

/// Whether no pixel of `image` is the blue clear colour, so every chunk in
/// view drew, and at least a tenth of its pixels are lit.
fn draws_every_chunk(
    image: &Image,
    camera: &Camera,
    global: &GlobalTransform,
    earlier: Option<&Image>,
) -> Result<String, String> {
    let data = image.data.as_ref().ok_or("no pixels")?;
    let clear = data
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|pixel| pixel[..3] == [0, 0, 255])
        .count();
    let rendered = renders(image, camera, global, earlier)?;
    if clear == 0 {
        Ok(rendered)
    } else {
        Err(format!("{clear} pixels show the clear colour, {rendered}"))
    }
}

/// Whether at least a tenth of `image`'s pixels aren't black.
fn renders(
    image: &Image,
    _: &Camera,
    _: &GlobalTransform,
    _: Option<&Image>,
) -> Result<String, String> {
    let data = image.data.as_ref().ok_or("no pixels")?;
    let pixels = data.as_chunks::<4>().0;
    let lit = pixels
        .iter()
        .filter(|pixel| pixel[0] != 0 || pixel[1] != 0 || pixel[2] != 0)
        .count();
    let note = format!("{lit} of {} pixels lit", pixels.len());
    if lit * 10 >= pixels.len() {
        Ok(note)
    } else {
        Err(note)
    }
}

fn renders_and_differs(
    image: &Image,
    camera: &Camera,
    global: &GlobalTransform,
    earlier: Option<&Image>,
) -> Result<String, String> {
    let rendered = renders(image, camera, global, earlier)?;
    let differs = differs_from_earlier(image, camera, global, earlier)?;
    Ok(format!("{rendered}, {differs}"))
}

/// Whether the dim lamp's glow changed from the earlier picture, and it still
/// glows less than the bright lamp.
fn glow_changes_and_scales(
    image: &Image,
    camera: &Camera,
    global: &GlobalTransform,
    earlier: Option<&Image>,
) -> Result<String, String> {
    let earlier = earlier.ok_or("no earlier picture")?;
    let top = Vec3::new(0.5, 1.0, 0.5);
    let bright = brightness_at(image, camera, global, BRIGHT_LAMP_AT.as_vec3() + top)?;
    let dim = brightness_at(image, camera, global, DIM_LAMP_AT.as_vec3() + top)?;
    let dim_before = brightness_at(earlier, camera, global, DIM_LAMP_AT.as_vec3() + top)?;
    let note = format!(
        "bright lamp {bright}, dim lamp {dim}, dim lamp before the change {dim_before}"
    );
    if dim > 0 && dim < bright && dim != dim_before {
        Ok(note)
    } else {
        Err(note)
    }
}

/// Whether every pixel of `image` holds exactly 0 in each channel `missing`
/// names, and at least a tenth of its pixels are lit.
fn only_in(image: &Image, missing: [bool; 3]) -> Result<String, String> {
    let data = image.data.as_ref().ok_or("no pixels")?;
    let pixels = data.as_chunks::<4>().0;
    let wrong = pixels
        .iter()
        .filter(|pixel| (0..3).any(|channel| missing[channel] && pixel[channel] != 0))
        .count();
    let lit = pixels
        .iter()
        .filter(|pixel| pixel[0] != 0 || pixel[1] != 0 || pixel[2] != 0)
        .count();
    let note = format!(
        "{wrong} pixels show a missing component, {lit} of {} lit",
        pixels.len()
    );
    if wrong == 0 && lit * 10 >= pixels.len() {
        Ok(note)
    } else {
        Err(note)
    }
}

fn only_red(
    image: &Image,
    _: &Camera,
    _: &GlobalTransform,
    _: Option<&Image>,
) -> Result<String, String> {
    only_in(image, [false, true, true])
}

fn only_green(
    image: &Image,
    _: &Camera,
    _: &GlobalTransform,
    _: Option<&Image>,
) -> Result<String, String> {
    only_in(image, [true, false, true])
}

fn only_blue(
    image: &Image,
    _: &Camera,
    _: &GlobalTransform,
    _: Option<&Image>,
) -> Result<String, String> {
    only_in(image, [true, true, false])
}

/// Whether each pixel's brightest channel matches the earlier picture's,
/// the same room lit white, within two steps at it or a pixel beside it,
/// and the red and green pools meet somewhere in the picture. A pixel in
/// 10,000 may miss, where an edge's or a seam's pixel blends with what's
/// behind it in one picture and not the other.
///
/// The room's stone is grey, so a pixel's brightest channel is the
/// brightness of its light whatever its light colour, which mixing scales
/// back to a brightest component of 1.
fn mixing_never_darkens(
    image: &Image,
    _: &Camera,
    _: &GlobalTransform,
    earlier: Option<&Image>,
) -> Result<String, String> {
    let data = image.data.as_ref().ok_or("no pixels")?;
    let earlier = earlier
        .and_then(|earlier| earlier.data.as_ref())
        .ok_or("no earlier picture")?;
    let pixels = data.as_chunks::<4>().0;
    let white = earlier.as_chunks::<4>().0;
    let brightest = |pixel: &[u8; 4]| pixel[0].max(pixel[1]).max(pixel[2]);
    let (width, height) = (WIDTH as usize, HEIGHT as usize);
    let mut darker = 0;
    let mut worst = 0;
    for (index, pixel) in pixels.iter().enumerate() {
        let (x, y) = (index % width, index / width);
        // The rooms lie at different places in the world, so a few pixels
        // of a texture's edges or a mesh's seams land one pixel apart.
        let off = (y.saturating_sub(1)..(y + 2).min(height))
            .flat_map(|y| (x.saturating_sub(1)..(x + 2).min(width)).map(move |x| (x, y)))
            .map(|(x, y)| brightest(pixel).abs_diff(brightest(&white[y * width + x])))
            .min()
            .unwrap_or(u8::MAX);
        worst = worst.max(off);
        if off > 2 {
            darker += 1;
        }
    }
    // Where the pools meet, a pixel shows both red and green, at least half
    // as much of the dimmer as of the brighter.
    let yellow = pixels
        .iter()
        .filter(|pixel| {
            let (red, green) = (pixel[0] as u16, pixel[1] as u16);
            pixel[2] == 0 && red.min(green) * 2 >= red.max(green) && red > 8
        })
        .count();
    let note = format!(
        "{darker} pixels off by more than 2 in their brightest channel, at most {worst}; \
         {yellow} of {} pixels yellow",
        pixels.len()
    );
    if darker * 10_000 <= pixels.len() && yellow * 20 >= pixels.len() {
        Ok(note)
    } else {
        Err(note)
    }
}

/// Samples of the plate's top face per voxel, along the line
/// [`plate_blends_without_a_seam`] reads.
const PLATE_SAMPLES_PER_VOXEL: usize = 8;

/// The largest step in hue between two samples next to each other along the
/// plate that passes as smooth. Hue turns fastest where the two lamps' light
/// is equally bright, halfway between them, a little under this.
const PLATE_SEAM: f32 = 0.08;

/// Whether the top face of the sub-grid check's plate turns from red to green
/// along its length with no seam. It reads the hue as green's share of red
/// and green, along the middle of the face from end to end, and wants:
///
/// - below 0.25 at the red end and above 0.75 at the green end;
/// - no step between samples next to each other above [`PLATE_SEAM`];
/// - the step across the boundary between the world's chunks at most twice
///   the largest step within a voxel on either side of it, so a seam there
///   shows even where it's smaller than the steepest smooth step.
///
/// The plate's stone is grey, so its pixels' hue is the light's. The plate is
/// dimly lit, so its pixels' channels are small and hue moves in uneven
/// steps from sample to sample, many of them 0, which the window of a voxel
/// either side evens out.
fn plate_blends_without_a_seam(
    image: &Image,
    camera: &Camera,
    global: &GlobalTransform,
    _: Option<&Image>,
) -> Result<String, String> {
    let data = image.data.as_ref().ok_or("no pixels")?;
    let pose = plate_pose();
    let samples = PLATE.x as usize * PLATE_SAMPLES_PER_VOXEL;
    let mut hues = Vec::with_capacity(samples);
    let mut chunks = Vec::with_capacity(samples);
    for sample in 0..samples {
        let along = (sample as f32 + 0.5) / PLATE_SAMPLES_PER_VOXEL as f32;
        let point = pose.transform_point(Vec3::new(along, 1.0, PLATE.z as f32 / 2.0));
        let at = camera
            .world_to_viewport(global, point)
            .map_err(|error| format!("{point} isn't in view: {error:?}"))?;
        let (x, y) = (at.x as usize, at.y as usize);
        if x >= WIDTH as usize || y >= HEIGHT as usize {
            return Err(format!("{point} is outside the picture"));
        }
        let index = (y * WIDTH as usize + x) * 4;
        let (red, green) = (data[index] as f32, data[index + 1] as f32);
        if red + green == 0.0 {
            return Err(format!("the plate is black at sample {sample}"));
        }
        hues.push(green / (red + green));
        chunks.push((point.x / 32.0).floor() as i32);
    }
    let steps: Vec<f32> = hues
        .windows(2)
        .map(|pair| (pair[1] - pair[0]).abs())
        .collect();
    let (most, at) = steps.iter().enumerate().fold((0.0, 0), |most, (at, step)| {
        if *step > most.0 {
            (*step, at)
        } else {
            most
        }
    });
    let boundary = chunks
        .windows(2)
        .position(|pair| pair[0] != pair[1])
        .filter(|at| {
            *at >= PLATE_SAMPLES_PER_VOXEL && *at + PLATE_SAMPLES_PER_VOXEL < steps.len()
        })
        .ok_or("the plate doesn't cross a chunk boundary")?;
    let across = steps[boundary];
    let beside = steps
        [boundary - PLATE_SAMPLES_PER_VOXEL..=boundary + PLATE_SAMPLES_PER_VOXEL]
        .iter()
        .enumerate()
        .filter(|(at, _)| *at != PLATE_SAMPLES_PER_VOXEL)
        .fold(0.0f32, |most, (_, step)| most.max(*step));
    let (first, last) = (hues[0], hues[samples - 1]);
    let note = format!(
        "hue {first:.2} at the red end, {last:.2} at the green end; at most {most:.3} \
         between samples, after sample {at} of {samples}; {across:.3} across the chunk \
         boundary after sample {boundary}, at most {beside:.3} within a voxel of it"
    );
    if first < 0.25 && last > 0.75 && most <= PLATE_SEAM && across <= 2.0 * beside + 0.005
    {
        Ok(note)
    } else {
        Err(note)
    }
}

/// The channels of the pixel where the middle of the top face of the green
/// colour room's lamp shows.
fn green_lamp_top(
    image: &Image,
    camera: &Camera,
    global: &GlobalTransform,
) -> Result<[u8; 3], String> {
    let data = image.data.as_ref().ok_or("no pixels")?;
    let lamp = COLOR_ROOMS[1].1 * 32 + COLOR_LAMP;
    let point = lamp.as_vec3() + Vec3::new(0.5, 1.0, 0.5);
    let at = camera
        .world_to_viewport(global, point)
        .map_err(|error| format!("{point} isn't in view: {error:?}"))?;
    let (x, y) = (
        (at.x as usize).min(WIDTH as usize - 1),
        (at.y as usize).min(HEIGHT as usize - 1),
    );
    let index = (y * WIDTH as usize + x) * 4;
    Ok([data[index], data[index + 1], data[index + 2]])
}

/// Whether the green lamp's top face shows red or blue, from its base colour.
fn green_lamp_untinted(
    image: &Image,
    camera: &Camera,
    global: &GlobalTransform,
    _: Option<&Image>,
) -> Result<String, String> {
    let top = green_lamp_top(image, camera, global)?;
    let note = format!("the lamp's top face shows {top:?}");
    if top[0] > 0 || top[2] > 0 {
        Ok(note)
    } else {
        Err(note)
    }
}

/// Whether the green lamp's top face shows green alone, where the earlier
/// picture showed something else.
fn green_lamp_tinted(
    image: &Image,
    camera: &Camera,
    global: &GlobalTransform,
    earlier: Option<&Image>,
) -> Result<String, String> {
    let earlier = earlier.ok_or("no earlier picture")?;
    let top = green_lamp_top(image, camera, global)?;
    let before = green_lamp_top(earlier, camera, global)?;
    let note = format!("the lamp's top face shows {top:?}, and before {before:?}");
    if top[0] == 0 && top[2] == 0 && top[1] > 0 && top != before {
        Ok(note)
    } else {
        Err(note)
    }
}

fn pocket_is_black(
    image: &Image,
    _: &Camera,
    _: &GlobalTransform,
    _: Option<&Image>,
) -> Result<String, String> {
    let data = image.data.as_ref().ok_or("no pixels")?;
    let lit = data
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|pixel| pixel[0] != 0 || pixel[1] != 0 || pixel[2] != 0)
        .count();
    if lit == 0 {
        Ok(format!("{} pixels at 0", data.len() / 4))
    } else {
        Err(format!("{lit} pixels aren't black"))
    }
}

/// The brightest channel of the pixels around where `point` shows.
fn brightness_at(
    image: &Image,
    camera: &Camera,
    global: &GlobalTransform,
    point: Vec3,
) -> Result<u8, String> {
    let data = image.data.as_ref().ok_or("no pixels")?;
    let at = camera
        .world_to_viewport(global, point)
        .map_err(|error| format!("{point} isn't in view: {error:?}"))?;
    let (x, y) = (at.x as i32, at.y as i32);
    let mut brightest = 0;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let (px, py) = (
                (x + dx).clamp(0, WIDTH as i32 - 1),
                (y + dy).clamp(0, HEIGHT as i32 - 1),
            );
            let index = (py as usize * WIDTH as usize + px as usize) * 4;
            brightest = brightest
                .max(data[index])
                .max(data[index + 1])
                .max(data[index + 2]);
        }
    }
    Ok(brightest)
}

fn dim_lamp_glows(
    image: &Image,
    camera: &Camera,
    global: &GlobalTransform,
    _: Option<&Image>,
) -> Result<String, String> {
    // The middle of each lamp's top face.
    let top = Vec3::new(0.5, 1.0, 0.5);
    let bright = brightness_at(image, camera, global, BRIGHT_LAMP_AT.as_vec3() + top)?;
    let dim = brightness_at(image, camera, global, DIM_LAMP_AT.as_vec3() + top)?;
    let note = format!("bright lamp {bright}, dim lamp at level {DIM_LEVEL} {dim}");
    if dim > 16 && dim < bright {
        Ok(note)
    } else {
        Err(note)
    }
}

/// Samples of the lamp room's floor per voxel, along the line the pool edge
/// checks read.
const POOL_SAMPLES_PER_VOXEL: usize = 8;

/// The linear brightness of the lamp room's floor along the line from beside
/// the bright lamp west to near the wall, eight samples per voxel, read from
/// the brightest channel of the pixels around each.
fn pool_profile(
    image: &Image,
    camera: &Camera,
    global: &GlobalTransform,
) -> Result<Vec<f32>, String> {
    let start = BRIGHT_LAMP_AT.x as f32 - 6.5;
    let floor = LAMP_ROOM.min[1] as f32;
    let z = BRIGHT_LAMP_AT.z as f32 + 0.5;
    (0..12 * POOL_SAMPLES_PER_VOXEL)
        .map(|sample| {
            let x = start - sample as f32 / POOL_SAMPLES_PER_VOXEL as f32;
            let srgb = brightness_at(image, camera, global, Vec3::new(x, floor, z))?;
            Ok(Srgba::gamma_function(srgb as f32 / 255.0))
        })
        .collect()
}

/// How far the floor's brightness drops where the pool goes black, as a share
/// of the brightness two voxels further in, with the samples' note.
fn pool_edge_step(
    image: &Image,
    camera: &Camera,
    global: &GlobalTransform,
) -> Result<(f32, String), String> {
    let profile = pool_profile(image, camera, global)?;
    let black = profile
        .iter()
        .position(|brightness| *brightness == 0.0)
        .ok_or("the pool reaches the end of the line")?;
    let inside = 2 * POOL_SAMPLES_PER_VOXEL;
    if black <= inside {
        return Err(format!("the floor is black {black} samples from the lamp"));
    }
    let last = profile[black - 1];
    let further_in = profile[black - 1 - inside];
    if profile[black..].iter().any(|brightness| *brightness > 0.0) {
        return Err("the floor lights again past the pool's edge".into());
    }
    let share = last / further_in;
    Ok((
        share,
        format!(
            "black from sample {black}; the last lit sample is {:.0}% of the floor \
             two voxels further in",
            share * 100.0
        ),
    ))
}

/// Whether the lamp room's floor fades smoothly into black at the edge of the
/// bright lamp's pool: its last lit sample is far dimmer than the floor two
/// voxels further in.
fn pool_fades_out(
    image: &Image,
    camera: &Camera,
    global: &GlobalTransform,
    _: Option<&Image>,
) -> Result<String, String> {
    let (share, note) = pool_edge_step(image, camera, global)?;
    if share <= 0.25 {
        Ok(note)
    } else {
        Err(note)
    }
}

/// Whether the lamp room's floor drops into black in a step at the edge of
/// the bright lamp's pool, which shows [`pool_fades_out`] tells the two apart.
fn pool_ends_in_a_step(
    image: &Image,
    camera: &Camera,
    global: &GlobalTransform,
    _: Option<&Image>,
) -> Result<String, String> {
    let (share, note) = pool_edge_step(image, camera, global)?;
    if share > 0.25 {
        Ok(note)
    } else {
        Err(note)
    }
}

// --- The relight budget ------------------------------------------------------

/// Where the budget mode digs: a single voxel at the top of each column, then
/// a ball around the top of the last.
const BUDGET_SITES: [[i32; 2]; 6] = [
    [-48, -100],
    [-16, -100],
    [16, -100],
    [48, -100],
    [-32, -70],
    [32, -70],
];
/// Looks down at the budget mode's sites.
const BUDGET_CAMERA: FixedCamera = camera([0.0, 110.0, -170.0], [0.0, 40.0, -90.0]);
const BOMB_RADIUS: i32 = 8;

/// The budget mode's progress, and what it measured since the edit it waits
/// on was set.
#[derive(Resource, Default)]
struct Budget {
    frame: u32,
    /// The last frame on which a chunk wasn't Ready or light hadn't settled.
    last_busy_frame: u32,
    /// The edit being measured: the voxel whose sky light shows the edited
    /// chunk's light landed, the frame the edit was set on, and the frame its
    /// light landed on.
    edit: Option<(IVec3, u32, Option<u32>)>,
    edits_done: usize,
    /// The world's light stats as the last frame ended.
    stats: bevy_voxel_world::light_bench::LightStats,
    /// Relights started, and the most relight time and the most main-thread
    /// light time in one frame, in milliseconds.
    relights: u64,
    worst_relight_frame_ms: f64,
    worst_light_frame_ms: f64,
}

fn budget() {
    App::new()
        .add_plugins(plugins_without_window())
        .add_plugins(VoxelWorldPlugin::with_config(CaveWorld::default()))
        .init_resource::<Budget>()
        .add_systems(Startup, setup_budget)
        .add_systems(Update, dig_and_measure)
        .add_systems(Last, take_light_stats)
        .run();
}

fn setup_budget(mut commands: Commands, mut images: ResMut<Assets<Image>>) {
    let image =
        Image::new_target_texture(WIDTH, HEIGHT, TextureFormat::Rgba8UnormSrgb, None);
    commands.spawn((
        Camera3d::default(),
        RenderTarget::Image(images.add(image).into()),
        transform_of(&BUDGET_CAMERA),
        VoxelWorldCamera::<CaveWorld>::default(),
    ));
    add_lights(&mut commands);
    report!("budget: sky reach {}", sky_reach());
}

/// The highest solid voxel of the column at `x`, `z`, below y = 200.
fn top_solid(voxel_world: &VoxelWorld<CaveWorld>, x: i32, z: i32) -> Option<IVec3> {
    (-64..200)
        .rev()
        .map(|y| IVec3::new(x, y, z))
        .find(|position| voxel_world.get_voxel(*position).is_solid())
}

/// Waits for the world to settle, then digs at each site in turn, waiting for
/// each edit's light to land and settle before the next.
fn dig_and_measure(
    mut budget: ResMut<Budget>,
    chunks: Query<&Chunk<CaveWorld>>,
    mut voxel_world: VoxelWorld<CaveWorld>,
) {
    budget.frame += 1;
    let frame = budget.frame;
    let busy = !voxel_world.light_is_settled()
        || chunks.iter().any(|chunk| {
            voxel_world.chunk_state(chunk.key()) != Some(ChunkStatus::Ready)
        });
    if busy {
        budget.last_busy_frame = frame;
    }
    if let Some((watched, set_at, landed)) = budget.edit {
        let lit = voxel_world
            .light_at(watched)
            .is_some_and(|light| light.sky > 0.0);
        let landed = landed.or(lit.then_some(frame));
        budget.edit = Some((watched, set_at, landed));
        if busy {
            return;
        }
        report!(
            "budget: edit {} landed at frame {}, settled at frame {}, {} relights, \
             at most {:.2} ms of relights and {:.2} ms of light on the main thread in \
             a frame",
            budget.edits_done,
            landed.map_or("never".into(), |landed| (landed - set_at).to_string()),
            (budget.last_busy_frame + 1).saturating_sub(set_at),
            budget.relights,
            budget.worst_relight_frame_ms,
            budget.worst_light_frame_ms,
        );
        budget.edit = None;
        budget.edits_done += 1;
        if budget.edits_done == BUDGET_SITES.len() + 1 {
            report!(
                "budget: done; the longest relight on the main thread took {:.2} ms",
                budget.stats.max_relight_ms
            );
        }
        return;
    }
    // Each edit waits for 60 quiet frames.
    if frame - budget.last_busy_frame < 60 || budget.edits_done > BUDGET_SITES.len() {
        return;
    }
    let bomb = budget.edits_done == BUDGET_SITES.len();
    let [x, z] = BUDGET_SITES[budget.edits_done.min(BUDGET_SITES.len() - 1)];
    let Some(top) = top_solid(&voxel_world, x, z) else {
        report!("budget: no solid voxel at {x}, {z}");
        budget.edits_done += 1;
        return;
    };
    // The lowest voxel dug in the column, open to the sky once dug, reads sky
    // light once the edited chunk's light lands.
    let radius = if bomb { BOMB_RADIUS } else { 0 };
    for dz in -radius..=radius {
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                let offset = IVec3::new(dx, dy, dz);
                if offset.length_squared() <= radius * radius {
                    voxel_world.set_voxel(top + offset, WorldVoxel::Air);
                }
            }
        }
    }
    budget.edit = Some((top - IVec3::Y * radius, frame, None));
    budget.relights = 0;
    budget.worst_relight_frame_ms = 0.0;
    budget.worst_light_frame_ms = 0.0;
}

/// Adds what light cost this frame, from the world's light stats.
fn take_light_stats(world: &mut World) {
    let Some(stats) = bevy_voxel_world::light_bench::light_stats::<CaveWorld>(world)
    else {
        return;
    };
    let mut budget = world.resource_mut::<Budget>();
    let before = budget.stats;
    budget.relights += stats.relights - before.relights;
    let relight_ms = stats.relight_ms - before.relight_ms;
    let light_ms = stats.main_thread_ms - before.main_thread_ms;
    budget.worst_relight_frame_ms = budget.worst_relight_frame_ms.max(relight_ms);
    budget.worst_light_frame_ms = budget.worst_light_frame_ms.max(light_ms);
    budget.stats = stats;
}
