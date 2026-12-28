//! Streams an authored island from a world file into a noise terrain, and
//! saves the voxel edits made over it.
//!
//! The world file is the directory `assets/world_files/island`, which an
//! editor would write. It holds:
//!
//! - an island with a small house on it, in regions of 64 voxels, four
//!   regions across;
//! - a material table, which the example binds to its own material indices
//!   by name;
//! - fill hints and coarse copies of the voxels, which far chunks read;
//! - a spawn marker in front of the door;
//! - a namespaced field, `"example:title"`, which the example shows.
//!
//! The world gets its voxels from a `WorldFileGenerator`, with a noise
//! terrain behind it through `with_fallback`. The terrain shows wherever the
//! world file is unauthored: all around the island, and below it. The house
//! is authored air and voxels, so the terrain never grows through it.
//!
//! When `WorldFileReady` arrives, the camera moves to the spawn marker, and
//! the panel shows the title of the file.
//!
//! The voxel edits save with the recipe from the docs of the `edits` module
//! of the crate: `edited_chunks` and `full_delta` to save, and
//! `forget_edits` and `apply_delta` to load. Beside the edits, the save
//! records the identity of the world file it was made over. A save loaded
//! over another revision of the file, such as after the island was edited,
//! logs a warning and loads anyway: what a game does on a mismatch is the
//! decision of the game, and the crate never refuses edits for it. A save
//! that exists when the example starts loads before the world file has
//! opened, so the edits show in the first chunks.
//!
//! The save is JSON, written with the `serde_json` the `world_file` module
//! re-exports. It is kept in a file in the system temp directory, and in the
//! browser in memory, until the page reloads.
//!
//! Run with `cargo run --example world_file --features world_file,serde`.
//!
//! Drag with the right mouse button to orbit, the middle button to pan, and
//! scroll to zoom. A left click removes voxels where the cursor points, and
//! shift and a left click adds cobblestone. K saves the edits, L loads the
//! save, and N forgets every edit.

use std::sync::Arc;

use bevy::{light::CascadeShadowConfigBuilder, prelude::*};
use bevy_panorbit_camera::{PanOrbitCamera, PanOrbitCameraPlugin};
use bevy_voxel_world::{
    custom_meshing::CHUNK_SIZE_F,
    prelude::*,
    world_file::{
        serde_json, MarkerLocation, WorldFileError, WorldFileGenerator,
        WorldFileIdentity, WorldFileMaterial, WorldFileReady, WorldFiles,
    },
};
use noise::{HybridMulti, NoiseFn, Perlin};
use serde::{Deserialize, Serialize};

/// The path of the world file in the default asset source, so the directory
/// `assets/world_files/island`.
const ISLAND: &str = "world_files/island";

// The material indices of the example. The world file names its materials,
// and `bind_by_name` maps each name to one of these.
const GRASS: u8 = 0;
const DIRT: u8 = 1;
const STONE: u8 = 2;
const GRAVEL: u8 = 3;
const COBBLESTONE: u8 = 4;
const PLANKS: u8 = 5;
const TIMBER: u8 = 6;
const ROOF: u8 = 7;

/// Returns the material index of a material of the world file, by its name.
///
/// The binding must give the same index for the same entry in every run, so
/// that saved edits, which name voxels by their index, mean the same voxels
/// when they load. Binding by name does. An entry this example doesn't know
/// shows as stone rather than refusing the file. A game that would rather
/// refuse returns `None`.
fn bind_by_name(material: &WorldFileMaterial) -> Option<u8> {
    Some(match material.name() {
        "grass" => GRASS,
        "dirt" => DIRT,
        "gravel" => GRAVEL,
        "cobblestone" => COBBLESTONE,
        "planks" => PLANKS,
        "timber" => TIMBER,
        "roof" => ROOF,
        _ => STONE,
    })
}

/// Returns the tiles of `assets/mountain_house_texture.png` that `material`
/// shows, on its top, its sides and its bottom.
fn texture_indices(material: u8) -> [u32; 3] {
    match material {
        GRASS => [0, 1, 2],
        DIRT => [2, 2, 2],
        GRAVEL => [15, 15, 15],
        COBBLESTONE => [6, 6, 6],
        PLANKS => [16, 16, 16],
        TIMBER => [9, 8, 9],
        ROOF => [10, 10, 10],
        _ => [3, 3, 3],
    }
}

/// The number of tiles in `assets/mountain_house_texture.png`.
const TILE_COUNT: u32 = 20;

// ---------------------------------------------------------------------------
// The world

#[derive(Resource, Clone)]
struct IslandWorld {
    noise: Arc<HybridMulti<Perlin>>,
}

impl Default for IslandWorld {
    fn default() -> Self {
        let mut noise = HybridMulti::<Perlin>::new(1234);
        noise.octaves = 4;
        noise.frequency = 1.6;
        Self {
            noise: Arc::new(noise),
        }
    }
}

impl VoxelWorldConfig for IslandWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        if cfg!(target_arch = "wasm32") {
            160
        } else {
            400
        }
    }

    // Far chunks are coarser. Over the island they read the coarse copies of
    // the world file, which hold the voxels they sample in a few regions.
    fn chunk_lod(
        &self,
        chunk_position: IVec3,
        _previous_lod: Option<LodLevel>,
        camera_position: Vec3,
    ) -> LodLevel {
        let camera_chunk = (camera_position / CHUNK_SIZE_F).floor();
        let distance = chunk_position.as_vec3().distance(camera_chunk);
        match distance {
            d if d < 20.0 => 0,
            d if d < 40.0 => 1,
            d if d < 100.0 => 2,
            d if d < 200.0 => 3,
            _ => 4,
        }
    }

    // The world file answers where it is authored, and the terrain
    // everywhere else.
    fn generator(&self) -> impl VoxelWorldGenerator<Self::MaterialIndex> {
        WorldFileGenerator::new(ISLAND, bind_by_name)
            .with_fallback(terrain(self.noise.clone()))
    }

    fn texture_index_mapper(&self) -> Arc<dyn Fn(u8) -> [u32; 3] + Send + Sync> {
        Arc::new(texture_indices)
    }

    fn voxel_texture(&self) -> Option<(String, u32)> {
        Some(("mountain_house_texture.png".into(), TILE_COUNT))
    }
}

/// Returns rolling hills of grass over stone, solid below y = 0 and air
/// above y = 96.
fn terrain(noise: Arc<HybridMulti<Perlin>>) -> impl VoxelWorldGenerator<u8> {
    generator_fn(move |_key| {
        let noise = noise.clone();
        move |position: IVec3| {
            if position.y < 0 {
                return WorldVoxel::Solid(STONE);
            }
            let [x, z] = [position.x as f64, position.z as f64];
            let height = (noise.get([x / 800.0, z / 800.0]) * 40.0 + 12.0) as i32;
            // The ground stays above y = 1, in the chunks at y = 0. The chunks
            // below them are hinted as solid and never spawn, so they never
            // show a top face.
            let height = height.max(2);
            match height - position.y {
                depth if depth <= 0 => WorldVoxel::Air,
                1 => WorldVoxel::Solid(GRASS),
                2..=4 => WorldVoxel::Solid(DIRT),
                _ => WorldVoxel::Solid(STONE),
            }
        }
    })
    .with_fill_hint(|key| {
        if key.position.y + key.extent() <= 0 {
            FillHint::Uniform(WorldVoxel::Solid(STONE))
        } else if key.position.y >= 3 {
            FillHint::Uniform(WorldVoxel::Air)
        } else {
            FillHint::Unknown
        }
    })
}

// ---------------------------------------------------------------------------
// The app

fn main() {
    let window = Window {
        title: "world_file".into(),
        #[cfg(target_arch = "wasm32")]
        canvas: Some("#bevy".into()),
        ..default()
    };
    App::new()
        .add_plugins((
            DefaultPlugins
                .set(ImagePlugin::default_nearest())
                .set(WindowPlugin {
                    primary_window: Some(window),
                    ..default()
                }),
            PanOrbitCameraPlugin,
            VoxelWorldPlugin::with_config(IslandWorld::default()),
        ))
        .insert_resource(ClearColor(Color::srgb(0.55, 0.75, 0.95)))
        .init_resource::<Status>()
        .add_systems(Startup, (setup, load_at_startup))
        // A save reads committed edits only, so it runs before the edits of
        // this frame, which commit in the next `PreUpdate`.
        .add_systems(
            Update,
            (go_to_spawn, report_errors, keys, edit, update_panel).chain(),
        )
        .run();
}

/// What the panel shows beside the controls.
#[derive(Resource, Default)]
struct Status {
    /// The title of the world file, from its `"example:title"` field.
    title: Option<String>,
    /// The identity of the world file the last loaded save was made over,
    /// to compare once the identity of the file is known.
    saved_over: Option<WorldFileIdentity>,
    last_event: String,
}

impl Status {
    /// Shows `event` in the panel, and logs it.
    fn report(&mut self, event: String) {
        info!("{event}");
        self.last_event = event;
    }
}

#[derive(Component)]
struct Panel;

fn setup(mut commands: Commands) {
    // The camera starts high above the island, and moves to the spawn
    // marker once the world file is ready.
    commands.spawn((
        Camera3d::default(),
        PanOrbitCamera {
            focus: Vec3::new(0.0, 20.0, 0.0),
            radius: Some(260.0),
            pitch: Some(0.9),
            yaw: Some(0.4),
            button_orbit: MouseButton::Right,
            button_pan: MouseButton::Middle,
            ..default()
        },
        VoxelWorldCamera::<IslandWorld>::default(),
        DistanceFog {
            color: Color::srgb(0.55, 0.75, 0.95),
            falloff: FogFalloff::Linear {
                start: 400.0,
                end: 1200.0,
            },
            ..default()
        },
    ));

    commands.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::default().looking_to(Vec3::new(-0.4, -1.0, -0.6), Vec3::Y),
        CascadeShadowConfigBuilder {
            maximum_distance: 600.0,
            ..default()
        }
        .build(),
    ));
    commands.insert_resource(GlobalAmbientLight {
        color: Color::srgb(0.98, 0.95, 0.82),
        brightness: 300.0,
        affects_lightmapped_meshes: true,
    });

    commands.spawn((
        Text::new(""),
        TextFont {
            font_size: FontSize::Px(16.0),
            ..default()
        },
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(12.0),
            left: Val::Px(12.0),
            ..default()
        },
        Panel,
    ));
}

// ---------------------------------------------------------------------------
// Reading the world file

/// Moves the camera to the spawn marker, and reads the title, once the world
/// file is ready.
///
/// The spawn marker is in an unkeyed markers section, so the world file
/// holds it from `WorldFileReady` on. A marker in a region-keyed section
/// would arrive later, with `MarkersArrived`, once a camera came near.
fn go_to_spawn(
    mut ready: MessageReader<WorldFileReady>,
    files: WorldFiles<u8>,
    mut camera: Query<&mut PanOrbitCamera>,
    mut status: ResMut<Status>,
) {
    if ready.read().last().is_none() {
        return;
    }
    let Some(file) = files.get(ISLAND) else {
        return;
    };
    status.title = file.field::<String>("example:title").and_then(Result::ok);
    let identity = file.identity();
    compare(&mut status, identity);

    let spawn = file.markers_of_class("spawn").into_iter().next();
    let Some(MarkerLocation::Point { pos, rotation }) =
        spawn.map(|marker| marker.location())
    else {
        warn!("the world file has no spawn point");
        return;
    };
    // The camera orbits a little above the spawn point, behind it, facing
    // the way the marker faces.
    let (yaw, _, _) = rotation.unwrap_or_default().to_euler(EulerRot::YXZ);
    if let Ok(mut camera) = camera.single_mut() {
        camera.target_focus = pos + Vec3::Y * 4.0;
        camera.target_yaw = yaw;
        camera.target_pitch = 0.45;
        camera.target_radius = 60.0;
    }
}

/// Logs every problem of the world file, such as a region that failed to
/// load.
fn report_errors(mut errors: MessageReader<WorldFileError>) {
    for error in errors.read() {
        error!("{}: {}", error.path, error.error);
    }
}

// ---------------------------------------------------------------------------
// Saving and loading

/// What the save holds: the identity of the world file the edits were made
/// over, and the full delta of each edited chunk.
#[derive(Serialize, Deserialize)]
struct Save {
    world_file: Option<WorldFileIdentity>,
    deltas: Vec<EditDelta<u8>>,
}

/// Loads the save at startup, if there is one.
///
/// The world file is still opening, so its identity isn't known yet, and the
/// comparison waits for `WorldFileReady`. The edits apply at once: they name
/// world positions and material indices, so they mean the same over any
/// revision of the file, and every chunk shows them from its first mesh.
fn load_at_startup(mut voxel_world: VoxelWorld<IslandWorld>, mut status: ResMut<Status>) {
    match storage::read() {
        Ok(Some(bytes)) => load(&bytes, &mut voxel_world, &mut status),
        Ok(None) => {}
        Err(error) => status.report(format!("Can't read the save: {error}")),
    }
}

/// Replaces the edits of the world with the save in `bytes`.
fn load(bytes: &[u8], voxel_world: &mut VoxelWorld<IslandWorld>, status: &mut Status) {
    let save: Save = match serde_json::from_slice(bytes) {
        Ok(save) => save,
        Err(error) => return status.report(format!("The save is corrupt: {error}")),
    };
    voxel_world.forget_edits();
    let chunks = save.deltas.len();
    for delta in save.deltas {
        if let Err(gap) = voxel_world.apply_delta(delta) {
            warn!("a saved delta didn't apply: {gap:?}");
        }
    }
    status.saved_over = save.world_file;
    status.report(format!("Loaded {chunks} edited chunks"));
}

/// Logs a warning when the save was made over another revision of the world
/// file than the one loaded, `identity`.
///
/// The edits stay as they are either way. A game could refuse the save
/// instead, or tell the player, but the crate never decides that for it.
fn compare(status: &mut Status, identity: Option<WorldFileIdentity>) {
    let (Some(saved), Some(identity)) = (status.saved_over, identity) else {
        return;
    };
    if saved != identity {
        warn!(
            "the save was made over world file {saved}, and the world file is now \
             {identity}. Loading it anyway"
        );
        status.last_event = "The save was made over another revision".into();
    }
}

/// Saves on K, loads on L, and forgets every edit on N.
fn keys(
    input: Res<ButtonInput<KeyCode>>,
    mut voxel_world: VoxelWorld<IslandWorld>,
    files: WorldFiles<u8>,
    mut status: ResMut<Status>,
) {
    let identity = files.get(ISLAND).and_then(|file| file.identity());
    if input.just_pressed(KeyCode::KeyK) {
        let mut deltas: Vec<_> = voxel_world
            .edited_chunks()
            .into_iter()
            .map(|(chunk, _)| voxel_world.full_delta(chunk))
            .collect();
        deltas.sort_by_key(|delta| delta.chunk.to_array());
        let save = Save {
            world_file: identity,
            deltas,
        };
        let bytes = serde_json::to_vec(&save).expect("a save always encodes");
        match storage::write(&bytes) {
            Ok(()) => status.report(format!(
                "Saved {} edited chunks {}",
                save.deltas.len(),
                storage::place()
            )),
            Err(error) => status.report(format!("Can't save: {error}")),
        }
    }
    if input.just_pressed(KeyCode::KeyL) {
        match storage::read() {
            Ok(Some(bytes)) => {
                load(&bytes, &mut voxel_world, &mut status);
                compare(&mut status, identity);
            }
            Ok(None) => status.report("Nothing is saved yet".into()),
            Err(error) => status.report(format!("Can't read the save: {error}")),
        }
    }
    if input.just_pressed(KeyCode::KeyN) {
        voxel_world.forget_edits();
        status.report("Forgot every edit".into());
    }
}

/// Where the save is kept: a file in the system temp directory.
#[cfg(not(target_arch = "wasm32"))]
mod storage {
    use std::{io::ErrorKind, path::PathBuf};

    fn path() -> PathBuf {
        std::env::temp_dir().join("bevy_voxel_world_world_file.json")
    }

    pub fn place() -> String {
        format!("to {}", path().display())
    }

    // These block the frame while the file is read or written, which a small
    // save allows. A real game does it in an IO task.

    pub fn write(bytes: &[u8]) -> Result<(), String> {
        std::fs::write(path(), bytes).map_err(|error| error.to_string())
    }

    /// Returns the saved bytes, or `None` when nothing was saved.
    pub fn read() -> Result<Option<Vec<u8>>, String> {
        match std::fs::read(path()) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error.to_string()),
        }
    }
}

/// Where the save is kept in the browser: in memory, until the page reloads.
#[cfg(target_arch = "wasm32")]
mod storage {
    use std::sync::Mutex;

    static SLOT: Mutex<Option<Vec<u8>>> = Mutex::new(None);

    pub fn place() -> String {
        "in memory".into()
    }

    pub fn write(bytes: &[u8]) -> Result<(), String> {
        *SLOT.lock().unwrap() = Some(bytes.to_vec());
        Ok(())
    }

    pub fn read() -> Result<Option<Vec<u8>>, String> {
        Ok(SLOT.lock().unwrap().clone())
    }
}

// ---------------------------------------------------------------------------
// Editing

/// How far an edit reaches from the voxel under the cursor.
const BRUSH_RADIUS: i32 = 2;

/// Removes a ball of voxels where the cursor points on a left click, and
/// adds one of cobblestone on shift and a left click.
fn edit(
    buttons: Res<ButtonInput<MouseButton>>,
    input: Res<ButtonInput<KeyCode>>,
    window: Query<&Window>,
    camera: Query<(&Camera, &GlobalTransform), With<VoxelWorldCamera<IslandWorld>>>,
    mut voxel_world: VoxelWorld<IslandWorld>,
) {
    if !buttons.just_pressed(MouseButton::Left) {
        return;
    }
    let (Ok(window), Ok((camera, transform))) = (window.single(), camera.single()) else {
        return;
    };
    let Some(ray) = window
        .cursor_position()
        .and_then(|cursor| camera.viewport_to_world(transform, cursor).ok())
    else {
        return;
    };
    let Some(hit) = voxel_world.raycast(ray, &|_| true) else {
        return;
    };
    let add = input.any_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight]);
    let (center, voxel) = if add {
        let normal = hit.normal.unwrap_or(Vec3::Y).as_ivec3();
        (
            hit.voxel_pos() + normal * BRUSH_RADIUS,
            WorldVoxel::Solid(COBBLESTONE),
        )
    } else {
        (hit.voxel_pos(), WorldVoxel::Air)
    };
    let reach = -BRUSH_RADIUS..=BRUSH_RADIUS;
    for x in reach.clone() {
        for y in reach.clone() {
            for z in reach.clone() {
                let offset = IVec3::new(x, y, z);
                if offset.length_squared() <= BRUSH_RADIUS * BRUSH_RADIUS {
                    voxel_world.set_voxel(center + offset, voxel);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The panel

fn update_panel(
    files: WorldFiles<u8>,
    status: Res<Status>,
    mut panel: Query<&mut Text, With<Panel>>,
) {
    let Ok(mut text) = panel.single_mut() else {
        return;
    };
    let file = files.get(ISLAND);
    let state = file
        .as_ref()
        .map(|file| format!("{:?}", file.state()))
        .unwrap_or_default();
    let identity = file
        .and_then(|file| file.identity())
        .map(|identity| identity.to_string()[..12].to_string())
        .unwrap_or_else(|| "not known yet".into());
    text.0 = format!(
        "{}\nWorld file: {state}, identity {identity}\n\n\
         Right drag: orbit, middle drag: pan, scroll: zoom\n\
         Click: remove voxels, Shift + click: add cobblestone\n\
         K: save, L: load, N: forget edits\n\n{}",
        status.title.as_deref().unwrap_or("Loading the island..."),
        status.last_event,
    );
}
