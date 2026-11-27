//! Shows translucent faces: leaves, water, clear glass and stained glass, in a
//! Gothic cathedral on a bank above a river, with a tree on a rock ledge over
//! the water.
//!
//! Built without the `light_propagation` feature, the example shows the faces
//! alone, lit by the sun and the ambient light of Bevy. Built with it, light
//! also passes through each material by its light filter, at the light
//! defaults: the aisle windows lay bands of their colours on the floor in
//! front of them, direct sky falls through the amber roof of the lantern over
//! the crossing, and a lamp inside red glass lights the high altar red.
//!
//! The panel on the right holds the settings, in tabs:
//!
//! - **Faces:** how the faces of each material draw. The settings of a
//!   material apply to the material picked at the top: its kind, whether it
//!   draws multiplied, its inner and back faces, and its ambient occlusion. The
//!   settings below them apply to every translucent face: mips, alpha to
//!   coverage and the order blended faces draw in.
//! - **Light**, built with `light_propagation` only: the light filter of the
//!   picked material, shadows from blended faces, tinted reflections, and
//!   Night. Night is a setting of the example, not of the crate. It dims the
//!   sun, the sky and the environment map of Bevy, opens up the exposure of
//!   the camera, and gives the hanging lamps in the nave and the towers an
//!   emission, so their light is worked out again.
//!
//! Hover over a setting to see what it does, what a change to it redoes and
//! where it shows best. A dot marks each setting changed from its default,
//! and the cross beside it resets it.
//!
//! The bar at the bottom moves the camera to the places where the settings
//! show best, as do the keys 1 to 8:
//!
//! 1. The nave, from its west end, looking across the arcade at the floor
//!    of the north aisle, where each window lays a band of its colour.
//! 2. The crossing, under the lantern roofed with amber glass drawn
//!    multiplied.
//! 3. The west front, from the square: the towers and their spires, the
//!    portal and the rose window. By day multiplied windows look dark from
//!    outside, as stained glass does. At night they glow in their colours.
//! 4. The tree on its ledge over the river, for inner faces, ambient
//!    occlusion and alpha to coverage, and the water below it.
//! 5. The south aisle, inside by its windows of clear glass, with the river
//!    and the tree beyond them.
//! 6. The high altar, with the sanctuary lamp inside red glass on it.
//! 7. The cathedral and the tree from across the river and far off, where
//!    mips show.
//! 8. A row of lone blocks of each material on the square, for back faces.
//!
//! The bar lights up the place the camera is at, and underlines the place
//! the hovered setting shows best from. The right mouse button orbits the
//! camera, the middle button pans it, and the wheel zooms. H hides the panel.
//!
//! Run with `cargo run --release --example translucency`, and add
//! `--features light_propagation` for filtered light. On WASM the world
//! starts with a sky reach of 16, as a WASM application should. Sky light
//! then spreads less far in from the windows, so the nave is darker.
//!
//! Two arguments render offscreen instead:
//!
//! - With `shots <dir>`, the example saves a picture of each place to
//!   `<dir>`.
//! - With `audit [<dir>]`, it also changes each setting to each of its other
//!   options, one at a time, and prints what share of the picture from the
//!   place the panel names for that setting changes. It lists the settings
//!   that barely show there. With a directory, it saves every picture.

use std::sync::Arc;

use bevy::{
    camera::Exposure, core_pipeline::oit::OrderIndependentTransparencySettings,
    light::CascadeShadowConfigBuilder, prelude::*,
};
use bevy_panorbit_camera::{PanOrbitCamera, PanOrbitCameraPlugin};
use bevy_voxel_world::prelude::*;

#[cfg(not(target_arch = "wasm32"))]
mod offscreen;
mod panel;
mod scene;
mod settings;

use panel::PanelPlugin;
use scene::{texture_indices, Place, ROCK, TEXTURE, TILE_COUNT};
#[cfg(feature = "light_propagation")]
use scene::{HANGING_LAMP, SANCTUARY_LAMP};
use settings::Settings;

/// The world, whose face settings are the values being tuned.
#[derive(Resource, Clone, Default)]
pub struct TranslucencyWorld {
    pub settings: Settings,
}

impl VoxelWorldConfig for TranslucencyWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn voxel_lookup_delegate(&self) -> VoxelLookupDelegate<Self::MaterialIndex> {
        Box::new(|_, _, _| Box::new(|position, _| scene::voxel(position)))
    }

    // Every chunk within the spawning distance stays spawned, in view or
    // not, so turning the camera spawns and retires nothing, and a change of
    // a setting lands on the same chunks wherever the camera looks.
    fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
        ChunkSpawnStrategy::Close
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    // Everything lies between y = -24 and y = 160, with rock below and air
    // above, so neither needs chunks spawned.
    fn chunk_fill_hint(&self, key: ChunkKey) -> FillHint {
        if key.position.y + key.extent() <= -1 {
            FillHint::Uniform(WorldVoxel::Solid(ROCK))
        } else if key.position.y >= 5 {
            FillHint::Uniform(WorldVoxel::Air)
        } else {
            FillHint::Unknown
        }
    }

    fn texture_index_mapper(&self) -> TextureIndexMapperFn<Self::MaterialIndex> {
        Arc::new(texture_indices)
    }

    fn voxel_texture(&self) -> Option<(String, u32)> {
        Some((TEXTURE.into(), TILE_COUNT))
    }

    fn translucent_materials(&self) -> Vec<(Self::MaterialIndex, Translucency)> {
        self.settings.translucent_materials()
    }

    fn translucent_look(&self) -> TranslucentLook {
        self.settings.translucent_look()
    }

    // The light defaults, with the sky reach of 16 a WASM application should
    // choose.
    #[cfg(feature = "light_propagation")]
    fn light_propagation(&self) -> Option<LightPropagation> {
        Some(LightPropagation {
            #[cfg(target_arch = "wasm32")]
            sky_reach: 16,
            look: LightLook {
                tinted_reflections: self.settings.light.tinted_reflections,
                ..default()
            },
            ..default()
        })
    }

    // The sanctuary lamp burns day and night. The hanging lamps give off
    // light only at night, so turning night on or off relights
    // round them.
    #[cfg(feature = "light_propagation")]
    fn emissive_materials(&self) -> Vec<(Self::MaterialIndex, Emission)> {
        let lamp = Emission::level(15.0).with_color(LAMP_LIGHT);
        let mut lamps = vec![(SANCTUARY_LAMP, lamp)];
        if self.settings.light.night {
            lamps.push((HANGING_LAMP, lamp));
        }
        lamps
    }
}

/// The warm light of the lamps.
#[cfg(feature = "light_propagation")]
const LAMP_LIGHT: Color = Color::srgb(1.0, 0.85, 0.6);

/// The sky and the lights of Bevy by day or at night.
struct Sky {
    /// The colour of the sky, as the clear colour of the camera.
    color: Color,
    /// The illuminance of the sun.
    sun: f32,
    /// The brightness of the ambient light. Propagated light scales it down
    /// in shade, so a lit world wants more of it.
    ambient: f32,
    /// The intensity of the environment map, the sky that faces reflect.
    /// Propagated light scales it down in shade, as it does the ambient
    /// light.
    reflections: f32,
    /// The exposure of the camera. At night it opens up, as eyes adjust to
    /// the dark, so the lamps light the nave as brightly as the sky does by
    /// day.
    exposure: Exposure,
}

const DAY: Sky = Sky {
    color: Color::srgb(0.58, 0.74, 0.92),
    sun: light_consts::lux::AMBIENT_DAYLIGHT,
    ambient: if cfg!(feature = "light_propagation") {
        450.0
    } else {
        300.0
    },
    reflections: if cfg!(feature = "light_propagation") {
        300.0
    } else {
        200.0
    },
    exposure: Exposure::BLENDER,
};

const NIGHT: Sky = Sky {
    color: Color::srgb(0.02, 0.03, 0.07),
    sun: 0.0,
    ambient: 3.0,
    reflections: 2.0,
    exposure: Exposure { ev100: 5.0 },
};

/// The colour of the environment map, scaled by [`Sky::reflections`].
const SKY_MAP: Color = Color::srgb(0.75, 0.85, 1.0);

impl Sky {
    fn of(world: &TranslucencyWorld) -> Sky {
        if world.settings.light.night {
            NIGHT
        } else {
            DAY
        }
    }
}

fn main() {
    #[cfg(not(target_arch = "wasm32"))]
    match std::env::args().nth(1).as_deref() {
        Some("shots") => return offscreen::run(offscreen::Mode::Shots),
        Some("audit") => return offscreen::run(offscreen::Mode::Audit),
        _ => {}
    }
    #[cfg(target_arch = "wasm32")]
    let plugins = DefaultPlugins.set(WindowPlugin {
        primary_window: Some(Window {
            canvas: Some("#bevy".into()),
            ..default()
        }),
        ..default()
    });
    #[cfg(not(target_arch = "wasm32"))]
    let plugins = DefaultPlugins;
    let mut app = App::new();
    app.add_plugins((plugins, PanOrbitCameraPlugin));
    add_world(&mut app);
    app.add_plugins(PanelPlugin)
        .add_systems(Startup, setup)
        .run();
}

/// Adds the world, the sky and the lights, and keeps the cameras ready for
/// the blended order of the world and the time of day.
fn add_world(app: &mut App) {
    app.add_plugins(VoxelWorldPlugin::with_config(TranslucencyWorld::default()))
        .insert_resource(ClearColor(DAY.color))
        .add_systems(Startup, add_lights)
        .add_systems(
            Update,
            (
                follow_blended_order.run_if(resource_changed::<TranslucencyWorld>),
                give_sky_map,
                follow_night.run_if(resource_changed::<TranslucencyWorld>),
            ),
        );
}

/// The environment map every camera of the world gets.
#[derive(Resource)]
struct SkyMap(EnvironmentMapLight);

/// The sun, high in the south-west so it lights the west front and the river
/// side, the ambient light of Bevy, and the environment map.
fn add_lights(mut commands: Commands, mut images: ResMut<Assets<Image>>) {
    commands.spawn((
        DirectionalLight {
            color: Color::srgb(0.98, 0.95, 0.86),
            illuminance: DAY.sun,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::default().looking_at(Vec3::new(0.45, -0.75, -0.5), Vec3::Y),
        CascadeShadowConfigBuilder {
            maximum_distance: 320.0,
            ..default()
        }
        .build(),
    ));
    commands.insert_resource(GlobalAmbientLight {
        color: Color::srgb(0.9, 0.94, 1.0),
        brightness: DAY.ambient,
        affects_lightmapped_meshes: true,
    });
    commands.insert_resource(SkyMap(EnvironmentMapLight::solid_color(
        &mut images,
        SKY_MAP,
    )));
}

/// Gives each new camera of the world the environment map, and the
/// exposure of the time of day.
fn give_sky_map(
    world: Res<TranslucencyWorld>,
    sky_map: Res<SkyMap>,
    cameras: Query<
        Entity,
        (
            With<VoxelWorldCamera<TranslucencyWorld>>,
            Without<EnvironmentMapLight>,
        ),
    >,
    mut commands: Commands,
) {
    let sky = Sky::of(&world);
    for camera in &cameras {
        commands.entity(camera).insert((
            sky_map.0.clone().with_intensity(sky.reflections),
            sky.exposure,
        ));
    }
}

/// Keeps the sky, the lights of Bevy and the exposure of the cameras in step
/// with night.
fn follow_night(
    world: Res<TranslucencyWorld>,
    mut cameras: Query<(&mut EnvironmentMapLight, &mut Exposure)>,
    mut suns: Query<&mut DirectionalLight>,
    mut ambient: ResMut<GlobalAmbientLight>,
    mut clear: ResMut<ClearColor>,
) {
    let sky = Sky::of(&world);
    for (mut map, mut exposure) in &mut cameras {
        map.intensity = sky.reflections;
        *exposure = sky.exposure;
    }
    for mut sun in &mut suns {
        sun.illuminance = sky.sun;
    }
    ambient.brightness = sky.ambient;
    clear.0 = sky.color;
}

/// A camera of the world, and whether it draws with OIT.
type WorldCamera = (
    Entity,
    &'static mut Camera3d,
    Has<OrderIndependentTransparencySettings>,
);

/// Gives each camera of the world what order-independent transparency
/// needs while the world draws its blended faces that way, and takes it away
/// after: `OrderIndependentTransparencySettings`, and no MSAA.
fn follow_blended_order(
    world: Res<TranslucencyWorld>,
    mut cameras: Query<WorldCamera, With<VoxelWorldCamera<TranslucencyWorld>>>,
    mut commands: Commands,
) {
    let oit = world.settings.faces.blended_order == BlendedOrder::OrderIndependent;
    for (entity, mut camera, has_oit) in &mut cameras {
        if oit == has_oit {
            continue;
        }
        if oit {
            commands
                .entity(entity)
                .insert((OrderIndependentTransparencySettings::default(), Msaa::Off));
        } else {
            commands
                .entity(entity)
                .remove::<OrderIndependentTransparencySettings>()
                .insert(Msaa::default());
        }
        // Bevy sets the depth texture of a camera up for OIT when its
        // `Camera3d` changes.
        camera.set_changed();
    }
}

fn camera_transform(place: Place) -> Transform {
    let (eye, target) = place.view();
    Transform::from_translation(eye).looking_at(target, Vec3::Y)
}

/// The focus, radius, yaw and pitch a `PanOrbitCamera` needs to look at
/// `place`.
fn orbit_of(place: Place) -> (Vec3, f32, f32, f32) {
    let (eye, target) = place.view();
    let offset = eye - target;
    let radius = offset.length();
    let yaw = offset.x.atan2(offset.z);
    let pitch = (offset.y / radius).asin();
    (target, radius, yaw, pitch)
}

/// Points `orbit` at `place`, both where it is and where it is heading, so
/// the camera cuts straight there instead of swinging around.
fn orbit_at(orbit: &mut PanOrbitCamera, place: Place) {
    let (target, radius, yaw, pitch) = orbit_of(place);
    orbit.focus = target;
    orbit.target_focus = target;
    orbit.radius = Some(radius);
    orbit.target_radius = radius;
    orbit.yaw = Some(yaw);
    orbit.target_yaw = yaw;
    orbit.pitch = Some(pitch);
    orbit.target_pitch = pitch;
    orbit.force_update = true;
}

/// The place `orbit` is at or heading to, or `None` once it has been
/// orbited, panned or zoomed away.
///
/// `PanOrbitCamera` changes its targets only on input, so they keep the
/// values [`orbit_at`] gave them until the camera is moved by hand.
pub fn place_in_view(orbit: &PanOrbitCamera) -> Option<Place> {
    Place::ALL.into_iter().find(|&place| {
        let (focus, radius, yaw, pitch) = orbit_of(place);
        orbit.target_focus == focus
            && orbit.target_radius == radius
            && orbit.target_yaw == yaw
            && orbit.target_pitch == pitch
    })
}

/// Moves the camera straight to `place`.
pub fn move_camera(
    place: Place,
    cameras: &mut Query<(&mut Transform, &mut PanOrbitCamera)>,
) {
    for (mut transform, mut orbit) in cameras {
        *transform = camera_transform(place);
        orbit_at(&mut orbit, place);
    }
}

fn setup(mut commands: Commands) {
    let mut orbit = PanOrbitCamera {
        button_orbit: MouseButton::Right,
        button_pan: MouseButton::Middle,
        ..default()
    };
    orbit_at(&mut orbit, Place::Nave);
    commands.spawn((
        Camera3d::default(),
        camera_transform(Place::Nave),
        orbit,
        VoxelWorldCamera::<TranslucencyWorld>::default(),
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_camera_sent_to_a_place_is_there_until_moved_by_hand() {
        for place in Place::ALL {
            let mut orbit = PanOrbitCamera::default();
            orbit_at(&mut orbit, place);
            assert_eq!(place_in_view(&orbit), Some(place));
            orbit.target_yaw += 0.01;
            assert_eq!(place_in_view(&orbit), None);
        }
    }

    #[cfg(feature = "light_propagation")]
    #[test]
    fn the_hanging_lamps_give_off_light_only_at_night() {
        let mut world = TranslucencyWorld::default();
        let lamps = |world: &TranslucencyWorld| -> Vec<u8> {
            world
                .emissive_materials()
                .into_iter()
                .map(|(material, _)| material)
                .collect()
        };
        assert_eq!(lamps(&world), [SANCTUARY_LAMP]);
        world.settings.light.night = true;
        assert_eq!(lamps(&world), [SANCTUARY_LAMP, HANGING_LAMP]);
    }
}
