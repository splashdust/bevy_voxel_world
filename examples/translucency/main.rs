//! Shows translucent faces: leaves, water, clear glass and stained glass, in a
//! Gothic cathedral on a bank above a river, with a tree on a rock ledge over
//! the water.
//!
//! Built without the `light_propagation` feature, the example shows the faces
//! alone, lit by the sun and the ambient light of Bevy. Built with it, light
//! also passes through each material by its light filter, at the light
//! defaults: the stained windows lay bands of their colours on the floor, and
//! direct sky falls through the amber roof of the lantern over the crossing.
//!
//! The panel on the right holds the settings of the faces. The settings of a
//! material apply to the material picked at the top: its kind, whether it
//! draws multiplied, its inner faces and its ambient occlusion. The settings
//! below them apply to every translucent face: mips, alpha to coverage and
//! the order blended faces draw in. Hover over a setting to see what it does,
//! what a change to it redoes and where it shows best. A dot marks each
//! setting changed from its default, and the cross beside it resets it.
//!
//! The bar at the bottom moves the camera to the places where the settings
//! show best, as do the keys 1 to 7:
//!
//! 1. The nave, from its west end down to the apse, past the aisle windows,
//!    each mostly of one colour.
//! 2. The crossing, under the lantern roofed with amber glass drawn
//!    multiplied.
//! 3. The west front, from the square: the towers and their spires, the
//!    portal and the rose window. By day multiplied windows look dark from
//!    outside, as stained glass does.
//! 4. The tree on its ledge over the river, for inner faces, ambient
//!    occlusion and alpha to coverage, and the water below it.
//! 5. The south aisle, inside by its windows of clear glass, with the river
//!    and the tree beyond them.
//! 6. The high altar, under the windows of the apse round the great east
//!    window.
//! 7. The cathedral and the tree from across the river and far off, where
//!    mips show.
//!
//! The bar lights up the place the camera is at, and underlines the place
//! the hovered setting shows best from. The right mouse button orbits the
//! camera, the middle button pans it, and the wheel zooms. H hides the panel.
//!
//! Run with `cargo run --release --example translucency`, and add
//! `--features light_propagation` for filtered light. On WASM the world
//! starts with a sky reach of 16, as a WASM application should.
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
    core_pipeline::oit::OrderIndependentTransparencySettings,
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
        self.settings.faces.translucent_materials()
    }

    fn translucent_look(&self) -> TranslucentLook {
        self.settings.faces.translucent_look()
    }

    // The light defaults, with the sky reach of 16 a WASM application should
    // choose.
    #[cfg(feature = "light_propagation")]
    fn light_propagation(&self) -> Option<LightPropagation> {
        Some(LightPropagation {
            #[cfg(target_arch = "wasm32")]
            sky_reach: 16,
            ..default()
        })
    }
}

const SKY: Color = Color::srgb(0.58, 0.74, 0.92);

/// The brightness of the ambient light of Bevy. Propagated light scales it
/// down in shade, so a lit world wants more of it.
const AMBIENT: f32 = if cfg!(feature = "light_propagation") {
    600.0
} else {
    400.0
};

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

/// Adds the world, the sky and the lights, and keeps the camera ready for
/// the blended order of the world.
fn add_world(app: &mut App) {
    app.add_plugins(VoxelWorldPlugin::with_config(TranslucencyWorld::default()))
        .insert_resource(ClearColor(SKY))
        .add_systems(Startup, add_lights)
        .add_systems(
            Update,
            follow_blended_order.run_if(resource_changed::<TranslucencyWorld>),
        );
}

/// The sun, high in the south-west so it lights the west front and the river
/// side, and the ambient light of Bevy.
fn add_lights(mut commands: Commands) {
    commands.spawn((
        DirectionalLight {
            color: Color::srgb(0.98, 0.95, 0.86),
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
        brightness: AMBIENT,
        affects_lightmapped_meshes: true,
    });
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
}
