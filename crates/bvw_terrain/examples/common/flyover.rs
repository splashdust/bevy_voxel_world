//! The terrain examples share a camera path, lighting and frame time display.

#![allow(
    clippy::disallowed_methods,
    reason = "camera motion does not affect terrain generation"
)]

use bevy::{
    camera::Hdr,
    diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin},
    light::CascadeShadowConfigBuilder,
    pbr::{DistanceFog, FogFalloff},
    prelude::*,
    ui::IsDefaultUiCamera,
};
use bevy_voxel_world::custom_meshing::CHUNK_SIZE_F;
use bevy_voxel_world::prelude::*;

/// Stream a few chunks beyond the fog so they can load before coming into view.
pub(crate) const SPAWNING_DISTANCE: u32 = 24;
const FOG_END: f32 = 18.0 * CHUNK_SIZE_F;

pub(crate) fn chunk_lod(chunk_position: IVec3, camera_position: Vec3) -> LodLevel {
    let camera_chunk = (camera_position / CHUNK_SIZE_F).floor();
    let distance = chunk_position.as_vec3().distance(camera_chunk);
    if distance < 12.0 {
        0
    } else if distance < 16.0 {
        1
    } else {
        2
    }
}

pub(crate) fn plugin<C: VoxelWorldConfig>(app: &mut App) {
    app.add_plugins(FrameTimeDiagnosticsPlugin::default())
        .add_systems(Startup, setup::<C>)
        .add_systems(Update, (move_camera::<C>, update_fps_text));
}

#[derive(Component)]
struct FpsText;

/// Circle the centre of the map, keeping the camera above the peaks.
fn camera_at(seconds: f32) -> Transform {
    let rotation = Quat::from_rotation_y(seconds * 0.1);
    let position = rotation * Vec3::new(-200.0, 250.0, -200.0);
    Transform::from_translation(position).looking_at(Vec3::new(0.0, 40.0, 0.0), Vec3::Y)
}

fn move_camera<C: VoxelWorldConfig>(
    time: Res<Time>,
    mut camera: Single<&mut Transform, With<VoxelWorldCamera<C>>>,
) {
    **camera = camera_at(time.elapsed_secs());
}

fn setup<C: VoxelWorldConfig>(mut commands: Commands) {
    let sky = Color::srgb(0.65, 0.78, 0.88);
    commands.insert_resource(ClearColor(sky));
    commands.spawn((
        Camera3d::default(),
        // Tone map the sky and the fog together so the map edge disappears.
        Hdr,
        IsDefaultUiCamera,
        camera_at(0.0),
        VoxelWorldCamera::<C>::default(),
        DistanceFog {
            color: sky,
            falloff: FogFalloff::Linear {
                start: 11.0 * CHUNK_SIZE_F,
                end: FOG_END,
            },
            ..default()
        },
    ));

    let cascade_shadow_config = CascadeShadowConfigBuilder {
        maximum_distance: FOG_END,
        first_cascade_far_bound: 100.0,
        ..default()
    }
    .build();
    commands.spawn((
        DirectionalLight {
            color: Color::srgb(0.98, 0.95, 0.82),
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(0.0, 0.0, 0.0)
            .looking_at(Vec3::new(-0.15, -0.1, 0.15), Vec3::Y),
        cascade_shadow_config,
    ));

    commands.insert_resource(GlobalAmbientLight {
        color: Color::srgb(0.98, 0.95, 0.82),
        brightness: 600.0,
        affects_lightmapped_meshes: true,
    });

    commands.spawn((
        Text::new("FPS: -- (--)\nFrame: -- ms"),
        TextFont {
            font_size: FontSize::Px(18.0),
            ..default()
        },
        TextColor(Color::WHITE),
        BackgroundColor(Color::srgba(0.0, 0.0, 0.0, 0.55)),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(12.0),
            left: Val::Px(12.0),
            padding: UiRect::all(Val::Px(8.0)),
            ..default()
        },
        FpsText,
    ));
}

fn update_fps_text(
    diagnostics: Res<DiagnosticsStore>,
    mut text_query: Query<&mut Text, With<FpsText>>,
) {
    let Some(mut text) = text_query.iter_mut().next() else {
        return;
    };
    let fps = diagnostics.get(&FrameTimeDiagnosticsPlugin::FPS);
    let line_one = match (fps.and_then(|d| d.value()), fps.and_then(|d| d.average())) {
        (Some(current), Some(average)) => {
            format!("FPS: {current:>5.1} (avg {average:>5.1})\n")
        }
        (Some(current), None) => format!("FPS: {current:>5.1} (--)\n"),
        _ => "FPS: -- (--)\n".to_string(),
    };
    let line_two = match diagnostics
        .get(&FrameTimeDiagnosticsPlugin::FRAME_TIME)
        .and_then(|d| d.average())
    {
        Some(ms) => format!("Frame: {ms:>5.2} ms"),
        None => "Frame: -- ms".to_string(),
    };
    text.0 = format!("{line_one}{line_two}");
}
