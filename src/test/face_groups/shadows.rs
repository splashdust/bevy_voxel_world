//! Tests of the shadows of face-group children: blended and multiplied faces
//! cast none unless the world lets them, and cutout faces always cast.

use bevy::app::{HierarchyPropagatePlugin, Propagate, PropagateOver};
use bevy::light::NotShadowCaster;

use super::*;

/// The alpha mode of each child of `chunk`, with whether the child carries
/// `NotShadowCaster` and `PropagateOver<NotShadowCaster>`, sorted by mode.
fn child_shadows(app: &mut App, chunk: Entity) -> Vec<(String, bool, bool)> {
    let mut shadows: Vec<(String, bool, bool)> = group_children(app, chunk)
        .into_iter()
        .map(|child| {
            let handle = &app
                .world()
                .get::<MeshMaterial3d<DefaultVoxelMaterial>>(child)
                .expect("a child has no material of the world")
                .0;
            let materials = app.world().resource::<Assets<DefaultVoxelMaterial>>();
            let mode = materials.get(handle).unwrap().base.alpha_mode;
            (
                format!("{mode:?}"),
                app.world().get::<NotShadowCaster>(child).is_some(),
                app.world()
                    .get::<PropagateOver<NotShadowCaster>>(child)
                    .is_some(),
            )
        })
        .collect();
    shadows.sort();
    shadows
}

/// What [`child_shadows`] returns for a chunk with faces of all three groups,
/// when its blended and multiplied faces cast no shadow or when they cast.
fn expected(glass_casts_none: bool) -> Vec<(String, bool, bool)> {
    vec![
        ("Blend".to_string(), glass_casts_none, glass_casts_none),
        ("Mask(0.5)".to_string(), false, false),
        ("Multiply".to_string(), glass_casts_none, glass_casts_none),
    ]
}

fn set_blended_shadows(app: &mut App, on: bool) {
    app.world_mut()
        .resource_mut::<FaceWorld>()
        .rendering
        .blended_shadows = on;
}

#[test]
fn blended_and_multiplied_children_cast_no_shadow_by_default_and_cutout_children_do() {
    let mut app = settled(FaceWorld::default());

    let chunk = chunk_entity(&mut app, IVec3::NEG_Y);
    assert_eq!(child_shadows(&mut app, chunk), expected(true));
}

#[test]
fn blended_shadows_let_blended_and_multiplied_children_cast_from_the_next_frame() {
    let mut app = settled(FaceWorld::default());
    let chunk = chunk_entity(&mut app, IVec3::NEG_Y);

    set_blended_shadows(&mut app, true);
    app.update();
    assert_eq!(child_shadows(&mut app, chunk), expected(false));

    set_blended_shadows(&mut app, false);
    app.update();
    assert_eq!(child_shadows(&mut app, chunk), expected(true));
}

#[test]
fn a_world_with_blended_shadows_spawns_children_that_cast() {
    let mut app = settled(FaceWorld {
        rendering: MaterialRenderSettings {
            blended_shadows: true,
            ..default()
        },
        ..default()
    });

    let chunk = chunk_entity(&mut app, IVec3::NEG_Y);
    assert_eq!(child_shadows(&mut app, chunk), expected(false));
}

#[test]
fn removing_a_propagated_not_shadow_caster_from_an_ancestor_leaves_it_on_glass() {
    let mut app = settled(FaceWorld::default());
    app.add_plugins(HierarchyPropagatePlugin::<NotShadowCaster>::new(Update));
    let chunk = chunk_entity(&mut app, IVec3::NEG_Y);

    app.world_mut()
        .entity_mut(chunk)
        .insert(Propagate(NotShadowCaster));
    app.update();
    app.update();
    assert!(app.world().get::<NotShadowCaster>(chunk).is_some());
    // It reaches the cutout child too, and the glass keeps its own.
    let cast_none = |mode: &str, over| (mode.to_string(), true, over);
    assert_eq!(
        child_shadows(&mut app, chunk),
        vec![
            cast_none("Blend", true),
            cast_none("Mask(0.5)", false),
            cast_none("Multiply", true),
        ]
    );

    app.world_mut()
        .entity_mut(chunk)
        .remove::<Propagate<NotShadowCaster>>();
    app.update();
    app.update();
    assert!(app.world().get::<NotShadowCaster>(chunk).is_none());
    assert_eq!(child_shadows(&mut app, chunk), expected(true));
}
