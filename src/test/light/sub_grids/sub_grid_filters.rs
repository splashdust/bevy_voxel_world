//! Tests of the light of sub-grids through light filters: sky along
//! enclosure lines through windscreens and side windows, a lamp behind red
//! glass, and edits and changes of the declaration that change the drops of
//! lines. Read through `grid(g).light_at`, in a world of open sky, so the
//! sky a voxel reads is the sky of the sub-grid.

use std::collections::HashMap;

use bevy::prelude::*;

use super::enclosure::{
    grid_light, grid_sky, hollow, open_sky, run, set_in, settle_light,
};
use crate::prelude::*;
use crate::test::light::edits::settle;
use crate::test::light::filters::{translucent, DIM_GLASS, GLASS};
use crate::test::light::voxel_light::{app, Hold, LampWorld, LAMP, STONE};

/// Glass that passes only red light, and drops none of it.
pub(super) const PURE_RED_GLASS: u8 = 10;

/// The sky reach of these scenes. At reach 14, a drop of 2 levels takes 2
/// rounds, so direct sky behind dimming glass reads 13.
const SKY_REACH: u8 = 14;

/// The translucent materials of these scenes: those of the filter tests, and
/// glass that passes only red.
fn materials() -> Vec<(u8, Translucency)> {
    let mut materials = translucent();
    materials.push((
        PURE_RED_GLASS,
        Translucency::blended().with_light_filter(
            LightFilter::dim(0.0).with_color(Color::linear_rgb(1.0, 0.0, 0.0)),
        ),
    ));
    materials
}

/// A world of open sky declaring [`materials`].
fn glass_sky() -> LampWorld {
    LampWorld {
        translucent: materials(),
        ..open_sky(SKY_REACH)
    }
}

/// Spawns a sub-grid at `transform` holding each of `voxels`, a material at
/// a position.
pub(super) fn spawn_voxels(
    app: &mut App,
    transform: Transform,
    voxels: HashMap<IVec3, u8>,
) -> Entity {
    run(app, move |voxel_world| {
        let entity = voxel_world.spawn_sub_grid(transform);
        let mut grid = voxel_world.grid_mut(Grid::SubGrid(entity)).unwrap();
        for (position, material) in &voxels {
            grid.set_voxel(*position, WorldVoxel::Solid(*material));
        }
        entity
    })
}

/// Stone at each of `solids`, and `material` at each of `panes`.
pub(super) fn with_panes(
    solids: impl IntoIterator<Item = IVec3>,
    panes: &[IVec3],
    material: u8,
) -> HashMap<IVec3, u8> {
    let mut voxels: HashMap<IVec3, u8> = solids.into_iter().map(|p| (p, STONE)).collect();
    for pane in panes {
        voxels.insert(*pane, material);
    }
    voxels
}

/// A closed cabin from (0, 0, 0) to (10, 8, 10) with a windscreen of
/// `material` in its roof, over the columns at x and z from 4 to 6.
pub(super) fn cabin_with_windscreen(material: u8) -> HashMap<IVec3, u8> {
    let (min, max) = (IVec3::ZERO, IVec3::new(10, 8, 10));
    let panes: Vec<IVec3> = (4..=6)
        .flat_map(|x| (4..=6).map(move |z| IVec3::new(x, max.y, z)))
        .collect();
    with_panes(hollow(min, max), &panes, material)
}

/// The voxels inside the cabin under the middle of its windscreen.
pub(super) fn under_windscreen() -> Vec<IVec3> {
    (1..=7).map(|y| IVec3::new(5, y, 5)).collect()
}

#[test]
fn sky_behind_a_clear_windscreen_is_whole_and_behind_dimming_glass_drops_by_its_drop() {
    for (material, sub_grid_sky, expected) in [
        (GLASS, SubGridSky::Enclosed, 15.0),
        (DIM_GLASS, SubGridSky::Enclosed, 13.0),
        (STONE, SubGridSky::Enclosed, 0.0),
        // Under `World`, every voxel that isn't opaque has direct sky.
        (DIM_GLASS, SubGridSky::World, 15.0),
    ] {
        let mut world = glass_sky();
        world.light.as_mut().unwrap().sub_grid_sky = sub_grid_sky;
        let mut app = app(world);
        settle(&mut app, "the world to settle");
        let entity = spawn_voxels(
            &mut app,
            Transform::from_xyz(-5.0, 4.0, -5.0),
            cabin_with_windscreen(material),
        );
        settle_light(&mut app, "the cabin to settle");

        let read = grid_sky(&mut app, entity, &under_windscreen());
        assert_eq!(
            read,
            vec![expected; 7],
            "under a windscreen of {material} under {sub_grid_sky:?}"
        );
        // A corner beside the windscreen takes sky only from the voxels
        // under it, so it reads darker.
        let corner = grid_sky(&mut app, entity, &[IVec3::new(1, 1, 1)]);
        assert!(
            corner[0] < expected || expected == 0.0 || sub_grid_sky == SubGridSky::World
        );
    }
}

/// A closed hull from (0, 0, 0) to (100, 8, 8), four chunks long, with a
/// window of `material` in its -X end at y = 4 and z = 4.
fn hull_with_window(material: u8) -> HashMap<IVec3, u8> {
    with_panes(
        hollow(IVec3::ZERO, IVec3::new(100, 8, 8)),
        &[HULL_WINDOW],
        material,
    )
}

const HULL_WINDOW: IVec3 = IVec3::new(0, 4, 4);

/// A voxel in line with the window of the hull, three chunks from it, far
/// past the sky reach.
const IN_LINE: IVec3 = IVec3::new(90, 4, 4);

/// A voxel beside [`IN_LINE`], out of line with the window.
const BESIDE_LINE: IVec3 = IVec3::new(90, 4, 6);

/// Spawns [`hull_with_window`] in a world of open sky and settles it.
fn hull_app(material: u8) -> (App, Entity) {
    let mut app = app(glass_sky());
    settle(&mut app, "the world to settle");
    let entity = spawn_voxels(
        &mut app,
        Transform::from_xyz(-50.0, 4.0, -4.0),
        hull_with_window(material),
    );
    settle_light(&mut app, "the hull to settle");
    (app, entity)
}

#[test]
fn a_voxel_in_line_with_a_side_window_has_direct_sky_along_that_axis() {
    for (material, expected) in [(GLASS, 15.0), (DIM_GLASS, 13.0), (STONE, 0.0)] {
        let (mut app, entity) = hull_app(material);
        let read = grid_sky(&mut app, entity, &[IN_LINE, BESIDE_LINE]);
        assert_eq!(read[0], expected, "in line with a window of {material}");
        // Beside the line, sky spreads from it and fades.
        assert!(
            read[1] < expected || expected == 0.0 && read[1] == 0.0,
            "beside the line of a window of {material}: {read:?}"
        );
    }
}

#[test]
fn a_lamp_behind_red_glass_of_a_sub_grid_lights_it_red() {
    let mut world = glass_sky();
    world.light.as_mut().unwrap().sky = Sky::Off;
    let mut app = app(world);
    settle(&mut app, "the world to settle");
    let (min, max) = (IVec3::ZERO, IVec3::new(12, 8, 8));
    let wall: Vec<IVec3> = (1..=7)
        .flat_map(|y| (1..=7).map(move |z| IVec3::new(6, y, z)))
        .collect();
    let mut voxels = with_panes(hollow(min, max), &wall, PURE_RED_GLASS);
    voxels.insert(IVec3::new(3, 4, 4), LAMP);
    let entity = spawn_voxels(&mut app, Transform::from_xyz(-6.0, 4.0, -4.0), voxels);
    settle_light(&mut app, "the box to settle");

    let read = grid_light(
        &mut app,
        entity,
        &[IVec3::new(4, 4, 4), IVec3::new(9, 4, 4)],
    );
    let (before, past) = (read[0], read[1]);
    assert!(before.voxel > 0.0 && before.voxel_color == LinearRgba::WHITE);
    assert!(past.voxel > 0.0, "the lamp lights past the glass");
    let color = past.voxel_color;
    assert_eq!(
        (color.green, color.blue),
        (0.0, 0.0),
        "red past the glass: {color:?}"
    );
    assert!(color.red > 0.0);
}

#[test]
fn an_edit_to_a_window_relights_the_chunks_along_its_line_far_past_its_reach() {
    let (mut app, entity) = hull_app(GLASS);
    assert_eq!(grid_sky(&mut app, entity, &[IN_LINE]), vec![15.0]);

    for (material, expected) in [(DIM_GLASS, 13.0), (GLASS, 15.0), (STONE, 0.0)] {
        set_in(
            &mut app,
            entity,
            vec![(HULL_WINDOW, WorldVoxel::Solid(material))],
        );
        settle_light(&mut app, "the window edit to settle");
        assert_eq!(
            grid_sky(&mut app, entity, &[IN_LINE]),
            vec![expected],
            "after the window became {material}"
        );
    }
}

/// Changes the light filter of `material` in the world of `app`.
fn set_filter(app: &mut App, material: u8, filter: LightFilter) {
    let mut world = app.world_mut().resource_mut::<LampWorld>();
    for (declared, translucency) in world.translucent.iter_mut() {
        if *declared == material {
            *translucency = translucency.with_light_filter(filter);
        }
    }
}

#[test]
fn a_filter_change_rebuilds_the_drops_of_the_lines_of_a_sub_grid_before_relighting() {
    let (mut app, entity) = hull_app(DIM_GLASS);
    assert_eq!(grid_sky(&mut app, entity, &[IN_LINE]), vec![13.0]);

    for (dim, expected) in [(0.0, 15.0), (4.0, 11.0), (2.0, 13.0)] {
        set_filter(&mut app, DIM_GLASS, LightFilter::dim(dim));
        settle_light(&mut app, "the filter change to settle");
        assert_eq!(
            grid_sky(&mut app, entity, &[IN_LINE]),
            vec![expected],
            "after the change to dim({dim})"
        );
    }
}

#[test]
fn making_glass_opaque_reruns_the_sub_grid_chunks_holding_it_and_their_light_follows() {
    let (mut app, entity) = hull_app(GLASS);
    assert_eq!(grid_sky(&mut app, entity, &[IN_LINE]), vec![15.0]);

    app.world_mut()
        .resource_mut::<LampWorld>()
        .translucent
        .retain(|(material, _)| *material != GLASS);
    settle_light(&mut app, "making glass opaque to settle");
    assert_eq!(
        grid_sky(&mut app, entity, &[IN_LINE]),
        vec![0.0],
        "opaque glass closes the line"
    );

    app.world_mut().resource_mut::<LampWorld>().translucent = materials();
    settle_light(&mut app, "making glass translucent to settle");
    assert_eq!(
        grid_sky(&mut app, entity, &[IN_LINE]),
        vec![15.0],
        "translucent glass opens it again"
    );
}

/// A closed box lit by a lamp, with a wall of [`DIM_GLASS`] across it.
fn lamp_behind_dimming_glass() -> HashMap<IVec3, u8> {
    let (min, max) = (IVec3::ZERO, IVec3::new(12, 8, 8));
    let wall: Vec<IVec3> = (1..=7)
        .flat_map(|y| (1..=7).map(move |z| IVec3::new(6, y, z)))
        .collect();
    let mut voxels = with_panes(hollow(min, max), &wall, DIM_GLASS);
    voxels.insert(IVec3::new(3, 4, 4), LAMP);
    voxels
}

/// The voxel past the wall of [`lamp_behind_dimming_glass`].
const PAST_THE_WALL: IVec3 = IVec3::new(9, 4, 4);

#[test]
fn a_sub_grid_chunk_task_running_through_a_filter_change_lands_with_the_new_filter() {
    let _holding = Hold::exclusive();
    let mut dark = glass_sky();
    dark.light.as_mut().unwrap().sky = Sky::Off;
    let at = Transform::from_xyz(-6.0, 4.0, -4.0);

    let mut reference = app(dark.clone());
    set_filter(&mut reference, DIM_GLASS, LightFilter::dim(5.0));
    settle(&mut reference, "the reference world to settle");
    let entity = spawn_voxels(&mut reference, at, lamp_behind_dimming_glass());
    settle_light(&mut reference, "the reference box to settle");
    let expected = grid_light(&mut reference, entity, &[PAST_THE_WALL])[0].voxel;

    let mut app = app(dark);
    settle(&mut app, "the world to settle");
    // The only chunk of the sub-grid is at the origin of its grid, and its
    // chunk task waits there until the hold is released.
    let hold = Hold::new(IVec3::ZERO);
    app.world_mut().resource_mut::<LampWorld>().mesh_hold = Some(hold.clone());
    let entity = spawn_voxels(&mut app, at, lamp_behind_dimming_glass());
    for _ in 0..5 {
        app.update();
    }
    assert!(
        hold.waited.load(std::sync::atomic::Ordering::Acquire) > 0,
        "the chunk task of the sub-grid waits"
    );
    set_filter(&mut app, DIM_GLASS, LightFilter::dim(5.0));
    app.update();
    hold.release();
    settle_light(&mut app, "the held chunk to land");
    assert_eq!(
        grid_light(&mut app, entity, &[PAST_THE_WALL])[0].voxel,
        expected,
        "past the wall after the change to dim(5)"
    );
}

#[test]
fn an_emissive_translucent_voxel_of_a_sub_grid_reads_its_own_glow_and_no_sky() {
    const CRYSTAL: u8 = 13;
    let mut world = glass_sky();
    world.translucent.push((CRYSTAL, Translucency::blended()));
    world.emissive.push((CRYSTAL, Emission::level(9.0)));
    let mut app = app(world);
    settle(&mut app, "the world to settle");
    let crystal = IVec3::new(2, 1, 2);
    let entity = spawn_voxels(
        &mut app,
        Transform::from_xyz(-2.0, 4.0, -2.0),
        HashMap::from([(IVec3::ZERO, STONE), (crystal, CRYSTAL)]),
    );
    settle_light(&mut app, "the sub-grid to settle");
    let read = grid_light(&mut app, entity, &[crystal])[0];
    assert_eq!((read.sky, read.voxel), (0.0, 9.0), "{read:?}");
}

#[test]
fn enclosure_closes_in_a_glass_voxel_of_a_closed_cabin_as_it_does_the_air_beside_it() {
    let mut app = app(glass_sky());
    settle(&mut app, "the world to settle");
    // A closed cabin of stone, split by a wall of glass at x = 5.
    let (min, max) = (IVec3::ZERO, IVec3::new(10, 8, 10));
    let wall: Vec<IVec3> = (1..=7)
        .flat_map(|y| (1..=9).map(move |z| IVec3::new(5, y, z)))
        .collect();
    let entity = spawn_voxels(
        &mut app,
        Transform::from_xyz(-5.0, 4.0, -5.0),
        with_panes(hollow(min, max), &wall, GLASS),
    );
    settle_light(&mut app, "the cabin to settle");
    let read = grid_sky(
        &mut app,
        entity,
        &[IVec3::new(5, 4, 5), IVec3::new(4, 4, 5)],
    );
    assert_eq!(read, vec![0.0, 0.0], "in the glass and beside it");
}

#[test]
fn a_voxel_where_a_glass_hangar_has_no_chunk_reads_closed_in() {
    let mut app = app(glass_sky());
    settle(&mut app, "the world to settle");
    // A hollow box of dimming glass whose middle chunk position holds no
    // voxel of it, so the sub-grid has no chunk there.
    let (min, max) = (IVec3::ZERO, IVec3::splat(100));
    let walls: Vec<IVec3> = hollow(min, max).into_iter().collect();
    let entity = spawn_voxels(
        &mut app,
        Transform::from_xyz(-50.0, 4.0, -50.0),
        with_panes(std::iter::empty(), &walls, DIM_GLASS),
    );
    settle_light(&mut app, "the hangar to settle");
    let read = grid_light(&mut app, entity, &[IVec3::splat(48)])[0];
    assert_eq!(read.sky, 0.0, "{read:?}");
}
