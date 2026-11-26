//! Tests of which chunks of a lit world take a slot in its light texture, what
//! a slot's shell holds, and what happens when slots run out.

use std::sync::Arc;

use bevy::ecs::system::RunSystemOnce;
use bevy::mesh::MeshTag;
use bevy::prelude::*;
use bevy::render::render_resource::{TextureDimension, TextureFormat};

use super::super::{chunk_status, update_until};
use super::voxel_light::{app, light_at, lit, Hold, LampWorld, LAMP, STONE};
use crate::light::color::{pack, tag_cut};
use crate::light::route::LightRoute;
use crate::prelude::*;

const HAS_SLOT: u32 = 1 << 31;

/// A material emitting light at level 1, which lights no voxel around it.
const FAINT_LAMP: u8 = 4;

fn chunk_entity(app: &mut App, position: IVec3) -> Option<Entity> {
    app.world_mut()
        .query::<(Entity, &Chunk<LampWorld>)>()
        .iter(app.world())
        .find(|(_, chunk)| chunk.key() == ChunkKey::new(position, 0))
        .map(|(entity, _)| entity)
}

/// The tag of the chunk at `position`, if it shows its mesh.
fn tag_of(app: &mut App, position: IVec3) -> Option<u32> {
    let entity = chunk_entity(app, position)?;
    app.world().get::<MeshTag>(entity).map(|tag| tag.value)
}

fn has_slot(app: &mut App, position: IVec3) -> bool {
    tag_of(app, position).is_some_and(|tag| tag & HAS_SLOT != 0)
}

fn light_is_settled(app: &mut App) -> bool {
    app.world_mut()
        .run_system_once(|voxel_world: VoxelWorld<LampWorld>| {
            voxel_world.light_is_settled()
        })
        .unwrap()
}

/// Runs `app` until the chunks at `positions` show their meshes and light has
/// settled.
fn run_until_shown(app: &mut App, positions: &[IVec3]) {
    update_until(app, "the chunks to show and light to settle", |app| {
        positions.iter().all(|position| {
            chunk_status::<LampWorld>(app, *position) == Some(ChunkStatus::Ready)
                && tag_of(app, *position).is_some()
        }) && light_is_settled(app)
    });
}

/// Runs `app` until `done` holds and light has settled.
fn run_until(app: &mut App, what: &str, mut done: impl FnMut(&mut App) -> bool) {
    update_until(app, what, |app| light_is_settled(app) && done(app));
}

/// The bytes queued for the slot of the chunk at `position`, which has one.
fn slot_bytes(app: &mut App, position: IVec3) -> Vec<u8> {
    let tag = tag_of(app, position).expect("the chunk shows its mesh");
    assert_ne!(tag & HAS_SLOT, 0, "the chunk at {position} has no slot");
    app.world()
        .resource::<LightRoute<LampWorld>>()
        .queued_upload(tag & 0xFF_FFFF)
        .expect("the slot's bytes are queued")
        .to_vec()
}

/// The byte of a slot at the cell of the chunk at `chunk` holding the voxel
/// at `voxel`, which may be in its shell.
fn byte_at(bytes: &[u8], chunk: IVec3, voxel: IVec3) -> u8 {
    let cell = voxel - chunk * 32 + IVec3::ONE;
    assert!(cell.cmpge(IVec3::ZERO).all() && cell.cmplt(IVec3::splat(34)).all());
    bytes[(cell.z + cell.x * 34 + cell.y * 34 * 34) as usize]
}

fn texel(levels: LightLevels) -> u8 {
    levels.sky as u8 | (levels.voxel as u8) << 4
}

/// Ground below y = 1 everywhere, lit only by lamps, spreading in diamonds so
/// that levels drop exactly one per face step.
fn ground(lamps: Vec<(IVec3, u8)>) -> LampWorld {
    LampWorld {
        scene: Arc::new(move |p| {
            if let Some((_, material)) = lamps.iter().find(|(lamp, _)| *lamp == p) {
                WorldVoxel::Solid(*material)
            } else if p.y <= 0 {
                WorldVoxel::Solid(STONE)
            } else {
                WorldVoxel::Air
            }
        }),
        light: Some(lit(LightShape::Diamond)),
        emissive: vec![
            (LAMP, Emission::level(15.0)),
            (FAINT_LAMP, Emission::level(1.0)),
        ],
        ..default()
    }
}

/// The light textures the world's route has allocated: 3D images bigger than
/// one texel.
fn light_textures(app: &App) -> Vec<UVec3> {
    app.world()
        .resource::<Assets<Image>>()
        .iter()
        .filter(|(_, image)| image.texture_descriptor.dimension == TextureDimension::D3)
        .map(|(_, image)| {
            let size = image.texture_descriptor.size;
            UVec3::new(size.width, size.height, size.depth_or_array_layers)
        })
        .filter(|size| *size != UVec3::ONE)
        .collect()
}

#[test]
fn the_slot_rule_counts_voxels_that_touch_a_solid_only_at_an_edge_or_corner() {
    // One solid voxel in the chunk at the origin. A lamp in the chunk beyond
    // its corner lights the voxel touching it at that corner at level 1, and
    // the voxels touching it at an edge or a face at 0.
    let solid = IVec3::splat(28);
    let corner = solid + IVec3::ONE;
    let one_voxel = |lamp: IVec3| LampWorld {
        scene: Arc::new(move |p| {
            if p == solid {
                WorldVoxel::Solid(STONE)
            } else if p == lamp {
                WorldVoxel::Solid(LAMP)
            } else {
                WorldVoxel::Air
            }
        }),
        light: Some(lit(LightShape::Diamond)),
        ..default()
    };
    // Every path from the lamp to the solid's corner crosses chunks of the
    // 2×2×2 block between them, which read as solid until they load.
    let block: Vec<IVec3> = (0..8)
        .map(|i| IVec3::new(i & 1, (i >> 1) & 1, (i >> 2) & 1))
        .collect();
    let run_until_lit = |app: &mut App| {
        run_until(
            app,
            "the block between the lamp and the solid to load",
            |app| {
                block.iter().all(|position| {
                    chunk_status::<LampWorld>(app, *position) == Some(ChunkStatus::Ready)
                })
            },
        );
        run_until_shown(app, &[IVec3::ZERO, IVec3::ONE]);
    };
    let in_reach = IVec3::new(33, 33, 35);
    let mut near = app(one_voxel(in_reach));
    run_until_lit(&mut near);
    assert_eq!(light_at(&mut near, corner).unwrap().voxel, 1.0);
    assert_eq!(
        light_at(&mut near, solid + IVec3::new(1, 1, 0))
            .unwrap()
            .voxel,
        0.0
    );
    assert_eq!(light_at(&mut near, solid + IVec3::X).unwrap().voxel, 0.0);
    assert!(has_slot(&mut near, IVec3::ZERO));

    // One voxel farther, the lamp lights none of them, so every voxel touching
    // the solid sees one level, though the chunk's light varies elsewhere.
    let mut farther = app(one_voxel(in_reach + IVec3::Z));
    run_until_lit(&mut farther);
    assert_eq!(light_at(&mut farther, corner).unwrap().voxel, 0.0);
    assert!(light_at(&mut farther, IVec3::splat(31)).unwrap().voxel > 0.0);
    assert_eq!(tag_of(&mut farther, IVec3::ZERO), Some(0));
}

#[test]
fn an_exposed_emissive_voxel_forces_a_slot() {
    // A lamp at level 1 lights nothing around it, so every face sees level 0.
    let lamp = IVec3::new(16, 1, 16);
    let mut app = app(ground(vec![(lamp, FAINT_LAMP)]));
    run_until_shown(&mut app, &[IVec3::ZERO]);
    assert_eq!(light_at(&mut app, lamp + IVec3::Y).unwrap().voxel, 0.0);

    let bytes = slot_bytes(&mut app, IVec3::ZERO);
    assert_eq!(byte_at(&bytes, IVec3::ZERO, lamp), 0xF0 | 1);
}

/// A crystal of clear glass emitting light at level 1, which lights no voxel
/// around it.
const FAINT_CRYSTAL: u8 = 5;

/// [`ground`] with `stones` and `crystals` set in it, the crystals of
/// [`FAINT_CRYSTAL`].
fn ground_with_crystals(stones: Vec<IVec3>, crystals: Vec<IVec3>) -> LampWorld {
    let ground = ground(Vec::new());
    let below = ground.scene.clone();
    LampWorld {
        scene: Arc::new(move |p| {
            if crystals.contains(&p) {
                WorldVoxel::Solid(FAINT_CRYSTAL)
            } else if stones.contains(&p) {
                WorldVoxel::Solid(STONE)
            } else {
                below(p)
            }
        }),
        emissive: vec![(FAINT_CRYSTAL, Emission::level(1.0))],
        translucent: vec![(FAINT_CRYSTAL, Translucency::blended())],
        ..ground
    }
}

#[test]
fn the_cell_of_an_emissive_crystal_reads_its_glow_and_no_sky_in_a_chunk_with_no_opaque_voxel(
) {
    // The chunk above the ground holds only air and the crystal, whose light
    // at level 1 lights nothing, so only the crystal can call for a slot.
    let crystal = IVec3::new(16, 40, 16);
    let mut app = app(ground_with_crystals(Vec::new(), vec![crystal]));
    run_until_shown(&mut app, &[IVec3::Y]);
    let bytes = slot_bytes(&mut app, IVec3::Y);
    assert_eq!(byte_at(&bytes, IVec3::Y, crystal), 0xF0 | 1);
}

#[test]
fn a_face_across_a_chunk_border_from_an_emissive_crystal_reads_its_glow_in_the_shell() {
    // The stone at x = 31 faces the crystal at x = 32, in the chunk beside.
    let crystal = IVec3::new(32, 1, 16);
    let stone = IVec3::new(31, 1, 16);
    let mut app = app(ground_with_crystals(vec![stone], vec![crystal]));
    run_until_shown(&mut app, &[IVec3::ZERO, IVec3::X]);
    let bytes = slot_bytes(&mut app, IVec3::ZERO);
    assert_eq!(byte_at(&bytes, IVec3::ZERO, crystal), 0xF0 | 1);
}

#[test]
fn an_unloaded_neighbour_never_forces_a_slot() {
    let _holding = Hold::exclusive();
    // Ground under the sky: every face of the chunk at the origin sees sky
    // light 15, and its neighbour along x isn't loaded yet.
    let hold = Hold::new(IVec3::X);
    let mut world = ground(Vec::new());
    world.light = Some(LightPropagation {
        sky_fill: None,
        ..default()
    });
    world.hold = Some(hold.clone());
    let mut app = app(world);
    run_until_shown(&mut app, &[IVec3::ZERO]);
    let tag = tag_of(&mut app, IVec3::ZERO).unwrap();
    assert_eq!(tag & HAS_SLOT, 0, "tag {tag:#x}");

    hold.release();
    run_until_shown(&mut app, &[IVec3::ZERO, IVec3::X]);
    assert_eq!(tag_of(&mut app, IVec3::ZERO), Some(tag));
}

#[test]
fn nothing_is_allocated_while_every_chunks_faces_see_one_level() {
    let mut flat = app(ground(Vec::new()));
    run_until_shown(&mut flat, &[IVec3::ZERO, IVec3::X, IVec3::NEG_Z]);
    assert!(light_textures(&flat).is_empty());

    let mut lit = app(ground(vec![(IVec3::new(16, 1, 16), LAMP)]));
    run_until_shown(&mut lit, &[IVec3::ZERO]);
    assert_eq!(light_textures(&lit), vec![UVec3::new(544, 272, 272)]);
}

#[test]
fn a_flat_chunk_takes_a_slot_when_a_neighbours_plane_stops_matching_and_gives_it_back_when_its_faces_see_one_level(
) {
    // A lamp in the chunk at the origin lights its border beside the chunk
    // along x at level 1 in one voxel, and that chunk's own voxels at 0.
    let lamp = IVec3::new(17, 1, 16);
    let beside = IVec3::X;
    let mut app = app(ground(Vec::new()));
    run_until_shown(&mut app, &[IVec3::ZERO, beside]);
    assert!(!has_slot(&mut app, beside));

    set_voxel(&mut app, lamp, WorldVoxel::Solid(LAMP));
    run_until(&mut app, "the chunk beside to take a slot", |app| {
        has_slot(app, beside)
    });
    assert_eq!(
        light_at(&mut app, IVec3::new(31, 1, 16)).unwrap().voxel,
        1.0
    );
    assert_eq!(
        light_at(&mut app, IVec3::new(32, 1, 16)).unwrap().voxel,
        0.0
    );

    set_voxel(&mut app, lamp, WorldVoxel::Air);
    run_until(&mut app, "the chunk beside to give its slot back", |app| {
        tag_of(app, beside) == Some(0)
    });
}

#[test]
fn faces_on_chunk_boundaries_read_their_neighbours_light_through_the_shell() {
    let lamp = IVec3::new(17, 1, 16);
    let beside = IVec3::X;
    let mut app = app(ground(vec![(lamp, LAMP)]));
    run_until_shown(&mut app, &[IVec3::ZERO, beside]);

    let bytes = slot_bytes(&mut app, beside);
    for voxel in [
        IVec3::new(31, 1, 16),
        IVec3::new(31, 1, 15),
        IVec3::new(31, 2, 16),
    ] {
        let levels = light_at(&mut app, voxel).unwrap();
        assert_eq!(byte_at(&bytes, beside, voxel), texel(levels), "at {voxel}");
    }
    assert_eq!(byte_at(&bytes, beside, IVec3::new(31, 1, 16)), 0x10);
    // Edges and corners of the shell stay dark.
    assert_eq!(byte_at(&bytes, beside, IVec3::new(31, 1, 31 + 1)), 0);
    assert_eq!(byte_at(&bytes, beside, IVec3::new(31, 32, 32)), 0);

    // The lamp's own chunk reads its neighbour's border the same way, here
    // the ground of the chunk below.
    let bytes = slot_bytes(&mut app, IVec3::ZERO);
    assert_eq!(byte_at(&bytes, IVec3::ZERO, IVec3::new(16, -1, 16)), 0);
    assert_eq!(byte_at(&bytes, IVec3::ZERO, lamp), 0xF0 | 15);
}

#[test]
fn when_slots_run_out_the_farthest_holder_falls_back_to_flat_light_and_a_warning_is_logged_once(
) {
    let _holding = Hold::exclusive();
    // One slot. The lamp in the far chunk takes it first, while the chunk at
    // the origin, where the camera is, waits.
    let near = IVec3::splat(16);
    let far = IVec3::new(80, 16, 16);
    let hold = Hold::new(IVec3::ZERO);
    let mut world = LampWorld {
        scene: Arc::new(move |p| {
            if p == near || p == far {
                WorldVoxel::Solid(LAMP)
            } else {
                WorldVoxel::Air
            }
        }),
        light: Some(LightPropagation {
            slot_capacity: 1,
            ..lit(LightShape::Diamond)
        }),
        hold: Some(hold.clone()),
        ..default()
    };
    world.spawning_distance = 3;
    let mut app = app(world);
    let far_chunk = IVec3::new(2, 0, 0);
    run_until_shown(&mut app, &[far_chunk]);
    assert!(has_slot(&mut app, far_chunk));
    assert!(!app
        .world()
        .resource::<LightRoute<LampWorld>>()
        .warned_full());

    hold.release();
    run_until_shown(&mut app, &[IVec3::ZERO, far_chunk]);
    assert!(has_slot(&mut app, IVec3::ZERO));
    // The voxels touching the far lamp see 14 at its faces, 13 at its edges
    // and 12 at its corners, so 13 is the most common.
    assert_eq!(tag_of(&mut app, far_chunk), Some(13 << 4));
    assert!(app
        .world()
        .resource::<LightRoute<LampWorld>>()
        .warned_full());
}

fn set_voxel(app: &mut App, position: IVec3, voxel: WorldVoxel) {
    app.world_mut()
        .run_system_once(move |mut voxel_world: VoxelWorld<LampWorld>| {
            voxel_world.set_voxel(position, voxel)
        })
        .unwrap();
}

/// A lamp material that gives off orange light at level 15.
const ORANGE_LAMP: u8 = 5;

/// A lamp material that gives off grey light at level 15.
///
/// A light colour counts only by its hue and saturation, so grey light is
/// white light.
const GREY_LAMP: u8 = 6;

/// The tag bit set on a chunk with a slot that shows a light colour other
/// than white.
const COLORED: u32 = 1 << 29;

/// Returns `world` with the orange and grey lamp materials added to its
/// emissive list.
fn with_colors(mut world: LampWorld) -> LampWorld {
    world.emissive.extend([
        (
            ORANGE_LAMP,
            Emission::level(15.0).with_color(bevy::color::palettes::css::ORANGE),
        ),
        (
            GREY_LAMP,
            Emission::level(15.0).with_color(Color::srgb(0.4, 0.4, 0.4)),
        ),
    ]);
    world
}

/// Returns `tag` with the index of its slot cleared, if it has a slot.
///
/// Chunks take slots in the order their light lands, so two runs of a world
/// can give a chunk different slots. The rest of the tag is the same in both
/// runs.
fn without_slot(tag: u32) -> u32 {
    if tag & HAS_SLOT != 0 {
        tag & !0xFF_FFFF
    } else {
        tag
    }
}

/// Returns the tags, without their slots, of the chunks at `positions` in
/// `world`, once they show and light has settled.
fn tags(world: LampWorld, positions: &[IVec3]) -> Vec<Option<u32>> {
    let mut app = app(world);
    run_until_shown(&mut app, positions);
    positions
        .iter()
        .map(|position| tag_of(&mut app, *position).map(without_slot))
        .collect()
}

/// Returns the size of each colour texture that the route of the world has
/// made. A colour texture is an `R16Uint` image bigger than the one-texel
/// placeholder.
fn color_textures(app: &App) -> Vec<UVec3> {
    app.world()
        .resource::<Assets<Image>>()
        .iter()
        .filter(|(_, image)| image.texture_descriptor.format == TextureFormat::R16Uint)
        .map(|(_, image)| {
            let size = image.texture_descriptor.size;
            UVec3::new(size.width, size.height, size.depth_or_array_layers)
        })
        .filter(|size| *size != UVec3::ONE)
        .collect()
}

/// Returns the packed light colour that `light_at` reads at `position`.
fn packed_at(app: &mut App, position: IVec3) -> u16 {
    pack(light_at(app, position).unwrap().voxel_color)
}

const AROUND: [IVec3; 5] = [IVec3::ZERO, IVec3::X, IVec3::NEG_X, IVec3::Z, IVec3::NEG_Z];

#[test]
fn a_world_whose_emissions_are_white_or_grey_has_a_white_worlds_tags_and_no_colour_texture(
) {
    let lamps = |second| {
        with_colors(ground(vec![
            (IVec3::new(16, 1, 16), LAMP),
            (IVec3::new(30, 1, 5), second),
        ]))
    };
    let mut grey = lamps(GREY_LAMP);
    grey.emissive
        .retain(|(material, _)| *material != ORANGE_LAMP);
    let mut white = lamps(LAMP);
    white.emissive = ground(Vec::new()).emissive;
    assert_eq!(tags(grey.clone(), &AROUND), tags(white, &AROUND));

    let mut app = app(grey);
    run_until_shown(&mut app, &AROUND);
    assert!(has_slot(&mut app, IVec3::ZERO));
    assert!(color_textures(&app).is_empty());
}

#[test]
fn a_one_colour_chunk_with_a_slot_sets_bit_29_and_its_entry_holds_its_colour() {
    let lamp = IVec3::new(16, 1, 16);
    let mut app = app(with_colors(ground(vec![(lamp, ORANGE_LAMP)])));
    // On the frame on which the chunk first shows its slot, the tag of the
    // chunk, the bytes of the slot and the entry of the slot are all queued.
    update_until(&mut app, "the lamp's chunk to show its slot", |app| {
        has_slot(app, IVec3::ZERO)
    });
    let tag = tag_of(&mut app, IVec3::ZERO).unwrap();
    let slot = tag & 0xFF_FFFF;
    let route = app.world().resource::<LightRoute<LampWorld>>();
    assert!(route.queued_upload(slot).is_some());
    assert!(route.queued_entry(slot).is_some(), "tag {tag:#x}");

    run_until_shown(&mut app, &[IVec3::ZERO]);
    let tag = tag_of(&mut app, IVec3::ZERO).unwrap();
    assert_eq!(tag & !0xFF_FFFF, HAS_SLOT | COLORED, "tag {tag:#x}");
    let orange = packed_at(&mut app, lamp + IVec3::Y);
    assert_ne!(orange, 0);
    let route = app.world().resource::<LightRoute<LampWorld>>();
    assert_eq!(route.queued_entry(tag & 0xFF_FFFF), Some(orange));
    assert_eq!(color_textures(&app), vec![UVec3::new(16, 8, 16)]);
}

#[test]
fn a_white_chunk_in_a_coloured_world_has_a_white_worlds_tag() {
    // An orange lamp stands three chunks east, where its light can't reach the
    // chunks around the origin.
    let orange = IVec3::new(112, 1, 16);
    let world = |far| LampWorld {
        spawning_distance: 3,
        ..with_colors(ground(vec![(IVec3::new(16, 1, 16), LAMP), (orange, far)]))
    };
    let far = IVec3::new(3, 0, 0);
    let positions = [AROUND.as_slice(), &[far]].concat();
    let colored = tags(world(ORANGE_LAMP), &positions);
    let white = tags(world(LAMP), &positions);
    assert_eq!(colored[..AROUND.len()], white[..AROUND.len()]);
    assert_eq!(colored.last().unwrap().unwrap() & COLORED, COLORED);
    assert_eq!(white.last().unwrap().unwrap() & COLORED, 0);
}

#[test]
fn a_one_colour_chunk_with_no_slot_carries_its_colour_in_bits_16_to_29() {
    let _holding = Hold::exclusive();
    // The world has one slot, as in the test of slots running out with white
    // lamps. The far chunk takes the slot first and gives it to the chunk at
    // the origin once that chunk arrives. The far chunk then shows its most
    // common level.
    let near = IVec3::splat(16);
    let far = IVec3::new(80, 16, 16);
    let hold = Hold::new(IVec3::ZERO);
    let mut world = with_colors(LampWorld {
        scene: Arc::new(move |p| {
            if p == near || p == far {
                WorldVoxel::Solid(ORANGE_LAMP)
            } else {
                WorldVoxel::Air
            }
        }),
        light: Some(LightPropagation {
            slot_capacity: 1,
            ..lit(LightShape::Diamond)
        }),
        hold: Some(hold.clone()),
        ..default()
    });
    world.spawning_distance = 3;
    let mut app = app(world);
    let far_chunk = IVec3::new(2, 0, 0);
    run_until_shown(&mut app, &[far_chunk]);
    hold.release();
    run_until_shown(&mut app, &[IVec3::ZERO, far_chunk]);
    assert!(has_slot(&mut app, IVec3::ZERO));

    let orange = packed_at(&mut app, far + IVec3::X);
    let tag = tag_of(&mut app, far_chunk).unwrap();
    assert_eq!(
        tag & 0xFFFF,
        13 << 4,
        "the levels a white lamp's chunk shows"
    );
    assert_eq!(tag >> 16, tag_cut(orange), "tag {tag:#x}");
    assert_ne!(tag >> 16, 0);
    assert_eq!(tag & 1 << 28, 0);
}

#[test]
fn a_change_of_precision_replaces_the_colour_texture() {
    let lamp = IVec3::new(16, 1, 16);
    let mut world = with_colors(ground(vec![(lamp, ORANGE_LAMP)]));
    let mut app = app(world.clone());
    run_until_shown(&mut app, &[IVec3::ZERO]);
    let color_texture = |app: &App| {
        app.world()
            .resource::<LightRoute<LampWorld>>()
            .color_texture()
    };
    let before = color_texture(&app).id();
    assert_eq!(color_textures(&app).len(), 1);

    world.light = Some(LightPropagation {
        precision: LightPrecision::Steps256,
        ..lit(LightShape::Diamond)
    });
    *app.world_mut().resource_mut::<LampWorld>() = world;
    run_until(&mut app, "the colour texture to be replaced", |app| {
        let now = color_texture(app);
        now.id() != before
            && now
                != app
                    .world()
                    .resource::<LightRoute<LampWorld>>()
                    .color_placeholder
    });
    run_until_shown(&mut app, &[IVec3::ZERO]);
    let tag = tag_of(&mut app, IVec3::ZERO).unwrap();
    assert_eq!(tag & !0xFF_FFFF, HAS_SLOT | COLORED, "tag {tag:#x}");
    update_until(&mut app, "the old colour texture to be dropped", |app| {
        app.world()
            .resource::<Assets<Image>>()
            .get(before)
            .is_none()
    });
    assert_eq!(color_textures(&app).len(), 1);
}

#[test]
fn a_chunk_whose_faces_see_several_colours_takes_a_colour_slot() {
    // A dim blue lamp mixes blue into the few voxels it lights. Those voxels
    // lie far from the orange lamp, whose light is pure orange everywhere else.
    let orange = IVec3::new(8, 1, 16);
    let blue = IVec3::new(24, 1, 16);
    let mut world =
        with_colors(ground(vec![(orange, ORANGE_LAMP), (blue, DIM_BLUE_LAMP)]));
    world.emissive.push((
        DIM_BLUE_LAMP,
        Emission::level(4.0).with_color(bevy::color::palettes::css::BLUE),
    ));
    let mut app = app(world);
    run_until_shown(&mut app, &[IVec3::ZERO]);
    let pure = packed_at(&mut app, orange + IVec3::Y);
    let tinted = packed_at(&mut app, blue + IVec3::Y);
    assert_ne!(tinted, pure);
    let tag = tag_of(&mut app, IVec3::ZERO).unwrap();
    assert_eq!(tag & !0xFF_FFFF, HAS_SLOT | COLORED, "tag {tag:#x}");
    let bytes = color_slot_bytes(&mut app, IVec3::ZERO);
    assert_eq!(color_at(&bytes, IVec3::ZERO, orange + IVec3::Y), pure);
    assert_eq!(color_at(&bytes, IVec3::ZERO, blue + IVec3::Y), tinted);
}

/// A lamp material that gives off blue light at level 4.
const DIM_BLUE_LAMP: u8 = 7;

/// A lamp material that gives off red light at level 15.
const RED_LAMP: u8 = 8;

/// Returns the entry queued for the slot of the chunk at `position`. The
/// chunk must have a slot.
fn entry_of(app: &mut App, position: IVec3) -> u16 {
    let tag = tag_of(app, position).expect("the chunk shows its mesh");
    assert_ne!(tag & HAS_SLOT, 0, "the chunk at {position} has no slot");
    app.world()
        .resource::<LightRoute<LampWorld>>()
        .queued_entry(tag & 0xFF_FFFF)
        .expect("the slot's entry is queued")
}

/// Returns the bytes queued for the colour slot of the chunk at `position`.
/// The chunk must have a colour slot.
fn color_slot_bytes(app: &mut App, position: IVec3) -> Vec<u8> {
    let entry = entry_of(app, position);
    assert_eq!(entry >> 14, 3, "the chunk at {position} has no colour slot");
    app.world()
        .resource::<LightRoute<LampWorld>>()
        .queued_color_upload(u32::from(entry & 0x3FFF))
        .expect("the colour slot's bytes are queued")
        .to_vec()
}

/// Returns the packed light colour that `bytes`, the colour slot of the chunk
/// at `chunk`, holds for the voxel at `voxel`. The voxel may lie in the shell
/// of the colour slot.
fn color_at(bytes: &[u8], chunk: IVec3, voxel: IVec3) -> u16 {
    let cell = voxel - chunk * 32 + IVec3::ONE;
    assert!(cell.cmpge(IVec3::ZERO).all() && cell.cmplt(IVec3::splat(34)).all());
    let at = 2 * (cell.z + cell.x * 34 + cell.y * 34 * 34) as usize;
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

/// The position of the red lamp of [`walled`], in the chunk east of the
/// origin.
const RED_AT: IVec3 = IVec3::new(40, 1, 16);

/// Returns ground lit by a lamp of material `own` in the chunk at the origin,
/// and by a red lamp in the chunk east of it.
///
/// A wall fills the voxels at x = 31 of the chunk at the origin, between the
/// two lamps. The light of neither lamp gets past the wall.
fn walled(own: u8) -> LampWorld {
    let lamp = IVec3::new(16, 1, 16);
    let mut world = with_colors(ground(Vec::new()));
    world.scene = Arc::new(move |p| {
        if p == lamp {
            WorldVoxel::Solid(own)
        } else if p == RED_AT {
            WorldVoxel::Solid(RED_LAMP)
        } else if p.y <= 0 || (p.x == 31 && p.y < 32) {
            WorldVoxel::Solid(STONE)
        } else {
            WorldVoxel::Air
        }
    });
    world.emissive.push((
        RED_LAMP,
        Emission::level(15.0).with_color(bevy::color::palettes::css::RED),
    ));
    world
}

#[test]
fn a_white_lit_chunk_with_a_wall_facing_a_red_lit_neighbour_takes_a_colour_slot() {
    let mut app = app(walled(LAMP));
    run_until_shown(&mut app, &[IVec3::ZERO, IVec3::X]);
    assert_eq!(packed_at(&mut app, IVec3::new(16, 2, 16)), 0);
    assert_ne!(packed_at(&mut app, IVec3::new(32, 1, 16)), 0);

    let tag = tag_of(&mut app, IVec3::ZERO).unwrap();
    assert_eq!(tag & !0xFF_FFFF, HAS_SLOT | COLORED, "tag {tag:#x}");
    let entry = entry_of(&mut app, IVec3::ZERO);
    assert_eq!(entry >> 14, 3, "entry {entry:#x}");
    // The faces of the chunk lit red see red alone, so that chunk takes no
    // colour slot.
    assert_ne!(entry_of(&mut app, IVec3::X) >> 14, 3);
}

#[test]
fn a_colour_slot_holds_its_voxels_colours_and_its_neighbours_border_colours_and_goes_back_once_its_faces_see_one(
) {
    let lamp = IVec3::new(16, 1, 16);
    let mut app = app(walled(ORANGE_LAMP));
    run_until_shown(&mut app, &[IVec3::ZERO, IVec3::X]);
    let orange = packed_at(&mut app, lamp + IVec3::Y);
    let red = packed_at(&mut app, IVec3::new(32, 1, 16));
    assert_ne!(orange, 0);
    assert_ne!(red, 0);
    assert_ne!(red, orange);

    let bytes = color_slot_bytes(&mut app, IVec3::ZERO);
    let lit = IVec3::new(20, 3, 18);
    assert_eq!(color_at(&bytes, IVec3::ZERO, lit), packed_at(&mut app, lit));
    assert_eq!(
        color_at(&bytes, IVec3::ZERO, lamp),
        orange,
        "the lamp's own colour"
    );
    // An open voxel beyond the reach of the lamp holds 0, which means no
    // light colour.
    let dark = IVec3::new(16, 20, 16);
    assert_eq!(light_at(&mut app, dark).unwrap().voxel, 0.0);
    assert_eq!(color_at(&bytes, IVec3::ZERO, dark), 0);
    assert_eq!(color_at(&bytes, IVec3::ZERO, IVec3::new(16, 0, 16)), 0);
    assert_eq!(color_at(&bytes, IVec3::ZERO, IVec3::new(31, 1, 16)), 0);
    for shell in [IVec3::new(32, 1, 16), IVec3::new(32, 3, 12)] {
        assert_eq!(
            color_at(&bytes, IVec3::ZERO, shell),
            packed_at(&mut app, shell),
            "at {shell}"
        );
    }

    set_voxel(&mut app, RED_AT, WorldVoxel::Air);
    run_until(&mut app, "the chunk to give its colour slot back", |app| {
        tag_of(app, IVec3::ZERO).is_some_and(|tag| tag & HAS_SLOT != 0)
            && entry_of(app, IVec3::ZERO) == orange
    });
    let tag = tag_of(&mut app, IVec3::ZERO).unwrap();
    assert_eq!(tag & !0xFF_FFFF, HAS_SLOT | COLORED, "tag {tag:#x}");
    let route = app.world().resource::<LightRoute<LampWorld>>();
    assert_eq!(route.counters.color_given_back, 1);
}

#[test]
fn a_change_of_precision_gives_chunks_colour_slots_again_as_their_light_lands() {
    let mut world = walled(LAMP);
    let mut app = app(world.clone());
    run_until_shown(&mut app, &[IVec3::ZERO, IVec3::X]);
    let color_texture = |app: &App| {
        app.world()
            .resource::<LightRoute<LampWorld>>()
            .color_texture()
    };
    let before = color_texture(&app).id();
    assert_eq!(
        color_slot_bytes(&mut app, IVec3::ZERO).len(),
        2 * 34 * 34 * 34
    );

    world.light = Some(LightPropagation {
        precision: LightPrecision::Steps256,
        ..lit(LightShape::Diamond)
    });
    *app.world_mut().resource_mut::<LampWorld>() = world;
    run_until(&mut app, "the colour texture to be replaced", |app| {
        let now = color_texture(app);
        now.id() != before
            && now
                != app
                    .world()
                    .resource::<LightRoute<LampWorld>>()
                    .color_placeholder
    });
    run_until_shown(&mut app, &[IVec3::ZERO, IVec3::X]);
    let bytes = color_slot_bytes(&mut app, IVec3::ZERO);
    let shell = IVec3::new(32, 1, 16);
    assert_eq!(
        color_at(&bytes, IVec3::ZERO, shell),
        packed_at(&mut app, shell)
    );
}
