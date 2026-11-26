//! The hull `chunk_lifecycle`'s vehicle scenarios fly: an airship of voxels
//! built in a sub-grid by voxel edits.
//!
//! Its envelope is a hollow ellipsoid, long along z, with walls
//! [`WALL`] voxels thick. A gondola hangs under it: a box with walls as
//! thick, joined to the envelope through its roof, whose cabin is closed
//! but for a door-sized opening in one side wall. Every voxel comes from
//! [`hull_voxel`], so the hull is the same in every run.
//!
//! [`glass_hull_voxel`] gives the same hull with glass in it: coloured glass
//! fills the door, and a band of clear windows runs round the middle of the
//! envelope. A world that flies it declares the materials of
//! [`glass_materials`] translucent.

// Only the lit rows fly the hull with glass, so a build without
// `light_propagation` leaves the glass items unused.
#![allow(dead_code)]

use std::collections::HashSet;

use bevy::prelude::*;
use bevy_voxel_world::custom_meshing::CHUNK_SIZE_I;
use bevy_voxel_world::prelude::*;

/// The material of the envelope's voxels.
pub const ENVELOPE: u8 = 0;

/// The material of the gondola's voxels.
pub const GONDOLA: u8 = 1;

/// The material of the glass in the door of the gondola, in the hull of
/// [`glass_hull_voxel`]. It is above every material that the vehicle
/// scenarios set in the hull by their edits.
pub const DOOR_GLASS: u8 = 240;

/// The material of the windows round the envelope, in the hull of
/// [`glass_hull_voxel`].
pub const WINDOW_GLASS: u8 = 241;

/// How thick the envelope's and the gondola's walls are, in voxels.
pub const WALL: i32 = 3;

/// The lowest corner of the box holding every voxel of the hull, inclusive.
pub const MIN: IVec3 = IVec3::ZERO;

/// The highest corner of the box holding every voxel of the hull,
/// exclusive. The box is 3 by 4 by 8 chunks, and no voxel of the hull
/// touches its faces, so the hull's chunks all lie inside it.
pub const MAX: IVec3 = IVec3::new(96, 128, 256);

/// The centre of the envelope on the hull's grid, which the scenarios turn
/// the hull about.
pub const CENTRE: Vec3 = Vec3::new(48.0, 80.0, 128.0);

/// The envelope's outer half-widths along x, y and z.
const RADII: Vec3 = Vec3::new(46.0, 46.0, 126.0);

/// The gondola's lowest corner, inclusive. Its roof reaches into the
/// envelope's lowest wall, which joins the two.
const GONDOLA_MIN: IVec3 = IVec3::new(36, 12, 104);

/// The gondola's highest corner, exclusive.
const GONDOLA_MAX: IVec3 = IVec3::new(60, 40, 152);

/// The y the cabin's inside reaches up to, exclusive. The gondola is solid
/// from here up to `GONDOLA_MAX`.
const CABIN_TOP: i32 = 34;

/// The door through the gondola's wall at its lowest x, from its lowest
/// corner, inclusive, to its highest, exclusive: 3 voxels wide and 4 high,
/// standing on the cabin's floor.
const DOOR_MIN: IVec3 = IVec3::new(36, 15, 126);
const DOOR_MAX: IVec3 = IVec3::new(39, 19, 129);

/// The sRGB colour of [`DOOR_GLASS`].
const DOOR_COLOR: [f32; 3] = [1.0, 0.55, 0.2];

/// Returns the translucent materials of the hull of [`glass_hull_voxel`]:
/// the door glass blended with a coloured light filter that dims light by a
/// level a voxel, and the window glass blended and clear.
pub fn glass_materials() -> Vec<(u8, Translucency)> {
    let [red, green, blue] = DOOR_COLOR;
    let door = LightFilter::dim(1.0).with_color(Color::srgb(red, green, blue));
    vec![
        (DOOR_GLASS, Translucency::blended().with_light_filter(door)),
        (
            WINDOW_GLASS,
            Translucency::blended().with_light_filter(LightFilter::dim(0.0)),
        ),
    ]
}

/// The windows of [`glass_hull_voxel`] fill the envelope wall from this z,
/// inclusive, to [`WINDOWS_END`], exclusive: a band 16 voxels wide round the
/// middle of the envelope, above the gondola.
const WINDOWS_START: i32 = 120;
const WINDOWS_END: i32 = 136;

/// How many sectors the band of windows splits into round the long axis of
/// the envelope. Every other sector holds a window, and the sectors between
/// them stay envelope, so the band reads as separate panes on a curve.
const WINDOW_SECTORS: f32 = 16.0;

/// Where [`hull_voxel`] places lamp voxels when it is given `lamp`: under
/// the roof of the cabin, one towards each end.
pub const LAMPS: [IVec3; 2] = [IVec3::new(48, 33, 116), IVec3::new(48, 33, 140)];

/// What [`build`] put in the sub-grid.
pub struct Hull {
    /// How many solid voxels the hull holds, lamps included.
    pub solid_voxels: u32,
    /// The positions of the level-0 chunks the sub-grid should have once the
    /// hull commits: those whose voxels, with one voxel of padding around
    /// them, hold one of the hull's solid voxels.
    pub chunks: HashSet<IVec3>,
}

/// Returns the material of the hull voxel at `position`, or `None` where the
/// hull holds air.
///
/// With `lamp`, each position in [`LAMPS`] holds the material that `lamp`
/// returns for that position, so each lamp can take a light colour of its own.
pub fn hull_voxel(position: IVec3, lamp: Option<fn(IVec3) -> u8>) -> Option<u8> {
    if let Some(lamp) = lamp.filter(|_| LAMPS.contains(&position)) {
        return Some(lamp(position));
    }
    let centre = position.as_vec3() + 0.5 - CENTRE;
    let inside = |radii: Vec3| (centre / radii).length_squared() <= 1.0;
    if inside(RADII) && !inside(RADII - WALL as f32) {
        return Some(ENVELOPE);
    }
    let within =
        |min: IVec3, max: IVec3| position.cmpge(min).all() && position.cmplt(max).all();
    let cabin_min = GONDOLA_MIN + WALL;
    let cabin_max = IVec3::new(GONDOLA_MAX.x - WALL, CABIN_TOP, GONDOLA_MAX.z - WALL);
    (within(GONDOLA_MIN, GONDOLA_MAX)
        && !within(cabin_min, cabin_max)
        && !within(DOOR_MIN, DOOR_MAX))
    .then_some(GONDOLA)
}

/// Returns the material of the voxel at `position` in the hull of
/// [`hull_voxel`] with glass in it, or `None` where it holds air.
///
/// [`DOOR_GLASS`] fills the door of the gondola, so the cabin is closed. The
/// envelope wall holds [`WINDOW_GLASS`] through its whole thickness in every
/// other sector of the band of windows, so sky light passes the windows into
/// the envelope. The windows face every way round the curve, so their
/// blended faces sort again as the hull turns.
pub fn glass_hull_voxel(position: IVec3, lamp: Option<fn(IVec3) -> u8>) -> Option<u8> {
    let in_box =
        |min: IVec3, max: IVec3| position.cmpge(min).all() && position.cmplt(max).all();
    if in_box(DOOR_MIN, DOOR_MAX) {
        return Some(DOOR_GLASS);
    }
    let material = hull_voxel(position, lamp)?;
    let centre = position.as_vec3() + 0.5 - CENTRE;
    let angle = centre.y.atan2(centre.x).rem_euclid(std::f32::consts::TAU);
    let sector = (angle / std::f32::consts::TAU * WINDOW_SECTORS) as i32;
    let window = material == ENVELOPE
        && (WINDOWS_START..WINDOWS_END).contains(&position.z)
        && position.y >= GONDOLA_MAX.y
        && sector % 2 == 0;
    Some(if window { WINDOW_GLASS } else { material })
}

/// Fills `grid` with the hull whose voxels `voxel` returns, [`hull_voxel`]
/// or [`glass_hull_voxel`], and returns what it put there.
///
/// `build` sets voxels and removes none, so `grid` is best an empty sub-grid.
/// The voxels commit in the next `PreUpdate`.
pub fn build<C: VoxelWorldConfig<MaterialIndex = u8>>(
    grid: &mut GridVoxelsMut<C>,
    voxel: impl Fn(IVec3) -> Option<u8> + Copy,
) -> Hull {
    grid.set_voxels_in(MIN, MAX, move |position| {
        voxel(position).map(WorldVoxel::Solid)
    });
    let mut hull = Hull {
        solid_voxels: 0,
        chunks: HashSet::new(),
    };
    for x in MIN.x..MAX.x {
        for y in MIN.y..MAX.y {
            for z in MIN.z..MAX.z {
                let position = IVec3::new(x, y, z);
                if voxel(position).is_some() {
                    hull.solid_voxels += 1;
                    hull.chunks.extend(chunks_holding(position));
                }
            }
        }
    }
    hull
}

/// The positions of the level-0 chunks whose voxels, with one voxel of
/// padding around them, include `position`.
pub fn chunks_holding(position: IVec3) -> HashSet<IVec3> {
    if !on_chunk_face(position) {
        return HashSet::from([chunk_of(position)]);
    }
    let around = (-1..=1).flat_map(|x| {
        (-1..=1).flat_map(move |y| (-1..=1).map(move |z| IVec3::new(x, y, z)))
    });
    around.map(|offset| chunk_of(position + offset)).collect()
}

/// The position of the level-0 chunk whose own voxels include `position`.
pub fn chunk_of(position: IVec3) -> IVec3 {
    position.div_euclid(IVec3::splat(CHUNK_SIZE_I))
}

/// Whether `position` is in the outermost layer of its chunk's voxels,
/// which a neighbouring chunk holds as padding.
fn on_chunk_face(position: IVec3) -> bool {
    let offset = position.rem_euclid(IVec3::splat(CHUNK_SIZE_I));
    offset.cmpeq(IVec3::ZERO).any() || offset.cmpeq(IVec3::splat(CHUNK_SIZE_I - 1)).any()
}

/// One voxel on the hull's surface in each of its chunks that has one,
/// held by that chunk alone, so an edit at one of them changes one chunk.
///
/// Each is the first solid voxel with an air neighbour found in its chunk,
/// scanning from the top of the chunk down, outside the outermost layer of
/// the chunk's voxels. There is an odd number of them, so a scenario that
/// visits them in turn, setting on even frames and digging on odd ones,
/// alternates between setting and digging each one.
pub fn edit_sites() -> Vec<IVec3> {
    let faces = [
        IVec3::X,
        IVec3::NEG_X,
        IVec3::Y,
        IVec3::NEG_Y,
        IVec3::Z,
        IVec3::NEG_Z,
    ];
    let on_surface = |position: IVec3| {
        hull_voxel(position, None).is_some()
            && faces
                .iter()
                .any(|face| hull_voxel(position + *face, None).is_none())
    };
    let mut sites = Vec::new();
    for chunk_z in chunk_of(MIN).z..chunk_of(MAX).z {
        for chunk_y in chunk_of(MIN).y..chunk_of(MAX).y {
            for chunk_x in chunk_of(MIN).x..chunk_of(MAX).x {
                let min = IVec3::new(chunk_x, chunk_y, chunk_z) * CHUNK_SIZE_I + 1;
                let max = min + CHUNK_SIZE_I - 2;
                let site = (min.y..max.y).rev().find_map(|y| {
                    (min.x..max.x).find_map(|x| {
                        (min.z..max.z)
                            .map(|z| IVec3::new(x, y, z))
                            .find(|position| on_surface(*position))
                    })
                });
                sites.extend(site);
            }
        }
    }
    if sites.len().is_multiple_of(2) {
        sites.pop();
    }
    sites
}
