//! Passages through chunks
//!
//! This module works out the passages of a chunk: which pairs of its six faces
//! its open voxels join. A voxel is open here when it isn't opaque, so air and
//! translucent voxels are both open, as `Occupancy` counts them. The chunk
//! task works the passages out from the voxels of the chunk once they are
//! sampled, and stores them in its `ChunkData`. The streaming policy reads them
//! back through `Occupancy::Mixed`, and lets a spawning ray through a chunk
//! that is opaque in places only from a face to a face its open voxels join.
//!
//! A ray sees through a chunk only along a line of open voxels. Such a line
//! steps from voxel to voxel across their faces, so it stays inside one body
//! of open voxels joined across voxel faces. The ray can therefore only leave
//! by a face that body touches, and the body touches the face the ray came in
//! by too. The rule never stops a ray that would see something, though it lets
//! through many rays that an opaque voxel stops further in.
//!
//! A mesh that draws its surface between voxel samples can show air between
//! voxels that share only an edge or a corner. Under
//! `RayPassage::CornerJoined`, open voxels join across those too.
//!
//! # Cost
//!
//! The open voxels are read into rows of one bit per voxel, and each body of
//! them is filled a run of a row at a time. The cost grows with the data
//! voxels of the chunk for reading the rows, and with the runs of open voxels
//! for the fill. In a world with translucent materials, reading a solid voxel
//! looks its material up in the material table. Joining across edges and
//! corners visits eight neighbouring rows from each run in place of four, and
//! fills the padding too.
//!
//! Two cases cost less:
//!
//! - Sampling counts the opaque voxels inside the padding, a row at a time.
//!   When the voxels there are all open, or all opaque under
//!   `RayPassage::FaceJoined`, the count settles the passages, and nothing is
//!   read or filled. A chunk of flat ground, opaque only in its padding, is
//!   such a case.
//! - The fill stops once one body of open voxels touches all six faces, since
//!   every pair of faces is then joined.

use bevy::math::UVec3;

use std::hash::Hash;

use super::Face;
use crate::{
    chunk::{ChunkData, EveryMaterialOpaque, Opacity},
    configuration::RayPassage,
    material_table::MaterialTable,
    voxel::WorldVoxel,
};

/// Which pairs of the six faces of a chunk its open voxels join, one bit per
/// pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Passages(u16);

impl Passages {
    /// Every pair of faces is joined, as in a chunk with no opaque voxel.
    pub const ALL: Self = Self((1 << 15) - 1);

    /// No pair of faces is joined, as in a chunk opaque throughout.
    pub const NONE: Self = Self(0);

    /// Whether the open voxels join faces `a` and `b`. A face counts as joined
    /// to itself.
    #[inline]
    pub fn joins(self, a: Face, b: Face) -> bool {
        a == b || self.0 & pair_bit(a, b) != 0
    }

    /// The passages of one body of open voxels that touches `faces`.
    #[cfg(test)]
    pub(crate) fn touching(faces: &[Face]) -> Self {
        Self::of_touched(faces.iter().fold(0, |touched, face| touched | 1 << face.0))
    }

    /// The passages of a body of open voxels touching the faces whose bits are
    /// set in `touched`, bit `f` for face `f`.
    fn of_touched(touched: u8) -> Self {
        let mut pairs = 0;
        for a in 0..6 {
            for b in a + 1..6 {
                if touched >> a & 1 == 1 && touched >> b & 1 == 1 {
                    pairs |= pair_bit(Face(a), Face(b));
                }
            }
        }
        Self(pairs)
    }
}

/// The bit of the pair of faces `a` and `b`, which differ.
///
/// The pairs are numbered in order: faces 0 and 1 are pair 0, faces 0 and 5
/// are pair 4, faces 1 and 2 are pair 5, and faces 4 and 5 are pair 14.
#[inline]
fn pair_bit(a: Face, b: Face) -> u16 {
    let (low, high) = (a.0.min(b.0), a.0.max(b.0));
    let first = [0, 5, 9, 12, 14][low as usize];
    1 << (first + high - low - 1)
}

/// The passages of the chunk with `data`, under `rule`. `materials` tells
/// which voxels are opaque.
///
/// A chunk opaque throughout has no passages, and a chunk with no opaque
/// voxel joins every pair of faces. So does any chunk under
/// [`RayPassage::AnyAir`].
///
/// `interior_opaque` is how many voxels inside the padding are opaque, where
/// sampling counted them. Two counts settle the passages without reading the
/// voxels:
///
/// - With no opaque voxel there, the open voxels inside the padding are one
///   body that touches every face, so every pair of faces is joined.
/// - With every voxel there opaque, no pair is joined across voxel faces.
///   Under [`RayPassage::CornerJoined`] the open voxels of the padding still
///   count, so that rule reads the voxels.
pub(crate) fn passages_of<I: Copy + Eq + Hash>(
    data: &ChunkData<I>,
    rule: RayPassage,
    interior_opaque: Option<usize>,
    materials: &MaterialTable<I>,
) -> Passages {
    if data.all_opaque {
        return Passages::NONE;
    }
    let Some(voxels) = data.voxels.as_deref().filter(|_| !data.no_opaque) else {
        return Passages::ALL;
    };
    let shape = data.data_shape;
    if shape.cmplt(UVec3::splat(3)).any() {
        // No voxels inside the padding, so nothing to block a ray.
        return Passages::ALL;
    }
    let interior = (shape - 2).element_product() as usize;
    match (rule, interior_opaque) {
        (RayPassage::AnyAir, _) | (_, Some(0)) => return Passages::ALL,
        (RayPassage::FaceJoined, Some(opaque)) if opaque == interior => {
            return Passages::NONE
        }
        _ => {}
    }
    // A world with no translucent material reads only whether each voxel is
    // solid, as the sampling loop does.
    if materials.all_opaque() {
        passages_of_voxels(voxels, shape, rule, EveryMaterialOpaque)
    } else {
        passages_of_voxels(voxels, shape, rule, materials.lookup())
    }
}

/// The passages of `voxels`, of the padded data `shape`, under `rule`, with
/// `opacity` telling which materials are opaque.
fn passages_of_voxels<I: Copy, O: Opacity<I>>(
    voxels: &[WorldVoxel<I>],
    shape: UVec3,
    rule: RayPassage,
    opacity: O,
) -> Passages {
    match rule {
        RayPassage::AnyAir => Passages::ALL,
        RayPassage::FaceJoined => {
            let open = OpenRows::of(voxels, shape, UVec3::ONE, shape - 2, opacity);
            let high = UVec3::new(open.cells_x - 1, open.size.y - 1, open.size.z - 1);
            joined(&open, FACE_NEIGHBOURS, UVec3::ZERO, high)
        }
        RayPassage::CornerJoined => {
            // A surface drawn between voxel samples near a face of the chunk
            // comes from the voxels on both sides of the face, so the padding
            // is filled too. The faces of the chunk are still the first and
            // last layers inside the padding.
            let open = OpenRows::of(voxels, shape, UVec3::ZERO, shape, opacity);
            let low = UVec3::new(open.cell_x(1), 1, 1);
            let high = UVec3::new(open.cell_x(shape.x - 2), shape.y - 2, shape.z - 2);
            joined(&open, CORNER_NEIGHBOURS, low, high)
        }
    }
}

/// The open voxels of a box of voxels, as rows along x of one bit per voxel.
///
/// A row holds 64 bits. In a box wider than that, neighbouring voxels along x
/// share a bit, which is set when any of them is open. Two bodies of open
/// voxels that are apart can then join, but no body is cut in two, so the
/// passages only gain pairs.
struct OpenRows {
    /// The box, in voxels.
    size: UVec3,
    /// The bits along x: `size.x`, or 64 in a wider box.
    cells_x: u32,
    /// Row `y + z * size.y` holds the voxels at `y` and `z`, voxel `x` in bit
    /// `cell_x(x)`.
    rows: Vec<u64>,
}

impl OpenRows {
    /// The open voxels of the box of `size` voxels at `min` in `voxels`, which
    /// have the padded data `shape`, x fastest. `opacity` tells which
    /// materials are opaque.
    fn of<I: Copy, O: Opacity<I>>(
        voxels: &[WorldVoxel<I>],
        shape: UVec3,
        min: UVec3,
        size: UVec3,
        mut opacity: O,
    ) -> Self {
        let mut open = Self {
            size,
            cells_x: size.x.min(64),
            rows: vec![0; (size.y * size.z) as usize],
        };
        let mut is_open = |voxel: &WorldVoxel<I>| match *voxel {
            WorldVoxel::Solid(material) => !opacity.is_opaque(material),
            _ => true,
        };
        let (row_length, slab) = (shape.x as usize, (shape.x * shape.y) as usize);
        for z in 0..size.z {
            for y in 0..size.y {
                let start = (min.z + z) as usize * slab
                    + (min.y + y) as usize * row_length
                    + min.x as usize;
                let row = &voxels[start..start + size.x as usize];
                let mut bits = 0u64;
                if open.cells_x == size.x {
                    for (x, voxel) in row.iter().enumerate() {
                        bits |= u64::from(is_open(voxel)) << x;
                    }
                } else {
                    for (x, voxel) in row.iter().enumerate() {
                        bits |= u64::from(is_open(voxel)) << open.cell_x(x as u32);
                    }
                }
                open.rows[(y + z * size.y) as usize] = bits;
            }
        }
        open
    }

    /// The bit of voxel `x` in a row.
    fn cell_x(&self, x: u32) -> u32 {
        // Voxels next to each other along x land in the same bit or in bits
        // next to each other, and the last voxel lands in the last bit.
        (x as u64 * self.cells_x as u64 / self.size.x as u64) as u32
    }
}

/// A bit for each of the six faces, as `joined` marks the faces a body of
/// open voxels touches.
const ALL_FACES: u8 = (1 << 6) - 1;

/// The rows a run of open voxels joins across voxel faces, as offsets in y
/// and z.
const FACE_NEIGHBOURS: &[(i32, i32)] = &[(-1, 0), (1, 0), (0, -1), (0, 1)];

/// The rows a run of open voxels joins across voxel faces, edges and
/// corners, as offsets in y and z.
const CORNER_NEIGHBOURS: &[(i32, i32)] = &[
    (-1, -1),
    (0, -1),
    (1, -1),
    (-1, 0),
    (1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
];

/// Which pairs of faces the open voxels of `open` join.
///
/// A run of open voxels joins the runs it overlaps in the rows at
/// `neighbours`. With [`CORNER_NEIGHBOURS`], a run also joins the runs one bit
/// to either side of it in those rows, which share an edge or a corner with
/// it. A body of open voxels touches the low x face where it has an open voxel
/// in bit `low.x`, the high x face where it has one in bit `high.x`, and
/// likewise for y and z, counting only voxels inside the box from `low` to
/// `high`.
fn joined(
    open: &OpenRows,
    neighbours: &[(i32, i32)],
    low: UVec3,
    high: UVec3,
) -> Passages {
    let corners = neighbours.len() > FACE_NEIGHBOURS.len();
    let (size_y, size_z) = (open.size.y as i32, open.size.z as i32);
    let in_row = u64::MAX >> (64 - open.cells_x);
    let (low_x, high_x) = (1u64 << low.x, 1u64 << high.x);
    // The bits from `low.x` to `high.x`.
    let inside_x = (u64::MAX >> (63 - high.x)) & (u64::MAX << low.x);
    let mut visited = vec![0u64; open.rows.len()];
    // Rows to visit, each with the bits of open voxels to fill the runs from.
    let mut stack: Vec<(usize, u64)> = Vec::new();
    let mut joined = 0u16;
    for start in 0..open.rows.len() {
        loop {
            let unvisited = open.rows[start] & !visited[start];
            if unvisited == 0 {
                break;
            }
            // A new body of open voxels, filled from its first voxel in this
            // row.
            let mut touched = 0u8;
            stack.push((start, unvisited.isolate_lowest_one()));
            while let Some((row, seeds)) = stack.pop() {
                let left = open.rows[row] & !visited[row];
                if left & seeds == 0 {
                    continue;
                }
                let run = runs_through(left, seeds);
                visited[row] |= run;
                let (y, z) = (row as u32 % open.size.y, row as u32 / open.size.y);
                // Only the voxels inside the faces touch them. A voxel of the
                // padding lies past a face, in the next chunk, though the
                // fill passes through it.
                let (y_inside, z_inside) =
                    ((low.y..=high.y).contains(&y), (low.z..=high.z).contains(&z));
                let x_inside = run & inside_x != 0;
                touched |= u8::from(run & low_x != 0 && y_inside && z_inside)
                    | u8::from(run & high_x != 0 && y_inside && z_inside) << 1
                    | u8::from(y == low.y && x_inside && z_inside) << 2
                    | u8::from(y == high.y && x_inside && z_inside) << 3
                    | u8::from(z == low.z && x_inside && y_inside) << 4
                    | u8::from(z == high.z && x_inside && y_inside) << 5;
                // One body that touches every face joins every pair, so the
                // rest of the fill can't add a pair.
                if touched == ALL_FACES {
                    return Passages::ALL;
                }
                let reach = if corners {
                    (run | run << 1 | run >> 1) & in_row
                } else {
                    run
                };
                for &(dy, dz) in neighbours {
                    let (next_y, next_z) = (y as i32 + dy, z as i32 + dz);
                    if !(0..size_y).contains(&next_y) || !(0..size_z).contains(&next_z) {
                        continue;
                    }
                    let next = (next_y + next_z * size_y) as usize;
                    let seeds = reach & open.rows[next] & !visited[next];
                    if seeds != 0 {
                        stack.push((next, seeds));
                    }
                }
            }
            joined |= Passages::of_touched(touched).0;
            if joined == Passages::ALL.0 {
                return Passages::ALL;
            }
        }
    }
    Passages(joined)
}

/// The runs of set bits in `row` that hold a bit of `seeds`.
///
/// Adding a seed to the row carries through the set bits above it, which
/// flips the run above the seed. The same on the reversed bits flips the run
/// below it.
fn runs_through(row: u64, seeds: u64) -> u64 {
    let seeds = seeds & row;
    let up = row & (row.wrapping_add(seeds) ^ row);
    let (row_down, seeds_down) = (row.reverse_bits(), seeds.reverse_bits());
    let down = (row_down & (row_down.wrapping_add(seeds_down) ^ row_down)).reverse_bits();
    seeds | up | down
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::{FillType, PADDED_CHUNK_SIZE};
    use crate::material_table::Seen;
    use crate::translucency::Translucency;
    use bevy::math::{IVec3, Vec3};
    use rand::{rngs::StdRng, RngExt, SeedableRng};
    use std::{collections::VecDeque, sync::Arc};

    const STONE: u8 = 1;
    const GLASS: u8 = 2;

    /// The material table of a world with no translucent material.
    fn all_opaque() -> MaterialTable<u8> {
        MaterialTable::of_translucent(Vec::new())
    }

    /// The material table of a world that declares glass translucent.
    fn with_glass() -> MaterialTable<u8> {
        MaterialTable::of_translucent(vec![(GLASS, Translucency::blended())])
    }

    /// Whether `voxel` is open under `materials`.
    fn is_open(voxel: WorldVoxel<u8>, materials: &MaterialTable<u8>) -> bool {
        match voxel {
            WorldVoxel::Solid(material) => materials.get(material).seen != Seen::Opaque,
            _ => true,
        }
    }

    /// Chunk data of `shape` with the voxel `voxel_at` gives at each padded
    /// position, and the flags sampling sets under `materials`.
    fn chunk_of(
        shape: UVec3,
        materials: &MaterialTable<u8>,
        voxel_at: impl Fn(UVec3) -> WorldVoxel<u8>,
    ) -> ChunkData<u8> {
        let mut voxels = Vec::new();
        for z in 0..shape.z {
            for y in 0..shape.y {
                for x in 0..shape.x {
                    voxels.push(voxel_at(UVec3::new(x, y, z)));
                }
            }
        }
        let solid_count = voxels.iter().filter(|voxel| voxel.is_solid()).count();
        let opaque_count = voxels
            .iter()
            .filter(|voxel| !is_open(**voxel, materials))
            .count();
        let mut data = ChunkData::new();
        data.data_shape = shape;
        data.is_empty = solid_count == 0;
        data.is_full = solid_count == voxels.len();
        data.no_opaque = opaque_count == 0;
        data.all_opaque = opaque_count == voxels.len();
        data.fill_type = FillType::Mixed;
        data.voxels = Some(Arc::from(voxels));
        data
    }

    /// Chunk data of `shape` whose voxel at each padded position is stone
    /// where `solid` says, and air elsewhere.
    fn chunk(shape: UVec3, solid: impl Fn(UVec3) -> bool) -> ChunkData<u8> {
        chunk_of(shape, &all_opaque(), |p| {
            if solid(p) {
                WorldVoxel::Solid(STONE)
            } else {
                WorldVoxel::Air
            }
        })
    }

    /// The passages of `data` under `rule`, in a world with no translucent
    /// material.
    fn passages(data: &ChunkData<u8>, rule: RayPassage) -> Passages {
        passages_of(data, rule, None, &all_opaque())
    }

    /// The default padded shape.
    const SHAPE: UVec3 = UVec3::splat(PADDED_CHUNK_SIZE);

    /// The faces named by their sides and axes.
    const LOW_X: Face = Face(0);
    const HIGH_X: Face = Face(1);
    const LOW_Y: Face = Face(2);
    const HIGH_Y: Face = Face(3);
    const LOW_Z: Face = Face(4);
    const HIGH_Z: Face = Face(5);

    #[test]
    fn every_pair_of_faces_has_a_bit_of_its_own() {
        let mut bits = 0u16;
        for a in 0..6 {
            for b in a + 1..6 {
                let bit = pair_bit(Face(a), Face(b));
                assert_eq!(bit, pair_bit(Face(b), Face(a)));
                assert_eq!(bits & bit, 0, "faces {a} and {b} share a bit");
                bits |= bit;
            }
        }
        assert_eq!(Passages(bits), Passages::ALL);
    }

    #[test]
    fn runs_through_fills_the_runs_that_hold_a_seed() {
        let row = 0b0111_0110_1110u64 | 1 << 63;
        assert_eq!(runs_through(row, 0b0000_0100_0000), 0b0000_0110_0000);
        assert_eq!(runs_through(row, 0b0100_0000_1000), 0b0111_0000_1110);
        assert_eq!(runs_through(row, 1 << 63), 1 << 63);
        assert_eq!(runs_through(row, 0b1000_0001_0001), 0);
        assert_eq!(runs_through(u64::MAX, 1 << 20), u64::MAX);
    }

    #[test]
    fn a_bent_tunnel_joins_the_faces_it_turns_between() {
        // Air from the low x face to the middle, then up to the high y face.
        let data = chunk(SHAPE, |p| {
            let along_x = p.x <= 16 && (15..18).contains(&p.y) && p.z == 16;
            let up = (14..17).contains(&p.x) && p.y >= 15 && p.z == 16;
            !(along_x || up)
        });

        let passages = passages(&data, RayPassage::FaceJoined);

        assert_eq!(passages, Passages::touching(&[LOW_X, HIGH_Y]));
    }

    #[test]
    fn two_tunnels_join_only_their_own_faces() {
        let data = chunk(SHAPE, |p| {
            let along_x = p.y == 8 && p.z == 8;
            let along_z = p.x == 24 && p.y == 24;
            !(along_x || along_z)
        });

        let passages = passages(&data, RayPassage::FaceJoined);

        assert_eq!(
            passages.0,
            Passages::touching(&[LOW_X, HIGH_X]).0
                | Passages::touching(&[LOW_Z, HIGH_Z]).0
        );
        assert!(!passages.joins(LOW_X, LOW_Z));
    }

    #[test]
    fn air_in_the_padding_alone_joins_no_faces() {
        let data = chunk(SHAPE, |p| (1..33).contains(&p.x) && (1..33).contains(&p.y));

        assert_eq!(passages(&data, RayPassage::FaceJoined), Passages::NONE);
        assert_eq!(passages(&data, RayPassage::CornerJoined), Passages::NONE);
    }

    #[test]
    fn air_joined_only_across_an_edge_joins_faces_only_when_corners_count() {
        // Two tunnels, one from the low x face and one from the high y face,
        // that meet only along the edge of two voxels.
        let data = chunk(SHAPE, |p| {
            let from_x = p.x <= 16 && p.y == 16 && p.z == 16;
            let from_y = p.x == 17 && p.y >= 17 && p.z == 16;
            !(from_x || from_y)
        });

        let faces = passages(&data, RayPassage::FaceJoined);
        let corners = passages(&data, RayPassage::CornerJoined);

        assert!(!faces.joins(LOW_X, HIGH_Y));
        assert!(corners.joins(LOW_X, HIGH_Y));
    }

    #[test]
    fn a_chunk_without_solid_voxels_joins_every_face_and_a_full_one_none() {
        let air = chunk(SHAPE, |_| false);
        let solid = chunk(SHAPE, |_| true);
        let mixed = chunk(SHAPE, |p| p.y < 16);

        for rule in [
            RayPassage::FaceJoined,
            RayPassage::CornerJoined,
            RayPassage::AnyAir,
        ] {
            assert_eq!(passages(&air, rule), Passages::ALL);
            assert_eq!(passages(&solid, rule), Passages::NONE);
        }
        assert_eq!(passages(&mixed, RayPassage::AnyAir), Passages::ALL);
        assert!(!passages(&mixed, RayPassage::FaceJoined).joins(LOW_Y, HIGH_Y));
    }

    #[test]
    fn glass_joins_faces_as_air_does_and_blocks_where_it_is_opaque() {
        // Glass along x at y and z 10 to 12, inside the padding, in stone.
        let voxel_at = |p: UVec3| {
            let tunnel = (10..13).contains(&p.y) && (10..13).contains(&p.z);
            WorldVoxel::Solid(if tunnel { GLASS } else { STONE })
        };
        let glass = with_glass();
        let translucent = chunk_of(SHAPE, &glass, voxel_at);
        let opaque = chunk_of(SHAPE, &all_opaque(), voxel_at);

        for rule in [RayPassage::FaceJoined, RayPassage::CornerJoined] {
            assert_eq!(
                passages_of(&translucent, rule, None, &glass),
                Passages::touching(&[LOW_X, HIGH_X]),
                "the glass tunnel under {rule:?}"
            );
            assert_eq!(
                passages(&opaque, rule),
                Passages::NONE,
                "opaque glass under {rule:?}"
            );
        }

        // Glass in places and air elsewhere, so no voxel is opaque.
        let open = chunk_of(SHAPE, &glass, |p| {
            if p.y < 16 {
                WorldVoxel::Solid(GLASS)
            } else {
                WorldVoxel::Air
            }
        });
        assert_eq!(
            passages_of(&open, RayPassage::FaceJoined, None, &glass),
            Passages::ALL
        );
    }

    /// The passages of `data` under `materials`, found one voxel at a time,
    /// joining voxels that share a face, or with `corners` any that touch.
    fn reference(
        data: &ChunkData<u8>,
        materials: &MaterialTable<u8>,
        corners: bool,
    ) -> Passages {
        let shape = data.data_shape.as_ivec3();
        let voxels = data.voxels.as_ref().unwrap();
        // The filled box, and the layers that touch each face.
        let (min, max) = if corners {
            (IVec3::ZERO, shape - 1)
        } else {
            (IVec3::ONE, shape - 2)
        };
        let index = |p: IVec3| (p.x + shape.x * (p.y + shape.y * p.z)) as usize;
        let is_open = |p: IVec3| is_open(voxels[index(p)], materials);
        let mut seen = vec![false; voxels.len()];
        let mut joined = Passages::NONE;
        for z in min.z..=max.z {
            for y in min.y..=max.y {
                for x in min.x..=max.x {
                    let start = IVec3::new(x, y, z);
                    if !is_open(start) || seen[index(start)] {
                        continue;
                    }
                    seen[index(start)] = true;
                    let mut touched = 0u8;
                    let mut queue = VecDeque::from([start]);
                    while let Some(p) = queue.pop_front() {
                        // Only voxels inside the padding touch a face.
                        let inside =
                            p.cmpge(IVec3::ONE).all() && p.cmple(shape - 2).all();
                        for axis in 0..3 {
                            touched |= u8::from(inside && p[axis] == 1) << (2 * axis);
                            touched |= u8::from(inside && p[axis] == shape[axis] - 2)
                                << (2 * axis + 1);
                        }
                        for dz in -1..=1 {
                            for dy in -1..=1 {
                                for dx in -1..=1 {
                                    let offset = IVec3::new(dx, dy, dz);
                                    let steps = offset.abs().element_sum();
                                    if steps == 0 || (!corners && steps > 1) {
                                        continue;
                                    }
                                    let next = p + offset;
                                    if next.cmplt(min).any()
                                        || next.cmpgt(max).any()
                                        || !is_open(next)
                                        || seen[index(next)]
                                    {
                                        continue;
                                    }
                                    seen[index(next)] = true;
                                    queue.push_back(next);
                                }
                            }
                        }
                    }
                    joined.0 |= Passages::of_touched(touched).0;
                }
            }
        }
        joined
    }

    /// Chunks of `shape` with random air, from sparse to dense, and with
    /// air in blobs as well as single voxels, sampled under `materials`. One
    /// solid voxel in five is glass.
    fn random_chunks(
        shape: UVec3,
        seed: u64,
        materials: &MaterialTable<u8>,
    ) -> Vec<ChunkData<u8>> {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut chunks = Vec::new();
        let chunk = |solid: &dyn Fn(UVec3) -> bool| {
            chunk_of(shape, materials, |p| match solid(p) {
                true if (p.x * 3 + p.y * 5 + p.z * 7) % 5 == 0 => {
                    WorldVoxel::Solid(GLASS)
                }
                true => WorldVoxel::Solid(STONE),
                false => WorldVoxel::Air,
            })
        };
        for air in [0.05, 0.2, 0.3, 0.45, 0.7] {
            let solid: Vec<bool> = (0..shape.element_product())
                .map(|_| rng.random::<f32>() >= air)
                .collect();
            chunks.push(chunk(&|p| {
                solid[(p.x + shape.x * (p.y + shape.y * p.z)) as usize]
            }));
            // Blobs: air within a random radius of a few random centres.
            let centres: Vec<(Vec3, f32)> = (0..6)
                .map(|_| {
                    let centre = Vec3::new(rng.random(), rng.random(), rng.random())
                        * shape.as_vec3();
                    (centre, rng.random_range(2.0..8.0) * air * 2.0)
                })
                .collect();
            chunks.push(chunk(&|p| {
                centres
                    .iter()
                    .all(|(centre, radius)| p.as_vec3().distance(*centre) > *radius)
            }));
        }
        chunks
    }

    #[test]
    fn the_passages_match_a_fill_one_voxel_at_a_time() {
        // The widest shape has 64 voxels in a row with its padding, and so
        // fits a row under either rule.
        // Glass is opaque in one world and translucent in the other.
        for materials in [all_opaque(), with_glass()] {
            for shape in [SHAPE, UVec3::new(20, 34, 9), UVec3::new(64, 5, 6)] {
                for (i, data) in random_chunks(shape, 5, &materials).iter().enumerate() {
                    for (rule, corners) in [
                        (RayPassage::FaceJoined, false),
                        (RayPassage::CornerJoined, true),
                    ] {
                        assert_eq!(
                            passages_of(data, rule, None, &materials),
                            reference(data, &materials, corners),
                            "chunk {i} of shape {shape} under {rule:?}, with glass \
                             translucent: {}",
                            !materials.all_opaque()
                        );
                    }
                }
            }
        }
    }

    /// How many voxels of `data` inside the padding are opaque under
    /// `materials`.
    fn interior_opaque(data: &ChunkData<u8>, materials: &MaterialTable<u8>) -> usize {
        let shape = data.data_shape;
        let voxels = data.voxels.as_ref().unwrap();
        let inside = |c: u32, axis: usize| c > 0 && c + 1 < shape[axis];
        let mut opaque = 0;
        for z in 0..shape.z {
            for y in 0..shape.y {
                for x in 0..shape.x {
                    let index = (x + shape.x * (y + shape.y * z)) as usize;
                    opaque += usize::from(
                        !is_open(voxels[index], materials)
                            && inside(x, 0)
                            && inside(y, 1)
                            && inside(z, 2),
                    );
                }
            }
        }
        opaque
    }

    #[test]
    fn the_count_of_opaque_voxels_inside_the_padding_gives_the_passages_the_voxels_give()
    {
        let inside = |p: UVec3| {
            (1..33).contains(&p.x) && (1..33).contains(&p.y) && (1..33).contains(&p.z)
        };
        let stone_where = |stone: bool| match stone {
            true => WorldVoxel::Solid(STONE),
            false => WorldVoxel::Air,
        };
        // Glass is opaque in one world and translucent in the other.
        for materials in [all_opaque(), with_glass()] {
            let mut chunks = vec![
                // Air inside, stone padding, as above the ground of flat
                // terrain.
                chunk_of(SHAPE, &materials, |p| stone_where(!inside(p))),
                // Stone inside, air in the padding above it.
                chunk_of(SHAPE, &materials, |p| stone_where(p.y < 33)),
                // Stone inside, air all around in the padding.
                chunk_of(SHAPE, &materials, |p| stone_where(inside(p))),
                // Glass inside, stone padding.
                chunk_of(SHAPE, &materials, |p| {
                    WorldVoxel::Solid(if inside(p) { GLASS } else { STONE })
                }),
            ];
            chunks.extend(random_chunks(SHAPE, 4, &materials));
            for (i, data) in chunks.iter().enumerate() {
                let opaque = interior_opaque(data, &materials);
                for rule in [
                    RayPassage::FaceJoined,
                    RayPassage::CornerJoined,
                    RayPassage::AnyAir,
                ] {
                    assert_eq!(
                        passages_of(data, rule, Some(opaque), &materials),
                        passages_of(data, rule, None, &materials),
                        "chunk {i} under {rule:?}, with glass translucent: {}",
                        !materials.all_opaque()
                    );
                }
            }
        }
    }

    #[test]
    fn a_chunk_wider_than_a_row_joins_at_least_what_its_voxels_join() {
        for shape in [
            UVec3::new(66, 5, 6),
            UVec3::new(100, 12, 10),
            UVec3::new(200, 6, 5),
        ] {
            let materials = with_glass();
            for (i, data) in random_chunks(shape, 6, &materials).iter().enumerate() {
                for (rule, corners) in [
                    (RayPassage::FaceJoined, false),
                    (RayPassage::CornerJoined, true),
                ] {
                    let passages = passages_of(data, rule, None, &materials);
                    let exact = reference(data, &materials, corners);
                    assert_eq!(
                        passages.0 & exact.0,
                        exact.0,
                        "chunk {i} of shape {shape} under {rule:?}"
                    );
                }
            }
        }
    }
}
