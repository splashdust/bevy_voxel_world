//! Tests of the mesher function, called with plain voxels.

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::sync::Arc;

use bevy::mesh::{Indices, VertexAttributeValues};
use bevy::prelude::*;
use ndshape::{RuntimeShape, Shape};
use rand::{rngs::StdRng, RngExt, SeedableRng};

use crate::chunk::{VoxelArray, CHUNK_SIZE_F, PADDED_CHUNK_SIZE};
use crate::material_table::MaterialTable;
use crate::meshing::{
    generate_chunk_mesh, FaceGroup, MaterialSlots, MeshingInput, MeshingMaterials,
};
use crate::prelude::*;
use crate::test::{meshing_input, opaque_mesh};
use crate::voxel_material::{ATTRIBUTE_MATERIAL_SLOT_AND_AO, ATTRIBUTE_TEX_INDEX};

#[test]
fn generate_chunk_mesh_has_constant_size_for_random_shapes() {
    type Mat = <DefaultWorld as VoxelWorldConfig>::MaterialIndex;
    let mut rng = StdRng::seed_from_u64(0xDEADBEEF);

    for _ in 0..8 {
        let data_shape = {
            let dim = |rng: &mut StdRng| rng.random_range(3..=66);
            UVec3::new(dim(&mut rng), dim(&mut rng), dim(&mut rng))
        };
        let mesh_shape = UVec3::new(
            rng.random_range(3..=data_shape.x),
            rng.random_range(3..=data_shape.y),
            rng.random_range(3..=data_shape.z),
        );
        let data_runtime_shape = RuntimeShape::<u32, 3>::new(data_shape.to_array());
        let mut voxels =
            vec![WorldVoxel::<Mat>::Unset; data_runtime_shape.size() as usize];

        for x in 1..data_shape.x - 1 {
            for y in 1..data_shape.y - 1 {
                for z in 1..data_shape.z - 1 {
                    let idx = data_runtime_shape.linearize([x, y, z]) as usize;
                    voxels[idx] = WorldVoxel::Solid(1);
                }
            }
        }

        let texture_index_mapper: TextureIndexMapperFn<Mat> = Arc::new(|_| [0, 0, 0]);
        let meshes = generate_chunk_mesh(&meshing_input(
            Arc::from(voxels),
            data_shape,
            mesh_shape,
            0,
            texture_index_mapper,
        ));
        let mesh = opaque_mesh(&meshes);

        let positions = match mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
            Some(VertexAttributeValues::Float32x3(values)) => values,
            other => panic!("unexpected position attribute layout: {:?}", other),
        };
        assert!(
            !positions.is_empty(),
            "expected generated mesh to contain vertices"
        );

        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for p in positions {
            let p = Vec3::from_array(*p);
            min = min.min(p);
            max = max.max(p);
        }

        let extent = max - min;
        for (axis, len) in ["x", "y", "z"].into_iter().zip(extent.to_array()) {
            assert!(
                (len - CHUNK_SIZE_F).abs() < 0.001,
                "mesh extent along {} axis should be {} but was {} (data_shape={:?}, mesh_shape={:?})",
                axis,
                CHUNK_SIZE_F,
                len,
                data_shape,
                mesh_shape
            );
        }
    }
}

/// A quad of a chunk mesh.
///
/// Corners are snapped to the voxel grid. The other float attributes, except
/// texture coordinates, are stored as their bits so they compare exactly.
/// `packed` holds the material slot and ambient occlusion level of each
/// corner, as [`ATTRIBUTE_MATERIAL_SLOT_AND_AO`] does.
#[derive(Clone, Copy, Debug)]
struct MeshQuad {
    /// Its indices, counted from its first vertex.
    indices: [u32; 6],
    corners: [IVec3; 4],
    normals: [[u32; 3]; 4],
    tex_coords: [Vec2; 4],
    materials: [[u32; 3]; 4],
    packed: [u32; 4],
}

impl MeshQuad {
    /// A key that is different for every face of a chunk.
    fn face_key(&self) -> ([u32; 3], [[i32; 3]; 4]) {
        (
            self.normals[0],
            self.corners.map(|corner| corner.to_array()),
        )
    }

    /// Splits the quad into one quad per voxel face it covers, each with the
    /// attributes the quad has there.
    ///
    /// The ambient occlusion of the quad must not change along an axis on which it
    /// covers more than one face.
    fn faces(&self) -> Vec<MeshQuad> {
        let [c0, c1, c2, c3] = self.corners;
        let [uv0, uv1, uv2, uv3] = self.tex_coords;
        assert!(
            c3 == c1 + c2 - c0 && (uv3 - (uv1 + uv2 - uv0)).abs().max_element() < 1e-3,
            "not a rectangle: {self:?}"
        );
        let (width, height) =
            ((c1 - c0).abs().element_sum(), (c2 - c0).abs().element_sum());
        let (u, v) = ((c1 - c0) / width, (c2 - c0) / height);
        let [ao0, ao1, ao2, ao3] = self.packed;
        assert!(
            width == 1 || (ao0 == ao1 && ao2 == ao3),
            "ambient occlusion changes along a merged axis: {self:?}"
        );
        assert!(
            height == 1 || (ao0 == ao2 && ao1 == ao3),
            "ambient occlusion changes along a merged axis: {self:?}"
        );
        let tex_coord = |a: i32, b: i32| {
            uv0 + (uv1 - uv0) * a as f32 / width as f32
                + (uv2 - uv0) * b as f32 / height as f32
        };
        let corner_offsets = [(0, 0), (1, 0), (0, 1), (1, 1)];
        let mut faces = Vec::new();
        for b in 0..height {
            for a in 0..width {
                faces.push(MeshQuad {
                    corners: corner_offsets.map(|(i, j)| c0 + u * (a + i) + v * (b + j)),
                    tex_coords: corner_offsets.map(|(i, j)| tex_coord(a + i, b + j)),
                    ..*self
                });
            }
        }
        faces
    }
}

/// Checks the triangles of each rectangle and returns its original corners.
fn mesh_quads(mesh: &Mesh, shape: UVec3) -> Vec<MeshQuad> {
    let (
        Some(VertexAttributeValues::Float32x3(positions)),
        Some(VertexAttributeValues::Float32x3(normals)),
        Some(VertexAttributeValues::Float32x2(tex_coords)),
        Some(VertexAttributeValues::Uint32x3(materials)),
        Some(VertexAttributeValues::Uint32(packed)),
        Some(Indices::U32(indices)),
    ) = (
        mesh.attribute(Mesh::ATTRIBUTE_POSITION),
        mesh.attribute(Mesh::ATTRIBUTE_NORMAL),
        mesh.attribute(Mesh::ATTRIBUTE_UV_0),
        mesh.attribute(ATTRIBUTE_TEX_INDEX),
        mesh.attribute(ATTRIBUTE_MATERIAL_SLOT_AND_AO),
        mesh.indices(),
    )
    else {
        panic!("unexpected chunk mesh layout");
    };
    let voxel_size = CHUNK_SIZE_F / (shape - 2).max(UVec3::ONE).as_vec3();
    let (mut triangles, remainder) = indices.as_chunks::<3>();
    assert!(remainder.is_empty());
    let mut quads = Vec::new();
    let mut first = 0;
    while !triangles.is_empty() {
        // The last triangle of the second half reaches corner 3.
        let count = triangles
            .iter()
            .position(|t| t.contains(&(first as u32 + 3)))
            .unwrap()
            + 1;
        let (faces, rest) = triangles.split_at(count);
        triangles = rest;
        let end = first + count + 2;
        let position = |i: usize| Vec3::from(positions[i]);
        let uv = |i: usize| Vec2::from(tex_coords[i]);
        let origin = position(first);
        let u = position(first + 1) - origin;
        let v = position(first + 2) - origin;
        let normal = Vec3::from(normals[first]);
        let mut area = 0.0;
        let mut diagonal = 0;
        for face in faces {
            let [a, b, c] = face.map(|i| {
                assert!((first..end).contains(&(i as usize)));
                position(i as usize)
            });
            let twice = (b - a).cross(c - a).dot(normal);
            assert!(twice > 0.0, "wrong winding or zero area at {a}, {b}, {c}");
            area += twice * 0.5;
            if face.contains(&(first as u32 + 1)) && face.contains(&(first as u32 + 2)) {
                diagonal += 1;
            }
        }
        assert_eq!(diagonal, 2);
        let rectangle = u.cross(v).dot(normal);
        assert!((area / rectangle.abs() - 1.0).abs() < 1e-5);
        for i in first + 4..end {
            let delta = position(i) - origin;
            let a = delta.dot(u) / u.length_squared();
            let b = delta.dot(v) / v.length_squared();
            assert!((0.0..=1.0).contains(&a) && (0.0..=1.0).contains(&b));
            assert!(a == 0.0 || a == 1.0 || b == 0.0 || b == 1.0);
            assert_eq!(delta.dot(normal), 0.0);
            let expected = uv(first)
                + (uv(first + 1) - uv(first)) * a
                + (uv(first + 2) - uv(first)) * b;
            assert!(
                uv(i).abs_diff_eq(expected, 1e-3),
                "UV {:?} differs from {expected}",
                uv(i)
            );
            assert_eq!(normals[i], normals[first]);
            assert_eq!(materials[i], materials[first]);
            let adjacent = first + usize::from(a == 1.0) + 2 * usize::from(b == 1.0);
            assert_eq!(packed[i], packed[adjacent]);
        }
        quads.push(MeshQuad {
            indices: if count == 2 {
                std::array::from_fn(|i| faces[i / 3][i % 3] - first as u32)
            } else if rectangle > 0.0 {
                [0, 1, 2, 1, 3, 2]
            } else {
                [0, 2, 1, 1, 2, 3]
            },
            corners: std::array::from_fn(|i| {
                ((position(first + i) - 1.0) / voxel_size + 1.0)
                    .round()
                    .as_ivec3()
            }),
            normals: std::array::from_fn(|i| normals[first + i].map(f32::to_bits)),
            tex_coords: std::array::from_fn(|i| uv(first + i)),
            materials: std::array::from_fn(|i| materials[first + i]),
            packed: std::array::from_fn(|i| packed[first + i]),
        });
        first = end;
    }
    assert_eq!(first, positions.len());
    quads
}

/// Voxels of a few solid boxes of random materials from `materials` on
/// ground of material 1, with a sprinkling of single voxels.
fn blocky_voxels(
    rng: &mut StdRng,
    shape: UVec3,
    materials: Range<u8>,
) -> Vec<WorldVoxel<u8>> {
    let runtime_shape = RuntimeShape::<u32, 3>::new(shape.to_array());
    let ground = rng.random_range(0..shape.y);
    let boxes: Vec<_> = (0..rng.random_range(1..8))
        .map(|_| {
            let mut corner = || {
                UVec3::new(
                    rng.random_range(0..shape.x),
                    rng.random_range(0..shape.y),
                    rng.random_range(0..shape.z),
                )
            };
            let (a, b) = (corner(), corner());
            (
                a.min(b),
                a.max(b),
                WorldVoxel::Solid(rng.random_range(materials.clone())),
            )
        })
        .collect();

    (0..runtime_shape.size())
        .map(|index| {
            let position = UVec3::from(runtime_shape.delinearize(index));
            let in_box = boxes.iter().rev().find(|(min, max, _)| {
                position.cmpge(*min).all() && position.cmple(*max).all()
            });
            if rng.random_bool(0.01) {
                WorldVoxel::Solid(rng.random_range(materials.clone()))
            } else if let Some((_, _, voxel)) = in_box {
                *voxel
            } else if position.y < ground {
                WorldVoxel::Solid(1)
            } else {
                WorldVoxel::Air
            }
        })
        .collect()
}

/// Voxels each solid with the chance `solid_chance`, of a random material from
/// `materials`, and otherwise air or unset.
fn noisy_voxels(
    rng: &mut StdRng,
    shape: UVec3,
    solid_chance: f64,
    materials: Range<u8>,
) -> Vec<WorldVoxel<u8>> {
    (0..shape.element_product())
        .map(|_| {
            if rng.random_bool(solid_chance) {
                WorldVoxel::Solid(rng.random_range(materials.clone()))
            } else if rng.random_bool(0.5) {
                WorldVoxel::Air
            } else {
                WorldVoxel::Unset
            }
        })
        .collect()
}

/// One of the six directions a face can face, for [`reference_faces`]: its
/// normal, the axes u and v along which its corners go, and the directions in
/// which its texture coordinates grow.
struct ReferenceDirection {
    normal: IVec3,
    u: IVec3,
    v: IVec3,
    texture_u: Vec3,
    texture_v: Vec3,
}

/// The six directions. Side faces show their texture upright and unmirrored,
/// seen from in front, and the texture of top and bottom faces runs along z.
const REFERENCE_DIRECTIONS: [ReferenceDirection; 6] = [
    ReferenceDirection {
        normal: IVec3::NEG_X,
        u: IVec3::Z,
        v: IVec3::Y,
        texture_u: Vec3::Z,
        texture_v: Vec3::NEG_Y,
    },
    ReferenceDirection {
        normal: IVec3::X,
        u: IVec3::Z,
        v: IVec3::Y,
        texture_u: Vec3::NEG_Z,
        texture_v: Vec3::NEG_Y,
    },
    ReferenceDirection {
        normal: IVec3::NEG_Y,
        u: IVec3::Z,
        v: IVec3::X,
        texture_u: Vec3::NEG_Z,
        texture_v: Vec3::NEG_X,
    },
    ReferenceDirection {
        normal: IVec3::Y,
        u: IVec3::Z,
        v: IVec3::X,
        texture_u: Vec3::Z,
        texture_v: Vec3::NEG_X,
    },
    ReferenceDirection {
        normal: IVec3::NEG_Z,
        u: IVec3::X,
        v: IVec3::Y,
        texture_u: Vec3::NEG_X,
        texture_v: Vec3::NEG_Y,
    },
    ReferenceDirection {
        normal: IVec3::Z,
        u: IVec3::X,
        v: IVec3::Y,
        texture_u: Vec3::X,
        texture_v: Vec3::NEG_Y,
    },
];

/// Meshes the voxels of `input` the plainest way, as a reference for the
/// built-in mesher: one quad for each face that `face_shows` shows, in the
/// group that `face_group` names. Where `back_face_shows` says so, a second
/// quad on the same square faces back towards the voxel, as a face of the
/// voxel in front would, with the textures of the top and bottom swapped. It
/// shares no code with the built-in mesher.
///
/// Each corner holds the material slot that `slot_of` gives the material of
/// the voxel, above its ambient occlusion level.
///
/// The data shape of `input` must be its mesh shape. Texture coordinates are
/// only right up to an offset, since a texture repeats.
fn reference_faces(
    input: &MeshingInput<u8>,
    slot_of: fn(u8) -> u32,
) -> HashMap<FaceGroup, Vec<MeshQuad>> {
    let shape = input.mesh_shape.as_ivec3();
    let at = |position: IVec3| {
        let index = position.x + shape.x * (position.y + shape.y * position.z);
        input.voxels[index as usize]
    };
    let voxel_size = CHUNK_SIZE_F / (input.mesh_shape - 2).max(UVec3::ONE).as_vec3();
    let texture_scale = (1u32 << input.lod_level) as f32;
    let materials = &input.materials;

    // The quad of the face of the voxel at `position` that looks along
    // `direction`, drawn as a face of `material` with the texture layers
    // `textures`.
    let quad = |position: IVec3,
                direction: &ReferenceDirection,
                material: u8,
                textures: [u32; 3]| {
        let ReferenceDirection { normal, u, v, .. } = *direction;
        let front = position + normal;
        let base = position + normal.max(IVec3::ZERO);
        let corner_offsets = [(0, 0), (1, 0), (0, 1), (1, 1)];
        let corners = corner_offsets.map(|(a, b)| base + u * a + v * b);
        let ao = corner_offsets.map(|(a, b)| {
            if !materials.takes_ao(material) {
                return 3;
            }
            let (along_u, along_v) = (u * (2 * a - 1), v * (2 * b - 1));
            let casts = |offset: IVec3| materials.casts_ao(at(front + offset));
            let (side_u, side_v) = (casts(along_u), casts(along_v));
            if side_u && side_v {
                0
            } else {
                3 - side_u as u32 - side_v as u32 - casts(along_u + along_v) as u32
            }
        });
        let counter_clockwise = u.cross(v).dot(normal) > 0;
        MeshQuad {
            indices: if counter_clockwise {
                [0, 1, 2, 1, 3, 2]
            } else {
                [0, 2, 1, 1, 2, 3]
            },
            corners,
            normals: [normal.as_vec3().to_array().map(f32::to_bits); 4],
            tex_coords: corners.map(|corner| {
                let at = corner.as_vec3() * voxel_size * texture_scale;
                Vec2::new(at.dot(direction.texture_u), at.dot(direction.texture_v))
            }),
            materials: [textures; 4],
            // The slot above the two bits of the ambient occlusion level.
            packed: ao.map(|ao| slot_of(material) << 2 | ao),
        }
    };

    let mut faces: HashMap<FaceGroup, Vec<MeshQuad>> = HashMap::new();
    for z in 1..shape.z - 1 {
        for y in 1..shape.y - 1 {
            for x in 1..shape.x - 1 {
                let position = IVec3::new(x, y, z);
                let WorldVoxel::Solid(material) = at(position) else {
                    continue;
                };
                let textures = (input.texture_index_mapper)(material);
                for direction in &REFERENCE_DIRECTIONS {
                    let front = position + direction.normal;
                    if !materials.face_shows(at(position), at(front)) {
                        continue;
                    }
                    let group = faces.entry(materials.face_group(material)).or_default();
                    group.push(quad(position, direction, material, textures));
                    if materials.back_face_shows(at(position), at(front)) {
                        let back = REFERENCE_DIRECTIONS
                            .iter()
                            .find(|back| back.normal == -direction.normal)
                            .unwrap();
                        let [top, side, bottom] = textures;
                        group.push(quad(front, back, material, [bottom, side, top]));
                    }
                }
            }
        }
    }
    faces
}

/// The material slots of a world that gave materials 12, 3, 8, 1 and 7
/// their slots, in that order.
fn test_slots() -> MaterialSlots<u8> {
    let mut slots = MaterialSlots::default();
    for material in [12, 3, 8, 1, 7] {
        slots.append(material);
    }
    slots
}

/// The slot of each material in [`test_slots`]: slots are handed out from 1,
/// and a material with none writes slot 0.
fn test_slot_of(material: u8) -> u32 {
    match material {
        12 => 1,
        3 => 2,
        8 => 3,
        1 => 4,
        7 => 5,
        _ => 0,
    }
}

/// The built-in mesher covers every face of the reference mesher with quads
/// that look the same, in the same face group: the same texture, material
/// slot, ambient occlusion and winding, at every mesh shape up to a padded
/// 64.
#[test]
fn the_mesher_covers_the_reference_faces_with_quads_that_look_the_same() {
    let rng = StdRng::seed_from_u64(0x5EED);
    covers_the_reference_faces(rng, 1..4, MeshingMaterials::all_opaque);
}

/// The built-in mesher covers the faces of the reference mesher among voxels
/// of several translucent materials drawn each way, with both settings of
/// inner faces, of back faces and of ambient occlusion.
#[test]
fn the_mesher_covers_the_reference_faces_among_translucent_voxels() {
    let rng = StdRng::seed_from_u64(0x61A55);
    covers_the_reference_faces(rng, 1..13, translucent_materials);
}

/// Meshes random voxels of the materials in `materials` with the face rules
/// of `face_rules` and the slots of [`test_slots`], and checks that the built-in mesher covers the faces of
/// the reference mesher with quads that look the same, in each face group.
fn covers_the_reference_faces(
    mut rng: StdRng,
    materials: Range<u8>,
    face_rules: fn() -> MeshingMaterials<u8>,
) {
    let texture_index_mapper: TextureIndexMapperFn<u8> =
        Arc::new(|material| [material as u32, material as u32 + 4, material as u32 + 8]);
    let (mut quad_count, mut face_count) = (0, 0);

    for round in 0..60 {
        let shape = match round {
            0 | 1 => UVec3::splat(34),
            2 | 3 => UVec3::splat(18),
            4 | 5 => UVec3::splat(64),
            _ => {
                let dim = |rng: &mut StdRng| rng.random_range(3..=64);
                UVec3::new(dim(&mut rng), dim(&mut rng), dim(&mut rng))
            }
        };
        let voxels = round_voxels(&mut rng, round, shape, materials.clone());
        let lod_level = rng.random_range(0..=3);
        let mut input = meshing_input(
            Arc::from(voxels),
            shape,
            shape,
            lod_level,
            texture_index_mapper.clone(),
        );
        input.materials = face_rules();
        input.material_slots = test_slots();
        let meshes = generate_chunk_mesh(&input);
        let reference = reference_faces(&input, test_slot_of);
        for group in meshes.iter().map(|(group, _)| group) {
            assert!(
                meshes.get(group).unwrap().count_vertices() == 0
                    || reference.contains_key(&group),
                "shape {shape}: the reference has no faces in {group:?}"
            );
        }

        for (&group, faces) in &reference {
            let mesh = meshes
                .get(group)
                .unwrap_or_else(|| panic!("shape {shape}: no mesh for {group:?}"));
            let quads = mesh_quads(mesh, shape);
            quad_count += quads.len();
            face_count += faces.len();

            let mut covered = BTreeMap::new();
            for face in quads.iter().flat_map(MeshQuad::faces) {
                assert!(
                    covered.insert(face.face_key(), face).is_none(),
                    "shape {shape}: two quads cover {face:?}"
                );
            }
            assert_eq!(covered.len(), faces.len(), "shape {shape}, {group:?}");
            let whole_voxels =
                (CHUNK_SIZE_F / (shape - 2).as_vec3()).fract() == Vec3::ZERO;
            for face in faces {
                let Some(covering) = covered.get(&face.face_key()) else {
                    panic!("shape {shape}: no quad covers {face:?}");
                };
                assert_eq!(
                    (covering.indices, covering.normals),
                    (face.indices, face.normals),
                    "shape {shape}"
                );
                assert_eq!(
                    (covering.materials, covering.packed),
                    (face.materials, face.packed),
                    "shape {shape}"
                );
                // The texture repeats, so it looks the same moved by whole tiles.
                let offset = covering.tex_coords[0] - face.tex_coords[0];
                for (covering, face) in covering.tex_coords.iter().zip(face.tex_coords) {
                    assert!(
                        (covering - face - offset).abs().max_element() < 1e-3,
                        "shape {shape}, level {lod_level}: {covering} against {face}"
                    );
                }
                assert!(
                    !whole_voxels || (offset - offset.round()).abs().max_element() < 1e-3
                );
            }
        }
    }
    assert!(
        quad_count < face_count,
        "the voxels should have faces to merge"
    );
}

/// Meshes one chunk of a wall with an optional opening at the given voxel.
fn wall(chunk_x: i32, opening: Option<IVec2>) -> Mesh {
    let shape = UVec3::splat(PADDED_CHUNK_SIZE);
    let grid = RuntimeShape::<u32, 3>::new(shape.to_array());
    let voxels = (0..grid.size())
        .map(|index| {
            let [x, y, z] = grid.delinearize(index);
            let xy = IVec2::new(32 * chunk_x + x as i32 - 1, y as i32 - 1);
            if z == 12 && Some(xy) != opening {
                WorldVoxel::Solid(2)
            } else {
                WorldVoxel::Air
            }
        })
        .collect();
    default_mesh(voxels, shape, shape, 0)
}

/// Checks that every corner on a triangle edge is an endpoint of that edge.
fn assert_matching_edges(chunks: &[(&Mesh, i32)]) {
    let mut corners = Vec::new();
    let mut edges = Vec::new();
    for &(mesh, chunk_x) in chunks {
        let Some(VertexAttributeValues::Float32x3(positions)) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            panic!()
        };
        let offset = IVec3::X * (chunk_x * 32);
        let point = |i: u32| Vec3::from(positions[i as usize]).as_ivec3() + offset;
        let Some(Indices::U32(indices)) = mesh.indices() else {
            panic!()
        };
        for triangle in indices.as_chunks::<3>().0 {
            let [a, b, c] = triangle.map(point);
            corners.extend([a, b, c]);
            edges.extend([(a, b), (b, c), (c, a)]);
        }
    }
    assert!(!edges.is_empty());
    for (a, b) in edges {
        let delta = b - a;
        if delta.length_squared() <= 1 {
            continue;
        }
        for &p in &corners {
            let d = p - a;
            assert!(
                d.cross(delta) != IVec3::ZERO || d.dot(p - b) >= 0,
                "{p} lies inside the edge from {a} to {b}"
            );
        }
    }
}

#[test]
fn short_edges_meet_long_edges_at_wall_openings() {
    let mesh = wall(0, Some(IVec2::new(13, 16)));
    assert_matching_edges(&[(&mesh, 0)]);
    mesh_quads(&mesh, UVec3::splat(PADDED_CHUNK_SIZE));
}

#[test]
fn editing_a_chunk_border_keeps_edges_aligned_with_the_existing_neighbour() {
    let right = wall(1, None);
    let left = wall(0, Some(IVec2::new(31, 30)));
    assert_matching_edges(&[(&left, 0), (&right, 1)]);
}

#[test]
fn flat_ground_meshes_as_one_quad() {
    let runtime_shape = RuntimeShape::<u32, 3>::new([PADDED_CHUNK_SIZE; 3]);
    let voxels: Vec<WorldVoxel<u8>> = (0..runtime_shape.size())
        .map(|index| match runtime_shape.delinearize(index) {
            [_, y, _] if y <= 4 => WorldVoxel::Solid(1),
            _ => WorldVoxel::Air,
        })
        .collect();

    let shape = UVec3::splat(PADDED_CHUNK_SIZE);
    let meshes = generate_chunk_mesh(&meshing_input(
        Arc::from(voxels),
        shape,
        shape,
        0,
        Arc::new(|_| [0; 3]),
    ));

    let mesh = opaque_mesh(&meshes);
    assert_eq!(mesh_quads(mesh, shape).len(), 1);
    assert_eq!(mesh.count_vertices(), 4 * 32);
}

/// A vertex of the built-in mesher carries its ambient occlusion and material
/// slot in one `u32`, with no vertex colour, so it takes 48 bytes.
#[test]
fn a_vertex_packs_its_occlusion_and_slot_into_48_bytes() {
    let shape = UVec3::splat(3);
    let mut voxels = vec![WorldVoxel::Air; 27];
    voxels[13] = WorldVoxel::Solid(1u8);
    let meshes = generate_chunk_mesh(&meshing_input(
        Arc::from(voxels),
        shape,
        shape,
        0,
        Arc::new(|_| [0; 3]),
    ));
    let mesh = opaque_mesh(&meshes);

    assert!(mesh.attribute(Mesh::ATTRIBUTE_COLOR).is_none());
    assert!(mesh.attribute(ATTRIBUTE_MATERIAL_SLOT_AND_AO).is_some());
    assert_eq!(mesh.get_vertex_size(), 48);
}

/// A hash of every byte of the attributes and indices of `mesh`, which stays
/// the same across Rust releases and platforms.
fn mesh_bytes_hash(mesh: &Mesh) -> u64 {
    // FNV-1a.
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut add = |bytes: &[u8]| {
        for byte in bytes {
            hash = (hash ^ *byte as u64).wrapping_mul(0x100_0000_01b3);
        }
    };
    for attribute in [
        Mesh::ATTRIBUTE_POSITION,
        Mesh::ATTRIBUTE_NORMAL,
        Mesh::ATTRIBUTE_UV_0,
        ATTRIBUTE_TEX_INDEX,
        ATTRIBUTE_MATERIAL_SLOT_AND_AO,
    ] {
        let values = mesh
            .attribute(attribute)
            .unwrap_or_else(|| panic!("{attribute:?} missing"));
        add(&(values.len() as u64).to_le_bytes());
        add(values.get_bytes());
    }
    let Some(Indices::U32(indices)) = mesh.indices() else {
        panic!("the indices aren't U32");
    };
    for index in indices {
        add(&index.to_le_bytes());
    }
    hash
}

/// Meshes `voxels` of the padded `data_shape` at the padded `mesh_shape`, for
/// a chunk at `lod_level`, as the default delegate does.
fn default_mesh(
    voxels: Vec<WorldVoxel<u8>>,
    data_shape: UVec3,
    mesh_shape: UVec3,
    lod_level: LodLevel,
) -> Mesh {
    let texture_index_mapper: TextureIndexMapperFn<u8> =
        Arc::new(|material| [material as u32, material as u32 + 4, material as u32 + 8]);
    let input = meshing_input(
        Arc::from(voxels),
        data_shape,
        mesh_shape,
        lod_level,
        texture_index_mapper,
    );
    let mut meshes = (default_chunk_meshing_delegate::<u8, ()>(
        IVec3::ZERO,
        lod_level,
        data_shape,
        mesh_shape,
        None,
    ))(input)
    .0;
    meshes.take(FaceGroup::OPAQUE).unwrap()
}

/// Random voxels of the materials in `materials`, for the round `round` of
/// a test.
fn round_voxels(
    rng: &mut StdRng,
    round: usize,
    shape: UVec3,
    materials: Range<u8>,
) -> Vec<WorldVoxel<u8>> {
    if round.is_multiple_of(2) {
        blocky_voxels(rng, shape, materials)
    } else {
        noisy_voxels(rng, shape, [0.1, 0.5, 0.9][round % 3], materials)
    }
}

/// The meshes of a world whose materials are all opaque keep every byte.
///
/// The hashes pin the meshes the default delegate makes for random voxels at
/// every mesh shape up to a padded 64, resampled or not, and at every LOD
/// level. A change to them changes the mesh of every such world.
#[test]
fn opaque_meshes_keep_every_byte() {
    let mut rng = StdRng::seed_from_u64(0xB17E5);
    let mut hashes = Vec::new();
    let combine = |hash: &mut u64, mesh: &Mesh| {
        *hash = hash.rotate_left(5) ^ mesh_bytes_hash(mesh);
    };

    let mut cubes = 0;
    for (round, extent) in (3..=64).enumerate() {
        let shape = UVec3::splat(extent);
        let voxels = round_voxels(&mut rng, round, shape, 1..4);
        combine(&mut cubes, &default_mesh(voxels, shape, shape, 0));
    }
    hashes.push(cubes);

    let mut boxes = 0;
    for round in 0..40 {
        let dim = |rng: &mut StdRng| rng.random_range(3..=64);
        let shape = UVec3::new(dim(&mut rng), dim(&mut rng), dim(&mut rng));
        let voxels = round_voxels(&mut rng, round, shape, 1..4);
        combine(&mut boxes, &default_mesh(voxels, shape, shape, 0));
    }
    hashes.push(boxes);

    let mut resampled = 0;
    for round in 0..16 {
        let dim = |rng: &mut StdRng| rng.random_range(3..=66);
        let data_shape = UVec3::new(dim(&mut rng), dim(&mut rng), dim(&mut rng));
        let mesh_shape = UVec3::new(
            rng.random_range(3..=data_shape.x.min(64)),
            rng.random_range(3..=data_shape.y.min(64)),
            rng.random_range(3..=data_shape.z.min(64)),
        );
        let voxels = round_voxels(&mut rng, round, data_shape, 1..4);
        combine(
            &mut resampled,
            &default_mesh(voxels, data_shape, mesh_shape, 0),
        );
    }
    hashes.push(resampled);

    let mut levels = 0;
    for lod_level in 0..=MAX_LOD_LEVEL {
        let shape = UVec3::splat(PADDED_CHUNK_SIZE);
        let voxels = round_voxels(&mut rng, lod_level as usize, shape, 1..4);
        combine(&mut levels, &default_mesh(voxels, shape, shape, lod_level));
    }
    hashes.push(levels);

    assert_eq!(
        hashes,
        [
            0xfff9_7206_f6b5_4414,
            0x5602_20c4_c85f_f566,
            0x146b_17da_cc1b_8492,
            0x664d_4b5b_4a9e_5d44,
        ],
        "{hashes:x?}"
    );
}

#[test]
fn a_mesh_shape_over_a_padded_64_meshes_as_one_of_64() {
    let mut rng = StdRng::seed_from_u64(0xCA9);
    let data_shape = UVec3::new(80, 70, 66);
    let voxels: VoxelArray<u8> = Arc::from(blocky_voxels(&mut rng, data_shape, 1..4));
    let mesh = |mesh_shape| {
        let input = meshing_input(
            voxels.clone(),
            data_shape,
            mesh_shape,
            0,
            Arc::new(|_| [0; 3]),
        );
        mesh_bytes_hash(opaque_mesh(&generate_chunk_mesh(&input)))
    };

    assert_eq!(mesh(data_shape), mesh(UVec3::new(64, 64, 64)));
    assert_eq!(mesh(UVec3::new(100, 20, 65)), mesh(UVec3::new(64, 20, 64)));
}

#[test]
fn a_mesh_turned_into_chunk_meshes_is_the_opaque_mesh() {
    let shape = UVec3::splat(PADDED_CHUNK_SIZE);
    let mut rng = StdRng::seed_from_u64(0x0BA);
    let input: MeshingInput<u8> = meshing_input(
        Arc::from(noisy_voxels(&mut rng, shape, 0.5, 1..4)),
        shape,
        shape,
        0,
        Arc::new(|_| [0; 3]),
    );
    let mesh = opaque_mesh(&generate_chunk_mesh(&input)).clone();
    let hash = mesh_bytes_hash(&mesh);

    let meshes = ChunkMeshes::from(mesh);

    let groups: Vec<_> = meshes.iter().map(|(group, _)| group).collect();
    assert_eq!(groups, [input.materials.face_group(1)]);
    assert_eq!(mesh_bytes_hash(opaque_mesh(&meshes)), hash);
}

const STONE: u8 = 1;
const LEAVES: u8 = 4;
const GLASS: u8 = 5;
const WATER: u8 = 6;
const STAINED_GLASS: u8 = 7;
const GLASS_BRICKS: u8 = 8;
const GRATE: u8 = 9;
const AMBER: u8 = 10;
const ICE: u8 = 11;
const VINES: u8 = 12;

/// The face rules of a world with stone and two more opaque materials below
/// 4, and translucent materials drawn each way from 4 to 12, with both
/// settings of inner faces, of back faces and of ambient occlusion.
fn translucent_materials() -> MeshingMaterials<u8> {
    MeshingMaterials::of_table(Arc::new(MaterialTable::of_translucent(vec![
        (LEAVES, Translucency::cutout()),
        (GLASS, Translucency::blended()),
        (WATER, Translucency::blended()),
        (STAINED_GLASS, Translucency::multiplied()),
        (
            GLASS_BRICKS,
            Translucency::blended().with_inner_faces(InnerFaces::Shown),
        ),
        (
            GRATE,
            Translucency::cutout()
                .with_inner_faces(InnerFaces::Hidden)
                .with_casts_ao(false),
        ),
        (
            AMBER,
            Translucency::multiplied()
                .with_inner_faces(InnerFaces::Shown)
                .with_back_faces(BackFaces::Shown)
                .with_casts_ao(true),
        ),
        (
            ICE,
            Translucency::blended()
                .with_back_faces(BackFaces::Hidden)
                .with_takes_ao(false),
        ),
        (
            VINES,
            Translucency::cutout()
                .with_back_faces(BackFaces::Shown)
                .with_takes_ao(false),
        ),
    ])))
}

#[test]
fn the_face_rules_show_the_faces_a_player_should_see() {
    let materials = translucent_materials();
    let solid = WorldVoxel::Solid;
    let shows = |voxel, neighbour| materials.face_shows(voxel, neighbour);

    // Stone shows behind glass, and glass hides its face against stone.
    assert!(shows(solid(STONE), solid(GLASS)));
    assert!(!shows(solid(GLASS), solid(STONE)));
    assert!(!shows(solid(STONE), solid(STONE)));
    // Translucent faces show beside air and unset voxels.
    for open in [WorldVoxel::Air, WorldVoxel::Unset] {
        assert!(shows(solid(GLASS), open));
        assert!(shows(solid(LEAVES), open));
        assert!(shows(solid(STONE), open));
    }
    // Water in a glass tank shows both.
    assert!(shows(solid(WATER), solid(GLASS)));
    assert!(shows(solid(GLASS), solid(WATER)));
    // Inner faces follow the setting of the material.
    assert!(!shows(solid(WATER), solid(WATER)));
    assert!(!shows(solid(STAINED_GLASS), solid(STAINED_GLASS)));
    assert!(shows(solid(LEAVES), solid(LEAVES)));
    assert!(shows(solid(GLASS_BRICKS), solid(GLASS_BRICKS)));
    // Nothing shows a face of air.
    assert!(!shows(WorldVoxel::Air, solid(GLASS)));
}

#[test]
fn back_faces_show_where_a_translucent_face_meets_open_space() {
    let materials = translucent_materials();
    let solid = WorldVoxel::Solid;
    let back = |voxel, neighbour| materials.back_face_shows(voxel, neighbour);

    // Blended glass shows its back faces, so the far sides of a lone block
    // show through the near ones.
    for open in [WorldVoxel::Air, WorldVoxel::Unset] {
        assert!(back(solid(GLASS), open));
        assert!(back(solid(VINES), open));
        assert!(back(solid(AMBER), open));
        // Cutout and multiplied faces hide them by default, and so does a
        // material that says so.
        assert!(!back(solid(LEAVES), open));
        assert!(!back(solid(STAINED_GLASS), open));
        assert!(!back(solid(ICE), open));
        assert!(!back(solid(STONE), open));
    }
    // Where glass meets water, the face of the water already covers the
    // square from the side of the glass.
    assert!(!back(solid(GLASS), solid(WATER)));
    assert!(!back(solid(GLASS), solid(STONE)));
    assert!(!back(solid(GLASS_BRICKS), solid(GLASS_BRICKS)));
    assert!(!back(WorldVoxel::Air, solid(GLASS)));
    // A world without translucent materials shows no back faces.
    assert!(
        !MeshingMaterials::all_opaque().back_face_shows(solid(GLASS), WorldVoxel::Air)
    );
}

/// Meshes a chunk of the padded shape 8³ that is `around` everywhere except
/// at `voxels`, with the face rules of [`translucent_materials`] and a
/// texture layer per material.
fn mesh_of(around: WorldVoxel<u8>, voxels: &[(IVec3, u8)]) -> ChunkMeshes {
    mesh_at_level(around, voxels, 0)
}

/// Meshes the voxels as [`mesh_of`] does, for a chunk at `lod_level`.
fn mesh_at_level(
    around: WorldVoxel<u8>,
    voxels: &[(IVec3, u8)],
    lod_level: LodLevel,
) -> ChunkMeshes {
    let shape = UVec3::splat(8);
    let runtime_shape = RuntimeShape::<u32, 3>::new(shape.to_array());
    let mut array = vec![around; runtime_shape.size() as usize];
    for &(position, material) in voxels {
        let index = runtime_shape.linearize(position.as_uvec3().to_array());
        array[index as usize] = WorldVoxel::Solid(material);
    }
    let mut input = meshing_input(
        Arc::from(array),
        shape,
        shape,
        lod_level,
        Arc::new(|material| [material as u32; 3]),
    );
    input.materials = translucent_materials();
    generate_chunk_mesh(&input)
}

/// The quads of the mesh of the face group of `material` in `meshes`, none
/// when the group has no mesh.
fn quads_of(meshes: &ChunkMeshes, material: u8) -> Vec<MeshQuad> {
    let group = translucent_materials().face_group(material);
    meshes
        .get(group)
        .map(|mesh| mesh_quads(mesh, UVec3::splat(8)))
        .unwrap_or_default()
}

/// The voxels of a box from `min` to `max`, both included, of `material`.
fn block(min: IVec3, max: IVec3, material: u8) -> Vec<(IVec3, u8)> {
    let mut voxels = Vec::new();
    for z in min.z..=max.z {
        for y in min.y..=max.y {
            for x in min.x..=max.x {
                voxels.push((IVec3::new(x, y, z), material));
            }
        }
    }
    voxels
}

#[test]
fn each_blended_quad_is_one_voxel_side() {
    let pane = block(IVec3::new(2, 3, 2), IVec3::new(5, 3, 5), GLASS);
    let quads = quads_of(&mesh_of(WorldVoxel::Air, &pane), GLASS);

    // 16 faces on top, 16 below, and 4 along each of the four edges, each
    // with its back face.
    assert_eq!(quads.len(), 2 * 48);
    for quad in quads {
        assert_eq!(quad.faces().len(), 1, "{quad:?}");
    }
}

/// The normal of `quad`.
fn normal_of(quad: &MeshQuad) -> IVec3 {
    Vec3::from_array(quad.normals[0].map(f32::from_bits)).as_ivec3()
}

#[test]
fn a_lone_glass_block_shows_its_far_sides_through_its_near_ones() {
    let position = IVec3::new(3, 3, 3);
    let quads = quads_of(&mesh_of(WorldVoxel::Air, &[(position, GLASS)]), GLASS);

    // Six faces outwards, and six on the same squares facing in, so a camera
    // on any side sees all six.
    assert_eq!(quads.len(), 12);
    let centre = position.as_vec3() + 0.5;
    let inward = quads
        .iter()
        .filter(|quad| {
            let middle = (quad.corners[0] + quad.corners[3]).as_vec3() / 2.0;
            normal_of(quad).as_vec3().dot(middle - centre) < 0.0
        })
        .count();
    assert_eq!(inward, 6);

    let ice = quads_of(&mesh_of(WorldVoxel::Air, &[(position, ICE)]), ICE);
    assert_eq!(ice.len(), 6, "ice hides its back faces");
    let leaves = quads_of(&mesh_of(WorldVoxel::Air, &[(position, LEAVES)]), LEAVES);
    assert_eq!(leaves.len(), 6, "leaves hide their back faces by default");
}

#[test]
fn the_inside_of_the_top_of_a_glass_block_shows_the_top_texture() {
    let shape = UVec3::splat(8);
    let runtime_shape = RuntimeShape::<u32, 3>::new(shape.to_array());
    let mut voxels = vec![WorldVoxel::Air; runtime_shape.size() as usize];
    voxels[runtime_shape.linearize([3, 3, 3]) as usize] = WorldVoxel::Solid(GLASS);
    // Top, sides and bottom from layers 1, 2 and 3.
    let mut input =
        meshing_input(Arc::from(voxels), shape, shape, 0, Arc::new(|_| [1, 2, 3]));
    input.materials = translucent_materials();
    let meshes = generate_chunk_mesh(&input);
    let quads = quads_of(&meshes, GLASS);

    // A shader picks the layer by the normal: the first for a normal up, the
    // third for a normal down. The inside of the top faces down, at the
    // height of the top.
    let at_height = |y: i32| quads.iter().filter(move |quad| quad.corners[0].y == y);
    let top_inside = at_height(4)
        .find(|quad| normal_of(quad) == IVec3::NEG_Y)
        .expect("the top shows from inside");
    assert_eq!(top_inside.materials[0], [3, 2, 1]);
    let bottom_inside = at_height(3)
        .find(|quad| normal_of(quad) == IVec3::Y)
        .expect("the bottom shows from inside");
    assert_eq!(bottom_inside.materials[0], [3, 2, 1]);
    let top = at_height(4)
        .find(|quad| normal_of(quad) == IVec3::Y)
        .unwrap();
    assert_eq!(top.materials[0], [1, 2, 3]);
}

#[test]
fn glass_beside_water_shows_no_back_face_on_the_square_they_share() {
    let glass = IVec3::new(3, 3, 3);
    let water = IVec3::new(4, 3, 3);
    let meshes = mesh_of(WorldVoxel::Air, &[(glass, GLASS), (water, WATER)]);
    let quads = quads_of(&meshes, GLASS);

    // Both are blended, so they share a mesh: 5 faces of glass and 5 of
    // water beside air, each with its back face, and one face of each on the
    // square between them.
    assert_eq!(quads.len(), 2 * 5 + 2 * 5 + 2);
    let on_shared_square = quads
        .iter()
        .filter(|quad| quad.corners.iter().all(|corner| corner.x == 4))
        .count();
    assert_eq!(on_shared_square, 2);
}

#[test]
fn multiplied_faces_merge_as_opaque_ones_do() {
    let pane = block(IVec3::new(2, 3, 2), IVec3::new(5, 3, 5), STAINED_GLASS);
    let quads = quads_of(&mesh_of(WorldVoxel::Air, &pane), STAINED_GLASS);

    assert_eq!(quads.len(), 6);
}

/// The ambient occlusion levels of the corners of the top face of the stone
/// voxel at `position`, from 0, the darkest, to 3, none.
fn top_face_ao_levels(meshes: &ChunkMeshes, position: IVec3) -> [u32; 4] {
    let up = [0.0, 1.0, 0.0].map(f32::to_bits);
    let face = quads_of(meshes, STONE)
        .iter()
        .flat_map(MeshQuad::faces)
        .find(|face| {
            face.normals[0] == up
                && face
                    .corners
                    .iter()
                    .min_by_key(|corner| (corner.x, corner.z))
                    == Some(&(position + IVec3::Y))
        })
        .unwrap_or_else(|| panic!("no top face at {position}"));
    face.packed.map(|packed| packed & 3)
}

#[test]
fn faces_beside_a_cutout_voxel_that_casts_occlusion_take_its_darkening() {
    let mut voxels = block(IVec3::new(1, 1, 1), IVec3::new(6, 1, 6), STONE);
    voxels.push((IVec3::new(4, 2, 3), LEAVES));
    let meshes = mesh_of(WorldVoxel::Air, &voxels);

    // The two corners of the top of (3, 1, 3) that touch the leaves darken.
    let levels = top_face_ao_levels(&meshes, IVec3::new(3, 1, 3));
    assert_eq!(levels.iter().filter(|&&level| level < 3).count(), 2);
}

#[test]
fn faces_beside_water_take_no_darkening() {
    let mut voxels = block(IVec3::new(1, 1, 1), IVec3::new(6, 1, 6), STONE);
    voxels.push((IVec3::new(4, 2, 3), WATER));
    let meshes = mesh_of(WorldVoxel::Air, &voxels);

    assert_eq!(top_face_ao_levels(&meshes, IVec3::new(3, 1, 3)), [3; 4]);
}

#[test]
fn a_translucent_face_beside_unset_shows() {
    let meshes = mesh_of(WorldVoxel::Unset, &[(IVec3::splat(3), GLASS)]);

    // Six faces, each with its back face.
    assert_eq!(quads_of(&meshes, GLASS).len(), 2 * 6);
}

#[test]
fn a_translucent_face_beside_unset_shows_in_a_coarse_chunk() {
    let meshes = mesh_at_level(WorldVoxel::Unset, &[(IVec3::splat(3), GLASS)], 2);

    // Six faces, each with its back face.
    assert_eq!(quads_of(&meshes, GLASS).len(), 2 * 6);
}

/// At LOD 2 the left and right water surfaces are one and three
/// level-0 voxels above their common base. The exposed part of the step
/// belongs to the right cell, even across a chunk boundary.
#[test]
fn lowered_water_tops_and_their_sides_meet_at_chunk_edges() {
    for left in [0, 5, 32] {
        let n = PADDED_CHUNK_SIZE as usize;
        let shape = UVec3::splat(PADDED_CHUNK_SIZE);
        let at = left + n * (2 + n * 2);
        let mut array = vec![WorldVoxel::Air; n * n * n];
        array[at..=at + 1].fill(WorldVoxel::Solid(WATER));
        let mut input =
            meshing_input(Arc::from(array), shape, shape, 2, Arc::new(|_| [0; 3]));
        input.materials = translucent_materials();
        input.lowered_tops = Some(Arc::from([(at as u16, 3), (at as u16 + 1, 1)]));
        let meshes = generate_chunk_mesh(&input);
        let water = meshes.get(input.materials.face_group(WATER)).unwrap();
        let Some(VertexAttributeValues::Float32x3(positions)) =
            water.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            panic!()
        };
        let mut steps = 0;
        let mut tops = [0; 2];
        let (quads, remainder) = positions.as_chunks::<4>();
        assert!(remainder.is_empty());
        for quad in quads {
            let at_step = quad.iter().all(|p| p[0] == (left + 1) as f32);
            let min = quad.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
            let max = quad.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
            if at_step {
                assert_eq!((min, max), (2.25, 2.75));
                steps += 1;
            } else if max > 2.0 {
                let side = usize::from(quad.iter().any(|p| p[0] > (left + 1) as f32));
                assert_eq!(max, [2.25, 2.75][side]);
                if min == max {
                    tops[side] += 1;
                } else {
                    assert_eq!(min, 2.0);
                }
            }
        }
        // Both the outward and the reverse faces end at the same height.
        assert_eq!(
            tops,
            [
                if left == 0 { 0 } else { 2 },
                if left == 32 { 0 } else { 2 }
            ]
        );
        assert_eq!(steps, if left == 32 { 0 } else { 2 });
    }
}

#[test]
fn a_material_listed_twice_takes_its_first_entry() {
    let materials =
        MeshingMaterials::of_table(Arc::new(MaterialTable::of_translucent(vec![
            (LEAVES, Translucency::cutout()),
            (GLASS, Translucency::cutout()),
            (GLASS, Translucency::blended()),
        ])));

    assert_eq!(materials.face_group(GLASS), materials.face_group(LEAVES));
    // A cutout material shows its inner faces, where a blended one hides them.
    let glass = WorldVoxel::Solid(GLASS);
    assert!(materials.face_shows(glass, glass));
}

#[test]
fn texture_coordinates_come_out_scaled_by_the_level() {
    let top_length = |lod_level| {
        let stone = [(IVec3::splat(3), STONE)];
        let up = [0.0, 1.0, 0.0].map(f32::to_bits);
        let top = quads_of(&mesh_at_level(WorldVoxel::Air, &stone, lod_level), STONE)
            .into_iter()
            .find(|quad| quad.normals[0] == up)
            .unwrap();
        (top.tex_coords[1] - top.tex_coords[0]).abs().max_element()
    };

    // A voxel of the padded shape 8³ is 32 / 6 long.
    let voxel = CHUNK_SIZE_F / 6.0;
    assert!((top_length(0) - voxel).abs() < 1e-4);
    assert!((top_length(3) - 8.0 * voxel).abs() < 1e-4);
}

/// Opaque voxels mesh to the same bytes whether or not the world declares
/// translucent materials, as long as none of them is placed.
#[test]
fn opaque_voxels_mesh_alike_beside_unplaced_translucent_materials() {
    let mut rng = StdRng::seed_from_u64(0x0A0E);
    for round in 0..12 {
        let shape = UVec3::splat(rng.random_range(3..=64));
        let voxels: VoxelArray<u8> =
            Arc::from(round_voxels(&mut rng, round, shape, 1..4));
        let mesh = |materials| {
            let mut input = meshing_input(
                voxels.clone(),
                shape,
                shape,
                0,
                Arc::new(|material| [material as u32; 3]),
            );
            input.materials = materials;
            mesh_bytes_hash(opaque_mesh(&generate_chunk_mesh(&input)))
        };

        assert_eq!(
            mesh(MeshingMaterials::all_opaque()),
            mesh(translucent_materials()),
            "shape {shape}"
        );
    }
}
