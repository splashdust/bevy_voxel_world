//! Skirts: chunks the terrain answers, meshed in a headless world, draw an
//! outer face on every solid voxel of their border

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bevy::mesh::{Mesh, VertexAttributeValues};
use bevy::prelude::*;
use bevy_voxel_world::custom_meshing::VoxelArray;
use bevy_voxel_world::prelude::*;

use bevy_voxel_world::world_file::{WorldFileGenerator, WorldFileState};

use super::world_file::{app_serving, file_of, path, until_settled_as};
use super::{hills, materials, precomputed};
use crate::Terrain;

/// What a meshing delegate saw and made for one chunk: its key, its padded
/// voxels and shape, and its opaque mesh.
struct Meshed {
    key: ChunkKey,
    voxels: VoxelArray<u8>,
    shape: UVec3,
    mesh: Mesh,
    /// The water's mesh, where the world has translucent water.
    water: Option<Mesh>,
    /// Surface drop at each partial water cell in the padded grid.
    drops: std::collections::BTreeMap<u16, u16>,
}

/// A world of the terrain whose chunks are all at LOD level `LEVEL`, which
/// records each chunk it meshes, and counts the binding's calls. With
/// `FILE`, the terrain is read from the world file `skirts`, resident,
/// through the two steps, and the binding is the file's.
#[derive(Resource, Clone, Default)]
struct Recorded<const LEVEL: u8, const FILE: bool = false, const WATER: bool = false> {
    meshed: Arc<Mutex<Vec<Meshed>>>,
    binds: Arc<AtomicUsize>,
    flat_sea: Option<f64>,
}

/// The terrain rectangle of the skirts' world file, which holds every chunk
/// they stream at level 2.
const FILE_RECTANGLE: [[i64; 2]; 2] = [[-640, -640], [640, 640]];

impl<const LEVEL: u8, const FILE: bool, const WATER: bool> VoxelWorldConfig
    for Recorded<LEVEL, FILE, WATER>
{
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        3
    }

    fn chunk_spawn_strategy(&self) -> ChunkSpawnStrategy {
        ChunkSpawnStrategy::Close
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn chunk_lod(&self, _: IVec3, _: Option<LodLevel>, _: Vec3) -> LodLevel {
        LEVEL
    }

    fn translucent_materials(&self) -> Vec<(u8, Translucency)> {
        match WATER {
            true => vec![(2, Translucency::blended())],
            false => Vec::new(),
        }
    }

    fn generator(&self) -> impl VoxelWorldGenerator<u8> {
        let binds = Arc::clone(&self.binds);
        if WATER {
            // A sea, lakes and rivers streamed from stored columns: water
            // is material 2, translucent, and the rest 1.
            let settings = if let Some(level) = self.flat_sea {
                let mut settings = super::plain(-11., vec![], [-64, -64], [64, 64]);
                settings.fill_height = -11.;
                settings.sea_level = level;
                settings.water.enabled = true;
                settings
            } else {
                super::water::water_world(true, bvw_terrain_core::settings::Fill::Floor)
            };
            let water = settings.water.material;
            let result = precomputed(settings, 32);
            let terrain = Terrain::<u8>::precomputed(result, move |material| {
                binds.fetch_add(1, Ordering::Relaxed);
                Some(if material.id() == water { 2 } else { 1 })
            })
            .expect("the result is accepted");
            return Box::new(terrain) as Box<dyn VoxelWorldGenerator<u8>>;
        }
        if FILE {
            let terrain = Terrain::<u8>::new();
            let file = WorldFileGenerator::new(path("skirts"), move |_| {
                binds.fetch_add(1, Ordering::Relaxed);
                Some(1)
            })
            .resident()
            .with_owner(terrain.owner());
            return Box::new(file.with_fallback(terrain))
                as Box<dyn VoxelWorldGenerator<u8>>;
        }
        let (terrain, _) = Terrain::live(
            hills([-2000, -2000], [2000, 2000]),
            materials(),
            move |_| {
                binds.fetch_add(1, Ordering::Relaxed);
                Some(1)
            },
        )
        .expect("the settings are accepted");
        Box::new(terrain)
    }

    fn chunk_meshing_delegate(&self) -> ChunkMeshingDelegate<u8, ()> {
        let meshed = Arc::clone(&self.meshed);
        Some(Box::new(
            move |position, lod_level, data, mesh, previous| {
                let mut mesher = default_chunk_meshing_delegate(
                    position, lod_level, data, mesh, previous,
                );
                let meshed = Arc::clone(&meshed);
                Box::new(move |input: MeshingInput<u8>| {
                    let key = ChunkKey::new(position, lod_level);
                    let (voxels, shape) = (input.voxels.clone(), input.data_shape);
                    // The terrain's one material, index 1, is opaque.
                    let opaque = input.materials.face_group(1);
                    let input_water = input.materials.face_group(2);
                    assert_eq!(input.mesh_shape, shape, "meshed at its data's shape");
                    let drops = input
                        .lowered_tops
                        .as_deref()
                        .unwrap_or_default()
                        .iter()
                        .copied()
                        .collect();
                    let made = mesher(input);
                    let mesh = made.0.get(opaque).expect("an opaque mesh").clone();
                    let water = WATER.then(|| made.0.get(input_water).cloned()).flatten();
                    meshed.lock().unwrap().push(Meshed {
                        key,
                        voxels,
                        shape,
                        mesh,
                        water,
                        drops,
                    });
                    made
                })
            },
        ))
    }
}

/// Streams a headless world of `Recorded<LEVEL, FILE, WATER>` around the origin
/// until every chunk near it is meshed, and returns what it meshed, with
/// how many times the binding ran after the settings landed.
fn stream<const LEVEL: u8, const FILE: bool, const WATER: bool>(
    flat_sea: Option<f64>,
) -> (Vec<Meshed>, usize) {
    let mut app = match FILE {
        true => {
            let [from, to] = FILE_RECTANGLE;
            let files = file_of(&precomputed(hills(from, to), 128));
            app_serving(&[("skirts", &files)])
        }
        false => {
            let mut app = App::new();
            app.add_plugins(MinimalPlugins);
            app
        }
    };
    app.add_plugins(VoxelWorldPlugin::<Recorded<LEVEL, FILE, WATER>>::minimal())
        .add_systems(Startup, |mut commands: Commands| {
            let transform = Transform::from_xyz(5.0, 0.0, 5.0);
            commands.spawn((
                Camera3d::default(),
                transform,
                GlobalTransform::from(transform),
                VoxelWorldCamera::<Recorded<LEVEL, FILE, WATER>>::default(),
            ));
        });
    app.world_mut()
        .resource_mut::<Recorded<LEVEL, FILE, WATER>>()
        .flat_sea = flat_sea;
    app.update();
    let config = app
        .world()
        .resource::<Recorded<LEVEL, FILE, WATER>>()
        .clone();
    if FILE {
        assert_eq!(
            until_settled_as::<u8>(&mut app, "skirts"),
            WorldFileState::Ready
        );
    }
    let landed = config.binds.load(Ordering::Relaxed);
    assert!(landed > 0, "the settings landed");
    let deadline = Instant::now() + Duration::from_secs(120);
    let mut settled = 0;
    let mut count = 0;
    while settled < 30 {
        app.update();
        let now = config.meshed.lock().unwrap().len();
        settled = if now == count && now > 0 {
            settled + 1
        } else {
            0
        };
        count = now;
        assert!(Instant::now() < deadline, "the world never settled");
        std::thread::sleep(Duration::from_millis(5));
    }
    let meshed = std::mem::take(&mut *config.meshed.lock().unwrap());
    (meshed, config.binds.load(Ordering::Relaxed) - landed)
}

/// Returns the plane and extent of each water face in the given direction.
/// Blended faces stay separate, with four vertices per voxel side.
fn water_quads(mesh: &Mesh, axis: usize, positive: bool) -> Vec<(f32, [[f32; 2]; 2])> {
    let Some(VertexAttributeValues::Float32x3(positions)) =
        mesh.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        panic!("a mesh has positions");
    };
    let Some(VertexAttributeValues::Float32x3(normals)) =
        mesh.attribute(Mesh::ATTRIBUTE_NORMAL)
    else {
        panic!("a mesh has normals");
    };
    let others = [(axis + 1) % 3, (axis + 2) % 3];
    positions
        .chunks(4)
        .zip(normals.chunks(4))
        .filter(|(_, normal)| {
            (normal[0][axis] > 0.5) == positive && normal[0][axis].abs() > 0.5
        })
        .map(|(corners, _)| {
            let span = |other: usize| {
                let mut span = [f32::INFINITY, f32::NEG_INFINITY];
                for corner in corners {
                    if corner[other] < span[0] {
                        span[0] = corner[other];
                    }
                    if corner[other] > span[1] {
                        span[1] = corner[other];
                    }
                }
                span
            };
            (corners[0][axis], [span(others[0]), span(others[1])])
        })
        .collect()
}

/// Checks that an outward triangle covers the centre of each solid border
/// face. Returns the number of faces checked.
fn check_borders(meshed: &[Meshed], water: bool) -> usize {
    let mut checked = 0;
    for chunk in meshed {
        let shape = chunk.shape;
        let edge = shape.x - 2;
        let at = |p: UVec3| {
            chunk.voxels[(p.x + p.y * shape.x + p.z * shape.x * shape.y) as usize]
        };
        for axis in 0..3 {
            for positive in [false, true] {
                let layer = if positive { edge } else { 1 };
                let plane = if positive { (edge + 1) as f32 } else { 1.0 };
                let others = [(axis + 1) % 3, (axis + 2) % 3];
                let outward = if positive { 1.0 } else { -1.0 };
                let faces: Vec<_> = chunk
                    .mesh
                    .triangles()
                    .unwrap()
                    .map(|triangle| triangle.vertices)
                    .filter(|points| points.iter().all(|p| p[axis] == plane))
                    .filter(|&[a, b, c]| (b - a).cross(c - a)[axis] * outward > 0.0)
                    .collect();
                for a in 1..=edge {
                    for b in 1..=edge {
                        let mut p = [0; 3];
                        p[axis] = layer;
                        p[others[0]] = a;
                        p[others[1]] = b;
                        if !matches!(at(UVec3::from_array(p)), WorldVoxel::Solid(_)) {
                            continue;
                        }
                        // Water in the padding beside it.
                        let mut beyond = p;
                        beyond[axis] = if positive { edge + 1 } else { 0 };
                        if at(UVec3::from_array(p)) == WorldVoxel::Solid(2)
                            || (water
                                && at(UVec3::from_array(beyond)) == WorldVoxel::Solid(2))
                        {
                            continue;
                        }
                        checked += 1;
                        let mut centre = UVec3::from_array(p).as_vec3() + 0.5;
                        centre[axis] = plane;
                        // A centre on a shared edge belongs to both triangles.
                        let shown = faces.iter().any(|&[a, b, c]| {
                            [(a, b), (b, c), (c, a)].into_iter().all(|(from, to)| {
                                (to - from).cross(centre - from)[axis] * outward >= 0.0
                            })
                        });
                        assert!(
                            shown,
                            "{:?}: the solid voxel at {p:?} has no outer face along axis {axis}, \
                             positive {positive}",
                            chunk.key
                        );
                    }
                }
            }
        }
    }
    checked
}

/// At level 0, every chunk draws an outer face on each solid voxel of its
/// border, and streaming them called the binding only when the settings
/// landed.
#[test]
fn level_0_chunks_draw_their_borders() {
    let (meshed, binds) = stream::<0, false, false>(None);
    assert!(meshed.len() > 20, "{} chunks meshed", meshed.len());
    assert!(
        check_borders(&meshed, false) > 1000,
        "the border holds solid voxels"
    );
    assert_eq!(binds, 0, "streaming binds nothing");
}

/// At level 2 too.
#[test]
fn level_2_chunks_draw_their_borders() {
    let (meshed, _) = stream::<2, false, false>(None);
    assert!(meshed.iter().all(|chunk| chunk.key.lod_level == 2));
    assert!(meshed.len() >= 8, "{} chunks meshed", meshed.len());
    assert!(
        check_borders(&meshed, false) > 1000,
        "the border holds solid voxels"
    );
}

/// Over a world file's terrain, at level 0 and at level 2, every chunk
/// draws an outer face on each solid voxel of its border too.
#[test]
fn a_world_files_terrain_draws_its_chunks_borders() {
    let (meshed, binds) = stream::<0, true, false>(None);
    assert!(meshed.len() > 20, "{} chunks meshed", meshed.len());
    assert!(
        check_borders(&meshed, false) > 1000,
        "the border holds solid voxels"
    );
    assert_eq!(binds, 0, "streaming binds nothing");
    let (meshed, _) = stream::<2, true, false>(None);
    assert!(meshed.iter().all(|chunk| chunk.key.lod_level == 2));
    assert!(meshed.len() >= 8, "{} chunks meshed", meshed.len());
    assert!(
        check_borders(&meshed, false) > 1000,
        "the border holds solid voxels"
    );
}

/// A chunk of a world with a sea, lakes and rivers, at level 0 and at a
/// coarse level, draws an outer face on every solid voxel of its border
/// but toward water in the padding. Across a wet border there must be
/// no face inside the water. A river step exposes only the height difference.
#[test]
fn water_stays_water_in_the_padding_and_draws_no_wall_across_a_border() {
    for level in [0u8, 2] {
        let (meshed, _) = match level {
            0 => stream::<0, false, true>(None),
            _ => stream::<2, false, true>(None),
        };
        assert!(meshed.len() >= 8, "{} chunks meshed", meshed.len());
        assert!(check_borders(&meshed, true) > 500, "level {level}");
        let mut water_borders = 0;
        for chunk in &meshed {
            let shape = chunk.shape;
            let edge = shape.x - 2;
            let index =
                |[x, y, z]: [u32; 3]| (x + y * shape.x + z * shape.x * shape.y) as usize;
            let top = |p: [u32; 3]| {
                let drop = chunk
                    .drops
                    .get(&(index(p) as u16))
                    .copied()
                    .unwrap_or_default();
                (p[1] + 1) as f32 - f32::from(drop) / (1 << level) as f32
            };
            let Some(mesh) = &chunk.water else {
                continue;
            };
            for axis in 0..3 {
                for positive in [false, true] {
                    let faces = water_quads(mesh, axis, positive);
                    let layer = if positive { edge } else { 1 };
                    let plane = if positive { (edge + 1) as f32 } else { 1.0 };
                    let others = [(axis + 1) % 3, (axis + 2) % 3];
                    for a in 1..=edge {
                        for b in 1..=edge {
                            let mut p = [0; 3];
                            p[axis] = layer;
                            p[others[0]] = a;
                            p[others[1]] = b;
                            let mut beyond = p;
                            beyond[axis] = if positive { edge + 1 } else { 0 };
                            if chunk.voxels[index(p)] != WorldVoxel::Solid(2)
                                || chunk.voxels[index(beyond)] != WorldVoxel::Solid(2)
                            {
                                continue;
                            }
                            water_borders += 1;
                            // Only the higher side draws a step. Requiring its
                            // exact span also catches thin submerged walls
                            // that miss the centre of a coarse voxel.
                            let mut step = (axis != 1 && top(p) > top(beyond))
                                .then(|| [top(beyond), top(p)]);
                            for (at, span) in &faces {
                                if *at != plane
                                    || !(0..2).all(|i| {
                                        let start = p[others[i]] as f32;
                                        span[i][0] < start + 1. && span[i][1] > start
                                    })
                                {
                                    continue;
                                }
                                assert_ne!(
                                    axis, 1,
                                    "horizontal face inside water at {p:?}"
                                );
                                let vertical = usize::from(others[1] == 1);
                                assert_eq!(
                                    step.take(),
                                    Some(span[vertical]),
                                    "{:?}: water wall at {p:?}, axis {axis}",
                                    chunk.key
                                );
                            }
                            assert!(step.is_none(), "missing step at {p:?}, axis {axis}");
                        }
                    }
                }
            }
        }
        assert!(
            water_borders > 20,
            "level {level}: {water_borders} water voxels borders"
        );
    }
}

/// A sea must meet the next LOD at the same plane, including below
/// zero and when the water just fills a coarse cell.
#[test]
fn flat_sea_lod_join() {
    fn check<const LEVEL: u8>(sea: f64, expected: f32) {
        let (meshes, _) = stream::<LEVEL, false, true>(Some(sea));
        let mut tops = 0;
        for chunk in meshes {
            let Some(water) = chunk.water else { continue };
            for (at, _) in water_quads(&water, 1, true) {
                let y = chunk.key.min_voxel().y as f32 + (at - 1.) * (1 << LEVEL) as f32;
                assert_eq!(y, expected, "sea {sea}, chunk {:?}", chunk.key);
                tops += 1;
            }
        }
        assert!(tops > 0, "no water at LOD {LEVEL}");
    }
    for (sea, expected) in [(5., 5.), (-3., -3.), (0., 0.), (5.5, 5.)] {
        check::<0>(sea, expected);
        check::<1>(sea, expected);
        check::<2>(sea, expected);
        check::<3>(sea, expected);
    }
}
