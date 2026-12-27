//! Tests of a world file over a fallback
//!
//! Each test serves a world file to a world whose generator is the world
//! file with [`terrain`] as its fallback, and observes which of the two the
//! voxels of the world come from.

use super::super::scripted_source::ReadFailure;
use super::*;

/// The material index of the voxels of [`terrain`].
const TERRAIN_INDEX: u8 = 7;

/// Returns the voxel of the fallback at `position`: solid below y = 100, and
/// air above it. So the terrain is solid wherever the paletted fixtures hold
/// air, and over the unset top layer of chunks of their region.
fn terrain(position: IVec3) -> WorldVoxel {
    if position.y < 100 {
        WorldVoxel::Solid(TERRAIN_INDEX)
    } else {
        WorldVoxel::Air
    }
}

/// Builds the generator of [`OverTerrain`].
fn keep_over_terrain() -> impl VoxelWorldGenerator<u8> {
    keep_generator().with_fallback(generator_fn(|_key| terrain))
}

/// [`KeepWorld`], with [`terrain`] where the world file is unauthored.
#[derive(Resource, Clone, Default)]
struct OverTerrain;

impl VoxelWorldConfig for OverTerrain {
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

    fn generator(&self) -> impl VoxelWorldGenerator<u8> {
        keep_over_terrain()
    }
}

#[test]
fn the_fallback_shows_where_the_file_is_unauthored_and_authored_air_keeps_it_out() {
    for fixture in ["paletted-deflate", "fill-hints"] {
        let (mut app, _) = app_serving::<OverTerrain, _>(read_fixture(fixture));
        until_ready::<OverTerrain>(
            &mut app,
            &[
                IVec3::ZERO,
                IVec3::ONE,
                IVec3::new(0, 3, 0),
                IVec3::new(-3, 0, 0),
            ],
        );
        let voxels = [
            IVec3::new(3, 3, 3),
            IVec3::new(5, 8, 20),
            IVec3::new(40, 40, 40),
            IVec3::new(3, 97, 3),
            IVec3::new(3, 101, 3),
            IVec3::new(-90, 3, 3),
        ]
        .map(|position| get_voxel::<OverTerrain>(&mut app, position));
        assert_eq!(
            voxels,
            [
                WorldVoxel::Solid(STONE_INDEX),
                WorldVoxel::Air,
                WorldVoxel::Solid(BRASS_INDEX),
                WorldVoxel::Solid(TERRAIN_INDEX),
                WorldVoxel::Air,
                WorldVoxel::Solid(TERRAIN_INDEX),
            ],
            "{fixture}"
        );
    }
}

/// Returns the voxel that the lookup of `generator` for the level-0 chunk at
/// `chunk` gives at `position`, once the generator answers it.
fn border_voxel(
    app: &mut App,
    generator: &impl VoxelWorldGenerator<u8>,
    chunk: IVec3,
    position: IVec3,
) -> WorldVoxel {
    let mut voxel = None;
    update_until(app, "the chunk to be answered", |_| {
        if let ChunkAnswer::Voxels(mut lookup) = generator.chunk(ChunkKey::new(chunk, 0))
        {
            voxel = Some(lookup(position));
        }
        voxel.is_some()
    });
    voxel.unwrap()
}

#[test]
fn at_the_edge_of_authored_content_the_border_voxels_come_from_whichever_holds_them() {
    let (mut app, _) = app_serving::<OverTerrain, _>(read_fixture("fill-hints"));
    app.update();
    let mut generator = keep_over_terrain();
    generator.attach(app.world_mut());
    let voxels = [
        // An unlisted chunk, beside authored stone.
        (IVec3::new(-1, 0, 0), IVec3::new(0, 3, 3)),
        // The same chunk, in its own voxels.
        (IVec3::new(-1, 0, 0), IVec3::new(-3, 3, 3)),
        // A listed chunk that is all unset, beside authored air.
        (IVec3::new(0, 3, 0), IVec3::new(5, 95, 5)),
        (IVec3::new(0, 3, 0), IVec3::new(5, 97, 5)),
        // A chunk of authored air, beside the unset chunk.
        (IVec3::new(0, 2, 0), IVec3::new(5, 97, 5)),
    ]
    .map(|(chunk, position)| border_voxel(&mut app, &generator, chunk, position));
    assert_eq!(
        voxels,
        [
            WorldVoxel::Solid(STONE_INDEX),
            WorldVoxel::Solid(TERRAIN_INDEX),
            WorldVoxel::Air,
            WorldVoxel::Solid(TERRAIN_INDEX),
            WorldVoxel::Solid(TERRAIN_INDEX),
        ]
    );
}

#[test]
fn a_listed_region_that_fails_shows_a_hole_and_never_the_fallback() {
    let files = read_fixture("fill-hints");
    let region =
        "objects/ff1e7e984e6ba291b71093ceaadb8ce9c3a573af7cae136653c1e6c3aea88c9c.bin";
    assert!(files.contains_key(region));
    let (mut app, source) = app_serving::<OverTerrain, _>(files);
    source.fail(format!("keep/{region}"), ReadFailure::NotFound);
    let errors = record_errors(&mut app);
    until_ready::<OverTerrain>(&mut app, &[IVec3::new(-3, 0, 0)]);
    for _ in 0..30 {
        app.update();
    }
    assert_eq!(
        chunk_status_of::<OverTerrain>(&mut app, ChunkKey::new(IVec3::ZERO, 0)),
        Some(ChunkStatus::Pending)
    );
    assert_eq!(
        get_voxel::<OverTerrain>(&mut app, IVec3::new(-90, 3, 3)),
        WorldVoxel::Solid(TERRAIN_INDEX)
    );
    assert_eq!(errors.lock().unwrap().len(), 1);
}

#[test]
fn a_failed_file_leaves_the_whole_world_waiting_and_the_fallback_never_shows() {
    let (mut app, source) = app_serving::<OverTerrain, _>(read_fixture("fill-hints"));
    source.fail("keep/manifest.json", ReadFailure::NotFound);
    for _ in 0..30 {
        app.update();
    }
    assert!(matches!(state_of(&mut app), WorldFileState::Failed(_)));
    for chunk in [IVec3::ZERO, IVec3::new(-3, 0, 0)] {
        assert_eq!(
            chunk_status_of::<OverTerrain>(&mut app, ChunkKey::new(chunk, 0)),
            Some(ChunkStatus::Pending),
            "the chunk at {chunk}"
        );
    }
}
