//! Tests of the reads that run on the thread of the caller over voxels the
//! generator has no data for yet: the level-0 reader, lift, stamp and the
//! fragment check.

use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;

use super::scripted_generator::ScriptedGenerator;
use super::{chunk_status, spawn_camera, test_plugins, update_until};
use crate::level_0_reader::NotLoaded;
use crate::prelude::*;

/// Returns solid material 1 below y = 0, and air above it.
fn ground(position: IVec3) -> WorldVoxel {
    if position.y < 0 {
        WorldVoxel::Solid(1)
    } else {
        WorldVoxel::Air
    }
}

/// A world over a [`ScriptedGenerator`] of [`ground`], which has data only
/// for the keys a test releases.
#[derive(Resource, Clone)]
struct PartlyLoadedWorld {
    generator: ScriptedGenerator,
}

impl Default for PartlyLoadedWorld {
    fn default() -> Self {
        Self {
            generator: ScriptedGenerator::new(ground),
        }
    }
}

impl VoxelWorldConfig for PartlyLoadedWorld {
    type MaterialIndex = u8;
    type ChunkUserBundle = ();

    fn spawning_distance(&self) -> u32 {
        2
    }

    fn chunk_despawn_strategy(&self) -> ChunkDespawnStrategy {
        ChunkDespawnStrategy::FarAway
    }

    fn generator(&self) -> impl VoxelWorldGenerator<Self::MaterialIndex> {
        self.generator.clone()
    }

    #[cfg(feature = "dislodged_fragments")]
    fn detect_dislodged_fragments(&self) -> Option<FragmentDetection<u8>> {
        Some(FragmentDetection::default())
    }
}

/// Builds an app of a [`PartlyLoadedWorld`] with no camera, so it publishes
/// no chunks, and returns it with the generator its world reads.
fn app() -> (App, ScriptedGenerator) {
    let config = PartlyLoadedWorld::default();
    let generator = config.generator.clone();
    let mut app = App::new();
    app.add_plugins((
        test_plugins(),
        TransformPlugin,
        VoxelWorldPlugin::<PartlyLoadedWorld>::minimal(),
    ))
    .insert_resource(config);
    app.update();
    (app, generator)
}

fn run<T: Send + 'static>(
    app: &mut App,
    mut system: impl FnMut(&mut VoxelWorld<PartlyLoadedWorld>) -> T + Send + Sync + 'static,
) -> T {
    app.world_mut()
        .run_system_once(move |mut voxel_world: VoxelWorld<PartlyLoadedWorld>| {
            system(&mut voxel_world)
        })
        .unwrap()
}

/// Sets each of `positions` to solid material 1, then runs a frame, which
/// commits the edits.
#[cfg(any(feature = "sub_grids", feature = "dislodged_fragments"))]
fn place(app: &mut App, positions: Vec<IVec3>) {
    run(app, move |voxel_world| {
        for position in &positions {
            voxel_world.set_voxel(*position, WorldVoxel::Solid(1));
        }
    });
    app.update();
}

#[test]
fn the_level_0_reader_reports_not_loaded_only_where_no_level_0_chunk_is_published() {
    let (mut app, generator) = app();
    let below = ChunkKey::new(IVec3::NEG_Y, 0);
    generator.release(below);
    app.world_mut()
        .run_system_once(spawn_camera::<PartlyLoadedWorld>)
        .unwrap();
    update_until(&mut app, "the chunk below the camera to publish", |app| {
        chunk_status::<PartlyLoadedWorld>(app, IVec3::NEG_Y) == Some(ChunkStatus::Ready)
    });
    // The chunk stays published after its data is dropped.
    generator.hold(below);
    generator.release(ChunkKey::new(IVec3::new(500, -1, 0), 0));

    let reads = run(&mut app, |voxel_world| {
        let mut reader = voxel_world.level_0_reader();
        [
            IVec3::new(3, -5, 3),
            IVec3::new(16_000, -5, 3),
            IVec3::new(9_000, -5, 3),
        ]
        .map(|p| reader.read(p))
    });
    assert_eq!(
        reads,
        [
            Ok(WorldVoxel::Solid(1)),
            Ok(WorldVoxel::Solid(1)),
            Err(NotLoaded)
        ]
    );
}

#[cfg(feature = "sub_grids")]
mod sub_grids {
    use super::*;

    fn get_voxels(app: &mut App, positions: Vec<IVec3>) -> Vec<WorldVoxel> {
        run(app, move |voxel_world| {
            positions
                .iter()
                .map(|p| voxel_world.get_voxel(*p))
                .collect()
        })
    }

    /// Returns a row of four voxels along x at y = 5, from (30, 5, 5) in the
    /// chunk at the origin into the chunk at (1, 0, 0).
    fn across_into_next_chunk() -> Vec<IVec3> {
        (30..34).map(|x| IVec3::new(x, 5, 5)).collect()
    }

    fn sub_grids(app: &mut App) -> usize {
        app.world_mut()
            .query::<&SubGrid<PartlyLoadedWorld>>()
            .iter(app.world())
            .count()
    }

    #[test]
    fn a_lift_over_voxels_not_loaded_refuses_and_lifts_nothing() {
        let (mut app, generator) = app();
        generator.release(ChunkKey::new(IVec3::ZERO, 0));
        let row = across_into_next_chunk();
        place(&mut app, row.clone());

        // The box takes in the air under the row, which isn't loaded past
        // x = 31.
        let lift = |voxel_world: &mut VoxelWorld<PartlyLoadedWorld>| {
            voxel_world.lift(
                Grid::World,
                IVec3::new(30, 4, 5),
                IVec3::new(34, 6, 6),
                |_, _| true,
            )
        };
        assert_eq!(run(&mut app, lift), Err(LiftError::NotLoaded));
        app.update();
        assert_eq!(sub_grids(&mut app), 0);
        assert_eq!(
            get_voxels(&mut app, row.clone()),
            vec![WorldVoxel::Solid(1); 4]
        );

        generator.release(ChunkKey::new(IVec3::X, 0));
        assert!(run(&mut app, lift).is_ok());
    }

    #[test]
    fn a_stamp_over_voxels_not_loaded_refuses_and_its_rule_sees_none_of_them() {
        let (mut app, generator) = app();
        generator.release(ChunkKey::new(IVec3::ZERO, 0));
        let row = across_into_next_chunk();
        let sub_grid = run(&mut app, move |voxel_world| {
            let entity = voxel_world.spawn_sub_grid(Transform::default());
            let mut grid = voxel_world.grid_mut(Grid::SubGrid(entity)).unwrap();
            for position in &row {
                grid.set_voxel(*position, WorldVoxel::Solid(5));
            }
            entity
        });
        app.update();
        app.update();

        let (preview, stamp, rule_calls) = run(&mut app, move |voxel_world| {
            let mut rule_calls = 0;
            let preview = voxel_world.stamp_preview(sub_grid, Grid::World);
            let stamp = voxel_world.stamp(sub_grid, Grid::World, |voxel| {
                rule_calls += 1;
                incoming_replaces(voxel)
            });
            (preview, stamp, rule_calls)
        });
        assert_eq!(preview, None);
        assert_eq!(stamp, Err(StampError::NotLoaded));
        assert_eq!(rule_calls, 0);

        generator.release(ChunkKey::new(IVec3::X, 0));
        let stamp = run(&mut app, move |voxel_world| {
            voxel_world.stamp(sub_grid, Grid::World, incoming_replaces)
        });
        assert_eq!(stamp, Ok(()));
    }
}

#[cfg(feature = "dislodged_fragments")]
mod dislodged_fragments {
    use super::*;

    /// Every `FragmentDislodged` received so far.
    #[derive(Resource, Default)]
    struct Dislodged(Vec<FragmentDislodged<PartlyLoadedWorld>>);

    /// Runs 30 frames, and returns the fragments received since the last
    /// call.
    fn run_frames(app: &mut App) -> Vec<FragmentDislodged<PartlyLoadedWorld>> {
        for _ in 0..30 {
            app.update();
        }
        std::mem::take(&mut app.world_mut().resource_mut::<Dislodged>().0)
    }

    /// Runs frames until a fragment is received, then 30 more, and returns
    /// the fragments received since the last call.
    fn until_dislodged(app: &mut App) -> Vec<FragmentDislodged<PartlyLoadedWorld>> {
        update_until(app, "a fragment to be dislodged", |app| {
            !app.world().resource::<Dislodged>().0.is_empty()
        });
        run_frames(app)
    }

    #[test]
    fn a_piece_held_up_through_voxels_not_loaded_stays_up() {
        let (mut app, generator) = app();
        app.init_resource::<Dislodged>().add_systems(
            Update,
            |mut dislodged: ResMut<Dislodged>,
             mut messages: MessageReader<FragmentDislodged<PartlyLoadedWorld>>| {
                dislodged.0.extend(messages.read().cloned());
            },
        );
        // The ground below y = 0 isn't loaded. A pillar of three voxels
        // stands on it, and a cap joins its top to a beam of five voxels.
        generator.release(ChunkKey::new(IVec3::ZERO, 0));
        let pillar: Vec<IVec3> = (0..3).map(|y| IVec3::new(5, y, 5)).collect();
        let cap = IVec3::new(5, 3, 5);
        let beam: Vec<IVec3> = (6..11).map(|x| IVec3::new(x, 3, 5)).collect();
        place(&mut app, [pillar.clone(), vec![cap], beam.clone()].concat());
        let placed = run_frames(&mut app);
        assert!(placed.is_empty(), "{placed:?}");

        // Without the ground, the pillar is the smaller piece and would fall.
        run(&mut app, move |voxel_world| {
            voxel_world.set_voxel(cap, WorldVoxel::Air)
        });
        let dislodged = until_dislodged(&mut app);
        assert_eq!(dislodged.len(), 1, "{dislodged:?}");
        let fragment = &dislodged[0];
        assert!(beam.iter().all(|p| fragment.contains(*p)));
        assert!(!pillar.iter().any(|p| fragment.contains(*p)));
    }
}
