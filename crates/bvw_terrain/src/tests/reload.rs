//! A reload of a world file's terrain: what it regenerates
//!
//! Each test serves a world file written from a `PrecomputedTerrain` to a
//! headless world that reads it through the two steps, streams it, writes a
//! newer revision over it and reloads. It records every voxel range the
//! world takes from its stack, and the keys the terrain answers after the
//! reload.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;
use bevy_voxel_world::prelude::*;
use bevy_voxel_world::world_file::{WorldFileState, WorldFiles};
use bvw_terrain_core::precompute::{Input, Options, PrecomputedTerrain};
use bvw_terrain_core::settings::{Fill, StackEntryKind};
use bvw_world_file::builder::{self, OwnedParts, WorldFileContent, WrittenFiles};
use bvw_world_file::geometry;
use bvw_world_file::part_index::ColumnsKey;
use bvw_world_file::precomputed_terrain::column_planes::{ColumnPlanes, PlaneName};
use bvw_world_file::precomputed_terrain::hint_bounds::{
    BoundsPlane, HintBounds, HintBoundsLevel,
};
use bvw_world_file::precomputed_terrain::{COLUMNS_KIND, HINT_BOUNDS_KIND, Plane};
use serde_json::Value;

use super::stored::{EDGE, FROM, TO, chunk_columns};
use super::world_file::{
    Counts, Heard, Kept, LIT, Reloads, Served, add_world, content_of, file_of,
    lookup_when_in, path, small_result, state_of, two_steps, until_settled,
    until_streamed, update_until,
};
use super::{hint_bounds, materials};
use crate::Terrain;
use crate::hints::chunk_column_size;

/// The name the tests serve their world file under.
const NAME: &str = "terrain";

/// Where the camera of every test's world stands: over the origin, above
/// the small rectangle's surface.
const CAMERA: Vec3 = Vec3::new(5.0, 40.0, 5.0);

/// A stack that records every range the world takes from it.
struct Recorded {
    inner: Box<dyn VoxelWorldGenerator<u32>>,
    taken: Arc<Mutex<Vec<VoxelRange>>>,
}

impl VoxelWorldGenerator<u32> for Recorded {
    fn chunk(&self, key: ChunkKey) -> ChunkAnswer<VoxelLookupFn<u32>> {
        self.inner.chunk(key)
    }

    fn fill_hint(&self, key: ChunkKey) -> FillHint<u32> {
        self.inner.fill_hint(key)
    }

    fn want(&self, wanted: &[ChunkKey]) {
        self.inner.want(wanted);
    }

    fn reach(&self, reach: &StreamingReach) {
        self.inner.reach(reach);
    }

    fn take_invalidations(&self) -> Vec<VoxelRange> {
        let ranges = self.inner.take_invalidations();
        self.taken.lock().unwrap().extend(ranges.iter().copied());
        ranges
    }

    fn attach(&mut self, world: &mut World) {
        self.inner.attach(world);
    }
}

/// A world reading [`NAME`] through the two steps, streamed: its app, the
/// terrain it reads, the terrain's answers, and the ranges it took.
struct Watching {
    app: App,
    terrain: Terrain<u32>,
    counts: Counts,
    taken: Arc<Mutex<Vec<VoxelRange>>>,
    /// The keys the terrain answered with voxels before the last reload.
    earlier: Vec<ChunkKey>,
    /// Whether the world is [`LIT`], else world 0.
    lit: bool,
}

impl Watching {
    /// Serves `files` as [`NAME`] to a world, lit when `lit` is, and runs
    /// it until the file is ready and the world has streamed.
    fn new(files: &WrittenFiles, lit: bool) -> Self {
        let mut app = super::world_file::app_serving(&[(NAME, files)]);
        let (counts, kept) = (Counts::default(), Kept::default());
        let taken = Arc::new(Mutex::new(Vec::new()));
        let steps = two_steps(NAME, false, counts.clone(), kept.clone());
        let recording = Arc::clone(&taken);
        let make = move || -> Box<dyn VoxelWorldGenerator<u32>> {
            Box::new(Recorded {
                inner: steps(),
                taken: Arc::clone(&recording),
            })
        };
        match lit {
            true => add_world::<LIT>(&mut app, make, Some(CAMERA)),
            false => add_world::<0>(&mut app, make, Some(CAMERA)),
        }
        app.update();
        assert_eq!(until_settled(&mut app, NAME), WorldFileState::Ready);
        let mut watching = Self {
            app,
            terrain: kept.terrain(),
            counts,
            taken,
            earlier: Vec::new(),
            lit,
        };
        watching.until_streamed();
        watching
    }

    /// Serves `files` as the next revision of [`NAME`], and reloads it.
    /// Forgets the ranges taken and the keys answered before.
    fn serve(&mut self, files: &WrittenFiles) {
        self.taken.lock().unwrap().clear();
        let answered = std::mem::take(&mut *self.counts.answered.lock().unwrap());
        self.earlier.extend(answered);
        self.app.world().resource::<Served>().insert(NAME, files);
        let path = path(NAME);
        self.app
            .world_mut()
            .run_system_once(move |files: WorldFiles<u32>| {
                files.get(path.clone()).expect("the file is open").reload();
            })
            .unwrap();
    }

    /// Reloads `files` as the next revision, runs the world until the
    /// reload swaps it in and the world has streamed again, and returns the
    /// ranges it took meanwhile.
    fn reload(&mut self, files: &WrittenFiles) -> Vec<VoxelRange> {
        let reloads = self.app.world().resource::<Reloads>().clone();
        let before = reloads.count();
        self.serve(files);
        update_until(&mut self.app, "the reload", |_| reloads.count() > before);
        for _ in 0..10 {
            self.app.update();
        }
        self.until_streamed();
        self.taken.lock().unwrap().clone()
    }

    /// Runs the world until it has streamed.
    fn until_streamed(&mut self) {
        match self.lit {
            true => until_streamed::<LIT>(&mut self.app),
            false => until_streamed::<0>(&mut self.app),
        }
    }

    /// Returns the keys the terrain answered with voxels since the last
    /// reload.
    fn answered(&self) -> Vec<ChunkKey> {
        self.counts.answered.lock().unwrap().clone()
    }

    /// Returns the hint bounds the terrain hints from, of every chunk
    /// column at levels 0 to 3 that meets the small rectangle or lies
    /// beside it, by level and chunk column.
    fn hint_bounds(&self) -> BTreeMap<(u8, [i32; 2]), crate::hints::HintBounds> {
        (0..=3u8)
            .flat_map(|level| {
                chunk_columns(level, FROM, TO)
                    .into_iter()
                    .map(move |first| (level, first))
            })
            .map(|(level, first)| {
                let key =
                    ChunkKey::new(IVec3::new(first[0] / 32, 0, first[1] / 32), level);
                ((level, first), hint_bounds(&self.terrain, key))
            })
            .collect()
    }
}

/// Returns the terrain precompute's result for `settings`, with the
/// fixture's material table, no painted maps and the region edge of the
/// tests, from `previous`.
fn precomputed_after(
    settings: bvw_terrain_core::TerrainSettings,
    previous: &PrecomputedTerrain,
) -> PrecomputedTerrain {
    let input = Input {
        settings,
        materials: materials(),
        painted_maps: Vec::new(),
        region_edge: EDGE,
    };
    let options = Options {
        threads: 4,
        on_thread_start: None,
        previous: Some(Arc::new(previous.clone())),
    };
    bvw_terrain_core::precompute::precompute(input, options)
        .expect("the input is accepted")
        .wait()
}

/// Returns whether `range` holds any of the chunk column whose first
/// column is `first` at `level`.
fn reaches(range: &VoxelRange, level: u8, first: [i32; 2]) -> bool {
    let size = chunk_column_size(level);
    let [x, z] = first.map(i64::from);
    i64::from(range.min.x) < x + size
        && x < i64::from(range.max.x)
        && i64::from(range.min.z) < z + size
        && z < i64::from(range.max.z)
}

/// Returns whether the padded voxels of the chunk `key`, a voxel of its
/// level beyond it on every side, touch one of `ranges` from above, as a
/// range regenerates the chunks they touch.
fn touches(ranges: &[VoxelRange], key: &ChunkKey) -> bool {
    let pad = key.extent();
    let min = key.min_voxel() - pad;
    let max = key.min_voxel() + 32 * key.extent() + pad;
    ranges.iter().any(|range| {
        range.min.x < max.x
            && min.x < range.max.x
            && range.min.z < max.z
            && min.z < range.max.z
    })
}

/// Asserts that every chunk column whose hint bounds differ between
/// `before` and `after` lies under one of `taken`.
fn assert_changed_hints_lie_under(
    before: &BTreeMap<(u8, [i32; 2]), crate::hints::HintBounds>,
    after: &BTreeMap<(u8, [i32; 2]), crate::hints::HintBounds>,
    taken: &[VoxelRange],
) -> usize {
    let mut changed = 0;
    for (&(level, first), bounds) in before {
        if after[&(level, first)] != *bounds {
            changed += 1;
            assert!(
                taken.iter().any(|range| reaches(range, level, first)),
                "the hint bounds of the chunk column {first:?} at level {level} changed \
                 under no invalidation: {bounds:?} to {:?}",
                after[&(level, first)]
            );
        }
    }
    changed
}

/// The two level-0 regions of columns a stroke changes: the one at the
/// origin, and one two regions west and one north of it, both within the
/// small rectangle.
const STROKED: [ColumnsKey; 2] = [
    ColumnsKey {
        position: IVec2::new(0, 0),
        level: 0,
    },
    ColumnsKey {
        position: IVec2::new(-2, 1),
        level: 0,
    },
];

/// Returns the footprint of `key`, at every height.
fn footprint(key: ColumnsKey) -> VoxelRange {
    let range = geometry::columns_range(key, EDGE);
    VoxelRange::new(range.min, range.max)
}

/// Returns the content of `result`'s world file after a stroke on a value
/// map that only material rules follow, written as the editor writes it:
/// the two regions of columns of [`STROKED`] changed, as the planes of a
/// noise field the soil layers and rules follow, and the hint bounds of
/// every chunk column over them, whose base top no longer bounds anything.
/// The rest of the file is as it was.
fn stroked(result: &PrecomputedTerrain) -> WorldFileContent {
    let mut content = content_of(result);
    let lists = result.plane_lists().clone();
    let field = PlaneName::Field(lists.fields[0].clone());
    for derived in &mut content.derived {
        match (derived.section.kind, &mut derived.section.parts) {
            (COLUMNS_KIND, OwnedParts::Columns(parts)) => {
                for (key, bytes) in parts.iter_mut() {
                    if !STROKED.contains(key) {
                        continue;
                    }
                    let planes = ColumnPlanes::decode(bytes, EDGE, &lists)
                        .expect("the part decodes");
                    let changed = planes
                        .planes()
                        .iter()
                        .map(|(name, plane)| match *name == field {
                            true => {
                                let values = plane.values().iter().map(|v| v.map(|v| -v));
                                (name.clone(), Plane::new(plane.size(), values.collect()))
                            }
                            false => (name.clone(), plane.clone()),
                        })
                        .collect();
                    *bytes = ColumnPlanes::new(EDGE, changed).encode();
                }
            }
            (HINT_BOUNDS_KIND, OwnedParts::Unkeyed(bytes)) => {
                let bounds = HintBounds::decode(bytes, result.hint_bounds_planes())
                    .expect("the hint bounds decode");
                let levels = bounds
                    .levels()
                    .iter()
                    .enumerate()
                    .map(|(level, bounds)| loosened(level as u8, bounds))
                    .collect();
                *bytes = HintBounds::new(levels).encode();
            }
            _ => {}
        }
    }
    content
}

/// Returns `bounds`, of `level`, with no base top over [`STROKED`].
fn loosened(level: u8, bounds: &HintBoundsLevel) -> HintBoundsLevel {
    let size = chunk_column_size(level) as i32;
    let planes = bounds
        .planes()
        .iter()
        .map(|(name, plane)| {
            if *name != BoundsPlane::BaseTop {
                return (*name, plane.clone());
            }
            let counts = bounds.counts();
            let mut values = plane.values().to_vec();
            for j in 0..counts.y {
                for i in 0..counts.x {
                    let first = (bounds.first() + IVec2::new(i as i32, j as i32)) * size;
                    let over = STROKED
                        .iter()
                        .any(|key| reaches(&footprint(*key), level, first.to_array()));
                    if over {
                        values[(j * counts.x + i) as usize] = Some(i32::MIN);
                    }
                }
            }
            (*name, Plane::new(plane.size(), values))
        })
        .collect();
    HintBoundsLevel::new(bounds.first(), bounds.counts(), planes)
}

/// A stroke on a value map that only material rules follow, written as two
/// changed regions of columns and their hint bounds, regenerates only their
/// footprints: the world takes the two footprints and nothing else, the
/// terrain answers again only keys whose padded chunks touch them, and those
/// answer as a world reading the new revision from the start does. Every
/// chunk column whose hint bounds changed lies under one.
#[test]
fn a_stroke_written_as_changed_regions_of_columns_regenerates_only_around_them() {
    let result = small_result(Fill::Floor);
    let mut watching = Watching::new(&file_of(&result), false);
    let before = watching.hint_bounds();
    let after_stroke = builder::build(&stroked(&result));
    let taken = watching.reload(&after_stroke);

    let mut expected = STROKED.map(footprint).to_vec();
    expected.sort_by_key(|range| range.min.to_array());
    let mut sorted = taken.clone();
    sorted.sort_by_key(|range| range.min.to_array());
    sorted.dedup();
    assert_eq!(sorted, expected, "the ranges taken at the reload");

    // A key away from the stroke may be answered for the first time, as
    // the world streams on, but none answered before regenerates.
    let answered = watching.answered();
    assert!(
        answered.iter().any(|key| touches(&expected, key)),
        "nothing regenerated around the stroke"
    );
    for key in answered.iter().filter(|key| watching.earlier.contains(key)) {
        assert!(
            touches(&expected, key),
            "{key:?} regenerated away from the stroke"
        );
    }

    let changed =
        assert_changed_hints_lie_under(&before, &watching.hint_bounds(), &taken);
    assert!(changed > 0, "no hint bounds changed");

    // A world that reads the new revision from the start answers alike.
    let fresh = Watching::new(&after_stroke, false);
    let mut fresh_app = fresh.app;
    for key in [
        ChunkKey::new(IVec3::new(0, 0, 0), 0),
        ChunkKey::new(IVec3::new(-2, 0, 1), 0),
    ] {
        let mut reloaded = lookup_when_in(&mut watching.app, &watching.terrain, key);
        let mut read = lookup_when_in(&mut fresh_app, &fresh.terrain, key);
        for position in super::cells(key) {
            assert_eq!(reloaded(position), read(position), "{key:?} at {position}");
        }
    }
}

/// The same stroke, in a lit world, relights only the chunks around the two
/// regions of columns, not the loaded world.
#[cfg(feature = "light_propagation")]
#[test]
fn a_stroke_written_as_changed_regions_of_columns_relights_only_around_them() {
    use bevy_voxel_world::light_bench;

    use super::world_file::FileWorld;

    let result = small_result(Fill::Floor);
    let mut watching = Watching::new(&file_of(&result), true);
    let settle = |app: &mut App| {
        let mut quiet = 0;
        update_until(app, "light to settle", |app| {
            let world = app.world();
            quiet = match light_bench::relights_are_settled::<FileWorld<LIT>>(world)
                && bevy_voxel_world::lifecycle_bench::in_flight::<FileWorld<LIT>>(world)
                    == (0, 0)
            {
                true => quiet + 1,
                false => 0,
            };
            quiet >= 3
        });
    };
    settle(&mut watching.app);
    let loaded = watching.answered();
    // Light reaches 15 voxels from a changed voxel, in a chunk of 32, and a
    // chunk relights as its neighbour's light changes: two chunks of 32
    // voxels around the changed footprints hold every chunk it may relight.
    let near = STROKED.map(footprint).map(|range| {
        VoxelRange::new(
            range.min - IVec3::new(64, 0, 64),
            range.max + IVec3::new(64, 0, 64),
        )
    });
    let inside = |key: &ChunkKey| {
        let (min, max) = (key.min_voxel(), key.min_voxel() + 32 * key.extent());
        near.iter().any(|range| {
            range.min.x < max.x
                && min.x < range.max.x
                && range.min.z < max.z
                && min.z < range.max.z
        })
    };
    light_bench::record_solved_keys::<FileWorld<LIT>>(watching.app.world());
    watching.reload(&builder::build(&stroked(&result)));
    settle(&mut watching.app);
    let relit = light_bench::solved_keys::<FileWorld<LIT>>(watching.app.world());

    // Loading the world generated chunks away from the stroke, so the test can
    // tell relighting around it from relighting the world.
    assert!(
        loaded.iter().any(|key| !inside(key)),
        "loading generated nothing away from the stroke"
    );
    assert!(!relit.is_empty(), "nothing relit");
    assert!(
        relit.iter().any(inside),
        "nothing relit around the stroke: {relit:?}"
    );
    let away: Vec<_> = relit.iter().filter(|key| !inside(key)).collect();
    assert!(
        away.is_empty(),
        "{} chunks relit away from the stroke: {away:?}",
        away.len()
    );
}

/// A tweak of a material rule, which the columns don't read, keeps every
/// region of columns and regenerates everything, resetting light.
#[test]
fn a_material_rule_tweak_regenerates_everything() {
    let result = small_result(Fill::Floor);
    let mut watching = Watching::new(&file_of(&result), false);
    let mut settings = result.settings().clone();
    let rule = settings
        .material_rules
        .last_mut()
        .expect("the settings have rules");
    rule.enabled = !rule.enabled;
    let tweaked = precomputed_after(settings, &result);
    assert_eq!(tweaked.columns(), result.columns(), "the columns are kept");
    let taken = watching.reload(&file_of(&tweaked));
    assert!(taken.contains(&VoxelRange::EVERYTHING), "{taken:?}");
}

/// A renamed noise layer, material rule, soil layer and cave carver
/// regenerate nothing, though the settings' part changes.
#[test]
fn a_renamed_noise_layer_regenerates_nothing() {
    let result = small_result(Fill::Floor);
    let mut watching = Watching::new(&file_of(&result), false);
    let state = watching.terrain.shared_state().state_now().unwrap();
    let mut settings = result.settings().clone();
    let layer = settings
        .stack
        .iter_mut()
        .find(|entry| matches!(entry.kind, StackEntryKind::NoiseLayer(_)))
        .expect("the stack has a noise layer");
    layer.name = "Renamed".into();
    settings.material_rules[0].name = "Renamed rule".into();
    settings.soil_layers[0].name = "Renamed layer".into();
    if let Some(carver) = settings.cave_carvers.first_mut() {
        carver.name = "Renamed carver".into();
    }
    let renamed = precomputed_after(settings, &result);
    assert_ne!(renamed.settings().to_bytes(), result.settings().to_bytes());
    let taken = watching.reload(&file_of(&renamed));
    assert_eq!(
        taken,
        Vec::<VoxelRange>::new(),
        "the ranges taken at the reload"
    );
    assert!(watching.answered().is_empty(), "keys regenerated");
    let now = watching.terrain.shared_state().state_now().unwrap();
    assert!(!Arc::ptr_eq(&state, &now), "the new revision is installed");
}

/// A change to the stack, which every region of columns reads, regenerates
/// each region of columns it changed and adds nothing for the settings.
/// Every chunk column whose hint bounds changed lies under the footprint of
/// a region of columns that changed.
#[test]
fn a_stack_change_regenerates_the_regions_of_columns_it_changed_alone() {
    let result = small_result(Fill::Floor);
    let mut watching = Watching::new(&file_of(&result), false);
    let before = watching.hint_bounds();
    let mut settings = result.settings().clone();
    let layer = settings
        .stack
        .iter_mut()
        .find_map(|entry| match &mut entry.kind {
            StackEntryKind::NoiseLayer(layer) => Some(layer),
            _ => None,
        })
        .expect("the stack has a noise layer");
    layer.opacity = 0.5.into();
    let changed = precomputed_after(settings, &result);
    let taken = watching.reload(&file_of(&changed));
    assert!(!taken.is_empty());
    assert!(!taken.contains(&VoxelRange::EVERYTHING), "{taken:?}");
    let hints = assert_changed_hints_lie_under(&before, &watching.hint_bounds(), &taken);
    assert!(hints > 0, "no hint bounds changed");
}

/// A reload that adds the `bvw:terrain` section invalidates everything, and
/// so does one that removes it.
#[test]
fn a_reload_that_adds_or_removes_the_terrain_invalidates_everything() {
    let result = small_result(Fill::Floor);
    let without = builder::build(&WorldFileContent {
        materials: content_of(&result).materials,
        ..WorldFileContent::default()
    });
    let mut watching = Watching::new(&without, false);
    let taken = watching.reload(&file_of(&result));
    assert!(taken.contains(&VoxelRange::EVERYTHING), "added: {taken:?}");
    assert!(watching.terrain.shared_state().state_now().is_some());
    let taken = watching.reload(&without);
    assert!(
        taken.contains(&VoxelRange::EVERYTHING),
        "removed: {taken:?}"
    );
    assert!(watching.terrain.shared_state().state_now().is_none());
}

/// A revision the owner can't use is given up with one error, whether its
/// owner judges it unusable or its check finds problems, and the world
/// keeps the revision it has: the file stays ready, the terrain answers
/// from the settings it had, and nothing is invalidated.
#[test]
fn a_revision_the_owner_cant_use_is_given_up_and_the_world_keeps_its_own() {
    let result = small_result(Fill::Floor);
    let mut watching = Watching::new(&file_of(&result), false);
    let state = watching.terrain.shared_state().state_now().unwrap();

    let mut unmade = content_of(&result);
    unmade.owned[0].attributes = vec![("algorithm_version", Value::from(1))];
    let mut unchecked = content_of(&result);
    let mut json: Value = serde_json::from_slice(&result.settings().to_bytes()).unwrap();
    let layer = json["stack"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|entry| entry["entry"] == "noise_layer")
        .expect("the stack has a noise layer");
    layer["opacity"] = 1.4.into();
    unchecked.owned[0].parts = OwnedParts::Unkeyed(serde_json::to_vec(&json).unwrap());

    for (revision, why) in [
        (
            unmade,
            "needs terrain algorithm version 1, this reader makes 0",
        ),
        (unchecked, "opacity 1.4 is outside 0..1"),
    ] {
        let heard = watching.app.world().resource::<Heard>().clone();
        let before = heard.sentences().len();
        watching.serve(&builder::build(&revision));
        update_until(&mut watching.app, "the revision to be given up", |_| {
            heard.sentences().len() > before
        });
        for _ in 0..20 {
            watching.app.update();
        }
        let sentences = heard.sentences()[before..].to_vec();
        assert_eq!(sentences.len(), 1, "{sentences:?}");
        assert!(sentences[0].contains(why), "{}", sentences[0]);
        assert_eq!(state_of(&mut watching.app, NAME), WorldFileState::Ready);
        let now = watching.terrain.shared_state().state_now().unwrap();
        assert!(Arc::ptr_eq(&state, &now), "the terrain kept its settings");
        assert_eq!(
            *watching.taken.lock().unwrap(),
            Vec::<VoxelRange>::new(),
            "{why}"
        );
    }
}
