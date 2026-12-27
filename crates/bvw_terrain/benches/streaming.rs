//! Terrain streaming bench
//!
//! This module streams the two reference terrains beside `noise_terrain_lod`.
//! All three worlds use light propagation and stream once per round in the
//! LOD example and editor camera setups. Each stream ends after light
//! settles and three consecutive frames have no chunks in flight.
//!
//! The reference world files are cached under `CARGO_TARGET_TMPDIR` by
//! settings, material table and crate version. Precompute is timed separately.
//! Build the benchmark with the following command.
//!
//!     cargo bench --frozen -p bvw_terrain --features precompute --bench streaming --no-run
//!
//! Use the same hardware and thread count for both camera setups.
//! A separate invocation with `--live` reports the reference terrains with
//! live columns, using the same camera starts and setups, without a gate.
//! Use `--prepare` to populate the world-file cache without running a stream.

#![allow(
    clippy::disallowed_methods,
    reason = "camera placement and benchmark figures use float math outside terrain generation"
)]

use std::{
    path::Path,
    process::ExitCode,
    time::{Duration, Instant},
};

use bevy::{asset::io::AssetSourceBuilder, ecs::system::SystemState, prelude::*};
use bevy_voxel_world::{lifecycle_bench::in_flight, prelude::*};
use bvw_terrain::Terrain;

#[path = "streaming/cache.rs"]
mod cache;
#[allow(
    dead_code,
    clippy::disallowed_types,
    reason = "shared benchmark harness"
)]
#[path = "../../../benches/common/harness.rs"]
mod harness;
#[path = "streaming/reference.rs"]
mod reference;
#[path = "streaming/setup.rs"]
mod setup;
#[allow(
    clippy::disallowed_types,
    reason = "same bar generator as chunk_lifecycle"
)]
#[path = "../../../benches/common/terrain_lod.rs"]
mod terrain_lod;

use cache::{REFERENCES, ReferenceWorld};
use harness::{CameraStart, percentile};
use setup::{Progress, Sample, Setup, WorldConfig, file_generator, terrain_camera};
use terrain_lod::{TERRAIN_LOD_CAMERA, TerrainLodWorld};

const ROUNDS: usize = 5;
const SETUP_CAP: Duration = harness::IN_VIEW_CAP;
const PASS_RATIO: f64 = 1.05;

fn app<F, G>(setup: Setup, generator: F, root: &Path) -> App
where
    F: Fn() -> G + Clone + Send + Sync + 'static,
    G: VoxelWorldGenerator<u8>,
{
    setup::app(
        setup,
        generator,
        AssetSourceBuilder::platform_default(
            root.to_str().expect("UTF-8 cache path"),
            None,
        ),
    )
}

fn stream<C: VoxelWorldConfig<MaterialIndex = u8>>(
    app: &mut App,
    camera: CameraStart,
) -> Sample {
    let mut progress = Progress::<C>::new(app, camera);
    let start = Instant::now();
    loop {
        app.update();
        if progress.settled(app) {
            break;
        }
        assert!(
            start.elapsed() < SETUP_CAP,
            "stream timed out: {:?} chunks in flight",
            in_flight::<C>(app.world())
        );
    }
    progress.sample(app, start.elapsed().as_secs_f64() * 1000.0)
}

fn run<F, G>(setup: Setup, generator: F, root: &Path, camera: CameraStart) -> Sample
where
    F: Fn() -> G + Clone + Send + Sync + 'static,
    G: VoxelWorldGenerator<u8>,
{
    stream::<WorldConfig<F>>(&mut app(setup, generator, root), camera)
}

fn report(name: &str, samples: &[Sample], bar_ms: f64) -> f64 {
    let times: Vec<_> = samples.iter().map(|sample| sample.time_ms).collect();
    let median = percentile(&times, 0.5);
    println!(
        "{name}: median {median:.3} ms ({:.3}× bar), samples {times:.3?} ms",
        median / bar_ms
    );
    for (round, sample) in samples.iter().enumerate() {
        println!(
            "  run {}: {} chunks, {} sky probes, {} fill probes, {} walks, {} walk lookups",
            round + 1,
            sample.chunks,
            sample.probes,
            sample.fill_probes,
            sample.walks,
            sample.walk_lookups
        );
    }
    median
}

fn within_gate(bar: f64, bar_weight: f64) -> bool {
    bar_weight <= bar * PASS_RATIO
}

fn prepare_references(root: &Path) -> [ReferenceWorld; REFERENCES.len()] {
    REFERENCES
        .map(|(name, bytes)| reference::prepare(root, name, bytes, cache::MATERIALS).0)
}

fn benchmark(root: &Path, live: bool) -> bool {
    let threads = std::thread::available_parallelism()
        .expect("available threads")
        .get();
    if threads != 16 {
        println!(
            "Provisional timings with {threads} threads available. The reference comparison requires 16 available hardware threads."
        );
    }
    let references = prepare_references(root);
    let bar = TerrainLodWorld::<true>::default();
    let mut pass = true;
    for setup in [Setup::Example, Setup::Editor] {
        println!("\n{}", setup.title());
        let mut baseline = Vec::new();
        let mut samples = [Vec::new(), Vec::new()];
        for _ in 0..ROUNDS {
            baseline.push(run(
                setup,
                || TerrainLodWorld::<true>::default().bar_generator(),
                root,
                TERRAIN_LOD_CAMERA,
            ));
            for ((world, (_, bytes)), row) in
                references.iter().zip(REFERENCES).zip(&mut samples)
            {
                let camera = terrain_camera(world.top, &bar);
                row.push(if live {
                    let materials = reference::reference_materials();
                    let settings = reference::settings(bytes, &materials);
                    run(
                        setup,
                        move || {
                            Terrain::live(
                                settings.clone(),
                                materials.clone(),
                                |material| u8::try_from(material.id()).ok(),
                            )
                            .expect("live reference terrain")
                            .0
                        },
                        root,
                        camera,
                    )
                } else {
                    let name = world.name;
                    run(setup, move || file_generator(name), root, camera)
                });
            }
        }
        let bar_ms = percentile(
            &baseline
                .iter()
                .map(|sample| sample.time_ms)
                .collect::<Vec<_>>(),
            0.5,
        );
        report("bar", &baseline, bar_ms);
        let [bar_weight, full] = &references;
        assert_eq!(bar_weight.name, "bar-weight");
        assert_eq!(full.name, "full");
        let [bar_weight_samples, full_samples] = &samples;
        let bar_weight = report(bar_weight.name, bar_weight_samples, bar_ms);
        report(full.name, full_samples, bar_ms);
        if !live {
            let passed = within_gate(bar_ms, bar_weight);
            let verdict = if passed { "PASS" } else { "FAIL" };
            let label = if threads == 16 {
                "Gate"
            } else {
                "Provisional comparison"
            };
            println!(
                "{label}, {}: {verdict} (bar-weight ≤ {PASS_RATIO:.2}× bar)",
                setup.title()
            );
            pass &= passed;
        }
    }
    pass
}

fn smoke_world(
    root: &Path,
    height: u32,
    material_bytes: &[u8],
) -> (ReferenceWorld, reference::CacheStatus) {
    let materials = reference::reference_materials();
    let mut settings = reference::settings(REFERENCES[0].1, &materials);
    settings.base_height = f64::from(height);
    settings.rectangle.from.x = -256;
    settings.rectangle.from.z = -256;
    settings.rectangle.to.x = -128;
    settings.rectangle.to.z = -128;
    settings.fill_margin = 0.0;
    settings.fill_height = f64::from(height);
    settings.water.enabled = false;
    settings.stack.clear();
    settings.noise_fields.clear();
    settings.soil_layers.clear();
    settings.material_rules.clear();
    settings.cave_carvers.clear();
    reference::prepare(root, "smoke", &settings.to_bytes(), material_bytes)
}

fn smoke() {
    use reference::CacheStatus;

    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("streaming-smoke-{}-{unique}", std::process::id()));
    let (fresh, status) = smoke_world(&root, 4, cache::MATERIALS);
    assert_eq!(status, CacheStatus::Written);
    let (same, status) = smoke_world(&root, 4, cache::MATERIALS);
    assert_eq!(status, CacheStatus::Reused);
    assert_eq!(same.top, fresh.top);
    let manifest = bvw_world_file::manifest::Manifest::parse(
        &std::fs::read(root.join("smoke/manifest.json")).unwrap(),
    )
    .unwrap();
    let bvw_world_file::manifest::SectionContent::Unkeyed(materials) =
        manifest.section(1).unwrap().content()
    else {
        panic!("the smoke world's material table is unkeyed");
    };
    std::fs::remove_file(root.join("smoke").join(materials.part_path())).unwrap();
    let (_, status) = smoke_world(&root, 4, cache::MATERIALS);
    assert_eq!(status, CacheStatus::Written);
    let (changed, status) = smoke_world(&root, 12, cache::MATERIALS);
    assert_eq!(status, CacheStatus::Written);
    assert_eq!(changed.top, 12.0);
    assert_eq!(fresh.top, 4.0);
    let mut changed_materials = cache::MATERIALS.to_vec();
    changed_materials.push(b'\n');
    let (changed, status) = smoke_world(&root, 12, &changed_materials);
    assert_eq!(status, CacheStatus::Written);
    smoke_stream(&root, changed);
    assert!(within_gate(100.0, 105.0));
    assert!(!within_gate(100.0, 105.01));
    std::fs::remove_dir_all(root).expect("remove smoke world");
}

fn smoke_stream(root: &Path, world: ReferenceWorld) {
    let bar = TerrainLodWorld::<true>::default();
    check_setup(Setup::Example, 500, &[30, 70, 150, 200, 300]);
    check_setup(Setup::Editor, 120, &[12, 24, 48, 96]);
    let camera = terrain_camera(world.top, &bar);
    assert!(
        (camera.target - camera.at)
            .abs_diff_eq(TERRAIN_LOD_CAMERA.target - TERRAIN_LOD_CAMERA.at, 0.0001)
    );
    let camera = CameraStart {
        at: camera.at.with_y(28.0),
        target: camera.target.with_y(12.0),
    };
    verify_smoke_stream(root, camera, move || file_generator(world.name));
}

fn verify_smoke_stream<F, G>(root: &Path, camera: CameraStart, generator: F)
where
    F: Fn() -> G + Clone + Send + Sync + 'static,
    G: VoxelWorldGenerator<u8>,
{
    let mut app = app(Setup::Smoke, generator, root);
    let sample = stream::<WorldConfig<F>>(&mut app, camera);
    let mut state = SystemState::<VoxelWorld<WorldConfig<F>>>::new(app.world_mut());
    let world = state.get(app.world()).unwrap();
    // Read a published voxel in the camera chunk, from the revised manifest.
    assert!(
        world
            .get_chunk_data(ChunkKey {
                position: IVec3::new(-7, 0, -7),
                lod_level: 0
            })
            .is_some()
    );
    assert_eq!(
        world.get_voxel(IVec3::new(-200, 8, -200)),
        WorldVoxel::Solid(3)
    );
    assert_eq!(
        world.get_voxel(IVec3::new(-200, 16, -200)),
        WorldVoxel::Unset
    );
    assert_eq!(in_flight::<WorldConfig<F>>(app.world()), (0, 0));
    assert!(world.light_is_settled());
    println!("Provisional smoke: {sample:?}");
}

fn check_setup(setup: Setup, range: u32, rings: &[i32]) {
    let config =
        WorldConfig::new(setup, || TerrainLodWorld::<true>::default().bar_generator());
    assert_eq!(config.spawning_distance(), range);
    assert!(config.light_propagation().is_some());
    for (level, &ring) in rings.iter().enumerate() {
        assert_eq!(
            config.chunk_lod(IVec3::new(ring - 1, 0, 0), None, Vec3::ZERO),
            level as LodLevel
        );
        assert_eq!(
            config.chunk_lod(IVec3::new(ring, 0, 0), None, Vec3::ZERO),
            level as LodLevel + 1
        );
    }
}

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args()
        .skip(1)
        .filter(|arg| arg != "--bench")
        .collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        ["--test"] => ExitCode::SUCCESS,
        ["--smoke"] => {
            smoke();
            ExitCode::SUCCESS
        }
        ["--prepare"] => {
            let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join(cache::DIRECTORY);
            prepare_references(&root);
            ExitCode::SUCCESS
        }
        [] | ["--live"] => {
            let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join(cache::DIRECTORY);
            if benchmark(&root, args == ["--live"]) {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        _ => {
            eprintln!("Usage: streaming [--live | --smoke | --prepare]");
            ExitCode::FAILURE
        }
    }
}
