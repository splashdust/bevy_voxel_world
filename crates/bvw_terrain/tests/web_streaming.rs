//! Release Node streaming timings, reported without a performance gate.
//!
//! From the workspace root:
//!
//!     cargo bench --frozen -p bvw_terrain --features precompute --bench streaming -- --prepare
//!     WASM_BINDGEN_TEST_TIMEOUT=1800 \
//!       CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER="$PWD/crates/bvw_terrain_core/wasm-opt-runner.sh" \
//!       cargo test --frozen --release --target wasm32-unknown-unknown -p bvw_terrain \
//!       --features precompute --test web_streaming -- --include-ignored --nocapture

#![cfg(all(target_arch = "wasm32", feature = "precompute"))]

use wasm_bindgen_test::wasm_bindgen_test;

#[wasm_bindgen_test]
#[ignore]
async fn report_reference_streams() {
    report().await;
}

use std::path::Path;

use bevy::{
    asset::io::{
        AssetSourceBuilder,
        memory::{Dir, MemoryAssetReader},
    },
    platform::time::Instant,
    prelude::*,
};
use bevy_voxel_world::prelude::*;
use js_sys::{Function, Promise, Uint8Array, wasm_bindgen::JsValue};
use wasm_bindgen_test::console_log;

#[path = "../benches/streaming/cache.rs"]
mod cache;
#[allow(
    dead_code,
    clippy::disallowed_types,
    reason = "shared benchmark harness"
)]
#[path = "../../../benches/common/harness.rs"]
mod harness;
#[allow(dead_code, reason = "shared native streaming setups include smoke")]
#[path = "../benches/streaming/setup.rs"]
mod setup;
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "same bar generator as the native bench"
)]
#[path = "../../../benches/common/terrain_lod.rs"]
mod terrain_lod;

use cache::{REFERENCES, ReferenceWorld};
use harness::{CameraStart, percentile};
use setup::{Progress, Sample, Setup, WorldConfig, file_generator, terrain_camera};
use terrain_lod::{TERRAIN_LOD_CAMERA, TerrainLodWorld};

const ROUNDS: usize = 3;
const PREPARE: &str = "cargo bench --frozen -p bvw_terrain --features precompute --bench streaming -- --prepare";

struct WorldFiles {
    root: Dir,
    references: [ReferenceWorld; REFERENCES.len()],
}

impl WorldFiles {
    fn load() -> Self {
        let root = Dir::default();
        let read = Function::new_with_args(
            "path",
            "return process.getBuiltinModule('node:fs').readFileSync(path);",
        );
        // Cargo gives cross builds their own target subdirectory. The native
        // bench always prepares the cache in the workspace target's tmp.
        let tmp = Path::new(env!("CARGO_TARGET_TMPDIR"));
        let target = tmp.parent().expect("target directory");
        let tmp = if target.ends_with("wasm32-unknown-unknown") {
            target
                .parent()
                .expect("native target directory")
                .join("tmp")
        } else {
            tmp.to_owned()
        };
        let cache_dir = tmp.join(cache::DIRECTORY);
        let references = REFERENCES.map(|(name, bytes)| {
            let directory = cache_dir.join(name);
            let writer = cache::writer(bytes, cache::MATERIALS);
            let read_file = |path: &str| {
                let path = directory.join(path);
                read.call1(&JsValue::UNDEFINED, &path.to_str().unwrap().into())
                    .map(|bytes| Uint8Array::from(bytes).to_vec())
                    .ok()
            };
            let top = cache::cached_world(read_file, &writer, |path, bytes| {
                root.insert_asset(&Path::new(name).join(path), bytes);
            }).unwrap_or_else(|| {
                panic!(
                    "Reference cache is missing, stale or unreadable at {}. Run `{PREPARE}`.",
                    directory.display()
                );
            });
            ReferenceWorld { name, top }
        });
        Self { root, references }
    }

    fn source(&self) -> AssetSourceBuilder {
        let dir = self.root.clone();
        AssetSourceBuilder::new(move || Box::new(MemoryAssetReader { root: dir.clone() }))
    }
}

async fn stream<F, G>(
    setup: Setup,
    generator: F,
    source: AssetSourceBuilder,
    camera: CameraStart,
    yield_to_node: &Function,
) -> Sample
where
    F: Fn() -> G + Clone + Send + Sync + 'static,
    G: VoxelWorldGenerator<u8>,
{
    let mut app = setup::app(setup, generator, source);
    let mut progress = Progress::<WorldConfig<F>>::new(&mut app, camera);
    let start = Instant::now();
    loop {
        app.update();
        let promise = Promise::from(yield_to_node.call0(&JsValue::UNDEFINED).unwrap());
        wasm_bindgen_futures::JsFuture::from(promise).await.unwrap();
        if progress.settled(&app) {
            break;
        }
    }
    progress.sample(&app, start.elapsed().as_secs_f64() * 1000.0)
}

fn report_row(name: &str, samples: &[Sample], bar_ms: f64) {
    let times: Vec<_> = samples.iter().map(|sample| sample.time_ms).collect();
    let median = percentile(&times, 0.5);
    console_log!(
        "{name}: median {median:.3} ms ({:.3}× bar), samples {times:.3?} ms",
        median / bar_ms
    );
    for (round, sample) in samples.iter().enumerate() {
        console_log!(
            "  run {}: {} chunks, {} sky probes, {} fill probes, {} walks, {} walk lookups",
            round + 1,
            sample.chunks,
            sample.probes,
            sample.fill_probes,
            sample.walks,
            sample.walk_lookups
        );
    }
}

async fn report() {
    let files = WorldFiles::load();
    let yield_to_node =
        Function::new_no_args("return new Promise(resolve => setTimeout(resolve, 0));");
    let bar = TerrainLodWorld::<true>::default();
    for setup in [Setup::Example, Setup::Editor] {
        console_log!("{}", setup.title());
        let mut baseline = Vec::new();
        let mut samples = [Vec::new(), Vec::new()];
        for round in 1..=ROUNDS {
            console_log!("bar, run {round}/{ROUNDS}: starting");
            let sample = stream(
                setup,
                || TerrainLodWorld::<true>::default().bar_generator(),
                files.source(),
                TERRAIN_LOD_CAMERA,
                &yield_to_node,
            )
            .await;
            console_log!("bar, run {round}/{ROUNDS}: {:.3} ms", sample.time_ms);
            baseline.push(sample);
            for (reference, row) in files.references.iter().zip(&mut samples) {
                let name = reference.name;
                console_log!("{name}, run {round}/{ROUNDS}: starting");
                let sample = stream(
                    setup,
                    move || file_generator(name),
                    files.source(),
                    terrain_camera(reference.top, &bar),
                    &yield_to_node,
                )
                .await;
                console_log!("{name}, run {round}/{ROUNDS}: {:.3} ms", sample.time_ms);
                row.push(sample);
            }
        }
        let bar_times: Vec<_> = baseline.iter().map(|sample| sample.time_ms).collect();
        let bar_ms = percentile(&bar_times, 0.5);
        report_row("bar", &baseline, bar_ms);
        for (reference, row) in files.references.iter().zip(&samples) {
            report_row(reference.name, row, bar_ms);
        }
    }
}
