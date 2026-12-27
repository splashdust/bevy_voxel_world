//! Terrain precompute bench
//!
//! This module times a fresh precompute of each reference terrain.
//! Build the benchmark and the live estimate report with these commands.
//!
//!     cargo bench --frozen -p bvw_terrain_core --features precompute --bench precompute --no-run
//!     cargo test --frozen --release -p bvw_terrain --features precompute --lib --no-run
//!
//! Run both executables under the same load with the same number of
//! hardware threads. Pass `report_the_reference_precompute_estimates`,
//! `--ignored` and `--nocapture` to the test executable to compare the
//! estimates with each round of the benchmark.

use std::{
    collections::BTreeMap,
    process::ExitCode,
    time::{Duration, Instant},
};

use bvw_terrain_core::{
    AlgorithmVersion, TerrainSettings,
    precompute::{Input, Options, Stage, precompute},
};
use bvw_world_file::materials::MaterialTable;

const ROUNDS: usize = 5;
const GATE: Duration = Duration::from_secs(60);
const REFERENCE: [(&str, &[u8]); 2] = [
    ("bar-weight", include_bytes!("reference/bar-weight.json")),
    ("full", include_bytes!("reference/full.json")),
];

#[derive(Default)]
struct Times {
    total: Vec<Duration>,
    stages: BTreeMap<Stage, Vec<Duration>>,
}

fn median(times: &[Duration]) -> Duration {
    assert_eq!(times.len(), ROUNDS);
    let mut sorted = times.to_vec();
    sorted.sort_unstable();
    sorted[ROUNDS / 2]
}

fn main() -> ExitCode {
    // Cargo can invoke a harness-free bench as a test with --all-targets.
    if std::env::args_os().any(|arg| arg == "--test") {
        return ExitCode::SUCCESS;
    }
    let materials = MaterialTable::parse(include_bytes!("reference/materials.json"))
        .expect("the reference material table reads");
    let inputs = REFERENCE.map(|(name, bytes)| {
        let settings =
            TerrainSettings::parse(bytes, AlgorithmVersion(0), Some(&materials))
                .unwrap_or_else(|problems| panic!("{name}: {problems:?}"));
        (
            name,
            Input {
                settings,
                materials: materials.clone(),
                painted_maps: Vec::new(),
                region_edge: 128,
            },
        )
    });
    let options = Options::default();
    if options.threads != 16 {
        println!(
            "Provisional timings on {} threads. The reference comparison requires 16 available hardware threads.",
            options.threads
        );
    }
    let mut times = [Times::default(), Times::default()];
    for round in 1..=ROUNDS {
        for ((name, input), times) in inputs.iter().zip(&mut times) {
            let input = input.clone();
            let start = Instant::now();
            let result = precompute(input, options.clone())
                .unwrap_or_else(|problems| panic!("{name}: {problems:?}"))
                .wait();
            let elapsed = start.elapsed();
            println!("{name}, run {round}/{ROUNDS}: {elapsed:.3?}");
            times.total.push(elapsed);
            for (stage, time) in result.stage_times() {
                assert!(time.whole, "{name}: {stage:?}");
                times.stages.entry(*stage).or_default().push(time.time);
            }
        }
    }

    for ((name, input), times) in inputs.iter().zip(&times) {
        println!(
            "{name} ({} threads): median {:.3?}, runs {:.3?}",
            options.threads,
            median(&times.total),
            times.total
        );
        for (stage, durations) in &times.stages {
            let label = match stage {
                Stage::StreamPower(key) => {
                    let step = input
                        .settings
                        .stack
                        .iter()
                        .find(|step| step.key == *key)
                        .unwrap();
                    format!("stream power ({})", step.name)
                }
                Stage::RiversAndLakes => "rivers and lakes".into(),
                Stage::Columns => "precomputed columns and hint bounds".into(),
                other => format!("{other:?}"),
            };
            println!("  {label}: median {:.3?}", median(durations));
        }
    }
    let passed = median(&times[0].total) <= GATE;
    let verdict = if passed { "pass" } else { "fail" };
    println!("Bar-weight median against the {GATE:?} gate limit: {verdict}");
    if passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
