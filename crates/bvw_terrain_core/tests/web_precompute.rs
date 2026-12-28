//! Release Node precompute timings, reported without a performance gate.
//!
//! From the workspace root:
//!
//!     CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER="$PWD/crates/bvw_terrain_core/web-precompute-runner.sh" \
//!       cargo test --frozen --release --target wasm32-unknown-unknown -p bvw_terrain_core \
//!       --features precompute --test web_precompute -- --include-ignored --nocapture

#![cfg(all(target_arch = "wasm32", feature = "precompute"))]

use bvw_terrain_core::{
    AlgorithmVersion, TerrainSettings,
    precompute::{Input, InputProblem, Options, Stage, precompute},
};
use bvw_world_file::materials::MaterialTable;
use js_sys::{Function, wasm_bindgen::JsValue};
use wasm_bindgen_test::{console_log, wasm_bindgen_test};

const MATERIALS: &str = include_str!("../benches/reference/materials.json");
const ROUNDS: usize = 3;

#[wasm_bindgen_test]
#[ignore]
fn report_bar_weight_precompute() {
    report(
        "bar-weight",
        include_str!("../benches/reference/bar-weight.json"),
    );
}

#[wasm_bindgen_test]
#[ignore]
fn report_full_precompute() {
    report("full", include_str!("../benches/reference/full.json"));
}

fn report(name: &str, json: &str) {
    let clock = Function::new_no_args("return performance.now();");
    let millis = || clock.call0(&JsValue::UNDEFINED).unwrap().as_f64().unwrap();
    let materials =
        MaterialTable::parse(MATERIALS.as_bytes()).expect("reference materials");
    let mut settings = TerrainSettings::parse(
        json.as_bytes(),
        AlgorithmVersion::LATEST,
        Some(&materials),
    )
    .unwrap_or_else(|problems| panic!("{name} settings refused: {problems:?}"));
    let original_side = settings.rectangle.to.x - settings.rectangle.from.x;
    let side = Function::new_no_args("return process.env.BVW_WEB_PRECOMPUTE_SIDE;")
        .call0(&JsValue::UNDEFINED)
        .unwrap()
        .as_string()
        .filter(|size| !size.is_empty())
        .map_or(original_side, |size| {
            size.parse().expect("square side in voxels")
        });
    assert!(side > 0 && side <= original_side && side % 512 == 0);
    if side != original_side {
        let half = side / 2;
        settings.rectangle.from.x = -half;
        settings.rectangle.from.z = -half;
        settings.rectangle.to.x = half;
        settings.rectangle.to.z = half;
    }
    let input = Input {
        settings,
        materials,
        painted_maps: Vec::new(),
        region_edge: 128,
    };
    let round: usize =
        Function::new_no_args("return process.env.BVW_WEB_PRECOMPUTE_ROUND;")
            .call0(&JsValue::UNDEFINED)
            .unwrap()
            .as_string()
            .map_or(1, |round| round.parse().expect("sample round"));
    assert!((1..=ROUNDS).contains(&round));
    console_log!("{name}, side {side}, run {round}/{ROUNDS}: starting");
    let attempt = input.clone();
    let start = millis();
    let run = precompute(attempt, Options { threads: 1, ..Options::default() })
        .unwrap_or_else(|problems| {
            if problems.iter().all(|problem| matches!(problem, InputProblem::StreamPowerGrid(_))) {
                panic!("{name}, side {side}: WASM address space refused before precompute: {problems:?}");
            }
            panic!("{name} precompute refused: {problems:?}");
        });
    let result = run.wait();
    let elapsed = millis() - start;
    console_log!("{name}, run {round}/{ROUNDS}: {elapsed:.3} ms");
    if round == 1 {
        for (stage, _) in result.stage_times() {
            let label = match stage {
                Stage::StreamPower(key) => format!(
                    "stream power ({})",
                    input
                        .settings
                        .stack
                        .iter()
                        .find(|step| step.key == *key)
                        .unwrap()
                        .name
                ),
                Stage::RiversAndLakes => "rivers and lakes".into(),
                Stage::Columns => "precomputed columns and hint bounds".into(),
                other => format!("{other:?}"),
            };
            console_log!("  {label}: unavailable (WASM stage clock)");
        }
    }
}
