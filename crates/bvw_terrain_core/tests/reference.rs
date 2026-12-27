#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use bvw_terrain_core::settings::{AlgorithmVersion, TerrainSettings};
use bvw_world_file::materials::MaterialTable;

const MATERIALS: &[u8] = include_bytes!("../benches/reference/materials.json");
const TERRAINS: [(&str, &[u8], u64); 2] = [
    (
        "bar-weight",
        include_bytes!("../benches/reference/bar-weight.json"),
        5,
    ),
    ("full", include_bytes!("../benches/reference/full.json"), 31),
];

#[test]
fn reference_parts_round_trip_and_check_against_their_materials() {
    let materials = MaterialTable::parse(MATERIALS).unwrap();
    assert_eq!(materials.to_bytes(), MATERIALS);
    for (name, bytes, evaluations) in TERRAINS {
        let settings =
            TerrainSettings::parse(bytes, AlgorithmVersion(0), Some(&materials))
                .unwrap_or_else(|problems| panic!("{name}: {problems:?}"));
        assert!(settings.check(Some(&materials)).is_empty(), "{name}");
        assert_eq!(settings.to_bytes(), bytes, "{name}");
        let noise_evaluations: u64 = settings
            .noise_fields
            .iter()
            .map(|field| {
                let warp = if field.warp_strength == 0.0.into() {
                    0
                } else {
                    2 * field.warp_octaves
                };
                field.octaves + warp
            })
            .sum();
        assert_eq!(noise_evaluations, evaluations, "{name}");
    }
}

#[cfg(feature = "precompute")]
#[test]
fn reference_terrains_precompute_columns_and_hint_bounds() {
    use bvw_terrain_core::{
        precompute::{Input, Options, Stage, columns_per_level, precompute},
        settings::StackEntryKind,
    };

    let materials = MaterialTable::parse(MATERIALS).unwrap();
    for (name, bytes, _) in TERRAINS {
        let mut settings =
            TerrainSettings::parse(bytes, AlgorithmVersion(0), Some(&materials)).unwrap();
        // The origin is the minimum corner. The exclusive corner is (256, 256).
        settings.rectangle.from.x = 0;
        settings.rectangle.from.z = 0;
        settings.rectangle.to.x = 256;
        settings.rectangle.to.z = 256;
        let erosion = settings
            .stack
            .iter()
            .find(|entry| matches!(entry.kind, StackEntryKind::ErosionStep(_)))
            .unwrap()
            .key;
        let expected_columns = columns_per_level(&settings);
        let result = precompute(
            Input {
                settings,
                materials: materials.clone(),
                painted_maps: Vec::new(),
                region_edge: 128,
            },
            Options {
                threads: 2,
                ..Options::default()
            },
        )
        .unwrap_or_else(|problems| panic!("{name}: {problems:?}"))
        .wait();

        assert_eq!(result.columns_worked_out(), expected_columns, "{name}");
        result.decode_hint_bounds().expect(name).expect(name);
        let stages: Vec<_> = result
            .stage_times()
            .iter()
            .map(|(stage, time)| (*stage, time.whole))
            .collect();
        assert_eq!(
            stages,
            [
                (Stage::StreamPower(erosion), true),
                (Stage::RiversAndLakes, true),
                (Stage::Columns, true)
            ],
            "{name}"
        );
    }
}
