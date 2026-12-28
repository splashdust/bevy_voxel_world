//! The crate's integer hash, and the seeds that derive from stable keys.

mod common;
mod golden;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use std::collections::BTreeMap;

use bvw_terrain_core::settings::{PaintedMapKind, StackEntryKind};
use bvw_terrain_core::{Seed, TerrainSeed, TerrainSettings, hash};
use golden::{Entries, fixture};
use serde_json::json;
use uuid::Uuid;

#[test]
fn the_hash_reads_an_integer_by_its_value_whatever_its_width() {
    let seed = 0x0123_4567_89ab_cdef;

    assert_eq!(hash(seed, -1i32), hash(seed, -1i64));
    assert_eq!(hash(seed, -1i64), hash(seed, u64::MAX));
    assert_eq!(hash(seed, 7i32), hash(seed, 7u32));
    assert_eq!(hash(seed, 7u32), hash(seed, 7u64));
    assert_eq!(hash(seed, u32::MAX), hash(seed, 0xffff_ffffu64));
    assert_ne!(hash(seed, u32::MAX), hash(seed, -1i32));
}

#[test]
fn the_hash_tells_apart_nearby_words_seeds_and_orders() {
    let mut seen = BTreeMap::new();
    for seed in [0, 1, 2, u64::MAX] {
        for word in -300i32..300 {
            let previous = seen.insert(hash(seed, word), (seed, word));
            assert_eq!(previous, None, "seed {seed}, word {word}");
        }
    }

    assert_ne!(hash(hash(0, 1u32), 2u32), hash(hash(0, 2u32), 1u32));
    assert_ne!(hash(0, 0u64), 0, "zero isn't a fixed point");
}

#[test]
fn an_effective_seed_is_the_hash_of_the_terrain_seed_and_the_seed_number() {
    let terrain = TerrainSeed(0x9e37_79b9_7f4a_7c15);

    assert_eq!(
        Seed::effective(terrain, 1001),
        Seed(hash(0x9e37_79b9_7f4a_7c15, 1001u32))
    );
}

#[test]
fn a_derived_seed_is_the_hash_of_its_parent_and_its_index() {
    let parent = Seed(0xfeed_f00d_dead_beef);

    assert_eq!(parent.derive(3), Seed(hash(0xfeed_f00d_dead_beef, 3u32)));
    assert_ne!(parent.derive(0), parent.derive(1));
    assert_ne!(parent.derive(0), Seed(0xfeed_f00d_dead_beee).derive(0));
}

/// Returns the effective seed of every piece of `settings` that has a seed
/// number, by its key.
fn effective_seeds(settings: &TerrainSettings) -> BTreeMap<Uuid, Seed> {
    let terrain = settings.seed;
    let mut seeds = BTreeMap::new();
    for field in &settings.noise_fields {
        seeds.insert(field.key, field.effective_seed(terrain));
    }
    for map in &settings.painted_maps {
        if let PaintedMapKind::Cues(cues) = &map.kind {
            seeds.insert(map.key, cues.effective_seed(terrain));
        }
    }
    for entry in &settings.stack {
        if let StackEntryKind::ErosionStep(step) = &entry.kind {
            seeds.insert(entry.key, step.effective_seed(terrain));
        }
    }
    for carver in &settings.cave_carvers {
        seeds.insert(carver.key, carver.effective_seed(terrain));
    }
    seeds
}

/// Reads `json` at version 0 with the fixture's material table.
fn read(json: &serde_json::Value) -> TerrainSettings {
    TerrainSettings::from_json(
        json,
        bvw_terrain_core::AlgorithmVersion::LATEST,
        Some(&common::materials()),
    )
    .unwrap_or_else(|problems| panic!("the settings read, but: {problems:#?}"))
}

#[test]
fn changing_one_fields_seed_number_changes_only_its_effective_seed() {
    let before = effective_seeds(&common::settings());
    assert_eq!(
        before.len(),
        10,
        "4 fields, 2 cue maps, 1 erosion step, 3 carvers"
    );
    let mut json = common::settings_json();
    let field = &mut json["noise_fields"][1];
    let key = Uuid::parse_str(field["key"].as_str().unwrap()).unwrap();
    field["seed"] = json!(2003);

    let after = effective_seeds(&read(&json));

    let changed: Vec<_> = before
        .keys()
        .filter(|piece| before[piece] != after[piece])
        .collect();
    assert_eq!(changed, [&key]);
}

#[test]
fn renaming_or_reordering_items_changes_no_effective_seed() {
    let before = effective_seeds(&common::settings());
    let mut json = common::settings_json();
    for list in ["noise_fields", "painted_maps", "stack", "cave_carvers"] {
        let items = json[list].as_array_mut().unwrap();
        items.reverse();
        for item in items {
            item["name"] = json!("Renamed");
        }
    }

    let after = effective_seeds(&read(&json));

    assert_eq!(after, before);
}

#[test]
fn changing_the_terrain_seed_changes_every_effective_seed() {
    let before = effective_seeds(&common::settings());
    let mut json = common::settings_json();
    json["seed"] = json!("9e3779b97f4a7c16");

    let after = effective_seeds(&read(&json));

    for (piece, seed) in &before {
        assert_ne!(after[piece], *seed, "{piece}");
    }
}

#[test]
fn the_hashs_outputs_and_the_fixtures_seeds_are_golden() {
    let mut entries = Entries::default();
    entries.integers("hash(0, 0)", [hash(0, 0u64)]);
    entries.integers("hash(0, 1)", [hash(0, 1u32)]);
    entries.integers("hash(0, -1)", [hash(0, -1i32)]);
    entries.integers("hash(1, 0)", [hash(1, 0i64)]);
    entries.integers("hash(u64::MAX, i32::MIN)", [hash(u64::MAX, i32::MIN)]);
    entries.integers("hash(0, i64::MIN)", [hash(0, i64::MIN)]);
    entries.integers("hash(0, u64::MAX)", [hash(0, u64::MAX)]);
    entries.integers(
        "hash(hash(hash(42, -7), 2147483647), -2147483648)",
        [hash(hash(hash(42, -7i32), i32::MAX), i32::MIN)],
    );
    let settings = common::settings();
    let terrain = settings.seed;
    let mut seeds = |name: String, seed: Seed| {
        let derived = (0..4).map(|index| seed.derive(index).0);
        entries.integers(
            format!("{name}: effective seed, then derived 0 to 3"),
            std::iter::once(seed.0).chain(derived),
        );
    };
    for field in &settings.noise_fields {
        seeds(
            format!("noise field {:?}", field.name),
            field.effective_seed(terrain),
        );
    }
    for map in &settings.painted_maps {
        if let PaintedMapKind::Cues(cues) = &map.kind {
            seeds(
                format!("cue map {:?}", map.name),
                cues.effective_seed(terrain),
            );
        }
    }
    for entry in &settings.stack {
        if let StackEntryKind::ErosionStep(step) = &entry.kind {
            seeds(
                format!("erosion step {:?}", entry.name),
                step.effective_seed(terrain),
            );
        }
    }
    for carver in &settings.cave_carvers {
        seeds(
            format!("cave carver {:?}", carver.name),
            carver.effective_seed(terrain),
        );
    }

    fixture!("hash").check(&entries);
}
