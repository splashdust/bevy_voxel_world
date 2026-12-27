//! The `terrain` fixture of `bvw_world_file`, which holds settings with every
//! feature on, read from its committed files. The files are included rather
//! than read from disk, so the tests run on every target. Fixtures are never
//! rewritten, so the objects' names stay as they are.

#![allow(dead_code)]

use bvw_terrain_core::{AlgorithmVersion, TerrainSettings};
use bvw_world_file::materials::MaterialTable;
use serde_json::{Map, Value};

/// The fixture's manifest.
pub const MANIFEST: &str =
    include_str!("../../../bvw_world_file/fixtures/terrain/manifest.json");

/// The hash of the fixture's `bvw:terrain` part, which names its object.
pub const SETTINGS_HASH: &str =
    "9cc682959ae44d03cd7470fccb2ffa5dc7b078e7bc1565ae42c52f2e5d1aaa37";

/// The bytes of the fixture's `bvw:terrain` part.
pub const SETTINGS: &[u8] = include_bytes!(
    "../../../bvw_world_file/fixtures/terrain/objects/9cc682959ae44d03cd7470fccb2ffa5dc7b078e7bc1565ae42c52f2e5d1aaa37.bin"
);

/// The bytes of the fixture's material table.
pub const MATERIALS: &[u8] = include_bytes!(
    "../../../bvw_world_file/fixtures/terrain/objects/e349fbec2ef114b43739c27f531732ec3196ac07c9c44dfda64737550f33f80d.bin"
);

/// Returns the fixture's material table.
pub fn materials() -> MaterialTable {
    MaterialTable::parse(MATERIALS).expect("the fixture's table reads")
}

/// Returns the fixture's settings as JSON, to change a copy of them.
pub fn settings_json() -> Value {
    serde_json::from_slice(SETTINGS).expect("the fixture's settings are JSON")
}

/// Returns the fixture's settings, read at version 0, with every erosion
/// step's gully filter off: the filter works out each column from the
/// surface at the pivots around it, which costs the tests of every other
/// piece, a column at a time, far more than the pieces themselves. The
/// tests of the gully filter and the precompute's golden turn it on, with
/// [`settings_with_gully_filters`].
pub fn settings() -> TerrainSettings {
    let mut settings = settings_with_gully_filters();
    for entry in &mut settings.stack {
        if let bvw_terrain_core::settings::StackEntryKind::ErosionStep(step) =
            &mut entry.kind
        {
            step.gully_filter.enabled = false;
        }
    }
    settings
}

/// Returns the fixture's settings, read at version 0, as they are: the
/// gully filter of the erosion step is on.
pub fn settings_with_gully_filters() -> TerrainSettings {
    TerrainSettings::parse(SETTINGS, AlgorithmVersion::LATEST, Some(&materials()))
        .expect("the fixture's settings read")
}

/// Returns `value` as a JSON object.
pub fn object(value: Value) -> Map<String, Value> {
    match value {
        Value::Object(object) => object,
        other => panic!("{other} isn't an object"),
    }
}
