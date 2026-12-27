//! Changes of settings through live columns' handle

use bevy::math::IVec3;
use bevy_voxel_world::prelude::{VoxelRange, VoxelWorldGenerator, WorldVoxel};
use bvw_terrain_core::Setting;
use bvw_terrain_core::settings::{StackEntryKind, TerrainSettings};

use super::{chunk, fixture, key, live, lookup, noise_field, plain, tiles_filled};
use crate::{LiveColumns, Terrain};

/// A change of settings, and what it changes.
type Change = (&'static str, fn(&mut TerrainSettings));

/// Reads one voxel of a few chunk columns, so each has its tile.
fn stream(terrain: &Terrain<u32>) {
    for x in -2..2 {
        for z in -2..2 {
            let key = chunk([x, 0, z], 0);
            lookup(terrain, key)(key.min_voxel());
        }
    }
}

/// Hands `settings` to the handle, and returns the ranges the terrain then
/// invalidates, and how many tiles streaming the same chunks again worked
/// out.
fn change(
    terrain: &Terrain<u32>,
    handle: &LiveColumns<u32>,
    settings: TerrainSettings,
) -> (Vec<VoxelRange>, usize) {
    handle
        .set(settings.clone())
        .expect("the settings are accepted");
    assert_eq!(handle.settings(), settings, "the handle holds them");
    let mut ranges = terrain.take_invalidations();
    // Readings worked out again off this thread swap in, and invalidate
    // what they changed, once the handle settles: a whole range twice
    // counts once.
    handle.settle_painting();
    ranges.extend(terrain.take_invalidations());
    ranges.dedup();
    let before = tiles_filled(terrain);
    stream(terrain);
    (ranges, tiles_filled(terrain) - before)
}

/// Returns the fixture's settings with a noise field that nothing follows,
/// its second noise layer disabled, and a disabled copy of its first soil
/// layer, of its first material rule and of its first cave carver, on
/// top.
fn with_idle_items() -> TerrainSettings {
    let mut settings = fixture();
    settings.noise_fields.push(noise_field(900, 9));
    settings.stack[1].enabled = false;
    let mut soil_layer = settings.soil_layers[0].clone();
    soil_layer.key = key(901);
    soil_layer.enabled = false;
    settings.soil_layers.insert(0, soil_layer);
    let mut rule = settings.material_rules[0].clone();
    rule.key = key(902);
    rule.enabled = false;
    settings.material_rules.push(rule);
    let mut carver = settings.cave_carvers[0].clone();
    carver.key = key(903);
    carver.enabled = false;
    settings.cave_carvers.push(carver);
    settings
}

/// A change that alters nothing the voxels read invalidates nothing, and
/// keeps the tiles.
#[test]
fn a_change_that_alters_nothing_the_voxels_read_invalidates_nothing() {
    let (terrain, handle) = live(with_idle_items());
    stream(&terrain);
    let mut changes: Vec<Change> = vec![
        ("a noise layer's name", |s| {
            s.stack[0].name = "Renamed".into()
        }),
        ("a noise field's name", |s| {
            s.noise_fields[0].name = "Renamed".into()
        }),
        ("a soil layer's name", |s| {
            s.soil_layers[0].name = "Renamed".into()
        }),
        ("a material rule's name", |s| {
            s.material_rules[0].name = "Renamed".into()
        }),
        ("a cave carver's name", |s| {
            s.cave_carvers[0].name = "Renamed".into()
        }),
        ("a painted map's name", |s| {
            s.painted_maps[0].name = "Renamed".into()
        }),
        ("a water guide's name", |s| {
            s.water_guides[0].name = "Renamed".into()
        }),
        ("the noise fields' order", |s| s.noise_fields.reverse()),
        ("the cave carvers' order", |s| s.cave_carvers.reverse()),
        ("the painted maps' order", |s| s.painted_maps.reverse()),
        ("a disabled noise layer's settings", |s| {
            let StackEntryKind::NoiseLayer(layer) = &mut s.stack[1].kind else {
                panic!("the fixture's second entry is a noise layer");
            };
            layer.opacity = Setting::Number(0.25);
        }),
        ("a disabled soil layer's settings", |s| {
            s.soil_layers[0].thickness = Setting::Number(9.0);
            s.soil_layers[0].material = 16;
        }),
        ("a disabled material rule's settings", |s| {
            let rule = s.material_rules.last_mut().unwrap();
            rule.material = 16;
            rule.conditions.clear();
        }),
        ("a disabled cave carver's settings", |s| {
            let carver = s
                .cave_carvers
                .iter_mut()
                .find(|c| c.key == key(903))
                .unwrap();
            carver.seed += 1;
            carver.feature_size = 7.0;
            carver.warp_strength = 3.0;
        }),
        ("an idle noise field's settings", |s| {
            let idle = s
                .noise_fields
                .iter_mut()
                .find(|f| f.key == key(900))
                .unwrap();
            idle.feature_size = 1_234.0;
            idle.seed = 77;
        }),
    ];
    let mut settings = with_idle_items();
    for (what, change_it) in changes.drain(..) {
        change_it(&mut settings);
        let (ranges, worked_out) = change(&terrain, &handle, settings.clone());
        assert_eq!(ranges, Vec::new(), "{what} invalidates nothing");
        assert_eq!(worked_out, 0, "{what} keeps the tiles");
    }
}

/// Any other change empties the tile cache and invalidates every voxel.
#[test]
fn any_other_change_invalidates_everything_and_empties_the_cache() {
    let (terrain, handle) = live(with_idle_items());
    stream(&terrain);
    let mut changes: Vec<Change> = vec![
        ("the base height", |s| s.base_height += 0.5),
        ("the base material", |s| s.base_material = 16),
        ("a followed noise field", |s| {
            s.noise_fields[0].feature_size *= 2.0
        }),
        ("enabling a noise layer", |s| s.stack[1].enabled = true),
        ("disabling a noise layer", |s| s.stack[1].enabled = false),
        ("the noise layers' order", |s| s.stack.swap(0, 2)),
        ("the fill height", |s| s.fill_height -= 1.0),
        ("the rectangle", |s| s.rectangle.to.x += 1),
        ("a soil layer's thickness", |s| {
            s.soil_layers[1].thickness = Setting::Number(7.0)
        }),
        ("a soil layer's material", |s| {
            s.soil_layers[1].material = 15
        }),
        ("enabling a soil layer", |s| s.soil_layers[0].enabled = true),
        ("the soil layers' order", |s| s.soil_layers.swap(1, 2)),
        ("a material rule's material", |s| {
            s.material_rules[0].material = 15
        }),
        ("a material rule's conditions", |s| {
            s.material_rules[1].conditions.pop();
        }),
        ("disabling a material rule", |s| {
            s.material_rules[0].enabled = false
        }),
        ("the material rules' order", |s| s.material_rules.swap(1, 2)),
        ("a cave carver's seed", |s| s.cave_carvers[0].seed += 1),
        ("a cave carver's feature size", |s| {
            s.cave_carvers[1].feature_size *= 2.0
        }),
        ("a cave carver's shape", |s| {
            s.cave_carvers[2].shape = bvw_terrain_core::settings::CaveShape::Fissures {
                width: Setting::Number(1.0),
            }
        }),
        ("disabling a cave carver", |s| {
            s.cave_carvers[0].enabled = false
        }),
        ("enabling a cave carver", |s| {
            s.cave_carvers
                .iter_mut()
                .find(|c| c.key == key(903))
                .unwrap()
                .enabled = true
        }),
        ("the terrain seed", |s| s.seed.0 ^= 1),
    ];
    let mut settings = with_idle_items();
    for (what, change_it) in changes.drain(..) {
        change_it(&mut settings);
        let (ranges, worked_out) = change(&terrain, &handle, settings.clone());
        assert_eq!(
            ranges,
            vec![VoxelRange::EVERYTHING],
            "{what} invalidates everything"
        );
        assert_eq!(worked_out, 16, "{what} empties the cache");
    }
}

/// By the time the terrain gives the invalidation, a chunk gives the new
/// settings' voxels.
#[test]
fn by_the_time_the_range_is_taken_chunks_give_the_new_voxels() {
    let (terrain, handle) = live(plain(4.0, Vec::new(), [-500, -500], [500, 500]));
    let position = IVec3::new(3, 5, 3);
    let mut old = lookup(&terrain, chunk([0, 0, 0], 0));
    assert_eq!(old(position), WorldVoxel::Unset);

    handle
        .set(plain(9.0, Vec::new(), [-500, -500], [500, 500]))
        .unwrap();
    assert_eq!(terrain.take_invalidations(), vec![VoxelRange::EVERYTHING]);
    for level in 0..=3 {
        let mut new = lookup(&terrain, chunk([0, 0, 0], level));
        assert_eq!(
            new(IVec3::new(0, 5, 0)),
            WorldVoxel::Solid(0),
            "level {level}"
        );
    }
    assert_eq!(terrain.take_invalidations(), Vec::new(), "taken once");
}

/// Settings the checker refuses are refused, and the terrain keeps the
/// settings it had, its voxels and its tiles.
#[test]
fn refused_settings_leave_the_terrain_as_it_was() {
    let settings = plain(4.0, Vec::new(), [-500, -500], [500, 500]);
    let (terrain, handle) = live(settings.clone());
    stream(&terrain);
    let mut refused = plain(9.0, Vec::new(), [-500, -500], [500, 500]);
    refused.fill_margin = -1.0;
    assert!(handle.set(refused).is_err());
    assert_eq!(handle.settings(), settings);
    assert_eq!(terrain.take_invalidations(), Vec::new());
    let before = tiles_filled(&terrain);
    stream(&terrain);
    assert_eq!(tiles_filled(&terrain), before);
    let key = chunk([0, 0, 0], 0);
    assert_eq!(
        lookup(&terrain, key)(IVec3::new(3, 5, 3)),
        WorldVoxel::Unset
    );
}
