//! Terrain panel queries
//!
//! This module checks which queries share results and which edits require
//! a new measurement.

use std::num::NonZeroUsize;
use std::sync::atomic::Ordering;
use std::time::Duration;

use bevy::tasks::block_on;
use bvw_terrain_core::settings::{Blend, TerrainSettings};
use bvw_terrain_core::surface::Surface;
use bvw_terrain_core::{
    BuiltInInput, Curve, CurveForm, CurvePoint, Input, Setting, TerrainSeed,
};
use serde_json::Map;

use super::{chunk, key, layer, live, lookup, noise_field, over, plain};
use crate::{LiveColumns, PieceCost, Sampled, TIMED_TILES, Terrain};

/// Returns settings over a rectangle 1,024 a side whose stack's first noise
/// layer follows the field 1, whose roughness follows the field 2; whose
/// second follows the field 3; whose third, disabled, follows the field 4;
/// and whose fourth follows the surface below. The field 5 follows nothing
/// and nothing follows it.
fn pieces() -> TerrainSettings {
    let mut fields: Vec<_> = (1..=5).map(|n| noise_field(n, n as u32)).collect();
    fields[0].roughness = over(key(2), &[(-1.0, 0.3), (1.0, 0.6)]);
    let mut disabled = layer(13, Blend::Add, over(key(4), &[(-1.0, 0.0), (1.0, 9.0)]));
    disabled.enabled = false;
    let below = Setting::from(Curve {
        input: Input::BuiltIn(BuiltInInput::SurfaceBelow),
        form: CurveForm::Points {
            points: [(0.0, 0.0), (50.0, 20.0)]
                .map(|(input, value)| CurvePoint {
                    input,
                    value: value.into(),
                    other_fields: Map::new(),
                })
                .to_vec(),
            repeat: false,
        },
        other_fields: Map::new(),
    });
    let stack = vec![
        layer(11, Blend::Add, over(key(1), &[(-1.0, -30.0), (1.0, 30.0)])),
        layer(12, Blend::Add, over(key(3), &[(-1.0, -10.0), (1.0, 10.0)])),
        disabled,
        layer(14, Blend::Add, below),
    ];
    let mut settings = plain(5.0, stack, [-512, -512], [512, 512]);
    settings.noise_fields = fields;
    settings
}

/// Reads one voxel of each of `n` by `n` chunk columns from the origin, so
/// each has its tile worked out.
fn stream(terrain: &Terrain<u32>, n: i32) {
    for x in 0..n {
        for z in 0..n {
            let key = chunk([x, 0, z], 0);
            lookup(terrain, key)(key.min_voxel());
        }
    }
}

/// Returns the cost of the piece `number`.
fn cost(handle: &LiveColumns<u32>, number: u128) -> PieceCost {
    handle.cost(key(number)).expect("a piece").value
}

/// Returns how many tiles' times the cost of the piece `number` is the mean
/// of, or none if it isn't measured.
fn tiles(handle: &LiveColumns<u32>, number: u128) -> Option<usize> {
    match cost(handle, number) {
        PieceCost::Measured {
            nanos_per_column,
            tiles,
        } => {
            assert!(nanos_per_column > 0.0);
            Some(tiles)
        }
        _ => None,
    }
}

#[test]
fn each_piece_is_measured_as_tiles_are_worked_out_unless_no_column_works_it_out() {
    let (terrain, handle) = live(pieces());
    for number in [1, 2, 3, 11, 12, 14] {
        assert_eq!(cost(&handle, number), PieceCost::NotMeasuredYet, "{number}");
    }
    assert_eq!(
        cost(&handle, 4),
        PieceCost::Unused,
        "only a disabled layer follows it"
    );
    assert_eq!(cost(&handle, 5), PieceCost::Unused, "nothing follows it");
    assert_eq!(cost(&handle, 13), PieceCost::Unused, "it's disabled");
    assert_eq!(handle.cost(key(99)), None);
    stream(&terrain, 3);
    for number in [1, 2, 3, 11, 12, 14] {
        assert_eq!(tiles(&handle, number), Some(9), "{number}");
    }
    assert_eq!(cost(&handle, 4), PieceCost::Unused);
    // At most the last 64 tiles.
    stream(&terrain, 9);
    assert_eq!(tiles(&handle, 11), Some(TIMED_TILES));
}

/// A change of settings, named, with whether each of the pieces 1, 2, 3,
/// 11, 12 and 14 keeps its figure through it.
type Change = (&'static str, fn(&mut TerrainSettings), [bool; 6]);

#[test]
fn a_change_starts_afresh_the_figures_of_the_pieces_it_reaches_and_no_others() {
    let (terrain, handle) = live(pieces());
    stream(&terrain, 2);
    let measured = |handle: &LiveColumns<u32>| {
        [1, 2, 3, 11, 12, 14].map(|number| tiles(handle, number).is_some())
    };
    assert_eq!(measured(&handle), [true; 6]);
    let changes: [Change; 7] = [
        (
            "a name",
            |s| s.noise_fields[1].name = "Renamed".into(),
            [true; 6],
        ),
        // The field 2, the field 1 whose roughness follows it, the layer 11
        // that follows the field 1, and the layer 14 above it, which follows
        // the surface below.
        (
            "a followed field's feature size",
            |s| s.noise_fields[1].feature_size = 280.0,
            [false, false, true, false, true, false],
        ),
        (
            "a layer's own height",
            |s| {
                s.stack[1].kind =
                    layer(12, Blend::Add, over(key(3), &[(-1.0, -12.0), (1.0, 12.0)]))
                        .kind
            },
            [true, true, true, true, false, false],
        ),
        (
            "the base height",
            |s| s.base_height = 6.0,
            [true, true, true, true, true, false],
        ),
        (
            "the layer above's own settings",
            |s| s.stack[3].kind = layer(14, Blend::Add, 1.0.into()).kind,
            [true, true, true, true, true, false],
        ),
        (
            "a disabled layer beneath",
            |s| s.stack[2].kind = layer(13, Blend::Add, 2.0.into()).kind,
            [true; 6],
        ),
        // Every field's effective seed, so every layer that follows one, and
        // the layer above them.
        (
            "the terrain seed",
            |s| s.seed = TerrainSeed(s.seed.0 + 1),
            [false; 6],
        ),
    ];
    for (name, change, kept) in changes {
        let (terrain, handle) = live(pieces());
        stream(&terrain, 2);
        let mut settings = handle.settings();
        change(&mut settings);
        handle.set(settings).expect("accepted");
        assert_eq!(measured(&handle), kept, "{name}");
        drop(terrain);
    }
    // A tile worked out under the old settings adds nothing once they've
    // changed, and the new settings' tiles start the figure.
    let mut settings = handle.settings();
    settings.noise_fields[2].feature_size = 250.0;
    handle.set(settings).expect("accepted");
    assert_eq!(tiles(&handle, 3), None);
    assert_eq!(tiles(&handle, 12), None);
    assert_eq!(tiles(&handle, 11), Some(4));
    stream(&terrain, 1);
    assert_eq!(tiles(&handle, 3), Some(1));
    assert_eq!(tiles(&handle, 11), Some(5));
}

#[test]
fn the_handle_counts_each_change_of_settings_it_takes() {
    let (_terrain, handle) = live(pieces());
    assert_eq!(handle.count(), 0);
    handle.set(pieces()).expect("accepted");
    assert_eq!(handle.count(), 0, "the same settings");
    let mut renamed = pieces();
    renamed.stack[0].name = "Renamed".into();
    handle.set(renamed.clone()).expect("accepted");
    assert_eq!(handle.count(), 1, "a name changes the settings");
    let mut refused = renamed;
    refused.noise_fields[0].octaves = 0;
    assert!(handle.set(refused).is_err());
    assert_eq!(handle.count(), 1, "refused settings aren't taken");
    assert_eq!(handle.cost(key(11)).expect("a layer").count, 1);
}

#[test]
fn an_answer_names_the_count_of_the_settings_it_was_asked_for_under() {
    let (_terrain, handle) = live(pieces());
    let spread = handle.spread(Sampled::NoiseField(key(1))).expect("a field");
    let mut settings = handle.settings();
    settings.noise_fields[0].feature_size = 200.0;
    handle.set(settings).expect("accepted");
    let answer = block_on(spread);
    assert_eq!(answer.count, 0);
    assert_eq!(
        Some(answer.value.clone()),
        Surface::new(&pieces()).spread(&Sampled::NoiseField(key(1)))
    );
    let again = block_on(handle.spread(Sampled::NoiseField(key(1))).expect("a field"));
    assert_eq!(again.count, 1);
    assert_ne!(again.value, answer.value);
}

#[test]
fn spreads_and_pictures_are_the_cores_for_the_settings_held() {
    let (_terrain, handle) = live(pieces());
    let surface = Surface::new(&pieces());
    for sampled in [
        Sampled::NoiseField(key(3)),
        Sampled::SurfaceHeight,
        Sampled::Slope,
        Sampled::SurfaceBelow(key(14)),
    ] {
        let answer = block_on(handle.spread(sampled).expect("an input"));
        assert_eq!(Some(answer.value), surface.spread(&sampled), "{sampled:?}");
    }
    for sampled in [Sampled::NoiseField(key(1)), Sampled::SurfaceAfter(key(12))] {
        let answer = block_on(handle.picture(sampled, [20, 12]).expect("an input"));
        assert_eq!(Some(answer.value), surface.picture(&sampled, [20, 12]));
    }
    assert!(handle.spread(Sampled::NoiseField(key(99))).is_none());
    assert!(
        handle
            .picture(Sampled::SurfaceAfter(key(1)), [2, 2])
            .is_none()
    );
    // A dropped task is cancelled, and the next asks afresh.
    drop(handle.spread(Sampled::SurfaceHeight));
    assert!(
        block_on(handle.spread(Sampled::SurfaceHeight).expect("the surface"))
            .value
            .count
            > 0
    );
}

#[test]
fn a_warps_fold_is_the_cores_and_a_field_without_a_warp_has_none() {
    let mut settings = pieces();
    settings.noise_fields[0].warp_strength = 40.0.into();
    let (_terrain, handle) = live(settings.clone());
    let fold = handle.warp_fold(key(1)).expect("a field");
    assert_eq!(fold.count, 0);
    assert_eq!(fold.value, Surface::new(&settings).warp_fold(key(1)));
    assert!(fold.value.is_some());
    assert_eq!(handle.warp_fold(key(2)).expect("a field").value, None);
    assert_eq!(handle.warp_fold(key(11)), None, "a noise layer has no warp");
}

#[test]
fn the_reference_chunk_time_is_shared_across_handles() {
    let (_terrain, handle) = live(pieces());
    let (_other, other) = live(pieces());
    let first = block_on(handle.reference_chunk_time());
    let second = block_on(other.reference_chunk_time());
    let third = block_on(handle.reference_chunk_time());
    assert_eq!(first.value, second.value);
    assert_eq!(first.value, third.value);
    assert!(first.value > Duration::ZERO);
    assert_eq!(crate::reference_chunk::TIMINGS.load(Ordering::Relaxed), 1);
}

#[test]
fn relative_streaming_cost_is_measured_again_when_voxels_change() {
    let (_terrain, handle) = live(pieces());
    let first = block_on(handle.relative_streaming_cost());
    assert!(
        first.value > 0.0 && first.value.is_finite(),
        "{}",
        first.value
    );
    // The same settings, or a change no voxel reads, reuse the timing.
    assert_eq!(
        block_on(handle.relative_streaming_cost()).value,
        first.value
    );
    let mut settings = handle.settings();
    settings.stack[0].name = "Renamed".into();
    handle.set(settings.clone()).expect("accepted");
    let renamed = block_on(handle.relative_streaming_cost());
    assert_eq!((renamed.count, renamed.value), (1, first.value));
    // A change the voxels read is timed again.
    settings.noise_fields[0].octaves = 6;
    handle.set(settings).expect("accepted");
    let timings = crate::live::game_timings();
    let changed = block_on(handle.relative_streaming_cost());
    assert_eq!(changed.count, 2);
    assert_eq!(crate::live::game_timings(), timings + 1);
}

#[test]
fn the_estimate_adds_up_each_pieces_time_over_the_runs_columns_and_threads() {
    let (_terrain, handle) = live(pieces());
    let threads = |n| NonZeroUsize::new(n).expect("not zero");
    // Nothing is measured yet, so the centre's tile is timed first.
    let one = block_on(handle.estimate(threads(1)));
    assert_eq!(one.count, 0);
    let mut nanos = 0.0;
    for number in [1, 2, 3, 11, 12, 14] {
        assert_eq!(tiles(&handle, number), Some(1), "{number}");
        if let PieceCost::Measured {
            nanos_per_column, ..
        } = cost(&handle, number)
        {
            nanos += nanos_per_column;
        }
    }
    // The run works out the rectangle's 1,024² columns at level 0, a
    // quarter as many at each level up to 10, (4¹¹ − 1)/3 in all, and the
    // column (0, 0) alone at each of levels 11 to 15.
    let (all, level_zero) = crate::live::estimated_columns(&pieces());
    assert_eq!(level_zero, 1024 * 1024);
    assert_eq!(all, (4u64.pow(11) - 1) / 3 + 5);
    let noise = nanos * all as f64 / 1e9;
    let seconds = one.value.as_secs_f64();
    // Beyond the noise, the base top of each level-0 column, which this
    // stack's single soil layer makes cheap.
    let base_top = (seconds - noise) * 1e9 / level_zero as f64;
    assert!(
        (-1e-6..10_000.0).contains(&base_top),
        "{seconds} against {noise}: {base_top} ns a base top"
    );
    // Measured pieces and the base top aren't timed again, and threads
    // divide the time.
    let eight = block_on(handle.estimate(threads(8)));
    assert_eq!(tiles(&handle, 11), Some(1));
    assert!((eight.value.as_secs_f64() - seconds / 8.0).abs() <= 1e-9 * 4.0);
}

#[test]
fn the_estimate_counts_the_columns_the_precompute_works_out() {
    use bvw_terrain_core::precompute::{Input, Options, precompute};

    for (from, to) in [([-40, -20], [30, 12]), ([5, 3], [200, 70])] {
        let mut settings = pieces();
        settings.rectangle.from.x = from[0];
        settings.rectangle.from.z = from[1];
        settings.rectangle.to.x = to[0];
        settings.rectangle.to.z = to[1];
        let input = Input {
            settings: settings.clone(),
            materials: super::materials(),
            painted_maps: Vec::new(),
            region_edge: 32,
        };
        let run = precompute(
            input,
            Options {
                threads: 2,
                on_thread_start: None,
                previous: None,
            },
        )
        .expect("the input is checked")
        .wait();
        let worked_out = run.columns_worked_out();

        assert_eq!(
            crate::live::estimated_columns(&settings),
            (worked_out.iter().sum(), worked_out[0]),
            "{from:?} to {to:?}"
        );
        // Levels 0, 1 and 2 each hold a share of the rectangle.
        assert!(worked_out[0] > worked_out[1] && worked_out[1] > worked_out[2]);
    }
}

/// Each enabled soil layer and material rule has a cost, never below 0, in
/// the settings' order, timed again when the settings the voxels read
/// change and not when a name does.
#[test]
fn each_soil_layer_and_rule_has_a_cost_timed_again_when_they_change() {
    let mut settings = super::stacks::bar_weight_materials();
    settings.soil_layers[1].enabled = false;
    let (_terrain, handle) = live(settings.clone());
    let first = block_on(handle.material_costs());
    let keys: Vec<_> = first.value.iter().map(|(key, _)| *key).collect();
    let expected: Vec<_> = settings
        .soil_layers
        .iter()
        .filter(|layer| layer.enabled)
        .map(|layer| layer.key)
        .chain(settings.material_rules.iter().map(|rule| rule.key))
        .collect();
    assert_eq!(keys, expected);
    assert_eq!(first.count, 0);
    // The same settings, or a renamed rule, reuse the timing.
    let timings = crate::live::material_timings();
    assert_eq!(block_on(handle.material_costs()).value, first.value);
    settings.material_rules[0].name = "Renamed".into();
    handle.set(settings.clone()).expect("accepted");
    let renamed = block_on(handle.material_costs());
    assert_eq!((renamed.count, &renamed.value), (1, &first.value));
    assert_eq!(crate::live::material_timings(), timings);
    // A change to a rule is timed again.
    settings.material_rules[2].enabled = false;
    handle.set(settings).expect("accepted");
    let changed = block_on(handle.material_costs());
    assert_eq!(changed.count, 2);
    assert_eq!(changed.value.len(), first.value.len() - 1);
    assert_eq!(crate::live::material_timings(), timings + 1);
}

/// Each enabled cave carver has a cost, in the settings' order, timed
/// again when the settings the voxels read change and not when a name
/// does.
#[test]
fn each_cave_carver_has_a_cost_timed_again_when_they_change() {
    let mut settings = super::stacks::bar_weight_caves();
    settings.cave_carvers[1].enabled = false;
    let (_terrain, handle) = live(settings.clone());
    let first = block_on(handle.carver_costs());
    let keys: Vec<_> = first.value.iter().map(|(key, _)| *key).collect();
    assert_eq!(
        keys,
        [settings.cave_carvers[0].key, settings.cave_carvers[2].key]
    );
    assert_eq!(first.count, 0);
    let timings = crate::live::carver_timings();
    assert_eq!(block_on(handle.carver_costs()).value, first.value);
    settings.cave_carvers[0].name = "Renamed".into();
    handle.set(settings.clone()).expect("accepted");
    let renamed = block_on(handle.carver_costs());
    assert_eq!((renamed.count, &renamed.value), (1, &first.value));
    assert_eq!(crate::live::carver_timings(), timings);
    settings.cave_carvers[1].enabled = true;
    handle.set(settings).expect("accepted");
    let changed = block_on(handle.carver_costs());
    assert_eq!(changed.count, 2);
    assert_eq!(changed.value.len(), 3);
    assert_eq!(crate::live::carver_timings(), timings + 1);
}

/// A room carver's spread and any carver's warp fold are the core's, for
/// the settings held; a tunnel has no room spread, and a carver without a
/// warp folds 0.
#[test]
fn a_room_carvers_spread_and_a_carvers_warp_fold_are_the_cores() {
    use bvw_terrain_core::caves::{Carver, room_spread};

    let settings = super::stacks::bar_weight_caves();
    let (_terrain, handle) = live(settings.clone());
    let caverns = &settings.cave_carvers[0];
    let spread = block_on(handle.room_spread(caverns.key).expect("rooms"));
    let carver = Carver::new(caverns, settings.seed);
    assert_eq!(
        spread.value,
        room_spread(&carver, [-2048, -2048], [2048, 2048])
    );
    assert!(handle.room_spread(settings.cave_carvers[1].key).is_none());
    assert!(handle.room_spread(key(9999)).is_none());
    let fold = handle.carver_warp_fold(caverns.key).expect("a carver");
    assert_eq!(fold.value, carver.warp_fold());
    assert!(fold.value > 0.0);
    let tunnels = handle
        .carver_warp_fold(settings.cave_carvers[1].key)
        .expect("a carver");
    assert_eq!(tunnels.value, 0.0);
    assert!(handle.carver_warp_fold(key(9999)).is_none());
}

/// A carver's reach over depth is its compiled carver's, enabled or not;
/// one that can't carve anywhere has none, and a key no carver has, no
/// answer.
#[test]
fn a_carvers_reach_over_depth_is_the_cores() {
    use bvw_terrain_core::caves::Carver;
    use bvw_terrain_core::curve::Setting;
    use bvw_terrain_core::settings::CaveShape;

    let mut settings = super::stacks::bar_weight_caves();
    settings.cave_carvers[1].enabled = false;
    if let CaveShape::Rooms { openness, .. } = &mut settings.cave_carvers[0].shape {
        *openness = Setting::Number(0.0);
    }
    let (_terrain, handle) = live(settings.clone());
    for carver in &settings.cave_carvers {
        let reach = handle.carver_depth_reach(carver.key).expect("a carver");
        assert_eq!(reach.count, handle.count());
        assert_eq!(
            reach.value,
            Carver::new(carver, settings.seed)
                .reach()
                .map(|reach| reach.depth)
        );
    }
    assert_eq!(
        handle
            .carver_depth_reach(settings.cave_carvers[0].key)
            .expect("a carver")
            .value,
        None
    );
    let tunnels = handle
        .carver_depth_reach(settings.cave_carvers[1].key)
        .expect("a carver")
        .value
        .expect("a reach");
    assert!(tunnels.most > 0.0);
    assert!(handle.carver_depth_reach(key(9999)).is_none());
}

/// The rules that can match nothing are the core's, for the settings
/// held, at once.
#[test]
fn the_rules_matching_nothing_are_the_cores_for_the_settings_held() {
    let mut settings = super::stacks::bar_weight_materials();
    let (_terrain, handle) = live(settings.clone());
    assert_eq!(
        handle.rules_matching_nothing(),
        crate::Answer {
            count: 0,
            value: Vec::new()
        }
    );
    settings.material_rules[2].conditions =
        super::stacks::material_rule(0, 0, vec![super::stacks::chance(0.0.into())])
            .conditions;
    handle.set(settings.clone()).expect("accepted");
    let answer = handle.rules_matching_nothing();
    assert_eq!(answer.count, 1);
    assert_eq!(
        answer.value,
        vec![crate::NoMatch {
            rule: settings.material_rules[2].key,
            condition: 0,
            reason: crate::NoMatchReason::NoChance,
        }]
    );
    assert_eq!(
        answer.value,
        bvw_terrain_core::materials::matching_nothing(&settings)
    );
}

/// The figures the report of the panel's queries gives, on the bar-weight
/// reference terrain without its erosion step, over the reference world:
///
/// `cargo test --release -p bvw_terrain --features precompute --lib report_ -- --ignored --nocapture`
#[test]
#[ignore = "a report's figures, from a release build"]
fn report_the_bar_weight_terrains_costs() {
    use bevy::platform::time::Instant;
    use bvw_terrain_core::Jet2;
    use bvw_terrain_core::noise::NoiseFields;

    let settings = super::stacks::bar_weight();
    let (terrain, handle) = live(settings.clone());
    for x in -8..8 {
        for z in -8..8 {
            let key = chunk([x, 0, z], 0);
            lookup(&terrain, key)(key.min_voxel());
        }
    }
    let reference = block_on(handle.reference_chunk_time()).value;
    println!(
        "the reference chunk: {:.1} µs",
        reference.as_secs_f64() * 1e6
    );
    let names = settings
        .noise_fields
        .iter()
        .map(|field| (field.key, format!("noise field {}", field.name)))
        .chain(
            settings
                .stack
                .iter()
                .map(|entry| (entry.key, format!("noise layer {}", entry.name))),
        );
    for (key, name) in names {
        match handle.cost(key).expect("a piece").value {
            PieceCost::Measured {
                nanos_per_column,
                tiles,
            } => {
                let chunk = nanos_per_column * 34.0 * 34.0 / 1e9;
                println!(
                    "{name}: {nanos_per_column:.1} ns a column over {tiles} tiles, {:.1} % of the reference chunk over 34 × 34 columns",
                    chunk / reference.as_secs_f64() * 100.0
                );
            }
            other => println!("{name}: {other:?}"),
        }
    }
    let game = block_on(handle.relative_streaming_cost()).value;
    println!("a game pays {game:.2}× the reference chunk");

    // The soil layers' and the rules' costs, on the stack with them.
    let with_materials = super::stacks::bar_weight_materials();
    let (_, materials) = live(with_materials.clone());
    let game = block_on(materials.relative_streaming_cost()).value;
    println!(
        "with its soil layers and material rules, a game pays {game:.2}× the reference chunk"
    );
    let names: std::collections::BTreeMap<_, _> = with_materials
        .soil_layers
        .iter()
        .map(|layer| (layer.key, format!("soil layer {}", layer.name)))
        .chain(
            with_materials
                .material_rules
                .iter()
                .map(|rule| (rule.key, format!("material rule {}", rule.name))),
        )
        .collect();
    for (key, cost) in block_on(materials.material_costs()).value {
        println!(
            "{}: {:.1} µs a chunk, {:.1} % of the reference chunk",
            names[&key],
            cost.as_secs_f64() * 1e6,
            cost.as_secs_f64() / reference.as_secs_f64() * 100.0
        );
    }
    // The cave carvers' costs, on the stack with them.
    let with_caves = super::stacks::bar_weight_caves();
    let (_, caves) = live(with_caves.clone());
    let game = block_on(caves.relative_streaming_cost()).value;
    println!("with its cave carvers too, a game pays {game:.2}× the reference chunk");
    let mut all = std::time::Duration::ZERO;
    for (key, cost) in block_on(caves.carver_costs()).value {
        let name = &with_caves
            .cave_carvers
            .iter()
            .find(|carver| carver.key == key)
            .expect("a carver")
            .name;
        all += cost;
        println!(
            "cave carver {name}: {:.1} µs a chunk, {:.2}× the reference chunk",
            cost.as_secs_f64() * 1e6,
            cost.as_secs_f64() / reference.as_secs_f64()
        );
    }
    println!(
        "the cave carvers together: {:.2}× the reference chunk",
        all.as_secs_f64() / reference.as_secs_f64()
    );
    let eight = NonZeroUsize::new(8).expect("not zero");
    let estimate = block_on(handle.estimate(eight)).value;
    println!(
        "the estimate over 4,096 a side on 8 threads: {:.2} s",
        estimate.as_secs_f64()
    );

    let continents = settings.noise_fields[0].key;
    let fold = handle
        .warp_fold(continents)
        .expect("a field")
        .value
        .expect("warped");
    let fields = NoiseFields::new(&settings);
    let strength = 300.0;
    let mut largest: f64 = 0.0;
    for index in 0..200_000u64 {
        let pick = bvw_terrain_core::hash(0xf01d, index);
        let column = [
            (pick % 4096) as i32 - 2048,
            ((pick >> 32) % 4096) as i32 - 2048,
        ];
        let moved = fields
            .column::<Jet2>(column)
            .warp(continents)
            .expect("a field");
        for displacement in moved {
            let [x, z] = displacement.gradient;
            // A constant strength: ∇(s·w) = s·∇w.
            let norm = (x * x + z * z).sqrt();
            if norm > largest {
                largest = norm;
            }
        }
    }
    println!(
        "the continents' warp fold: {fold:.4}, against {largest:.4} found over 200,000 columns (strength {strength})"
    );

    // What the timing costs a tile: tiles worked out with and without it, in
    // turn, and Bevy's `Instant` read alone.
    let surface = Surface::new(&settings);
    let pieces = surface.worked_out().len();
    let firsts: Vec<[i32; 2]> = (0..64)
        .map(|i| [(i % 8) * 32 - 128, (i / 8) * 32 - 128])
        .collect();
    let (mut plain, mut timed) = (Duration::MAX, Duration::MAX);
    for _ in 0..5 {
        let start = Instant::now();
        for first in &firsts {
            let mut tile = surface.empty_tile(0, *first);
            surface.work_out_tile(&mut tile);
            std::hint::black_box(&tile);
        }
        plain = plain.min(start.elapsed());
        let start = Instant::now();
        for first in &firsts {
            let mut tile = surface.empty_tile(0, *first);
            std::hint::black_box(super::super::live::work_out_timed(&surface, &mut tile));
        }
        timed = timed.min(start.elapsed());
    }
    let start = Instant::now();
    for _ in 0..1_000_000 {
        std::hint::black_box(Instant::now());
    }
    let reading = start.elapsed().as_secs_f64() / 1e6;
    let tile = plain.as_secs_f64() / 64.0;
    println!(
        "a tile: {:.1} µs untimed, {:.1} µs timed ({:+.2} %); {} readings of Instant at {:.1} ns each are {:.3} % of it",
        tile * 1e6,
        timed.as_secs_f64() / 64.0 * 1e6,
        (timed.as_secs_f64() / plain.as_secs_f64() - 1.0) * 100.0,
        pieces + 1,
        reading * 1e9,
        (pieces + 1) as f64 * reading / tile * 100.0
    );
}

/// The estimate before any run against the run itself, on the bar-weight
/// reference terrain without its erosion step, each the best of 3, the run
/// at a region edge of 128: over the reference world on 8 threads, then
/// over a quarter of it a side on 1 thread, where no thread waits for
/// another:
///
/// `cargo test --release -p bvw_terrain --features precompute --lib report_ -- --ignored --nocapture`
#[test]
#[ignore = "a report's figures, from a release build"]
fn report_the_estimate_against_the_run() {
    let settings = super::stacks::bar_weight();
    estimate_against_run("the reference world", settings.clone(), 8);
    let mut quarter = settings;
    quarter.rectangle.from.x = 0;
    quarter.rectangle.from.z = 0;
    quarter.rectangle.to.x = 1024;
    quarter.rectangle.to.z = 1024;
    estimate_against_run("1,024² of it", quarter, 1);
}

/// Prints the estimate and the run's time for `settings` on `threads`
/// threads, each the best of 3.
fn estimate_against_run(name: &str, settings: TerrainSettings, threads: usize) {
    use bvw_terrain_core::precompute::{Input, Options, precompute};

    let count = NonZeroUsize::new(threads).expect("not zero");
    let best = |times: Vec<Duration>| times.into_iter().min().expect("three");
    let estimate = best(
        (0..3)
            .map(|_| {
                let (_terrain, handle) = live(settings.clone());
                block_on(handle.estimate(count)).value
            })
            .collect(),
    );
    let run = best(
        (0..3)
            .map(|_| {
                let input = Input {
                    settings: settings.clone(),
                    materials: super::materials(),
                    painted_maps: Vec::new(),
                    region_edge: 128,
                };
                let options = Options {
                    threads,
                    on_thread_start: None,
                    previous: None,
                };
                let started = std::time::Instant::now();
                precompute(input, options).expect("checked").wait();
                started.elapsed()
            })
            .collect(),
    );
    let (all, level_zero) = crate::live::estimated_columns(&settings);
    println!(
        "the bar-weight terrain, {name}, on {threads} threads, best of 3: estimate \
         {:.2} s, run {:.2} s, over {all} columns, {level_zero} at level 0",
        estimate.as_secs_f64(),
        run.as_secs_f64()
    );
}

#[test]
fn a_picture_on_a_grid_samples_the_named_columns_even_on_an_unaligned_rectangle() {
    let mut settings = pieces();
    settings.rectangle.from.x = -13;
    settings.rectangle.from.z = -5;
    let (_terrain, handle) = live(settings.clone());
    let sampled = Sampled::SurfaceAfter(key(12));
    let task = handle
        .picture_on_grid(sampled, [-12, -4], 8, [3, 2])
        .unwrap();
    let surface = Surface::new(&settings);
    let expected = [[-12, -4], [-4, -4], [4, -4], [-12, 4], [-4, 4], [4, 4]]
        .map(|column| surface.sample(&sampled, column).unwrap());
    settings.base_height += 10.;
    handle.set(settings).unwrap();
    let result = block_on(task);
    assert_eq!(result.count, 0);
    assert_eq!(result.value.size, [3, 2]);
    assert_eq!(result.value.values, expected);
}

#[test]
fn a_grid_picture_uses_valid_edge_columns_for_partial_cells() {
    let mut settings = pieces();
    settings.rectangle.from.x = -11;
    settings.rectangle.from.z = -3;
    settings.rectangle.to.z = -2;
    let (_terrain, handle) = live(settings.clone());
    let sampled = Sampled::SurfaceAfter(key(12));
    let answer = block_on(
        handle
            .picture_on_grid(sampled, [-12, -4], 8, [2, 1])
            .unwrap(),
    );
    let surface = Surface::new(&settings);
    let expected =
        [[-11, -3], [-4, -3]].map(|column| surface.sample(&sampled, column).unwrap());
    assert_eq!(answer.value.values, expected);
}

/// Prints paired estimates in the order used by the precompute benchmark.
///
/// Each estimate uses a fresh handle. The first sample of the rivers and
/// lakes pass is shared across the process.
#[test]
#[ignore = "run alongside the release precompute benchmark"]
fn report_the_reference_precompute_estimates() {
    use bvw_terrain_core::{AlgorithmVersion, precompute::Options};

    use super::stacks::{reference_materials, reference_parts};

    let threads =
        NonZeroUsize::new(Options::default().threads).expect("at least one thread");
    let materials = reference_materials();
    let terrains = reference_parts().map(|(name, bytes)| {
        let settings =
            TerrainSettings::parse(bytes, AlgorithmVersion(0), Some(&materials))
                .unwrap_or_else(|problems| panic!("{name}: {problems:?}"));
        (name, settings)
    });

    if threads.get() != 16 {
        println!(
            "Provisional estimates on {threads} threads. The reference comparison requires 16 available hardware threads."
        );
    }
    for round in 1..=5 {
        for (name, settings) in &terrains {
            let (_terrain, handle) =
                Terrain::live(settings.clone(), materials.clone(), |material| {
                    Some(material.id())
                })
                .unwrap_or_else(|problems| panic!("{name}: {problems:?}"));
            let estimate = block_on(handle.estimate(threads)).value;
            println!("{name}, estimate {round}/5 ({threads} threads): {estimate:.3?}");
        }
    }
}
