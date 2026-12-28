//! The voxels' materials: soil layers and material rules at every level
//! and beyond the rectangle, material IDs mapped to the game's indexes, and
//! the refusals

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use bevy::math::IVec3;
use bevy_voxel_world::prelude::WorldVoxel;
use bvw_terrain_core::caves::Caves;
use bvw_terrain_core::materials::{Materials, topmost};
use bvw_terrain_core::settings::{Fill, StackEntryKind};
use bvw_terrain_core::surface::Surface;
use bvw_terrain_core::{AlgorithmVersion, Setting, TerrainSettings};

use super::stacks::{
    DIRT, GRANITE, GRASS, GRAVEL, MOSS, SAND, SNOW, STONE, material_rule, soil_layer,
};
use super::{Level0, cells, chunk, fixture, live, lookup, materials, near, plain};
use crate::{Terrain, TerrainRefusal};

/// The fixture's settings name these materials: stone, the base; water;
/// and the soil layers' and material rules' grass, dirt, sand, snow,
/// gravel, moss and granite.
const NAMED: usize = 9;

/// The binding runs once for each material the settings name when they
/// land, and never as chunks stream.
#[test]
fn the_binding_runs_only_when_settings_land() {
    let calls = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&calls);
    let (terrain, handle) = Terrain::live(fixture(), materials(), move |material| {
        counted.fetch_add(1, Ordering::Relaxed);
        Some(u8::try_from(material.id()).unwrap() + 100)
    })
    .unwrap();
    super::hand_unpainted(&handle, &fixture());
    assert_eq!(calls.load(Ordering::Relaxed), NAMED);

    // Each material is its ID's index: stone, of ID 0, is index 100.
    let mut seen = std::collections::BTreeSet::new();
    for x in -8..8 {
        for y in -4..4 {
            for z in -8..8 {
                let key = chunk([x, y, z], 0);
                let mut voxels = lookup(&terrain, key);
                for step in (0..32).step_by(7) {
                    if let WorldVoxel::Solid(index) =
                        voxels(key.min_voxel() + IVec3::splat(step))
                    {
                        seen.insert(index);
                    }
                }
            }
        }
    }
    assert!(seen.contains(&100), "{seen:?}");
    assert!(seen.len() > 1, "{seen:?}");
    assert_eq!(
        calls.load(Ordering::Relaxed),
        NAMED,
        "streaming binds nothing"
    );

    let mut settings = fixture();
    settings.base_height += 1.0;
    handle.set(settings).unwrap();
    assert_eq!(calls.load(Ordering::Relaxed), 2 * NAMED);
}

/// The settings name the material table's grass, ID 10, which a binding of
/// stone and water alone leaves unbound: the terrain is refused, naming
/// grass and every other material left unbound. A
/// material the settings don't name may stay unbound.
#[test]
fn a_binding_that_leaves_a_named_material_unbound_is_refused() {
    let stone_and_water = |material: &crate::MaterialEntry| match material.id() {
        0 | 20 => Some(1u8),
        _ => None,
    };
    let refusals = Terrain::live(fixture(), materials(), stone_and_water)
        .err()
        .expect("grass is unbound");
    // Grass has the lowest ID of those left unbound, so it comes first.
    assert_eq!(
        refusals[0],
        TerrainRefusal::UnboundMaterial {
            id: 10,
            name: "grass".into(),
        }
    );
    assert_eq!(
        refusals[0].to_string(),
        "The binding leaves material \"grass\", ID 10, unbound"
    );
    assert_eq!(refusals.len(), NAMED - 2);

    let only_named = plain(4.0, Vec::new(), [0, 0], [64, 64]);
    assert!(Terrain::live(only_named, materials(), stone_and_water).is_ok());
}

/// Settings the checker refuses against the table, and settings of a
/// version this release doesn't make, are refused, with every reason.
#[test]
fn settings_the_checker_refuses_or_of_another_version_are_refused() {
    let bind = |material: &crate::MaterialEntry| Some(material.id());

    let mut settings = fixture();
    let StackEntryKind::NoiseLayer(layer) = &mut settings.stack[0].kind else {
        panic!("the fixture's first entry is a noise layer");
    };
    layer.opacity = Setting::Number(1.4);
    settings.base_material = 99;
    let refusals = Terrain::live(settings, materials(), bind).err().unwrap();
    assert_eq!(refusals.len(), 2, "{refusals:?}");
    assert!(
        refusals
            .iter()
            .all(|refusal| matches!(refusal, TerrainRefusal::Problem(_)))
    );
    let sentences: Vec<_> = refusals.iter().map(ToString::to_string).collect();
    assert!(
        sentences
            .iter()
            .any(|sentence| sentence.contains("opacity 1.4 is outside 0..1")),
        "{sentences:?}"
    );

    let mut settings = fixture();
    settings.algorithm_version = AlgorithmVersion(1);
    let refusals = Terrain::live(settings, materials(), bind).err().unwrap();
    assert_eq!(
        refusals,
        vec![TerrainRefusal::AlgorithmVersion(AlgorithmVersion(1))]
    );
    assert_eq!(
        refusals[0].to_string(),
        "The settings name algorithm version 1, which this release doesn't make"
    );
}

/// A binding that leaves a soil layer's material, or a material rule's,
/// unbound is refused, naming it.
#[test]
fn a_binding_that_leaves_a_soil_layers_or_a_rules_material_unbound_is_refused() {
    let mut settings = plain(4.0, Vec::new(), [0, 0], [64, 64]);
    settings.soil_layers = vec![soil_layer(1, SNOW, 2.0.into())];
    let all_but = |unbound: u32| {
        move |material: &crate::MaterialEntry| {
            (material.id() != unbound).then_some(material.id())
        }
    };
    let refusals = Terrain::live(settings.clone(), materials(), all_but(SNOW))
        .err()
        .expect("snow is unbound");
    assert_eq!(
        refusals,
        vec![TerrainRefusal::UnboundMaterial {
            id: SNOW,
            name: "snow".into(),
        }]
    );
    settings.material_rules = vec![material_rule(2, GRAVEL, Vec::new())];
    let refusals = Terrain::live(settings.clone(), materials(), all_but(GRAVEL))
        .err()
        .expect("gravel is unbound");
    assert_eq!(
        refusals,
        vec![TerrainRefusal::UnboundMaterial {
            id: GRAVEL,
            name: "gravel".into(),
        }]
    );
    // A disabled one's material is bound all the same, as the checker
    // checks it.
    settings.material_rules[0].enabled = false;
    assert!(Terrain::live(settings, materials(), all_but(GRAVEL)).is_err());
}

/// Returns two terrains with a boundary crossing the chunks under test.
///
/// The shared fixture uses cave moss and mouth stone. The reference
/// terrain combines gravel floors, stone ceilings and deep caverns.
fn sets() -> [(&'static str, TerrainSettings); 2] {
    let mut bar_weight = super::stacks::bar_weight_cave_rules();
    bar_weight.cave_carvers.push(super::stacks::deep_caverns());
    let edged = |mut settings: TerrainSettings| {
        settings.rectangle.to.x = 100;
        settings.fill = Fill::Floor;
        settings.water.enabled = false;
        settings
    };
    [
        ("the fixture", edged(fixture())),
        ("the bar-weight stack", edged(bar_weight)),
    ]
}

/// Returns the keys of level-0 chunks across the surface around the chunk
/// column at `column`, from two below the surface at its first column to
/// one above.
fn across_the_surface(
    surface: &Surface,
    column: [i32; 2],
    level: u8,
) -> Vec<bevy_voxel_world::prelude::ChunkKey> {
    let span = 32 << level;
    let first = column.map(|along| along.div_euclid(span) * span);
    let height = match surface.column(first) {
        Some(values) => values.kept.surface(),
        None => surface.fill_column().surface(),
    };
    let y = (height.floor() as i32).div_euclid(span);
    (y - 2..=y + 1)
        .map(|y| chunk([first[0] / 32, y << level, first[1] / 32], level))
        .collect()
}

/// Every level-0 voxel's material is the one `bvw_terrain_core` gives the
/// voxel alone, its depth below a cave and height above a cave scanned from
/// it alone, within the rectangle and beyond it, and the solid voxels are
/// those of the same settings without soil layers or rules.
#[test]
fn each_voxel_has_the_material_its_soil_layers_and_rules_give_it() {
    for (name, settings) in sets() {
        let surface = Surface::new(&settings);
        let materials_of = Materials::new(&settings);
        let caves = Caves::new(&settings);
        let mut near_caves = 0;
        let mut bare = settings.clone();
        bare.soil_layers.clear();
        bare.material_rules.clear();
        let (terrain, _) = live(settings.clone());
        let (bare, _) = live(bare);
        let mut seen = std::collections::BTreeSet::new();
        for column in [[0, 0], [-700, 300], [64, -128], [96, 900]] {
            for key in across_the_surface(&surface, column, 0) {
                let mut voxels = lookup(&terrain, key);
                let mut bare_voxels = lookup(&bare, key);
                for position in cells(key) {
                    let voxel = voxels(position);
                    let solid =
                        |voxel: WorldVoxel<u32>| matches!(voxel, WorldVoxel::Solid(_));
                    assert_eq!(
                        solid(voxel),
                        solid(bare_voxels(position)),
                        "{name}: {position}"
                    );
                    let WorldVoxel::Solid(id) = voxel else {
                        continue;
                    };
                    let at = [position.x, position.z];
                    let column = match surface.column(at) {
                        Some(values) => {
                            let fields: Vec<f64> = values
                                .kept_fields
                                .iter()
                                .map(|steps| {
                                    bvw_terrain_core::column::fixed::value(
                                        *steps,
                                        bvw_terrain_core::column::fixed::FIELD,
                                    )
                                })
                                .collect();
                            materials_of.column(&values.kept, &fields)
                        }
                        None => crate::terrain::fill_materials(
                            &materials_of,
                            &surface.fill_column(),
                        ),
                    };
                    let position = position.to_array();
                    let near = near::alone(
                        &materials_of,
                        &caves,
                        &surface,
                        column.view(),
                        position,
                    );
                    if near != bvw_terrain_core::materials::NearCaves::NONE {
                        near_caves += 1;
                    }
                    let choice = materials_of.choice(column.view(), position, near);
                    assert_eq!(
                        id,
                        materials_of.choices()[choice as usize],
                        "{name}: {position:?}"
                    );
                    seen.insert(id);
                }
            }
        }
        assert!(seen.len() >= 3, "{name}: {seen:?}");
        assert!(near_caves > 0, "{name}: no voxel near a cave");
    }
}

/// At levels 1 to 5, each cell of a chunk the surface crosses is solid,
/// carved or above the surface exactly where level 0 is at its minimum
/// corner, and a solid one has the material level 0 gives its topmost
/// voxel, carved or not, with its depth below a cave and height above a
/// cave scanned from it at level 0's voxels: over the sets, the bar-weight
/// stack with its gravel on cave floors, its three cave carvers, and the
/// full reference terrain's "deep caverns" and stone over caves.
#[test]
fn a_coarse_cell_has_the_material_of_its_topmost_voxel() {
    for (name, settings) in sets() {
        let surface = Surface::new(&settings);
        let materials_of = Materials::new(&settings);
        let caves = Caves::new(&settings);
        let (terrain, _) = live(settings);
        let mut level_0 = Level0::new(&terrain);
        let (mut solid, mut open, mut lifted, mut carved, mut under) = (0, 0, 0, 0, 0);
        for level in 1..=5u8 {
            for column in [[0, 0], [-700, 300], [96, 900]] {
                for key in across_the_surface(&surface, column, level) {
                    let mut voxels = lookup(&terrain, key);
                    for position in cells(key) {
                        let voxel = voxels(position);
                        let corner = level_0.voxel(position);
                        assert_eq!(
                            std::mem::discriminant(&voxel),
                            std::mem::discriminant(&corner),
                            "{name}: the cell at {position}, level {level}"
                        );
                        let id = match voxel {
                            WorldVoxel::Solid(id) => id,
                            WorldVoxel::Air => {
                                carved += 1;
                                continue;
                            }
                            WorldVoxel::Unset => {
                                open += 1;
                                continue;
                            }
                        };
                        solid += 1;
                        let at = [position.x, position.z];
                        let height = match surface.column(at) {
                            Some(values) => values.kept.surface(),
                            None => surface.fill_column().surface(),
                        };
                        let top = topmost(height, level, position.y).expect("solid");
                        if top != position.y {
                            lifted += 1;
                        }
                        let picked = IVec3::new(position.x, top, position.z);
                        match level_0.voxel(picked) {
                            WorldVoxel::Air => {
                                // The topmost voxel is carved: the material
                                // is still the one it would have.
                                under += 1;
                                let column =
                                    column_materials(&surface, &materials_of, at);
                                let near = near::alone(
                                    &materials_of,
                                    &caves,
                                    &surface,
                                    column.view(),
                                    picked.to_array(),
                                );
                                let choice = materials_of.choice(
                                    column.view(),
                                    picked.to_array(),
                                    near,
                                );
                                assert_eq!(
                                    id,
                                    materials_of.choices()[choice as usize],
                                    "{name}: the cell at {position}, level {level}"
                                );
                            }
                            top_voxel => assert_eq!(
                                voxel, top_voxel,
                                "{name}: the cell at {position}, level {level}"
                            ),
                        }
                    }
                }
            }
        }
        assert!(
            solid > 0 && open > 0 && lifted > 0,
            "{name}: {solid} {open} {lifted}"
        );
        if name == "the bar-weight stack" {
            assert!(carved > 0 && under > 0, "{name}: {carved} {under}");
        }
    }
}

/// Returns the materials of the column `at` of `surface`, the fill
/// column's beyond the rectangle.
fn column_materials(
    surface: &Surface,
    materials: &Materials,
    at: [i32; 2],
) -> bvw_terrain_core::materials::ColumnMaterials {
    match surface.column(at) {
        Some(values) => {
            let fields: Vec<f64> = values
                .kept_fields
                .iter()
                .map(|steps| {
                    bvw_terrain_core::column::fixed::value(
                        *steps,
                        bvw_terrain_core::column::fixed::FIELD,
                    )
                })
                .collect();
            materials.column(&values.kept, &fields)
        }
        None => crate::terrain::fill_materials(materials, &surface.fill_column()),
    }
}

/// The soil layers show at every level: a cell under the surface of a
/// flat terrain with a soil layer 1 voxel thick is that soil layer's at
/// every level, its topmost voxel lying in it.
#[test]
fn a_thin_soil_layer_shows_at_every_level() {
    let mut settings = plain(20.25, Vec::new(), [-10_000, -10_000], [10_000, 10_000]);
    settings.soil_layers = vec![soil_layer(1, GRASS, 1.0.into())];
    settings.material_rules = vec![material_rule(
        2,
        SAND,
        vec![super::stacks::range_over(
            bvw_terrain_core::BuiltInInput::Height,
            None,
            Some(4.0.into()),
        )],
    )];
    let (terrain, _) = live(settings);
    for level in 0..=5u8 {
        let mut voxels = lookup(&terrain, chunk([0, 0, 0], level));
        let step = 1 << level;
        // The cell holding y = 19, the topmost voxel below 20.25.
        let top = (19 >> level) << level;
        assert_eq!(
            voxels(IVec3::new(0, top, 0)),
            WorldVoxel::Solid(GRASS),
            "level {level}"
        );
        if top >= step {
            assert_ne!(
                voxels(IVec3::new(0, top - step, 0)),
                WorldVoxel::Solid(GRASS)
            );
        }
        // The cell at y = 0 shows sand at fine levels, where its topmost
        // voxel lies below 4.
        let bottom = voxels(IVec3::ZERO);
        let expected = match step <= 4 {
            true => SAND,
            false if top == 0 => GRASS,
            false => STONE,
        };
        assert_eq!(bottom, WorldVoxel::Solid(expected), "level {level}");
    }
    let _ = (DIRT, GRANITE, MOSS);
}
