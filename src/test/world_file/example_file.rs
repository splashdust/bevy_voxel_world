//! The world file of the `world_file` example
//!
//! This module builds the content of `assets/world_files/island`, the world
//! file the `world_file` example reads, and holds the `#[ignore]` test that
//! writes it. The file holds an island with a small house on it, a spawn
//! marker in front of the door, and a title in a namespaced field. Run
//! `cargo test --lib --features world_file -- --ignored write_the_example_world_file`
//! to write it again after the format grows.
//!
//! The island fills a cylinder around the vertical axis. Outside the cylinder,
//! and below the regions it spans, the file is unauthored, so the terrain of
//! the example shows there. Regions are 64 voxels wide, so the island spans
//! four regions across, and the file ships fill hints and coarse copies at
//! three levels, as a shipped file does.

use std::path::PathBuf;

use bevy::asset::uuid::Uuid;
use bevy::math::{DQuat, DVec3, IVec3};
use serde_json::Value;

use crate::world_file::format::builder::{
    self, marker_json, CoarseVoxelsContent, FillHintsContent, MarkersContent,
    MarkersParts, VoxelsContent, WorldFileContent,
};
use crate::world_file::format::markers::{MarkerLocation, MarkerRecord};
use crate::world_file::format::paletted::PaletteEntry;
use crate::world_file::format::Compression;

// The material IDs of the file. The example binds them by name, to material
// indices of its own that differ from these.
const GRASS: u32 = 1;
const DIRT: u32 = 2;
const STONE: u32 = 3;
const GRAVEL: u32 = 4;
const COBBLESTONE: u32 = 5;
const PLANKS: u32 = 6;
const TIMBER: u32 = 7;
const ROOF: u32 = 8;

/// The radius of the authored cylinder, in voxels. It stays inside the
/// regions from -2 to 1 on x and z.
const RADIUS: f64 = 124.0;

/// The height of the plateau the house stands on: its top voxels are at
/// `PLATEAU - 1`.
const PLATEAU: i32 = 28;

/// Builds the content of the world file of the example.
fn island() -> WorldFileContent {
    let regions = (-2..=1)
        .flat_map(|x| {
            (-2..=1).flat_map(move |z| [IVec3::new(x, -1, z), IVec3::new(x, 0, z)])
        })
        .collect();
    WorldFileContent {
        region_edge: 64,
        fields: vec![("example:title", Value::from("Gull Island"))],
        materials: Some(vec![
            (GRASS, "grass"),
            (DIRT, "dirt"),
            (STONE, "stone"),
            (GRAVEL, "gravel"),
            (COBBLESTONE, "cobblestone"),
            (PLANKS, "planks"),
            (TIMBER, "timber"),
            (ROOF, "roof"),
        ]),
        voxels: Some(VoxelsContent {
            compression: Compression::Deflate,
            regions,
            voxel: Box::new(island_voxel),
        }),
        fill_hints: Some(FillHintsContent {
            compression: Compression::Deflate,
            regions: None,
        }),
        coarse_voxels: Some(CoarseVoxelsContent {
            compression: Compression::Deflate,
            levels: vec![1, 2, 3],
        }),
        markers: vec![MarkersContent {
            grid: None,
            parts: MarkersParts::Unkeyed(vec![marker_json(&spawn_point())]),
        }],
        ..Default::default()
    }
}

/// Returns the spawn point, on the plateau in front of the door, facing the
/// house along -z.
fn spawn_point() -> MarkerRecord {
    let id = Uuid::parse_str("3f2b8c1e-5d4a-4e6b-9c7d-8a1f2e3b4c5d").unwrap();
    let point = MarkerLocation::Point(DVec3::new(0.5, PLATEAU as f64, 16.5));
    let mut spawn = MarkerRecord::new(id, "spawn", point).unwrap();
    spawn.set_rotation(Some(DQuat::IDENTITY)).unwrap();
    spawn
}

/// Returns the voxel of the island at `position`.
fn island_voxel(position: IVec3) -> PaletteEntry {
    let IVec3 { x, y, z } = position;
    let r = ((x as f64 + 0.5).powi(2) + (z as f64 + 0.5).powi(2)).sqrt();
    if r >= RADIUS {
        return PaletteEntry::Unset;
    }
    if let Some(house) = house_voxel(position) {
        return house;
    }
    let top = ground_height(r);
    if y >= top {
        return PaletteEntry::Air;
    }
    let depth = top - 1 - y;
    let material = if r >= 78.0 {
        if depth < 3 {
            GRAVEL
        } else {
            STONE
        }
    } else if depth == 0 {
        GRASS
    } else if depth < 4 {
        DIRT
    } else {
        STONE
    };
    PaletteEntry::Material(material)
}

/// Returns the height of the ground at distance `r` from the axis of the
/// island: a flat plateau, a slope down to a gravel beach, and a dry moat
/// that the terrain outside the cylinder walls in.
fn ground_height(r: f64) -> i32 {
    let height = if r < 40.0 {
        PLATEAU as f64
    } else if r < 80.0 {
        PLATEAU as f64 - (r - 40.0) * 0.6
    } else if r < 100.0 {
        4.0 - (r - 80.0) * 0.4
    } else {
        -4.0
    };
    height.floor() as i32
}

/// Returns the voxel of the house at `position`, or `None` outside it.
///
/// The house is 13 voxels wide on x and 11 deep on z, with cobblestone
/// walls, timber corners, a plank floor and a gabled roof. Its door faces
/// +z, towards the spawn point.
fn house_voxel(position: IVec3) -> Option<PaletteEntry> {
    let IVec3 { x, y, z } = position;
    let (ax, az) = (x.abs(), z.abs());
    let floor = PLATEAU - 1;
    if ax > 7 || az > 6 || y < floor || y > floor + 14 {
        return None;
    }
    let wall = ax == 6 || az == 5;
    let inside = ax <= 6 && az <= 5;
    let material = match y - floor {
        0 if inside => PLANKS,
        0 => return None,
        1..=5 if inside && wall => {
            let height = y - floor;
            let door = z == 5 && (-1..=0).contains(&x) && height <= 3;
            let side_window = ax == 6 && az <= 1 && (3..=4).contains(&height);
            let back_window =
                z == -5 && (2..=3).contains(&ax) && (3..=4).contains(&height);
            if door || side_window || back_window {
                return Some(PaletteEntry::Air);
            } else if ax == 6 && az == 5 {
                TIMBER
            } else {
                COBBLESTONE
            }
        }
        // The roof rises one voxel inwards each layer, from the eaves at
        // x = ±7 to the ridge at x = 0, and the gables fill the ends.
        layer @ 6..=13 => {
            let slope = 7 - (layer - 6);
            if ax == slope {
                ROOF
            } else if ax < slope && az == 5 {
                COBBLESTONE
            } else {
                return Some(PaletteEntry::Air);
            }
        }
        _ => return Some(PaletteEntry::Air),
    };
    Some(PaletteEntry::Material(material))
}

/// Writes the world file of the example into `assets/world_files/island`,
/// replacing the one there by rules 1 and 2 for editors, then collects every
/// object the new manifest doesn't name, with no grace period.
#[test]
#[ignore]
fn write_the_example_world_file() {
    use std::time::Duration;

    use crate::world_file::format::directory::WorldFileDirectory;

    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets/world_files/island");
    let files = builder::build(&island());
    builder::write_directory(&files, &dir).unwrap();

    let directory = WorldFileDirectory::new(&dir);
    let stored = directory.list().unwrap();
    let unnamed = stored
        .iter()
        .filter(|stored| !files.contains_key(&stored.path))
        .map(|stored| stored.path.as_str());
    let collected = directory.collect(unnamed, Duration::ZERO);
    assert!(collected.failed.is_empty(), "{:?}", collected.failed);
    assert!(collected.kept.is_empty(), "{:?}", collected.kept);
    let total: usize = files.values().map(Vec::len).sum();
    println!(
        "island: {} files, {total} bytes, identity {}; collected {} files, {} bytes",
        files.len(),
        builder::identity(&files),
        collected.deleted,
        collected.bytes
    );
}
