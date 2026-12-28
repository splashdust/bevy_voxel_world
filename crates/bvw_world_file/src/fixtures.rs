//! The committed fixtures, and the content each was written from
//!
//! This module defines each fixture under the `fixtures/` of the crate as the
//! [`WorldFileContent`] it was written from, with its identity pinned. The
//! fixtures are never rewritten, so a definition here changes only when a
//! fixture is added, and a fixture keeps the `writer` it was written with.
//! [`builder::build`](super::builder::build) builds each content again with
//! other bytes than those of the fixture, and the same content.

use std::path::PathBuf;

use glam::{DVec3, IVec2, IVec3, UVec2};
use serde_json::{Value, json};
use uuid::Uuid;

use super::builder::{
    CoarseVoxelsContent, DerivedContent, FillHintsContent, MarkersContent, MarkersParts,
    OwnedContent, OwnedParts, VoxelsContent, WorldFileContent, WrittenFiles, marker_json,
};
use super::markers::{MarkerLocation, MarkerRecord, VoxelRange};
use super::materials::RetiredMaterial;
use super::painted_maps::{self, CueCells, ValueCells};
use super::paletted::PaletteEntry;
use super::part_index::{ColumnsKey, RegionKey};
use super::precomputed_terrain::column_planes::{BuiltInPlane, ColumnPlanes, PlaneName};
use super::precomputed_terrain::hint_bounds::{BoundsPlane, HintBounds, HintBoundsLevel};
use super::precomputed_terrain::{self as precomputed, CueReading, Plane};
use super::{Compression, TERRAIN_KIND, encode};

/// The `writer` of every committed fixture, which they keep.
const FIXTURE_WRITER: Option<&str> = Some("bvw 0.19.3");

/// The material ID of stone in the fixtures.
pub const STONE: u32 = 0;
/// The material ID of brass in the fixtures, which needs a two-byte varint.
pub const BRASS: u32 = 300;
/// The material ID of the lamp of the `materials` fixture, which suggests
/// light.
pub const LAMP: u32 = 7;

/// The `writer` of the fixtures the builder wrote, which they keep: its own
/// name and version when they were written.
const BUILDER_WRITER: Option<&str> = Some("bvw_world_file 0.1.0");

/// A committed fixture.
pub struct Fixture {
    pub name: &'static str,
    pub content: fn() -> WorldFileContent,
    /// The identity of the fixture, which pins every byte of it.
    pub identity: &'static str,
}

/// Every committed fixture.
pub const FIXTURES: [Fixture; 18] = [
    Fixture {
        name: "format-1",
        content: format_1,
        identity: "f8f2b011d585b61f1954a45f3a4c5f4477374205a290f0def5c9e6567114fd5b",
    },
    Fixture {
        name: "paletted-none",
        content: || paletted(Compression::None),
        identity: "acb6c829bf1043ddc98589e91656104d1289c96cdeec3411f8ef34eddc285225",
    },
    Fixture {
        name: "paletted-deflate",
        content: || paletted(Compression::Deflate),
        identity: "6c6d24848fa7c3c64cafc1b1db109075b5908f2ce1dee63b3052ecca542141b0",
    },
    Fixture {
        name: "materials",
        content: materials,
        identity: "b4134f5c7acaa2ae8413aac8ea305c07502f302e98cdc08599847e0ed3edfd88",
    },
    Fixture {
        name: "fill-hints",
        content: fill_hints,
        identity: "5b0b9adeac226cb0918d16f49bd6e47d52932e1f8ad0516a40b35c1098a52f85",
    },
    Fixture {
        name: "markers-unkeyed",
        content: markers_unkeyed,
        identity: "321f58526fe112a79adffee5418652caa03539c9b406c735ac5168c9b3b08dc7",
    },
    Fixture {
        name: "markers-streamed",
        content: markers_streamed,
        identity: "26c24350c38d2dd414639d31f976dcf0eef5bc19e86ec851dca37a625ebfb1eb",
    },
    Fixture {
        name: "coarse-voxels",
        content: coarse_voxels,
        identity: "6acd3f62a0a379d735ecaaedbe4c392f249b1137a8fdcf97baeeaa142e4acff7",
    },
    Fixture {
        name: "name-keyed",
        content: name_keyed,
        identity: "b4715d1ae16109f4df5d2359b659891da5e2329e2aece4885b9663998b23df0c",
    },
    Fixture {
        name: "images",
        content: images,
        identity: "1960033b9cc1b377b31d7b5f28915c39e8ca26a3028dd54021bf42fb3ec09727",
    },
    Fixture {
        name: "material-looks",
        content: material_properties,
        identity: "2d02763cd26a9de59440c314a2bc5fbfc1ae8236fc965cddc190f7575b289746",
    },
    Fixture {
        name: "materials-retired",
        content: materials_retired,
        identity: "437b3254b78ac935c0642058854f365793b8ca7cfcc6d5cda57ded113b89a32a",
    },
    Fixture {
        name: "columns-keyed",
        content: columns_keyed,
        identity: "86941f69ce19c810487695c258fa3052f06fb9032cb58275fc7c6d00a25562e5",
    },
    Fixture {
        name: "terrain",
        content: terrain,
        identity: "1455b966a2c4270445d4dd051009e78e480be3f931e15e55b5f698f004b1f233",
    },
    Fixture {
        name: "terrain-cue-map",
        content: terrain_cue_map,
        identity: "ec18b2860699fc0f15e9a50605901c5fc7af82bfa572d9a28c2c24b904f76db6",
    },
    Fixture {
        name: "terrain-value-map",
        content: terrain_value_map,
        identity: "098f4e64220127a30685b1907f37c0d4d61c8953ed95c09e7403ac55960634b1",
    },
    Fixture {
        name: "terrain-columns",
        content: terrain_columns,
        identity: "7e78e2f4c27d4b0819643c15ca825ab1cbc3bbd9d64b5b9e4634b0eaa40896bb",
    },
    Fixture {
        name: "terrain-hint-bounds",
        content: terrain_hint_bounds,
        identity: "47c7ca1ae066a9b98a48239494d71ecee964e567e8541dc00011d9d39cdbc911",
    },
];

/// Builds a manifest with no sections, and one namespaced field.
fn format_1() -> WorldFileContent {
    WorldFileContent {
        fields: vec![("mygame:title", Value::from("The Keep"))],
        writer: FIXTURE_WRITER,
        ..Default::default()
    }
}

/// Builds a section of a kind of the game, with a part per name,
/// uncompressed.
fn name_keyed() -> WorldFileContent {
    WorldFileContent {
        owned: vec![OwnedContent {
            kind: "mygame:dialogue",
            encoding: "application/octet-stream",
            compression: Compression::None,
            required: false,
            attributes: Vec::new(),
            parts: OwnedParts::Name(vec![
                ("greeting".into(), b"Well met.".to_vec()),
                ("lines/farewell.txt".into(), b"Safe travels.".to_vec()),
            ]),
        }],
        writer: FIXTURE_WRITER,
        ..Default::default()
    }
}

/// Builds a section of a kind of the game, with a part per region of
/// columns, uncompressed: two at level 0, one of them at a negative
/// position, and one at level 3 at a negative position.
fn columns_keyed() -> WorldFileContent {
    let key = |x, z, level| ColumnsKey {
        position: IVec2::new(x, z),
        level,
    };
    WorldFileContent {
        owned: vec![OwnedContent {
            kind: "mygame:moisture",
            encoding: "application/octet-stream",
            compression: Compression::None,
            required: false,
            attributes: Vec::new(),
            parts: OwnedParts::Columns(vec![
                (key(0, 0, 0), b"damp".to_vec()),
                (key(-1, 2, 0), b"dry".to_vec()),
                (key(-8, 0, 3), b"marsh".to_vec()),
            ]),
        }],
        writer: BUILDER_WRITER,
        ..Default::default()
    }
}

/// Builds a `bvw:images` section of one PNG, and nothing else.
fn images() -> WorldFileContent {
    WorldFileContent {
        images: Some(vec![("checker.png".into(), CHECKER_PNG.to_vec())]),
        writer: BUILDER_WRITER,
        ..Default::default()
    }
}

/// Builds a material table with the images its entries reference.
///
/// - stone, with only a base colour;
/// - grass, textured with dirt but for its top;
/// - leaves, textured, tinted, cutout and dimming light;
/// - glass, untextured, blended and see-through by the alpha of its colour,
///   with its back faces hidden and a coloured light filter;
/// - stained glass, multiplied, and giving off red light.
fn material_properties() -> WorldFileContent {
    WorldFileContent {
        materials: Some(vec![
            (STONE, "stone"),
            (1, "grass"),
            (2, "leaves"),
            (3, "glass"),
            (4, "stained glass"),
        ]),
        material_fields: vec![
            (STONE, vec![("base_color", json!([0.5, 0.5, 0.5]))]),
            (
                1,
                vec![("texture", json!({ "all": "dirt.png", "top": "grass.png" }))],
            ),
            (
                2,
                vec![
                    ("texture", json!({ "all": "leaves.png" })),
                    ("base_color", json!([0.6, 0.9, 0.5])),
                    (
                        "translucency",
                        json!({ "draw": "cutout", "light_filter": { "dim": 1 } }),
                    ),
                ],
            ),
            (
                3,
                vec![
                    ("base_color", json!([0.8, 0.9, 1.0, 0.25])),
                    (
                        "translucency",
                        json!({
                            "draw": "blended",
                            "back_faces": false,
                            "light_filter": { "color": [0.8, 0.9, 1.0] },
                        }),
                    ),
                ],
            ),
            (
                4,
                vec![
                    ("base_color", json!([1.0, 0.2, 0.2, 0.8])),
                    ("translucency", json!({ "draw": "multiplied" })),
                    ("emission", json!(6)),
                    ("light_color", json!([1.0, 0.2, 0.2])),
                ],
            ),
        ],
        images: Some(vec![
            ("dirt.png".into(), DIRT_PNG.to_vec()),
            ("grass.png".into(), GRASS_PNG.to_vec()),
            ("leaves.png".into(), LEAVES_PNG.to_vec()),
        ]),
        writer: BUILDER_WRITER,
        ..Default::default()
    }
}

/// A 2 × 2 RGBA PNG of black and white texels in a checker.
const CHECKER_PNG: [u8; 77] = [
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48,
    0x44, 0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x08, 0x06, 0x00, 0x00,
    0x00, 0x72, 0xb6, 0x0d, 0x24, 0x00, 0x00, 0x00, 0x14, 0x49, 0x44, 0x41, 0x54, 0x78,
    0xda, 0x63, 0xf8, 0x0f, 0x04, 0x0c, 0x0c, 0x0c, 0x20, 0xcc, 0x00, 0x62, 0xff, 0x07,
    0x00, 0x56, 0xbb, 0x09, 0xf7, 0xe0, 0x4c, 0x4d, 0x74, 0x00, 0x00, 0x00, 0x00, 0x49,
    0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
];
/// A 2 × 2 RGB PNG of two browns.
const DIRT_PNG: [u8; 77] = [
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48,
    0x44, 0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x08, 0x02, 0x00, 0x00,
    0x00, 0xfd, 0xd4, 0x9a, 0x73, 0x00, 0x00, 0x00, 0x14, 0x49, 0x44, 0x41, 0x54, 0x78,
    0xda, 0x63, 0xa8, 0x08, 0xb5, 0x49, 0x71, 0x33, 0x62, 0x00, 0xe2, 0x8a, 0x50, 0x1b,
    0x00, 0x1b, 0x70, 0x03, 0xcb, 0x7e, 0xa7, 0x3a, 0x8a, 0x00, 0x00, 0x00, 0x00, 0x49,
    0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
];
/// A 2 × 2 RGB PNG of two greens.
const GRASS_PNG: [u8; 77] = [
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48,
    0x44, 0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x08, 0x02, 0x00, 0x00,
    0x00, 0xfd, 0xd4, 0x9a, 0x73, 0x00, 0x00, 0x00, 0x14, 0x49, 0x44, 0x41, 0x54, 0x78,
    0xda, 0x63, 0x88, 0x5a, 0x60, 0xe3, 0xd6, 0x63, 0xc4, 0x00, 0xc4, 0x51, 0x0b, 0x6c,
    0x00, 0x1f, 0x9e, 0x04, 0x75, 0xe9, 0x7f, 0x33, 0x8f, 0x00, 0x00, 0x00, 0x00, 0x49,
    0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
];
/// A 2 × 2 RGBA PNG of two green texels and two clear ones, for a cutout
/// material.
const LEAVES_PNG: [u8; 74] = [
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48,
    0x44, 0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x08, 0x06, 0x00, 0x00,
    0x00, 0x72, 0xb6, 0x0d, 0x24, 0x00, 0x00, 0x00, 0x11, 0x49, 0x44, 0x41, 0x54, 0x78,
    0xda, 0x63, 0xb0, 0xa9, 0xd0, 0xf8, 0xcf, 0x00, 0x03, 0x20, 0x0e, 0x00, 0x1f, 0x7f,
    0x03, 0xb7, 0xc8, 0xaf, 0x84, 0xea, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44,
    0xae, 0x42, 0x60, 0x82,
];

/// Builds a material table of stone and a lamp, which suggests an emission
/// and a light colour, and carries a namespaced field.
fn materials() -> WorldFileContent {
    WorldFileContent {
        materials: Some(vec![(STONE, "stone"), (LAMP, "lamp")]),
        material_fields: vec![(LAMP, lamp_fields())],
        writer: FIXTURE_WRITER,
        ..Default::default()
    }
}

/// The material ID of mud, which the `materials-retired` fixture retired.
pub const MUD: u32 = 1;

/// Builds a material table of stone and brass that lists two retired
/// material IDs: mud, with its name and a namespaced field, and 5, with
/// neither.
fn materials_retired() -> WorldFileContent {
    let mut mud = RetiredMaterial::new(MUD, Some("mud".into()));
    mud.set_field("mygame:footstep", Value::from("squelch"))
        .unwrap();
    WorldFileContent {
        materials: Some(vec![(STONE, "stone"), (BRASS, "brass")]),
        retired: vec![mud, RetiredMaterial::new(5, None)],
        writer: BUILDER_WRITER,
        ..Default::default()
    }
}

/// Returns the fields of the lamp of the `materials` fixture after its ID
/// and name.
pub fn lamp_fields() -> Vec<(&'static str, Value)> {
    vec![
        ("emission", Value::from(12)),
        ("light_color", Value::from(vec![1.0, 0.6, 0.2])),
        ("mygame:flicker", Value::from(true)),
    ]
}

/// Builds a material table of stone and brass, and one level-0 region of
/// [`keep_voxel`] at the origin, compressed with `compression`.
fn paletted(compression: Compression) -> WorldFileContent {
    WorldFileContent {
        materials: Some(vec![(STONE, "stone"), (BRASS, "brass")]),
        voxels: Some(VoxelsContent {
            compression,
            regions: vec![IVec3::ZERO],
            voxel: Box::new(keep_voxel),
        }),
        writer: FIXTURE_WRITER,
        ..Default::default()
    }
}

/// Builds the voxels of `paletted-deflate`, with a `bvw:fill-hints` section
/// made from them, compressed with DEFLATE.
///
/// Its region holds a chunk of each hint: mixed in the bottom layer, all
/// brass, all air and all unset.
fn fill_hints() -> WorldFileContent {
    WorldFileContent {
        fill_hints: Some(FillHintsContent {
            compression: Compression::Deflate,
            regions: None,
        }),
        ..paletted(Compression::Deflate)
    }
}

/// Builds the voxels of [`keep_voxel`] over the level-0 regions `[0, 0, 0]`
/// and `[1, 0, 0]`, with fill hints and coarse copies at levels 1 and 2, all
/// compressed with DEFLATE.
///
/// Both level-0 regions lie under the level-1 region `[0, 0, 0]` and the
/// level-2 region `[0, 0, 0]`, as in the example of the
/// `bvw:coarse-voxels` page.
fn coarse_voxels() -> WorldFileContent {
    WorldFileContent {
        materials: Some(vec![(STONE, "stone"), (BRASS, "brass")]),
        voxels: Some(VoxelsContent {
            compression: Compression::Deflate,
            regions: vec![IVec3::ZERO, IVec3::X],
            voxel: Box::new(keep_voxel),
        }),
        fill_hints: Some(FillHintsContent {
            compression: Compression::Deflate,
            regions: None,
        }),
        coarse_voxels: Some(CoarseVoxelsContent {
            compression: Compression::Deflate,
            levels: vec![1, 2],
        }),
        writer: FIXTURE_WRITER,
        ..Default::default()
    }
}

/// Returns the entry at `position` of the voxels of the paletted fixtures,
/// which cover the region of edge 128 at the origin:
///
/// - the bottom layer of chunks is stone below y = 8 and air above it;
/// - the chunk at chunk position `(1, 1, 1)` is all brass;
/// - the top layer of chunks, from y = 96, is unset;
/// - every other voxel is air.
pub fn keep_voxel(position: IVec3) -> PaletteEntry {
    let chunk = position.div_euclid(IVec3::splat(32));
    if chunk == IVec3::ONE {
        PaletteEntry::Material(BRASS)
    } else if chunk.y == 3 {
        PaletteEntry::Unset
    } else if position.y < 8 {
        PaletteEntry::Material(STONE)
    } else {
        PaletteEntry::Air
    }
}

/// Builds a marker of the fixtures.
fn marker(
    id: &str,
    class: &str,
    location: MarkerLocation,
    fields: &[(&str, Value)],
) -> MarkerRecord {
    let mut marker =
        MarkerRecord::new(Uuid::parse_str(id).unwrap(), class, location).unwrap();
    for (key, value) in fields {
        marker.set_field(key, value.clone()).unwrap();
    }
    marker
}

/// Returns the spawn point of the markers fixtures, a point with a rotation.
pub fn spawn_marker() -> MarkerRecord {
    // Keep the rounded quaternion of the original fixture exactly as read.
    super::markers::MarkersPart::parse(
        br#"{"markers":[{
        "id":"7c9e6679-7425-40de-944b-e07fc1f90ae7","class":"spawn",
        "point":[10.5,64.0,-3.5],"rotation":[0,0.707,0,0.707]
    }]}"#,
    )
    .unwrap()
    .markers()
    .next()
    .unwrap()
    .clone()
}

/// Returns the chest of the markers fixtures, at a voxel, with its loot.
pub fn chest_marker() -> MarkerRecord {
    marker(
        "1b4e28ba-2fa1-41d2-883f-0016d3cca427",
        "chest",
        MarkerLocation::Voxel(IVec3::new(12, 63, 4)),
        &[("mygame:loot", Value::from(vec!["rope", "lamp oil"]))],
    )
}

/// Returns the trigger of the markers fixtures, over a range that crosses
/// from the region at the origin into the region at x = 1.
pub fn trigger_marker() -> MarkerRecord {
    marker(
        "6fa459ea-ee8a-4ca4-894e-db77e160355e",
        "trigger",
        MarkerLocation::Range(VoxelRange::new(
            IVec3::new(120, 60, 0),
            IVec3::new(136, 72, 8),
        )),
        &[("mygame:script", Value::from("open_gate"))],
    )
}

/// Returns the beacon of the `markers-streamed` fixture, over the whole
/// level-1 region at `[0, 0, 2]`.
pub fn beacon_marker() -> MarkerRecord {
    marker(
        "16fd2706-8baf-433b-82eb-8c7fada847da",
        "beacon",
        MarkerLocation::Range(VoxelRange::new(
            IVec3::new(0, 0, 256),
            IVec3::new(256, 256, 512),
        )),
        &[],
    )
}

/// Returns the markers of `records` as JSON.
fn json_of(records: &[MarkerRecord]) -> Vec<String> {
    records.iter().map(marker_json).collect()
}

/// Builds an unkeyed markers section holding a spawn point, a chest and a
/// trigger, one of each location, and no voxels.
fn markers_unkeyed() -> WorldFileContent {
    WorldFileContent {
        markers: vec![MarkersContent {
            grid: None,
            parts: MarkersParts::Unkeyed(json_of(&[
                spawn_marker(),
                chest_marker(),
                trigger_marker(),
            ])),
        }],
        writer: FIXTURE_WRITER,
        ..Default::default()
    }
}

/// Returns the parts of the `markers-streamed` fixture:
///
/// - the region at the origin holds the chest and the trigger;
/// - the region at x = 1 holds a copy of the trigger, which crosses into it;
/// - the region at x = -1 holds the spawn point, moved into it;
/// - the level-1 region at `[0, 0, 2]` holds the beacon.
pub fn streamed_parts() -> Vec<(RegionKey, Vec<MarkerRecord>)> {
    let key = |x, z, level| RegionKey {
        position: IVec3::new(x, 0, z),
        level,
    };
    let mut spawn = spawn_marker();
    spawn
        .set_location(MarkerLocation::Point(DVec3::new(-10.5, 64.0, 3.5)))
        .unwrap();
    vec![
        (key(0, 0, 0), vec![chest_marker(), trigger_marker()]),
        (key(1, 0, 0), vec![trigger_marker()]),
        (key(-1, 0, 0), vec![spawn]),
        (key(0, 2, 1), vec![beacon_marker()]),
    ]
}

/// Builds a region-keyed markers section, of [`streamed_parts`], and no
/// voxels.
fn markers_streamed() -> WorldFileContent {
    let parts = streamed_parts()
        .into_iter()
        .map(|(key, records)| (key, json_of(&records)))
        .collect();
    WorldFileContent {
        markers: vec![MarkersContent {
            grid: None,
            parts: MarkersParts::Region(parts),
        }],
        writer: FIXTURE_WRITER,
        ..Default::default()
    }
}

/// The material IDs the settings of the `terrain` fixture name, beside
/// [`STONE`], their base material.
pub const GRASS: u32 = 10;
pub const DIRT: u32 = 11;
pub const SAND: u32 = 12;
pub const SNOW: u32 = 13;
pub const GRAVEL: u32 = 14;
pub const MOSS: u32 = 15;
pub const GRANITE: u32 = 16;
/// The water material of the `terrain` fixture, blended.
pub const WATER: u32 = 20;

/// The key of the cue map "Sketch" of the `terrain` fixture, the one with
/// several cues and an outside: Mountains, Hills, Flatland, Lake and Sea in
/// slots 1 to 5, and Sea outside.
pub const SKETCH_CUE_MAP: &str = "8d1b8bb6-d59f-4b28-a770-4cb334e519d8";
/// The key of the cue map "Snow" of the `terrain` fixture: Snowy in slot 1,
/// and nothing outside.
pub const SNOW_CUE_MAP: &str = "b91f8861-3923-422f-b0cd-d56a062841e4";
/// The key of the value map "Calm" of the `terrain` fixture.
pub const CALM_VALUE_MAP: &str = "931461b5-dbf6-43dd-8a09-a303beb3a15a";
/// The key of the noise field "Snowline" of the `terrain` fixture.
pub const SNOWLINE_FIELD: &str = "2b3f8618-0b81-4611-a234-82419c6242fd";
/// The key of the map cue "Mountains" of the `terrain` fixture, in the cue
/// map [`SKETCH_CUE_MAP`].
pub const MOUNTAINS_CUE: &str = "fbce29fa-fda9-4c92-b328-b15c2f8e467f";

/// Builds a material table of every material the settings of
/// [`terrain_settings`] name, and one required `bvw:terrain` section of
/// them at algorithm version 0, uncompressed, written by the JSON part
/// encoder.
fn terrain() -> WorldFileContent {
    let settings = terrain_settings();
    let Value::Object(settings) = &settings else {
        unreachable!("the settings are an object");
    };
    WorldFileContent {
        materials: Some(vec![
            (STONE, "stone"),
            (GRASS, "grass"),
            (DIRT, "dirt"),
            (SAND, "sand"),
            (SNOW, "snow"),
            (GRAVEL, "gravel"),
            (MOSS, "moss"),
            (GRANITE, "granite"),
            (WATER, "water"),
        ]),
        material_fields: vec![(
            WATER,
            vec![
                ("base_color", json!([0.15, 0.35, 0.6, 0.6])),
                (
                    "translucency",
                    json!({ "draw": "blended", "back_faces": false }),
                ),
            ],
        )],
        owned: vec![OwnedContent {
            kind: TERRAIN_KIND,
            encoding: "application/json",
            compression: Compression::None,
            required: true,
            attributes: vec![("algorithm_version", Value::from(0))],
            parts: OwnedParts::Unkeyed(encode::json_part(settings)),
        }],
        writer: BUILDER_WRITER,
        ..Default::default()
    }
}

/// Builds the `terrain` fixture's material table and `bvw:terrain` section,
/// its settings as they are, and a `bvw:terrain-cue-map` section of the cue
/// map [`SKETCH_CUE_MAP`]'s cells, [`sketch_cells`], uncompressed.
fn terrain_cue_map() -> WorldFileContent {
    let parts = sketch_cells()
        .into_iter()
        .map(|(key, cells)| (key, cells.encode()))
        .collect();
    with_painted_map(
        painted_maps::CUE_MAP_KIND,
        painted_maps::CUE_CELLS,
        SKETCH_CUE_MAP,
        parts,
    )
}

/// Builds the `terrain` fixture's material table and `bvw:terrain` section,
/// its settings as they are, and a `bvw:terrain-value-map` section of the
/// value map [`CALM_VALUE_MAP`]'s cells, [`calm_cells`], uncompressed.
fn terrain_value_map() -> WorldFileContent {
    let parts = calm_cells()
        .into_iter()
        .map(|(key, cells)| (key, cells.encode()))
        .collect();
    with_painted_map(
        painted_maps::VALUE_MAP_KIND,
        painted_maps::VALUE_CELLS,
        CALM_VALUE_MAP,
        parts,
    )
}

/// Returns the content of the `terrain` fixture with an optional section of
/// the painted map `map`'s cells, of the kind `kind` in `encoding`,
/// uncompressed, whose parts are `parts`.
fn with_painted_map(
    kind: &'static str,
    encoding: &'static str,
    map: &'static str,
    parts: Vec<(ColumnsKey, Vec<u8>)>,
) -> WorldFileContent {
    let mut content = terrain();
    content.owned.push(OwnedContent {
        kind,
        encoding,
        compression: Compression::None,
        required: false,
        attributes: vec![(painted_maps::PAINTED_MAP_ATTRIBUTE, Value::from(map))],
        parts: OwnedParts::Columns(parts),
    });
    content
}

/// The version of `bvw_terrain` the `terrain-columns` and
/// `terrain-hint-bounds` fixtures name as having made them.
const MADE_BY: &str = "0.1.0";

/// Builds the `terrain` fixture's material table and `bvw:terrain` section,
/// the painted map sections of the `terrain-cue-map` and
/// `terrain-value-map` fixtures as they are, and a `bvw:terrain-columns`
/// section built from all three, fresh, deflated: the regions of columns of
/// [`precomputed_columns`], with every built-in plane, the noise field
/// [`SNOWLINE_FIELD`], the cue reading `weight` of [`MOUNTAINS_CUE`] and
/// the value map [`CALM_VALUE_MAP`], at `top_level` 1.
fn terrain_columns() -> WorldFileContent {
    let columns = precomputed_columns();
    let lists = columns[0].1.lists();
    let attributes = vec![
        (precomputed::PLANES_ATTRIBUTE, lists.planes.into()),
        (precomputed::FIELDS_ATTRIBUTE, lists.fields.into()),
        (
            precomputed::CUE_READINGS_ATTRIBUTE,
            json!([{ "cue": MOUNTAINS_CUE, "reading": "weight" }]),
        ),
        (precomputed::VALUE_MAPS_ATTRIBUTE, lists.value_maps.into()),
        (precomputed::TOP_LEVEL_ATTRIBUTE, 1.into()),
        (precomputed::MADE_BY_ATTRIBUTE, MADE_BY.into()),
    ];
    let parts = columns
        .into_iter()
        .map(|(key, planes)| (key, planes.encode()))
        .collect();
    with_precomputed_terrain(OwnedContent {
        kind: precomputed::COLUMNS_KIND,
        encoding: precomputed::COLUMN_PLANES,
        compression: Compression::Deflate,
        required: false,
        attributes,
        parts: OwnedParts::Columns(parts),
    })
}

/// Builds the sections of the `terrain-columns` fixture but its own, and a
/// `bvw:terrain-hint-bounds` section built from the same three, fresh,
/// deflated: the hint bounds of [`precomputed_hint_bounds`], with every
/// plane.
fn terrain_hint_bounds() -> WorldFileContent {
    let bounds = precomputed_hint_bounds();
    with_precomputed_terrain(OwnedContent {
        kind: precomputed::HINT_BOUNDS_KIND,
        encoding: precomputed::HINT_BOUNDS,
        compression: Compression::Deflate,
        required: false,
        attributes: vec![
            (precomputed::PLANES_ATTRIBUTE, bounds.plane_names().into()),
            (precomputed::MADE_BY_ATTRIBUTE, MADE_BY.into()),
        ],
        parts: OwnedParts::Unkeyed(bounds.encode()),
    })
}

/// Returns the `terrain-cue-map` fixture's content with the painted map
/// section of the `terrain-value-map` fixture after its own, and the
/// derived section `section` built from the `bvw:terrain` section and both
/// painted map sections.
fn with_precomputed_terrain(section: OwnedContent) -> WorldFileContent {
    let mut content = terrain_cue_map();
    let value_map = terrain_value_map()
        .owned
        .pop()
        .expect("a value map section");
    content.owned.push(value_map);
    content.derived.push(DerivedContent {
        section,
        sources: vec![0, 1, 2],
    });
    content
}

/// Returns the regions of columns of the `terrain-columns` fixture, each
/// with its planes, at a `region_edge` of 128: two at level 0, one at the
/// origin and one at a negative position, and one at level 1 at the
/// minimum corner of the rectangle of [`terrain_settings`].
///
/// Their values are made up, not worked out from the settings, but follow
/// the page: each cell holds the values of its source column, its minimum
/// corner, or at level 1 a river's column one column along x from it, and
/// `fixture_column` gives the values of each column. Every plane whose
/// values can be absent has some absent.
pub fn precomputed_columns() -> Vec<(ColumnsKey, ColumnPlanes)> {
    [([0, 0], 0), ([-1, -2], 0), ([-8, -8], 1)]
        .map(|([x, z], level)| {
            let key = ColumnsKey {
                position: IVec2::new(x, z),
                level,
            };
            (key, columns_part(key))
        })
        .into()
}

/// The values of a precomputed column of the `terrain-columns` fixture, as
/// its planes hold them, in their order.
struct FixtureColumn([Option<i32>; 13]);

/// Returns the made-up values of the column at `column` of the
/// `terrain-columns` fixture, with the river's offset `offset` within its
/// cell. Its nearest water is none, the sea, a lake and a river in turn, by
/// 8-column squares along diagonals.
fn fixture_column(column: IVec2, offset: IVec2) -> FixtureColumn {
    let IVec2 { x, y: z } = column;
    let kind = (x.div_euclid(8) + z.div_euclid(8)).rem_euclid(4);
    let surface = 10240 + 32 * x - 16 * z;
    let shielded = (x.div_euclid(16) - z.div_euclid(16)).rem_euclid(3) != 0;
    FixtureColumn([
        Some(surface),
        Some((x + z).rem_euclid(91) * 256),
        Some(match kind {
            0 => 25,
            _ => (x + 2 * z).rem_euclid(25),
        }),
        Some(kind),
        match kind {
            0 => None,
            1 => Some(0),
            2 => Some(3072),
            _ => Some(2048 + (x + z).rem_euclid(512)),
        },
        Some(match kind {
            3 => (x - z).rem_euclid(40) + 1,
            _ => 0,
        }),
        shielded.then_some(surface - 6144),
        shielded.then_some(surface - 1024),
        Some(offset.x),
        Some(offset.y),
        Some((37 * x + 11 * z).rem_euclid(65537) - 32768),
        Some((x - z).rem_euclid(129) * 254),
        Some(z.rem_euclid(257) * 127),
    ])
}

/// Returns the planes of the region of columns `key` of the
/// `terrain-columns` fixture.
fn columns_part(key: ColumnsKey) -> ColumnPlanes {
    let edge = TERRAIN_REGION_EDGE;
    let step = 1 << key.level;
    let columns: Vec<FixtureColumn> = (0..edge * edge)
        .map(|at| {
            let cell = IVec2::new((at % edge) as i32, (at / edge) as i32);
            let corner = key.position * edge as i32 * step + cell * step;
            let river =
                (corner.x.div_euclid(8) + corner.y.div_euclid(8)).rem_euclid(4) == 3;
            let offset = match key.level > 0 && river {
                true => IVec2::new(1, cell.x % 2),
                false => IVec2::ZERO,
            };
            fixture_column(corner + offset, offset)
        })
        .collect();
    let names = BuiltInPlane::ALL
        .map(PlaneName::BuiltIn)
        .into_iter()
        .chain([
            PlaneName::Field(SNOWLINE_FIELD.into()),
            PlaneName::CueReading(CueReading {
                cue: MOUNTAINS_CUE.into(),
                reading: "weight".into(),
            }),
            PlaneName::ValueMap(CALM_VALUE_MAP.into()),
        ]);
    let planes = names
        .enumerate()
        .map(|(place, name)| {
            let values = columns.iter().map(|column| column.0[place]).collect();
            (name, Plane::new(UVec2::splat(edge), values))
        })
        .collect();
    ColumnPlanes::new(edge, planes)
}

/// Returns the hint bounds of the `terrain-hint-bounds` fixture: every
/// chunk column of the rectangle of [`terrain_settings`] at levels 0 and 1,
/// with every plane.
///
/// Their values are made up, not worked out from the settings. At level 0,
/// the chunk columns near the origin rise and fall, the sea covers the
/// chunk columns west of x = −1536 and wets some of those west of −1504,
/// and a lake wets some near the origin. Each chunk column at level 1
/// bounds the four at level 0 it covers.
pub fn precomputed_hint_bounds() -> HintBounds {
    let level_0 = |chunk: IVec2| -> [Option<i32>; 5] {
        let IVec2 { x, y: z } = chunk;
        let near = (-2..=1).contains(&x) && (-2..=1).contains(&z);
        let lowest = if near { 20 + x } else { 40 };
        [
            Some(if near { 60 + x - z } else { 48 }),
            Some(lowest),
            if x < -48 {
                Some(0)
            } else if near && z < 0 {
                Some(12)
            } else {
                None
            },
            if x < -50 {
                Some(0)
            } else if near && z < 0 && x < -1 {
                Some(12)
            } else {
                None
            },
            Some(lowest - 8),
        ]
    };
    let level_1 = |chunk: IVec2| -> [Option<i32>; 5] {
        let below = [(0, 0), (1, 0), (0, 1), (1, 1)]
            .map(|(x, z)| level_0(chunk * 2 + IVec2::new(x, z)));
        let all = |plane: usize| below.map(|bounds| bounds[plane]);
        let present = |plane: usize| all(plane).into_iter().flatten();
        [
            present(0).max(),
            present(1).min(),
            present(2).max(),
            all(3)
                .into_iter()
                .collect::<Option<Vec<i32>>>()
                .and_then(|tops| tops.into_iter().min()),
            present(4).min(),
        ]
    };
    let level = |first: IVec2,
                 counts: UVec2,
                 bounds: &dyn Fn(IVec2) -> [Option<i32>; 5]| {
        let chunks: Vec<_> = (0..counts.x * counts.y)
            .map(|at| {
                bounds(first + IVec2::new((at % counts.x) as i32, (at / counts.x) as i32))
            })
            .collect();
        let planes = BoundsPlane::ALL
            .into_iter()
            .enumerate()
            .map(|(place, name)| {
                let values = chunks.iter().map(|chunk| chunk[place]).collect();
                (name, Plane::new(counts, values))
            })
            .collect();
        HintBoundsLevel::new(first, counts, planes)
    };
    HintBounds::new(vec![
        level(IVec2::splat(-64), UVec2::splat(128), &level_0),
        level(IVec2::splat(-32), UVec2::splat(64), &level_1),
    ])
}

/// The `region_edge` of the `terrain` fixture and of those built on it, the
/// builder's own, so that each of their regions of columns holds 128² cells.
const TERRAIN_REGION_EDGE: u32 = 128;

/// Returns the level-3 regions of columns of the `terrain-cue-map` fixture,
/// each with its cells of the cue map [`SKETCH_CUE_MAP`], at a
/// `region_edge` of 128: one region at the origin, one at a negative
/// position and one wholly beyond the rectangle of [`terrain_settings`].
/// They paint every slot of its cues, Mountains, Hills, Flatland, Lake and
/// Sea in slots 1 to 5, at levels 0 and 255 among others.
pub fn sketch_cells() -> Vec<(ColumnsKey, CueCells)> {
    let (mountains, hills, flatland, lake, sea) = (1, 2, 3, 4, 5);
    vec![
        cue_cells(
            [0, 0],
            &[
                (0, 0, mountains, 255),
                (1, 0, hills, 0),
                (64, 32, flatland, 128),
            ],
        ),
        cue_cells([-8, -8], &[(0, 0, mountains, 64), (127, 127, lake, 255)]),
        cue_cells([16, 0], &[(0, 0, sea, 255), (127, 127, sea, 0)]),
    ]
}

/// Returns the level-3 regions of columns of the `terrain-value-map`
/// fixture, each with its cells of the value map [`CALM_VALUE_MAP`], at a
/// `region_edge` of 128: one region at the origin, one at a negative
/// position and one wholly beyond the rectangle of [`terrain_settings`].
/// They paint values of 1 and 65,535 among others.
pub fn calm_cells() -> Vec<(ColumnsKey, ValueCells)> {
    vec![
        value_cells([0, 0], &[(0, 0, 65535), (1, 0, 1), (64, 32, 32768)]),
        value_cells([-8, -8], &[(0, 0, 256), (127, 127, 1)]),
        value_cells([16, 0], &[(0, 0, 65535)]),
    ]
}

/// Returns the level-3 region of columns at `position` of the `terrain`
/// fixture's file, with a cue map's cells `painted`, each `(i, j, slot,
/// level)`, and every other cell unpainted.
fn cue_cells(
    position: [i32; 2],
    painted: &[(u32, u32, u8, u8)],
) -> (ColumnsKey, CueCells) {
    let mut slots = vec![0; cell_count()];
    let mut levels = vec![0; cell_count()];
    for &(i, j, slot, level) in painted {
        slots[cell_place(i, j)] = slot;
        levels[cell_place(i, j)] = level;
    }
    let cells = CueCells::from_planes(TERRAIN_REGION_EDGE, slots, levels);
    (painted_map_region(position), cells)
}

/// Returns the level-3 region of columns at `position` of the `terrain`
/// fixture's file, with a value map's cells `painted`, each `(i, j,
/// value)`, and every other cell 0.
fn value_cells(
    position: [i32; 2],
    painted: &[(u32, u32, u16)],
) -> (ColumnsKey, ValueCells) {
    let mut high = vec![0; cell_count()];
    let mut low = vec![0; cell_count()];
    for &(i, j, value) in painted {
        [high[cell_place(i, j)], low[cell_place(i, j)]] = value.to_be_bytes();
    }
    let cells = ValueCells::from_planes(TERRAIN_REGION_EDGE, high, low);
    (painted_map_region(position), cells)
}

/// Returns the key of the level-3 region of columns at `[x, z]`, as a
/// painted map section keys its parts.
fn painted_map_region([x, z]: [i32; 2]) -> ColumnsKey {
    ColumnsKey {
        position: IVec2::new(x, z),
        level: painted_maps::LEVEL,
    }
}

/// Returns the cells of a region of columns of the `terrain` fixture.
fn cell_count() -> usize {
    (TERRAIN_REGION_EDGE * TERRAIN_REGION_EDGE) as usize
}

/// Returns the place of the cell `(i, j)` in a plane of a region of
/// columns of the `terrain` fixture: row by row, x fastest.
fn cell_place(i: u32, j: u32) -> usize {
    (i + j * TERRAIN_REGION_EDGE) as usize
}

/// Returns the settings of the `terrain` fixture, with every feature of the
/// page of `bvw:terrain` on at least once, every value in its range, every
/// key they name present, and no cycle:
///
/// - noise fields in all three styles: Continents, with a warp, both
///   smoothings and steerings toward Sketch; Mountains, whose roughness
///   follows Continents and whose steerings go toward cues of Sketch and of
///   Snow; and Hills and Snowline, with no warp;
/// - the painted maps [`SKETCH_CUE_MAP`], [`SNOW_CUE_MAP`] and
///   [`CALM_VALUE_MAP`];
/// - a stack of noise layers in all four blends, an erosion step with every
///   setting, and above it two noise layers over the surface below, one of
///   terraces and one of a repeating points curve;
/// - three soil layers, two of them with a thickness curve;
/// - material rules with ranges over every input, open ends, soil layers
///   with and without the base, nearest water of each kind, and chance;
/// - cave carvers of all three shapes, the rooms with a warp, with openness
///   and width over depth and over height;
/// - water, and a source, a path, and lake guides with a level and without;
/// - a rectangle, a `floor` fill, a fill margin, and one namespaced field.
pub fn terrain_settings() -> Value {
    // Noise fields.
    let continents = "77ec40bc-ed38-4d49-b359-47b82eb1846c";
    let mountains = "340ae6e4-a87e-437f-acc3-a887c28a5ebd";
    let hills = "b2f57b3a-2e66-445a-9a63-e3d83e151a89";
    let snowline = SNOWLINE_FIELD;
    // Map cues.
    let mountains_cue = MOUNTAINS_CUE;
    let hills_cue = "2d3d17fc-870b-4b63-a281-47b6e1b85af9";
    let flatland_cue = "a3c3fae7-1566-4927-b0bc-2fb8804f03cd";
    let lake_cue = "4fab1f8c-42cc-4218-b29a-10f2e6dc023f";
    let sea_cue = "b335bd66-7b22-472f-9a35-54fe38b34ac1";
    let snowy_cue = "714894cf-c90b-442c-9c95-6d41c031bada";
    // Soil layers.
    let topsoil = "b170fee7-1e7f-4a03-9051-f763d9d163aa";
    let subsoil = "1120ce90-b283-406d-b4ed-c51245b3e46a";

    let noise_fields = vec![
        json!({
            "key": continents,
            "name": "Continents",
            "seed": 1001,
            "style": "fbm",
            "feature_size": 2048.0,
            "octaves": 5,
            "roughness": 0.5,
            "lacunarity": 2.0,
            "valley_smoothing": 0.4,
            "slope_smoothing": 1.5,
            "warp_strength": 120.0,
            "warp_size": 900.0,
            "warp_octaves": 2,
            "steerings": [
                {
                    "cue": sea_cue,
                    "target": curve(
                        cue_reading(sea_cue, "distance_in"),
                        &[
                            (0.0, (-0.3).into()),
                            (320.0, (-0.68).into()),
                            (1024.0, (-0.88).into()),
                        ],
                    ),
                    "strength": 1.0,
                },
                {
                    "cue": flatland_cue,
                    "target": curve(
                        cue_reading(flatland_cue, "level"),
                        &[(0.0, 0.03.into()), (1.0, 0.5.into())],
                    ),
                    "strength": 0.95,
                },
            ],
        }),
        json!({
            "key": mountains,
            "name": "Mountains",
            "seed": 2002,
            "style": "ridged",
            "feature_size": 640.0,
            "octaves": 6,
            "roughness": curve(continents, &[(-0.2, 0.35.into()), (0.4, 0.55.into())]),
            "lacunarity": 2.0,
            "valley_smoothing": 0.0,
            "slope_smoothing": 0.0,
            "warp_strength": 0.0,
            "warp_size": 256.0,
            "warp_octaves": 1,
            "steerings": [
                {
                    "cue": mountains_cue,
                    "target": 1.0,
                    "strength": curve(
                        cue_reading(mountains_cue, "distance_in"),
                        &[
                            (0.0, 0.0.into()),
                            (90.0, 0.38.into()),
                            (
                                180.0,
                                curve(
                                    cue_reading(mountains_cue, "level"),
                                    &[(0.0, 0.18.into()), (1.0, 0.78.into())],
                                ),
                            ),
                            (360.0, 0.59.into()),
                        ],
                    ),
                },
                { "cue": hills_cue, "target": -0.64, "strength": 0.55 },
                { "cue": snowy_cue, "target": 0.8, "strength": 0.3 },
            ],
        }),
        json!({
            "key": hills,
            "name": "Hills",
            "seed": 3003,
            "style": "billow",
            "feature_size": 160.0,
            "octaves": 4,
            "roughness": 0.45,
            "lacunarity": 2.2,
            "valley_smoothing": 0.0,
            "slope_smoothing": 0.0,
            "warp_strength": 0.0,
            "warp_size": 128.0,
            "warp_octaves": 1,
            "steerings": [],
        }),
        json!({
            "key": snowline,
            "name": "Snowline",
            "seed": 4004,
            "style": "fbm",
            "feature_size": 300.0,
            "octaves": 3,
            "roughness": 0.5,
            "lacunarity": 2.0,
            "valley_smoothing": curve(
                CALM_VALUE_MAP,
                &[(0.0, 0.0.into()), (1.0, 0.6.into())],
            ),
            "slope_smoothing": 0.0,
            "warp_strength": 0.0,
            "warp_size": 64.0,
            "warp_octaves": 1,
            "steerings": [],
        }),
    ];

    let painted_maps = vec![
        json!({
            "key": SKETCH_CUE_MAP,
            "name": "Sketch",
            "enabled": true,
            "kind": "cues",
            "seed": 2718281828u32,
            "edge_softness": 160.0,
            "wobble_strength": 90.0,
            "wobble_size": 520.0,
            "outside": sea_cue,
            "cues": [
                cue(mountains_cue, "Mountains", [168, 92, 52], 1),
                cue(hills_cue, "Hills", [196, 178, 64], 2),
                cue(flatland_cue, "Flatland", [126, 210, 96], 3),
                cue(lake_cue, "Lake", [96, 196, 240], 4),
                cue(sea_cue, "Sea", [28, 64, 170], 5),
            ],
        }),
        json!({
            "key": SNOW_CUE_MAP,
            "name": "Snow",
            "enabled": true,
            "kind": "cues",
            "seed": 161803398,
            "edge_softness": 64.0,
            "wobble_strength": 24.0,
            "wobble_size": 256.0,
            "outside": null,
            "cues": [cue(snowy_cue, "Snowy", [240, 244, 250], 1)],
        }),
        json!({
            "key": CALM_VALUE_MAP,
            "name": "Calm",
            "enabled": true,
            "kind": "values",
        }),
    ];

    let noise_layer = |key: &str,
                       name: &str,
                       height: Value,
                       blend: &str,
                       smoothness: f64,
                       opacity: Value| {
        json!({
            "entry": "noise_layer",
            "key": key,
            "name": name,
            "enabled": true,
            "height": height,
            "blend": blend,
            "smoothness": smoothness,
            "opacity": opacity,
        })
    };
    let stack = vec![
        noise_layer(
            "f2487084-cf02-41c4-ba56-3bc83f2621fe",
            "Continents",
            curve(
                continents,
                &[
                    (-1.0, (-40.0).into()),
                    (0.0, 8.0.into()),
                    (0.5, 40.0.into()),
                    (1.0, 70.0.into()),
                ],
            ),
            "add",
            0.0,
            1.0.into(),
        ),
        noise_layer(
            "6930f407-0aed-4939-a10d-73bcf5ac2ce9",
            "Mountains",
            curve(
                mountains,
                &[
                    (-1.0, 0.0.into()),
                    (0.2, 30.0.into()),
                    (
                        1.0,
                        curve(continents, &[(0.0, 90.0.into()), (0.6, 260.0.into())]),
                    ),
                ],
            ),
            "max",
            12.0,
            curve(CALM_VALUE_MAP, &[(0.0, 1.0.into()), (1.0, 0.1.into())]),
        ),
        noise_layer(
            "2636cb9e-2144-4b72-885e-55801be986f1",
            "Canyons",
            curve(hills, &[(-1.0, (-12.0).into()), (1.0, 30.0.into())]),
            "min",
            4.0,
            curve(
                cue_reading(flatland_cue, "weight"),
                &[(0.0, 0.0.into()), (0.5, 0.7.into())],
            ),
        ),
        noise_layer(
            "e24ef8eb-cb67-4fc8-8678-50bbac925051",
            "Painted lakes",
            curve(
                cue_reading(lake_cue, "distance_in"),
                &[
                    (0.0, 7.0.into()),
                    (48.0, (-1.8).into()),
                    (96.0, (-5.1).into()),
                    (
                        240.0,
                        curve(
                            cue_reading(lake_cue, "level"),
                            &[(0.0, (-3.5).into()), (1.0, (-14.0).into())],
                        ),
                    ),
                ],
            ),
            "replace",
            0.0,
            curve(
                cue_reading(lake_cue, "weight"),
                &[(0.0, 0.0.into()), (1.0, 1.0.into())],
            ),
        ),
        json!({
            "entry": "erosion_step",
            "key": "e03ad5fb-478e-4d9e-ad88-d2ec30556758",
            "name": "Erosion",
            "enabled": true,
            "seed": 5005,
            "stream_power": {
                "enabled": true,
                "node_spacing": 8.0,
                "erodibility": curve(
                    CALM_VALUE_MAP,
                    &[(0.0, 0.006.into()), (1.0, 0.002.into())],
                ),
                "area_exponent": 0.5,
                "time_step": 1.0,
                "steps": 200,
                "diffusivity": 2.0,
                "uplift": 0.1,
            },
            "gully_filter": {
                "enabled": true,
                "gully_size": 96.0,
                "octaves": 5,
                "lacunarity": 2.0,
                "gain": 0.5,
                "strength": curve(mountains, &[(-1.0, 6.0.into()), (1.0, 16.0.into())]),
                "weight": 0.5,
                "detail": curve(
                    cue_reading(hills_cue, "weight"),
                    &[(0.0, 1.5.into()), (1.0, 2.0.into())],
                ),
                "slope_weight": 0.5,
                "slopes": { "from": 0.1, "to": 0.6 },
                "fade_amount": 0.35,
                "crest_sharpness": 1.5,
                "fade_heights": { "from": 20.0, "to": 160.0 },
                "jitter": 1.0,
                "wall_softness": 0.8,
            },
        }),
        noise_layer(
            "0e70cc05-0cf8-4891-8c86-e1e5ed336a03",
            "Terraces",
            json!({
                "input": "surface_below",
                "terraces": {
                    "step_height": 6.0,
                    "sharpness": curve(hills, &[(-1.0, 0.2.into()), (1.0, 0.9.into())]),
                },
            }),
            "replace",
            0.0,
            0.8.into(),
        ),
        noise_layer(
            "491a8a61-c98d-4c22-8196-3424213fe05b",
            "Benches",
            points_curve(
                "surface_below",
                &[(0.0, 0.0.into()), (5.0, 1.0.into()), (12.0, 12.0.into())],
                true,
            ),
            "replace",
            0.0,
            0.4.into(),
        ),
    ];

    let soil_layer = |key: &str, name: &str, material: u32, thickness: Value| {
        json!({
            "key": key,
            "name": name,
            "enabled": true,
            "material": material,
            "thickness": thickness,
        })
    };
    let soil_layers = vec![
        soil_layer(
            "c852eb1d-3feb-4fab-b476-7810fa038e7e",
            "Snow cap",
            SNOW,
            curve(
                "surface_height",
                &[(100.0, 0.0.into()), (160.0, 3.0.into())],
            ),
        ),
        soil_layer(
            topsoil,
            "Topsoil",
            GRASS,
            curve(
                "slope",
                &[(0.0, 2.0.into()), (35.0, 2.0.into()), (50.0, 0.0.into())],
            ),
        ),
        soil_layer(subsoil, "Subsoil", DIRT, 4.0.into()),
    ];

    let rule = |key: &str, name: &str, material: u32, conditions: Vec<Value>| {
        json!({
            "key": key,
            "name": name,
            "enabled": true,
            "material": material,
            "conditions": conditions,
        })
    };
    let material_rules = vec![
        rule(
            "b7b29433-92d6-498c-b7fa-ac151114f794",
            "Strata",
            GRANITE,
            vec![
                in_soil(&[], true),
                range(
                    "height".into(),
                    curve(snowline, &[(-1.0, (-40.0).into()), (1.0, (-20.0).into())]),
                    (-10.0).into(),
                ),
            ],
        ),
        rule(
            "5bca670b-ea06-4c0b-a759-4e2714d0ea9f",
            "Shore sand",
            SAND,
            vec![
                in_soil(&[topsoil, subsoil], false),
                range("distance_to_water".into(), Value::Null, 3.0.into()),
                range("height_above_water".into(), Value::Null, 2.5.into()),
            ],
        ),
        rule(
            "de00ec2f-6615-48f2-b510-6205cac08b08",
            "Lake and sea beds",
            SAND,
            vec![
                near(&["sea", "lake"]),
                range("depth".into(), Value::Null, 2.0.into()),
            ],
        ),
        rule(
            "b594b1ea-751a-44c9-9002-21bb5ec3d3e6",
            "Riverbed gravel",
            GRAVEL,
            vec![
                near(&["river"]),
                range("water_depth".into(), 0.01.into(), Value::Null),
                range("flow".into(), 250000.0.into(), Value::Null),
            ],
        ),
        rule(
            "5ceed104-64cc-45e2-959b-ae6448193ad4",
            "Snowline",
            SNOW,
            vec![
                in_soil(&[topsoil], false),
                range(
                    "height".into(),
                    curve(snowline, &[(-1.0, 120.0.into()), (1.0, 150.0.into())]),
                    Value::Null,
                ),
                range("slope".into(), Value::Null, 40.0.into()),
            ],
        ),
        rule(
            "bb5ca3bd-75a9-43b5-b6e1-db223536e55f",
            "Scree",
            GRAVEL,
            vec![
                range("slope".into(), 45.0.into(), Value::Null),
                chance(curve(
                    "surface_height",
                    &[(0.0, 0.2.into()), (200.0, 0.6.into())],
                )),
            ],
        ),
        rule(
            "3da33e3e-872a-4518-9036-a418360184ef",
            "Cave moss",
            MOSS,
            vec![
                range("depth_below_cave".into(), 0.0.into(), 1.0.into()),
                chance(0.5.into()),
            ],
        ),
        rule(
            "6d3c93c5-77bd-43af-9539-4e1c61e3e516",
            "Mouth stone",
            STONE,
            vec![
                in_soil(&[topsoil, subsoil], false),
                range("height_above_cave".into(), 0.0.into(), 2.0.into()),
            ],
        ),
        rule(
            "5677fda1-7ff8-45ed-a200-8335b783d385",
            "Painted rock",
            GRANITE,
            vec![
                range(CALM_VALUE_MAP.into(), 0.5.into(), Value::Null),
                range(
                    cue_reading(mountains_cue, "weight"),
                    0.6.into(),
                    Value::Null,
                ),
                range(
                    "surface_height".into(),
                    80.0.into(),
                    curve(
                        cue_reading(mountains_cue, "distance_in"),
                        &[(0.0, 120.0.into()), (360.0, 400.0.into())],
                    ),
                ),
            ],
        ),
        rule(
            "8d0d7490-54be-4d5c-b0e4-16c8c5d98dff",
            "Ridges",
            GRANITE,
            vec![range(mountains.into(), 0.7.into(), Value::Null)],
        ),
    ];

    let cave_carvers = vec![
        json!({
            "key": "bf7979b5-3b58-4793-a576-6a9856982068",
            "name": "Caverns",
            "enabled": true,
            "shape": "rooms",
            "seed": 6006,
            "style": "fbm",
            "feature_size": 64.0,
            "vertical_stretch": 0.67,
            "octaves": 3,
            "roughness": 0.5,
            "lacunarity": 2.0,
            "warp_strength": 16.0,
            "warp_size": 128.0,
            "warp_octaves": 2,
            "openness": curve(
                "depth",
                &[
                    (0.0, 0.0.into()),
                    (16.0, 0.35.into()),
                    (
                        112.0,
                        curve(continents, &[(-0.2, 0.0.into()), (0.2, 0.35.into())]),
                    ),
                    (128.0, 0.0.into()),
                ],
            ),
        }),
        json!({
            "key": "7853c78b-47cb-46f5-be06-42359115ba2e",
            "name": "Tunnels",
            "enabled": true,
            "shape": "tunnels",
            "seed": 7007,
            "feature_size": 96.0,
            "vertical_stretch": 1.0,
            "octaves": 2,
            "roughness": 0.5,
            "lacunarity": 2.0,
            "warp_strength": 0.0,
            "warp_size": 64.0,
            "warp_octaves": 1,
            "width": curve(
                "height",
                &[
                    (-200.0, 0.0.into()),
                    (-150.0, 3.0.into()),
                    (40.0, 3.0.into()),
                    (60.0, 0.0.into()),
                ],
            ),
        }),
        json!({
            "key": "f33c039c-37f0-448b-baf2-21c34df8a757",
            "name": "Fissures",
            "enabled": true,
            "shape": "fissures",
            "seed": 8008,
            "feature_size": 48.0,
            "vertical_stretch": 3.0,
            "octaves": 2,
            "roughness": 0.4,
            "lacunarity": 2.5,
            "warp_strength": 0.0,
            "warp_size": 32.0,
            "warp_octaves": 1,
            "width": curve(
                "depth",
                &[
                    (0.0, curve("slope", &[(20.0, 0.0.into()), (40.0, 1.5.into())])),
                    (8.0, 1.5.into()),
                    (64.0, 1.5.into()),
                    (80.0, 0.0.into()),
                ],
            ),
        }),
    ];

    let water = json!({
        "enabled": true,
        "material": WATER,
        "river_start": 20000.0,
        "river_width": 16.0,
        "width_exponent": 0.5,
        "river_depth": 4.0,
        "depth_exponent": 0.4,
        "min_width": 1.0,
        "max_width": 48.0,
        "freeboard": 0.5,
        "smoothing": 2,
        "meander": 1.5,
        "meander_length": 14.0,
        "min_meander_length": 24.0,
        "meander_slope": 0.02,
        "lake_min_depth": 2.0,
        "lake_min_area": 64.0,
    });

    let position = |x: f64, z: f64| json!({ "x": x, "z": z });
    let water_guides = vec![
        json!({
            "key": "cf351acd-1504-4cfd-8479-1c0fbd14140e",
            "name": "Spring",
            "enabled": true,
            "guide": "source",
            "position": position(300.5, -420.0),
            "area": 5000.0,
        }),
        json!({
            "key": "c7f73ec2-41ff-4ef7-a4d4-9c87578b907b",
            "name": "Canal",
            "enabled": true,
            "guide": "path",
            "points": [
                position(-600.0, 100.0),
                position(-450.0, 180.0),
                position(-300.0, 160.0),
            ],
            "width": 6.0,
            "depth": 3.0,
            "flow": 2000.0,
        }),
        json!({
            "key": "8d12882e-c632-43df-a2a5-884cc125681c",
            "name": "Tarn",
            "enabled": true,
            "guide": "lake",
            "outline": [
                position(600.0, 600.0),
                position(700.0, 600.0),
                position(700.0, 680.0),
                position(620.0, 700.0),
            ],
            "depth": 5.0,
            "level": 42.0,
        }),
        json!({
            "key": "8ae3f05c-0630-4fc3-a231-8ed45b1d4acd",
            "name": "Pond",
            "enabled": true,
            "guide": "lake",
            "outline": [
                position(-200.0, -200.0),
                position(-150.0, -200.0),
                position(-170.0, -150.0),
            ],
            "depth": 2.0,
            "level": null,
        }),
    ];

    json!({
        "base_height": 4.0,
        "base_material": STONE,
        "seed": "9e3779b97f4a7c15",
        "sea_level": 0.0,
        "rectangle": {
            "from": { "x": -2048, "z": -2048 },
            "to": { "x": 2048, "z": 2048 },
        },
        "fill": "floor",
        "fill_height": -40.0,
        "fill_margin": 256.0,
        "noise_fields": noise_fields,
        "painted_maps": painted_maps,
        "stack": stack,
        "soil_layers": soil_layers,
        "material_rules": material_rules,
        "cave_carvers": cave_carvers,
        "water": water,
        "water_guides": water_guides,
        "mygame:note": "Every feature on",
    })
}

/// Returns a points curve over `input` that doesn't repeat, through
/// `points`, each an input and a value.
fn curve(input: impl Into<Value>, points: &[(f64, Value)]) -> Value {
    points_curve(input, points, false)
}

/// Returns a points curve over `input` through `points`, each an input and
/// a value, repeating as `repeat` says.
fn points_curve(input: impl Into<Value>, points: &[(f64, Value)], repeat: bool) -> Value {
    let points: Vec<Value> = points
        .iter()
        .map(|(input, value)| json!({ "input": input, "value": value }))
        .collect();
    json!({ "input": input.into(), "points": points, "repeat": repeat })
}

/// Returns the input that reads `reading` of the map cue `cue`.
fn cue_reading(cue: &str, reading: &str) -> Value {
    json!({ "cue": cue, "reading": reading })
}

/// Returns a map cue.
fn cue(key: &str, name: &str, colour: [u8; 3], slot: u8) -> Value {
    json!({ "key": key, "name": name, "colour": colour, "slot": slot })
}

/// Returns a range condition over `input`, whose ends are `null` where
/// it's open.
fn range(input: Value, from: Value, to: Value) -> Value {
    json!({ "condition": "range", "input": input, "from": from, "to": to })
}

/// Returns a soil layers condition.
fn in_soil(soil_layers: &[&str], base: bool) -> Value {
    json!({
        "condition": "soil_layers",
        "soil_layers": soil_layers,
        "base": base,
    })
}

/// Returns a nearest water condition.
fn near(water: &[&str]) -> Value {
    json!({ "condition": "nearest_water", "water": water })
}

/// Returns a chance condition.
fn chance(chance: Value) -> Value {
    json!({ "condition": "chance", "chance": chance })
}

/// Returns the directory that holds every fixture, in the package of this
/// crate, so that it resolves from any crate that depends on this one.
pub fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures")
}

/// Returns the directory of the fixture `name`.
pub fn fixture_dir(name: &str) -> PathBuf {
    fixtures_dir().join(name)
}

/// Reads every file of the fixture `name` from disk.
pub fn read_fixture(name: &str) -> WrittenFiles {
    let dir = fixture_dir(name);
    let mut files = WrittenFiles::new();
    files.insert(
        "manifest.json".into(),
        std::fs::read(dir.join("manifest.json")).unwrap(),
    );
    if let Ok(objects) = std::fs::read_dir(dir.join("objects")) {
        for object in objects {
            let object = object.unwrap();
            let name = object.file_name().into_string().unwrap();
            files.insert(
                format!("objects/{name}"),
                std::fs::read(object.path()).unwrap(),
            );
        }
    }
    files
}
