use std::collections::BTreeMap;

use bevy::prelude::*;
use bvw_world_file::{
    Compression, ObjectHash, ObjectRef,
    directory::MANIFEST_PATH,
    manifest::{Manifest, SectionContent},
    part_index::{ColumnsIndex, ColumnsKey},
    precomputed_terrain::{
        PlaneLists,
        column_planes::{BuiltInPlane, ColumnPlanes, PlaneName},
    },
};

use super::terrain_lod::TERRAIN_LOD_CAMERA;

pub(super) const DIRECTORY: &str = "terrain-streaming";
pub(super) const COLUMNS_ID: u64 = 3;
pub(super) const MATERIALS: &[u8] =
    include_bytes!("../../../bvw_terrain_core/benches/reference/materials.json");
pub(super) const REFERENCES: [(&str, &[u8]); 2] = [
    (
        "bar-weight",
        include_bytes!("../../../bvw_terrain_core/benches/reference/bar-weight.json"),
    ),
    (
        "full",
        include_bytes!("../../../bvw_terrain_core/benches/reference/full.json"),
    ),
];

pub(super) struct ReferenceWorld {
    pub name: &'static str,
    pub top: f32,
}

pub(super) fn writer(bytes: &[u8], material_bytes: &[u8]) -> String {
    // Frame each input independently so changing the boundary between two
    // different inputs also changes the hash.
    let mut key = Vec::new();
    for input in [bytes, material_bytes, env!("CARGO_PKG_VERSION").as_bytes()] {
        key.extend_from_slice(&(input.len() as u64).to_le_bytes());
        key.extend_from_slice(input);
    }
    format!("bvw_terrain streaming ({})", ObjectHash::of(&key))
}

/// Visits the exact files of a matching cache revision and reads its camera top.
/// Missing or invalid objects make the entire revision unusable.
pub(super) fn cached_world(
    read: impl Fn(&str) -> Option<Vec<u8>>,
    writer: &str,
    mut store: impl FnMut(&str, Vec<u8>),
) -> Option<f32> {
    let manifest_bytes = read(MANIFEST_PATH)?;
    let manifest = Manifest::parse(&manifest_bytes).ok()?;
    if manifest.writer() != Some(writer) {
        return None;
    }
    let columns = manifest.section(COLUMNS_ID)?;
    let SectionContent::Keyed { index, .. } = columns.content() else {
        return None;
    };
    let read_object = |path: &str, object: &ObjectRef| {
        let bytes = read(path)?;
        object.verify(&bytes).ok()?;
        Some(bytes)
    };
    let index_path = index.index_path();
    let index_bytes = read_object(&index_path, index)?;
    let index = ColumnsIndex::parse(&index_bytes).ok()?;
    let edge = manifest.region_edge() as i32;
    let camera = TERRAIN_LOD_CAMERA.at.as_ivec3().xz();
    let camera_key = ColumnsKey {
        position: IVec2::new(camera.x.div_euclid(edge), camera.y.div_euclid(edge)),
        level: 0,
    };
    let camera_path = index.get(&camera_key)?.part_path();
    let local = UVec2::new(
        camera.x.rem_euclid(edge) as u32,
        camera.y.rem_euclid(edge) as u32,
    );
    let lists = PlaneLists::read(columns).ok()?;
    let mut objects: BTreeMap<_, _> = index
        .parts()
        .map(|(_, object)| (object.part_path(), object))
        .collect();
    for section in manifest.sections() {
        match section.content() {
            SectionContent::Unkeyed(object) => {
                objects.insert(object.part_path(), *object);
            }
            SectionContent::Keyed { .. } if section.id() == COLUMNS_ID => {}
            SectionContent::Keyed { .. } => return None,
        }
    }
    let mut top = None;
    for (path, object) in objects {
        let bytes = read_object(&path, &object)?;
        if path == camera_path {
            let decoded = Compression::Deflate
                .decompress(bytes.clone(), usize::MAX)
                .ok()?;
            let planes = ColumnPlanes::decode(&decoded, edge as u32, &lists).ok()?;
            let value = |plane| planes.plane(&PlaneName::BuiltIn(plane))?.value(local);
            let ground = value(BuiltInPlane::Surface)?;
            // The water plane can name nearby water where the column is dry.
            let water = (value(BuiltInPlane::DistanceToWater) == Some(0))
                .then(|| value(BuiltInPlane::WaterLevel))
                .flatten();
            top = Some(ground.max(water.unwrap_or(ground)) as f32 / 256.0);
        }
        store(&path, bytes);
    }
    store(&index_path, index_bytes);
    store(MANIFEST_PATH, manifest_bytes);
    top
}
