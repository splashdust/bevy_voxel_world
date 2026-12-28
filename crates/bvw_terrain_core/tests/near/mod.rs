//! A voxel's depth below a cave and height above a cave, worked out from
//! each voxel alone or a chunk at a time, for the materials' tests.

#![allow(dead_code)]

use bvw_terrain_core::caves::{CaveColumn, CaveInputs, Caves, ChunkCaves};
use bvw_terrain_core::column::{KeptColumn, fixed};
use bvw_terrain_core::materials::{ColumnView, Materials, NearCaves};
use bvw_terrain_core::surface::Surface;

/// Returns the kept inputs of the column `at`: its built-in values, and its
/// kept noise fields in voxels' units, the fill column's beyond the
/// rectangle.
pub fn kept_inputs(surface: &Surface, at: [i32; 2]) -> (KeptColumn, Vec<f64>) {
    match surface
        .contains(at.map(i64::from))
        .then(|| surface.column(at))
        .flatten()
    {
        Some(values) => (
            values.kept,
            values
                .kept_fields
                .iter()
                .map(|steps| fixed::value(*steps, fixed::FIELD))
                .collect(),
        ),
        None => (
            surface.fill_column(),
            vec![0.0; surface.kept_inputs().len()],
        ),
    }
}

/// Returns the depth below a cave and the height above a cave of the voxel
/// at `position`, of the column whose materials `view` holds, scanned from
/// it alone with each voxel's carving worked out alone, and with `tested`
/// told each height a scan tests.
pub fn alone_counted(
    materials: &Materials,
    caves: &Caves,
    surface: &Surface,
    view: ColumnView<'_>,
    position: [i32; 3],
    tested: &mut dyn FnMut(i32),
) -> NearCaves {
    let [x, y, z] = position;
    let (kept, fields) = kept_inputs(surface, [x, z]);
    let column = CaveColumn {
        surface: kept.surface(),
        slope: kept.slope(),
        fields: &fields,
        kept: caves.kept_inputs(),
    };
    materials.near_caves(view, y, &mut |at| {
        tested(at);
        caves.carves(&column, [x, at, z])
    })
}

/// Returns the depth below a cave and the height above a cave of the voxel
/// at `position` alone: see [`alone_counted`].
pub fn alone(
    materials: &Materials,
    caves: &Caves,
    surface: &Surface,
    view: ColumnView<'_>,
    position: [i32; 3],
) -> NearCaves {
    alone_counted(materials, caves, surface, view, position, &mut |_| {})
}

/// Returns the depth below a cave and the height above a cave of the
/// voxels at heights `ys` of the sample column `sample` of the chunk at
/// `level` whose minimum corner is `min`, worked out down the column, as
/// the generator works them out: from `chunk`, the chunk's caves, worked
/// out over `inputs`, and each voxel past the chunk's samples alone.
#[allow(clippy::too_many_arguments)]
pub fn in_chunk(
    materials: &Materials,
    caves: &Caves,
    inputs: &CaveInputs,
    chunk: &ChunkCaves,
    level: u8,
    min: [i32; 3],
    sample: [usize; 2],
    view: ColumnView<'_>,
    ys: &[i32],
) -> Vec<NearCaves> {
    let mut near = vec![NearCaves::NONE; ys.len()];
    materials.column_near_caves(
        view,
        ys,
        &mut |y| caves.carves_in_column(chunk, inputs, level, min, sample, y),
        &mut near,
    );
    near
}
