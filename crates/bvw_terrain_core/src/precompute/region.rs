//! Precomputing a region
//!
//! This module samples the cells of a region of columns and encodes its part.
//! At level 0 it also computes exact bounds for each chunk column.

use bvw_world_file::Compression;
use bvw_world_file::part_index::ColumnsKey;
use bvw_world_file::precomputed_terrain::column_planes::{
    BuiltInPlane, ColumnPlanes, PlaneName,
};
use bvw_world_file::precomputed_terrain::{CueReading, Plane};
use glam::{IVec2, UVec2};

use super::TOP_LEVEL;
use super::pass::PassResult;
use crate::column::{Clamped, KeptColumn, fixed};
use crate::cue_map::PaintedMaps;
use crate::materials::Materials;
use crate::settings::{Fill, Rectangle, TerrainSettings, WaterKind};
use crate::surface::Surface;

/// The columns a chunk column spans on a side at level 0.
pub(super) const CHUNK: i64 = 32;

/// What a run works from once its input is checked: the settings made
/// ready, the rectangle and every region of columns to work out.
pub(super) struct Job {
    pub surface: Surface,
    pub materials: Materials,
    pub region_edge: u32,
    /// The terrain rectangle, `from` and `to`, within the columns an `i32`
    /// holds.
    pub rectangle: [[i64; 2]; 2],
    /// The fill's own bounds on a chunk column across the rectangle's edge.
    pub fill: FillBounds,
    /// The results of the passes over the whole world, in stage order,
    /// which the columns read.
    pub passes: Vec<PassResult>,
}

/// What the fill beyond the rectangle adds to a chunk column's bounds.
#[derive(Clone, Copy, Debug)]
pub(super) enum FillBounds {
    /// A floor: its kept surface, in 1/256 voxel, its base top, in whole
    /// voxels, rounded down, and the sea level in 1/256 voxel where the
    /// floor is under the sea.
    Floor {
        surface: i32,
        base_top: i32,
        sea: Option<i32>,
    },
    /// Nothing: no ground.
    Nothing,
}

/// A chunk column's exact bounds over its columns within the rectangle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Exact {
    /// The highest kept surface, in 1/256 voxel.
    pub highest: i32,
    /// The lowest kept surface, in 1/256 voxel.
    pub lowest: i32,
    /// The lowest base top, in whole voxels, rounded down: exact before
    /// it's rounded, since rounding down keeps the order.
    pub base_top: i32,
    /// The highest water level, in 1/256 voxel: none where every column is
    /// dry.
    pub highest_water: Option<i32>,
    /// The lowest water level, in 1/256 voxel: none where any column is
    /// dry.
    pub lowest_water: Option<i32>,
}

impl Exact {
    /// Returns the bounds of the one column `kept`, whose base top is
    /// `base_top`.
    pub fn of(kept: &KeptColumn, base_top: i32) -> Self {
        let water = kept.own_water_level();
        Self {
            highest: kept.surface,
            lowest: kept.surface,
            base_top,
            highest_water: water,
            lowest_water: water,
        }
    }

    /// Returns the bounds over both.
    pub fn join(self, other: Self) -> Self {
        Self {
            highest: self.highest.max(other.highest),
            lowest: self.lowest.min(other.lowest),
            base_top: self.base_top.min(other.base_top),
            highest_water: self.highest_water.max(other.highest_water),
            lowest_water: self
                .lowest_water
                .zip(other.lowest_water)
                .map(|(a, b)| a.min(b)),
        }
    }
}

/// What working out one region of columns gives.
pub(super) struct RegionOutput {
    /// The part, compressed.
    pub bytes: Vec<u8>,
    /// The kept values clamped in its cells within the rectangle.
    pub clamped: Clamped,
    /// How many of its cells were worked out: those within the rectangle.
    pub worked_out: u32,
    /// At level 0, each of its chunk columns' exact bounds, in rows along
    /// x, or none where a chunk column has no column within the rectangle.
    pub chunk_columns: Vec<Option<Exact>>,
}

impl Job {
    /// Returns the job of checked `settings`, with `materials` made from
    /// them, at `region_edge`, whose value maps read the cells `maps` holds.
    pub fn new(
        settings: &TerrainSettings,
        maps: &PaintedMaps,
        region_edge: u32,
        passes: Vec<PassResult>,
    ) -> Self {
        let mut surface = Surface::with_painted_maps(settings, maps);
        for pass in &passes {
            if let Some(result) = pass.stream_power() {
                surface
                    .set_stream_power(result.step, std::sync::Arc::clone(&result.change));
            }
            if let Some(result) = pass.rivers() {
                surface.set_rivers_change(result.surface_change(settings));
            }
        }
        let materials = Materials::new(settings);
        let rectangle = within_i32(&settings.rectangle);
        let fill = match settings.fill {
            Fill::Floor => {
                let column = KeptColumn::fill(settings);
                let fields = vec![0.0; materials.kept_inputs().len()];
                let base_top = materials.base_top_of(
                    &column,
                    &fields,
                    (&mut Vec::new(), &mut Vec::new()),
                );
                FillBounds::Floor {
                    surface: column.surface,
                    base_top: floor_voxels(base_top),
                    sea: column.own_water_level(),
                }
            }
            Fill::None => FillBounds::Nothing,
        };
        Self {
            surface,
            materials,
            region_edge,
            rectangle,
            fill,
            passes,
        }
    }

    /// Works out the region of columns `key`.
    pub fn region(&self, key: ColumnsKey) -> RegionOutput {
        let edge = self.region_edge;
        let cells = edge as usize * edge as usize;
        let steps: Vec<_> = self
            .surface
            .kept_inputs()
            .iter()
            .map(|input| input.step())
            .collect();
        let fields = steps.len();
        let fill = self.surface.fill_column();
        let mut columns = vec![fill; cells];
        let mut field_values = vec![0; cells * fields];
        let mut clamped = Clamped::default();
        let level_zero = key.level == 0;
        let per_side = (i64::from(edge) / CHUNK) as usize;
        let mut chunk_columns: Vec<Option<Exact>> = match level_zero {
            true => vec![None; per_side * per_side],
            false => Vec::new(),
        };
        let mut values = vec![0.0; fields];
        let mut scratch = (Vec::new(), Vec::new());
        let origin = key
            .position
            .to_array()
            .map(|along| i64::from(along) * i64::from(edge));
        let worked_out = self.surface.work_out_cells(
            origin,
            key.level,
            [edge, edge],
            &mut |_| {},
            &mut |[i, j], mut kept, kept_fields, counted| {
                let column = [0, 1]
                    .map(|axis| origin[axis] + (i64::from([i, j][axis]) << key.level));
                for pass in &self.passes {
                    pass.apply(column, &mut kept);
                }
                let at = j as usize * edge as usize + i as usize;
                columns[at] = kept;
                field_values[at * fields..(at + 1) * fields].copy_from_slice(kept_fields);
                clamped.add(counted);
                if level_zero {
                    for ((value, kept), &step) in
                        values.iter_mut().zip(kept_fields).zip(&steps)
                    {
                        *value = fixed::value(*kept, step);
                    }
                    let (numbers, possible) = &mut scratch;
                    let base_top = floor_voxels(self.materials.base_top_of(
                        &kept,
                        &values,
                        (numbers, possible),
                    ));
                    let exact = Exact::of(&kept, base_top);
                    let chunk = (j as usize / 32) * per_side + i as usize / 32;
                    let slot = &mut chunk_columns[chunk];
                    *slot = Some(slot.map_or(exact, |slot| slot.join(exact)));
                }
            },
        );
        if !level_zero {
            self.river_cells(
                key,
                (&mut columns, &mut field_values, &mut clamped),
                &mut Vec::new(),
            );
        }
        let bytes =
            Compression::Deflate.compress(self.planes(&columns, &field_values).encode());
        RegionOutput {
            bytes,
            clamped,
            worked_out,
            chunk_columns,
        }
    }

    /// Puts in the cells of the coarse region `key` that a river runs
    /// through the river's column, in place of their minimum corners':
    /// worked out alone at level 0, with its offset within the cell.
    fn river_cells(
        &self,
        key: ColumnsKey,
        (columns, field_values, clamped): (&mut [KeptColumn], &mut [i32], &mut Clamped),
        scratch: &mut Vec<i32>,
    ) {
        let Some(rivers) = self.passes.iter().find_map(PassResult::rivers) else {
            return;
        };
        let edge = i64::from(self.region_edge);
        let fields = self.surface.kept_inputs().len();
        let origin = key.position.to_array().map(|along| i64::from(along) * edge);
        let stride = 1i64 << key.level;
        let [from, to] = self.rectangle;
        let least = origin.map(|along| along >> key.level);
        let most = least.map(|along| along + edge - 1);
        for (cell, column) in rivers.river_cells_within(key.level, least, most) {
            let [i, j] = [0, 1].map(|axis| cell[axis] * stride - origin[axis]);
            let corner = [cell[0] * stride, cell[1] * stride];
            // A cell whose minimum corner lies beyond the rectangle holds
            // the fill column.
            if !(0..2).all(|axis| from[axis] <= corner[axis] && corner[axis] < to[axis]) {
                continue;
            }
            let at =
                (j >> key.level) as usize * edge as usize + (i >> key.level) as usize;
            let mut found = false;
            self.surface.work_out_cells(
                column,
                0,
                [1, 1],
                &mut |_| {},
                &mut |_, mut kept, kept_fields, counted| {
                    for pass in &self.passes {
                        pass.apply(column, &mut kept);
                    }
                    kept.river_offset =
                        [0, 1].map(|axis| (column[axis] - corner[axis]) as i32);
                    columns[at] = kept;
                    scratch.clear();
                    scratch.extend_from_slice(kept_fields);
                    field_values[at * fields..(at + 1) * fields].copy_from_slice(scratch);
                    clamped.add(counted);
                    found = true;
                },
            );
            debug_assert!(found, "a river column lies within the rectangle");
        }
    }

    /// Returns the exact bounds of each chunk column of the level-0 region
    /// of columns `key`, as [`region`](Self::region) gives them, from its
    /// decoded `planes`, or none where they lack a plane these settings'
    /// columns keep.
    pub fn chunk_columns_of(
        &self,
        key: ColumnsKey,
        planes: &ColumnPlanes,
    ) -> Option<Vec<Option<Exact>>> {
        let edge = self.region_edge;
        let per_side = (i64::from(edge) / CHUNK) as usize;
        let built_in = |name| planes.plane(&PlaneName::BuiltIn(name));
        let surface = built_in(BuiltInPlane::Surface)?;
        let slope = built_in(BuiltInPlane::Slope)?;
        let distance = built_in(BuiltInPlane::DistanceToWater)?;
        let kind = built_in(BuiltInPlane::WaterKind)?;
        let level = built_in(BuiltInPlane::WaterLevel)?;
        let flow = built_in(BuiltInPlane::Flow)?;
        let shield = [
            built_in(BuiltInPlane::CaveShieldFrom)?,
            built_in(BuiltInPlane::CaveShieldTo)?,
        ];
        let fields: Vec<&Plane> = plane_names(&self.surface)
            .iter()
            .map(|name| planes.plane(name))
            .collect::<Option<_>>()?;
        let origin = key
            .position
            .to_array()
            .map(|along| i64::from(along) * i64::from(edge));
        let [from, to] = self.rectangle;
        let mut chunk_columns = vec![None; per_side * per_side];
        let steps: Vec<_> = self
            .surface
            .kept_inputs()
            .iter()
            .map(|input| input.step())
            .collect();
        let mut values = vec![0.0; fields.len()];
        let mut scratch = (Vec::new(), Vec::new());
        for j in 0..edge {
            for i in 0..edge {
                let column = [origin[0] + i64::from(i), origin[1] + i64::from(j)];
                if !(0..2)
                    .all(|axis| from[axis] <= column[axis] && column[axis] < to[axis])
                {
                    continue;
                }
                let place = UVec2::new(i, j);
                let kept = KeptColumn {
                    surface: surface.value(place)?,
                    slope: slope.value(place)?,
                    distance_to_water: distance.value(place)?,
                    nearest_water: match kind.value(place)? {
                        1 => Some(WaterKind::Sea),
                        2 => Some(WaterKind::Lake),
                        3 => Some(WaterKind::River),
                        _ => None,
                    },
                    water_level: level.value(place),
                    flow: flow.value(place)?,
                    cave_shield: shield[0]
                        .value(place)
                        .zip(shield[1].value(place))
                        .map(|(a, b)| [a, b]),
                    river_offset: [0, 0],
                };
                for ((value, plane), &step) in values.iter_mut().zip(&fields).zip(&steps)
                {
                    *value = fixed::value(plane.value(place)?, step);
                }
                let (numbers, possible) = &mut scratch;
                let base_top = floor_voxels(self.materials.base_top_of(
                    &kept,
                    &values,
                    (numbers, possible),
                ));
                let exact = Exact::of(&kept, base_top);
                let chunk = (j as usize / 32) * per_side + i as usize / 32;
                let slot = &mut chunk_columns[chunk];
                *slot = Some(slot.map_or(exact, |slot: Exact| slot.join(exact)));
            }
        }
        Some(chunk_columns)
    }

    /// Returns the planes of a region of columns whose cells hold `columns`
    /// and, cell by cell, the kept noise fields and value maps
    /// `field_values`.
    fn planes(&self, columns: &[KeptColumn], field_values: &[i32]) -> ColumnPlanes {
        let edge = self.region_edge;
        let size = UVec2::splat(edge);
        let present = |value: fn(&KeptColumn) -> i32| {
            Plane::present(size, columns.iter().map(value).collect())
        };
        let may_be_absent = |value: fn(&KeptColumn) -> Option<i32>| {
            Plane::new(size, columns.iter().map(value).collect())
        };
        let mut planes: Vec<(PlaneName, Plane)> = BuiltInPlane::ALL
            .into_iter()
            .map(|name| {
                let plane = match name {
                    BuiltInPlane::Surface => present(|column| column.surface),
                    BuiltInPlane::Slope => present(|column| column.slope),
                    BuiltInPlane::DistanceToWater => {
                        present(|column| column.distance_to_water)
                    }
                    BuiltInPlane::WaterKind => {
                        present(|column| match column.nearest_water {
                            None => 0,
                            Some(WaterKind::Sea) => 1,
                            Some(WaterKind::Lake) => 2,
                            Some(WaterKind::River) => 3,
                        })
                    }
                    BuiltInPlane::WaterLevel => {
                        may_be_absent(|column| column.water_level)
                    }
                    BuiltInPlane::Flow => present(|column| column.flow),
                    BuiltInPlane::CaveShieldFrom => {
                        may_be_absent(|column| column.cave_shield.map(|range| range[0]))
                    }
                    BuiltInPlane::CaveShieldTo => {
                        may_be_absent(|column| column.cave_shield.map(|range| range[1]))
                    }
                    BuiltInPlane::RiverOffsetX => {
                        present(|column| column.river_offset[0])
                    }
                    BuiltInPlane::RiverOffsetZ => {
                        present(|column| column.river_offset[1])
                    }
                    _ => unreachable!("version 0 writes its ten built-in planes"),
                };
                (PlaneName::BuiltIn(name), plane)
            })
            .collect();
        let names = plane_names(&self.surface);
        let count = names.len();
        for (place, name) in names.into_iter().enumerate() {
            let values = field_values
                .iter()
                .skip(place)
                .step_by(count)
                .copied()
                .collect();
            planes.push((name, Plane::present(size, values)));
        }
        ColumnPlanes::new(edge, planes)
    }
}

/// Returns the names of the planes of the inputs `surface`'s columns keep,
/// in the order of [`Surface::kept_inputs`]: its noise fields', then its
/// value maps'.
pub(super) fn plane_names(surface: &Surface) -> Vec<PlaneName> {
    let fields = surface
        .kept_fields()
        .iter()
        .map(|key| PlaneName::Field(key.to_string()));
    let cues = surface
        .kept_cue_readings()
        .into_iter()
        .map(|(cue, reading)| {
            PlaneName::CueReading(CueReading {
                cue: cue.to_string(),
                reading: reading.name().to_owned(),
            })
        });
    let maps = surface
        .kept_value_maps()
        .iter()
        .map(|key| PlaneName::ValueMap(key.to_string()));
    fields.chain(cues).chain(maps).collect()
}

/// Returns every region of columns that meets `rectangle`, at every level,
/// level 0 first, each level in rows along x.
pub(super) fn regions(rectangle: [[i64; 2]; 2], region_edge: u32) -> Vec<ColumnsKey> {
    let mut regions = Vec::new();
    if rectangle[0][0] < rectangle[1][0] && rectangle[0][1] < rectangle[1][1] {
        for level in 0..=TOP_LEVEL {
            let span = i64::from(region_edge) << level;
            let [x, z] = [0, 1].map(|axis| {
                let first = rectangle[0][axis].div_euclid(span);
                let last = (rectangle[1][axis] - 1).div_euclid(span);
                first..=last
            });
            for rz in z {
                for rx in x.clone() {
                    let position = [rx, rz].map(|along| (along << level) as i32);
                    regions.push(ColumnsKey {
                        position: IVec2::from_array(position),
                        level,
                    });
                }
            }
        }
    }
    regions
}

/// Returns the columns of `rectangle` an `i32` holds: its `from` and `to`
/// along x and z.
pub(super) fn within_i32(rectangle: &Rectangle) -> [[i64; 2]; 2] {
    let within = |value: i64| value.clamp(i64::from(i32::MIN), i64::from(i32::MAX) + 1);
    [
        [within(rectangle.from.x), within(rectangle.from.z)],
        [within(rectangle.to.x), within(rectangle.to.z)],
    ]
}

/// Returns `height` rounded down to a whole voxel, as an `i32`: −∞ and NaN,
/// which bound nothing from below, as `i32::MIN`.
pub(super) fn floor_voxels(height: f64) -> i32 {
    match height.is_nan() {
        true => i32::MIN,
        false => height.floor() as i32,
    }
}
