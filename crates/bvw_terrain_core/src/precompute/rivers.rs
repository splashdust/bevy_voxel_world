//! Precomputing rivers and lakes
//!
//! This module runs the water pass on the finished surface, including erosion
//! and the fill margin. [`inputs`](RiversPass::inputs) hashes that surface,
//! sea level, water settings and guides, the terrain rectangle and the fill
//! with its height. Soil layers, material rules and caves do not affect the
//! pass.
//!
//! At each LOD level, [`region`](RiversResult::region) hashes the surface
//! change, water level, nearest water kind and level, flow, distance to water
//! and cave shield. It also includes the river column of each coarse cell.
//! Only regions where these inputs change need another run.

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use bvw_world_file::part_index::ColumnsKey;
use bvw_world_file::precomputed_terrain::column_planes::{BuiltInPlane, PlaneName};
use glam::UVec2;

use super::inputs::{InputsHash, Writing};
use super::pass::PassResult;
use super::region::within_i32;
use super::result::PrecomputedTerrain;
use crate::Bound;
use crate::column::KeptColumn;
use crate::column::fixed;
use crate::cue_map::PaintedMaps;
use crate::rivers::{self, Input, Water};
use crate::settings::{Fill, TerrainSettings, WaterKind};
use crate::surface::Surface;

/// How many columns a side of a block of the surface sampled together is.
const BLOCK: usize = 128;

/// The rivers and lakes pass.
#[derive(Clone, Debug)]
pub(crate) struct RiversPass {
    settings: Arc<TerrainSettings>,
    /// The rectangle's width and depth in columns.
    size: [usize; 2],
}

/// What the pass gives: the change to the surface over the rectangle's
/// columns, which is what's kept, and, when this run worked it out or put it
/// back from the stored columns, the rest of what it leaves.
#[derive(Clone, Debug)]
pub struct RiversResult {
    /// The rectangle's width and depth in columns.
    pub(crate) size: [usize; 2],
    /// The change to the surface in 1/256 voxel, in rows along x.
    pub(crate) change: Arc<Vec<i32>>,
    /// The rest, held in memory only: none for a result decoded from a kept
    /// result, which holds the change alone, until it's
    /// [put back](Self::with_water_from) from the stored columns.
    pub(crate) water: Option<Arc<Water>>,
    /// The min/max pyramid of what the pass left, built once when it
    /// finished: none for a result decoded from a kept result.
    pub(crate) pyramid: Option<Arc<rivers::Pyramid>>,
    /// The rectangle's first column, within the columns an `i32` holds.
    pub(crate) from: [i64; 2],
    /// The river column of each coarse cell a river runs through, built
    /// when first asked for.
    cells: Arc<OnceLock<RiverCells>>,
    surface: Option<Arc<Vec<i32>>>,
    sea: Option<i32>,
    preview_inputs: Option<PreviewInputs>,
    stored_ground: Option<Arc<StoredGround>>,
}

/// Settings and cells that a preview can compare independently of the
/// earlier stream power results the live handle tracks.
#[derive(Clone, Copy, Debug)]
struct PreviewInputs {
    settings: InputsHash,
    painted: InputsHash,
}

impl PreviewInputs {
    fn new(settings: &TerrainSettings, maps: &PaintedMaps) -> Self {
        Self {
            settings: settings_inputs(settings),
            painted: super::inputs::rivers(settings, &[], maps),
        }
    }

    fn matches(self, settings: &TerrainSettings, maps: &PaintedMaps) -> bool {
        self.settings == settings_inputs(settings)
            && self.painted == super::inputs::rivers(settings, &[], maps)
    }
}

/// Ground readings from stored columns whose change plane is unavailable.
#[derive(Debug)]
struct StoredGround {
    slopes: Vec<i32>,
    heights: Bound,
}

/// Returns the rivers and lakes pass of `settings`: none with water
/// disabled.
pub(crate) fn pass(settings: &TerrainSettings) -> Option<RiversPass> {
    settings.water.enabled.then(|| RiversPass {
        settings: Arc::new(settings.clone()),
        size: size_of(settings),
    })
}

/// Returns the rectangle's width and depth in columns, the columns an `i32`
/// holds.
fn size_of(settings: &TerrainSettings) -> [usize; 2] {
    let [from, to] = within_i32(&settings.rectangle);
    [0, 1].map(|axis| usize::try_from(to[axis] - from[axis]).unwrap_or(0))
}

impl RiversPass {
    /// Returns how many steps it works in.
    pub fn steps(&self) -> usize {
        rivers::STEPS
    }

    /// Returns the hash of what it reads, given the results of the passes
    /// before it, `earlier`: see [`super::inputs::rivers`].
    pub fn inputs(&self, earlier: &[&PassResult], maps: &PaintedMaps) -> InputsHash {
        super::inputs::rivers(&self.settings, earlier, maps)
    }

    /// Returns whether `result` fits it, so a run may take it as its kept
    /// result: it's of the rectangle's size, and, unless `dry` is allowed,
    /// holds the water the columns read. A result decoded from a kept result
    /// holds the change alone, so it fits only once its water is put back,
    /// or where `dry` is allowed.
    pub fn fits(&self, result: &RiversResult, dry: bool) -> bool {
        result.size == self.size && (dry || result.water.is_some())
    }

    /// Works it out, given the results of the passes before it and the
    /// cells of the value maps the settings enable, `maps`: samples the
    /// surface on up to `threads` threads, calling `proceed` before each
    /// block of it, then runs its steps, calling `proceed` before each and
    /// within them, and `stepped` after each. Gives none when `proceed`
    /// returns false.
    pub fn work_out(
        &self,
        earlier: &[&PassResult],
        maps: &PaintedMaps,
        threads: usize,
        proceed: &(dyn Fn() -> bool + Sync),
        stepped: &dyn Fn(),
    ) -> Option<RiversResult> {
        let settings = &*self.settings;
        // Only the stack and the fill margin make the surface it reads.
        let mut read = settings.clone();
        read.soil_layers.clear();
        read.material_rules.clear();
        read.cave_carvers.clear();
        let mut surface = Surface::with_painted_maps(&read, maps);
        for result in earlier {
            if let Some(result) = result.stream_power() {
                surface.set_stream_power(result.step, Arc::clone(&result.change));
            }
        }
        let from = within_i32(&settings.rectangle)[0];
        let steps = self.sample(&surface, from, threads, proceed)?;
        let fill_sea = match settings.fill {
            Fill::Floor if settings.fill_height < settings.sea_level => {
                Some(fixed::steps(settings.fill_height, fixed::HEIGHT))
            }
            _ => None,
        };
        let solved = rivers::work_out(
            Input {
                size: self.size,
                origin: from,
                surface: &steps,
                sea_level: settings.sea_level,
                fill_sea,
                water: &settings.water,
                guides: &settings.water_guides,
            },
            &mut || proceed(),
            &mut || stepped(),
        )?;
        let pyramid = rivers::Pyramid::build(from, self.size, &steps, &solved);
        let surface = steps
            .iter()
            .zip(&solved.change)
            .map(|(before, change)| before.saturating_add(*change))
            .collect();
        Some(RiversResult {
            size: self.size,
            change: Arc::new(solved.change),
            water: Some(Arc::new(solved.water)),
            pyramid: Some(Arc::new(pyramid)),
            from,
            cells: Arc::default(),
            surface: Some(Arc::new(surface)),
            sea: Some(fixed::steps(settings.sea_level, fixed::HEIGHT)),
            preview_inputs: Some(PreviewInputs::new(settings, maps)),
            stored_ground: None,
        })
    }

    /// Returns each column's surface in 1/256 voxel in rows along x, worked
    /// out in blocks on up to `threads` threads, each column alone, so the
    /// count changes no bit, or none if `proceed` returns false before a
    /// block.
    fn sample(
        &self,
        surface: &Surface,
        from: [i64; 2],
        threads: usize,
        proceed: &(dyn Fn() -> bool + Sync),
    ) -> Option<Vec<i32>> {
        let [w, h] = self.size;
        let blocks = [w.div_ceil(BLOCK), h.div_ceil(BLOCK)];
        let total = blocks[0] * blocks[1];
        let stopped = AtomicBool::new(false);
        let next = AtomicUsize::new(0);
        let done: Mutex<Vec<(usize, Vec<i32>)>> = Mutex::new(Vec::new());
        let work = || {
            loop {
                let at = next.fetch_add(1, Ordering::Relaxed);
                if at >= total {
                    return;
                }
                if stopped.load(Ordering::Relaxed) || !proceed() {
                    stopped.store(true, Ordering::Relaxed);
                    return;
                }
                let [bx, bz] = [at % blocks[0], at / blocks[0]];
                let size = [(w - bx * BLOCK).min(BLOCK), (h - bz * BLOCK).min(BLOCK)];
                let origin =
                    [from[0] + (bx * BLOCK) as i64, from[1] + (bz * BLOCK) as i64];
                let mut values = vec![0i32; size[0] * size[1]];
                surface.work_out_cells(
                    origin,
                    0,
                    size.map(|along| along as u32),
                    &mut |_| {},
                    &mut |[i, j], kept, _, _| {
                        values[j as usize * size[0] + i as usize] = kept.surface;
                    },
                );
                done.lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .push((at, values));
            }
        };
        let threads = threads.clamp(1, total.max(1));
        if cfg!(target_arch = "wasm32") || threads == 1 {
            work();
        } else {
            std::thread::scope(|scope| {
                for _ in 0..threads {
                    scope.spawn(work);
                }
            });
        }
        if stopped.into_inner() {
            return None;
        }
        let mut steps = vec![0i32; w * h];
        for (at, values) in done
            .into_inner()
            .unwrap_or_else(|poison| poison.into_inner())
        {
            let [bx, bz] = [at % blocks[0], at / blocks[0]];
            let width = (w - bx * BLOCK).min(BLOCK);
            for (row, values) in values.chunks(width).enumerate() {
                let start = (bz * BLOCK + row) * w + bx * BLOCK;
                steps[start..start + width].copy_from_slice(values);
            }
        }
        Some(steps)
    }
}

impl RiversResult {
    /// Returns its kept result's own encoding: see
    /// [`rivers::encode`].
    pub(crate) fn encode(&self) -> Vec<u8> {
        rivers::encode(self.size, &self.change)
    }

    /// Returns the result a kept result's own encoding gives: the change
    /// alone.
    pub(crate) fn decode(bytes: &[u8]) -> Option<Self> {
        let (size, change) = rivers::decode(bytes)?;
        Some(Self {
            size,
            change: Arc::new(change),
            water: None,
            pyramid: None,
            from: [0, 0],
            cells: Arc::default(),
            surface: None,
            sea: None,
            preview_inputs: None,
            stored_ground: None,
        })
    }

    /// Returns its change to the surface as the surface reads it, over the
    /// rectangle from `from`.
    pub(crate) fn surface_change(&self, settings: &TerrainSettings) -> rivers::Change {
        rivers::Change::new(
            within_i32(&settings.rectangle)[0],
            self.size,
            Arc::clone(&self.change),
        )
    }

    /// Returns the kept change at the world coordinates where the pass ran.
    pub fn change(&self) -> rivers::Change {
        rivers::Change::new(self.from, self.size, Arc::clone(&self.change))
    }

    /// Whether the settings and painting still match the inputs of this
    /// result. A result without verified preview inputs cannot match.
    pub fn matches_preview(
        &self,
        settings: &TerrainSettings,
        maps: &PaintedMaps,
    ) -> bool {
        self.preview_inputs
            .is_some_and(|inputs| inputs.matches(settings, maps))
    }

    /// The river column selected by an aligned coarse cell.
    /// Levels outside `1..=TOP_LEVEL` have no selected column.
    pub fn river_column(&self, level: u8, cell: [i64; 2]) -> Option<[i64; 2]> {
        if !(1..=super::TOP_LEVEL).contains(&level) {
            return None;
        }
        let all = self.cells()?.level(level);
        let i = all
            .binary_search_by_key(&(cell[1], cell[0]), |&(z, x, _)| (z, x))
            .ok()?;
        let at = all[i].2;
        Some([
            (at % self.size[0]) as i64 + self.from[0],
            (at / self.size[0]) as i64 + self.from[1],
        ])
    }

    /// Returns water retained by stored columns without a reusable pass.
    pub(crate) fn from_stored_columns(
        terrain: &PrecomputedTerrain,
        maps: &PaintedMaps,
    ) -> Option<Self> {
        let settings = terrain.settings();
        if !settings.water.enabled || !terrain.has_columns() {
            return None;
        }
        let size = size_of(settings);
        let change = vec![0; size[0].checked_mul(size[1])?];
        Self {
            size,
            change: Arc::new(change),
            water: None,
            pyramid: None,
            from: within_i32(&settings.rectangle)[0],
            cells: Arc::default(),
            surface: None,
            sea: None,
            preview_inputs: None,
            stored_ground: None,
        }
        .with_water_from(terrain, maps, true)
    }

    /// Bounds of the ground stored without a kept change plane. This
    /// conservative hull covers the rectangle of the stored columns.
    pub fn stored_ground_bounds(&self) -> Option<Bound> {
        self.stored_ground.as_ref().map(|ground| ground.heights)
    }

    /// The kept surface and slope of a stored column without a change plane.
    pub fn stored_ground(&self, column: [i64; 2]) -> Option<(i32, i32)> {
        let at = self.index(column)?;
        Some((
            self.surface.as_ref()?[at],
            self.stored_ground.as_ref()?.slopes[at],
        ))
    }

    /// The sea level in fixed-point steps when this water was worked out.
    pub fn sea_level(&self) -> Option<i32> {
        self.sea
    }

    /// The finished ground height in fixed-point steps at a column in this result.
    pub fn finished_surface(&self, column: [i64; 2]) -> Option<i32> {
        Some(self.surface.as_ref()?[self.index(column)?])
    }

    /// Bounds the effects of the pass over an inclusive box of columns.
    pub fn bounds(&self, least: [i64; 2], most: [i64; 2]) -> Option<rivers::Bounds> {
        self.pyramid.as_ref()?.bounds(least, most)
    }

    /// The result's world rectangle, from its least column to its exclusive end.
    pub fn rectangle(&self) -> [[i64; 2]; 2] {
        [
            self.from,
            [0, 1].map(|axis| self.from[axis] + self.size[axis] as i64),
        ]
    }

    /// Whether both snapshots share the same finished water and surface.
    pub fn same_snapshot(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.change, &other.change)
            && self
                .surface
                .as_ref()
                .zip(other.surface.as_ref())
                .is_some_and(|(a, b)| Arc::ptr_eq(a, b))
    }

    fn index(&self, column: [i64; 2]) -> Option<usize> {
        let [x, z] = [0, 1].map(|axis| column[axis] - self.from[axis]);
        let [w, h] = self.size;
        (0 <= x && x < w as i64 && 0 <= z && z < h as i64)
            .then(|| z as usize * w + x as usize)
    }

    /// Puts what the pass leaves of the column at `column` in `kept`: its
    /// water, kind, distance, flow and cave shield. A result with no water
    /// leaves the column dry.
    pub fn apply(&self, column: [i64; 2], kept: &mut KeptColumn) {
        let Some(water) = &self.water else {
            return;
        };
        let Some(i) = self.index(column) else {
            return;
        };
        kept.distance_to_water = water.distance[i];
        kept.nearest_water = match water.kind[i] {
            rivers::SEA => Some(WaterKind::Sea),
            rivers::LAKE => Some(WaterKind::Lake),
            rivers::RIVER => Some(WaterKind::River),
            _ => None,
        };
        kept.water_level = (water.level[i] != rivers::NO_WATER).then_some(water.level[i]);
        kept.flow = water.flow[i];
        kept.cave_shield =
            (water.shield[i][0] != rivers::NO_WATER).then_some(water.shield[i]);
    }

    fn cells(&self) -> Option<&RiverCells> {
        let water = self.water.as_ref()?;
        Some(
            self.cells
                .get_or_init(|| RiverCells::build(water, self.size, self.from)),
        )
    }

    /// Returns the hash of what the region of columns `key` reads of the
    /// pass, at its LOD level: for each cell of the region within the
    /// terrain rectangle, at its minimum corner, the change to the surface
    /// there and at the four columns beside it, which the gradient reads, the
    /// water level, the kind of the nearest water, the flow, the distance
    /// to water and the cave shield; and for each cell of a coarse level that
    /// a river runs through, the column it takes, the one of the river's
    /// within its footprint with the most flow, ties going to the lowest z
    /// and then x, with the same values. So a result worked out and one put
    /// together from the stored columns read the same, and a pass that runs
    /// again changes the hash only of the regions it reaches.
    /// Cells outside the rectangle read the fill column's sea level, if wet.
    ///
    /// A result with no water gives a hash that no result with water gives:
    /// its columns can't be worked out from it.
    pub(crate) fn region(
        &self,
        key: ColumnsKey,
        region_edge: u32,
        settings: &TerrainSettings,
    ) -> InputsHash {
        let mut writing = Writing::new("bvw_terrain rivers and lakes: one region");
        let Some(water) = &self.water else {
            return writing.number(0).finish();
        };
        writing.number(1);
        let [from, to] = within_i32(&settings.rectangle);
        if size_of(settings) != self.size {
            return writing.finish();
        }
        let [w, _] = self.size;
        let stride = 1i64 << key.level;
        let origin = [key.position.x, key.position.y]
            .map(|along| i64::from(along) * i64::from(region_edge));
        let change = self.surface_change(settings);
        let column_values = |bytes: &mut Vec<u8>, [x, z]: [i64; 2]| {
            let at = (z - from[1]) as usize * w + (x - from[0]) as usize;
            for value in [
                change.at([x, z]),
                change.at([x - 1, z]),
                change.at([x + 1, z]),
                change.at([x, z - 1]),
                change.at([x, z + 1]),
                water.level[at],
                i32::from(water.kind[at]),
                water.flow[at],
                water.distance[at],
                water.shield[at][0],
                water.shield[at][1],
            ] {
                bytes.extend(value.to_le_bytes());
            }
        };
        let inside = |column: [i64; 2]| {
            (0..2).all(|axis| from[axis] <= column[axis] && column[axis] < to[axis])
        };
        let mut bytes = Vec::new();
        let mut cells = 0;
        for j in 0..i64::from(region_edge) {
            for i in 0..i64::from(region_edge) {
                let column = [origin[0] + i * stride, origin[1] + j * stride];
                if inside(column) {
                    column_values(&mut bytes, column);
                    cells += 1;
                }
            }
        }
        writing.number(cells).bytes(&bytes);
        if key.level > 0 {
            let span = i64::from(region_edge);
            let cell_least = origin.map(|along| along.div_euclid(stride));
            let cell_most = cell_least.map(|along| along + span - 1);
            let mut bytes = Vec::new();
            let mut taken = 0;
            for (cell, column) in
                self.river_cells_within(key.level, cell_least, cell_most)
            {
                let corner = [cell[0] * stride, cell[1] * stride];
                if !inside(corner) {
                    continue;
                }
                for value in [
                    cell[0],
                    cell[1],
                    column[0] - corner[0],
                    column[1] - corner[1],
                ] {
                    bytes.extend(value.to_le_bytes());
                }
                column_values(&mut bytes, column);
                taken += 1;
            }
            writing.number(taken).bytes(&bytes);
        }
        if cells < i64::from(region_edge).pow(2)
            && let Some(sea) = KeptColumn::fill_sea(settings)
        {
            writing.number(i64::from(sea));
        }
        writing.finish()
    }

    /// Returns each of its river cells at `level` from the cell `least` to
    /// the cell `most`, both included, as (cell, column), in the order of
    /// cells, z and then x.
    /// Levels outside `1..=TOP_LEVEL` have no selected columns.
    pub fn river_cells_within(
        &self,
        level: u8,
        least: [i64; 2],
        most: [i64; 2],
    ) -> Vec<([i64; 2], [i64; 2])> {
        if !(1..=super::TOP_LEVEL).contains(&level) {
            return Vec::new();
        }
        let Some(cells) = self.cells() else {
            return Vec::new();
        };
        let w = self.size[0];
        let all = cells.level(level);
        let start = all.partition_point(|&(z, _, _)| z < least[1]);
        all[start..]
            .iter()
            .take_while(|&&(z, _, _)| z <= most[1])
            .filter(|&&(_, x, _)| least[0] <= x && x <= most[0])
            .map(|&(z, x, at)| {
                (
                    [x, z],
                    [
                        (at % w) as i64 + self.from[0],
                        (at / w) as i64 + self.from[1],
                    ],
                )
            })
            .collect()
    }

    /// Returns this result with the water put back that `terrain`'s stored
    /// level-0 columns hold, or none where they don't hold it all: a region
    /// of the rectangle missing or not decoding, or a plane lacking. The
    /// columns must be fresh for this result: a kept result holds the change
    /// alone, and the columns the rest of what the pass left.
    pub(crate) fn with_water_from(
        &self,
        terrain: &PrecomputedTerrain,
        maps: &PaintedMaps,
        retain_ground: bool,
    ) -> Option<Self> {
        let settings = terrain.settings();
        if size_of(settings) != self.size {
            return None;
        }
        let [from, to] = within_i32(&settings.rectangle);
        let [w, h] = self.size;
        let n = w * h;
        let mut water = Water {
            level: vec![rivers::NO_WATER; n],
            kind: vec![rivers::NO_KIND; n],
            flow: vec![0; n],
            distance: vec![fixed::BEYOND_THE_CAP; n],
            shield: vec![[rivers::NO_WATER; 2]; n],
            rivers: Vec::new(),
        };
        let mut surface = vec![0; n];
        let mut slope = retain_ground.then(|| vec![0; n]);
        let mut found = 0;
        let edge = i64::from(terrain.region_edge());
        for (key, _) in terrain.columns().iter().filter(|(key, _)| key.level == 0) {
            let planes = terrain.decode(*key)?.ok()?;
            let plane = |name| planes.plane(&PlaneName::BuiltIn(name));
            let heights = plane(BuiltInPlane::Surface)?;
            let slopes = retain_ground.then(|| plane(BuiltInPlane::Slope)).flatten();
            let distance = plane(BuiltInPlane::DistanceToWater)?;
            let kind = plane(BuiltInPlane::WaterKind)?;
            let level = plane(BuiltInPlane::WaterLevel)?;
            let flow = plane(BuiltInPlane::Flow)?;
            let shield = [
                plane(BuiltInPlane::CaveShieldFrom)?,
                plane(BuiltInPlane::CaveShieldTo)?,
            ];
            let origin =
                [key.position.x, key.position.y].map(|along| i64::from(along) * edge);
            for j in 0..edge {
                for i in 0..edge {
                    let column = [origin[0] + i, origin[1] + j];
                    if !(0..2)
                        .all(|axis| from[axis] <= column[axis] && column[axis] < to[axis])
                    {
                        continue;
                    }
                    let place = UVec2::new(i as u32, j as u32);
                    let at = (column[1] - from[1]) as usize * w
                        + (column[0] - from[0]) as usize;
                    surface[at] = heights.value(place)?;
                    if let Some(slope) = &mut slope {
                        slope[at] = slopes?.value(place)?;
                    }
                    water.distance[at] = distance.value(place)?;
                    water.kind[at] = u8::try_from(kind.value(place)?).ok()?;
                    water.level[at] = level.value(place).unwrap_or(rivers::NO_WATER);
                    water.flow[at] = flow.value(place)?;
                    water.shield[at] =
                        match shield[0].value(place).zip(shield[1].value(place)) {
                            Some((a, b)) => [a, b],
                            None => [rivers::NO_WATER; 2],
                        };
                    found += 1;
                }
            }
        }
        if found != n {
            return None;
        }
        water.rivers = (0..n)
            .filter(|&at| {
                water.distance[at] == 0
                    && water.level[at] != rivers::NO_WATER
                    && water.kind[at] == rivers::RIVER
            })
            .collect();
        let pyramid = rivers::Pyramid::from_finished(
            from,
            self.size,
            &surface,
            &self.change,
            &water,
        );
        let stored_ground = if let Some(slopes) = slope {
            let least = *surface.iter().min()?;
            let most = *surface.iter().max()?;
            Some(Arc::new(StoredGround {
                slopes,
                heights: Bound {
                    least: fixed::value(least, fixed::HEIGHT),
                    most: fixed::value(most, fixed::HEIGHT),
                },
            }))
        } else {
            None
        };
        Some(Self {
            size: self.size,
            change: Arc::clone(&self.change),
            water: Some(Arc::new(water)),
            pyramid: Some(Arc::new(pyramid)),
            from,
            cells: Arc::default(),
            surface: Some(Arc::new(surface)),
            sea: Some(fixed::steps(settings.sea_level, fixed::HEIGHT)),
            preview_inputs: Some(PreviewInputs::new(settings, maps)),
            stored_ground,
        })
    }
}

/// Each coarse level's cells a river runs through, each with the wet river
/// column it takes: the one with the most flow, ties to the lowest z and
/// then x. A level's is the best of its four cells' at the level below.
#[derive(Debug)]
struct RiverCells {
    /// For each level from 1, each cell as (z, x, index of its column),
    /// by z and then x.
    levels: Vec<Vec<(i64, i64, usize)>>,
}

impl RiverCells {
    fn build(water: &Water, size: [usize; 2], from: [i64; 2]) -> Self {
        let w = size[0];
        let mut below: Vec<(i64, i64, usize)> = water
            .rivers
            .iter()
            .map(|&at| ((at / w) as i64 + from[1], (at % w) as i64 + from[0], at))
            .collect();
        let mut levels = Vec::new();
        for _ in 1..=super::TOP_LEVEL {
            let mut parents: Vec<(i64, i64, usize)> = below
                .iter()
                .map(|&(z, x, at)| (z.div_euclid(2), x.div_euclid(2), at))
                .collect();
            parents.sort_unstable_by_key(|&(z, x, at)| {
                (z, x, std::cmp::Reverse(water.flow[at]), at)
            });
            parents.dedup_by_key(|&mut (z, x, _)| (z, x));
            below = parents.clone();
            levels.push(parents);
        }
        Self { levels }
    }

    fn level(&self, level: u8) -> &[(i64, i64, usize)] {
        match level {
            0 => &[],
            level => &self.levels[usize::from(level) - 1],
        }
    }
}

/// Times the rivers and lakes pass on up to 256 × 256 columns of the
/// current live surface, centred on the terrain rectangle.
pub fn rivers_sample_time(
    settings: &TerrainSettings,
    surface: &Surface,
) -> std::time::Duration {
    let [lo, hi] = within_i32(&settings.rectangle);
    let size = [0, 1].map(|axis| (hi[axis] - lo[axis]).clamp(0, 256) as usize);
    let from =
        [0, 1].map(|axis| lo[axis] + (hi[axis] - lo[axis] - size[axis] as i64) / 2);
    #[cfg(not(target_arch = "wasm32"))]
    let started = std::time::Instant::now();
    let mut steps = vec![0; size[0] * size[1]];
    surface.work_out_cells(
        from,
        0,
        size.map(|axis| axis as u32),
        &mut |_| {},
        &mut |[x, z], column, _, _| {
            steps[z as usize * size[0] + x as usize] = column.surface;
        },
    );
    if !steps.is_empty() {
        let solved = rivers::work_out(
            Input {
                size,
                origin: from,
                surface: &steps,
                sea_level: settings.sea_level,
                fill_sea: (settings.fill == Fill::Floor
                    && settings.fill_height < settings.sea_level)
                    .then(|| fixed::steps(settings.fill_height, fixed::HEIGHT)),
                water: &settings.water,
                guides: &settings.water_guides,
            },
            &mut || true,
            &mut || {},
        )
        .expect("the sample was not cancelled");
        let _ = rivers::Pyramid::build(from, size, &steps, &solved);
    }
    #[cfg(not(target_arch = "wasm32"))]
    let elapsed = started.elapsed();
    #[cfg(target_arch = "wasm32")]
    let elapsed = std::time::Duration::ZERO;
    elapsed
}

/// Whether both sets of settings give the same rivers and lakes pass inputs,
/// with the same painted cells and earlier pass results.
pub fn same_rivers_settings(old: &TerrainSettings, new: &TerrainSettings) -> bool {
    settings_inputs(old) == settings_inputs(new)
}

fn settings_inputs(settings: &TerrainSettings) -> InputsHash {
    super::inputs::rivers(settings, &[], &PaintedMaps::new())
}
