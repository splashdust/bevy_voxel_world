//! Cave carvers
//!
//! This module evaluates the enabled carvers in [`Caves`] for each voxel
//! below the surface. If any carver removes the voxel, it becomes air.
//! Carvers only remove voxels, so their order makes no difference.
//!
//! The caller checks the voxel centre against the surface. Soil layers and
//! material rules choose materials at the original depth independently of
//! carving.
//!
//! # Carver noise
//!
//! Every carver uses the [3D basis](mod@basis) to form rooms, tunnels or
//! fissures. Positions are (x, y, z) with y up. Lengths are in voxels.
//!
//! The first octave samples `(x/s, y/(s·v), z/s)` for feature size s and
//! vertical stretch v. Each later octave divides the previous wavelength by
//! the lacunarity. It rotates the horizontal position by the same matrix as
//! the noise fields, `[[0.8, −0.6], [0.6, 0.8]]`. It then adds a seeded
//! offset on all three axes. See [`CaveOctave`].
//!
//! The first amplitude is 1. Each later amplitude is the previous one
//! multiplied by the roughness. The weighted sum is divided by the sum of the
//! amplitudes. For rooms, each octave transforms its sample n according to
//! the selected style. The fBm style keeps n, ridged uses `2(1 − |n|)² − 1`
//! and billow uses `2|n| − 1`. Tunnels and fissures always use fBm.
//!
//! A positive warp strength moves the sampling position to `p +
//! strength·(w₁(p), w₂(p), w₃(p))`. Each component uses fBm with the warp
//! size, vertical stretch and warp octave count. Roughness is 0.5 and
//! lacunarity is 2. Both noise fields of a tunnel share the warp.
//!
//! The terrain seed and the seed number of the carver give an effective seed
//! E. Part 0 of E supplies noise seeds by noise index m and then octave
//! index. Only tunnels use a second noise, with m = 1. Part 1 supplies warp
//! seeds by axis and then octave index. Changing a seed number affects only
//! that carver. Renaming or reordering carvers leaves the seeds unchanged.
//!
//! # Shapes, openness and width
//!
//! A room or fissure samples one noise n. A tunnel samples two noises a and
//! b. Each shape removes a voxel under its own condition.
//!
//! - Rooms remove it when `n > 1 − 2·openness`.
//! - Tunnels remove it when `max(|a|, |b|) < t`.
//! - Fissures remove it when `|n| < t`.
//!
//! The threshold is `t = width·g/2`. Here g is the typical horizontal slope
//! per voxel where the noise crosses zero. Each carver computes `g = g₀·√(Σᵢ
//! (aᵢ·fᵢ)²) / Σᵢ aᵢ` when it receives its settings. Each octave i
//! contributes its amplitude aᵢ and the reciprocal fᵢ of its horizontal
//! wavelength. The constant g₀ is [`basis::G0`].
//!
//! Openness and width can be constants or curves. A curve can read noise
//! fields, value maps, cues, surface height or slope from the column. It can
//! also read voxel height `y + 0.5` and depth `h − (y + 0.5)` below surface
//! height h. The carver evaluates these settings per voxel after
//! interpolation. Zero openness or width removes nothing.
//!
//! # Carver reach
//!
//! [`Reach`] bounds the depths and heights where openness or width can be
//! positive. Evaluation skips carvers outside their reach and carvers that
//! can never remove a voxel. A carver independent of depth and height has no
//! bounds on those axes. The hint rule reads these ranges through
//! [`CaveReach`].
//!
//! # The grid
//!
//! Carvers sample noise on a world grid with cells of 4 × 8 × 4 voxels. A
//! voxel (x, y, z) in the cell starting at (4i, 8j, 4k) interpolates between
//! the corners along x, then y, then z. The weights are `(x − 4i)/4`, `(y −
//! 8j)/8` and `(z − 4k)/4`. Each step uses `a + w·(b − a)` for weight w and
//! endpoint values a and b. Skipping zero weights preserves corner values
//! exactly. Absolute values and the maximum for tunnels apply after
//! interpolation.
//!
//! # A chunk at a time
//!
//! [`Caves::carves`] checks a single voxel. [`Caves::chunk`] processes all
//! samples at heights within reach of any carver. It samples corners for each
//! carver first, then interpolates only where needed.
//!
//! Interpolation stays within the range of the corner values. Bounds on
//! depth, height and column inputs give the range of thresholds in the cell.
//! If every corner stays on the solid side even for the threshold most likely
//! to carve, the whole cell is solid for this carver. If every corner stays
//! on the air side at the least favourable threshold, the cell is air. Both
//! checks leave a margin of 10⁻⁹ for rounding so the result agrees with
//! individual voxel queries.
//!
//! # At coarse LOD levels
//!
//! A coarse cell is carved exactly where level 0 is at its minimum corner:
//! no carver is culled or thickened. Its material is the one its topmost
//! voxel below the surface would have, carved or not, so finding it costs
//! no cave evaluation.

pub mod basis;
mod noise;
mod reach;

use uuid::Uuid;

use crate::bound::Bound;
use crate::column::{
    ColumnTile, KeptColumn, KeptInput, TILE_EDGE, fixed, kept_inputs, kept_place,
};
use crate::curve::{BuiltInInput, Input, Setting};
use crate::settings::{CaveCarver, CaveShape, Style, TerrainSeed, TerrainSettings};
pub use basis::{G0, basis, basis_with_gradient};
pub use noise::CaveOctave;
use noise::{CaveOctaves, CaveWarp, summed};

/// The margin by which a cell's corners must put every voxel on one side
/// of a carver's test for the cell to be decided without interpolating.
pub const MARGIN: f64 = 1e-9;

/// The edge of a grid cell along x and z, in voxels.
pub const CELL_ACROSS: i32 = 4;

/// The height of a grid cell, in voxels.
pub const CELL_HIGH: i32 = 8;

/// How many samples a chunk has along each axis.
const EDGE: usize = 32;

/// A cave carver's shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Shape {
    /// Air where n > 1 − 2·openness.
    Rooms,
    /// Air where max(|a|, |b|) < t.
    Tunnels,
    /// Air where |n| < t.
    Fissures,
}

/// A cave carver's reach: the depths and the heights at which its openness
/// or width can be above 0, either end infinite where nothing bounds it.
///
/// Depth is h − (y + 0.5) and height y + 0.5, at a voxel (x, y, z) of a
/// column of kept surface h. Within the curves over depth, between two
/// neighbouring points and beyond the first and the last, the value never
/// passes the values at the ends, so the reach is the hull of the intervals
/// where one of those can be above 0, every other input left free. A
/// carver is evaluated only where both its depth and its height lie within
/// it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reach {
    /// The depths at which it can carve.
    pub depth: Bound,
    /// The heights at which it can carve.
    pub height: Bound,
}

impl Reach {
    /// Returns whether a voxel at `depth` and `height` lies within the
    /// reach.
    pub fn holds(&self, depth: f64, height: f64) -> bool {
        self.depth.contains(depth) && self.height.contains(height)
    }
}

/// What the hint rule reads of the enabled carvers: the deepest any of them
/// reaches below the terrain surface, and each one's heights.
#[derive(Clone, Debug, PartialEq)]
pub struct CaveReach {
    /// The most depth at which any enabled carver can carve: −∞ with none
    /// that can carve, +∞ where one has no bound on its depth.
    pub deepest: f64,
    /// The heights at which each enabled carver that can carve can.
    pub heights: Vec<Bound>,
}

impl CaveReach {
    /// Returns whether no voxel of a chunk whose level-0 extent runs from
    /// `bottom`, inclusive, to `top`, exclusive, can be carved, where the
    /// lowest surface over its footprint is at least `lowest`: the chunk
    /// lies wholly below the lowest surface less the deepest any carver
    /// reaches, or wholly outside every carver's heights.
    pub fn spares(&self, lowest: Option<i32>, bottom: i64, top: i64) -> bool {
        if self.heights.is_empty() {
            return true;
        }
        let (bottom, top) = (bottom as f64 + 0.5, top as f64 - 0.5);
        // Every centre y + 0.5 lies from `bottom` up to `top`.
        let below = lowest.is_some_and(|lowest| top < f64::from(lowest) - self.deepest);
        let outside = self
            .heights
            .iter()
            .all(|height| top < height.least || bottom > height.most);
        below || outside
    }
}

/// A cave carver ready to carve: its noises, warp and threshold, from its
/// settings.
#[derive(Clone, Debug)]
pub struct Carver {
    key: Uuid,
    shape: Shape,
    /// Its openness or width.
    amount: Setting,
    /// Each noise's octaves: one, or a tunnel's two.
    noises: Vec<CaveOctaves>,
    style: Style,
    roughness: f64,
    feature_size: f64,
    vertical_stretch: f64,
    warp: Option<CaveWarp>,
    /// The typical slope of its noise across its zero surface, per voxel.
    g: f64,
    /// Where it can carve, or none where it can't anywhere.
    reach: Option<Reach>,
}

impl Carver {
    /// Returns the carver of `carver`'s settings under the terrain seed
    /// `terrain`, enabled or not.
    pub fn new(carver: &CaveCarver, terrain: TerrainSeed) -> Self {
        let seed = carver.effective_seed(terrain);
        let (shape, style, amount) = match &carver.shape {
            CaveShape::Rooms { style, openness } => (Shape::Rooms, *style, openness),
            CaveShape::Tunnels { width } => (Shape::Tunnels, Style::Fbm, width),
            CaveShape::Fissures { width } => (Shape::Fissures, Style::Fbm, width),
        };
        let count = match shape {
            Shape::Tunnels => 2,
            _ => 1,
        };
        let noises = (0..count)
            .map(|noise| {
                CaveOctaves::new(
                    seed.derive(0).derive(noise),
                    carver.octaves,
                    carver.feature_size,
                    carver.lacunarity,
                    carver.vertical_stretch,
                )
            })
            .collect::<Vec<_>>();
        let warp = (carver.warp_strength > 0.0).then(|| CaveWarp {
            strength: carver.warp_strength,
            axes: [0, 1, 2].map(|axis| {
                CaveOctaves::new(
                    seed.derive(1).derive(axis),
                    carver.warp_octaves,
                    carver.warp_size,
                    2.0,
                    carver.vertical_stretch,
                )
            }),
        });
        let g = slope_across_zero(&noises[0], carver.roughness);
        let reach = reach::reach(amount, BuiltInInput::Depth).and_then(|depth| {
            reach::reach(amount, BuiltInInput::Height)
                .map(|height| Reach { depth, height })
        });
        Self {
            key: carver.key,
            shape,
            amount: amount.clone(),
            noises,
            style,
            roughness: carver.roughness,
            feature_size: carver.feature_size,
            vertical_stretch: carver.vertical_stretch,
            warp,
            g,
            reach,
        }
    }

    /// Returns its key.
    pub fn key(&self) -> Uuid {
        self.key
    }

    /// Returns its shape.
    pub fn shape(&self) -> Shape {
        self.shape
    }

    /// Returns its feature size, octave 0's wavelength, in voxels.
    pub fn feature_size(&self) -> f64 {
        self.feature_size
    }

    /// Returns its vertical stretch.
    pub fn vertical_stretch(&self) -> f64 {
        self.vertical_stretch
    }

    /// Returns how many noises it has: a tunnel's two, or one.
    pub fn noise_count(&self) -> usize {
        self.noises.len()
    }

    /// Returns g, the typical slope of its noise across its zero surface,
    /// per voxel and horizontally: g₀·√(Σᵢ (aᵢ·fᵢ)²) / Σᵢ aᵢ.
    pub fn g(&self) -> f64 {
        self.g
    }

    /// Returns where it can carve, or none where it can't anywhere.
    pub fn reach(&self) -> Option<Reach> {
        self.reach
    }

    /// Returns the octaves of its noise `noise`, 0 or a tunnel's 1.
    ///
    /// # Panics
    ///
    /// If it has no such noise.
    pub fn octaves(&self, noise: usize) -> impl Iterator<Item = CaveOctave> + '_ {
        self.noises[noise].iter()
    }

    /// Returns its noises at the position `p`, in voxels, after the warp,
    /// each styled: n, and 0, or a tunnel's a and b.
    pub fn noise_at(&self, p: [f64; 3]) -> [f64; 2] {
        let q = match &self.warp {
            Some(warp) => warp.moved(p),
            None => p,
        };
        let mut values = [0.0; 2];
        for (value, octaves) in values.iter_mut().zip(&self.noises) {
            *value = summed(octaves, self.style, self.roughness, q);
        }
        values
    }

    /// Returns its noises at the grid corner (4i, 8j, 4k).
    pub fn corner(&self, [i, j, k]: [i64; 3]) -> [f64; 2] {
        let across = i64::from(CELL_ACROSS);
        let high = i64::from(CELL_HIGH);
        self.noise_at([
            i.wrapping_mul(across) as f64,
            j.wrapping_mul(high) as f64,
            k.wrapping_mul(across) as f64,
        ])
    }

    /// Returns its noises at the voxel `position`, interpolated between its
    /// cell's corners, reading only the corners of weight above 0.
    pub fn interpolated(&self, position: [i32; 3]) -> [f64; 2] {
        let [(i, wx), (j, wy), (k, wz)] = grid_cell(position);
        let mut corners = [[[None::<[f64; 2]>; 2]; 2]; 2];
        let mut corner = |[di, dj, dk]: [usize; 3]| {
            *corners[di][dj][dk].get_or_insert_with(|| {
                self.corner([i + di as i64, j + dj as i64, k + dk as i64])
            })
        };
        let mut values = [0.0; 2];
        for (noise, value) in values.iter_mut().enumerate().take(self.noises.len()) {
            *value = interpolate([wx, wy, wz], &mut |at| corner(at)[noise]);
        }
        values
    }

    /// Returns its openness or width at a voxel of `height`, y + 0.5, and
    /// `depth`, h − (y + 0.5), in a column whose inputs `column` gives.
    pub fn amount(&self, column: &CaveColumn<'_>, depth: f64, height: f64) -> f64 {
        self.amount.value(&mut |input: &Input| match input {
            Input::BuiltIn(BuiltInInput::Depth) => depth,
            Input::BuiltIn(BuiltInInput::Height) => height,
            input => column.input(input),
        })
    }

    /// Returns the threshold its noise is tested against for an openness
    /// or a width `amount`: 1 − 2·openness for rooms, and width·g/2 for
    /// tunnels and fissures.
    pub fn threshold(&self, amount: f64) -> f64 {
        match self.shape {
            Shape::Rooms => 1.0 - 2.0 * amount,
            Shape::Tunnels | Shape::Fissures => amount * self.g / 2.0,
        }
    }

    /// Returns whether its noises `noise`, interpolated, are air against
    /// `threshold`.
    pub fn air(&self, noise: [f64; 2], threshold: f64) -> bool {
        match self.shape {
            Shape::Rooms => noise[0] > threshold,
            Shape::Tunnels => {
                let (a, b) = (noise[0].abs(), noise[1].abs());
                let most = if a > b { a } else { b };
                most < threshold
            }
            Shape::Fissures => noise[0].abs() < threshold,
        }
    }

    /// Returns whether it carves the voxel at `position`, alone, in the
    /// column whose inputs `column` gives: below the surface, within its
    /// reach, and on the air side of its test.
    pub fn carves(&self, column: &CaveColumn<'_>, position: [i32; 3]) -> bool {
        let height = f64::from(position[1]) + 0.5;
        let depth = column.surface - height;
        let within = self.reach.is_some_and(|reach| reach.holds(depth, height));
        if !(depth > 0.0 && within) {
            return false;
        }
        let threshold = self.threshold(self.amount(column, depth, height));
        self.air(self.interpolated(position), threshold)
    }

    /// Returns how a cell is decided by the least and the most each of its
    /// noises' corners hold, `range`, and the bound `amounts` on its
    /// openness or width over the cell.
    fn decide(&self, range: [[f64; 2]; 2], amounts: Bound) -> Decided {
        let thresholds =
            Bound::between(self.threshold(amounts.least), self.threshold(amounts.most));
        if thresholds.least.is_nan() || thresholds.most.is_nan() {
            return Decided::Open;
        }
        let [n, b] = range;
        match self.shape {
            Shape::Rooms => {
                if n[1] <= thresholds.least - MARGIN {
                    Decided::Solid
                } else if n[0] > thresholds.most + MARGIN {
                    Decided::Air
                } else {
                    Decided::Open
                }
            }
            Shape::Tunnels | Shape::Fissures => {
                let (most, least) = (thresholds.most, thresholds.least);
                let outside =
                    |r: [f64; 2]| r[0] >= most + MARGIN || r[1] <= -most - MARGIN;
                let inside =
                    |r: [f64; 2]| r[1] < least - MARGIN && r[0] > -least + MARGIN;
                let tunnels = self.shape == Shape::Tunnels;
                if outside(n) || (tunnels && outside(b)) {
                    Decided::Solid
                } else if inside(n) && (!tunnels || inside(b)) {
                    Decided::Air
                } else {
                    Decided::Open
                }
            }
        }
    }

    /// Returns its warp's fold: its warp strength times the most any partial
    /// derivative of any wᵢ can be per voxel, along any axis, from the
    /// basis's derivative bound and each warp octave's frequency along that
    /// axis; 0 without a warp. Past 1, the warp can fold the noise over.
    pub fn warp_fold(&self) -> f64 {
        self.warp.as_ref().map_or(0.0, CaveWarp::fold)
    }
}

/// How a cell is decided for a carver by its corners.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Decided {
    Solid,
    Air,
    Open,
}

/// Returns g₀·√(Σᵢ (aᵢ·fᵢ)²) / Σᵢ aᵢ over `octaves`, aᵢ an octave's
/// amplitude, 1 for the first and each further one's the previous one's
/// times `roughness`, and fᵢ one over its horizontal wavelength.
fn slope_across_zero(octaves: &CaveOctaves, roughness: f64) -> f64 {
    let mut squares = 0.0;
    let mut amplitudes = 0.0;
    let mut amplitude = 1.0;
    for (index, octave) in octaves.iter().enumerate() {
        if index > 0 {
            amplitude *= roughness;
        }
        let term = amplitude * (1.0 / octave.wavelength);
        squares += term * term;
        amplitudes += amplitude;
    }
    G0 * squares.sqrt() / amplitudes
}

/// Returns the grid cell of the voxel `position`, along each axis its index
/// and the voxel's weight within it.
pub fn grid_cell(position: [i32; 3]) -> [(i64, f64); 3] {
    let along = |at: i32, size: i32| {
        let at = i64::from(at);
        let size = i64::from(size);
        let index = at.div_euclid(size);
        (index, (at - index * size) as f64 / size as f64)
    };
    [
        along(position[0], CELL_ACROSS),
        along(position[1], CELL_HIGH),
        along(position[2], CELL_ACROSS),
    ]
}

/// Returns a value interpolated between a cell's corners by the weights
/// `w` along x, y and z, where `corner` gives the value at the corner
/// (di, dj, dk), each 0 or 1: along x, then y, then z, each step
/// a + w·(b − a), and a step whose weight is 0 skipped, so the far corners
/// along it aren't read.
pub fn interpolate(w: [f64; 3], corner: &mut impl FnMut([usize; 3]) -> f64) -> f64 {
    let mut along_x = |dj: usize, dk: usize| {
        let a = corner([0, dj, dk]);
        match w[0] == 0.0 {
            true => a,
            false => a + w[0] * (corner([1, dj, dk]) - a),
        }
    };
    let mut along_y = |dk: usize| {
        let a = along_x(0, dk);
        match w[1] == 0.0 {
            true => a,
            false => a + w[1] * (along_x(1, dk) - a),
        }
    };
    let a = along_y(0);
    match w[2] == 0.0 {
        true => a,
        false => a + w[2] * (along_y(1) - a),
    }
}

/// A column's inputs to the carvers' openness and width: its kept surface
/// and slope, and its kept inputs, in voxels' units, in the order of
/// [`Caves::kept_inputs`].
#[derive(Clone, Copy, Debug)]
pub struct CaveColumn<'a> {
    /// The kept surface, in voxels.
    pub surface: f64,
    /// The kept slope, in degrees.
    pub slope: f64,
    /// The kept inputs' values: the kept noise fields' and value maps'.
    pub fields: &'a [f64],
    /// The kept inputs' keys, in the order of
    /// [`crate::column::kept_inputs`].
    pub kept: &'a [KeptInput],
}

impl CaveColumn<'_> {
    /// Returns the value of a column's input `input`: a cue reading reads
    /// as the column keeps it, and an input a carver can't follow, which the
    /// one checker refuses, reads 0.
    fn input(&self, input: &Input) -> f64 {
        match input {
            Input::Key(_) | Input::Cue(_) => match kept_place(self.kept, input) {
                Some(at) => self.fields[at],
                None => 0.0,
            },
            Input::BuiltIn(BuiltInInput::SurfaceHeight) => self.surface,
            Input::BuiltIn(BuiltInInput::Slope) => self.slope,
            _ => 0.0,
        }
    }
}

/// A terrain's enabled cave carvers, ready to carve.
#[derive(Clone, Debug)]
pub struct Caves {
    /// The enabled carvers, in the settings' order.
    carvers: Vec<Carver>,
    /// The keys of the inputs a column keeps, in the order of
    /// [`kept_inputs`].
    kept: Vec<KeptInput>,
}

impl Caves {
    /// Returns the enabled cave carvers of `settings`, ready to carve.
    pub fn new(settings: &TerrainSettings) -> Self {
        Self {
            carvers: settings
                .cave_carvers
                .iter()
                .filter(|carver| carver.enabled)
                .map(|carver| Carver::new(carver, settings.seed))
                .collect(),
            kept: kept_inputs(settings),
        }
    }

    /// Returns the enabled carvers, in the settings' order.
    pub fn carvers(&self) -> &[Carver] {
        &self.carvers
    }

    /// Returns whether no enabled carver can carve anywhere.
    pub fn carve_nothing(&self) -> bool {
        self.carvers.iter().all(|carver| carver.reach.is_none())
    }

    /// Returns the keys of the noise fields and value maps a column's
    /// inputs hold, in their order: those of [`kept_inputs`].
    pub fn kept_inputs(&self) -> &[KeptInput] {
        &self.kept
    }

    /// Returns what the hint rule reads of the enabled carvers' reaches.
    pub fn reach(&self) -> CaveReach {
        let mut deepest = f64::NEG_INFINITY;
        let mut heights = Vec::new();
        for reach in self.carvers.iter().filter_map(|carver| carver.reach) {
            if reach.depth.most > deepest {
                deepest = reach.depth.most;
            }
            heights.push(reach.height);
        }
        CaveReach { deepest, heights }
    }

    /// Returns whether any enabled carver carves the voxel at `position`,
    /// alone, in the column whose inputs `column` gives.
    pub fn carves(&self, column: &CaveColumn<'_>, position: [i32; 3]) -> bool {
        self.carvers
            .iter()
            .any(|carver| carver.carves(column, position))
    }

    /// Returns whether the level-0 voxel at height `y` of the sample column
    /// `[sx, sz]` of the chunk at `level` whose minimum corner is `min` is
    /// cave air: read from `chunk`, the chunk's [`chunk`](Self::chunk),
    /// where the voxel is one of the chunk's samples, and worked out alone,
    /// as [`carves`](Self::carves) does, over the column of `inputs`,
    /// elsewhere. Either way it's the answer `carves` gives it alone.
    pub fn carves_in_column(
        &self,
        chunk: &ChunkCaves,
        inputs: &CaveInputs,
        level: u8,
        min: [i32; 3],
        [sx, sz]: [usize; 2],
        y: i32,
    ) -> bool {
        let above = i64::from(y) - i64::from(min[1]);
        let step = 1i64 << level;
        if (0..(EDGE as i64) << level).contains(&above) && above % step == 0 {
            return chunk.carved([sx, (above >> level) as usize, sz]);
        }
        let along =
            |from: i32, s: usize| (i64::from(from) + ((s as i64) << level)) as i32;
        let position = [along(min[0], sx), y, along(min[2], sz)];
        self.carves(&inputs.column([sx, sz], &self.kept), position)
    }

    /// Returns the cave band of a chunk at `level` whose bottom sample is at
    /// `bottom`, over the columns of `inputs`: the lowest and the highest of
    /// its samples' heights, in voxels, at which any enabled carver can
    /// carve, or none.
    pub fn band(&self, inputs: &CaveInputs, level: u8, bottom: i32) -> Option<[i32; 2]> {
        let mut band: Option<[usize; 2]> = None;
        for carver in &self.carvers {
            if let Some([first, last]) = samples_reached(carver, inputs, level, bottom) {
                band = Some(match band {
                    Some([a, b]) => [a.min(first), b.max(last)],
                    None => [first, last],
                });
            }
        }
        band.map(|band| band.map(|s| sample_height(bottom, level, s)))
    }

    /// Returns which samples of the chunk at `level` whose minimum corner is
    /// `min` the enabled carvers carve, over the columns of `inputs`: every
    /// sample within its cave band worked out in one pass, each carver's
    /// corners first, skipping the cells its corners decide. Each sample
    /// gets the answer [`carves`](Self::carves) gives it alone.
    pub fn chunk(&self, inputs: &CaveInputs, level: u8, min: [i32; 3]) -> ChunkCaves {
        let mut caves = ChunkCaves {
            carved: vec![0; EDGE * EDGE],
            decided: 0,
        };
        for carver in &self.carvers {
            if let Some(samples) = samples_reached(carver, inputs, level, min[1]) {
                self.carve(carver, inputs, level, min, samples, &mut caves);
            }
        }
        caves
    }

    /// Carves into `caves` the samples of the chunk at `level` whose
    /// minimum corner is `min`, from the sample `first` up to `last` along
    /// y, that `carver` carves.
    fn carve(
        &self,
        carver: &Carver,
        inputs: &CaveInputs,
        level: u8,
        min: [i32; 3],
        [first, last]: [usize; 2],
        caves: &mut ChunkCaves,
    ) {
        let reach = carver.reach.expect("a carver that reaches the chunk");
        let step = 1i64 << level;
        let at = |from: i32, s: usize| i64::from(from) + s as i64 * step;
        // Each sample's cell and weight along each axis, and the corners
        // the samples read, by index.
        let xs = Axis::new((0..EDGE).map(|s| at(min[0], s)), CELL_ACROSS);
        let ys = Axis::new((first..=last).map(|s| at(min[1], s)), CELL_HIGH);
        let zs = Axis::new((0..EDGE).map(|s| at(min[2], s)), CELL_ACROSS);
        let noises = carver.noises.len();
        let [cx, cy, cz] = [xs.corners.len(), ys.corners.len(), zs.corners.len()];
        let mut corners = vec![[0.0; 2]; cx * cy * cz];
        for (c, value) in corners.iter_mut().enumerate() {
            let (i, rest) = (c % cx, c / cx);
            let (j, k) = (rest % cy, rest / cy);
            *value = carver.corner([xs.corners[i], ys.corners[j], zs.corners[k]]);
        }
        let corner_at = |i: usize, j: usize, k: usize| corners[i + cx * (j + cy * k)];
        // Cells decided by their corners, worth it only where a cell holds
        // more than one sample.
        let decide = xs.shared || ys.shared || zs.shared;
        let mut decided: Vec<Option<Decided>> = match decide {
            true => vec![None; xs.cells.len() * ys.cells.len() * zs.cells.len()],
            false => Vec::new(),
        };
        let mut column_bounds: Vec<Option<ColumnBounds>> = match decide {
            true => vec![None; xs.cells.len() * zs.cells.len()],
            false => Vec::new(),
        };
        for sz in 0..EDGE {
            for sx in 0..EDGE {
                let column = inputs.column([sx, sz], &self.kept);
                let mut carved = caves.carved[sz * EDGE + sx];
                for (row, sy) in (first..=last).enumerate() {
                    if carved & (1 << sy) != 0 {
                        continue;
                    }
                    let y = sample_height(min[1], level, sy);
                    let height = f64::from(y) + 0.5;
                    let depth = column.surface - height;
                    if !(depth > 0.0 && reach.holds(depth, height)) {
                        continue;
                    }
                    let (x, ycell, z) =
                        (&xs.samples[sx], &ys.samples[row], &zs.samples[sz]);
                    let verdict = match decide {
                        false => Decided::Open,
                        true => {
                            let cell = x.cell
                                + xs.cells.len() * (ycell.cell + ys.cells.len() * z.cell);
                            *decided[cell].get_or_insert_with(|| {
                                let bounds = column_bounds
                                    [x.cell + xs.cells.len() * z.cell]
                                    .get_or_insert_with(|| {
                                        ColumnBounds::of(inputs, &xs, &zs, x.cell, z.cell)
                                    });
                                let heights = ys.cells[ycell.cell].heights;
                                let amounts = bounds.amounts(carver, &self.kept, heights);
                                let mut range = [[f64::INFINITY, f64::NEG_INFINITY]; 2];
                                for k in zs.cells[z.cell].corners() {
                                    for j in ys.cells[ycell.cell].corners() {
                                        for i in xs.cells[x.cell].corners() {
                                            let value = corner_at(i, j, k);
                                            for (noise, range) in
                                                range.iter_mut().enumerate().take(noises)
                                            {
                                                let v = value[noise];
                                                if v < range[0] {
                                                    range[0] = v;
                                                }
                                                if v > range[1] {
                                                    range[1] = v;
                                                }
                                            }
                                        }
                                    }
                                }
                                carver.decide(range, amounts)
                            })
                        }
                    };
                    if verdict != Decided::Open {
                        caves.decided += 1;
                    }
                    let air = match verdict {
                        Decided::Solid => false,
                        Decided::Air => true,
                        Decided::Open => {
                            let threshold =
                                carver.threshold(carver.amount(&column, depth, height));
                            let w = [x.weight, ycell.weight, z.weight];
                            let mut noise = [0.0; 2];
                            for (n, value) in noise.iter_mut().enumerate().take(noises) {
                                *value = interpolate(w, &mut |[di, dj, dk]| {
                                    let i = if di == 0 { x.corner } else { x.corner + 1 };
                                    let j = if dj == 0 {
                                        ycell.corner
                                    } else {
                                        ycell.corner + 1
                                    };
                                    let k = if dk == 0 { z.corner } else { z.corner + 1 };
                                    corner_at(i, j, k)[n]
                                });
                            }
                            carver.air(noise, threshold)
                        }
                    };
                    if air {
                        carved |= 1 << sy;
                    }
                }
                caves.carved[sz * EDGE + sx] = carved;
            }
        }
    }
}

/// Returns the height of sample `s` of a chunk at `level` whose bottom
/// sample is at `bottom`.
fn sample_height(bottom: i32, level: u8, s: usize) -> i32 {
    (i64::from(bottom) + ((s as i64) << level)) as i32
}

/// Returns the first and the last sample, along y, of a chunk at `level`
/// whose bottom sample is at `bottom` that `carver` can carve over the
/// columns of `inputs`: within its reach and below the highest surface.
fn samples_reached(
    carver: &Carver,
    inputs: &CaveInputs,
    level: u8,
    bottom: i32,
) -> Option<[usize; 2]> {
    let reach = carver.reach?;
    let (least, most) = inputs.surfaces();
    let mut found: Option<[usize; 2]> = None;
    for s in 0..EDGE {
        let height = f64::from(sample_height(bottom, level, s)) + 0.5;
        // Some column's depth there lies within the reach: from the most
        // surface less the height down to the least surface less it.
        let depths = Bound {
            least: least - height,
            most: most - height,
        };
        let meets = depths.most > 0.0
            && depths.most >= reach.depth.least
            && depths.least <= reach.depth.most
            && reach.height.contains(height);
        if meets {
            found = Some(match found {
                Some([first, _]) => [first, s],
                None => [s, s],
            });
        }
    }
    found
}

/// The cells and corners a chunk's samples read along one axis.
struct Axis {
    /// Each sample's cell and corner indexes and weight.
    samples: Vec<AxisSample>,
    /// The grid corners read, by index, rising.
    corners: Vec<i64>,
    /// The grid cells the samples lie in, rising.
    cells: Vec<AxisCell>,
    /// Whether any cell holds more than one sample.
    shared: bool,
}

/// A sample along an axis.
struct AxisSample {
    /// The index, among the axis's corners, of its cell's near corner.
    corner: usize,
    /// The index of its cell among the axis's cells.
    cell: usize,
    /// Its weight within the cell.
    weight: f64,
}

/// A grid cell along an axis that samples lie in.
#[derive(Clone, Copy)]
struct AxisCell {
    /// The index, among the axis's corners, of its near corner.
    near: usize,
    /// Whether a sample in it reads its far corner.
    far: bool,
    /// The first and the last sample in it, along the axis.
    samples: [usize; 2],
    /// The least and the most of its samples' heights, y + 0.5, along y.
    heights: [f64; 2],
}

impl AxisCell {
    /// Returns the indexes of the corners its samples read.
    fn corners(&self) -> std::ops::RangeInclusive<usize> {
        self.near..=self.near + usize::from(self.far)
    }
}

impl Axis {
    /// Returns the cells and corners of the samples at `positions`, rising,
    /// on an axis of cells `size` voxels long.
    fn new(positions: impl Iterator<Item = i64>, size: i32) -> Self {
        let size = i64::from(size);
        let mut corners: Vec<i64> = Vec::new();
        let mut cells: Vec<AxisCell> = Vec::new();
        let mut cell_indexes: Vec<i64> = Vec::new();
        let mut samples = Vec::new();
        let mut shared = false;
        for (s, position) in positions.enumerate() {
            let index = position.div_euclid(size);
            let weight = (position - index * size) as f64 / size as f64;
            if corners.last() != Some(&index) && corners.last() != Some(&(index + 1)) {
                corners.push(index);
            }
            let near = corners
                .iter()
                .rposition(|corner| *corner == index)
                .expect("the corner was added");
            if weight != 0.0 && corners.get(near + 1) != Some(&(index + 1)) {
                corners.push(index + 1);
            }
            let height = position as f64 + 0.5;
            match cell_indexes.last() == Some(&index) {
                true => {
                    shared = true;
                    let cell = cells.last_mut().expect("the cell was added");
                    cell.far |= weight != 0.0;
                    cell.samples[1] = s;
                    cell.heights[1] = height;
                }
                false => {
                    cell_indexes.push(index);
                    cells.push(AxisCell {
                        near,
                        far: weight != 0.0,
                        samples: [s, s],
                        heights: [height, height],
                    });
                }
            }
            samples.push(AxisSample {
                corner: near,
                cell: cells.len() - 1,
                weight,
            });
        }
        Self {
            samples,
            corners,
            cells,
            shared,
        }
    }
}

/// The least and the most of a group of columns' inputs: their surfaces,
/// slopes and kept noise fields.
#[derive(Clone, Debug)]
struct ColumnBounds {
    surface: Bound,
    slope: Bound,
    fields: Vec<Bound>,
}

impl ColumnBounds {
    /// Returns the bounds over the columns of the x cell `x` and the z cell
    /// `z` of `inputs`.
    fn of(inputs: &CaveInputs, xs: &Axis, zs: &Axis, x: usize, z: usize) -> Self {
        let [x0, x1] = xs.cells[x].samples;
        let [z0, z1] = zs.cells[z].samples;
        let mut bounds: Option<Self> = None;
        for sz in z0..=z1 {
            for sx in x0..=x1 {
                let at = sz * EDGE + sx;
                let surface = Bound::exactly(inputs.surfaces[at]);
                let slope = Bound::exactly(inputs.slopes[at]);
                let fields = inputs.fields(at).iter().map(|v| Bound::exactly(*v));
                bounds = Some(match bounds {
                    None => Self {
                        surface,
                        slope,
                        fields: fields.collect(),
                    },
                    Some(mut bounds) => {
                        bounds.surface = bounds.surface.hull(surface);
                        bounds.slope = bounds.slope.hull(slope);
                        for (bound, field) in bounds.fields.iter_mut().zip(fields) {
                            *bound = bound.hull(field);
                        }
                        bounds
                    }
                });
            }
        }
        bounds.expect("a cell holds samples")
    }

    /// Returns the bound on `carver`'s openness or width over the columns,
    /// at voxels whose heights lie in `heights`.
    fn amounts(&self, carver: &Carver, kept: &[KeptInput], heights: [f64; 2]) -> Bound {
        let height = Bound::between(heights[0], heights[1]);
        let depth = Bound {
            least: self.surface.least - heights[1],
            most: self.surface.most - heights[0],
        };
        carver.amount.bound(&mut |input: &Input| match input {
            Input::BuiltIn(BuiltInInput::Depth) => depth,
            Input::BuiltIn(BuiltInInput::Height) => height,
            Input::BuiltIn(BuiltInInput::SurfaceHeight) => self.surface,
            Input::BuiltIn(BuiltInInput::Slope) => self.slope,
            Input::Key(_) | Input::Cue(_) => match kept_place(kept, input) {
                Some(at) => self.fields[at],
                None => Bound::exactly(0.0),
            },
            _ => Bound::exactly(0.0),
        })
    }
}

/// The inputs of a chunk's 32 × 32 sample columns to the carvers, x fastest:
/// each column's kept surface and slope, and its kept noise fields and
/// value maps in voxels' units.
#[derive(Clone, Debug, PartialEq)]
pub struct CaveInputs {
    surfaces: Vec<f64>,
    slopes: Vec<f64>,
    fields: Vec<f64>,
    count: usize,
}

impl CaveInputs {
    /// Returns the inputs of the sample columns of `tile`, its cells
    /// (1, 1) to (32, 32), each as the tile holds it: the fill column where
    /// a cell lies beyond the rectangle. `kept` are the keys of the noise
    /// fields and value maps the inputs hold, each of which the tile keeps.
    ///
    /// # Panics
    ///
    /// If the tile doesn't keep an input of `kept`.
    pub fn of_tile(tile: &ColumnTile, kept: &[KeptInput]) -> Self {
        let at: Vec<(usize, f64)> = kept
            .iter()
            .map(|key| {
                let at = tile
                    .fields()
                    .iter()
                    .position(|field| field == key)
                    .expect("the tile keeps the inputs the carvers read");
                (at, key.step())
            })
            .collect();
        let count = at.len();
        let mut inputs = Self {
            surfaces: Vec::with_capacity(EDGE * EDGE),
            slopes: Vec::with_capacity(EDGE * EDGE),
            fields: Vec::with_capacity(EDGE * EDGE * count),
            count,
        };
        for j in 1..TILE_EDGE - 1 {
            for i in 1..TILE_EDGE - 1 {
                let column = tile.column([i, j]);
                let values = tile.field_values([i, j]);
                inputs.surfaces.push(column.surface());
                inputs.slopes.push(column.slope());
                inputs
                    .fields
                    .extend(at.iter().map(|&(at, step)| fixed::value(values[at], step)));
            }
        }
        inputs
    }

    /// Returns the inputs of a chunk all of whose columns are `column`,
    /// such as the fill column, whose `count` kept noise fields read 0.
    pub fn uniform(column: &KeptColumn, count: usize) -> Self {
        Self {
            surfaces: vec![column.surface(); EDGE * EDGE],
            slopes: vec![column.slope(); EDGE * EDGE],
            fields: vec![0.0; EDGE * EDGE * count],
            count,
        }
    }

    /// Returns the column of sample `[sx, sz]`, with `kept` the keys of its
    /// noise fields.
    pub fn column<'a>(
        &'a self,
        [sx, sz]: [usize; 2],
        kept: &'a [KeptInput],
    ) -> CaveColumn<'a> {
        let at = sz * EDGE + sx;
        CaveColumn {
            surface: self.surfaces[at],
            slope: self.slopes[at],
            fields: self.fields(at),
            kept,
        }
    }

    /// Returns the noise fields of the column at `at`.
    fn fields(&self, at: usize) -> &[f64] {
        &self.fields[at * self.count..(at + 1) * self.count]
    }

    /// Returns the least and the most surface of the columns.
    fn surfaces(&self) -> (f64, f64) {
        let mut least = f64::INFINITY;
        let mut most = f64::NEG_INFINITY;
        for surface in &self.surfaces {
            if *surface < least {
                least = *surface;
            }
            if *surface > most {
                most = *surface;
            }
        }
        (least, most)
    }
}

/// Which samples of a chunk the carvers carve: see [`Caves::chunk`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkCaves {
    /// For each sample column, x fastest, a bit for each sample from the
    /// bottom up.
    carved: Vec<u32>,
    /// How many samples, carver by carver, their cells' corners decided.
    decided: u32,
}

impl ChunkCaves {
    /// Returns whether the sample `[sx, sy, sz]` is carved.
    pub fn carved(&self, [sx, sy, sz]: [usize; 3]) -> bool {
        self.carved[sz * EDGE + sx] & (1 << sy) != 0
    }

    /// Returns how many times a carver's cell corners decided a sample
    /// without interpolating, over every carver: for the tests, which
    /// check that decided cells occur.
    pub fn decided(&self) -> u32 {
        self.decided
    }

    /// Returns how many samples are carved.
    pub fn count(&self) -> u32 {
        self.carved.iter().map(|bits| bits.count_ones()).sum()
    }
}

#[cfg(feature = "precompute")]
mod spread;
#[cfg(feature = "precompute")]
pub use spread::{ROOM_GRID_EDGE, ROOM_HEIGHTS, room_spread};
