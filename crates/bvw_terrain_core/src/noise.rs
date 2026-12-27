//! Noise fields
//!
//! This module builds [`NoiseFields`] from terrain settings. A [`Column`] or
//! [`Tile`] evaluates each field on first use. Each column gets a value from
//! −1 to 1 and its analytic gradient, with second derivatives available on
//! request. The module also bounds values and slopes over a box of columns.
//!
//! # A field
//!
//! A field sums octaves of the [`basis()`], Perlin-style 2D gradient noise
//! with a quintic fade, whose bound is exactly ±1. Every length is in
//! voxels, and a column (x, z) is worked out at its centre,
//! (x + 0.5, z + 0.5).
//!
//! - **Octaves.** Octave 0's wavelength λ₀ is the field's feature size, and
//!   each further octave's is the previous one's divided by the lacunarity.
//!   Each octave's position is the previous one's turned by
//!   [[0.8, −0.6], [0.6, 0.8]], so octave i reads the basis at
//!   Rⁱ·p / λᵢ + oᵢ, with oᵢ an offset hashed from its seed: see
//!   [`Octave`]. Every octave the settings ask for is worked out, however
//!   fine.
//! - **Style.** Each octave's basis value n becomes n for fBm,
//!   2(1 − |n|)² − 1 for ridged and 2|n| − 1 for billow. Where n is exactly
//!   0, the derivatives of |n| are taken as 0.
//! - **Amplitudes.** Octave 0's amplitude A₀ is 1 and each further one's is
//!   the previous one's times the roughness r. The field's value is
//!   Σ wᵢ·nᵢ / Σ Aᵢ, where wᵢ is Aᵢ with the smoothings' factors.
//! - **Smoothing.** With a = Σⱼ₍ⱼ<ᵢ₎ Aⱼ·nⱼ / Σⱼ₍ⱼ<ᵢ₎ Aⱼ, the normalised
//!   sum of the octaves before octave i by their own amplitudes, valley
//!   smoothing v multiplies wᵢ by 1 − v + v·(a + 1)/2, worked out as
//!   1 − v·((1 − a)·0.5), and slope smoothing s divides it by
//!   1 + s·|λ₀∇a|². So a is the plain sum, not the smoothed one: a sum of
//!   smoothed octaves would need ever higher derivatives of the octaves
//!   before for an exact gradient, one order more for each octave, where
//!   the plain sum's gradient needs only the second derivatives. A setting
//!   that is the number 0 changes nothing and isn't worked out, and one that
//!   reads 0 at a column changes no value there.
//! - **Warp.** With a warp strength other than the number 0, the octaves
//!   read their positions at p + strength·(w₁(p), w₂(p)), each wᵢ an fBm of
//!   the basis with the warp size as its feature size, the warp octaves,
//!   roughness 0.5 and lacunarity 2. One level of warp only: no field warps
//!   another.
//! - **Seeds.** A field's effective seed is the hash of the terrain seed
//!   and its seed number. Its octaves derive their seeds from the effective
//!   seed's part 0 by their index; its warp's axis a from its part 1 by a,
//!   and each octave of an axis from the axis's seed by its index.
//!
//! # Settings that follow fields
//!
//! Roughness, valley smoothing, slope smoothing and warp strength are each
//! a number, or a curve over other noise fields read at the column. Every
//! other setting of a field is a plain number. A field is worked out at
//! most once per column, and only when something asks for it or for a field
//! that follows it, after the fields its settings follow. A setting may
//! follow a value map too, read at the column as [`crate::value_map`] says,
//! at most once per column and only when something asks for it, from the
//! cells [`NoiseFields::with_value_maps`] is given, or a cue reading, read
//! from the readings [`NoiseFields::with_painted_maps`] is given, as
//! [`crate::cue_map`] says, at the cue map's wobbled position, at most
//! once per column too.
//!
//! # Field steering
//!
//! A field's steerings move its finished value, after its octaves,
//! smoothing and warp, toward their targets: one cue map's steerings
//! together, f + Σ w·s·(T − f), the maps one after another in the order the
//! steerings first name each, and the result kept within −1..1, which a
//! steering whose cue weighs exactly 0 leaves alone and costs nothing.
//! Everything that follows the field sees the steered value.
//!
//! # Derivatives
//!
//! Values carry the derivatives their [`FieldJet`] carries: none for an
//! `f64`, the gradient for a [`Jet2`], and the second derivatives too for a
//! [`HessianJet`]. A field with slope smoothing takes the gradient of the
//! plain sum of its octaves, so it carries one order more inside it than is
//! asked of it, through its octaves, its warp and the fields its roughness
//! and warp strength follow, and its gradient is exact. The fields its
//! other settings follow carry the order asked of it. Derivatives are
//! carried to the fourth order at most, so they stay exact through a chain
//! of three slope-smoothed fields, each following the next, when a
//! gradient is asked for, and the one checker refuses deeper chains. Second
//! derivatives stay exact through a chain of two: through a chain of three,
//! a [`HessianJet`]'s second derivatives leave out the fifth order's part.
//!
//! Each value has the same bits whatever derivatives are carried with it,
//! and so has each derivative.
//!
//! # Tiles
//!
//! A [`Tile`] works out a field a field at a time across every cell, an
//! octave at a time across them, sharing between cells only what gives the
//! same bits as working out each alone: each lattice cell's corner hashes.
//! Each cell's position comes from its column, never from stepping across
//! the tile, so every cell gets the bits its [`Column`] gets.
//!
//! # Bounds over a box
//!
//! [`NoiseFields::bound`] bounds a field's value, gradient, slope, and the
//! norms of its second and third derivatives, over a [`ColumnBox`] from the
//! settings and the box alone, and [`NoiseFields::warp_bound`] its warp's
//! displacement along each axis. A field's slope bound takes the second
//! derivatives of the fields its settings follow, and its second
//! derivatives' bound takes their third, so a slope-smoothed field, whose
//! factor takes the second derivatives of its plain sum, bounds its third
//! derivatives as infinite. So a slope-smoothed field whose settings follow
//! a slope-smoothed field bounds its second derivatives as infinite, though
//! its value and its slope still get bounds worth reading.
//!
//! - An octave is bounded by its value and gradient at the middle of the
//!   box it reads, in lattice units, and the basis's largest Hessian norm,
//!   and never beyond its bounds over the whole plane: ±1 for its value, and
//!   the basis's steepest gradient over its wavelength for its slope. A
//!   warped octave reads the box that the warp's bounds move the box to, and
//!   its gradient carries the bounds on the warp's Jacobian.
//! - Styles, smoothing, warps and curves bound by interval arithmetic on
//!   what they're made of, and curves as [`Setting::box_bound`] says. Slope
//!   smoothing's factor bounds its gradient by the most s·g/(1 + s·g²)²
//!   and g²/(1 + s·g²)² can be over every g, as well. A field's value never
//!   leaves −1..1.
//!
//! [`Jet2`]: crate::Jet2
//! [`Setting::box_bound`]: crate::Setting::box_bound

mod basis;
pub(crate) mod bounds;
mod field;
pub(crate) mod line;
pub(crate) mod taylor;
mod tile;

use std::collections::BTreeMap;
use std::sync::Arc;

use uuid::Uuid;

use crate::Jet2;
use crate::bound::BoxBound;
use crate::cue_map::{CueReadings, PaintedMaps};
use crate::curve::Reading;
use crate::hash::Seed;
use crate::settings::{NoiseField, PaintedMapKind, TerrainSettings};
use crate::value_map::{ValueMap, ValueMaps, Within};
pub(crate) use bounds::Bounds;
pub use field::Octave;
use field::{FieldPlan, Octaves};
use taylor::{MAX_ORDER, Taylor};
pub use tile::{Column, Tile};

/// A number with its derivatives over a column's position up to an order,
/// which a noise field's value can be worked out as: an `f64` alone, a
/// [`Jet2`] with its gradient, or a [`HessianJet`] with its second
/// derivatives too.
pub trait FieldJet: Copy + sealed::FromTerms {}

impl FieldJet for f64 {}
impl FieldJet for Jet2 {}
impl FieldJet for HessianJet {}

pub(crate) mod sealed {
    /// Keeps [`FieldJet`](super::FieldJet) to the crate's three, and builds
    /// one from a value's Taylor coefficients: 1, x, z, x², xz, z².
    pub trait FromTerms {
        /// The order of the derivatives it carries.
        const ORDER: u8;

        /// Returns it from the Taylor coefficients `terms`, which hold at
        /// least its order's.
        fn from_terms(terms: &[f64]) -> Self;
    }

    impl FromTerms for f64 {
        const ORDER: u8 = 0;

        fn from_terms(terms: &[f64]) -> Self {
            terms[0]
        }
    }

    impl FromTerms for crate::Jet2 {
        const ORDER: u8 = 1;

        fn from_terms(terms: &[f64]) -> Self {
            Self {
                value: terms[0],
                gradient: [terms[1], terms[2]],
            }
        }
    }

    impl FromTerms for super::HessianJet {
        const ORDER: u8 = 2;

        fn from_terms(terms: &[f64]) -> Self {
            let mixed = terms[4];
            Self {
                value: terms[0],
                gradient: [terms[1], terms[2]],
                hessian: [[terms[3] * 2.0, mixed], [mixed, terms[5] * 2.0]],
            }
        }
    }
}

/// A number with its gradient and its second derivatives over a column's
/// position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HessianJet {
    /// The number.
    pub value: f64,
    /// Its derivatives along x and along z.
    pub gradient: [f64; 2],
    /// Its second derivatives: ∂²/∂x², ∂²/∂x∂z, then ∂²/∂z∂x, ∂²/∂z².
    pub hessian: [[f64; 2]; 2],
}

/// Returns the basis under `seed` at `position`, in lattice units: the
/// Perlin-style gradient noise every noise field sums octaves of.
///
/// Each lattice corner's gradient is one of the square [−1, 1]²'s corners
/// or its edges' middles, picked by the top three bits of the hash of the
/// seed and the corner's coordinates, and the fade across a cell is
/// 6t⁵ − 15t⁴ + 10t³. The value lies within ±1, reached only at the middle
/// of a cell whose corners' gradients all point at it or all away from it.
/// The cell is the floor of each coordinate, and the fraction within it is
/// the coordinate less that, which is exact.
pub fn basis<J: FieldJet>(seed: Seed, position: [f64; 2]) -> J {
    let series: Taylor<6> = basis::at(seed, position[0], position[1]);
    J::from_terms(&series.0)
}

/// A box of columns: every column from `least` to `most` along each axis,
/// both included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColumnBox {
    /// The least column along x and along z.
    pub least: [i32; 2],
    /// The most column along x and along z.
    pub most: [i32; 2],
}

/// The noise fields of a terrain's settings, ready to work out, with the
/// value maps their settings and their callers can follow.
#[derive(Clone, Debug)]
pub struct NoiseFields {
    /// Each field's plan, in the settings' order.
    plans: Vec<FieldPlan>,
    /// Each field's index, by its key. A key that two fields share, which
    /// the one checker refuses, names the first.
    keys: BTreeMap<Uuid, usize>,
    /// The order each field is worked out to when a column or tile asks for
    /// derivatives of each order up to 2, by the field's index.
    orders: [Vec<u8>; 3],
    /// Each enabled value map of the settings, in the settings' order: its
    /// key and its cells, none where they aren't held, which reads 0.
    maps: Vec<(Uuid, Option<Arc<ValueMap>>)>,
    /// Each value map's index, by its key.
    map_keys: BTreeMap<Uuid, usize>,
    /// The order each value map is read to when a column or tile asks for
    /// derivatives of each order up to 2, by the map's index.
    map_orders: [Vec<u8>; 3],
    /// What the value maps read within: the terrain rectangle.
    within: Within,
    /// Each enabled cue map of the settings, in the settings' order.
    cue_maps: Vec<CueMapPlan>,
    /// Each reading of each cue of each enabled cue map, in the order of the
    /// maps, their cues and [`Reading::ALL`].
    reads: Vec<ReadPlan>,
    /// Each reading's index, by its cue's key and the reading. A key that
    /// two cues share names the first.
    read_keys: BTreeMap<(Uuid, Reading), usize>,
    /// The order each reading is read to when a column or tile asks for
    /// derivatives of each order up to 2, by the reading's index.
    read_orders: [Vec<u8>; 3],
}

/// An enabled cue map, ready to read.
#[derive(Clone, Debug)]
struct CueMapPlan {
    /// How far its borders wobble.
    strength: f64,
    /// The octaves of the wobble's two axes, unless its strength is 0.
    axes: Option<[Octaves; 2]>,
    /// Its readings, none where they aren't held: it reads as unpainted.
    readings: Option<Arc<CueReadings>>,
}

/// One reading of one cue of an enabled cue map.
#[derive(Clone, Copy, Debug)]
struct ReadPlan {
    /// The cue map's index among the enabled ones.
    map: usize,
    /// The cue's index among its map's, in the settings' order.
    cue: usize,
    reading: Reading,
}

impl NoiseFields {
    /// Returns the noise fields of `settings`, whose value maps read as
    /// unpainted.
    pub fn new(settings: &TerrainSettings) -> Self {
        Self::with_painted_maps(settings, &PaintedMaps::new())
    }

    /// Returns the noise fields of `settings`, with the cells of their
    /// value maps that `maps` holds. A value map whose cells it doesn't
    /// hold, or that the settings disable, reads as unpainted, 0.
    pub fn with_value_maps(settings: &TerrainSettings, maps: &ValueMaps) -> Self {
        Self::with_painted_maps(settings, &PaintedMaps::of_values(maps.clone()))
    }

    /// Returns the noise fields of `settings`, with the painted maps `painted`
    /// holds. A painted map it doesn't hold, or that the settings disable,
    /// reads as unpainted.
    pub fn with_painted_maps(settings: &TerrainSettings, painted: &PaintedMaps) -> Self {
        let maps = painted.values();
        let mut cue_owner = BTreeMap::new();
        for map in &settings.painted_maps {
            if let PaintedMapKind::Cues(cues) = &map.kind
                && map.enabled
            {
                for cue in &cues.cues {
                    cue_owner.entry(cue.key).or_insert(map.key);
                }
            }
        }
        let mut fields = Self::of(&settings.noise_fields, settings.seed, &cue_owner);
        for map in &settings.painted_maps {
            let PaintedMapKind::Cues(cues) = &map.kind else {
                continue;
            };
            if !map.enabled {
                continue;
            }
            let seed = cues.effective_seed(settings.seed);
            let axes = (cues.wobble_strength != 0.0).then(|| {
                [0, 1].map(|axis| {
                    Octaves::new(seed.derive(1).derive(axis), 3, cues.wobble_size, 2.0)
                })
            });
            let at = fields.cue_maps.len();
            fields.cue_maps.push(CueMapPlan {
                strength: cues.wobble_strength,
                axes,
                readings: painted.readings(map.key).cloned(),
            });
            for (cue_at, cue) in cues.cues.iter().enumerate() {
                for reading in Reading::ALL {
                    let index = fields.reads.len();
                    fields.reads.push(ReadPlan {
                        map: at,
                        cue: cue_at,
                        reading,
                    });
                    fields.read_keys.entry((cue.key, reading)).or_insert(index);
                }
            }
        }
        let rectangle = &settings.rectangle;
        fields.within = Within::new(
            [rectangle.from.x, rectangle.from.z],
            [rectangle.to.x, rectangle.to.z],
        );
        fields.maps = settings
            .painted_maps
            .iter()
            .filter(|map| map.enabled && matches!(map.kind, PaintedMapKind::Values))
            .map(|map| (map.key, maps.get(map.key).cloned()))
            .collect();
        for (index, (key, _)) in fields.maps.iter().enumerate() {
            fields.map_keys.entry(*key).or_insert(index);
        }
        let orders = [0, 1, 2].map(|asked| fields.orders_for(asked));
        fields.orders = orders.clone().map(|(orders, _, _)| orders);
        fields.map_orders = orders.clone().map(|(_, maps, _)| maps);
        fields.read_orders = orders.map(|(_, _, reads)| reads);
        fields
    }

    /// Returns the noise fields `fields` under the terrain seed `terrain`,
    /// with no value maps and no cue maps, whose steerings apply where
    /// `cue_maps` names the cue map of their cue.
    fn of(
        fields: &[NoiseField],
        terrain: crate::TerrainSeed,
        cue_maps: &BTreeMap<Uuid, Uuid>,
    ) -> Self {
        let plans: Vec<FieldPlan> = fields
            .iter()
            .map(|field| FieldPlan::new(field, terrain, cue_maps))
            .collect();
        let mut keys = BTreeMap::new();
        for (index, plan) in plans.iter().enumerate() {
            keys.entry(plan.key).or_insert(index);
        }
        Self {
            plans,
            keys,
            orders: [Vec::new(), Vec::new(), Vec::new()],
            maps: Vec::new(),
            map_keys: BTreeMap::new(),
            map_orders: [Vec::new(), Vec::new(), Vec::new()],
            within: Within::new([0, 0], [0, 0]),
            cue_maps: Vec::new(),
            reads: Vec::new(),
            read_keys: BTreeMap::new(),
            read_orders: [Vec::new(), Vec::new(), Vec::new()],
        }
    }

    /// Returns the order each field and each value map is worked out to
    /// when `asked` is asked of every field and map: at least that, at
    /// least the order of each field that follows it, and at least the
    /// order inside each slope-smoothed field whose roughness or warp
    /// strength follows it.
    ///
    /// The cue readings follow the same rule: each is read to at least the
    /// order of each field whose settings or steerings follow it, and of the
    /// inside of each slope-smoothed field whose roughness or warp strength
    /// does.
    ///
    /// The one checker counts orders the same way, and refuses settings
    /// whose gradients this would carry to an order past [`MAX_ORDER`].
    fn orders_for(&self, asked: u8) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut orders = vec![asked; self.plans.len()];
        let mut map_orders = vec![asked; self.maps.len()];
        let mut read_orders = vec![asked; self.reads.len()];
        // Each pass raises a field to what its followers need; the orders
        // only rise, and stop at the highest, so they settle.
        loop {
            let mut changed = false;
            for (index, plan) in self.plans.iter().enumerate() {
                let inside = match plan.needs_an_order_more() {
                    true => (orders[index] + 1).min(MAX_ORDER),
                    false => orders[index],
                };
                for key in &plan.follows {
                    let needed = match plan.in_sum.contains(key) {
                        true => inside,
                        false => orders[index],
                    };
                    if let Some(followed) = self.index(*key)
                        && orders[followed] < needed
                    {
                        orders[followed] = needed;
                        changed = true;
                    }
                    if let Some(map) = self.map_index(*key)
                        && map_orders[map] < needed
                    {
                        map_orders[map] = needed;
                    }
                }
                for cue in &plan.cue_follows {
                    let needed = match plan.cue_in_sum.contains(cue) {
                        true => inside,
                        false => orders[index],
                    };
                    if let Some(read) = self.read_keys.get(cue)
                        && read_orders[*read] < needed
                    {
                        read_orders[*read] = needed;
                    }
                }
            }
            if !changed {
                return (orders, map_orders, read_orders);
            }
        }
    }

    /// Returns the index of the value map `key` among the enabled ones.
    pub(crate) fn map_index(&self, key: Uuid) -> Option<usize> {
        self.map_keys.get(&key).copied()
    }

    /// Returns the order the value map of index `map` is read to when
    /// `asked` is asked of it.
    fn map_order(&self, map: usize, asked: u8) -> u8 {
        self.map_orders[asked as usize][map]
    }

    /// Returns the bounds over `columns` on the value map of index `map`'s
    /// reading and on its derivatives.
    pub(crate) fn map_bound(&self, map: usize, columns: ColumnBox) -> BoxBound {
        match &self.maps[map].1 {
            Some(cells) => cells.bound(&self.within, columns),
            None => BoxBound::exactly(0.0),
        }
    }

    /// Returns the index of the reading `reading` of the cue `cue` of an
    /// enabled cue map.
    pub(crate) fn read_index(&self, cue: Uuid, reading: Reading) -> Option<usize> {
        self.read_keys.get(&(cue, reading)).copied()
    }

    /// Returns the order the reading of index `read` is read to when `asked`
    /// is asked of it.
    fn read_order(&self, read: usize, asked: u8) -> u8 {
        self.read_orders[asked as usize][read]
    }

    /// Returns the order the cue map of index `map`'s wobble is worked out
    /// to when `asked` is asked of everything: the highest of its readings'.
    fn cue_map_order(&self, map: usize, asked: u8) -> u8 {
        let mut order = asked;
        for (index, read) in self.reads.iter().enumerate() {
            if read.map == map && self.read_order(index, asked) > order {
                order = self.read_order(index, asked);
            }
        }
        order
    }

    /// Returns the index of the field `key`.
    pub(crate) fn index(&self, key: Uuid) -> Option<usize> {
        self.keys.get(&key).copied()
    }

    /// Returns the keys of the fields among `keys`, and of every field
    /// their settings follow, directly or through other fields, in the
    /// settings' order: the fields worked out when those are asked for.
    pub(crate) fn with_followed(
        &self,
        keys: impl IntoIterator<Item = Uuid>,
    ) -> Vec<Uuid> {
        let mut reached = vec![false; self.plans.len()];
        let mut next: Vec<usize> =
            keys.into_iter().filter_map(|key| self.index(key)).collect();
        while let Some(field) = next.pop() {
            if std::mem::replace(&mut reached[field], true) {
                continue;
            }
            next.extend(
                self.plans[field]
                    .follows
                    .iter()
                    .filter_map(|key| self.index(*key)),
            );
        }
        self.plans
            .iter()
            .zip(reached)
            .filter(|(_, reached)| *reached)
            .map(|(plan, _)| plan.key)
            .collect()
    }

    /// Returns the order the field of index `field` is worked out to when
    /// `asked` is asked of it.
    fn order(&self, field: usize, asked: u8) -> u8 {
        self.orders[asked as usize][field]
    }

    /// Returns the column `column`, which works out each field the first
    /// time it's asked for.
    pub fn column<J: FieldJet>(&self, column: [i32; 2]) -> Column<'_, J> {
        Column::new(self, column)
    }

    /// Returns a tile whose first cell stands on the column `origin`, with
    /// `size` cells along x and along z, each 2^`level` columns from the
    /// next: the cells of an LOD level `level`.
    ///
    /// # Panics
    ///
    /// If `level` is 32 or more.
    pub fn tile<J: FieldJet>(
        &self,
        origin: [i32; 2],
        level: u8,
        size: [u32; 2],
    ) -> Tile<'_, J> {
        Tile::new(self, origin, level, size)
    }

    /// Returns a tile whose cells stand on the scattered columns `columns`,
    /// one after the other along x: see [`Tile::scattered`].
    pub(crate) fn scattered<J: FieldJet>(&self, columns: &[[i32; 2]]) -> Tile<'_, J> {
        Tile::scattered(self, columns)
    }

    /// Returns the octaves of the field `key`, from the first, or none if
    /// there's no such field.
    pub fn octaves(&self, key: Uuid) -> Option<impl Iterator<Item = Octave> + '_> {
        let plan = &self.plans[self.index(key)?];
        Some(plan.octaves.iter().map(|(octave, _)| octave))
    }

    /// Returns the octaves of the warp's axis `axis`, 0 for w₁ or 1 for w₂,
    /// of the field `key`, from the first, or none if there's no such field
    /// or it has no warp.
    pub fn warp_octaves(
        &self,
        key: Uuid,
        axis: usize,
    ) -> Option<impl Iterator<Item = Octave> + '_> {
        let plan = &self.plans[self.index(key)?];
        let octaves = plan.warp.as_ref()?.axes.get(axis)?;
        Some(octaves.iter().map(|(octave, _)| octave))
    }

    /// Returns the bounds over `columns` of every field, each worked out
    /// the first time it's asked for.
    pub(crate) fn bounds(&self, columns: ColumnBox) -> Bounds<'_> {
        Bounds::new(self, columns)
    }

    /// Returns the bounds over `columns` on the value of the field or the
    /// enabled value map `key` and on its derivatives, or none if there's
    /// no such field or map.
    pub fn bound(&self, key: Uuid, columns: ColumnBox) -> Option<BoxBound> {
        bounds::Bounds::new(self, columns).of_key(key)
    }

    /// Returns the bounds over `columns` on the reading `reading` of the map
    /// cue `cue` of an enabled cue map and on its derivatives, or none if
    /// there's no such cue.
    pub fn cue_bound(
        &self,
        cue: Uuid,
        reading: Reading,
        columns: ColumnBox,
    ) -> Option<BoxBound> {
        bounds::Bounds::new(self, columns).of_cue(cue, reading)
    }

    /// Returns the fold of the warp of the field `key` over `columns`: the
    /// most its warp strength's magnitude can be there, by the strength's
    /// bound, times the steeper of the warp's two axes' slope bounds, |∇w₁|
    /// and |∇w₂|, each per voxel. None if there's no such field or it has
    /// no warp. Past 1, the warp can fold the ground over itself.
    pub fn warp_fold(&self, key: Uuid, columns: ColumnBox) -> Option<f64> {
        let field = self.index(key)?;
        bounds::Bounds::new(self, columns).warp_fold(field)
    }

    /// Returns the bounds over `columns` on how far the warp of the field
    /// `key` moves a position, along x and along z: exactly 0 where the
    /// field has no warp. None if there's no such field.
    pub fn warp_bound(&self, key: Uuid, columns: ColumnBox) -> Option<[BoxBound; 2]> {
        let field = self.index(key)?;
        Some(bounds::Bounds::new(self, columns).field(field).warp)
    }
}
