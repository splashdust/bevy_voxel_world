//! Noise tiles
//!
//! This module computes noise fields on demand across a [`Tile`]. A request
//! for one cell first evaluates the fields it depends on, then caches the
//! requested field for the whole tile. A [`Column`] is a tile with one cell.

use std::marker::PhantomData;

use uuid::Uuid;

use super::basis;
use super::field::{self, CornerCache};
use super::taylor::{MAX_ORDER, MAX_TERMS, Taylor, terms};
use super::{FieldJet, NoiseFields};
use crate::cue_map::reading_terms;
use crate::curve::{Input, Reading};
use crate::jet::Jet;

/// What a tile holds of a field.
enum Held {
    /// It hasn't been asked for.
    NotYet,
    /// It's being worked out, so a field that follows it in a cycle, which
    /// the one checker refuses, reads 0.
    Working,
    /// It's been worked out.
    Done {
        /// How many coefficients each value holds.
        terms: usize,
        /// The field's values, cell by cell.
        values: Vec<f64>,
        /// Its warp's displacements, cell by cell, x's then z's.
        warps: Vec<f64>,
    },
}

/// A tile of columns: cells every 2^L columns along each axis from a
/// column, at LOD level L, each standing on the column at its minimum
/// corner and sampled at that column's centre.
///
/// It works out a noise field across every cell the first time any cell
/// asks for it, and each cell gets the bits that a [`Column`] of its column
/// gets. Its values carry the derivatives `J` carries: an `f64` alone, a
/// [`Jet2`](crate::Jet2) with its gradient, or a [`HessianJet`] with its
/// second derivatives too.
///
/// [`HessianJet`]: super::HessianJet
pub struct Tile<'a, J> {
    /// The fields it works out.
    fields: &'a NoiseFields,
    /// The size of the tile, in cells along x and along z.
    size: [u32; 2],
    /// Each cell's position, by rows along x.
    positions: Vec<[f64; 2]>,
    /// Each cell's column, by rows along x.
    columns: Vec<[i64; 2]>,
    /// What it holds of each field, by its index.
    held: Vec<Held>,
    /// How many times it's worked out each field, by its index.
    evaluations: Vec<u32>,
    /// What it holds of each enabled value map, by its index: how many
    /// coefficients each reading holds, and the readings, cell by cell.
    maps: Vec<Option<(usize, Vec<f64>)>>,
    /// How many times it's read each value map across it, by its index.
    map_evaluations: Vec<u32>,
    /// What it holds of each cue reading, by its index: how many
    /// coefficients each reading holds, and the readings, cell by cell.
    reads: Vec<Option<(usize, Vec<f64>)>>,
    /// How many times it's read each cue reading across it, by its index.
    read_evaluations: Vec<u32>,
    /// Where each enabled cue map's wobble puts each cell's position, by
    /// the map's index: how many coefficients each coordinate holds, and the
    /// x and then the z coordinate of each cell.
    wobbles: Vec<Option<(usize, Vec<f64>)>>,
    jet: PhantomData<J>,
}

impl<'a, J: FieldJet> Tile<'a, J> {
    /// Returns a tile of `fields` whose first cell stands on the column
    /// `origin`, with `size` cells along x and along z, each 2^`level`
    /// columns from the next.
    ///
    /// # Panics
    ///
    /// If `level` is 32 or more.
    pub(crate) fn new(
        fields: &'a NoiseFields,
        origin: [i32; 2],
        level: u8,
        size: [u32; 2],
    ) -> Self {
        assert!(level < 32, "an LOD level is below 32");
        let spacing = 1i64 << level;
        let column =
            |origin: i32, cell: u32| i64::from(origin) + i64::from(cell) * spacing;
        let cells = size[0] as usize * size[1] as usize;
        let mut positions = Vec::with_capacity(cells);
        let mut columns = Vec::with_capacity(cells);
        for j in 0..size[1] {
            for i in 0..size[0] {
                let at = [column(origin[0], i), column(origin[1], j)];
                positions.push(at.map(|along| along as f64 + 0.5));
                columns.push(at);
            }
        }
        Self::of(fields, size, positions, columns)
    }

    /// Returns a tile of `fields` whose cells, one after the other along x,
    /// stand on the columns `columns`, wherever they lie, each sampled at its
    /// column's centre. Each cell gets the bits a [`Column`] of its column
    /// gets.
    pub(crate) fn scattered(fields: &'a NoiseFields, columns: &[[i32; 2]]) -> Self {
        let columns: Vec<[i64; 2]> = columns.iter().map(|at| at.map(i64::from)).collect();
        let positions = columns
            .iter()
            .map(|at| at.map(|along| along as f64 + 0.5))
            .collect();
        Self::of(fields, [columns.len() as u32, 1], positions, columns)
    }

    /// Returns a tile of `size` cells at `positions`, standing on `columns`.
    fn of(
        fields: &'a NoiseFields,
        size: [u32; 2],
        positions: Vec<[f64; 2]>,
        columns: Vec<[i64; 2]>,
    ) -> Self {
        Self {
            fields,
            size,
            positions,
            columns,
            held: fields.plans.iter().map(|_| Held::NotYet).collect(),
            evaluations: vec![0; fields.plans.len()],
            maps: vec![None; fields.maps.len()],
            map_evaluations: vec![0; fields.maps.len()],
            reads: vec![None; fields.reads.len()],
            read_evaluations: vec![0; fields.reads.len()],
            wobbles: vec![None; fields.cue_maps.len()],
            jet: PhantomData,
        }
    }

    /// Returns the value of the noise field or the enabled value map `key`
    /// at `cell`, or none if there's no such field, map or cell.
    pub fn field(&mut self, key: Uuid, cell: [u32; 2]) -> Option<J> {
        let at = self.cell(cell)?;
        let Some(field) = self.fields.index(key) else {
            let map = self.fields.map_index(key)?;
            let (terms, values) = self.read_map(map);
            return Some(J::from_terms(&values[at * terms..(at + 1) * terms]));
        };
        self.work_out(field, &mut |_| {});
        match &self.held[field] {
            Held::Done { terms, values, .. } => {
                Some(J::from_terms(&values[at * terms..(at + 1) * terms]))
            }
            _ => None,
        }
    }

    /// Returns the reading `reading` of the map cue `cue` of an enabled cue
    /// map at `cell`, or none if there's no such cue or cell.
    pub fn cue(&mut self, cue: Uuid, reading: Reading, cell: [u32; 2]) -> Option<J> {
        let at = self.cell(cell)?;
        let read = self.fields.read_index(cue, reading)?;
        self.read_cue(read);
        let (terms, values) = self.reads[read].as_ref()?;
        Some(J::from_terms(&values[at * terms..(at + 1) * terms]))
    }

    /// Returns how many times the tile has worked out the reading `reading`
    /// of the map cue `cue`: 1 once anything has asked for it or for a field
    /// whose settings or steerings follow it, and 0 until then.
    pub fn cue_evaluations(&self, cue: Uuid, reading: Reading) -> u32 {
        self.fields
            .read_index(cue, reading)
            .map_or(0, |read| self.read_evaluations[read])
    }

    /// Returns how far the warp of the noise field `key` moves `cell`'s
    /// position, along x and along z: 0 where the field has no warp. None if
    /// there's no such field or cell.
    pub fn warp(&mut self, key: Uuid, cell: [u32; 2]) -> Option<[J; 2]> {
        let (field, at) = (self.fields.index(key)?, self.cell(cell)?);
        self.work_out(field, &mut |_| {});
        match &self.held[field] {
            Held::Done { terms, warps, .. } => {
                let along = |axis: usize| {
                    let start = (2 * at + axis) * terms;
                    J::from_terms(&warps[start..start + terms])
                };
                Some([along(0), along(1)])
            }
            _ => None,
        }
    }

    /// Returns how many times the tile has worked out the noise field
    /// `key`: 1 once anything has asked for it or for a field whose settings
    /// follow it, and 0 until then.
    pub fn evaluations(&self, key: Uuid) -> u32 {
        if let Some(field) = self.fields.index(key) {
            return self.evaluations[field];
        }
        self.fields
            .map_index(key)
            .map_or(0, |map| self.map_evaluations[map])
    }

    /// Reads the value map of index `map` across the tile, unless it's
    /// held, and returns how many coefficients each reading holds, and the
    /// readings, cell by cell.
    fn read_map(&mut self, map: usize) -> (usize, &[f64]) {
        if self.maps[map].is_none() {
            let order = self.fields.map_order(map, J::ORDER);
            let count = terms(order);
            let mut values = Vec::with_capacity(self.columns.len() * count);
            let mut coefficients = [0.0; MAX_TERMS];
            for column in &self.columns {
                match &self.fields.maps[map].1 {
                    Some(cells) => cells.terms(
                        &self.fields.within,
                        *column,
                        order,
                        &mut coefficients,
                    ),
                    None => coefficients = [0.0; MAX_TERMS],
                }
                values.extend_from_slice(&coefficients[..count]);
            }
            self.maps[map] = Some((count, values));
            self.map_evaluations[map] += 1;
        }
        let (count, values) = self.maps[map].as_ref().expect("the map was just read");
        (*count, values)
    }

    /// Reads the cue reading of index `read` across the tile, unless it's
    /// held.
    fn read_cue(&mut self, read: usize) {
        if self.reads[read].is_some() {
            return;
        }
        let fields = self.fields;
        let plan = fields.reads[read];
        let map = &fields.cue_maps[plan.map];
        let order = fields.read_order(read, J::ORDER);
        let count = terms(order);
        let wobble = map.axes.is_some().then(|| self.wobble(plan.map));
        let readings = map.readings.as_deref();
        let mut values = Vec::with_capacity(self.columns.len() * count);
        let mut series = [0.0; MAX_TERMS];
        for (at, column) in self.columns.iter().enumerate() {
            if !fields.within.contains(*column) {
                values.extend(std::iter::repeat_n(0.0, count));
                continue;
            }
            match wobble {
                None => {
                    reading_terms(
                        readings,
                        plan.cue,
                        plan.reading,
                        self.positions[at],
                        order,
                        &mut series,
                    );
                    values.extend_from_slice(&series[..count]);
                }
                Some(held) => {
                    let (_, moved) = self.wobbles[plan.map].as_ref().expect("held");
                    let q = &moved[at * 2 * held..(at + 1) * 2 * held];
                    let (qx, qz) = q.split_at(held);
                    reading_terms(
                        readings,
                        plan.cue,
                        plan.reading,
                        [qx[0], qz[0]],
                        order,
                        &mut series,
                    );
                    let composed = compose_series(order, &series, qx, qz);
                    values.extend_from_slice(&composed[..count]);
                }
            }
        }
        self.reads[read] = Some((count, values));
        self.read_evaluations[read] += 1;
    }

    /// Works out where the wobble of the cue map of index `map` puts each
    /// cell's position, unless it's held, and returns how many coefficients
    /// each coordinate holds.
    fn wobble(&mut self, map: usize) -> usize {
        if let Some((held, _)) = &self.wobbles[map] {
            return *held;
        }
        let order = self.fields.cue_map_order(map, J::ORDER);
        let count = terms(order);
        let moved = match order {
            0 => self.wobble_across::<1>(map, count),
            1 => self.wobble_across::<3>(map, count),
            2 => self.wobble_across::<6>(map, count),
            3 => self.wobble_across::<10>(map, count),
            _ => self.wobble_across::<15>(map, count),
        };
        self.wobbles[map] = Some((count, moved));
        count
    }

    /// Returns the x and the z coordinate of each cell's position moved by
    /// the wobble of the cue map of index `map`, each cut to `count`
    /// coefficients, carrying the derivatives `N` coefficients hold.
    fn wobble_across<const N: usize>(&self, map: usize, count: usize) -> Vec<f64> {
        let plan = &self.fields.cue_maps[map];
        let axes = plan.axes.as_ref().expect("a wobble has axes");
        let p: Vec<[Taylor<N>; 2]> = self
            .positions
            .iter()
            .map(|&[x, z]| [Taylor::variable(x, 0), Taylor::variable(z, 1)])
            .collect();
        let mut cache = CornerCache::for_positions(p.len());
        let [w1, w2] = [0, 1].map(|axis| field::fbm(&axes[axis], &p, &mut cache));
        let mut moved = Vec::with_capacity(p.len() * 2 * count);
        for at in 0..p.len() {
            let x = p[at][0] + w1[at] * plan.strength;
            moved.extend_from_slice(&x.0[..count]);
            let z = p[at][1] + w2[at] * plan.strength;
            moved.extend_from_slice(&z.0[..count]);
        }
        moved
    }

    /// Returns the index of `cell` among the tile's positions.
    fn cell(&self, [i, j]: [u32; 2]) -> Option<usize> {
        (i < self.size[0] && j < self.size[1])
            .then(|| j as usize * self.size[0] as usize + i as usize)
    }

    /// Works out the noise field `key` across the tile now, after the
    /// fields its settings follow, unless it's held, and calls `finished`
    /// with the key of each field as it finishes across the tile: the
    /// fields it follows first, each before what follows it.
    pub(crate) fn work_out_observed(
        &mut self,
        key: Uuid,
        finished: &mut dyn FnMut(Uuid),
    ) {
        if let Some(field) = self.fields.index(key) {
            self.work_out(field, finished);
        } else if let Some(map) = self.fields.map_index(key) {
            self.read_map(map);
        }
    }

    /// Works out the field of index `field` across the tile, after the
    /// fields its settings follow, unless it's held, calling `finished`
    /// with the key of each field it works out as it finishes.
    fn work_out(&mut self, field: usize, finished: &mut dyn FnMut(Uuid)) {
        if !matches!(self.held[field], Held::NotYet) {
            return;
        }
        self.held[field] = Held::Working;
        let plan = &self.fields.plans[field];
        for key in &plan.follows {
            if let Some(followed) = self.fields.index(*key) {
                self.work_out(followed, finished);
            } else if let Some(map) = self.fields.map_index(*key) {
                self.read_map(map);
            }
        }
        for (cue, reading) in &plan.cue_follows {
            if let Some(read) = self.fields.read_index(*cue, *reading) {
                self.read_cue(read);
            }
        }
        let order = self.fields.order(field, J::ORDER);
        let inside = match plan.needs_an_order_more() {
            true => (order + 1).min(MAX_ORDER),
            false => order,
        };
        let terms = terms(order);
        let (values, warps) = match inside {
            0 => self.across::<1>(field, terms),
            1 => self.across::<3>(field, terms),
            2 => self.across::<6>(field, terms),
            3 => self.across::<10>(field, terms),
            _ => self.across::<15>(field, terms),
        };
        self.held[field] = Held::Done {
            terms,
            values,
            warps,
        };
        self.evaluations[field] += 1;
        finished(self.fields.plans[field].key);
    }

    /// Works out the field of index `field` across the tile, carrying the
    /// derivatives `N` coefficients hold, and returns its values and its
    /// warp's displacements cut to `terms` coefficients each.
    fn across<const N: usize>(&self, field: usize, terms: usize) -> (Vec<f64>, Vec<f64>) {
        let fields = self.fields;
        let (held, maps, reads) = (&self.held, &self.maps, &self.reads);
        let mut inputs = |at: usize, input: &Input| -> Taylor<N> {
            let key = match input {
                Input::Key(key) => key,
                Input::Cue(cue) => {
                    // A cue of no enabled cue map reads 0.
                    return match fields
                        .read_index(cue.cue, cue.reading)
                        .and_then(|read| reads[read].as_ref())
                    {
                        Some((terms, values)) => {
                            Taylor::from_terms(&values[at * terms..(at + 1) * terms])
                        }
                        None => Taylor::constant(0.0),
                    };
                }
                // The one checker refuses a built-in input here.
                Input::BuiltIn(_) => return Taylor::constant(0.0),
            };
            if let Some(followed) = fields.index(*key) {
                return match &held[followed] {
                    Held::Done { terms, values, .. } => {
                        Taylor::from_terms(&values[at * terms..(at + 1) * terms])
                    }
                    _ => Taylor::constant(0.0),
                };
            }
            match fields.map_index(*key).and_then(|map| maps[map].as_ref()) {
                Some((terms, values)) => {
                    Taylor::from_terms(&values[at * terms..(at + 1) * terms])
                }
                None => Taylor::constant(0.0),
            }
        };
        let mut cache = CornerCache::for_positions(self.positions.len());
        let across = field::across::<N>(
            &fields.plans[field],
            &self.positions,
            &mut inputs,
            &mut cache,
        );
        let mut values = Vec::with_capacity(across.values.len() * terms);
        for value in &across.values {
            values.extend_from_slice(&value.0[..terms]);
        }
        let mut warps = Vec::with_capacity(across.warps.len() * 2 * terms);
        for warp in &across.warps {
            for axis in warp {
                warps.extend_from_slice(&axis.0[..terms]);
            }
        }
        (values, warps)
    }
}

/// Returns the series `series` of a reading about the position that
/// coordinates `qx` and `qz` give, composed with them as functions of a
/// column's position, cut to the order `order`.
fn compose_series(
    order: u8,
    series: &[f64; MAX_TERMS],
    qx: &[f64],
    qz: &[f64],
) -> [f64; MAX_TERMS] {
    fn compose<const N: usize>(
        series: &[f64; MAX_TERMS],
        qx: &[f64],
        qz: &[f64],
    ) -> [f64; MAX_TERMS] {
        let reading = Taylor::<N>::from_terms(series);
        let du = Taylor::<N>::from_terms(qx).with_value(0.0);
        let dw = Taylor::<N>::from_terms(qz).with_value(0.0);
        let composed = basis::compose(&reading, du, dw);
        let mut out = [0.0; MAX_TERMS];
        out[..N].copy_from_slice(&composed.0);
        out
    }
    match order {
        0 => compose::<1>(series, qx, qz),
        1 => compose::<3>(series, qx, qz),
        2 => compose::<6>(series, qx, qz),
        3 => compose::<10>(series, qx, qz),
        _ => compose::<15>(series, qx, qz),
    }
}

/// A column: the noise fields at its centre, each worked out the first
/// time something asks for it, and at most once.
///
/// A field whose settings follow other fields asks for them first. Its
/// values carry the derivatives `J` carries, as a [`Tile`]'s do.
pub struct Column<'a, J>(Tile<'a, J>);

impl<'a, J: FieldJet> Column<'a, J> {
    /// Returns the column `column` of `fields`.
    pub(crate) fn new(fields: &'a NoiseFields, column: [i32; 2]) -> Self {
        Self(Tile::new(fields, column, 0, [1, 1]))
    }

    /// Returns the value of the noise field `key`, or none if there's no
    /// such field.
    pub fn field(&mut self, key: Uuid) -> Option<J> {
        self.0.field(key, [0, 0])
    }

    /// Returns the reading `reading` of the map cue `cue` of an enabled cue
    /// map at the column, or none if there's no such cue.
    pub fn cue(&mut self, cue: Uuid, reading: Reading) -> Option<J> {
        self.0.cue(cue, reading, [0, 0])
    }

    /// Returns how many times the column has worked out the reading
    /// `reading` of the map cue `cue`: 1 once anything has asked for it, or
    /// for a field whose settings or steerings follow it, and 0 until then.
    pub fn cue_evaluations(&self, cue: Uuid, reading: Reading) -> u32 {
        self.0.cue_evaluations(cue, reading)
    }

    /// Returns how far the warp of the noise field `key` moves the column's
    /// centre, along x and along z: 0 where the field has no warp. None if
    /// there's no such field.
    pub fn warp(&mut self, key: Uuid) -> Option<[J; 2]> {
        self.0.warp(key, [0, 0])
    }

    /// Returns how many times the column has worked out the noise field
    /// `key`: 1 once anything has asked for it or for a field whose
    /// settings follow it, and 0 until then.
    pub fn evaluations(&self, key: Uuid) -> u32 {
        self.0.evaluations(key)
    }
}
