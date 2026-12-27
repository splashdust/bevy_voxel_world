//! Room noise spread
//!
//! This module samples the noise of a room carver so an editor can show the
//! distribution of values in the terrain panel.

use super::Carver;
use crate::bound::Bound;
use crate::spread::{Grid, Spread};

/// How many cells the room spread's grid has along each side at most.
pub const ROOM_GRID_EDGE: u32 = 128;

/// How many heights the room spread samples each column at.
pub const ROOM_HEIGHTS: u32 = 8;

/// Returns where a room carver's noise n lies, after its style and its
/// warp: a spread over −1..1 of n sampled on a grid of 128 × 128 cells over
/// the rectangle of columns from `from` to `to`, cut as the surface's
/// spreads' grid is, at 8 heights spaced s·v apart from 0 down, s the
/// carver's feature size and v its vertical stretch.
///
/// The panel draws the room threshold 1 − 2·openness against it, so a
/// person sees how much of the rock a given openness opens.
pub fn room_spread(carver: &Carver, from: [i64; 2], to: [i64; 2]) -> Spread {
    let grid = Grid::with_edge(from, to, ROOM_GRID_EDGE);
    let step = carver.feature_size() * carver.vertical_stretch();
    let mut samples = Vec::new();
    for [x, z] in grid.samples() {
        for m in 0..ROOM_HEIGHTS {
            let y = -(f64::from(m) * step);
            samples.push(carver.noise_at([x as f64, y, z as f64])[0]);
        }
    }
    Spread::of(Bound::between(-1.0, 1.0), samples)
}
