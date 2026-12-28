//! River courses
//!
//! This module turns the paths found by [`crate::rivers`] into smooth courses
//! with meanders. Each path runs from a source or confluence to the next
//! confluence, a lake, the sea or the terrain edge. Joining column centres
//! directly would leave a zigzag along the grid. The pass applies [`smooth`]
//! and [`meander`] in that order before sampling.
//!
//! - **Smoothing** is as many rounds of Chaikin's corner cutting as the
//!   smoothing setting says. A round puts a point a quarter and another
//!   three quarters along each segment, and keeps the course's first and
//!   last points, so a course still meets the confluence, the lake or the
//!   sea where the drainage put its ends. A course of fewer than 3 points is
//!   left as it is. Each point carries a level and a flow, mixed as its
//!   position is.
//! - **Meandering** moves each point sideways, along the normal of the
//!   chord between its neighbours, by
//!   `amplitude · (n(φ) + 0.5 · n′(2φ + 0.37))`, where n and n′ are the
//!   crate's 1D gradient noise ([`line`]) along the course, seeded by the
//!   hash of the course's first column in the world and, for n′, a fixed second
//!   derivation from it. The phase φ starts at 0 and grows at each step by
//!   its length over the wavelength at the point, which is the meander
//!   length times the river's width there, at least the min meander length.
//!   The amplitude is the meander times that width, and a point's width is
//!   sized from its flow as the pass sizes a river. The bend fades out by a
//!   smoothstep of the distance from either end over half a wavelength, so
//!   the ends stay where they are, and by 1 − s / meander slope, kept within
//!   0 to 1, where s is the course's steepness, the drop of its level from
//!   its first point to its last, over its length: a course as steep as the
//!   meander slope or steeper doesn't meander. A meander of 0, or a course
//!   shorter than a voxel, leaves the course as it is.
//!
//! Everything is `f64` in the crate's exact operations, and the noise is
//! seeded by the crate's integer hash, so a course comes out the same on
//! every platform and thread count.
//!
//! [`line`]: crate::noise

use crate::hash::{Seed, hash};
use crate::noise::line::line;
use crate::settings::Water as Settings;

use super::shape;

/// Seeds a course's noise: hashed with the course's first column, in the
/// world.
const COURSE: u64 = 0x5249_5645_5243_5253;

/// The derivation of the second noise's seed from the first's.
const SECOND: u64 = 2;

/// A place on a river's course: where it lies, in columns from the
/// rectangle's corner, and its level and flow.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub x: f64,
    pub z: f64,
    pub level: f64,
    pub flow: f64,
}

impl Point {
    /// Returns the point `t` of the way from `self` to `other`, its level
    /// and flow mixed as its position is.
    pub fn mix(self, other: Point, t: f64) -> Point {
        Point {
            x: self.x + (other.x - self.x) * t,
            z: self.z + (other.z - self.z) * t,
            level: self.level + (other.level - self.level) * t,
            flow: self.flow + (other.flow - self.flow) * t,
        }
    }
}

/// Returns the seed of the course whose first column is the world column
/// (`x`, `z`).
pub fn seed(x: i64, z: i64) -> Seed {
    Seed(hash(hash(COURSE, x), z))
}

/// Cuts `course`'s corners by `rounds` rounds of Chaikin's, its ends kept.
pub fn smooth(course: &[Point], rounds: u64) -> Vec<Point> {
    let mut points = course.to_vec();
    for _ in 0..rounds {
        if points.len() < 3 {
            break;
        }
        points = chaikin(&points);
    }
    points
}

/// One round of Chaikin's corner cutting, the ends kept.
fn chaikin(points: &[Point]) -> Vec<Point> {
    let last = points.len() - 1;
    let mut cut = Vec::with_capacity(2 * points.len());
    cut.push(points[0]);
    for (k, segment) in points.windows(2).enumerate() {
        if k > 0 {
            cut.push(segment[0].mix(segment[1], 0.25));
        }
        if k + 1 < last {
            cut.push(segment[0].mix(segment[1], 0.75));
        }
    }
    cut.push(points[last]);
    cut
}

/// Returns the smoothstep of `d` over `reach`: 0 at 0 and 1 from `reach`.
fn fade(d: f64, reach: f64) -> f64 {
    let u = (d / reach).clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// Bends `course` sideways by the noise seeded by `seed`, as the module
/// docs say. Its first and last points stay.
pub fn meander(course: &mut [Point], settings: &Settings, seed: Seed) {
    let count = course.len();
    if settings.meander <= 0.0 || count < 3 {
        return;
    }
    let mut along = vec![0.0f64; count];
    for k in 1..count {
        let (dx, dz) = (course[k].x - course[k - 1].x, course[k].z - course[k - 1].z);
        along[k] = along[k - 1] + (dx * dx + dz * dz).sqrt();
    }
    let length = along[count - 1];
    if length < 1.0 {
        return;
    }
    let drop = course[0].level - course[count - 1].level;
    let steepness = if drop > 0.0 { drop / length } else { 0.0 };
    let straight = if settings.meander_slope > 0.0 {
        1.0 - steepness / settings.meander_slope
    } else if steepness > 0.0 {
        0.0
    } else {
        1.0
    };
    let straight = straight.clamp(0.0, 1.0);
    if straight <= 0.0 {
        return;
    }
    let second = Seed(hash(seed.0, SECOND));
    let before = course.to_vec();
    let mut phase = 0.0f64;
    for k in 0..count {
        let (width, _) = shape(before[k].flow, settings);
        let mut wave = settings.meander_length * width;
        if wave < settings.min_meander_length {
            wave = settings.min_meander_length;
        }
        if wave <= 0.0 {
            continue;
        }
        if k > 0 {
            phase += (along[k] - along[k - 1]) / wave;
        }
        let a = before[if k > 0 { k - 1 } else { 0 }];
        let b = before[if k + 1 < count { k + 1 } else { count - 1 }];
        let (tx, tz) = (b.x - a.x, b.z - a.z);
        let mut chord = (tx * tx + tz * tz).sqrt();
        if chord < 1e-9 {
            chord = 1e-9;
        }
        let (nx, nz) = (-tz / chord, tx / chord);
        let reach = 0.5 * wave;
        let amplitude = settings.meander
            * width
            * straight
            * fade(along[k], reach)
            * fade(length - along[k], reach);
        let offset =
            amplitude * (line(seed, phase) + 0.5 * line(second, 2.0 * phase + 0.37));
        course[k].x = before[k].x + nx * offset;
        course[k].z = before[k].z + nz * offset;
    }
}

/// Returns `course` smoothed and bent: what the pass samples. `first` is
/// the course's first column, (x, z) in the world.
pub fn shaped(course: &[Point], settings: &Settings, first: (i64, i64)) -> Vec<Point> {
    let mut points = smooth(course, settings.smoothing);
    meander(&mut points, settings, seed(first.0, first.1));
    points
}
