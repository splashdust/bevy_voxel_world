//! Sampling surface inputs
//!
//! This module samples ranges, spreads, pictures and noise field warp folds
//! across the terrain rectangle. Each query depends only on the settings and
//! gives the same answer across platforms.

use uuid::Uuid;

use super::Surface;
use crate::Jet2;
use crate::bound::Bound;
use crate::cue_map::range_of as reading_range;
use crate::curve::Reading;
use crate::noise::ColumnBox;
use crate::spread::{Grid, Spread};

/// An input whose values a [`Spread`] or a [`Picture`] shows, each with its
/// whole range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Sampled {
    /// A noise field's values as noise layers read them, before the fill
    /// margin's blend, over −1..1.
    NoiseField(Uuid),
    /// A value map's readings over 0..1.
    ValueMap(Uuid),
    /// A map cue's reading, its weight and level over 0..1 and its distance
    /// in over 0..1,024 voxels, as the noise fields read it.
    CueReading(Uuid, Reading),
    /// The kept slope, in degrees, over 0..90.
    Slope,
    /// The kept surface, over the range its samples on the grid hold.
    SurfaceHeight,
    /// The surface the stack leaves below the entry with this key, which is
    /// the surface after the entry beneath it, before the fill margin, over
    /// the range its samples on the grid hold.
    SurfaceBelow(Uuid),
    /// The surface the stack leaves after the entry with this key, before
    /// the fill margin, over the range its samples on the grid hold. A
    /// disabled entry leaves the surface below it.
    SurfaceAfter(Uuid),
    /// The kept water depth, from 0 to the deepest water over the grid, at
    /// least 1 voxel.
    WaterDepth,
    /// The kept distance to water, in voxels, from 0 to 8⅓, the value it
    /// reads beyond the cap.
    DistanceToWater,
    /// The kept height above water, from its least to its greatest over the
    /// samples that have one.
    HeightAboveWater,
    /// The kept flow, from 1 to the greatest flow over the grid and at
    /// least 2, in 48 bins equal on a logarithmic axis.
    Flow,
}

impl Sampled {
    /// Returns whether this input's range is what its samples on the grid
    /// hold, rather than fixed: a surface's, whose bounds over the whole
    /// rectangle are far too loose to show its values over.
    pub fn ranges_over_samples(&self) -> bool {
        matches!(
            self,
            Self::SurfaceHeight
                | Self::SurfaceBelow(_)
                | Self::SurfaceAfter(_)
                | Self::WaterDepth
                | Self::HeightAboveWater
                | Self::Flow
        )
    }

    /// Returns the value of this built-in input in the kept column `kept`,
    /// or none where it has none, or isn't one of a column's own: the
    /// surface height, the slope, water depth, distance to water, height
    /// above water and flow.
    pub fn of_kept(&self, kept: &crate::column::KeptColumn) -> Option<f64> {
        match self {
            Self::SurfaceHeight => Some(kept.surface()),
            Self::Slope => Some(kept.slope()),
            Self::WaterDepth => Some(kept.water_depth()),
            Self::DistanceToWater => Some(kept.distance()),
            Self::HeightAboveWater => kept.height_above_water(),
            Self::Flow => Some(f64::from(kept.flow)),
            _ => None,
        }
    }

    /// Returns whether this input is one a column keeps of its own, that a
    /// spread reads from stored columns where they're current.
    pub fn is_kept(&self) -> bool {
        matches!(
            self,
            Self::SurfaceHeight
                | Self::Slope
                | Self::WaterDepth
                | Self::DistanceToWater
                | Self::HeightAboveWater
                | Self::Flow
        )
    }
}

/// A picture of an input over the terrain rectangle: one value a pixel.
#[derive(Clone, Debug, PartialEq)]
pub struct Picture {
    /// Its width and its height, in pixels.
    pub size: [u32; 2],
    /// Each pixel's value, row by row from the rectangle's `from`, each row
    /// along x: the value of the column that holds the pixel's centre, or
    /// NaN where that column lies beyond what an `i32` holds.
    pub values: Vec<f64>,
    /// The range to colour the values over: the input's range, as its spread
    /// has it. A surface's range is what its samples on the grid hold, so a
    /// pixel's value can lie a little beyond it.
    pub range: Bound,
}

impl Picture {
    /// Returns the column that holds the centre of the pixel `pixel` of a
    /// picture `size` pixels over the rectangle from `from`, inclusive, to
    /// `to`, exclusive: along each axis, `from` plus ⌊(2p + 1)·w / 2s⌋,
    /// where p is the pixel, s the picture's size and w the rectangle's
    /// width.
    pub fn column(
        from: [i64; 2],
        to: [i64; 2],
        size: [u32; 2],
        pixel: [u32; 2],
    ) -> [i64; 2] {
        [0, 1].map(|axis| {
            let width = (i128::from(to[axis]) - i128::from(from[axis])).max(0);
            let centre = (2 * i128::from(pixel[axis]) + 1) * width;
            let along = centre / (2 * i128::from(size[axis].max(1)));
            (i128::from(from[axis]) + along) as i64
        })
    }
}

impl Surface {
    /// Returns the grid that spreads sample over the terrain rectangle.
    pub fn grid(&self) -> Grid {
        let [from, to] = self.rectangle;
        Grid::new(from, to)
    }

    /// Returns the range of `sampled`, or none if it names no noise field or
    /// stack entry of the settings: a noise field's is −1..1 and the
    /// slope's 0..90, and a surface's is what its samples on the
    /// [`grid`](Self::grid) hold, which this works out: see
    /// [`range_of`](Self::range_of).
    pub fn range(&self, sampled: &Sampled) -> Option<Bound> {
        match sampled.ranges_over_samples() {
            true => self.range_of(sampled, &self.samples(sampled)?),
            false => self.range_of(sampled, &[]),
        }
    }

    /// Returns the range of `sampled` given its samples on the
    /// [`grid`](Self::grid), or none if it names no noise field or stack
    /// entry of the settings. A noise field's is −1..1 and the slope's 0..90,
    /// whatever the samples. A surface's is the lowest and the highest of
    /// `samples`, rounded outward to whole voxels, and widened by a voxel
    /// each side if that leaves it empty; with no samples, it's the
    /// surface's bounds over the rectangle, rounded outward. Those bounds
    /// hold every sample, which a debug assertion checks.
    pub fn range_of(&self, sampled: &Sampled, samples: &[f64]) -> Option<Bound> {
        let bound = match sampled {
            Sampled::NoiseField(key) => {
                return self.fields.index(*key).map(|_| Bound {
                    least: -1.0,
                    most: 1.0,
                });
            }
            Sampled::ValueMap(key) => {
                return self.fields.map_index(*key).map(|_| Bound {
                    least: 0.0,
                    most: 1.0,
                });
            }
            Sampled::CueReading(cue, reading) => {
                return self
                    .fields
                    .read_index(*cue, *reading)
                    .map(|_| reading_range(*reading));
            }
            Sampled::Slope => {
                return Some(Bound {
                    least: 0.0,
                    most: 90.0,
                });
            }
            Sampled::WaterDepth
            | Sampled::DistanceToWater
            | Sampled::HeightAboveWater
            | Sampled::Flow => return Some(self.water_range(sampled, samples)),
            Sampled::SurfaceHeight => {
                self.bound_with(self.rectangle_box(), false)?.kept_surface
            }
            Sampled::SurfaceBelow(entry) => {
                let end = self.entry(*entry)?;
                let within = self.within_rectangle(self.rectangle_box())?;
                self.stack_bound(within, end).value
            }
            Sampled::SurfaceAfter(entry) => {
                let end = self.entry(*entry)? + 1;
                let within = self.within_rectangle(self.rectangle_box())?;
                self.stack_bound(within, end).value
            }
        };
        let Some(&first) = samples.first() else {
            return Some(outward(bound));
        };
        let mut found = Bound {
            least: first,
            most: first,
        };
        for &sample in samples {
            debug_assert!(
                bound.contains(sample),
                "the sample {sample} lies within its bounds {bound:?}"
            );
            if sample < found.least {
                found.least = sample;
            }
            if sample > found.most {
                found.most = sample;
            }
        }
        let range = outward(found);
        Some(match range.least < range.most {
            true => range,
            false => Bound {
                least: range.least - 1.0,
                most: range.most + 1.0,
            },
        })
    }

    /// Returns the samples of `sampled` on the [`grid`](Self::grid), or none
    /// if it names no noise field or stack entry of the settings. A sample
    /// whose column lies beyond what an `i32` holds isn't worked out.
    pub fn samples(&self, sampled: &Sampled) -> Option<Vec<f64>> {
        self.range_of(sampled, &[])?;
        Some(
            self.grid()
                .samples()
                .filter_map(|column| self.sample(sampled, column))
                .collect(),
        )
    }

    /// Returns the value of `sampled` at `column`, worked out from that
    /// column alone, or none if `sampled` names no noise field or stack
    /// entry of the settings, or the column lies beyond the terrain
    /// rectangle or beyond what an `i32` holds.
    pub fn sample(&self, sampled: &Sampled, column: [i64; 2]) -> Option<f64> {
        if !self.contains(column) {
            return None;
        }
        let at = [
            i32::try_from(column[0]).ok()?,
            i32::try_from(column[1]).ok()?,
        ];
        match sampled {
            Sampled::NoiseField(key) | Sampled::ValueMap(key) => {
                self.fields.column::<f64>(at).field(*key)
            }
            Sampled::CueReading(cue, reading) => {
                self.fields.column::<f64>(at).cue(*cue, *reading)
            }
            Sampled::Slope => Some(self.column(at)?.kept.slope()),
            Sampled::SurfaceHeight => Some(self.column(at)?.kept.surface()),
            Sampled::WaterDepth
            | Sampled::DistanceToWater
            | Sampled::HeightAboveWater
            | Sampled::Flow => sampled.of_kept(&self.column(at)?.kept),
            Sampled::SurfaceBelow(entry) => {
                let end = self.entry(*entry)?;
                let mut noise = self.fields.tile::<Jet2>(at, 0, [1, 1]);
                Some(self.stack_until(&mut noise, [0, 0], end, column).value)
            }
            Sampled::SurfaceAfter(entry) => {
                let end = self.entry(*entry)? + 1;
                let mut noise = self.fields.tile::<Jet2>(at, 0, [1, 1]);
                Some(self.stack_until(&mut noise, [0, 0], end, column).value)
            }
        }
    }

    /// Returns the spread of `sampled` over its range, sampled on the
    /// [`grid`](Self::grid), or none if it names no noise field or stack
    /// entry of the settings. A sample whose column lies beyond what an
    /// `i32` holds isn't worked out, and isn't counted.
    pub fn spread(&self, sampled: &Sampled) -> Option<Spread> {
        self.spread_of(sampled, self.samples(sampled)?)
    }

    /// Returns the spread of `samples`, the samples of `sampled` on the
    /// [`grid`](Self::grid), over its [range](Self::range_of), or none if
    /// `sampled` names no noise field or stack entry of the settings.
    pub fn spread_of(&self, sampled: &Sampled, samples: Vec<f64>) -> Option<Spread> {
        let range = self.range_of(sampled, &samples)?;
        Some(match sampled {
            Sampled::Flow => Spread::of_logarithmic(range, samples),
            _ => Spread::of(range, samples),
        })
    }

    /// Returns the range of a water input over its samples: see
    /// [`Sampled`].
    fn water_range(&self, sampled: &Sampled, samples: &[f64]) -> Bound {
        let mut greatest = f64::NEG_INFINITY;
        let mut least = f64::INFINITY;
        for &sample in samples {
            if sample > greatest {
                greatest = sample;
            }
            if sample < least {
                least = sample;
            }
        }
        match sampled {
            Sampled::WaterDepth => Bound {
                least: 0.0,
                most: match greatest > 1.0 {
                    true => greatest,
                    false => 1.0,
                },
            },
            Sampled::DistanceToWater => Bound {
                least: 0.0,
                most: crate::column::fixed::distance_to_water(
                    crate::column::fixed::BEYOND_THE_CAP,
                ),
            },
            Sampled::Flow => Bound {
                least: 1.0,
                most: match greatest > 2.0 {
                    true => greatest,
                    false => 2.0,
                },
            },
            _ => match samples.is_empty() {
                true => Bound {
                    least: 0.0,
                    most: 1.0,
                },
                false => Bound {
                    least,
                    most: greatest,
                },
            },
        }
    }

    /// Returns the column that holds the centre of the pixel `pixel` of a
    /// picture `size` pixels over the terrain rectangle: see
    /// [`Picture::column`].
    pub fn picture_column(&self, size: [u32; 2], pixel: [u32; 2]) -> [i64; 2] {
        let [from, to] = self.rectangle;
        Picture::column(from, to, size, pixel)
    }

    /// Returns a picture `size` pixels of `sampled` over the terrain
    /// rectangle, or none if it names no noise field or stack entry of the
    /// settings.
    pub fn picture(&self, sampled: &Sampled, size: [u32; 2]) -> Option<Picture> {
        let range = self.range(sampled)?;
        let mut values = Vec::with_capacity(size[0] as usize * size[1] as usize);
        for y in 0..size[1] {
            for x in 0..size[0] {
                let column = self.picture_column(size, [x, y]);
                values.push(self.sample(sampled, column).unwrap_or(f64::NAN));
            }
        }
        Some(Picture {
            size,
            values,
            range,
        })
    }

    /// Returns the fold of the warp of the noise field `key` over the
    /// terrain rectangle, or none if there's no such field or it has no
    /// warp: see [`NoiseFields::warp_fold`](crate::noise::NoiseFields::warp_fold).
    pub fn warp_fold(&self, key: Uuid) -> Option<f64> {
        self.fields.warp_fold(key, self.rectangle_box())
    }

    /// Returns the box of the terrain rectangle's columns, kept within what
    /// an `i32` holds.
    fn rectangle_box(&self) -> ColumnBox {
        let [from, to] = self.rectangle;
        let within =
            |column: i64| column.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        ColumnBox {
            least: from.map(within),
            most: to.map(|to| within(to - 1)),
        }
    }
}

/// Returns `bound` rounded outward to whole voxels.
fn outward(bound: Bound) -> Bound {
    Bound {
        least: bound.least.floor(),
        most: bound.most.ceil(),
    }
}
