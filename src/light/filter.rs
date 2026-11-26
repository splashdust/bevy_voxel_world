//! Light filters
//!
//! This module holds what light reads of the translucent materials of a
//! world. [`FilterTable`] lists the light filter of each translucent
//! material. [`LightFilters`] holds the light filters of one chunk, found
//! while its inputs are built, and [`rounds`] turns the drop of a filter into
//! rounds of the kernel for one kind of light.
//!
//! A translucent voxel is open in the occupancy of its chunk, so every reader
//! that asks whether a voxel blocks light lets it through. The kernel alone
//! reads the light filters of a chunk and delays light at them: see
//! [`kernel`](super::kernel). Light reads materials only while it builds the
//! inputs of a chunk, so the solver and relights never read the table.
//!
//! For now a filter drops light by its dim alone, and a filter with a colour
//! acts as a filter without one.

use crate::translucency::LightFilter;
use crate::voxel::WorldVoxel;

use super::inputs::Occupancy;
use super::kernel::Plane;
use crate::chunk::CHUNK_SIZE_U;

const CHUNK: usize = CHUNK_SIZE_U as usize;

/// The light filter of each translucent material of a world.
///
/// A lookup is a linear search, since a world declares few translucent
/// materials and a scan keeps the answer along a run of one material.
#[derive(Clone, Debug)]
pub(crate) struct FilterTable<I> {
    filters: Vec<(I, LightFilter)>,
}

impl<I> Default for FilterTable<I> {
    fn default() -> Self {
        Self {
            filters: Vec::new(),
        }
    }
}

impl<I: Copy + PartialEq> FilterTable<I> {
    /// Returns the table of `filters`, each material with its light filter.
    pub fn new(filters: Vec<(I, LightFilter)>) -> Self {
        Self { filters }
    }

    /// Returns whether the world declares no translucent material, so every
    /// solid voxel blocks light.
    pub fn is_empty(&self) -> bool {
        self.filters.is_empty()
    }

    /// Returns the light filter of `material`, or `None` for an opaque one.
    pub fn get(&self, material: I) -> Option<LightFilter> {
        self.filters
            .iter()
            .find(|(declared, _)| *declared == material)
            .map(|(_, filter)| *filter)
    }

    /// Returns the light filter of `voxel`, or `None` for air and opaque
    /// voxels.
    #[inline]
    pub fn filter_of(&self, voxel: &WorldVoxel<I>) -> Option<LightFilter> {
        match voxel {
            WorldVoxel::Solid(material) if !self.filters.is_empty() => {
                self.get(*material)
            }
            _ => None,
        }
    }

    /// Returns whether `voxel` blocks light: whether it is solid and holds no
    /// light filter.
    #[inline]
    pub fn is_opaque(&self, voxel: &WorldVoxel<I>) -> bool {
        voxel.is_solid() && self.filter_of(voxel).is_none()
    }
}

/// Returns how many rounds of a kind of light of `reach` a drop of `levels`
/// takes: `round(levels × (reach + 1) / 15)`.
///
/// Light of reach `r` loses 15 levels over `r + 1` rounds, so a filter dims
/// sky light and voxel light by the same levels whatever their reach. For
/// example, `dim(1.0)` delays light of reach 14 by 1 round and light of
/// reach 30 by 2. A drop below half a round does nothing.
pub(crate) fn rounds(levels: f32, reach: u32) -> u32 {
    (levels * (reach + 1) as f32 / 15.0).round() as u32
}

/// The light filters of a chunk: each distinct filter in it, with the voxels
/// that hold it.
///
/// A chunk carries these only when it holds a translucent voxel. A chunk
/// all of one translucent material holds one filter over every voxel.
#[derive(Clone, Debug)]
pub(crate) struct LightFilters {
    filters: Vec<(LightFilter, Occupancy)>,
    /// The voxels that hold a material: the opaque voxels of the chunk and
    /// those of every filter.
    solid: Occupancy,
}

impl LightFilters {
    /// Returns the light filters of a chunk whose opaque voxels are
    /// `opaque`, from each distinct filter with the voxels holding it, or
    /// `None` where no voxel holds a filter.
    pub fn new(
        filters: Vec<(LightFilter, Occupancy)>,
        opaque: &Occupancy,
    ) -> Option<Self> {
        let filters: Vec<(LightFilter, Occupancy)> = filters
            .into_iter()
            .filter(|(_, voxels)| !matches!(voxels, Occupancy::Open))
            .collect();
        if filters.is_empty() {
            return None;
        }
        let solid = if filters
            .iter()
            .any(|(_, voxels)| matches!(voxels, Occupancy::Full))
            || matches!(opaque, Occupancy::Full)
        {
            Occupancy::Full
        } else {
            let mut solid: Box<Plane> = Box::new([0; CHUNK * CHUNK]);
            for (index, column) in solid.iter_mut().enumerate() {
                let (x, y) = (index % CHUNK, index / CHUNK);
                *column = filters
                    .iter()
                    .fold(opaque.column(x, y), |held, (_, voxels)| {
                        held | voxels.column(x, y)
                    });
            }
            Occupancy::of_plane(solid)
        };
        Some(Self { filters, solid })
    }

    /// Returns each distinct filter of the chunk, with the voxels that hold
    /// it.
    pub fn filters(&self) -> &[(LightFilter, Occupancy)] {
        &self.filters
    }

    /// Returns the voxels of the chunk that hold a material.
    pub fn solid(&self) -> &Occupancy {
        &self.solid
    }
}

/// The voxels of a chunk by filter, filled in voxel by voxel as a scan or an
/// edit finds them.
#[derive(Default)]
pub(crate) struct FilterPlanes {
    planes: Vec<(LightFilter, Box<Plane>)>,
    /// The index in `planes` of the filter set last, since a scan meets
    /// voxels of one material in runs.
    last: usize,
}

impl FilterPlanes {
    /// Returns the planes of `filters`, for an edit to change.
    pub fn of(filters: Option<&LightFilters>) -> Self {
        let planes = filters
            .map(|filters| {
                filters
                    .filters()
                    .iter()
                    .map(|(filter, voxels)| {
                        let mut plane: Box<Plane> = Box::new([0; CHUNK * CHUNK]);
                        for (index, column) in plane.iter_mut().enumerate() {
                            *column = voxels.column(index % CHUNK, index / CHUNK);
                        }
                        (*filter, plane)
                    })
                    .collect()
            })
            .unwrap_or_default();
        Self { planes, last: 0 }
    }

    /// Makes the voxel at `x`, `y`, `z` hold `filter`, or no filter, in
    /// place of the filter it held.
    pub fn set(&mut self, x: usize, y: usize, z: usize, filter: Option<LightFilter>) {
        for (_, plane) in self.planes.iter_mut() {
            plane[x + y * CHUNK] &= !(1 << z);
        }
        if let Some(filter) = filter {
            self.add(x, y, z, filter);
        }
    }

    /// Makes the voxel at `x`, `y`, `z`, which holds no filter, hold
    /// `filter`.
    pub fn add(&mut self, x: usize, y: usize, z: usize, filter: LightFilter) {
        if self.planes.get(self.last).map(|(held, _)| *held) != Some(filter) {
            self.last = match self.planes.iter().position(|(held, _)| *held == filter) {
                Some(index) => index,
                None => {
                    self.planes.push((filter, Box::new([0; CHUNK * CHUNK])));
                    self.planes.len() - 1
                }
            };
        }
        self.planes[self.last].1[x + y * CHUNK] |= 1 << z;
    }

    /// Returns the light filters these planes hold, for a chunk whose
    /// opaque voxels are `opaque`.
    pub fn finish(self, opaque: &Occupancy) -> Option<LightFilters> {
        LightFilters::new(
            self.planes
                .into_iter()
                .map(|(filter, plane)| (filter, Occupancy::of_plane(plane)))
                .collect(),
            opaque,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_filter_dims_light_of_any_reach_by_its_levels_in_rounds() {
        assert_eq!(rounds(1.0, 14), 1);
        assert_eq!(rounds(1.0, 30), 2);
        assert_eq!(rounds(2.0, 14), 2);
        assert_eq!(rounds(0.0, 30), 0);
        // Below half a round, nothing.
        assert_eq!(rounds(0.4, 14), 0);
        assert_eq!(rounds(0.2, 30), 0);
        assert_eq!(rounds(0.3, 30), 1);
    }
}
