//! Light filters
//!
//! This module holds what light reads of the translucent materials of a
//! world. [`FilterTable`] lists the light filter of each translucent
//! material. [`LightFilters`] holds the light filters of one chunk, found
//! while its inputs are built, and [`rounds`] turns the drop of a filter into
//! rounds of the kernel for one kind of light. [`Pass`] says how one run of
//! the kernel meets a filter, and [`hand_off_rounds`] when a run that hands
//! off there joins each component run.
//!
//! A translucent voxel is open in the occupancy of its chunk, so every reader
//! that asks whether a voxel blocks light lets it through. The kernel alone
//! reads the light filters of a chunk and delays light at them: see
//! [`kernel`](super::kernel). Light reads materials only while it builds the
//! inputs of a chunk, so the solver and relights never read the table.
//!
//! Each run of the kernel meets a filter as [`Pass`] says: late by some
//! rounds, closed, or handing its light on to the component runs. Voxel
//! light reads the colour of a filter that way: see
//! [`color`](super::color). Sky light near a filter with a colour runs as
//! three component runs, each meeting every filter by the drop of its own
//! component, and otherwise meets every filter by its dim alone.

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

    /// Returns whether any translucent material of the world has a light
    /// filter with a colour, which makes the world coloured as a light
    /// colour does.
    pub fn is_colored(&self) -> bool {
        self.filters.iter().any(|(_, filter)| filter.is_colored())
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

    /// Returns what changed from this table to `new`.
    pub fn change_to(&self, new: &Self) -> FilterChange {
        let same_materials = self.filters.len() == new.filters.len()
            && self
                .filters
                .iter()
                .all(|(material, _)| new.get(*material).is_some());
        if !same_materials {
            FilterChange::Materials
        } else if self
            .filters
            .iter()
            .any(|(material, filter)| new.get(*material) != Some(*filter))
        {
            FilterChange::Filters
        } else {
            FilterChange::None
        }
    }

    /// Returns the filter of this table that the filter `old` of the table
    /// `old_table` becomes, for a change that keeps the translucent
    /// materials. Returns `None` where materials of one filter in
    /// `old_table` take different filters here, so only the voxels tell
    /// which filter each voxel takes.
    pub fn successor(&self, old_table: &Self, old: LightFilter) -> Option<LightFilter> {
        let mut successors = old_table
            .filters
            .iter()
            .filter(|(_, filter)| *filter == old)
            .map(|(material, _)| self.get(*material));
        let first = successors.next()??;
        successors.all(|next| next == Some(first)).then_some(first)
    }

    /// Returns whether `voxel` blocks light: whether it is solid and holds no
    /// light filter.
    #[inline]
    pub fn is_opaque(&self, voxel: &WorldVoxel<I>) -> bool {
        voxel.is_solid() && self.filter_of(voxel).is_none()
    }
}

/// What a change of the translucent materials of a world changes for light.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum FilterChange {
    /// Every material keeps its light filter.
    None,
    /// The same materials are translucent, and some take another light
    /// filter.
    Filters,
    /// A material became translucent or opaque, so the opaque voxels of
    /// chunks change too.
    Materials,
}

/// Returns how many rounds of a kind of light of `reach` a drop of `levels`
/// takes: `round(levels × (reach + 1) / 15)`, and at most `reach + 1`.
///
/// Light of reach `r` loses 15 levels over `r + 1` rounds, so a filter dims
/// sky light and voxel light by the same levels whatever their reach. For
/// example, `dim(1.0)` delays light of reach 14 by 1 round and light of
/// reach 30 by 2. A drop below half a round does nothing.
///
/// A delay of `reach + 1` rounds already puts out any light, so a larger
/// drop, even an infinite one, takes no more. That keeps every delay far
/// below the delays that mark hand-offs, and keeps the round a delay lands
/// in from overflowing.
pub(crate) fn rounds(levels: f32, reach: u32) -> u32 {
    let rounds = (levels * (reach + 1) as f32 / 15.0).round() as u32;
    rounds.min(reach + 1)
}

/// Returns how many rounds a drop of `levels` takes in a coarse chunk whose
/// cells are `width` voxels wide, for light of `reach` counted in voxels:
/// `round(levels × (reach + 1) / (15 × width))`.
///
/// A round of a coarse chunk crosses `width` voxels, so it drops `width`
/// times the levels a round drops at level 0. For example, a cell 2 voxels
/// wide of `dim(2.0)` drops 4 levels, which light of reach 14 takes 2 rounds
/// to drop at level 1, as one voxel of it takes at level 0.
///
/// As in [`rounds`], a drop never takes more than `reach + 1` rounds.
pub(crate) fn rounds_in_cells(levels: f32, reach: u32, width: u32) -> u32 {
    let rounds = (levels * (reach + 1) as f32 / (15.0 * width as f32)).round() as u32;
    rounds.min(reach + 1)
}

/// How one run of the kernel meets the voxels of a light filter.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Pass {
    /// Light passes, late by this many rounds. A delay of 0 passes light as
    /// air does.
    Delay(u32),
    /// Light never enters.
    Closed,
    /// The run stops at the voxel and hands its light on to the component
    /// runs: see [`hand_off_rounds`].
    HandOff,
}

impl Pass {
    /// Returns how light of `reach` meets `filter` by its dim alone, as sky
    /// light does and as voxel light does in a world whose filters have no
    /// colour.
    pub fn by_dim(filter: &LightFilter, reach: u32) -> Self {
        Pass::Delay(rounds(filter.dim_levels(), reach))
    }

    /// Returns how the component run of colour component `component` meets
    /// `filter`, for light of `reach`: late by the drop of that component,
    /// or closed where the filter blocks it. Sky light meets filters this
    /// way in a light box that runs three component runs of sky light.
    pub fn of_component(filter: &LightFilter, component: usize, reach: u32) -> Self {
        if filter.components()[component] == 0.0 {
            Pass::Closed
        } else {
            Pass::Delay(rounds(filter.drops()[component], reach))
        }
    }

    /// Returns how a run of voxel light of light colour `light`, with its
    /// brightest component 1, meets `filter`, for light of `reach`.
    ///
    /// The run passes late where the filter keeps its hue: every run at a
    /// filter with no colour, and a run whose components the filter passes
    /// alike, such as a component run at any filter or red light at red
    /// glass. The delay is the drop of those components. Where the filter
    /// passes none of the components of the run, the run never enters. Any
    /// other filter is a hand-off.
    pub fn of_run(filter: &LightFilter, light: [f32; 3], reach: u32) -> Self {
        if !filter.is_colored() {
            return Self::by_dim(filter, reach);
        }
        let passed = filter.components();
        let mut held = (0..3).filter(|c| light[*c] > 0.0);
        let Some(first) = held.next() else {
            return Pass::Closed;
        };
        if held.any(|c| passed[c] != passed[first]) {
            Pass::HandOff
        } else if passed[first] == 0.0 {
            Pass::Closed
        } else {
            Pass::Delay(rounds(filter.drops()[first], reach))
        }
    }
}

/// Returns, for each colour component `c`, the rounds after it first touches
/// a voxel of `filter` that a run of light colour `light` hands on to the
/// component run of `c`, for light of `reach`. A component that `light` or
/// the filter lacks hands on nothing.
///
/// Component `c` drops by the drop of the filter for it, plus
/// `log₀.₇(light_c)` for the share of the run in that component. For
/// example, white light at red glass of `srgb(1.0, 0.5, 0.5)` and no dim
/// hands on red at once, and green and blue each about 4.4 levels later.
///
/// The voxel is a cell `width` voxels wide, 1 at level 0. A cell drops by
/// the filter `width` times, and by the share of the run once, in rounds
/// that cross `width` voxels each (see [`rounds_in_cells`]).
pub(crate) fn hand_off_rounds(
    filter: &LightFilter,
    light: [f32; 3],
    reach: u32,
    width: u32,
) -> [Option<u32>; 3] {
    let (passed, drops) = (filter.components(), filter.drops());
    std::array::from_fn(|c| {
        (light[c] * passed[c] > 0.0).then(|| {
            let levels = drops[c] * width as f32 + light[c].log(0.7);
            rounds_in_cells(levels, reach, width)
        })
    })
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

    /// Returns these filters with each filter replaced by the one `to`
    /// gives for it, for a chunk whose opaque voxels are `opaque`. Returns
    /// `None` where `to` gives no filter for one of them.
    ///
    /// Two filters that `to` makes one share their voxels from then on. Its
    /// cost grows with the filters of the chunk, not with its voxels.
    pub fn mapped(
        &self,
        to: impl Fn(LightFilter) -> Option<LightFilter>,
        opaque: &Occupancy,
    ) -> Option<Option<LightFilters>> {
        let mut planes = FilterPlanes::default();
        for (filter, voxels) in &self.filters {
            planes.add_voxels(to(*filter)?, voxels);
        }
        Some(planes.finish(opaque))
    }

    /// Returns whether any filter of the chunk has a colour.
    pub fn any_colored(&self) -> bool {
        self.filters.iter().any(|(filter, _)| filter.is_colored())
    }

    /// Returns whether the voxel at `x`, `y`, `z` holds a filter with a
    /// colour.
    pub fn holds_colored(&self, x: usize, y: usize, z: usize) -> bool {
        self.filters
            .iter()
            .any(|(filter, voxels)| filter.is_colored() && voxels.holds(x, y, z))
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

    /// Makes the voxels `voxels`, which hold no filter, hold `filter`.
    pub fn add_voxels(&mut self, filter: LightFilter, voxels: &Occupancy) {
        let index = match self.planes.iter().position(|(held, _)| *held == filter) {
            Some(index) => index,
            None => {
                self.planes.push((filter, Box::new([0; CHUNK * CHUNK])));
                self.planes.len() - 1
            }
        };
        for (column, plane) in self.planes[index].1.iter_mut().enumerate() {
            *plane |= voxels.column(column % CHUNK, column / CHUNK);
        }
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

    #[test]
    fn a_drop_past_the_reach_of_light_takes_one_round_more_than_the_reach() {
        for levels in [f32::INFINITY, 1e10, 16.0] {
            assert_eq!(rounds(levels, 14), 15, "{levels}");
            assert_eq!(rounds_in_cells(levels * 2.0, 14, 2), 15, "{levels}");
        }
        let black = LightFilter::dim(f32::INFINITY);
        assert_eq!(Pass::by_dim(&black, 30), Pass::Delay(31));
        let red = LightFilter::dim(1e10)
            .with_color(bevy::color::Color::linear_rgb(1.0, 0.5, 0.5));
        let after = hand_off_rounds(&red, [1.0, 1.0, 1.0], 14, 1);
        assert_eq!(after, [Some(15); 3]);
    }
}
