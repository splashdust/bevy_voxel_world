//! What a chunk keeps for the solves of the chunks around it: its occupancy,
//! its emissive voxels and its column answer.

use std::sync::Arc;

use bevy::prelude::*;

use crate::chunk::{ChunkData, FillType, CHUNK_SIZE_I, CHUNK_SIZE_U, PADDED_CHUNK_SIZE};
use crate::translucency::LightFilter;
use crate::voxel::WorldVoxel;
use crate::voxel_edits::EditBucket;

use super::color::{EmissionTable, Emitter, MAX_EMISSIVE_MATERIALS};
use super::filter::{rounds, FilterPlanes, FilterTable, LightFilters};
use super::kernel::Plane;
use super::record::{ColumnFilters, FilterCounts};
use super::sky::{ColumnAnswer, Columns, PerColumn};

const CHUNK: usize = CHUNK_SIZE_U as usize;
const PADDED: usize = PADDED_CHUNK_SIZE as usize;

/// A set of the voxels of a chunk, one bit each. Only a chunk with voxels
/// both in and out of the set stores them, 4 KiB as one `u32` column along z
/// at `x + y × 32`, a set bit for a voxel in the set.
///
/// The light occupancy of a chunk, [`LightInputs::occupancy`], holds the
/// voxels that block light, the opaque ones. Light code reads it through
/// [`LightInputs::opaque`] where it asks whether a voxel blocks light. It
/// reads [`LightInputs::solid`] where it asks whether a voxel holds a
/// material whose faces need light, which counts translucent voxels too. A
/// voxel outside the set is open.
#[derive(Clone, Debug)]
pub(crate) enum Occupancy {
    Open,
    Full,
    Mixed(Box<Plane>),
}

impl Occupancy {
    /// The column of voxels in the set at `x` and `y`, bit `z` for the voxel
    /// at `z`.
    #[inline]
    pub fn column(&self, x: usize, y: usize) -> u32 {
        match self {
            Occupancy::Open => 0,
            Occupancy::Full => !0,
            Occupancy::Mixed(columns) => columns[x + y * CHUNK],
        }
    }

    /// Whether the voxel at `x`, `y`, `z` is in the set.
    #[inline]
    pub fn holds(&self, x: usize, y: usize, z: usize) -> bool {
        self.column(x, y) >> z & 1 == 1
    }

    pub fn has_open_voxel(&self) -> bool {
        !matches!(self, Occupancy::Full)
    }

    /// Puts the voxel at `x`, `y`, `z` in the set or takes it out. Call
    /// [`normalize`](Self::normalize) once done setting voxels.
    pub fn set(&mut self, x: usize, y: usize, z: usize, held: bool) {
        if self.holds(x, y, z) == held {
            return;
        }
        let columns = match self {
            Occupancy::Mixed(columns) => columns,
            _ => {
                let fill = if matches!(self, Occupancy::Full) {
                    !0
                } else {
                    0
                };
                *self = Occupancy::Mixed(Box::new([fill; CHUNK * CHUNK]));
                let Occupancy::Mixed(columns) = self else {
                    unreachable!()
                };
                columns
            }
        };
        columns[x + y * CHUNK] ^= 1 << z;
    }

    /// Returns the set of the voxels whose bits `plane` sets, stored as
    /// [`Open`](Self::Open) or [`Full`](Self::Full) where it holds none or
    /// every one.
    pub fn of_plane(plane: Box<Plane>) -> Self {
        let mut set = Occupancy::Mixed(plane);
        set.normalize();
        set
    }

    /// Stores a set holding every voxel or none as such, after
    /// [`set`](Self::set).
    pub fn normalize(&mut self) {
        let Occupancy::Mixed(columns) = self else {
            return;
        };
        if columns.iter().all(|column| *column == 0) {
            *self = Occupancy::Open;
        } else if columns.iter().all(|column| *column == !0) {
            *self = Occupancy::Full;
        }
    }

    /// Which of the columns along y of the chunk hold a voxel in the set, as
    /// the sky record keeps them.
    pub fn columns_along_y(&self) -> Columns {
        match self {
            Occupancy::Open => [0; CHUNK],
            Occupancy::Full => [!0; CHUNK],
            Occupancy::Mixed(columns) => {
                let mut held = [0; CHUNK];
                for row in columns.as_chunks::<CHUNK>().0 {
                    for (x, column) in row.iter().enumerate() {
                        held[x] |= column;
                    }
                }
                held
            }
        }
    }
}

/// Whether `voxel` blocks light for a reader that doesn't read light
/// filters, which every solid voxel does.
///
/// The inputs of hinted air read voxels this way, so they treat a
/// translucent voxel as opaque. The inputs of world chunks and of sub-grid
/// chunks, coarse chunks, walks on request, direct sky, the sky record, sky
/// probes and the line records of sub-grids read the light filters of the
/// world instead, through [`FilterTable`].
#[inline]
pub(crate) fn is_opaque<I: PartialEq>(voxel: &WorldVoxel<I>) -> bool {
    voxel.is_solid()
}

/// An emissive voxel of a chunk, packed into 32 bits: where it is in the
/// chunk, its level, and the index of its material in the [`EmissionTable`] of
/// the world.
///
/// The bits hold these fields:
///
/// - Bits 0 to 14 hold the position, 5 bits per axis, with x lowest.
/// - Bits 15 to 18 hold the level.
/// - Bits 19 to 31 hold the material index.
///
/// An emissive voxel is always one of the voxels of its chunk, never one of
/// its padding, so 5 bits cover each axis. Packing keeps an emissive voxel at
/// 4 bytes with room for the material index. That size matters for a chunk
/// filled with one emissive material, whose list holds every voxel.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct EmissiveVoxel(u32);

impl EmissiveVoxel {
    /// Returns the emissive voxel at `x`, `y`, `z` of its chunk, each below
    /// 32, giving off the level and material of `emitter`.
    #[inline]
    pub fn new(x: u8, y: u8, z: u8, emitter: Emitter) -> Self {
        debug_assert!(x < 32 && y < 32 && z < 32 && emitter.level < 16);
        debug_assert!((emitter.material as usize) < MAX_EMISSIVE_MATERIALS);
        Self(
            x as u32
                | (y as u32) << 5
                | (z as u32) << 10
                | (emitter.level as u32) << 15
                | (emitter.material as u32) << 19,
        )
    }

    #[inline]
    pub fn x(self) -> u8 {
        (self.0 & 31) as u8
    }

    #[inline]
    pub fn y(self) -> u8 {
        (self.0 >> 5 & 31) as u8
    }

    #[inline]
    pub fn z(self) -> u8 {
        (self.0 >> 10 & 31) as u8
    }

    /// Returns where the voxel is in its chunk.
    #[inline]
    pub fn at(self) -> (u8, u8, u8) {
        (self.x(), self.y(), self.z())
    }

    /// Returns the level of the voxel, a whole level from 0 to 15.
    #[inline]
    pub fn level(self) -> u8 {
        (self.0 >> 15 & 15) as u8
    }

    /// Returns the index of its material in the [`EmissionTable`] of the
    /// world.
    #[inline]
    pub fn material(self) -> u16 {
        (self.0 >> 19) as u16
    }
}

impl std::fmt::Debug for EmissiveVoxel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EmissiveVoxel")
            .field("at", &self.at())
            .field("level", &self.level())
            .field("material", &self.material())
            .finish()
    }
}

/// The emissive voxels of a chunk, and the material indices of the emissive
/// materials among them, from the [`EmissionTable`] of the world.
///
/// A solve reads the material indices of the chunks around its chunk to find
/// the light colours that could reach it, without reading their emissive
/// voxels. A change to the light colour of a material finds the chunks to
/// relight from the material indices in the same way.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub(crate) struct Emissive {
    voxels: Vec<EmissiveVoxel>,
    /// The material indices of `voxels`, each once, in ascending order.
    materials: Box<[u16]>,
}

impl Emissive {
    /// Returns the material indices of the emissive voxels, each once, in
    /// ascending order.
    #[inline]
    pub fn materials(&self) -> &[u16] {
        &self.materials
    }
}

impl From<Vec<EmissiveVoxel>> for Emissive {
    fn from(voxels: Vec<EmissiveVoxel>) -> Self {
        let mut materials: Vec<u16> = Vec::new();
        let mut last = None;
        for voxel in &voxels {
            let material = voxel.material();
            if last != Some(material) {
                last = Some(material);
                if !materials.contains(&material) {
                    materials.push(material);
                }
            }
        }
        materials.sort_unstable();
        Self {
            voxels,
            materials: materials.into_boxed_slice(),
        }
    }
}

impl<'a> IntoIterator for &'a Emissive {
    type Item = &'a EmissiveVoxel;
    type IntoIter = std::slice::Iter<'a, EmissiveVoxel>;

    fn into_iter(self) -> Self::IntoIter {
        self.voxels.iter()
    }
}

impl std::ops::Deref for Emissive {
    type Target = [EmissiveVoxel];

    #[inline]
    fn deref(&self) -> &[EmissiveVoxel] {
        &self.voxels
    }
}

/// What a chunk's neighbours read of it when they solve.
#[derive(Debug)]
pub(crate) struct LightInputs {
    /// The light occupancy of the chunk: the voxels that block light, which
    /// is every solid voxel that isn't translucent. Read it through
    /// [`opaque`](Self::opaque) or [`solid`](Self::solid), by the question
    /// asked.
    pub occupancy: Occupancy,
    /// The light filters of the chunk, or `None` where it holds no
    /// translucent voxel.
    pub filters: Option<Arc<LightFilters>>,
    pub emissive: Emissive,
    /// Which columns sky light enters at the chunk's top.
    ///
    /// Its `sky` is kept current. Its `provisional` is as of the last time
    /// `sky` changed: columns proved clear since are tracked by the world's
    /// [`SkyProbes`](super::probe::SkyProbes), which don't replace a chunk's
    /// inputs when only that changes.
    pub columns: ColumnAnswer,
    /// Whether a voxel in the chunk's padding, the layer of voxels just
    /// outside its faces, is solid, as its voxels were generated. A voxel
    /// edit can turn it on but never off.
    pub ring: bool,
}

impl LightInputs {
    /// What a chunk's voxels hold for light, with its column answer
    /// `columns`. With an empty `emission` list nothing looks for emissive
    /// voxels. Returns whether it looked.
    ///
    /// A voxel of a material in `filters` is open, and the light filters of
    /// the chunk hold it. With an empty `filters` table every solid voxel is
    /// opaque, and the scan reads no material for it.
    ///
    /// `chunk` must be a level-0 chunk with the default data shape.
    pub fn of<I: Copy + PartialEq>(
        chunk: &ChunkData<I>,
        emission: &EmissionTable<I>,
        filters: &FilterTable<I>,
        columns: ColumnAnswer,
    ) -> (Self, bool) {
        let scanned = !emission.is_empty();
        let voxels = match (&chunk.fill_type, &chunk.voxels) {
            (FillType::Empty, _) => {
                return (
                    Self {
                        occupancy: Occupancy::Open,
                        filters: None,
                        emissive: Emissive::default(),
                        columns,
                        ring: false,
                    },
                    false,
                )
            }
            (FillType::Uniform(voxel), _) => {
                let filter = match voxel {
                    WorldVoxel::Solid(material) => filters.get(*material),
                    _ => None,
                };
                let occupancy = if is_opaque(voxel) && filter.is_none() {
                    Occupancy::Full
                } else {
                    Occupancy::Open
                };
                let filters = filter.and_then(|filter| {
                    LightFilters::new(vec![(filter, Occupancy::Full)], &occupancy)
                });
                let emissive = match uniform_emission(*voxel, emission) {
                    Some(emitter) => every_voxel(emitter),
                    None => Vec::new(),
                };
                return (
                    Self {
                        occupancy,
                        filters: filters.map(Arc::new),
                        emissive: emissive.into(),
                        columns,
                        ring: voxel.is_solid(),
                    },
                    scanned,
                );
            }
            (FillType::Mixed, Some(voxels)) => voxels,
            (FillType::Mixed, None) => unreachable!("a mixed chunk stores its voxels"),
        };
        if !filters.is_empty() {
            let inputs = Self::of_filtered(voxels, emission, filters, columns);
            return (inputs, scanned);
        }

        let mut opaque: Box<Plane> = Box::new([0; CHUNK * CHUNK]);
        let mut emissive = Vec::new();
        let mut opaques = 0;
        for z in 0..CHUNK {
            for y in 0..CHUNK {
                let start = 1 + (y + 1) * PADDED + (z + 1) * PADDED * PADDED;
                let row = &voxels[start..start + CHUNK];
                let opaque = &mut opaque[y * CHUNK..(y + 1) * CHUNK];
                for (column, voxel) in opaque.iter_mut().zip(row) {
                    let opaque = is_opaque(voxel) as u32;
                    *column |= opaque << z;
                    opaques += opaque;
                }
                if scanned {
                    find_emissive(row, emission, y, z, &mut emissive);
                }
            }
        }
        let occupancy = match opaques as usize {
            0 => Occupancy::Open,
            n if n == CHUNK * CHUNK * CHUNK => Occupancy::Full,
            _ => Occupancy::Mixed(opaque),
        };
        (
            Self {
                occupancy,
                filters: None,
                emissive: emissive.into(),
                columns,
                ring: true,
            },
            scanned,
        )
    }

    /// Returns [`of`](Self::of) for the padded `voxels` of a mixed chunk in a
    /// world with translucent materials. It looks up the material of each
    /// solid voxel, once along a run of one material, as it looks for
    /// emissive voxels.
    fn of_filtered<I: Copy + PartialEq>(
        voxels: &[WorldVoxel<I>],
        emission: &EmissionTable<I>,
        filters: &FilterTable<I>,
        columns: ColumnAnswer,
    ) -> Self {
        let mut opaque: Box<Plane> = Box::new([0; CHUNK * CHUNK]);
        let mut planes = FilterPlanes::default();
        let mut emissive = Vec::new();
        let mut last: Option<(I, Option<LightFilter>)> = None;
        for z in 0..CHUNK {
            for y in 0..CHUNK {
                let start = 1 + (y + 1) * PADDED + (z + 1) * PADDED * PADDED;
                let row = &voxels[start..start + CHUNK];
                for (x, voxel) in row.iter().enumerate() {
                    let WorldVoxel::Solid(material) = *voxel else {
                        continue;
                    };
                    let filter = match last {
                        Some((seen, filter)) if seen == material => filter,
                        _ => {
                            let filter = filters.get(material);
                            last = Some((material, filter));
                            filter
                        }
                    };
                    match filter {
                        Some(filter) => planes.add(x, y, z, filter),
                        None => opaque[x + y * CHUNK] |= 1 << z,
                    }
                }
                if !emission.is_empty() {
                    find_emissive(row, emission, y, z, &mut emissive);
                }
            }
        }
        let occupancy = Occupancy::of_plane(opaque);
        let filters = planes.finish(&occupancy).map(Arc::new);
        Self {
            occupancy,
            filters,
            emissive: emissive.into(),
            columns,
            ring: true,
        }
    }
}

/// What a relight reads to find a chunk's emissive voxels again after the
/// world's emissive list changed: the chunk's published data, and the voxel
/// edits of its position, which may be newer than that data.
pub(crate) struct Rescan<I> {
    pub data: ChunkData<I>,
    pub edits: Option<EditBucket<I>>,
}

impl LightInputs {
    /// These inputs with the emissive voxels of `rescan` under the emissive
    /// list `emission`, keeping the occupancy and column answer, which no
    /// emissive list changes.
    ///
    /// The chunk at `position` must be a level-0 chunk with the default data
    /// shape.
    pub fn rescanned<I: Copy + PartialEq>(
        &self,
        position: IVec3,
        rescan: &Rescan<I>,
        emission: &EmissionTable<I>,
    ) -> Self {
        let mut emissive = scan_emissive(&rescan.data, emission);
        if let (Some(edits), false) = (&rescan.edits, emission.is_empty()) {
            let min = position * CHUNK_SIZE_I;
            for (at, voxel) in edits.iter() {
                let local = at - min;
                let (x, y, z) = (local.x as u8, local.y as u8, local.z as u8);
                emissive.retain(|emitter| emitter.at() != (x, y, z));
                if let Some(emitter) = uniform_emission(voxel, emission) {
                    emissive.push(EmissiveVoxel::new(x, y, z, emitter));
                }
            }
        }
        Self {
            occupancy: self.occupancy.clone(),
            filters: self.filters.clone(),
            emissive: emissive.into(),
            columns: self.columns.clone(),
            ring: self.ring,
        }
    }

    /// These inputs with the light filters of `rescan` under the light
    /// filters `filters`, keeping the occupancy, the emissive voxels and the
    /// column answer. A change of light filters that keeps every material
    /// translucent or opaque as it was changes none of those.
    ///
    /// Its cost grows with the voxels of the chunk. The chunk at `position`
    /// must be a level-0 chunk with the default data shape.
    pub fn refiltered<I: Copy + PartialEq>(
        &self,
        position: IVec3,
        rescan: &Rescan<I>,
        filters: &FilterTable<I>,
    ) -> Self {
        let (scanned, _) = Self::of(
            &rescan.data,
            &EmissionTable::<I>::new(&[]),
            filters,
            ColumnAnswer::none(),
        );
        let mut planes = FilterPlanes::of(scanned.filters.as_deref());
        if let Some(edits) = &rescan.edits {
            let min = position * CHUNK_SIZE_I;
            for (at, voxel) in edits.iter() {
                let local = (at - min).as_uvec3();
                let (x, y, z) = (local.x as usize, local.y as usize, local.z as usize);
                planes.set(x, y, z, filters.filter_of(&voxel));
            }
        }
        Self {
            occupancy: self.occupancy.clone(),
            filters: planes.finish(&self.occupancy).map(Arc::new),
            emissive: self.emissive.clone(),
            columns: self.columns.clone(),
            ring: self.ring,
        }
    }

    /// These inputs with the column answer `columns`.
    pub fn with_columns(&self, columns: ColumnAnswer) -> Self {
        Self {
            occupancy: self.occupancy.clone(),
            filters: self.filters.clone(),
            emissive: self.emissive.clone(),
            columns,
            ring: self.ring,
        }
    }

    /// The voxels of the chunk that block light.
    #[inline]
    pub fn opaque(&self) -> &Occupancy {
        &self.occupancy
    }

    /// The voxels of the chunk that hold a material, whose faces need light:
    /// the opaque voxels and the translucent ones.
    ///
    /// In a chunk with no translucent voxel this is the same set as
    /// [`opaque`](Self::opaque).
    #[inline]
    pub fn solid(&self) -> &Occupancy {
        match &self.filters {
            Some(filters) => filters.solid(),
            None => &self.occupancy,
        }
    }

    /// Returns the light filters in the columns of the chunk, as the sky
    /// record keeps them, leaving out every column holding an opaque voxel.
    ///
    /// Its cost grows with the voxels of the light filters of the chunk. A
    /// chunk without light filters costs nothing.
    pub fn column_filters(&self) -> ColumnFilters {
        let Some(filters) = &self.filters else {
            return ColumnFilters::None;
        };
        let mut counts = FilterCounts::default();
        for (filter, voxels) in filters.filters() {
            if matches!(voxels, Occupancy::Full) {
                for column in 0..CHUNK * CHUNK {
                    counts.add(column / CHUNK, column % CHUNK, *filter, CHUNK as u8);
                }
                continue;
            }
            for y in 0..CHUNK {
                for x in 0..CHUNK {
                    let mut left = voxels.column(x, y);
                    while left != 0 {
                        let z = left.trailing_zeros() as usize;
                        left &= left - 1;
                        counts.add(x, z, *filter, 1);
                    }
                }
            }
        }
        counts.finish(&self.opaque().columns_along_y())
    }

    /// Whether the chunk takes sky fill: it has an open voxel touching a
    /// solid by a face, an edge or a corner, counting the solids in its
    /// padding. The solver also leaves out a chunk whose open voxels all have
    /// direct sky.
    ///
    /// A chunk with both open and solid voxels always has one, and a chunk of
    /// air has one exactly when its padding holds a solid.
    pub fn touches_solid(&self) -> bool {
        match self.solid() {
            Occupancy::Mixed(_) => true,
            Occupancy::Open => self.ring,
            Occupancy::Full => false,
        }
    }

    /// Whether the chunk is air with no solid in its padding. Its solve takes
    /// no sky fill, so its stored light can miss what the sky fill field's
    /// cells know, and the light shown at each of its voxels is the larger
    /// of the two.
    pub fn reads_fill_cells(&self) -> bool {
        matches!(self.solid(), Occupancy::Open) && !self.ring
    }

    /// Whether every open voxel of the chunk has direct sky at full strength.
    /// False for a chunk with no open voxel.
    pub fn all_open_direct(&self) -> bool {
        let Some(direct) = self.direct_sky() else {
            return false;
        };
        (0..CHUNK * CHUNK).all(|column| {
            direct[column] == !self.opaque().column(column % CHUNK, column / CHUNK)
        })
    }

    /// The voxels of the chunk with direct sky at full strength, as a
    /// [`Plane`]: in each column its answer lets sky light into, the voxels
    /// from the top of the chunk down to the first opaque voxel, while the
    /// light filters above them drop no colour component. `None` if no voxel
    /// has direct sky.
    pub fn direct_sky(&self) -> Option<Box<Plane>> {
        let mut direct =
            self.falling(0, |drops| drops.iter().any(|drop| *drop > 0.0) as u32);
        match direct.first() {
            Some((0, _)) => Some(direct.swap_remove(0).1),
            Some(_) => Some(Box::new([0; CHUNK * CHUNK])),
            None => None,
        }
    }

    /// The voxels of the chunk with direct sky in colour component
    /// `component`, as a [`Plane`] for each number of rounds of light of
    /// `reach` its light filters delay that component by, fewest rounds
    /// first. Voxels whose filters delay direct sky past the reach, or block
    /// the component, are left out.
    ///
    /// A column sums the drops of every filter it passes, above the chunk
    /// and down to the voxel, that voxel included, and turns the sum into
    /// rounds once: see [`rounds`]. Rounding each voxel on its own would
    /// lose every drop below half a round. For example, water at `dim(0.2)`
    /// would let direct sky through any depth of it at full strength, where
    /// 50 voxels of it drop 10 levels.
    ///
    /// Where no filter around has a colour, every component drops alike, and
    /// any component gives the direct sky of the one run of sky light.
    pub fn direct_sky_by_rounds(
        &self,
        reach: u32,
        component: usize,
    ) -> Vec<(u32, Box<Plane>)> {
        self.falling(reach, |drops| rounds(drops[component], reach))
    }

    /// Returns whether the column answer of the chunk lets in direct sky
    /// that light filters above the chunk give a colour: see
    /// [`ColumnAnswer::passes_color`].
    pub fn takes_colored_sky(&self) -> bool {
        self.columns.passes_color()
    }

    /// Returns the voxels of the chunk with direct sky, a [`Plane`] for each
    /// value up to `last` that `rounds_of` gives the summed drops of red,
    /// green and blue at a voxel, sorted by that value.
    fn falling(
        &self,
        last: u32,
        rounds_of: impl Fn([f32; 3]) -> u32,
    ) -> Vec<(u32, Box<Plane>)> {
        if !self.columns.has_sky() || !self.opaque().has_open_voxel() {
            return Vec::new();
        }
        let mut planes: Vec<(u32, Box<Plane>)> = Vec::new();
        if self.filters.is_none() && self.columns.filtered.is_none() {
            let mut plane: Box<Plane> = Box::new([0; CHUNK * CHUNK]);
            for x in 0..CHUNK {
                let mut falling = self.columns.sky[x];
                for y in (0..CHUNK).rev() {
                    if falling == 0 {
                        break;
                    }
                    falling &= !self.opaque().column(x, y);
                    plane[x + y * CHUNK] = falling;
                }
            }
            planes.push((0, plane));
            return planes;
        }
        let filters: Vec<([f32; 3], &Occupancy)> = self
            .filters
            .iter()
            .flat_map(|filters| filters.filters())
            .map(|(filter, voxels)| (filter.drops(), voxels))
            .collect();
        let mut drops: PerColumn<[f32; 3]> = match &self.columns.filtered {
            Some(filtered) => filtered.drops,
            None => [[0.0; 3]; CHUNK * CHUNK],
        };
        for x in 0..CHUNK {
            let mut falling = self.columns.sky[x];
            for y in (0..CHUNK).rev() {
                falling &= !self.opaque().column(x, y);
                if falling == 0 {
                    break;
                }
                for (filter, voxels) in &filters {
                    let mut held = voxels.column(x, y) & falling;
                    while held != 0 {
                        let z = held.trailing_zeros() as usize;
                        held &= held - 1;
                        let sums = &mut drops[x * CHUNK + z];
                        for (sum, drop) in sums.iter_mut().zip(filter) {
                            *sum += drop;
                        }
                    }
                }
                let mut left = falling;
                while left != 0 {
                    let z = left.trailing_zeros() as usize;
                    left &= left - 1;
                    let rounds = rounds_of(drops[x * CHUNK + z]);
                    if rounds > last {
                        // The drop only grows further down.
                        falling &= !(1 << z);
                        continue;
                    }
                    let index = match planes.iter().position(|(held, _)| *held == rounds)
                    {
                        Some(index) => index,
                        None => {
                            planes.push((rounds, Box::new([0; CHUNK * CHUNK])));
                            planes.len() - 1
                        }
                    };
                    planes[index].1[x + y * CHUNK] |= 1 << z;
                }
            }
        }
        planes.sort_by_key(|(rounds, _)| *rounds);
        planes
    }
}
/// The emissive voxels of the level-0 chunk `chunk`, of the default data
/// shape, under the emissive list `emission`.
fn scan_emissive<I: Copy + PartialEq>(
    chunk: &ChunkData<I>,
    emission: &EmissionTable<I>,
) -> Vec<EmissiveVoxel> {
    if emission.is_empty() {
        return Vec::new();
    }
    let voxels = match (&chunk.fill_type, &chunk.voxels) {
        (FillType::Empty, _) => return Vec::new(),
        (FillType::Uniform(voxel), _) => {
            return match uniform_emission(*voxel, emission) {
                Some(emitter) => every_voxel(emitter),
                None => Vec::new(),
            };
        }
        (FillType::Mixed, Some(voxels)) => voxels,
        (FillType::Mixed, None) => unreachable!("a mixed chunk stores its voxels"),
    };
    let mut emissive = Vec::new();
    for z in 0..CHUNK {
        for y in 0..CHUNK {
            let start = 1 + (y + 1) * PADDED + (z + 1) * PADDED * PADDED;
            find_emissive(&voxels[start..start + CHUNK], emission, y, z, &mut emissive);
        }
    }
    emissive
}

/// The emissive voxels of one row of voxels along x, at `y` and `z`.
#[inline]
fn find_emissive<I: Copy + PartialEq>(
    row: &[WorldVoxel<I>],
    emission: &EmissionTable<I>,
    y: usize,
    z: usize,
    found: &mut Vec<EmissiveVoxel>,
) {
    // Materials come in runs, so the last one's answer is kept.
    let mut last: Option<(I, Option<Emitter>)> = None;
    for (x, voxel) in row.iter().enumerate() {
        let WorldVoxel::Solid(material) = *voxel else {
            continue;
        };
        let emitter = match last {
            Some((seen, emitter)) if seen == material => emitter,
            _ => {
                let emitter = emission.get(material);
                last = Some((material, emitter));
                emitter
            }
        };
        if let Some(emitter) = emitter {
            found.push(EmissiveVoxel::new(x as u8, y as u8, z as u8, emitter));
        }
    }
}

/// Returns what `voxel` gives off under the emission table `emission`, or
/// `None` if the voxel isn't emissive.
pub(crate) fn uniform_emission<I: Copy + PartialEq>(
    voxel: WorldVoxel<I>,
    emission: &EmissionTable<I>,
) -> Option<Emitter> {
    let WorldVoxel::Solid(material) = voxel else {
        return None;
    };
    emission.get(material)
}

fn every_voxel(emitter: Emitter) -> Vec<EmissiveVoxel> {
    let mut voxels = Vec::with_capacity(CHUNK * CHUNK * CHUNK);
    for z in 0..CHUNK as u8 {
        for y in 0..CHUNK as u8 {
            for x in 0..CHUNK as u8 {
                voxels.push(EmissiveVoxel::new(x, y, z, emitter));
            }
        }
    }
    voxels
}
