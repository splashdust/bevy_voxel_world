//! Hint bounds encoding
//!
//! This module reads and writes the one part of a `bvw:terrain-hint-bounds`
//! section as [`HintBounds`]: for each LOD level from 0 up, the hint bounds
//! of every chunk column that meets the terrain rectangle, a [`Plane`] per
//! bound the section's `planes` attribute names. The layout is described in
//! `docs/world-file-format/encodings/bvw-hint-bounds.md`.
//!
//! A level-`L` chunk column at `(x, z)`, in chunk-column units at that
//! level, covers the columns from `(x, z) · 32 · 2^L` up to, but not
//! including, 32 · 2^L more on each axis, at every height. A plane whose
//! name this reader doesn't know is read and dropped.

use std::fmt;

use glam::{IVec2, UVec2};

use super::{Form, Plane, PlanesError, Reader, unzigzag, write_varint, zigzag};

/// A plane of `bvw:hint-bounds`: one of the hint bounds of algorithm
/// version 0, in whole voxels, rounded outward, named in `planes` by
/// [`name`](Self::name).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum BoundsPlane {
    /// `highest_surface`: the terrain surface's highest over the chunk
    /// column's footprint, rounded up.
    HighestSurface,
    /// `lowest_surface`: the terrain surface's lowest, rounded down.
    LowestSurface,
    /// `highest_water_top`: the water level's highest, rounded up, absent
    /// where every column of the footprint is dry.
    HighestWaterTop,
    /// `lowest_water_top`: the water level's lowest, rounded down, absent
    /// where any column of the footprint is dry.
    LowestWaterTop,
    /// `base_top`: the lowest over the footprint of the height below which
    /// soil layers and material rules leave only the base material, rounded
    /// down.
    BaseTop,
}

impl BoundsPlane {
    /// Every plane, in the order algorithm version 0 writes them.
    pub const ALL: [Self; 5] = [
        Self::HighestSurface,
        Self::LowestSurface,
        Self::HighestWaterTop,
        Self::LowestWaterTop,
        Self::BaseTop,
    ];

    /// Returns the name the `planes` attribute gives the plane.
    pub fn name(self) -> &'static str {
        match self {
            Self::HighestSurface => "highest_surface",
            Self::LowestSurface => "lowest_surface",
            Self::HighestWaterTop => "highest_water_top",
            Self::LowestWaterTop => "lowest_water_top",
            Self::BaseTop => "base_top",
        }
    }

    /// Returns the plane named `name`, if this reader knows it.
    pub fn named(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|plane| plane.name() == name)
    }

    /// Returns whether a value of the plane can be absent: the two water
    /// tops'.
    pub fn can_be_absent(self) -> bool {
        matches!(self, Self::HighestWaterTop | Self::LowestWaterTop)
    }

    fn form(self) -> Form {
        match self.can_be_absent() {
            true => Form::MayBeAbsent,
            false => Form::Present,
        }
    }
}

impl fmt::Display for BoundsPlane {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The hint bounds of one LOD level: those of a rectangle of chunk columns.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct HintBoundsLevel {
    first: IVec2,
    counts: UVec2,
    planes: Vec<(BoundsPlane, Plane)>,
}

impl HintBoundsLevel {
    /// The level whose rectangle of chunk columns starts at `first` and
    /// holds `counts` of them along x and z, with the planes `planes`.
    ///
    /// # Panics
    ///
    /// When a plane isn't `counts` places on each side, a plane whose values
    /// can't be absent holds an absent one, or a plane is named twice.
    pub fn new(first: IVec2, counts: UVec2, planes: Vec<(BoundsPlane, Plane)>) -> Self {
        for (place, (name, plane)) in planes.iter().enumerate() {
            assert_eq!(plane.size(), counts, "the size of plane {name}");
            assert!(
                name.can_be_absent() || !plane.has_absent(),
                "an absent value in plane {name}"
            );
            assert!(
                planes[..place].iter().all(|(other, _)| other != name),
                "plane {name} named twice"
            );
        }
        Self {
            first,
            counts,
            planes,
        }
    }

    /// Returns the first chunk column, at the rectangle's minimum corner, in
    /// chunk-column units at the level.
    pub fn first(&self) -> IVec2 {
        self.first
    }

    /// Returns the chunk columns along x and z.
    pub fn counts(&self) -> UVec2 {
        self.counts
    }

    /// Returns the planes, named, in the order the part holds them, each
    /// holding a value per chunk column of the rectangle, in row order, x
    /// fastest.
    pub fn planes(&self) -> &[(BoundsPlane, Plane)] {
        &self.planes
    }

    /// Returns the plane named `name`.
    pub fn plane(&self, name: BoundsPlane) -> Option<&Plane> {
        self.planes
            .iter()
            .find(|(named, _)| *named == name)
            .map(|(_, plane)| plane)
    }
}

/// The one part of `bvw:hint-bounds`: the hint bounds of every chunk column
/// that meets the terrain rectangle, level by level, from level 0 up.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct HintBounds {
    levels: Vec<HintBoundsLevel>,
}

impl HintBounds {
    /// The hint bounds of `levels`, from level 0 up.
    ///
    /// # Panics
    ///
    /// When the levels don't hold the same planes in the same order, as the
    /// section's one `planes` attribute names them.
    pub fn new(levels: Vec<HintBoundsLevel>) -> Self {
        let names = |level: &HintBoundsLevel| -> Vec<BoundsPlane> {
            level.planes.iter().map(|(name, _)| *name).collect()
        };
        if let Some(first) = levels.first() {
            for level in &levels {
                assert_eq!(names(level), names(first), "the planes of each level");
            }
        }
        Self { levels }
    }

    /// Decodes a part of `bvw:hint-bounds`, after decompression, whose
    /// planes are those `planes` names, in its order.
    ///
    /// A plane whose name this reader doesn't know is read and dropped. The
    /// part fails when it ends early or has bytes left over, when a varint
    /// is longer than its value allows, when a value is outside an `i32`,
    /// and when its level count or a level's extent doesn't fit the part.
    pub fn decode(bytes: &[u8], planes: &[String]) -> Result<Self, PlanesError> {
        let mut reader = Reader::new(bytes);
        let count = reader.varint()?;
        // A level takes four varints at least before its planes.
        if count > reader.left() as u64 / 4 {
            return Err(PlanesError::LevelCount { count });
        }
        let names: Vec<Option<BoundsPlane>> =
            planes.iter().map(|name| BoundsPlane::named(name)).collect();
        let mut levels = Vec::with_capacity(count as usize);
        for level in 0..count as usize {
            let mut position = || {
                let at = reader.at;
                let value = unzigzag(reader.varint()?);
                super::value_at(at, i128::from(value))
            };
            let first = IVec2::new(position()?, position()?);
            let counts = [reader.varint()?, reader.varint()?];
            let extent = PlanesError::Extent { level, counts };
            // The chunk columns run from `first` up to, but not including,
            // `first + counts`, and the last of them is an `i32`.
            let fits = |first: i32, count: u64| {
                i128::from(first) + i128::from(count) <= i128::from(i32::MAX) + 1
                    && u32::try_from(count).is_ok()
            };
            let values =
                u128::from(counts[0]) * u128::from(counts[1]) * names.len() as u128;
            if !fits(first.x, counts[0])
                || !fits(first.y, counts[1])
                || values > reader.left() as u128
            {
                return Err(extent);
            }
            let size = UVec2::new(counts[0] as u32, counts[1] as u32);
            let mut level_planes = Vec::new();
            for name in &names {
                match name {
                    Some(name) => {
                        let plane = Plane::decode(&mut reader, size, name.form())?;
                        level_planes.push((*name, plane));
                    }
                    None => Plane::skip(&mut reader, size.x as usize * size.y as usize)?,
                }
            }
            levels.push(HintBoundsLevel {
                first,
                counts: size,
                planes: level_planes,
            });
        }
        reader.finish()?;
        Ok(Self { levels })
    }

    /// Returns the bytes of the part, before compression. The same hint
    /// bounds always give the same bytes.
    pub fn encode(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        write_varint(&mut bytes, self.levels.len() as u64);
        for level in &self.levels {
            for axis in level.first.to_array() {
                write_varint(&mut bytes, zigzag(i64::from(axis)));
            }
            for count in level.counts.to_array() {
                write_varint(&mut bytes, u64::from(count));
            }
            for (name, plane) in &level.planes {
                plane.encode(name.form(), &mut bytes);
            }
        }
        bytes
    }

    /// Returns the names of the planes, as the `planes` attribute of a
    /// section whose part holds these hint bounds gives them.
    pub fn plane_names(&self) -> Vec<String> {
        self.levels
            .first()
            .map(|level| {
                level
                    .planes
                    .iter()
                    .map(|(name, _)| name.name().to_owned())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Returns the levels, from level 0 up.
    pub fn levels(&self) -> &[HintBoundsLevel] {
        &self.levels
    }
}

#[cfg(test)]
mod tests {
    use glam::{IVec2, UVec2};

    use super::super::{Plane, PlanesError};
    use super::{BoundsPlane, HintBounds, HintBoundsLevel};

    /// Returns a plane of `counts` chunk columns whose value at `(i, j)` is
    /// `value(i, j)`.
    fn plane(counts: UVec2, value: impl Fn(i32, i32) -> Option<i32>) -> Plane {
        let values = (0..counts.x * counts.y)
            .map(|at| value((at % counts.x) as i32, (at / counts.x) as i32))
            .collect();
        Plane::new(counts, values)
    }

    /// Returns a level at `first` of `counts` chunk columns with all five
    /// planes, negative values among them, and water tops absent first in a
    /// row, last in a row and in a row of only absent values.
    fn level(first: IVec2, counts: UVec2) -> HintBoundsLevel {
        let last = counts.x as i32 - 1;
        let planes = BoundsPlane::ALL
            .into_iter()
            .map(|name| {
                let plane = match name {
                    BoundsPlane::HighestSurface => {
                        plane(counts, |i, j| Some(40 - 3 * i + j))
                    }
                    BoundsPlane::LowestSurface => plane(counts, |i, j| Some(-20 - i * j)),
                    BoundsPlane::HighestWaterTop => plane(counts, |i, j| match (i, j) {
                        (0, _) | (_, 1) => None,
                        (i, 2) if i == last => None,
                        _ => Some(-8),
                    }),
                    BoundsPlane::LowestWaterTop => {
                        plane(counts, |i, _| (i % 2 == 1).then_some(-12 - i))
                    }
                    BoundsPlane::BaseTop => plane(counts, |i, j| Some(-60 + i - 2 * j)),
                };
                (name, plane)
            })
            .collect();
        HintBoundsLevel::new(first, counts, planes)
    }

    fn names() -> Vec<String> {
        BoundsPlane::ALL.map(|plane| plane.name().to_owned()).into()
    }

    #[test]
    fn hint_bounds_decode_as_they_were_encoded() {
        let bounds = HintBounds::new(vec![
            level(IVec2::new(-64, -3), UVec2::new(5, 4)),
            level(IVec2::new(-32, -2), UVec2::new(3, 3)),
        ]);
        assert_eq!(bounds.plane_names(), names());
        let bytes = bounds.encode();
        let read = HintBounds::decode(&bytes, &names()).unwrap();
        assert_eq!(read, bounds);
        assert_eq!(read.encode(), bytes);

        let level_0 = &read.levels()[0];
        assert_eq!(level_0.first(), IVec2::new(-64, -3));
        assert_eq!(level_0.counts(), UVec2::new(5, 4));
        let top = level_0.plane(BoundsPlane::HighestWaterTop).unwrap();
        assert_eq!(top.value(UVec2::new(0, 0)), None, "first in a row");
        assert_eq!(top.value(UVec2::new(1, 0)), Some(-8));
        assert_eq!(top.value(UVec2::new(4, 2)), None, "last in a row");
        assert!((0..5).all(|i| top.value(UVec2::new(i, 1)).is_none()));
        let base = level_0.plane(BoundsPlane::BaseTop).unwrap();
        assert_eq!(base.value(UVec2::new(4, 3)), Some(-62));
    }

    #[test]
    fn a_plane_this_reader_does_not_know_is_read_and_dropped() {
        let counts = UVec2::new(3, 2);
        let surface = plane(counts, |i, j| Some(i * 100 - j));
        let unknown = plane(counts, |i, _| (i != 1).then_some(-5_000_000));
        let bounds = |planes: Vec<(BoundsPlane, Plane)>| {
            HintBounds::new(vec![HintBoundsLevel::new(
                IVec2::new(-1, 0),
                counts,
                planes,
            )])
            .encode()
        };
        // The unknown plane, whose values can be absent, written as a water
        // top would be, after the highest surface.
        let with_unknown = bounds(vec![
            (BoundsPlane::HighestSurface, surface.clone()),
            (BoundsPlane::HighestWaterTop, unknown),
        ]);
        let planes = ["highest_surface", "highest_snow"].map(String::from);
        let read = HintBounds::decode(&with_unknown, &planes).unwrap();
        assert_eq!(
            read.levels()[0].planes(),
            [(BoundsPlane::HighestSurface, surface)]
        );
    }

    /// Returns a part of one level at `[-1, 2]` of 2 by 1 chunk columns, of
    /// the `highest_surface` plane alone, whose values are the varints
    /// `values`.
    fn one_plane_part(values: &[&[u8]]) -> Vec<u8> {
        [&[0x01, 0x01, 0x04, 0x02, 0x01][..], &values.concat()].concat()
    }

    fn decode(bytes: &[u8]) -> Result<HintBounds, PlanesError> {
        HintBounds::decode(bytes, &["highest_surface".into()])
    }

    #[test]
    fn a_part_that_ends_early_or_has_bytes_left_over_fails() {
        // 74, zigzag 148, then a difference of −2, zigzag 3.
        let part = one_plane_part(&[&[0x94, 0x01], &[0x03]]);
        let read = decode(&part).unwrap();
        let surface = read.levels()[0].plane(BoundsPlane::HighestSurface).unwrap();
        assert_eq!(surface.values(), [Some(74), Some(72)]);
        assert_eq!(decode(&part[..part.len() - 1]), Err(PlanesError::EndsEarly));
        // The first chunk column's x runs past the end.
        assert_eq!(
            decode(&[0x01, 0x81, 0x80, 0x80, 0x80]),
            Err(PlanesError::EndsEarly)
        );
        // A byte for each value is left, but not for both.
        assert_eq!(
            decode(&part[..part.len() - 2]),
            Err(PlanesError::Extent {
                level: 0,
                counts: [2, 1]
            })
        );
        assert_eq!(decode(&[]), Err(PlanesError::EndsEarly));
        let mut long = part.clone();
        long.push(0x00);
        assert_eq!(decode(&long), Err(PlanesError::LeftOver { bytes: 1 }));
    }

    #[test]
    fn a_varint_longer_than_its_value_allows_fails() {
        // A value of 10 as `94 00`.
        assert_eq!(
            decode(&one_plane_part(&[&[0x94, 0x00], &[0x03]])),
            Err(PlanesError::LongVarint { at: 5 })
        );
        // A count of levels of 1 as `81 00`.
        assert_eq!(
            decode(&[0x81, 0x00, 0x01, 0x04, 0x02, 0x01, 0x14, 0x03]),
            Err(PlanesError::LongVarint { at: 0 })
        );
    }

    #[test]
    fn a_value_or_a_position_outside_an_i32_fails() {
        // 10, then a difference of i32::MAX, zigzag 4294967294.
        assert_eq!(
            decode(&one_plane_part(&[&[0x14], &[0xfe, 0xff, 0xff, 0xff, 0x0f]])),
            Err(PlanesError::PastI32 {
                at: 6,
                value: i128::from(i32::MAX) + 10
            })
        );
        // A first chunk column at x = 2^31, zigzag 2^32.
        let mut past = vec![0x01, 0x80, 0x80, 0x80, 0x80, 0x10, 0x04, 0x02, 0x01];
        past.extend([0x14, 0x03]);
        assert_eq!(
            decode(&past),
            Err(PlanesError::PastI32 {
                at: 1,
                value: 1 << 31
            })
        );
    }

    #[test]
    fn a_level_count_or_an_extent_that_does_not_fit_the_part_fails() {
        // Two levels in 7 bytes, where each takes 4 bytes at least.
        let mut two = one_plane_part(&[&[0x14], &[0x03]]);
        two[0] = 0x02;
        assert_eq!(decode(&two), Err(PlanesError::LevelCount { count: 2 }));
        assert_eq!(
            decode(&[0x01, 0x01, 0x04]),
            Err(PlanesError::LevelCount { count: 1 })
        );
        // 1000 by 1000 chunk columns, a value each, in 9 bytes.
        let mut wide = vec![0x01, 0x01, 0x04, 0xe8, 0x07, 0xe8, 0x07];
        wide.extend([0x14, 0x03]);
        assert_eq!(
            decode(&wide),
            Err(PlanesError::Extent {
                level: 0,
                counts: [1000, 1000]
            })
        );
        // Two chunk columns from x = i32::MAX: the second is past an i32.
        let mut past = vec![0x01, 0xfe, 0xff, 0xff, 0xff, 0x0f, 0x04, 0x02, 0x01];
        past.extend([0x14, 0x03]);
        assert_eq!(
            decode(&past),
            Err(PlanesError::Extent {
                level: 0,
                counts: [2, 1]
            })
        );
        // One chunk column from x = i32::MAX fits.
        let mut last = vec![0x01, 0xfe, 0xff, 0xff, 0xff, 0x0f, 0x04, 0x01, 0x01];
        last.push(0x14);
        assert!(decode(&last).is_ok());
    }

    #[test]
    #[should_panic(expected = "the planes of each level")]
    fn every_level_holds_the_same_planes() {
        let counts = UVec2::ONE;
        let one = |name| {
            HintBoundsLevel::new(
                IVec2::ZERO,
                counts,
                vec![(name, plane(counts, |_, _| Some(0)))],
            )
        };
        HintBounds::new(vec![
            one(BoundsPlane::BaseTop),
            one(BoundsPlane::LowestSurface),
        ]);
    }
}
