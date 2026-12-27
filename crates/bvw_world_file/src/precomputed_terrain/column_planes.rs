//! Column plane encoding
//!
//! This module reads and writes one part of a `bvw:terrain-columns`
//! section, the precomputed columns of one region of columns at one LOD
//! level, as [`ColumnPlanes`]: a [`Plane`] of `region_edge²` values per
//! value a precomputed column keeps, one per cell. The layout is described
//! in `docs/world-file-format/encodings/bvw-column-planes.md`.
//!
//! A part holds the built-in planes its section's `planes` attribute names,
//! then a plane per noise field, cue reading and value map its `fields`,
//! `cue_readings` and `value_maps` attributes list, all in their order. So a
//! part decodes only with the four lists, [`PlaneLists`]. A built-in plane
//! this reader doesn't know is read and dropped.

use std::fmt;

use super::{CueReading, Form, Plane, PlaneLists, PlanesError, Reader};

/// A built-in plane of `bvw:column-planes`: a value every precomputed
/// column of algorithm version 0 keeps, named in `planes` by
/// [`name`](Self::name).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum BuiltInPlane {
    /// `surface`: the terrain surface, in 1/256 voxel.
    Surface,
    /// `slope`: the slope, in 1/256 degree, from 0 to 23,040.
    Slope,
    /// `distance_to_water`: in thirds of a voxel from 0 to 24, and 25
    /// beyond the cap.
    DistanceToWater,
    /// `water_kind`: the nearest water's kind, 0 none, 1 sea, 2 lake and 3
    /// river.
    WaterKind,
    /// `water_level`: the nearest water's level, in 1/256 voxel, absent
    /// beyond the cap.
    WaterLevel,
    /// `flow`: the flow, in whole columns.
    Flow,
    /// `cave_shield_from`: the bottom of the cave shield's range, in 1/256
    /// voxel, absent where the range is empty.
    CaveShieldFrom,
    /// `cave_shield_to`: the top of the cave shield's range, in 1/256 voxel,
    /// absent where the range is empty.
    CaveShieldTo,
    /// `river_offset_x`: along x, the river's column's offset within its
    /// cell, in columns, 0 at level 0.
    RiverOffsetX,
    /// `river_offset_z`: along z, the river's column's offset within its
    /// cell, in columns, 0 at level 0.
    RiverOffsetZ,
}

impl BuiltInPlane {
    /// Every built-in plane, in the order algorithm version 0 writes them.
    pub const ALL: [Self; 10] = [
        Self::Surface,
        Self::Slope,
        Self::DistanceToWater,
        Self::WaterKind,
        Self::WaterLevel,
        Self::Flow,
        Self::CaveShieldFrom,
        Self::CaveShieldTo,
        Self::RiverOffsetX,
        Self::RiverOffsetZ,
    ];

    /// Returns the name the `planes` attribute gives the plane.
    pub fn name(self) -> &'static str {
        match self {
            Self::Surface => "surface",
            Self::Slope => "slope",
            Self::DistanceToWater => "distance_to_water",
            Self::WaterKind => "water_kind",
            Self::WaterLevel => "water_level",
            Self::Flow => "flow",
            Self::CaveShieldFrom => "cave_shield_from",
            Self::CaveShieldTo => "cave_shield_to",
            Self::RiverOffsetX => "river_offset_x",
            Self::RiverOffsetZ => "river_offset_z",
        }
    }

    /// Returns the built-in plane named `name`, if this reader knows it.
    pub fn named(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|plane| plane.name() == name)
    }

    /// Returns whether a value of the plane can be absent:
    /// [`WaterLevel`](Self::WaterLevel) beyond the cap, and the cave
    /// shield's range where it's empty.
    pub fn can_be_absent(self) -> bool {
        matches!(
            self,
            Self::WaterLevel | Self::CaveShieldFrom | Self::CaveShieldTo
        )
    }
}

impl fmt::Display for BuiltInPlane {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// What a plane of `bvw:column-planes` holds: a built-in value, a noise
/// field, a cue reading or a value map.
///
/// Names sort in the order a part holds its planes: the built-in planes,
/// then the noise fields, the cue readings and the value maps.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PlaneName {
    BuiltIn(BuiltInPlane),
    /// A noise field, by its key.
    Field(String),
    CueReading(CueReading),
    /// A value map, by its key.
    ValueMap(String),
}

impl From<BuiltInPlane> for PlaneName {
    fn from(plane: BuiltInPlane) -> Self {
        Self::BuiltIn(plane)
    }
}

impl PlaneName {
    /// Returns the form the plane's values are written in.
    fn form(&self) -> Form {
        match self {
            Self::BuiltIn(plane) if plane.can_be_absent() => Form::MayBeAbsent,
            _ => Form::Present,
        }
    }

    /// Returns the group of the plane, in the order a part holds them.
    fn group(&self) -> u8 {
        match self {
            Self::BuiltIn(_) => 0,
            Self::Field(_) => 1,
            Self::CueReading(_) => 2,
            Self::ValueMap(_) => 3,
        }
    }
}

/// The planes of one part of `bvw:column-planes`: the precomputed columns
/// of one region of columns at one LOD level, a plane per value they keep,
/// each holding a value for each of the region of columns' `region_edge²`
/// cells, in row order, x fastest.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ColumnPlanes {
    region_edge: u32,
    planes: Vec<(PlaneName, Plane)>,
}

impl ColumnPlanes {
    /// The planes `planes` of a region of columns in a file whose level-0
    /// regions span `region_edge` voxels, named and in the order a part
    /// holds them: the built-in planes, then the noise fields, the cue
    /// readings and the value maps.
    ///
    /// # Panics
    ///
    /// When a plane isn't `region_edge` places on each side, a plane whose
    /// values can't be absent holds an absent one, the planes aren't in
    /// that order, or one is named twice.
    pub fn new(region_edge: u32, planes: Vec<(PlaneName, Plane)>) -> Self {
        let size = glam::UVec2::splat(region_edge);
        for (place, (name, plane)) in planes.iter().enumerate() {
            assert_eq!(plane.size(), size, "the size of plane {name:?}");
            assert!(
                name.form() == Form::MayBeAbsent || !plane.has_absent(),
                "an absent value in plane {name:?}"
            );
            if let Some((before, _)) = place.checked_sub(1).map(|before| &planes[before])
            {
                assert!(
                    before.group() <= name.group(),
                    "plane {name:?} after plane {before:?}"
                );
            }
            assert!(
                planes[..place].iter().all(|(other, _)| other != name),
                "plane {name:?} named twice"
            );
        }
        Self {
            region_edge,
            planes,
        }
    }

    /// Decodes a part of `bvw:column-planes`, after decompression, in a file
    /// whose level-0 regions span `region_edge` voxels, holding the planes
    /// `lists` names.
    ///
    /// A built-in plane whose name this reader doesn't know is read and
    /// dropped. The part fails when it ends early or has bytes left over,
    /// when a varint is longer than its value allows, and when a value is
    /// outside an `i32`.
    pub fn decode(
        bytes: &[u8],
        region_edge: u32,
        lists: &PlaneLists,
    ) -> Result<Self, PlanesError> {
        let size = glam::UVec2::splat(region_edge);
        let cells = (region_edge as usize).saturating_pow(2);
        let names: Vec<Option<PlaneName>> = lists
            .planes
            .iter()
            .map(|name| BuiltInPlane::named(name).map(PlaneName::BuiltIn))
            .chain(lists.fields.iter().cloned().map(PlaneName::Field).map(Some))
            .chain(
                lists
                    .cue_readings
                    .iter()
                    .cloned()
                    .map(PlaneName::CueReading)
                    .map(Some),
            )
            .chain(
                lists
                    .value_maps
                    .iter()
                    .cloned()
                    .map(PlaneName::ValueMap)
                    .map(Some),
            )
            .collect();
        // Every value takes a byte at least, so a part too short for them
        // fails before any plane is made.
        if cells.saturating_mul(names.len()) > bytes.len() {
            return Err(PlanesError::EndsEarly);
        }
        let mut reader = Reader::new(bytes);
        let mut planes = Vec::with_capacity(names.len());
        for name in names {
            match name {
                Some(name) => {
                    let plane = Plane::decode(&mut reader, size, name.form())?;
                    planes.push((name, plane));
                }
                None => Plane::skip(&mut reader, cells)?,
            }
        }
        reader.finish()?;
        Ok(Self {
            region_edge,
            planes,
        })
    }

    /// Returns the bytes of the part, before compression: each plane in
    /// turn. The same planes always give the same bytes.
    pub fn encode(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        for (name, plane) in &self.planes {
            plane.encode(name.form(), &mut bytes);
        }
        bytes
    }

    /// Returns the lists of the planes, as the attributes of a section whose
    /// parts hold these planes give them.
    pub fn lists(&self) -> PlaneLists {
        let mut lists = PlaneLists::default();
        for (name, _) in &self.planes {
            match name {
                PlaneName::BuiltIn(plane) => lists.planes.push(plane.name().into()),
                PlaneName::Field(key) => lists.fields.push(key.clone()),
                PlaneName::CueReading(reading) => {
                    lists.cue_readings.push(reading.clone())
                }
                PlaneName::ValueMap(key) => lists.value_maps.push(key.clone()),
            }
        }
        lists
    }

    /// Returns the `region_edge` of the file, the cells on each side of the
    /// region of columns.
    pub fn region_edge(&self) -> u32 {
        self.region_edge
    }

    /// Returns the planes, named, in the order the part holds them.
    pub fn planes(&self) -> &[(PlaneName, Plane)] {
        &self.planes
    }

    /// Returns the plane named `name`.
    pub fn plane(&self, name: &PlaneName) -> Option<&Plane> {
        self.planes
            .iter()
            .find(|(named, _)| named == name)
            .map(|(_, plane)| plane)
    }
}

#[cfg(test)]
mod tests {
    use glam::UVec2;

    use super::super::{CueReading, Plane, PlaneLists, PlanesError};
    use super::{BuiltInPlane, ColumnPlanes, PlaneName};

    const FIELD: &str = "2b3f8618-0b81-4611-a234-82419c6242fd";
    const CUE: &str = "fbce29fa-fda9-4c92-b328-b15c2f8e467f";
    const VALUE_MAP: &str = "931461b5-dbf6-43dd-8a09-a303beb3a15a";

    /// Returns a plane `edge` cells on each side whose value at `(i, j)` is
    /// `value(i, j)`.
    fn plane(edge: u32, value: impl Fn(i32, i32) -> Option<i32>) -> Plane {
        let values = (0..edge * edge)
            .map(|at| value((at % edge) as i32, (at / edge) as i32))
            .collect();
        Plane::new(UVec2::splat(edge), values)
    }

    /// Returns planes of every kind at `edge`, with negative values, and
    /// absent values first in a row, last in a row and in a row of only
    /// absent values.
    fn every_kind(edge: u32) -> ColumnPlanes {
        let last = edge as i32 - 1;
        let built_in = |name: BuiltInPlane| -> Plane {
            match name {
                BuiltInPlane::Surface => {
                    plane(edge, |i, j| Some(-1000 * i + 7 * j * j - 300_000))
                }
                BuiltInPlane::WaterLevel => plane(edge, |i, j| match (i, j) {
                    (0, _) => None,
                    (_, 1) => None,
                    (i, 2) if i == last => None,
                    (i, _) => Some(-256 * i),
                }),
                BuiltInPlane::CaveShieldFrom => plane(edge, |i, j| match i == last {
                    true => None,
                    false => Some(i32::MIN + i + j),
                }),
                BuiltInPlane::CaveShieldTo => plane(edge, |_, j| match j % 2 {
                    0 => None,
                    _ => Some(i32::MAX - j),
                }),
                BuiltInPlane::RiverOffsetX | BuiltInPlane::RiverOffsetZ => {
                    plane(edge, |_, _| Some(0))
                }
                other => plane(edge, move |i, j| Some((other as i32 + 1) * (i - j))),
            }
        };
        let mut planes: Vec<(PlaneName, Plane)> = BuiltInPlane::ALL
            .into_iter()
            .map(|name| (name.into(), built_in(name)))
            .collect();
        planes.push((
            PlaneName::Field(FIELD.into()),
            plane(edge, |i, j| Some(-32768 + 64 * (i + j))),
        ));
        planes.push((
            PlaneName::CueReading(CueReading {
                cue: CUE.into(),
                reading: "weight".into(),
            }),
            plane(edge, |i, _| Some(i * 1000)),
        ));
        planes.push((
            PlaneName::ValueMap(VALUE_MAP.into()),
            plane(edge, |_, j| Some(32768 - j)),
        ));
        ColumnPlanes::new(edge, planes)
    }

    #[test]
    fn planes_of_every_kind_decode_as_they_were_encoded() {
        for edge in [32, 64] {
            let planes = every_kind(edge);
            let lists = planes.lists();
            assert_eq!(
                lists.planes,
                BuiltInPlane::ALL.map(|plane| plane.name().to_owned())
            );
            assert_eq!(lists.fields, [FIELD]);
            assert_eq!(lists.value_maps, [VALUE_MAP]);
            let bytes = planes.encode();
            let read = ColumnPlanes::decode(&bytes, edge, &lists).unwrap();
            assert_eq!(read, planes, "at {edge}");
            assert_eq!(read.encode(), bytes, "at {edge}");

            let water = read.plane(&BuiltInPlane::WaterLevel.into()).unwrap();
            assert_eq!(water.value(UVec2::new(0, 0)), None, "first in a row");
            assert_eq!(water.value(UVec2::new(1, 0)), Some(-256));
            assert_eq!(water.value(UVec2::new(edge - 1, 2)), None, "last in a row");
            assert!(
                (0..edge).all(|i| water.value(UVec2::new(i, 1)).is_none()),
                "a row of only absent values"
            );
            assert_eq!(water.value(UVec2::new(3, 3)), Some(-768));
            let shield = read.plane(&BuiltInPlane::CaveShieldFrom.into()).unwrap();
            assert_eq!(shield.value(UVec2::new(0, 0)), Some(i32::MIN));
            let surface = read.plane(&BuiltInPlane::Surface.into()).unwrap();
            assert_eq!(surface.value(UVec2::new(2, 3)), Some(-301_937));
        }
    }

    #[test]
    fn the_same_planes_give_the_same_bytes() {
        assert_eq!(every_kind(32).encode(), every_kind(32).encode());
    }

    #[test]
    fn a_built_in_plane_this_reader_does_not_know_is_read_and_dropped() {
        let edge = 32;
        let surface = plane(edge, |i, j| Some(i - j));
        let slope = plane(edge, |i, _| Some(256 * i));
        let field = PlaneName::Field(FIELD.into());
        // An unknown plane in each form: values all present, and values
        // absent, as 0s, among present ones.
        let unknown_present = ColumnPlanes::new(
            edge,
            vec![(field.clone(), plane(edge, |i, j| Some(-70_000 * i + j)))],
        );
        let unknown_absent = ColumnPlanes::new(
            edge,
            vec![(
                BuiltInPlane::WaterLevel.into(),
                plane(edge, |i, _| (i % 3 == 0).then_some(1 << 20)),
            )],
        );
        let known = |name: BuiltInPlane, plane: &Plane| {
            ColumnPlanes::new(edge, vec![(name.into(), plane.clone())]).encode()
        };
        let bytes = [
            known(BuiltInPlane::Surface, &surface),
            unknown_present.encode(),
            known(BuiltInPlane::Slope, &slope),
            unknown_absent.encode(),
        ]
        .concat();
        let lists = PlaneLists {
            planes: ["surface", "erosion", "slope", "wetness"]
                .map(String::from)
                .into(),
            ..Default::default()
        };
        let read = ColumnPlanes::decode(&bytes, edge, &lists).unwrap();
        assert_eq!(
            read.planes(),
            [
                (BuiltInPlane::Surface.into(), surface),
                (BuiltInPlane::Slope.into(), slope)
            ]
        );
    }

    /// Returns a part of one `surface` plane at `region_edge` 32 whose
    /// varints are `varints`, after which every value is 0.
    fn surface_part(varints: &[&[u8]]) -> Vec<u8> {
        let mut bytes: Vec<u8> = varints.concat();
        bytes.resize(bytes.len() + 32 * 32 - varints.len(), 0);
        bytes
    }

    fn surface_lists() -> PlaneLists {
        PlaneLists {
            planes: vec!["surface".into()],
            ..Default::default()
        }
    }

    #[test]
    fn a_part_that_ends_early_or_has_bytes_left_over_fails() {
        let decode = |bytes: &[u8]| ColumnPlanes::decode(bytes, 32, &surface_lists());
        let part = surface_part(&[]);
        assert!(decode(&part).is_ok());
        assert_eq!(decode(&part[1..]), Err(PlanesError::EndsEarly));
        assert_eq!(decode(&[]), Err(PlanesError::EndsEarly));
        // Long enough for every value at a byte each, but its last varint
        // runs past the end.
        let mut cut = part.clone();
        cut[part.len() - 1] = 0x80;
        assert_eq!(decode(&cut), Err(PlanesError::EndsEarly));
        let mut long = part.clone();
        long.push(0);
        assert_eq!(decode(&long), Err(PlanesError::LeftOver { bytes: 1 }));
    }

    #[test]
    fn a_varint_longer_than_its_value_allows_fails() {
        let decode = |bytes: &[u8]| ColumnPlanes::decode(bytes, 32, &surface_lists());
        // 0, as `80 00` at the third value, and 1, as `81 80 00` at the
        // first: neither is the shortest form.
        assert_eq!(
            decode(&surface_part(&[&[0x00], &[0x00], &[0x80, 0x00]])),
            Err(PlanesError::LongVarint { at: 2 })
        );
        assert_eq!(
            decode(&surface_part(&[&[0x81, 0x80, 0x00]])),
            Err(PlanesError::LongVarint { at: 0 })
        );
        // Past a `u64`.
        let mut past_u64 = vec![0xff; 9];
        past_u64.push(0x02);
        assert_eq!(
            decode(&surface_part(&[&past_u64])),
            Err(PlanesError::LongVarint { at: 0 })
        );
    }

    #[test]
    fn a_value_outside_an_i32_fails() {
        let decode =
            |bytes: &[u8], lists: &PlaneLists| ColumnPlanes::decode(bytes, 32, lists);
        // i32::MAX, zigzag 4294967294, then a difference of 1, zigzag 2.
        let max = [0xfe, 0xff, 0xff, 0xff, 0x0f];
        assert_eq!(
            decode(&surface_part(&[&max, &[0x02]]), &surface_lists()),
            Err(PlanesError::PastI32 {
                at: 5,
                value: i128::from(i32::MAX) + 1
            })
        );
        // A first value of 2^31, zigzag 2^32.
        assert_eq!(
            decode(
                &surface_part(&[&[0x80, 0x80, 0x80, 0x80, 0x10]]),
                &surface_lists()
            ),
            Err(PlanesError::PastI32 {
                at: 0,
                value: 1 << 31
            })
        );
        // In a plane whose values can be absent: absent, then i32::MIN, one
        // more than zigzag 4294967295, then a difference of −1, one more
        // than zigzag 1.
        let lists = PlaneLists {
            planes: vec!["water_level".into()],
            ..Default::default()
        };
        let min = [0x80, 0x80, 0x80, 0x80, 0x10];
        assert_eq!(
            decode(&surface_part(&[&[0x00], &min, &[0x02]]), &lists),
            Err(PlanesError::PastI32 {
                at: 6,
                value: i128::from(i32::MIN) - 1
            })
        );
    }

    #[test]
    #[should_panic(expected = "an absent value in plane")]
    fn a_plane_whose_values_cannot_be_absent_holds_none() {
        ColumnPlanes::new(
            32,
            vec![(
                BuiltInPlane::Surface.into(),
                plane(32, |i, _| (i > 0).then_some(1)),
            )],
        );
    }

    #[test]
    #[should_panic(expected = "after plane")]
    fn the_planes_come_in_the_order_a_part_holds_them() {
        ColumnPlanes::new(
            32,
            vec![
                (PlaneName::Field(FIELD.into()), plane(32, |_, _| Some(0))),
                (BuiltInPlane::Surface.into(), plane(32, |_, _| Some(0))),
            ],
        );
    }
}
