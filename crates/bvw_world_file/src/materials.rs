//! Material tables
//!
//! This module reads a material table into its entries. The table is JSON,
//! laid out as `docs/world-file-format/kinds/bvw-materials.md` says.
//!
//! The identity of an entry, its material ID and its name, must be right,
//! and anything wrong with it refuses the file. The properties of an entry
//! are only suggestions, so a property this reader can't use never refuses
//! the file: it is kept as written, and read as ignored or corrected, with a
//! [`MaterialReading`] naming the material.
//!
//! The retired material IDs of the table are for editors alone. A reader
//! ignores them, so the table holds them as written and reads them only when
//! an editor asks, as [`RetiredMaterials`].

use std::collections::HashSet;
use std::fmt;

use serde_json::{Map, Value};

use super::edit::{EditRefusal, other_fields, others};
use super::encode;
use super::field::{BadField, Expected, FoundValue, JsonError, capitalized, number};
use super::looks::{self, FaceImageNames, LightFilter, Translucency};
use super::manifest::{read, string};
use super::refusal::RefusalReason;

/// The kind of the material table.
pub const KIND: &str = "bvw:materials";

/// The fields of a material entry that a reader reads.
const ENTRY_FIELDS: [&str; 7] = [
    "id",
    "name",
    "emission",
    "light_color",
    "texture",
    "base_color",
    "translucency",
];

/// The brightest light level an `emission` reads as.
const BRIGHTEST: f64 = 15.0;

/// One entry of a material table, as read.
///
/// Its properties, `emission`, `light_color` and the fields of its material
/// look, `texture`, `base_color` and `translucency`, are suggestions, and are
/// kept as written, nested objects and all, and written back as written.
/// Each has a getter giving what a reader makes of it, as [`looks`]
/// defines for the fields of the material look, beside a getter of it as
/// written, and [`readings`](Self::readings) says where what a reader makes
/// of them differs from what is written.
///
/// The material binding of a game reads an entry to pick its own material
/// for it. It binds by the name or the material ID of the entry, never by its
/// properties, such as the fields of a material look, since those can
/// change between revisions of a file while the material stays the same.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialEntry {
    pub(crate) id: u32,
    pub(crate) name: String,
    emission: Option<Value>,
    light_color: Option<Value>,
    texture: Option<Value>,
    base_color: Option<Value>,
    translucency: Option<Value>,
    other: Map<String, Value>,
}

/// What a reader makes of a property of a material entry, where it differs
/// from what the entry says. A reading is neither a refusal nor a content
/// report: the material reads, and its property reads as this says.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum MaterialReading {
    /// The `emission` isn't a number, and is ignored.
    EmissionIgnored {
        material: String,
        written: FoundValue,
    },
    /// The `emission` is outside 0 to 15, and reads as the nearest of them.
    EmissionClamped {
        material: String,
        written: f64,
        read: f32,
    },
    /// The `light_color` isn't three finite numbers, and is ignored.
    LightColorIgnored {
        material: String,
        written: FoundValue,
    },
    /// The `light_color` has a negative component, which reads as 0.
    LightColorNegative {
        material: String,
        written: [f64; 3],
        /// The colour as read, scaled so that its brightest component is 1.
        read: [f32; 3],
    },
    /// The `texture` isn't an object, and is ignored: every face draws
    /// untextured.
    TextureIgnored {
        material: String,
        written: FoundValue,
    },
    /// A field of `texture` naming an image isn't a string, and is ignored:
    /// the faces it covers draw untextured.
    TextureFaceIgnored {
        material: String,
        /// The field, such as `texture.top`.
        field: &'static str,
        written: FoundValue,
    },
    /// The `base_color` isn't three or four finite numbers, and is ignored:
    /// it reads as white.
    BaseColorIgnored {
        material: String,
        written: FoundValue,
    },
    /// The `base_color` has a component outside 0 to 1, which reads as the
    /// nearest of them.
    BaseColorClamped {
        material: String,
        written: FoundValue,
        /// The colour as read, with an alpha of 1 where none is written.
        read: [f32; 4],
    },
    /// The `translucency` isn't an object, and is ignored: the material
    /// reads as opaque.
    TranslucencyIgnored {
        material: String,
        written: FoundValue,
    },
    /// The `draw` of `translucency` is missing, or names no way of drawing
    /// the format defines, so all of `translucency` is ignored: the
    /// material reads as opaque.
    DrawUnknown {
        material: String,
        /// The `draw`, or `None` when it is missing.
        written: Option<FoundValue>,
    },
    /// A flag of `translucency` isn't `true` or `false`, and is ignored: it
    /// reads as the default of its `draw`.
    TranslucencyFlagIgnored {
        material: String,
        /// The field, such as `translucency.casts_ao`.
        field: &'static str,
        written: FoundValue,
        /// The default it reads as.
        read: bool,
    },
    /// The `light_filter` of `translucency` isn't an object, and is ignored:
    /// the filter is clear.
    LightFilterIgnored {
        material: String,
        written: FoundValue,
    },
    /// The `dim` of `light_filter` isn't a number, and is ignored: it reads
    /// as 0.
    DimIgnored {
        material: String,
        written: FoundValue,
    },
    /// The `dim` of `light_filter` is negative, and reads as 0.
    DimNegative { material: String, written: f64 },
    /// The `color` of `light_filter` isn't three finite numbers, and is
    /// ignored: it reads as white.
    FilterColorIgnored {
        material: String,
        written: FoundValue,
    },
    /// The `color` of `light_filter` has a negative component, which reads
    /// as 0.
    FilterColorNegative {
        material: String,
        written: [f64; 3],
        /// The colour as read, scaled so that its brightest component is 1.
        read: [f32; 3],
    },
}

impl fmt::Display for MaterialReading {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmissionIgnored { material, written } => write!(
                f,
                "Material {material:?}: its `emission` is `{written}`, which isn't a \
                 number, so it is ignored"
            ),
            Self::EmissionClamped {
                material,
                written,
                read,
            } => write!(
                f,
                "Material {material:?}: its `emission` of {written} is outside 0 to 15, \
                 so it reads as {read}"
            ),
            Self::LightColorIgnored { material, written } => write!(
                f,
                "Material {material:?}: its `light_color` is `{written}`, which isn't \
                 three finite numbers, so it is ignored"
            ),
            Self::LightColorNegative {
                material, written, ..
            } => write!(
                f,
                "Material {material:?}: its `light_color` {written:?} has a negative \
                 component, which reads as 0"
            ),
            Self::TextureIgnored { material, written } => write!(
                f,
                "Material {material:?}: its `texture` is `{written}`, which isn't a JSON \
                 object, so it is ignored and every face draws untextured"
            ),
            Self::TextureFaceIgnored {
                material,
                field,
                written,
            } => write!(
                f,
                "Material {material:?}: its `{field}` is `{written}`, which isn't a \
                 string, so it is ignored and the faces it covers draw untextured"
            ),
            Self::BaseColorIgnored { material, written } => write!(
                f,
                "Material {material:?}: its `base_color` is `{written}`, which isn't three \
                 or four finite numbers, so it is ignored and reads as white"
            ),
            Self::BaseColorClamped {
                material,
                written,
                read,
            } => write!(
                f,
                "Material {material:?}: its `base_color` `{written}` has a component \
                 outside 0 to 1, so it reads as {read:?}"
            ),
            Self::TranslucencyIgnored { material, written } => write!(
                f,
                "Material {material:?}: its `translucency` is `{written}`, which isn't a \
                 JSON object, so it is ignored and the material reads as opaque"
            ),
            Self::DrawUnknown { material, written } => {
                write!(f, "Material {material:?}: its `translucency.draw` ")?;
                match written {
                    None => f.write_str("is missing")?,
                    Some(written) => write!(
                        f,
                        "is `{written}`, which isn't \"cutout\", \"blended\" or \
                         \"multiplied\""
                    )?,
                }
                f.write_str(
                    ", so all of its `translucency` is ignored and it reads as opaque",
                )
            }
            Self::TranslucencyFlagIgnored {
                material,
                field,
                written,
                read,
            } => write!(
                f,
                "Material {material:?}: its `{field}` is `{written}`, which isn't true or \
                 false, so it is ignored and reads as its `draw`'s default, {read}"
            ),
            Self::LightFilterIgnored { material, written } => write!(
                f,
                "Material {material:?}: its `translucency.light_filter` is `{written}`, \
                 which isn't a JSON object, so it is ignored and the filter is clear"
            ),
            Self::DimIgnored { material, written } => write!(
                f,
                "Material {material:?}: its `translucency.light_filter.dim` is \
                 `{written}`, which isn't a number, so it is ignored and reads as 0"
            ),
            Self::DimNegative { material, written } => write!(
                f,
                "Material {material:?}: its `translucency.light_filter.dim` of {written} \
                 is negative, so it reads as 0"
            ),
            Self::FilterColorIgnored { material, written } => write!(
                f,
                "Material {material:?}: its `translucency.light_filter.color` is \
                 `{written}`, which isn't three finite numbers, so it is ignored and \
                 reads as white"
            ),
            Self::FilterColorNegative {
                material, written, ..
            } => write!(
                f,
                "Material {material:?}: its `translucency.light_filter.color` \
                 {written:?} has a negative component, which reads as 0"
            ),
        }
    }
}

impl MaterialEntry {
    /// A new material entry of the material ID `id`, named `name`, with no
    /// properties and no other fields.
    pub fn new(id: u32, name: impl Into<String>) -> Self {
        Self {
            id,
            name: name.into(),
            emission: None,
            light_color: None,
            texture: None,
            base_color: None,
            translucency: None,
            other: Map::new(),
        }
    }

    /// Returns the material ID.
    pub fn id(&self) -> u32 {
        self.id
    }

    /// Returns the name of the material.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the suggested light level as read: clamped to 0 to 15, or
    /// `None` when the entry suggests none or suggests something that isn't
    /// a number.
    pub fn emission(&self) -> Option<f32> {
        self.read_emission().0
    }

    /// Returns the `emission` as written.
    pub fn emission_as_written(&self) -> Option<&Value> {
        self.emission.as_ref()
    }

    /// Returns the suggested light colour in linear RGB as read: with a
    /// negative component read as 0, and scaled so that its brightest
    /// component is 1. `None` means white, as when the entry suggests none,
    /// or suggests something that isn't three finite numbers.
    pub fn light_color(&self) -> Option<[f32; 3]> {
        self.read_light_color().0
    }

    /// Returns the `light_color` as written.
    pub fn light_color_as_written(&self) -> Option<&Value> {
        self.light_color.as_ref()
    }

    /// Returns the images of the faces of the material as read. Each face class
    /// takes its own name, or the name in `all` where it has none, and faces
    /// that draw untextured take `None`. A field that isn't a string is
    /// ignored, and so is a `texture` that isn't an object.
    pub fn texture(&self) -> FaceImageNames {
        looks::read_texture(&self.name, self.texture.as_ref()).0
    }

    /// Returns the `texture` as written: the images of the faces of the
    /// material, by face class, with every key it holds.
    pub fn texture_as_written(&self) -> Option<&Value> {
        self.texture.as_ref()
    }

    /// Returns the colour that multiplies the texture of the material as read,
    /// in linear RGBA: each component clamped to 0 to 1, an alpha of 1 where
    /// none is written, and white where the entry suggests none, or suggests
    /// something that isn't three or four finite numbers. A reader ignores the
    /// alpha of an opaque material.
    pub fn base_color(&self) -> [f32; 4] {
        looks::read_base_color(&self.name, self.base_color.as_ref()).0
    }

    /// Returns the `base_color` as written: the colour that multiplies the
    /// texture of the material.
    pub fn base_color_as_written(&self) -> Option<&Value> {
        self.base_color.as_ref()
    }

    /// Returns the `translucency` as written: how the voxels of the material
    /// let light and sight through, with every key it holds, including those
    /// of its `light_filter`.
    pub fn translucency_as_written(&self) -> Option<&Value> {
        self.translucency.as_ref()
    }

    /// Returns how the voxels of the material let light and sight through as
    /// read, with every field set, from the entry or from the defaults of
    /// its `draw`. `None` means opaque: the entry suggests no translucency,
    /// or one that isn't an object, or one whose `draw` is missing or
    /// unknown.
    pub fn translucency(&self) -> Option<Translucency> {
        looks::read_translucency(&self.name, self.translucency.as_ref()).0
    }

    /// Returns the `light_filter` of `translucency` as written, with every
    /// key it holds.
    pub fn light_filter_as_written(&self) -> Option<&Value> {
        self.translucency.as_ref()?.get("light_filter")
    }

    /// Returns the light filter as read: the filter of the
    /// [`translucency`](Self::translucency) as read, or `None` when the
    /// material reads as opaque, which filters no light through.
    pub fn light_filter(&self) -> Option<LightFilter> {
        self.translucency()
            .map(|translucency| translucency.light_filter)
    }

    /// Returns where what a reader makes of the properties of the entry differs
    /// from what the entry says, other than scaling a colour or taking a
    /// default for a field the entry leaves out. Each is a warning, in the
    /// order of the fields: `emission`, `light_color`, `texture`, `base_color`
    /// and `translucency`.
    pub fn readings(&self) -> Vec<MaterialReading> {
        let name = &self.name;
        let mut readings: Vec<_> = [self.read_emission().1, self.read_light_color().1]
            .into_iter()
            .flatten()
            .collect();
        readings.extend(looks::read_texture(name, self.texture.as_ref()).1);
        readings.extend(looks::read_base_color(name, self.base_color.as_ref()).1);
        readings.extend(looks::read_translucency(name, self.translucency.as_ref()).1);
        readings
    }

    other_fields!(other);

    /// Returns the namespaced field `key` of the entry, read as a `T`, or
    /// `None` when the entry has no such field.
    #[cfg(feature = "serde")]
    pub fn field<T: serde::de::DeserializeOwned>(
        &self,
        key: &str,
    ) -> Option<Result<T, serde_json::Error>> {
        let value = self
            .other
            .get(key)
            .filter(|_| super::edit::is_namespaced(key))?;
        Some(T::deserialize(value))
    }

    /// Sets the suggested light level, or removes it with `None`. A level
    /// outside 0 to 15 is kept as written, and reads clamped. A number that
    /// isn't finite is refused, since JSON can't hold it.
    pub fn set_emission(&mut self, emission: Option<f64>) -> Result<(), EditRefusal> {
        self.emission = match emission {
            None => None,
            Some(level) => Some(finite(level, "emission")?),
        };
        Ok(())
    }

    /// Sets the suggested light colour, or removes it with `None`. A
    /// negative component is kept as written, and reads as 0. A component
    /// that isn't finite is refused, since JSON can't hold it.
    pub fn set_light_color(
        &mut self,
        color: Option<[f64; 3]>,
    ) -> Result<(), EditRefusal> {
        self.light_color = match color {
            None => None,
            Some(color) => Some(Value::Array(
                color
                    .into_iter()
                    .map(|component| finite(component, "light_color"))
                    .collect::<Result<_, _>>()?,
            )),
        };
        Ok(())
    }

    /// Returns the entry as JSON, as the table holds it.
    pub fn to_json(&self) -> Map<String, Value> {
        let mut entry = self.other.clone();
        entry.insert("id".into(), self.id.into());
        entry.insert("name".into(), self.name.clone().into());
        if let Some(emission) = &self.emission {
            entry.insert("emission".into(), emission.clone());
        }
        let properties = [
            ("light_color", &self.light_color),
            ("texture", &self.texture),
            ("base_color", &self.base_color),
            ("translucency", &self.translucency),
        ];
        for (key, value) in properties {
            if let Some(value) = value {
                entry.insert(key.into(), value.clone());
            }
        }
        entry
    }

    /// Reads the `emission`, clamping it to 0 to 15.
    fn read_emission(&self) -> (Option<f32>, Option<MaterialReading>) {
        let Some(value) = &self.emission else {
            return (None, None);
        };
        let material = self.name.clone();
        let Some(level) = value.as_f64() else {
            let written = FoundValue::new(value);
            return (
                None,
                Some(MaterialReading::EmissionIgnored { material, written }),
            );
        };
        let clamped = level.clamp(0.0, BRIGHTEST);
        let read = clamped as f32;
        let reading = (clamped != level).then_some(MaterialReading::EmissionClamped {
            material,
            written: level,
            read,
        });
        (Some(read), reading)
    }

    /// Reads the `light_color`, reading a negative component as 0, and
    /// scaling the colour so that its brightest component is 1.
    fn read_light_color(&self) -> (Option<[f32; 3]>, Option<MaterialReading>) {
        let Some(value) = &self.light_color else {
            return (None, None);
        };
        let material = self.name.clone();
        let Some(written) = looks::three_finite_numbers(value) else {
            let written = FoundValue::new(value);
            return (
                None,
                Some(MaterialReading::LightColorIgnored { material, written }),
            );
        };
        let read = looks::scaled(written);
        let reading = written.iter().any(|&c| c < 0.0).then_some(
            MaterialReading::LightColorNegative {
                material,
                written,
                read,
            },
        );
        (Some(read), reading)
    }
}

/// Returns `number` as a JSON number, or refuses it as the `field` when it
/// isn't finite.
fn finite(number: f64, field: &'static str) -> Result<Value, EditRefusal> {
    serde_json::Number::from_f64(number)
        .map(Value::Number)
        .ok_or(EditRefusal::NotFinite(field))
}

/// A material table, as read.
///
/// Besides its entries, a table lists its retired material IDs in
/// `retired`, so that no editor gives one to another material. A reader
/// ignores the list, so the table holds it as written, and only an editor
/// reads it, through [`retired`](Self::retired) and
/// [`retired_problems`](Self::retired_problems).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MaterialTable {
    entries: Vec<MaterialEntry>,
    retired: Option<Value>,
    other: Map<String, Value>,
}

/// Reads a material table: see [`MaterialTable::parse`].
pub fn parse(bytes: &[u8]) -> Result<MaterialTable, Vec<RefusalReason>> {
    MaterialTable::parse(bytes)
}

impl MaterialTable {
    /// Reads a material table.
    ///
    /// The table is malformed when the `id` or the `name` of an entry is
    /// missing or of the wrong type, or when two entries share a material ID
    /// or a name. A malformed table gives a reason for each problem it has.
    pub fn parse(bytes: &[u8]) -> Result<Self, Vec<RefusalReason>> {
        let malformed = RefusalReason::MalformedMaterialTable;
        let value: Value = serde_json::from_slice(bytes).map_err(|error| {
            vec![malformed(MaterialTableProblem::NotJson(error.into()))]
        })?;
        let (entries, top) = match (value.get("materials"), value.as_object()) {
            (Some(Value::Array(entries)), Some(top)) => (entries, top),
            _ => {
                let field =
                    BadField::new("materials", Expected::Array, value.get("materials"));
                return Err(vec![malformed(MaterialTableProblem::Field(field))]);
            }
        };

        let mut problems = Vec::new();
        let mut ids = HashSet::new();
        let mut names = HashSet::new();
        let mut table = Self {
            entries: Vec::with_capacity(entries.len()),
            retired: top.get("retired").cloned(),
            other: others(top, &["materials", "retired"]),
        };
        for (place, entry) in entries.iter().enumerate() {
            let Some(record) = entry.as_object() else {
                problems.push(MaterialTableProblem::Entry {
                    material: MaterialName::Place(place),
                    problem: MaterialEntryProblem::NotObject,
                });
                continue;
            };
            let name = string(record, "name");
            let material = match &name {
                Ok(name) => MaterialName::Name(name.clone()),
                Err(_) => MaterialName::Place(place),
            };
            let id = read(record, "id", Expected::MaterialId, |id| {
                u32::try_from(id.as_u64()?).ok()
            });
            let (Ok(id), Ok(name)) = (&id, &name) else {
                for field in [id.err(), name.err()].into_iter().flatten() {
                    problems.push(MaterialTableProblem::Entry {
                        material: material.clone(),
                        problem: MaterialEntryProblem::Field(field),
                    });
                }
                continue;
            };
            let (id, name) = (*id, name.clone());
            if !ids.insert(id) {
                problems.push(MaterialTableProblem::IdTwice(id));
            }
            if !names.insert(name.clone()) {
                problems.push(MaterialTableProblem::NameTwice(name.clone()));
            }
            table.entries.push(MaterialEntry {
                id,
                name,
                emission: record.get("emission").cloned(),
                light_color: record.get("light_color").cloned(),
                texture: record.get("texture").cloned(),
                base_color: record.get("base_color").cloned(),
                translucency: record.get("translucency").cloned(),
                other: others(record, &ENTRY_FIELDS),
            });
        }
        if problems.is_empty() {
            Ok(table)
        } else {
            Err(problems.into_iter().map(malformed).collect())
        }
    }

    /// Returns the entries, in the order of the table.
    pub fn entries(&self) -> &[MaterialEntry] {
        &self.entries
    }

    /// Returns the entries, in the order of the table.
    pub fn into_entries(self) -> Vec<MaterialEntry> {
        self.entries
    }

    /// Returns the entry of the material ID `id`.
    pub fn entry(&self, id: u32) -> Option<&MaterialEntry> {
        self.entries.iter().find(|entry| entry.id == id)
    }

    /// Returns the entry of the material ID `id`, to edit its properties and
    /// fields. Its ID and name change through the table, which keeps them
    /// unique.
    pub fn entry_mut(&mut self, id: u32) -> Option<&mut MaterialEntry> {
        self.entries.iter_mut().find(|entry| entry.id == id)
    }

    /// Returns, for every entry, where what a reader makes of its
    /// properties differs from what it says.
    pub fn readings(&self) -> Vec<MaterialReading> {
        self.entries
            .iter()
            .flat_map(MaterialEntry::readings)
            .collect()
    }

    other_fields!(other);

    /// Returns the retired material IDs the table lists, as an editor reads
    /// them: each entry it can read, and each it can't, kept as written. A
    /// `retired` that isn't an array lists nothing.
    ///
    /// A reader never calls this, since it ignores the list.
    pub fn retired(&self) -> RetiredMaterials {
        RetiredMaterials::read(self.retired.as_ref()).0
    }

    /// Returns what an editor reports of the `retired` of the table: a
    /// material ID that is both live and retired, an entry it can't read, and
    /// a `retired` that isn't an array. None of them refuses the file. A
    /// reader never calls this, so a game reads nothing of them.
    pub fn retired_problems(&self) -> Vec<RetiredProblem> {
        let (retired, mut problems) = RetiredMaterials::read(self.retired.as_ref());
        let mut reported = HashSet::new();
        for entry in &retired.entries {
            if self.entry(entry.id).is_some() && reported.insert(entry.id) {
                problems.push(RetiredProblem::LiveAndRetired(entry.id));
            }
        }
        problems
    }

    /// Sets the retired material IDs the table lists. An empty list leaves
    /// `retired` out of the table.
    pub fn set_retired(&mut self, retired: RetiredMaterials) {
        self.retired = (!retired.is_empty()).then(|| retired.to_json());
    }

    /// Adds `entry` after the others. It is refused when another entry has
    /// its material ID or its name.
    pub fn insert(&mut self, entry: MaterialEntry) -> Result<(), EditRefusal> {
        if self.entry(entry.id).is_some() {
            return Err(EditRefusal::MaterialIdTaken(entry.id));
        }
        self.check_name_free(&entry.name)?;
        self.entries.push(entry);
        Ok(())
    }

    /// Removes the entry of the material ID `id`, returning it.
    pub fn remove(&mut self, id: u32) -> Option<MaterialEntry> {
        let place = self.entries.iter().position(|entry| entry.id == id)?;
        Some(self.entries.remove(place))
    }

    /// Renames the material ID `id` to `name`, returning its old name. It is
    /// refused when the table has no such material, or when another material
    /// has the name.
    pub fn rename(
        &mut self,
        id: u32,
        name: impl Into<String>,
    ) -> Result<String, EditRefusal> {
        let name = name.into();
        let place = self
            .entries
            .iter()
            .position(|entry| entry.id == id)
            .ok_or(EditRefusal::NoMaterial(id))?;
        if self.entries[place].name != name {
            self.check_name_free(&name)?;
        }
        Ok(std::mem::replace(&mut self.entries[place].name, name))
    }

    /// Returns the table as JSON, as its part holds it.
    pub fn to_json(&self) -> Map<String, Value> {
        let mut table = self.other.clone();
        let entries = self
            .entries
            .iter()
            .map(|entry| Value::Object(entry.to_json()))
            .collect();
        table.insert("materials".into(), Value::Array(entries));
        match &self.retired {
            Some(Value::Array(retired)) if retired.is_empty() => {}
            Some(retired) => {
                table.insert("retired".into(), retired.clone());
            }
            None => {}
        }
        table
    }

    /// Returns the bytes of the part of the table before compression, as
    /// [`encode::json_part`] writes them.
    pub fn to_bytes(&self) -> Vec<u8> {
        encode::json_part(&self.to_json())
    }

    fn check_name_free(&self, name: &str) -> Result<(), EditRefusal> {
        match self.entries.iter().any(|entry| entry.name == name) {
            true => Err(EditRefusal::MaterialNameTaken(name.to_owned())),
            false => Ok(()),
        }
    }
}

/// A retired material ID, as an entry of the `retired` of a material table
/// lists it.
#[derive(Clone, Debug, PartialEq)]
pub struct RetiredMaterial {
    id: u32,
    name: Option<String>,
    other: Map<String, Value>,
}

impl RetiredMaterial {
    /// A new entry retiring the material ID `id`, with the name its material
    /// had when it was removed, if any.
    pub fn new(id: u32, name: Option<String>) -> Self {
        Self {
            id,
            name,
            other: Map::new(),
        }
    }

    /// Returns the retired material ID.
    pub fn id(&self) -> u32 {
        self.id
    }

    /// Returns the name the material had when it was removed, which needn't
    /// be unique and is never bound.
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    other_fields!(other);

    /// Returns the entry as JSON, as `retired` holds it.
    pub fn to_json(&self) -> Map<String, Value> {
        let mut entry = self.other.clone();
        entry.insert("id".into(), self.id.into());
        if let Some(name) = &self.name {
            entry.insert("name".into(), name.clone().into());
        }
        entry
    }

    /// Reads an entry of `retired`.
    fn read(entry: &Value) -> Result<Self, RetiredEntryProblem> {
        let record = entry.as_object().ok_or(RetiredEntryProblem::NotObject)?;
        let id = read(record, "id", Expected::MaterialId, |id| {
            u32::try_from(id.as_u64()?).ok()
        })
        .map_err(RetiredEntryProblem::Field)?;
        let name = match record.get("name") {
            None => None,
            Some(_) => Some(string(record, "name").map_err(RetiredEntryProblem::Field)?),
        };
        Ok(Self {
            id,
            name,
            other: others(record, &["id", "name"]),
        })
    }
}

/// The retired material IDs a material table lists, as an editor reads
/// them. Their order means nothing, and an ID listed twice does no harm.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RetiredMaterials {
    entries: Vec<RetiredMaterial>,
    kept: Vec<KeptRetiredMaterial>,
}

/// An entry of the `retired` of a material table that an editor can't read,
/// kept as written.
#[derive(Clone, Debug, PartialEq)]
pub struct KeptRetiredMaterial {
    value: Value,
    problem: RetiredEntryProblem,
}

impl KeptRetiredMaterial {
    /// Returns the entry as written.
    pub fn value(&self) -> &Value {
        &self.value
    }

    /// Returns what is wrong with the entry.
    pub fn problem(&self) -> &RetiredEntryProblem {
        &self.problem
    }
}

impl RetiredMaterials {
    /// Returns the entries an editor can read.
    pub fn entries(&self) -> &[RetiredMaterial] {
        &self.entries
    }

    /// Returns the entries an editor can't read, which it keeps as written.
    pub fn kept(&self) -> &[KeptRetiredMaterial] {
        &self.kept
    }

    /// Returns whether an entry an editor can read retires the material ID
    /// `id`.
    pub fn contains(&self, id: u32) -> bool {
        self.entries.iter().any(|entry| entry.id == id)
    }

    /// Returns whether the list has no entries, read or kept.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty() && self.kept.is_empty()
    }

    /// Adds `entry` to the list.
    pub fn push(&mut self, entry: RetiredMaterial) {
        self.entries.push(entry);
    }

    /// Removes every entry an editor can read that retires the material ID
    /// `id`, as when its material comes back, returning them.
    pub fn remove(&mut self, id: u32) -> Vec<RetiredMaterial> {
        let (removed, entries) = std::mem::take(&mut self.entries)
            .into_iter()
            .partition(|entry| entry.id == id);
        self.entries = entries;
        removed
    }

    /// Returns the list as JSON, as `retired` holds it: the entries an
    /// editor can read, then those it kept.
    pub fn to_json(&self) -> Value {
        let read = self.entries.iter().map(|entry| entry.to_json().into());
        let kept = self.kept.iter().map(|kept| kept.value.clone());
        Value::Array(read.chain(kept).collect())
    }

    /// Reads `retired`, as written, into the list and the problems with it,
    /// other than an ID that is also live.
    fn read(retired: Option<&Value>) -> (Self, Vec<RetiredProblem>) {
        let mut list = Self::default();
        let mut problems = Vec::new();
        let entries = match retired {
            None => return (list, problems),
            Some(Value::Array(entries)) => entries,
            Some(other) => {
                problems.push(RetiredProblem::NotArray(FoundValue::new(other)));
                return (list, problems);
            }
        };
        for (place, entry) in entries.iter().enumerate() {
            match RetiredMaterial::read(entry) {
                Ok(entry) => list.entries.push(entry),
                Err(problem) => {
                    problems.push(RetiredProblem::Entry {
                        place,
                        problem: problem.clone(),
                    });
                    list.kept.push(KeptRetiredMaterial {
                        value: entry.clone(),
                        problem,
                    });
                }
            }
        }
        (list, problems)
    }
}

/// What an editor reports of the `retired` of a material table. None of these
/// refuses the file, and a reader never looks for them.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RetiredProblem {
    /// This material ID is both live and retired. It is live, and an editor
    /// drops it from `retired`.
    LiveAndRetired(u32),
    /// An entry of `retired` that an editor can't read, and keeps as
    /// written.
    Entry {
        /// The place of the entry in `retired`, from 0.
        place: usize,
        /// What is wrong with it.
        problem: RetiredEntryProblem,
    },
    /// `retired` isn't an array, so the material IDs it retired are lost,
    /// and an editor replaces it.
    NotArray(FoundValue),
}

impl fmt::Display for RetiredProblem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LiveAndRetired(id) => write!(
                f,
                "The material table lists material ID {id} as both live and retired, \
                 so it is live"
            ),
            Self::Entry { place, problem } => {
                write!(f, "Retired material number {}: {problem}", number(*place))
            }
            Self::NotArray(found) => write!(
                f,
                "The material table: its `retired` is `{found}`, which isn't an array, \
                 so the material IDs it retired are lost"
            ),
        }
    }
}

/// What is wrong with an entry of the `retired` of a material table.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RetiredEntryProblem {
    /// The entry isn't a JSON object.
    NotObject,
    /// The `id` of the entry is missing or holds the wrong thing, or its
    /// `name` isn't a string.
    Field(BadField),
}

impl fmt::Display for RetiredEntryProblem {
    /// Says what is wrong as a clause, which goes after the name of the entry.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotObject => f.write_str("it isn't a JSON object"),
            Self::Field(field) => field.fmt(f),
        }
    }
}

/// What is wrong with a material table, making it malformed.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MaterialTableProblem {
    /// The table isn't JSON.
    NotJson(JsonError),
    /// `materials` is missing, or isn't an array.
    Field(BadField),
    /// An entry of `materials` is malformed.
    Entry {
        /// The entry.
        material: MaterialName,
        /// What is wrong with it.
        problem: MaterialEntryProblem,
    },
    /// The table lists this material ID twice.
    IdTwice(u32),
    /// The table lists this material name twice.
    NameTwice(String),
}

impl fmt::Display for MaterialTableProblem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotJson(error) => write!(f, "The material table {error}"),
            Self::Field(field) => write!(f, "The material table: {field}"),
            Self::Entry { material, problem } => {
                capitalized(f, format_args!("{material}: {problem}"))
            }
            Self::IdTwice(id) => {
                write!(f, "The material table lists material ID {id} twice")
            }
            Self::NameTwice(name) => {
                write!(
                    f,
                    "The material table lists the material name {name:?} twice"
                )
            }
        }
    }
}

/// An entry of a material table, as a problem names it: by its name when
/// it has one, and otherwise by its place in `materials`, from 0.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum MaterialName {
    /// The entry whose `name` this is.
    Name(String),
    /// The entry at this place in `materials`, from 0, which has no `name`
    /// a reader can read.
    Place(usize),
}

impl fmt::Display for MaterialName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Name(name) => write!(f, "material {name:?}"),
            Self::Place(place) => write!(f, "material number {}", number(*place)),
        }
    }
}

/// What is wrong with an entry of a material table.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MaterialEntryProblem {
    /// The entry isn't a JSON object.
    NotObject,
    /// The `id` or the `name` of the entry is missing, or holds the wrong
    /// thing.
    Field(BadField),
}

impl fmt::Display for MaterialEntryProblem {
    /// Says what is wrong as a clause, which goes after the name of the entry.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotObject => f.write_str("it isn't a JSON object"),
            Self::Field(field) => field.fmt(f),
        }
    }
}
