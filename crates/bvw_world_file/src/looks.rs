//! What a reader makes of a material look
//!
//! This module reads the fields of the material look of a material entry,
//! its `texture`, `base_color` and `translucency`, by the rules of the
//! [`bvw:materials` page](https://github.com/splashdust/bevy_voxel_world/blob/main/docs/world-file-format/kinds/bvw-materials.md).
//! These fields are suggestions. The entry keeps each as written, and its
//! getters give the readings this module defines beside them. A value a
//! reader can't read takes its default, and only its own leaf with it. A
//! value out of range is clamped. Each of these comes with a
//! [`MaterialReading`] naming the material, the field and what is written.
//! Nothing here refuses a file.

use serde_json::{Map, Value};

use crate::field::FoundValue;
use crate::materials::MaterialReading;

/// The colour `base_color` reads as when it is absent, or can't be read:
/// opaque white.
pub const WHITE: [f32; 4] = [1.0; 4];

/// The images of the faces of a material, by face class, as a reader
/// resolves `texture`. Each class takes its own image, or the image in `all`
/// if it has no field of its own. `None` means the faces draw untextured.
///
/// The names are as written, unchecked against the `bvw:images` section of
/// the file. A name the section lacks, or an image a texture can't use,
/// leaves its faces untextured too, and the caller warns of it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct FaceImageNames {
    /// The faces facing up, along +y.
    pub top: Option<String>,
    /// The four faces facing along x and z.
    pub sides: Option<String>,
    /// The faces facing down, along −y.
    pub bottom: Option<String>,
}

/// How the faces of a translucent material draw, as the `draw` of
/// `translucency` names it. Its values are fixed for good.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Draw {
    /// `cutout`: each texel covers the face or leaves a hole in it.
    Cutout,
    /// `blended`: each texel lets part of what's behind it show through.
    Blended,
    /// `multiplied`: each texel multiplies what's behind it.
    Multiplied,
}

impl Draw {
    /// Returns the way of drawing that `draw` names, if the format
    /// defines it.
    pub fn named(name: &str) -> Option<Self> {
        match name {
            "cutout" => Some(Self::Cutout),
            "blended" => Some(Self::Blended),
            "multiplied" => Some(Self::Multiplied),
            _ => None,
        }
    }

    /// Returns the name `draw` gives this way of drawing.
    pub fn name(self) -> &'static str {
        match self {
            Self::Cutout => "cutout",
            Self::Blended => "blended",
            Self::Multiplied => "multiplied",
        }
    }
}

/// What light loses passing through the voxels of a translucent material, as
/// a reader reads `light_filter`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightFilter {
    /// The light levels every colour component drops by for each voxel
    /// light crosses, 0 or more.
    pub dim: f32,
    /// The colour of the filter in linear RGB, scaled so that its brightest
    /// component is 1, or black, which blocks all light.
    pub color: [f32; 3],
}

impl LightFilter {
    /// The filter that passes all light: no dimming, and white.
    pub const CLEAR: Self = Self {
        dim: 0.0,
        color: [1.0; 3],
    };
}

/// How a translucent material draws, as a reader reads `translucency`:
/// every field set, from the entry, or by `draw` from the defaults on the
/// page.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Translucency {
    /// How its faces draw.
    pub draw: Draw,
    /// Whether the faces where two voxels of the material meet show.
    pub inner_faces: bool,
    /// Whether a face beside air or `Unset` has a second face looking back
    /// into the voxel.
    pub back_faces: bool,
    /// Whether its voxels cast ambient occlusion on the faces around them.
    pub casts_ao: bool,
    /// Whether its faces take ambient occlusion from the voxels beside them.
    pub takes_ao: bool,
    /// What light loses passing through its voxels.
    pub light_filter: LightFilter,
}

impl Translucency {
    /// Returns how a material of `draw` draws where its entry sets nothing
    /// but `draw`: the table of defaults on the page, which is fixed for good.
    pub fn defaults(draw: Draw) -> Self {
        let (inner_faces, back_faces, casts_ao) = match draw {
            Draw::Cutout => (true, false, true),
            Draw::Blended => (false, true, false),
            Draw::Multiplied => (false, false, false),
        };
        Self {
            draw,
            inner_faces,
            back_faces,
            casts_ao,
            takes_ao: true,
            light_filter: LightFilter::CLEAR,
        }
    }
}

/// The fields of `texture` that name an image, as a reader reads them.
const FACE_FIELDS: [(&str, &str); 4] = [
    ("all", "texture.all"),
    ("top", "texture.top"),
    ("sides", "texture.sides"),
    ("bottom", "texture.bottom"),
];

/// Reads `texture`, resolving each face class through `all`.
pub(crate) fn read_texture(
    material: &str,
    texture: Option<&Value>,
) -> (FaceImageNames, Vec<MaterialReading>) {
    let mut readings = Vec::new();
    let Some(texture) = texture else {
        return (FaceImageNames::default(), readings);
    };
    let Some(texture) = texture.as_object() else {
        readings.push(MaterialReading::TextureIgnored {
            material: material.to_owned(),
            written: FoundValue::new(texture),
        });
        return (FaceImageNames::default(), readings);
    };
    // Each field: absent, ignored, or a name.
    let [all, top, sides, bottom] = FACE_FIELDS.map(|(key, field)| {
        let value = texture.get(key)?;
        let name = value.as_str().map(str::to_owned);
        if name.is_none() {
            readings.push(MaterialReading::TextureFaceIgnored {
                material: material.to_owned(),
                field,
                written: FoundValue::new(value),
            });
        }
        Some(name)
    });
    let resolve =
        |own: Option<Option<String>>| own.unwrap_or_else(|| all.clone().flatten());
    let names = FaceImageNames {
        top: resolve(top),
        sides: resolve(sides),
        bottom: resolve(bottom),
    };
    (names, readings)
}

/// Reads `base_color`, clamping each component to 0 to 1.
pub(crate) fn read_base_color(
    material: &str,
    base_color: Option<&Value>,
) -> ([f32; 4], Option<MaterialReading>) {
    let Some(value) = base_color else {
        return (WHITE, None);
    };
    let Some(written) = finite_numbers(value).filter(|c| matches!(c.len(), 3 | 4)) else {
        let reading = MaterialReading::BaseColorIgnored {
            material: material.to_owned(),
            written: FoundValue::new(value),
        };
        return (WHITE, Some(reading));
    };
    let mut read = WHITE;
    for (read, written) in read.iter_mut().zip(&written) {
        *read = written.clamp(0.0, 1.0) as f32;
    }
    let clamped = written.iter().any(|c| !(0.0..=1.0).contains(c));
    let reading = clamped.then(|| MaterialReading::BaseColorClamped {
        material: material.to_owned(),
        written: FoundValue::new(value),
        read,
    });
    (read, reading)
}

/// Reads `translucency`, setting every field, from the entry or from the
/// defaults of its `draw`. `None` means the material is opaque.
pub(crate) fn read_translucency(
    material: &str,
    translucency: Option<&Value>,
) -> (Option<Translucency>, Vec<MaterialReading>) {
    let mut readings = Vec::new();
    let Some(value) = translucency else {
        return (None, readings);
    };
    let Some(object) = value.as_object() else {
        readings.push(MaterialReading::TranslucencyIgnored {
            material: material.to_owned(),
            written: FoundValue::new(value),
        });
        return (None, readings);
    };
    let draw = object.get("draw");
    let Some(draw) = draw.and_then(Value::as_str).and_then(Draw::named) else {
        readings.push(MaterialReading::DrawUnknown {
            material: material.to_owned(),
            written: draw.map(FoundValue::new),
        });
        return (None, readings);
    };
    let mut read = Translucency::defaults(draw);
    let flags = [
        (
            "inner_faces",
            "translucency.inner_faces",
            &mut read.inner_faces,
        ),
        (
            "back_faces",
            "translucency.back_faces",
            &mut read.back_faces,
        ),
        ("casts_ao", "translucency.casts_ao", &mut read.casts_ao),
        ("takes_ao", "translucency.takes_ao", &mut read.takes_ao),
    ];
    for (key, field, flag) in flags {
        let Some(value) = object.get(key) else {
            continue;
        };
        match value.as_bool() {
            Some(set) => *flag = set,
            None => readings.push(MaterialReading::TranslucencyFlagIgnored {
                material: material.to_owned(),
                field,
                written: FoundValue::new(value),
                read: *flag,
            }),
        }
    }
    read.light_filter = read_light_filter(material, object, &mut readings);
    (Some(read), readings)
}

/// Reads the `light_filter` of the `translucency` object.
fn read_light_filter(
    material: &str,
    translucency: &Map<String, Value>,
    readings: &mut Vec<MaterialReading>,
) -> LightFilter {
    let mut read = LightFilter::CLEAR;
    let Some(value) = translucency.get("light_filter") else {
        return read;
    };
    let Some(filter) = value.as_object() else {
        readings.push(MaterialReading::LightFilterIgnored {
            material: material.to_owned(),
            written: FoundValue::new(value),
        });
        return read;
    };
    if let Some(value) = filter.get("dim") {
        match value.as_f64() {
            Some(dim) if dim < 0.0 => readings.push(MaterialReading::DimNegative {
                material: material.to_owned(),
                written: dim,
            }),
            Some(dim) => read.dim = dim as f32,
            None => readings.push(MaterialReading::DimIgnored {
                material: material.to_owned(),
                written: FoundValue::new(value),
            }),
        }
    }
    if let Some(value) = filter.get("color") {
        match three_finite_numbers(value) {
            Some(written) => {
                read.color = scaled(written);
                if written.iter().any(|&c| c < 0.0) {
                    readings.push(MaterialReading::FilterColorNegative {
                        material: material.to_owned(),
                        written,
                        read: read.color,
                    });
                }
            }
            None => readings.push(MaterialReading::FilterColorIgnored {
                material: material.to_owned(),
                written: FoundValue::new(value),
            }),
        }
    }
    read
}

/// Returns the finite numbers of the array `value`, or `None` when it isn't
/// an array of finite numbers.
fn finite_numbers(value: &Value) -> Option<Vec<f64>> {
    value
        .as_array()?
        .iter()
        .map(|c| c.as_f64().filter(|c| c.is_finite()))
        .collect()
}

/// Returns the colour `value`, when it is an array of three finite numbers.
pub(crate) fn three_finite_numbers(value: &Value) -> Option<[f64; 3]> {
    finite_numbers(value)?.try_into().ok()
}

/// Reads a colour as `light_color` is read: a negative component as 0, and
/// then scaled so that its brightest component is 1. All 0 stays black.
pub(crate) fn scaled(color: [f64; 3]) -> [f32; 3] {
    let color = color.map(|c| c.max(0.0));
    let brightest = color.iter().copied().fold(0.0, f64::max);
    let scale = if brightest > 0.0 {
        1.0 / brightest
    } else {
        0.0
    };
    color.map(|c| (c * scale) as f32)
}
