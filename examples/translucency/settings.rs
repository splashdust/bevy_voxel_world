//! Every setting the panel offers: the values it tunes, what each does,
//! where to see it, and how its control reads and writes the values.
//!
//! The settings of the Faces tab come in two scopes. The settings of a
//! material apply to the material picked at the top of the tab, and the
//! settings of the world apply to every translucent face.

use bevy::prelude::*;
use bevy_voxel_world::prelude::*;

use crate::scene::{
    Place, AMBER_GLASS, BLUE_GLASS, CLEAR_GLASS, GREEN_GLASS, LANTERN_ROOF, LEAVES,
    PALE_GLASS, RED_GLASS, WATER,
};

/// The materials the panel tunes, each one or more materials of the world.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Glass {
    Leaves,
    Water,
    Clear,
    Stained,
    Lantern,
}

impl Glass {
    pub const ALL: [Glass; 5] = [
        Glass::Leaves,
        Glass::Water,
        Glass::Clear,
        Glass::Stained,
        Glass::Lantern,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Glass::Leaves => "Leaves",
            Glass::Water => "Water",
            Glass::Clear => "Clear glass",
            Glass::Stained => "Stained glass",
            Glass::Lantern => "Lantern roof",
        }
    }

    /// The materials of the world it stands for, each with its light filter
    /// at `strength`.
    ///
    /// Each colour of stained glass takes a filter of its hue, pale at the
    /// default. The tile sets how a pane looks, and the filter sets the light.
    pub fn materials(self, strength: Strength) -> Vec<(u8, LightFilter)> {
        let filter = |filter: LightFilter| match strength {
            Strength::None => LightFilter::default(),
            _ => filter,
        };
        // The weak components of the stained glass, in sRGB.
        let weak = match strength {
            Strength::Pale => 0.7,
            Strength::Deep => 0.25,
            Strength::None | Strength::Medium => 0.5,
        };
        let tinted =
            |r, g, b| filter(LightFilter::dim(0.0).with_color(Color::srgb(r, g, b)));
        let by_strength = |pale, medium, deep| {
            filter(match strength {
                Strength::Pale => pale,
                Strength::Deep => deep,
                Strength::None | Strength::Medium => medium,
            })
        };
        match self {
            Glass::Leaves => vec![(
                LEAVES,
                by_strength(
                    LightFilter::dim(0.5),
                    LightFilter::dim(1.0),
                    LightFilter::dim(2.0),
                ),
            )],
            Glass::Water => vec![(
                WATER,
                by_strength(
                    LightFilter::dim(0.1).with_color(Color::srgb(0.87, 0.94, 1.0)),
                    LightFilter::dim(0.2).with_color(Color::srgb(0.75, 0.88, 1.0)),
                    LightFilter::dim(0.4).with_color(Color::srgb(0.5, 0.76, 1.0)),
                ),
            )],
            Glass::Clear => vec![(
                CLEAR_GLASS,
                by_strength(
                    LightFilter::dim(0.25),
                    LightFilter::dim(0.5),
                    LightFilter::dim(1.0),
                ),
            )],
            Glass::Stained => vec![
                (RED_GLASS, tinted(1.0, weak, weak)),
                (BLUE_GLASS, tinted(weak, weak, 1.0)),
                (GREEN_GLASS, tinted(weak, 1.0, weak)),
                (AMBER_GLASS, tinted(1.0, 0.5 + weak / 2.0, weak)),
                (PALE_GLASS, LightFilter::default()),
            ],
            // Each strength dims, so the roof shuts the sun, apart from none.
            Glass::Lantern => vec![(
                LANTERN_ROOF,
                by_strength(
                    LightFilter::dim(0.5).with_color(Color::srgb(1.0, 0.9, 0.75)),
                    LightFilter::dim(0.5).with_color(Color::srgb(1.0, 0.8, 0.5)),
                    LightFilter::dim(1.0).with_color(Color::srgb(1.0, 0.6, 0.25)),
                ),
            )],
        }
    }

    /// How strongly it filters light at first: clear glass not at all, and
    /// every other material at medium.
    fn default_strength(self) -> Strength {
        match self {
            Glass::Clear => Strength::None,
            _ => Strength::Medium,
        }
    }

    /// How it draws at first.
    fn default_faces(self) -> MaterialFaces {
        match self {
            Glass::Leaves => MaterialFaces::of(Kind::Cutout, false),
            Glass::Water | Glass::Clear => MaterialFaces::of(Kind::Blended, false),
            Glass::Stained | Glass::Lantern => MaterialFaces::of(Kind::Blended, true),
        }
    }

    /// Where its faces show best.
    pub fn place(self) -> Place {
        match self {
            Glass::Leaves | Glass::Water => Place::Tree,
            Glass::Clear => Place::RiverAisle,
            Glass::Stained => Place::Nave,
            Glass::Lantern => Place::Crossing,
        }
    }
}

/// How strongly a material filters the light passing through it, as the
/// Light tab offers it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Strength {
    None,
    Pale,
    Medium,
    Deep,
}

impl Strength {
    pub const ALL: [Strength; 4] = [
        Strength::None,
        Strength::Pale,
        Strength::Medium,
        Strength::Deep,
    ];
}

/// How the faces of a material draw, as the panel shows it: opaque, or one
/// of the kinds of [`Translucency`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Opaque,
    Cutout,
    Blended,
}

/// How the faces of one of the [`Glass`] materials draw.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct MaterialFaces {
    pub kind: Kind,
    /// Whether a blended material draws multiplied.
    pub multiplied: bool,
    pub inner_faces: InnerFaces,
    pub back_faces: BackFaces,
    pub casts_ao: bool,
    pub takes_ao: bool,
}

impl MaterialFaces {
    /// The defaults of `kind`, as the constructors of [`Translucency`] give
    /// them.
    pub fn of(kind: Kind, multiplied: bool) -> Self {
        let cutout = kind == Kind::Cutout;
        let multiplied = multiplied && kind == Kind::Blended;
        Self {
            kind,
            multiplied,
            inner_faces: if cutout {
                InnerFaces::Shown
            } else {
                InnerFaces::Hidden
            },
            back_faces: if kind == Kind::Blended && !multiplied {
                BackFaces::Shown
            } else {
                BackFaces::Hidden
            },
            casts_ao: cutout,
            takes_ao: true,
        }
    }

    /// The translucency of the material, or `None` for an opaque one.
    pub fn translucency(&self, filter: LightFilter) -> Option<Translucency> {
        let translucency = match (self.kind, self.multiplied) {
            (Kind::Opaque, _) => return None,
            (Kind::Cutout, _) => Translucency::cutout(),
            (Kind::Blended, false) => Translucency::blended(),
            (Kind::Blended, true) => Translucency::multiplied(),
        };
        Some(
            translucency
                .with_light_filter(filter)
                .with_inner_faces(self.inner_faces)
                .with_back_faces(self.back_faces)
                .with_casts_ao(self.casts_ao)
                .with_takes_ao(self.takes_ao),
        )
    }
}

/// The settings of the Faces tab.
#[derive(Clone, PartialEq, Debug)]
pub struct Faces {
    /// How each of [`Glass::ALL`] draws, in that order.
    pub materials: [MaterialFaces; 5],
    pub mips: Option<Mips>,
    pub alpha_to_coverage: bool,
    pub blended_order: BlendedOrder,
}

impl Default for Faces {
    fn default() -> Self {
        Self {
            materials: Glass::ALL.map(Glass::default_faces),
            mips: None,
            alpha_to_coverage: false,
            blended_order: BlendedOrder::Sorted,
        }
    }
}

impl Faces {
    pub fn of(&self, glass: Glass) -> &MaterialFaces {
        &self.materials[glass_index(glass)]
    }

    /// The translucent materials of the world, each with the light filter
    /// `light` gives it.
    pub fn translucent_materials(&self, light: &Light) -> Vec<(u8, Translucency)> {
        Glass::ALL
            .into_iter()
            .flat_map(|glass| {
                let faces = *self.of(glass);
                glass
                    .materials(light.filter_of(glass))
                    .into_iter()
                    .filter_map(move |(material, filter)| {
                        faces
                            .translucency(filter)
                            .map(|translucency| (material, translucency))
                    })
            })
            .collect()
    }

    /// The look of the translucent faces, with the shadows `light` asks
    /// for.
    pub fn translucent_look(&self, light: &Light) -> TranslucentLook {
        TranslucentLook {
            mips: self.mips,
            alpha_to_coverage: self.alpha_to_coverage,
            blended_order: self.blended_order,
            blended_shadows: light.blended_shadows,
        }
    }
}

/// The settings of the Light tab.
#[derive(Clone, PartialEq, Debug)]
pub struct Light {
    /// How strongly each of [`Glass::ALL`] filters light, in that order.
    pub filters: [Strength; 5],
    pub blended_shadows: bool,
    pub tinted_reflections: bool,
    /// Whether it is night: the sun and the sky dim, and the hanging lamps
    /// light up.
    pub night: bool,
}

impl Default for Light {
    fn default() -> Self {
        Self {
            filters: Glass::ALL.map(Glass::default_strength),
            blended_shadows: false,
            tinted_reflections: true,
            night: false,
        }
    }
}

impl Light {
    pub fn filter_of(&self, glass: Glass) -> Strength {
        self.filters[glass_index(glass)]
    }
}

fn glass_index(glass: Glass) -> usize {
    Glass::ALL.iter().position(|of| *of == glass).unwrap_or(0)
}

/// Every value the panel tunes. Each tab keeps its values in a field of its
/// own.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Settings {
    pub faces: Faces,
    pub light: Light,
}

impl Settings {
    pub fn translucent_materials(&self) -> Vec<(u8, Translucency)> {
        self.faces.translucent_materials(&self.light)
    }

    pub fn translucent_look(&self) -> TranslucentLook {
        self.faces.translucent_look(&self.light)
    }
}

/// The tabs of the panel, each a group of settings about one thing.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Tab {
    #[default]
    Faces,
    Light,
}

impl Tab {
    /// The tabs the panel shows. Only a world with light propagation has
    /// light to tune.
    #[cfg(feature = "light_propagation")]
    pub const ALL: [Tab; 2] = [Tab::Faces, Tab::Light];
    #[cfg(not(feature = "light_propagation"))]
    pub const ALL: [Tab; 1] = [Tab::Faces];

    pub fn label(self) -> &'static str {
        match self {
            Tab::Faces => "Faces",
            Tab::Light => "Light",
        }
    }

    /// One line under the tabs saying what the settings of the tab are
    /// about.
    pub fn subtitle(self) -> &'static str {
        match self {
            Tab::Faces => "How translucent faces draw. Light doesn't change.",
            Tab::Light => "How light passes each material, and night.",
        }
    }
}

/// What a change to a setting redoes, as the docs of each field say.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Applies {
    /// Chunks mesh again from the voxels and light they have.
    Remesh,
    /// Chunks mesh again, or generate again when a material turns opaque or
    /// translucent.
    Kind,
    /// The texture gets new mip levels.
    NewTexture,
    /// It shows on the next frame, with no remesh.
    NextFrame,
    /// Light is worked out again where it changes.
    Relight,
}

impl Applies {
    pub fn label(self) -> &'static str {
        match self {
            Applies::Remesh => "Remesh",
            Applies::Kind => "Remesh or regenerate",
            Applies::NewTexture => "New texture",
            Applies::NextFrame => "Next frame",
            Applies::Relight => "Relight",
        }
    }

    pub fn colour(self) -> Color {
        match self {
            Applies::Remesh => Color::srgb(0.66, 0.45, 0.12),
            Applies::Kind => Color::srgb(0.70, 0.27, 0.22),
            Applies::NewTexture => Color::srgb(0.42, 0.36, 0.52),
            Applies::NextFrame => Color::srgb(0.22, 0.55, 0.32),
            Applies::Relight => Color::srgb(0.25, 0.42, 0.66),
        }
    }
}

/// What a setting reads and writes.
#[derive(Clone, Copy)]
pub enum Access {
    /// A setting of the material picked in the panel.
    Material {
        get: fn(&MaterialFaces) -> usize,
        set: fn(&mut MaterialFaces, usize),
        /// Whether the setting means anything for the material as it is: the
        /// inner faces of an opaque material don't.
        shown: fn(&MaterialFaces) -> bool,
    },
    /// A setting of the world.
    World {
        get: fn(&Faces) -> usize,
        set: fn(&mut Faces, usize),
    },
    /// The light filter of the material picked in the panel, one of
    /// [`Strength::ALL`].
    Filter,
    /// A setting of the light of the world.
    Light {
        get: fn(&Light) -> usize,
        set: fn(&mut Light, usize),
    },
}

/// One setting in the panel, picked from a few options.
pub struct Setting {
    /// The name in the panel.
    pub label: &'static str,
    /// The call or field it sets, as written in Rust.
    pub rust: &'static str,
    pub tab: Tab,
    pub applies: Applies,
    /// What it does, in a sentence or two.
    pub about: &'static str,
    /// Where in the world it shows best, for the material picked.
    pub place: fn(Glass) -> Place,
    /// Two or three options show as buttons side by side, and more as a
    /// drop-down list.
    pub options: &'static [&'static str],
    pub access: Access,
}

impl Setting {
    /// The index of the chosen option, for the material `glass`.
    pub fn get(&self, settings: &Settings, glass: Glass) -> usize {
        match self.access {
            Access::Material { get, .. } => get(settings.faces.of(glass)),
            Access::World { get, .. } => get(&settings.faces),
            Access::Filter => Strength::ALL
                .iter()
                .position(|strength| *strength == settings.light.filter_of(glass))
                .unwrap_or(0),
            Access::Light { get, .. } => get(&settings.light),
        }
    }

    /// Chooses `option`, for the material `glass`.
    pub fn set(&self, settings: &mut Settings, glass: Glass, option: usize) {
        match self.access {
            Access::Material { set, .. } => {
                set(&mut settings.faces.materials[glass_index(glass)], option)
            }
            Access::World { set, .. } => set(&mut settings.faces, option),
            Access::Filter => {
                settings.light.filters[glass_index(glass)] = Strength::ALL[option]
            }
            Access::Light { set, .. } => set(&mut settings.light, option),
        }
    }

    /// Whether the setting differs from its default, for the material
    /// `glass`.
    pub fn changed(&self, settings: &Settings, glass: Glass) -> bool {
        self.get(settings, glass) != self.get(&Settings::default(), glass)
    }

    /// Whether the setting means anything for the material `glass` as it is.
    pub fn shown(&self, settings: &Settings, glass: Glass) -> bool {
        match self.access {
            Access::Material { shown, .. } => shown(settings.faces.of(glass)),
            // An opaque material filters no light.
            Access::Filter => not_opaque(settings.faces.of(glass)),
            Access::World { .. } | Access::Light { .. } => true,
        }
    }

    /// Where the setting shows best, for the material `glass`.
    pub fn place_for(&self, glass: Glass) -> Place {
        (self.place)(glass)
    }

    /// Whether it is a setting of the picked material.
    pub fn of_material(&self) -> bool {
        matches!(self.access, Access::Material { .. } | Access::Filter)
    }
}

const ON_OFF: &[&str] = &["Off", "On"];

fn not_opaque(faces: &MaterialFaces) -> bool {
    faces.kind != Kind::Opaque
}

/// Every setting the panel offers, in the order it lists them.
pub const SETTINGS: [Setting; 13] = [
    Setting {
        label: "Kind",
        rust: "Translucency::cutout(), ::blended() or none",
        tab: Tab::Faces,
        applies: Applies::Kind,
        about: "Opaque faces hide what is behind them. Cutout faces cover or leave \
                holes, texel by texel, at alpha 0.5. Blended faces let what is \
                behind show through by their alpha. Picking a kind resets the \
                settings below to its defaults.",
        place: Glass::place,
        options: &["Opaque", "Cutout", "Blended"],
        access: Access::Material {
            get: |faces| faces.kind as usize,
            set: |faces, option| {
                let kind = [Kind::Opaque, Kind::Cutout, Kind::Blended][option];
                if kind != faces.kind {
                    *faces = MaterialFaces::of(kind, faces.multiplied);
                }
            },
            shown: |_| true,
        },
    },
    Setting {
        label: "Multiplied",
        rust: "Translucency::multiplied()",
        tab: Tab::Faces,
        applies: Applies::Remesh,
        about: "A multiplied face is unlit and multiplies what is behind it by its \
                colour, as stained glass does. By day the windows glow in their \
                colours from inside and look dark from the square. Blended, they \
                are lit as stone is, and glow from outside too.",
        // Stained glass shows it from the square, where it looks dark by
        // day; any other material shows it where it is.
        place: |glass| match glass {
            Glass::Stained => Place::WestFront,
            glass => glass.place(),
        },
        options: ON_OFF,
        access: Access::Material {
            get: |faces| faces.multiplied as usize,
            set: |faces, option| faces.multiplied = option == 1,
            shown: |faces| faces.kind == Kind::Blended,
        },
    },
    Setting {
        label: "Inner faces",
        rust: ".with_inner_faces(InnerFaces::Shown)",
        tab: Tab::Faces,
        applies: Applies::Remesh,
        about: "The faces where two voxels of the material meet. Shown, the leaves \
                inside a canopy show through the holes of the outer ones, and a \
                wall of glass turns milky with a grid inside. Hidden, a canopy is \
                a hollow shell.",
        place: Glass::place,
        options: &["Shown", "Hidden"],
        access: Access::Material {
            get: |faces| (faces.inner_faces == InnerFaces::Hidden) as usize,
            set: |faces, option| {
                faces.inner_faces = [InnerFaces::Shown, InnerFaces::Hidden][option]
            },
            shown: not_opaque,
        },
    },
    Setting {
        label: "Back faces",
        rust: ".with_back_faces(BackFaces::Shown)",
        tab: Tab::Faces,
        applies: Applies::Remesh,
        about: "The insides of the faces beside air. Shown, a lone block shows its \
                far sides through its near ones. Hidden, it shows only the sides \
                that face the camera, and looks hollow. Stained glass shown takes \
                its colour twice and darkens.",
        place: |_| Place::Blocks,
        options: &["Shown", "Hidden"],
        access: Access::Material {
            get: |faces| (faces.back_faces == BackFaces::Hidden) as usize,
            set: |faces, option| {
                faces.back_faces = [BackFaces::Shown, BackFaces::Hidden][option]
            },
            shown: not_opaque,
        },
    },
    Setting {
        label: "Casts AO",
        rust: ".with_casts_ao(true)",
        tab: Tab::Faces,
        applies: Applies::Remesh,
        about: "Whether the voxels darken the corners of the faces around them, as \
                opaque voxels do. Leaves casting it give a canopy depth. Water \
                casting it darkens the bed under it.",
        place: Glass::place,
        options: ON_OFF,
        access: Access::Material {
            get: |faces| faces.casts_ao as usize,
            set: |faces, option| faces.casts_ao = option == 1,
            shown: not_opaque,
        },
    },
    Setting {
        label: "Takes AO",
        rust: ".with_takes_ao(true)",
        tab: Tab::Faces,
        applies: Applies::Remesh,
        about: "Whether the faces of the material darken where they meet other \
                voxels. A stained pane holds it in its colour, so it darkens along \
                its edges with the stone.",
        place: Glass::place,
        options: ON_OFF,
        access: Access::Material {
            get: |faces| faces.takes_ao as usize,
            set: |faces, option| faces.takes_ao = option == 1,
            shown: not_opaque,
        },
    },
    Setting {
        label: "Mips",
        rust: "TranslucentLook::mips",
        tab: Tab::Faces,
        applies: Applies::NewTexture,
        about: "Smaller copies of the texture for far faces. Without them far \
                leaves shimmer as the camera moves. Box averages texels, so small \
                holes fill in. Keep coverage keeps as many holes far off. Dark \
                turns a far canopy into one dark mass.",
        place: |_| Place::FromAfar,
        options: &["Off", "Box", "Keep coverage", "Dark"],
        access: Access::World {
            get: |faces| match faces.mips {
                None => 0,
                Some(Mips::Box) => 1,
                Some(Mips::KeepCoverage) => 2,
                Some(Mips::Dark) => 3,
            },
            set: |faces, option| {
                faces.mips = [
                    None,
                    Some(Mips::Box),
                    Some(Mips::KeepCoverage),
                    Some(Mips::Dark),
                ][option]
            },
        },
    },
    Setting {
        label: "Alpha to cov.",
        rust: "TranslucentLook::alpha_to_coverage",
        tab: Tab::Faces,
        applies: Applies::NextFrame,
        about: "Smooths the edges of the holes in cutout faces where the alpha of \
                the texture lies between 0 and 1, through the MSAA of the camera. \
                The leaves here are covered or open texel by texel, so it shows \
                once mips blend them. Under OIT the camera has no MSAA, and cutout \
                faces keep the cutoff.",
        place: |_| Place::Tree,
        options: ON_OFF,
        access: Access::World {
            get: |faces| faces.alpha_to_coverage as usize,
            set: |faces, option| faces.alpha_to_coverage = option == 1,
        },
    },
    Setting {
        label: "Blended order",
        rust: "TranslucentLook::blended_order",
        tab: Tab::Faces,
        applies: Applies::Remesh,
        about: "Sorted draws the blended faces of each chunk back to front, right \
                everywhere: the river and the tree show through the clear glass. \
                Fixed draws each material on its own, wrong only where one sits \
                inside another, which nothing here does. OIT orders each pixel on \
                the GPU; the example gives the camera what it needs.",
        place: |_| Place::RiverAisle,
        options: &["Sorted", "Fixed", "OIT"],
        access: Access::World {
            get: |faces| match faces.blended_order {
                BlendedOrder::Sorted => 0,
                BlendedOrder::Fixed => 1,
                BlendedOrder::OrderIndependent => 2,
            },
            set: |faces, option| {
                faces.blended_order = [
                    BlendedOrder::Sorted,
                    BlendedOrder::Fixed,
                    BlendedOrder::OrderIndependent,
                ][option]
            },
        },
    },
    Setting {
        label: "Light filter",
        rust: "Translucency::with_light_filter(LightFilter::dim(..).with_color(..))",
        tab: Tab::Light,
        applies: Applies::Relight,
        about: "How much light the material holds back, and of which colours. The \
                stained windows lay bands of their colours on the aisle floors, \
                deeper as their filters deepen, while their tiles stay as they \
                are. Leaves and water darken what lies under them. A lantern roof \
                that dims shuts the sun; at None the sun falls through it.",
        place: |glass| match glass {
            Glass::Stained => Place::Nave,
            glass => glass.place(),
        },
        options: &["None", "Pale", "Medium", "Deep"],
        access: Access::Filter,
    },
    Setting {
        label: "Glass shadows",
        rust: "TranslucentLook::blended_shadows",
        tab: Tab::Light,
        applies: Applies::NextFrame,
        about: "Whether blended and multiplied faces cast shadows from the sun, as \
                stone does. The sun reaches only faces under open sky or glass \
                that doesn't dim, so set the filter of the lantern roof to None \
                to see its shadow on the crossing floor.",
        place: |_| Place::Crossing,
        options: ON_OFF,
        access: Access::Light {
            get: |light| light.blended_shadows as usize,
            set: |light, option| light.blended_shadows = option == 1,
        },
    },
    Setting {
        label: "Tinted refl.",
        rust: "LightLook::tinted_reflections",
        tab: Tab::Light,
        applies: Applies::NextFrame,
        about: "Whether the reflections of the sky on a face take the colour of \
                the sky light there, as its diffuse light does. The default \
                material is rough and reflects little, so here the tint barely \
                shows; a polished custom material shows it on coloured floors.",
        place: |_| Place::Nave,
        options: ON_OFF,
        access: Access::Light {
            get: |light| light.tinted_reflections as usize,
            set: |light, option| light.tinted_reflections = option == 1,
        },
    },
    Setting {
        label: "Night",
        rust: "a setting of the example",
        tab: Tab::Light,
        applies: Applies::Relight,
        about: "Dims the sun and the sky, and lights the hanging lamps in the nave \
                and the towers by giving their material an emission, which \
                relights. From the square the windows glow outwards in their \
                colours. The lamp in red glass on the altar burns by day too.",
        place: |_| Place::WestFront,
        options: ON_OFF,
        access: Access::Light {
            get: |light| light.night as usize,
            set: |light, option| light.night = option == 1,
        },
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_option_of_every_setting_reads_back_as_set() {
        for setting in &SETTINGS {
            for glass in Glass::ALL {
                for option in 0..setting.options.len() {
                    let mut settings = Settings::default();
                    // Each setting of a material means something for a
                    // blended one.
                    settings.faces.materials[glass_index(glass)] =
                        MaterialFaces::of(Kind::Blended, false);
                    setting.set(&mut settings, glass, option);
                    assert_eq!(
                        setting.get(&settings, glass),
                        option,
                        "{} of {}",
                        setting.label,
                        glass.label()
                    );
                }
            }
        }
    }

    #[test]
    fn the_defaults_declare_the_materials_of_the_world_as_drawn() {
        let materials = Settings::default().translucent_materials();
        let of = |material| {
            materials
                .iter()
                .find(|(of, _)| *of == material)
                .map(|(_, translucency)| *translucency)
        };
        assert_eq!(
            of(LEAVES),
            Some(Translucency::cutout().with_light_filter(LightFilter::dim(1.0)))
        );
        assert_eq!(
            of(WATER),
            Some(Translucency::blended().with_light_filter(
                LightFilter::dim(0.2).with_color(Color::srgb(0.75, 0.88, 1.0))
            ))
        );
        assert_eq!(
            of(LANTERN_ROOF),
            Some(Translucency::multiplied().with_light_filter(
                LightFilter::dim(0.5).with_color(Color::srgb(1.0, 0.8, 0.5))
            ))
        );
        assert_eq!(
            of(RED_GLASS),
            Some(Translucency::multiplied().with_light_filter(
                LightFilter::dim(0.0).with_color(Color::srgb(1.0, 0.5, 0.5))
            ))
        );
        assert_eq!(of(CLEAR_GLASS), Some(Translucency::blended()));
        assert_eq!(materials.len(), 9);
    }

    #[test]
    fn each_filter_strength_declares_the_filters_of_its_material() {
        let filter_of = |settings: &Settings, material| {
            settings
                .translucent_materials()
                .into_iter()
                .find(|(of, _)| *of == material)
                .map(|(_, translucency)| translucency)
        };
        // Stained glass is multiplied, clear glass blended and leaves cutout.
        let stained = |filter| Some(Translucency::multiplied().with_light_filter(filter));
        let mut settings = Settings::default();
        let filter = SETTINGS
            .iter()
            .find(|setting| setting.label == "Light filter")
            .unwrap();
        filter.set(&mut settings, Glass::Stained, 0);
        assert_eq!(
            filter_of(&settings, RED_GLASS),
            stained(LightFilter::default())
        );
        filter.set(&mut settings, Glass::Stained, 3);
        assert_eq!(
            filter_of(&settings, RED_GLASS),
            stained(LightFilter::dim(0.0).with_color(Color::srgb(1.0, 0.25, 0.25)))
        );
        // Pale glass stays clear whatever the strength.
        assert_eq!(
            filter_of(&settings, PALE_GLASS),
            stained(LightFilter::default())
        );
        filter.set(&mut settings, Glass::Clear, 2);
        assert_eq!(
            filter_of(&settings, CLEAR_GLASS),
            Some(Translucency::blended().with_light_filter(LightFilter::dim(0.5)))
        );
        // The other materials keep their defaults.
        assert_eq!(
            filter_of(&settings, LEAVES),
            Some(Translucency::cutout().with_light_filter(LightFilter::dim(1.0)))
        );
    }

    #[test]
    fn an_opaque_material_is_left_out_of_the_declaration() {
        let mut settings = Settings::default();
        SETTINGS[0].set(&mut settings, Glass::Stained, 0);
        let materials = settings.translucent_materials();
        assert!(materials.iter().all(|(material, _)| *material != RED_GLASS));
        assert_eq!(materials.len(), 4);
    }

    #[test]
    fn picking_a_kind_starts_from_its_defaults() {
        let mut settings = Settings::default();
        SETTINGS[0].set(&mut settings, Glass::Leaves, 2);
        let (_, leaves) = settings.translucent_materials()[0];
        assert_eq!(
            leaves,
            Translucency::blended().with_light_filter(LightFilter::dim(1.0))
        );
    }
}
