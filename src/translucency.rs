//! Translucent materials
//!
//! This module holds the types a world declares its translucent materials
//! with: [`Translucency`] says how the voxels of one material draw and what
//! they do to light, [`LightFilter`] says what light loses passing through
//! them, and [`TranslucentLook`] holds the settings shared by every
//! translucent material of a world. The crate reads them into its internal
//! material table, in `material_table`.
//!
//! These types compile in every build, with or without the
//! `light_propagation` feature. An unlit world draws translucent faces too,
//! and a game that turns light on and off with a cfg of its own writes one
//! declaration for both builds.

use bevy::color::{Color, LinearRgba};
use bevy::log::warn_once;
use bevy::reflect::Reflect;

/// How the voxels of a translucent material draw, and what they do to the
/// light passing through them.
///
/// Build one with the constructor for how it draws, then change its defaults:
///
/// ```
/// # use bevy::prelude::*;
/// # use bevy_voxel_world::prelude::*;
/// # const LEAVES: u8 = 1;
/// # const GLASS: u8 = 2;
/// # const STAINED_GLASS: u8 = 3;
/// # #[derive(Resource, Clone, Default)]
/// # struct MyWorld;
/// impl VoxelWorldConfig for MyWorld {
///     type MaterialIndex = u8;
///     type ChunkUserBundle = ();
///
///     fn translucent_materials(&self) -> Vec<(u8, Translucency)> {
///         vec![
///             (LEAVES, Translucency::cutout().with_light_filter(LightFilter::dim(1.0))),
///             (GLASS, Translucency::blended()),
///             (
///                 STAINED_GLASS,
///                 Translucency::multiplied().with_light_filter(
///                     LightFilter::dim(0.0).with_color(Color::srgb(1.0, 0.5, 0.5)),
///                 ),
///             ),
///         ]
///     }
/// }
/// ```
///
/// # Which faces show
///
/// - The face of an opaque voxel shows beside a translucent voxel, so the
///   stone behind a window shows through it.
/// - The face of a translucent voxel shows beside air and beside
///   [`WorldVoxel::Unset`](crate::prelude::WorldVoxel::Unset), and is hidden
///   beside an opaque voxel.
/// - Where two translucent materials meet, the faces of both show.
/// - Where two voxels of one translucent material meet, their faces are inner
///   faces, which [`with_inner_faces`](Self::with_inner_faces) shows or hides.
///
/// Each face draws only from the side it faces. A material can also show its
/// back faces with [`with_back_faces`](Self::with_back_faces): where a face
/// is beside air or `Unset`, a second face on the same square looks back into
/// the voxel. A lone block of glass then shows its far sides through its near
/// ones, and a camera under water sees the surface above it.
///
/// # Defaults
///
/// | | cutout | blended | multiplied |
/// |---|---|---|---|
/// | Inner faces | shown | hidden | hidden |
/// | Back faces | hidden | shown | hidden |
/// | Casts ambient occlusion | yes | no | no |
/// | Takes ambient occlusion | yes | yes | yes |
/// | Light filter | clear | clear | clear |
/// | Casts shadows | yes, with its holes | no | no |
///
/// Shadows from blended and multiplied faces are a setting of the world,
/// [`TranslucentLook::blended_shadows`].
#[derive(Clone, Copy, PartialEq, Debug, Reflect)]
pub struct Translucency {
    pub(crate) kind: TranslucentKind,
    pub(crate) light_filter: LightFilter,
    pub(crate) inner_faces: InnerFaces,
    pub(crate) back_faces: BackFaces,
    pub(crate) casts_ao: bool,
    pub(crate) takes_ao: bool,
}

/// How the faces of a translucent material draw. A multiplied material is a
/// blended one that draws by multiplying, so there is no multiplied cutout.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Reflect)]
pub(crate) enum TranslucentKind {
    Cutout,
    Blended,
    Multiplied,
}

impl Translucency {
    /// Returns a cutout material, whose texels each either cover the face or
    /// leave a hole in it, such as leaves, a grate or a chain fence.
    ///
    /// A texel with an alpha of 0.5 or more covers, and any other is a hole. A
    /// cutout face needs no sorting, and its shadow has the holes of its
    /// texture. Its inner faces show, so the leaves inside a canopy show
    /// through the holes of the outer ones. Its voxels cast ambient occlusion
    /// on the faces around them, as opaque voxels do.
    pub fn cutout() -> Self {
        Self {
            kind: TranslucentKind::Cutout,
            light_filter: LightFilter::default(),
            inner_faces: InnerFaces::Shown,
            back_faces: BackFaces::Hidden,
            casts_ao: true,
            takes_ao: true,
        }
    }

    /// Returns a blended material, whose texels let part of what is behind
    /// them show through, by their alpha, such as glass, ice or still water.
    ///
    /// Blended faces draw after the opaque and cutout faces, in the order that
    /// [`TranslucentLook::blended_order`] sets. Inner faces are hidden, so a
    /// wall of glass reads as one pane, and a lake as one layer of water
    /// however deep it is. Back faces show, so a lone block of glass shows its
    /// far sides through its near ones. Its voxels cast no ambient occlusion,
    /// so the ground under water doesn't darken.
    pub fn blended() -> Self {
        Self {
            kind: TranslucentKind::Blended,
            light_filter: LightFilter::default(),
            inner_faces: InnerFaces::Hidden,
            back_faces: BackFaces::Shown,
            casts_ao: false,
            takes_ao: true,
        }
    }

    /// Returns a blended material that draws by multiplying what is behind it
    /// by its colour, as stained glass does.
    ///
    /// A multiplied face is unlit and adds no light of its own. It multiplies
    /// what is behind it by `1 - alpha + alpha × colour`. So a red texel of
    /// `(1.0, 0.1, 0.1)` at alpha 1 passes the red of the sky behind it and a
    /// tenth of its green and blue, while at alpha 0.5 it passes more than
    /// half of every component. By day a stained window then glows in its
    /// colours from inside and looks dark from outside. At night it glows
    /// outwards only where something behind it is lit.
    ///
    /// Multiplied faces give the same result in any order, so they never sort.
    /// Back faces are hidden, since light seen through both sides of a block
    /// would take its colour twice and darken. The other defaults are those of
    /// [`blended`](Self::blended).
    pub fn multiplied() -> Self {
        Self {
            kind: TranslucentKind::Multiplied,
            back_faces: BackFaces::Hidden,
            ..Self::blended()
        }
    }

    /// Returns this material with `filter` on the light passing through its
    /// voxels. Clear by default, which passes all light.
    ///
    /// Only a lit world reads it: see [`LightFilter`].
    pub fn with_light_filter(self, filter: LightFilter) -> Self {
        Self {
            light_filter: filter,
            ..self
        }
    }

    /// Returns this material with its inner faces shown or hidden: the faces
    /// where two of its voxels meet.
    ///
    /// Shown by default for cutout, and hidden for blended and multiplied.
    /// Shown inner faces make a wall of glass milky, with a grid inside it.
    /// Hidden ones make a canopy of leaves a hollow shell, with the trunk and
    /// the sky showing through it.
    pub fn with_inner_faces(self, inner_faces: InnerFaces) -> Self {
        Self {
            inner_faces,
            ..self
        }
    }

    /// Returns this material with its back faces shown or hidden. A back face
    /// is a second face on the square of a face beside air or `Unset`, which
    /// looks back into the voxel.
    ///
    /// Shown by default for blended, and hidden for cutout and multiplied.
    /// Shown back faces let a lone block of glass show its far sides through
    /// its near ones, and let a camera under water see the surface above it.
    /// In a lit world, a back face takes the light inside the voxel. Its
    /// ambient occlusion comes from the voxels beside the voxel, so the inside
    /// of a block of glass on stone darkens along the stone.
    ///
    /// Where two translucent materials meet, neither shows a back face, since
    /// the face of the other material already covers the square from that
    /// side.
    ///
    /// Each back face is one more face to mesh, draw and sort. So showing them
    /// doubles the faces of the material beside air.
    pub fn with_back_faces(self, back_faces: BackFaces) -> Self {
        Self { back_faces, ..self }
    }

    /// Returns this material with its voxels casting ambient occlusion on the
    /// faces around them, or not.
    ///
    /// On by default for cutout, so a canopy has depth. Off by default for
    /// blended and multiplied, since ambient occlusion from water darkens the
    /// whole floor under it, and glass puts dark rims on the ground it stands
    /// on.
    pub fn with_casts_ao(self, casts: bool) -> Self {
        Self {
            casts_ao: casts,
            ..self
        }
    }

    /// Returns this material with its faces taking ambient occlusion from the
    /// voxels beside them, or not. On by default.
    ///
    /// A multiplied face holds its ambient occlusion in its colour, so with
    /// this on, a stained pane darkens along the edges where it meets stone.
    pub fn with_takes_ao(self, takes: bool) -> Self {
        Self {
            takes_ao: takes,
            ..self
        }
    }
}

/// Whether the faces where two voxels of one translucent material meet are
/// drawn.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Reflect)]
pub enum InnerFaces {
    /// Drawn, so the leaves inside a canopy show through the holes of the
    /// leaves outside them.
    Shown,
    /// Hidden, so a wall of glass reads as one pane.
    Hidden,
}

/// Whether the faces of a translucent voxel beside air or `Unset` also draw
/// from inside the voxel.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Reflect)]
pub enum BackFaces {
    /// Drawn, so a lone block of glass shows its far sides through its near
    /// ones.
    Shown,
    /// Hidden, so each face draws only from outside the voxel.
    Hidden,
}

/// What the voxels of a translucent material do to the light passing through
/// them: how many levels each colour component drops, for each voxel crossed.
///
/// Build one with [`LightFilter::dim`], which drops every component alike, and
/// colour it with [`with_color`](Self::with_color), which drops some
/// components more than others. The default drops nothing, as clear glass or a
/// grate does:
///
/// ```
/// # use bevy::prelude::*;
/// # use bevy_voxel_world::prelude::*;
/// let leaves = LightFilter::dim(1.0);
/// let clear_glass = LightFilter::default();
/// let red_glass = LightFilter::dim(0.0).with_color(Color::srgb(1.0, 0.5, 0.5));
/// let water = LightFilter::dim(0.2).with_color(Color::srgb(0.75, 0.88, 1.0));
/// ```
///
/// A filter never adds light. A translucent material that glows takes an
/// [`Emission`](crate::prelude::Emission) as well. Only a world with light
/// propagation reads filters.
///
/// # What light it filters
///
/// Every voxel of the material that light crosses drops it again, so two
/// voxels of leaves at `dim(1.0)` drop light by 2 levels. That holds for each
/// kind of light:
///
/// - Voxel light passing through, such as a lamp behind red glass, which
///   lights the room beyond the glass red.
/// - Direct sky, which falls any distance below a filter, at full strength
///   less the drops of the filters it passed, in their colour. So a red roof
///   lights the floor under it red.
/// - Sky light spreading in sideways, such as through a window in a wall.
///
/// Sky fill, which lights the ground under high overhangs, stops at
/// translucent voxels as it stops at opaque ones.
///
/// # The sun
///
/// Under the default [`SunGate::DirectSkyOnly`](crate::prelude::SunGate),
/// the directional lights of Bevy reach a face only where it has direct sky
/// at full strength. So clear glass, and coloured glass that doesn't dim, let
/// a white sun through untinted. A filter that dims even a little shuts the
/// sun below it. To keep a white sun from passing coloured glass, give the
/// glass a small dim: `dim(0.5)` is enough at a sky reach of 16 or more. The
/// floor under the glass is then lit by sky light in the colour of the glass.
///
/// For the same reason, leaves that dim shut the sun straight below each
/// canopy. Under a sun that isn't overhead, a canopy then shades the ground
/// both below it and where its shadow falls.
///
/// # Cost
///
/// - A filter that drops nothing costs light nothing.
/// - A filter that dims costs more than an opaque voxel would, since light
///   goes on into and behind it, where an opaque voxel stops it. The cost
///   grows with the voxels behind the material within sky reach, so leaves
///   over a whole forest cost the most.
/// - A filter with a colour runs sky light three times, once for each colour
///   component, in every chunk within sky reach of the material or below it,
///   and mixes the three runs at every voxel. That cost grows with the chunks
///   near or under coloured glass, and with the chunks of coloured water
///   within spawning distance. A filter without a colour avoids all of this.
/// - A chunk whose faces see sky light of a colour other than white takes a
///   slot of the light texture, even where they see one level: see
///   `LightPropagation::slot_capacity`. A chunk whose faces see more than one
///   sky light colour also takes a colour slot, from the pool that the
///   colour slots of light colours share. The slots taken grow with the
///   chunks that show coloured sky light within spawning distance. When the
///   pool runs out, the chunks farthest from the cameras give theirs up, and
///   each shows its most common sky light colour on every face.
/// - Faces pay for sky light colour in the shader only in a world with a
///   filter with a colour, which carries the `SKY_COLOR` shader def. The
///   first such filter of a running world makes the frame it lands in wait
///   while the shaders of the chunks compile for the def.
///
/// An edit beside a filter that dims or has a colour relights more slowly,
/// for the same reasons.
#[derive(Clone, Copy, PartialEq, Debug, Reflect)]
pub struct LightFilter {
    /// The levels every component drops by, at least 0.
    dim: f32,
    /// The colour, scaled so that its brightest component is 1, or black to
    /// block all light.
    color: LinearRgba,
}

impl Default for LightFilter {
    fn default() -> Self {
        Self::dim(0.0)
    }
}

impl LightFilter {
    /// Returns a filter that drops every colour component by `levels` for
    /// each voxel crossed, at least 0.
    ///
    /// Under the default falloff, each light level is 0.7 times as bright as
    /// the one above it. So `dim(1.0)` passes 70% of the light through one
    /// voxel, and about half through two. A negative dim is read as 0, and
    /// logs a warning once.
    pub fn dim(levels: f32) -> Self {
        // `f32::max` reads NaN as 0 too.
        let dim = levels.max(0.0);
        if levels < 0.0 {
            warn_once!(
                "translucency: a light filter has a negative dim, which is read as 0"
            );
        }
        Self {
            dim,
            color: LinearRgba::WHITE,
        }
    }

    /// Returns this filter with `color`, which drops the components it holds
    /// back by more levels than the dim alone.
    ///
    /// Only the hue and saturation count, as for
    /// [`Emission::with_color`](crate::prelude::Emission). The colour is
    /// scaled so that its brightest component is 1, so grey passes light as
    /// white does. Each component then drops by `dim + log₀.₇(c)` levels,
    /// where `c` is that component in linear light after scaling.
    ///
    /// With `dim(0.0)` and `Color::linear_rgb(1.0, 0.49, 0.49)`, red passes
    /// whole, and green and blue each drop by 2 levels, since
    /// `0.7 × 0.7 = 0.49`. The sRGB colour `Color::srgb(1.0, 0.5, 0.5)` holds
    /// about 0.21 of green and of blue in linear light, so it drops them by
    /// about 4 levels.
    ///
    /// A pale colour is enough. A few voxels in from a window, the light it
    /// holds back comes in through the windows beside it, so a deeper colour,
    /// or a second voxel of glass, tints the room little more. To make glass
    /// look deeper, colour its texture: the texture sets how the glass looks,
    /// and the filter sets the light.
    ///
    /// A component of 0 blocks that component, and black blocks all light
    /// while still letting sight through. Alpha is ignored. A negative
    /// component is read as 0, and logs a warning once.
    pub fn with_color(self, color: impl Into<Color>) -> Self {
        let (color, negative) = scaled(color.into().to_linear());
        if negative {
            warn_once!(
                "translucency: a light filter colour has a negative component, \
                 which is read as 0"
            );
        }
        Self { color, ..self }
    }

    /// Returns how many levels light drops for each voxel of this filter
    /// crossed, by its dim alone, whatever its colour.
    #[cfg_attr(
        not(feature = "light_propagation"),
        allow(dead_code, reason = "only light reads filters")
    )]
    pub(crate) fn dim_levels(&self) -> f32 {
        self.dim
    }

    /// Returns how many levels the red, green and blue components of light
    /// drop for each voxel of this filter crossed. A component the filter
    /// blocks drops by infinity.
    #[cfg_attr(
        not(feature = "light_propagation"),
        allow(dead_code, reason = "only light reads filters")
    )]
    pub(crate) fn drops(&self) -> [f32; 3] {
        self.components()
            .map(|component| self.dim + component.log(0.7))
    }

    /// Returns the red, green and blue components of the colour of this
    /// filter, scaled so that the brightest is 1, or all 0 for black.
    #[cfg_attr(
        not(feature = "light_propagation"),
        allow(dead_code, reason = "only light reads filters")
    )]
    pub(crate) fn components(&self) -> [f32; 3] {
        [self.color.red, self.color.green, self.color.blue]
    }

    /// Returns whether this filter has a colour other than white, so that it
    /// passes some colour components less than others or blocks them.
    #[cfg_attr(
        not(feature = "light_propagation"),
        allow(dead_code, reason = "only light reads filters")
    )]
    pub(crate) fn is_colored(&self) -> bool {
        self.components() != [1.0; 3]
    }
}

/// Returns `color` as a light colour, and whether any of its components was
/// negative.
///
/// The light colour is linear RGB with alpha 1, scaled so that its brightest
/// component is 1. A negative or NaN component reads as 0. Black gives black,
/// and so does a colour with an infinite component.
///
/// Emission colours and light filter colours both scale this way. It lives
/// here, outside the light module, because light filters compile without the
/// `light_propagation` feature.
pub(crate) fn scaled(color: LinearRgba) -> (LinearRgba, bool) {
    let components = [color.red, color.green, color.blue];
    let negative = components.iter().any(|component| *component < 0.0);
    // `f32::max` returns 0 for a NaN component too.
    let [red, green, blue] = components.map(|component| component.max(0.0));
    let brightest = red.max(green).max(blue);
    if brightest <= 0.0 || !brightest.is_finite() {
        return (LinearRgba::BLACK, negative);
    }
    (
        LinearRgba::rgb(red / brightest, green / brightest, blue / brightest),
        negative,
    )
}

/// How the translucent faces of a world draw: the settings shared by all its
/// translucent materials.
///
/// A world returns it from
/// [`translucent_look`](crate::prelude::VoxelWorldConfig::translucent_look).
/// The crate reads it again each time the config changes, and the doc of
/// each field says what a change redoes. None of these settings touches
/// light.
#[derive(Clone, PartialEq, Debug, Reflect, Default)]
pub struct TranslucentLook {
    /// Mip levels for the texture array of the default material, the one
    /// [`voxel_texture`](crate::prelude::VoxelWorldConfig::voxel_texture)
    /// names, or `None` for no mips, the default.
    ///
    /// Without mips, a far cutout face samples its texture sparsely, so
    /// distant leaves shimmer as the camera moves. With mips, every layer of
    /// the texture gets mip levels. The variant picks how the layers that
    /// cutout materials use shrink, and every other layer averages its
    /// texels.
    ///
    /// The crate builds the levels on the CPU, once when the texture loads.
    /// It builds them again, as a new texture, when this setting changes, and
    /// when the texture layers of the cutout materials change. That work grows
    /// with the size of the texture, and the levels take a third more GPU
    /// memory than the texture alone. The texture needs 8-bit RGBA texels, as
    /// a PNG file gives. A texture in another format draws without mips, and
    /// the world logs a warning once.
    ///
    /// A custom material brings its own textures and mips, and ignores this.
    pub mips: Option<Mips>,

    /// Whether cutout faces draw with alpha to coverage, which smooths the
    /// edges of their holes, rather than with a cutoff at alpha 0.5. `false`
    /// by default.
    ///
    /// Alpha to coverage needs MSAA on the camera. With every camera at
    /// `Msaa::Off`, cutout faces draw as with the cutoff, and the world logs a
    /// warning once. A custom material gets `AlphaMode::AlphaToCoverage` from
    /// its [`with_translucent_variants`](crate::prelude::VoxelWorldPlugin::with_translucent_variants)
    /// closure. A change makes new material instances for cutout faces, with
    /// no remesh.
    pub alpha_to_coverage: bool,

    /// The order in which blended faces draw, so that a pane behind another
    /// shows through it. [`BlendedOrder::Sorted`] by default.
    ///
    /// A change meshes every chunk that holds a solid voxel again, from the
    /// voxels and light it has, nearest the camera first. Multiplied faces
    /// give the same result in any order, and ignore it.
    pub blended_order: BlendedOrder,

    /// Whether blended and multiplied faces cast shadows from the lights of
    /// Bevy. `false` by default.
    ///
    /// A shadow map holds only depth, so glass that casts a shadow casts a
    /// full one, as stone does. Cutout faces always cast shadows, with the
    /// holes of their texture. A change shows on the next frame.
    pub blended_shadows: bool,
}

/// How the layers of a texture that cutout materials use shrink in its mip
/// levels.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Reflect)]
pub enum Mips {
    /// Each texel of a level averages four texels of the level above, as for
    /// any texture.
    ///
    /// The holes of a cutout texture can then close or widen far away,
    /// depending on how they are spread. Small holes spread evenly average
    /// above the cutoff, so far leaves fill in.
    Box,
    /// Each level keeps the share of texels that cover, so far leaves keep as
    /// many holes as near ones.
    KeepCoverage,
    /// From the level of 4 × 4 texels down, cutout layers cover fully and
    /// darken, so a far canopy reads as one dark mass. It shimmers least.
    Dark,
}

/// The order in which blended faces draw.
///
/// Blended faces draw after opaque and cutout ones, and each shows what was
/// drawn before it through it. So a pane has to draw after everything behind
/// it.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Reflect, Default)]
pub enum BlendedOrder {
    /// The blended faces of each chunk draw back to front, by distance from
    /// the camera. Right in every scene, for every camera that counts: each
    /// camera that is active and carries `VoxelWorldCamera`.
    ///
    /// A chunk whose blended faces all face one way, or two opposite ways,
    /// such as a window in a wall or the surface of a lake, has one order that
    /// holds from everywhere, and never sorts again. Any other chunk sorts its
    /// blended faces again in a task whenever its voxel nearest the camera
    /// changes, and shows its old order until then. That cost grows with the
    /// blended faces of such chunks near the camera.
    ///
    /// With several cameras, each such chunk keeps a copy of its blended
    /// faces for each counted camera, sorted for that camera and drawn by it
    /// alone. Each copy costs the memory of the faces again, and its own
    /// sorts as its camera moves. A chunk whose order holds from everywhere
    /// needs no copies. A camera that doesn't count sees the order of one
    /// that does.
    ///
    /// An orthographic camera, told from its projection matrix, sorts by depth
    /// along its view direction instead, since it sees along parallel lines.
    /// Such a chunk then sorts again only when that direction changes, so
    /// panning or zooming the camera sorts nothing again.
    #[default]
    Sorted,
    /// Each blended material of a chunk draws as an entity of its own, back
    /// to front within each direction its faces face, and never sorts again.
    ///
    /// Panes of one material give the same result in any order, so this is
    /// right wherever materials don't nest. Where one sits inside another,
    /// such as water in a glass tank, the two can draw in the wrong order.
    /// Each blended material of a chunk costs a draw of its own.
    Fixed,
    /// Order-independent transparency, from Bevy, which orders the faces
    /// covering each pixel as it draws them. Nothing sorts.
    ///
    /// The camera needs `OrderIndependentTransparencySettings` and
    /// `Msaa::Off`. On a device that can't run it, such as WebGL2, blended
    /// faces draw as with [`Sorted`](Self::Sorted), and the world logs a
    /// warning once. On a camera with a `DepthPrepass`, blended faces show
    /// through opaque walls, and the world logs a warning once. The cost grows
    /// with the blended faces covering each pixel, and with the size of the
    /// screen.
    ///
    /// A custom material with a fragment shader of its own hands its blended
    /// colours to `oit_draw`, as the [`rendering`](crate::rendering) module
    /// describes.
    OrderIndependent,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The defaults of each `draw` of the `translucency` of a material entry,
    /// as the normative table of
    /// `docs/world-file-format/kinds/bvw-materials.md` gives them:
    /// `inner_faces`, `back_faces`, `casts_ao` and `takes_ao`, with every light
    /// filter clear. A world file means these whatever the constructors give,
    /// so a constructor that changes its defaults fails here first.
    #[test]
    fn each_constructor_gives_the_defaults_the_materials_page_fixes() {
        let page = [
            ("cutout", Translucency::cutout(), [true, false, true, true]),
            (
                "blended",
                Translucency::blended(),
                [false, true, false, true],
            ),
            (
                "multiplied",
                Translucency::multiplied(),
                [false, false, false, true],
            ),
        ];
        for (draw, translucency, [inner_faces, back_faces, casts_ao, takes_ao]) in page {
            let shown = |shown| match shown {
                true => (InnerFaces::Shown, BackFaces::Shown),
                false => (InnerFaces::Hidden, BackFaces::Hidden),
            };
            assert_eq!(translucency.inner_faces, shown(inner_faces).0, "{draw}");
            assert_eq!(translucency.back_faces, shown(back_faces).1, "{draw}");
            assert_eq!(translucency.casts_ao, casts_ao, "{draw}");
            assert_eq!(translucency.takes_ao, takes_ao, "{draw}");
            let clear = LightFilter::dim(0.0).with_color(LinearRgba::WHITE);
            assert_eq!(translucency.light_filter, clear, "{draw}");
        }
    }

    #[test]
    fn each_kind_starts_from_its_defaults() {
        assert_eq!(
            Translucency::cutout(),
            Translucency::cutout()
                .with_inner_faces(InnerFaces::Shown)
                .with_back_faces(BackFaces::Hidden)
                .with_casts_ao(true)
                .with_takes_ao(true)
                .with_light_filter(LightFilter::dim(0.0))
        );
        for (hidden, back_faces) in [
            (Translucency::blended(), BackFaces::Shown),
            (Translucency::multiplied(), BackFaces::Hidden),
        ] {
            assert_eq!(
                hidden,
                hidden
                    .with_inner_faces(InnerFaces::Hidden)
                    .with_back_faces(back_faces)
                    .with_casts_ao(false)
                    .with_takes_ao(true)
                    .with_light_filter(LightFilter::dim(0.0))
            );
        }
        assert_ne!(Translucency::blended(), Translucency::multiplied());
        assert_ne!(
            Translucency::cutout(),
            Translucency::blended()
                .with_inner_faces(InnerFaces::Shown)
                .with_casts_ao(true)
        );
    }

    #[test]
    fn the_default_filter_drops_nothing() {
        assert_eq!(LightFilter::default().drops(), [0.0; 3]);
        assert_eq!(LightFilter::default(), LightFilter::dim(0.0));
    }

    #[test]
    fn a_dim_drops_every_component_alike() {
        assert_eq!(LightFilter::dim(1.5).drops(), [1.5; 3]);
    }

    #[test]
    fn a_negative_dim_reads_as_0() {
        assert_eq!(LightFilter::dim(-2.0), LightFilter::dim(0.0));
        assert_eq!(LightFilter::dim(f32::NAN), LightFilter::dim(0.0));
    }

    #[test]
    fn a_colour_drops_each_component_by_its_log_on_top_of_the_dim() {
        let [red, green, blue] = LightFilter::dim(0.5)
            .with_color(Color::linear_rgb(1.0, 0.49, 0.49))
            .drops();
        assert_eq!(red, 0.5);
        assert!((green - 2.5).abs() < 1e-5, "{green}");
        assert!((blue - 2.5).abs() < 1e-5, "{blue}");
    }

    #[test]
    fn an_srgb_colour_counts_in_linear_light() {
        let [_, green, _] = LightFilter::default()
            .with_color(Color::srgb(1.0, 0.5, 0.5))
            .drops();
        assert!((green - 4.3).abs() < 0.1, "{green}");
    }

    #[test]
    fn only_the_hue_and_saturation_of_a_colour_count() {
        assert_eq!(
            LightFilter::default().with_color(Color::linear_rgb(0.5, 0.25, 0.25)),
            LightFilter::default().with_color(Color::linear_rgb(1.0, 0.5, 0.5))
        );
        assert_eq!(
            LightFilter::default().with_color(Color::srgba(1.0, 0.5, 0.5, 0.1)),
            LightFilter::default().with_color(Color::srgb(1.0, 0.5, 0.5)),
            "alpha is ignored"
        );
        assert_eq!(
            LightFilter::default().with_color(Color::srgb(0.4, 0.4, 0.4)),
            LightFilter::default(),
            "grey passes light as white does"
        );
    }

    #[test]
    fn a_component_of_0_blocks_that_component() {
        let [red, green, blue] = LightFilter::dim(1.0)
            .with_color(Color::linear_rgb(1.0, 0.0, 0.49))
            .drops();
        assert_eq!(red, 1.0);
        assert_eq!(green, f32::INFINITY);
        assert!((blue - 3.0).abs() < 1e-5, "{blue}");
        assert_eq!(
            LightFilter::default().with_color(Color::BLACK).drops(),
            [f32::INFINITY; 3],
            "black blocks all light"
        );
    }

    #[test]
    fn a_negative_component_reads_as_0() {
        assert_eq!(
            LightFilter::default().with_color(Color::linear_rgb(1.0, -0.5, 0.49)),
            LightFilter::default().with_color(Color::linear_rgb(1.0, 0.0, 0.49))
        );
    }

    #[test]
    fn the_look_starts_unmipped_sorted_and_without_shadows() {
        assert_eq!(
            TranslucentLook::default(),
            TranslucentLook {
                mips: None,
                alpha_to_coverage: false,
                blended_order: BlendedOrder::Sorted,
                blended_shadows: false,
            }
        );
    }
}
