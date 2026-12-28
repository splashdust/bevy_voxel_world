//! Texture mips
//!
//! This module builds the mip levels of the texture array of the default
//! material on the CPU. [`with_mips`] returns a copy of an array texture with
//! every level of every layer, and `voxel_material` points the default
//! material at that copy when a world turns mips on.
//!
//! Bevy holds the levels of a texture and picks one per pixel, but makes no
//! levels itself. Given a new image with an unchanged descriptor, Bevy also
//! reuses its GPU texture and writes only the top level, so levels written
//! into the loaded image would land in the wrong layers. That is why mips
//! always come as a new image.
//!
//! # How cutout layers shrink
//!
//! A cutout face drops each pixel whose alpha is under 0.5, so the share of
//! texels at or over 0.5, the coverage, decides how much of a far face shows.
//! An average of texels changes the coverage: an even checkerboard of holes
//! averages to alpha 0.5 and fills in. The layers that cutout materials use
//! therefore shrink by the [`Mips`] the world picks, and every other layer
//! averages. Colours average weighted by alpha, so the colour of a hole never
//! bleeds into the texels around it.

use bevy::image::{Image, ImageFilterMode, ImageSampler};
use bevy::render::render_resource::TextureFormat;

use crate::translucency::Mips;

/// The alpha under which a cutout face drops a pixel, as in
/// `AlphaMode::Mask(0.5)`.
const CUTOFF: f32 = 0.5;

/// The width and height of the largest level that [`Mips::Dark`] fills in.
const DARK_FROM: usize = 4;

/// One texel in linear RGBA.
type Texel = [f32; 4];

/// One level of one layer: its width, its height and its texels, row by row.
struct Level {
    width: usize,
    height: usize,
    texels: Vec<Texel>,
}

/// Returns a copy of the array texture `source` with every mip level of every
/// layer, down to one texel, and a sampler that blends between levels.
///
/// The layers for which `is_cutout` returns true shrink by `kind`, and every
/// other layer averages its texels. The top level of each layer keeps the
/// bytes of `source`. The work grows with the texels of `source`.
///
/// Returns an error for a texture without data on the CPU, or in a format
/// other than 8-bit RGBA.
pub(crate) fn with_mips(
    source: &Image,
    is_cutout: impl Fn(u32) -> bool,
    kind: Mips,
) -> Result<Image, String> {
    let format = source.texture_descriptor.format;
    let srgb = match format {
        TextureFormat::Rgba8UnormSrgb => true,
        TextureFormat::Rgba8Unorm => false,
        _ => return Err(format!("mips need an 8-bit RGBA texture, not {format:?}")),
    };
    let Some(data) = &source.data else {
        return Err("the texture has no data on the CPU".into());
    };
    let size = source.texture_descriptor.size;
    let (width, height) = (size.width as usize, size.height as usize);
    let layers = size.depth_or_array_layers;
    let layer_bytes = width * height * 4;
    if data.len() < layer_bytes * layers as usize {
        return Err("the texture holds fewer bytes than its size needs".into());
    }

    let level_count = width.max(height).max(1).ilog2() + 1;
    let mut out = Vec::new();
    for layer in 0..layers {
        let bytes = &data[layer as usize * layer_bytes..][..layer_bytes];
        let top = Level {
            width,
            height,
            texels: bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|texel| decode(texel, srgb))
                .collect(),
        };
        let kind = is_cutout(layer).then_some(kind);
        let top_coverage = coverage_of(&top.texels);
        out.extend_from_slice(bytes);
        let mut level = shrink(&top, &top, kind, top_coverage);
        for _ in 1..level_count {
            for texel in &level.texels {
                out.extend_from_slice(&encode(*texel, srgb));
            }
            level = shrink(&level, &top, kind, top_coverage);
        }
    }

    let mut image = source.clone();
    image.data = Some(out);
    image.texture_descriptor.mip_level_count = level_count;
    let mut sampler = image.sampler.get_or_init_descriptor().clone();
    sampler.mipmap_filter = ImageFilterMode::Linear;
    image.sampler = ImageSampler::Descriptor(sampler);
    Ok(image)
}

/// Returns the 8-bit sRGB RGBA `texels` of a square image `side` texels
/// wide, scaled down to `to` texels wide, which divides `side`. Each texel
/// averages the block of texels it covers, colours weighted by alpha, as
/// mips average.
pub(crate) fn scaled_down(texels: &[u8], side: usize, to: usize) -> Vec<u8> {
    let block = side / to;
    let mut out = Vec::with_capacity(to * to * 4);
    for y in 0..to {
        for x in 0..to {
            let covered = (0..block).flat_map(|dy| {
                let row = (y * block + dy) * side + x * block;
                texels[row * 4..(row + block) * 4]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|texel| decode(texel, true))
            });
            out.extend_from_slice(&encode(average(covered), true));
        }
    }
    out
}

/// Returns the level below `level`, half as wide and half as high, by the
/// kind of a cutout layer, or by averages for any other layer.
///
/// `top` is the top level of the layer, which [`Mips::Dark`] reads, and
/// `top_coverage` is the coverage that [`Mips::KeepCoverage`] keeps.
fn shrink(level: &Level, top: &Level, kind: Option<Mips>, top_coverage: f32) -> Level {
    let width = (level.width / 2).max(1);
    let height = (level.height / 2).max(1);
    if kind == Some(Mips::Dark) && width.max(height) <= DARK_FROM {
        return dark(top, width, height);
    }
    let mut texels = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            // A side of one texel has only one texel to average along it.
            let xs = [2 * x, 2 * x + 1].map(|x| x.min(level.width - 1));
            let ys = [2 * y, 2 * y + 1].map(|y| y.min(level.height - 1));
            let block = ys
                .into_iter()
                .flat_map(|y| xs.map(|x| level.texels[x + y * level.width]));
            texels.push(average(block));
        }
    }
    if kind == Some(Mips::KeepCoverage) {
        keep_coverage(&mut texels, top_coverage);
    }
    Level {
        width,
        height,
        texels,
    }
}

/// Returns the average of `texels`, with colours weighted by alpha.
fn average(texels: impl Iterator<Item = Texel>) -> Texel {
    let mut sum = [0.0; 4];
    let mut weighted = [0.0; 3];
    let mut count = 0.0;
    for texel in texels {
        for k in 0..4 {
            sum[k] += texel[k];
        }
        for k in 0..3 {
            weighted[k] += texel[k] * texel[3];
        }
        count += 1.0;
    }
    // Texels that are all holes have no weight, so their colour is the plain
    // average. No cutout face shows it.
    let color = if sum[3] > 0.0 {
        weighted.map(|c| c / sum[3])
    } else {
        [sum[0] / count, sum[1] / count, sum[2] / count]
    };
    [color[0], color[1], color[2], sum[3] / count]
}

/// Scales the alpha of `texels` so that their coverage comes nearest to
/// `coverage`.
///
/// A scale that lifts alpha `a` to the cutoff covers every texel with alpha
/// `a` or more. So the scales worth trying are those of each alpha in
/// `texels`, and the texels sorted by alpha give the coverage of each. Texels
/// of equal alpha cover together, so the nearest coverage can miss by a few
/// texels. An alpha scaled past 1 stays at 1.
fn keep_coverage(texels: &mut [Texel], coverage: f32) {
    let mut alphas: Vec<f32> = texels.iter().map(|texel| texel[3]).collect();
    alphas.sort_unstable_by(|a, b| b.total_cmp(a));
    let count = alphas.len() as f32;
    // A scale of 0 leaves every texel a hole.
    let (mut scale, mut miss) = (0.0, coverage);
    let mut at = 0;
    while at < alphas.len() && alphas[at] > 0.0 {
        let alpha = alphas[at];
        while at < alphas.len() && alphas[at] == alpha {
            at += 1;
        }
        let this_miss = (at as f32 / count - coverage).abs();
        if this_miss < miss {
            // Lifted a little past the cutoff, the alpha still covers once it
            // is rounded to a byte.
            (scale, miss) = (CUTOFF / alpha * (1.0 + 1.0 / 1024.0), this_miss);
        }
    }
    for texel in texels {
        texel[3] = (texel[3] * scale).min(1.0);
    }
}

/// Returns the level of `width` × `height` texels of a layer under
/// [`Mips::Dark`], from its top level `top`.
///
/// Each texel averages the block of the top level it covers, and the holes
/// count as black. A block with any alpha covers fully, so a far canopy reads
/// as one mass, darker where it has more holes. A block that is all holes
/// stays a hole.
fn dark(top: &Level, width: usize, height: usize) -> Level {
    let block = |at: usize, of: usize, top: usize| {
        let start = at * top / of;
        start..((at + 1) * top / of).max(start + 1)
    };
    let mut texels = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let mut color = [0.0; 3];
            let mut alpha = 0.0;
            let mut count = 0.0;
            for ty in block(y, height, top.height) {
                for tx in block(x, width, top.width) {
                    let texel = top.texels[tx + ty * top.width];
                    if texel[3] >= CUTOFF {
                        for k in 0..3 {
                            color[k] += texel[k];
                        }
                    }
                    alpha += texel[3];
                    count += 1.0;
                }
            }
            texels.push(match alpha > 0.0 {
                true => [color[0] / count, color[1] / count, color[2] / count, 1.0],
                false => [0.0; 4],
            });
        }
    }
    Level {
        width,
        height,
        texels,
    }
}

/// Returns the share of `texels` at or over the cutoff.
fn coverage_of(texels: &[Texel]) -> f32 {
    texels.iter().filter(|texel| texel[3] >= CUTOFF).count() as f32 / texels.len() as f32
}

fn decode(bytes: &[u8], srgb: bool) -> Texel {
    let channel = |byte: u8| {
        let value = byte as f32 / 255.0;
        if srgb {
            srgb_to_linear(value)
        } else {
            value
        }
    };
    [
        channel(bytes[0]),
        channel(bytes[1]),
        channel(bytes[2]),
        bytes[3] as f32 / 255.0,
    ]
}

fn encode(texel: Texel, srgb: bool) -> [u8; 4] {
    let channel = |value: f32| {
        let value = if srgb { linear_to_srgb(value) } else { value };
        (value.clamp(0.0, 1.0) * 255.0).round() as u8
    };
    [
        channel(texel[0]),
        channel(texel[1]),
        channel(texel[2]),
        (texel[3].clamp(0.0, 1.0) * 255.0).round() as u8,
    ]
}

fn srgb_to_linear(value: f32) -> f32 {
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(value: f32) -> f32 {
    if value <= 0.0031308 {
        value * 12.92
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}

/// Returns the bytes of mip level `level` of layer `layer` of `image`.
#[cfg(test)]
pub(crate) fn level_bytes(image: &Image, layer: u32, level: u32) -> Vec<u8> {
    let size = image.texture_descriptor.size;
    let level_size = |level: u32| {
        ((size.width >> level).max(1) * (size.height >> level).max(1) * 4) as usize
    };
    let layer_size: usize = (0..image.texture_descriptor.mip_level_count)
        .map(level_size)
        .sum();
    let start = layer as usize * layer_size + (0..level).map(level_size).sum::<usize>();
    image.data.as_ref().unwrap()[start..start + level_size(level)].to_vec()
}

/// Returns the share of the texels of mip level `level` of layer `layer` of
/// `image` with alpha at or over the cutoff.
#[cfg(test)]
pub(crate) fn coverage(image: &Image, layer: u32, level: u32) -> f32 {
    let bytes = level_bytes(image, layer, level);
    let covered = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|texel| texel[3] >= 128)
        .count();
    covered as f32 / (bytes.len() / 4) as f32
}

#[cfg(test)]
pub(crate) mod tests {
    use bevy::asset::RenderAssetUsages;
    use bevy::render::render_resource::{Extent3d, TextureDimension};

    use super::*;

    const SIZE: u32 = 16;

    /// Whether the texel at `x`, `y` of a layer with scattered holes is a
    /// hole. About half are, in no regular pattern.
    fn scattered_hole(x: u32, y: u32) -> bool {
        let mut hash = x.wrapping_mul(374_761_393) ^ y.wrapping_mul(668_265_263);
        hash = (hash ^ (hash >> 13)).wrapping_mul(1_274_126_177);
        (hash ^ (hash >> 16)) & 1 == 1
    }

    /// A texture of four layers of 16 × 16 green texels: a checkerboard of
    /// holes, scattered holes, the same scattered holes, and opaque grey.
    pub(crate) fn holed_texture() -> Image {
        let mut data = Vec::new();
        for layer in 0..4 {
            for y in 0..SIZE {
                for x in 0..SIZE {
                    let hole = match layer {
                        0 => (x + y) % 2 == 1,
                        1 | 2 => scattered_hole(x, y),
                        _ => false,
                    };
                    data.extend_from_slice(&match (layer, hole) {
                        (_, true) => [0, 0, 0, 0],
                        (3, _) => [128, 128, 128, 255],
                        _ => [40, 200, 40, 255],
                    });
                }
            }
        }
        Image::new(
            Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 4,
            },
            TextureDimension::D2,
            data,
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::default(),
        )
    }

    /// The first two layers are the cutout layers.
    fn cutout(layer: u32) -> bool {
        layer < 2
    }

    #[test]
    fn every_layer_gets_every_level_down_to_one_texel() {
        let image = with_mips(&holed_texture(), cutout, Mips::Box).unwrap();

        assert_eq!(image.texture_descriptor.mip_level_count, 5);
        let texels_per_layer = 256 + 64 + 16 + 4 + 1;
        assert_eq!(image.data.as_ref().unwrap().len(), 4 * texels_per_layer * 4);
        let ImageSampler::Descriptor(sampler) = &image.sampler else {
            panic!("no sampler descriptor");
        };
        assert_eq!(sampler.mipmap_filter, ImageFilterMode::Linear);
    }

    #[test]
    fn the_top_level_of_each_layer_is_unchanged() {
        let source = holed_texture();
        let image = with_mips(&source, cutout, Mips::Dark).unwrap();

        let layer_bytes = (SIZE * SIZE * 4) as usize;
        for layer in 0..4 {
            assert_eq!(
                level_bytes(&image, layer, 0),
                source.data.as_ref().unwrap()[layer as usize * layer_bytes..]
                    [..layer_bytes],
                "layer {layer}"
            );
        }
    }

    #[test]
    fn box_mips_fill_in_an_even_checkerboard() {
        let image = with_mips(&holed_texture(), cutout, Mips::Box).unwrap();

        assert_eq!(coverage(&image, 0, 0), 0.5);
        assert_eq!(coverage(&image, 0, 1), 1.0);
    }

    #[test]
    fn mips_that_keep_coverage_keep_the_share_of_covering_texels() {
        let image = with_mips(&holed_texture(), cutout, Mips::KeepCoverage).unwrap();

        let top = coverage(&image, 1, 0);
        assert!((0.4..=0.6).contains(&top), "{top}");
        // Texels of equal alpha cover together, so a level of averages of
        // four texels can miss by a share or two.
        for level in 1..4 {
            let kept = coverage(&image, 1, level);
            assert!(
                (kept - top).abs() <= 0.2,
                "level {level}: {kept} against {top}"
            );
        }
    }

    #[test]
    fn dark_mips_cover_fully_and_darken_from_the_level_of_four_by_four() {
        let image = with_mips(&holed_texture(), cutout, Mips::Dark).unwrap();

        // Above the 4 × 4 level, the checkerboard averages as box mips do.
        assert_eq!(level_bytes(&image, 0, 1)[3], 128);
        // The 4 × 4 level is the third, below 16 × 16 and 8 × 8.
        for level in 2..5 {
            assert_eq!(coverage(&image, 0, level), 1.0, "level {level}");
            let texel = level_bytes(&image, 0, level);
            assert_eq!(texel[3], 255);
            assert!(texel[1] < 200 && texel[1] > 100, "green {}", texel[1]);
        }
    }

    #[test]
    fn layers_no_cutout_material_uses_take_box_mips_whatever_the_kind() {
        let boxed = with_mips(&holed_texture(), cutout, Mips::Box).unwrap();
        for kind in [Mips::KeepCoverage, Mips::Dark] {
            let image = with_mips(&holed_texture(), cutout, kind).unwrap();
            for layer in [2, 3] {
                for level in 0..5 {
                    assert_eq!(
                        level_bytes(&image, layer, level),
                        level_bytes(&boxed, layer, level),
                        "{kind:?}, layer {layer}, level {level}"
                    );
                }
            }
        }
        // Layers 1 and 2 hold the same holes, and only layer 1 is cutout.
        let kept = with_mips(&holed_texture(), cutout, Mips::KeepCoverage).unwrap();
        assert_ne!(level_bytes(&kept, 1, 2), level_bytes(&kept, 2, 2));
    }

    #[test]
    fn an_opaque_layer_averages_its_texels() {
        let image = with_mips(&holed_texture(), cutout, Mips::Box).unwrap();

        assert_eq!(level_bytes(&image, 3, 4), vec![128, 128, 128, 255]);
    }

    #[test]
    fn a_texture_in_a_format_it_cannot_read_gets_no_mips() {
        let mut source = holed_texture();
        source.texture_descriptor.format = TextureFormat::Rgba16Float;

        assert!(with_mips(&source, cutout, Mips::Box).is_err());
    }
}
