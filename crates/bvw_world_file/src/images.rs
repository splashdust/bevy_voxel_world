//! World file images
//!
//! This module decodes the images of a `bvw:images` section, each a part in
//! the `image/png` encoding, into 8-bit RGBA, and says which of the
//! sections of a file a reader uses and whether a texture can use an image, as
//! `docs/world-file-format/kinds/bvw-images.md` and the `texture` rules of
//! `kinds/bvw-materials.md` say.
//!
//! An image is only a suggestion of the sections that name it, so nothing
//! here refuses a file: an image that doesn't decode, or that a texture
//! can't use, is ignored by what names it, with the reason this module
//! gives.

use std::fmt;
use std::io::Cursor;

use crate::manifest::{Manifest, SectionEntry};

/// The kind of the images that sections name, such as the texture of a
/// material.
pub const KIND: &str = "bvw:images";

/// The encoding of an image in a `bvw:images` section.
pub const PNG_ENCODING: &str = "image/png";

/// The eight bytes every PNG starts with.
const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n'];

/// Returns the `bvw:images` section a reader uses: the one section of the
/// kind in the file without `sources`, or `None` when it has none.
///
/// A file with two or more such sections has a reader use none of them,
/// since a name can't say which it means, and gives the warning
/// [`ImagesSectionClash`]. A section with `sources` is a derived encoding of
/// the images, never the one a name is read in.
pub fn used_section(
    manifest: &Manifest,
) -> Result<Option<&SectionEntry>, ImagesSectionClash> {
    let sections: Vec<&SectionEntry> = manifest
        .sections()
        .iter()
        .filter(|entry| entry.kind() == KIND && entry.sources().is_empty())
        .collect();
    match sections[..] {
        [] => Ok(None),
        [section] => Ok(Some(section)),
        _ => Err(ImagesSectionClash {
            sections: sections.iter().map(|entry| entry.id()).collect(),
        }),
    }
}

/// A file with more than one `bvw:images` section without `sources`, of
/// which a reader uses none. It is a warning, never a refusal: every image
/// reads as missing.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ImagesSectionClash {
    /// The section IDs of the sections, in the order of the manifest.
    pub sections: Vec<u64>,
}

impl fmt::Display for ImagesSectionClash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Sections ")?;
        let last = self.sections.len().saturating_sub(1);
        for (place, id) in self.sections.iter().enumerate() {
            match place {
                0 => write!(f, "{id}")?,
                _ if place == last => write!(f, " and {id}")?,
                _ => write!(f, ", {id}")?,
            }
        }
        write!(
            f,
            " are each a `{KIND}` section without `sources`, so a reader uses none of them"
        )
    }
}

/// An image decoded to 8-bit RGBA, as a reader reads every image.
///
/// Its texels are sRGB, with linear alpha, row by row from the top, each
/// four bytes: red, green, blue and alpha.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rgba8Image {
    width: u32,
    height: u32,
    texels: Vec<u8>,
}

impl Rgba8Image {
    /// Returns the width, in texels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Returns the height, in texels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Returns the texels, four bytes each, row by row from the top.
    pub fn texels(&self) -> &[u8] {
        &self.texels
    }

    /// Returns the texels, four bytes each, row by row from the top.
    pub fn into_texels(self) -> Vec<u8> {
        self.texels
    }

    /// Checks that a texture can use the image: that it is square, with a
    /// side that is a power of two.
    pub fn check_texture(&self) -> Result<(), UnusableTexture> {
        let (width, height) = (self.width, self.height);
        if width != height {
            Err(UnusableTexture::NotSquare { width, height })
        } else if !width.is_power_of_two() {
            Err(UnusableTexture::SideNotPowerOfTwo(width))
        } else {
            Ok(())
        }
    }
}

/// Decodes the PNG `bytes` of the image `name` to 8-bit RGBA.
///
/// Any valid PNG decodes, whatever its shape: palettes and greys are
/// expanded, transparency chunks become alpha, an image with no alpha reads
/// as opaque, and 16-bit samples are narrowed to their high byte. Colour-space
/// chunks (`gAMA`, `cHRM`, `sRGB` and `iCCP`) change no texel, since the
/// format reads every image as sRGB. An animated PNG reads as its first
/// frame.
///
/// `limit` caps the memory decoding takes, in bytes. The buffers of the decoder
/// together, and the texels of the image, each take at most `limit`. So a small
/// part that would decode to gigabytes fails instead of filling memory.
pub fn decode_png(
    name: &str,
    bytes: &[u8],
    limit: usize,
) -> Result<Rgba8Image, ImageDecodeError> {
    decode(bytes, limit).map_err(|fault| ImageDecodeError {
        image: name.to_owned(),
        fault,
    })
}

/// Decodes the PNG `bytes` of the image `name`, and checks that a texture
/// can use it: [`decode_png`], then [`Rgba8Image::check_texture`].
pub fn decode_texture(
    name: &str,
    bytes: &[u8],
    limit: usize,
) -> Result<Rgba8Image, UnusableTexture> {
    let image = decode_png(name, bytes, limit)?;
    image.check_texture()?;
    Ok(image)
}

fn decode(bytes: &[u8], limit: usize) -> Result<Rgba8Image, DecodeFault> {
    if !bytes.starts_with(&SIGNATURE) {
        return Err(DecodeFault::NotPng);
    }
    let fault = |error| DecodeFault::of(error, limit);
    let mut decoder =
        png::Decoder::new_with_limits(Cursor::new(bytes), png::Limits { bytes: limit });
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    decoder.set_ignore_text_chunk(true);
    decoder.set_ignore_iccp_chunk(true);
    let mut reader = decoder.read_info().map_err(fault)?;
    let (width, height) = reader.info().size();
    let past_limit = DecodeFault::PastLimit { limit };
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|texels| texels.checked_mul(4))
        .filter(|&size| size <= limit)
        .ok_or(past_limit)?;
    let size = reader
        .output_buffer_size()
        .filter(|&size| size <= limit)
        .ok_or(past_limit)?;
    let mut samples = vec![0; size];
    let frame = reader.next_frame(&mut samples).map_err(fault)?;
    samples.truncate(frame.buffer_size());
    let texels = match frame.color_type {
        png::ColorType::Rgba => samples,
        png::ColorType::Rgb => widen(&samples, 3, |s| [s[0], s[1], s[2], u8::MAX]),
        png::ColorType::GrayscaleAlpha => {
            widen(&samples, 2, |s| [s[0], s[0], s[0], s[1]])
        }
        png::ColorType::Grayscale => widen(&samples, 1, |s| [s[0], s[0], s[0], u8::MAX]),
        // Expanding turns a palette into RGB or RGBA.
        png::ColorType::Indexed => return Err(DecodeFault::Malformed),
    };
    Ok(Rgba8Image {
        width,
        height,
        texels,
    })
}

/// Widens each texel of `samples`, `channels` bytes long, to four bytes.
fn widen(samples: &[u8], channels: usize, texel: impl Fn(&[u8]) -> [u8; 4]) -> Vec<u8> {
    samples.chunks_exact(channels).flat_map(texel).collect()
}

/// Why an image doesn't decode, naming the image.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ImageDecodeError {
    /// The image, by the name of its part.
    pub image: String,
    /// Why it doesn't decode.
    pub fault: DecodeFault,
}

impl fmt::Display for ImageDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { image, fault } = self;
        write!(f, "Image {image:?} doesn't decode: {fault}")
    }
}

impl std::error::Error for ImageDecodeError {}

/// Why the bytes of an image don't decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DecodeFault {
    /// The bytes don't start as a PNG does.
    NotPng,
    /// The bytes end before the PNG does.
    EndsEarly,
    /// The bytes start as a PNG, but don't hold a valid one.
    Malformed,
    /// Decoding the image takes more than `limit` bytes, the most its caller
    /// allows.
    PastLimit { limit: usize },
}

impl DecodeFault {
    fn of(error: png::DecodingError, limit: usize) -> Self {
        match error {
            png::DecodingError::LimitsExceeded => Self::PastLimit { limit },
            png::DecodingError::IoError(error)
                if error.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                Self::EndsEarly
            }
            _ => Self::Malformed,
        }
    }
}

impl fmt::Display for DecodeFault {
    /// Says what is wrong as a clause, which goes after the name of the image.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotPng => f.write_str("its bytes aren't a PNG"),
            Self::EndsEarly => f.write_str("its bytes end before its PNG does"),
            Self::Malformed => f.write_str("its PNG is malformed"),
            Self::PastLimit { limit } => {
                write!(f, "it takes more than the {limit} bytes a reader allows it")
            }
        }
    }
}

/// Why a texture can't use an image. The faces it would cover draw
/// untextured, and the image stays in its section for other uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum UnusableTexture {
    /// The image isn't square.
    NotSquare { width: u32, height: u32 },
    /// The image is square, and its side isn't a power of two.
    SideNotPowerOfTwo(u32),
    /// The image doesn't decode.
    DoesntDecode(DecodeFault),
}

impl From<ImageDecodeError> for UnusableTexture {
    fn from(error: ImageDecodeError) -> Self {
        Self::DoesntDecode(error.fault)
    }
}

impl fmt::Display for UnusableTexture {
    /// Says why, as an editor shows it beside the image: "Not square:
    /// 300×200".
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotSquare { width, height } => {
                write!(f, "Not square: {width}×{height}")
            }
            Self::SideNotPowerOfTwo(side) => {
                write!(f, "Side {side} isn't a power of two")
            }
            Self::DoesntDecode(fault) => write!(f, "Doesn't decode: {fault}"),
        }
    }
}

impl std::error::Error for UnusableTexture {}
