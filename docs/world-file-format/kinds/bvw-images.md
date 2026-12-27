# `bvw:images`

Images that any section may name by their part's name, such as the textures of a material in [`bvw:materials`](bvw-materials.md).

| | |
|---|---|
| Keys | `name`: one image per part |
| Encoding | `image/png` |
| Attributes | None |
| Required | Writers write `false`, since the images are only what other sections suggest. |
| Derived | No |

A file holds at most one `bvw:images` section without `sources`, and every grid in the file shares it. A reader that finds two uses neither, with a warning, since a name can't say which of them it means. A later encoding of the images, such as KTX2, comes as a derived section of this kind beside it, as an alternative encoding.

## Content

Each part is one image, named by its part's name under the rules for names in [`envelope.md`](../envelope.md). A name needs no extension, since the encoding already says what the bytes are, though a writer may give one, as in `stone.png` or `trees/oak.png`.

What an image is for is up to the section that names it, and so are any rules it must meet for that use, such as the square images a material's `texture` needs. This page says only what an image is.

## `image/png`

Each part is a PNG image, as the PNG specification (ISO/IEC 15948, W3C) defines it.

- **Any valid PNG.** A reader reads every image as 8-bit RGBA: it expands palettes and greyscale to RGB, reads an image with no alpha as opaque, and narrows 16 bits a channel to 8.
- **Colour.** An image's texels are sRGB, with linear alpha, as glTF's base colour textures are. A reader ignores the colour-space chunks, `gAMA`, `cHRM`, `sRGB` and `iCCP`.
- **No size limit.** The page sets none. A reader may ignore an image it can't hold, such as one larger than it can decode or draw, with a warning, and ignores a part that isn't a valid PNG the same way. Whatever names an ignored image reads as if the section lacked it.
- **Compression.** A writer writes `compression: none`, since a PNG is already compressed. A reader reads any compression the envelope allows.
