//! Images and material properties
//!
//! This module tests image decoding, texture validation and how readers
//! interpret the properties of material entries.

mod images {
    use bvw_world_file::fixtures::read_fixture;
    use bvw_world_file::images::{
        DecodeFault, ImagesSectionClash, UnusableTexture, decode_png, decode_texture,
        used_section,
    };
    use bvw_world_file::manifest::{
        Manifest, SectionContent, SectionEntry, SectionSource,
    };
    use bvw_world_file::part_index::NameIndex;
    use bvw_world_file::{ObjectHash, ObjectRef};

    /// Room enough for every image of these tests.
    const LIMIT: usize = 1 << 20;

    /// Decodes `bytes`, returning the size and the texels.
    fn decoded(bytes: &[u8]) -> (u32, u32, Vec<u8>) {
        let image = decode_png("test.png", bytes, LIMIT).unwrap();
        (image.width(), image.height(), image.texels().to_vec())
    }

    #[test]
    fn every_colour_type_comes_back_as_8_bit_rgba() {
        let cases: [(&[u8], [u8; 8]); 8] = [
            (&PALETTE_WITH_TRANSPARENCY, [255, 0, 0, 128, 0, 0, 255, 255]),
            (&GREY, [0, 0, 0, 255, 200, 200, 200, 255]),
            (&GREY_4_BIT, [0, 0, 0, 255, 255, 255, 255, 255]),
            (&GREY_WITH_TRANSPARENCY, [0, 0, 0, 255, 200, 200, 200, 0]),
            (&GREY_ALPHA, [10, 10, 10, 20, 250, 250, 250, 0]),
            (&RGB, [1, 2, 3, 255, 4, 5, 6, 255]),
            (
                &RGBA_16_BIT,
                [0x12, 0xab, 0xff, 0x80, 0x00, 0xff, 0x7f, 0x00],
            ),
            (&GREY_16_BIT, [0xff, 0xff, 0xff, 255, 0x01, 0x01, 0x01, 255]),
        ];
        for (bytes, texels) in cases {
            assert_eq!(decoded(bytes), (2, 1, texels.to_vec()));
        }
    }

    #[test]
    fn colour_space_chunks_change_no_texel() {
        for bytes in [
            &RGB_WITH_GAMMA_AND_CHROMATICITIES[..],
            &RGB_WITH_SRGB,
            &RGB_WITH_ICC_PROFILE,
        ] {
            assert_eq!(decoded(bytes), decoded(&RGB));
        }
    }

    #[test]
    fn a_png_past_the_limit_gives_a_decode_error_naming_the_image() {
        // 2 × 1 texels take 8 bytes as RGBA.
        let error = decode_png("stone.png", &RGB, 7).unwrap_err();
        assert_eq!(error.image, "stone.png");
        assert_eq!(error.fault, DecodeFault::PastLimit { limit: 7 });
        assert_eq!(
            error.to_string(),
            "Image \"stone.png\" doesn't decode: it takes more than the 7 bytes a \
             reader allows it"
        );
        assert!(decode_png("stone.png", &RGB, 8).is_ok());
    }

    #[test]
    fn a_huge_image_in_a_small_part_fails_at_the_limit_without_allocating_it() {
        let mut huge = Vec::new();
        let mut encoder = png::Encoder::new(&mut huge, 1 << 15, 1 << 15);
        encoder.set_color(png::ColorType::Grayscale);
        encoder.set_depth(png::BitDepth::One);
        let mut writer = encoder.write_header().unwrap();
        let rows = vec![0; (1 << 15) * (1 << 12)];
        writer.write_image_data(&rows).unwrap();
        writer.finish().unwrap();
        assert!(huge.len() < 1 << 20);
        assert_eq!(
            decode_png("huge.png", &huge, 64 << 20).unwrap_err().fault,
            DecodeFault::PastLimit { limit: 64 << 20 }
        );
    }

    #[test]
    fn bytes_that_aren_t_a_whole_valid_png_say_why() {
        let mut corrupt = RGB.to_vec();
        corrupt[30] ^= 0xff; // the IHDR's checksum
        let cases: [(&[u8], DecodeFault); 4] = [
            (b"GIF89a", DecodeFault::NotPng),
            (&[], DecodeFault::NotPng),
            (&RGB[..40], DecodeFault::EndsEarly),
            (&corrupt, DecodeFault::Malformed),
        ];
        for (bytes, fault) in cases {
            let error = decode_png("bad.png", bytes, LIMIT).unwrap_err();
            assert_eq!((error.image.as_str(), error.fault), ("bad.png", fault));
        }
    }

    /// Encodes an opaque black RGB PNG of `width` × `height`.
    fn black(width: u32, height: u32) -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut encoder = png::Encoder::new(&mut bytes, width, height);
        encoder.set_color(png::ColorType::Rgb);
        let mut writer = encoder.write_header().unwrap();
        writer
            .write_image_data(&vec![0; (width * height * 3) as usize])
            .unwrap();
        writer.finish().unwrap();
        bytes
    }

    #[test]
    fn a_texture_uses_a_square_image_whose_side_is_a_power_of_two() {
        for side in [1, 2, 16, 256] {
            let image = decode_texture("ok.png", &black(side, side), LIMIT).unwrap();
            assert_eq!((image.width(), image.height()), (side, side));
        }
    }

    #[test]
    fn a_texture_can_t_use_an_image_that_isn_t_square_has_an_odd_side_or_doesn_t_decode()
    {
        let cases = [
            (
                black(300, 200),
                UnusableTexture::NotSquare {
                    width: 300,
                    height: 200,
                },
            ),
            (
                black(16, 32),
                UnusableTexture::NotSquare {
                    width: 16,
                    height: 32,
                },
            ),
            (black(300, 300), UnusableTexture::SideNotPowerOfTwo(300)),
            (
                b"GIF".to_vec(),
                UnusableTexture::DoesntDecode(DecodeFault::NotPng),
            ),
        ];
        for (bytes, reason) in cases {
            assert_eq!(
                decode_texture("odd.png", &bytes, LIMIT).unwrap_err(),
                reason
            );
        }
    }

    #[test]
    fn any_valid_png_decodes_whatever_its_shape() {
        let image = decode_png("wide.png", &black(300, 200), LIMIT).unwrap();
        assert_eq!((image.width(), image.height()), (300, 200));
        assert_eq!(image.texels().len(), 300 * 200 * 4);
        assert_eq!(
            image.check_texture(),
            Err(UnusableTexture::NotSquare {
                width: 300,
                height: 200
            })
        );
    }

    #[test]
    fn every_image_of_the_fixtures_decodes_and_a_texture_can_use_it() {
        for fixture in ["images", "material-looks"] {
            let files = read_fixture(fixture);
            let manifest = Manifest::parse(&files["manifest.json"]).unwrap();
            let section = used_section(&manifest).unwrap().unwrap();
            let SectionContent::Keyed { index, .. } = section.content() else {
                panic!("{fixture}: the images are unkeyed");
            };
            let index = NameIndex::parse(&files[&index.index_path()]).unwrap();
            assert!(!index.is_empty());
            for (name, part) in index.parts() {
                let image =
                    decode_texture(name, &files[&part.part_path()], LIMIT).unwrap();
                assert_eq!((image.width(), image.height()), (2, 2), "{fixture}: {name}");
            }
        }
    }

    /// A manifest of a section of `kind` for each of `sections`, with the
    /// `sources` of the section ID beside it, if any.
    fn manifest(sections: &[(&str, Option<u64>)]) -> Manifest {
        let mut manifest = Manifest::new(32).unwrap();
        for (id, (kind, source)) in (1..).zip(sections) {
            let index = ObjectRef {
                hash: ObjectHash::of(&[id as u8]),
                size: 1,
            };
            let content = SectionContent::Keyed {
                keys: "name".into(),
                layout: "flat".into(),
                index,
            };
            let mut entry =
                SectionEntry::new(id, *kind, "image/png", "none", false, content);
            if let Some(source) = source {
                entry
                    .set_sources(vec![SectionSource::new(*source, ObjectHash::of(b"x"))]);
            }
            manifest.push_section(entry).unwrap();
        }
        manifest
    }

    #[test]
    fn a_reader_uses_the_one_images_section_without_sources() {
        let none = manifest(&[("mygame:images", None)]);
        assert_eq!(used_section(&none), Ok(None));
        let one = manifest(&[("bvw:images", None), ("bvw:images", Some(1))]);
        assert_eq!(used_section(&one).unwrap().map(|entry| entry.id()), Some(1));
    }

    #[test]
    fn a_reader_uses_neither_of_two_images_sections_with_a_warning() {
        let two = manifest(&[
            ("bvw:images", None),
            ("bvw:materials", None),
            ("bvw:images", None),
        ]);
        let clash = used_section(&two).unwrap_err();
        assert_eq!(
            clash,
            ImagesSectionClash {
                sections: vec![1, 3]
            }
        );
    }

    /// A 2 × 1, 1-bit palette of red and blue, red half clear.
    const PALETTE_WITH_TRANSPARENCY: [u8; 98] = [
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49,
        0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x01, 0x03,
        0x00, 0x00, 0x00, 0xce, 0xec, 0xed, 0xc9, 0x00, 0x00, 0x00, 0x06, 0x50, 0x4c,
        0x54, 0x45, 0xff, 0x00, 0x00, 0x00, 0x00, 0xff, 0x6c, 0xa1, 0xfd, 0x8e, 0x00,
        0x00, 0x00, 0x01, 0x74, 0x52, 0x4e, 0x53, 0x80, 0xad, 0x5e, 0x5b, 0x46, 0x00,
        0x00, 0x00, 0x0a, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0x70, 0x00, 0x00,
        0x00, 0x42, 0x00, 0x41, 0x84, 0xbf, 0x8e, 0x62, 0x00, 0x00, 0x00, 0x00, 0x49,
        0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    ];
    /// A 2 × 1, 8-bit grey: black and 200.
    const GREY: [u8; 68] = [
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49,
        0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x08, 0x00,
        0x00, 0x00, 0x00, 0xd1, 0x49, 0x20, 0x56, 0x00, 0x00, 0x00, 0x0b, 0x49, 0x44,
        0x41, 0x54, 0x78, 0xda, 0x63, 0x60, 0x38, 0x01, 0x00, 0x00, 0xcb, 0x00, 0xc9,
        0xfa, 0x6c, 0xb4, 0x8b, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae,
        0x42, 0x60, 0x82,
    ];
    /// A 2 × 1, 4-bit grey: black and white.
    const GREY_4_BIT: [u8; 67] = [
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49,
        0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x04, 0x00,
        0x00, 0x00, 0x00, 0x14, 0xb9, 0xcd, 0x57, 0x00, 0x00, 0x00, 0x0a, 0x49, 0x44,
        0x41, 0x54, 0x78, 0xda, 0x63, 0xe0, 0x07, 0x00, 0x00, 0x11, 0x00, 0x10, 0x04,
        0xe4, 0x39, 0x6d, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42,
        0x60, 0x82,
    ];
    /// A 2 × 1, 8-bit grey whose 200 is clear by its tRNS.
    const GREY_WITH_TRANSPARENCY: [u8; 82] = [
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49,
        0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x08, 0x00,
        0x00, 0x00, 0x00, 0xd1, 0x49, 0x20, 0x56, 0x00, 0x00, 0x00, 0x02, 0x74, 0x52,
        0x4e, 0x53, 0x00, 0xc8, 0xe3, 0x2c, 0x87, 0xba, 0x00, 0x00, 0x00, 0x0b, 0x49,
        0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0x60, 0x38, 0x01, 0x00, 0x00, 0xcb, 0x00,
        0xc9, 0xfa, 0x6c, 0xb4, 0x8b, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44,
        0xae, 0x42, 0x60, 0x82,
    ];
    /// A 2 × 1, 8-bit grey with alpha.
    const GREY_ALPHA: [u8; 70] = [
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49,
        0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x08, 0x04,
        0x00, 0x00, 0x00, 0x5e, 0x2b, 0xb7, 0x01, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x44,
        0x41, 0x54, 0x78, 0xda, 0x63, 0xe0, 0x12, 0xf9, 0xc5, 0x00, 0x00, 0x02, 0x5d,
        0x01, 0x19, 0xa5, 0x75, 0xf8, 0x85, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e,
        0x44, 0xae, 0x42, 0x60, 0x82,
    ];
    /// A 2 × 1, 8-bit RGB.
    const RGB: [u8; 72] = [
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49,
        0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02,
        0x00, 0x00, 0x00, 0x7b, 0x40, 0xe8, 0xdd, 0x00, 0x00, 0x00, 0x0f, 0x49, 0x44,
        0x41, 0x54, 0x78, 0xda, 0x63, 0x60, 0x64, 0x62, 0x66, 0x61, 0x65, 0x03, 0x00,
        0x00, 0x3f, 0x00, 0x16, 0x98, 0xc1, 0x68, 0x13, 0x00, 0x00, 0x00, 0x00, 0x49,
        0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    ];
    /// A 2 × 1, 16-bit RGBA.
    const RGBA_16_BIT: [u8; 83] = [
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49,
        0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x10, 0x06,
        0x00, 0x00, 0x00, 0xa4, 0xb2, 0xa3, 0xc9, 0x00, 0x00, 0x00, 0x1a, 0x49, 0x44,
        0x41, 0x54, 0x78, 0xda, 0x63, 0x10, 0x32, 0x59, 0x7d, 0xf6, 0xff, 0xff, 0x06,
        0x06, 0x86, 0xff, 0xff, 0x19, 0xea, 0xff, 0x33, 0x30, 0x00, 0x00, 0x45, 0xd5,
        0x07, 0xb9, 0x4a, 0x30, 0xbd, 0xab, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e,
        0x44, 0xae, 0x42, 0x60, 0x82,
    ];
    /// A 2 × 1, 16-bit grey.
    const GREY_16_BIT: [u8; 70] = [
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49,
        0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x10, 0x00,
        0x00, 0x00, 0x00, 0x81, 0xd9, 0xfc, 0x15, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x44,
        0x41, 0x54, 0x78, 0xda, 0x63, 0xf8, 0xcf, 0xc0, 0xf8, 0x1f, 0x00, 0x05, 0x02,
        0x02, 0x00, 0x60, 0x83, 0x09, 0x4a, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e,
        0x44, 0xae, 0x42, 0x60, 0x82,
    ];
    /// A `RGB` with a `gAMA` of 1.0 and odd `cHRM`.
    const RGB_WITH_GAMMA_AND_CHROMATICITIES: [u8; 132] = [
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49,
        0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02,
        0x00, 0x00, 0x00, 0x7b, 0x40, 0xe8, 0xdd, 0x00, 0x00, 0x00, 0x04, 0x67, 0x41,
        0x4d, 0x41, 0x00, 0x01, 0x86, 0xa0, 0x31, 0xe8, 0x96, 0x5f, 0x00, 0x00, 0x00,
        0x20, 0x63, 0x48, 0x52, 0x4d, 0x00, 0x00, 0x7a, 0x26, 0x00, 0x00, 0x80, 0x84,
        0x00, 0x00, 0xfa, 0x00, 0x00, 0x00, 0x80, 0xe8, 0x00, 0x00, 0x75, 0x30, 0x00,
        0x00, 0xea, 0x60, 0x00, 0x00, 0x3a, 0x98, 0x00, 0x00, 0x17, 0x70, 0x9c, 0xba,
        0x51, 0x3c, 0x00, 0x00, 0x00, 0x0f, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63,
        0x60, 0x64, 0x62, 0x66, 0x61, 0x65, 0x03, 0x00, 0x00, 0x3f, 0x00, 0x16, 0x98,
        0xc1, 0x68, 0x13, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42,
        0x60, 0x82,
    ];
    /// A `RGB` with an `sRGB` chunk.
    const RGB_WITH_SRGB: [u8; 85] = [
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49,
        0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02,
        0x00, 0x00, 0x00, 0x7b, 0x40, 0xe8, 0xdd, 0x00, 0x00, 0x00, 0x01, 0x73, 0x52,
        0x47, 0x42, 0x00, 0xae, 0xce, 0x1c, 0xe9, 0x00, 0x00, 0x00, 0x0f, 0x49, 0x44,
        0x41, 0x54, 0x78, 0xda, 0x63, 0x60, 0x64, 0x62, 0x66, 0x61, 0x65, 0x03, 0x00,
        0x00, 0x3f, 0x00, 0x16, 0x98, 0xc1, 0x68, 0x13, 0x00, 0x00, 0x00, 0x00, 0x49,
        0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    ];
    /// A `RGB` with an `iCCP` chunk.
    const RGB_WITH_ICC_PROFILE: [u8; 117] = [
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49,
        0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02,
        0x00, 0x00, 0x00, 0x7b, 0x40, 0xe8, 0xdd, 0x00, 0x00, 0x00, 0x21, 0x69, 0x43,
        0x43, 0x50, 0x6f, 0x64, 0x64, 0x00, 0x00, 0x78, 0x9c, 0xcb, 0xcb, 0x2f, 0x51,
        0x28, 0x4a, 0x4d, 0xcc, 0xc9, 0xa9, 0x54, 0x48, 0x54, 0x28, 0x28, 0xca, 0x4f,
        0xcb, 0xcc, 0x49, 0x05, 0x00, 0x4e, 0xe9, 0x07, 0x8d, 0x6c, 0x12, 0xf9, 0xbc,
        0x00, 0x00, 0x00, 0x0f, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0x60, 0x64,
        0x62, 0x66, 0x61, 0x65, 0x03, 0x00, 0x00, 0x3f, 0x00, 0x16, 0x98, 0xc1, 0x68,
        0x13, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    ];
}

mod readings {
    use bvw_world_file::Compression;
    use bvw_world_file::field::FoundValue;
    use bvw_world_file::fixtures::read_fixture;
    use bvw_world_file::manifest::{Manifest, SectionContent};
    use bvw_world_file::material_properties::{
        Draw, FaceImageNames, LightFilter, Translucency, WHITE,
    };
    use bvw_world_file::materials::{MaterialEntry, MaterialReading, MaterialTable};
    use serde_json::{Value, json};

    /// Reads one entry, named "m", with `fields` besides its ID and name.
    fn entry(fields: Value) -> MaterialEntry {
        let mut entry = json!({ "id": 0, "name": "m" });
        entry
            .as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        let table = json!({ "materials": [entry] }).to_string();
        let table = MaterialTable::parse(table.as_bytes()).unwrap();
        table.entries()[0].clone()
    }

    fn found(value: Value) -> FoundValue {
        FoundValue::new(&value)
    }

    fn names(
        top: Option<&str>,
        sides: Option<&str>,
        bottom: Option<&str>,
    ) -> FaceImageNames {
        FaceImageNames {
            top: top.map(Into::into),
            sides: sides.map(Into::into),
            bottom: bottom.map(Into::into),
        }
    }

    mod texture {
        use super::*;

        #[test]
        fn each_face_class_takes_its_own_image_or_all_s() {
            let cases = [
                (json!({}), names(None, None, None)),
                (
                    json!({ "all": "a" }),
                    names(Some("a"), Some("a"), Some("a")),
                ),
                (
                    json!({ "all": "a", "top": "t" }),
                    names(Some("t"), Some("a"), Some("a")),
                ),
                (
                    json!({ "top": "t", "sides": "s", "bottom": "b", "all": "a" }),
                    names(Some("t"), Some("s"), Some("b")),
                ),
                (json!({ "sides": "s" }), names(None, Some("s"), None)),
            ];
            for (texture, read) in cases {
                let material = entry(json!({ "texture": texture }));
                assert_eq!(material.texture(), read, "{texture}");
                assert_eq!(material.readings(), [], "{texture}");
            }
        }

        #[test]
        fn absent_every_face_draws_untextured() {
            let material = entry(json!({}));
            assert_eq!(material.texture(), names(None, None, None));
            assert_eq!(material.readings(), []);
        }

        #[test]
        fn a_texture_that_isn_t_an_object_is_ignored_with_a_warning() {
            let material = entry(json!({ "texture": "stone.png" }));
            assert_eq!(material.texture(), names(None, None, None));
            assert_eq!(
                material.readings(),
                [MaterialReading::TextureIgnored {
                    material: "m".into(),
                    written: found(json!("stone.png")),
                }]
            );
        }

        #[test]
        fn a_field_that_isn_t_a_string_leaves_its_own_faces_untextured() {
            let material =
                entry(json!({ "texture": { "all": "a", "top": 5, "bottom": null } }));
            assert_eq!(material.texture(), names(None, Some("a"), None));
            assert_eq!(
                material.readings(),
                [
                    MaterialReading::TextureFaceIgnored {
                        material: "m".into(),
                        field: "texture.top",
                        written: found(json!(5)),
                    },
                    MaterialReading::TextureFaceIgnored {
                        material: "m".into(),
                        field: "texture.bottom",
                        written: found(json!(null)),
                    },
                ]
            );
        }

        #[test]
        fn an_all_that_isn_t_a_string_leaves_classes_without_their_own_untextured() {
            let material = entry(json!({ "texture": { "all": ["a"], "top": "t" } }));
            assert_eq!(material.texture(), names(Some("t"), None, None));
            assert_eq!(
                material.readings(),
                [MaterialReading::TextureFaceIgnored {
                    material: "m".into(),
                    field: "texture.all",
                    written: found(json!(["a"])),
                }]
            );
        }

        #[test]
        fn unknown_and_namespaced_fields_are_ignored_quietly() {
            let material = entry(json!({
                "texture": { "all": "a", "front": 3, "mygame:normal": "n.png" }
            }));
            assert_eq!(material.texture(), names(Some("a"), Some("a"), Some("a")));
            assert_eq!(material.readings(), []);
        }
    }

    mod base_color {
        use super::*;

        #[test]
        fn absent_it_reads_as_white() {
            assert_eq!(entry(json!({})).base_color(), [1.0, 1.0, 1.0, 1.0]);
            assert_eq!(WHITE, [1.0, 1.0, 1.0, 1.0]);
        }

        #[test]
        fn three_components_read_with_an_alpha_of_1_and_four_as_written() {
            let cases = [
                (json!([0.25, 0.5, 0.75]), [0.25, 0.5, 0.75, 1.0]),
                (json!([0.25, 0.5, 0.75, 0.125]), [0.25, 0.5, 0.75, 0.125]),
                (json!([0, 1, 0, 0]), [0.0, 1.0, 0.0, 0.0]),
            ];
            for (color, read) in cases {
                let material = entry(json!({ "base_color": color }));
                assert_eq!(material.base_color(), read);
                assert_eq!(material.readings(), []);
            }
        }

        #[test]
        fn a_component_outside_0_to_1_is_clamped_with_a_warning() {
            let material = entry(json!({ "base_color": [1.5, -0.5, 0.5, 2] }));
            assert_eq!(material.base_color(), [1.0, 0.0, 0.5, 1.0]);
            assert_eq!(
                material.readings(),
                [MaterialReading::BaseColorClamped {
                    material: "m".into(),
                    written: found(json!([1.5, -0.5, 0.5, 2])),
                    read: [1.0, 0.0, 0.5, 1.0],
                }]
            );
        }

        #[test]
        fn a_value_that_isn_t_three_or_four_finite_numbers_reads_as_white() {
            for color in [
                json!("red"),
                json!([1, 0]),
                json!([1, 0, 0, 1, 1]),
                json!([1, "0", 0]),
                json!({ "r": 1 }),
            ] {
                let material = entry(json!({ "base_color": color }));
                assert_eq!(material.base_color(), [1.0, 1.0, 1.0, 1.0], "{color}");
                assert_eq!(
                    material.readings(),
                    [MaterialReading::BaseColorIgnored {
                        material: "m".into(),
                        written: found(color),
                    }]
                );
            }
        }
    }

    mod translucency {
        use super::*;

        const CLEAR: LightFilter = LightFilter {
            dim: 0.0,
            color: [1.0, 1.0, 1.0],
        };

        /// The table of defaults by `draw` on the page, written out from it.
        #[test]
        fn a_draw_alone_takes_every_other_field_from_the_page_s_table() {
            let cases = [
                ("cutout", Draw::Cutout, [true, false, true, true]),
                ("blended", Draw::Blended, [false, true, false, true]),
                ("multiplied", Draw::Multiplied, [false, false, false, true]),
            ];
            for (name, draw, [inner_faces, back_faces, casts_ao, takes_ao]) in cases {
                let material = entry(json!({ "translucency": { "draw": name } }));
                let read = Translucency {
                    draw,
                    inner_faces,
                    back_faces,
                    casts_ao,
                    takes_ao,
                    light_filter: CLEAR,
                };
                assert_eq!(material.translucency(), Some(read), "{name}");
                assert_eq!(Translucency::defaults(draw), read);
                assert_eq!((Draw::named(name), draw.name()), (Some(draw), name));
                assert_eq!(material.readings(), []);
            }
        }

        #[test]
        fn absent_the_material_is_opaque() {
            let material = entry(json!({}));
            assert_eq!(material.translucency(), None);
            assert_eq!(material.light_filter(), None);
        }

        #[test]
        fn the_entry_s_fields_override_the_defaults() {
            let material = entry(json!({ "translucency": {
                "draw": "blended", "inner_faces": true, "back_faces": false,
                "casts_ao": true, "takes_ao": false,
                "light_filter": { "dim": 2.5, "color": [0.5, 0.25, 0] },
            } }));
            let filter = LightFilter {
                dim: 2.5,
                color: [1.0, 0.5, 0.0],
            };
            assert_eq!(
                material.translucency(),
                Some(Translucency {
                    draw: Draw::Blended,
                    inner_faces: true,
                    back_faces: false,
                    casts_ao: true,
                    takes_ao: false,
                    light_filter: filter,
                })
            );
            assert_eq!(material.light_filter(), Some(filter));
            assert_eq!(
                material.light_filter_as_written(),
                Some(&json!({ "dim": 2.5, "color": [0.5, 0.25, 0] }))
            );
            assert_eq!(material.readings(), []);
        }

        #[test]
        fn a_translucency_that_isn_t_an_object_reads_as_opaque_with_a_warning() {
            let material = entry(json!({ "translucency": "glass" }));
            assert_eq!(material.translucency(), None);
            assert_eq!(material.light_filter_as_written(), None);
            assert_eq!(
                material.readings(),
                [MaterialReading::TranslucencyIgnored {
                    material: "m".into(),
                    written: found(json!("glass")),
                }]
            );
        }

        #[test]
        fn a_missing_or_unknown_draw_drops_all_of_translucency() {
            let cases = [
                (json!({ "casts_ao": 1, "light_filter": 3 }), None),
                (
                    json!({ "draw": "frosted", "casts_ao": 1 }),
                    Some(json!("frosted")),
                ),
                (json!({ "draw": 1 }), Some(json!(1))),
                (json!({ "draw": "Cutout" }), Some(json!("Cutout"))),
            ];
            for (translucency, written) in cases {
                let material = entry(json!({ "translucency": translucency }));
                assert_eq!(material.translucency(), None, "{translucency}");
                assert_eq!(material.light_filter(), None);
                assert_eq!(
                    material.readings(),
                    [MaterialReading::DrawUnknown {
                        material: "m".into(),
                        written: written.map(found),
                    }]
                );
            }
        }

        #[test]
        fn a_bad_flag_reads_as_its_draw_s_default_while_the_rest_stands() {
            let material = entry(json!({ "translucency": {
                "draw": "cutout", "inner_faces": "yes", "back_faces": true,
                "casts_ao": 0, "light_filter": { "dim": 1 },
            } }));
            let mut read = Translucency::defaults(Draw::Cutout);
            read.back_faces = true;
            read.light_filter.dim = 1.0;
            assert_eq!(material.translucency(), Some(read));
            assert_eq!(
                material.readings(),
                [
                    MaterialReading::TranslucencyFlagIgnored {
                        material: "m".into(),
                        field: "translucency.inner_faces",
                        written: found(json!("yes")),
                        read: true,
                    },
                    MaterialReading::TranslucencyFlagIgnored {
                        material: "m".into(),
                        field: "translucency.casts_ao",
                        written: found(json!(0)),
                        read: true,
                    },
                ]
            );
        }

        /// Reads the light filter of a `blended` material whose
        /// `light_filter` is `filter`.
        fn filter(filter: Value) -> (LightFilter, Vec<MaterialReading>) {
            let material = entry(json!({
                "translucency": { "draw": "blended", "light_filter": filter }
            }));
            assert_eq!(material.light_filter_as_written(), Some(&filter));
            (material.light_filter().unwrap(), material.readings())
        }

        #[test]
        fn a_light_filter_absent_or_empty_is_clear() {
            let material = entry(json!({ "translucency": { "draw": "multiplied" } }));
            assert_eq!(material.light_filter(), Some(CLEAR));
            assert_eq!(material.light_filter_as_written(), None);
            assert_eq!(filter(json!({})), (CLEAR, vec![]));
        }

        #[test]
        fn a_light_filter_that_isn_t_an_object_is_clear_with_a_warning() {
            let reading = MaterialReading::LightFilterIgnored {
                material: "m".into(),
                written: found(json!([1, 1, 1])),
            };
            assert_eq!(filter(json!([1, 1, 1])), (CLEAR, vec![reading]));
        }

        #[test]
        fn dim_reads_as_0_or_more() {
            let dim = |dim: f32| LightFilter { dim, ..CLEAR };
            assert_eq!(filter(json!({ "dim": 0 })), (dim(0.0), vec![]));
            assert_eq!(filter(json!({ "dim": 40 })), (dim(40.0), vec![]));
            assert_eq!(
                filter(json!({ "dim": -2 })),
                (
                    dim(0.0),
                    vec![MaterialReading::DimNegative {
                        material: "m".into(),
                        written: -2.0,
                    }]
                )
            );
            assert_eq!(
                filter(json!({ "dim": "lots", "color": [0, 1, 0] })),
                (
                    LightFilter {
                        dim: 0.0,
                        color: [0.0, 1.0, 0.0],
                    },
                    vec![MaterialReading::DimIgnored {
                        material: "m".into(),
                        written: found(json!("lots")),
                    }]
                )
            );
        }

        #[test]
        fn a_filter_colour_is_scaled_as_light_color_is() {
            let color = |color: [f32; 3]| LightFilter { color, ..CLEAR };
            let cases = [
                (json!([0.8, 0.9, 1.0]), [0.8, 0.9, 1.0]),
                (json!([0.5, 0.25, 0]), [1.0, 0.5, 0.0]),
                (json!([4, 2, 1]), [1.0, 0.5, 0.25]),
                (json!([0, 0, 0]), [0.0, 0.0, 0.0]),
            ];
            for (written, read) in cases {
                assert_eq!(filter(json!({ "color": written })), (color(read), vec![]));
            }
            assert_eq!(
                filter(json!({ "color": [2, -1, 0.5] })),
                (
                    color([1.0, 0.0, 0.25]),
                    vec![MaterialReading::FilterColorNegative {
                        material: "m".into(),
                        written: [2.0, -1.0, 0.5],
                        read: [1.0, 0.0, 0.25],
                    }]
                )
            );
            for bad in [json!("blue"), json!([1, 1]), json!([1, 1, 1, 1])] {
                assert_eq!(
                    filter(json!({ "dim": 1, "color": bad })),
                    (
                        LightFilter {
                            dim: 1.0,
                            color: [1.0, 1.0, 1.0],
                        },
                        vec![MaterialReading::FilterColorIgnored {
                            material: "m".into(),
                            written: found(bad.clone()),
                        }]
                    )
                );
            }
        }

        #[test]
        fn unknown_and_namespaced_fields_are_ignored_quietly() {
            let material = entry(json!({ "translucency": {
                "draw": "cutout", "refraction": 1.3, "mygame:sound": "glass",
                "light_filter": { "scatter": 2, "mygame:x": 1 },
            } }));
            assert_eq!(
                material.translucency(),
                Some(Translucency::defaults(Draw::Cutout))
            );
            assert_eq!(material.readings(), []);
        }
    }

    /// Reads the material table of the fixture `name`, with its bytes.
    fn fixture_table(name: &str) -> (MaterialTable, Vec<u8>) {
        let files = read_fixture(name);
        let manifest = Manifest::parse(&files["manifest.json"]).unwrap();
        let entry = manifest
            .sections()
            .iter()
            .find(|entry| entry.kind() == "bvw:materials")
            .unwrap();
        let SectionContent::Unkeyed(part) = entry.content() else {
            panic!("the material table is keyed");
        };
        let compression = Compression::named(entry.compression()).unwrap();
        let stored = files[&part.part_path()].clone();
        let bytes = compression.decompress(stored, usize::MAX).unwrap();
        (MaterialTable::parse(&bytes).unwrap(), bytes)
    }

    #[test]
    fn the_material_properties_fixture_reads_as_its_entries_suggest() {
        let (table, _) = fixture_table("material-looks");
        assert_eq!(table.readings(), []);
        let material = |name: &str| {
            table
                .entries()
                .iter()
                .find(|entry| entry.name() == name)
                .unwrap()
                .clone()
        };

        let stone = material("stone");
        assert_eq!(stone.texture(), names(None, None, None));
        assert_eq!(stone.base_color(), [0.5, 0.5, 0.5, 1.0]);
        assert_eq!(stone.translucency(), None);

        let grass = material("grass");
        let dirt = Some("dirt.png");
        assert_eq!(grass.texture(), names(Some("grass.png"), dirt, dirt));
        assert_eq!(grass.base_color(), WHITE);

        let leaves = material("leaves");
        let leaf = Some("leaves.png");
        assert_eq!(leaves.texture(), names(leaf, leaf, leaf));
        assert_eq!(leaves.base_color(), [0.6, 0.9, 0.5, 1.0]);
        let mut cutout = Translucency::defaults(Draw::Cutout);
        cutout.light_filter.dim = 1.0;
        assert_eq!(leaves.translucency(), Some(cutout));

        let glass = material("glass");
        assert_eq!(glass.base_color(), [0.8, 0.9, 1.0, 0.25]);
        let mut blended = Translucency::defaults(Draw::Blended);
        blended.back_faces = false;
        blended.light_filter.color = [0.8, 0.9, 1.0];
        assert_eq!(glass.translucency(), Some(blended));

        let stained = material("stained glass");
        assert_eq!(stained.base_color(), [1.0, 0.2, 0.2, 0.8]);
        assert_eq!(
            stained.translucency(),
            Some(Translucency::defaults(Draw::Multiplied))
        );
        assert_eq!(
            (stained.emission(), stained.light_color()),
            (Some(6.0), Some([1.0, 0.2, 0.2]))
        );
    }

    #[test]
    fn a_table_of_odd_property_values_encodes_back_to_the_same_content() {
        let table = json!({ "materials": [
            { "id": 0, "name": "odd", "texture": { "all": 3, "top": "t", "mygame:x": 1 },
              "base_color": [2, -1, 0.5, 9], "emission": 40, "light_color": [-1, 2, 0],
              "translucency": { "draw": "cutout", "casts_ao": "no",
                                "light_filter": { "dim": -3, "color": "red" } } },
            { "id": 1, "name": "worse", "texture": "x.png", "base_color": "red",
              "translucency": { "draw": "frosted", "inner_faces": 2 } },
            { "id": 2, "name": "worst", "translucency": [1],
              "base_color": { "r": 1 } },
        ] });
        let parsed = MaterialTable::parse(table.to_string().as_bytes()).unwrap();
        assert!(!parsed.readings().is_empty());
        let written: Value = serde_json::from_slice(&parsed.to_bytes()).unwrap();
        assert_eq!(written, table);
        let again = MaterialTable::parse(&parsed.to_bytes()).unwrap();
        assert_eq!(again, parsed);
        assert_eq!(again.to_bytes(), parsed.to_bytes());
    }
}
