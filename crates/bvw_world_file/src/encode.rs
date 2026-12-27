//! Same content, same bytes
//!
//! This module writes the bytes of a world file. [`manifest`], [`json_part`]
//! and [`part_index`] write JSON in one fixed layout, and
//! [`Compression::compress`] compresses a part in one fixed way, so that the
//! same content always gives the same bytes.
//!
//! A writer that writes the same content twice should write the same bytes,
//! so that the objects keep their hashes, the manifest keeps its identity
//! and a running game sees nothing to reload. Undoing back to a saved state,
//! or painting a region back by hand, then gives back the saved bytes. The
//! format itself fixes no layout, so these encoders fix one:
//!
//! - **JSON** has the keys of every object sorted by their UTF-16 code units,
//!   the sort of the [section hash](crate::section_hash), whatever order
//!   `serde_json::Map` keeps, so turning on the `preserve_order` feature of
//!   serde_json changes nothing. Numbers, strings and the other values are
//!   written as serde_json writes them, so an integer above 2^53 keeps every
//!   digit, and the float `1.0` stays `1.0`.
//! - **The manifest and JSON parts** are pretty-printed, two spaces to a
//!   level and a newline at the end, so they read in a diff. **Part
//!   indexes** are compact, since they are fetched whole and read by no one.
//! - **Compression** writes raw DEFLATE at level 6, the level every
//!   committed fixture was written at.
//!
//! The promise holds for one build. A later `serde_json` may write a float
//! with other digits of the same value, and a later `miniz_oxide` may
//! compress the same bytes differently. A changed byte then costs a running
//! game a reload of what changed, never a wrong value.

use serde_json::{Map, Value};

use super::Compression;
use super::section_hash::sorted_keys;

/// The DEFLATE level [`Compression::compress`] writes.
const DEFLATE_LEVEL: u8 = 6;

/// Returns the bytes of a manifest, pretty-printed.
pub fn manifest(manifest: &Map<String, Value>) -> Vec<u8> {
    pretty(manifest)
}

/// Returns the bytes of a part whose encoding is `application/json`, such
/// as a material table or a markers part, pretty-printed and before
/// compression.
pub fn json_part(part: &Map<String, Value>) -> Vec<u8> {
    pretty(part)
}

/// Returns the bytes of a part index, compact.
pub fn part_index(index: &Map<String, Value>) -> Vec<u8> {
    let mut out = Vec::new();
    write_compact(&mut out, &Value::Object(index.clone()));
    out
}

impl Compression {
    /// Returns the bytes of a part as stored, compressed as this compression
    /// says. `deflate` writes DEFLATE at level 6.
    pub fn compress(self, bytes: Vec<u8>) -> Vec<u8> {
        match self {
            Self::None => bytes,
            Self::Deflate => miniz_oxide::deflate::compress_to_vec(&bytes, DEFLATE_LEVEL),
        }
    }
}

fn pretty(object: &Map<String, Value>) -> Vec<u8> {
    let mut out = Vec::new();
    write_pretty(&mut out, &Value::Object(object.clone()), 0);
    out.push(b'\n');
    out
}

/// Writes a value that holds no other value, as serde_json writes it.
fn write_leaf(out: &mut Vec<u8>, value: &Value) {
    serde_json::to_writer(out, value).expect("a JSON value writes to a Vec");
}

fn write_compact(out: &mut Vec<u8>, value: &Value) {
    match value {
        Value::Array(items) => {
            out.push(b'[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                write_compact(out, item);
            }
            out.push(b']');
        }
        Value::Object(map) => {
            out.push(b'{');
            for (i, key) in sorted_keys(map).into_iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                write_leaf(out, &Value::String(key.clone()));
                out.push(b':');
                write_compact(out, &map[key]);
            }
            out.push(b'}');
        }
        leaf => write_leaf(out, leaf),
    }
}

/// Writes `value` as the pretty printer of serde_json does, at `depth` levels
/// of indent: each item on a line of its own, and an empty array or object as
/// `[]` or `{}`.
fn write_pretty(out: &mut Vec<u8>, value: &Value, depth: usize) {
    let newline = |out: &mut Vec<u8>, depth: usize| {
        out.push(b'\n');
        out.extend(std::iter::repeat_n(b' ', depth * 2));
    };
    match value {
        Value::Array(items) if !items.is_empty() => {
            out.push(b'[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                newline(out, depth + 1);
                write_pretty(out, item, depth + 1);
            }
            newline(out, depth);
            out.push(b']');
        }
        Value::Object(map) if !map.is_empty() => {
            out.push(b'{');
            for (i, key) in sorted_keys(map).into_iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                newline(out, depth + 1);
                write_leaf(out, &Value::String(key.clone()));
                out.extend_from_slice(b": ");
                write_pretty(out, &map[key], depth + 1);
            }
            newline(out, depth);
            out.push(b'}');
        }
        other => write_compact(out, other),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Map, Value, json};

    use super::*;

    fn object(value: Value) -> Map<String, Value> {
        match value {
            Value::Object(map) => map,
            _ => panic!("not an object"),
        }
    }

    fn text(bytes: Vec<u8>) -> String {
        String::from_utf8(bytes).unwrap()
    }

    const TABLE: &str =
        "595a5448919c4e9e7f0d2a9aa3c8bace90bf3b6df0e41f2796606c01f75a05e0";
    const REGION: &str =
        "dcb241cc4d76d7b1b33a6dae3f1ae8e5fcddddf2664271abcdb156364ebd5df7";

    #[test]
    fn a_manifest_is_pretty_printed_with_its_keys_sorted_at_every_level() {
        // The first section of the worked example on the envelope page, its
        // keys given out of order.
        let written = manifest(&object(json!({
            "writer": "SomeEditor 2.3",
            "sections": [{
                "required": true,
                "part": { "size": 65, "hash": TABLE },
                "kind": "bvw:materials",
                "id": 1,
                "encoding": "application/json",
                "compression": "none",
            }],
            "region_edge": 64,
            "mygame:title": "The Keep",
            "hash_algorithm": "blake3",
            "format_version": 1,
        })));
        let expected = format!(
            "{{
  \"format_version\": 1,
  \"hash_algorithm\": \"blake3\",
  \"mygame:title\": \"The Keep\",
  \"region_edge\": 64,
  \"sections\": [
    {{
      \"compression\": \"none\",
      \"encoding\": \"application/json\",
      \"id\": 1,
      \"kind\": \"bvw:materials\",
      \"part\": {{
        \"hash\": \"{TABLE}\",
        \"size\": 65
      }},
      \"required\": true
    }}
  ],
  \"writer\": \"SomeEditor 2.3\"
}}
"
        );
        assert_eq!(text(written), expected);
    }

    #[test]
    fn a_json_part_is_pretty_printed_sorting_keys_by_utf_16_and_writing_numbers_as_serde_json_does()
     {
        // U+10000 is the surrogate pair D800 DC00 in UTF-16, so it sorts
        // before U+E000, where UTF-8 (F0 90 80 80 against EE 80 80) puts it
        // after.
        let written = json_part(&object(json!({
            "materials": [{
                "name": "lamp",
                "mygame:\u{e000}": [],
                "mygame:\u{10000}": {},
                "mygame:seed": 9007199254740993u64,
                "light_color": [1.0, 0.6, 0.2],
                "id": 7,
                "emission": -12,
            }],
        })));
        let expected = "{
  \"materials\": [
    {
      \"emission\": -12,
      \"id\": 7,
      \"light_color\": [
        1.0,
        0.6,
        0.2
      ],
      \"mygame:seed\": 9007199254740993,
      \"mygame:\u{10000}\": {},
      \"mygame:\u{e000}\": [],
      \"name\": \"lamp\"
    }
  ]
}
";
        assert_eq!(text(written), expected);
    }

    #[test]
    fn a_part_index_is_compact_with_its_keys_sorted() {
        // The part index of the worked example on the envelope page, with an
        // unknown field on the index and on its entry.
        let written = part_index(&object(json!({
            "parts": [{ "size": 4138, "region": [0, 0, 0], "level": 0, "hash": REGION, "note": "a\"b" }],
            "mygame:built": "by hand",
        })));
        let expected = format!(
            "{{\"mygame:built\":\"by hand\",\"parts\":[{{\"hash\":\"{REGION}\",\"level\":0,\"note\":\"a\\\"b\",\"region\":[0,0,0],\"size\":4138}}]}}"
        );
        assert_eq!(text(written), expected);
    }

    #[test]
    fn recompressing_every_deflate_part_of_the_fixtures_gives_back_its_bytes() {
        use crate::fixtures::{FIXTURES, read_fixture};

        let mut checked = 0;
        for fixture in FIXTURES {
            let files = read_fixture(fixture.name);
            let manifest: Value =
                serde_json::from_slice(&files["manifest.json"]).unwrap();
            for section in manifest["sections"].as_array().unwrap() {
                if section["compression"] != "deflate" {
                    continue;
                }
                let hashes: Vec<String> = match section.get("part") {
                    Some(part) => vec![part["hash"].as_str().unwrap().to_owned()],
                    None => {
                        let index_hash = section["index"]["hash"].as_str().unwrap();
                        let index: Value = serde_json::from_slice(
                            &files[&format!("objects/{index_hash}.json")],
                        )
                        .unwrap();
                        index["parts"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|entry| entry["hash"].as_str().unwrap().to_owned())
                            .collect()
                    }
                };
                for hash in hashes {
                    let stored = &files[&format!("objects/{hash}.bin")];
                    let content = Compression::Deflate
                        .decompress(stored.clone(), usize::MAX)
                        .unwrap();
                    assert_eq!(
                        &Compression::Deflate.compress(content),
                        stored,
                        "part {hash} of the fixture {}",
                        fixture.name
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 0, "no fixture holds a deflate part");
    }

    #[test]
    fn no_compression_stores_the_bytes_as_they_are() {
        assert_eq!(Compression::None.compress(b"stone".to_vec()), b"stone");
    }
}
