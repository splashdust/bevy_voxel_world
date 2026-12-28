//! The section hash, over the RFC 8785 canonical form of a section entry
//!
//! This module computes the section hash of a manifest entry: the BLAKE3 hash
//! of the entry written in the JSON Canonicalization Scheme of RFC 8785, with
//! `id` and the namespaced fields of its top level left out. A derived section
//! records the section hash of each of its sources, so comparing hashes tells
//! from the manifest alone whether it is stale.
//!
//! The canonical form is written here rather than through `serde_json`, for
//! two reasons:
//!
//! - `serde_json::Map` keeps its keys sorted only while the `preserve_order`
//!   feature is off, and any crate in a game can turn that on. Even sorted, it
//!   sorts by UTF-8 bytes, where RFC 8785 sorts by UTF-16 code units.
//! - `serde_json` writes the float `1.0` as `1.0`, where RFC 8785 writes the
//!   number as ECMAScript does, `1`.
//!
//! A float is read by `serde_json`, which can be one unit in the last place
//! off for a long fraction or a large exponent unless `float_roundtrip` is on.
//! The fields format version 1 defines hold no floats, so only a float in an
//! attribute of an owner can be hashed differently from its writer.

use serde_json::{Map, Number, Value};

use super::ObjectHash;

/// Returns the section hash of the section entry `entry`.
pub fn of(entry: &Map<String, Value>) -> ObjectHash {
    ObjectHash::of(hashed_form(entry).as_bytes())
}

/// Returns the bytes the section hash of `entry` is taken over: the canonical
/// form of the entry without `id` and without its namespaced fields.
///
/// Namespaced keys inside `attributes` stay, since they are part of the
/// meaning of the section.
pub(crate) fn hashed_form(entry: &Map<String, Value>) -> String {
    let kept: Map<String, Value> = entry
        .iter()
        .filter(|(key, _)| *key != "id" && !key.contains(':'))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    canonical(&Value::Object(kept))
}

/// Returns `value` in the canonical form of RFC 8785.
pub(crate) fn canonical(value: &Value) -> String {
    let mut out = String::new();
    write_value(&mut out, value);
    out
}

fn write_value(out: &mut String, value: &Value) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(number) => write_number(out, number),
        Value::String(string) => write_string(out, string),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_value(out, item);
            }
            out.push(']');
        }
        Value::Object(map) => {
            let keys = sorted_keys(map);
            out.push('{');
            for (i, key) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_string(out, key);
                out.push(':');
                write_value(out, &map[key]);
            }
            out.push('}');
        }
    }
}

/// Returns the keys of `map` sorted by their UTF-16 code units, as RFC 8785
/// sorts them, whatever order `serde_json::Map` keeps.
pub(crate) fn sorted_keys(map: &Map<String, Value>) -> Vec<&String> {
    let mut keys: Vec<&String> = map.keys().collect();
    keys.sort_by(|a, b| a.encode_utf16().cmp(b.encode_utf16()));
    keys
}

/// Writes a string with the escapes RFC 8785 allows: `"` and `\`, the short
/// forms of five control characters, and `\u00xx` in lowercase hex for the
/// other control characters. Every other character is written as it is.
fn write_string(out: &mut String, string: &str) {
    out.push('"');
    for c in string.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\u{c}' => out.push_str("\\f"),
            '\r' => out.push_str("\\r"),
            c if c < ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Writes a number as ECMAScript turns the nearest double into a string.
///
/// Integers become doubles too, as RFC 8785 says, so an integer past 2^53 is
/// written as the double nearest it. For example, `9007199254740993` is
/// written `9007199254740992`.
fn write_number(out: &mut String, number: &Number) {
    let value = number.as_f64().expect("a JSON number is finite");
    if value == 0.0 {
        out.push('0');
        return;
    }
    if value < 0.0 {
        out.push('-');
    }
    // The JSON formatter rounds ties between shortest decimals to even.
    // Formatting with `{:e}` can round a tie up, changing the section hash.
    let decimal = serde_json::to_string(&value.abs()).unwrap();
    let (mantissa, exponent) = decimal.split_once('e').unwrap_or((&decimal, "0"));
    let point = mantissa.find('.').unwrap_or(mantissa.len());
    let digits = mantissa.replace('.', "");
    let leading = digits.len() - digits.trim_start_matches('0').len();
    let digits = digits.trim_matches('0');
    let k = digits.len() as i32;
    // The value is `0.digits × 10^n`, in the terms of the ECMAScript
    // specification of `Number::toString`.
    let n = exponent.parse::<i32>().unwrap() + point as i32 - leading as i32;
    if k <= n && n <= 21 {
        out.push_str(digits);
        out.extend(std::iter::repeat_n('0', (n - k) as usize));
    } else if 0 < n && n <= 21 {
        out.push_str(&digits[..n as usize]);
        out.push('.');
        out.push_str(&digits[n as usize..]);
    } else if -6 < n && n <= 0 {
        out.push_str("0.");
        out.extend(std::iter::repeat_n('0', (-n) as usize));
        out.push_str(digits);
    } else {
        out.push_str(&digits[..1]);
        if k > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        out.push(if n > 0 { '+' } else { '-' });
        out.push_str(&(n - 1).abs().to_string());
    }
}
