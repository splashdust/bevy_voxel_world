//! Bad fields and bad JSON
//!
//! This module holds the pieces that the reasons and reports of the crate
//! share: [`BadField`], a field of a record that is missing or holds the
//! wrong thing, and [`JsonError`], the JSON of a whole object that doesn't
//! parse. Every reason the crate gives for refusing a file, every content
//! report and every decode error is a typed value, whose `Display` is a
//! sentence for the user of an editor. That sentence names the record and
//! the field once, as in "Material \"stone\": its `id` is missing". The
//! `Display` of each piece here is the clause after the name.
//!
//! A record named by its place, such as the third marker of a part, keeps
//! the place from 0, as the array indexes it, and says it from 1, as in
//! "marker number 3".

use std::fmt;
use std::hash::{Hash, Hasher};

use serde_json::Value;

/// Every integer up to this limit has its own exact value in a JSON reader
/// that stores numbers as doubles.
pub(crate) const MAX_ID_OR_SIZE: u64 = (1 << 53) - 1;

/// A field of a record that is missing, or that holds something other than
/// what the format allows there.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BadField {
    /// The field, as its key is written, with a `.` between the keys of a
    /// nested field, such as `index.hash`.
    pub field: &'static str,
    /// What the field should hold.
    pub expected: Expected,
    /// What the field holds, or `None` when the record lacks it.
    pub found: Option<FoundValue>,
}

impl BadField {
    /// The field `field` that the record lacks.
    pub fn missing(field: &'static str, expected: Expected) -> Self {
        Self {
            field,
            expected,
            found: None,
        }
    }

    /// The field `field`, missing when `found` is `None`, and otherwise
    /// holding `found` where it should hold what `expected` says.
    pub fn new(field: &'static str, expected: Expected, found: Option<&Value>) -> Self {
        Self {
            field,
            expected,
            found: found.map(FoundValue::new),
        }
    }
}

impl fmt::Display for BadField {
    /// Says "its `field` is missing", or "its `field` is `5`, which isn't a
    /// string": a clause, which goes after the name of the record.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let field = self.field;
        match &self.found {
            None => write!(f, "its `{field}` is missing"),
            Some(found) => write!(
                f,
                "its `{field}` is `{found}`, which isn't {}",
                self.expected
            ),
        }
    }
}

/// What a field should hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Expected {
    /// A JSON string.
    String,
    /// An integer of 0 or more that fits a `u64`.
    NonNegativeInteger,
    /// An integer of 1 or more that fits a `u64`.
    PositiveInteger,
    /// A section ID or object size from 0 to 2^53 − 1.
    IdOrSize,
    /// `true` or `false`.
    Boolean,
    /// A JSON object.
    Object,
    /// A JSON array.
    Array,
    /// A BLAKE3 hash, as 64 lowercase hex digits.
    Hash,
    /// A `region_edge`: a power of two of at least 32.
    RegionEdge,
    /// A material ID: an integer from 0 to 4294967295.
    MaterialId,
    /// A LOD level: an integer from 0 to 30.
    Level,
    /// An array of two integers, each fitting an `i32`.
    TwoIntegers,
    /// An array of three integers, each fitting an `i32`.
    ThreeIntegers,
    /// An array of three finite numbers.
    ThreeFiniteNumbers,
    /// An array of four finite numbers.
    FourFiniteNumbers,
    /// A UUID, hyphenated and lowercase.
    Uuid,
    /// An array of strings.
    Strings,
    /// An array of cue readings, each an object of a string `cue` and a
    /// string `reading`.
    CueReadings,
}

impl fmt::Display for Expected {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::String => "a string",
            Self::NonNegativeInteger => "a non-negative integer",
            Self::PositiveInteger => "a positive integer",
            Self::IdOrSize => "an integer from 0 to 9007199254740991",
            Self::Boolean => "true or false",
            Self::Object => "a JSON object",
            Self::Array => "an array",
            Self::Hash => "a BLAKE3 hash in lowercase hex",
            Self::RegionEdge => "a power of two of at least 32",
            Self::MaterialId => "an integer from 0 to 4294967295",
            Self::Level => "an integer from 0 to 30",
            Self::TwoIntegers => "two integers",
            Self::ThreeIntegers => "three integers",
            Self::ThreeFiniteNumbers => "three finite numbers",
            Self::FourFiniteNumbers => "four finite numbers",
            Self::Uuid => "a UUID, hyphenated and in lowercase",
            Self::Strings => "an array of strings",
            Self::CueReadings => {
                "an array of objects, each of a string `cue` and a string `reading`"
            }
        })
    }
}

/// The value a field holds, as read.
///
/// It displays as compact JSON, cut short past 40 characters, so that a
/// long array or object doesn't swamp the sentence it is in. It is boxed,
/// so that a problem holding one stays small.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoundValue(Box<Value>);

impl FoundValue {
    /// The value `value`, as found.
    pub fn new(value: &Value) -> Self {
        Self(Box::new(value.clone()))
    }

    /// Returns the value as found.
    pub fn value(&self) -> &Value {
        &self.0
    }
}

/// The longest a found value is shown, in characters.
const SHOWN_CHARACTERS: usize = 40;

impl fmt::Display for FoundValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let json = self.0.to_string();
        match json.char_indices().nth(SHOWN_CHARACTERS) {
            Some((end, _)) => write!(f, "{}…", &json[..end]),
            None => f.write_str(&json),
        }
    }
}

impl Hash for FoundValue {
    /// Hashes the JSON of the value, which two equal values share, since
    /// the keys of an object are written in order.
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.to_string().hash(state);
    }
}

/// Bytes that should be JSON and aren't, and where the parser stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct JsonError {
    /// The line the parser stopped at, from 1.
    pub line: usize,
    /// The column the parser stopped at, from 1.
    pub column: usize,
    /// Whether the bytes end before the JSON does.
    pub ends_early: bool,
}

impl From<&serde_json::Error> for JsonError {
    fn from(error: &serde_json::Error) -> Self {
        Self {
            line: error.line(),
            column: error.column(),
            ends_early: error.is_eof(),
        }
    }
}

impl From<serde_json::Error> for JsonError {
    fn from(error: serde_json::Error) -> Self {
        Self::from(&error)
    }
}

impl fmt::Display for JsonError {
    /// Says "isn't valid JSON, at line 1, column 5", or "ends before its
    /// JSON does, at …": a predicate, which goes after the name of the object.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { line, column, .. } = self;
        match self.ends_early {
            true => write!(
                f,
                "ends before its JSON does, at line {line}, column {column}"
            ),
            false => write!(f, "isn't valid JSON, at line {line}, column {column}"),
        }
    }
}

/// Writes `text` with its first letter in uppercase, to start a sentence
/// with a name written in lowercase, such as "the part index of section 2".
pub(crate) fn capitalized(
    f: &mut fmt::Formatter<'_>,
    text: fmt::Arguments,
) -> fmt::Result {
    let text = text.to_string();
    let mut chars = text.chars();
    if let Some(first) = chars.next() {
        write!(f, "{}", first.to_uppercase())?;
    }
    f.write_str(chars.as_str())
}

/// Returns the number a record at `place`, counted from 0, is said by: 3
/// for the place 2, as in "marker number 3".
pub(crate) fn number(place: usize) -> usize {
    place + 1
}
