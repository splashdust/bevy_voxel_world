//! Golden fixtures: the bits of version 0's values, checked on every target
//!
//! A golden fixture is a file under `tests/fixtures/`, made of entries. Each
//! entry holds a name, the `blake3` hash of its values' bits, and the values
//! themselves, one a line, for a person to read when a hash differs. The
//! hash is what's checked: it catches a one-ulp drift long before it flips a
//! voxel.
//!
//! - A number's bits are its `f64` bits, a `-0.0` hashed and written as
//!   `+0.0`, in little-endian order. A NaN fails the test, naming its entry.
//!   A number is written in Rust's shortest form that reads back to the same
//!   bits, such as `0.1` or `1e300`.
//! - An integer, such as a hash's output, is its 64 bits in little-endian
//!   order, written in hex.
//!
//! A test makes its entries, then [`Fixture::check`]s them against the file,
//! which [`fixture!`] includes when the test is built, so the tests run
//! unchanged on every target, WASM included. Run natively with
//! `BVW_TERRAIN_BLESS=1`, `check` rewrites the file instead, so a deliberate
//! change of version 0's values shows as a diff of its fixtures.
//!
//! Each fixture file is written by one test, so no two tests write one file.
//!
//! A Miri subset test, named `miri_…`, makes a few of a per-column
//! fixture's entries, at the columns [`a_few`] picks, and checks them with
//! [`Fixture::check_some`]: see the crate's docs.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::fmt::Write as _;

/// The environment variable that makes [`Fixture::check`] rewrite its file.
pub const BLESS: &str = "BVW_TERRAIN_BLESS";

/// Includes the fixture `tests/fixtures/<name>.txt`, and names its path to
/// rewrite it.
#[allow(unused_macros)]
macro_rules! fixture {
    ($name:literal) => {
        $crate::golden::Fixture {
            name: $name,
            text: include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/",
                $name,
                ".txt"
            )),
            path: concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/",
                $name,
                ".txt"
            ),
        }
    };
}
#[allow(unused_imports)]
pub(crate) use fixture;

/// A golden fixture file, as the test was built with it.
pub struct Fixture {
    /// Its name, which is its file's name without `.txt`.
    pub name: &'static str,
    /// The file's text.
    pub text: &'static str,
    /// The file's path, where blessing writes it.
    pub path: &'static str,
}

/// The values a test makes, entry by entry, to check against a fixture.
#[derive(Default)]
pub struct Entries(Vec<Entry>);

struct Entry {
    name: String,
    values: Values,
}

enum Values {
    Numbers(Vec<f64>),
    Integers(Vec<u64>),
}

impl Entries {
    /// Adds an entry of numbers.
    pub fn numbers(
        &mut self,
        name: impl Into<String>,
        values: impl IntoIterator<Item = f64>,
    ) {
        self.0.push(Entry {
            name: name.into(),
            values: Values::Numbers(values.into_iter().collect()),
        });
    }

    /// Adds an entry of integers.
    pub fn integers(
        &mut self,
        name: impl Into<String>,
        values: impl IntoIterator<Item = u64>,
    ) {
        self.0.push(Entry {
            name: name.into(),
            values: Values::Integers(values.into_iter().collect()),
        });
    }

    /// Returns a sentence for each entry made twice, or holding a NaN.
    fn problems(&self) -> Vec<String> {
        let mut problems = Vec::new();
        let mut names = BTreeMap::new();
        for entry in &self.0 {
            if names.insert(entry.name.as_str(), ()).is_some() {
                problems.push(format!("entry {} is made twice", entry.name));
            }
            if let Values::Numbers(numbers) = &entry.values
                && let Some(at) = numbers.iter().position(|number| number.is_nan())
            {
                problems.push(format!(
                    "entry {} holds a NaN, as value {}",
                    entry.name,
                    at + 1
                ));
            }
        }
        problems
    }
}

impl Entry {
    /// Returns the bits of each value, `-0.0` as `+0.0`.
    fn bits(&self) -> Vec<u64> {
        match &self.values {
            Values::Numbers(numbers) => numbers
                .iter()
                .map(|&number| match number == 0.0 {
                    true => 0,
                    false => number.to_bits(),
                })
                .collect(),
            Values::Integers(integers) => integers.clone(),
        }
    }

    /// Returns the hex of the `blake3` hash of the values' bits.
    fn hash(&self) -> String {
        let mut hasher = blake3::Hasher::new();
        for bits in self.bits() {
            hasher.update(&bits.to_le_bytes());
        }
        hasher.finalize().to_hex().to_string()
    }

    /// Returns each value as the fixture writes it.
    fn lines(&self) -> Vec<String> {
        match &self.values {
            Values::Numbers(_) => self
                .bits()
                .into_iter()
                .map(|bits| format!("{:?}", f64::from_bits(bits)))
                .collect(),
            Values::Integers(integers) => integers
                .iter()
                .map(|integer| format!("{integer:#018x}"))
                .collect(),
        }
    }
}

/// An entry as a fixture file holds it.
struct Held<'a> {
    hash: &'a str,
    lines: Vec<&'a str>,
}

impl Fixture {
    /// Checks `entries` against the fixture, panicking with every problem.
    ///
    /// Run natively with `BVW_TERRAIN_BLESS=1`, it writes `entries` to the
    /// fixture's file instead, unless one holds a NaN.
    pub fn check(&self, entries: &Entries) {
        if blessing() {
            match self.text_of(entries) {
                Ok(text) => {
                    std::fs::write(self.path, text)
                        .unwrap_or_else(|error| panic!("writing {}: {error}", self.path));
                    eprintln!("wrote golden fixture {}", self.path);
                    return;
                }
                Err(problems) => self.fail(&problems),
            }
        }
        let problems = self.problems(entries);
        if !problems.is_empty() {
            self.fail(&problems);
        }
    }

    fn fail(&self, problems: &[String]) -> ! {
        panic!(
            "golden fixture {} ({}):\n- {}\n\nIf the change is deliberate, run the native tests \
             with {BLESS}=1 to rewrite the fixture, and commit its diff.",
            self.name,
            self.path,
            problems.join("\n- ")
        );
    }

    /// Checks some of the fixture's entries, `entries`, against it,
    /// panicking with every problem: a subset test's check, which makes its
    /// entries at a few positions only.
    ///
    /// Blessing, it checks nothing: the test that makes every entry
    /// rewrites the file.
    pub fn check_some(&self, entries: &Entries) {
        if blessing() {
            return;
        }
        let problems = self.problems_of_some(entries);
        if !problems.is_empty() {
            self.fail(&problems);
        }
    }

    /// Returns a sentence for each way `entries` differ from the fixture,
    /// each naming its entry.
    pub fn problems(&self, entries: &Entries) -> Vec<String> {
        let mut problems = self.problems_of_some(entries);
        if let Ok(held) = self.entries() {
            let made: BTreeMap<&str, ()> =
                entries.0.iter().map(|e| (e.name.as_str(), ())).collect();
            for name in held.keys() {
                if !made.contains_key(name) {
                    problems
                        .push(format!("the fixture's entry {name} is no longer made"));
                }
            }
        }
        problems
    }

    /// Returns a sentence for each way `entries`, some of the fixture's
    /// entries, differ from those it holds, each naming its entry. Entries
    /// it holds that aren't made are no problem, but making none is.
    pub fn problems_of_some(&self, entries: &Entries) -> Vec<String> {
        let mut problems = entries.problems();
        if entries.0.is_empty() {
            problems.push("no entry is made".to_string());
        }
        let held = match self.entries() {
            Ok(held) => held,
            Err(problem) => {
                problems.push(problem);
                return problems;
            }
        };
        for entry in &entries.0 {
            let Some(held) = held.get(entry.name.as_str()) else {
                problems.push(format!("entry {} isn't in the fixture", entry.name));
                continue;
            };
            let hash = entry.hash();
            if hash == held.hash {
                continue;
            }
            let lines = entry.lines();
            let mut problem = format!(
                "entry {}: its values hash to {hash}, where the fixture holds {}",
                entry.name, held.hash
            );
            if lines.len() != held.lines.len() {
                let _ = write!(
                    problem,
                    "; it has {} values, where the fixture holds {}",
                    lines.len(),
                    held.lines.len()
                );
            }
            let bits = entry.bits();
            let differing = lines
                .iter()
                .zip(&held.lines)
                .enumerate()
                .filter(|(_, (line, held))| line != *held);
            for (at, (line, held)) in differing.take(5) {
                let _ = write!(
                    problem,
                    "; value {} is {line} ({:#018x}), where the fixture holds {held}",
                    at + 1,
                    bits[at]
                );
            }
            problems.push(problem);
        }
        problems
    }

    /// Returns the fixture's text with `entries`, or a sentence for each
    /// entry made twice or holding a NaN.
    pub fn text_of(&self, entries: &Entries) -> Result<String, Vec<String>> {
        let problems = entries.problems();
        if !problems.is_empty() {
            return Err(problems);
        }
        let mut text = format!(
            "# Golden fixture {} of bvw_terrain_core, for algorithm version 0.\n\
             #\n\
             # Each entry is the blake3 hash of its values' bits, then the values, one a\n\
             # line. The tests check the hashes. Run natively with {BLESS}=1, they\n\
             # rewrite this file: see the crate's docs.\n",
            self.name
        );
        for entry in &entries.0 {
            let _ = write!(text, "\nentry {}\nblake3 {}\n", entry.name, entry.hash());
            for line in entry.lines() {
                text.push_str(&line);
                text.push('\n');
            }
        }
        Ok(text)
    }

    /// Reads the fixture's entries by name.
    fn entries(&self) -> Result<BTreeMap<&'static str, Held<'static>>, String> {
        let mut entries = BTreeMap::new();
        let mut current: Option<(&str, Held)> = None;
        for line in self.text.lines() {
            if line.starts_with('#') || line.is_empty() {
                continue;
            }
            if let Some(name) = line.strip_prefix("entry ") {
                if let Some((name, held)) = current.take() {
                    entries.insert(name, held);
                }
                current = Some((
                    name,
                    Held {
                        hash: "",
                        lines: Vec::new(),
                    },
                ));
                continue;
            }
            let Some((_, held)) = current.as_mut() else {
                return Err(format!(
                    "the fixture has a line before its first entry: {line}"
                ));
            };
            match line.strip_prefix("blake3 ") {
                Some(hash) => held.hash = hash,
                None => held.lines.push(line),
            }
        }
        if let Some((name, held)) = current {
            entries.insert(name, held);
        }
        Ok(entries)
    }
}

/// Returns whether the tests are to rewrite their fixtures: natively, with
/// `BVW_TERRAIN_BLESS=1`.
fn blessing() -> bool {
    cfg!(not(target_arch = "wasm32"))
        && std::env::var(BLESS).is_ok_and(|value| value == "1")
}

/// Returns the Miri subset's few of a per-column fixture's `columns`, by
/// their labels: the origin, a negative column, a chunk border, the first
/// lattice corner and a column near the `i32` limits.
pub fn a_few(columns: Vec<(String, [i32; 2])>) -> Vec<(String, [i32; 2])> {
    let wanted: [&dyn Fn(&str) -> bool; 5] = [
        &|label| label == "[0, 0]",
        &|label| label == "[-1, -1]",
        &|label| label == "[32, 32]",
        &|label| label.contains("first octave's corner"),
        &|label| label == "[2147483647, -2147483648]",
    ];
    wanted
        .iter()
        .map(|wanted| {
            columns
                .iter()
                .find(|(label, _)| wanted(label))
                .cloned()
                .unwrap_or_else(|| {
                    panic!("the golden columns lack one the Miri subset reads")
                })
        })
        .collect()
}
