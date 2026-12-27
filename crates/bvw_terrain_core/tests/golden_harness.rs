//! The golden fixture harness itself: what it writes, and what it finds
//! wrong.

mod golden;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use golden::{Entries, Fixture};

/// A fixture over `text`, as a file holds it.
fn fixture(text: &'static str) -> Fixture {
    Fixture {
        name: "harness",
        text,
        path: "/nowhere/harness.txt",
    }
}

/// Returns the text that `entries` write, which must have no problem.
fn written(entries: &Entries) -> &'static str {
    let text = fixture("").text_of(entries).expect("the entries write");
    Box::leak(text.into_boxed_str())
}

fn two_entries() -> Entries {
    let mut entries = Entries::default();
    entries.numbers("a curve: values", [1.0, -2.5, 1e300, 0.1]);
    entries.integers("a hash: outputs", [0, u64::MAX, 0x0123_4567_89ab_cdef]);
    entries
}

#[test]
fn entries_written_read_back_with_no_problem() {
    let entries = two_entries();

    let text = written(&entries);

    assert_eq!(fixture(text).problems(&entries), Vec::<String>::new());
}

#[test]
fn an_entry_holds_its_name_its_blake3_hash_and_its_values_one_a_line() {
    let text = written(&two_entries());

    let entry: Vec<&str> = text
        .lines()
        .skip_while(|line| *line != "entry a curve: values")
        .take(6)
        .collect();
    assert_eq!(entry[0], "entry a curve: values");
    assert!(entry[1].starts_with("blake3 "), "{}", entry[1]);
    assert_eq!(entry[1].len(), "blake3 ".len() + 64);
    assert_eq!(entry[2..], ["1.0", "-2.5", "1e300", "0.1"]);
    assert!(text.contains("\n0xffffffffffffffff\n"), "{text}");
}

#[test]
fn the_hash_is_of_each_values_bits_in_little_endian_order() {
    let mut entries = Entries::default();
    entries.numbers("one", [1.0]);
    entries.integers("its bits", [0x3ff0_0000_0000_0000]);

    let text = written(&entries);

    let hashes: Vec<&str> = text.lines().filter(|l| l.starts_with("blake3 ")).collect();
    assert_eq!(hashes[0], hashes[1]);
    assert_eq!(
        hashes[0],
        format!(
            "blake3 {}",
            blake3::hash(&[0, 0, 0, 0, 0, 0, 0xf0, 0x3f]).to_hex()
        )
    );
}

#[test]
fn minus_zero_is_hashed_and_written_as_plus_zero() {
    let mut minus = Entries::default();
    minus.numbers("zero", [-0.0]);
    let mut plus = Entries::default();
    plus.numbers("zero", [0.0]);

    assert_eq!(written(&minus), written(&plus));
    assert!(written(&minus).contains("\n0.0\n"));
}

#[test]
fn a_nan_fails_naming_its_entry() {
    let mut entries = Entries::default();
    entries.numbers("a curve: gradients", [1.0, f64::NAN]);

    let problems = fixture("").text_of(&entries).unwrap_err();

    assert_eq!(problems.len(), 1);
    assert!(
        problems[0].contains("a curve: gradients"),
        "{}",
        problems[0]
    );
    assert!(problems[0].contains("NaN"), "{}", problems[0]);
    assert!(
        fixture("")
            .problems(&entries)
            .iter()
            .any(|problem| problem.contains("a curve: gradients")
                && problem.contains("NaN"))
    );
}

#[test]
fn a_changed_value_fails_naming_its_entry_and_the_value() {
    let text = written(&two_entries());
    let mut changed = Entries::default();
    let next_after_a_tenth = f64::from_bits(0.1f64.to_bits() + 1);
    changed.numbers("a curve: values", [1.0, -2.5, 1e300, next_after_a_tenth]);
    changed.integers("a hash: outputs", [0, u64::MAX, 0x0123_4567_89ab_cdef]);

    let problems = fixture(text).problems(&changed);

    assert_eq!(problems.len(), 1, "{problems:#?}");
    assert!(problems[0].contains("a curve: values"), "{}", problems[0]);
    assert!(
        problems[0].contains("value 4 is 0.10000000000000002"),
        "{}",
        problems[0]
    );
    assert!(
        problems[0].contains("where the fixture holds 0.1"),
        "{}",
        problems[0]
    );
}

#[test]
fn an_entry_not_in_the_fixture_and_one_no_longer_made_are_problems() {
    let text = written(&two_entries());
    let mut entries = Entries::default();
    entries.numbers("a curve: values", [1.0, -2.5, 1e300, 0.1]);
    entries.numbers("a new curve: values", [3.0]);

    let problems = fixture(text).problems(&entries);

    assert_eq!(problems.len(), 2, "{problems:#?}");
    assert!(problems.iter().any(|p| p.contains("a new curve: values")));
    assert!(problems.iter().any(|p| p.contains("a hash: outputs")));
}

#[test]
fn an_entry_made_twice_is_a_problem() {
    let mut entries = two_entries();
    entries.numbers("a curve: values", [1.0]);

    let problems = fixture("").text_of(&entries).unwrap_err();

    assert!(problems[0].contains("a curve: values"), "{problems:#?}");
}

#[test]
fn some_of_the_entries_check_against_the_fixture_with_no_problem() {
    let text = written(&two_entries());
    let mut some = Entries::default();
    some.integers("a hash: outputs", [0, u64::MAX, 0x0123_4567_89ab_cdef]);

    assert_eq!(fixture(text).problems_of_some(&some), Vec::<String>::new());
}

#[test]
fn some_of_the_entries_still_fail_on_a_changed_value_or_an_entry_not_in_the_fixture() {
    let text = written(&two_entries());
    let mut some = Entries::default();
    some.numbers("a curve: values", [1.0, -2.5, 1e300, 0.2]);
    some.numbers("a new curve: values", [3.0]);

    let problems = fixture(text).problems_of_some(&some);

    assert_eq!(problems.len(), 2, "{problems:#?}");
    assert!(problems[0].contains("a curve: values"), "{}", problems[0]);
    assert!(problems[0].contains("value 4 is 0.2"), "{}", problems[0]);
    assert!(
        problems[1].contains("a new curve: values"),
        "{}",
        problems[1]
    );
}

#[test]
fn checking_some_of_the_entries_makes_at_least_one() {
    let text = written(&two_entries());

    let problems = fixture(text).problems_of_some(&Entries::default());

    assert_eq!(problems.len(), 1, "{problems:#?}");
    assert!(problems[0].contains("no entry"), "{}", problems[0]);
}
