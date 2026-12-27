//! Refusals of a world file
//!
//! This module holds [`Refusal`], why the loader refused a world file, and
//! [`RefusalReason`], one reason for it, which comes from the format, the
//! material binding or the kind owners. The format crate, `bvw_world_file`,
//! gives the reasons the format itself refuses a file for. The material
//! binding and the kind owners belong to the generators, so the reasons they
//! give, such as a material the binding leaves unbound or a required section
//! no owner reads, are added here beside those of the format. An editor reads
//! files through the format crate alone, so it opens a file that a game
//! refuses for these. The loader refuses a file once, with every reason of
//! all three, so that a game learns everything wrong with a file at once.

use std::fmt;

use super::format::refusal as format;

/// Why a world file was refused: every reason it can't be read, listed at
/// once.
///
/// A file of a newer format version has that as its one reason. Otherwise
/// the refusal lists every reason it found in the manifest, the material
/// table, the binding, the part indexes of required sections and the kind
/// owners. It displays the writer the manifest names, when it names one.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Refusal {
    /// The reasons, at least one.
    pub reasons: Vec<RefusalReason>,
    writer: Option<String>,
}

impl Refusal {
    pub(crate) fn new(reasons: Vec<RefusalReason>, writer: Option<String>) -> Self {
        Self { reasons, writer }
    }

    /// The refusal of the reasons of the format alone, with their writer.
    pub(crate) fn of_format(refusal: format::Refusal) -> Self {
        let writer = refusal.writer().map(str::to_owned);
        let reasons = refusal.reasons.into_iter().map(RefusalReason::Format);
        Self::new(reasons.collect(), writer)
    }
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(writer) = &self.writer {
            write!(f, "written by {writer}, ")?;
        }
        f.write_str("refused: ")?;
        for (i, reason) in self.reasons.iter().enumerate() {
            if i > 0 {
                f.write_str("; ")?;
            }
            write!(f, "{reason}")?;
        }
        Ok(())
    }
}

impl std::error::Error for Refusal {}

/// One reason a world file was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RefusalReason {
    /// A reason of the format itself, which any reader of the format gives,
    /// such as a required section this reader can't use. It comes from
    /// `bvw_world_file`.
    Format(format::RefusalReason),
    /// A material of the table that the binding of the game left unbound.
    UnboundMaterial {
        /// The material ID.
        id: u32,
        /// The name of the material.
        name: String,
    },
    /// A required section of a kind the world file doesn't read itself, such
    /// as `bvw:terrain`, that no kind owner of a generator on the file
    /// claims.
    NoKindOwner {
        /// The ID of the section.
        section: u64,
        /// The kind of the section.
        kind: String,
        /// The generator with no owner for it, numbered from 1 in the order
        /// the generators opened the file.
        generator: usize,
    },
    /// A required section its kind owner judged unusable, such as a terrain
    /// of an algorithm version the owner doesn't make.
    JudgedUnusable {
        /// The ID of the section.
        section: u64,
        /// The kind of the section.
        kind: String,
        /// The generator of the owner, numbered from 1 in the order the
        /// generators opened the file.
        generator: usize,
        /// Why the owner can't use the section, in its own sentence.
        reason: String,
    },
    /// A `bvw:terrain` section whose precomputed columns or hint bounds,
    /// which a game reads in place of working its terrain out, aren't fresh.
    ///
    /// A section the format gives as fresh counts as stale when its
    /// attributes don't say which planes it holds, or when the owner of its
    /// kind judges it unusable, such as one that lacks a plane the owner
    /// needs.
    StalePrecomputedTerrain {
        /// The ID of the `bvw:terrain` section.
        section: u64,
        /// The generator whose owner claims the section, numbered from 1 in
        /// the order the generators opened the file.
        generator: usize,
        /// What the precomputed columns are.
        columns: PrecomputedState,
        /// What the hint bounds are.
        hint_bounds: PrecomputedState,
    },
    /// The problems a kind owner's check found in the unkeyed part of a
    /// section of a kind of the crate, such as a terrain's settings that
    /// name a material the table lacks.
    CheckProblems {
        /// The ID of the section.
        section: u64,
        /// The kind of the section.
        kind: String,
        /// The generator of the owner, numbered from 1 in the order the
        /// generators opened the file.
        generator: usize,
        /// Every problem, each in the owner's own sentence.
        problems: Vec<String>,
    },
    /// A `bvw:terrain` section whose fresh precomputed columns or hint
    /// bounds can't be read: the part index of the columns, or the part of
    /// the hint bounds, failed for good, being missing, not matching its
    /// hash or malformed.
    ///
    /// A game reads the terrain from them, so it can't make the terrain
    /// without them, and refuses the file rather than show authored voxels
    /// floating.
    UnreadablePrecomputedTerrain {
        /// The ID of the `bvw:terrain` section.
        section: u64,
        /// The generator whose owner claims the section, numbered from 1 in
        /// the order the generators opened the file.
        generator: usize,
        /// Which of the two can't be read.
        which: PrecomputedSection,
        /// What failed, in the world file's own sentence.
        failure: String,
    },
}

/// One of the two sections of the precomputed terrain, as a
/// [`RefusalReason::UnreadablePrecomputedTerrain`] names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PrecomputedSection {
    /// The `bvw:terrain-columns` section.
    Columns,
    /// The `bvw:terrain-hint-bounds` section.
    HintBounds,
}

/// What a section of the precomputed terrain is for a terrain, as a
/// [`RefusalReason::StalePrecomputedTerrain`] names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PrecomputedState {
    /// Built from the terrain as it is, and usable.
    Fresh,
    /// Built from the terrain before it changed, or not usable.
    Stale,
    /// Not in the file.
    Missing,
}

impl fmt::Display for RefusalReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Format(reason) => reason.fmt(f),
            Self::UnboundMaterial { id, name } => {
                write!(f, "The binding leaves material {name:?}, ID {id}, unbound")
            }
            Self::NoKindOwner {
                section,
                kind,
                generator,
            } => write!(
                f,
                "Section {section} (`{kind}`) is required, and generator {generator} of \
                 the file has no kind owner for it"
            ),
            Self::JudgedUnusable {
                section,
                kind,
                generator,
                reason,
            } => write!(
                f,
                "Section {section} (`{kind}`) is required, and its kind owner on \
                 generator {generator} of the file can't use it: {reason}"
            ),
            Self::StalePrecomputedTerrain {
                section,
                generator,
                columns,
                hint_bounds,
            } => {
                write!(
                    f,
                    "The kind owner on generator {generator} of the file can't use \
                     section {section} (`bvw:terrain`), since the terrain's "
                )?;
                match (columns, hint_bounds) {
                    (PrecomputedState::Fresh, hint_bounds) => {
                        write!(f, "hint bounds are {}", hint_bounds.name())?
                    }
                    (columns, PrecomputedState::Fresh) => {
                        write!(f, "precomputed columns are {}", columns.name())?
                    }
                    (columns, hint_bounds) if columns == hint_bounds => write!(
                        f,
                        "precomputed columns and hint bounds are {}",
                        columns.name()
                    )?,
                    (columns, hint_bounds) => write!(
                        f,
                        "precomputed columns are {} and its hint bounds are {}",
                        columns.name(),
                        hint_bounds.name()
                    )?,
                }
                f.write_str(": open the file in the editor to precompute them")
            }
            Self::CheckProblems {
                section,
                kind,
                generator,
                problems,
            } => {
                write!(
                    f,
                    "Section {section} (`{kind}`) has problems that its kind owner on \
                     generator {generator} of the file found: "
                )?;
                write_problems(f, problems)
            }
            Self::UnreadablePrecomputedTerrain {
                section,
                generator,
                which,
                failure,
            } => {
                let which = match which {
                    PrecomputedSection::Columns => "precomputed columns",
                    PrecomputedSection::HintBounds => "hint bounds",
                };
                write!(
                    f,
                    "The kind owner on generator {generator} of the file can't use \
                     section {section} (`bvw:terrain`), since the terrain's {which} \
                     can't be read: {failure}"
                )
            }
        }
    }
}

impl PrecomputedState {
    /// Returns the word for it, as a sentence uses it.
    fn name(self) -> &'static str {
        match self {
            Self::Fresh => "fresh",
            Self::Stale => "stale",
            Self::Missing => "missing",
        }
    }
}

/// Writes the sentences `problems` as one list, such as "a, b and c".
pub(super) fn write_problems(
    f: &mut fmt::Formatter<'_>,
    problems: &[String],
) -> fmt::Result {
    for (i, problem) in problems.iter().enumerate() {
        match i {
            0 => {}
            i if i + 1 == problems.len() => f.write_str(" and ")?,
            _ => f.write_str(", ")?,
        }
        f.write_str(problem)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refusal_adds_its_writer_to_the_format_s_reasons_and_the_binding_s() {
        let refusal = Refusal::new(
            vec![
                RefusalReason::Format(format::RefusalReason::VoxelsWithoutMaterials),
                RefusalReason::UnboundMaterial {
                    id: 0,
                    name: "stone".into(),
                },
            ],
            Some("SomeEditor 2.3".into()),
        );
        assert_eq!(
            refusal.to_string(),
            "written by SomeEditor 2.3, refused: The file has voxels and no material table, so \
             its voxels name no material; The binding leaves material \"stone\", ID 0, unbound"
        );
    }

    #[test]
    fn a_stale_precomputed_terrain_names_each_section_that_isn_t_fresh() {
        use PrecomputedState::{Fresh, Missing, Stale};
        let said = |columns, hint_bounds| {
            let reason = RefusalReason::StalePrecomputedTerrain {
                section: 2,
                generator: 1,
                columns,
                hint_bounds,
            };
            let text = reason.to_string();
            let start = "The kind owner on generator 1 of the file can't use section 2 \
                         (`bvw:terrain`), since the terrain's ";
            let end = ": open the file in the editor to precompute them";
            text.strip_prefix(start)
                .unwrap()
                .strip_suffix(end)
                .unwrap()
                .to_owned()
        };
        assert_eq!(said(Stale, Fresh), "precomputed columns are stale");
        assert_eq!(said(Fresh, Missing), "hint bounds are missing");
        assert_eq!(
            said(Missing, Missing),
            "precomputed columns and hint bounds are missing"
        );
        assert_eq!(
            said(Stale, Missing),
            "precomputed columns are stale and its hint bounds are missing"
        );
    }

    #[test]
    fn an_unreadable_precomputed_terrain_names_which_and_its_failure() {
        let reason = |which| {
            RefusalReason::UnreadablePrecomputedTerrain {
                section: 2,
                generator: 1,
                which,
                failure: "object 1f of section 5 failed: not found".into(),
            }
            .to_string()
        };
        assert_eq!(
            reason(PrecomputedSection::Columns),
            "The kind owner on generator 1 of the file can't use section 2 \
             (`bvw:terrain`), since the terrain's precomputed columns can't be read: \
             object 1f of section 5 failed: not found"
        );
        assert_eq!(
            reason(PrecomputedSection::HintBounds),
            "The kind owner on generator 1 of the file can't use section 2 \
             (`bvw:terrain`), since the terrain's hint bounds can't be read: \
             object 1f of section 5 failed: not found"
        );
    }

    #[test]
    fn check_problems_are_listed_in_one_sentence() {
        let reason = |problems: &[&str]| {
            RefusalReason::CheckProblems {
                section: 4,
                kind: "bvw:terrain".into(),
                generator: 2,
                problems: problems.iter().map(|problem| problem.to_string()).collect(),
            }
            .to_string()
        };
        let start =
            "Section 4 (`bvw:terrain`) has problems that its kind owner on generator 2 \
                     of the file found: ";
        assert_eq!(reason(&["a"]), format!("{start}a"));
        assert_eq!(reason(&["a", "b"]), format!("{start}a and b"));
        assert_eq!(reason(&["a", "b", "c"]), format!("{start}a, b and c"));
    }
}
