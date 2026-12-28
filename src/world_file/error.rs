//! What can go wrong with a world file
//!
//! This module holds [`WorldFileProblem`], what a [`WorldFileError`] message
//! carries and a failed file keeps in its state, with the reports it is made
//! of. A refusal comes from the format crate, which decides what a reader can
//! read, and from the material binding. Object failures and content reports
//! come from the loader, which fetches and reads the objects.
//!
//! Each report displays the writer the manifest names, so a log line tells
//! which program wrote a file that fails. Nothing else reads the writer.
//!
//! [`WorldFileError`]: super::WorldFileError

use std::fmt;

use bevy::asset::uuid::Uuid;

use super::format::markers::{MalformedMarker, MarkerName};
use super::format::part_index::{PartIndexProblem, PartKey};
use super::format::refusal::{write_blockers, SectionBlocker};
use super::format::FormatError;
use super::refusal::{write_problems, Refusal};

/// Something wrong with a world file, as a
/// [`WorldFileError`](super::WorldFileError) message reports it.
///
/// A refusal and an object failure of an object the file can't do without
/// fail the file, which then keeps the problem in
/// [`WorldFileState::Failed`](super::WorldFileState::Failed). A content
/// report never changes the state of the file.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WorldFileProblem {
    /// The file can't be read at all, for every reason the refusal lists.
    Refused(Refusal),
    /// An object of the file couldn't be fetched, or its bytes were wrong.
    ObjectFailed(ObjectFailure),
    /// Some content of an optional section is malformed, and is skipped.
    Reported(ContentReport),
}

impl fmt::Display for WorldFileProblem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused(refusal) => refusal.fmt(f),
            Self::ObjectFailed(failure) => failure.fmt(f),
            Self::Reported(report) => report.fmt(f),
        }
    }
}

impl std::error::Error for WorldFileProblem {}

/// An object of a world file that failed: its manifest, a part index, or
/// a part.
///
/// A failure is permanent when the object is missing, when its bytes don't
/// match the hash that names it, or when they don't decode. Any other
/// failure, such as a network error, is retried, and is reported on the
/// third failure in a row.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ObjectFailure {
    /// The ID of the section the object belongs to, or `None` for the
    /// manifest.
    pub section: Option<u64>,
    /// The key of the part, or `None` for the manifest and part indexes.
    pub key: Option<PartKey>,
    /// The hash that names the object, as lowercase hex, or `None` for the
    /// manifest.
    pub hash: Option<String>,
    /// Whether the failure is permanent. When it isn't, the object failed
    /// three times in a row, and is still retried.
    pub permanent: bool,
    /// What went wrong.
    pub reason: ObjectFailureReason,
    writer: Option<String>,
}

impl ObjectFailure {
    pub(crate) fn new(
        section: Option<u64>,
        key: Option<PartKey>,
        hash: Option<String>,
        permanent: bool,
        reason: ObjectFailureReason,
        writer: Option<String>,
    ) -> Self {
        Self {
            section,
            key,
            hash,
            permanent,
            reason,
            writer,
        }
    }
}

impl fmt::Display for ObjectFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(writer) = &self.writer {
            write!(f, "written by {writer}, ")?;
        }
        match (&self.section, &self.hash) {
            (Some(section), Some(hash)) => {
                write!(f, "object {hash} of section {section}")?
            }
            (Some(section), None) => write!(f, "an object of section {section}")?,
            (None, _) => f.write_str("the manifest")?,
        }
        if let Some(key) = &self.key {
            write!(f, ", {key},")?;
        }
        if self.permanent {
            write!(f, " failed: {}", self.reason)
        } else {
            write!(f, " failed three times in a row: {}", self.reason)
        }
    }
}

/// Why an object of a world file failed.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ObjectFailureReason {
    /// The object couldn't be fetched: its path, and the error of the asset
    /// source that reads it, such as a missing file or a network error.
    Fetch(String),
    /// The bytes of the object don't match its listing, don't inflate, or don't
    /// decode, as the format crate says. It is boxed, so that a failure
    /// stays small.
    Format(Box<FormatError>),
}

impl fmt::Display for ObjectFailureReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fetch(error) => f.write_str(error),
            Self::Format(error) => error.fmt(f),
        }
    }
}

/// Malformed content of an optional section, which is skipped while the rest
/// of the file loads.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ContentReport {
    /// The ID of the section.
    pub section: u64,
    /// What is malformed.
    pub problem: ContentProblem,
    writer: Option<String>,
}

impl ContentReport {
    pub(crate) fn new(
        section: u64,
        problem: ContentProblem,
        writer: Option<String>,
    ) -> Self {
        Self {
            section,
            problem,
            writer,
        }
    }
}

impl fmt::Display for ContentReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(writer) = &self.writer {
            write!(f, "written by {writer}, ")?;
        }
        self.problem.describe(Some(self.section), f)
    }
}

/// What a [`ContentReport`] found malformed.
///
/// A world file reports each problem once, however often the part holding
/// it arrives. Its `Display` is a sentence that names the record, as in
/// "Marker 9f3c… in the region [0, 0, 0] at level 0: its `class` is
/// missing, so it is skipped". A [`ContentReport`] names the section too.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ContentProblem {
    /// The part index of the section is malformed, for example with a key
    /// listed twice, so the whole section is skipped.
    MalformedPartIndex(PartIndexProblem),
    /// A marker in the part `key` is malformed, for example with two
    /// locations or no class, so it is skipped. The other markers of the part
    /// arrive.
    MalformedMarker {
        /// The key of the part holding the marker.
        key: PartKey,
        /// Which marker of the part it is, and what is wrong with it.
        marker: MalformedMarker,
    },
    /// A marker in the part `key` has the ID of a marker the world file
    /// holds already, so it is skipped and the marker held stays.
    DuplicateMarker {
        /// The key of the part holding the skipped marker.
        key: PartKey,
        /// The ID both markers have.
        id: Uuid,
    },
    /// The copies of one marker in different region parts of a section
    /// differ. The world file keeps the copy that arrived first.
    MismatchedMarkerCopies {
        /// The ID of the marker.
        id: Uuid,
    },
    /// A marker in the part `key` has a `point` or a `rotation` holding a
    /// finite number too large for an `f32`, which BVW reads them as, so it
    /// is skipped.
    MarkerTooLarge {
        /// The key of the part holding the marker.
        key: PartKey,
        /// The ID of the marker.
        id: Uuid,
        /// The field holding the number: `point` or `rotation`.
        field: &'static str,
    },
    /// An optional section that its kind owner judged unusable, or whose
    /// unkeyed part the owner's check found problems in, so that the owner
    /// installs the file without it.
    ///
    /// A section of a kind of the game is always optional, and so is a
    /// derived one, so its problems never refuse the file. Problems a check
    /// finds in a section of a kind of the crate do, as
    /// [`RefusalReason::CheckProblems`](super::RefusalReason::CheckProblems).
    SkippedByOwner {
        /// The kind of the section.
        kind: String,
        /// The generator of the owner, numbered from 1 in the order the
        /// generators opened the file.
        generator: usize,
        /// Every problem, each in the owner's own sentence.
        problems: Vec<String>,
    },
}

impl ContentProblem {
    /// Writes the problem as a sentence, naming the section `section` when
    /// it is known.
    fn describe(&self, section: Option<u64>, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let place = |key: &PartKey| {
            let section = match section {
                Some(section) => format!("section {section}"),
                None => "its section".to_owned(),
            };
            match key {
                PartKey::Unkeyed => section,
                PartKey::Name(name) => format!("the part {name:?} of {section}"),
                PartKey::Region(key) => format!(
                    "the region {} at level {} of {section}",
                    key.position, key.level
                ),
                PartKey::Columns(key) => format!(
                    "the region of columns {} at level {} of {section}",
                    key.position, key.level
                ),
            }
        };
        match self {
            Self::MalformedPartIndex(problem) => match section {
                Some(section) => write!(
                    f,
                    "{}, so section {section} is skipped",
                    problem.in_section(section)
                ),
                None => write!(f, "{problem}, so its section is skipped"),
            },
            Self::MalformedMarker { key, marker } => write!(
                f,
                "Marker {} in {}: {}, so it is skipped",
                MarkerNamed(&marker.marker),
                place(key),
                marker.fault
            ),
            Self::DuplicateMarker { key, id } => write!(
                f,
                "Marker {id} in {}: a marker of its ID is held already, so it is skipped",
                place(key)
            ),
            Self::MarkerTooLarge { key, id, field } => write!(
                f,
                "Marker {id} in {}: its `{field}` holds a number too large for this \
                 reader, so it is skipped",
                place(key)
            ),
            Self::SkippedByOwner {
                kind,
                generator,
                problems,
            } => {
                match section {
                    Some(section) => write!(f, "Section {section} (`{kind}`)")?,
                    None => write!(f, "A section of `{kind}`")?,
                }
                write!(
                    f,
                    " is skipped by its kind owner on generator {generator} of the file: "
                )?;
                write_problems(f, problems)
            }
            Self::MismatchedMarkerCopies { id } => match section {
                Some(section) => write!(
                    f,
                    "Marker {id} of section {section}: its copies differ, so the first to \
                     arrive is kept"
                ),
                None => write!(
                    f,
                    "Marker {id}: its copies differ, so the first to arrive is kept"
                ),
            },
        }
    }
}

impl fmt::Display for ContentProblem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.describe(None, f)
    }
}

/// The name of a marker after the word "Marker": its ID, or "number 3".
struct MarkerNamed<'a>(&'a MarkerName);

impl fmt::Display for MarkerNamed<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            MarkerName::Id(id) => write!(f, "{id}"),
            MarkerName::Place(place) => write!(f, "number {}", place + 1),
        }
    }
}

/// Why [`WorldFile::read_part`](super::WorldFile::read_part) couldn't give
/// the bytes of a part.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReadPartError {
    /// The world file failed before the part could be read, for the reason
    /// its state gives.
    FileFailed(WorldFileProblem),
    /// The manifest has no section of this ID.
    NoSection(u64),
    /// The derived section was built from a source that changed or disappeared.
    StaleSection(u64),
    /// The section has no part of this key. A part of an unkeyed section has
    /// the key [`PartKey::Unkeyed`], and a part of a keyed section has the key
    /// type of the section.
    NoPart {
        /// The ID of the section.
        section: u64,
        /// The key that the section doesn't list.
        key: PartKey,
    },
    /// The section stores its parts in a form this reader doesn't know, such
    /// as an unknown compression, so its bytes can't be given.
    Unusable {
        /// The ID of the section.
        section: u64,
        /// What keeps this reader from reading the parts.
        blockers: Vec<SectionBlocker>,
    },
    /// The part index of the section is malformed, so no part of it is read.
    MalformedPartIndex {
        /// The ID of the section.
        section: u64,
        /// Everything that is wrong with the part index.
        problems: Vec<PartIndexProblem>,
    },
    /// The part, or the part index of its section, failed for good.
    ObjectFailed(ObjectFailure),
}

impl fmt::Display for ReadPartError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FileFailed(problem) => write!(f, "the world file failed: {problem}"),
            Self::NoSection(section) => {
                write!(f, "the world file has no section {section}")
            }
            Self::StaleSection(section) => write!(f, "section {section} is stale"),
            Self::NoPart { section, key } => {
                write!(f, "section {section} has no part at {key}")
            }
            Self::Unusable { section, blockers } => {
                write!(f, "Section {section}'s parts can't be read, since this reader can't use ")?;
                write_blockers(f, blockers)
            }
            Self::MalformedPartIndex { section, problems } => {
                for (i, problem) in problems.iter().enumerate() {
                    if i > 0 {
                        f.write_str("; ")?;
                    }
                    problem.in_section(*section).fmt(f)?;
                }
                Ok(())
            }
            Self::ObjectFailed(failure) => failure.fmt(f),
        }
    }
}

impl std::error::Error for ReadPartError {}

#[cfg(test)]
mod tests {
    use bevy::math::IVec3;

    use super::*;
    use crate::world_file::format::field::{BadField, Expected};
    use crate::world_file::format::markers::MarkerFault;
    use crate::world_file::format::part_index::RegionKey;
    use crate::world_file::format::InflateError;

    #[test]
    fn an_object_failure_names_its_section_key_hash_and_writer() {
        let failure = ObjectFailure::new(
            Some(2),
            Some(PartKey::Region(RegionKey {
                position: IVec3::new(-1, 0, 2),
                level: 0,
            })),
            Some("dcb241cc".into()),
            false,
            ObjectFailureReason::Fetch(
                "objects/dcb241cc.bin: the source is offline".into(),
            ),
            Some("SomeEditor 2.3".into()),
        );
        assert_eq!(
            failure.to_string(),
            "written by SomeEditor 2.3, object dcb241cc of section 2, the region [-1, 0, 2] \
             at level 0, failed three times in a row: objects/dcb241cc.bin: the source is \
             offline"
        );
    }

    #[test]
    fn an_object_failure_carries_the_format_crate_s_reason_in_bvw_s_words() {
        let failure = ObjectFailure::new(
            Some(2),
            Some(PartKey::Region(RegionKey {
                position: IVec3::ZERO,
                level: 0,
            })),
            Some("dcb241cc".into()),
            true,
            ObjectFailureReason::Format(Box::new(FormatError::Inflate(
                InflateError::Corrupt,
            ))),
            None,
        );
        assert_eq!(
            failure.to_string(),
            "object dcb241cc of section 2, the region [0, 0, 0] at level 0, failed: The part \
             doesn't inflate: its bytes aren't DEFLATE"
        );
    }

    #[test]
    fn each_content_report_is_a_sentence_naming_the_section_and_the_record() {
        let region = PartKey::Region(RegionKey {
            position: IVec3::new(2, 0, -1),
            level: 0,
        });
        let id = Uuid::from_u128(0x9f3c);
        let report = |problem| {
            ContentReport::new(5, problem, Some("SomeEditor 2.3".into())).to_string()
        };
        let cases = [
            (
                ContentProblem::MalformedPartIndex(PartIndexProblem::NameTwice("a.png".into())),
                "written by SomeEditor 2.3, The part index of section 5 lists the part \
                 \"a.png\" twice, so section 5 is skipped",
            ),
            (
                ContentProblem::MarkerTooLarge {
                    key: region.clone(),
                    id,
                    field: "point",
                },
                "written by SomeEditor 2.3, Marker 00000000-0000-0000-0000-000000009f3c in the \
                 region [2, 0, -1] at level 0 of section 5: its `point` holds a number too \
                 large for this reader, so it is skipped",
            ),
            (
                ContentProblem::MalformedMarker {
                    key: region.clone(),
                    marker: MalformedMarker {
                        marker: MarkerName::Id(id),
                        fault: MarkerFault::Field(BadField::missing("class", Expected::String)),
                    },
                },
                "written by SomeEditor 2.3, Marker 00000000-0000-0000-0000-000000009f3c in the \
                 region [2, 0, -1] at level 0 of section 5: its `class` is missing, so it is \
                 skipped",
            ),
            (
                ContentProblem::MalformedMarker {
                    key: PartKey::Unkeyed,
                    marker: MalformedMarker {
                        marker: MarkerName::Place(2),
                        fault: MarkerFault::NotObject,
                    },
                },
                "written by SomeEditor 2.3, Marker number 3 in section 5: it isn't a JSON \
                 object, so it is skipped",
            ),
            (
                ContentProblem::DuplicateMarker {
                    key: PartKey::Name("a.json".into()),
                    id,
                },
                "written by SomeEditor 2.3, Marker 00000000-0000-0000-0000-000000009f3c in the \
                 part \"a.json\" of section 5: a marker of its ID is held already, so it is \
                 skipped",
            ),
            (
                ContentProblem::MismatchedMarkerCopies { id },
                "written by SomeEditor 2.3, Marker 00000000-0000-0000-0000-000000009f3c of \
                 section 5: its copies differ, so the first to arrive is kept",
            ),
        ];
        for (problem, words) in cases {
            assert_eq!(report(problem), words);
        }
    }

    #[test]
    fn a_part_that_cannot_be_read_says_why() {
        let cases = [
            (
                ReadPartError::MalformedPartIndex {
                    section: 3,
                    problems: vec![PartIndexProblem::NameTwice("a.png".into())],
                },
                "The part index of section 3 lists the part \"a.png\" twice",
            ),
            (
                ReadPartError::Unusable {
                    section: 3,
                    blockers: vec![
                        SectionBlocker::Compression("zstd".into()),
                        SectionBlocker::IndexLayout("tree".into()),
                    ],
                },
                "Section 3's parts can't be read, since this reader can't use its compression \
                 `zstd` or its part index layout `tree`",
            ),
        ];
        for (error, words) in cases {
            assert_eq!(error.to_string(), words);
        }
    }
}
