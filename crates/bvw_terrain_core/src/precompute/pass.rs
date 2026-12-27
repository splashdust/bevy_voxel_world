//! Passes over the whole terrain
//!
//! This module keeps results from the stages that run before column
//! generation. Stream power runs from the lowest erosion step upwards. The
//! rivers and lakes pass follows when water is enabled. Tests can append
//! another pass to exercise reuse.

use std::fmt;
use std::sync::Arc;

use bvw_world_file::Compression;
use bvw_world_file::part_index::ColumnsKey;
use uuid::Uuid;

use super::Stage;
use super::inputs::{InputsHash, Writing};
use super::result::Object;
use super::rivers::{RiversPass, RiversResult};
use super::stream_power::{StreamPowerPass, StreamPowerResult};
use crate::column::KeptColumn;
use crate::cue_map::PaintedMaps;
use crate::settings::TerrainSettings;
use crate::stream_power::{Change, NodeGrid};

/// A pass over the whole world, as a stage of a run: what it works out
/// from the settings and the results of the passes before it.
#[derive(Clone, Debug)]
pub(super) enum Pass {
    /// An erosion step's stream power.
    StreamPower(StreamPowerPass),
    /// The rivers and lakes pass.
    Rivers(RiversPass),
    /// The crate's tests' own pass.
    #[cfg(test)]
    Test(super::test_pass::TestPass),
}

/// What a pass over the whole world gives, decoded, as the precomputed
/// columns read it.
#[derive(Clone, Debug)]
pub(crate) enum PassResult {
    /// An erosion step's stream power's.
    StreamPower(StreamPowerResult),
    /// The rivers and lakes pass's.
    Rivers(RiversResult),
    /// The crate's tests' own pass's.
    #[cfg(test)]
    Test(Arc<super::test_pass::TestResult>),
}

/// Returns the passes over the whole world of `settings`, in stage order.
pub(super) fn passes(settings: &TerrainSettings) -> Vec<Pass> {
    #[allow(unused_mut, reason = "the crate's tests add their own pass")]
    let mut passes: Vec<Pass> = super::stream_power::passes(settings)
        .into_iter()
        .map(Pass::StreamPower)
        .collect();
    passes.extend(super::rivers::pass(settings).map(Pass::Rivers));
    #[cfg(test)]
    passes.extend(super::test_pass::TestPass::of(settings).map(Pass::Test));
    passes
}

impl Pass {
    /// Returns its stage.
    pub fn stage(&self) -> Stage {
        match self {
            Self::StreamPower(pass) => Stage::StreamPower(pass.step()),
            Self::Rivers(_) => Stage::RiversAndLakes,
            #[cfg(test)]
            Self::Test(_) => Stage::Test,
        }
    }

    /// Returns the hash of its inputs, given the results of the passes
    /// before it, in stage order, and the cells of the value maps the
    /// settings enable, `maps`, of which it hashes those it reads: see
    /// [`write_cells`](super::inputs::write_cells).
    pub fn inputs(&self, earlier: &[&PassResult], maps: &PaintedMaps) -> InputsHash {
        match self {
            Self::StreamPower(pass) => pass.inputs(earlier, maps),
            Self::Rivers(pass) => pass.inputs(earlier, maps),
            #[cfg(test)]
            Self::Test(pass) => pass.inputs(maps),
        }
    }

    /// Returns whether `result`, decoded from a kept result whose inputs
    /// match its own, fits it, so a run may take it. A rivers and lakes
    /// result with no water fits only where `dry` is allowed.
    pub fn fits(&self, result: &PassResult, dry: bool) -> bool {
        match (self, result) {
            (Self::StreamPower(pass), PassResult::StreamPower(result)) => {
                pass.fits(result)
            }
            (Self::Rivers(pass), PassResult::Rivers(result)) => pass.fits(result, dry),
            #[cfg(test)]
            (Self::Test(_), PassResult::Test(_)) => true,
            _ => false,
        }
    }

    /// Returns how many steps it works in, its units of work, between which
    /// a run pauses or is cancelled.
    pub fn steps(&self) -> usize {
        match self {
            Self::StreamPower(pass) => pass.steps(),
            Self::Rivers(pass) => pass.steps(),
            #[cfg(test)]
            Self::Test(pass) => pass.steps(),
        }
    }

    /// Works the pass out, given the results of the passes before it and
    /// the cells of the value maps the settings enable, `maps`, on up to
    /// `threads` threads, calling `proceed` before each step: when it
    /// returns false, the run is cancelled and the pass gives none.
    /// `stepped` is called after each step.
    pub fn work_out(
        &self,
        earlier: &[&PassResult],
        maps: &PaintedMaps,
        threads: usize,
        proceed: &(dyn Fn() -> bool + Sync),
        stepped: &dyn Fn(),
    ) -> Option<PassResult> {
        match self {
            Self::StreamPower(pass) => pass
                .work_out(earlier, maps, threads, proceed, stepped)
                .map(PassResult::StreamPower),
            Self::Rivers(pass) => pass
                .work_out(earlier, maps, threads, proceed, stepped)
                .map(PassResult::Rivers),
            #[cfg(test)]
            Self::Test(pass) => {
                let _ = (earlier, maps, threads);
                pass.work_out(proceed, stepped)
                    .map(|result| PassResult::Test(Arc::new(result)))
            }
        }
    }
}

impl PassResult {
    /// Returns the result of the pass of `stage` encoded as `bytes`, its
    /// kept result's own encoding after the inputs' hash, or none where it
    /// doesn't decode, or no pass of this release has that stage.
    pub fn decode(
        stage: Stage,
        bytes: &[u8],
        settings: &TerrainSettings,
    ) -> Option<Self> {
        match stage {
            Stage::StreamPower(step) => {
                // Older and current stored parts contain node counts but no
                // origin or spacing. They can only be read on the current grid.
                let grid = super::stream_power::grid_of(settings, step)?;
                let change = Change::decode(bytes)?;
                (change.counts() == grid.counts()).then(|| {
                    Self::StreamPower(StreamPowerResult {
                        step,
                        grid,
                        change: Arc::new(change),
                    })
                })
            }

            Stage::RiversAndLakes => RiversResult::decode(bytes).map(Self::Rivers),
            #[cfg(test)]
            Stage::Test => super::test_pass::TestResult::decode(bytes)
                .map(|result| Self::Test(Arc::new(result))),
            Stage::Columns => None,
        }
    }

    /// Returns it, if it's an erosion step's stream power's.
    pub fn stream_power(&self) -> Option<&StreamPowerResult> {
        match self {
            Self::StreamPower(result) => Some(result),
            _ => None,
        }
    }

    /// Returns its pass's own encoding.
    pub fn encode(&self) -> Vec<u8> {
        match self {
            Self::StreamPower(result) => result.change.encode(),
            Self::Rivers(result) => result.encode(),
            #[cfg(test)]
            Self::Test(result) => result.encode(),
        }
    }

    /// Returns the hash of its content.
    pub fn content(&self) -> InputsHash {
        Writing::new("bvw_terrain pass result")
            .bytes(&self.encode())
            .finish()
    }

    /// Returns whether it gives a hash per region of columns of the part
    /// its columns read, rather than counting as read by every column.
    pub fn by_region(&self) -> bool {
        match self {
            Self::StreamPower(_) | Self::Rivers(_) => true,
            #[cfg(test)]
            Self::Test(_) => true,
        }
    }

    /// Returns the hash of the part of it that the region of columns `key`
    /// reads, in `settings`, if it gives one per region.
    pub fn region(
        &self,
        key: ColumnsKey,
        region_edge: u32,
        settings: &TerrainSettings,
    ) -> Option<InputsHash> {
        match self {
            Self::StreamPower(result) => Some(result.region(key, region_edge, settings)),
            Self::Rivers(result) => Some(result.region(key, region_edge, settings)),
            #[cfg(test)]
            Self::Test(result) => Some(result.region(key, region_edge)),
        }
    }

    /// Returns it, if it's the rivers and lakes pass's.
    pub fn rivers(&self) -> Option<&RiversResult> {
        match self {
            Self::Rivers(result) => Some(result),
            _ => None,
        }
    }

    /// Applies it to the kept values of the column at `column`, after the
    /// surface's own evaluation. Stream power's change is part of the
    /// stack, so the surface adds it itself, and here it does nothing. So
    /// does the rivers and lakes pass's change to the surface, which the
    /// surface adds: what it leaves of the water is put in the column.
    pub fn apply(&self, column: [i64; 2], kept: &mut KeptColumn) {
        match self {
            Self::StreamPower(_) => {
                let _ = (column, kept);
            }
            Self::Rivers(result) => result.apply(column, kept),
            #[cfg(test)]
            Self::Test(result) => result.apply(column, kept),
        }
    }
}

/// A pass over the whole world's kept result, which the precomputed columns
/// and live columns read, held by its name as a world file holds it: its
/// part, compressed, as an [`Object`].
///
/// # Its encoding
///
/// Before compression, a kept result's part starts with the 32-byte
/// `blake3` hash of its pass's inputs, then holds the pass's own encoding.
/// So a kept result read back from a world file, stale or not, is compared
/// with a run's inputs as one held in memory is. The part is compressed
/// with `deflate`.
///
/// Its name says which pass it's of: `stream-power:<erosion step key>` for
/// an erosion step's stream power, `rivers-and-lakes` for the rivers and
/// lakes pass.
///
/// Stream power's own encoding is the node counts along x and z, as
/// unsigned LEB128 varints, then the change of height at each node in
/// 1/256 voxel, as one plane laid out as a `bvw:column-planes` plane is: in
/// rows along x, each value a zigzag LEB128 varint of its difference from
/// its left neighbour, a row's first from the first of the row above, and
/// the plane's first as it is.
#[derive(Clone)]
pub struct KeptResult {
    pub(super) name: String,
    pub(super) made_by: String,
    pub(super) object: Object,
    pub(super) inputs: Option<InputsHash>,
    pub(super) decoded: Option<PassResult>,
}

impl KeptResult {
    /// Returns the kept result of `stage`, `result`, whose inputs hash
    /// `inputs`, made by this release.
    pub(super) fn new(stage: Stage, inputs: InputsHash, result: PassResult) -> Self {
        let mut bytes = inputs.as_bytes().to_vec();
        bytes.extend(result.encode());
        let object =
            Object::new(Arc::from(Compression::Deflate.compress(bytes).as_slice()));
        Self {
            name: stage.name().unwrap_or_default(),
            made_by: crate::MADE_BY.to_owned(),
            object,
            inputs: Some(inputs),
            decoded: Some(result),
        }
    }

    /// Returns the kept result read back from its part, `object`, named
    /// `name` and made by `made_by`. A part that doesn't inflate, holds no
    /// hash, isn't of a pass this release has or doesn't decode is held as
    /// it is, and counts as no kept result.
    pub(super) fn stored(
        name: String,
        made_by: String,
        object: Object,
        settings: &TerrainSettings,
    ) -> Self {
        let bytes = Compression::Deflate
            .decompress(object.bytes().to_vec(), usize::MAX)
            .ok();
        let (inputs, decoded) = match &bytes {
            Some(bytes) if bytes.len() >= 32 => {
                let mut hash = [0; 32];
                hash.copy_from_slice(&bytes[..32]);
                let decoded = Stage::named(&name)
                    .filter(|_| made_by == crate::MADE_BY)
                    .and_then(|stage| PassResult::decode(stage, &bytes[32..], settings));
                (Some(InputsHash::from_bytes(hash)), decoded)
            }
            _ => (None, None),
        };
        Self {
            name,
            made_by,
            object,
            inputs,
            decoded,
        }
    }

    /// Returns its name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the version of `bvw_terrain` that made it.
    pub fn made_by(&self) -> &str {
        &self.made_by
    }

    /// Returns its part, compressed.
    pub fn object(&self) -> &Object {
        &self.object
    }

    /// Returns the hash of its pass's inputs, which its part starts with,
    /// or none where the part doesn't inflate or is too short to hold it.
    pub fn inputs(&self) -> Option<InputsHash> {
        self.inputs
    }

    /// Returns the erosion step's key and the change of its stream power,
    /// when this is the kept result of a stream power stage this release
    /// made and decoded. Live columns show it until a newer one lands.
    /// See [`Self::stream_power_on_grid`] for how a stored part gets its grid.
    pub fn stream_power(&self) -> Option<(Uuid, Arc<Change>)> {
        self.stream_power_on_grid()
            .map(|(step, _, change)| (step, change))
    }

    /// Returns the erosion step's key, its grid and its stream power change.
    /// A result made in memory retains its original grid. A stored part
    /// provides node counts only, so it uses the grid of the settings it
    /// was loaded with, when the counts match.
    pub fn stream_power_on_grid(&self) -> Option<(Uuid, NodeGrid, Arc<Change>)> {
        let result = self.decoded.as_ref()?.stream_power()?;
        Some((result.step, result.grid, Arc::clone(&result.change)))
    }

    /// The preview data of a finished rivers and lakes pass, where the
    /// result holds its water planes.
    pub fn rivers_and_lakes(&self) -> Option<RiversResult> {
        let result = self.decoded.as_ref()?.rivers()?;
        result.water.is_some().then(|| result.clone())
    }

    /// Returns its result, if this release's pass of its name gave it with
    /// these inputs.
    pub(super) fn usable(&self, inputs: InputsHash) -> Option<&PassResult> {
        match self.inputs == Some(inputs) && self.made_by == crate::MADE_BY {
            true => self.decoded.as_ref(),
            false => None,
        }
    }
}

impl fmt::Debug for KeptResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KeptResult")
            .field("name", &self.name)
            .field("made_by", &self.made_by)
            .field("object", &self.object)
            .field("inputs", &self.inputs)
            .finish()
    }
}

impl PartialEq for KeptResult {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.made_by == other.made_by
            && self.object == other.object
    }
}
