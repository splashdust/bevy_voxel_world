//! Timing noise fields and layers
//!
//! This module measures the work of each noise field and noise layer across a
//! tile. The evaluator in `bvw_terrain_core` reports when each piece
//! finishes. Live columns read the Bevy clock before the tile and at each
//! boundary, so they need no clock reads per column.
//!
//! Dividing the time between readings by the cell count gives the cost per
//! column for the piece that just finished. The mean covers up to 64 recent
//! tiles since that piece last changed.
//!
//! The digest for a field covers its settings, the terrain seed and every
//! field it depends on, including indirect dependencies. A layer that follows
//! the surface below also depends on the base height and all enabled entries
//! beneath it. A changed digest resets only the affected timings. Tiles
//! computed with an older digest contribute no samples.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bevy::platform::time::Instant;
use bvw_terrain_core::column::ColumnTile;
use bvw_terrain_core::curve::{CurveForm, Input, Setting};
use bvw_terrain_core::settings::{Blend, StackEntryKind, TerrainSettings};
use bvw_terrain_core::surface::{Piece, Surface};
use bvw_terrain_core::{BuiltInInput, hash};
use uuid::Uuid;

/// How many tiles' times a piece's figure is the mean of, at most: the
/// last ones.
pub const TIMED_TILES: usize = 64;

/// A noise field's or a noise layer's cost, measured as live columns work
/// out tiles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PieceCost {
    /// Its time a column, in nanoseconds: the mean over the tiles live
    /// columns have worked out since it last changed, at most the last
    /// [`TIMED_TILES`], of each tile's time for it over the tile's cells.
    Measured {
        /// The mean time a column, in nanoseconds.
        nanos_per_column: f64,
        /// How many tiles' times it's the mean of.
        tiles: usize,
    },
    /// No tile has been worked out with it since it last changed.
    NotMeasuredYet,
    /// No column works it out: a disabled noise layer, or a noise field
    /// that nothing a column works out follows.
    Unused,
}

/// Each piece's figure, shared between live columns' handle and every
/// state's source, across changes of settings.
#[derive(Default)]
pub(crate) struct Costs {
    pieces: Mutex<Pieces>,
}

#[derive(Default)]
struct Pieces {
    /// Every noise field's and noise layer's figure, by its key.
    figures: BTreeMap<Uuid, Figure>,
    /// The pieces a column works out under the current settings.
    used: BTreeSet<Uuid>,
}

struct Figure {
    /// The digest of the piece's settings and what it follows, under the
    /// settings the figure is for.
    digest: u64,
    /// Each tile's time a column for the piece, in nanoseconds, the latest
    /// last.
    per_column: VecDeque<f64>,
}

impl Costs {
    /// Settles on `settings`: each piece whose digest changed starts its
    /// figure afresh, a piece the settings no longer hold goes, and the
    /// rest keep theirs.
    pub fn settle(&self, settings: &TerrainSettings) {
        let digests = digests(settings);
        let used = Surface::new(settings)
            .worked_out()
            .into_iter()
            .map(Piece::key)
            .collect();
        let mut pieces = self.lock();
        pieces
            .figures
            .retain(|key, figure| digests.get(key) == Some(&figure.digest));
        for (key, digest) in digests {
            pieces.figures.entry(key).or_insert_with(|| Figure {
                digest,
                per_column: VecDeque::new(),
            });
        }
        pieces.used = used;
    }

    /// Returns the cost of the piece `key` under the settings it last
    /// settled on, or none if they hold no noise field or noise layer of
    /// that key.
    pub fn cost(&self, key: Uuid) -> Option<PieceCost> {
        let pieces = self.lock();
        let figure = pieces.figures.get(&key)?;
        if !pieces.used.contains(&key) {
            return Some(PieceCost::Unused);
        }
        Some(match mean(&figure.per_column) {
            Some(nanos_per_column) => PieceCost::Measured {
                nanos_per_column,
                tiles: figure.per_column.len(),
            },
            None => PieceCost::NotMeasuredYet,
        })
    }

    /// Returns the time a column, in nanoseconds, of each piece measured
    /// under `settings`' digests.
    pub fn measured(&self, recorder: &Recorder) -> BTreeMap<Uuid, f64> {
        let pieces = self.lock();
        recorder
            .digests
            .iter()
            .filter_map(|(key, digest)| {
                let figure = pieces.figures.get(key)?;
                let current = figure.digest == *digest;
                current
                    .then(|| mean(&figure.per_column))
                    .flatten()
                    .map(|mean| (*key, mean))
            })
            .collect()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Pieces> {
        self.pieces.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Returns the mean of `figures`, or none if there are none.
fn mean(figures: &VecDeque<f64>) -> Option<f64> {
    let count = figures.len();
    (count > 0).then(|| figures.iter().sum::<f64>() / count as f64)
}

/// What a source records its tiles' times into: the costs, and each
/// piece's digest under the source's settings.
#[derive(Clone)]
pub(crate) struct Recorder {
    costs: Arc<Costs>,
    digests: Arc<BTreeMap<Uuid, u64>>,
}

impl Recorder {
    /// Returns a recorder into `costs` for tiles worked out under
    /// `settings`.
    pub fn new(costs: &Arc<Costs>, settings: &TerrainSettings) -> Self {
        Self {
            costs: Arc::clone(costs),
            digests: Arc::new(digests(settings)),
        }
    }

    /// Records each piece's time across a tile of `cells` cells, for the
    /// pieces whose digest is still the current one.
    pub fn record(&self, times: &[(Piece, Duration)], cells: u32) {
        if cells == 0 {
            return;
        }
        let mut pieces = self.costs.lock();
        for (piece, time) in times {
            let key = piece.key();
            let Some(figure) = pieces.figures.get_mut(&key) else {
                continue;
            };
            if self.digests.get(&key) != Some(&figure.digest) {
                continue;
            }
            figure
                .per_column
                .push_back(time.as_nanos() as f64 / f64::from(cells));
            if figure.per_column.len() > TIMED_TILES {
                figure.per_column.pop_front();
            }
        }
    }
}

/// Works out `tile` with `surface`, and returns each piece's time across
/// it, with how many cells it worked out: Bevy's `Instant` is read once
/// before the tile and once as each piece finishes, never per column.
pub(crate) fn work_out_timed(
    surface: &Surface,
    tile: &mut ColumnTile,
) -> (Vec<(Piece, Duration)>, u32) {
    let mut times = Vec::new();
    let mut last = Instant::now();
    let cells = surface.work_out_tile_observed(tile, &mut |piece| {
        let now = Instant::now();
        times.push((piece, now.saturating_duration_since(last)));
        last = now;
    });
    (times, cells)
}

/// Returns the digest of each noise field and noise layer of `settings`,
/// by its key: of its own settings, without its name, and of what it
/// follows.
fn digests(settings: &TerrainSettings) -> BTreeMap<Uuid, u64> {
    let mut digests = Digests {
        settings,
        fields: BTreeMap::new(),
    };
    let mut all = BTreeMap::new();
    for field in &settings.noise_fields {
        all.insert(field.key, digests.field(field.key, &mut BTreeSet::new()));
    }
    let mut below = Vec::new();
    for (index, entry) in settings.stack.iter().enumerate() {
        let mut text = format!("{:?}|{:?}", entry.enabled, entry.kind);
        if let StackEntryKind::NoiseLayer(layer) = &entry.kind {
            let mut inputs = Vec::new();
            for setting in [&layer.height, &layer.opacity] {
                inputs_of(setting, &mut inputs);
            }
            if matches!(layer.blend, Blend::Max | Blend::Min) {
                inputs_of(&layer.smoothness, &mut inputs);
            }
            for input in &inputs {
                match input {
                    Input::Key(key) => {
                        let field = digests.field(*key, &mut BTreeSet::new());
                        text.push_str(&format!("|{key}:{field}"));
                    }
                    Input::BuiltIn(BuiltInInput::SurfaceBelow) => {
                        text.push_str(&format!("|below:{:?}", settings.base_height));
                        for beneath in &below[..index] {
                            text.push_str(&format!(":{beneath}"));
                        }
                    }
                    _ => {}
                }
            }
        }
        if let StackEntryKind::ErosionStep(step) = &entry.kind {
            // The gully filter's time reads its settings and the seed its
            // pivots hash, the fields its strength, weight and detail
            // follow, and the surface its pivots read.
            text = format!(
                "{:?}|{:?}|{:?}|{:?}",
                entry.enabled, step.gully_filter, step.seed, settings.seed
            );
            let mut inputs = Vec::new();
            for setting in [
                &step.gully_filter.strength,
                &step.gully_filter.weight,
                &step.gully_filter.detail,
            ] {
                inputs_of(setting, &mut inputs);
            }
            for input in &inputs {
                if let Input::Key(key) = input {
                    let field = digests.field(*key, &mut BTreeSet::new());
                    text.push_str(&format!("|{key}:{field}"));
                }
            }
            text.push_str(&format!("|below:{:?}", settings.base_height));
            for beneath in &below[..index] {
                text.push_str(&format!(":{beneath}"));
            }
        }
        let digest = digest(&text);
        // An entry beneath reaches a layer above that follows the surface
        // below only while it's enabled.
        below.push(match entry.enabled {
            true => digest,
            false => 0,
        });
        let gully = matches!(&entry.kind,
            StackEntryKind::ErosionStep(step) if step.gully_filter.enabled);
        if matches!(entry.kind, StackEntryKind::NoiseLayer(_)) || gully {
            all.insert(entry.key, digest);
        }
    }
    all
}

/// The digests of noise fields, each worked out once.
struct Digests<'a> {
    settings: &'a TerrainSettings,
    fields: BTreeMap<Uuid, u64>,
}

impl Digests<'_> {
    /// Returns the digest of the noise field `key`: of its settings, without
    /// its name, of the terrain seed, and of the fields its settings
    /// follow. A key no field has, or a field met again within
    /// `following`, which the one checker refuses as a cycle, digests as
    /// its key alone.
    fn field(&mut self, key: Uuid, following: &mut BTreeSet<Uuid>) -> u64 {
        if let Some(digest) = self.fields.get(&key) {
            return *digest;
        }
        let Some(field) = self
            .settings
            .noise_fields
            .iter()
            .find(|field| field.key == key)
        else {
            return digest(&key.to_string());
        };
        if !following.insert(key) {
            return digest(&key.to_string());
        }
        let mut field = field.clone();
        field.name.clear();
        let mut text = format!("{field:?}|{:?}", self.settings.seed);
        let mut inputs = Vec::new();
        for setting in [
            &field.roughness,
            &field.valley_smoothing,
            &field.slope_smoothing,
            &field.warp_strength,
        ] {
            inputs_of(setting, &mut inputs);
        }
        for steering in &field.steerings {
            inputs_of(&steering.target, &mut inputs);
            inputs_of(&steering.strength, &mut inputs);
        }
        for input in inputs {
            if let Input::Key(followed) = input {
                let followed_digest = self.field(followed, following);
                text.push_str(&format!("|{followed}:{followed_digest}"));
            }
        }
        following.remove(&key);
        let digest = digest(&text);
        self.fields.insert(key, digest);
        digest
    }
}

/// Adds the input of every curve of `setting`, its nested curves' included,
/// to `inputs`, each once.
fn inputs_of(setting: &Setting, inputs: &mut Vec<Input>) {
    let Setting::Curve(curve) = setting else {
        return;
    };
    if !inputs.contains(&curve.input) {
        inputs.push(curve.input.clone());
    }
    match &curve.form {
        CurveForm::Points { points, .. } => {
            for point in points {
                inputs_of(&point.value, inputs);
            }
        }
        CurveForm::Terraces(terraces) => {
            inputs_of(&terraces.step_height, inputs);
            inputs_of(&terraces.sharpness, inputs);
        }
    }
}

/// Returns a digest of `text`, through the crate's integer hash.
fn digest(text: &str) -> u64 {
    let bytes = text.as_bytes();
    let mut digest = hash(0x636f_7374_7321, bytes.len() as u64);
    for chunk in bytes.chunks(8) {
        let mut word = [0u8; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        digest = hash(digest, u64::from_le_bytes(word));
    }
    digest
}
