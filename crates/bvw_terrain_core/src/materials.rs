//! Soil layers and material rules
//!
//! This module uses [`Materials`] to choose a material for each solid voxel.
//! The base material, soil layers and rules read the inputs kept for that
//! column. The caller decides which voxels lie below the surface.
//!
//! # Soil layers and depth
//!
//! A voxel's depth is d = h − (y + 0.5), with h its column's kept surface.
//! With T₀ = 0 and Tᵢ the sum of the thicknesses of the first i enabled soil
//! layers, from the surface down, a voxel lies in soil layer i when
//! Tᵢ₋₁ < d ≤ Tᵢ, and in the base below them all. A disabled soil layer is
//! skipped and holds no voxels, so the ones below it move up, and a soil
//! layer of thickness 0 holds none.
//!
//! # Material rules
//!
//! Rules are tested from the top of the stack down, and the first whose
//! conditions all hold gives its material. Where none holds, the voxel's
//! soil layer gives its material, or the base material below them all. A
//! rule with no conditions matches every solid voxel, and a disabled rule
//! is skipped.
//!
//! - **A range** holds when from ≤ x < to, with an open end left out of the
//!   test. Where its ends meet or cross, it's empty. Its input is the
//!   voxel's height, the centre y + 0.5; its depth; its depth below a cave
//!   or its height above a cave, below; or one of its column's: the slope,
//!   the surface height, a noise field, and the inputs below that the
//!   terrain doesn't work out yet.
//! - **A soil layers condition** holds when the voxel lies in one of the
//!   enabled soil layers it names, or in the base when it names the base.
//!   One that names no soil layer and not the base never holds, and nor
//!   does a key naming a disabled soil layer.
//! - **A chance** holds when the voxel's chance hash falls below it: the
//!   crate's integer hash of the rule's key's two 64-bit halves, high
//!   first, then the voxel's x, y and z, whose top 53 bits times 2⁻⁵³ give
//!   a number in 0..1. So chance 0 never holds and chance 1 always does,
//!   and two rules of the same chance speckle different voxels.
//!
//! A soil layer's thickness and a rule's range ends and chances are each a
//! number or a curve over one of a column's inputs, evaluated once per
//! column over its kept inputs, which are rounded to their fixed point, so
//! live and stored columns give the same bits.
//!
//! # Painted maps
//!
//! A value map and a cue reading read the kept inputs of a column, which
//! a column of no kept input reads as 0, as an unpainted cell does.
//!
//! # Water
//!
//! A column's water depth, distance to water, height above water and flow
//! are the kept values the rivers and lakes pass leaves. Without water,
//! every column is dry, more than the cap from water: depth and flow read
//! 0, distance 8⅓, and height above water has no value, so a range over it
//! never holds and a curve over it gives its last point's value, or +∞ for
//! terraces. A nearest water condition holds where the column's nearest
//! water, within the cap, is of one of its kinds. A wet column's base top
//! is never above its highest water voxel.
//!
//! # Cave floors and ceilings
//!
//! Two inputs of a voxel (x, y, z) let a rule dress cave floors and
//! ceilings, measured in its column to the nearest cave air: a voxel whose
//! centre lies below the terrain surface and that an enabled cave carver
//! carves. Air and `Unset` above the surface aren't cave air.
//!
//! - **Depth below a cave** is y_a − (y + 0.5), with y_a the lowest voxel
//!   above the voxel that is cave air. The top voxel of a cave floor has
//!   0.5 and the next 1.5, so a range below n holds n voxels.
//! - **Height above a cave** is (y + 0.5) − (y_b + 1), with y_b the highest
//!   voxel below it that is cave air. The bottom voxel of a cave ceiling
//!   has 0.5.
//!
//! With no cave air in that direction, the input is infinite: a range with
//! an open upper end holds, and one with a closed upper end doesn't. A
//! wall, beside cave air rather than above or below it, has neither. They
//! are inputs of ranges only: no curve follows them.
//!
//! A rule looks only as far as its range needs: up to its upper end, or to
//! its lower end where the upper is open, since past that the range holds
//! or not whatever lies further. A column scans as far as the furthest any
//! rule that can match in it needs, and no further than the carvers' reach
//! says cave air can be: up to the terrain surface, and down to where no
//! enabled carver can carve, below its depths or its heights. Cave air past
//! the scan reads as none, so an input reads infinite there, which no
//! rule's range can tell apart. See [`Materials::scan_limits`] and
//! [`NearCaves`].
//!
//! Whether a voxel is cave air is the caller's to say, a voxel at a time:
//! [`Materials::near_caves`] scans from one voxel alone, and
//! [`Materials::column_near_caves`] works out a run of voxels down a
//! column as running counts, scanning past its ends only as far as the
//! rules need. Both give the same bits.
//!
//! # A column, and runs down it
//!
//! [`Materials::column`] works out a column's soil layers' depths Tᵢ, and
//! every enabled rule's range ends and chances, once, with whether each rule
//! can match in the column at all. A [`MaterialTile`] holds them for every
//! cell of a [`ColumnTile`], so live and stored columns share this part.
//! [`Materials::choice`] gives one voxel's material alone, and
//! [`Materials::column_choices`] the materials of many voxels down a column
//! as runs: a run breaks wherever the soil layer changes or any rule's
//! range over height or depth starts or stops holding, and a chance is
//! still hashed per voxel. Both give the same bits.
//!
//! A material is given as a choice, an index into [`Materials::choices`],
//! which holds each choice's material ID, so that a caller maps the IDs to
//! its own indexes once.
//!
//! # At coarse LOD levels
//!
//! A coarse cell that is solid takes the material level 0 gives its
//! topmost voxel: the highest voxel of the cell, in its minimum corner's
//! column, whose centre lies below the surface, carved or not. See
//! [`topmost`]. A rule over depth below a cave or height above a cave scans
//! the caves from that voxel as it would at level 0, at level 0's voxels.
//!
//! # The base top
//!
//! [`Materials::base_top`] gives a column's base top, below which soil
//! layers and material rules leave only the base material: in every build,
//! so that a game gives the fill column's from its kept inputs. With
//! `precompute`, `Materials::base_top_over` gives the same over a box of
//! columns, from the bounds on its kept inputs, and `matching_nothing` says
//! which rules can match nothing, and why, from the settings alone.

use uuid::Uuid;

use crate::caves::{Caves, Reach};
use crate::column::{
    ColumnTile, KeptColumn, KeptInput, TILE_EDGE, fixed, kept_inputs, kept_place,
};
use crate::curve::{BuiltInInput, Input, Setting};
use crate::hash::hash;
use crate::settings::{ConditionKind, TerrainSettings, WaterKind};

/// A terrain's soil layers, base material and material rules, ready to
/// choose materials.
#[derive(Clone, Debug)]
pub struct Materials {
    /// The enabled soil layers, from the surface down.
    soil_layers: Vec<SoilPlan>,
    /// The enabled rules, from the top of the stack down: the order they're
    /// tested in.
    rules: Vec<RulePlan>,
    /// Each choice's material ID: the soil layers', the base material's,
    /// then the rules' from the bottom of the stack up.
    choices: Vec<u32>,
    /// The base material.
    base_material: u32,
    /// The keys of the inputs a column keeps, in the order of
    /// [`kept_inputs`].
    kept: Vec<KeptInput>,
    /// How many numbers a column's evaluation holds: its surface, each soil
    /// layer's depth, every rule's range ends over height and depth and
    /// chances, then every rule's range ends over the cave inputs.
    stride: usize,
    /// Where the rules' range ends over the cave inputs start among a
    /// column's numbers.
    cave_start: usize,
    /// The reach of each enabled cave carver that can carve.
    reaches: Vec<Reach>,
    /// The most depth at which any enabled carver can carve: −∞ with none.
    deepest: f64,
    /// The least height at which any enabled carver can carve: +∞ with
    /// none.
    lowest_height: f64,
}

/// A voxel's depth below a cave and height above a cave, each infinite
/// where its column holds no cave air in that direction within the scan:
/// see [the module](self)'s § Cave floors and ceilings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NearCaves {
    /// y_a − (y + 0.5), with y_a the lowest cave air above the voxel.
    pub depth_below: f64,
    /// (y + 0.5) − (y_b + 1), with y_b the highest cave air below it.
    pub height_above: f64,
}

impl NearCaves {
    /// No cave air above or below: both inputs infinite.
    pub const NONE: Self = Self {
        depth_below: f64::INFINITY,
        height_above: f64::INFINITY,
    };
}

/// An enabled soil layer.
#[derive(Clone, Debug)]
struct SoilPlan {
    thickness: Setting,
}

/// An enabled material rule, with its conditions sorted by what they read.
#[derive(Clone, Debug)]
struct RulePlan {
    /// Its material.
    material: u32,
    /// Its choice.
    choice: u32,
    /// The hash of its key's two halves, which its chances hash on from.
    seed: u64,
    /// Whether a condition of it never holds, anywhere.
    never: bool,
    /// Its ranges over an input of the column.
    column_ranges: Vec<ColumnRange>,
    /// Its ranges over the voxel's height or depth.
    voxel_ranges: Vec<VoxelRange>,
    /// Its ranges over the voxel's depth below a cave or height above a
    /// cave.
    cave_ranges: Vec<CaveRange>,
    /// Which kinds of water, sea, lake and river, every nearest water
    /// condition of it holds for, or none where it has none.
    water: Option<[bool; 3]>,
    /// Which soil layers, and last the base, every soil layers condition of
    /// it holds in, or none where it has none.
    soil: Option<Vec<bool>>,
    /// Its chances.
    chances: Vec<Setting>,
    /// Where its range ends and chances start among a column's numbers.
    first: usize,
    /// Where its range ends over the cave inputs start among a column's
    /// numbers.
    cave_first: usize,
}

/// A range over the voxel's depth below a cave or height above a cave.
#[derive(Clone, Debug)]
struct CaveRange {
    over: Cave,
    from: Option<Setting>,
    to: Option<Setting>,
}

/// Which cave input a range is over: depth below a cave, found by scanning
/// up, or height above a cave, found by scanning down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cave {
    Below,
    Above,
}

/// A range over an input of the column.
#[derive(Clone, Debug)]
struct ColumnRange {
    input: Input,
    from: Option<Setting>,
    to: Option<Setting>,
}

/// A range over the voxel's height or depth.
#[derive(Clone, Debug)]
struct VoxelRange {
    over: Over,
    from: Option<Setting>,
    to: Option<Setting>,
}

/// What a voxel's range is over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Over {
    Height,
    Depth,
}

/// A column's soil layers' depths and its rules' range ends and chances,
/// worked out from its kept inputs: see [`Materials::column`].
#[derive(Clone, Debug, PartialEq)]
pub struct ColumnMaterials {
    numbers: Vec<f64>,
    possible: Vec<bool>,
}

impl ColumnMaterials {
    /// Returns a view of the column's values.
    pub fn view(&self) -> ColumnView<'_> {
        ColumnView {
            numbers: &self.numbers,
            possible: &self.possible,
        }
    }
}

/// A view of a column's soil layers' depths and its rules' range ends and
/// chances, in a [`ColumnMaterials`] or a [`MaterialTile`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColumnView<'a> {
    /// The surface, each soil layer's depth Tᵢ, then each rule's range ends
    /// and chances, from the top of the stack down.
    numbers: &'a [f64],
    /// Whether each rule can match in the column, from the top down.
    possible: &'a [bool],
}

impl ColumnView<'_> {
    /// Returns the column's kept surface, in voxels.
    pub fn surface(&self) -> f64 {
        self.numbers[0]
    }

    /// Returns each enabled soil layer's depth Tᵢ, the sum of its thickness
    /// and those above it, from the surface down.
    pub fn depths(&self, materials: &Materials) -> &[f64] {
        &self.numbers[1..1 + materials.soil_layers.len()]
    }

    /// Returns every enabled rule's range ends over height and depth, from
    /// and to, −∞ and +∞ where open, and its chances, from the top of the
    /// stack down, each rule's ranges first.
    pub fn ends_and_chances(&self, materials: &Materials) -> &[f64] {
        &self.numbers[1 + materials.soil_layers.len()..materials.cave_start]
    }

    /// Returns every enabled rule's range ends over depth below a cave and
    /// height above a cave, from and to, −∞ and +∞ where open, from the top
    /// of the stack down.
    pub fn cave_ends(&self, materials: &Materials) -> &[f64] {
        &self.numbers[materials.cave_start..self.numbers.len() - 1]
    }

    /// Returns the height of the column's highest water voxel, or none
    /// where it's dry.
    pub fn highest_water_voxel(&self) -> Option<i32> {
        let last = self.numbers[self.numbers.len() - 1];
        last.is_finite().then_some(last as i32)
    }

    /// Returns whether each enabled rule can match in the column, from the
    /// top of the stack down: none can where a condition of it over the
    /// column fails, its chance is at most 0, a range over height or depth
    /// is empty, or a condition never holds.
    pub fn possible(&self) -> &[bool] {
        self.possible
    }
}

/// The soil layers' depths and rules' range ends and chances of every cell
/// of a [`ColumnTile`], worked out once with the tile.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialTile {
    stride: usize,
    rules: usize,
    numbers: Vec<f64>,
    possible: Vec<bool>,
}

impl MaterialTile {
    /// Returns the view of `cell`'s column.
    ///
    /// # Panics
    ///
    /// If `cell` lies outside the tile.
    pub fn column(&self, [i, j]: [u32; 2]) -> ColumnView<'_> {
        assert!(i < TILE_EDGE && j < TILE_EDGE, "a cell of a column tile");
        let at = (j * TILE_EDGE + i) as usize;
        ColumnView {
            numbers: &self.numbers[at * self.stride..(at + 1) * self.stride],
            possible: &self.possible[at * self.rules..(at + 1) * self.rules],
        }
    }
}

/// Returns the place of a kind of water among the three a nearest water
/// condition holds for: sea, lake, river.
fn kind_place(kind: WaterKind) -> usize {
    match kind {
        WaterKind::Sea => 0,
        WaterKind::Lake => 1,
        WaterKind::River => 2,
    }
}

/// The distance to water of a column with no water within the cap, in
/// voxels: 8⅓.
#[cfg(feature = "precompute")]
fn beyond_the_cap() -> f64 {
    fixed::distance_to_water(fixed::BEYOND_THE_CAP)
}

impl Materials {
    /// Returns the soil layers, base material and material rules of
    /// `settings`, ready to choose materials.
    pub fn new(settings: &TerrainSettings) -> Self {
        let enabled: Vec<_> = settings
            .soil_layers
            .iter()
            .filter(|layer| layer.enabled)
            .collect();
        let soil_layers: Vec<SoilPlan> = enabled
            .iter()
            .map(|layer| SoilPlan {
                thickness: layer.thickness.clone(),
            })
            .collect();
        let mut choices: Vec<u32> = enabled.iter().map(|layer| layer.material).collect();
        choices.push(settings.base_material);
        let count = soil_layers.len();
        let mut rules = Vec::new();
        for rule in settings.material_rules.iter().filter(|rule| rule.enabled) {
            let choice = choices.len() as u32;
            choices.push(rule.material);
            let (high, low) = rule.key.as_u64_pair();
            let mut plan = RulePlan {
                material: rule.material,
                choice,
                seed: hash(high, low),
                never: false,
                column_ranges: Vec::new(),
                voxel_ranges: Vec::new(),
                cave_ranges: Vec::new(),
                water: None,
                soil: None,
                chances: Vec::new(),
                first: 0,
                cave_first: 0,
            };
            for condition in &rule.conditions {
                match &condition.kind {
                    ConditionKind::Range { input, from, to } => {
                        let (from, to) = (from.clone(), to.clone());
                        match input {
                            Input::BuiltIn(BuiltInInput::Height) => {
                                plan.voxel_ranges.push(VoxelRange {
                                    over: Over::Height,
                                    from,
                                    to,
                                });
                            }
                            Input::BuiltIn(BuiltInInput::Depth) => {
                                plan.voxel_ranges.push(VoxelRange {
                                    over: Over::Depth,
                                    from,
                                    to,
                                });
                            }
                            Input::BuiltIn(BuiltInInput::DepthBelowCave) => {
                                plan.cave_ranges.push(CaveRange {
                                    over: Cave::Below,
                                    from,
                                    to,
                                });
                            }
                            Input::BuiltIn(BuiltInInput::HeightAboveCave) => {
                                plan.cave_ranges.push(CaveRange {
                                    over: Cave::Above,
                                    from,
                                    to,
                                });
                            }
                            // The one checker refuses it.
                            Input::BuiltIn(BuiltInInput::SurfaceBelow) => {
                                plan.never = true
                            }
                            input => plan.column_ranges.push(ColumnRange {
                                input: input.clone(),
                                from,
                                to,
                            }),
                        }
                    }
                    ConditionKind::SoilLayers {
                        soil_layers: keys,
                        base,
                    } => {
                        let mut holds: Vec<bool> = enabled
                            .iter()
                            .map(|layer| keys.contains(&layer.key))
                            .collect();
                        holds.push(*base);
                        let soil = plan.soil.get_or_insert_with(|| vec![true; count + 1]);
                        for (soil, holds) in soil.iter_mut().zip(holds) {
                            *soil &= holds;
                        }
                    }
                    ConditionKind::NearestWater { water } => {
                        let mut holds = [false; 3];
                        for kind in water {
                            holds[kind_place(*kind)] = true;
                        }
                        let kinds = plan.water.get_or_insert([true; 3]);
                        for (kind, holds) in kinds.iter_mut().zip(holds) {
                            *kind &= holds;
                        }
                    }
                    ConditionKind::Chance { chance } => plan.chances.push(chance.clone()),
                }
            }
            if let Some(soil) = &plan.soil {
                plan.never |= !soil.contains(&true);
            }
            // Without water, no column has any within the cap.
            if let Some(kinds) = &plan.water {
                plan.never |= !settings.water.enabled || !kinds.contains(&true);
            }
            rules.push(plan);
        }
        rules.reverse();
        let mut stride = 1 + count;
        for rule in &mut rules {
            rule.first = stride;
            stride += 2 * rule.voxel_ranges.len() + rule.chances.len();
        }
        let cave_start = stride;
        let reaches: Vec<Reach> = Caves::new(settings)
            .carvers()
            .iter()
            .filter_map(|carver| carver.reach())
            .collect();
        // Where no carver can carve, no voxel has cave air above or below
        // it, and a range with a closed upper end never holds.
        if reaches.is_empty() {
            for rule in &mut rules {
                rule.never |= rule.cave_ranges.iter().any(|range| range.to.is_some());
            }
        }
        for rule in &mut rules {
            rule.cave_first = stride;
            stride += 2 * rule.cave_ranges.len();
        }
        // The last number is the height of the column's highest water
        // voxel, +∞ where it's dry.
        stride += 1;
        let mut deepest = f64::NEG_INFINITY;
        let mut lowest_height = f64::INFINITY;
        for reach in &reaches {
            if reach.depth.most > deepest {
                deepest = reach.depth.most;
            }
            if reach.height.least < lowest_height {
                lowest_height = reach.height.least;
            }
        }
        Self {
            soil_layers,
            rules,
            choices,
            base_material: settings.base_material,
            kept: kept_inputs(settings),
            stride,
            cave_start,
            reaches,
            deepest,
            lowest_height,
        }
    }

    /// Returns each choice's material ID: each enabled soil layer's, from
    /// the surface down, the base material's, then each enabled rule's,
    /// from the bottom of the stack up.
    pub fn choices(&self) -> &[u32] {
        &self.choices
    }

    /// Returns the choice of the base material.
    pub fn base(&self) -> u32 {
        self.soil_layers.len() as u32
    }

    /// Returns the keys of the noise fields and value maps a column's
    /// evaluation reads, in their order: those of [`kept_inputs`].
    pub fn kept_inputs(&self) -> &[KeptInput] {
        &self.kept
    }

    /// Returns the column whose kept built-in values are `kept` and whose
    /// noise fields and value maps are `fields`, each in voxels' units, in
    /// the order of [`kept_inputs`](Self::kept_inputs): its soil layers' depths, and
    /// every enabled rule's range ends and chances, worked out once.
    pub fn column(&self, kept: &KeptColumn, fields: &[f64]) -> ColumnMaterials {
        let mut numbers = vec![0.0; self.stride];
        let mut possible = vec![false; self.rules.len()];
        self.work_out(kept, fields, &mut numbers, &mut possible);
        ColumnMaterials { numbers, possible }
    }

    /// Returns the [`base_top`](Self::base_top) of the column whose kept
    /// values are `kept` and `fields`, as [`column`](Self::column) takes
    /// them, working it out in `numbers` and `possible`, which it reuses.
    #[cfg(feature = "precompute")]
    pub(crate) fn base_top_of(
        &self,
        kept: &KeptColumn,
        fields: &[f64],
        (numbers, possible): (&mut Vec<f64>, &mut Vec<bool>),
    ) -> f64 {
        numbers.clear();
        numbers.resize(self.stride, 0.0);
        possible.clear();
        possible.resize(self.rules.len(), false);
        self.work_out(kept, fields, numbers, possible);
        self.base_top(ColumnView { numbers, possible })
    }

    /// Returns the soil layers' depths and rules' range ends and chances of
    /// every cell of `tile`, the fill column's where a cell holds it.
    ///
    /// # Panics
    ///
    /// If `tile` doesn't keep every noise field and value map these read.
    pub fn tile(&self, tile: &ColumnTile) -> MaterialTile {
        let at: Vec<(usize, f64)> = self
            .kept
            .iter()
            .map(|key| {
                let at = tile
                    .fields()
                    .iter()
                    .position(|field| field == key)
                    .expect("the tile keeps the inputs the materials read");
                (at, key.step())
            })
            .collect();
        let cells = (TILE_EDGE * TILE_EDGE) as usize;
        let rules = self.rules.len();
        let mut numbers = vec![0.0; cells * self.stride];
        let mut possible = vec![false; cells * rules];
        let mut fields = vec![0.0; at.len()];
        for j in 0..TILE_EDGE {
            for i in 0..TILE_EDGE {
                let cell = (j * TILE_EDGE + i) as usize;
                let values = tile.field_values([i, j]);
                for (field, &(at, step)) in fields.iter_mut().zip(&at) {
                    *field = fixed::value(values[at], step);
                }
                self.work_out(
                    tile.column([i, j]),
                    &fields,
                    &mut numbers[cell * self.stride..(cell + 1) * self.stride],
                    &mut possible[cell * rules..(cell + 1) * rules],
                );
            }
        }
        MaterialTile {
            stride: self.stride,
            rules,
            numbers,
            possible,
        }
    }

    /// Works a column out into `numbers` and `possible`: see
    /// [`column`](Self::column).
    fn work_out(
        &self,
        kept: &KeptColumn,
        fields: &[f64],
        numbers: &mut [f64],
        possible: &mut [bool],
    ) {
        let mut inputs = |input: &Input| self.column_input(input, kept, fields);
        numbers[0] = kept.surface();
        numbers[numbers.len() - 1] =
            kept.highest_water_voxel().map_or(f64::INFINITY, f64::from);
        let mut depth = 0.0;
        for (at, layer) in self.soil_layers.iter().enumerate() {
            depth += layer.thickness.value_or_last(&mut inputs);
            numbers[1 + at] = depth;
        }
        for (rule, possible) in self.rules.iter().zip(possible.iter_mut()) {
            let mut can = !rule.never;
            if let Some(kinds) = &rule.water {
                can &= kept.distance_to_water <= fixed::DISTANCE_TO_WATER_CAP
                    && kept
                        .nearest_water
                        .is_some_and(|kind| kinds[kind_place(kind)]);
            }
            for range in &rule.column_ranges {
                let holds = inputs(&range.input).is_some_and(|x| {
                    let from = range.from.as_ref().map(|s| s.value_or_last(&mut inputs));
                    let to = range.to.as_ref().map(|s| s.value_or_last(&mut inputs));
                    from.is_none_or(|from| from <= x) && to.is_none_or(|to| x < to)
                });
                can &= holds;
            }
            let mut at = rule.first;
            for range in &rule.voxel_ranges {
                let from = range
                    .from
                    .as_ref()
                    .map_or(f64::NEG_INFINITY, |s| s.value_or_last(&mut inputs));
                let to = range
                    .to
                    .as_ref()
                    .map_or(f64::INFINITY, |s| s.value_or_last(&mut inputs));
                numbers[at] = from;
                numbers[at + 1] = to;
                // Empty where its ends meet or cross: no x has from ≤ x < to.
                can &= from < to;
                at += 2;
            }
            for chance in &rule.chances {
                let chance = chance.value_or_last(&mut inputs);
                numbers[at] = chance;
                // No hash falls below a chance of 0 or less.
                can &= chance > 0.0;
                at += 1;
            }
            let mut at = rule.cave_first;
            for range in &rule.cave_ranges {
                let from = range
                    .from
                    .as_ref()
                    .map_or(f64::NEG_INFINITY, |s| s.value_or_last(&mut inputs));
                let to = range
                    .to
                    .as_ref()
                    .map_or(f64::INFINITY, |s| s.value_or_last(&mut inputs));
                numbers[at] = from;
                numbers[at + 1] = to;
                can &= from < to;
                at += 2;
            }
            *possible = can;
        }
    }

    /// Returns the value in a column of `input`, an input of a curve or of
    /// a range over the column, or none where it has none.
    fn column_input(
        &self,
        input: &Input,
        kept: &KeptColumn,
        fields: &[f64],
    ) -> Option<f64> {
        Some(match input {
            // A noise field's or a value map's, and 0 for a key that names
            // neither.
            Input::Key(_) | Input::Cue(_) => match kept_place(&self.kept, input) {
                Some(at) => fields[at],
                None => 0.0,
            },
            Input::BuiltIn(input) => match input {
                BuiltInInput::SurfaceHeight => kept.surface(),
                BuiltInInput::Slope => kept.slope(),
                BuiltInInput::WaterDepth => kept.water_depth(),
                BuiltInInput::Flow => fixed::value(kept.flow, fixed::FLOW),
                BuiltInInput::DistanceToWater => kept.distance(),
                BuiltInInput::HeightAboveWater => return kept.height_above_water(),
                // Inputs of a voxel, which no curve follows: the one
                // checker refuses them here.
                _ => 0.0,
            },
        })
    }

    /// Returns which soil layer a voxel of depth `depth` lies in, in
    /// `column`: the index of the first whose depth Tᵢ is at least `depth`,
    /// or the count of soil layers, for the base, below them all.
    pub fn soil_layer(&self, column: ColumnView<'_>, depth: f64) -> usize {
        let depths = column.depths(self);
        depths
            .iter()
            .position(|depth_i| depth <= *depth_i)
            .unwrap_or(depths.len())
    }

    /// Returns the choice of the solid voxel at `position`, in `column`, by
    /// evaluating it alone, where its depth below a cave and height above a
    /// cave are `near`, as [`near_caves`](Self::near_caves) gives them.
    pub fn choice(
        &self,
        column: ColumnView<'_>,
        position: [i32; 3],
        near: NearCaves,
    ) -> u32 {
        let [x, y, z] = position;
        let surface = column.surface();
        let height = f64::from(y) + 0.5;
        let depth = surface - height;
        let layer = self.soil_layer(column, depth);
        for (rule, possible) in self.rules.iter().zip(column.possible) {
            if *possible
                && self.voxel_ranges_hold(rule, column, height, depth)
                && cave_ranges_hold(rule, column, near)
                && soil_holds(rule, layer)
                && self.chances_hold(rule, column, [x, y, z])
            {
                return rule.choice;
            }
        }
        layer as u32
    }

    /// Puts in `choices` the choice of each solid voxel of `column`, at
    /// `at` along x and z, whose heights `ys` are, by rising height, as
    /// runs down the column, where each voxel's depth below a cave and
    /// height above a cave are `near`'s, as
    /// [`column_near_caves`](Self::column_near_caves) gives them, or
    /// infinite where `near` is none. Each is the choice
    /// [`choice`](Self::choice) gives it alone.
    ///
    /// # Panics
    ///
    /// If `ys`, `choices` and `near` differ in length.
    pub fn column_choices(
        &self,
        column: ColumnView<'_>,
        at: [i32; 2],
        ys: &[i32],
        near: Option<&[NearCaves]>,
        choices: &mut [u32],
    ) {
        assert_eq!(ys.len(), choices.len(), "a choice for each height");
        if let Some(near) = near {
            assert_eq!(ys.len(), near.len(), "cave inputs for each height");
        }
        if ys.is_empty() {
            return;
        }
        let surface = column.surface();
        let height = |y: i32| f64::from(y) + 0.5;
        let depth = |y: i32| surface - height(y);
        // Where each test changes along the column, each changing at most
        // once, since height rises and depth falls with y.
        let mut starts = vec![0];
        let mut split = |holds: &dyn Fn(i32) -> bool| {
            let first = holds(ys[0]);
            let change = ys.partition_point(|&y| holds(y) == first);
            if change < ys.len() {
                starts.push(change);
            }
        };
        let mut caves = false;
        for depth_i in column.depths(self) {
            split(&|y| depth(y) <= *depth_i);
        }
        for (rule, possible) in self.rules.iter().zip(column.possible) {
            if !*possible {
                continue;
            }
            caves |= !rule.cave_ranges.is_empty();
            let mut end = rule.first;
            for range in &rule.voxel_ranges {
                let (from, to) = (column.numbers[end], column.numbers[end + 1]);
                let x = |y: i32| match range.over {
                    Over::Height => height(y),
                    Over::Depth => depth(y),
                };
                split(&|y| from <= x(y));
                split(&|y| x(y) < to);
                end += 2;
            }
        }
        // The cave inputs change from voxel to voxel near caves, and a run
        // breaks wherever they do.
        let near = near.filter(|_| caves);
        if let Some(near) = near {
            for at in 1..near.len() {
                if near[at] != near[at - 1] {
                    starts.push(at);
                }
            }
        }
        starts.sort_unstable();
        starts.dedup();
        starts.push(ys.len());
        let mut candidates: Vec<&RulePlan> = Vec::new();
        for run in starts.windows(2) {
            let (first, end) = (run[0], run[1]);
            let y = ys[first];
            let layer = self.soil_layer(column, depth(y));
            let around = near.map_or(NearCaves::NONE, |near| near[first]);
            candidates.clear();
            for (rule, possible) in self.rules.iter().zip(column.possible) {
                if *possible
                    && self.voxel_ranges_hold(rule, column, height(y), depth(y))
                    && cave_ranges_hold(rule, column, around)
                    && soil_holds(rule, layer)
                {
                    candidates.push(rule);
                    // A rule without a chance matches every voxel of the
                    // run, so none below it is tested.
                    if rule.chances.is_empty() {
                        break;
                    }
                }
            }
            for (y, choice) in ys[first..end].iter().zip(&mut choices[first..end]) {
                let position = [at[0], *y, at[1]];
                *choice = candidates
                    .iter()
                    .find(|rule| self.chances_hold(rule, column, position))
                    .map_or(layer as u32, |rule| rule.choice);
            }
        }
    }

    /// Returns how many voxels a scan from a voxel of `column` tests, up
    /// for depth below a cave and down for height above a cave: the most
    /// that any rule that can match in the column needs. A range needs the
    /// voxels within its upper end, or within its lower end where the
    /// upper is open, and none where both are open: the k-th voxel up or
    /// down gives the input k − 0.5, so an end e needs the k with
    /// k − 0.5 < e. A scan stops sooner where no cave air can be: see
    /// [`near_caves`](Self::near_caves).
    pub fn scan_limits(&self, column: ColumnView<'_>) -> [u32; 2] {
        let mut limits = [0, 0];
        for (rule, possible) in self.rules.iter().zip(column.possible) {
            if !*possible {
                continue;
            }
            let mut at = rule.cave_first;
            for range in &rule.cave_ranges {
                let (from, to) = (column.numbers[at], column.numbers[at + 1]);
                at += 2;
                let end = match (&range.from, &range.to) {
                    (_, Some(_)) => to,
                    (Some(_), None) => from,
                    (None, None) => continue,
                };
                let limit = &mut limits[match range.over {
                    Cave::Below => 0,
                    Cave::Above => 1,
                }];
                let needs = voxels_within(end);
                if needs > *limit {
                    *limit = needs;
                }
            }
        }
        limits
    }

    /// Returns the depth below a cave and the height above a cave of the
    /// voxel at height `y` of `column`, scanning from it alone, where
    /// `carved` says whether the voxel of the column at a height is carved
    /// by an enabled carver.
    ///
    /// The scan up tests at most the first of
    /// [`scan_limits`](Self::scan_limits) voxels above, and stops at the
    /// first whose centre doesn't lie below the surface, or above which no
    /// carver reaches, shallower than its depths or higher than its
    /// heights. The scan down tests at most the second of them below, and
    /// stops at the first below which no carver reaches, deeper than its
    /// depths or lower than its heights. Past those, no enabled carver
    /// carves, and a voxel no carver reaches isn't tested either. An input
    /// whose scan finds no cave air is infinite.
    pub fn near_caves(
        &self,
        column: ColumnView<'_>,
        y: i32,
        carved: &mut dyn FnMut(i32) -> bool,
    ) -> NearCaves {
        let [up, down] = self.scan_limits(column);
        let surface = column.surface();
        NearCaves {
            depth_below: self
                .scan(surface, y, up, true, carved)
                .map_or(f64::INFINITY, |above| depth_below(above, y)),
            height_above: self
                .scan(surface, y, down, false, carved)
                .map_or(f64::INFINITY, |below| height_above(below, y)),
        }
    }

    /// Puts in `near` the depth below a cave and the height above a cave of
    /// each voxel of `column` whose heights `ys` are, by rising height,
    /// where `carved` says whether the voxel of the column at a height is
    /// carved by an enabled carver. Each is what
    /// [`near_caves`](Self::near_caves) gives it alone.
    ///
    /// Where `ys` are consecutive, they're running counts down and up the
    /// column, from `carved` at each of `ys` and a scan past either end as
    /// far as `near_caves` scans from that end. Elsewhere, as at coarse LOD
    /// levels, each voxel is scanned from alone.
    ///
    /// # Panics
    ///
    /// If `ys` and `near` differ in length.
    pub fn column_near_caves(
        &self,
        column: ColumnView<'_>,
        ys: &[i32],
        carved: &mut dyn FnMut(i32) -> bool,
        near: &mut [NearCaves],
    ) {
        assert_eq!(ys.len(), near.len(), "cave inputs for each height");
        let [up, down] = self.scan_limits(column);
        near.fill(NearCaves::NONE);
        if ys.is_empty() || (up == 0 && down == 0) {
            return;
        }
        let consecutive = ys
            .windows(2)
            .all(|pair| i64::from(pair[0]) + 1 == i64::from(pair[1]));
        if !consecutive {
            for (y, near) in ys.iter().zip(near.iter_mut()) {
                *near = self.near_caves(column, *y, carved);
            }
            return;
        }
        let surface = column.surface();
        let last = ys.len() - 1;
        let within = |from: i32, to: i32, limit: u32| {
            (i64::from(to) - i64::from(from)).unsigned_abs() <= u64::from(limit)
        };
        // Whether each voxel is cave air, asked once each.
        let air: Vec<bool> = ys.iter().map(|y| carved(*y)).collect();
        if up > 0 {
            let mut above = self.scan(surface, ys[last], up, true, carved);
            for at in (0..=last).rev() {
                if let Some(a) = above.filter(|a| within(ys[at], *a, up)) {
                    near[at].depth_below = depth_below(a, ys[at]);
                }
                if air[at] {
                    above = Some(ys[at]);
                }
            }
        }
        if down > 0 {
            let mut below = self.scan(surface, ys[0], down, false, carved);
            for at in 0..=last {
                if let Some(b) = below.filter(|b| within(*b, ys[at], down)) {
                    near[at].height_above = height_above(b, ys[at]);
                }
                if air[at] {
                    below = Some(ys[at]);
                }
            }
        }
    }

    /// Returns the nearest cave air to the voxel at height `y`, of a column
    /// of kept surface `surface`, up where `up` and down otherwise, testing
    /// at most `limit` voxels and none where no enabled carver can carve.
    fn scan(
        &self,
        surface: f64,
        y: i32,
        limit: u32,
        up: bool,
        carved: &mut dyn FnMut(i32) -> bool,
    ) -> Option<i32> {
        for k in 1..=i64::from(limit) {
            let at = match up {
                true => i64::from(y) + k,
                false => i64::from(y) - k,
            };
            let Ok(at) = i32::try_from(at) else {
                return None;
            };
            let height = f64::from(at) + 0.5;
            let depth = surface - height;
            // Once no carver can carve here or further on, none can past
            // it: depth falls and height rises going up.
            let further = match up {
                true => {
                    depth > 0.0
                        && self.reaches.iter().any(|reach| {
                            depth >= reach.depth.least && height <= reach.height.most
                        })
                }
                false => self.reaches.iter().any(|reach| {
                    depth <= reach.depth.most && height >= reach.height.least
                }),
            };
            if !further {
                return None;
            }
            // A voxel no carver reaches isn't tested.
            let reached = depth > 0.0
                && self.reaches.iter().any(|reach| reach.holds(depth, height));
            if reached && carved(at) {
                return Some(at);
            }
        }
        None
    }

    /// Returns whether every range of `rule` over height or depth holds at
    /// `height` and `depth`, in `column`.
    fn voxel_ranges_hold(
        &self,
        rule: &RulePlan,
        column: ColumnView<'_>,
        height: f64,
        depth: f64,
    ) -> bool {
        let mut at = rule.first;
        rule.voxel_ranges.iter().all(|range| {
            let (from, to) = (column.numbers[at], column.numbers[at + 1]);
            at += 2;
            let x = match range.over {
                Over::Height => height,
                Over::Depth => depth,
            };
            from <= x && x < to
        })
    }

    /// Returns whether every chance of `rule` holds at `position`, in
    /// `column`.
    fn chances_hold(
        &self,
        rule: &RulePlan,
        column: ColumnView<'_>,
        position: [i32; 3],
    ) -> bool {
        if rule.chances.is_empty() {
            return true;
        }
        let at = rule.first + 2 * rule.voxel_ranges.len();
        let drawn = chance_of(rule.seed, position);
        column.numbers[at..at + rule.chances.len()]
            .iter()
            .all(|chance| drawn < *chance)
    }
}

/// Returns whether every range of `rule` over depth below a cave or height
/// above a cave holds where they're `near`, in `column`.
fn cave_ranges_hold(rule: &RulePlan, column: ColumnView<'_>, near: NearCaves) -> bool {
    let mut at = rule.cave_first;
    rule.cave_ranges.iter().all(|range| {
        let (from, to) = (column.numbers[at], column.numbers[at + 1]);
        at += 2;
        let x = match range.over {
            Cave::Below => near.depth_below,
            Cave::Above => near.height_above,
        };
        // An infinite input meets an open upper end, and no closed one.
        from <= x && (range.to.is_none() || x < to)
    })
}

/// Returns how many voxels a range over a cave input needs scanned for its
/// end `end`: the most k with k − 0.5 < `end`, 0 where none is, and
/// `u32::MAX` past that.
fn voxels_within(end: f64) -> u32 {
    // NaN lies within neither test, and needs nothing.
    let needs_some = end > 0.5;
    if !needs_some {
        return 0;
    }
    let within_u32 = end < f64::from(u32::MAX);
    if !within_u32 {
        return u32::MAX;
    }
    let holds = |k: u32| f64::from(k) - 0.5 < end;
    // An estimate, then the exact test either side of it.
    let mut k = ((end + 0.5).ceil() as u32).saturating_sub(1);
    while k > 0 && !holds(k) {
        k -= 1;
    }
    while k < u32::MAX && holds(k + 1) {
        k += 1;
    }
    k
}

/// Returns the depth below a cave of the voxel at height `y` whose lowest
/// cave air above is at `above`: y_a − (y + 0.5).
fn depth_below(above: i32, y: i32) -> f64 {
    f64::from(above) - (f64::from(y) + 0.5)
}

/// Returns the height above a cave of the voxel at height `y` whose highest
/// cave air below is at `below`: (y + 0.5) − (y_b + 1).
fn height_above(below: i32, y: i32) -> f64 {
    (f64::from(y) + 0.5) - (f64::from(below) + 1.0)
}

/// Returns whether `rule`'s soil layers conditions hold in the soil layer
/// `layer`, the count of soil layers for the base.
fn soil_holds(rule: &RulePlan, layer: usize) -> bool {
    rule.soil.as_ref().is_none_or(|soil| soil[layer])
}

/// Returns the chance hash of the voxel at `position` for the rule `key`:
/// the crate's integer hash of the key's two 64-bit halves, high first,
/// then x, y and z.
pub fn chance_hash(key: Uuid, position: [i32; 3]) -> u64 {
    let (high, low) = key.as_u64_pair();
    hash_position(hash(high, low), position)
}

/// Returns the number in 0..1 a chance hash gives: its top 53 bits times
/// 2⁻⁵³, exactly.
pub fn chance_value(hash: u64) -> f64 {
    (hash >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
}

/// Returns the number in 0..1 drawn for `position` from a rule's `seed`.
fn chance_of(seed: u64, position: [i32; 3]) -> f64 {
    chance_value(hash_position(seed, position))
}

/// Returns the hash of `position`'s x, y and z mixed into `seed`.
fn hash_position(seed: u64, [x, y, z]: [i32; 3]) -> u64 {
    hash(hash(hash(seed, x), y), z)
}

/// Returns the height of the topmost voxel of the cell at LOD level
/// `level` whose minimum corner is at the height `corner`, in a column of
/// kept surface `surface`: the highest voxel of the cell whose centre lies
/// below the surface, or none where the cell's minimum corner doesn't, so
/// the cell isn't solid.
pub fn topmost(surface: f64, level: u8, corner: i32) -> Option<i32> {
    let below = |y: i64| (y as f64) + 0.5 < surface;
    let corner = i64::from(corner);
    if !below(corner) {
        return None;
    }
    let mut top = corner + (1i64 << level) - 1;
    if !below(top) {
        // The highest voxel below the surface lies within the cell: the
        // greatest y below h − 0.5, found from its estimate by the cut's own
        // test.
        let mut y = ((surface - 0.5).ceil() as i64 - 1).clamp(corner, top);
        while !below(y) {
            y -= 1;
        }
        while y < top && below(y + 1) {
            y += 1;
        }
        top = y;
    }
    Some(top as i32)
}

/// What a cell of a column is: see [`cell_kind`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellKind {
    /// Nothing: above the surface and the water.
    Unset,
    /// The water material.
    Water,
    /// Solid below the surface, taking its topmost voxel's material.
    Solid,
    /// Solid, directly under the cell holding the column's highest water
    /// voxel at a coarse level: it takes the bed's material, which the
    /// voxel just below the surface has, as if it were solid.
    Bed,
}

/// Returns what the cell at LOD level `level` whose minimum corner is at
/// the height `corner` is, in `column`.
///
/// The cell is water when level 0 is water at its minimum corner, a voxel
/// above the surface whose centre lies below the water level, or when it
/// holds the column's highest water voxel, which is water even where the
/// surface rises above its centre. Otherwise it's solid where level 0 is at
/// its minimum corner, and the cell under the one holding the highest water
/// voxel takes the bed's material at a coarse level.
pub fn cell_kind(column: &KeptColumn, level: u8, corner: i32) -> CellKind {
    let solid = topmost(column.surface(), level, corner).is_some();
    if let (Some(voxel), Some(water)) =
        (column.highest_water_voxel(), column.own_water_level())
    {
        let holds = (i64::from(voxel) >> level) << level;
        let corner_y = i64::from(corner);
        if corner_y == holds {
            return CellKind::Water;
        }
        if !solid && f64::from(corner) + 0.5 < fixed::value(water, fixed::HEIGHT) {
            return CellKind::Water;
        }
        if solid && level > 0 && corner_y + (1i64 << level) == holds {
            return CellKind::Bed;
        }
    }
    match solid {
        true => CellKind::Solid,
        false => CellKind::Unset,
    }
}

#[cfg(feature = "precompute")]
mod bounds;
#[cfg(feature = "precompute")]
pub use bounds::{NoMatch, NoMatchReason, matching_nothing};

impl Materials {
    /// Returns the base top of `column`: below it, soil layers and material
    /// rules leave only the base material.
    ///
    /// It's the surface less the column's total thickness, lowered to the
    /// lowest height at which any enabled rule can match in the column,
    /// where that's lower. A rule's lowest is the highest floor its
    /// conditions set: a range over height its from end, a range over
    /// depth the surface less its to end, a soil layers condition that
    /// doesn't name the base the surface less the total thickness, a range
    /// over depth below a cave the lowest cave air can be less the voxels
    /// its to end holds, and a range over height above a cave the lowest
    /// cave air can be. An open end sets no floor, nor does any other
    /// condition, and a rule with no floor can match at any depth. A rule
    /// that can't match in the column at all, and a rule whose material is
    /// the base material, don't lower it.
    ///
    /// The lowest cave air can be is the surface less the deepest any
    /// enabled carver reaches, or the lowest of the carvers' heights where
    /// that's higher, +∞ where no carver can carve. A range below n over
    /// depth below a cave holds the n voxels under cave air, k − 0.5 < n,
    /// so the floor is the lowest cave air less n where n is whole, and
    /// less the count of those voxels where it isn't.
    pub fn base_top(&self, column: ColumnView<'_>) -> f64 {
        let surface = column.surface();
        let total = column.depths(self).last().copied().unwrap_or(0.0);
        let mut base_top = surface - total;
        for (rule, possible) in self.rules.iter().zip(column.possible) {
            if !*possible || rule.material == self.base_material {
                continue;
            }
            let mut lowest = f64::NEG_INFINITY;
            let mut raise = |floor: f64| {
                if floor > lowest {
                    lowest = floor;
                }
            };
            let mut at = rule.first;
            for range in &rule.voxel_ranges {
                let (from, to) = (column.numbers[at], column.numbers[at + 1]);
                match range.over {
                    Over::Height if range.from.is_some() => raise(from),
                    Over::Depth if range.to.is_some() => raise(surface - to),
                    _ => {}
                }
                at += 2;
            }
            let lowest_cave = self.lowest_cave(surface);
            let mut at = rule.cave_first;
            for range in &rule.cave_ranges {
                let to = column.numbers[at + 1];
                at += 2;
                if range.to.is_some() {
                    raise(cave_floor(range.over, lowest_cave, to));
                }
            }
            if rule.soil.as_ref().is_some_and(|soil| !soil[soil.len() - 1]) {
                raise(surface - total);
            }
            if lowest < base_top {
                base_top = lowest;
            }
        }
        // A wet column's base top is never above its highest water voxel,
        // which may lie below the surface.
        if let Some(voxel) = column.highest_water_voxel()
            && f64::from(voxel) < base_top
        {
            base_top = f64::from(voxel);
        }
        base_top
    }

    /// Returns the lowest height cave air can be at in a column whose
    /// surface is `surface`: see [`base_top`](Self::base_top).
    fn lowest_cave(&self, surface: f64) -> f64 {
        let under = surface - self.deepest;
        match self.lowest_height > under {
            true => self.lowest_height,
            false => under,
        }
    }
}

/// Returns the floor a range over the cave input `over`, whose to end is at
/// most `to`, sets on the voxels it matches, where cave air can be no lower
/// than `lowest_cave`: see [`Materials::base_top`].
fn cave_floor(over: Cave, lowest_cave: f64, to: f64) -> f64 {
    match over {
        Cave::Below => lowest_cave - f64::from(voxels_within(to)),
        Cave::Above => lowest_cave,
    }
}

#[cfg(feature = "precompute")]
impl Materials {
    /// Returns a base top over a box of columns, no higher than any of its
    /// columns' [`base_top`](Self::base_top), from `bound`, the bounds over
    /// the box on the kept inputs, for these settings.
    ///
    /// It's the lowest surface less the most the enabled soil layers can
    /// add up to, lowered to the lowest any enabled rule can match within
    /// the box, from the bounds on its range ends. A rule is left out where
    /// the bounds of its conditions over the box show it can't match
    /// anywhere in it.
    pub fn base_top_over(&self, bound: &crate::surface::KeptBound) -> f64 {
        bounds::base_top_over(self, bound, None)
    }

    /// Bounds the base top where material rules can read terrain water.
    pub fn base_top_over_water(
        &self,
        bound: &crate::surface::KeptBound,
        water: &crate::rivers::Bounds,
    ) -> f64 {
        bounds::base_top_over(self, bound, Some(water))
    }
}
