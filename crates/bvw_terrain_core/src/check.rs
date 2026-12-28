//! Checking terrain settings
//!
//! This module checks relationships between settings after
//! [`read`](crate::read) checks individual values. [`TerrainSettings::parse`]
//! and [`TerrainSettings::from_json`] use the same checks as
//! [`TerrainSettings::check`] for settings built in code.
//!
//! - a key that an earlier item has too, since a reference names one item;
//! - a reference to a key that no item has, or to an item of another kind
//!   than the reference names, such as an input naming a cue map;
//! - a cue map's `outside` naming a cue of another map;
//! - a field steering that follows the noise field it steers, and a cycle
//!   between noise fields, through their settings, their field steerings or
//!   both;
//! - slope-smoothed noise fields that follow one another deeper than
//!   [`DEEPEST_SLOPE_SMOOTHED_CHAIN`];
//! - a material ID that the world file's material table doesn't hold.
//!
//! A reference to a key that no item has isn't reported while some item's
//! own key doesn't read, since it may name that item, and a reference to an
//! item of a kind a reader doesn't know isn't judged.

use std::collections::{BTreeMap, BTreeSet};

use bvw_world_file::materials::MaterialTable;
use serde_json::Value;
use uuid::Uuid;

use crate::problem::{
    ItemKind, PaintedMapSection, PaintedMapSectionKind, PaintedMapSectionProblem,
    PathStep, Reference, SettingsFault, SettingsItem, SettingsProblem,
};
use crate::read::{FieldFacts, Follower, Reader, settings};
use crate::settings::{AlgorithmVersion, PaintedMapKind, TerrainSettings};
use crate::write::Writer;

impl TerrainSettings {
    /// Reads the settings from the bytes of a `bvw:terrain` part, before
    /// compression, at `algorithm_version`, the `algorithm_version`
    /// attribute of the section's entry. It checks them as it reads, and with
    /// `materials`, the world file's material table, it checks every
    /// material ID they name too. Without a table, it checks everything
    /// else.
    ///
    /// It gives every problem the one checker finds, a problem of reading
    /// such as a missing field among them, in the order of the part. It
    /// reads any algorithm version: whether this crate makes it is
    /// [`AlgorithmVersion::is_made`].
    ///
    /// Reading the JSON goes as deep as `serde_json` goes, 128 levels, so a
    /// part's curves nest about 40 deep.
    pub fn parse(
        part: &[u8],
        algorithm_version: AlgorithmVersion,
        materials: Option<&MaterialTable>,
    ) -> Result<Self, Vec<SettingsProblem>> {
        match serde_json::from_slice::<Value>(part) {
            Ok(json) => Self::from_json(&json, algorithm_version, materials),
            Err(error) => {
                let problem = SettingsProblem {
                    item: SettingsItem::terrain(),
                    path: Vec::new(),
                    fault: SettingsFault::NotJson(error.into()),
                };
                Err(vec![problem])
            }
        }
    }

    /// Reads the settings from their JSON, as [`parse`](Self::parse) reads
    /// them from their bytes, such as an editor's copy of the JSON with one
    /// value changed.
    pub fn from_json(
        json: &Value,
        algorithm_version: AlgorithmVersion,
        materials: Option<&MaterialTable>,
    ) -> Result<Self, Vec<SettingsProblem>> {
        read(json, algorithm_version, materials, false)
    }

    /// Returns every problem the one checker finds in the settings, in the
    /// order of their part, such as settings built in code that hold an
    /// opacity of 1.4 or a number that isn't finite. With `materials`, the
    /// world file's material table, it checks every material ID they name
    /// too. Without a table, it checks everything else.
    pub fn check(&self, materials: Option<&MaterialTable>) -> Vec<SettingsProblem> {
        let json = Value::Object(self.write(&Writer {
            mark_not_finite: true,
        }));
        read(&json, self.algorithm_version, materials, true)
            .err()
            .unwrap_or_default()
    }
}

/// Reads and checks `json`, written from settings built in code when
/// `from_code` is set.
fn read(
    json: &Value,
    algorithm_version: AlgorithmVersion,
    materials: Option<&MaterialTable>,
    from_code: bool,
) -> Result<TerrainSettings, Vec<SettingsProblem>> {
    let mut reader = Reader::new(from_code);
    let read = settings(&mut reader, json, algorithm_version);
    check_across(&mut reader, materials);
    let mut problems = reader.problems;
    problems.sort_by(|a, b| a.path.cmp(&b.path));
    match (read, problems.is_empty()) {
        (Some(settings), true) => Ok(settings),
        (None, true) => unreachable!("settings that don't read have a problem"),
        (_, false) => Err(problems),
    }
}

/// Makes the checks across the settings, from what the walk gathered.
fn check_across(reader: &mut Reader, materials: Option<&MaterialTable>) {
    let facts = &reader.facts;
    let mut problems = Vec::new();

    // Keys, each the first item that has it.
    let mut by_key: BTreeMap<Uuid, usize> = BTreeMap::new();
    for (place, keyed) in facts.keyed.iter().enumerate() {
        match by_key.get(&keyed.key) {
            Some(&first) => {
                problems.push(keyed.at.problem(SettingsFault::DuplicateKey {
                    key: keyed.key,
                    first: (*facts.keyed[first].item).clone(),
                }))
            }
            None => {
                by_key.insert(keyed.key, place);
            }
        }
    }
    let named = |key: &Uuid| by_key.get(key).map(|&place| &*facts.keyed[place].item);

    for reference in &facts.references {
        let fault = match named(&reference.key) {
            None if facts.key_unread => None,
            None => Some(SettingsFault::UnknownKey {
                key: reference.key,
                expected: reference.expected,
            }),
            Some(item)
                if !item.kind.is_known() || names(reference.expected, item.kind) =>
            {
                None
            }
            Some(item) => Some(SettingsFault::WrongKind {
                key: reference.key,
                names: item.clone(),
                expected: reference.expected,
            }),
        };
        if let Some(fault) = fault {
            problems.push(reference.at.problem(fault));
        }
    }

    for (at, key) in &facts.outsides {
        let names = named(key).cloned();
        if names.is_none() && facts.key_unread {
            continue;
        }
        problems.push(at.problem(SettingsFault::OutsideNotOwn { key: *key, names }));
    }

    // Noise fields, by their keys, and what each follows.
    let mut field_of: BTreeMap<Uuid, usize> = BTreeMap::new();
    for (place, field) in facts.fields.iter().enumerate() {
        if let Some(key) = field.key
            && named(&key).is_some_and(|item| item.path == field.item.path)
        {
            field_of.insert(key, place);
        }
    }
    let mut follows: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); facts.fields.len()];
    let mut in_sum: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); facts.fields.len()];
    let mut steers_itself: BTreeSet<Vec<PathStep>> = BTreeSet::new();
    for reference in &facts.references {
        let Some(&followed) = field_of.get(&reference.key) else {
            continue;
        };
        match &reference.follower {
            Follower::Nothing => {}
            Follower::Field { field, in_sum: sum } => {
                follows[*field].insert(followed);
                if *sum {
                    in_sum[*field].insert(followed);
                }
            }
            Follower::Steering { field, setting } if *field == followed => {
                if steers_itself.insert(setting.path.clone()) {
                    problems.push(setting.problem(SettingsFault::SteersItself));
                }
            }
            Follower::Steering { field, .. } => {
                follows[*field].insert(followed);
            }
        }
    }
    let cycles = cycles(&follows);
    for cycle in &cycles {
        let first = &facts.fields[cycle[0]].item;
        let through = cycle[1..]
            .iter()
            .map(|&field| (*facts.fields[field].item).clone())
            .collect();
        problems.push(SettingsProblem {
            item: (**first).clone(),
            path: first.path.clone(),
            fault: SettingsFault::Cycle { through },
        });
    }
    let in_cycles: BTreeSet<usize> = cycles.into_iter().flatten().collect();
    let depths = chain_depths(&facts.fields, &follows, &in_sum, &in_cycles);
    for (field, &depth) in facts.fields.iter().zip(&depths) {
        if field.slope_smoothed && depth > DEEPEST_SLOPE_SMOOTHED_CHAIN {
            problems.push(SettingsProblem {
                item: (*field.item).clone(),
                path: field.item.path.clone(),
                fault: SettingsFault::SlopeSmoothedChain {
                    depth,
                    deepest: DEEPEST_SLOPE_SMOOTHED_CHAIN,
                },
            });
        }
    }

    if let Some(table) = materials {
        let retired = table.retired();
        for (at, id) in &facts.materials {
            if table.entry(*id).is_none() {
                let retired = retired.contains(*id);
                problems.push(
                    at.problem(SettingsFault::UnknownMaterial { id: *id, retired }),
                );
            }
        }
    }

    reader.problems.extend(problems);
}

/// Returns whether an item of kind `kind` is what a reference of `expected`
/// names.
fn names(expected: Reference, kind: ItemKind) -> bool {
    match expected {
        Reference::FieldOrValueMap => {
            matches!(kind, ItemKind::NoiseField | ItemKind::ValueMap)
        }
        Reference::MapCue => kind == ItemKind::MapCue,
        Reference::SoilLayer => kind == ItemKind::SoilLayer,
    }
}

/// The deepest chain of slope-smoothed noise fields, each following the
/// next, whose gradients a reader carries exactly.
///
/// A slope-smoothed field takes the gradient of the plain sum of its
/// octaves, so it takes the fields its roughness and warp strength follow,
/// which shape that sum, to one derivative order more than it's worked out
/// to. Its other settings and its field steerings, and every setting of a
/// field without slope smoothing, take the fields they follow to its own
/// order. A gradient is order 1, and a reader carries derivatives to order
/// 4, so a slope-smoothed field may be worked out to order 3 at most, and 3
/// of them can follow one another.
pub(crate) const DEEPEST_SLOPE_SMOOTHED_CHAIN: u32 = 3;

/// Returns, for each noise field, how deep slope-smoothed fields follow one
/// another from it: the highest order that a slope-smoothed field is worked
/// out to when the field's gradient is asked for, or 0 where it reaches no
/// slope-smoothed field.
///
/// `follows[i]` holds every field that field `i` follows, through its
/// settings or its field steerings, and `in_sum[i]` those it follows through
/// its roughness or warp strength. Fields in `in_cycles`, which are refused
/// for that, count as reaching nothing, so every walk ends.
fn chain_depths(
    fields: &[FieldFacts],
    follows: &[BTreeSet<usize>],
    in_sum: &[BTreeSet<usize>],
    in_cycles: &BTreeSet<usize>,
) -> Vec<u32> {
    struct Walk<'a> {
        fields: &'a [FieldFacts],
        follows: &'a [BTreeSet<usize>],
        in_sum: &'a [BTreeSet<usize>],
        in_cycles: &'a BTreeSet<usize>,
        depths: Vec<Option<u32>>,
    }
    impl Walk<'_> {
        fn depth(&mut self, field: usize) -> u32 {
            if self.in_cycles.contains(&field) {
                return 0;
            }
            if let Some(depth) = self.depths[field] {
                return depth;
            }
            let smoothed = self.fields[field].slope_smoothed;
            let mut deepest = u32::from(smoothed);
            for &followed in &self.follows[field] {
                // The followed field is worked out to one order more than
                // this one only through this one's slope smoothing.
                let below = self.depth(followed);
                let step = u32::from(smoothed && self.in_sum[field].contains(&followed));
                if below > 0 && below + step > deepest {
                    deepest = below + step;
                }
            }
            self.depths[field] = Some(deepest);
            deepest
        }
    }
    let mut walk = Walk {
        fields,
        follows,
        in_sum,
        in_cycles,
        depths: vec![None; fields.len()],
    };
    (0..fields.len()).map(|field| walk.depth(field)).collect()
}

/// Returns every cycle of the graph whose node `i` follows the nodes of
/// `follows[i]`: each strongly connected component of more than one node,
/// or of one node that follows itself, with its nodes in order. The cycles
/// come in the order of their first nodes.
fn cycles(follows: &[BTreeSet<usize>]) -> Vec<Vec<usize>> {
    // Tarjan's algorithm, which finds each component once.
    struct Walk<'a> {
        follows: &'a [BTreeSet<usize>],
        index: Vec<Option<usize>>,
        low: Vec<usize>,
        on_stack: Vec<bool>,
        stack: Vec<usize>,
        next: usize,
        components: Vec<Vec<usize>>,
    }
    impl Walk<'_> {
        fn visit(&mut self, node: usize) {
            self.index[node] = Some(self.next);
            self.low[node] = self.next;
            self.next += 1;
            self.stack.push(node);
            self.on_stack[node] = true;
            for &followed in &self.follows[node] {
                match self.index[followed] {
                    None => {
                        self.visit(followed);
                        if self.low[followed] < self.low[node] {
                            self.low[node] = self.low[followed];
                        }
                    }
                    Some(index) if self.on_stack[followed] && index < self.low[node] => {
                        self.low[node] = index;
                    }
                    Some(_) => {}
                }
            }
            if Some(self.low[node]) == self.index[node] {
                let mut component = Vec::new();
                while let Some(member) = self.stack.pop() {
                    self.on_stack[member] = false;
                    component.push(member);
                    if member == node {
                        break;
                    }
                }
                component.sort_unstable();
                self.components.push(component);
            }
        }
    }
    let count = follows.len();
    let mut walk = Walk {
        follows,
        index: vec![None; count],
        low: vec![0; count],
        on_stack: vec![false; count],
        stack: Vec::new(),
        next: 0,
        components: Vec::new(),
    };
    for node in 0..count {
        if walk.index[node].is_none() {
            walk.visit(node);
        }
    }
    let mut cycles: Vec<Vec<usize>> = walk
        .components
        .into_iter()
        .filter(|component| {
            component.len() > 1 || follows[component[0]].contains(&component[0])
        })
        .collect();
    cycles.sort_unstable();
    cycles
}

/// Returns the problems with the painted map sections of a world file:
/// `sections`, each with the key its `painted_map` attribute names and its
/// kind, in the order of the manifest, beside `settings`, the file's
/// terrain settings, or `None` when it has no `bvw:terrain` section.
///
/// A section that names no painted map of the settings, or a map of the
/// other kind, has a problem, and so do several sections that name one map,
/// and any painted map section in a file with no terrain.
pub fn painted_map_section_problems(
    settings: Option<&TerrainSettings>,
    sections: &[PaintedMapSection],
) -> Vec<PaintedMapSectionProblem> {
    let Some(settings) = settings else {
        return sections
            .iter()
            .map(|section| PaintedMapSectionProblem::NoTerrain {
                section: section.id,
            })
            .collect();
    };
    let mut problems = Vec::new();
    let mut reported: BTreeSet<Uuid> = BTreeSet::new();
    for section in sections {
        let map = settings
            .painted_maps
            .iter()
            .enumerate()
            .find(|(_, map)| map.key == section.painted_map);
        match map {
            None => problems.push(PaintedMapSectionProblem::NoPaintedMap {
                section: section.id,
                painted_map: section.painted_map,
            }),
            Some((place, map)) => {
                let (kind, item_kind) = match map.kind {
                    PaintedMapKind::Values => {
                        (PaintedMapSectionKind::ValueMap, ItemKind::ValueMap)
                    }
                    PaintedMapKind::Cues(_) => {
                        (PaintedMapSectionKind::CueMap, ItemKind::CueMap)
                    }
                };
                if kind != section.kind {
                    problems.push(PaintedMapSectionProblem::OtherKind {
                        section: section.id,
                        kind: section.kind,
                        map: SettingsItem {
                            kind: item_kind,
                            name: Some(map.name.clone()),
                            path: vec![
                                PathStep::Field("painted_maps"),
                                PathStep::Index(place),
                            ],
                        },
                    });
                }
            }
        }
        let naming: Vec<u64> = sections
            .iter()
            .filter(|other| other.painted_map == section.painted_map)
            .map(|other| other.id)
            .collect();
        if naming.len() > 1 && reported.insert(section.painted_map) {
            problems.push(PaintedMapSectionProblem::SeveralSections {
                sections: naming,
                painted_map: section.painted_map,
            });
        }
    }
    problems
}
