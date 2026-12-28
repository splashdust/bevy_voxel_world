//! Kind owners on a loaded file
//!
//! This module judges the sections that the kind owners of the generators on
//! a file claim, as each manifest is read and as each generator opens the
//! file, puts the unkeyed parts of the sections they take among the up-front
//! pieces, runs each owner's check of a part on the IO pool, and installs the
//! revision the file answers from in its owners: once it is ready to be
//! ready, and inside each swap.
//!
//! Owners belong to a generator, and so to the world of that generator.
//! What they make of a revision is kept in the revision, by owner, so the
//! owners of several worlds on one file each check and install for
//! themselves, and their invalidations go to their own world alone. The
//! reasons they give go to the one refusal of the file, as the reasons of the
//! format and of the binding do.

use super::*;
use crate::world_file::columns::RegionsOfColumns;
use crate::world_file::format::precomputed_terrain::{
    self as precomputed, PlaneLists, COLUMNS_KIND, HINT_BOUNDS_KIND,
};
use crate::world_file::format::TERRAIN_KIND;
use crate::world_file::owners::{Handed, READ_BY_BVW};

/// One generator on a loaded file, as the file knows it: its number and its
/// kind owners.
pub(super) struct OnFile<I> {
    /// The number of the generator, counted from 1 in the order the
    /// generators opened the file, by which the reasons its owners give name
    /// it.
    pub number: usize,
    pub owners: Vec<KindOwner<I>>,
    /// The demand of the generator, where the invalidations of its owners
    /// go.
    pub demand: Weak<Mutex<Demand>>,
    /// The handle to the regions of columns that its owner of
    /// `bvw:terrain-columns`, if it has one, gets at each install.
    pub columns: RegionsOfColumns,
}

/// What the kind owners of a file make of one revision.
#[derive(Default)]
pub(super) struct Owned {
    /// What each owner takes of the revision, in the order the generators
    /// opened the file.
    pub owners: Vec<OwnerWork>,
    /// Whether the revision answers keys: once every owner that claims a
    /// section of it has installed it.
    pub released: bool,
    /// The bytes of each owned unkeyed part that is in, until
    /// every owner that takes it has started its check.
    pub parts: HashMap<PartObject, Arc<[u8]>>,
    /// The object of the material table of the revision, which a checked
    /// part carries over to another revision only when both name.
    pub table: Option<PartObject>,
}

/// What one kind owner takes of a revision.
pub(super) struct OwnerWork {
    /// The identity of the owner.
    pub owner: u64,
    /// The number of its generator.
    pub generator: usize,
    /// Whether it claims a section of the revision, so that the revision
    /// answers no key until it installs.
    pub holds: bool,
    /// The sections it takes, in the order of the manifest.
    pub taken: Vec<Taken>,
    pub installed: bool,
}

/// A section an owner judged usable.
pub(super) struct Taken {
    pub section: u64,
    pub check: Check,
}

/// Where the check of a section an owner takes is.
pub(super) enum Check {
    /// The section is keyed, so it has no part to check.
    Keyed,
    /// Its unkeyed part isn't checked yet.
    Waiting(PartObject),
    /// The check of its unkeyed part runs.
    Checking,
    /// What the check of its unkeyed part gave.
    Checked(Checked),
}

impl Owned {
    /// Returns whether the revision answers keys for the generator whose
    /// owners are `owners`: once every owner of the file that claims a
    /// section of it installed it, and the owners of the generator too, when
    /// it opened the file after.
    pub fn answers_for<I>(&self, owners: &[KindOwner<I>]) -> bool {
        self.released
            && owners.iter().all(|owner| {
                self.owners
                    .iter()
                    .filter(|work| work.owner == owner.id())
                    .all(|work| work.installed || !work.holds)
            })
    }

    /// Returns whether every part the owners take is checked.
    pub fn checked(&self) -> bool {
        self.owners.iter().all(OwnerWork::checked)
    }

    /// Returns whether every owner installed the revision.
    pub fn installed(&self) -> bool {
        self.owners.iter().all(|work| work.installed)
    }

    /// Notes that the owners of `section` take the revision without it,
    /// since its part failed for good.
    pub fn leave_out(&mut self, section: u64) {
        for work in &mut self.owners {
            work.taken.retain(|taken| taken.section != section);
        }
    }

    /// Takes in `judged`, what the owners of more generators make of the
    /// revision.
    pub fn extend(&mut self, judged: Vec<OwnerWork>) {
        self.owners.extend(judged);
        self.release();
    }

    /// Lets the revision answer keys once no owner that claims a section of
    /// it has yet to install it. A revision that answers goes on answering:
    /// the owners of a generator that opened the file after hold back only
    /// that generator's answers.
    pub fn release(&mut self) {
        self.released |= self.owners.iter().all(|work| work.installed || !work.holds);
    }

    /// Returns whether any owner takes the section `section`.
    pub fn takes(&self, section: u64) -> bool {
        self.owners
            .iter()
            .any(|work| work.taken.iter().any(|taken| taken.section == section))
    }

    /// Returns the owners that take the section `section`.
    pub fn takers(&self, section: u64) -> impl Iterator<Item = u64> + '_ {
        self.owners
            .iter()
            .filter(move |work| work.taken.iter().any(|taken| taken.section == section))
            .map(|work| work.owner)
    }

    /// Returns whether `part` is waiting to be checked.
    pub fn waits_for(&self, part: PartObject) -> bool {
        self.owners.iter().any(|work| {
            work.taken.iter().any(
                |taken| matches!(taken.check, Check::Waiting(waiting) if waiting == part),
            )
        })
    }
}

impl OwnerWork {
    /// Returns whether every part it takes is checked.
    fn checked(&self) -> bool {
        self.taken
            .iter()
            .all(|taken| matches!(taken.check, Check::Keyed | Check::Checked(..)))
    }
}

/// What the kind owners of some generators make of a manifest.
#[derive(Default)]
pub(super) struct Judged {
    pub works: Vec<OwnerWork>,
    pub reasons: Vec<RefusalReason>,
    /// The sections an owner skips, with why, to be reported.
    pub skipped: Vec<(u64, ContentProblem)>,
    /// The owned unkeyed parts to fetch.
    pub pieces: Vec<Piece>,
}

/// Judges `manifest` for the kind owners of `generators`:
///
/// - each required section of a kind the file doesn't read itself, that a
///   generator has no owner for, is a reason;
/// - each section an owner claims and the file can hand it is judged by the
///   owner. A required section it can't use is a reason, and an optional one
///   is skipped for it;
/// - each `bvw:terrain` section an owner claims needs fresh precomputed
///   columns and hint bounds, as the format finds them, whose attributes read
///   and whose owners can use them. Otherwise it is a reason.
pub(super) fn judge<I>(manifest: &Manifest, generators: &[Arc<OnFile<I>>]) -> Judged {
    let fresh = fresh_precomputed(manifest);
    let mut judged = Judged::default();
    for generator in generators {
        let number = generator.number;
        let claimed = |kind: &str| {
            generator
                .owners
                .iter()
                .any(|owner| owner.kinds().iter().any(|claimed| claimed == kind))
        };
        judged.reasons.extend(
            manifest
                .sections()
                .iter()
                .filter(|entry| {
                    entry.is_required()
                        && entry.blockers().is_empty()
                        && !READ_BY_BVW.contains(&entry.kind())
                        && !claimed(entry.kind())
                })
                .map(|entry| RefusalReason::NoKindOwner {
                    section: entry.id(),
                    kind: entry.kind().to_owned(),
                    generator: number,
                }),
        );

        // The sections their owners judge unusable. Precomputed ones count
        // as stale, and a terrain judged unusable needs no word on its
        // precomputed sections.
        let mut unusable = HashSet::new();
        for owner in &generator.owners {
            let mut work = OwnerWork {
                owner: owner.id(),
                generator: number,
                holds: false,
                taken: Vec::new(),
                installed: false,
            };
            for entry in manifest.sections() {
                if !owner.kinds().iter().any(|kind| kind == entry.kind()) {
                    continue;
                }
                work.holds = true;
                if !handed_over(entry, &fresh) {
                    continue;
                }
                let section = WorldFileSection::new(entry, unkeyed_parts(entry));
                if let Err(reason) = owner.judge(&section) {
                    let (id, kind) = (entry.id(), entry.kind().to_owned());
                    unusable.insert(id);
                    if fresh.contains(&id) {
                        // Counted as stale below.
                    } else if entry.is_required() {
                        judged.reasons.push(RefusalReason::JudgedUnusable {
                            section: id,
                            kind,
                            generator: number,
                            reason,
                        });
                    } else {
                        judged.skipped.push((
                            id,
                            ContentProblem::SkippedByOwner {
                                kind,
                                generator: number,
                                problems: vec![reason],
                            },
                        ));
                    }
                    continue;
                }
                let check = match entry.content() {
                    SectionContent::Unkeyed(part) => {
                        let part = PartObject::of(entry, *part);
                        let piece = Piece::OwnedPart(entry.id(), part);
                        if !judged.pieces.contains(&piece) {
                            judged.pieces.push(piece);
                        }
                        Check::Waiting(part)
                    }
                    // The part index of the precomputed columns is an
                    // up-front piece, since the file keeps their regions of
                    // columns resident for the owner.
                    SectionContent::Keyed { .. } => {
                        if entry.kind() == COLUMNS_KIND {
                            let piece = Piece::Index(SectionIndex::readable(entry));
                            if !judged.pieces.contains(&piece) {
                                judged.pieces.push(piece);
                            }
                        }
                        Check::Keyed
                    }
                };
                work.taken.push(Taken {
                    section: entry.id(),
                    check,
                });
            }
            judged.works.push(work);
        }

        if !claimed(TERRAIN_KIND) {
            continue;
        }
        for terrain in manifest.sections().iter().filter(|entry| {
            entry.kind() == TERRAIN_KIND
                && !entry.is_derived()
                && entry.blockers().is_empty()
                && !unusable.contains(&entry.id())
        }) {
            let sections = manifest.precomputed_terrain_for(terrain.id());
            let state = |section| match section {
                precomputed::Precomputed::Fresh(entry)
                    if fresh.contains(&entry.id()) && !unusable.contains(&entry.id()) =>
                {
                    PrecomputedState::Fresh
                }
                precomputed::Precomputed::Missing => PrecomputedState::Missing,
                _ => PrecomputedState::Stale,
            };
            let (columns, hint_bounds) =
                (state(sections.columns), state(sections.hint_bounds));
            if (columns, hint_bounds)
                != (PrecomputedState::Fresh, PrecomputedState::Fresh)
            {
                judged.reasons.push(RefusalReason::StalePrecomputedTerrain {
                    section: terrain.id(),
                    generator: number,
                    columns,
                    hint_bounds,
                });
            }
        }
    }
    judged
}

/// Refuses `revision` when `failed`, a section whose part index or unkeyed
/// part failed for good with `failure`, is the fresh precomputed columns or
/// hint bounds of a `bvw:terrain` section that an owner takes: a reason for
/// each generator whose owners take that terrain, as
/// [`RefusalReason::StalePrecomputedTerrain`] is given for it. The terrain
/// can't be made without them, as without stale ones.
pub(super) fn refuse_unreadable<I>(
    revision: &mut Revision<I>,
    failed: u64,
    failure: &str,
) {
    let Revision {
        manifest: Some(manifest),
        owned,
        reasons,
        ..
    } = revision
    else {
        return;
    };
    for terrain in manifest.sections().iter().filter(|entry| {
        entry.kind() == TERRAIN_KIND && !entry.is_derived() && entry.blockers().is_empty()
    }) {
        let sections = manifest.precomputed_terrain_for(terrain.id());
        let is_failed = |section| matches!(section, precomputed::Precomputed::Fresh(entry) if entry.id() == failed);
        let which = if is_failed(sections.columns) {
            PrecomputedSection::Columns
        } else if is_failed(sections.hint_bounds) {
            PrecomputedSection::HintBounds
        } else {
            continue;
        };
        let mut generators: Vec<usize> = owned
            .owners
            .iter()
            .filter(|work| work.taken.iter().any(|taken| taken.section == terrain.id()))
            .map(|work| work.generator)
            .collect();
        generators.sort_unstable();
        generators.dedup();
        for generator in generators {
            let reason = RefusalReason::UnreadablePrecomputedTerrain {
                section: terrain.id(),
                generator,
                which,
                failure: failure.to_owned(),
            };
            if !reasons.contains(&reason) {
                reasons.push(reason);
            }
        }
    }
}

/// Returns the IDs of the precomputed columns and hint bounds of each
/// `bvw:terrain` section that the format gives as fresh and whose attributes
/// say which planes they hold, and for the columns their `top_level`. Any
/// other section of their kinds counts as stale.
fn fresh_precomputed(manifest: &Manifest) -> HashSet<u64> {
    let mut fresh = HashSet::new();
    for terrain in manifest
        .sections()
        .iter()
        .filter(|entry| entry.kind() == TERRAIN_KIND && !entry.is_derived())
    {
        let sections = manifest.precomputed_terrain_for(terrain.id());
        if let precomputed::Precomputed::Fresh(entry) = sections.columns {
            if PlaneLists::read(entry).is_ok() && top_level_of(entry).is_some() {
                fresh.insert(entry.id());
            }
        }
        if let precomputed::Precomputed::Fresh(entry) = sections.hint_bounds {
            if precomputed::planes_of(entry).is_ok() {
                fresh.insert(entry.id());
            }
        }
    }
    fresh
}

/// Returns whether the file hands `entry` to the owner of its kind to judge:
/// a section of a kind of the crate this reader can use, a section of a kind
/// of the game on the grid of the world whose parts this reader can read,
/// and never a stale derived section. Of the precomputed terrain, only the
/// fresh sections of `fresh` are handed over.
fn handed_over(entry: &SectionEntry, fresh: &HashSet<u64>) -> bool {
    if matches!(entry.kind(), COLUMNS_KIND | HINT_BOUNDS_KIND) {
        return fresh.contains(&entry.id());
    }
    if entry.is_bvw() {
        !entry.is_derived() && entry.blockers().is_empty()
    } else {
        game_source(entry)
    }
}

/// Returns the one part of `entry` when it is unkeyed, as a section shows its
/// parts before its part index is read.
fn unkeyed_parts(entry: &SectionEntry) -> Option<Arc<[SectionPart]>> {
    match entry.content() {
        SectionContent::Unkeyed(part) => {
            Some(Arc::from([SectionPart::new(PartKey::Unkeyed, *part)]))
        }
        SectionContent::Keyed { .. } => None,
    }
}

/// Returns `entry` as a section of `revision` shows it, with its parts when
/// they are known.
pub(super) fn section_view<I>(
    revision: &Revision<I>,
    entry: &SectionEntry,
) -> WorldFileSection {
    let parts = match entry.content() {
        SectionContent::Unkeyed(_) => unkeyed_parts(entry),
        SectionContent::Keyed { .. } => match revision.parts.get(&entry.id()) {
            Some(SectionParts::Listed(parts)) => Some(parts.clone()),
            _ => None,
        },
    };
    WorldFileSection::new(entry, parts)
}

/// A check of an owned part, ready to be spawned.
struct CheckJob<I> {
    done: CheckDone,
    owner: KindOwner<I>,
    section: WorldFileSection,
    part: Arc<[u8]>,
    materials: BoundMaterials<I>,
}

/// A check of an owned part in flight.
pub(super) struct CheckInFlight {
    task: Task<CheckDone>,
}

/// What a check of an owned part gave, and for which revision, owner and
/// section.
struct CheckDone {
    target: Target,
    identity: WorldFileIdentity,
    owner: u64,
    section: u64,
    result: Result<Checked, Vec<String>>,
}

/// What installing a revision in one owner needs.
struct Install<I> {
    owner: KindOwner<I>,
    sections: Vec<Handed>,
    demand: Weak<Mutex<Demand>>,
}

impl<I: Copy + PartialEq + Send + Sync + 'static> LoadedFile<I> {
    /// Returns every generator on the file, in the order they opened it.
    pub(super) fn on_file(&self) -> Vec<Arc<OnFile<I>>> {
        let mut generators = self.generators.lock().unwrap();
        generators.retain(|generator| generator.strong_count() > 0);
        generators.iter().filter_map(Weak::upgrade).collect()
    }

    /// Judges the manifest of each revision the file has for the owners of
    /// `generator`, which opened the file once it was open.
    ///
    /// A reason they give refuses the file for every generator on it, as
    /// the reasons of the generators that opened it first do.
    pub(super) fn take_in(&self, generator: &Arc<OnFile<I>>) {
        for target in [Target::Current, Target::Staged] {
            let manifest = self.view(target, |revision| {
                let failed = matches!(revision.state, WorldFileState::Failed(_));
                revision.manifest.clone().filter(|_| !failed)
            });
            let Some(manifest) = manifest else {
                continue;
            };
            let judged = judge(&manifest, std::slice::from_ref(generator));
            let loading = self.loading.lock().unwrap();
            let skipped = self
                .edit(target, |revision| {
                    revision.owned.extend(judged.works);
                    revision.reasons.extend(judged.reasons);
                    for piece in judged.pieces {
                        // A permanent failure also applies to owners that join later.
                        if let Piece::OwnedPart(section, _) = piece {
                            if loading.failed.contains(&piece) {
                                revision.owned.leave_out(section);
                                continue;
                            }
                        }
                        // An index read already, for the owners of another
                        // generator, isn't fetched again.
                        let listed = matches!(piece,
                            Piece::Index(SectionIndex { section, .. })
                                if matches!(revision.parts.get(&section), Some(SectionParts::Listed(_))));
                        if !listed && !revision.up_front.contains(&piece) {
                            revision.up_front.push(piece);
                        }
                    }
                    judged.skipped
                })
                .unwrap_or_default();
            drop(loading);
            self.report_skipped(skipped);
            self.settle(target);
        }
    }

    /// Reports each section an owner skips that wasn't reported before.
    pub(super) fn report_skipped(&self, skipped: Vec<(u64, ContentProblem)>) {
        let skipped = {
            let mut loading = self.loading.lock().unwrap();
            skipped
                .into_iter()
                .filter(|problem| loading.reported.insert(problem.clone()))
                .collect()
        };
        self.report(skipped);
    }

    /// Forgets what the owners of the generators that were dropped make of
    /// each revision, so the file waits for them no more.
    pub(super) fn forget_dropped_owners(&self) {
        let live: HashSet<u64> = self
            .on_file()
            .iter()
            .flat_map(|generator| generator.owners.iter().map(KindOwner::id))
            .collect();
        for target in [Target::Current, Target::Staged] {
            self.edit(target, |revision| {
                let owned = &mut revision.owned;
                if owned.owners.iter().all(|work| live.contains(&work.owner)) {
                    return;
                }
                owned.owners.retain(|work| live.contains(&work.owner));
                owned.release();
            });
        }
    }

    /// Spawns the check of each owned part that is in, for each owner that
    /// takes it, once the material table of its revision is bound.
    pub(super) fn start_checks(&self) {
        let owners: HashMap<u64, KindOwner<I>> = self
            .on_file()
            .iter()
            .flat_map(|generator| generator.owners.iter())
            .map(|owner| (owner.id(), owner.clone()))
            .collect();
        let mut jobs = Vec::new();
        for target in [Target::Current, Target::Staged] {
            self.edit(target, |revision| {
                let (Some(manifest), Some(materials), Some(identity)) =
                    (&revision.manifest, &revision.materials, revision.identity)
                else {
                    return;
                };
                if matches!(revision.state, WorldFileState::Failed(_)) {
                    return;
                }
                let owned = &mut revision.owned;
                for work in &mut owned.owners {
                    let Some(owner) = owners.get(&work.owner) else {
                        continue;
                    };
                    for taken in &mut work.taken {
                        let Check::Waiting(object) = taken.check else {
                            continue;
                        };
                        let Some(part) = owned.parts.get(&object) else {
                            continue;
                        };
                        let entry = section_of(manifest, taken.section).unwrap();
                        taken.check = Check::Checking;
                        jobs.push(CheckJob {
                            done: CheckDone {
                                target,
                                identity,
                                owner: work.owner,
                                section: taken.section,
                                result: Ok(Arc::new(())),
                            },
                            owner: owner.clone(),
                            section: WorldFileSection::new(entry, unkeyed_parts(entry)),
                            part: part.clone(),
                            materials: materials.clone(),
                        });
                    }
                }
                let kept: Vec<PartObject> = owned
                    .parts
                    .keys()
                    .copied()
                    .filter(|&object| owned.waits_for(object))
                    .collect();
                owned.parts.retain(|object, _| kept.contains(object));
            });
        }
        // Spawning can run the task to its end, so no lock is held here.
        let spawned: Vec<CheckInFlight> = jobs
            .into_iter()
            .map(|job| {
                let task = IoTaskPool::get().spawn(async move {
                    let CheckJob {
                        mut done,
                        owner,
                        section,
                        part,
                        materials,
                    } = job;
                    done.result = owner.check(&part, &section, &materials);
                    done
                });
                CheckInFlight { task }
            })
            .collect();
        self.loading.lock().unwrap().checks.extend(spawned);
    }

    /// Stores what each check that finished gave in the revision it checked
    /// for, if the file still has that revision.
    ///
    /// Problems in a section of a kind of the crate are a reason to refuse
    /// the revision. Problems in a section of a kind of the game skip the
    /// section for the owner, with a report.
    pub(super) fn follow_checks(&self) {
        let finished: Vec<CheckDone> = {
            let mut loading = self.loading.lock().unwrap();
            let mut finished = Vec::new();
            loading
                .checks
                .retain_mut(|check| match check_ready(&mut check.task) {
                    Some(done) => {
                        finished.push(done);
                        false
                    }
                    None => true,
                });
            finished
        };
        for done in finished {
            let target = done.target;
            let skipped = self.edit(target, |revision| store_check(revision, done));
            if let Some(Some(skipped)) = skipped {
                self.report_skipped(vec![skipped]);
            }
            self.settle(target);
        }
    }

    /// Installs the revision the file answers from in each of its owners
    /// that hasn't installed it, once its checks are done and the file is
    /// ready to be ready, or was ready already: an owner of a generator that
    /// opened the file after it was ready installs once its own checks are
    /// done. Each owner's invalidations go to the world of its generator.
    pub(super) fn install_when_ripe(&self) {
        let ripe = {
            let loading = self.loading.lock().unwrap();
            let revision = self.revision.read().unwrap();
            matches!(revision.state, WorldFileState::Ready) || ripe(&loading, &revision)
        };
        if ripe {
            for (demand, ranges) in self.install() {
                if let Some(demand) = demand.upgrade() {
                    demand.lock().unwrap().invalidations.extend(ranges);
                }
            }
        }
    }

    /// Installs the revision the file answers from in each owner that hasn't
    /// installed it and whose checks are done, then lets the revision answer
    /// keys once every owner that holds it back installed it. Returns the
    /// invalidations of each owner, with the demand of its generator.
    ///
    /// The owners are called with no lock of the file held.
    pub(super) fn install(&self) -> Vec<(Weak<Mutex<Demand>>, Vec<VoxelRange>)> {
        type Registered<I> =
            (KindOwner<I>, Weak<Mutex<Demand>>, Option<RegionsOfColumns>);
        let owners: HashMap<u64, Registered<I>> = self
            .on_file()
            .iter()
            .flat_map(|generator| {
                generator.owners.iter().map(|owner| {
                    let handle = handle_for(generator, owner);
                    (
                        owner.id(),
                        (owner.clone(), generator.demand.clone(), handle),
                    )
                })
            })
            .collect();
        let (identity, materials, installs) = {
            let revision = self.revision.read().unwrap();
            let (Some(manifest), Some(materials)) =
                (&revision.manifest, &revision.materials)
            else {
                return Vec::new();
            };
            let installs: Vec<(u64, Install<I>)> = revision
                .owned
                .owners
                .iter()
                .filter(|work| !work.installed && work.checked())
                .filter_map(|work| {
                    let (owner, demand, handle) = owners.get(&work.owner)?.clone();
                    let sections = work
                        .taken
                        .iter()
                        .map(|taken| {
                            let entry = section_of(manifest, taken.section).unwrap();
                            let checked = match &taken.check {
                                Check::Checked(checked) => Some(checked.clone()),
                                _ => None,
                            };
                            let columns =
                                handle.clone().filter(|_| entry.kind() == COLUMNS_KIND);
                            (section_view(&revision, entry), checked, columns)
                        })
                        .collect();
                    Some((
                        work.owner,
                        Install {
                            owner,
                            sections,
                            demand,
                        },
                    ))
                })
                .collect();
            (revision.identity, materials.clone(), installs)
        };
        if installs.is_empty() {
            return Vec::new();
        }
        let mut installed = Vec::new();
        let mut invalidations = Vec::new();
        for (id, install) in installs {
            let ranges = install.owner.install(install.sections, &materials);
            invalidations.push((install.demand, ranges));
            installed.push(id);
        }
        let mut revision = self.revision.write().unwrap();
        if revision.identity == identity {
            for work in &mut revision.owned.owners {
                work.installed |= installed.contains(&work.owner);
            }
            revision.owned.release();
        }
        invalidations
    }
}

/// Returns whether the revision the file answers from is ready to be ready,
/// but for its owners installing it: it answers for chunks, every up-front
/// piece is in, a resident file holds every region and part, and every owned
/// part is checked with no reason to refuse it.
pub(super) fn ripe<I: Copy + Send + Sync + 'static>(
    loading: &Loading,
    revision: &Revision<I>,
) -> bool {
    revision.voxels.is_some()
        && revision.up_front.is_empty()
        && revision.reasons.is_empty()
        && revision.owned.checked()
        && (!loading.resident || is_resident(loading, revision))
}

/// Stores what the check `done` gave in `revision`, if it is the revision it
/// checked for, and returns the section it skips, when the check found
/// problems in a section of a kind of the game.
fn store_check<I>(
    revision: &mut Revision<I>,
    done: CheckDone,
) -> Option<(u64, ContentProblem)> {
    if revision.identity != Some(done.identity)
        || matches!(revision.state, WorldFileState::Failed(_))
    {
        return None;
    }
    let manifest = revision.manifest.as_ref()?;
    let entry = section_of(manifest, done.section)?;
    let work = revision
        .owned
        .owners
        .iter_mut()
        .find(|work| work.owner == done.owner)?;
    let place = work.taken.iter().position(|taken| {
        taken.section == done.section && matches!(taken.check, Check::Checking)
    })?;
    let problems = match done.result {
        Ok(checked) => {
            work.taken[place].check = Check::Checked(checked);
            return None;
        }
        Err(problems) => problems,
    };
    work.taken.remove(place);
    let (kind, generator) = (entry.kind().to_owned(), work.generator);
    if entry.is_bvw() {
        revision.reasons.push(RefusalReason::CheckProblems {
            section: done.section,
            kind,
            generator,
            problems,
        });
        return None;
    }
    Some((
        done.section,
        ContentProblem::SkippedByOwner {
            kind,
            generator,
            problems,
        },
    ))
}

/// Carries over to `staged` the checked parts that `source` holds for the
/// same owners when the section, material table and any column attributes
/// used in the check are unchanged. An owned part that no owner
/// waits for then is fetched no more.
pub(super) fn carry_checks<I>(source: &Revision<I>, staged: &mut Revision<I>) {
    if source.owned.table != staged.owned.table {
        return;
    }
    let (Some(previous), Some(next)) = (&source.manifest, &staged.manifest) else {
        return;
    };
    for work in &mut staged.owned.owners {
        let Some(old) = source
            .owned
            .owners
            .iter()
            .find(|old| old.owner == work.owner)
        else {
            continue;
        };
        for taken in &mut work.taken {
            if !matches!(taken.check, Check::Waiting(_)) {
                continue;
            }
            // The owner can read the ID and namespaced fields, both
            // deliberately excluded from the section hash.
            let Some(entry) = section_of(next, taken.section) else {
                continue;
            };
            if section_of(previous, taken.section) != Some(entry) {
                continue;
            }
            // The terrain check also reads the fields, cue readings and
            // value maps kept in the columns judged for this revision.
            if entry.kind() == TERRAIN_KIND {
                fn columns(manifest: &Manifest, terrain: u64) -> Option<&SectionEntry> {
                    match manifest.precomputed_terrain_for(terrain).columns {
                        precomputed::Precomputed::Fresh(entry) => Some(entry),
                        _ => None,
                    }
                }
                if columns(previous, taken.section).map(SectionEntry::attributes)
                    != columns(next, taken.section).map(SectionEntry::attributes)
                {
                    continue;
                }
            }
            if let Some(Taken {
                check: Check::Checked(checked),
                ..
            }) = old.taken.iter().find(|old| old.section == taken.section)
            {
                taken.check = Check::Checked(checked.clone());
            }
        }
    }
    let owned = &staged.owned;
    let waiting: Vec<Piece> = staged
        .up_front
        .iter()
        .copied()
        .filter(|piece| match piece {
            Piece::OwnedPart(_, object) => !owned.waits_for(*object),
            _ => false,
        })
        .collect();
    staged.up_front.retain(|piece| !waiting.contains(piece));
}
