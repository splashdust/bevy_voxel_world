//! Reloads and staged revisions
//!
//! This module polls the manifest of a loaded file, reads a new one into a
//! staged revision, carries over what the two revisions share, and swaps the
//! staged revision in once it is complete.

use super::*;
use crate::world_file::format::part_index::ColumnsKey;

impl<I: Copy + PartialEq + Send + Sync + 'static> LoadedFile<I> {
    /// Asks for the manifest again once a second has passed since the last
    /// read of it ended, while the file polls.
    ///
    /// The file polls when the generator that opened it forced polling on,
    /// or, unless it forced polling off, while the asset server watches for
    /// changes.
    pub(super) fn follow_polling(&self, now: Duration) {
        let watching = self.server.watching_for_changes();
        let mut loading = self.loading.lock().unwrap();
        if !loading.manifest.polling.is_on(watching) {
            return;
        }
        if loading.manifest.next_poll.is_some_and(|at| at <= now) {
            loading.manifest.next_poll = None;
            loading.manifest.wanted = true;
        }
    }

    /// Takes in a manifest that was read, and decides what it means:
    ///
    /// - a poll that reads the manifest read last does nothing;
    /// - the manifest the file answers from gives up any staged revision,
    ///   since the newest manifest read wins;
    /// - the manifest being staged goes on being staged;
    /// - a new manifest replaces the revision outright while the file
    ///   answers no chunk yet, and is staged once it does.
    ///
    /// A new manifest forgets the objects that failed for good, and so does
    /// a reload the game asked for. If the current revision left out an
    /// optional piece that failed, that reload loads the same manifest again
    /// to retry the piece, staging it only if the file already answers.
    pub(super) fn read_manifest(&self, bytes: &[u8]) {
        let identity = WorldFileIdentity::of(bytes);
        let (explicit, last) = {
            let mut loading = self.loading.lock().unwrap();
            loading.manifest.failing = false;
            let explicit = std::mem::take(&mut loading.manifest.reload_asked);
            (explicit, loading.manifest.last.replace(identity))
        };
        if !explicit && last == Some(identity) {
            return;
        }
        if explicit {
            self.forget_failures();
        }
        let (current, answering, failed, left_out) = {
            let revision = self.revision.read().unwrap();
            (
                revision.identity,
                revision.voxels.is_some(),
                matches!(revision.state, WorldFileState::Failed(_)),
                revision.left_out,
            )
        };
        let staged = self.view(Target::Staged, |staged| staged.identity);
        if current == Some(identity) && !failed {
            *self.staged.lock().unwrap() = None;
            if !(explicit && left_out) {
                return;
            }
        } else if staged == Some(identity) {
            return;
        } else {
            self.forget_failures();
        }

        if answering {
            let replaced = self.staged.lock().unwrap().replace(Revision::new());
            self.load_manifest(Target::Staged, bytes);
            self.carry_over(replaced.as_ref());
        } else {
            {
                let mut loading = self.loading.lock().unwrap();
                let mut revision = self.revision.write().unwrap();
                let left = loading.delivery.clear();
                leave_parts(&mut loading, &mut revision.markers, &left);
                loading.markers_fetched = false;
                loading.kinds_delivered.clear();
                let markers = std::mem::take(&mut revision.markers);
                *revision = Revision::new();
                revision.markers = markers;
            }
            self.load_manifest(Target::Current, bytes);
            self.forget_unnamed_unkeyed();
        }
        self.settle(Target::Current);
        self.settle(Target::Staged);
    }

    /// Hands the owners the leaving of each unkeyed part delivered before
    /// that the revision the file answers from no longer delivers, once a
    /// new manifest replaced the revision outright.
    ///
    /// A section that the new manifest delivers with another part keeps its
    /// old part until the new one lands.
    pub(super) fn forget_unnamed_unkeyed(&self) {
        let problems = {
            let mut loading = self.loading.lock().unwrap();
            let mut revision = self.revision.write().unwrap();
            let revision = &mut *revision;
            let Some(manifest) = &revision.manifest else {
                return;
            };
            let gone: Vec<u64> = loading
                .unkeyed
                .iter()
                .filter(|&(&id, &(payload, object))| {
                    let named = section_of(manifest, id).is_some_and(|entry| {
                        PayloadKind::of(entry) == payload
                            && delivered_kind(&loading, entry)
                            && delivered_alike(&loading, entry)
                    });
                    let waited = revision.up_front.iter().any(|piece| {
                        matches!(*piece,
                            Piece::UnkeyedMarkers(section, part)
                            | Piece::UnkeyedPart(section, part)
                            if section == id && part != object)
                    });
                    !named && !waited
                })
                .map(|(&id, _)| id)
                .collect();
            change_unkeyed(&mut loading, &mut revision.markers, &gone, Vec::new())
        };
        self.report(problems);
    }

    /// Forgets the objects that failed for good, and the content problems
    /// reported, so a new revision fetches and reports them afresh.
    pub(super) fn forget_failures(&self) {
        let mut loading = self.loading.lock().unwrap();
        let retry_images = loading
            .failed
            .iter()
            .any(|piece| matches!(piece, Piece::Image(_)));
        loading.failed.clear();
        loading.pull_failures.clear();
        loading.reported.clear();
        drop(loading);
        for target in [Target::Current, Target::Staged] {
            self.edit(target, |revision| {
                // A failed index read on demand would otherwise keep failing
                // every pull, or every texture, without a new fetch.
                let retry_image_index = revision
                    .manifest
                    .as_ref()
                    .and_then(|manifest| images_section(manifest).0)
                    .is_some_and(|entry| {
                        matches!(
                            revision.parts.get(&entry.id()),
                            Some(SectionParts::Failed(_))
                        )
                    });
                if retry_images || retry_image_index {
                    revision.material_set = None;
                }
                revision
                    .parts
                    .retain(|_, parts| !matches!(parts, SectionParts::Failed(_)));
                if let Some(columns) = &mut revision.columns {
                    columns.failed.clear();
                }
            });
        }
    }

    /// Stores in the staged revision each up-front piece that the revision
    /// the file answers from, or `replaced`, the staged revision it
    /// replaces, read already, so that a piece the revisions share is
    /// fetched once.
    ///
    /// A piece is shared when the revisions name the same object and read
    /// it the same way, including the key type of a part index.
    pub(super) fn carry_over(&self, replaced: Option<&Revision<I>>) {
        let carried: Vec<Fetched> = {
            let current = self.revision.read().unwrap();
            let mut staged = self.staged.lock().unwrap();
            let Some(staged) = staged.as_mut() else {
                return;
            };
            let sources: Vec<&Revision<I>> =
                std::iter::once(&*current).chain(replaced).collect();
            for source in &sources {
                carry_checks(source, staged);
            }
            let mut carried = Vec::new();
            for piece in staged.up_front.clone() {
                let found = sources
                    .iter()
                    .find_map(|source| carried_piece(source, piece));
                match found {
                    Some(Carried::Materials(materials)) => {
                        staged.materials = Some(materials);
                        staged.awaiting -= 1;
                    }
                    Some(Carried::Parts(id, parts)) => {
                        take_columns_index(staged, id, &parts);
                        staged.parts.insert(id, SectionParts::Listed(parts));
                    }
                    Some(Carried::Unkeyed(payload)) => {
                        staged.unkeyed.insert(piece, payload);
                    }
                    Some(Carried::Fetched(fetched)) => carried.push(fetched),
                    None => continue,
                }
                staged.up_front.retain(|&waiting| waiting != piece);
            }
            carried
        };
        for fetched in carried {
            self.store_in(Target::Staged, fetched);
        }
    }

    /// Swaps the file to the staged revision once every up-front piece of
    /// that revision is in, in one frame.
    ///
    /// From the swap on, the generator answers from the new revision, and
    /// the handle shows it. The voxel ranges that changed go to every
    /// generator on the file, for its next
    /// [`take_invalidations`](crate::prelude::VoxelWorldGenerator::take_invalidations).
    /// Decoded regions that the new revision names too stay decoded, unless
    /// the swap changed how regions decode.
    ///
    /// A resident file swaps only once every level-0 region of the staged
    /// revision is decoded, in the staged revision or carried over from the
    /// current one, so the new revision leaves no key waiting for data.
    ///
    /// The owners of delivered sections hear what changed in the same frame:
    ///
    /// - the unkeyed parts that the staged revision fetched replace those
    ///   delivered before, and the markers of both are compared by ID;
    /// - an unkeyed part or a delivered region part that the new revision no
    ///   longer lists leaves;
    /// - a delivered region part whose object changed keeps its old content
    ///   until the new object lands, as [`Delivery::revise`] says.
    pub(super) fn swap_when_staged(&self) {
        let mut loading = self.loading.lock().unwrap();
        let swapped = {
            let mut revision = self.revision.write().unwrap();
            let mut staged = self.staged.lock().unwrap();
            let complete = staged.as_ref().is_some_and(|staged| {
                staged.up_front.is_empty()
                    && staged.awaiting == 0
                    && staged.reasons.is_empty()
                    && staged.owned.checked()
                    && staged.materials.is_some()
                    && staged.manifest.is_some()
                    && (!loading.resident
                        || unstaged_regions(&revision, staged)
                            .is_some_and(|regions| regions.is_empty())
                            && unstaged_columns(&revision, staged).is_empty())
            });
            if !complete {
                return;
            }
            let mut new = staged.take().unwrap();
            let Some(mut voxels) = answers_of(&mut new, revision.voxels.as_ref()) else {
                *staged = Some(new);
                return;
            };
            let old = &mut *revision;
            let (old_manifest, old_voxels, old_materials) = (
                old.manifest.as_ref().unwrap(),
                old.voxels.as_ref().unwrap(),
                old.materials.as_ref().unwrap(),
            );
            let new_manifest = new.manifest.as_ref().unwrap();
            let edge = new_manifest.region_edge();
            let decodes_alike = reload::decodes_alike(
                (old_manifest, old_materials),
                (new_manifest, new.materials.as_ref().unwrap()),
            );
            if decodes_alike {
                voxels.carry_regions(old_voxels);
            }
            for (object, region) in std::mem::take(&mut new.staged_regions) {
                voxels.insert_region(object, region);
            }
            let ranges = reload::changed_ranges(
                Compared::new(old_manifest, old_voxels, old_materials),
                Compared::new(new_manifest, &voxels, new.materials.as_ref().unwrap()),
            );
            // Only worlds whose owners take the columns in either revision
            // need the changed ranges.
            if let (Some(columns), Some(old_columns)) = (&mut new.columns, &old.columns) {
                columns.carry(old_columns);
            }
            fn listed(
                columns: &Option<ColumnsState>,
            ) -> Option<(u32, &HashMap<ColumnsKey, ObjectRef>)> {
                columns
                    .as_ref()
                    .map(|columns| (columns.decoding.region_edge, &columns.index))
            }
            let columns_ranges =
                reload::changed_columns(listed(&old.columns), listed(&new.columns));
            let mut columns_owners: HashSet<u64> = HashSet::new();
            for side in [&*old, &new] {
                if let Some(columns) = &side.columns {
                    columns_owners.extend(side.owned.takers(columns.section));
                }
            }

            let mut markers = std::mem::take(&mut old.markers);
            markers.revise();
            // The unkeyed parts the new revision delivers. A part that
            // landed while staged replaces the one delivered before, and a
            // part that the file didn't fetch yet, because a world asked for
            // it while the revision was staged, is fetched from now on.
            let delivers = staged_deliveries(new_manifest, &loading);
            let mut landed = Vec::new();
            for piece in delivers {
                let (Piece::UnkeyedMarkers(id, object) | Piece::UnkeyedPart(id, object)) =
                    piece
                else {
                    continue;
                };
                match new.unkeyed.remove(&piece) {
                    Some(payload) => landed.push((id, object, payload)),
                    None if !loading.failed.contains(&piece) => new.up_front.push(piece),
                    None => {}
                }
            }
            // Only unchanged deliveries survive a swap. A missing replacement
            // must still withdraw the old part.
            let gone: Vec<u64> = loading
                .unkeyed
                .keys()
                .copied()
                .filter(|&id| {
                    !section_of(new_manifest, id).is_some_and(|entry| {
                        delivered_kind(&loading, entry)
                            && delivered_alike(&loading, entry)
                    })
                })
                .collect();
            let problems = change_unkeyed(&mut loading, &mut markers, &gone, landed);

            let mut delivery = Delivery::default();
            for entry in new_manifest.sections() {
                let SectionContent::Keyed { .. } = entry.content() else {
                    continue;
                };
                if !delivered_kind(&loading, entry) {
                    continue;
                }
                match new.parts.get(&entry.id()) {
                    Some(SectionParts::Listed(parts)) => {
                        delivery.add_section(entry, parts, edge)
                    }
                    // A markers index the staged revision didn't fetch, since
                    // no world wanted markers then, is fetched from now on.
                    None if PayloadKind::of(entry).is_markers() => new
                        .up_front
                        .push(Piece::MarkerIndex(SectionIndex::readable(entry))),
                    _ => {}
                }
            }
            let left = loading.delivery.revise(delivery);
            leave_parts(&mut loading, &mut markers, &left);

            new.state = old.state.clone();
            new.markers = markers;
            new.bounds = voxels.bounds(edge);
            new.voxels = Some(voxels);
            *old = new;
            (
                ranges,
                decodes_alike,
                problems,
                columns_ranges,
                columns_owners,
            )
        };
        let (ranges, decodes_alike, problems, columns_ranges, columns_owners) = swapped;
        if !decodes_alike {
            loading.epoch += 1;
        }
        loading.reloaded = loading.ready_sent;
        drop(loading);
        // Every owner installs the new revision in the same frame, so its
        // invalidations go out with those of the file.
        let installed = self.install();
        let loading = self.loading.lock().unwrap();
        for demand in loading.demands.iter().filter_map(Weak::upgrade) {
            demand
                .lock()
                .unwrap()
                .invalidations
                .extend(ranges.iter().copied());
        }
        drop(loading);
        if !columns_ranges.is_empty() {
            for generator in self.on_file() {
                let takes = generator
                    .owners
                    .iter()
                    .any(|owner| columns_owners.contains(&owner.id()));
                if let (true, Some(demand)) = (takes, generator.demand.upgrade()) {
                    let mut demand = demand.lock().unwrap();
                    demand.invalidations.extend(columns_ranges.iter().copied());
                }
            }
        }
        for (demand, ranges) in installed {
            if let Some(demand) = demand.upgrade() {
                demand.lock().unwrap().invalidations.extend(ranges);
            }
        }
        self.report(problems);
    }
}

/// The interval between two polls of the manifest.
pub(super) const POLL_INTERVAL: Duration = Duration::from_secs(1);

/// When a world file polls its manifest.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Polling {
    /// While the asset server watches for changes.
    #[default]
    WhileWatching,
    /// Always, as a generator forced it on.
    Always,
    /// Never, as a generator forced it off.
    Never,
}

impl Polling {
    /// Returns whether the file polls, given whether the asset server watches
    /// for changes.
    pub(super) fn is_on(self, watching: bool) -> bool {
        match self {
            Self::WhileWatching => watching,
            Self::Always => true,
            Self::Never => false,
        }
    }

    /// Returns the name of the option, as a log line shows it.
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::WhileWatching => "while the asset server watches",
            Self::Always => "on",
            Self::Never => "off",
        }
    }
}

/// The reads of the manifest of a loaded file after its first, for reloads
/// and polls.
pub(super) struct ManifestReads {
    /// When the file polls its manifest, as the generator that opened it
    /// first asked.
    pub(super) polling: Polling,
    /// When the manifest is polled next, in the real time of the app. It is
    /// `None` until the first read of the manifest ends.
    pub(super) next_poll: Option<Duration>,
    /// Whether the manifest is to be read again, for a reload or a poll.
    pub(super) wanted: bool,
    /// Whether the game asked for the read of the manifest that is wanted or
    /// in flight, which reloads even when the manifest is unchanged.
    pub(super) reload_asked: bool,
    /// The identity of the last manifest read, refused or not, which a poll
    /// compares against.
    pub(super) last: Option<WorldFileIdentity>,
    /// Whether the manifest failed for good since it was last read, which a
    /// poll reports only once.
    pub(super) failing: bool,
}

/// An up-front piece that one revision read, as another revision that names
/// the same object takes it.
pub(super) enum Carried<I> {
    /// The bound material table.
    Materials(BoundMaterials<I>),
    /// The parts of a section the revision reads only for its parts.
    Parts(u64, Arc<[SectionPart]>),
    /// A piece stored as if it was fetched.
    Fetched(Fetched),
    /// The unkeyed part of a delivered section, which a staged revision
    /// keeps until the swap.
    Unkeyed(Payload),
}

/// Returns what `source` read already of `piece`, if it read the object the
/// piece names.
pub(super) fn carried_piece<I>(source: &Revision<I>, piece: Piece) -> Option<Carried<I>> {
    let manifest = source.manifest.as_ref()?;
    let listed = |index: ObjectRef, keys: &str| {
        manifest.sections().iter().find_map(|entry| {
            let previous = SectionIndex::of(entry)?;
            if previous.index != index || previous.keys != keys {
                return None;
            }
            match source.parts.get(&entry.id())? {
                SectionParts::Listed(parts) => Some(parts.clone()),
                _ => None,
            }
        })
    };
    match piece {
        Piece::Materials(object) => (source.owned.table == Some(object))
            .then(|| source.materials.clone())?
            .map(Carried::Materials),
        Piece::VoxelIndex(index) => {
            let parts = listed(index, REGION_KEYS)?;
            Some(Carried::Fetched(Fetched::VoxelIndex(Ok(region_index_of(
                &parts,
            )))))
        }
        Piece::CoarseIndex(index) => {
            let parts = listed(index, REGION_KEYS)?;
            Some(Carried::Fetched(Fetched::CoarseIndex(Ok(region_index_of(
                &parts,
            )))))
        }
        Piece::FillHints(object, edge) => match &source.hint_index {
            HintIndex::Read(table)
                if manifest.region_edge() == edge
                    && fill_hint_section(manifest).is_some_and(|section| {
                        PartObject::of(section, object_of(section)) == object
                    }) =>
            {
                Some(Carried::Fetched(Fetched::FillHints(table.clone())))
            }
            _ => None,
        },
        Piece::MarkerIndex(index) | Piece::Index(index) => Some(Carried::Parts(
            index.section,
            listed(index.index, index.keys)?,
        )),
        Piece::UnkeyedMarkers(..) | Piece::UnkeyedPart(..) => {
            source.unkeyed.get(&piece).cloned().map(Carried::Unkeyed)
        }
        _ => None,
    }
}
