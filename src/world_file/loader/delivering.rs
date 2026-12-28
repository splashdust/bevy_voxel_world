//! Delivered sections and pulls
//!
//! This module fetches the parts of the sections a loaded file delivers to the
//! game, by the streaming reach of its worlds, sends the parts that arrive and
//! leave, and answers the pulls of the game.

use super::*;

impl<I: Copy + PartialEq + Send + Sync + 'static> LoadedFile<I> {
    /// Puts the delivered sections among the up-front pieces or the
    /// delivered parts, once the manifest is in and a world on the file
    /// wants them: the markers sections the file can use when a world wants
    /// markers, and the sections of each kind of the game a world asks for.
    /// A world that opens the file later and wants more puts it there then.
    ///
    /// The unkeyed part of a section of a delivered kind is an up-front
    /// piece. The parts of a section keyed by region or by region of columns
    /// whose part index is in are delivered by reach at once, and those of a
    /// section whose index is still being fetched once it is stored.
    pub(super) fn fetch_delivered(&self) {
        let mut loading = self.loading.lock().unwrap();
        let mut revision = self.revision.write().unwrap();
        let revision = &mut *revision;
        let Some(manifest) = &revision.manifest else {
            return;
        };
        if !loading.markers_fetched && wants_markers(&loading) {
            loading.markers_fetched = true;
            let pieces: Vec<Piece> = manifest
                .marker_sections()
                .filter(|entry| !delivered_alike(&loading, entry))
                .map(|entry| match entry.content() {
                    SectionContent::Unkeyed(part) => {
                        Piece::UnkeyedMarkers(entry.id(), PartObject::of(entry, *part))
                    }
                    SectionContent::Keyed { .. } => {
                        Piece::MarkerIndex(SectionIndex::readable(entry))
                    }
                })
                .collect();
            revision.up_front.extend(pieces);
        }
        let kinds: Vec<String> = loading
            .demands
            .iter()
            .filter_map(Weak::upgrade)
            .flat_map(|demand| demand.lock().unwrap().kinds.clone())
            .collect();
        for kind in kinds {
            if !loading.kinds_delivered.insert(kind.clone()) {
                continue;
            }
            for entry in manifest
                .sections()
                .iter()
                .filter(|entry| entry.kind() == kind && deliverable(entry))
            {
                match revision.parts.get(&entry.id()) {
                    _ if delivered_alike(&loading, entry) => {}
                    _ if matches!(entry.content(), SectionContent::Unkeyed(_)) => {
                        revision.up_front.push(Piece::UnkeyedPart(
                            entry.id(),
                            PartObject::of(entry, object_of(entry)),
                        ));
                    }
                    Some(SectionParts::Listed(parts)) => {
                        loading
                            .delivery
                            .add_section(entry, parts, manifest.region_edge())
                    }
                    // The index adds the section when it is stored, and a
                    // failed or malformed one delivers nothing.
                    _ => {}
                }
            }
        }
    }

    /// Moves the region parts of the markers sections along their delivery
    /// by the reaches of the worlds that want markers, and tells each fetch
    /// of a part in flight whether a part still wants it. Returns the
    /// objects waiting to be fetched, nearest a camera first.
    ///
    /// Nothing is delivered before the up-front pieces are in, so unkeyed
    /// markers always arrive first. A file that isn't resident waits for
    /// ready too. A resident file delivers before ready, since ready waits
    /// for every part it delivers.
    pub(super) fn follow_delivery(&self) -> Vec<(u64, PlacedKey, PartObject)> {
        let mut loading = self.loading.lock().unwrap();
        let delivering = {
            let revision = self.revision.read().unwrap();
            matches!(revision.state, WorldFileState::Ready)
                || (loading.resident
                    && revision.voxels.is_some()
                    && revision.up_front.is_empty())
        };
        if !delivering {
            return Vec::new();
        }
        let reaches: Vec<(StreamingReach, Vec<String>)> = loading
            .demands
            .iter()
            .filter_map(Weak::upgrade)
            .filter_map(|demand| {
                let demand = demand.lock().unwrap();
                let reach = demand.reach.clone()?;
                Some((reach, demand.delivered_kinds()))
            })
            .collect();
        let everywhere = loading.resident;
        let followed = loading.delivery.follow(&reaches, everywhere);
        for fetch in &loading.in_flight {
            if let Piece::Delivered(payload, hash) = fetch.piece {
                fetch
                    .needed
                    .store(loading.delivery.wants((payload, hash)), Ordering::Relaxed);
            }
        }
        drop(loading);

        {
            let mut loading = self.loading.lock().unwrap();
            let mut revision = self.revision.write().unwrap();
            leave_parts(&mut loading, &mut revision.markers, &followed.left);
        }
        for ((section, key), payload) in followed.arrived {
            self.deliver(section, key, payload, false);
        }
        for ((section, key), payload) in followed.replaced {
            self.deliver(section, key, payload, true);
        }
        followed.waiting
    }

    /// Hands `payload` to its owner, as the part of section `section` at
    /// `key`, a region or a region of columns. A part `replacing` the content
    /// of an older revision hands the owner the difference: the markers that
    /// changed, or the leaving of the old bytes with the new ones.
    ///
    /// The markers and the parts that arrive go out this frame, and each
    /// content problem is reported the first time it is found.
    pub(super) fn deliver(
        &self,
        section: u64,
        key: PlacedKey,
        payload: Payload,
        replacing: bool,
    ) {
        let part = match payload {
            Payload::Markers(part) => part,
            Payload::Bytes(bytes) => {
                let mut loading = self.loading.lock().unwrap();
                if replacing {
                    loading.parts_left.push((section, key.part_key()));
                }
                loading
                    .parts_arrived
                    .push((section, key.part_key(), bytes.to_vec()));
                return;
            }
        };
        let key = key.markers_region();
        let changes = {
            let mut revision = self.revision.write().unwrap();
            match replacing {
                true => revision.markers.replace(
                    &[(section, Some(key))],
                    &[(section, Some(key), &part)],
                    std::iter::empty(),
                ),
                false => revision.markers.arrive(section, Some(key), &part),
            }
        };
        let problems = self.loading.lock().unwrap().hear(changes);
        self.report(problems);
    }

    /// Hands the unkeyed part `payload` of section `section`, from
    /// `object`, to its owner, in place of the part the section delivered
    /// before, if it delivered one.
    pub(super) fn deliver_unkeyed(
        &self,
        section: u64,
        object: PartObject,
        payload: Payload,
    ) {
        let problems = {
            let mut loading = self.loading.lock().unwrap();
            let mut revision = self.revision.write().unwrap();
            change_deliveries(
                &mut loading,
                &mut revision.markers,
                &[],
                &[],
                vec![(section, object, payload)],
            )
        };
        self.report(problems);
    }

    /// Reports each content problem of `problems` that wasn't reported
    /// before, with the section it was found in.
    pub(super) fn report(&self, problems: Vec<(u64, ContentProblem)>) {
        if problems.is_empty() {
            return;
        }
        let writer = self.writer();
        for (section, problem) in problems {
            self.send_error(WorldFileProblem::Reported(ContentReport::new(
                section,
                problem,
                writer.clone(),
            )));
        }
    }

    /// Answers every pull that reads `part` with its checked, decompressed bytes.
    pub(super) fn answer_pulls(&self, part: PartObject, bytes: &[u8]) {
        let answered: Vec<Arc<PullSlot>> = {
            let mut loading = self.loading.lock().unwrap();
            let revision = self.revision.read().unwrap();
            let mut answered = Vec::new();
            let loading = &mut *loading;
            loading.pulls.retain(|pull| {
                let Some(slot) = pull.slot.upgrade() else {
                    return false;
                };
                match resolve(&revision, &loading.pull_failures, pull) {
                    Resolution::Part { object, .. } if object == part => {
                        answered.push(slot);
                        false
                    }
                    _ => true,
                }
            });
            answered
        };
        for slot in answered {
            slot.answer(Ok(bytes.to_vec()));
        }
    }

    /// Answers each pull whose answer is known without a fetch, forgets the
    /// pulls whose futures were dropped, and tells each pulled fetch in
    /// flight whether a pull still reads it. Returns what the pulls need
    /// fetched, in the order they were asked for.
    ///
    /// The cost grows with the pulls waiting, times the parts listed by
    /// their sections.
    pub(super) fn follow_pulls(&self) -> Vec<Resolution> {
        let mut failed = Vec::new();
        let mut needs = Vec::new();
        {
            let mut loading = self.loading.lock().unwrap();
            let revision = self.revision.read().unwrap();
            let loading = &mut *loading;
            loading.pulls.retain(|pull| {
                let Some(slot) = pull.slot.upgrade() else {
                    return false;
                };
                match resolve(&revision, &loading.pull_failures, pull) {
                    Resolution::Fail(error) => {
                        failed.push((slot, error));
                        false
                    }
                    Resolution::Wait => true,
                    need => {
                        needs.push(need);
                        true
                    }
                }
            });
            let pulled: HashSet<PartObject> = needs
                .iter()
                .filter_map(|need| match need {
                    Resolution::Part { object, .. } => Some(*object),
                    _ => None,
                })
                .collect();
            for fetch in &loading.in_flight {
                if let Piece::Pulled(hash) = fetch.piece {
                    fetch
                        .needed
                        .store(pulled.contains(&hash), Ordering::Relaxed);
                }
            }
        }
        for (slot, error) in failed {
            slot.answer(Err(error));
        }
        needs
    }

    /// Stores the part index of the markers section `section` in the
    /// revision of `target`. In the revision the file answers from, its
    /// parts then arrive and leave by reach.
    ///
    /// A malformed index of a required section refuses the revision. One of
    /// an optional section is reported, and the revision loads without the
    /// section.
    pub(super) fn store_marker_index(
        &self,
        target: Target,
        section: u64,
        index: Result<RegionIndex, Vec<PartIndexProblem>>,
    ) {
        let Some((required, region_edge, writer)) = self.view(target, |revision| {
            let manifest = revision.manifest.as_ref()?;
            Some((
                section_of(manifest, section)?.is_required(),
                manifest.region_edge(),
                manifest.writer().map(str::to_owned),
            ))
        }) else {
            return;
        };
        let error = match index {
            Ok(index) => {
                let parts = region_parts(&index);
                self.edit(target, |revision| {
                    revision
                        .parts
                        .insert(section, SectionParts::Listed(parts.clone()));
                });
                if target == Target::Current {
                    let mut loading = self.loading.lock().unwrap();
                    let revision = self.revision.read().unwrap();
                    let entry =
                        section_of(revision.manifest.as_ref().unwrap(), section).unwrap();
                    loading.delivery.add_section(entry, &parts, region_edge);
                }
                return;
            }
            Err(error) => error,
        };
        let reasons: Vec<_> = error
            .iter()
            .map(|problem| {
                RefusalReason::Format(format_refusal::RefusalReason::MalformedPartIndex {
                    section,
                    problem: problem.clone(),
                })
            })
            .collect();
        // The refusal waits for the table and the index of the voxels while
        // they are fetched, so that it lists their reasons too.
        let waits = self.edit(target, |revision| {
            let malformed = SectionParts::Malformed(error.clone());
            revision.parts.insert(section, malformed);
            let waits = required && revision.awaiting > 0;
            if waits {
                revision.reasons.extend(reasons.iter().cloned());
            }
            waits
        });
        if !required {
            self.report_malformed_index(section, error, writer);
            return;
        }
        if waits == Some(false) {
            let refusal = Refusal::new(reasons, writer);
            self.reject(target, WorldFileProblem::Refused(refusal));
        }
    }
}

/// Builds the request of `object`, the part of `section` at `key`, a region or
/// a region of columns, which a part of a delivered section wants.
///
/// The part of a markers section is decoded as markers, and the part of any
/// other section is only checked and decompressed.
pub(super) fn delivered_request(
    section: &SectionEntry,
    key: PlacedKey,
    part: PartObject,
) -> Request {
    let object = part.object;
    let payload = PayloadKind::of(section);
    object_request(
        Piece::Delivered(payload, part),
        FailedObject::Part {
            section: section.id(),
            key: key.part_key(),
            hash: object.hash,
        },
        object.part_path(),
        object,
        part.compression,
        payload.limit(),
        move |bytes| Ok(Fetched::Delivered(part, payload.decode(bytes)?)),
    )
}

/// Builds the request of the one part of `section`, an unkeyed section of a
/// delivered kind of the game.
pub(super) fn unkeyed_part_request(section: &SectionEntry) -> Request {
    let SectionContent::Unkeyed(part) = section.content() else {
        unreachable!("an unkeyed section has one part");
    };
    let id = section.id();
    object_request(
        Piece::UnkeyedPart(id, PartObject::of(section, *part)),
        FailedObject::Unkeyed(SectionObject::new(id, part.hash)),
        part.part_path(),
        *part,
        compression_of(section),
        OWNED_LIMIT,
        move |bytes| Ok(Fetched::UnkeyedPart(id, bytes.into())),
    )
}

/// Builds the request of the one part of `section`, an unkeyed section that a
/// kind owner takes, as bytes checked and decompressed, which its owners
/// check once it is in.
pub(super) fn owned_part_request(section: &SectionEntry) -> Request {
    let SectionContent::Unkeyed(part) = section.content() else {
        unreachable!("an unkeyed section has one part");
    };
    let (id, hash) = (section.id(), part.hash);
    let part_object = PartObject::of(section, *part);
    object_request(
        Piece::OwnedPart(id, part_object),
        FailedObject::Unkeyed(SectionObject::new(id, hash)),
        part.part_path(),
        *part,
        compression_of(section),
        OWNED_LIMIT,
        move |bytes| Ok(Fetched::OwnedPart(part_object, bytes.into())),
    )
}

/// Builds the request of `object`, the part of `section` at `key` that a pull
/// reads, as bytes checked and decompressed.
pub(super) fn pulled_request(
    section: &SectionEntry,
    key: PartKey,
    part: PartObject,
) -> Request {
    let object = part.object;
    object_request(
        Piece::Pulled(part),
        FailedObject::Part {
            section: section.id(),
            key,
            hash: object.hash,
        },
        object.part_path(),
        object,
        part.compression,
        OWNED_LIMIT,
        move |bytes| Ok(Fetched::Pulled(part, bytes.into())),
    )
}

/// Returns what `pull` needs next, given `revision`, with the up-front pieces
/// it still waits for, and the pulled objects that failed for good.
pub(super) fn resolve<I>(
    revision: &Revision<I>,
    pull_failures: &HashMap<PartObject, ObjectFailure>,
    pull: &Pull,
) -> Resolution {
    if let WorldFileState::Failed(problem) = &revision.state {
        return Resolution::Fail(ReadPartError::FileFailed(problem.clone()));
    }
    let Some(manifest) = &revision.manifest else {
        return Resolution::Wait;
    };
    let section = pull.section;
    let Some(entry) = section_of(manifest, section) else {
        return Resolution::Fail(ReadPartError::NoSection(section));
    };
    if entry.derivation().is_some_and(|derived| !derived.fresh) {
        return Resolution::Fail(ReadPartError::StaleSection(section));
    }
    let blockers = entry.read_blockers();
    if !blockers.is_empty() {
        return Resolution::Fail(ReadPartError::Unusable { section, blockers });
    }
    let no_part = || {
        Resolution::Fail(ReadPartError::NoPart {
            section,
            key: pull.key.clone(),
        })
    };
    let object = match entry.content() {
        SectionContent::Unkeyed(part) if pull.key == PartKey::Unkeyed => *part,
        SectionContent::Unkeyed(_) => return no_part(),
        SectionContent::Keyed { .. } => match revision.parts.get(&section) {
            Some(SectionParts::Listed(parts)) => {
                match parts.iter().find(|part| part.key == pull.key) {
                    Some(part) => part.object,
                    None => return no_part(),
                }
            }
            Some(SectionParts::Failed(failure)) => {
                return Resolution::Fail(ReadPartError::ObjectFailed(failure.clone()))
            }
            Some(SectionParts::Malformed(problems)) => {
                return Resolution::Fail(ReadPartError::MalformedPartIndex {
                    section,
                    problems: problems.clone(),
                })
            }
            None => {
                let coming = revision.up_front.iter().any(|piece| match piece {
                    Piece::Index(SectionIndex { section: id, .. })
                    | Piece::MarkerIndex(SectionIndex { section: id, .. }) => {
                        *id == section
                    }
                    Piece::VoxelIndex(_) => manifest
                        .voxel_section()
                        .is_some_and(|voxels| voxels.id() == section),
                    Piece::CoarseIndex(_) => coarse_section(manifest)
                        .is_some_and(|(coarse, _)| coarse.id() == section),
                    _ => false,
                });
                return match coming {
                    true => Resolution::Wait,
                    false => Resolution::Index(section),
                };
            }
        },
    };
    let object = PartObject::of(entry, object);
    match pull_failures.get(&object) {
        Some(failure) => Resolution::Fail(ReadPartError::ObjectFailed(failure.clone())),
        None => Resolution::Part {
            section,
            key: pull.key.clone(),
            object,
        },
    }
}

/// Returns whether the unkeyed part of `entry`, or the region parts it lists,
/// went to their owner already as they are, so that a new revision delivers
/// them with no fetch and nothing for the owner to hear.
pub(super) fn delivered_alike(loading: &Loading, entry: &SectionEntry) -> bool {
    match entry.content() {
        SectionContent::Unkeyed(part) => {
            loading.unkeyed.get(&entry.id())
                == Some(&(PayloadKind::of(entry), PartObject::of(entry, *part)))
        }
        SectionContent::Keyed { .. } => false,
    }
}

/// Returns whether the file delivers the parts of `entry`: a markers section
/// the file can use once a world wanted markers, or a section of a kind of the
/// game that a world asked for.
pub(super) fn delivered_kind(loading: &Loading, entry: &SectionEntry) -> bool {
    match PayloadKind::of(entry) {
        PayloadKind::Markers => {
            loading.markers_fetched && !entry.is_derived() && entry.blockers().is_empty()
        }
        PayloadKind::Bytes => {
            loading.kinds_delivered.contains(entry.kind()) && deliverable(entry)
        }
    }
}

/// Returns the up-front pieces of the delivered sections of `manifest` that a
/// staged revision fetches: the part indexes of its markers sections, and each
/// unkeyed part that wasn't delivered already as it is.
pub(super) fn staged_deliveries(manifest: &Manifest, loading: &Loading) -> Vec<Piece> {
    manifest
        .sections()
        .iter()
        .filter(|entry| {
            delivered_kind(loading, entry) && !delivered_alike(loading, entry)
        })
        .filter_map(|entry| {
            match (entry.content(), PayloadKind::of(entry).is_markers()) {
                (SectionContent::Unkeyed(part), true) => Some(Piece::UnkeyedMarkers(
                    entry.id(),
                    PartObject::of(entry, *part),
                )),
                (SectionContent::Unkeyed(part), false) => {
                    Some(Piece::UnkeyedPart(entry.id(), PartObject::of(entry, *part)))
                }
                (SectionContent::Keyed { .. }, true) => {
                    Some(Piece::MarkerIndex(SectionIndex::readable(entry)))
                }
                // The index of a section of a kind of the game is always
                // fetched.
                (SectionContent::Keyed { .. }, false) => None,
            }
        })
        .collect()
}

/// Lets go of the delivered parts `left`, keyed by region or by region of
/// columns, whose markers leave the store and whose bytes leave the game,
/// this frame.
pub(super) fn leave_parts(
    loading: &mut Loading,
    markers: &mut MarkerStore,
    left: &[(DeliveredKey, PayloadKind)],
) {
    for &((section, key), payload) in left {
        match payload {
            PayloadKind::Markers => {
                let ids = markers.leave(section, key.markers_region());
                loading.left.extend(ids);
            }
            PayloadKind::Bytes => loading.parts_left.push((section, key.part_key())),
        }
    }
}

/// Withdraws the keyed parts in `withdrawn` and the unkeyed parts of `gone`, and
/// hands the owners the unkeyed parts `landed`, each as its section, its
/// object and its content, in place of the part its section delivered before.
/// Returns the content problems never reported before.
///
/// The markers of the parts let go of and of the parts landed are compared
/// by ID, so only those that changed leave and arrive. The bytes of a part
/// of a kind of the game that replaces another leave and arrive again. A part
/// that lands alike to the part delivered sends nothing.
pub(super) fn change_deliveries(
    loading: &mut Loading,
    markers: &mut MarkerStore,
    withdrawn: &[(DeliveredKey, PayloadKind)],
    gone: &[u64],
    landed: Vec<(u64, PartObject, Payload)>,
) -> Vec<(u64, ContentProblem)> {
    // A marker can move between a region and an unkeyed part in one
    // revision. Let MarkerStore compare all of the departing copies with
    // the incoming ones together, even across a change of section ID.
    let mut taken = Vec::new();
    for &((section, key), payload) in withdrawn {
        match payload {
            PayloadKind::Markers => taken.push((section, Some(key.markers_region()))),
            PayloadKind::Bytes => loading.parts_left.push((section, key.part_key())),
        }
    }
    let mut leave =
        |loading: &mut Loading, section: u64, payload: PayloadKind| match payload {
            PayloadKind::Markers => taken.push((section, None)),
            PayloadKind::Bytes => loading.parts_left.push((section, PartKey::Unkeyed)),
        };
    for &section in gone {
        if let Some((payload, _)) = loading.unkeyed.remove(&section) {
            leave(loading, section, payload);
        }
    }
    let mut parts = Vec::new();
    for (section, object, payload) in landed {
        let delivered = (payload.kind(), object);
        let previous = loading.unkeyed.insert(section, delivered);
        if previous == Some(delivered) {
            continue;
        }
        if let Some((payload, _)) = previous {
            leave(loading, section, payload);
        }
        match payload {
            Payload::Markers(part) => parts.push((section, part)),
            Payload::Bytes(bytes) => {
                loading
                    .parts_arrived
                    .push((section, PartKey::Unkeyed, bytes.to_vec()))
            }
        }
    }
    let new: Vec<(u64, Option<RegionKey>, &MarkersPart)> = parts
        .iter()
        .map(|(section, part)| (*section, None, &**part))
        .collect();
    let changes = markers.replace(&taken, &new, loading.delivery.replacing_markers());
    loading.hear(changes)
}

/// Returns whether a world on the file wants its markers.
pub(super) fn wants_markers(loading: &Loading) -> bool {
    loading
        .demands
        .iter()
        .filter_map(Weak::upgrade)
        .any(|demand| demand.lock().unwrap().markers)
}

/// Builds the region index of `parts`, the parts of a region-keyed section.
pub(super) fn region_index_of(parts: &[SectionPart]) -> RegionIndex {
    let mut index = RegionIndex::default();
    for part in parts {
        if let PartKey::Region(key) = part.key {
            index
                .insert(key, part.object)
                .expect("a part's region key is one a reader reads");
        }
    }
    index
}
