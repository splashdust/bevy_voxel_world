//! Storing fetched pieces
//!
//! This module stores each up-front piece a fetch brings in the revisions
//! of a loaded file that wait for it: the manifest, the part indexes, the
//! material table, which it binds, and the hint index. Once a revision holds
//! what answering needs, it builds the answers chunks read.

use super::*;

impl<I: Copy + PartialEq + Send + Sync + 'static> LoadedFile<I> {
    /// Takes `piece` off the up-front pieces of every revision waiting for
    /// it, and returns those revisions.
    pub(super) fn holders(&self, piece: Piece) -> Vec<Target> {
        [Target::Current, Target::Staged]
            .into_iter()
            .filter(|&target| {
                self.edit(target, |revision| {
                    let held = revision.up_front.contains(&piece);
                    revision.up_front.retain(|&waiting| waiting != piece);
                    held
                }) == Some(true)
            })
            .collect()
    }

    /// Stores a fetched piece in each revision that waits for it.
    ///
    /// A region decoded before a swap that changed how regions decode, a
    /// piece of a revision the file gave up, and a piece nothing kept by the
    /// time it landed are dropped.
    pub(super) fn store(&self, piece: Piece, epoch: u64, fetched: Fetched) {
        match fetched {
            Fetched::Unneeded => return,
            Fetched::Manifest(bytes) => {
                self.read_manifest(&bytes);
                return;
            }
            Fetched::Region(object, region) => {
                if epoch == self.loading.lock().unwrap().epoch {
                    if let Some(voxels) = &mut self.revision.write().unwrap().voxels {
                        voxels.insert_region(object, region);
                    }
                }
                return;
            }
            Fetched::StagedRegion(identity, object, region) => {
                self.edit(Target::Staged, |staged| {
                    if staged.identity == Some(identity) {
                        staged.staged_regions.insert(object, region);
                    }
                });
                return;
            }
            Fetched::Columns(decoding, object, planes) => {
                self.edit(Target::Current, |revision| {
                    if let Some(columns) = &mut revision.columns {
                        if *columns.decoding == *decoding
                            && columns.keys.contains_key(&object)
                        {
                            columns.decoded.insert(object, planes);
                        }
                    }
                });
                return;
            }
            Fetched::EncodedColumns(object, bytes) => {
                for target in [Target::Current, Target::Staged] {
                    self.edit(target, |revision| {
                        if let Some(columns) = &mut revision.columns {
                            if columns.keys.contains_key(&object) {
                                columns.encoded.insert(object, bytes.clone());
                            }
                        }
                    });
                }
                return;
            }
            Fetched::Pulled(object, bytes) => {
                self.answer_pulls(object, &bytes);
                return;
            }
            Fetched::Image(object, image) => {
                self.loading
                    .lock()
                    .unwrap()
                    .images
                    .held
                    .insert(object, image);
                return;
            }
            Fetched::Delivered(object, payload) => {
                self.loading.lock().unwrap().delivery.land(object, payload);
                return;
            }
            _ => {}
        }
        let holders = self.holders(piece);
        match fetched {
            // The unkeyed part of a delivered section goes to its owner when
            // the revision the file answers from waits for it. A staged
            // revision keeps it until the swap.
            Fetched::UnkeyedMarkers(section, part) => {
                let payload = Payload::Markers(Arc::new(part));
                self.store_unkeyed(&holders, piece, section, payload);
            }
            Fetched::UnkeyedPart(section, bytes) => {
                self.store_unkeyed(&holders, piece, section, Payload::Bytes(bytes));
            }
            // An owned part waits in its revisions for the checks of its
            // owners, which start once the table is bound.
            Fetched::OwnedPart(object, bytes) => {
                for &target in &holders {
                    self.edit(target, |revision| {
                        revision.owned.parts.insert(object, bytes.clone())
                    });
                }
            }
            // The index of a section that a pull reads, which no revision
            // waits for, goes to the revision the file answers from, when it
            // names that index.
            Fetched::Index(section, index) if holders.is_empty() => {
                let named = self
                    .view(Target::Current, |revision| {
                        let manifest = revision.manifest.as_ref()?;
                        let entry = section_of(manifest, section)?;
                        Some(SectionIndex::of(entry).map(Piece::Index) == Some(piece))
                    })
                    .unwrap_or(false);
                if named {
                    self.store_index(Target::Current, section, index);
                }
            }
            fetched => {
                for &target in &holders {
                    self.store_in(target, fetched.clone());
                }
            }
        }
        for target in holders {
            self.settle(target);
        }
        self.settle(Target::Current);
    }

    /// Stores `payload`, the unkeyed part `piece` of section `section`, in
    /// each of `holders`.
    pub(super) fn store_unkeyed(
        &self,
        holders: &[Target],
        piece: Piece,
        section: u64,
        payload: Payload,
    ) {
        if holders.contains(&Target::Staged) {
            self.edit(Target::Staged, |staged| {
                staged.unkeyed.insert(piece, payload.clone())
            });
        }
        if holders.contains(&Target::Current) {
            let (Piece::UnkeyedMarkers(_, object) | Piece::UnkeyedPart(_, object)) =
                piece
            else {
                unreachable!("only unkeyed parts are delivered here");
            };
            self.deliver_unkeyed(section, object, payload);
        }
    }

    /// Stores an up-front piece of a revision in it.
    pub(super) fn store_in(&self, target: Target, fetched: Fetched) {
        match fetched {
            Fetched::Materials(table) => self.store_materials(target, table),
            Fetched::VoxelIndex(index) => self.store_voxel_index(target, index),
            Fetched::FillHints(table) => {
                self.edit(target, |revision| {
                    revision.hint_index = HintIndex::Read(table)
                });
            }
            Fetched::CoarseIndex(index) => self.store_coarse_index(target, index),
            Fetched::MarkerIndex(section, index) => {
                self.store_marker_index(target, section, index)
            }
            Fetched::Index(section, index) => self.store_index(target, section, index),
            _ => unreachable!("only up-front pieces are stored in a revision"),
        }
    }

    /// Reads the manifest into the revision of `target`. The up-front pieces
    /// that it names then wait to be fetched.
    ///
    /// A manifest that refuses the file on its own refuses the revision at
    /// once. Otherwise the reasons it gives wait for the table and the index,
    /// so that the refusal lists theirs too.
    ///
    /// A revision the file answers from also fetches its delivered sections
    /// up front. A staged one fetches the part indexes of its markers
    /// sections, which [`WorldFile::sections`](super::WorldFile::sections)
    /// lists, and the unkeyed parts of its delivered sections that differ
    /// from those delivered already, which go to their owners at the swap.
    pub(super) fn load_manifest(&self, target: Target, bytes: &[u8]) {
        let identity = WorldFileIdentity::of(bytes);
        self.edit(target, |revision| revision.identity = Some(identity));
        let manifest = match Manifest::parse(bytes) {
            Ok(manifest) => manifest,
            Err(refusal) => {
                let refusal = Refusal::of_format(refusal);
                self.reject(target, WorldFileProblem::Refused(refusal));
                return;
            }
        };
        let optional = manifest.read_as_optional();
        if !optional.is_empty() {
            let ids: Vec<String> = optional.iter().map(ToString::to_string).collect();
            warn!(
                "world file {}: sections {} say they are required, and are read as \
                 optional, since only source sections of the kinds of BVW can be required",
                self.path,
                ids.join(", ")
            );
        }
        let reasons = manifest.refusals();
        let mut up_front = Vec::new();
        match manifest.material_section() {
            Some(section) => up_front.push(Piece::Materials(PartObject::of(
                section,
                object_of(section),
            ))),
            // A file with voxels or a terrain and no table it can use is
            // refused already.
            None => self.bind(target, Vec::new()),
        }
        let voxel_index = match manifest.voxel_section() {
            Some(section) => {
                up_front.push(Piece::VoxelIndex(object_of(section)));
                None
            }
            None => Some(RegionIndex::default()),
        };
        // The hint index gives no reason to refuse the file, so a refusal
        // doesn't wait for it, and it isn't counted in `awaiting`.
        let awaiting = up_front.len();
        let hint_index = match fill_hint_section(&manifest) {
            Some(section) => {
                up_front.push(Piece::FillHints(
                    PartObject::of(section, object_of(section)),
                    manifest.region_edge(),
                ));
                HintIndex::Fetching
            }
            None => HintIndex::Without,
        };
        // Neither do the coarse copies.
        let coarse = match manifest
            .voxel_section()
            .map(|voxels| manifest.coarse_copies_for(voxels.id()))
        {
            Some(Ok((section, _))) => {
                up_front.push(Piece::CoarseIndex(object_of(section)));
                CoarseState::Fetching
            }
            Some(Err(missing)) => CoarseState::Without(missing),
            None => CoarseState::Without(MissingCopies::Absent),
        };
        up_front.extend(
            manifest
                .sections()
                .iter()
                .filter(|entry| reads_index_of(entry))
                .map(|entry| Piece::Index(SectionIndex::readable(entry))),
        );
        if target == Target::Staged {
            let loading = self.loading.lock().unwrap();
            up_front.extend(staged_deliveries(&manifest, &loading));
        }
        // The owned parts come after the material table, which their checks
        // need.
        let judged = judge(&manifest, &self.on_file());
        up_front.extend(judged.pieces);
        let table = manifest
            .material_section()
            .map(|section| PartObject::of(section, object_of(section)));

        self.edit(target, |revision| {
            revision.owned.table = table;
            revision.owned.extend(judged.works);
            revision.manifest = Some(manifest);
            revision
                .reasons
                .extend(reasons.into_iter().map(RefusalReason::Format));
            revision.reasons.extend(judged.reasons);
            revision.awaiting = awaiting;
            if voxel_index.is_some() {
                revision.voxel_index = voxel_index;
            }
            revision.hint_index = hint_index;
            revision.set_coarse(coarse);
            revision.up_front = up_front;
        });
        self.report_skipped(judged.skipped);
        if target == Target::Current {
            self.fetch_delivered();
        }
    }

    /// Stores the part index of section `section` in the revision of
    /// `target`, read for the parts it lists. In the revision the file
    /// answers from, the section is delivered by reach when it is of a
    /// delivered kind of the game.
    ///
    /// The section is always optional, since the index of a required section
    /// is read through its own piece. So a malformed index is reported, and
    /// the section is skipped.
    pub(super) fn store_index(
        &self,
        target: Target,
        section: u64,
        index: Result<ParsedIndex, Vec<PartIndexProblem>>,
    ) {
        let index = match index {
            Ok(index) => index,
            Err(reason) => {
                let writer = self.edit(target, |revision| {
                    let malformed = SectionParts::Malformed(reason.clone());
                    revision.parts.insert(section, malformed);
                    // Owners that take the section install the revision
                    // without it, as without an owned part that failed,
                    // unless it holds the precomputed columns of a terrain
                    // they take, which refuse the file.
                    let failure = reason
                        .iter()
                        .map(|problem| problem.in_section(section).to_string())
                        .collect::<Vec<_>>()
                        .join("; ");
                    owning::refuse_unreadable(revision, section, &failure);
                    revision.owned.leave_out(section);
                    revision
                        .manifest
                        .as_ref()
                        .unwrap()
                        .writer()
                        .map(str::to_owned)
                });
                self.report_malformed_index(section, reason, writer.flatten());
                return;
            }
        };
        if target == Target::Staged {
            self.edit(target, |revision| {
                let parts = index.parts();
                take_columns_index(revision, section, &parts);
                revision.parts.insert(section, SectionParts::Listed(parts));
            });
            return;
        }
        let mut loading = self.loading.lock().unwrap();
        let mut revision = self.revision.write().unwrap();
        let parts = index.parts();
        take_columns_index(&mut revision, section, &parts);
        revision
            .parts
            .insert(section, SectionParts::Listed(parts.clone()));
        let manifest = revision.manifest.as_ref().unwrap();
        let entry = section_of(manifest, section).unwrap();
        if deliverable(entry) && loading.kinds_delivered.contains(entry.kind()) {
            loading
                .delivery
                .add_section(entry, &parts, manifest.region_edge());
        }
    }

    /// Stores the part index of the coarse copies in the revision of
    /// `target`, keeping its parts at the levels the section stores.
    ///
    /// A malformed index is reported, and the revision loads without coarse
    /// copies, since they are derived and so never required.
    pub(super) fn store_coarse_index(
        &self,
        target: Target,
        index: Result<RegionIndex, Vec<PartIndexProblem>>,
    ) {
        let reported = self.edit(target, |revision| {
            let manifest = revision.manifest.as_ref().unwrap();
            let (section, levels) = coarse_section(manifest).unwrap();
            let (id, writer) = (section.id(), manifest.writer().map(str::to_owned));
            let error = match index {
                Ok(index) => {
                    let parts = SectionParts::Listed(region_parts(&index));
                    revision.parts.insert(id, parts);
                    revision
                        .set_coarse(CoarseState::Read(CoarseIndex::new(levels, index)));
                    return None;
                }
                Err(error) => error,
            };
            let malformed = SectionParts::Malformed(error.clone());
            revision.parts.insert(id, malformed);
            revision.set_coarse(CoarseState::Without(MissingCopies::Unusable));
            Some((id, error, writer))
        });
        if let Some(Some((id, error, writer))) = reported {
            self.report_malformed_index(id, error, writer);
        }
    }

    /// Reports each problem of the malformed part index of the optional
    /// section `section`, which is skipped.
    pub(super) fn report_malformed_index(
        &self,
        section: u64,
        problems: Vec<PartIndexProblem>,
        writer: Option<String>,
    ) {
        for problem in problems {
            let problem = ContentProblem::MalformedPartIndex(problem);
            self.send_error(WorldFileProblem::Reported(ContentReport::new(
                section,
                problem,
                writer.clone(),
            )));
        }
    }

    /// Stores the material table in the revision of `target`, binding it, or
    /// the reasons it is malformed.
    pub(super) fn store_materials(
        &self,
        target: Target,
        table: Result<MaterialTable, Vec<format_refusal::RefusalReason>>,
    ) {
        self.edit(target, |revision| revision.awaiting -= 1);
        match table {
            Ok(table) => {
                for reading in table.readings() {
                    warn!("world file {}: {reading}", self.path);
                }
                self.bind(target, table.into_entries());
            }
            Err(reasons) => {
                let reasons = reasons.into_iter().map(RefusalReason::Format);
                self.edit(target, |revision| revision.reasons.extend(reasons));
            }
        }
    }

    /// Stores the part index of the voxels in the revision of `target`.
    ///
    /// A malformed index of a required section refuses the revision. One of
    /// an optional section is reported, and the revision loads without
    /// voxels.
    pub(super) fn store_voxel_index(
        &self,
        target: Target,
        index: Result<RegionIndex, Vec<PartIndexProblem>>,
    ) {
        let reported = self.edit(target, |revision| {
            revision.awaiting -= 1;
            let manifest = revision.manifest.as_ref().unwrap();
            let section = manifest.voxel_section().unwrap();
            let (id, required) = (section.id(), section.is_required());
            let writer = manifest.writer().map(str::to_owned);
            let error = match index {
                Ok(index) => {
                    let parts = SectionParts::Listed(region_parts(&index));
                    revision.parts.insert(id, parts);
                    revision.voxel_index = Some(index);
                    return None;
                }
                Err(error) => error,
            };
            revision
                .parts
                .insert(id, SectionParts::Malformed(error.clone()));
            if required {
                let reasons = error.into_iter().map(|problem| {
                    RefusalReason::Format(
                        format_refusal::RefusalReason::MalformedPartIndex {
                            section: id,
                            problem,
                        },
                    )
                });
                revision.reasons.extend(reasons);
                return None;
            }
            revision.voxel_index = Some(RegionIndex::default());
            Some((id, error, writer))
        });
        if let Some(Some((id, error, writer))) = reported {
            self.report_malformed_index(id, error, writer);
        }
    }

    /// Binds every entry of the material table with the binding of the
    /// file, for the revision of `target`.
    ///
    /// Each entry the binding leaves unbound is a reason to refuse the
    /// revision, so the file never shows a voxel it can't name. The bindings
    /// of later generators are checked against each table bound.
    pub(super) fn bind(&self, target: Target, entries: Vec<materials::MaterialEntry>) {
        let table: Vec<_> = entries
            .into_iter()
            .map(|material| {
                let index = (self.bind)(&material);
                (material, index)
            })
            .collect();
        let mut bound = Vec::with_capacity(table.len());
        let mut unbound = Vec::new();
        for (material, index) in &table {
            match index {
                Some(index) => bound.push((material.clone(), *index)),
                None => unbound.push(RefusalReason::UnboundMaterial {
                    id: material.id(),
                    name: material.name().into(),
                }),
            }
        }
        {
            let mut bindings = self.bindings.lock().unwrap();
            for check in &bindings.checks {
                self.check_binding(&table, check);
            }
            bindings.table = Some(table);
        }
        self.edit(target, |revision| {
            if unbound.is_empty() {
                revision.materials = Some(BoundMaterials::new(bound));
            } else {
                revision.reasons.extend(unbound);
            }
        });
    }

    /// Refuses the revision of `target` once its manifest, its material
    /// table and the index of its voxels are in, if any of them, the binding
    /// or the kind owners gave a reason. Otherwise the revision the file
    /// answers from starts answering for chunks, which waits for the hint
    /// index too.
    ///
    /// A refusal waits for the checks of the owned parts as well, so that it
    /// lists the problems they find, unless the table isn't bound and no
    /// check can run. A revision that is ready already is refused once a
    /// generator that opens the file after gives a reason.
    pub(super) fn settle(&self, target: Target) {
        let refusal = self.view(target, |revision| {
            let failed = matches!(revision.state, WorldFileState::Failed(_));
            if failed || revision.awaiting > 0 {
                return None;
            }
            let manifest = revision.manifest.as_ref()?;
            if revision.reasons.is_empty() {
                return Some(None);
            }
            if revision.materials.is_some() && !revision.owned.checked() {
                return None;
            }
            Some(Some(Refusal::new(
                revision.reasons.clone(),
                manifest.writer().map(str::to_owned),
            )))
        });
        match (refusal, target) {
            (None, _) | (Some(None), Target::Staged) => {}
            (Some(Some(refusal)), _) => {
                self.reject(target, WorldFileProblem::Refused(refusal))
            }
            (Some(None), Target::Current) => self.start_answering(),
        }
    }

    /// Starts answering for chunks once the table is bound, and the index of
    /// the voxels and the hint index are in. A hint index that is stale,
    /// absent or failed counts as in. Keys above level 0 wait for the index
    /// of the coarse copies too.
    pub(super) fn start_answering(&self) {
        let mut revision = self.revision.write().unwrap();
        if revision.voxels.is_some() {
            return;
        }
        if let Some(voxels) = answers_of(&mut revision, None) {
            revision.bounds =
                voxels.bounds(revision.manifest.as_ref().unwrap().region_edge());
            revision.voxels = Some(voxels);
            drop(revision);
            let mut loading = self.loading.lock().unwrap();
            if std::mem::take(&mut loading.invalidate_on_recovery) {
                for demand in loading.demands.iter().filter_map(Weak::upgrade) {
                    demand
                        .lock()
                        .unwrap()
                        .invalidations
                        .push(VoxelRange::EVERYTHING);
                }
            }
        }
    }
}

/// Returns the object a section names: its part index when it is keyed, and its
/// one part when it is unkeyed.
pub(super) fn object_of(entry: &SectionEntry) -> ObjectRef {
    match entry.content() {
        SectionContent::Unkeyed(part) => *part,
        SectionContent::Keyed { index, .. } => *index,
    }
}

/// Builds the answers of `revision` once its table is bound, and the index
/// of its voxels and its hint index are in. A hint index that is stale,
/// absent or failed counts as in. Returns `None` before then.
///
/// The index of the coarse copies may still be on its way. The answers then
/// leave keys above level 0 waiting until it is in.
///
/// `previous` is the answers of the revision the file answered from before,
/// whose hints carry over to regions whose parts are unchanged when
/// `revision` has no fresh hints.
pub(super) fn answers_of<I: Copy + Send + Sync + 'static>(
    revision: &mut Revision<I>,
    previous: Option<&VoxelAnswers<I>>,
) -> Option<VoxelAnswers<I>> {
    let (Some(manifest), Some(materials), Some(_)) = (
        &revision.manifest,
        &revision.materials,
        &revision.voxel_index,
    ) else {
        return None;
    };
    let hints = match &revision.hint_index {
        HintIndex::Fetching => return None,
        HintIndex::Read(table) => Some(table),
        HintIndex::Without => None,
    };
    // The coarse index may have come in before the index of the voxels, so
    // what it shares with them is checked here too.
    if let CoarseState::Read(copies) = &revision.coarse {
        if decode_apart(manifest, revision.voxel_index.as_ref().unwrap(), copies) {
            revision.coarse = CoarseState::Without(MissingCopies::Unusable);
        }
    }
    let coarse = match &revision.coarse {
        CoarseState::Fetching => None,
        CoarseState::Read(coarse) => Some(coarse.clone()),
        CoarseState::Without(_) => Some(CoarseIndex::default()),
    };
    let index = revision.voxel_index.take().unwrap();
    Some(VoxelAnswers::new(
        manifest.region_edge(),
        index,
        coarse,
        materials.by_id(),
        hints,
        previous,
    ))
}
