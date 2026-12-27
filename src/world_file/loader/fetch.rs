//! Fetching and the order of fetches
//!
//! This module spawns the fetches of a loaded file, picks which piece each free
//! slot goes to, builds the request of each piece, and handles a fetch that
//! fails, in passing or for good.

use super::*;

impl<I: Copy + PartialEq + Send + Sync + 'static> LoadedFile<I> {
    /// Spawns `request` on the IO task pool, in the epoch `epoch`. The task
    /// reads the file through the reader of the source, and hands its bytes
    /// to the process of the request.
    ///
    /// It reads through the reader of the source, never through an asset load,
    /// so no `.meta` file is requested.
    pub(super) fn spawn(&self, request: Request, epoch: u64) -> InFlight {
        let server = self.server.clone();
        let file = self.path.clone();
        let needed = Arc::new(AtomicBool::new(true));
        let still_needed = needed.clone();
        let Request {
            piece,
            object,
            relative,
            process,
        } = request;
        let task = IoTaskPool::get().spawn(async move {
            let path = file.path().join(&relative);
            let failed =
                |error: &dyn fmt::Display| format!("{}: {error}", path.display());
            // An unregistered source is a wrong path, which won't mend.
            let source = server.get_source(file.source()).map_err(|error| {
                FetchError::Permanent(ObjectFailureReason::Fetch(failed(&error)))
            })?;
            let mut reader =
                source
                    .reader()
                    .read(&path)
                    .await
                    .map_err(|error| match error {
                        AssetReaderError::NotFound(_) => FetchError::Permanent(
                            ObjectFailureReason::Fetch(failed(&error)),
                        ),
                        AssetReaderError::Io(_) | AssetReaderError::HttpError(_) => {
                            FetchError::Transient(failed(&error))
                        }
                    })?;
            let mut bytes = Vec::new();
            reader
                .read_to_end(&mut bytes)
                .await
                .map_err(|error| FetchError::Transient(failed(&error)))?;
            if !still_needed.load(Ordering::Relaxed) {
                return Ok(Fetched::Unneeded);
            }
            process(bytes).map_err(|error| {
                FetchError::Permanent(ObjectFailureReason::Format(Box::new(error)))
            })
        });
        InFlight {
            piece,
            object,
            needed,
            epoch,
            task,
        }
    }

    /// Notes that `piece` failed for good, and reports it.
    ///
    /// What the failure does depends on the piece:
    ///
    /// - the manifest fails a file that doesn't answer yet. A file that
    ///   answers keeps its revision, and polls report the failure once.
    ///   Either way, the next poll or reload reads the manifest again;
    /// - an up-front piece of a required section fails the file, or gives up
    ///   the staged revision it belongs to;
    /// - an up-front piece of an optional section is left out, and its
    ///   revision loads as if the manifest didn't list the section;
    /// - a region is never fetched again, so its chunks wait for data;
    /// - a delivered part is never fetched again, so it never arrives;
    /// - a pulled part, or a part index, fails every pull that reads it.
    ///
    /// A piece of a revision the file gave up, which no revision names any
    /// more, is noted and not reported.
    pub(super) fn fail_for_good(
        &self,
        piece: Piece,
        object: FailedObject,
        reason: ObjectFailureReason,
    ) {
        let mut loading = self.loading.lock().unwrap();
        loading.retries.remove(&piece);
        // The manifest is never noted as failed, so the next poll or reload
        // reads it again.
        if piece == Piece::Manifest {
            let explicit = std::mem::take(&mut loading.manifest.reload_asked);
            let reported = std::mem::replace(&mut loading.manifest.failing, true);
            drop(loading);
            if reported && !explicit {
                return;
            }
            let failure = object.failure(true, reason, self.writer());
            let problem = WorldFileProblem::ObjectFailed(failure);
            let answering = self.revision.read().unwrap().voxels.is_some();
            match answering {
                true => self.send_error(problem),
                false => self.fail(problem),
            }
            return;
        }
        loading.failed.insert(piece);
        drop(loading);

        let holders = self.holders(piece);
        if holders.is_empty() {
            self.fail_outside_revisions(piece, object, reason);
            return;
        }
        for target in holders {
            let Some((required, writer)) = self.view(target, |revision| {
                let manifest = revision.manifest.as_ref()?;
                let required = match piece {
                    Piece::Materials(_) => {
                        manifest.requires_materials()
                            || manifest
                                .material_section()
                                .is_some_and(SectionEntry::is_required)
                    }
                    Piece::VoxelIndex(_) => manifest
                        .voxel_section()
                        .is_some_and(SectionEntry::is_required),
                    Piece::MarkerIndex(SectionIndex { section: id, .. })
                    | Piece::UnkeyedMarkers(id, _)
                    | Piece::Index(SectionIndex { section: id, .. })
                    | Piece::UnkeyedPart(id, _)
                    | Piece::OwnedPart(id, _) => {
                        section_of(manifest, id).is_some_and(SectionEntry::is_required)
                    }
                    // Fill hints and coarse copies are derived, so never
                    // required, and the rest are never up front.
                    _ => false,
                };
                Some((required, manifest.writer().map(str::to_owned)))
            }) else {
                continue;
            };
            let failure = object.failure(true, reason.clone(), writer);
            self.edit(target, |revision| {
                let section = match piece {
                    Piece::Index(SectionIndex { section: id, .. })
                    | Piece::MarkerIndex(SectionIndex { section: id, .. }) => Some(id),
                    Piece::CoarseIndex(_) => revision
                        .manifest
                        .as_ref()
                        .and_then(coarse_section)
                        .map(|(section, _)| section.id()),
                    _ => None,
                };
                if let Some(id) = section {
                    revision
                        .parts
                        .insert(id, SectionParts::Failed(failure.clone()));
                }
            });
            // What failed, for a refusal, which names the writer itself.
            let failed = match &failure.hash {
                Some(hash) => format!("object {hash} failed: {}", failure.reason),
                None => format!("an object failed: {}", failure.reason),
            };
            let problem = WorldFileProblem::ObjectFailed(failure);
            if required {
                self.reject(target, problem);
                continue;
            }
            self.send_error(problem);
            self.edit(target, |revision| {
                // All holders omitted an optional up-front piece. An explicit
                // reload retries it even if the manifest hasn't changed.
                revision.left_out = true;
                match piece {
                    Piece::Materials(_) => {
                        revision.awaiting -= 1;
                        // The empty fallback isn't the table the manifest names.
                        revision.owned.table = None;
                    }
                    Piece::VoxelIndex(_) => {
                        revision.awaiting -= 1;
                        revision.voxel_index = Some(RegionIndex::default());
                    }
                    Piece::FillHints(..) => revision.hint_index = HintIndex::Without,
                    Piece::CoarseIndex(_) => {
                        revision.set_coarse(CoarseState::Without(MissingCopies::Unusable))
                    }
                    // Its owners install the revision without the section,
                    // unless it holds the hint bounds of a terrain they take,
                    // which refuse the file.
                    Piece::OwnedPart(section, _) => {
                        owning::refuse_unreadable(revision, section, &failed);
                        revision.owned.leave_out(section)
                    }
                    // The part index of the precomputed columns the owners
                    // take: they would install the revision without the
                    // section, but a terrain they take can't be made without
                    // its columns, which refuse the file.
                    Piece::Index(SectionIndex { section, .. })
                        if revision.owned.takes(section) =>
                    {
                        owning::refuse_unreadable(revision, section, &failed);
                        revision.owned.leave_out(section);
                    }
                    _ => {}
                }
            });
            if let Piece::Materials(_) = piece {
                self.bind(target, Vec::new());
            }
            if target == Target::Current
                && matches!(piece, Piece::UnkeyedMarkers(..) | Piece::UnkeyedPart(..))
            {
                self.forget_unnamed_unkeyed();
            }
            self.settle(target);
        }
    }

    /// Notes that `piece`, which no revision holds among its up-front
    /// pieces, failed for good, and reports it unless it is a piece of a
    /// revision the file gave up.
    pub(super) fn fail_outside_revisions(
        &self,
        piece: Piece,
        object: FailedObject,
        reason: ObjectFailureReason,
    ) {
        let failure = object.failure(true, reason, self.writer());
        match piece {
            Piece::Region(_) | Piece::Delivered(..) => {}
            // A resident file cannot swap in a revision missing a staged
            // region of columns. A current revision reports the failure
            // through the handle until a reload.
            Piece::Columns(_, object) | Piece::EncodedColumns(object) => {
                let mut named = false;
                if let Some(columns) = &mut self.revision.write().unwrap().columns {
                    if columns.keys.contains_key(&object) {
                        columns.failed.insert(object);
                        named = true;
                    }
                }
                if matches!(piece, Piece::EncodedColumns(_))
                    && self.view(Target::Staged, |staged| {
                        Some(staged.columns.as_ref()?.keys.contains_key(&object))
                    }) == Some(true)
                {
                    self.reject(Target::Staged, WorldFileProblem::ObjectFailed(failure));
                    return;
                }
                if !named {
                    return;
                }
            }
            // A staged revision whose region fails can't swap in with every
            // region decoded, so it is given up, as for any staged piece.
            Piece::StagedRegion(object) => {
                let named = self.staged.lock().unwrap().as_ref().is_some_and(|staged| {
                    staged.voxel_index.as_ref().is_some_and(|index| {
                        index.parts().any(|(_, part)| part == object)
                    })
                });
                if named {
                    self.reject(Target::Staged, WorldFileProblem::ObjectFailed(failure));
                }
                return;
            }
            Piece::Pulled(part) => {
                let mut loading = self.loading.lock().unwrap();
                loading.pull_failures.insert(part, failure.clone());
            }
            // The image draws untextured, and the looks no longer wait.
            Piece::Image(_) => {}
            // The index of a section that a pull reads.
            Piece::Index(index) => {
                let id = index.section;
                let mut revision = self.revision.write().unwrap();
                let named = revision
                    .manifest
                    .as_ref()
                    .and_then(|manifest| section_of(manifest, id))
                    .and_then(SectionIndex::of)
                    == Some(index);
                if !named {
                    return;
                }
                let failed = SectionParts::Failed(failure.clone());
                revision.parts.insert(id, failed);
            }
            _ => return,
        }
        self.send_error(WorldFileProblem::ObjectFailed(failure));
    }

    /// Notes a passing failure of `piece`, sets when it may be fetched
    /// again, and reports it on its third failure in a row.
    ///
    /// The manifest stays wanted, so it is read again once its wait is over.
    pub(super) fn fail_in_passing(
        &self,
        piece: Piece,
        object: FailedObject,
        reason: ObjectFailureReason,
        now: Duration,
    ) {
        let mut loading = self.loading.lock().unwrap();
        if piece == Piece::Manifest {
            loading.manifest.wanted = true;
        }
        let retry = loading.retries.entry(piece).or_insert(Retry {
            failures: 0,
            at: now,
        });
        retry.failures += 1;
        // The wait is 1 s after the first failure, 2 s after the second, then
        // 4 s, 8 s and 16 s, and 30 s from the sixth on.
        let doublings = (retry.failures - 1).min(5);
        retry.at = now + (FIRST_BACKOFF * (1 << doublings)).min(MOST_BACKOFF);
        let reported = retry.failures == REPORTED_FAILURE;
        drop(loading);
        if reported {
            let writer = self.writer();
            let failure = object.failure(false, reason, writer);
            self.send_error(WorldFileProblem::ObjectFailed(failure));
        }
    }

    /// Returns the fetches to start this frame, as many as there are free
    /// slots, each slot going to the first piece waiting, and the epoch of the
    /// file to spawn them in.
    ///
    /// `regions` are the listed regions and regions of columns the wanted
    /// keys read, most wanted first, then in a resident file the other listed
    /// level-0 regions and regions of columns. A resident file fetches its
    /// regions of columns as stored, and any other decodes them.
    /// `pulled` is what the pulls need, in the order the game asked. A
    /// resident file then fetches the regions a staged revision still needs,
    /// before the delivered parts.
    /// A piece is waiting unless it is in flight, failed for good, or
    /// between retries. The manifest comes first, whenever it is wanted.
    /// The up-front pieces of the revision the file answers from come next,
    /// then those of the staged revision. A failed file fetches nothing but
    /// its manifest.
    pub(super) fn requests(
        &self,
        regions: &[Wanted],
        pulled: &[Resolution],
        images: &[ImageNeed],
        delivered: &[(u64, PlacedKey, PartObject)],
        now: Duration,
    ) -> (Vec<Request>, u64) {
        let mut loading = self.loading.lock().unwrap();
        let epoch = loading.epoch;
        let mut free = loading.max_fetches.saturating_sub(loading.in_flight.len());
        if free == 0 {
            return (Vec::new(), epoch);
        }
        let in_flight: HashSet<Piece> =
            loading.in_flight.iter().map(|fetch| fetch.piece).collect();
        let waiting = |loading: &Loading, piece: Piece| {
            !in_flight.contains(&piece)
                && !loading.failed.contains(&piece)
                && loading
                    .retries
                    .get(&piece)
                    .is_none_or(|retry| retry.at <= now)
        };

        let mut requests = Vec::new();
        if loading.manifest.wanted && waiting(&loading, Piece::Manifest) {
            loading.manifest.wanted = false;
            requests.push(Request {
                piece: Piece::Manifest,
                object: FailedObject::Manifest,
                relative: "manifest.json".into(),
                process: Box::new(|bytes| Ok(Fetched::Manifest(bytes))),
            });
            free -= 1;
        }
        let revision = self.revision.read().unwrap();
        let failed = matches!(revision.state, WorldFileState::Failed(_));
        let Some(manifest) = revision.manifest.as_ref().filter(|_| !failed) else {
            return (requests, epoch);
        };

        let staged = self.staged.lock().unwrap();
        let mut asked = HashSet::new();
        let revisions = std::iter::once(&*revision).chain(staged.as_ref());
        for (piece, manifest) in revisions.flat_map(|revision| {
            let manifest = revision.manifest.as_ref();
            revision
                .up_front
                .iter()
                .map(move |&piece| (piece, manifest))
        }) {
            if free == 0 {
                break;
            }
            let Some(manifest) = manifest else {
                continue;
            };
            if !waiting(&loading, piece) || !asked.insert(piece) {
                continue;
            }
            requests.push(up_front_request(manifest, piece));
            free -= 1;
        }
        drop(staged);

        // Pulls come after the up-front pieces and before every region. Two
        // pulls of one object, or of parts of one section whose index isn't
        // in, share one fetch.
        let mut pulling = HashSet::new();
        for need in pulled {
            if free == 0 {
                break;
            }
            let (piece, section) = match need {
                Resolution::Index(id) => {
                    let entry = section_of(manifest, *id).unwrap();
                    (Piece::Index(SectionIndex::readable(entry)), *id)
                }
                Resolution::Part {
                    section, object, ..
                } => (Piece::Pulled(*object), *section),
                Resolution::Wait | Resolution::Fail(_) => continue,
            };
            if !waiting(&loading, piece) || !pulling.insert(piece) {
                continue;
            }
            let entry = section_of(manifest, section).unwrap();
            requests.push(match need {
                Resolution::Part { key, object, .. } => {
                    pulled_request(entry, key.clone(), *object)
                }
                _ => section_index_request(entry),
            });
            free -= 1;
        }

        // The images of adopted looks come after the pulls, and share the
        // fetch of a part index with them.
        for need in images {
            if free == 0 {
                break;
            }
            let (piece, request) = match need {
                ImageNeed::Index(id) => {
                    let entry = section_of(manifest, *id).unwrap();
                    (
                        Piece::Index(SectionIndex::readable(entry)),
                        section_index_request(entry),
                    )
                }
                ImageNeed::Image {
                    section,
                    name,
                    object,
                } => {
                    let entry = section_of(manifest, *section).unwrap();
                    (
                        Piece::Image(*object),
                        image_request(entry, name.clone(), *object),
                    )
                }
            };
            if !waiting(&loading, piece) || !pulling.insert(piece) {
                continue;
            }
            requests.push(request);
            free -= 1;
        }

        // Regions never take the last free slot while a delivered part waits
        // with none in flight, so parts keep arriving while the camera
        // flies and the wanted chunks fill every other slot.
        // A delivered part keeps the section ID of the revision it was
        // delivered from, which a newer revision may no longer list.
        let delivered: Vec<_> = delivered
            .iter()
            .filter_map(|&(id, key, object)| {
                let section = section_of(manifest, id)?;
                let payload = PayloadKind::of(section);
                waiting(&loading, Piece::Delivered(payload, object))
                    .then_some((section, key, object))
            })
            .take(free)
            .collect();
        let delivering = loading
            .in_flight
            .iter()
            .any(|fetch| matches!(fetch.piece, Piece::Delivered(..)));
        let kept = (!delivered.is_empty() && !delivering) as usize;

        // Regions wait for nothing more than the up-front pieces to be in
        // flight: a region can be read only once they are in, so none is
        // listed before. Regions of columns take their places among them.
        if free > kept {
            let resident = loading.resident;
            let columns_piece = |section: u64, object: ObjectRef| match resident {
                true => Piece::EncodedColumns(object),
                false => Piece::Columns(section, object),
            };
            let missing: Vec<Wanted> = regions
                .iter()
                .filter(
                    |wanted| match (wanted, &revision.voxels, &revision.columns) {
                        (Wanted::Region(_, part), Some(voxels), _) => {
                            !voxels.is_decoded(*part)
                                && waiting(&loading, Piece::Region(*part))
                        }
                        (Wanted::Columns(_, part), _, Some(columns)) => {
                            !columns.is_done(*part)
                                && waiting(
                                    &loading,
                                    columns_piece(columns.section, *part),
                                )
                        }
                        _ => false,
                    },
                )
                .take(free - kept)
                .copied()
                .collect();
            free -= missing.len();
            let mut source = Vec::new();
            let mut coarse = Vec::new();
            for wanted in missing {
                match wanted {
                    // A region above level 0 is a coarse copy, since the
                    // voxels store level 0 only.
                    Wanted::Region(key, part) if key.level == 0 => {
                        source.push((key, part))
                    }
                    Wanted::Region(key, part) => coarse.push((key, part)),
                    Wanted::Columns(key, part) => {
                        let columns = revision.columns.as_ref().unwrap();
                        requests.push(match resident {
                            true => columns.encoded_request(key, part),
                            false => columns.decoded_request(key, part),
                        });
                    }
                }
            }
            if let Some(materials) = revision.materials.as_ref() {
                for (section, missing) in [
                    (manifest.voxel_section(), source),
                    (coarse_section(manifest).map(|(section, _)| section), coarse),
                ] {
                    let (Some(section), false) = (section, missing.is_empty()) else {
                        continue;
                    };
                    let decoding = RegionDecoding::new(manifest, section, materials);
                    requests.extend(
                        missing
                            .into_iter()
                            .map(|(key, part)| decoding.request(section.id(), key, part)),
                    );
                }
            }
        }

        // A resident file stages the level-0 regions of a staged revision
        // that it can't carry over, after the regions of the current one.
        if loading.resident && free > kept {
            let staged = self.staged.lock().unwrap();
            let staging = staged.as_ref().and_then(|staged| {
                let manifest = staged.manifest.as_ref()?;
                let section = manifest.voxel_section()?;
                let regions = unstaged_regions(&revision, staged)?;
                let decoding =
                    RegionDecoding::new(manifest, section, staged.materials.as_ref()?);
                Some((staged.identity?, section.id(), regions, decoding))
            });
            if let Some((identity, section, regions, decoding)) = staging {
                let missing: Vec<_> = regions
                    .into_iter()
                    .filter(|(_, part)| waiting(&loading, Piece::StagedRegion(*part)))
                    .take(free - kept)
                    .collect();
                free -= missing.len();
                requests.extend(missing.into_iter().map(|(key, part)| {
                    decoding.staged_request(identity, section, key, part)
                }));
            }
            // Then the regions of columns of the staged revision, as stored.
            if let Some(staged) = staged.as_ref() {
                if let Some(columns) = &staged.columns {
                    let missing: Vec<_> = unstaged_columns(&revision, staged)
                        .into_iter()
                        .filter(|(_, part)| {
                            waiting(&loading, Piece::EncodedColumns(*part))
                        })
                        .take(free.saturating_sub(kept))
                        .collect();
                    free -= missing.len();
                    requests.extend(
                        missing
                            .into_iter()
                            .map(|(key, part)| columns.encoded_request(key, part)),
                    );
                }
            }
        }

        requests.extend(
            delivered
                .into_iter()
                .take(free)
                .map(|(section, key, object)| delivered_request(section, key, object)),
        );
        (requests, epoch)
    }
}

/// Builds the request of `piece`, an up-front piece of the revision of
/// `manifest`.
pub(super) fn up_front_request(manifest: &Manifest, piece: Piece) -> Request {
    let section = |id| section_of(manifest, id).unwrap();
    match piece {
        Piece::Materials(_) => materials_request(manifest.material_section().unwrap()),
        Piece::VoxelIndex(_) => index_request(
            piece,
            manifest.voxel_section().unwrap(),
            Fetched::VoxelIndex,
        ),
        Piece::MarkerIndex(SectionIndex { section: id, .. }) => {
            index_request(piece, section(id), move |index| {
                Fetched::MarkerIndex(id, index)
            })
        }
        Piece::UnkeyedMarkers(id, _) => unkeyed_markers_request(section(id)),
        Piece::FillHints(..) => {
            fill_hints_request(manifest, fill_hint_section(manifest).unwrap())
        }
        Piece::CoarseIndex(_) => index_request(
            piece,
            coarse_section(manifest).unwrap().0,
            Fetched::CoarseIndex,
        ),
        Piece::Index(SectionIndex { section: id, .. }) => {
            section_index_request(section(id))
        }
        Piece::UnkeyedPart(id, _) => unkeyed_part_request(section(id)),
        Piece::OwnedPart(id, _) => owned_part_request(section(id)),
        Piece::Manifest
        | Piece::Region(_)
        | Piece::StagedRegion(_)
        | Piece::Columns(..)
        | Piece::EncodedColumns(_)
        | Piece::Pulled(_)
        | Piece::Image(_)
        | Piece::Delivered(..) => {
            unreachable!("only the up-front pieces come after the manifest")
        }
    }
}

/// Builds a request for `object` at `relative`, which checks the object against
/// its hash and size, and decompresses it with `compression` before `decode`.
pub(super) fn object_request(
    piece: Piece,
    name: FailedObject,
    relative: String,
    object: ObjectRef,
    compression: Compression,
    limit: usize,
    decode: impl FnOnce(Vec<u8>) -> Result<Fetched, FormatError> + Send + 'static,
) -> Request {
    Request {
        piece,
        object: name,
        relative,
        process: Box::new(move |bytes| {
            object.verify(&bytes)?;
            decode(compression.decompress(bytes, limit)?)
        }),
    }
}

/// Builds the request of the material table of `section`, a section this reader
/// can use.
pub(super) fn materials_request(section: &SectionEntry) -> Request {
    let SectionContent::Unkeyed(part) = section.content() else {
        unreachable!("a usable material table has one part");
    };
    object_request(
        Piece::Materials(PartObject::of(section, *part)),
        FailedObject::Unkeyed(SectionObject::new(section.id(), part.hash)),
        part.part_path(),
        *part,
        compression_of(section),
        // A material table is small, and this bounds a corrupt one.
        1 << 26,
        |bytes| Ok(Fetched::Materials(materials::parse(&bytes))),
    )
}

/// Builds the request of the part index of `section`, a region-keyed section
/// this reader can use, whose result `wrap` gives as `piece`.
///
/// A part index whose bytes match their hash but are malformed isn't a
/// failed object: it refuses the file, or is reported, as its section says.
pub(super) fn index_request(
    piece: Piece,
    section: &SectionEntry,
    wrap: impl FnOnce(Result<RegionIndex, Vec<PartIndexProblem>>) -> Fetched + Send + 'static,
) -> Request {
    let SectionContent::Keyed { index, .. } = section.content() else {
        unreachable!("a usable region-keyed section has a part index");
    };
    let index = *index;
    Request {
        piece,
        object: FailedObject::Index(SectionObject::new(section.id(), index.hash)),
        relative: index.index_path(),
        process: Box::new(move |bytes| {
            index.verify(&bytes)?;
            Ok(wrap(RegionIndex::parse(&bytes)))
        }),
    }
}

/// Builds the request of the hint table of `section`, a fill-hints section this
/// reader can use.
///
/// A table that doesn't decode fails as an object, as a region does, since a
/// hint table has no part index to be malformed.
pub(super) fn fill_hints_request(manifest: &Manifest, section: &SectionEntry) -> Request {
    let SectionContent::Unkeyed(part) = section.content() else {
        unreachable!("usable fill hints have one part");
    };
    let chunks_per_side = manifest.region_edge() / CHUNK_SAMPLES;
    object_request(
        Piece::FillHints(PartObject::of(section, *part), manifest.region_edge()),
        FailedObject::Unkeyed(SectionObject::new(section.id(), part.hash)),
        part.part_path(),
        *part,
        compression_of(section),
        // A region takes a few bytes and one or two a chunk, so this bounds
        // a corrupt table well past any real one.
        1 << 28,
        move |bytes| {
            let table = HintTable::decode(&bytes, chunks_per_side)?;
            Ok(Fetched::FillHints(table))
        },
    )
}

/// Builds the request of the one part of `section`, an unkeyed markers section
/// this reader can use.
pub(super) fn unkeyed_markers_request(section: &SectionEntry) -> Request {
    let SectionContent::Unkeyed(part) = section.content() else {
        unreachable!("an unkeyed section has one part");
    };
    let id = section.id();
    object_request(
        Piece::UnkeyedMarkers(id, PartObject::of(section, *part)),
        FailedObject::Unkeyed(SectionObject::new(id, part.hash)),
        part.part_path(),
        *part,
        compression_of(section),
        MARKERS_LIMIT,
        move |bytes| Ok(Fetched::UnkeyedMarkers(id, markers::parse(&bytes)?)),
    )
}

/// Builds the request of the part index of `section`, read by the key type of
/// the section for the parts it lists: `region`, `columns` or `name`, the key
/// types a section whose parts this reader can read has.
///
/// Like [`index_request`], it gives a malformed index as a result, never as
/// a failed object.
pub(super) fn section_index_request(section: &SectionEntry) -> Request {
    let SectionContent::Keyed { index, keys, .. } = section.content() else {
        unreachable!("only a keyed section has a part index");
    };
    let parse: fn(&[u8]) -> Result<ParsedIndex, Vec<PartIndexProblem>> =
        match keys.as_str() {
            REGION_KEYS => |bytes| RegionIndex::parse(bytes).map(ParsedIndex::Region),
            COLUMNS_KEYS => |bytes| ColumnsIndex::parse(bytes).map(ParsedIndex::Columns),
            NAME_KEYS => |bytes| NameIndex::parse(bytes).map(ParsedIndex::Name),
            keys => unreachable!("a section of key type {keys:?} has no parts to read"),
        };
    let (index, id) = (*index, section.id());
    Request {
        piece: Piece::Index(SectionIndex::readable(section)),
        object: FailedObject::Index(SectionObject::new(id, index.hash)),
        relative: index.index_path(),
        process: Box::new(move |bytes| {
            index.verify(&bytes)?;
            Ok(Fetched::Index(id, parse(&bytes)))
        }),
    }
}
