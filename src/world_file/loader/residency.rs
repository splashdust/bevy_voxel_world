//! The regions a loaded file keeps
//!
//! This module picks the regions a loaded file keeps, by the streaming reach
//! of its worlds, or all of the level-0 regions of a resident file, and
//! decodes the regions that arrive.

use super::*;
use crate::world_file::format::part_index::ColumnsKey;

impl<I: Copy + PartialEq + Send + Sync + 'static> LoadedFile<I> {
    /// Drops the decoded regions and regions of columns that nothing keeps,
    /// and tells each fetch of one in flight whether anything still keeps
    /// it.
    ///
    /// A region is kept while a wanted key of any world reads it, or while
    /// the streaming reach of any world still reaches a key that reads it.
    /// A region of columns is kept in the same way, by the keys and the
    /// reaches passed on through the handles of the kind owners. A resident
    /// file keeps every listed level-0 region and every listed region of
    /// columns too. Returns what the wanted keys read, each once, followed
    /// in a resident file by every other listed level-0 region and region of
    /// columns.
    ///
    /// The wanted lists are taken in turn: the first key of each list, then
    /// the second key of each, and so on, where each generator has the list
    /// of its world and the list its handle passed on. So one world with a
    /// long list never holds back the chunks another world wants most, and
    /// the terrain's keys never hold back the file's.
    ///
    /// The first wanted key that has to read regions of a level finer than
    /// its own, because the coarse copies are stale, missing or lack its
    /// level, logs a warning, once per loaded file.
    ///
    /// The cost grows with the wanted keys of every world, and with the
    /// decoded regions times the worlds, times the levels that read each
    /// region. A resident file adds the listed level-0 regions and regions
    /// of columns.
    pub(super) fn keep_regions(&self) -> Vec<Wanted> {
        let mut loading = self.loading.lock().unwrap();
        loading.demands.retain(|demand| demand.strong_count() > 0);
        let demands: Vec<_> = loading.demands.iter().filter_map(Weak::upgrade).collect();
        let demands: Vec<_> = demands
            .iter()
            .map(|demand| demand.lock().unwrap())
            .collect();
        let mut revision = self.revision.write().unwrap();
        let revision = &mut *revision;
        let (mut voxels, mut columns) =
            (revision.voxels.as_mut(), revision.columns.as_mut());
        // The first wanted key that reads a finer level than its own, which
        // the warning names when the coarse copies lack its level.
        let mut reads_finer: Option<u8> = None;
        let mut wanted = HashSet::new();
        let mut wanted_columns = HashSet::new();
        let mut regions = Vec::new();
        let lists: Vec<(bool, &[ChunkKey])> = demands
            .iter()
            .flat_map(|demand| {
                [
                    (false, demand.wanted.as_slice()),
                    (true, demand.columns_wanted.as_slice()),
                ]
            })
            .collect();
        let longest = lists.iter().map(|(_, list)| list.len()).max().unwrap_or(0);
        for turn in 0..longest {
            for &(of_columns, list) in &lists {
                let Some(&key) = list.get(turn) else {
                    continue;
                };
                match (of_columns, &voxels, &columns) {
                    (false, Some(voxels), _) => {
                        let read = voxels.regions_read_by(key);
                        if reads_finer.is_none()
                            && voxels.reads_finer(key)
                            && !read.is_empty()
                        {
                            reads_finer = Some(key.lod_level);
                        }
                        for (region, part) in read {
                            if wanted.insert(part) {
                                regions.push(Wanted::Region(region, part));
                            }
                        }
                    }
                    (true, _, Some(columns)) => {
                        for (key, part) in columns.read_by(key) {
                            if wanted_columns.insert(part) {
                                regions.push(Wanted::Columns(key, part));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        // A resident file fetches every listed level-0 region after the
        // regions the wanted keys read, and keeps them all, and then every
        // listed region of columns.
        if loading.resident {
            if let Some(voxels) = &voxels {
                for (region, part) in level_0_regions(voxels.index()) {
                    if wanted.insert(part) {
                        regions.push(Wanted::Region(region, part));
                    }
                }
            }
            if let Some(columns) = &columns {
                for key in &columns.order {
                    let part = columns.index[key];
                    if wanted_columns.insert(part) {
                        regions.push(Wanted::Columns(*key, part));
                    }
                }
            }
        }

        if let Some(columns) = &mut columns {
            let reaches: Vec<&StreamingReach> = demands
                .iter()
                .filter_map(|demand| demand.columns_reach.as_ref())
                .collect();
            let keeps = |columns: &ColumnsState, object: ObjectRef| {
                wanted_columns.contains(&object)
                    || columns.keys.get(&object).is_some_and(|keys| {
                        keys.iter().any(|key| {
                            reaches.iter().any(|reach| columns.reached(*key, reach))
                        })
                    })
            };
            for fetch in &loading.in_flight {
                if let Piece::Columns(_, object) = fetch.piece {
                    fetch
                        .needed
                        .store(keeps(columns, object), Ordering::Relaxed);
                }
            }
            let dropped: Vec<ObjectRef> = columns
                .decoded
                .keys()
                .copied()
                .filter(|&object| !keeps(columns, object))
                .collect();
            for object in dropped {
                columns.decoded.remove(&object);
            }
        }

        let Some(voxels) = &mut voxels else {
            return regions;
        };
        let reaches: Vec<&StreamingReach> = demands
            .iter()
            .filter_map(|demand| demand.reach.as_ref())
            .collect();
        let keeps = |voxels: &VoxelAnswers<I>, object: ObjectRef| {
            wanted.contains(&object)
                || voxels.keys_of(object).iter().any(|&region| {
                    reaches.iter().any(|reach| voxels.reached(region, reach))
                })
        };
        for fetch in &loading.in_flight {
            if let Piece::Region(object) = fetch.piece {
                fetch.needed.store(keeps(voxels, object), Ordering::Relaxed);
            }
        }
        let dropped: Vec<ObjectRef> = voxels
            .decoded()
            .filter(|&object| !keeps(voxels, object))
            .collect();
        for object in dropped {
            voxels.drop_region(object);
        }
        let missing_copies = reads_finer.and_then(|level| match revision.coarse {
            CoarseState::Without(missing) => Some(missing),
            CoarseState::Read(_) => Some(MissingCopies::LacksLevel(level)),
            CoarseState::Fetching => None,
        });
        if let (Some(missing), false) = (missing_copies, loading.coarse_warned) {
            loading.coarse_warned = true;
            warn!(
                "world file {}: {missing}, so far chunks read finer levels of its voxels \
                 and take many more fetches. Ship fresh bvw:coarse-voxels at the levels far chunks read \
                 to load distant terrain in a few fetches",
                self.path
            );
        }
        regions
    }
}

/// A region the wanted keys read, or that a resident file keeps.
#[derive(Clone, Copy)]
pub(super) enum Wanted {
    /// A region of the voxels, at level 0 or in the coarse copies.
    Region(RegionKey, ObjectRef),
    /// A region of columns of the section the kind owners take.
    Columns(ColumnsKey, ObjectRef),
}

/// Returns the level-0 regions `index` lists, in its order.
pub(super) fn level_0_regions(
    index: &RegionIndex,
) -> impl Iterator<Item = (RegionKey, ObjectRef)> + '_ {
    index.parts().filter(|(key, _)| key.level == 0)
}

/// Returns whether the revision `revision` of a resident file holds everything
/// a resident file waits for before it is ready: every listed level-0 region
/// decoded, and every region part of a delivered section delivered. A region or
/// a part that failed for good counts, since it is reported and never fetched
/// again.
pub(super) fn is_resident<I: Copy + Send + Sync + 'static>(
    loading: &Loading,
    revision: &Revision<I>,
) -> bool {
    let Some(voxels) = &revision.voxels else {
        return false;
    };
    let regions = level_0_regions(voxels.index()).all(|(_, part)| {
        voxels.is_decoded(part) || loading.failed.contains(&Piece::Region(part))
    });
    let columns = revision.columns.as_ref().is_none_or(|columns| {
        columns
            .order
            .iter()
            .all(|key| columns.is_done(columns.index[key]))
    });
    regions
        && columns
        && loading.delivery.is_complete(|(payload, object)| {
            loading.failed.contains(&Piece::Delivered(payload, object))
        })
}

/// Returns the regions of columns of `staged`, a revision staged beside
/// `current`, that a resident file has still to fetch before it swaps, each
/// once: those neither in nor failed in `staged`, nor in `current` as
/// stored, since the swap carries those over.
pub(super) fn unstaged_columns<I>(
    current: &Revision<I>,
    staged: &Revision<I>,
) -> Vec<(ColumnsKey, ObjectRef)> {
    let Some(columns) = &staged.columns else {
        return Vec::new();
    };
    let carried = |object: ObjectRef| {
        current
            .columns
            .as_ref()
            .is_some_and(|current| current.encoded.contains_key(&object))
    };
    columns
        .missing()
        .into_iter()
        .filter(|(_, part)| !carried(*part))
        .collect()
}

/// Returns the level-0 regions of `staged`, a revision staged beside `current`,
/// that a resident file has still to decode before it swaps, each once, or
/// `None` while `staged` has no bound table or part index yet.
///
/// A region is decoded already when `staged` decoded it, or when `current`
/// holds it decoded and decodes it alike, since the swap carries it over.
/// The cost grows with the listed regions of `staged`.
pub(super) fn unstaged_regions<I: Copy + Send + Sync + 'static>(
    current: &Revision<I>,
    staged: &Revision<I>,
) -> Option<Vec<(RegionKey, ObjectRef)>> {
    let (manifest, materials, index) = (
        staged.manifest.as_ref()?,
        staged.materials.as_ref()?,
        staged.voxel_index.as_ref()?,
    );
    let carried = match (&current.manifest, &current.materials, &current.voxels) {
        (Some(old_manifest), Some(old_materials), Some(voxels))
            if reload::decodes_alike(
                (old_manifest, old_materials),
                (manifest, materials),
            ) =>
        {
            Some(voxels)
        }
        _ => None,
    };
    let mut seen = HashSet::new();
    Some(
        level_0_regions(index)
            .filter(|(_, part)| {
                seen.insert(*part)
                    && !staged.staged_regions.contains_key(part)
                    && !carried.is_some_and(|voxels| voxels.is_decoded(*part))
            })
            .collect(),
    )
}

/// What a region fetch needs to decode its part.
pub(super) struct RegionDecoding {
    pub(super) chunks_per_side: u32,
    pub(super) compression: Compression,
    /// The material IDs of the bound table. A part naming any other fails to
    /// decode.
    pub(super) known: Arc<HashSet<u32>>,
    /// The longest a part can be once decompressed.
    pub(super) limit: usize,
}

impl RegionDecoding {
    pub(super) fn new<I: Copy>(
        manifest: &Manifest,
        section: &SectionEntry,
        materials: &BoundMaterials<I>,
    ) -> Self {
        let chunks_per_side = manifest.region_edge() / CHUNK_SAMPLES;
        Self {
            chunks_per_side,
            compression: compression_of(section),
            known: Arc::new(materials.by_id().into_keys().collect()),
            limit: paletted::longest_region_part(manifest.region_edge()),
        }
    }

    /// Builds the request of the part `part` of section `section`, at region
    /// `key`.
    pub(super) fn request(
        &self,
        section: u64,
        key: RegionKey,
        part: ObjectRef,
    ) -> Request {
        self.request_as(Piece::Region(part), section, key, part, move |region| {
            Fetched::Region(part, region)
        })
    }

    /// Builds the request of the part `part` of section `section`, at region
    /// `key`, for the staged revision of identity `identity`.
    pub(super) fn staged_request(
        &self,
        identity: WorldFileIdentity,
        section: u64,
        key: RegionKey,
        part: ObjectRef,
    ) -> Request {
        let piece = Piece::StagedRegion(part);
        self.request_as(piece, section, key, part, move |region| {
            Fetched::StagedRegion(identity, part, region)
        })
    }

    /// Builds the request of the part `part` as `piece`, whose decoded region
    /// `fetched` wraps.
    pub(super) fn request_as(
        &self,
        piece: Piece,
        section: u64,
        key: RegionKey,
        part: ObjectRef,
        fetched: impl FnOnce(Arc<PalettedRegion>) -> Fetched + Send + 'static,
    ) -> Request {
        let known = self.known.clone();
        let chunks_per_side = self.chunks_per_side;
        object_request(
            piece,
            FailedObject::Region {
                section,
                key,
                hash: part.hash,
            },
            part.part_path(),
            part,
            self.compression,
            self.limit,
            move |bytes| {
                let region = PalettedRegion::decode(bytes, chunks_per_side, |id| {
                    known.contains(&id)
                })?;
                Ok(fetched(Arc::new(region)))
            },
        )
    }
}
