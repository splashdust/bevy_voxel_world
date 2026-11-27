//! Enclosure
//!
//! This module works out which voxels of a sub-grid have direct sky under
//! [`SubGridSky::Enclosed`], and keeps the line records it reads current. It
//! is compiled only with the `sub_grids` feature.
//!
//! An open voxel of a sub-grid has direct sky when any of the six lines along
//! the axes of the sub-grid from it leaves the sub-grid without meeting an
//! opaque voxel. Lines run along the axes of the sub-grid, so which way up
//! it is changes nothing. The solve of a sub-grid chunk gives those voxels of
//! its box direct sky, and spreads sky from them as a world solve spreads
//! direct sky, with no sky fill.
//!
//! A line passes translucent voxels, and the light filters on it drop the
//! direct sky it gives, by the sum of their drops. Direct sky that filters
//! drop joins the light of the solve at the round of its drop, as direct sky
//! through filters of the world does. Each voxel takes the best of its six
//! lines, so a voxel in line with a side window has direct sky through it
//! even below an opaque roof.
//!
//! The drops of a line are summed colour component by colour component, and
//! each component takes the best of the six lines on its own. Where every
//! voxel gets the same drop in each component, direct sky has no colour and
//! drops by the smallest. Otherwise a voxel takes direct sky through a filter
//! with a colour, and the solve runs once for each component, as sky light of
//! the world does near such a filter.
//!
//! Lines reach past the box of a solve, so a solve reads the voxels of its
//! box, where a chunk position the sub-grid has no chunk at is air, and then
//! the [line record](super::line_record) of the sub-grid for the chunks
//! further along each row. Each sub-grid has one record in the
//! [world view](crate::light::view), which solves read a snapshot of. The
//! commit keeps it current from the voxel edits of the sub-grid. It relights
//! the chunks whose solve box holds a voxel whose line test the edit flipped
//! or whose line drop it changed. A change of the light filters of the world
//! rebuilds the records from the edits. Under [`SubGridSky::World`] there are
//! no records, and every voxel of a sub-grid that isn't opaque has direct sky.
//!
//! A record lasts as long as its sub-grid: it goes when the sub-grid ends,
//! and a later sub-grid given the same id starts with none.

use std::sync::Arc;

use bevy::platform::collections::{HashMap, HashSet};
use bevy::prelude::*;

use super::line_record::{Axis, ChunkLines, Flip, LineRecord, LineVoxel, PastLines};
use crate::chunk::{chunk_containing, CHUNK_SIZE_I, CHUNK_SIZE_U};
use crate::configuration::VoxelWorldConfig;
use crate::grid::{GridId, GridKey};
use crate::light::color::EmissionTable;
use crate::light::config::SubGridSky;
use crate::light::filter::{rounds, FilterTable};
use crate::light::inputs::LightInputs;
use crate::light::kernel::Plane;
use crate::light::solver::{ChunkLight, DirectCells, DirectSky, Neighbourhood};
use crate::light::view::{LightView, ViewMaps};
use crate::light::LightSettings;
use crate::sub_grid::SubGrids;
use crate::voxel::WorldVoxel;
use crate::voxel_edits::{ChangeSet, CommittedEdits, VoxelEdits};

const CHUNK: usize = CHUNK_SIZE_U as usize;

/// The voxels along one axis of the 3×3×3 chunks around a chunk.
const SIDE: usize = 3 * CHUNK;

/// A sub-grid's line record in the world view, with the sub-grid entity it
/// belongs to.
pub(crate) struct GridLines {
    pub owner: Entity,
    pub record: Arc<LineRecord>,
}

/// The neighbour index of the chunk at offset (`x`, `y`, `z`), each from 0 to
/// 2, in the 3×3×3 around a chunk.
fn index(x: usize, y: usize, z: usize) -> usize {
    x + y * 3 + z * 9
}

/// The voxels of a solve box with direct sky that light filters delay, a box
/// of cells for each number of rounds of the delay, fewest rounds first.
pub(crate) type JoiningCells = Vec<(u32, Box<DirectCells>)>;

/// The direct sky of the open voxels of the 3×3×3 chunks around the sub-grid
/// chunk at `position`, for sky light of `reach`. `own` is the inputs of the
/// chunk, and `record` the line record of its grid.
///
/// Returns the voxels with direct sky at full strength, a plane per chunk
/// position of `neighbours`, and the voxels whose direct sky light filters
/// delay, by the rounds of the delay. It returns them once as
/// [`DirectSky::Cells`] where no voxel takes direct sky through a filter
/// with a colour, and once per colour component as
/// [`DirectSky::Components`] otherwise.
///
/// A line passes translucent voxels and stops at an opaque one. The drop of a
/// line is the sum of the drops of the filters on it, the voxel itself
/// included, for each colour component. For each component the best of the
/// six lines of a voxel wins. Without a colour, the voxel drops by the
/// smallest of its three best drops. The drop turns into rounds once, as a
/// world column does: see [`rounds`]. A voxel whose drop takes more rounds
/// than `reach` gets no direct sky.
///
/// A position of `neighbours` that holds nothing reads as air, as the solve
/// of the sub-grid reads it. The voxels of the 3×3×3 come from `neighbours`,
/// and the chunks past them along each row from `record`.
///
/// Its cost grows with the voxels of the 3×3×3 and with the extent of the
/// sub-grid in chunks. A row holding a light filter, in the box or past it,
/// is read a voxel at a time, so near filters the cost also grows with the
/// voxels of those rows.
pub(crate) fn direct_cells(
    neighbours: &Neighbourhood,
    own: &LightInputs,
    position: IVec3,
    record: &LineRecord,
    reach: u32,
) -> DirectSky {
    let centre = index(1, 1, 1);
    let inputs_at = |at: usize| -> Option<&LightInputs> {
        if at == centre {
            return Some(own);
        }
        neighbours[at].as_deref()
    };
    let opaque = |at: usize, x: usize, y: usize| -> u32 {
        inputs_at(at).map_or(0, |inputs| inputs.opaque().column(x, y))
    };
    let any_filters = (0..27)
        .any(|at| inputs_at(at).is_some_and(|inputs| inputs.filters.is_some()))
        || record.has_filters();
    // The voxels of each chunk position that hold a light filter.
    let filter_voxels: [Option<Box<Plane>>; 27] = std::array::from_fn(|at| {
        let filters = inputs_at(at)?.filters.as_ref()?;
        let mut plane: Box<Plane> = Box::new([0; CHUNK * CHUNK]);
        for (column, voxels) in plane.iter_mut().enumerate() {
            let (x, y) = (column % CHUNK, column / CHUNK);
            *voxels = filters.solid().column(x, y) & !opaque(at, x, y);
        }
        Some(plane)
    });
    let filtered = |at: usize, x: usize, y: usize| -> u32 {
        filter_voxels[at]
            .as_ref()
            .map_or(0, |plane| plane[x + y * CHUNK])
    };
    let reader = Reader {
        inputs: &inputs_at,
        filter_voxels: &filter_voxels,
    };
    let mut found = Found {
        planes: std::array::from_fn(|_| Box::new([0; CHUNK * CHUNK])),
        dropped: HashMap::new(),
    };
    let chunk_at = |offset: usize, along: i32| along + offset as i32 - 1;

    // Along z, each column of a chunk is one word, bit z for its voxel z.
    for oy in 0..3 {
        for ox in 0..3 {
            let across = IVec2::new(chunk_at(ox, position.x), chunk_at(oy, position.y));
            let past_up = record.lines_past(Axis::Z, across, position.z + 1, true);
            let past_down = record.lines_past(Axis::Z, across, position.z - 1, false);
            for y in 0..CHUNK {
                for x in 0..CHUNK {
                    // The lines across z of the record are at (x, y): bit y
                    // of word x.
                    let column = x + y * CHUNK;
                    let row_filtered = any_filters
                        && ((past_up.filtered[x] | past_down.filtered[x]) >> y & 1 != 0
                            || (0..3).any(|oz| filtered(index(ox, oy, oz), x, y) != 0));
                    if row_filtered {
                        let place = |along: usize| {
                            let oz = along / CHUNK;
                            (index(ox, oy, oz), column, (along % CHUNK) as u32)
                        };
                        let line = (x, y);
                        found.sweep(&reader, (0..SIDE).rev(), place, &past_up, line);
                        found.sweep(&reader, 0..SIDE, place, &past_down, line);
                        continue;
                    }
                    let words: [u32; 3] =
                        std::array::from_fn(|oz| opaque(index(ox, oy, oz), x, y));
                    let blocked_up = past_up.blocked[x] >> y & 1 != 0;
                    let blocked_down = past_down.blocked[x] >> y & 1 != 0;
                    for oz in 0..3 {
                        let mut open = 0;
                        if !blocked_up && words[oz + 1..].iter().all(|word| *word == 0) {
                            open |= above_last(words[oz]);
                        }
                        if !blocked_down && words[..oz].iter().all(|word| *word == 0) {
                            open |= below_first(words[oz]);
                        }
                        found.planes[index(ox, oy, oz)][column] |= open;
                    }
                }
            }
        }
    }

    // Along x and y, a row is swept a voxel at a time, carrying which of the
    // 32 voxels of a column along z have met an opaque voxel. The lines of
    // the record across x are at (y, z), and across y at (x, z): in both,
    // word u holds bit z. The rows holding a filter are left out of that
    // sweep, and swept one by one.
    for oz in 0..3 {
        for oy in 0..3 {
            let across = IVec2::new(chunk_at(oy, position.y), chunk_at(oz, position.z));
            let past_up = record.lines_past(Axis::X, across, position.x + 1, true);
            let past_down = record.lines_past(Axis::X, across, position.x - 1, false);
            for y in 0..CHUNK {
                let at = |along: usize| (index(along / CHUNK, oy, oz), along % CHUNK);
                let column = |along: usize| {
                    let (chunk, x) = at(along);
                    (chunk, x + y * CHUNK, opaque(chunk, x, y))
                };
                let one_by_one = if any_filters {
                    (0..SIDE).fold(
                        past_up.filtered[y] | past_down.filtered[y],
                        |held, t| {
                            let (chunk, x) = at(t);
                            held | filtered(chunk, x, y)
                        },
                    )
                } else {
                    0
                };
                let planes = &mut found.planes;
                sweep(
                    planes,
                    past_up.blocked[y],
                    one_by_one,
                    (0..SIDE).rev(),
                    column,
                );
                sweep(planes, past_down.blocked[y], one_by_one, 0..SIDE, column);
                let mut left = one_by_one;
                while left != 0 {
                    let z = left.trailing_zeros();
                    left &= left - 1;
                    let place = |along: usize| {
                        let (chunk, x) = at(along);
                        (chunk, x + y * CHUNK, z)
                    };
                    let line = (y, z as usize);
                    found.sweep(&reader, (0..SIDE).rev(), place, &past_up, line);
                    found.sweep(&reader, 0..SIDE, place, &past_down, line);
                }
            }
        }
        for ox in 0..3 {
            let across = IVec2::new(chunk_at(ox, position.x), chunk_at(oz, position.z));
            let past_up = record.lines_past(Axis::Y, across, position.y + 1, true);
            let past_down = record.lines_past(Axis::Y, across, position.y - 1, false);
            for x in 0..CHUNK {
                let at = |along: usize| (index(ox, along / CHUNK, oz), along % CHUNK);
                let column = |along: usize| {
                    let (chunk, y) = at(along);
                    (chunk, x + y * CHUNK, opaque(chunk, x, y))
                };
                let one_by_one = if any_filters {
                    (0..SIDE).fold(
                        past_up.filtered[x] | past_down.filtered[x],
                        |held, t| {
                            let (chunk, y) = at(t);
                            held | filtered(chunk, x, y)
                        },
                    )
                } else {
                    0
                };
                let planes = &mut found.planes;
                sweep(
                    planes,
                    past_up.blocked[x],
                    one_by_one,
                    (0..SIDE).rev(),
                    column,
                );
                sweep(planes, past_down.blocked[x], one_by_one, 0..SIDE, column);
                let mut left = one_by_one;
                while left != 0 {
                    let z = left.trailing_zeros();
                    left &= left - 1;
                    let place = |along: usize| {
                        let (chunk, y) = at(along);
                        (chunk, x + y * CHUNK, z)
                    };
                    let line = (x, z as usize);
                    found.sweep(&reader, (0..SIDE).rev(), place, &past_up, line);
                    found.sweep(&reader, 0..SIDE, place, &past_down, line);
                }
            }
        }
    }

    let Found {
        mut planes,
        dropped,
    } = found;
    for (at, plane) in planes.iter_mut().enumerate() {
        for (column, direct) in plane.iter_mut().enumerate() {
            *direct &= !opaque(at, column % CHUNK, column / CHUNK);
        }
    }
    let dropped: Vec<((usize, usize, u32), [f32; 3])> = dropped
        .into_iter()
        .filter(|((at, column, z), _)| planes[*at][*column] >> z & 1 == 0)
        .collect();
    // A voxel takes sky from a coloured line where its best drops differ by
    // component, and some component reaches it.
    let colored = dropped.iter().any(|(_, drops)| {
        drops.iter().any(|drop| *drop != drops[0])
            && drops.iter().any(|drop| rounds(*drop, reach) <= reach)
    });
    if !colored {
        let drops = dropped.iter().map(|(place, drops)| {
            (*place, drops.iter().copied().fold(f32::INFINITY, f32::min))
        });
        let (cells, later) = joining(&planes, drops, reach);
        return DirectSky::Cells(cells, later);
    }
    let components = [0, 1, 2].map(|component| {
        joining(
            &planes,
            dropped
                .iter()
                .map(|(place, drops)| (*place, drops[component])),
            reach,
        )
    });
    DirectSky::Components(Box::new(components))
}

/// Returns the direct sky of a solve box whose voxels at full strength
/// `planes` holds, and whose other direct voxels `drops` gives with their
/// drops, by chunk position, column and z: the cells at full strength, and
/// the cells that join later, by the rounds of their drop, fewest first. A
/// voxel whose drop takes more rounds than `reach` gets no direct sky.
fn joining(
    planes: &[Box<Plane>; 27],
    drops: impl Iterator<Item = ((usize, usize, u32), f32)>,
    reach: u32,
) -> (Box<DirectCells>, JoiningCells) {
    let mut planes = planes.clone();
    let mut later: JoiningCells = Vec::new();
    for ((at, column, z), drop) in drops {
        let bit = 1 << z;
        let rounds = rounds(drop, reach);
        if !drop.is_finite() || rounds > reach {
            continue;
        }
        if rounds == 0 {
            planes[at][column] |= bit;
            continue;
        }
        let index = match later.iter().position(|(held, _)| *held == rounds) {
            Some(index) => index,
            None => {
                later.push((rounds, Box::new(std::array::from_fn(|_| None))));
                later.len() - 1
            }
        };
        let plane =
            later[index].1[at].get_or_insert_with(|| Box::new([0; CHUNK * CHUNK]));
        plane[column] |= bit;
    }
    later.sort_by_key(|(rounds, _)| *rounds);
    let mut cells: Box<DirectCells> = Box::new(std::array::from_fn(|_| None));
    for (at, plane) in planes.into_iter().enumerate() {
        if plane.iter().any(|column| *column != 0) {
            cells[at] = Some(plane);
        }
    }
    (cells, later)
}

/// Reads how light passes each voxel of the 3×3×3 chunks around a sub-grid
/// chunk, for the rows [`Found::sweep`] reads a voxel at a time.
struct Reader<'a, F> {
    /// The inputs of each chunk position, or `None` where it holds nothing.
    inputs: &'a F,
    /// The voxels of each chunk position that hold a light filter.
    filter_voxels: &'a [Option<Box<Plane>>; 27],
}

impl<'a, F: Fn(usize) -> Option<&'a LightInputs>> Reader<'a, F> {
    /// How light passes the voxel at bit `z` of the column `column` of the
    /// chunk position `at`.
    fn passes(&self, at: usize, column: usize, z: u32) -> LineVoxel {
        let Some(inputs) = (self.inputs)(at) else {
            return LineVoxel::Open;
        };
        let (x, y) = (column % CHUNK, column / CHUNK);
        if inputs.opaque().column(x, y) >> z & 1 != 0 {
            return LineVoxel::Opaque;
        }
        let held = self.filter_voxels[at]
            .as_ref()
            .is_some_and(|plane| plane[column] >> z & 1 != 0);
        if !held {
            return LineVoxel::Open;
        }
        inputs
            .filters
            .as_ref()
            .and_then(|filters| {
                filters
                    .filters()
                    .iter()
                    .find(|(_, voxels)| voxels.holds(x, y, z as usize))
            })
            .map_or(LineVoxel::Open, |(filter, _)| {
                LineVoxel::Filtered(filter.drops())
            })
    }
}

/// The direct sky [`direct_cells`] finds: the voxels at full strength, a
/// plane per chunk position, and for every other voxel with a line through
/// light filters, the best drop of each colour component, by chunk position,
/// column and z.
struct Found {
    planes: [Box<Plane>; 27],
    dropped: HashMap<(usize, usize, u32), [f32; 3]>,
}

impl Found {
    /// Sweeps one row that holds a light filter, in the order `along` gives,
    /// which runs back from the end of the box the line leaves through.
    /// Each voxel takes the line from it to that end and past it, which
    /// `past` holds at `line` for the chunks past the box. `place` gives the
    /// chunk position, the column and the z of a place along the row.
    fn sweep<'a, F: Fn(usize) -> Option<&'a LightInputs>>(
        &mut self,
        reader: &Reader<'a, F>,
        along: impl Iterator<Item = usize>,
        place: impl Fn(usize) -> (usize, usize, u32),
        past: &PastLines,
        line: (usize, usize),
    ) {
        let (u, v) = line;
        if past.blocked[u] >> v & 1 != 0 {
            return;
        }
        let mut sums = past.drops_at(u, v);
        for t in along {
            let (at, column, z) = place(t);
            match reader.passes(at, column, z) {
                LineVoxel::Opaque => return,
                LineVoxel::Filtered(drops) => {
                    for (sum, drop) in sums.iter_mut().zip(drops) {
                        *sum += drop;
                    }
                }
                LineVoxel::Open => {}
            }
            if sums == [0.0; 3] {
                self.planes[at][column] |= 1 << z;
                continue;
            }
            let best = self
                .dropped
                .entry((at, column, z))
                .or_insert([f32::INFINITY; 3]);
            for (best, sum) in best.iter_mut().zip(sums) {
                *best = best.min(sum);
            }
        }
    }
}

/// Sweeps one row of columns, in the order `along` gives, marking the voxels
/// of each column whose line onward from them, back toward where the sweep
/// started, meets no opaque voxel. `blocked` holds the voxels whose line
/// meets an opaque voxel past the start of the row, and `left_out` the
/// voxels of the rows swept one by one instead. `column` gives, for a place
/// along the row, the neighbour index of its chunk, the index of the column
/// in its plane and its opaque voxels.
fn sweep(
    planes: &mut [Box<Plane>; 27],
    blocked: u32,
    left_out: u32,
    along: impl Iterator<Item = usize>,
    column: impl Fn(usize) -> (usize, usize, u32),
) {
    let mut blocked = blocked | left_out;
    for place in along {
        let (chunk, at, opaque) = column(place);
        planes[chunk][at] |= !blocked;
        blocked |= opaque;
    }
}

/// The bits of a word above its highest set bit, or every bit of an empty
/// word.
fn above_last(word: u32) -> u32 {
    match word {
        0 => !0,
        _ => (!0u32).checked_shl(32 - word.leading_zeros()).unwrap_or(0),
    }
}

/// The bits of a word below its lowest set bit, or every bit of an empty
/// word.
fn below_first(word: u32) -> u32 {
    match word {
        0 => !0,
        _ => (1u32 << word.trailing_zeros()) - 1,
    }
}

/// The sub-grids' entities by grid, for those alive.
fn owners<C: VoxelWorldConfig>(sub_grids: &SubGrids<C>) -> HashMap<GridId, Entity> {
    sub_grids
        .live_grids()
        .into_iter()
        .map(|(entity, grid, _)| (grid, entity))
        .collect()
}

/// Drops the line record of each sub-grid that has ended. Its cost grows with
/// the live sub-grids, and it does nothing while no record is kept.
pub(crate) fn forget_ended<C: VoxelWorldConfig>(
    view: &LightView,
    sub_grids: &SubGrids<C>,
) {
    if view.read().lines.as_ref().is_none_or(HashMap::is_empty) {
        return;
    }
    let owners = owners(sub_grids);
    let mut view = view.write();
    if let Some(lines) = view.lines.as_mut() {
        lines.retain(|grid, lines| owners.get(grid) == Some(&lines.owner));
    }
}

/// Takes the sub-grid change sets `sets` of a commit into the line records
/// of `view`, before the inputs of the commit replace those in `view`.
/// Returns, by grid, the voxels whose line tests flipped or whose line drops
/// changed. `filters` gives the light filter of each translucent material.
/// Does nothing under [`SubGridSky::World`].
///
/// A sub-grid with no record yet gets one from its edits, with no flips: its
/// chunks are all new, and solve anyway. Its cost grows with the edited
/// voxels times the extent of the sub-grid in chunks, and with the voxels of
/// each edited chunk.
pub(crate) fn follow_edits<'a, C: VoxelWorldConfig>(
    view: &mut ViewMaps,
    sets: impl Iterator<Item = &'a ChangeSet<C::MaterialIndex>>,
    edits: &VoxelEdits<C, C::MaterialIndex>,
    sub_grids: &SubGrids<C>,
    filters: &FilterTable<C::MaterialIndex>,
) -> Vec<(GridId, Flip)> {
    if view.lines.is_none() {
        return Vec::new();
    }
    let mut by_grid: HashMap<GridId, Vec<&ChangeSet<C::MaterialIndex>>> = HashMap::new();
    for set in sets {
        by_grid.entry(set.grid).or_default().push(set);
    }
    if by_grid.is_empty() {
        return Vec::new();
    }
    let owners = owners(sub_grids);
    let committed = edits.committed();
    let mut flips = Vec::new();
    for (grid, sets) in by_grid {
        let Some(owner) = owners.get(&grid).copied() else {
            continue;
        };
        let chunks: HashSet<IVec3> = sets.iter().map(|set| set.chunk).collect();
        let kept = view
            .lines
            .as_ref()
            .and_then(|lines| lines.get(&grid))
            .is_some_and(|lines| lines.owner == owner);
        if kept {
            // How light passed each edited voxel before the commit, as the
            // inputs before it say. Without inputs, a removed edit was a
            // solid, since the edits of a sub-grid are its solids, and is
            // taken as opaque.
            let changes: Vec<(IVec3, LineVoxel)> = sets
                .iter()
                .flat_map(|set| set.voxels.iter())
                .map(|(p, voxel)| {
                    let key = GridKey::level_0(grid, chunk_containing(*p));
                    let was = match view.chunks.get(&key) {
                        Some(chunk) => {
                            let local = (*p - key.position() * CHUNK_SIZE_I).as_uvec3();
                            passes_in(&chunk.light.inputs, local)
                        }
                        None if voxel.is_none() => LineVoxel::Opaque,
                        None => LineVoxel::Open,
                    };
                    (*p, was)
                })
                .collect();
            let lines = view.lines.as_mut().unwrap().get_mut(&grid).unwrap();
            let record = Arc::make_mut(&mut lines.record);
            let passes = |p: IVec3| match committed.get_in(grid, p) {
                Some(voxel) => line_voxel(&voxel, filters),
                None => LineVoxel::Open,
            };
            flips.extend(
                record
                    .edit(changes, passes)
                    .into_iter()
                    .map(|flip| (grid, flip)),
            );
            // The lines of the edited chunks, read from the edits, whatever
            // the inputs before said.
            for chunk in chunks {
                record.insert(
                    chunk,
                    chunk_lines(&committed, GridKey::level_0(grid, chunk), filters),
                );
            }
        } else {
            let mut record = LineRecord::default();
            for chunk in chunks {
                record.insert(
                    chunk,
                    chunk_lines(&committed, GridKey::level_0(grid, chunk), filters),
                );
            }
            view.lines.as_mut().unwrap().insert(
                grid,
                GridLines {
                    owner,
                    record: Arc::new(record),
                },
            );
        }
    }
    flips
}

/// How light passes the voxel at chunk-local `local` of a chunk with
/// `inputs`.
fn passes_in(inputs: &LightInputs, local: UVec3) -> LineVoxel {
    let (x, y, z) = (local.x as usize, local.y as usize, local.z as usize);
    if inputs.opaque().holds(x, y, z) {
        return LineVoxel::Opaque;
    }
    inputs
        .filters
        .as_ref()
        .and_then(|filters| {
            filters
                .filters()
                .iter()
                .find(|(_, voxels)| voxels.holds(x, y, z))
        })
        .map_or(LineVoxel::Open, |(filter, _)| {
            LineVoxel::Filtered(filter.drops())
        })
}

/// How light passes `voxel`, a voxel edit of a sub-grid, under `filters`.
fn line_voxel<I: Copy + PartialEq>(
    voxel: &WorldVoxel<I>,
    filters: &FilterTable<I>,
) -> LineVoxel {
    match filters.filter_of(voxel) {
        Some(filter) => LineVoxel::Filtered(filter.drops()),
        None if voxel.is_solid() => LineVoxel::Opaque,
        None => LineVoxel::Open,
    }
}

/// The lines of the sub-grid chunk at `key` that hold an opaque voxel or a
/// light filter under `filters`, from its committed edits.
fn chunk_lines<I: Copy + PartialEq>(
    committed: &CommittedEdits<'_, I>,
    key: GridKey,
    filters: &FilterTable<I>,
) -> ChunkLines {
    let Some(bucket) = committed.bucket_in(key) else {
        return ChunkLines::default();
    };
    let min = key.position() * CHUNK_SIZE_I;
    // Every edit is read again on each commit to the chunk, so a world with
    // no translucent material keeps to the cheaper build of opaque lines.
    if filters.is_empty() {
        return ChunkLines::of_opaque(
            bucket
                .iter()
                .filter(|(_, voxel)| voxel.is_solid())
                .map(|(p, _)| (p - min).as_uvec3()),
        );
    }
    ChunkLines::of_voxels(
        bucket
            .iter()
            .map(|(p, voxel)| ((p - min).as_uvec3(), line_voxel(&voxel, filters))),
    )
}

/// The line record of the sub-grid `grid`, built from its voxel edits under
/// `filters`. Its cost grows with the voxel edits of the sub-grid.
fn record_of<C: VoxelWorldConfig>(
    grid: GridId,
    edits: &VoxelEdits<C, C::MaterialIndex>,
    filters: &FilterTable<C::MaterialIndex>,
) -> LineRecord {
    let committed = edits.committed();
    let mut record = LineRecord::default();
    for (chunk, _) in edits.edited_chunks_in(grid) {
        record.insert(
            chunk,
            chunk_lines(&committed, GridKey::level_0(grid, chunk), filters),
        );
    }
    record
}

/// Switches world `view` to `sky`: under [`SubGridSky::Enclosed`] it builds
/// the line record of every live sub-grid from its voxel edits under
/// `filters`, and under [`SubGridSky::World`] it drops them. Returns the
/// sub-grid chunks to relight: those with an open voxel, whose sky changes.
///
/// Building grows with the voxel edits of the sub-grids.
pub(crate) fn switch<C: VoxelWorldConfig>(
    view: &LightView,
    sky: SubGridSky,
    edits: &VoxelEdits<C, C::MaterialIndex>,
    sub_grids: Option<&SubGrids<C>>,
    filters: &FilterTable<C::MaterialIndex>,
) -> Vec<GridKey> {
    let lines = match sky {
        SubGridSky::World => None,
        SubGridSky::Enclosed => Some(
            sub_grids
                .map(SubGrids::live_grids)
                .unwrap_or_default()
                .into_iter()
                .map(|(owner, grid, _)| {
                    let record = Arc::new(record_of(grid, edits, filters));
                    (grid, GridLines { owner, record })
                })
                .collect(),
        ),
    };
    let mut view = view.write();
    view.lines = lines;
    view.chunks
        .iter()
        .filter(|(key, chunk)| {
            !key.is_world() && chunk.light.inputs.opaque().has_open_voxel()
        })
        .map(|(key, _)| *key)
        .collect()
}

/// Rebuilds, after a change of the translucent materials of the world, the
/// light inputs of the sub-grid chunks of `view` and the line records of
/// their sub-grids from their voxel edits, under the light filters
/// `filters` and the emissive list `emission`.
///
/// With `materials`, a material became translucent or opaque, so every
/// sub-grid chunk and every record is rebuilt. Otherwise only light filters
/// changed. Then only the chunks holding a translucent voxel are rebuilt, and
/// the records of the sub-grids holding one, since nothing notes which
/// sub-grids hold which material. Its cost grows with the voxel edits of the
/// sub-grids rebuilt.
pub(crate) fn follow_filters<C: VoxelWorldConfig>(
    view: &LightView,
    edits: &VoxelEdits<C, C::MaterialIndex>,
    filters: &FilterTable<C::MaterialIndex>,
    emission: &EmissionTable<C::MaterialIndex>,
    materials: bool,
) {
    let mut view = view.write();
    let mut rebuilt: HashSet<GridId> = HashSet::new();
    for (key, chunk) in view.chunks.iter_mut() {
        if key.is_world() || !(materials || chunk.light.inputs.filters.is_some()) {
            continue;
        }
        rebuilt.insert(key.grid());
        let bucket = edits
            .buckets_in(key.grid(), std::iter::once(key.position()))
            .pop()
            .flatten();
        let inputs = super::inputs_of(bucket, key.position(), emission, filters);
        let light = &chunk.light;
        chunk.light = Arc::new(ChunkLight {
            inputs: Arc::new(inputs),
            sky: light.sky.clone(),
            voxel: light.voxel.clone(),
            color: light.color.clone(),
            sky_color: light.sky_color.clone(),
            borders: light.borders.clone(),
            precision: light.precision,
        });
    }
    if let Some(lines) = view.lines.as_mut() {
        for (grid, lines) in lines.iter_mut() {
            if materials || rebuilt.contains(grid) {
                lines.record = Arc::new(record_of(*grid, edits, filters));
            }
        }
    }
}

impl<C: VoxelWorldConfig> LightSettings<C> {
    /// Whether enclosure closes in the voxel at `position` of the sub-grid
    /// `grid`, in a chunk position where the sub-grid has no chunk: whether,
    /// under [`SubGridSky::Enclosed`], every line along the sub-grid's axes
    /// from it meets one of its voxels, opaque or translucent. Such a voxel
    /// holds no light of its own. Sky spreading from an opening within sky
    /// reach of it is left out, and so is sky through glass, so it reads
    /// darker than the truth there, never brighter.
    pub fn closed_in_at(&self, grid: GridId, position: IVec3) -> bool {
        let view = self.view.read();
        let Some(lines) = view.lines.as_ref() else {
            return false;
        };
        // A sub-grid with no record has no voxels to close anything in.
        lines
            .get(&grid)
            .is_some_and(|lines| !lines.record.has_clear_line(position))
    }
}

#[cfg(test)]
mod tests {
    use super::super::line_record::OpenLines;
    use super::*;
    use crate::light::inputs::Occupancy;
    use crate::light::sky::ColumnAnswer;
    use crate::light::solver::neighbour_index;

    /// The inputs of a chunk whose solid voxels, by chunk-local position, are
    /// where `solid` says.
    fn inputs(solid: impl Fn(IVec3) -> bool) -> Arc<LightInputs> {
        let mut occupancy = Occupancy::Open;
        for z in 0..CHUNK {
            for y in 0..CHUNK {
                for x in 0..CHUNK {
                    if solid(IVec3::new(x as i32, y as i32, z as i32)) {
                        occupancy.set(x, y, z, true);
                    }
                }
            }
        }
        occupancy.normalize();
        Arc::new(LightInputs {
            filters: None,
            occupancy,
            emissive: Default::default(),
            columns: ColumnAnswer::none(),
            ring: false,
        })
    }

    #[test]
    fn direct_cells_are_the_open_voxels_with_an_open_line_test() {
        // Hollow shells, slabs and posts scattered over chunks -3 to 3 along
        // x and -1 to 1 across, so lines leave the 3×3×3 around the origin
        // and meet solids in the record past it, and some chunk positions
        // hold nothing.
        let solid = |p: IVec3| {
            let shell = (p.x.rem_euclid(48) == 5 || p.x.rem_euclid(48) == 40)
                && (-20..30).contains(&p.y)
                && (-12..44).contains(&p.z);
            let slab = p.y == 12 && (p.x.rem_euclid(70) < 20) && (0..20).contains(&p.z);
            let post = p.x.rem_euclid(9) == 0 && p.z.rem_euclid(13) == 0 && p.y > -30;
            let in_bounds = (-96..128).contains(&p.x)
                && (-32..64).contains(&p.y)
                && (-32..64).contains(&p.z);
            let hole = (-40..-34).contains(&p.y);
            in_bounds && !hole && (shell || slab || post)
        };
        let chunk_solid = |chunk: IVec3| {
            let min = chunk * CHUNK_SIZE_I;
            move |local: IVec3| solid(min + local)
        };
        let missing = [IVec3::new(1, 1, -1), IVec3::new(-1, -1, 1)];
        let mut record = LineRecord::default();
        for x in -3..=3 {
            for y in -1..=1 {
                for z in -1..=1 {
                    let chunk = IVec3::new(x, y, z);
                    if missing.contains(&chunk) {
                        continue;
                    }
                    let solid = chunk_solid(chunk);
                    record.insert(chunk, ChunkLines::of(|local| solid(local.as_ivec3())));
                }
            }
        }
        let solid_in_record =
            |p: IVec3| !missing.contains(&chunk_containing(p)) && solid(p);
        let neighbours: Neighbourhood = std::array::from_fn(|at| {
            let at = at as i32;
            let offset = IVec3::new(at % 3, at / 3 % 3, at / 9) - 1;
            if offset == IVec3::ZERO || missing.contains(&offset) {
                return None;
            }
            Some(inputs(chunk_solid(offset)))
        });
        let own = inputs(chunk_solid(IVec3::ZERO));

        let DirectSky::Cells(cells, later) =
            direct_cells(&neighbours, &own, IVec3::ZERO, &record, 14)
        else {
            panic!("direct sky with no colour");
        };
        assert!(later.is_empty());
        let mut direct = 0;
        for offset in (0..27).map(|at| IVec3::new(at % 3, at / 3 % 3, at / 9) - 1) {
            let plane = cells[neighbour_index(offset)].as_deref();
            for z in 0..CHUNK_SIZE_I {
                for y in 0..CHUNK_SIZE_I {
                    for x in 0..CHUNK_SIZE_I {
                        let p = offset * CHUNK_SIZE_I + IVec3::new(x, y, z);
                        let lines: OpenLines = record.open_lines(p, solid_in_record);
                        let expected = !solid_in_record(p) && lines.any();
                        let got = plane.is_some_and(|plane| {
                            plane[(x + y * CHUNK_SIZE_I) as usize] >> z & 1 == 1
                        });
                        assert_eq!(got, expected, "at {p}");
                        direct += expected as u32;
                    }
                }
            }
        }
        assert!(direct > 0);
    }
}
