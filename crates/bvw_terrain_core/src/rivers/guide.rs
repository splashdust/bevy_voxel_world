//! Water guides
//!
//! This module steers the rivers and lakes pass before it fills depressions.
//! [`carve`] applies enabled lake guides first and enabled paths second,
//! in list order within each kind. A path through a lake bank can drain the
//! lake down to the floor of the path. Sources add their flow after carving.
//!
//! Guide positions use world voxels. A position stands on the column
//! `(floor(x), floor(z))`. Guides affect only columns inside the rectangle.
//! Each guide reads the ground left by earlier guides. [`default_level`]
//! reads the original surface, before any carving.
//!
//! - **A source** adds its area to the flow of the column it stands on.
//! - **A path** samples each segment in `ceil(length)` equal steps, including
//!   its endpoints. The floor is the lowest ground sampled so far, less the
//!   path depth. It starts at the first sample in the rectangle and carries
//!   through later samples outside it. Within half the path width, the height
//!   can fall to `floor + max(ground - floor, 0) * (d / (width / 2))²`, where
//!   `ground` is the height before this path and `d` is the distance to the
//!   sample. The lowest height across samples wins. The flow joins the
//!   drainage at the first point of the path, if it lies in the rectangle.
//! - **A lake guide** uses its outline as the shore. A column is inside when
//!   its centre is inside by the even–odd rule. Inside, the height can fall
//!   to `level - depth * (1 - (1 - e / E)²)`, where `e` is the distance to the
//!   nearest edge and `E` is the greatest `e` among all columns inside the
//!   outline, including those outside the rectangle. An authored level raises
//!   outside ground to at least that level within one voxel of the outline.
//!   Beyond one voxel, the minimum ground height drops a voxel for every
//!   voxel farther away. A default level leaves the ground outside alone.
//!   The pass keeps a depression that holds a column inside the outline as a
//!   lake whatever its size.

use std::collections::BTreeMap;

use super::{Control, Grid};
use crate::settings::{Position, WaterGuide, WaterGuideKind};

/// What the guides leave besides the surface they carve.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Guided {
    /// The added flow by column index. Paths precede sources, and entries
    /// within each kind follow the order of the guides.
    pub added: Vec<(usize, f64)>,
    /// Which columns lie inside an enabled lake guide.
    pub inside: Vec<bool>,
}

/// The rectangle the guides work over.
#[derive(Clone, Copy)]
struct Place {
    grid: Grid,
    origin: [i64; 2],
}

impl Place {
    /// Returns the column that the position (`x`, `z`) stands on.
    fn column(self, x: f64, z: f64) -> Option<usize> {
        let at = |along: f64, from: i64| (along.floor() as i64).saturating_sub(from);
        self.grid.at(at(x, self.origin[0]), at(z, self.origin[1]))
    }

    /// The inclusive bounds along each axis for columns a guide can reach.
    fn bounds(self, low: [i64; 2], high: [i64; 2], reach: i64) -> [(i64, i64); 2] {
        let size = [self.grid.w, self.grid.h];
        std::array::from_fn(|axis| {
            let start = self.origin[axis];
            (
                low[axis].saturating_sub(reach).max(start),
                high[axis]
                    .saturating_add(reach)
                    .min(start.saturating_add(size[axis] as i64 - 1)),
            )
        })
    }
}

/// Checks whether a lake outline crosses, doubles back or repeats a
/// finite position. Pass false while laying an open outline.
pub fn outline_crosses(points: &[Position], closed: bool) -> bool {
    let points: Vec<_> = points.iter().map(|point| (point.x, point.z)).collect();
    crate::exact::crossing(&points, closed).is_some()
}

/// Returns the samples along `points`, every voxel: the first point, then
/// each segment split into ceil(its length) equal steps, the last of which
/// is exactly the segment's end. With `closed`, the last point joins the
/// first.
pub fn along(points: &[Position], closed: bool) -> impl Iterator<Item = [f64; 2]> + '_ {
    let segments = if closed {
        points.len()
    } else {
        points.len().saturating_sub(1)
    };
    let first = points.first().map(|p| [p.x, p.z]);
    first.into_iter().chain((0..segments).flat_map(move |i| {
        let (a, b) = (&points[i], &points[(i + 1) % points.len()]);
        let (dx, dz) = (b.x - a.x, b.z - a.z);
        let length = (dx * dx + dz * dz).sqrt();
        // Use the same step count on 32- and 64-bit targets.
        let steps = length.ceil() as u64;
        (1..=steps).map(move |k| {
            if k == steps {
                [b.x, b.z]
            } else {
                let t = k as f64 / steps as f64;
                [a.x + dx * t, a.z + dz * t]
            }
        })
    }))
}

/// Returns the level a lake guide with `outline` has by default: the least
/// ground under the samples along the outline, every voxel along each edge,
/// the outline closing itself. `surface` is the ground of the rectangle's
/// columns in rows along x, `size` its width and depth and `origin` the
/// world column of its minimum corner. None where no sample stands on a
/// column of the rectangle.
///
/// # Panics
///
/// If `surface` doesn't hold a value per column.
pub fn default_level(
    outline: &[Position],
    size: [usize; 2],
    origin: [i64; 2],
    surface: &[f64],
) -> Option<f64> {
    assert_eq!(surface.len(), size[0] * size[1], "a surface per column");
    let place = Place {
        grid: Grid {
            w: size[0],
            h: size[1],
        },
        origin,
    };
    let mut control = Control {
        proceed: &mut || true,
        count: 0,
    };
    lowest_along(outline, place, surface, &mut control).expect("it isn't cancelled")
}

/// Returns the same default level as the rivers and lakes pass, sampling
/// the supplied pre-carve surface only where the outline crosses it.
/// Calls and awaits `pace` between batches so the caller can yield.
pub async fn default_level_for_surface<F: std::future::Future<Output = ()>>(
    outline: &[Position],
    surface: &crate::surface::Surface,
    mut pace: impl FnMut() -> F,
) -> Option<f64> {
    let mut previous = None;
    let mut lowest = None;
    for (i, [x, z]) in along(outline, true).enumerate() {
        if i % 64 == 0 {
            pace().await;
        }
        let column = [x.floor() as i64, z.floor() as i64];
        if previous != Some(column) {
            previous = Some(column);
            surface.work_out_cells(
                column,
                0,
                [1, 1],
                &mut |_| {},
                &mut |_, kept, _, _| keep_lowest(&mut lowest, kept.surface()),
            );
        }
    }
    lowest
}

fn keep_lowest(lowest: &mut Option<f64>, height: f64) {
    if lowest.is_none_or(|least| height < least) {
        *lowest = Some(height);
    }
}

// The outer Option reports cancellation. The inner one holds the result
// of looking for outline samples within the rectangle.
fn lowest_along(
    outline: &[Position],
    place: Place,
    heights: &[f64],
    control: &mut Control,
) -> Option<Option<f64>> {
    let mut lowest = None;
    for [x, z] in along(outline, true) {
        control.tick()?;
        if let Some(column) = place.column(x, z) {
            keep_lowest(&mut lowest, heights[column]);
        }
    }
    Some(lowest)
}

/// Carves the enabled `guides` into `heights`, the rectangle's surface in
/// rows along x, of `size` columns from the world column `origin`, as the
/// pass does before it fills depressions, and returns the flow they add and
/// the columns that lie inside a lake guide.
///
/// # Panics
///
/// If `heights` doesn't hold a value per column.
pub fn carve(
    guides: &[WaterGuide],
    heights: &mut [f64],
    size: [usize; 2],
    origin: [i64; 2],
) -> Guided {
    assert_eq!(heights.len(), size[0] * size[1], "a height per column");
    let mut always = || true;
    let mut control = Control {
        proceed: &mut always,
        count: 0,
    };
    apply(guides, heights, size, origin, &mut control).expect("it isn't cancelled")
}

/// Carves like [`carve`], none where `control` is cancelled.
pub(super) fn apply(
    guides: &[WaterGuide],
    heights: &mut [f64],
    size: [usize; 2],
    origin: [i64; 2],
    control: &mut Control,
) -> Option<Guided> {
    let place = Place {
        grid: Grid {
            w: size[0],
            h: size[1],
        },
        origin,
    };
    let mut guided = Guided {
        added: Vec::new(),
        inside: Vec::new(),
    };
    let enabled = || guides.iter().filter(|guide| guide.enabled);
    // The default levels read the surface the pass starts from.
    let mut levels = Vec::new();
    for guide in enabled() {
        if let WaterGuideKind::Lake { outline, level, .. } = &guide.kind {
            let level = match level {
                Some(level) => Some(*level),
                None => lowest_along(outline, place, heights, control)?,
            };
            levels.push(level);
        }
    }
    let mut levels = levels.into_iter();
    for guide in enabled() {
        control.check()?;
        if let WaterGuideKind::Lake {
            outline,
            depth,
            level: authored,
        } = &guide.kind
            && let Some(Some(level)) = levels.next()
        {
            if guided.inside.is_empty() {
                guided.inside = vec![false; heights.len()];
            }
            lake(
                outline,
                *depth,
                (level, authored.is_some()),
                place,
                heights,
                &mut guided.inside,
                control,
            )?;
        }
    }
    for guide in enabled() {
        if let WaterGuideKind::Path {
            points,
            width,
            depth,
            flow,
        } = &guide.kind
        {
            control.check()?;
            path(points, *width, *depth, place, heights, control)?;
            if let Some(c) = points.first().and_then(|p| place.column(p.x, p.z)) {
                guided.added.push((c, *flow));
            }
        }
    }
    for guide in enabled() {
        if let WaterGuideKind::Source { position, area } = &guide.kind {
            control.tick()?;
            if let Some(c) = place.column(position.x, position.z) {
                guided.added.push((c, *area));
            }
        }
    }
    if guided.inside.is_empty() {
        guided.inside = vec![false; heights.len()];
    }
    Some(guided)
}

/// Carves a path.
fn path(
    points: &[Position],
    width: f64,
    depth: f64,
    place: Place,
    heights: &mut [f64],
    control: &mut Control,
) -> Option<()> {
    let half = width / 2.0;
    let reach = (half.ceil() as i64).saturating_add(1);
    // The ground each column had before this path carved.
    let mut before: BTreeMap<usize, f64> = BTreeMap::new();
    let mut least: Option<f64> = None;
    for [x, z] in along(points, false) {
        control.tick()?;
        if let Some(c) = place.column(x, z) {
            let ground = *before.get(&c).unwrap_or(&heights[c]);
            if least.is_none_or(|least| ground < least) {
                least = Some(ground);
            }
        }
        let Some(least) = least else {
            continue;
        };
        let floor = least - depth;
        let centre = [x.floor() as i64, z.floor() as i64];
        let [cols, rows] = place.bounds(centre, centre, reach);
        if cols.0 > cols.1 {
            continue;
        }
        for wz in rows.0..=rows.1 {
            for wx in cols.0..=cols.1 {
                control.tick()?;
                let c = (wz - place.origin[1]) as usize * place.grid.w
                    + (wx - place.origin[0]) as usize;
                let (dx, dz) = (wx as f64 + 0.5 - x, wz as f64 + 0.5 - z);
                let d2 = dx * dx + dz * dz;
                if d2 > half * half {
                    continue;
                }
                let ground = *before.entry(c).or_insert(heights[c]);
                let d = d2.sqrt();
                let ratio = if half > 0.0 { d / half } else { 0.0 };
                let mut excess = ground - floor;
                if excess < 0.0 {
                    excess = 0.0;
                }
                let carved = floor + excess * (ratio * ratio);
                if carved < heights[c] {
                    heights[c] = carved;
                }
            }
        }
    }
    Some(())
}

/// Returns whether the point (`px`, `pz`) lies inside the closed `outline`
/// by the even–odd rule, and its squared distance to the nearest edge.
fn probe(outline: &[Position], px: f64, pz: f64) -> (bool, f64) {
    let mut inside = false;
    let mut nearest = f64::INFINITY;
    for i in 0..outline.len() {
        let (a, b) = (&outline[i], &outline[(i + 1) % outline.len()]);
        if (a.z > pz) != (b.z > pz) {
            let across = a.x + (pz - a.z) * (b.x - a.x) / (b.z - a.z);
            if px < across {
                inside = !inside;
            }
        }
        let (ex, ez) = (b.x - a.x, b.z - a.z);
        let (qx, qz) = (px - a.x, pz - a.z);
        let length2 = ex * ex + ez * ez;
        let mut t = if length2 > 0.0 {
            (qx * ex + qz * ez) / length2
        } else {
            0.0
        };
        t = t.clamp(0.0, 1.0);
        let (rx, rz) = (qx - ex * t, qz - ez * t);
        let d2 = rx * rx + rz * rz;
        if d2 < nearest {
            nearest = d2;
        }
    }
    (inside, nearest)
}

/// Carves a lake guide at `level`.
fn lake(
    outline: &[Position],
    depth: f64,
    (level, bank): (f64, bool),
    place: Place,
    heights: &mut [f64],
    lakes: &mut [bool],
    control: &mut Control,
) -> Option<()> {
    let mut low = [f64::INFINITY; 2];
    let mut high = [f64::NEG_INFINITY; 2];
    for p in outline {
        for (axis, v) in [p.x, p.z].into_iter().enumerate() {
            if v < low[axis] {
                low[axis] = v;
            }
            if v > high[axis] {
                high[axis] = v;
            }
        }
    }
    let (x0, x1) = (low[0].floor() as i64, high[0].floor() as i64);
    let (z0, z1) = (low[1].floor() as i64, high[1].floor() as i64);
    // Where a bank can still lift a column: at most one voxel beyond
    // the difference between the lake level and the lowest ground.
    let mut reach = 0;
    if bank {
        let mut lowest = f64::INFINITY;
        for &h in heights.iter() {
            control.tick()?;
            if h < lowest {
                lowest = h;
            }
        }
        let lift = level - lowest;
        if lift > 0.0 {
            reach = (lift.ceil() as i64).saturating_add(2);
        }
    }
    let [cols, rows] = place.bounds([x0, z0], [x1, z1], reach);
    if rows.0 > rows.1 || cols.0 > cols.1 {
        return Some(());
    }
    // E: the greatest distance in from the outline of any column inside.
    let mut deepest = 0.0f64;
    for wz in z0..=z1 {
        for wx in x0..=x1 {
            control.tick()?;
            let (inside, d2) = probe(outline, wx as f64 + 0.5, wz as f64 + 0.5);
            if inside && d2 > deepest {
                deepest = d2;
            }
        }
    }
    let most = deepest.sqrt();
    for wz in rows.0..=rows.1 {
        for wx in cols.0..=cols.1 {
            control.tick()?;
            let Some(c) = place.grid.at(wx - place.origin[0], wz - place.origin[1])
            else {
                continue;
            };
            let (inside, d2) = probe(outline, wx as f64 + 0.5, wz as f64 + 0.5);
            let d = d2.sqrt();
            if inside {
                lakes[c] = true;
                let along = if most > 0.0 { d / most } else { 0.0 };
                let u = 1.0 - along;
                let bowl = level - depth * (1.0 - u * u);
                if bowl < heights[c] {
                    heights[c] = bowl;
                }
            } else if bank {
                let want = if d <= 1.0 { level } else { level - (d - 1.0) };
                if heights[c] < want {
                    heights[c] = want;
                }
            }
        }
    }
    Some(())
}
