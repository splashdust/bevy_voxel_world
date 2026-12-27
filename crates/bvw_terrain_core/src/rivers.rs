//! Rivers and lakes
//!
//! This module computes the sea, lakes and rivers across the finished terrain
//! at column resolution. A lake depends on where water can spill. A river
//! depends on drainage across all the land uphill of it. The terrain
//! precompute therefore runs this pass over the entire surface, including the
//! fill margin, before individual columns read its results.
//!
//! The pass follows the final valleys. Stream power samples a coarser grid,
//! later stack entries can move the surface, and a terrain can have rivers
//! without any erosion step.
//!
//! [`work_out`] takes the surface of the terrain rectangle's columns in
//! 1/256 voxel and the water settings, and gives [`Solved`]. Its steps are,
//! in this order, after the enabled water guides carve the surface and add
//! their flow, as [`guide`] says. The order never depends on threads:
//!
//! 1. **The sea.** Every column whose surface lies below the sea level and
//!    that is joined to the rectangle's edge through such columns, across
//!    faces, is sea, at the sea level. A pit below the sea level that isn't
//!    joined to the edge is a depression like any other. Beyond the
//!    rectangle, a floor fill that lies below the sea level is sea too, at
//!    the sea level, which the distance to water and the cave shield count.
//! 2. **The flood.** A priority flood from the outlets, the sea's columns
//!    and the rectangle's edge, through 8 neighbours, raises each column it
//!    reaches to the least height it can spill at. Its queue orders columns
//!    by height, then by position, lower z and then lower x.
//! 3. **Routing.** Water runs over the filled surface to the steepest of the
//!    8 neighbours, the drop over the distance, 1 or √2 across a diagonal,
//!    in the order of [`NEIGHBOURS`]: only a strictly steeper one replaces
//!    one found before. Flats, a lake's filled surface included, drain by
//!    Barnes, Lehman and Mulla's 2014 assignment, away from higher ground
//!    and, twice as strongly, toward lower, so a lake drains through its
//!    spill point and no flat traps water. The sea and the rectangle's
//!    edge drain out of the world.
//! 4. **Lakes.** A depression is a set of columns the flood raised, joined
//!    through their 8 neighbours. It is a lake, its water level its spill
//!    height, if it holds a column inside a lake guide or meets both the
//!    minimum lake depth and the minimum lake area.
//!    Any other depression is breached by a river through it, or stays a dry
//!    hollow.
//! 5. **Flow.** A column's flow is the number of columns that drain through
//!    it, including the column itself and the flow added by sources and paths
//!    upstream or on the column.
//! 6. **Rivers.** A river runs wherever flow is at least the river start,
//!    outside the sea and the lakes. Its width is the river width times
//!    (A / [`REFERENCE_FLOW`])^width exponent, kept within the min and max
//!    width, and its depth the river depth times (A / [`REFERENCE_FLOW`])
//!    ^depth exponent, with A the flow, raised with [`power`]. A river
//!    column's level is the lower of its surface less the freeboard and the
//!    levels of the river columns that drain into it, worked out from the
//!    sources down, so it never rises downstream, and a lake passes its
//!    level on through its outlet. The network splits into courses between
//!    sources, confluences and mouths, each through its columns' centres
//!    and on into the lake, the sea or the edge it reaches, smoothed by
//!    rounds of Chaikin's corner cutting and bent into meanders as
//!    [`course`] says, its ends kept, and sampled every half voxel. A column takes the level, flow, width and depth of the
//!    nearest sample whose centre lies within half the sample's width, or
//!    0.75 voxel where that's more, ties going to the larger flow, then to
//!    the course whose first column comes first, then to the earlier sample.
//!    Within a river a column's surface is carved to the lower of itself and
//!    the level less depth · (1 − d² / (r + 1)²), where d is its distance
//!    from the course and r half the width: a bed is carved, never built up.
//! 7. **The seal.** Heights are rounded to 1/256 voxel here, so what the seal
//!    makes true stays true as they are kept. A dry column beside higher
//!    water across a face is raised to that water, a levee, when that takes
//!    at most [`LEVEE`] voxels. Then, from a queue seeded in row order, the
//!    water of a column beside a lower dry column across a face is lowered
//!    to that column's surface, and a column whose water falls to its own
//!    surface drains and queues its wet neighbours. Afterwards a wet
//!    column's water meets a dry face neighbour only where that neighbour's
//!    surface is at least as high as the water level, so at level 0 no
//!    water voxel stands beside dry air.
//! 8. **Distance to water and the cave shield.** Each column's distance to
//!    the nearest wet column by a 3-4 chamfer, in thirds of a voxel and
//!    capped at 8 voxels, with the kind and level of that water, carried by
//!    two passes in row order and back, between equally near sources the
//!    first in row order winning. No cave carves within 2 columns of water:
//!    a column with a wet column within 2 columns in x and z has a shield
//!    from [`SHIELD_VOXELS`] below the lowest surface of those wet columns
//!    to [`SHIELD_VOXELS`] above their highest water level, and the others
//!    have none.
//!
//! It's worked out in `f64` with only the operations of the crate's exact
//! arithmetic, as a priority flood and the ordering of columns are
//! comparisons and integer work, and the powers and the square root are the
//! crate's own or exact. Every value that leaves it is a whole number of its
//! step, [`fixed`].
//!
//! The constants [`REFERENCE_FLOW`], [`LEVEE`], [`SHIELD_COLUMNS`],
//! [`SHIELD_VOXELS`] and the flood's and the routing's orders are fixed under
//! the algorithm version.
//!
//! # What it keeps
//!
//! Its kept result is its change to the surface, [`Solved::change`], in
//! 1/256 voxel over the rectangle's columns, [`encode`]d as a plane laid out
//! as a `bvw:column-planes` plane is. The rest of what it leaves is held in
//! memory, as [`Water`].

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

mod pyramid;

pub use pyramid::{Bounds, Pyramid};

use crate::column::fixed;
use crate::power::power;
use crate::settings::Water as Settings;
use crate::settings::WaterGuide;
use crate::stream_power::{decode_plane, encode_plane};

pub mod course;
pub mod guide;
use course::Point;

/// The flow, in columns, at which a river's width and depth are the river
/// width and the river depth: 1,000,000.
pub const REFERENCE_FLOW: f64 = 1_000_000.0;

/// The most a levee raises a dry column beside higher water, in voxels.
pub const LEVEE: f64 = 1.5;

/// How many columns, in x and z, the cave shield reaches from water.
pub const SHIELD_COLUMNS: i64 = 2;

/// How many voxels the cave shield reaches below the lowest surface of the
/// wet columns near, and above their highest water level.
pub const SHIELD_VOXELS: i32 = 2;

/// The step of a river's course, in voxels: a course is sampled this often.
const SAMPLE_SPACING: f64 = 0.5;

/// The least a river's reach is, in voxels, from a sample's centre: a
/// column takes a sample within half its width, or this where that's more.
const LEAST_REACH: f64 = 0.75;

/// How many steps the pass works in, between which a run pauses or is
/// cancelled.
pub const STEPS: usize = 8;

/// The kept water level of a column that has none: `i32::MIN`.
pub const NO_WATER: i32 = i32::MIN;

/// What the kind plane holds for a column with no water within the cap.
pub const NO_KIND: u8 = 0;

/// What the kind plane holds for the sea.
pub const SEA: u8 = 1;

/// What the kind plane holds for a lake.
pub const LAKE: u8 = 2;

/// What the kind plane holds for a river.
pub const RIVER: u8 = 3;

/// How many columns a loop works between its calls of the pass's `proceed`.
const BETWEEN_CHECKS: usize = 1 << 14;

/// The neighbours of a column in the order that routing and the flood take
/// them, as (along x, along z): the 4 faces, then the 4 diagonals.
/// Written here under the algorithm version.
pub const NEIGHBOURS: [(i64, i64); 8] = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (-1, 1),
    (1, -1),
    (-1, -1),
];

/// The pass's change to the surface over the rectangle's columns, as the
/// surface reads it: the integer change at a column, 0 beyond the
/// rectangle, and its gradient by central differences.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Change {
    from: [i64; 2],
    size: [usize; 2],
    steps: std::sync::Arc<Vec<i32>>,
}

impl Change {
    /// Returns the change `steps` of the rectangle's columns from `from`,
    /// `size` columns across, in rows along x.
    ///
    /// # Panics
    ///
    /// If `steps` doesn't hold a value per column.
    pub fn new(
        from: [i64; 2],
        size: [usize; 2],
        steps: std::sync::Arc<Vec<i32>>,
    ) -> Self {
        assert_eq!(steps.len(), size[0] * size[1], "a change per column");
        Self { from, size, steps }
    }

    /// Returns the change at `column` in 1/256 voxel, 0 beyond the
    /// rectangle.
    pub fn at(&self, column: [i64; 2]) -> i32 {
        let [x, z] = [0, 1].map(|axis| column[axis] - self.from[axis]);
        match 0 <= x && x < self.size[0] as i64 && 0 <= z && z < self.size[1] as i64 {
            true => self.steps[z as usize * self.size[0] + x as usize],
            false => 0,
        }
    }

    /// Returns the gradient of the change at `column`, in height per voxel,
    /// by central differences over the integer change at level-0 columns:
    /// exact, since the step is a power of two.
    pub fn gradient(&self, column: [i64; 2]) -> [f64; 2] {
        let half = fixed::HEIGHT * 0.5;
        [0, 1].map(|axis| {
            let mut before = column;
            let mut after = column;
            before[axis] -= 1;
            after[axis] += 1;
            (i64::from(self.at(after)) - i64::from(self.at(before))) as f64 * half
        })
    }
}

/// What a pass works from.
#[derive(Clone, Copy, Debug)]
pub struct Input<'a> {
    /// The terrain rectangle's width and depth in columns.
    pub size: [usize; 2],
    /// The world column of the rectangle's minimum corner, (x, z): column
    /// (i, j) of the rectangle is the world column (x + i, z + j). A
    /// course's meander is hashed from its first column's world position.
    pub origin: [i64; 2],
    /// Each column's surface after the whole stack and the fill margin, in
    /// 1/256 voxel, in rows along x.
    pub surface: &'a [i32],
    /// The terrain's sea level.
    pub sea_level: f64,
    /// The surface of the floor beyond the rectangle, in 1/256 voxel, where
    /// it lies below the sea level: it's under the sea. None where nothing
    /// beyond the rectangle is wet.
    pub fill_sea: Option<i32>,
    /// The water settings.
    pub water: &'a Settings,
    /// The water guides of the terrain's settings: the enabled ones steer
    /// the pass, as [`guide`] says.
    pub guides: &'a [WaterGuide],
}

/// What the pass leaves for each column of the rectangle but the change to
/// its surface, in rows along x.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Water {
    /// The nearest water's level in 1/256 voxel, a wet column's own, or
    /// [`NO_WATER`] beyond the cap.
    pub level: Vec<i32>,
    /// The kind of the nearest water: [`SEA`], [`LAKE`] or [`RIVER`], or
    /// [`NO_KIND`] beyond the cap.
    pub kind: Vec<u8>,
    /// The flow, in whole columns.
    pub flow: Vec<i32>,
    /// The distance to the nearest wet column, in thirds of a voxel from 0
    /// to 24, or [`fixed::BEYOND_THE_CAP`].
    pub distance: Vec<i32>,
    /// The cave shield's range in 1/256 voxel, from and to, or
    /// [`NO_WATER`] twice where it's empty.
    pub shield: Vec<[i32; 2]>,
    /// The columns that are wet river columns, by index, in row order.
    pub rivers: Vec<usize>,
}

/// What the pass gives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Solved {
    /// Each column's surface after the pass less its surface before, in
    /// 1/256 voxel, in rows along x: water guides, river beds and levees.
    pub change: Vec<i32>,
    /// The rest.
    pub water: Water,
}

/// Counts a loop's turns and asks whether to go on every so often.
struct Control<'a> {
    proceed: &'a mut dyn FnMut() -> bool,
    count: usize,
}

impl Control<'_> {
    /// Counts a turn, asking `proceed` every [`BETWEEN_CHECKS`]. None where
    /// it's cancelled.
    fn tick(&mut self) -> Option<()> {
        self.count += 1;
        if self.count.is_multiple_of(BETWEEN_CHECKS) {
            return self.check();
        }
        Some(())
    }

    /// Asks `proceed`. None where it's cancelled.
    fn check(&mut self) -> Option<()> {
        (self.proceed)().then_some(())
    }
}

/// The columns' places.
#[derive(Clone, Copy)]
struct Grid {
    w: usize,
    h: usize,
}

impl Grid {
    /// Returns the column at (`x`, `z`), or none outside the rectangle.
    fn at(self, x: i64, z: i64) -> Option<usize> {
        (0 <= x && x < self.w as i64 && 0 <= z && z < self.h as i64)
            .then(|| z as usize * self.w + x as usize)
    }

    /// Returns the neighbour of `i` at `step`, if it lies within.
    fn near(self, i: usize, step: (i64, i64)) -> Option<usize> {
        self.at((i % self.w) as i64 + step.0, (i / self.w) as i64 + step.1)
    }

    /// Returns whether `i` lies on the rectangle's edge.
    fn edge(self, i: usize) -> bool {
        let (x, z) = (i % self.w, i / self.w);
        x == 0 || z == 0 || x == self.w - 1 || z == self.h - 1
    }
}

const NONE: usize = usize::MAX;

/// Runs the pass over `input`, calling `proceed` before each step and every
/// 16,384 columns of each loop, and `stepped` after each step: when
/// `proceed` returns false, it stops and gives none. Where they are called
/// changes no bit.
///
/// # Panics
///
/// If `input.surface` doesn't hold a value per column, or the rectangle has
/// none.
pub fn work_out(
    input: Input<'_>,
    proceed: &mut dyn FnMut() -> bool,
    stepped: &mut dyn FnMut(),
) -> Option<Solved> {
    let [w, h] = input.size;
    assert!(w > 0 && h > 0, "a column at least");
    assert_eq!(input.surface.len(), w * h, "a surface per column");
    let n = w * h;
    let grid = Grid { w, h };
    let settings = input.water;
    let mut control = Control { proceed, count: 0 };
    let mut heights: Vec<f64> = input
        .surface
        .iter()
        .map(|&steps| fixed::value(steps, fixed::HEIGHT))
        .collect();

    // The guides carve before anything reads the surface.
    let guided = guide::apply(
        input.guides,
        &mut heights,
        input.size,
        input.origin,
        &mut control,
    )?;

    // 1. The sea.
    control.check()?;
    let ocean = sea(&heights, grid, input.sea_level, &mut control)?;
    stepped();

    // 2. The flood.
    control.check()?;
    let outlets: Vec<bool> = (0..n).map(|i| ocean[i] || grid.edge(i)).collect();
    let filled = flood(&heights, grid, &outlets, &mut control)?;
    stepped();

    // 3. Routing.
    control.check()?;
    let (receivers, order) = route(&filled, grid, &outlets, &mut control)?;
    stepped();

    // 4. Lakes.
    control.check()?;
    let depressions = depressions(
        &heights,
        &filled,
        grid,
        settings,
        &guided.inside,
        &mut control,
    )?;
    stepped();

    // 5. Flow.
    control.check()?;
    let mut area = vec![1.0f64; n];
    for &(c, added) in &guided.added {
        area[c] += added;
    }
    for (done, &c) in order.iter().enumerate() {
        if done.is_multiple_of(BETWEEN_CHECKS) {
            control.check()?;
        }
        let r = receivers[c];
        if r != NONE {
            area[r] += area[c];
        }
    }
    stepped();

    // 6. Rivers.
    control.check()?;
    let mut level = vec![f64::NEG_INFINITY; n];
    let mut own = vec![NO_KIND; n];
    let mut flow = area.clone();
    for i in 0..n {
        if ocean[i] {
            level[i] = input.sea_level;
            own[i] = SEA;
        } else if depressions.component[i] != NONE
            && depressions.lake[depressions.component[i]]
        {
            level[i] = filled[i];
            own[i] = LAKE;
        }
    }
    let river: Vec<bool> = (0..n)
        .map(|i| area[i] >= settings.river_start && (own[i] == NO_KIND))
        .collect();
    let river_levels = river_levels(
        &heights,
        &level,
        &own,
        &river,
        &receivers,
        &order,
        settings,
        &mut control,
    )?;
    let courses = courses(&receivers, &river, &mut control)?;
    let samples = sample(
        &courses,
        &river_levels,
        &level,
        &area,
        &river,
        grid,
        settings,
        input.origin,
        &mut control,
    )?;
    stamp(
        &samples,
        grid,
        settings,
        (&mut heights, &mut level, &mut own, &mut flow),
        &mut control,
    )?;
    stepped();

    // 7. The seal, on heights rounded to 1/256 voxel.
    control.check()?;
    let mut surface_steps: Vec<i32> = heights
        .iter()
        .map(|&height| fixed::steps(height, fixed::HEIGHT))
        .collect();
    let mut water_steps: Vec<i32> = (0..n)
        .map(|i| match level[i] == f64::NEG_INFINITY {
            true => NO_WATER,
            false => fixed::steps(level[i], fixed::HEIGHT),
        })
        .collect();
    for i in 0..n {
        // Water that rounds to no depth is no water.
        if water_steps[i] != NO_WATER && water_steps[i] <= surface_steps[i] {
            water_steps[i] = NO_WATER;
            own[i] = NO_KIND;
        }
        if water_steps[i] == NO_WATER {
            own[i] = NO_KIND;
        }
    }
    seal(
        &mut surface_steps,
        &mut water_steps,
        &mut own,
        grid,
        &mut control,
    )?;
    stepped();

    // 8. Distance to water and the cave shield.
    control.check()?;
    let sea_steps = fixed::steps(input.sea_level, fixed::HEIGHT);
    let near = nearest(
        &surface_steps,
        &water_steps,
        &own,
        grid,
        input.fill_sea.map(|surface| (surface, sea_steps)),
        &mut control,
    )?;
    stepped();

    let change = surface_steps
        .iter()
        .zip(input.surface)
        .map(|(&after, &before)| after.saturating_sub(before))
        .collect();
    let flow_steps: Vec<i32> = flow
        .iter()
        .map(|&flow| fixed::steps(flow, fixed::FLOW))
        .collect();
    let rivers = (0..n)
        .filter(|&i| water_steps[i] != NO_WATER && own[i] == RIVER)
        .collect();
    Some(Solved {
        change,
        water: Water {
            level: near.level,
            kind: near.kind,
            flow: flow_steps,
            distance: near.distance,
            shield: near.shield,
            rivers,
        },
    })
}

/// Returns each column's order key: its height's bits, ordered as heights
/// are.
fn order_key(height: f64) -> u64 {
    let bits = height.to_bits();
    match bits >> 63 == 1 {
        true => !bits,
        false => bits | (1 << 63),
    }
}

/// Returns which columns are sea: those below `sea_level` joined to the
/// rectangle's edge through such columns, across faces.
fn sea(
    heights: &[f64],
    grid: Grid,
    sea_level: f64,
    control: &mut Control,
) -> Option<Vec<bool>> {
    let n = heights.len();
    let mut ocean = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    for i in 0..n {
        control.tick()?;
        if grid.edge(i) && heights[i] < sea_level {
            ocean[i] = true;
            stack.push(i);
        }
    }
    while let Some(c) = stack.pop() {
        control.tick()?;
        for step in &NEIGHBOURS[..4] {
            if let Some(j) = grid.near(c, *step)
                && !ocean[j]
                && heights[j] < sea_level
            {
                ocean[j] = true;
                stack.push(j);
            }
        }
    }
    Some(ocean)
}

/// Returns the surface filled to its spill heights: a priority flood from
/// the `outlets`, over 8 neighbours.
fn flood(
    heights: &[f64],
    grid: Grid,
    outlets: &[bool],
    control: &mut Control,
) -> Option<Vec<f64>> {
    let n = heights.len();
    let mut filled = heights.to_vec();
    let mut closed = vec![false; n];
    let mut queue: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
    for i in 0..n {
        control.tick()?;
        if outlets[i] {
            closed[i] = true;
            queue.push(Reverse((order_key(heights[i]), i)));
        }
    }
    while let Some(Reverse((_, c))) = queue.pop() {
        control.tick()?;
        for step in &NEIGHBOURS {
            let Some(j) = grid.near(c, *step) else {
                continue;
            };
            if closed[j] {
                continue;
            }
            closed[j] = true;
            if filled[j] < filled[c] {
                filled[j] = filled[c];
            }
            queue.push(Reverse((order_key(filled[j]), j)));
        }
    }
    Some(filled)
}

/// Returns each column's receiver by steepest descent over the `filled`
/// surface and, across its flats, by Barnes, Lehman and Mulla's gradients:
/// away from higher ground and, twice as strongly, toward lower. An outlet
/// has none. With the order of every column in which a column comes before
/// its receiver.
fn route(
    filled: &[f64],
    grid: Grid,
    outlets: &[bool],
    control: &mut Control,
) -> Option<(Vec<usize>, Vec<usize>)> {
    let n = filled.len();
    let mut receivers = vec![NONE; n];
    for c in 0..n {
        control.tick()?;
        if outlets[c] {
            continue;
        }
        let mut best = 0.0f64;
        for (k, step) in NEIGHBOURS.iter().enumerate() {
            if let Some(j) = grid.near(c, *step) {
                let distance = if k < 4 { 1.0 } else { std::f64::consts::SQRT_2 };
                let slope = (filled[c] - filled[j]) / distance;
                if slope > best {
                    best = slope;
                    receivers[c] = j;
                }
            }
        }
    }
    let flat = |receivers: &[usize], c: usize| !outlets[c] && receivers[c] == NONE;
    // Edges of flats: low ones drain and border a flat at their height,
    // high ones lie on a flat and border higher ground.
    let (mut lows, mut highs) = (Vec::new(), Vec::new());
    for c in 0..n {
        control.tick()?;
        let on_flat = flat(&receivers, c);
        let (mut low, mut high) = (false, false);
        for step in &NEIGHBOURS {
            if let Some(j) = grid.near(c, *step) {
                if !on_flat && flat(&receivers, j) && filled[j] == filled[c] {
                    low = true;
                }
                if on_flat && filled[j] > filled[c] {
                    high = true;
                }
            }
        }
        if low {
            lows.push(c);
        }
        if high {
            highs.push(c);
        }
    }
    // Label each flat from its low edges.
    let mut label = vec![0usize; n];
    let mut labels = 0usize;
    let mut stack = Vec::new();
    for &c in &lows {
        if label[c] != 0 {
            continue;
        }
        labels += 1;
        label[c] = labels;
        stack.push(c);
        while let Some(c) = stack.pop() {
            control.tick()?;
            for step in &NEIGHBOURS {
                if let Some(j) = grid.near(c, *step)
                    && label[j] == 0
                    && filled[j] == filled[c]
                    && !outlets[j]
                {
                    label[j] = labels;
                    stack.push(j);
                }
            }
        }
    }
    // Away from higher ground: steps from the high edges.
    let mut away = vec![0usize; n];
    let mut height = vec![0usize; labels + 1];
    let mut queue: VecDeque<usize> =
        highs.iter().copied().filter(|&c| label[c] != 0).collect();
    let mut loops = 1usize;
    let mut marker = queue.len();
    while let Some(c) = queue.pop_front() {
        control.tick()?;
        if away[c] == 0 {
            away[c] = loops;
            height[label[c]] = loops;
            for step in &NEIGHBOURS {
                if let Some(j) = grid.near(c, *step)
                    && label[j] == label[c]
                    && flat(&receivers, j)
                    && away[j] == 0
                {
                    queue.push_back(j);
                }
            }
        }
        marker -= 1;
        if marker == 0 {
            loops += 1;
            marker = queue.len();
        }
    }
    // Toward lower ground, twice as strong.
    let mut mask = vec![0usize; n];
    let mut queue: VecDeque<usize> = lows.iter().copied().collect();
    let mut loops = 1usize;
    let mut marker = queue.len();
    while let Some(c) = queue.pop_front() {
        control.tick()?;
        if mask[c] == 0 {
            mask[c] = if away[c] > 0 {
                height[label[c]] - away[c] + 2 * loops
            } else {
                2 * loops
            };
            for step in &NEIGHBOURS {
                if let Some(j) = grid.near(c, *step)
                    && label[j] == label[c]
                    && flat(&receivers, j)
                    && mask[j] == 0
                {
                    queue.push_back(j);
                }
            }
        }
        marker -= 1;
        if marker == 0 {
            loops += 1;
            marker = queue.len();
        }
    }
    for c in 0..n {
        control.tick()?;
        if !flat(&receivers, c) {
            continue;
        }
        let mut best = mask[c];
        let mut receiver = NONE;
        for step in &NEIGHBOURS {
            if let Some(j) = grid.near(c, *step)
                && label[j] == label[c]
                && label[c] != 0
                && mask[j] < best
                && filled[j] == filled[c]
            {
                best = mask[j];
                receiver = j;
            }
        }
        receivers[c] = receiver;
    }
    // Sources first: Kahn's order over the receivers.
    let mut inflow = vec![0u8; n];
    for c in 0..n {
        if receivers[c] != NONE {
            inflow[receivers[c]] += 1;
        }
    }
    let mut order: Vec<usize> = (0..n).filter(|&c| inflow[c] == 0).collect();
    let mut at = 0;
    while at < order.len() {
        control.tick()?;
        let c = order[at];
        at += 1;
        let r = receivers[c];
        if r != NONE {
            inflow[r] -= 1;
            if inflow[r] == 0 {
                order.push(r);
            }
        }
    }
    Some((receivers, order))
}

/// The depressions of a surface: its sets of columns the flood raised.
struct Depressions {
    /// Each column's depression, or [`NONE`].
    component: Vec<usize>,
    /// Whether each depression is a lake.
    lake: Vec<bool>,
}

/// Finds the depressions between `heights` and the `filled` surface, and
/// which of them are lakes.
fn depressions(
    heights: &[f64],
    filled: &[f64],
    grid: Grid,
    settings: &Settings,
    forced: &[bool],
    control: &mut Control,
) -> Option<Depressions> {
    let n = heights.len();
    let mut component = vec![NONE; n];
    // Each one's column count, lowest surface and spill height.
    let mut found: Vec<(usize, f64, f64, bool)> = Vec::new();
    let mut stack = Vec::new();
    for s in 0..n {
        control.tick()?;
        if component[s] != NONE || filled[s] <= heights[s] {
            continue;
        }
        let id = found.len();
        let mut columns = 0usize;
        let mut lowest = f64::INFINITY;
        let mut held = false;
        component[s] = id;
        stack.push(s);
        while let Some(c) = stack.pop() {
            control.tick()?;
            columns += 1;
            held |= forced[c];
            if heights[c] < lowest {
                lowest = heights[c];
            }
            for step in &NEIGHBOURS {
                if let Some(j) = grid.near(c, *step)
                    && component[j] == NONE
                    && filled[j] > heights[j]
                {
                    component[j] = id;
                    stack.push(j);
                }
            }
        }
        found.push((columns, lowest, filled[s], held));
    }
    let lake = found
        .iter()
        .map(|&(columns, lowest, spill, held)| {
            held || (spill - lowest >= settings.lake_min_depth
                && columns as f64 >= settings.lake_min_area)
        })
        .collect();
    Some(Depressions { component, lake })
}

/// Returns each river column's water level: the surface less the freeboard,
/// the lower of it and the level of each river column or lake that drains
/// into it, worked out from the sources down. Other columns' are −∞.
#[allow(clippy::too_many_arguments)]
fn river_levels(
    heights: &[f64],
    level: &[f64],
    own: &[u8],
    river: &[bool],
    receivers: &[usize],
    order: &[usize],
    settings: &Settings,
    control: &mut Control,
) -> Option<Vec<f64>> {
    let n = heights.len();
    let mut levels = vec![f64::NEG_INFINITY; n];
    for i in 0..n {
        if river[i] {
            levels[i] = heights[i] - settings.freeboard;
        }
    }
    for &c in order {
        control.tick()?;
        let r = receivers[c];
        if r == NONE || !river[r] {
            continue;
        }
        if river[c] {
            if levels[c] < levels[r] {
                levels[r] = levels[c];
            }
        } else if own[c] == LAKE && level[c] < levels[r] {
            levels[r] = level[c];
        }
    }
    Some(levels)
}

/// Splits the river network into courses, each a list of columns from a
/// source or a confluence down to the next confluence, or to where it ends
/// in a lake, the sea or off the rectangle's edge, that column included.
/// They come in order of their first column, lower z and then lower x.
fn courses(
    receivers: &[usize],
    river: &[bool],
    control: &mut Control,
) -> Option<Vec<Vec<usize>>> {
    let n = receivers.len();
    let mut inflow = vec![0u8; n];
    for c in 0..n {
        control.tick()?;
        if river[c] && receivers[c] != NONE && river[receivers[c]] {
            let r = receivers[c];
            inflow[r] = inflow[r].saturating_add(1);
        }
    }
    let mut courses = Vec::new();
    for s in 0..n {
        control.tick()?;
        if !river[s] || inflow[s] == 1 {
            continue;
        }
        let mut course = vec![s];
        let mut c = s;
        loop {
            let r = receivers[c];
            if r == NONE {
                break;
            }
            course.push(r);
            if !river[r] || inflow[r] >= 2 {
                break;
            }
            c = r;
            control.tick()?;
        }
        courses.push(course);
    }
    Some(courses)
}

/// Returns the width and depth of a river of flow `flow`.
fn shape(flow: f64, settings: &Settings) -> (f64, f64) {
    let scaled = flow / REFERENCE_FLOW;
    let mut width = settings.river_width * power(scaled, settings.width_exponent);
    if width < settings.min_width {
        width = settings.min_width;
    }
    if width > settings.max_width {
        width = settings.max_width;
    }
    let depth = settings.river_depth * power(scaled, settings.depth_exponent);
    (width, depth)
}

/// Samples each course every half voxel along it, in the order of the
/// courses: through its columns' centres, smoothed and bent as [`course`]
/// says.
#[allow(clippy::too_many_arguments)]
fn sample(
    courses: &[Vec<usize>],
    river_levels: &[f64],
    level: &[f64],
    area: &[f64],
    river: &[bool],
    grid: Grid,
    settings: &Settings,
    origin: [i64; 2],
    control: &mut Control,
) -> Option<Vec<Point>> {
    let mut samples = Vec::new();
    for course in courses {
        let points: Vec<Point> = course
            .iter()
            .enumerate()
            .map(|(m, &c)| {
                let source = if river[c] {
                    c
                } else {
                    course[m.saturating_sub(1)]
                };
                let mut lowest = river_levels[source];
                if !river[c] && level[c] != f64::NEG_INFINITY && level[c] < lowest {
                    lowest = level[c];
                }
                Point {
                    x: (c % grid.w) as f64 + 0.5,
                    z: (c / grid.w) as f64 + 0.5,
                    level: lowest,
                    flow: area[source],
                }
            })
            .collect();
        let first = course[0];
        let points = course::shaped(
            &points,
            settings,
            (
                origin[0] + (first % grid.w) as i64,
                origin[1] + (first / grid.w) as i64,
            ),
        );
        for pair in points.windows(2) {
            control.tick()?;
            let (a, b) = (pair[0], pair[1]);
            let length = ((b.x - a.x) * (b.x - a.x) + (b.z - a.z) * (b.z - a.z)).sqrt();
            let mut steps = (length / SAMPLE_SPACING).ceil();
            if steps < 1.0 {
                steps = 1.0;
            }
            let steps = steps as usize;
            for m in 0..steps {
                let u = m as f64 / steps as f64;
                samples.push(Point {
                    x: a.x + (b.x - a.x) * u,
                    z: a.z + (b.z - a.z) * u,
                    level: a.level + (b.level - a.level) * u,
                    flow: a.flow + (b.flow - a.flow) * u,
                });
            }
        }
        if let Some(&end) = points.last() {
            samples.push(end);
        }
    }
    Some(samples)
}

/// Gives each column near a sample its nearest sample's level, flow, width
/// and depth, and carves its bed.
fn stamp(
    samples: &[Point],
    grid: Grid,
    settings: &Settings,
    (heights, level, own, flow): (&mut [f64], &mut [f64], &mut [u8], &mut [f64]),
    control: &mut Control,
) -> Option<()> {
    let n = heights.len();
    let mut best = vec![f64::INFINITY; n];
    let mut owner = vec![NONE; n];
    for (at, sample) in samples.iter().enumerate() {
        control.tick()?;
        let (width, _) = shape(sample.flow, settings);
        let half = width * 0.5;
        let reach = if half < LEAST_REACH {
            LEAST_REACH
        } else {
            half
        };
        let (x0, x1) = (
            (sample.x - reach).floor() as i64,
            (sample.x + reach).floor() as i64,
        );
        let (z0, z1) = (
            (sample.z - reach).floor() as i64,
            (sample.z + reach).floor() as i64,
        );
        for z in z0..=z1 {
            for x in x0..=x1 {
                let dx = x as f64 + 0.5 - sample.x;
                let dz = z as f64 + 0.5 - sample.z;
                let d2 = dx * dx + dz * dz;
                if d2 > reach * reach {
                    continue;
                }
                let Some(j) = grid.at(x, z) else {
                    continue;
                };
                if own[j] == SEA || own[j] == LAKE {
                    continue;
                }
                let closer = d2 < best[j]
                    || (d2 == best[j]
                        && owner[j] != NONE
                        && sample.flow > samples[owner[j]].flow);
                if closer {
                    best[j] = d2;
                    owner[j] = at;
                }
            }
        }
    }
    for j in 0..n {
        control.tick()?;
        let at = owner[j];
        if at == NONE {
            continue;
        }
        let sample = samples[at];
        let (width, depth) = shape(sample.flow, settings);
        let half = width * 0.5;
        let reach = if half < LEAST_REACH {
            LEAST_REACH
        } else {
            half
        } + 1.0;
        let bed = sample.level - depth * (1.0 - best[j] / (reach * reach));
        if bed < heights[j] {
            heights[j] = bed;
        }
        level[j] = sample.level;
        own[j] = RIVER;
        flow[j] = sample.flow;
    }
    Some(())
}

/// Seals the shores in 1/256 voxel: raises levees and lowers water, as the
/// module says, until no wet column's water meets a dry face neighbour
/// lower than it.
fn seal(
    surface: &mut [i32],
    water: &mut [i32],
    own: &mut [u8],
    grid: Grid,
    control: &mut Control,
) -> Option<()> {
    let n = surface.len();
    let levee = (LEVEE / fixed::HEIGHT) as i64;
    for i in 0..n {
        control.tick()?;
        if water[i] != NO_WATER {
            continue;
        }
        let mut need = i64::MIN;
        for step in &NEIGHBOURS[..4] {
            if let Some(j) = grid.near(i, *step)
                && water[j] != NO_WATER
                && i64::from(water[j]) > need
            {
                need = i64::from(water[j]);
            }
        }
        if need > i64::from(surface[i]) && need - i64::from(surface[i]) <= levee {
            surface[i] = need as i32;
        }
    }
    let mut queue: VecDeque<usize> = (0..n).filter(|&i| water[i] != NO_WATER).collect();
    while let Some(c) = queue.pop_front() {
        control.tick()?;
        if water[c] == NO_WATER {
            continue;
        }
        let mut low = water[c];
        for step in &NEIGHBOURS[..4] {
            if let Some(j) = grid.near(c, *step)
                && water[j] == NO_WATER
                && surface[j] < low
            {
                low = surface[j];
            }
        }
        if low < water[c] {
            water[c] = low;
            if water[c] <= surface[c] {
                water[c] = NO_WATER;
                own[c] = NO_KIND;
                for step in &NEIGHBOURS[..4] {
                    if let Some(j) = grid.near(c, *step)
                        && water[j] != NO_WATER
                    {
                        queue.push_back(j);
                    }
                }
            }
        }
    }
    Some(())
}

/// What [`nearest`] gives, per column.
struct Nearest {
    level: Vec<i32>,
    kind: Vec<u8>,
    distance: Vec<i32>,
    shield: Vec<[i32; 2]>,
}

/// The chamfer's weights: a face and a diagonal, in thirds of a voxel.
const FACE: u16 = 3;
const DIAGONAL: u16 = 4;

/// A distance no source reaches.
const FAR: u16 = u16::MAX / 2;

/// Works out each column's distance to the nearest wet column by a 3-4
/// chamfer, with the kind and level of that water, and its cave shield.
/// `fill_sea` is the floor's surface and the sea's level beyond the
/// rectangle where it's under the sea.
fn nearest(
    surface: &[i32],
    water: &[i32],
    own: &[u8],
    grid: Grid,
    fill_sea: Option<(i32, i32)>,
    control: &mut Control,
) -> Option<Nearest> {
    let cap = fixed::DISTANCE_TO_WATER_CAP as u16;
    // A ring of the sea's columns around the rectangle wide enough that
    // none lies nearer than the cap beyond it.
    let pad = match fill_sea {
        Some(_) => 9usize,
        None => 0,
    };
    let (pw, ph) = (grid.w + 2 * pad, grid.h + 2 * pad);
    let padded = Grid { w: pw, h: ph };
    let size = pw * ph;
    let mut distance = vec![FAR; size];
    let mut level = vec![NO_WATER; size];
    let mut kind = vec![NO_KIND; size];
    let inside = |p: usize| -> Option<usize> {
        let (x, z) = (p % pw, p / pw);
        (x >= pad && z >= pad && x < pad + grid.w && z < pad + grid.h)
            .then(|| (z - pad) * grid.w + (x - pad))
    };
    for p in 0..size {
        control.tick()?;
        match inside(p) {
            Some(i) if water[i] != NO_WATER => {
                distance[p] = 0;
                level[p] = water[i];
                kind[p] = own[i];
            }
            Some(_) => {}
            None => {
                if let Some((_, sea)) = fill_sea {
                    distance[p] = 0;
                    level[p] = sea;
                    kind[p] = SEA;
                }
            }
        }
    }
    let forward = [
        (-1, 0, FACE),
        (-1, -1, DIAGONAL),
        (0, -1, FACE),
        (1, -1, DIAGONAL),
    ];
    let backward = [
        (1, 0, FACE),
        (1, 1, DIAGONAL),
        (0, 1, FACE),
        (-1, 1, DIAGONAL),
    ];
    for (steps, ascending) in [(forward, true), (backward, false)] {
        for k in 0..size {
            control.tick()?;
            let p = if ascending { k } else { size - 1 - k };
            for (dx, dz, weight) in steps {
                if let Some(q) = padded.near(p, (dx, dz)) {
                    let d = distance[q].saturating_add(weight);
                    if d < distance[p] {
                        distance[p] = d;
                        level[p] = level[q];
                        kind[p] = kind[q];
                    }
                }
            }
        }
    }
    let n = grid.w * grid.h;
    let mut out = Nearest {
        level: vec![NO_WATER; n],
        kind: vec![NO_KIND; n],
        distance: vec![fixed::BEYOND_THE_CAP; n],
        shield: vec![[NO_WATER, NO_WATER]; n],
    };
    let reach = 2 * i64::from(DIAGONAL);
    let drop = SHIELD_VOXELS.saturating_mul(256);
    for i in 0..n {
        control.tick()?;
        let (x, z) = (i % grid.w, i / grid.w);
        let p = (z + pad) * pw + (x + pad);
        if distance[p] <= cap {
            out.distance[i] = i32::from(distance[p]);
            out.level[i] = level[p];
            out.kind[i] = kind[p];
        }
        // A wet column within 2 columns is within 8 thirds.
        if i64::from(distance[p]) <= reach {
            let mut lowest = i32::MAX;
            let mut highest = i32::MIN;
            let mut any = false;
            for dz in -SHIELD_COLUMNS..=SHIELD_COLUMNS {
                for dx in -SHIELD_COLUMNS..=SHIELD_COLUMNS {
                    let (cx, cz) = (x as i64 + dx, z as i64 + dz);
                    let (ground, top) = match grid.at(cx, cz) {
                        Some(j) if water[j] != NO_WATER => (surface[j], water[j]),
                        Some(_) => continue,
                        None => match fill_sea {
                            Some(beyond) => beyond,
                            None => continue,
                        },
                    };
                    any = true;
                    if ground < lowest {
                        lowest = ground;
                    }
                    if top > highest {
                        highest = top;
                    }
                }
            }
            if any {
                out.shield[i] =
                    [lowest.saturating_sub(drop), highest.saturating_add(drop)];
            }
        }
    }
    Some(out)
}

/// Returns the kept encoding of the change `change` over the `size`
/// rectangle's columns: the counts along x and z, then the change as one
/// plane laid out as a `bvw:column-planes` plane is, in rows along x, each
/// value a zigzag LEB128 varint of its difference from its left neighbour,
/// a row's first from the first of the row above, and the plane's first as
/// it is.
pub fn encode(size: [usize; 2], change: &[i32]) -> Vec<u8> {
    encode_plane(size, change)
}

/// Returns the size and change that [`encode`] wrote as `bytes`, or none
/// where they end early, have bytes left over, hold a value outside an
/// `i32`, or a size of 0.
pub fn decode(bytes: &[u8]) -> Option<([usize; 2], Vec<i32>)> {
    decode_plane(bytes)
}
