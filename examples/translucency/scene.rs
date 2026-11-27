//! The world of the example
//!
//! This module builds the world of the example, a Gothic cathedral after
//! Cologne on a bank above a river, with a tree on a rock ledge over the
//! water and a row of lone blocks on the square, and names the places to
//! look from.
//!
//! The cathedral runs along x, with its west front at x = 0 facing the
//! square, and its apse at the east end, about x = 120. The river runs along
//! x on the south side, where z is larger. The open floor of the bank is at
//! y = 0, and the water lies a few voxels lower.
//!
//! Every voxel is a pure function of its position, as light needs. The
//! cathedral, the ledge and the tree are worked out once into a grid of
//! voxels around them. The ground, the river and the hills come from a
//! function of position everywhere else. The ground stays flat round the
//! cathedral and along the river, so that no hill hides a place, and hills
//! with trees on them rise beyond.

use std::sync::LazyLock;

use bevy::prelude::*;
use bevy_voxel_world::prelude::*;

// Materials.
pub const GRASS: u8 = 0;
pub const DIRT: u8 = 1;
pub const ROCK: u8 = 2;
pub const DARK_STONE: u8 = 3;
pub const SANDSTONE: u8 = 4;
pub const LEAD: u8 = 5;
pub const PAVING: u8 = 6;
pub const WHITE_MARBLE: u8 = 7;
pub const DARK_MARBLE: u8 = 8;
pub const BARK: u8 = 9;
pub const LEAVES: u8 = 10;
pub const WATER: u8 = 11;
pub const CLEAR_GLASS: u8 = 12;
pub const RED_GLASS: u8 = 13;
pub const BLUE_GLASS: u8 = 14;
pub const GREEN_GLASS: u8 = 15;
pub const AMBER_GLASS: u8 = 16;
pub const PALE_GLASS: u8 = 17;
pub const LANTERN_ROOF: u8 = 18;
pub const DOOR: u8 = 19;
pub const SAND: u8 = 20;
/// The hanging lamps of the nave and the towers, lit at night.
pub const HANGING_LAMP: u8 = 21;
/// The lamp inside red glass by the high altar, lit day and night.
pub const SANCTUARY_LAMP: u8 = 22;

/// The stained glass of the windows: four colours and a pale white.
pub const STAINED: [u8; 5] =
    [RED_GLASS, BLUE_GLASS, GREEN_GLASS, AMBER_GLASS, PALE_GLASS];

/// The texture of the example, and how many tiles it holds.
pub const TEXTURE: &str = "translucency_texture.png";
pub const TILE_COUNT: u32 = 24;

// Tiles of `TEXTURE`, from the top. Most materials have a tile of their own,
// at the index of the material plus 1. Grass takes tile 0 for its top and
// tile 1 for its sides.
const TILE_GRASS_TOP: u32 = 0;
const TILE_GRASS_SIDE: u32 = 1;

/// The tiles of the top, sides and bottom of a material.
pub fn texture_indices(material: u8) -> [u32; 3] {
    match material {
        GRASS => [TILE_GRASS_TOP, TILE_GRASS_SIDE, DIRT as u32 + 1],
        material => [material as u32 + 1; 3],
    }
}

// --- Places -------------------------------------------------------------------

/// A place to look from, each showing some settings at work.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Place {
    Nave,
    Crossing,
    WestFront,
    Tree,
    RiverAisle,
    SanctuaryLamp,
    FromAfar,
    Blocks,
}

impl Place {
    pub const ALL: [Place; 8] = [
        Place::Nave,
        Place::Crossing,
        Place::WestFront,
        Place::Tree,
        Place::RiverAisle,
        Place::SanctuaryLamp,
        Place::FromAfar,
        Place::Blocks,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Place::Nave => "Nave",
            Place::Crossing => "Crossing",
            Place::WestFront => "West front",
            Place::Tree => "Tree",
            Place::RiverAisle => "River aisle",
            Place::SanctuaryLamp => "Sanctuary lamp",
            Place::FromAfar => "From afar",
            Place::Blocks => "Blocks",
        }
    }

    /// The number key that moves the camera here.
    pub fn key(self) -> usize {
        Place::ALL
            .iter()
            .position(|place| *place == self)
            .unwrap_or(0)
            + 1
    }

    /// Where the camera stands, and what it looks at.
    pub fn view(self) -> (Vec3, Vec3) {
        let (eye, target) = match self {
            // From the west end of the nave, across the arcade at the floor
            // of the north aisle, where each window lays a band of its colour
            // in a lit world.
            Place::Nave => ([8.0, 5.0, 5.0], [38.0, 1.0, -13.0]),
            // From the floor of the crossing, up the lantern to its roof of
            // amber glass, through which direct sky falls to the floor.
            Place::Crossing => ([71.0, 2.0, 5.0], [86.0, 40.0, -2.0]),
            // From the square: the towers, the spires, the portal and the
            // rose. By day the windows look dark from outside.
            Place::WestFront => ([-150.0, 14.0, 0.0], [0.0, 60.0, 0.0]),
            // From over the river: the tree on its ledge, the shade under its
            // canopy and under the ledge, and the water below.
            Place::Tree => ([8.0, 8.0, 82.0], [40.0, 4.0, 50.0]),
            // Inside the south aisle, by its windows of clear glass, looking
            // out at the river and the tree.
            Place::RiverAisle => ([42.5, 6.5, 10.0], [40.0, 8.0, 50.0]),
            // In the choir, at the sanctuary lamp on the high altar.
            Place::SanctuaryLamp => ([94.0, 6.0, 7.0], [108.0, 3.0, -1.0]),
            // Across the river and far off: the cathedral and the tree.
            Place::FromAfar => ([-70.0, 50.0, 200.0], [55.0, 35.0, 0.0]),
            // On the square, at the row of lone blocks of each material.
            Place::Blocks => ([-25.0, 2.3, 12.5], [-20.0, 0.4, 18.0]),
        };
        (Vec3::from_array(eye), Vec3::from_array(target))
    }
}

// --- The ground, the river and the hills -------------------------------------

/// The near bank of the river, at the south side of the cathedral.
const RIVER_NEAR: i32 = 46;
/// The far bank.
const RIVER_FAR: i32 = 82;
/// The top voxel of the water.
const WATER_TOP: i32 = -6;
/// The top voxel of the bed of the river.
const RIVER_BED: i32 = -14;
/// Below this, everything is rock.
pub const BEDROCK: i32 = -24;

/// The corners of the flat ground round the cathedral, the square and the
/// view of the west front, as the least and most x and z. Hills rise outside
/// it, so that none hides a place.
const FLAT_MIN: IVec2 = IVec2::new(-190, -70);
const FLAT_MAX: IVec2 = IVec2::new(170, RIVER_NEAR);
/// How far the flat ground reaches from the river on each side.
const FLAT_NEAR_RIVER: i32 = RIVER_NEAR - 10;
const FLAT_FAR_RIVER: i32 = RIVER_FAR + 30;
/// How far from the flat ground the hills take to rise to their full height.
const HILL_RAMP: f32 = 60.0;
/// The most a hill rises above the flat ground.
const HILL_HEIGHT: f32 = 36.0;
/// How many voxels the far bank takes to shelve up from the water to the
/// ground, one voxel a step, so that a swimmer can climb out there.
const BEACH: i32 = 5;
/// The trees on the hills stand one to a square cell this many voxels wide,
/// in some cells.
const TREE_CELL: i32 = 20;

/// The voxel of the ground and the river at `p`, away from the cathedral.
fn terrain(p: IVec3) -> WorldVoxel {
    if p.y < BEDROCK {
        return WorldVoxel::Solid(ROCK);
    }
    if (RIVER_NEAR..RIVER_FAR).contains(&p.z) {
        return match p.y {
            y if y < RIVER_BED => WorldVoxel::Solid(ROCK),
            RIVER_BED => WorldVoxel::Solid(SAND),
            y if y <= WATER_TOP => WorldVoxel::Solid(WATER),
            _ => WorldVoxel::Air,
        };
    }
    let beach = p.z - RIVER_FAR;
    if (0..BEACH).contains(&beach) {
        return match p.y - (WATER_TOP + beach) {
            above if above > 0 => WorldVoxel::Air,
            sand if sand > -3 => WorldVoxel::Solid(SAND),
            _ => WorldVoxel::Solid(ROCK),
        };
    }
    let top = ground_top(p.x, p.z);
    if p.y > top {
        return tree(p).map_or(WorldVoxel::Air, WorldVoxel::Solid);
    }
    // The near bank is rock under its grass where it drops to the river. The
    // rocky patches of the hills are rock to the top.
    let cliff = (RIVER_NEAR - 3..RIVER_NEAR).contains(&p.z);
    let rocky = rocky(p.x, p.z, top);
    WorldVoxel::Solid(match top - p.y {
        0 if !rocky => GRASS,
        1..=3 if !rocky && !cliff => DIRT,
        _ => ROCK,
    })
}

/// The top solid voxel of the ground at x and z, away from the river: -1 on
/// the flat ground, and up to [`HILL_HEIGHT`] higher on the hills.
fn ground_top(x: i32, z: i32) -> i32 {
    let rise = hill_rise(x, z);
    if rise <= 0.0 {
        return -1;
    }
    let height = smoothstep(0.3, 0.9, hill_noise(x, z)) * HILL_HEIGHT;
    -1 + (rise * height).round() as i32
}

/// How far the hills at x and z have risen, from 0 on the flat ground to 1
/// at [`HILL_RAMP`] from it.
fn hill_rise(x: i32, z: i32) -> f32 {
    let outside = (FLAT_MIN - IVec2::new(x, z))
        .max(IVec2::new(x, z) - FLAT_MAX)
        .max(IVec2::ZERO)
        .as_vec2()
        .length();
    let from_river = (FLAT_NEAR_RIVER - z).max(z - FLAT_FAR_RIVER).max(0);
    smoothstep(0.0, HILL_RAMP, outside.min(from_river as f32))
}

/// Noise from 0 to 1 that changes over about 150 voxels, with smaller
/// bumps on it, from which the hills rise.
fn hill_noise(x: i32, z: i32) -> f32 {
    let (x, z) = (x as f32, z as f32);
    0.6 * value_noise(x / 150.0, z / 150.0, 1)
        + 0.3 * value_noise(x / 50.0, z / 50.0, 2)
        + 0.1 * value_noise(x / 17.0, z / 17.0, 3)
}

/// Whether the ground at x and z, with its top at `top`, is bare rock: the
/// tops of the highest hills, and patches on their sides.
fn rocky(x: i32, z: i32, top: i32) -> bool {
    let rise = top + 1;
    rise > 24 || (rise > 6 && value_noise(x as f32 / 12.0, z as f32 / 12.0, 4) > 0.62)
}

/// The material of the tree at `p` above the ground, if a tree on the hills
/// stands there. Each cell of [`TREE_CELL`] voxels holds at most one tree,
/// kept far enough inside the cell that its canopy never leaves it, so a
/// voxel needs to ask only the tree of its own cell.
fn tree(p: IVec3) -> Option<u8> {
    let cell = IVec2::new(p.x, p.z).div_euclid(IVec2::splat(TREE_CELL));
    let seed = |n| hash(IVec3::new(cell.x, n, cell.y));
    if seed(10) > 0.4 {
        return None;
    }
    let inner = (TREE_CELL - 10) as f32;
    let at = cell * TREE_CELL
        + IVec2::new(5 + (seed(11) * inner) as i32, 5 + (seed(12) * inner) as i32);
    let ground = ground_top(at.x, at.y);
    if hill_rise(at.x, at.y) < 0.5 || rocky(at.x, at.y, ground) {
        return None;
    }
    let trunk = 4 + (seed(13) * 3.0) as i32;
    let from_base = p - IVec3::new(at.x, ground + 1, at.y);
    if from_base.x == 0 && from_base.z == 0 && (0..trunk).contains(&from_base.y) {
        return Some(BARK);
    }
    let canopy = (from_base.as_vec3() - Vec3::new(0.0, trunk as f32 + 0.5, 0.0))
        / Vec3::new(3.5, 3.0, 3.5);
    (canopy.length_squared() < 1.0 + 0.25 * (hash(p) - 0.5)).then_some(LEAVES)
}

/// Smooth noise from 0 to 1 over a grid of cells one unit wide, a different
/// pattern for each `seed`.
fn value_noise(x: f32, z: f32, seed: i32) -> f32 {
    let (cell_x, cell_z) = (x.floor(), z.floor());
    let ease = |t: f32| t * t * (3.0 - 2.0 * t);
    let (along_x, along_z) = (ease(x - cell_x), ease(z - cell_z));
    let corner =
        |dx: i32, dz: i32| hash(IVec3::new(cell_x as i32 + dx, seed, cell_z as i32 + dz));
    let near = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * along_x;
    let far = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * along_x;
    near + (far - near) * along_z
}

/// 0 below `low`, 1 above `high`, and an S-curve between.
fn smoothstep(low: f32, high: f32, x: f32) -> f32 {
    let t = ((x - low) / (high - low)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// --- The grid around the cathedral --------------------------------------------

/// The corner of the grid with the least x, y and z, and its size.
const GRID_MIN: IVec3 = IVec3::new(-48, -4, -48);
const GRID_SIZE: IVec3 = IVec3::new(176, 140, 112);

/// A voxel of the grid: 0 for the ground or the river, 1 for air, and a
/// material plus 2 for a solid voxel.
type Cell = u8;
const GROUND: Cell = 0;
const AIR: Cell = 1;

fn solid(material: u8) -> Cell {
    material + 2
}

fn grid_index(p: IVec3) -> Option<usize> {
    let local = p - GRID_MIN;
    if local.cmplt(IVec3::ZERO).any() || local.cmpge(GRID_SIZE).any() {
        return None;
    }
    Some((local.x + GRID_SIZE.x * (local.y + GRID_SIZE.y * local.z)) as usize)
}

/// The cathedral, the ledge and the tree, worked out once.
static GRID: LazyLock<Vec<Cell>> = LazyLock::new(build_grid);

/// Returns the voxel of the world at `p`.
pub fn voxel(p: IVec3) -> WorldVoxel {
    match grid_index(p).map(|index| GRID[index]) {
        None | Some(GROUND) => terrain(p),
        Some(AIR) => WorldVoxel::Air,
        Some(cell) => WorldVoxel::Solid(cell - 2),
    }
}

fn build_grid() -> Vec<Cell> {
    let count = (GRID_SIZE.x * GRID_SIZE.y * GRID_SIZE.z) as usize;
    let points = || {
        (0..GRID_SIZE.z).flat_map(|z| {
            (0..GRID_SIZE.y).flat_map(move |y| {
                (0..GRID_SIZE.x).map(move |x| GRID_MIN + IVec3::new(x, y, z))
            })
        })
    };
    let inside: Vec<bool> = points().map(interior).collect();
    debug_assert_eq!(inside.len(), count);
    let is_inside = |p: IVec3| grid_index(p).is_some_and(|index| inside[index]);
    points()
        .zip(&inside)
        .map(|(p, &open)| {
            if let Some(material) = furnishing(p) {
                return solid(material);
            }
            if open {
                return AIR;
            }
            if let Some(window) = window(p) {
                return match window {
                    Window::Glass(material) => solid(material),
                    Window::Opening => AIR,
                };
            }
            if let Some(material) = structure(p) {
                // The faces seen from inside are pale sandstone.
                let beside_inside = [
                    IVec3::X,
                    IVec3::NEG_X,
                    IVec3::Y,
                    IVec3::NEG_Y,
                    IVec3::Z,
                    IVec3::NEG_Z,
                ]
                .into_iter()
                .any(|step| is_inside(p + step));
                return solid(if beside_inside { SANDSTONE } else { material });
            }
            if p.y == -1 && is_inside(p + IVec3::Y) {
                return solid(floor(p));
            }
            if let Some(cell) = outside(p) {
                return cell;
            }
            GROUND
        })
        .collect()
}

// --- Shapes -------------------------------------------------------------------

/// The distance of the centre of the voxel at `i` from `centre`.
fn from(i: i32, centre: f32) -> f32 {
    (i as f32 + 0.5 - centre).abs()
}

/// Whether a point `across` from the middle of a pointed arch of half width
/// `half`, at `height`, is under the arch, which rises straight to `spring`
/// and then curves to a point.
///
/// Each side of the arch is an arc whose centre lies on the springing line at
/// the other side, so the arch rises by about 1.7 times its half width above
/// the springing line: an arch of half width 4 springing at 10 has its point
/// at about 16.9.
fn under_arch(across: f32, height: f32, half: f32, spring: f32) -> bool {
    if across >= half {
        return false;
    }
    let up = height - spring;
    up < 0.0 || (across + half).powi(2) + up * up < (2.0 * half).powi(2)
}

/// The height of the point of a pointed arch of half width `half`, above its
/// springing line.
fn arch_rise(half: f32) -> f32 {
    3f32.sqrt() * half
}

/// Whether `(a, b)`, from the centre of an octagon, lies inside it, the
/// octagon reaching `radius` along both axes.
fn in_octagon(a: f32, b: f32, radius: f32) -> bool {
    let (a, b) = (a.abs(), b.abs());
    a.max(b) < radius && a + b < radius * 1.3
}

/// A small hash of a position, between 0 and 1.
fn hash(p: IVec3) -> f32 {
    let mut n = (p.x as u32).wrapping_mul(374_761_393)
        ^ (p.y as u32).wrapping_mul(668_265_263)
        ^ (p.z as u32).wrapping_mul(2_147_483_647);
    n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
    ((n ^ (n >> 16)) & 0xFFFF) as f32 / 65_535.0
}

// --- The plan of the cathedral ------------------------------------------------

/// The middle of the cathedral along z, between z = -1 and z = 0.
const AXIS: f32 = 0.0;
/// The west front is 3 thick, and the nave starts behind it.
const NAVE_START: i32 = 3;
/// The bays of the nave and the choir start at these x, each 10 long, with a
/// pier 3 thick at its start.
const NAVE_BAYS: [i32; 6] = [16, 26, 36, 46, 56, 66];
const CHOIR_BAYS: [i32; 2] = [90, 100];
/// The crossing, between the nave and the choir, 14 square.
const CROSSING: f32 = 83.0;
/// Where the choir ends and the apse begins, and the middle of the apse.
const APSE: i32 = 110;
const APSE_CENTRE: f32 = 110.0;

/// The distance from the axis of the voxel at `z`.
fn across(z: i32) -> f32 {
    from(z, AXIS)
}

/// The nave and the choir are 14 wide inside, with walls 2 thick.
const NAVE_HALF: f32 = 7.0;
/// The aisles are 7 wide inside, from 9 to 16 from the axis, with outer walls
/// from 16 to 18.
const AISLE_IN: f32 = 9.0;
const AISLE_OUT: f32 = 16.0;
const WALLS_OUT: f32 = 18.0;
/// The high vault springs at 30 and peaks at about 42; the high walls stand
/// to 44 and the roofs above them.
const VAULT_SPRING: f32 = 30.0;
const HIGH_WALLS: i32 = 44;
/// The aisle vaults spring at 12 and peak at about 18; the aisle walls stand
/// to 20, under a lean-to roof rising to 26 at the nave walls.
const AISLE_SPRING: f32 = 12.0;
const AISLE_WALLS: f32 = 20.0;
const AISLE_ROOF_TOP: f32 = 26.0;
/// The transept arms end 38 from the axis.
const TRANSEPT_END: f32 = 38.0;
/// The lantern over the crossing stands to 64, under a pyramid of glass.
const LANTERN_WALLS: i32 = 64;
/// The towers of the west front are 16 square, beside the nave.
const TOWER_LENGTH: i32 = 16;
const TOWER_CENTRE: f32 = 15.0;
const TOWER_TOP: i32 = 64;
const BELFRY_TOP: i32 = 82;
const SPIRE_TOP: i32 = 132;

/// The distance from the middle of the transept along x.
fn from_crossing(x: i32) -> f32 {
    from(x, CROSSING)
}

/// The distance from the middle of the apse, measured to the side of its
/// polygon facing the point, and the index of that side from -2 to 2, 0
/// facing east. The apse is half of a decagon.
fn apse(x: i32, z: i32) -> (f32, i32) {
    let east = x as f32 + 0.5 - APSE_CENTRE;
    let south = z as f32 + 0.5 - AXIS;
    let angle = south.atan2(east);
    let step = std::f32::consts::PI / 5.0;
    let side = (angle / step).round().clamp(-2.0, 2.0);
    let radius = east.hypot(south);
    (radius * (angle - side * step).cos(), side as i32)
}

/// The height of the pyramid of glass on the lantern above a voxel `out`
/// from the middle of the crossing, in the larger of x and z.
fn lantern_roof(out: f32) -> i32 {
    LANTERN_WALLS + (9.0 - out).floor() as i32
}

/// Whether the voxel at `p` is open space inside the cathedral.
fn interior(p: IVec3) -> bool {
    let (x, y, z) = (p.x, p.y as f32 + 0.5, p.z);
    if p.y < 0 {
        return false;
    }
    let side = across(z);
    let transept = from_crossing(x);
    // The towers are hollow below their belfries.
    if (2..TOWER_LENGTH - 2).contains(&x)
        && (NAVE_HALF + 2.0..NAVE_HALF + 14.0).contains(&side)
        && p.y < TOWER_TOP - 2
    {
        return true;
    }
    // The nave and the choir, under a pointed vault, cut by the clerestory
    // windows as a groin vault is.
    let lunette = |centre| {
        from(x, centre) < WINDOW_HALF && y < CLERESTORY_SPRING + arch_rise(WINDOW_HALF)
    };
    if (NAVE_START..APSE).contains(&x)
        && side < NAVE_HALF
        && (under_arch(side, y, NAVE_HALF, VAULT_SPRING)
            || clerestory_bay(x).is_some_and(|(centre, _)| lunette(centre)))
    {
        return true;
    }
    // The aisles, under vaults of their own.
    if (TOWER_LENGTH..APSE).contains(&x) && (AISLE_IN..AISLE_OUT).contains(&side) {
        let middle = (AISLE_IN + AISLE_OUT) / 2.0;
        if under_arch((side - middle).abs(), y, 3.5, AISLE_SPRING) {
            return true;
        }
    }
    // The arcades between the nave and the aisles.
    if (NAVE_HALF..AISLE_IN).contains(&side) {
        if let Some(start) = bay_of(x) {
            let centre = start as f32 + 6.5;
            if under_arch(from(x, centre), y, 3.5, 10.0) {
                return true;
            }
        }
    }
    // The transept, under a vault running north to south.
    if transept < NAVE_HALF && side < TRANSEPT_END - 2.0 {
        if under_arch(transept, y, NAVE_HALF, VAULT_SPRING) {
            return true;
        }
        // The end windows cut the vault too.
        if transept < 4.0 && side > TRANSEPT_END - 6.0 && y < 30.0 + arch_rise(4.0) {
            return true;
        }
    }
    // The crossing opens up into the lantern, to the glass roof.
    if transept < NAVE_HALF && side < NAVE_HALF {
        return p.y < lantern_roof(transept.max(side));
    }
    // The apse, under a half dome of pointed ribs.
    if x >= APSE {
        let (out, facing) = apse(x, z);
        if out < NAVE_HALF {
            let window = apse_window(x, z, facing);
            return under_arch(out, y, NAVE_HALF, VAULT_SPRING)
                || window.is_some_and(|(_, top)| y < top);
        }
    }
    false
}

/// The start of the bay of the nave or the choir that `x` lies in, past the
/// pier at the start of the bay.
fn bay_of(x: i32) -> Option<i32> {
    NAVE_BAYS
        .into_iter()
        .chain(CHOIR_BAYS)
        .find(|&start| (start + 3..start + 10).contains(&x))
}

/// The springing line of the clerestory windows.
const CLERESTORY_SPRING: f32 = 33.0;
/// The aisle and clerestory windows are 5 wide.
const WINDOW_HALF: f32 = 2.6;

/// The middle of the clerestory window of the bay that `x` lies in, and the
/// index of the bay.
fn clerestory_bay(x: i32) -> Option<(f32, usize)> {
    let start = bay_of(x)?;
    let index = NAVE_BAYS
        .into_iter()
        .chain(CHOIR_BAYS)
        .position(|bay| bay == start)?;
    Some((start as f32 + 6.5, index))
}

/// The window in the side of the apse at `(x, z)` facing `facing`, if any:
/// how far across it the voxel lies, and the top of its arch.
fn apse_window(x: i32, z: i32, facing: i32) -> Option<(f32, f32)> {
    let east = x as f32 + 0.5 - APSE_CENTRE;
    let south = z as f32 + 0.5 - AXIS;
    let step = std::f32::consts::PI / 5.0;
    let angle = facing as f32 * step;
    // Along the side, from its middle.
    let along = (south * angle.cos() - east * angle.sin()).abs();
    // The great east window is wider than the others.
    let half = if facing == 0 { 2.0 } else { 1.5 };
    if along >= half {
        return None;
    }
    Some((along, 30.0 + arch_rise(half)))
}

/// The solid voxels of the outside of the cathedral, before the space inside
/// is carved out of them: the walls, the roofs, the towers and the
/// buttresses.
fn structure(p: IVec3) -> Option<u8> {
    let (x, y, z) = (p.x, p.y, p.z);
    if y < 0 {
        return None;
    }
    let yf = y as f32 + 0.5;
    let side = across(z);
    let transept = from_crossing(x);
    // The towers of the west front.
    if (0..TOWER_LENGTH).contains(&x) && (NAVE_HALF..NAVE_HALF + 16.0).contains(&side) {
        return tower(x, y, side);
    }
    // The nave and the choir, to the high walls and the pitched roof.
    if (0..APSE).contains(&x) && side < AISLE_IN {
        if y < HIGH_WALLS {
            return Some(DARK_STONE);
        }
        if yf < HIGH_WALLS as f32 + (10.0 - side) {
            return Some(LEAD);
        }
    }
    // The transept, roofed the other way.
    if transept < AISLE_IN && side < TRANSEPT_END {
        if y < HIGH_WALLS {
            return Some(DARK_STONE);
        }
        if yf < HIGH_WALLS as f32 + (10.0 - transept) {
            return Some(LEAD);
        }
    }
    // The lantern over the crossing.
    if transept < AISLE_IN && side < AISLE_IN && y < lantern_roof(transept.max(side)) {
        return Some(DARK_STONE);
    }
    // The aisles, under lean-to roofs.
    if (TOWER_LENGTH..APSE + 2).contains(&x) && (AISLE_IN..WALLS_OUT).contains(&side) {
        let roof = AISLE_WALLS
            + (WALLS_OUT - side) / (WALLS_OUT - AISLE_IN)
                * (AISLE_ROOF_TOP - AISLE_WALLS);
        if yf < roof - 1.0 {
            return Some(DARK_STONE);
        }
        if yf < roof + 1.0 {
            return Some(LEAD);
        }
    }
    // The apse, under a roof of lead.
    if x >= APSE {
        let (out, _) = apse(x, z);
        if out < AISLE_IN {
            if y < HIGH_WALLS {
                return Some(DARK_STONE);
            }
            if yf < HIGH_WALLS as f32 + (10.0 - out) {
                return Some(LEAD);
            }
        }
    }
    buttress(x, y, side)
}

/// The voxels of a tower, its belfry and its spire, `side` from the axis.
fn tower(x: i32, y: i32, side: f32) -> Option<u8> {
    let a = x as f32 + 0.5 - TOWER_LENGTH as f32 / 2.0;
    let b = side - TOWER_CENTRE;
    if y < TOWER_TOP {
        return Some(DARK_STONE);
    }
    if y < BELFRY_TOP {
        // An octagonal belfry, hollow, with a tall opening in each side.
        if !in_octagon(a, b, 7.5) {
            // Pinnacles on the corners of the tower.
            let corner = a.abs() > 6.0 && b.abs() > 6.0;
            return (corner && y < TOWER_TOP + 10).then_some(DARK_STONE);
        }
        let hollow = in_octagon(a, b, 5.5);
        let opening = (y > TOWER_TOP + 3 && y < BELFRY_TOP - 3)
            && (a.abs() < 1.0 || b.abs() < 1.0 || (a.abs() - b.abs()).abs() < 1.0);
        return (!hollow && !opening).then_some(DARK_STONE);
    }
    if y < SPIRE_TOP {
        // A spire tapering to a point.
        let rise = (y - BELFRY_TOP) as f32 / (SPIRE_TOP - BELFRY_TOP) as f32;
        let radius = 7.5 * (1.0 - rise) + 0.6;
        return in_octagon(a, b, radius).then_some(DARK_STONE);
    }
    None
}

/// The buttresses along the aisles, `side` from the axis: a pier outside
/// each pier of the arcade, with a pinnacle on top, and a flying buttress
/// over the aisle roof to the high wall.
fn buttress(x: i32, y: i32, side: f32) -> Option<u8> {
    let start = NAVE_BAYS
        .into_iter()
        .chain(CHOIR_BAYS)
        .chain([APSE])
        .find(|&start| (start..start + 2).contains(&x))?;
    let yf = y as f32 + 0.5;
    // The pier, beside the outer wall of the aisle.
    if (WALLS_OUT..WALLS_OUT + 4.0).contains(&side) && y < 30 {
        return Some(DARK_STONE);
    }
    // Its pinnacle.
    if (WALLS_OUT + 1.0..WALLS_OUT + 3.0).contains(&side) && (30..34).contains(&y) {
        return Some(DARK_STONE);
    }
    if (WALLS_OUT + 1.0..WALLS_OUT + 2.0).contains(&side)
        && x == start
        && (34..38).contains(&y)
    {
        return Some(DARK_STONE);
    }
    // The flying buttress, from the top of the pier to the high wall, over
    // the aisle roof.
    if (AISLE_IN..WALLS_OUT + 1.0).contains(&side) && start != APSE {
        let top = 38.0 - (side - AISLE_IN) * (8.0 / (WALLS_OUT + 1.0 - AISLE_IN));
        if (top - 2.0..top).contains(&yf) {
            return Some(DARK_STONE);
        }
    }
    None
}

/// What a window puts at a voxel: a pane of glass, or the opening beside the
/// pane in a wall 2 thick.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Window {
    Glass(u8),
    Opening,
}

/// Returns the glass or the opening of a window at `p`, if any.
fn window(p: IVec3) -> Option<Window> {
    let (x, y, z) = (p.x, p.y, p.z);
    let yf = y as f32 + 0.5;
    let side = across(z);
    let transept = from_crossing(x);
    let south = z >= 0;
    let pane = |outer: bool, glass: u8| {
        Some(if outer {
            Window::Glass(glass)
        } else {
            Window::Opening
        })
    };
    // The aisle windows, one per bay in each outer wall.
    if (AISLE_OUT..WALLS_OUT).contains(&side) {
        if let Some((centre, bay)) = clerestory_bay(x) {
            if yf > 4.0 && under_arch(from(x, centre), yf, WINDOW_HALF, 11.0) {
                let outer = side >= AISLE_OUT + 1.0;
                return pane(outer, aisle_glass(bay, south));
            }
        }
    }
    // The clerestory, above the aisle roofs.
    if (NAVE_HALF..AISLE_IN).contains(&side) && (0..APSE).contains(&x) {
        if let Some((centre, _)) = clerestory_bay(x) {
            if yf > 27.0
                && under_arch(from(x, centre), yf, WINDOW_HALF, CLERESTORY_SPRING)
            {
                let outer = side >= NAVE_HALF + 1.0;
                return pane(outer, mosaic(p));
            }
        }
    }
    // A tall window at each end of the transept, with a mullion down its
    // middle.
    if (TRANSEPT_END - 2.0..TRANSEPT_END).contains(&side)
        && transept < 4.0
        && yf > 6.0
        && under_arch(transept, yf, 4.0, 30.0)
    {
        if transept < 0.5 {
            return None;
        }
        let outer = side >= TRANSEPT_END - 1.0;
        return pane(outer, mosaic(p));
    }
    // The lantern, with two lancets of amber glass in each side.
    if transept < AISLE_IN && side < AISLE_IN && transept.max(side) >= NAVE_HALF {
        let along = if transept >= NAVE_HALF {
            side
        } else {
            transept
        };
        let out = transept.max(side);
        if (52..61).contains(&y) && (along - 3.5).abs() < 1.5 {
            return pane(out >= NAVE_HALF + 1.0, LANTERN_ROOF);
        }
    }
    // The pyramid of glass roofing the lantern.
    if transept < AISLE_IN && side < AISLE_IN && y == lantern_roof(transept.max(side)) {
        return Some(Window::Glass(LANTERN_ROOF));
    }
    // The windows of the apse, round the great east window.
    if x >= APSE {
        let (out, facing) = apse(x, z);
        if (NAVE_HALF..AISLE_IN).contains(&out) && yf > 6.0 {
            if let Some((_, top)) = apse_window(x, z, facing) {
                if yf < top {
                    return pane(out >= NAVE_HALF + 1.0, mosaic(p));
                }
            }
        }
    }
    // A tall window in the west and outer faces of each tower, and a door
    // in its west face.
    if (0..TOWER_LENGTH).contains(&x) && (NAVE_HALF..NAVE_HALF + 16.0).contains(&side) {
        let west = (from(x, 0.0) < 2.0).then_some((side - TOWER_CENTRE).abs());
        let outer =
            (side >= NAVE_HALF + 14.0).then_some(from(x, TOWER_LENGTH as f32 / 2.0));
        if let Some(across) = west {
            if under_arch(across, yf, 2.0, 6.0) {
                return Some(if x == 1 {
                    Window::Glass(DOOR)
                } else {
                    Window::Opening
                });
            }
        }
        if let Some(across) = west.or(outer) {
            if yf > 18.0 && under_arch(across, yf, WINDOW_HALF, 40.0) {
                let pane = if west.is_some() {
                    x == 0
                } else {
                    side >= NAVE_HALF + 15.0
                };
                return Some(if pane {
                    Window::Glass(mosaic(p))
                } else {
                    Window::Opening
                });
            }
        }
        return None;
    }
    // The west front: the rose between the towers, and the portal below it.
    if (0..NAVE_START).contains(&x) && side < NAVE_HALF {
        let rose = (yf - ROSE_HEIGHT).hypot(side);
        if rose < 6.0 {
            return match x {
                1 => Some(Window::Glass(rose_glass(rose, yf, z))),
                _ => Some(Window::Opening),
            };
        }
        if under_arch(side, yf, 4.0, 9.0) {
            return Some(if x == 2 {
                Window::Glass(DOOR)
            } else {
                Window::Opening
            });
        }
    }
    None
}

/// The height of the middle of the rose window.
const ROSE_HEIGHT: f32 = 29.0;

/// The glass of the aisle window of bay `bay`, on the south side or the
/// north. Each window is all one colour, so it lays a band of it on the
/// floor. Two windows on the river side have clear glass, to see the river
/// and the tree through.
///
/// A pane of pale white glass would undo the band. At the default sky reach,
/// sky light loses a level only every second voxel it spreads, while the
/// pale filter of a coloured pane holds its weak components back by about 4
/// levels. So white light through a pale pane beside the coloured ones
/// reaches the floor in front of them first, with every component whole.
fn aisle_glass(bay: usize, south: bool) -> u8 {
    const NORTH: [u8; 8] = [
        RED_GLASS,
        BLUE_GLASS,
        GREEN_GLASS,
        AMBER_GLASS,
        RED_GLASS,
        BLUE_GLASS,
        GREEN_GLASS,
        AMBER_GLASS,
    ];
    const SOUTH: [u8; 8] = [
        BLUE_GLASS,
        CLEAR_GLASS,
        CLEAR_GLASS,
        AMBER_GLASS,
        RED_GLASS,
        GREEN_GLASS,
        BLUE_GLASS,
        RED_GLASS,
    ];
    if south {
        SOUTH[bay]
    } else {
        NORTH[bay]
    }
}

/// The glass of a full mosaic: panes of every colour, in medallions round
/// pale white.
fn mosaic(p: IVec3) -> u8 {
    let cell = p.y.div_euclid(3);
    let colour = (cell + (p.x + p.z).div_euclid(2)).rem_euclid(4) as usize;
    if hash(p) < 0.15 {
        PALE_GLASS
    } else {
        STAINED[colour]
    }
}

/// The glass of the rose window at `rose` from its middle: rings of colour
/// with petals of red and blue.
fn rose_glass(rose: f32, height: f32, z: i32) -> u8 {
    let angle = (z as f32 + 0.5 - AXIS).atan2(height - ROSE_HEIGHT);
    let petal = ((angle / (std::f32::consts::PI / 6.0)).rem_euclid(2.0)) < 1.0;
    match rose {
        r if r < 1.5 => AMBER_GLASS,
        r if r < 3.5 => {
            if petal {
                RED_GLASS
            } else {
                BLUE_GLASS
            }
        }
        r if r < 4.5 => PALE_GLASS,
        _ => {
            if petal {
                GREEN_GLASS
            } else {
                BLUE_GLASS
            }
        }
    }
}

/// The floor inside, of polished marble: white with a lattice of dark lines
/// running corner to corner.
fn floor(p: IVec3) -> u8 {
    if (p.x - p.z).rem_euclid(8) == 0 || (p.x + p.z).rem_euclid(8) == 0 {
        DARK_MARBLE
    } else {
        WHITE_MARBLE
    }
}

/// The sanctuary lamp, in the middle of a cube of red glass 3 across on
/// the high altar.
pub const SANCTUARY: IVec3 = IVec3::new(108, 4, -1);

/// The hanging lamps of the nave: two rows, either side of the axis, one
/// lamp in the middle of each bay but the last, at this height. The last bay
/// and the crossing beyond it stay clear, so nothing hangs in front of the
/// lantern.
const LAMP_HEIGHT: i32 = 12;
const LAMP_ROWS: [i32; 2] = [-4, 3];
const LAMP_XS: [i32; 5] = [22, 32, 42, 52, 62];

/// A lamp in each tower, behind its tall west window. From the square, the
/// lamps of the nave light only what lies far behind the rose, so the
/// windows of the towers need lamps of their own to glow at night.
const TOWER_LAMPS: [IVec3; 2] = [IVec3::new(7, 26, 14), IVec3::new(7, 26, -15)];

/// Every hanging lamp, each on a chain up to the vault or the ceiling of
/// its tower.
fn hanging_lamps() -> impl Iterator<Item = IVec3> {
    LAMP_XS
        .into_iter()
        .flat_map(|x| LAMP_ROWS.map(|z| IVec3::new(x, LAMP_HEIGHT, z)))
        .chain(TOWER_LAMPS)
}

/// The high altar in the apse on a step, the sanctuary lamp on it, and the
/// hanging lamps on their chains.
fn furnishing(p: IVec3) -> Option<u8> {
    let side = across(p.z);
    let from_lamp = p - SANCTUARY;
    if from_lamp.abs().max_element() <= 1 {
        return Some(if from_lamp == IVec3::ZERO {
            SANCTUARY_LAMP
        } else {
            RED_GLASS
        });
    }
    if let Some(lamp) = hanging_lamps().find(|lamp| lamp.x == p.x && lamp.z == p.z) {
        if p.y == lamp.y {
            return Some(HANGING_LAMP);
        }
        if p.y > lamp.y && interior(p) {
            return Some(LEAD);
        }
    }
    match p.y {
        0 if (104..112).contains(&p.x) && side < 5.0 => Some(SANDSTONE),
        1 if (107..110).contains(&p.x) && side < 3.0 => Some(WHITE_MARBLE),
        2 if (107..110).contains(&p.x) && side < 3.0 => Some(DARK_MARBLE),
        _ => None,
    }
}

// --- Outside: the square, the ledge and the tree ------------------------------

/// The middle of the canopy of the tree, and of its trunk.
pub const TREE: Vec3 = Vec3::new(40.0, 11.0, 52.0);

/// The voxels outside the cathedral within the grid: the paving of the
/// square and the blocks on it, the rock ledge over the river, and the tree
/// on the ledge. `None` leaves the ground as it is.
fn outside(p: IVec3) -> Option<Cell> {
    if let Some(&(_, material)) = BLOCKS.iter().find(|(at, _)| *at == p) {
        return Some(solid(material));
    }
    let (x, y, z) = (p.x, p.y, p.z);
    // The square before the west front.
    if y == -1 && x < 0 && across(z) < 26.0 {
        return Some(solid(PAVING));
    }
    // The ledge, sticking out from the bank over the water.
    let reach = ((x as f32 + 0.5 - TREE.x) / 11.0).powi(2)
        + ((z as f32 + 0.5 - RIVER_NEAR as f32) / 13.0).powi(2);
    if z >= RIVER_NEAR - 3 && reach < 1.0 && (-3..0).contains(&y) {
        return Some(solid(if y == -1 { GRASS } else { ROCK }));
    }
    // The trunk, and a branch towards the river.
    let trunk = (x == 40 || x == 39) && (z == 51 || z == 52);
    if trunk && (0..10).contains(&y) {
        return Some(solid(BARK));
    }
    if x == 40 && (53..56).contains(&z) && y == 7 + (z - 53) {
        return Some(solid(BARK));
    }
    // The canopy.
    let canopy = (p.as_vec3() + 0.5 - TREE) / Vec3::new(7.0, 4.5, 7.0);
    if canopy.length_squared() < 1.0 + 0.25 * (hash(p) - 0.5) {
        return Some(solid(LEAVES));
    }
    None
}

/// The lone blocks on the square: clear glass, water, red stained glass, the
/// amber glass of the lantern and leaves. Each stands alone on the paving, so
/// its far sides show through its near ones only where its material shows its
/// back faces. Clear glass and water show them by default, so they stand
/// nearest the place.
const BLOCKS: [(IVec3, u8); 5] = [
    (IVec3::new(-20, 0, 14), CLEAR_GLASS),
    (IVec3::new(-20, 0, 16), WATER),
    (IVec3::new(-20, 0, 18), RED_GLASS),
    (IVec3::new(-20, 0, 20), LANTERN_ROOF),
    (IVec3::new(-20, 0, 22), LEAVES),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Returns the first solid voxel along the ray from `eye` towards
    /// `target`, within `distance`.
    fn first_solid(eye: Vec3, target: Vec3, distance: f32) -> Option<u8> {
        let direction = (target - eye).normalize();
        let mut travelled = 0.0;
        while travelled < distance {
            let at = (eye + direction * travelled).floor().as_ivec3();
            if let WorldVoxel::Solid(material) = voxel(at) {
                return Some(material);
            }
            travelled += 0.1;
        }
        None
    }

    #[test]
    fn every_place_looks_from_open_air() {
        for place in Place::ALL {
            let (eye, _) = place.view();
            assert!(
                !voxel(eye.floor().as_ivec3()).is_solid(),
                "{} starts inside a solid voxel",
                place.name()
            );
        }
    }

    #[test]
    fn the_river_aisle_looks_out_through_clear_glass_at_the_tree() {
        let (eye, target) = Place::RiverAisle.view();
        assert_eq!(first_solid(eye, target, 40.0), Some(CLEAR_GLASS));
        let direction = (target - eye).normalize();
        // Past the glass, the ray carries on to the leaves of the tree.
        let mut travelled = 0.0;
        let mut seen = Vec::new();
        while travelled < 80.0 {
            let at = (eye + direction * travelled).floor().as_ivec3();
            if let WorldVoxel::Solid(material) = voxel(at) {
                if seen.last() != Some(&material) {
                    seen.push(material);
                }
            }
            travelled += 0.1;
        }
        assert!(seen.contains(&LEAVES), "the ray meets {seen:?}");
    }

    #[test]
    fn each_aisle_window_is_one_colour() {
        for (bay, start) in NAVE_BAYS.into_iter().chain(CHOIR_BAYS).enumerate() {
            for z in [-18, 17] {
                let mut counts = [0; 32];
                for x in start..start + 10 {
                    for y in 0..20 {
                        if let WorldVoxel::Solid(material) = voxel(IVec3::new(x, y, z)) {
                            if STAINED.contains(&material) || material == CLEAR_GLASS {
                                counts[material as usize] += 1;
                            }
                        }
                    }
                }
                let panes: i32 = counts.iter().sum();
                let colours = counts.iter().filter(|count| **count > 0).count();
                assert!(panes > 20, "bay {bay} at z = {z} has {panes} panes");
                assert_eq!(
                    colours, 1,
                    "bay {bay} at z = {z} is not one colour: {counts:?}"
                );
            }
        }
    }

    #[test]
    fn direct_sky_reaches_the_crossing_floor_through_amber_glass_alone() {
        let mut met = Vec::new();
        for y in (0..140).rev() {
            if let WorldVoxel::Solid(material) = voxel(IVec3::new(83, y, 0)) {
                met.push(material);
            }
        }
        assert_eq!(met, [LANTERN_ROOF]);
        assert!(voxel(IVec3::new(83, -1, 0)).is_solid());
    }

    #[test]
    fn the_sanctuary_lamp_lets_light_out_only_through_red_glass() {
        assert_eq!(voxel(SANCTUARY), WorldVoxel::Solid(SANCTUARY_LAMP));
        for step in [
            IVec3::X,
            IVec3::NEG_X,
            IVec3::Y,
            IVec3::NEG_Y,
            IVec3::Z,
            IVec3::NEG_Z,
        ] {
            assert_eq!(voxel(SANCTUARY + step), WorldVoxel::Solid(RED_GLASS));
        }
        // It stands on the altar, in open air.
        assert!(voxel(SANCTUARY - IVec3::Y * 2).is_solid());
        assert_eq!(voxel(SANCTUARY + IVec3::Y * 2), WorldVoxel::Air);
    }

    #[test]
    fn each_hanging_lamp_hangs_in_open_air_on_a_chain_to_the_ceiling() {
        assert_eq!(hanging_lamps().count(), 12);
        for lamp in hanging_lamps() {
            assert_eq!(voxel(lamp), WorldVoxel::Solid(HANGING_LAMP));
            assert_eq!(voxel(lamp - IVec3::Y), WorldVoxel::Air);
            let mut above = lamp + IVec3::Y;
            while voxel(above) == WorldVoxel::Solid(LEAD) {
                above += IVec3::Y;
            }
            assert!(above.y > 30, "the chain at {lamp} ends at {above}");
            assert_eq!(voxel(above), WorldVoxel::Solid(SANDSTONE));
        }
    }

    #[test]
    fn each_block_on_the_square_stands_alone_on_the_paving() {
        for (at, material) in BLOCKS {
            assert_eq!(voxel(at), WorldVoxel::Solid(material));
            assert_eq!(voxel(at - IVec3::Y), WorldVoxel::Solid(PAVING));
            for step in [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::Z, IVec3::NEG_Z] {
                assert_eq!(voxel(at + step), WorldVoxel::Air, "beside {at}");
            }
        }
    }

    #[test]
    fn the_ground_is_flat_round_the_cathedral_and_hilly_beyond() {
        for x in (FLAT_MIN.x..=FLAT_MAX.x).step_by(7) {
            for z in (FLAT_MIN.y..RIVER_NEAR).step_by(7) {
                assert_eq!(ground_top(x, z), -1, "at {x}, {z}");
            }
        }
        let mut highest = -1;
        for x in (-2000..2000).step_by(13) {
            for z in (-2000..2000).step_by(13) {
                highest = highest.max(ground_top(x, z));
            }
        }
        assert!(highest > 15, "the hills reach only {highest}");
        // The fill hints of the world take every chunk from y = 160 up as air,
        // so the hills and their trees stay well below.
        assert!(highest + 12 < 160, "the hills reach {highest}");
    }

    #[test]
    fn the_far_bank_shelves_up_from_the_water_one_voxel_a_step() {
        let top = |z: i32| {
            (WATER_TOP..=0)
                .rev()
                .find(|&y| voxel(IVec3::new(-20, y, z)).is_solid())
        };
        assert_eq!(
            voxel(IVec3::new(-20, WATER_TOP, RIVER_FAR - 1)),
            WorldVoxel::Solid(WATER)
        );
        let mut last = WATER_TOP;
        for z in RIVER_FAR..=RIVER_FAR + BEACH {
            let here = top(z).unwrap();
            assert!(here - last <= 1, "a step of {} at z = {z}", here - last);
            last = here;
        }
        assert_eq!(last, -1);
    }

    #[test]
    fn no_hill_stands_between_a_place_and_what_it_looks_at() {
        for place in Place::ALL {
            let (eye, target) = place.view();
            let steps = (eye.distance(target) * 4.0) as i32;
            for step in 0..=steps {
                let at = eye
                    .lerp(target, step as f32 / steps as f32)
                    .floor()
                    .as_ivec3();
                assert!(
                    hill_rise(at.x, at.z) == 0.0 || at.y > ground_top(at.x, at.z),
                    "{} looks through a hill at {at}",
                    place.name()
                );
            }
        }
    }

    #[test]
    fn trees_stand_on_the_hills() {
        let mut trees = 0;
        for cell_x in -40..40 {
            for cell_z in -40..40 {
                let centre = IVec2::new(cell_x, cell_z) * TREE_CELL;
                let base = (0..TREE_CELL)
                    .flat_map(|dx| {
                        (0..TREE_CELL).map(move |dz| centre + IVec2::new(dx, dz))
                    })
                    .find(|at| {
                        tree(IVec3::new(at.x, ground_top(at.x, at.y) + 1, at.y))
                            == Some(BARK)
                    });
                if let Some(at) = base {
                    trees += 1;
                    assert!(hill_rise(at.x, at.y) >= 0.5);
                    assert_eq!(
                        voxel(IVec3::new(at.x, ground_top(at.x, at.y), at.y)),
                        WorldVoxel::Solid(GRASS)
                    );
                }
            }
        }
        assert!(trees > 50, "only {trees} trees");
    }

    #[test]
    fn the_ledge_overhangs_the_water_with_air_between() {
        let under = IVec3::new(40, -5, 50);
        assert_eq!(voxel(under + IVec3::Y * 3), WorldVoxel::Solid(ROCK));
        assert_eq!(voxel(under), WorldVoxel::Air);
        assert_eq!(voxel(under - IVec3::Y), WorldVoxel::Solid(WATER));
    }
}
