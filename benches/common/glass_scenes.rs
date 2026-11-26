//! Worlds with glass, leaves and water
//!
//! This module holds the worlds that measure translucent materials, shared
//! by the benches: a forest with an overhang, a lake, and a box-shaped
//! cathedral with stained windows and a glass roof. Each scene is a pure
//! function of position, with its lamps and the camera a bench row starts
//! from. [`GlassScene::glass`] lists the materials of a scene that are meant
//! to be translucent, with their kinds and light filters, in one place. A row
//! that leaves that list out runs the same world with every material opaque,
//! which is the twin a translucent row compares against.
//!
//! The cathedral is a box, since the rows measure cost, not looks.
//!
//! Trees and lamps sit on a grid around the origin, within `SPAN` voxels of
//! it. [`GlassScene::sampler`] picks the trees and lamps that reach a chunk
//! once per chunk, so that a voxel of the chunk tests only those.

#![allow(dead_code)]

use std::collections::HashMap;
use std::sync::OnceLock;

use bevy::prelude::*;

pub const STONE: u8 = 1;
pub const DIRT: u8 = 2;
pub const GRASS: u8 = 3;
pub const WOOD: u8 = 4;
pub const LEAVES: u8 = 5;
pub const RED_GLASS: u8 = 6;
pub const BLUE_GLASS: u8 = 7;
pub const WATER: u8 = 8;
pub const WARM_LAMP: u8 = 9;
pub const WHITE_LAMP: u8 = 10;

/// The lamps of every scene, as material, emission level and sRGB light
/// colour.
pub const LAMPS: [(u8, f32, [f32; 3]); 2] = [
    (WARM_LAMP, 14.0, [1.0, 0.7, 0.4]),
    (WHITE_LAMP, 14.0, [1.0, 1.0, 1.0]),
];

/// How a translucent material draws its faces.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GlassKind {
    /// Holes where its texture is clear, as leaves have.
    Cutout,
    /// Faces blended over what lies behind them.
    Blended,
}

/// A material that is meant to be translucent, with the light filter it
/// passes light through.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Glass {
    pub material: u8,
    pub kind: GlassKind,
    /// The levels light drops for each voxel it crosses.
    pub dim: f32,
    /// The sRGB colour the filter tints light with, or `None` for a filter
    /// with no colour.
    pub color: Option<[f32; 3]>,
}

const LEAF_GLASS: Glass = Glass {
    material: LEAVES,
    kind: GlassKind::Cutout,
    dim: 1.0,
    color: None,
};
const RED_PANE: Glass = Glass {
    material: RED_GLASS,
    kind: GlassKind::Blended,
    dim: 0.0,
    color: Some([1.0, 0.5, 0.5]),
};
const BLUE_PANE: Glass = Glass {
    material: BLUE_GLASS,
    kind: GlassKind::Blended,
    dim: 0.0,
    color: Some([0.5, 0.5, 1.0]),
};
const LAKE_WATER: Glass = Glass {
    material: WATER,
    kind: GlassKind::Blended,
    dim: 0.2,
    color: Some([0.75, 0.88, 1.0]),
};

/// What a scene knows about a chunk before it is generated.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Hint {
    Unknown,
    Air,
    Solid(u8),
}

/// One of the worlds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GlassScene {
    /// Hills covered in trees, with lamps on one in 23 trees. A mesa 40
    /// voxels tall stands at `MESA`, with a slab of stone sticking out of
    /// its east side from y = 30 to 36, over warm lamps on the ground.
    Forest,
    /// A lake 110 voxels in radius and up to 50 voxels deep around the
    /// origin, ringed by warm lamps, with trees on its shores. Its fill hints
    /// say that the chunks from y = 32 up are air and the chunks below
    /// y = -64 are stone.
    Lake,
    /// A box of stone 32 voxels wide, 96 long and 42 tall on a flat lawn,
    /// with a door in its south wall. Red and blue stained windows run along
    /// its long walls, a blue round window sits in each end wall, and a
    /// roof of red glass covers the nave. Warm lamps hang along the nave and
    /// white lamps stand inside, with trees in a grove around it.
    Cathedral,
}

/// Where the mesa of the forest stands, as x and z.
const MESA: IVec2 = IVec2::new(96, 64);
const LAKE_RADIUS: f32 = 110.0;
const WATER_LEVEL: i32 = 4;
/// How far from the origin trees and lamps stand, in voxels: past the
/// spawning distance of 25 chunks from any camera of the scenes.
const SPAN: i32 = 25 * 32 + 256;
const C: i32 = 32;

impl GlassScene {
    /// Returns the materials of the scene that are meant to be translucent.
    pub fn glass(self) -> &'static [Glass] {
        match self {
            GlassScene::Forest => &[LEAF_GLASS],
            GlassScene::Lake => &[LEAF_GLASS, LAKE_WATER],
            GlassScene::Cathedral => &[LEAF_GLASS, RED_PANE, BLUE_PANE],
        }
    }

    /// Returns where a camera of the scene starts, and the point it looks
    /// at.
    pub fn camera(self) -> (Vec3, Vec3) {
        match self {
            // East of the overhang, looking under it.
            GlassScene::Forest => {
                (Vec3::new(190.0, 34.0, 64.0), Vec3::new(140.0, 25.0, 64.0))
            }
            // On the south shore, looking across the lake.
            GlassScene::Lake => (Vec3::new(0.0, 10.0, -120.0), Vec3::new(0.0, 0.0, 0.0)),
            // In front of the door, looking down the nave.
            GlassScene::Cathedral => {
                (Vec3::new(0.0, 20.0, -60.0), Vec3::new(0.0, 30.0, 0.0))
            }
        }
    }

    /// Returns what the scene knows about the chunk at `position`, in
    /// chunks. Only the lake hints.
    pub fn hint(self, position: IVec3) -> Hint {
        match self {
            // The lake bed lies below y = -64 nowhere, and no tree reaches
            // y = 32.
            GlassScene::Lake if position.y >= 1 => Hint::Air,
            GlassScene::Lake if position.y <= -3 => Hint::Solid(STONE),
            _ => Hint::Unknown,
        }
    }

    /// Returns a lookup of the voxels of the scene, as a material or `None`
    /// for air, for sampling the chunk at `chunk`, in chunks.
    ///
    /// The lookup answers for any position. Positions within a voxel of the
    /// chunk test only the trees that reach the chunk.
    pub fn sampler(self, chunk: IVec3) -> impl FnMut(IVec3) -> Option<u8> + Send + Sync {
        let layout = layout(self);
        let min = chunk * C - IVec3::ONE;
        let max = chunk * C + IVec3::splat(C);
        let near: Vec<Tree> = layout
            .trees_near(chunk.xz())
            .filter(|tree| tree.min().cmple(max).all() && tree.max().cmpge(min).all())
            .collect();
        let lamps: Vec<(IVec3, u8)> = layout
            .lamps
            .iter()
            .filter(|(at, _)| at.cmpge(min).all() && at.cmple(max).all())
            .map(|(at, material)| (*at, *material))
            .collect();
        move |p: IVec3| {
            if p.cmpge(min).all() && p.cmple(max).all() {
                let lamp = lamps.iter().find(|(at, _)| *at == p).map(|(_, m)| *m);
                voxel(self, lamp, near.iter().copied(), p)
            } else {
                let column = p.xz().div_euclid(IVec2::splat(C));
                let lamp = layout.lamps.get(&p).copied();
                voxel(self, lamp, layout.trees_near(column), p)
            }
        }
    }
}

/// Returns the single voxel edits of the cathedral, each a position and the
/// material set there or `None` for air, in the order a row makes them.
///
/// Each edit is followed by its undo. The edits sit beside and in a red and a
/// blue window, under and in the glass roof, and on the floor of the nave,
/// with a lamp by a window and a pane of red glass laid on the floor.
pub fn cathedral_edits() -> Vec<(IVec3, Option<u8>)> {
    let mut edits = Vec::new();
    let mut edit = |at: [i32; 3], set: Option<u8>, undo: Option<u8>| {
        let at = IVec3::from_array(at);
        edits.push((at, set));
        edits.push((at, undo));
    };
    edit([-14, 20, -42], Some(STONE), None);
    edit([-15, 20, -42], None, Some(RED_GLASS));
    edit([13, 22, -30], Some(STONE), None);
    edit([14, 22, -30], None, Some(BLUE_GLASS));
    edit([0, 48, 0], Some(STONE), None);
    edit([0, 49, 0], None, Some(RED_GLASS));
    edit([0, 9, 0], Some(STONE), None);
    edit([12, 22, -30], Some(WHITE_LAMP), None);
    edit([0, 9, 10], Some(RED_GLASS), None);
    edits
}

/// A tree: the ground voxel under its trunk, the height of the trunk and the
/// radius of its canopy.
#[derive(Clone, Copy)]
struct Tree {
    base: IVec3,
    height: i32,
    radius: i32,
}

impl Tree {
    fn min(&self) -> IVec3 {
        self.base + IVec3::new(-self.radius, 1, -self.radius)
    }

    fn max(&self) -> IVec3 {
        self.base + IVec3::new(self.radius, self.height + self.radius, self.radius)
    }
}

/// The trees and lamps of a scene.
struct Layout {
    trees: Vec<Tree>,
    /// The indices of the trees that reach into each chunk column or the
    /// voxel of padding around it, which the sampler of a chunk reads too.
    by_column: HashMap<IVec2, Vec<usize>>,
    lamps: HashMap<IVec3, u8>,
}

impl Layout {
    fn trees_near(&self, column: IVec2) -> impl Iterator<Item = Tree> + '_ {
        self.by_column
            .get(&column)
            .into_iter()
            .flatten()
            .map(|index| self.trees[*index])
    }
}

/// Returns the layout of `scene`, built on first use.
fn layout(scene: GlassScene) -> &'static Layout {
    static LAYOUTS: [OnceLock<Layout>; 3] =
        [OnceLock::new(), OnceLock::new(), OnceLock::new()];
    LAYOUTS[scene as usize].get_or_init(|| build_layout(scene))
}

fn hash(a: i32, b: i32, seed: u32) -> u32 {
    let mut h = (a as u32).wrapping_mul(0x9e37_79b1)
        ^ (b as u32).wrapping_mul(0x85eb_ca77)
        ^ seed;
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^ h >> 15
}

/// Returns the height of the rolling terrain under every scene.
fn terrain(x: i32, z: i32) -> i32 {
    let (fx, fz) = (x as f32, z as f32);
    (6.0 + 5.0 * (fx * 0.031).sin()
        + 4.0 * (fz * 0.027).cos()
        + 3.0 * ((fx + fz) * 0.05).sin())
    .floor() as i32
}

/// Returns the height of the top ground voxel of `scene` at `x`, `z`.
fn ground(scene: GlassScene, x: i32, z: i32) -> i32 {
    let t = terrain(x, z);
    match scene {
        // A lawn at y = 8 under the cathedral, blending into the terrain
        // over 16 voxels.
        GlassScene::Cathedral => {
            let d = (x.abs() - 40).max(z.abs() - 72);
            if d <= 0 {
                8
            } else if d < 16 {
                (8.0 + (t - 8) as f32 * d as f32 / 16.0).round() as i32
            } else {
                t
            }
        }
        GlassScene::Forest => {
            let hills =
                (8.0 * (x as f32 * 0.017).sin() * (z as f32 * 0.019).cos()) as i32;
            if (IVec2::new(x, z) - MESA).as_vec2().length() < 40.0 {
                40
            } else {
                t + hills
            }
        }
        GlassScene::Lake => {
            let r = Vec2::new(x as f32, z as f32).length();
            if r < LAKE_RADIUS {
                t - (50.0 * (1.0 - (r / LAKE_RADIUS).powi(2))) as i32
            } else {
                t
            }
        }
    }
}

fn build_layout(scene: GlassScene) -> Layout {
    let mut trees = Vec::new();
    let mut lamps = HashMap::new();
    let mut lamp = |x: i32, y: i32, z: i32, material: u8| {
        lamps.insert(IVec3::new(x, y, z), material);
    };
    // Calls `place` for each cell of a grid, with the corner of the cell and
    // a hash of it.
    fn grid(cell: i32, seed: u32, place: &mut dyn FnMut(i32, i32, u32)) {
        for i in -SPAN / cell..SPAN / cell {
            for j in -SPAN / cell..SPAN / cell {
                place(i * cell, j * cell, hash(i, j, seed));
            }
        }
    }
    match scene {
        GlassScene::Cathedral => {
            for (x, z) in [(30, 0), (-30, 20), (26, -60), (-28, -64), (34, 60)] {
                trees.push(Tree {
                    base: IVec3::new(x, ground(scene, x, z), z),
                    height: 7,
                    radius: 4,
                });
            }
            grid(14, 7, &mut |x, z, h| {
                let (x, z) = (x + (h >> 8) as i32 % 5, z + (h >> 16) as i32 % 5);
                if h % 5 == 0 && (x.abs() >= 60 || z.abs() >= 90) {
                    trees.push(Tree {
                        base: IVec3::new(x, ground(scene, x, z), z),
                        height: 5 + (h >> 4) as i32 % 3,
                        radius: 3,
                    });
                }
            });
            for z in (-40..=40).step_by(12) {
                lamp(0, 30, z, WARM_LAMP);
            }
            lamp(-3, 10, 40, WHITE_LAMP);
            lamp(3, 10, 40, WHITE_LAMP);
            lamp(-12, 12, -20, WHITE_LAMP);
            lamp(12, 12, 10, WHITE_LAMP);
        }
        GlassScene::Forest => {
            grid(9, 11, &mut |x, z, h| {
                let (x, z) = (x + (h >> 8) as i32 % 4, z + (h >> 16) as i32 % 4);
                let g = ground(scene, x, z);
                trees.push(Tree {
                    base: IVec3::new(x, g, z),
                    height: 5 + (h >> 4) as i32 % 4,
                    radius: 3 + (h >> 24) as i32 % 2,
                });
                if h % 23 == 0 {
                    lamp(x + 2, g + 1, z + 2, WHITE_LAMP);
                }
            });
            for k in 0..6 {
                let (x, z) = (MESA.x + 44, MESA.y - 20 + k * 8);
                lamp(x, ground(scene, x, z) + 1, z, WARM_LAMP);
            }
        }
        GlassScene::Lake => {
            grid(16, 13, &mut |x, z, h| {
                let (x, z) = (x + (h >> 8) as i32 % 6, z + (h >> 16) as i32 % 6);
                let shore = Vec2::new(x as f32, z as f32).length() >= LAKE_RADIUS + 8.0;
                if h % 3 == 0 && shore {
                    trees.push(Tree {
                        base: IVec3::new(x, ground(scene, x, z), z),
                        height: 6,
                        radius: 3,
                    });
                }
            });
            for k in 0..12 {
                let a = k as f32 * std::f32::consts::TAU / 12.0;
                let r = LAKE_RADIUS + 4.0;
                let (x, z) = ((a.cos() * r) as i32, (a.sin() * r) as i32);
                lamp(x, ground(scene, x, z) + 1, z, WARM_LAMP);
            }
            for (x, z) in [(0, 0), (30, -20), (-25, 30)] {
                lamp(x, ground(scene, x, z) + 1, z, WHITE_LAMP);
            }
        }
    }
    let mut by_column: HashMap<IVec2, Vec<usize>> = HashMap::new();
    for (index, tree) in trees.iter().enumerate() {
        let (min, max) = (tree.min() - IVec3::ONE, tree.max() + IVec3::ONE);
        for cx in min.x.div_euclid(C)..=max.x.div_euclid(C) {
            for cz in min.z.div_euclid(C)..=max.z.div_euclid(C) {
                by_column.entry(IVec2::new(cx, cz)).or_default().push(index);
            }
        }
    }
    Layout {
        trees,
        by_column,
        lamps,
    }
}

/// Returns the voxel of `scene` at `p`, as a material or `None` for air,
/// testing only the trees of `trees`. `lamp` is the lamp at `p`, if any.
///
/// Lamps replace whatever is at their position. Trunks replace the ground,
/// the cathedral and leaves. Leaves fill only air.
fn voxel(
    scene: GlassScene,
    lamp: Option<u8>,
    trees: impl Iterator<Item = Tree>,
    p: IVec3,
) -> Option<u8> {
    if lamp.is_some() {
        return lamp;
    }
    let mut leaves = false;
    for tree in trees {
        if p.cmplt(tree.min()).any() || p.cmpgt(tree.max()).any() {
            continue;
        }
        if p.xz() == tree.base.xz() && p.y <= tree.base.y + tree.height {
            return Some(WOOD);
        }
        let d = p - (tree.base + IVec3::Y * tree.height);
        let r = tree.radius as f32;
        leaves |= (d.x * d.x + d.z * d.z) as f32 + (d.y as f32 * 1.3).powi(2) <= r * r;
    }
    let base = scenery(scene, p);
    if base.is_none() && leaves {
        Some(LEAVES)
    } else {
        base
    }
}

/// Returns the voxel of `scene` at `p` without its trees and lamps.
fn scenery(scene: GlassScene, p: IVec3) -> Option<u8> {
    if scene == GlassScene::Cathedral
        && (-16..=15).contains(&p.x)
        && (9..=50).contains(&p.y)
        && (-48..=47).contains(&p.z)
    {
        return cathedral(p);
    }
    let g = ground(scene, p.x, p.z);
    let lake = scene == GlassScene::Lake
        && Vec2::new(p.x as f32, p.z as f32).length() < LAKE_RADIUS;
    if p.y == g {
        Some(if lake && p.y < WATER_LEVEL {
            DIRT
        } else {
            GRASS
        })
    } else if p.y < g {
        Some(if p.y > g - 4 { DIRT } else { STONE })
    } else if lake && p.y <= WATER_LEVEL {
        Some(WATER)
    } else if scene == GlassScene::Forest && overhang(p) {
        Some(STONE)
    } else {
        None
    }
}

/// Returns whether `p` is in the slab sticking out of the east side of the
/// mesa of the forest.
fn overhang(p: IVec3) -> bool {
    let r = (p.xz() - MESA).as_vec2().length();
    (40.0..52.0).contains(&r) && p.x > MESA.x && (30..=36).contains(&p.y)
}

/// Returns the voxel of the cathedral at `p`, a position inside its bounds.
fn cathedral(p: IVec3) -> Option<u8> {
    let IVec3 { x, y, z } = p;
    let wall_x = x <= -15 || x >= 14;
    let wall_z = z <= -47 || z >= 46;
    if y >= 49 {
        // Red glass over the nave, stone over the walls.
        return Some(if x.abs() <= 13 && z.abs() <= 45 {
            RED_GLASS
        } else {
            STONE
        });
    }
    if wall_x {
        // Windows 4 voxels wide every 12 voxels, red and blue in turn.
        let band = (z + 48).div_euclid(12);
        let along = (z + 48).rem_euclid(12);
        if (4..8).contains(&along) && (14..=40).contains(&y) && z.abs() < 44 {
            return Some(if band % 2 == 0 { RED_GLASS } else { BLUE_GLASS });
        }
        return Some(STONE);
    }
    if wall_z {
        if Vec2::new(x as f32, (y - 32) as f32).length() <= 8.0 {
            return Some(BLUE_GLASS);
        }
        if z <= -47 && x.abs() <= 3 && y <= 20 {
            return None;
        }
        return Some(STONE);
    }
    // The pillars of the nave.
    if (x == -10 || x == -9 || x == 8 || x == 9) && (z + 48).rem_euclid(12) < 2 {
        return Some(STONE);
    }
    None
}
