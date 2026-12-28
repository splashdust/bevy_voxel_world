//! Light kernel
//!
//! This module spreads one kind of light, sky light or voxel light, from its
//! sources through the open voxels of a box around a chunk, by bit dilation.
//! A [`LightBox`] holds the box as rows of bits. [`LightBox::spread`] runs the
//! rounds of spreading forward and writes the level of each voxel of the
//! chunk. [`LightBox::colors_reaching`] runs them backwards to find which
//! light colours reach the chunk at all, without spreading any light.
//!
//! The box is `32 + 2 × reach` voxels on a side, centred on the chunk, so it
//! holds every voxel light can come from. Each row of the box runs along z,
//! with bit `z` for the voxel at `z`. Up to reach 16 a row is one `u64`. Up to
//! reach 32 a row is a [`Wide`] of two `u64`s, and the box still fits in the
//! 3×3×3 chunks around the chunk. A round of spreading ORs each reached row
//! with its neighbours, shifted along z and taken from the rows beside it
//! along x and y, and keeps only open voxels.
//!
//! Light starts from three kinds of source:
//!
//! - Seeds are single voxels, such as emissive voxels, that join the light in
//!   the round their level says.
//! - Lit voxels, such as voxels with direct sky, hold full light before the
//!   first round.
//! - Joining rows are voxels, given as rows of the box, that join the light
//!   at the end of their round: the seeds of sky fill, and direct sky that
//!   light filters dim. A joining voxel opens as it joins, so direct sky
//!   reaches a voxel of a light filter at the round its column sums to.
//!
//! Round `d` only matters within `reach - d` voxels of the chunk, since light
//! has `reach - d` rounds left to get there. A round moves light at most one
//! voxel along each axis, so each round works on a box one voxel smaller on
//! every side than the last.
//!
//! The kernel knows nothing about which light it spreads. Sky light, voxel
//! light, and the voxel light of each light colour are separate runs of it.
//!
//! A run also hashes, for each of the six faces of the chunk, when light
//! reached each voxel on that face: see [`FaceHashes`](super::faces::FaceHashes).
//!
//! # Light filters
//!
//! A translucent voxel delays light by the rounds of its light filter: see
//! [`rounds`](super::filter::rounds). It is closed in the open rows, so no
//! step reaches it. When a step first touches it in round `d`, it goes on a
//! waiting list to join the light at the end of round `d + k`, for a delay of
//! `k` rounds, the way sky fill seeds join. It then holds the level of round
//! `d + k`, and from the next round it spreads as an open voxel. So each
//! filter voxel on a path adds its own delay, and a wall of glass two voxels
//! thick delays light twice as long as one. A filter of no rounds is open,
//! except at an emissive voxel.
//!
//! An emissive translucent voxel is a seed and a filter voxel at once. It
//! stays closed even with a filter of no rounds, and light from elsewhere
//! meets it as it meets any filter voxel: it joins through the waiting list,
//! at the end of the round that touches it plus its delay, or hands off at
//! it. A seed opens its own voxel for its own round only and then closes it,
//! so an emissive voxel left open would stop passing light after its own
//! light leaves.
//!
//! Light spreads on from an emissive translucent voxel from the earlier of
//! its own light and the light passing it. The later of the two lights
//! nothing that the earlier hasn't lit sooner. So once its own light leaves,
//! no step touches it again, and passing light hands nothing off there.
//!
//! A run of voxel light can also hand off at a filter with a colour, which
//! stops the run there: see [`color`](super::color). A voxel where the run
//! hands off is watched as a delaying one is. When a step first touches it,
//! the kernel notes the round and the voxel instead of joining it, so the
//! solver can join it to the component runs. A component run starts from
//! such arrivals, which join the waiting list before the first round.
//!
//! [`LightBox::spread_filtered`] runs a box holding a filter that delays.
//! After each step it scans the rows holding a waiting voxel for the voxels
//! the step touched, and drops a row once every voxel of it is touched or it
//! lies outside the rows of the round. Only those rows do extra work, and a
//! run stops early only once the waiting list is empty. Marking touches
//! inside the step loops would cost every row of every round instead. A box
//! with no filter runs [`LightBox::spread`], whose loop never looks at a
//! waiting list.
//!
//! # References
//!
//! - [Atrufulgium, "SIMD flood fill"](https://atrufulgium.net/2024/08/21/simd-flood-fill)
//!   describes a flood fill over 32³ chunks held as rows of bits, one bit per
//!   voxel.
//! - [Chess Programming Wiki, "Dumb7Fill"](https://www.chessprogramming.org/Dumb7Fill)
//!   describes a fill that shifts what it has reached and keeps only where it
//!   may go, as a round of spreading does here.
//! - [Roblox, "Voxel terrain physics"](https://about.roblox.com/newsroom/2018/01/voxel-terrain-physics)
//!   describes shift-and-OR dilation over chunks of voxels with a one-voxel
//!   border.

use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, Not, Shl, Shr};

use super::config::LightShape;
use super::faces::{mix, Face};
use super::levels::LevelScale;
use crate::chunk::CHUNK_SIZE_U;

const CHUNK: usize = CHUNK_SIZE_U as usize;

/// One bit of a light level for each voxel of a chunk: a `u32` column along z
/// at `x + y × 32`.
pub(crate) type Plane = [u32; CHUNK * CHUNK];

/// The highest reach a box of one-`u64` rows holds.
pub(crate) const MAX_ONE_WORD_REACH: u32 = 16;

/// The highest reach the kernel takes, which a box of two-`u64` rows holds.
pub(crate) const MAX_REACH: u32 = 32;

/// A row of a box along z: a `u64` up to reach 16, a `u128` up to reach 32.
pub(crate) trait Row:
    Copy
    + Eq
    + BitOr<Output = Self>
    + BitOrAssign
    + BitAnd<Output = Self>
    + BitAndAssign
    + Not<Output = Self>
    + Shl<usize, Output = Self>
    + Shr<usize, Output = Self>
    + Send
    + 'static
{
    const BITS: usize;
    const ZERO: Self;
    const ONE: Self;

    /// The row's low 32 bits.
    fn low_u32(self) -> u32;

    /// `column` as the row's low 32 bits.
    fn from_u32(column: u32) -> Self;

    /// `column` as the row's low 64 bits.
    fn from_u64(column: u64) -> Self;
}

impl Row for u64 {
    const BITS: usize = 64;
    const ZERO: Self = 0;
    const ONE: Self = 1;

    #[inline]
    fn low_u32(self) -> u32 {
        self as u32
    }

    #[inline]
    fn from_u32(column: u32) -> Self {
        column as u64
    }

    #[inline]
    fn from_u64(column: u64) -> Self {
        column
    }
}

impl Row for u128 {
    const BITS: usize = 128;
    const ZERO: Self = 0;
    const ONE: Self = 1;

    #[inline]
    fn low_u32(self) -> u32 {
        self as u32
    }

    #[inline]
    fn from_u32(column: u32) -> Self {
        column as u128
    }

    #[inline]
    fn from_u64(column: u64) -> Self {
        column as u128
    }
}

/// A row of two `u64`s, low word first, for boxes past reach 16.
///
/// Its words sit side by side in one 16-byte value, so a step of the
/// kernel works on both at once in one SIMD register, where a `u128` is
/// two scalar registers and its shifts need several instructions.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(C, align(16))]
pub(crate) struct Wide([u64; 2]);

/// The kernel's rows past reach 16.
pub(crate) type TwoWords = Wide;

impl BitOr for Wide {
    type Output = Self;
    #[inline(always)]
    fn bitor(self, other: Self) -> Self {
        Wide([self.0[0] | other.0[0], self.0[1] | other.0[1]])
    }
}

impl BitOrAssign for Wide {
    #[inline(always)]
    fn bitor_assign(&mut self, other: Self) {
        *self = *self | other;
    }
}

impl BitAnd for Wide {
    type Output = Self;
    #[inline(always)]
    fn bitand(self, other: Self) -> Self {
        Wide([self.0[0] & other.0[0], self.0[1] & other.0[1]])
    }
}

impl BitAndAssign for Wide {
    #[inline(always)]
    fn bitand_assign(&mut self, other: Self) {
        *self = *self & other;
    }
}

impl Not for Wide {
    type Output = Self;
    #[inline(always)]
    fn not(self) -> Self {
        Wide([!self.0[0], !self.0[1]])
    }
}

impl Shl<usize> for Wide {
    type Output = Self;
    #[inline(always)]
    fn shl(self, n: usize) -> Self {
        let [low, high] = self.0;
        match n {
            0 => self,
            1..=63 => Wide([low << n, high << n | low >> (64 - n)]),
            64..=127 => Wide([0, low << (n - 64)]),
            _ => Wide([0, 0]),
        }
    }
}

impl Shr<usize> for Wide {
    type Output = Self;
    #[inline(always)]
    fn shr(self, n: usize) -> Self {
        let [low, high] = self.0;
        match n {
            0 => self,
            1..=63 => Wide([low >> n | high << (64 - n), high >> n]),
            64..=127 => Wide([high >> (n - 64), 0]),
            _ => Wide([0, 0]),
        }
    }
}

impl Row for Wide {
    const BITS: usize = 128;
    const ZERO: Self = Wide([0, 0]);
    const ONE: Self = Wide([1, 0]);

    #[inline]
    fn low_u32(self) -> u32 {
        self.0[0] as u32
    }

    #[inline]
    fn from_u32(column: u32) -> Self {
        Wide([column as u64, 0])
    }

    #[inline]
    fn from_u64(column: u64) -> Self {
        Wide([column, 0])
    }
}

/// A source of light in a box: the voxel at `x`, `y` and `z` of the box, and
/// how many steps from a source at the top level its light starts at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Seed {
    pub x: u8,
    pub y: u8,
    pub z: u8,
    pub start: u8,
}

/// The rows of a box, and the scratch rows the kernel works in. It is kept
/// between runs so a run allocates nothing.
pub(crate) struct LightBox<R> {
    reach: usize,
    side: usize,
    /// Which voxels light passes through.
    open: Vec<R>,
    /// The voxels light has reached. Before a run that starts lit, the lit
    /// voxels.
    reached: Vec<R>,
    next: Vec<R>,
    pass: Vec<R>,
    /// Scratch for the chunk's newly reached voxels, as a [`Plane`].
    fresh: Vec<u32>,
    /// The voxels of `fresh` on the faces at z = 0 and z = 31, each a word
    /// along x, by y.
    z_faces: [[u32; 2]; CHUNK],
    /// Where a run also writes the level of the layer of voxels just outside
    /// each of the chunk's faces, if it does.
    shell: Option<Box<ShellLevels>>,
}

/// The level of each voxel just outside a chunk's faces, by
/// [`Face`], at `u + v × 32` for the voxel in front of the chunk's voxel
/// [`Face::voxel`]`(u, v)`.
pub(crate) type ShellLevels = [[u8; CHUNK * CHUNK]; 6];

impl<R: Row> LightBox<R> {
    /// A box for light of `reach`, with every voxel closed and none lit. A row
    /// must hold `32 + 2 × reach` bits.
    pub fn new(reach: u32) -> Self {
        debug_assert!((1..=MAX_REACH).contains(&reach));
        let reach = reach as usize;
        let side = CHUNK + 2 * reach;
        debug_assert!(side <= R::BITS);
        Self {
            reach,
            side,
            open: vec![R::ZERO; side * side],
            reached: vec![R::ZERO; side * side],
            next: vec![R::ZERO; side * side],
            pass: vec![R::ZERO; side * side],
            fresh: vec![0; CHUNK * CHUNK],
            z_faces: [[0; 2]; CHUNK],
            shell: None,
        }
    }

    /// Makes later runs also write the levels of the layer of voxels just
    /// outside the chunk's faces, read back with
    /// [`shell_levels`](Self::shell_levels). Voxels outside the box's reach
    /// minus one keep 0, as do lit voxels and seeds.
    pub fn capture_shell(&mut self) {
        self.shell
            .get_or_insert_with(|| Box::new([[0; CHUNK * CHUNK]; 6]));
    }

    /// The shell levels the last run wrote, after
    /// [`capture_shell`](Self::capture_shell).
    pub fn shell_levels(&self) -> Option<&ShellLevels> {
        self.shell.as_deref()
    }

    pub fn reach(&self) -> usize {
        self.reach
    }

    /// The rows of open voxels, at `x + y × side`, to fill before a run. Bits at
    /// or above `side` must be clear.
    pub fn open_rows_mut(&mut self) -> &mut [R] {
        &mut self.open
    }

    /// The rows of lit voxels, at `x + y × side`, to fill before a run that
    /// starts lit. A lit voxel must be open.
    pub fn lit_rows_mut(&mut self) -> &mut [R] {
        &mut self.reached
    }

    /// Spreads light from `seeds` through the box's open voxels in `shape`, and
    /// writes the level each of the chunk's voxels reaches into `planes`, one
    /// plane per bit of the level, as many as `scale`'s precision has bits.
    /// Voxels light doesn't reach, and closed ones, keep level 0.
    ///
    /// `seeds` must be sorted by their start. A seed's own voxel is never
    /// written: it holds the level of its source, not of light reaching it.
    ///
    /// With `lit`, light also spreads from the voxels filled in through
    /// [`lit_rows_mut`](Self::lit_rows_mut), each a source at distance 0 whose
    /// own voxel isn't written either. Without it, the lit rows are ignored.
    ///
    /// `fill` holds rows of the box that each join the light at the end of
    /// their round, so their own voxels hold the level of that round: the
    /// seeds of sky fill, and direct sky that light filters delay. A voxel
    /// that joins is open from then on. It must be sorted by round.
    ///
    /// It also writes into `faces` a hash per face, indexed by [`Face`], of
    /// the round and pass in which light reached each of the chunk's voxels on
    /// that face, lit voxels counting as round 0. A face no light reaches
    /// hashes to 0.
    #[allow(clippy::too_many_arguments)]
    pub fn spread(
        &mut self,
        seeds: &[Seed],
        lit: bool,
        fill: &[(usize, Vec<R>)],
        shape: LightShape,
        scale: &LevelScale,
        planes: &mut [Plane],
        faces: &mut [u64; 6],
    ) {
        self.run::<false>(seeds, lit, fill, shape, scale, planes, faces, None);
    }

    /// Spreads light as [`spread`](Self::spread) does, through the light
    /// filters of `waiting`, whose voxels must be closed in the open rows.
    ///
    /// When a step first touches a voxel of `waiting` in round `d`, the voxel
    /// joins the light at the end of round `d + k`, for the `k` rounds of its
    /// delay. It holds the level of that round, and from the next round it
    /// spreads as an open voxel. A voxel that would join past the reach never
    /// does.
    ///
    /// Each of the `arrivals` of `waiting` joins at the end of its round, as
    /// a touched voxel would. A watched voxel whose delay is [`HAND_OFF`] or
    /// more never joins. The step that first touches it puts it on the
    /// `hand_offs` of `waiting` instead.
    #[allow(clippy::too_many_arguments)]
    pub fn spread_filtered(
        &mut self,
        seeds: &[Seed],
        lit: bool,
        fill: &[(usize, Vec<R>)],
        shape: LightShape,
        scale: &LevelScale,
        planes: &mut [Plane],
        faces: &mut [u64; 6],
        waiting: &mut Waiting<R>,
    ) {
        waiting.joins.resize_with(self.reach + 1, Vec::new);
        for joins in waiting.joins.iter_mut() {
            joins.clear();
        }
        waiting.hand_offs.clear();
        waiting.left = 0;
        for &(round, row, bits) in &waiting.arrivals {
            if (round as usize) <= self.reach {
                waiting.joins[round as usize].push((row, bits));
                waiting.left += 1;
            }
        }
        self.run::<true>(seeds, lit, fill, shape, scale, planes, faces, Some(waiting));
    }

    /// Runs the rounds of [`spread`](Self::spread), and with `FILTERS` those
    /// of [`spread_filtered`](Self::spread_filtered). The const generic keeps
    /// a box with no light filter in a loop that never looks at `waiting`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn run<const FILTERS: bool>(
        &mut self,
        seeds: &[Seed],
        lit: bool,
        fill: &[(usize, Vec<R>)],
        shape: LightShape,
        scale: &LevelScale,
        planes: &mut [Plane],
        faces: &mut [u64; 6],
        mut waiting: Option<&mut Waiting<R>>,
    ) {
        debug_assert!(seeds.windows(2).all(|pair| pair[0].start <= pair[1].start));
        debug_assert_eq!(scale.reach() as usize, self.reach);
        debug_assert_eq!(planes.len(), scale.precision().bits());
        for plane in planes.iter_mut() {
            plane.fill(0);
        }
        *faces = [0; 6];
        if let Some(shell) = &mut self.shell {
            for face in shell.iter_mut() {
                face.fill(0);
            }
        }
        let (reach, side) = (self.reach, self.side);
        if lit {
            self.hash_lit_faces(faces);
        } else {
            self.reached.fill(R::ZERO);
        }
        let mut next_seed = 0;
        let mut next_fill = 0;

        for round in 1..=reach {
            // Seeds starting at the step before this round join the light, and
            // light leaves through their own voxels for this round only.
            let first_seed = next_seed;
            while next_seed < seeds.len() && seeds[next_seed].start as usize + 1 == round
            {
                let seed = seeds[next_seed];
                let row = seed.x as usize + seed.y as usize * side;
                self.reached[row] |= R::ONE << seed.z as usize;
                self.open[row] |= R::ONE << seed.z as usize;
                next_seed += 1;
            }
            let round_seeds = &seeds[first_seed..next_seed];

            let low = round;
            let high = side - round;
            let z_mask = ones::<R>(low, high - low);
            let mut changed = if shape == LightShape::Round && round % 2 == 0 {
                self.three_passes::<FILTERS>(
                    low,
                    high,
                    z_mask,
                    round,
                    faces,
                    waiting.as_deref_mut(),
                )
            } else {
                let changed = self.face_step(low, high, z_mask);
                if let (true, Some(waiting)) = (FILTERS, waiting.as_deref_mut()) {
                    self.touch::<false>(waiting, round, low, high, z_mask);
                }
                changed
            };
            while next_fill < fill.len() && fill[next_fill].0 == round {
                changed |= self.join(&fill[next_fill].1, low, high, z_mask);
                next_fill += 1;
            }
            if let (true, Some(waiting)) = (FILTERS, waiting.as_deref_mut()) {
                changed |= self.join_waiting(waiting, round, low, high, z_mask);
            }

            for seed in round_seeds {
                let row = seed.x as usize + seed.y as usize * side;
                self.open[row] &= !(R::ONE << seed.z as usize);
            }

            let level = scale.level(round as u32);
            let fresh = self.fresh_rows();
            if fresh != 0 {
                for (bit, plane) in planes.iter_mut().enumerate() {
                    if level >> bit & 1 == 1 {
                        for (column, fresh) in plane.iter_mut().zip(&self.fresh) {
                            *column |= fresh;
                        }
                    }
                }
                hash_faces(&self.fresh, &self.z_faces, round, faces);
            }
            // The shell lies one voxel outside the chunk, where rounds up to
            // the box's reach minus one still work.
            if round < reach && self.shell.is_some() {
                self.capture_shell_round(level);
            }
            std::mem::swap(&mut self.reached, &mut self.next);
            // A voxel still waiting to join can start light moving again.
            let waits =
                FILTERS && waiting.as_ref().is_some_and(|waiting| waiting.left > 0);
            if changed == R::ZERO
                && next_seed == seeds.len()
                && next_fill == fill.len()
                && !waits
            {
                break;
            }
        }
    }

    /// Puts each voxel of `waiting` that the step of `round` touched on the
    /// waiting list, to join at the end of the round its delay names, and
    /// drops the rows left with nothing to watch.
    ///
    /// After a face step it reads the step from the reached rows. With
    /// `THREE` it runs between the passes along y and z of three passes, and
    /// reads each pass from the rows that pass started from.
    ///
    /// A row is dropped once every voxel of it is touched, is already
    /// reached, or lies outside the rows of the round, since the rows of each
    /// later round lie within those of this one. Scanning only the rows holding a filter, after the
    /// step, costs less than marking touches inside the step loops, which
    /// would cost every row of every round.
    fn touch<const THREE: bool>(
        &self,
        waiting: &mut Waiting<R>,
        round: usize,
        low: usize,
        high: usize,
        z_mask: R,
    ) {
        let side = self.side;
        let (reached, after_x, after_y) = (&self.reached, &self.pass, &self.next);
        let Waiting {
            watch,
            joins,
            left,
            hand_offs,
            ..
        } = waiting;
        let mut kept = 0;
        for index in 0..watch.len() {
            let (row, delay, mut untouched) = watch[index];
            let i = row as usize;
            let (x, y) = (i % side, i / side);
            if x < low || x >= high || y < low || y >= high {
                continue;
            }
            let step = if THREE {
                let c = after_y[i];
                reached[i - 1]
                    | reached[i + 1]
                    | after_x[i - side]
                    | after_x[i + side]
                    | c << 1
                    | c >> 1
            } else {
                let c = reached[i];
                c | c << 1
                    | c >> 1
                    | reached[i - 1]
                    | reached[i + 1]
                    | reached[i - side]
                    | reached[i + side]
            };
            // A voxel the light already holds, such as an emissive filter
            // voxel in the round its own light leaves, is never touched,
            // since its own light is there first. A touch there would hand
            // its own light off as though it had passed its filter, and
            // start component runs that change no level or colour.
            untouched &= z_mask & !reached[i];
            let hit = step & untouched;
            if hit != R::ZERO {
                untouched &= !hit;
                if delay >= HAND_OFF {
                    hand_offs.push((round as u32, delay - HAND_OFF, row, hit));
                } else {
                    let at = round + delay as usize;
                    if at <= self.reach {
                        joins[at].push((row, hit));
                        *left += 1;
                    }
                }
            }
            if untouched != R::ZERO {
                watch[kept] = (row, delay, untouched);
                kept += 1;
            }
        }
        watch.truncate(kept);
    }

    /// Joins the voxels of `waiting` due at the end of `round`, opening them,
    /// over rows `low..high` along x and y. Returns the bits newly reached.
    fn join_waiting(
        &mut self,
        waiting: &mut Waiting<R>,
        round: usize,
        low: usize,
        high: usize,
        z_mask: R,
    ) -> R {
        let side = self.side;
        let mut changed = R::ZERO;
        let mut due = std::mem::take(&mut waiting.joins[round]);
        waiting.left -= due.len();
        for &(row, bits) in &due {
            let i = row as usize;
            let (x, y) = (i % side, i / side);
            if x < low || x >= high || y < low || y >= high {
                continue;
            }
            let bits = bits & z_mask;
            self.open[i] |= bits;
            self.next[i] |= bits;
            changed |= bits & !self.reached[i];
        }
        due.clear();
        waiting.joins[round] = due;
        changed
    }

    /// Sets the entry of `reaching` for each light colour whose light lights
    /// an open voxel of the chunk, without spreading any light. This is the
    /// reach run.
    ///
    /// `seeds` holds the seeds of every light colour, sorted by their start.
    /// `colors` holds, for each seed, the index of its light colour in
    /// `reaching`. A light colour reaches the chunk when a run of its seeds
    /// alone, in `shape`, would light an open voxel of the chunk by round
    /// `last`, the last round whose level is above 0. The open rows must be
    /// filled, with the voxel of every seed closed. An entry already set
    /// stays set, and the seeds of its light colour aren't checked.
    ///
    /// It runs the rounds of the kernel backwards, from round `last` down to
    /// the first round in which a seed joins. Before the step back from round
    /// `r`, the reached voxels are those from which light at the end of round
    /// `r` gets to an open voxel of the chunk by the end of round `last`. Before
    /// the step back from round `last`, they are the open voxels of the chunk
    /// themselves. A seed that joins in round `r` lights the chunk exactly when
    /// the step of round `r` from its voxel lands on a reached voxel. Rounds
    /// reverse easily: a face step is its own reverse, and three passes along
    /// x, y and z reverse as passes along z, y and x.
    ///
    /// It costs about one run, since a round back costs what a round forward
    /// does. It returns as soon as every light colour reaches. Once a face
    /// step back reaches no new voxel, no later round back can reach one
    /// either, so from then on it only checks the remaining seeds.
    pub fn colors_reaching(
        &mut self,
        seeds: &[Seed],
        colors: &[usize],
        shape: LightShape,
        last: usize,
        reaching: &mut [bool],
    ) {
        debug_assert!(seeds.windows(2).all(|pair| pair[0].start <= pair[1].start));
        debug_assert_eq!(seeds.len(), colors.len());
        debug_assert!(last <= self.reach);
        let mut left = reaching.iter().filter(|reaches| !**reaches).count();
        let Some(first) = seeds.first() else {
            return;
        };
        let first_round = first.start as usize + 1;
        if left == 0 || first_round > last {
            return;
        }
        let (reach, side) = (self.reach, self.side);
        self.reached.fill(R::ZERO);
        self.next.fill(R::ZERO);
        self.pass.fill(R::ZERO);
        let chunk_bits = ones::<R>(reach, CHUNK);
        for y in reach..reach + CHUNK {
            let i = reach + y * side;
            for (reached, &open) in self.reached[i..i + CHUNK]
                .iter_mut()
                .zip(&self.open[i..i + CHUNK])
            {
                *reached = open & chunk_bits;
            }
        }
        // The seeds below `unchecked` are still to be checked. The seeds are
        // sorted by start and the rounds run backwards, so they are checked
        // from the last seed down.
        let mut unchecked = seeds.len();
        // Whether the reached voxels have stopped growing. From then on no
        // round steps back. Each seed is then checked with a face step, which
        // finds what three passes would.
        let mut settled = false;
        for round in (first_round..=last).rev() {
            let three = !settled && shape == LightShape::Round && round % 2 == 0;
            // The reached voxels lie within `last - round` voxels of the chunk
            // along each axis, and a step back reaches one voxel further, so
            // the rows from `low` to `high` hold all it can reach. From round
            // 2 up, `low` is at least 1, so a step back reads no row outside
            // the box.
            let low = (reach + round).saturating_sub(last + 1);
            let high = side - low;
            if three {
                self.back_along_z_and_y(low, high);
            }
            while unchecked > 0 && seeds[unchecked - 1].start as usize + 1 == round {
                unchecked -= 1;
                let color = colors[unchecked];
                if reaching[color] {
                    continue;
                }
                let seed = seeds[unchecked];
                let lights = if three {
                    self.three_passes_reach(seed)
                } else {
                    self.face_step_reaches(seed)
                };
                if lights {
                    reaching[color] = true;
                    left -= 1;
                    if left == 0 {
                        return;
                    }
                }
            }
            if round == first_round || settled {
                continue;
            }
            let changed = if three {
                self.back_along_x(low, high)
            } else {
                self.face_step_back(low, high)
            };
            std::mem::swap(&mut self.reached, &mut self.next);
            // After a face step back that reaches no new voxel, every open
            // voxel next to a reached voxel is reached. Three passes move
            // light only between such neighbours, so they can't add any
            // either.
            settled = changed == R::ZERO && !three;
        }
    }

    /// Whether `rows` set the bit of the voxel `x`, `y`, `z` of the box. A
    /// voxel outside the box reads as clear.
    fn holds(&self, rows: &[R], x: isize, y: isize, z: isize) -> bool {
        let side = self.side as isize;
        if [x, y, z].iter().any(|axis| !(0..side).contains(axis)) {
            return false;
        }
        (rows[(x + y * side) as usize] >> z as usize).low_u32() & 1 == 1
    }

    /// Whether a face step from the voxel of `seed` lands on a reached voxel.
    fn face_step_reaches(&self, seed: Seed) -> bool {
        let (x, y, z) = (seed.x as isize, seed.y as isize, seed.z as isize);
        let reached = &self.reached;
        [
            (-1, 0, 0),
            (1, 0, 0),
            (0, -1, 0),
            (0, 1, 0),
            (0, 0, -1),
            (0, 0, 1),
        ]
        .iter()
        .any(|(dx, dy, dz)| self.holds(reached, x + dx, y + dy, z + dz))
    }

    /// Whether three passes from the voxel of `seed` land on a reached voxel.
    /// It reads the rows that [`back_along_z_and_y`](Self::back_along_z_and_y)
    /// wrote for the round.
    ///
    /// The voxel of a seed is open in the round it joins, so light can stay
    /// on it through the first passes and leave it in the pass along y or z.
    fn three_passes_reach(&self, seed: Seed) -> bool {
        let (x, y, z) = (seed.x as isize, seed.y as isize, seed.z as isize);
        let (reached, after_z, after_y) = (&self.reached, &self.next, &self.pass);
        self.holds(after_y, x - 1, y, z)
            || self.holds(after_y, x + 1, y, z)
            || self.holds(after_z, x, y - 1, z)
            || self.holds(after_z, x, y + 1, z)
            || self.holds(reached, x, y, z - 1)
            || self.holds(reached, x, y, z + 1)
    }

    /// Steps back one face step from the reached voxels into `next`, over
    /// rows `low..high` along x and y, keeping only open voxels. Returns the
    /// bits newly reached.
    fn face_step_back(&mut self, low: usize, high: usize) -> R {
        let side = self.side;
        let width = high - low;
        let mut changed = R::ZERO;
        for y in low..high {
            let i = low + y * side;
            let rows = self.reached[i..i + width]
                .iter()
                .zip(&self.reached[i - 1..i - 1 + width])
                .zip(&self.reached[i + 1..i + 1 + width])
                .zip(&self.reached[i - side..i - side + width])
                .zip(&self.reached[i + side..i + side + width])
                .zip(&self.open[i..i + width]);
            for (out, (((((&c, &xm), &xp), &ym), &yp), &open)) in
                self.next[i..i + width].iter_mut().zip(rows)
            {
                let row = (c | c << 1 | c >> 1 | xm | xp | ym | yp) & open;
                *out = row;
                changed |= row & !c;
            }
        }
        changed
    }

    /// Runs the first two of three passes back, over rows `low..high` along x
    /// and y. The pass along z goes from the reached voxels into `next`, and
    /// the pass along y from `next` into `pass`. Each keeps only open voxels.
    fn back_along_z_and_y(&mut self, low: usize, high: usize) {
        let side = self.side;
        let width = high - low;
        for y in low..high {
            let i = low + y * side;
            for (out, (&c, &open)) in self.next[i..i + width].iter_mut().zip(
                self.reached[i..i + width]
                    .iter()
                    .zip(&self.open[i..i + width]),
            ) {
                *out = (c | c << 1 | c >> 1) & open;
            }
        }
        for y in low..high {
            let i = low + y * side;
            let rows = self.next[i..i + width]
                .iter()
                .zip(&self.next[i - side..i - side + width])
                .zip(&self.next[i + side..i + side + width])
                .zip(&self.open[i..i + width]);
            for (out, (((&c, &ym), &yp), &open)) in
                self.pass[i..i + width].iter_mut().zip(rows)
            {
                *out = (c | ym | yp) & open;
            }
        }
    }

    /// Runs the last of three passes back, along x from `pass` into `next`,
    /// over rows `low..high` along x and y. Returns the bits newly reached.
    fn back_along_x(&mut self, low: usize, high: usize) -> R {
        let side = self.side;
        let width = high - low;
        let mut changed = R::ZERO;
        for y in low..high {
            let i = low + y * side;
            let rows = self.pass[i..i + width]
                .iter()
                .zip(&self.pass[i - 1..i - 1 + width])
                .zip(&self.pass[i + 1..i + 1 + width])
                .zip(&self.open[i..i + width])
                .zip(&self.reached[i..i + width]);
            for (out, ((((&c, &xm), &xp), &open), &old)) in
                self.next[i..i + width].iter_mut().zip(rows)
            {
                let row = (c | xm | xp) & open;
                *out = row;
                changed |= row & !old;
            }
        }
        changed
    }

    /// Adds the voxels of `rows` to the voxels this round reached, over rows
    /// `low..high` along x and y, and opens them. Returns the bits newly
    /// reached.
    ///
    /// The voxels of a light filter that direct sky reaches late are closed
    /// until they join, so joining opens them. The seeds of sky fill are
    /// open already.
    fn join(&mut self, rows: &[R], low: usize, high: usize, z_mask: R) -> R {
        let side = self.side;
        let mut changed = R::ZERO;
        for y in low..high {
            let i = low + y * side;
            let width = high - low;
            for (((next, &seed), open), &old) in self.next[i..i + width]
                .iter_mut()
                .zip(&rows[i..i + width])
                .zip(&mut self.open[i..i + width])
                .zip(&self.reached[i..i + width])
            {
                let added = seed & z_mask;
                *open |= added;
                *next |= added;
                changed |= added & !old;
            }
        }
        changed
    }

    /// One face step from every reached voxel, over rows `low..high` along x
    /// and y. Returns the bits newly reached.
    fn face_step(&mut self, low: usize, high: usize, z_mask: R) -> R {
        let side = self.side;
        let width = high - low;
        let mut changed = R::ZERO;
        for y in low..high {
            let i = low + y * side;
            // Zipped, since indexing rows of a run-time width doesn't vectorise.
            let rows = self.reached[i..i + width]
                .iter()
                .zip(&self.reached[i - 1..i - 1 + width])
                .zip(&self.reached[i + 1..i + 1 + width])
                .zip(&self.reached[i - side..i - side + width])
                .zip(&self.reached[i + side..i + side + width])
                .zip(&self.open[i..i + width]);
            for (out, (((((&c, &xm), &xp), &ym), &yp), &open)) in
                self.next[i..i + width].iter_mut().zip(rows)
            {
                let row = (c | c << 1 | c >> 1 | xm | xp | ym | yp) & open & z_mask;
                *out = row;
                changed |= row & !c;
            }
        }
        changed
    }

    /// Writes into `fresh` the chunk's voxels that `next` holds and that
    /// weren't reached before the round, one `u32` column along z at
    /// `x + y × 32`. Returns all of them ORed together.
    fn fresh_rows(&mut self) -> u32 {
        let (reach, side) = (self.reach, self.side);
        let rows = &self.next;
        let mut any = 0;
        for y in 0..CHUNK {
            let row = reach + (y + reach) * side;
            let fresh = &mut self.fresh[y * CHUNK..(y + 1) * CHUNK];
            // The Z faces' voxels, gathered along x while the row is at hand.
            let (mut near, mut far) = (0u32, 0u32);
            for (x, ((fresh, &new), &old)) in fresh
                .iter_mut()
                .zip(&rows[row..row + CHUNK])
                .zip(&self.reached[row..row + CHUNK])
                .enumerate()
            {
                let column = ((new & !old) >> reach).low_u32();
                *fresh = column;
                any |= column;
                near |= (column & 1) << x;
                far |= (column >> (CHUNK - 1)) << x;
            }
            self.z_faces[y] = [near, far];
        }
        any
    }

    /// Writes `level` into the shell levels for the voxels just outside the
    /// chunk that this round reached.
    fn capture_shell_round(&mut self, level: u8) {
        let (reach, side) = (self.reach, self.side);
        let Some(shell) = self.shell.as_deref_mut() else {
            return;
        };
        let (next, reached) = (&self.next, &self.reached);
        let fresh = |row: usize| next[row] & !reached[row];
        let mut set = |face: Face, u: usize, v: usize| {
            let cell = &mut shell[face as usize][u + v * CHUNK];
            if *cell == 0 {
                *cell = level;
            }
        };
        let (near, far) = (reach - 1, reach + CHUNK);
        for (face, x) in [(Face::NegX, near), (Face::PosX, far)] {
            for y in 0..CHUNK {
                let mut bits = (fresh(x + (y + reach) * side) >> reach).low_u32();
                while bits != 0 {
                    let z = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    set(face, y, z);
                }
            }
        }
        for (face, y) in [(Face::NegY, near), (Face::PosY, far)] {
            for x in 0..CHUNK {
                let mut bits = (fresh(x + reach + y * side) >> reach).low_u32();
                while bits != 0 {
                    let z = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    set(face, x, z);
                }
            }
        }
        for y in 0..CHUNK {
            for x in 0..CHUNK {
                let row = fresh(x + reach + (y + reach) * side);
                if row == R::ZERO {
                    continue;
                }
                if (row >> near).low_u32() & 1 == 1 {
                    set(Face::NegZ, x, y);
                }
                if (row >> far).low_u32() & 1 == 1 {
                    set(Face::PosZ, x, y);
                }
            }
        }
    }

    /// Mixes into `faces` the chunk's lit voxels on each face, as reached in
    /// round 0.
    fn hash_lit_faces(&mut self, faces: &mut [u64; 6]) {
        let (reach, side) = (self.reach, self.side);
        for y in 0..CHUNK {
            let row = reach + (y + reach) * side;
            for x in 0..CHUNK {
                self.fresh[x + y * CHUNK] = (self.reached[row + x] >> reach).low_u32();
            }
        }
        hash_direct_faces(&self.fresh, faces);
    }

    /// Mixes into the Y faces' hashes the voxels on them that the pass along x
    /// of `round` reached, read straight from `pass`.
    fn hash_y_faces_after_x(&self, round: usize, faces: &mut [u64; 6]) {
        let (reach, side) = (self.reach, self.side);
        let tag = Stage::AfterX(round).tag();
        for (face, y) in [(Face::NegY, 0), (Face::PosY, CHUNK - 1)] {
            let row = reach + (y + reach) * side;
            for (x, (&new, &old)) in self.pass[row..row + CHUNK]
                .iter()
                .zip(&self.reached[row..row + CHUNK])
                .enumerate()
            {
                mix_word(
                    &mut faces[face as usize],
                    tag,
                    x,
                    ((new & !old) >> reach).low_u32(),
                );
            }
        }
    }

    /// Mixes into the Z faces' hashes the voxels on them that the passes along
    /// x and y of `round` reached, read straight from `next`.
    fn hash_z_faces_after_y(&self, round: usize, faces: &mut [u64; 6]) {
        let (reach, side) = (self.reach, self.side);
        let tag = Stage::AfterY(round).tag();
        let far_bit = reach + CHUNK - 1;
        for y in 0..CHUNK {
            let row = reach + (y + reach) * side;
            let (mut near, mut far) = (0u32, 0u32);
            for (x, (&new, &old)) in self.next[row..row + CHUNK]
                .iter()
                .zip(&self.reached[row..row + CHUNK])
                .enumerate()
            {
                let fresh = new & !old;
                near |= ((fresh >> reach).low_u32() & 1) << x;
                far |= ((fresh >> far_bit).low_u32() & 1) << x;
            }
            mix_word(&mut faces[Face::NegZ as usize], tag, y, near);
            mix_word(&mut faces[Face::PosZ as usize], tag, y, far);
        }
    }

    /// A step along x, then along y, then along z, each from everything the
    /// step before reached, over rows `low..high` along x and y. Returns the
    /// bits newly reached.
    fn three_passes<const FILTERS: bool>(
        &mut self,
        low: usize,
        high: usize,
        z_mask: R,
        round: usize,
        faces: &mut [u64; 6],
        waiting: Option<&mut Waiting<R>>,
    ) -> R {
        let side = self.side;
        let width = high - low;
        // Along x into `pass`, on one more row each side along y, which the
        // step along y reads.
        for y in low - 1..high + 1 {
            let i = low + y * side;
            let rows = self.reached[i..i + width]
                .iter()
                .zip(&self.reached[i - 1..i - 1 + width])
                .zip(&self.reached[i + 1..i + 1 + width])
                .zip(&self.open[i..i + width]);
            for (out, (((&c, &xm), &xp), &open)) in
                self.pass[i..i + width].iter_mut().zip(rows)
            {
                *out = (c | xm | xp) & open;
            }
        }
        self.hash_y_faces_after_x(round, faces);
        // Along y into `next`.
        for y in low..high {
            let i = low + y * side;
            let rows = self.pass[i..i + width]
                .iter()
                .zip(&self.pass[i - side..i - side + width])
                .zip(&self.pass[i + side..i + side + width])
                .zip(&self.open[i..i + width]);
            for (out, (((&c, &ym), &yp), &open)) in
                self.next[i..i + width].iter_mut().zip(rows)
            {
                *out = (c | ym | yp) & open;
            }
        }
        self.hash_z_faces_after_y(round, faces);
        if let (true, Some(waiting)) = (FILTERS, waiting) {
            self.touch::<true>(waiting, round, low, high, z_mask);
        }
        // Along z, in place.
        let mut changed = R::ZERO;
        for y in low..high {
            let i = low + y * side;
            for (out, (&open, &old)) in self.next[i..i + width].iter_mut().zip(
                self.open[i..i + width]
                    .iter()
                    .zip(&self.reached[i..i + width]),
            ) {
                let c = *out;
                let row = (c | c << 1 | c >> 1) & open & z_mask;
                *out = row;
                changed |= row & !old;
            }
        }
        changed
    }
}

/// Hashes the voxels lit at round zero, including when direct sky lights
/// every open voxel and the solver skips the spread.
pub(crate) fn hash_direct_faces(lit: &[u32], faces: &mut [u64; 6]) {
    let mut z_faces = [[0; 2]; CHUNK];
    for (row, [near, far]) in lit.as_chunks::<CHUNK>().0.iter().zip(&mut z_faces) {
        for (x, column) in row.iter().enumerate() {
            *near |= (column & 1) << x;
            *far |= (column >> (CHUNK - 1)) << x;
        }
    }
    hash_faces(lit, &z_faces, 0, faces);
}

/// Mixes into `faces` the chunk's face voxels in `fresh`, which `round`
/// reached.
///
/// Every face is hashed after a whole round. With round spread, the Y
/// faces are also hashed after the pass along x, and the Z faces after the
/// pass along y: a voxel reached by then sends light across those faces in
/// the same round, one reached later only in the next.
fn hash_faces(
    fresh: &[u32],
    z_faces: &[[u32; 2]; CHUNK],
    round: usize,
    faces: &mut [u64; 6],
) {
    let tag = Stage::Round(round).tag();
    let last = (CHUNK - 1) * CHUNK;
    for i in 0..CHUNK {
        let row = &fresh[i * CHUNK..(i + 1) * CHUNK];
        mix_word(&mut faces[Face::NegX as usize], tag, i, row[0]);
        mix_word(&mut faces[Face::PosX as usize], tag, i, row[CHUNK - 1]);
        mix_word(&mut faces[Face::NegY as usize], tag, i, fresh[i]);
        mix_word(&mut faces[Face::PosY as usize], tag, i, fresh[last + i]);
    }
    for (y, [near, far]) in z_faces.iter().enumerate() {
        mix_word(&mut faces[Face::NegZ as usize], tag, y, *near);
        mix_word(&mut faces[Face::PosZ as usize], tag, y, *far);
    }
}

/// The voxels of light filters in a box that delay light, and the waiting
/// list of a run through them. It is kept between runs so a run allocates
/// little.
pub(crate) struct Waiting<R> {
    /// The filter voxels no step has touched yet, as rows of the box: the
    /// index of the row, the rounds of delay of its voxels, and their bits.
    /// A delay of [`HAND_OFF`] or more marks voxels where the run hands off,
    /// and the rest of it names their light filter to the caller.
    pub watch: Vec<(u32, u32, R)>,
    /// Voxels that join the light at the end of a round, whether or not a
    /// step touches them: the round, the index of the row, and the bits.
    /// Component runs start from these.
    pub arrivals: Vec<(u32, u32, R)>,
    /// The voxels where the run handed off, as the step first touched them:
    /// the round, the filter named by the delay of their watch entry, the
    /// index of the row and the bits.
    pub hand_offs: Vec<(u32, u32, u32, R)>,
    /// By round, the voxels that join the light at its end, as rows.
    joins: Vec<Vec<(u32, R)>>,
    /// How many entries of `joins` are still to join.
    left: usize,
}

/// The least delay of a watch entry of [`Waiting`] that marks a hand-off.
pub(crate) const HAND_OFF: u32 = 1 << 31;

impl<R> Default for Waiting<R> {
    fn default() -> Self {
        Self {
            watch: Vec::new(),
            arrivals: Vec::new(),
            hand_offs: Vec::new(),
            joins: Vec::new(),
            left: 0,
        }
    }
}

/// When in a run face voxels were reached.
#[derive(Clone, Copy)]
enum Stage {
    /// By the end of the round.
    Round(usize),
    /// By the end of the round's pass along x.
    AfterX(usize),
    /// By the end of the round's pass along y.
    AfterY(usize),
}

impl Stage {
    fn tag(self) -> u64 {
        match self {
            Stage::Round(round) => (round as u64) << 2,
            Stage::AfterX(round) => (round as u64) << 2 | 1,
            Stage::AfterY(round) => (round as u64) << 2 | 2,
        }
    }
}

/// Mixes one row of a face's newly reached voxels into its hash. Empty rows
/// are left out, so a face no light reaches keeps its hash of 0.
#[inline]
fn mix_word(hash: &mut u64, tag: u64, row: usize, word: u32) {
    if word != 0 {
        *hash = mix(*hash, tag << 40 | (row as u64) << 32 | word as u64);
    }
}

/// `count` set bits from bit `low` up.
fn ones<R: Row>(low: usize, count: usize) -> R {
    let bits = if count >= R::BITS {
        !R::ZERO
    } else {
        !(!R::ZERO << count)
    };
    bits << low
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::LightPrecision;

    /// A xorshift generator, so the cases are the same every run.
    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    fn wide(value: u128) -> Wide {
        Wide([value as u64, (value >> 64) as u64])
    }

    #[test]
    fn a_wide_row_computes_as_a_u128_does() {
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        for _ in 0..1000 {
            let a = (random.next() as u128) << 64 | random.next() as u128;
            let b = (random.next() as u128) << 64 | random.next() as u128;
            assert_eq!(wide(a | b), wide(a) | wide(b));
            assert_eq!(wide(a & b), wide(a) & wide(b));
            assert_eq!(wide(!a), !wide(a));
            for shift in 0..=128 {
                let expected = |value: Option<u128>| wide(value.unwrap_or(0));
                assert_eq!(wide(a) << shift, expected(a.checked_shl(shift as u32)));
                assert_eq!(wide(a) >> shift, expected(a.checked_shr(shift as u32)));
            }
        }
    }

    /// Spreads light of `reach` in `shape` through a box whose open voxels,
    /// lit voxels and seeds come from the generator seeded with `random`, in
    /// rows of `R`. Returns the levels and face hashes it wrote.
    fn spread_random<R: Row>(
        reach: u32,
        shape: LightShape,
        random: u64,
    ) -> (Vec<Plane>, [u64; 6]) {
        let mut random = Random(random);
        let mut light_box = LightBox::<R>::new(reach);
        let side = 32 + 2 * reach as usize;
        let mut lit_rows = Vec::new();
        for row in light_box.open_rows_mut() {
            let mut open = R::ZERO;
            let mut lit = R::ZERO;
            for z in 0..side {
                // Mostly open, so light gets far.
                if !random.next().is_multiple_of(8) {
                    open |= R::ONE << z;
                    if random.next().is_multiple_of(512) {
                        lit |= R::ONE << z;
                    }
                }
            }
            *row = open;
            lit_rows.push(lit);
        }
        light_box.lit_rows_mut().copy_from_slice(&lit_rows);
        let mut seeds: Vec<Seed> = (0..20)
            .map(|_| Seed {
                x: (random.next() % side as u64) as u8,
                y: (random.next() % side as u64) as u8,
                z: (random.next() % side as u64) as u8,
                start: (random.next() % 4) as u8,
            })
            .collect();
        seeds.sort_by_key(|seed| seed.start);
        let mut planes = [[0; CHUNK * CHUNK]; 4];
        let mut faces = [0; 6];
        light_box.spread(
            &seeds,
            true,
            &[],
            shape,
            &LevelScale::new(reach, LightPrecision::Steps16),
            &mut planes,
            &mut faces,
        );
        (planes.to_vec(), faces)
    }

    #[test]
    fn boxes_of_wide_rows_spread_as_boxes_of_u128_rows_do() {
        for (reach, shape) in [
            (17, LightShape::Round),
            (30, LightShape::Round),
            (30, LightShape::Diamond),
            (32, LightShape::Round),
        ] {
            for case in 0..3 {
                let random = 0x2545_f491_4f6c_dd1d ^ (case << 8 | reach as u64);
                assert!(
                    spread_random::<u128>(reach, shape, random)
                        == spread_random::<Wide>(reach, shape, random),
                    "reach {reach}, {shape:?}, case {case}"
                );
            }
        }
    }
}
