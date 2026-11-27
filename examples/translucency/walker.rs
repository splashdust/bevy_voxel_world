//! Walking, swimming and flying
//!
//! This module moves the camera of the example as a body walking through the
//! world. [`Walker`] holds the body and where it looks, [`WalkerPlugin`]
//! moves it with the keys and turns it with the mouse, and [`move_camera`]
//! sends it to a place.
//!
//! The body stands on every solid voxel but water, which it sinks into and
//! swims up through, so a camera can look up at the surface of the river
//! from below. It reads the voxels from [`voxel`], since every voxel of the
//! world is a function of its position. So it never waits for a chunk to
//! generate, and the settings of the panel, which change only how faces
//! draw, never change where it can walk.
//!
//! F switches between walking and flying, which passes through every voxel.
//! A place sends the camera there flying, so that it keeps the view the place
//! names until the camera moves.

use bevy::{
    input::mouse::AccumulatedMouseMotion,
    prelude::*,
    window::{CursorGrabMode, CursorOptions, PrimaryWindow},
};
use bevy_voxel_world::prelude::WorldVoxel;

use crate::scene::{voxel, Place, WATER};

pub struct WalkerPlugin;

impl Plugin for WalkerPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Update, (look_around, move_body).chain());
    }
}

/// The size of the body, in voxels: a box this wide and tall, with the eye
/// this far above the feet. It fits through doors and under ceilings two
/// voxels high.
const BODY_RADIUS: f32 = 0.3;
const BODY_HEIGHT: f32 = 1.75;
const EYE_HEIGHT: f32 = 1.6;
/// The gap the body keeps from the voxels it touches, so that rounding never
/// puts it inside one.
const SKIN: f32 = 0.001;
const WALK_SPEED: f32 = 4.5;
const RUN_SPEED: f32 = 9.0;
const GRAVITY: f32 = 25.0;
const MAX_FALL_SPEED: f32 = 40.0;
/// Lifts the feet about 1.3 voxels, enough to jump onto a voxel from the air.
const JUMP_SPEED: f32 = 8.0;
/// How fast the body rises in water while Space is held, and sinks when it
/// isn't.
const SWIM_SPEED: f32 = 3.0;
const SINK_SPEED: f32 = 1.5;
/// How fast the body flies, and with Shift held. The world reaches far, so
/// flying covers it quickly.
const FLY_SPEED: f32 = 15.0;
const FLY_FAST_SPEED: f32 = 60.0;

/// How long mouse look takes to catch up with the mouse, in seconds.
///
/// The mouse reports its movement at its own rate, which doesn't match the
/// frame rate, so some frames receive two reports and others none. Turning by
/// the reports of each frame would turn the camera in uneven steps. Easing
/// towards where the mouse points spreads them out, at the cost of this much
/// delay.
const LOOK_SMOOTHING: f32 = 0.03;

/// The body under the camera, and where it looks.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct Walker {
    /// The centre of the base of the body.
    feet: Vec3,
    /// How fast the body moves up, negative while it falls or sinks.
    vertical_speed: f32,
    /// Whether the body stands on a voxel.
    grounded: bool,
    /// How far the eye is from `EYE_HEIGHT` above the feet. A step moves the
    /// feet a whole voxel at once, and this lets the eye follow over a moment
    /// instead.
    eye_offset: f32,
    /// Whether the body flies through every voxel, rather than walking.
    flying: bool,
    yaw: f32,
    pitch: f32,
    /// The turn the mouse has asked for that the camera hasn't made yet, as
    /// yaw and pitch in radians. `look_around` makes it over
    /// `LOOK_SMOOTHING`.
    unapplied: Vec2,
    /// The place the camera was sent to, until it moves or turns.
    place: Option<Place>,
}

impl Walker {
    /// Returns a body flying at the eye of `place`, looking where the place
    /// looks.
    pub fn at(place: Place) -> Self {
        let (eye, target) = place.view();
        let forward = (target - eye).normalize();
        Self {
            feet: eye - Vec3::Y * EYE_HEIGHT,
            flying: true,
            // The camera looks along -z, so a yaw of 0 looks along -z.
            yaw: (-forward.x).atan2(-forward.z),
            pitch: forward.y.asin(),
            place: Some(place),
            ..default()
        }
    }

    /// Returns a body walking from the eye of `place`, which falls to the
    /// ground below it.
    pub fn walking_from(place: Place) -> Self {
        Self {
            flying: false,
            place: None,
            ..Self::at(place)
        }
    }

    /// Returns the place the camera was sent to and still looks from.
    pub fn place(&self) -> Option<Place> {
        self.place
    }

    /// Returns the transform of the camera on the body.
    pub fn transform(&self) -> Transform {
        let eye = self.feet + Vec3::Y * (EYE_HEIGHT + self.eye_offset);
        Transform::from_translation(eye).with_rotation(self.rotation())
    }

    fn rotation(&self) -> Quat {
        Quat::from_euler(EulerRot::YXZ, self.yaw, self.pitch, 0.0)
    }

    /// Moves the body for `seconds` at `horizontal` speed while it falls,
    /// rises or swims. It moves along x, z and y in turn, so it slides along
    /// whatever stops it. With `swim_up`, the body rises while it is in
    /// water.
    fn advance(
        &mut self,
        horizontal: Vec3,
        swim_up: bool,
        seconds: f32,
        world: &impl Voxels,
    ) {
        let swimming =
            world.water((self.feet + Vec3::Y * BODY_HEIGHT * 0.5).floor().as_ivec3());
        for axis in [0, 2] {
            let distance = horizontal[axis] * seconds;
            if distance == 0.0 || !self.slide(axis, distance, world) {
                continue;
            }
            // Stopped on the ground or in water: climb onto what is in the
            // way if it is one voxel high and there is room above it. In
            // water, that lets the body climb out onto a bank one voxel
            // above the surface.
            if !self.grounded && !swimming {
                continue;
            }
            let raised = self.feet + Vec3::Y;
            let mut onto = raised;
            onto[axis] += distance;
            if !body_hits(raised, world) && !body_hits(onto, world) {
                self.feet = onto;
                self.eye_offset -= 1.0;
            }
        }

        // Walked off an edge one voxel high: step down rather than fall, so
        // going down stairs doesn't bounce.
        let below = |feet: Vec3| body_hits(feet - Vec3::Y * 2.0 * SKIN, world);
        if self.grounded && !swimming && self.vertical_speed <= 0.0 && !below(self.feet) {
            let lowered = self.feet - Vec3::Y;
            if !body_hits(lowered, world) && below(lowered) {
                self.feet = lowered;
                self.eye_offset += 1.0;
            }
        }
        self.eye_offset = self.eye_offset.clamp(-1.0, 1.0);

        if swimming {
            // Water slows a fall, and eases the body towards rising or
            // sinking.
            let wanted = if swim_up { SWIM_SPEED } else { -SINK_SPEED };
            let ease = 1.0 - (-4.0 * seconds).exp();
            self.vertical_speed += (wanted - self.vertical_speed) * ease;
        } else {
            self.vertical_speed =
                (self.vertical_speed - GRAVITY * seconds).max(-MAX_FALL_SPEED);
        }
        let stopped = self.slide(1, self.vertical_speed * seconds, world);
        self.grounded = stopped && self.vertical_speed < 0.0;
        if stopped {
            self.vertical_speed = 0.0;
        }
    }

    /// Moves the feet `distance` along `axis`, or up to the face of the voxel
    /// in the way. Returns whether a voxel stopped it.
    ///
    /// `distance` must be less than a voxel, so that the voxel in the way
    /// lies in the layer the body moves into.
    fn slide(&mut self, axis: usize, distance: f32, world: &impl Voxels) -> bool {
        let mut moved = self.feet;
        moved[axis] += distance;
        if !body_hits(moved, world) {
            self.feet = moved;
            return false;
        }
        let (low, high) = if axis == 1 {
            (0.0, BODY_HEIGHT)
        } else {
            (-BODY_RADIUS, BODY_RADIUS)
        };
        moved[axis] = if distance > 0.0 {
            (moved[axis] + high).floor() - high - SKIN
        } else {
            (moved[axis] + low).ceil() - low + SKIN
        };
        if !body_hits(moved, world) {
            self.feet = moved;
        }
        true
    }

    /// Lifts the body out of the voxels it overlaps, as after flying into a
    /// wall and landing there.
    fn free(&mut self, world: &impl Voxels) {
        let mut lifts = 0;
        while body_hits(self.feet, world) && lifts < 256 {
            self.feet.y = self.feet.y.floor() + 1.0 + SKIN;
            lifts += 1;
        }
    }
}

/// The voxels a body moves among.
trait Voxels {
    /// Whether the voxel at `position` stops the body.
    fn solid(&self, position: IVec3) -> bool;
    /// Whether the voxel at `position` is water, which the body swims in.
    fn water(&self, position: IVec3) -> bool;
}

/// The voxels of the world of the example.
struct World;

impl Voxels for World {
    fn solid(&self, position: IVec3) -> bool {
        matches!(voxel(position), WorldVoxel::Solid(material) if material != WATER)
    }

    fn water(&self, position: IVec3) -> bool {
        voxel(position) == WorldVoxel::Solid(WATER)
    }
}

/// Whether a body with its feet at `feet` overlaps a voxel that stops it.
fn body_hits(feet: Vec3, world: &impl Voxels) -> bool {
    let min = (feet - Vec3::new(BODY_RADIUS, 0.0, BODY_RADIUS))
        .floor()
        .as_ivec3();
    let max = (feet + Vec3::new(BODY_RADIUS, BODY_HEIGHT, BODY_RADIUS))
        .ceil()
        .as_ivec3();
    (min.x..max.x).any(|x| {
        (min.y..max.y).any(|y| (min.z..max.z).any(|z| world.solid(IVec3::new(x, y, z))))
    })
}

/// Sends the camera to `place`, flying, so that it looks from there until it
/// moves.
pub fn move_camera(place: Place, cameras: &mut Query<(&mut Transform, &mut Walker)>) {
    for (mut transform, mut walker) in cameras {
        *walker = Walker::at(place);
        *transform = walker.transform();
    }
}

/// Turns the camera with the mouse while the mouse is captured.
fn look_around(
    time: Res<Time>,
    motion: Res<AccumulatedMouseMotion>,
    cursor: Single<&CursorOptions, With<PrimaryWindow>>,
    mut walkers: Query<&mut Walker>,
) {
    let captured = cursor.grab_mode == CursorGrabMode::Locked;
    for mut walker in &mut walkers {
        if captured && motion.delta != Vec2::ZERO {
            walker.unapplied += motion.delta * 0.003;
            walker.place = None;
        }
        let step = walker.unapplied * (1.0 - (-time.delta_secs() / LOOK_SMOOTHING).exp());
        walker.unapplied -= step;
        walker.yaw -= step.x;
        walker.pitch = (walker.pitch - step.y).clamp(-1.5, 1.5);
    }
}

/// Moves the body with the keys, and the camera with it.
///
/// - Walking: WASD walks, Shift runs and Space jumps, or swims up in water.
/// - Flying: WASD flies where the camera looks, Space rises, C sinks and
///   Shift speeds up.
/// - F switches between the two.
fn move_body(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    mut cameras: Query<(&mut Transform, &mut Walker)>,
) {
    let mut direction = Vec3::ZERO;
    for (key, towards) in [
        (KeyCode::KeyW, Vec3::NEG_Z),
        (KeyCode::KeyS, Vec3::Z),
        (KeyCode::KeyA, Vec3::NEG_X),
        (KeyCode::KeyD, Vec3::X),
    ] {
        if keys.pressed(key) {
            direction += towards;
        }
    }
    let direction = direction.normalize_or_zero();
    let fast = keys.pressed(KeyCode::ShiftLeft);
    let up = keys.pressed(KeyCode::Space);
    let down = keys.pressed(KeyCode::KeyC);
    // A long frame would send the body far in one go.
    let seconds = time.delta_secs().min(0.1);

    for (mut transform, mut walker) in &mut cameras {
        if keys.just_pressed(KeyCode::KeyF) {
            walker.flying = !walker.flying;
            walker.vertical_speed = 0.0;
            walker.place = None;
            if !walker.flying {
                walker.free(&World);
            }
        }
        if direction != Vec3::ZERO || up || down {
            walker.place = None;
        }

        if walker.flying {
            let speed = if fast { FLY_FAST_SPEED } else { FLY_SPEED };
            let mut velocity = walker.rotation() * direction;
            velocity.y += up as u8 as f32 - down as u8 as f32;
            walker.feet += velocity.normalize_or_zero() * speed * seconds;
        } else {
            let speed = if fast { RUN_SPEED } else { WALK_SPEED };
            let horizontal = Quat::from_rotation_y(walker.yaw) * direction * speed;
            if walker.grounded && keys.just_pressed(KeyCode::Space) {
                walker.vertical_speed = JUMP_SPEED;
                walker.grounded = false;
            }
            walk(&mut walker, horizontal, up, seconds, &World);
        }
        walker.eye_offset *= (-12.0 * seconds).exp();
        *transform = walker.transform();
    }
}

/// Moves a walking body for `seconds`, in steps short enough for
/// [`Walker::slide`].
fn walk(
    walker: &mut Walker,
    horizontal: Vec3,
    swim_up: bool,
    seconds: f32,
    world: &impl Voxels,
) {
    let vertical = (walker.vertical_speed.abs() + GRAVITY * seconds).min(MAX_FALL_SPEED);
    let fastest = horizontal.abs().max_element().max(vertical);
    let steps = (fastest * seconds / 0.4).ceil().max(1.0);
    for _ in 0..steps as u32 {
        walker.advance(horizontal, swim_up, seconds / steps, world);
    }
}

/// The mouse captured for looking around, hidden and locked to the window, or
/// free.
pub fn mouse(captured: bool) -> CursorOptions {
    CursorOptions {
        visible: !captured,
        grab_mode: if captured {
            CursorGrabMode::Locked
        } else {
            CursorGrabMode::None
        },
        ..default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Voxels of stone below y = 0, a step of stone one voxel high from x = 3
    /// on, and a pool of water where x < -3, from y = -5 to -1. The stone
    /// beside the pool stands level with the surface of the water.
    struct Ground;

    impl Voxels for Ground {
        fn solid(&self, p: IVec3) -> bool {
            if p.x < -3 {
                return p.y < -5;
            }
            p.y < 0 || (p.x >= 3 && p.y == 0)
        }

        fn water(&self, p: IVec3) -> bool {
            p.x < -3 && (-5..0).contains(&p.y)
        }
    }

    /// A body standing at `feet`, looking along +x.
    fn standing(feet: Vec3) -> Walker {
        Walker {
            feet,
            yaw: -std::f32::consts::FRAC_PI_2,
            ..default()
        }
    }

    /// Runs `walker` for `seconds` at 60 frames a second.
    fn run(walker: &mut Walker, horizontal: Vec3, swim_up: bool, seconds: f32) {
        for _ in 0..(seconds * 60.0) as u32 {
            walk(walker, horizontal, swim_up, 1.0 / 60.0, &Ground);
        }
    }

    #[test]
    fn a_camera_sent_to_a_place_looks_from_its_view_until_it_moves() {
        for place in Place::ALL {
            let (eye, target) = place.view();
            let walker = Walker::at(place);
            let transform = walker.transform();
            assert!(
                transform.translation.distance(eye) < 1e-4,
                "{}",
                place.name()
            );
            let forward = transform.forward().as_vec3();
            assert!(
                forward.distance((target - eye).normalize()) < 1e-4,
                "{}",
                place.name()
            );
            assert_eq!(walker.place(), Some(place));
        }
    }

    #[test]
    fn a_body_falls_to_the_ground_and_stands_there() {
        let mut walker = standing(Vec3::new(0.5, 4.0, 0.5));
        run(&mut walker, Vec3::ZERO, false, 2.0);

        assert!(walker.grounded);
        assert!((walker.feet.y - 0.0).abs() < 0.01, "{}", walker.feet);
    }

    #[test]
    fn a_body_walks_up_a_step_one_voxel_high() {
        let mut walker = standing(Vec3::new(1.5, 0.0, 0.5));
        walker.grounded = true;
        run(&mut walker, Vec3::X * WALK_SPEED, false, 1.0);

        assert!(walker.feet.x > 3.5, "{}", walker.feet);
        assert!((walker.feet.y - 1.0).abs() < 0.01, "{}", walker.feet);
    }

    #[test]
    fn a_body_sinks_in_water_and_swims_up_with_space() {
        let mut walker = standing(Vec3::new(-5.5, -1.0, 0.5));
        run(&mut walker, Vec3::ZERO, false, 1.5);
        let sunk = walker.feet.y;
        assert!(sunk < -2.0, "{}", walker.feet);
        assert!(sunk > -4.0, "water slows the fall: {}", walker.feet);

        run(&mut walker, Vec3::ZERO, true, 1.0);
        assert!(walker.feet.y > sunk + 1.0, "{}", walker.feet);
    }

    #[test]
    fn a_body_swims_out_onto_the_stone_beside_the_pool() {
        let mut walker = standing(Vec3::new(-5.5, -3.0, 0.5));
        run(&mut walker, Vec3::X * WALK_SPEED, true, 3.0);

        assert!(walker.feet.x > -3.0, "{}", walker.feet);
        assert!(walker.feet.y >= -0.01, "{}", walker.feet);
    }
}
