//! Lake outline intersections
//!
//! This module checks exactly whether the outline of a lake guide crosses
//! itself, including the closing edge. Neighbouring edges may share their
//! common endpoint. Any other shared point counts as a crossing, including a
//! repeated vertex or a segment that doubles back.
//!
//! Touching is an exact event, which rounding would decide one way or the
//! other, so the decision is made with no rounding at all. It uses only
//! comparisons and `+ - *` on the points' coordinates, never a division, and
//! works each product out exactly: every finite `f64` is an integer times a
//! power of two, so [`Exact`] holds it as an integer of any size, and the
//! signs of the orientations and dot products the decision needs come out
//! exact for any finite coordinates.

use std::cmp::Ordering;

/// How an outline crosses itself, with its points and edges counted from 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OutlineCrossing {
    /// These two points are the same.
    RepeatsPoint(usize, usize),
    /// These two edges, each named by the point it starts from, share a
    /// point they shouldn't.
    Edges(usize, usize),
}

/// A point of an outline: its `x` and its `z`.
type Point = (f64, f64);

/// Returns how the closed outline through `points` crosses itself, if it
/// does: the first repeated point, or else the first pair of edges that
/// meet where they shouldn't, in the order of the points.
pub(crate) fn outline_crossing(points: &[Point]) -> Option<OutlineCrossing> {
    crossing(points, true)
}

pub(crate) fn crossing(points: &[Point], closed: bool) -> Option<OutlineCrossing> {
    let n = points.len();
    for i in 0..n {
        for j in i + 1..n {
            if points[i] == points[j] {
                return Some(OutlineCrossing::RepeatsPoint(i, j));
            }
        }
    }
    let edge = |i: usize| (points[i], points[(i + 1) % n]);
    let edges = if closed { n } else { n.saturating_sub(1) };
    for i in 0..edges {
        for j in i + 1..edges {
            let crosses = if j == i + 1 {
                // They share the end of edge i, the start of edge j.
                doubles_back(points[i], points[j], points[(j + 1) % n])
            } else if closed && i == 0 && j == n - 1 {
                // The closing edge ends where the first starts.
                doubles_back(points[j], points[0], points[1])
            } else {
                let (p1, p2) = edge(i);
                let (q1, q2) = edge(j);
                segments_meet(p1, p2, q1, q2)
            };
            if crosses {
                return Some(OutlineCrossing::Edges(i, j));
            }
        }
    }
    None
}

/// Returns whether the edges from `a` to `v` and from `v` to `c`, which
/// share `v`, share another point: whether `c` lies along the line back
/// toward `a`. No two of the points are the same.
fn doubles_back(a: Point, v: Point, c: Point) -> bool {
    orientation(a, v, c) == Ordering::Equal && dot_sign(a, v, c) == Ordering::Greater
}

/// Returns whether the closed segments `p1 p2` and `q1 q2` share a point.
fn segments_meet(p1: Point, p2: Point, q1: Point, q2: Point) -> bool {
    if !boxes_meet(p1, p2, q1, q2) {
        return false;
    }
    let o1 = orientation(p1, p2, q1);
    let o2 = orientation(p1, p2, q2);
    let o3 = orientation(q1, q2, p1);
    let o4 = orientation(q1, q2, p2);
    if o1 != o2 && o3 != o4 {
        return true;
    }
    let on = |a, b, point| within_box(a, b, point);
    (o1 == Ordering::Equal && on(p1, p2, q1))
        || (o2 == Ordering::Equal && on(p1, p2, q2))
        || (o3 == Ordering::Equal && on(q1, q2, p1))
        || (o4 == Ordering::Equal && on(q1, q2, p2))
}

/// Returns whether the bounding boxes of two segments share a point.
fn boxes_meet(p1: Point, p2: Point, q1: Point, q2: Point) -> bool {
    let (p_low, p_high) = bounds(p1, p2);
    let (q_low, q_high) = bounds(q1, q2);
    p_low.0 <= q_high.0
        && q_low.0 <= p_high.0
        && p_low.1 <= q_high.1
        && q_low.1 <= p_high.1
}

/// Returns whether `point` lies in the bounding box of `a` and `b`.
fn within_box(a: Point, b: Point, point: Point) -> bool {
    let (low, high) = bounds(a, b);
    low.0 <= point.0 && point.0 <= high.0 && low.1 <= point.1 && point.1 <= high.1
}

/// Returns the least and the most of each coordinate of `a` and `b`.
fn bounds(a: Point, b: Point) -> (Point, Point) {
    let (low_x, high_x) = if a.0 <= b.0 { (a.0, b.0) } else { (b.0, a.0) };
    let (low_z, high_z) = if a.1 <= b.1 { (a.1, b.1) } else { (b.1, a.1) };
    ((low_x, low_z), (high_x, high_z))
}

/// Returns the sign of the cross product of `b - a` and `c - a`: which side
/// of the line through `a` and `b` the point `c` lies on, or `Equal` on it.
fn orientation(a: Point, b: Point, c: Point) -> Ordering {
    let (ax, az) = (Exact::of(a.0), Exact::of(a.1));
    let left = Exact::of(b.0).minus(&ax).times(&Exact::of(c.1).minus(&az));
    let right = Exact::of(b.1).minus(&az).times(&Exact::of(c.0).minus(&ax));
    left.minus(&right).sign()
}

/// Returns the sign of the dot product of `a - v` and `c - v`.
fn dot_sign(a: Point, v: Point, c: Point) -> Ordering {
    let (vx, vz) = (Exact::of(v.0), Exact::of(v.1));
    let along_x = Exact::of(a.0).minus(&vx).times(&Exact::of(c.0).minus(&vx));
    let along_z = Exact::of(a.1).minus(&vz).times(&Exact::of(c.1).minus(&vz));
    along_x.plus(&along_z).sign()
}

/// A number of any size, exactly: a sign, and a magnitude of 32-bit digits,
/// lowest first, times 2^(32 · `shift`).
#[derive(Clone, Debug)]
struct Exact {
    negative: bool,
    digits: Vec<u32>,
    shift: i64,
}

impl Exact {
    /// The finite number `value`, exactly.
    fn of(value: f64) -> Self {
        let bits = value.to_bits();
        let negative = bits >> 63 == 1;
        let biased = ((bits >> 52) & 0x7ff) as i64;
        let fraction = bits & ((1 << 52) - 1);
        // value = mantissa · 2^exponent, as IEEE 754 lays out a finite f64.
        let (mantissa, exponent) = match biased {
            0 => (fraction, -1074),
            _ => (fraction | (1 << 52), biased - 1075),
        };
        let shift = exponent.div_euclid(32);
        let wide = u128::from(mantissa) << exponent.rem_euclid(32);
        let digits = (0..3).map(|i| (wide >> (32 * i)) as u32).collect();
        Self {
            negative,
            digits,
            shift,
        }
    }

    /// Returns the digits of the magnitude at the shift `shift`, which is at
    /// most this number's.
    fn digits_at(&self, shift: i64) -> Vec<u32> {
        let pad = (self.shift - shift) as usize;
        let mut digits = vec![0; pad];
        digits.extend_from_slice(&self.digits);
        digits
    }

    fn plus(&self, other: &Self) -> Self {
        let shift = if self.shift <= other.shift {
            self.shift
        } else {
            other.shift
        };
        let (a, b) = (self.digits_at(shift), other.digits_at(shift));
        let (negative, digits) = if self.negative == other.negative {
            (self.negative, add(&a, &b))
        } else {
            match compare(&a, &b) {
                Ordering::Less => (other.negative, subtract(&b, &a)),
                _ => (self.negative, subtract(&a, &b)),
            }
        };
        Self {
            negative,
            digits,
            shift,
        }
    }

    fn minus(&self, other: &Self) -> Self {
        let negated = Self {
            negative: !other.negative,
            ..other.clone()
        };
        self.plus(&negated)
    }

    fn times(&self, other: &Self) -> Self {
        let mut digits = vec![0u32; self.digits.len() + other.digits.len()];
        for (i, &a) in self.digits.iter().enumerate() {
            let mut carry = 0u64;
            for (j, &b) in other.digits.iter().enumerate() {
                let sum = u64::from(a) * u64::from(b) + u64::from(digits[i + j]) + carry;
                digits[i + j] = sum as u32;
                carry = sum >> 32;
            }
            let mut k = i + other.digits.len();
            while carry > 0 {
                let sum = u64::from(digits[k]) + carry;
                digits[k] = sum as u32;
                carry = sum >> 32;
                k += 1;
            }
        }
        Self {
            negative: self.negative != other.negative,
            digits,
            shift: self.shift + other.shift,
        }
    }

    fn sign(&self) -> Ordering {
        match (self.digits.iter().all(|&digit| digit == 0), self.negative) {
            (true, _) => Ordering::Equal,
            (false, true) => Ordering::Less,
            (false, false) => Ordering::Greater,
        }
    }
}

/// Returns the sum of two magnitudes.
fn add(a: &[u32], b: &[u32]) -> Vec<u32> {
    let length = if a.len() >= b.len() { a.len() } else { b.len() };
    let mut sum = Vec::with_capacity(length + 1);
    let mut carry = 0u64;
    for i in 0..length {
        let digit = u64::from(a.get(i).copied().unwrap_or(0))
            + u64::from(b.get(i).copied().unwrap_or(0))
            + carry;
        sum.push(digit as u32);
        carry = digit >> 32;
    }
    sum.push(carry as u32);
    sum
}

/// Returns `a` less `b`, two magnitudes with `a` at least `b`.
fn subtract(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut difference = Vec::with_capacity(a.len());
    let mut borrow = 0i64;
    for (i, &digit) in a.iter().enumerate() {
        let mut value =
            i64::from(digit) - i64::from(b.get(i).copied().unwrap_or(0)) - borrow;
        borrow = 0;
        if value < 0 {
            value += 1 << 32;
            borrow = 1;
        }
        difference.push(value as u32);
    }
    difference
}

/// Compares two magnitudes.
fn compare(a: &[u32], b: &[u32]) -> Ordering {
    let length = if a.len() >= b.len() { a.len() } else { b.len() };
    for i in (0..length).rev() {
        let (x, y) = (
            a.get(i).copied().unwrap_or(0),
            b.get(i).copied().unwrap_or(0),
        );
        match x.cmp(&y) {
            Ordering::Equal => continue,
            other => return other,
        }
    }
    Ordering::Equal
}
