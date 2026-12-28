//! Values with derivatives
//!
//! This module carries derivatives through arithmetic with the chain rule. A
//! [`Jet`] lets the same calculation return a plain `f64` or a [`Jet2`] with
//! the gradient over column positions.
//!
//! A jet's value is worked out by exactly the operations an `f64`'s is, in
//! the same order, so a value has the same bits whether its derivatives are
//! carried or not.

use std::ops::{Add, Div, Mul, Sub};

/// A number with, or without, its derivatives.
///
/// Arithmetic between two jets carries both one's derivatives; arithmetic
/// with an `f64` treats the `f64` as a constant.
pub trait Jet:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Add<f64, Output = Self>
    + Sub<f64, Output = Self>
    + Mul<f64, Output = Self>
    + Div<f64, Output = Self>
{
    /// Returns a constant: `value`, whose derivatives are 0.
    fn constant(value: f64) -> Self;

    /// Returns the number itself, without its derivatives.
    fn value(self) -> f64;
}

impl Jet for f64 {
    fn constant(value: f64) -> Self {
        value
    }

    fn value(self) -> f64 {
        self
    }
}

/// A number with its gradient over a column's position: its derivatives
/// along x and along z.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jet2 {
    /// The number.
    pub value: f64,
    /// Its derivatives along x and along z.
    pub gradient: [f64; 2],
}

impl Jet for Jet2 {
    fn constant(value: f64) -> Self {
        Self {
            value,
            gradient: [0.0; 2],
        }
    }

    fn value(self) -> f64 {
        self.value
    }
}

impl Jet2 {
    /// Returns a jet of `value` with the derivatives `derivative` makes of
    /// each of the gradient's two.
    fn with(value: f64, gradient: [f64; 2], derivative: impl Fn(f64) -> f64) -> Self {
        Self {
            value,
            gradient: gradient.map(derivative),
        }
    }
}

impl Add for Jet2 {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self {
            value: self.value + other.value,
            gradient: [
                self.gradient[0] + other.gradient[0],
                self.gradient[1] + other.gradient[1],
            ],
        }
    }
}

impl Sub for Jet2 {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        Self {
            value: self.value - other.value,
            gradient: [
                self.gradient[0] - other.gradient[0],
                self.gradient[1] - other.gradient[1],
            ],
        }
    }
}

#[allow(
    clippy::suspicious_arithmetic_impl,
    reason = "the product rule adds and multiplies"
)]
impl Mul for Jet2 {
    type Output = Self;

    /// The product rule: (ab)' = a'b + ab'.
    fn mul(self, other: Self) -> Self {
        let [a, b] = [self, other];
        let derivative = |da: f64, db: f64| da * b.value + a.value * db;
        Self {
            value: a.value * b.value,
            gradient: [
                derivative(a.gradient[0], b.gradient[0]),
                derivative(a.gradient[1], b.gradient[1]),
            ],
        }
    }
}

#[allow(
    clippy::suspicious_arithmetic_impl,
    reason = "the quotient rule subtracts and multiplies"
)]
impl Div for Jet2 {
    type Output = Self;

    /// The quotient rule, as (a/b)' = (a' − (a/b)·b') / b.
    fn div(self, other: Self) -> Self {
        let [a, b] = [self, other];
        let quotient = a.value / b.value;
        let derivative = |da: f64, db: f64| (da - quotient * db) / b.value;
        Self {
            value: quotient,
            gradient: [
                derivative(a.gradient[0], b.gradient[0]),
                derivative(a.gradient[1], b.gradient[1]),
            ],
        }
    }
}

impl Add<f64> for Jet2 {
    type Output = Self;

    fn add(self, constant: f64) -> Self {
        Self::with(self.value + constant, self.gradient, |d| d)
    }
}

impl Sub<f64> for Jet2 {
    type Output = Self;

    fn sub(self, constant: f64) -> Self {
        Self::with(self.value - constant, self.gradient, |d| d)
    }
}

impl Mul<f64> for Jet2 {
    type Output = Self;

    fn mul(self, constant: f64) -> Self {
        Self::with(self.value * constant, self.gradient, |d| d * constant)
    }
}

impl Div<f64> for Jet2 {
    type Output = Self;

    fn div(self, constant: f64) -> Self {
        Self::with(self.value / constant, self.gradient, |d| d / constant)
    }
}
