//! Truncated Taylor series
//!
//! This module represents a value and its derivatives at a column as a
//! [`Taylor`] polynomial in the x and z offsets. Coefficients follow
//! increasing degree, then decreasing powers of x within a degree, as in 1,
//! x, z, x², xz, z², x³.
//!
//! Each coefficient divides a derivative by the factorials of its powers. The
//! xz coefficient is ∂²f/∂x∂z and the x² coefficient is half of ∂²f/∂x².
//!
//! Truncated polynomial arithmetic preserves the order of operations for all
//! shared coefficients. The value and gradient therefore agree bit for bit
//! with the corresponding `f64` and [`Jet2`] operations even when higher
//! derivatives are also needed.
//!
//! [`Jet2`]: crate::Jet2

use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::jet::Jet;

/// The highest order carried. A slope-smoothed field's interior carries one
/// order more than is asked of the field, so a field's gradient, order 1,
/// is exact through a chain of 3 slope-smoothed fields, each following the
/// next, the deepest the one checker lets through.
pub(crate) const MAX_ORDER: u8 = 4;

const _: () = assert!(
    MAX_ORDER as u32 == crate::check::DEEPEST_SLOPE_SMOOTHED_CHAIN + 1,
    "a gradient is order 1, and each slope-smoothed field of a chain adds one"
);

/// The number of coefficients of the highest order.
pub(crate) const MAX_TERMS: usize = terms(MAX_ORDER);

/// The power of x of each coefficient.
const X: [u8; MAX_TERMS] = [0, 1, 0, 2, 1, 0, 3, 2, 1, 0, 4, 3, 2, 1, 0];

/// The power of z of each coefficient.
const Z: [u8; MAX_TERMS] = [0, 0, 1, 0, 1, 2, 0, 1, 2, 3, 0, 1, 2, 3, 4];

/// Returns how many coefficients a series of `order` holds.
pub(crate) const fn terms(order: u8) -> usize {
    let order = order as usize;
    (order + 1) * (order + 2) / 2
}

/// Returns where the coefficient of xᵃzᵇ is held.
pub(crate) const fn index(a: u8, b: u8) -> usize {
    let degree = (a + b) as usize;
    degree * (degree + 1) / 2 + b as usize
}

/// Returns the degree of the coefficient held at `term`.
const fn degree(term: usize) -> u8 {
    X[term] + Z[term]
}

/// A number with its derivatives over a column's position, up to the order
/// whose number of coefficients is `N`: 1, 3, 6, 10 or 15.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Taylor<const N: usize>(pub(crate) [f64; N]);

impl<const N: usize> Taylor<N> {
    /// The order of the derivatives held.
    pub(crate) const ORDER: u8 = degree(N - 1);

    /// Returns the position's coordinate along `axis`, 0 for x or 1 for z,
    /// where it's `value`.
    pub(crate) fn variable(value: f64, axis: usize) -> Self {
        let mut terms = [0.0; N];
        terms[0] = value;
        if N > 1 {
            terms[1 + axis] = 1.0;
        }
        Self(terms)
    }

    /// Returns the series whose coefficients are `terms`, cut to this order,
    /// or with 0 for the coefficients past the end of `terms`.
    pub(crate) fn from_terms(terms: &[f64]) -> Self {
        let mut held = [0.0; N];
        for (held, term) in held.iter_mut().zip(terms) {
            *held = *term;
        }
        Self(held)
    }

    /// Returns the series with its value replaced by `value`.
    pub(crate) fn with_value(mut self, value: f64) -> Self {
        self.0[0] = value;
        self
    }

    /// Adds the coefficients of `other` of degree `from` and higher.
    pub(crate) fn add_from_degree(&mut self, from: u8, other: &Self) {
        for term in index(from, 0)..N {
            self.0[term] += other.0[term];
        }
    }

    /// Returns the derivative along `axis`, 0 for x or 1 for z, whose
    /// coefficients of this order's degree are left 0: they'd need the
    /// next order's.
    pub(crate) fn derivative(self, axis: usize) -> Self {
        let mut terms = [0.0; N];
        for (term, held) in terms.iter_mut().enumerate() {
            let (a, b) = (X[term], Z[term]);
            if a + b >= Self::ORDER {
                continue;
            }
            let (from, power) = match axis {
                0 => (index(a + 1, b), a + 1),
                _ => (index(a, b + 1), b + 1),
            };
            *held = self.0[from] * f64::from(power);
        }
        Self(terms)
    }

    /// Returns |self|, with every derivative 0 where the value is exactly 0.
    pub(crate) fn abs(self) -> Self {
        let value = self.0[0];
        if value < 0.0 {
            -self
        } else if value == 0.0 {
            Self([0.0; N])
        } else {
            self
        }
    }
}

impl<const N: usize> Jet for Taylor<N> {
    fn constant(value: f64) -> Self {
        let mut terms = [0.0; N];
        terms[0] = value;
        Self(terms)
    }

    fn value(self) -> f64 {
        self.0[0]
    }
}

impl<const N: usize> Add for Taylor<N> {
    type Output = Self;

    fn add(mut self, other: Self) -> Self {
        for (term, other) in self.0.iter_mut().zip(other.0) {
            *term += other;
        }
        self
    }
}

impl<const N: usize> Sub for Taylor<N> {
    type Output = Self;

    fn sub(mut self, other: Self) -> Self {
        for (term, other) in self.0.iter_mut().zip(other.0) {
            *term -= other;
        }
        self
    }
}

impl<const N: usize> Neg for Taylor<N> {
    type Output = Self;

    fn neg(self) -> Self {
        Self(self.0.map(|term| -term))
    }
}

#[allow(
    clippy::suspicious_arithmetic_impl,
    reason = "a product of polynomials adds products of coefficients"
)]
impl<const N: usize> Mul for Taylor<N> {
    type Output = Self;

    /// The product of the polynomials, cut to this order. Each coefficient
    /// sums its products by rising index of `self`'s coefficient.
    fn mul(self, other: Self) -> Self {
        let mut product = [0.0; N];
        for (k, held) in product.iter_mut().enumerate() {
            let mut sum = None;
            for i in 0..=k {
                if X[i] <= X[k] && Z[i] <= Z[k] {
                    let j = index(X[k] - X[i], Z[k] - Z[i]);
                    let term = self.0[i] * other.0[j];
                    sum = Some(match sum {
                        None => term,
                        Some(sum) => sum + term,
                    });
                }
            }
            *held = sum.unwrap_or(0.0);
        }
        Self(product)
    }
}

#[allow(
    clippy::suspicious_arithmetic_impl,
    reason = "a quotient of polynomials subtracts products of coefficients"
)]
impl<const N: usize> Div for Taylor<N> {
    type Output = Self;

    /// The quotient of the polynomials, cut to this order: each coefficient
    /// is (aₖ − Σ qᵢ·bₖ₋ᵢ) / b₀, over the quotient's coefficients qᵢ worked
    /// out before it, by rising index. For the gradient that's the quotient
    /// rule as [`Jet2`](crate::Jet2) has it.
    fn div(self, other: Self) -> Self {
        let mut quotient = [0.0; N];
        quotient[0] = self.0[0] / other.0[0];
        for k in 1..N {
            let mut sum = None;
            for i in 0..k {
                if X[i] <= X[k] && Z[i] <= Z[k] {
                    let j = index(X[k] - X[i], Z[k] - Z[i]);
                    let term = quotient[i] * other.0[j];
                    sum = Some(match sum {
                        None => term,
                        Some(sum) => sum + term,
                    });
                }
            }
            quotient[k] = (self.0[k] - sum.unwrap_or(0.0)) / other.0[0];
        }
        Self(quotient)
    }
}

impl<const N: usize> Add<f64> for Taylor<N> {
    type Output = Self;

    fn add(mut self, constant: f64) -> Self {
        self.0[0] += constant;
        self
    }
}

impl<const N: usize> Sub<f64> for Taylor<N> {
    type Output = Self;

    fn sub(mut self, constant: f64) -> Self {
        self.0[0] -= constant;
        self
    }
}

impl<const N: usize> Mul<f64> for Taylor<N> {
    type Output = Self;

    fn mul(self, constant: f64) -> Self {
        Self(self.0.map(|term| term * constant))
    }
}

impl<const N: usize> Div<f64> for Taylor<N> {
    type Output = Self;

    fn div(self, constant: f64) -> Self {
        Self(self.0.map(|term| term / constant))
    }
}

#[cfg(test)]
mod tests {
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    use super::*;
    use crate::Jet2;

    /// A few numbers with every sign and some awkward bits.
    const SAMPLES: [f64; 6] = [0.3, -1.7, 2.0e-3, 13.25, -0.0, 1.0 / 3.0];

    fn jet2(value: f64, gradient: [f64; 2]) -> (Jet2, Taylor<3>) {
        (
            Jet2 { value, gradient },
            Taylor([value, gradient[0], gradient[1]]),
        )
    }

    #[test]
    fn the_first_order_gives_a_jet2s_bits() {
        for (i, &a) in SAMPLES.iter().enumerate() {
            for &b in &SAMPLES[i..] {
                let (x, tx) = jet2(a, [b, a * 0.7]);
                let (y, ty) = jet2(b + 0.5, [a - 0.1, b]);
                let same = |jet: Jet2, taylor: Taylor<3>| {
                    let bits = |v: [f64; 3]| v.map(f64::to_bits);
                    assert_eq!(
                        bits([jet.value, jet.gradient[0], jet.gradient[1]]),
                        bits(taylor.0)
                    );
                };
                same(x * y, tx * ty);
                same(x / y, tx / ty);
                same(x + y, tx + ty);
                same(x - y, tx - ty);
                same(x * a, tx * a);
                same(x / (b + 2.0), tx / (b + 2.0));
            }
        }
    }

    #[test]
    fn lower_coefficients_keep_their_bits_at_higher_orders() {
        let x = |value: f64| {
            Taylor::<15>([
                value, 0.3, -1.1, 0.25, 0.5, -0.75, 0.1, 0.2, 0.3, 0.4, 1.0, 2.0, 3.0,
                4.0, 5.0,
            ])
        };
        let y = |value: f64| {
            Taylor::<15>([
                value, -0.6, 0.9, 1.5, -0.5, 0.125, 0.7, -0.2, 0.0, 0.6, -1.0, 0.5, 0.25,
                2.0, 1.0,
            ])
        };
        let cut = |t: Taylor<15>| Taylor::<6>::from_terms(&t.0);
        for &a in &SAMPLES {
            let (big_x, big_y) = (x(a), y(a + 3.0));
            let (small_x, small_y) = (cut(big_x), cut(big_y));
            assert_eq!(cut(big_x * big_y), small_x * small_y);
            assert_eq!(cut(big_x / big_y), small_x / small_y);
        }
    }

    #[test]
    fn a_product_and_a_quotient_are_those_of_the_polynomials() {
        // (1 + x)(1 − z) = 1 + x − z − xz, and 1 / (1 − x) = 1 + x + x² + ….
        let x = Taylor::<10>::variable(0.0, 0);
        let z = Taylor::<10>::variable(0.0, 1);
        let product = (x + 1.0) * (Taylor::constant(1.0) - z);
        assert_eq!(
            product.0,
            [1.0, 1.0, -1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
        let quotient = Taylor::<10>::constant(1.0) / (Taylor::constant(1.0) - x);
        assert_eq!(
            quotient.0,
            [1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn a_derivative_lowers_each_power() {
        // f = x²z + 3z³: ∂f/∂x = 2xz, ∂f/∂z = x² + 9z².
        let mut terms = [0.0; 10];
        terms[index(2, 1)] = 1.0;
        terms[index(0, 3)] = 3.0;
        let f = Taylor(terms);
        let mut along_x = [0.0; 10];
        along_x[index(1, 1)] = 2.0;
        let mut along_z = [0.0; 10];
        along_z[index(2, 0)] = 1.0;
        along_z[index(0, 2)] = 9.0;
        assert_eq!(f.derivative(0).0, along_x);
        assert_eq!(f.derivative(1).0, along_z);
    }
}
