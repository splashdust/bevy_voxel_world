//! Bounds over columns
//!
//! This module represents the range of values a terrain component can produce
//! over a box of columns. A [`Bound`] lets live columns give chunk hints from
//! the settings and the box alone, without sampling the terrain.

/// The least and the most a value can be: every value lies in
/// `least..=most`. Either end may be infinite.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bound {
    /// The least the value can be.
    pub least: f64,
    /// The most the value can be.
    pub most: f64,
}

impl Bound {
    /// Returns the bound of a value known exactly.
    pub fn exactly(value: f64) -> Self {
        Self {
            least: value,
            most: value,
        }
    }

    /// Returns the bound from `a` to `b`, whichever is the lesser.
    pub fn between(a: f64, b: f64) -> Self {
        match a <= b {
            true => Self { least: a, most: b },
            false => Self { least: b, most: a },
        }
    }

    /// Returns whether the value is known exactly.
    pub fn is_exact(self) -> bool {
        self.least == self.most
    }

    /// Returns whether `value` lies within the bound.
    pub fn contains(self, value: f64) -> bool {
        self.least <= value && value <= self.most
    }

    /// Returns the least bound that holds both this bound and `other`.
    pub fn hull(self, other: Self) -> Self {
        Self {
            least: if other.least < self.least {
                other.least
            } else {
                self.least
            },
            most: if other.most > self.most {
                other.most
            } else {
                self.most
            },
        }
    }

    /// Returns the bound of a sum of a value of this bound and one of
    /// `other`.
    pub(crate) fn plus(self, other: Self) -> Self {
        Self {
            least: self.least + other.least,
            most: self.most + other.most,
        }
    }

    /// Returns the bound of a value of this bound less one of `other`.
    pub(crate) fn minus(self, other: Self) -> Self {
        Self {
            least: self.least - other.most,
            most: self.most - other.least,
        }
    }

    /// Returns the bound of a value of this bound times `factor`.
    pub(crate) fn times(self, factor: f64) -> Self {
        Self::between(self.least * factor, self.most * factor)
    }

    /// Returns the bound widened by `margin` at each end.
    pub(crate) fn widened(self, margin: f64) -> Self {
        Self {
            least: self.least - margin,
            most: self.most + margin,
        }
    }

    /// Returns the size of the bound's finite ends together, from which a
    /// margin for rounding is worked out.
    pub(crate) fn magnitude(self) -> f64 {
        let finite = |end: f64| if end.is_finite() { end.abs() } else { 0.0 };
        finite(self.least) + finite(self.most)
    }
}

/// Bounds over a box of columns on a value that varies across them: on the
/// value, on each component of its gradient, on its slope, the gradient's
/// length, and on the norms of its second and third derivatives: the most
/// its gradient can turn per unit of distance, and the most that can
/// change. Any of them may be infinite where nothing better is known.
///
/// A norm here is the most the derivatives make of unit steps: |H[u, v]|
/// for the Hessian H, and |T[u, v, w]| for the third derivatives T, over
/// every u, v and w of length 1. Where a value's derivatives jump, as a
/// curve's can where its tangents switch, the bounds hold the derivatives
/// worked out on either side.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoxBound {
    /// The bound on the value.
    pub value: Bound,
    /// The bounds on the gradient's components, along x and along z.
    pub gradient: [Bound; 2],
    /// The most the gradient's length can be.
    pub slope: f64,
    /// The most the Hessian's norm can be: its eigenvalue largest in size.
    pub hessian: f64,
    /// The most the norm of the third derivatives can be.
    pub third: f64,
}

impl BoxBound {
    /// Returns the bounds of a value known exactly, which doesn't vary.
    pub fn exactly(value: f64) -> Self {
        Self {
            value: Bound::exactly(value),
            gradient: [Bound::exactly(0.0); 2],
            slope: 0.0,
            hessian: 0.0,
            third: 0.0,
        }
    }

    /// Returns whether the value can't vary across the box.
    pub(crate) fn is_constant(&self) -> bool {
        self.slope == 0.0 && self.hessian == 0.0 && self.third == 0.0
    }
}

#[cfg_attr(
    not(feature = "precompute"),
    allow(dead_code, reason = "only the noise fields' bounds use these")
)]
impl BoxBound {
    /// Returns the bounds of a position's coordinate along `axis`, 0 for x
    /// or 1 for z, over `least..=most`.
    pub(crate) fn coordinate(axis: usize, least: f64, most: f64) -> Self {
        let mut gradient = [Bound::exactly(0.0); 2];
        gradient[axis] = Bound::exactly(1.0);
        Self {
            value: Bound { least, most },
            gradient,
            slope: 1.0,
            hessian: 0.0,
            third: 0.0,
        }
    }

    /// Returns the bounds of a sum of a value of these bounds and one of
    /// `other`'s.
    pub(crate) fn plus(self, other: Self) -> Self {
        let gradient = [0, 1].map(|axis| self.gradient[axis].plus(other.gradient[axis]));
        Self {
            value: self.value.plus(other.value),
            gradient,
            slope: least_of(self.slope + other.slope, length(gradient)),
            hessian: self.hessian + other.hessian,
            third: self.third + other.third,
        }
    }

    /// Returns the bounds of a value of these bounds less one of
    /// `other`'s.
    pub(crate) fn minus(self, other: Self) -> Self {
        self.plus(other.scaled(-1.0))
    }

    /// Returns the bounds of a value of these bounds plus `constant`.
    pub(crate) fn shifted(mut self, constant: f64) -> Self {
        self.value = self.value.plus(Bound::exactly(constant));
        self
    }

    /// Returns the bounds of a value of these bounds times `factor`.
    pub(crate) fn scaled(self, factor: f64) -> Self {
        let size = factor.abs();
        Self {
            value: self.value.times(factor),
            gradient: self.gradient.map(|component| component.times(factor)),
            slope: times_size(self.slope, size),
            hessian: times_size(self.hessian, size),
            third: times_size(self.third, size),
        }
    }

    /// Returns the bounds of a product of a value of these bounds and one
    /// of `other`'s: (ab)′ = a′b + ab′, (ab)″ = a″b + 2a′b′ + ab″ and
    /// (ab)‴ = a‴b + 3a″b′ + 3a′b″ + ab‴.
    pub(crate) fn times(self, other: Self) -> Self {
        let (a, b) = (self.value.size(), other.value.size());
        let gradient = [0, 1].map(|axis| {
            other
                .value
                .product(self.gradient[axis])
                .plus(self.value.product(other.gradient[axis]))
        });
        let slope = times_size(b, self.slope) + times_size(a, other.slope);
        Self {
            value: self.value.product(other.value),
            gradient,
            slope: least_of(slope, length(gradient)),
            hessian: times_size(b, self.hessian)
                + times_size(a, other.hessian)
                + 2.0 * times_size(self.slope, other.slope),
            third: times_size(b, self.third)
                + 3.0 * times_size(self.hessian, other.slope)
                + 3.0 * times_size(self.slope, other.hessian)
                + times_size(a, other.third),
        }
    }

    /// Returns the bounds of the reciprocal of a value of these bounds:
    /// (1/a)′ = −a′/a², (1/a)″ = 2a′a′/a³ − a″/a² and
    /// (1/a)‴ = −6a′a′a′/a⁴ + 6a′a″/a³ − a‴/a². Where the value can be 0,
    /// they're unbounded.
    pub(crate) fn reciprocal(self) -> Self {
        let Bound { least, most } = self.value;
        if !(least > 0.0 || most < 0.0) {
            return Self::unbounded();
        }
        let nearest = least_of(least.abs(), most.abs());
        let square = nearest * nearest;
        let inverse_square = Bound::between(1.0 / (least * least), 1.0 / (most * most));
        let gradient = self
            .gradient
            .map(|component| inverse_square.product(component).times(-1.0));
        Self {
            value: Bound::between(1.0 / least, 1.0 / most),
            gradient,
            slope: least_of(self.slope / square, length(gradient)),
            hessian: self.hessian / square
                + 2.0 * times_size(self.slope, self.slope) / (square * nearest),
            third: self.third / square
                + 6.0 * times_size(self.slope, self.hessian) / (square * nearest)
                + 6.0 * times_size(times_size(self.slope, self.slope), self.slope)
                    / (square * square),
        }
    }

    /// Returns the bounds of a quotient of a value of these bounds by one of
    /// `other`'s.
    pub(crate) fn divided(self, other: Self) -> Self {
        self.times(other.reciprocal())
    }

    /// Returns the bounds of the square of a value of these bounds.
    pub(crate) fn squared(self) -> Self {
        let Bound { least, most } = self.value;
        let size = self.value.size();
        let value = match (least >= 0.0, most <= 0.0) {
            (true, _) => Bound::between(least * least, most * most),
            (_, true) => Bound::between(most * most, least * least),
            _ => Bound {
                least: 0.0,
                most: size * size,
            },
        };
        let twice = self.value.times(2.0);
        let gradient = self.gradient.map(|component| twice.product(component));
        Self {
            value,
            gradient,
            slope: least_of(2.0 * times_size(size, self.slope), length(gradient)),
            hessian: 2.0 * times_size(self.slope, self.slope)
                + 2.0 * times_size(size, self.hessian),
            third: 6.0 * times_size(self.slope, self.hessian)
                + 2.0 * times_size(size, self.third),
        }
    }

    /// Returns the bounds of the size of a value of these bounds, whose
    /// gradient is the value's, or its negation, on either side of 0.
    pub(crate) fn magnitude_of(self) -> Self {
        let Bound { least, most } = self.value;
        if least >= 0.0 {
            return self;
        }
        if most <= 0.0 {
            return self.scaled(-1.0);
        }
        let largest = |bound: Bound| {
            let size = bound.size();
            Bound {
                least: -size,
                most: size,
            }
        };
        Self {
            value: Bound {
                least: 0.0,
                most: self.value.size(),
            },
            gradient: self.gradient.map(largest),
            ..self
        }
    }

    /// Returns the bounds with the value's bound cut to `within`, where the
    /// value is known to lie.
    pub(crate) fn within(mut self, within: Bound) -> Self {
        self.value = self.value.within(within);
        self
    }

    /// Returns the bounds widened against rounding: each by `margin` times
    /// its size, plus `margin` for the value.
    pub(crate) fn widened(self, margin: f64) -> Self {
        let slope = self.slope;
        let widen =
            |bound: Bound, base: f64| bound.widened(margin * (bound.magnitude() + base));
        Self {
            value: widen(self.value, 1.0),
            gradient: self.gradient.map(|component| widen(component, slope)),
            slope: slope + margin * slope,
            hessian: self.hessian + margin * self.hessian,
            third: self.third + margin * self.third,
        }
    }

    /// Returns bounds that hold anything.
    pub(crate) fn unbounded() -> Self {
        let all = Bound {
            least: f64::NEG_INFINITY,
            most: f64::INFINITY,
        };
        Self {
            value: all,
            gradient: [all; 2],
            slope: f64::INFINITY,
            hessian: f64::INFINITY,
            third: f64::INFINITY,
        }
    }
}

impl Bound {
    /// Returns the bound cut to `within`, where the value is known to lie.
    #[cfg_attr(
        not(feature = "precompute"),
        allow(dead_code, reason = "only the noise fields' bounds use it")
    )]
    pub(crate) fn within(self, within: Self) -> Self {
        Self {
            least: greatest_of(self.least, within.least),
            most: least_of(self.most, within.most),
        }
    }

    /// Returns the most a value of the bound can be in size.
    pub(crate) fn size(self) -> f64 {
        greatest_of(self.least.abs(), self.most.abs())
    }

    /// Returns the bound of a product of a value of this bound and one of
    /// `other`, where 0 times an infinite end is 0.
    pub(crate) fn product(self, other: Self) -> Self {
        let ends = [
            times_end(self.least, other.least),
            times_end(self.least, other.most),
            times_end(self.most, other.least),
            times_end(self.most, other.most),
        ];
        let mut bound = Self::exactly(ends[0]);
        for end in &ends[1..] {
            bound = bound.hull(Self::exactly(*end));
        }
        bound
    }
}

/// Returns the length of a gradient whose components lie in `gradient`.
pub(crate) fn length(gradient: [Bound; 2]) -> f64 {
    let [x, z] = gradient.map(Bound::size);
    (x * x + z * z).sqrt()
}

/// Returns `a` times `b`, two ends of bounds, where 0 times infinity is 0.
fn times_end(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 { 0.0 } else { a * b }
}

/// Returns `size` times `factor`, two sizes, where 0 times infinity is 0.
pub(crate) fn times_size(size: f64, factor: f64) -> f64 {
    times_end(size, factor)
}

/// Returns the lesser of `a` and `b`, or `b` where `a` is NaN.
pub(crate) fn least_of(a: f64, b: f64) -> f64 {
    if a < b { a } else { b }
}

/// Returns the greater of `a` and `b`, or `b` where `a` is NaN.
pub(crate) fn greatest_of(a: f64, b: f64) -> f64 {
    if a > b { a } else { b }
}
