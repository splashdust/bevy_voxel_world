//! Noise fields: their octaves, styles, smoothing, warps, the settings
//! that follow other fields, and their seeds.

#![cfg(feature = "precompute")]

mod common;
mod golden;
mod noise;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use bvw_terrain_core::noise::{HessianJet, NoiseFields, basis};
use bvw_terrain_core::settings::{NoiseField, Style};
use bvw_terrain_core::{Jet2, Seed, Setting, TerrainSeed, hash};
use noise::{field, fields, key, over};

/// The value and gradient of an octave or a sum of them.
type Valued = (f64, [f64; 2]);

/// Evaluates the basis of `octave` and its gradient at R·p / λ + o.
fn octave_at(octave: &bvw_terrain_core::noise::Octave, p: [f64; 2]) -> Valued {
    let [c, s] = octave.rotation;
    let wavelength = octave.wavelength;
    let u = (c * p[0] - s * p[1]) / wavelength + octave.offset[0];
    let w = (s * p[0] + c * p[1]) / wavelength + octave.offset[1];
    let jet: Jet2 = basis(octave.corners, [u, w]);
    let [nu, nw] = jet.gradient;
    (
        jet.value,
        [
            (nu * c + nw * s) / wavelength,
            (-nu * s + nw * c) / wavelength,
        ],
    )
}

/// Applies `style` to the value and gradient.
fn shaped(style: Style, (n, g): Valued) -> Valued {
    let sign = if n > 0.0 {
        1.0
    } else if n < 0.0 {
        -1.0
    } else {
        0.0
    };
    match style {
        Style::Fbm => (n, g),
        Style::Ridged => {
            let t = 1.0 - n.abs();
            (2.0 * t * t - 1.0, g.map(|d| -4.0 * t * sign * d))
        }
        Style::Billow => (2.0 * n.abs() - 1.0, g.map(|d| 2.0 * sign * d)),
    }
}

/// The settings of a field at a column, read there.
struct Read {
    roughness: f64,
    valley: f64,
    slope: f64,
}

/// Evaluates `field` at `q` directly from the settings read at the column.
fn direct_value(
    fields: &NoiseFields,
    field: &NoiseField,
    q: [f64; 2],
    read: &Read,
) -> f64 {
    let mut sum = 0.0;
    let mut plain = (0.0, [0.0; 2]);
    let (mut amplitude, mut total) = (1.0, 0.0);
    for (index, octave) in fields.octaves(field.key).unwrap().enumerate() {
        let (n, g) = shaped(field.style, octave_at(&octave, q));
        if index > 0 {
            amplitude *= read.roughness;
        }
        let mut weight = amplitude;
        if index > 0 {
            let a = plain.0 / total;
            let da = plain.1.map(|d| d / total);
            let fs = field.feature_size;
            weight *= 1.0 - read.valley + read.valley * (a + 1.0) / 2.0;
            weight /= 1.0 + read.slope * fs * fs * (da[0] * da[0] + da[1] * da[1]);
        }
        sum += weight * n;
        plain.0 += amplitude * n;
        for (sum, d) in plain.1.iter_mut().zip(g) {
            *sum += amplitude * d;
        }
        total += amplitude;
    }
    sum / total
}

/// Returns the column centres of a spread of columns about the origin, and
/// some far out.
fn columns() -> Vec<[i32; 2]> {
    let mut columns = Vec::new();
    for i in -6..6 {
        for j in -6..6 {
            columns.push([i * 37 + j, j * 53 - i * 11]);
        }
    }
    columns.push([i32::MAX, i32::MIN]);
    columns.push([i32::MIN + 5, i32::MAX - 9]);
    columns
}

fn centre([x, z]: [i32; 2]) -> [f64; 2] {
    [f64::from(x) + 0.5, f64::from(z) + 0.5]
}

#[test]
fn each_octave_divides_the_wavelength_by_the_lacunarity_and_turns_by_the_rotation() {
    let mut f = field(1, 77, Style::Fbm);
    f.feature_size = 300.0;
    f.lacunarity = 2.5;
    f.octaves = 70;
    let fields = fields(vec![f.clone()]);
    let octaves: Vec<_> = fields.octaves(f.key).unwrap().collect();
    assert_eq!(octaves.len(), 70);
    let (mut wavelength, mut rotation) = (300.0, [1.0, 0.0]);
    let parent = Seed::effective(TerrainSeed(0x9e37_79b9_7f4a_7c15), 77).derive(0);
    for (index, octave) in octaves.iter().enumerate() {
        assert_eq!(octave.wavelength, wavelength, "octave {index}");
        assert_eq!(octave.rotation, rotation, "octave {index}");
        assert_eq!(octave.seed, parent.derive(index as u32), "octave {index}");
        assert_eq!(octave.corners, octave.seed.derive(0));
        for offset in octave.offset {
            assert!((0.0..256.0).contains(&offset), "octave {index}");
        }
        wavelength /= 2.5;
        let [c, s] = rotation;
        rotation = [0.8 * c - 0.6 * s, 0.6 * c + 0.8 * s];
    }
    // Each octave's offset is its own.
    assert_ne!(octaves[0].offset, octaves[1].offset);
    // Every octave is worked out, however much finer than a column.
    let read = Read {
        roughness: 0.5,
        valley: 0.0,
        slope: 0.0,
    };
    for column in columns().into_iter().take(30) {
        let value: f64 = fields.column(column).field(f.key).unwrap();
        let expected = direct_value(&fields, &f, centre(column), &read);
        assert!(
            (value - expected).abs() < 1e-12,
            "{value} against {expected}"
        );
    }
}

#[test]
fn a_field_divides_its_octaves_sum_by_the_sum_of_their_amplitudes() {
    for style in [Style::Fbm, Style::Ridged, Style::Billow] {
        let mut f = field(1, 5, style);
        f.roughness = 0.6.into();
        f.lacunarity = 2.2;
        let fields = fields(vec![f.clone()]);
        for column in columns() {
            let value: Jet2 = fields.column(column).field(f.key).unwrap();
            let read = Read {
                roughness: 0.6,
                valley: 0.0,
                slope: 0.0,
            };
            let expected = direct_value(&fields, &f, centre(column), &read);
            assert!(
                (value.value - expected).abs()
                    < tolerance(centre(column), 64.0 / 2.2 / 2.2 / 2.2),
                "{style:?} at {column:?}: {value:?} against {expected}"
            );
        }
    }
}

#[test]
fn ridged_and_billow_shape_each_octave() {
    let fbm = field(1, 9, Style::Fbm);
    let mut ridged = field(2, 9, Style::Ridged);
    let mut billow = field(3, 9, Style::Billow);
    for f in [&mut ridged, &mut billow] {
        f.octaves = 1;
    }
    let mut one = fbm.clone();
    one.octaves = 1;
    let fields = fields(vec![one.clone(), ridged.clone(), billow.clone()]);
    for column in columns() {
        let mut at = fields.column::<Jet2>(column);
        let n = at.field(one.key).unwrap();
        let r = at.field(ridged.key).unwrap();
        let b = at.field(billow.key).unwrap();
        let t = 1.0 - n.value.abs();
        assert!((r.value - (2.0 * t * t - 1.0)).abs() < 1e-15);
        assert!((b.value - (2.0 * n.value.abs() - 1.0)).abs() < 1e-15);
        let sign = n.value.signum();
        for axis in 0..2 {
            let d = n.gradient[axis];
            assert!(
                (r.gradient[axis] + 4.0 * t * sign * d).abs() < 1e-12 * (1.0 + d.abs())
            );
            assert!((b.gradient[axis] - 2.0 * sign * d).abs() < 1e-12 * (1.0 + d.abs()));
        }
    }
}

#[test]
fn valley_and_slope_smoothing_weigh_each_octave_by_the_plain_sum_before_it() {
    for style in [Style::Fbm, Style::Ridged, Style::Billow] {
        for (valley, slope) in [(1.0, 0.0), (0.0, 3.0), (0.7, 1.5)] {
            let mut f = field(1, 21, style);
            f.feature_size = 90.0;
            f.valley_smoothing = valley.into();
            f.slope_smoothing = slope.into();
            let fields = fields(vec![f.clone()]);
            for column in columns() {
                let value: f64 = fields.column(column).field(f.key).unwrap();
                let read = Read {
                    roughness: 0.5,
                    valley,
                    slope,
                };
                let expected = direct_value(&fields, &f, centre(column), &read);
                assert!(
                    (value - expected).abs() < tolerance(centre(column), 90.0 / 8.0),
                    "{style:?}, v {valley}, s {slope} at {column:?}: {value} against {expected}"
                );
            }
        }
    }
}

/// Returns the bits of a jet's numbers, each `-0.0` as `+0.0`.
fn bits(numbers: &[f64]) -> Vec<u64> {
    numbers
        .iter()
        .map(|&n| if n == 0.0 { 0 } else { n.to_bits() })
        .collect()
}

#[test]
fn smoothing_that_reads_0_changes_nothing_bit_for_bit() {
    // A curve that reads 0 wherever the other field is works the factors
    // out, where the number 0 leaves them out.
    let other = field(9, 99, Style::Fbm);
    let zero = over(other.key, &[(-1.0, 0.0), (1.0, 0.0)]);
    for style in [Style::Fbm, Style::Ridged, Style::Billow] {
        let mut plain = field(1, 3, style);
        plain.warp_strength = 30.0.into();
        let mut smoothed = plain.clone();
        smoothed.key = key(2);
        smoothed.valley_smoothing = zero.clone();
        smoothed.slope_smoothing = zero.clone();
        let fields = fields(vec![plain.clone(), smoothed.clone(), other.clone()]);
        for column in columns() {
            let a: HessianJet = fields.column(column).field(plain.key).unwrap();
            let b: HessianJet = fields.column(column).field(smoothed.key).unwrap();
            assert_eq!(
                bits(&[a.value]),
                bits(&[b.value]),
                "{style:?} at {column:?}"
            );
            assert_eq!(
                bits(&a.gradient),
                bits(&b.gradient),
                "{style:?} at {column:?}"
            );
            assert_eq!(
                bits(&a.hessian.concat()),
                bits(&b.hessian.concat()),
                "{style:?} at {column:?}"
            );
            let value: f64 = fields.column(column).field(plain.key).unwrap();
            assert_eq!(value.to_bits(), a.value.to_bits());
        }
    }
}

#[test]
fn the_warp_moves_where_the_field_reads_its_octaves() {
    let mut f = field(1, 31, Style::Ridged);
    f.warp_strength = 45.0.into();
    f.warp_size = 120.0;
    f.warp_octaves = 3;
    let fields = fields(vec![f.clone()]);
    for column in columns().into_iter().take(60) {
        let p = centre(column);
        let mut at = fields.column::<f64>(column);
        let value = at.field(f.key).unwrap();
        let displacement = at.warp(f.key).unwrap();
        let mut expected_displacement = [0.0; 2];
        for (axis, moved) in expected_displacement.iter_mut().enumerate() {
            let (mut sum, mut total, mut amplitude) = (0.0, 0.0, 1.0);
            for octave in fields.warp_octaves(f.key, axis).unwrap() {
                sum += amplitude * octave_at(&octave, p).0;
                total += amplitude;
                amplitude *= 0.5;
            }
            *moved = 45.0 * sum / total;
        }
        for axis in 0..2 {
            assert!(
                (displacement[axis] - expected_displacement[axis]).abs() < 1e-9,
                "{displacement:?} against {expected_displacement:?}"
            );
        }
        let q = [p[0] + displacement[0], p[1] + displacement[1]];
        let read = Read {
            roughness: 0.5,
            valley: 0.0,
            slope: 0.0,
        };
        let expected = direct_value(&fields, &f, q, &read);
        assert!(
            (value - expected).abs() < 1e-12,
            "{value} against {expected}"
        );
    }
    // Each axis, and each of its octaves, has a seed of its own.
    let seed = Seed::effective(TerrainSeed(0x9e37_79b9_7f4a_7c15), 31);
    for axis in 0..2 {
        let octaves: Vec<_> = fields.warp_octaves(f.key, axis).unwrap().collect();
        assert_eq!(octaves.len(), 3);
        for (index, octave) in octaves.iter().enumerate() {
            let expected = seed.derive(1).derive(axis as u32).derive(index as u32);
            assert_eq!(octave.seed, expected);
            assert_eq!(octave.wavelength, 120.0 / f64::from(1 << index));
        }
    }
}

#[test]
fn a_setting_that_follows_a_field_reads_it_at_the_column() {
    let other = field(9, 4004, Style::Billow);
    let roughness = over(other.key, &[(-0.5, 0.3), (0.6, 0.65)]);
    let valley = over(other.key, &[(-1.0, 0.0), (1.0, 1.0)]);
    let mut f = field(1, 12, Style::Fbm);
    f.roughness = roughness.clone();
    f.valley_smoothing = valley.clone();
    let fields = fields(vec![f.clone(), other.clone()]);
    for column in columns() {
        let mut at = fields.column::<f64>(column);
        let value = at.field(f.key).unwrap();
        let followed = at.field(other.key).unwrap();
        let read = Read {
            roughness: roughness.value(&mut |_: &_| followed),
            valley: valley.value(&mut |_: &_| followed),
            slope: 0.0,
        };
        let expected = direct_value(&fields, &f, centre(column), &read);
        let tolerance = tolerance(centre(column), 8.0);
        assert!(
            (value - expected).abs() < tolerance,
            "{value} against {expected}"
        );
    }
}

/// Returns the derivatives of `value` at `p` by central differences over
/// steps of 1 and 2, extrapolated to a step of 0 (Richardson's), whose
/// error falls with the step's fourth power where `value` is smooth.
fn central(value: impl Fn([f64; 2]) -> f64, p: [f64; 2]) -> [f64; 2] {
    let difference = |axis: usize, h: f64| {
        let mut ahead = p;
        let mut behind = p;
        ahead[axis] += h;
        behind[axis] -= h;
        (value(ahead) - value(behind)) / (2.0 * h)
    };
    [0, 1].map(|axis| (4.0 * difference(axis, 1.0) - difference(axis, 2.0)) / 3.0)
}

/// The tolerance for comparing the direct calculation with the field at
/// `p`. Rounding a lattice coordinate by one ulp matters near the limits
/// of `i32`.
fn tolerance(p: [f64; 2], finest: f64) -> f64 {
    1e-12 + 16.0 * f64::EPSILON * (p[0].abs() + p[1].abs()) / finest
}

/// A slope-smoothed, warped field whose roughness follows another, which is
/// warped and smoothed too.
fn smoothed_fields() -> (Vec<NoiseField>, NoiseField) {
    let mut followed = field(9, 1001, Style::Fbm);
    followed.feature_size = 70.0;
    followed.warp_strength = 20.0.into();
    followed.warp_size = 40.0;
    followed.valley_smoothing = 0.4.into();
    let mut f = field(1, 2002, Style::Fbm);
    f.feature_size = 50.0;
    f.octaves = 5;
    f.roughness = over(followed.key, &[(-0.4, 0.35), (0.4, 0.6)]);
    f.valley_smoothing = 0.3.into();
    f.slope_smoothing = 1.5.into();
    f.warp_strength = over(followed.key, &[(-1.0, 5.0), (1.0, 25.0)]);
    f.warp_size = 35.0;
    (vec![f.clone(), followed], f)
}

#[test]
fn a_slope_smoothed_fields_gradient_matches_central_differences() {
    let (list, f) = smoothed_fields();
    // Positions off the column centres, through fields 1,024 times the
    // size: a column of theirs is 1/1,024 of one of these.
    let fields = fields(scaled(&list, 1024.0));
    let value = |p: [f64; 2]| -> f64 {
        let column = [p[0].floor() as i32, p[1].floor() as i32];
        fields.column(column).field(f.key).unwrap()
    };
    let samples: Vec<([i32; 2], [f64; 2], [f64; 2])> = (0..300)
        .map(|sample| {
            let column = [sample * 3907 - 560_000, sample * 2453 - 364_000];
            let jet: Jet2 = fields.column(column).field(f.key).unwrap();
            (column, jet.gradient, central(value, centre(column)))
        })
        .collect();
    // The basis is C², so differences across a lattice cell's edge err by
    // as much as its third derivative's jump there allows: the errors are
    // measured against a typical gradient, not each one.
    let typical = samples
        .iter()
        .map(|(_, gradient, _)| gradient[0].abs() + gradient[1].abs())
        .sum::<f64>()
        / samples.len() as f64;
    for (column, gradient, measured) in &samples {
        for axis in 0..2 {
            let error = (gradient[axis] - measured[axis]).abs();
            assert!(
                error < 1e-5 * typical,
                "at {column:?}: {gradient:?} against {measured:?}"
            );
        }
    }
}

/// Three slope-smoothed fields, the first's warp strength following the
/// second and the second's roughness the third: the deepest chain the one
/// checker lets through. And a fourth, slope-smoothed too, whose valley
/// smoothing follows the first, which takes it only to its own order.
fn chained_fields() -> (Vec<NoiseField>, NoiseField, NoiseField) {
    let mut third = field(21, 3003, Style::Fbm);
    third.feature_size = 60.0;
    third.slope_smoothing = 1.0.into();
    third.warp_strength = 15.0.into();
    third.warp_size = 45.0;
    let mut second = field(22, 3004, Style::Ridged);
    second.feature_size = 55.0;
    second.slope_smoothing = 1.2.into();
    second.roughness = over(third.key, &[(-0.5, 0.4), (0.5, 0.6)]);
    let mut first = field(23, 3005, Style::Fbm);
    first.feature_size = 50.0;
    first.octaves = 5;
    first.slope_smoothing = 1.5.into();
    first.warp_strength = over(second.key, &[(-1.0, 5.0), (1.0, 25.0)]);
    first.warp_size = 35.0;
    let mut fourth = field(24, 3006, Style::Billow);
    fourth.feature_size = 45.0;
    fourth.slope_smoothing = 0.8.into();
    fourth.valley_smoothing = over(first.key, &[(-1.0, 0.2), (1.0, 0.6)]);
    let list = vec![fourth.clone(), first.clone(), second, third];
    (list, first, fourth)
}

#[test]
fn the_gradient_is_exact_through_the_deepest_chain_of_slope_smoothed_fields() {
    let (list, first, fourth) = chained_fields();
    let fields = fields(scaled(&list, 1024.0));
    for f in [&first, &fourth] {
        let value = |p: [f64; 2]| -> f64 {
            let column = [p[0].floor() as i32, p[1].floor() as i32];
            fields.column(column).field(f.key).unwrap()
        };
        let samples: Vec<([i32; 2], [f64; 2], [f64; 2])> = (0..200)
            .map(|sample| {
                let column = [sample * 4111 - 410_000, sample * 2659 - 270_000];
                let jet: Jet2 = fields.column(column).field(f.key).unwrap();
                (column, jet.gradient, central(value, centre(column)))
            })
            .collect();
        // As in the test of one slope-smoothed field, against a typical
        // gradient.
        let typical = samples
            .iter()
            .map(|(_, gradient, _)| gradient[0].abs() + gradient[1].abs())
            .sum::<f64>()
            / samples.len() as f64;
        for (column, gradient, measured) in &samples {
            for axis in 0..2 {
                let error = (gradient[axis] - measured[axis]).abs();
                assert!(
                    error < 1e-5 * typical,
                    "{} at {column:?}: {gradient:?} against {measured:?}",
                    f.name
                );
            }
        }
    }
}

/// Returns `list` with every length times `scale`.
fn scaled(list: &[NoiseField], scale: f64) -> Vec<NoiseField> {
    list.iter()
        .map(|field| {
            let mut field = field.clone();
            field.feature_size *= scale;
            field.warp_size *= scale;
            field.warp_strength = match &field.warp_strength {
                Setting::Number(n) => (n * scale).into(),
                Setting::Curve(_) => scale_points(&field.warp_strength, scale),
            };
            field
        })
        .collect()
}

/// Returns a points curve whose values are those of `setting`, a points
/// curve of numbers, times `scale`.
fn scale_points(setting: &Setting, scale: f64) -> Setting {
    let Setting::Curve(curve) = setting else {
        unreachable!()
    };
    let mut curve = (**curve).clone();
    if let bvw_terrain_core::CurveForm::Points { points, .. } = &mut curve.form {
        for point in points {
            if let Setting::Number(n) = point.value {
                point.value = (n * scale).into();
            }
        }
    }
    Setting::from(curve)
}

#[test]
fn a_slope_smoothed_fields_second_derivatives_match_central_differences() {
    let (list, f) = smoothed_fields();
    let fields = fields(scaled(&list, 1024.0));
    let gradient = |p: [f64; 2], axis: usize| -> f64 {
        let column = [p[0].floor() as i32, p[1].floor() as i32];
        let jet: Jet2 = fields.column(column).field(f.key).unwrap();
        jet.gradient[axis]
    };
    let mut samples = Vec::new();
    for sample in 0..200 {
        let column = [sample * 3907 - 560_000, sample * 2453 - 364_000];
        let p = centre(column);
        let jet: HessianJet = fields.column(column).field(f.key).unwrap();
        let plain: Jet2 = fields.column(column).field(f.key).unwrap();
        assert_eq!(plain.value.to_bits(), jet.value.to_bits());
        assert_eq!(
            plain.gradient.map(f64::to_bits),
            jet.gradient.map(f64::to_bits)
        );
        assert_eq!(jet.hessian[0][1].to_bits(), jet.hessian[1][0].to_bits());
        let measured = [0, 1].map(|axis| central(|p| gradient(p, axis), p));
        samples.push((column, jet.hessian, measured));
    }
    let typical = samples
        .iter()
        .map(|(_, hessian, _)| hessian.concat().iter().map(|d| d.abs()).sum::<f64>())
        .sum::<f64>()
        / samples.len() as f64;
    // The basis's third derivatives jump across each lattice cell's edge,
    // and differences of the gradient across one err by as much as the step
    // times the jump: a few samples meet one, so they're held to a looser
    // bound than the rest.
    let mut loose = 0;
    for (column, hessian, measured) in &samples {
        let mut error: f64 = 0.0;
        for axis in 0..2 {
            for along in 0..2 {
                let off = (hessian[axis][along] - measured[axis][along]).abs();
                error = if off > error { off } else { error };
            }
        }
        assert!(
            error < 2e-2 * typical,
            "at {column:?}: {hessian:?} against {measured:?}"
        );
        if error > 1e-5 * typical {
            loose += 1;
        }
    }
    assert!(loose <= samples.len() / 50, "{loose} samples are off");
}

#[test]
fn every_field_stays_within_plus_or_minus_one() {
    let other = field(9, 404, Style::Ridged);
    let mut list = vec![other.clone()];
    let mut index = 0;
    for style in [Style::Fbm, Style::Ridged, Style::Billow] {
        for (valley, slope) in [(0.0, 0.0), (1.0, 0.0), (0.0, 50.0), (1.0, 3.0)] {
            for roughness in [0.0, 0.5, 1.0, 1.7] {
                index += 1;
                let mut f = field(100 + index, index as u32, style);
                f.feature_size = 6.0;
                f.octaves = 6;
                f.roughness = roughness.into();
                f.valley_smoothing = valley.into();
                f.slope_smoothing = slope.into();
                f.warp_strength = over(other.key, &[(-1.0, 0.0), (1.0, 9.0)]);
                list.push(f);
            }
        }
    }
    let keys: Vec<_> = list.iter().map(|f| f.key).collect();
    let fields = fields(list);
    let mut reached: f64 = 0.0;
    for j in 0..48 {
        let mut tile = fields.tile::<f64>([-20, j * 40 - 1000], 0, [64, 40]);
        for key in &keys {
            for z in 0..40 {
                for x in 0..64 {
                    let value = tile.field(*key, [x, z]).unwrap();
                    assert!((-1.0..=1.0).contains(&value), "{value}");
                    reached = if value.abs() > reached {
                        value.abs()
                    } else {
                        reached
                    };
                }
            }
        }
    }
    assert!(reached > 0.9, "{reached}");
}

#[test]
fn a_column_works_out_each_field_once_and_only_when_asked() {
    let base = field(9, 1, Style::Fbm);
    let mut follower = field(1, 2, Style::Ridged);
    follower.roughness = over(base.key, &[(-1.0, 0.2), (1.0, 0.7)]);
    follower.warp_strength = over(base.key, &[(-1.0, 0.0), (1.0, 30.0)]);
    follower.slope_smoothing = over(base.key, &[(-1.0, 0.0), (1.0, 2.0)]);
    let idle = field(3, 3, Style::Billow);
    let fields = fields(vec![follower.clone(), idle.clone(), base.clone()]);
    let mut column = fields.column::<Jet2>([-7, 12]);
    for key in [base.key, follower.key, idle.key] {
        assert_eq!(column.evaluations(key), 0);
    }
    column.field(follower.key).unwrap();
    assert_eq!(column.evaluations(follower.key), 1);
    assert_eq!(column.evaluations(base.key), 1);
    assert_eq!(column.evaluations(idle.key), 0);
    column.field(base.key).unwrap();
    column.field(follower.key).unwrap();
    column.warp(follower.key).unwrap();
    assert_eq!(column.evaluations(follower.key), 1);
    assert_eq!(column.evaluations(base.key), 1);
    assert_eq!(column.evaluations(idle.key), 0);
    assert!(column.field(key(77)).is_none());
}

#[test]
fn seeds_derive_from_the_terrain_seed_and_each_fields_own_number() {
    let a = field(1, 10, Style::Fbm);
    let b = field(2, 20, Style::Ridged);
    let mut settings = common::settings();
    settings.noise_fields = vec![a.clone(), b.clone()];
    let before = NoiseFields::new(&settings);
    let first = before.octaves(a.key).unwrap().next().unwrap();
    let effective = Seed(hash(settings.seed.0, 10u32));
    assert_eq!(a.effective_seed(settings.seed), effective);
    assert_eq!(first.seed, effective.derive(0).derive(0));
    let value = |fields: &NoiseFields, key| -> Vec<u64> {
        columns()
            .into_iter()
            .map(|column| fields.column::<f64>(column).field(key).unwrap().to_bits())
            .collect()
    };
    // Another seed number changes its own field's values only.
    let mut renumbered = settings.clone();
    renumbered.noise_fields[0].seed = 11;
    let after = NoiseFields::new(&renumbered);
    assert_ne!(value(&before, a.key), value(&after, a.key));
    assert_eq!(value(&before, b.key), value(&after, b.key));
    // Another terrain seed changes every field's.
    let mut reseeded = settings.clone();
    reseeded.seed = TerrainSeed(settings.seed.0 ^ 1);
    let after = NoiseFields::new(&reseeded);
    assert_ne!(value(&before, a.key), value(&after, a.key));
    assert_ne!(value(&before, b.key), value(&after, b.key));
}

/// Returns the columns the fixture's fields are golden at: the origin and
/// negative coordinates, chunk borders, the columns at the first and the
/// last octave's lattice corners and half-way points nearest the origin,
/// and columns far out toward the `i32` limits.
fn golden_columns(fields: &NoiseFields, field: &NoiseField) -> Vec<(String, [i32; 2])> {
    let mut columns: Vec<(String, [i32; 2])> = [
        [0, 0],
        [-1, -1],
        [-1, 0],
        [0, -1],
        [-37, -4096],
        [-100_000, 12],
        [31, 31],
        [32, 32],
        [-32, -33],
        [-33, 32],
        [63, -64],
        [i32::MAX, i32::MAX],
        [i32::MIN, i32::MIN],
        [i32::MAX, i32::MIN],
        [2_000_000_000, -1_999_999_999],
    ]
    .into_iter()
    .map(|column| (format!("{column:?}"), column))
    .collect();
    let octaves: Vec<_> = fields.octaves(field.key).unwrap().collect();
    for (which, octave) in [("first", octaves[0]), ("last", octaves[octaves.len() - 1])] {
        for (point, step) in [("corner", 0.0), ("half-way point", 0.5)] {
            // The lattice point k + step past the offset, turned back from
            // the octave's rotation to the column's.
            let along = octave
                .offset
                .map(|offset| (offset.ceil() + step - offset) * octave.wavelength);
            let [c, s] = octave.rotation;
            let p = [c * along[0] + s * along[1], -s * along[0] + c * along[1]];
            let column = p.map(|p| p.floor() as i32);
            columns.push((format!("the {which} octave's {point} {column:?}"), column));
        }
    }
    columns
}

/// Returns the bounds' numbers, for a fixture.
fn bound_numbers(bound: &bvw_terrain_core::BoxBound) -> Vec<f64> {
    vec![
        bound.value.least,
        bound.value.most,
        bound.gradient[0].least,
        bound.gradient[0].most,
        bound.gradient[1].least,
        bound.gradient[1].most,
        bound.slope,
        bound.hessian,
        bound.third,
    ]
}

/// Adds `field`'s entries at `column`, labelled `label`: its value, its
/// gradient, its warp if it has one, and its second derivatives if it's
/// slope-smoothed.
fn add_column(
    entries: &mut golden::Entries,
    fields: &NoiseFields,
    field: &NoiseField,
    label: &str,
    column: [i32; 2],
) {
    let name = &field.name;
    let mut at = fields.column::<Jet2>(column);
    let jet = at.field(field.key).unwrap();
    let warp = at.warp(field.key).unwrap();
    let value: f64 = fields.column(column).field(field.key).unwrap();
    entries.numbers(format!("{name} at {label}"), [value]);
    entries.numbers(
        format!("{name}, gradient at {label}"),
        [jet.value, jet.gradient[0], jet.gradient[1]],
    );
    if !matches!(field.warp_strength, Setting::Number(n) if n == 0.0) {
        entries.numbers(
            format!("{name}, warp at {label}"),
            warp.iter()
                .flat_map(|axis| [axis.value, axis.gradient[0], axis.gradient[1]]),
        );
    }
    if !matches!(field.slope_smoothing, Setting::Number(n) if n == 0.0) {
        let jet: HessianJet = fields.column(column).field(field.key).unwrap();
        entries.numbers(
            format!("{name}, second derivatives at {label}"),
            [jet.hessian[0][0], jet.hessian[0][1], jet.hessian[1][1]],
        );
    }
}

#[test]
fn the_fixtures_noise_fields_are_golden() {
    let (fields, list) = noise::fixture();
    let mut entries = golden::Entries::default();
    for field in &list {
        let name = &field.name;
        for (label, column) in golden_columns(&fields, field) {
            add_column(&mut entries, &fields, field, &label, column);
        }
        for (label, columns) in [
            ("its own column at the origin", ([0, 0], [0, 0])),
            ("a chunk at the origin", ([0, 0], [31, 31])),
            ("a chunk below the origin", ([-32, -32], [-1, -1])),
            ("2,048 × 2,048 columns", ([-1024, -1024], [1023, 1023])),
            (
                "a chunk at the i32 limits",
                ([i32::MAX - 31, i32::MIN], [i32::MAX, i32::MIN + 31]),
            ),
            ("the plane", ([i32::MIN; 2], [i32::MAX; 2])),
        ] {
            let columns = bvw_terrain_core::noise::ColumnBox {
                least: columns.0,
                most: columns.1,
            };
            let bound = fields.bound(field.key, columns).unwrap();
            entries.numbers(format!("{name}, bound over {label}"), bound_numbers(&bound));
            if !matches!(field.warp_strength, Setting::Number(n) if n == 0.0) {
                let warp = fields.warp_bound(field.key, columns).unwrap();
                entries.numbers(
                    format!("{name}, warp's bound over {label}"),
                    warp.iter().flat_map(bound_numbers),
                );
            }
        }
    }
    golden::fixture!("noise_fields").check(&entries);
}

/// The Miri subset's: each of the fixture's fields at five of its golden
/// columns, never a bound over a box of them.
#[test]
fn miri_the_fixtures_noise_fields_are_golden_at_a_few_columns() {
    let (fields, list) = noise::fixture();
    let mut entries = golden::Entries::default();
    for field in &list {
        for (label, column) in golden::a_few(golden_columns(&fields, field)) {
            add_column(&mut entries, &fields, field, &label, column);
        }
    }
    golden::fixture!("noise_fields").check_some(&entries);
}
