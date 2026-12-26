//! Checks of repaired functions against plain independent answers, seed fixed.
use difftop_rs::*;
use nalgebra::{DMatrix, DVector};

fn v(x: &[f64]) -> DVector<f64> {
    DVector::from_row_slice(x)
}

#[test]
fn classification_matches_trace_and_determinant() {
    let mut seed = 5u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) % 7) as f64 - 3.0
    };
    for _ in 0..3000 {
        let (a, b, c, d) = (next(), next(), next(), next());
        let (trace, det) = (a + d, a * d - b * c);
        let want = if det < 0.0 {
            EquilibriumType::Saddle
        } else if det == 0.0 {
            EquilibriumType::Degenerate
        } else if trace < 0.0 {
            EquilibriumType::Stable
        } else if trace > 0.0 {
            EquilibriumType::Unstable
        } else {
            EquilibriumType::Center
        };
        let m = DMatrix::from_row_slice(2, 2, &[a, b, c, d]);
        assert_eq!(classify_equilibrium(&m), want, "{m}");
    }
    let bad = DMatrix::from_row_slice(1, 1, &[f64::NAN]);
    assert_eq!(classify_equilibrium(&bad), EquilibriumType::Degenerate);
}

#[test]
fn hodge_star_completes_the_volume_form() {
    // For a basis form e, e ^ *e is the volume form. That fixes the sign.
    for n in 1..=5usize {
        for k in 0..=n {
            let count = DifferentialForm::zero(k, n).components.len();
            for i in 0..count {
                let mut e = DifferentialForm::zero(k, n);
                e.components[i] = 1.0;
                let w = wedge(&e, &hodge_star(&e));
                assert_eq!(w.components, [1.0], "n={n} k={k} i={i}");
            }
        }
    }
    let above = DifferentialForm::zero(3, 2);
    assert!(hodge_star(&above).components.iter().all(|&c| c == 0.0));
}

#[test]
fn grid_search_reports_zeros_only() {
    let flat = constant_vector_field(1, v(&[0.05]));
    assert!(flat.find_equilibria_grid(&[(-1.0, 1.0)], 6).is_empty());

    let two = VectorField::new("two", 1, |p| v(&[(p[0] - 0.31) * (p[0] - 0.37)]));
    let mut found: Vec<f64> = two
        .find_equilibria_grid(&[(-1.0, 1.0)], 40)
        .iter()
        .map(|p| p[0])
        .collect();
    found.sort_by(f64::total_cmp);
    assert_eq!(found.len(), 2, "{found:?}");
    assert!((found[0] - 0.31).abs() < 1e-8 && (found[1] - 0.37).abs() < 1e-8);

    let outside = VectorField::new("outside", 1, |p| v(&[p[0]]));
    assert!(outside.find_equilibria_grid(&[(1.0, 2.0)], 10).is_empty());
    // A request for 10^16 points is cut down instead of exhausting memory.
    let four = radial_vector_field(4);
    assert_eq!(
        four.find_equilibria_grid(&[(-1.0, 1.0); 4], 10_000).len(),
        1
    );
}

#[test]
fn flow_analysis_does_not_overclaim() {
    let flat = constant_vector_field(1, v(&[1.0]));
    let a = analyze_flow(&flat, &[(-1.0, 1.0)], 5, 0.1, 2, 1);
    assert_eq!(format!("{:?}", classify_dynamics(&a)), "Unknown");
    let square = VectorField::new("square", 1, |p| v(&[p[0] * p[0]]));
    let a = analyze_flow(&square, &[(-1.0, 1.0)], 5, 0.1, 2, 1);
    assert_eq!(a.classifications, [EquilibriumType::Degenerate]);
}

#[test]
fn sphere_transitions_are_the_inversion() {
    for n in 1..=5 {
        let m = n_sphere_manifold(n);
        let p = DVector::from_fn(n, |i, _| 0.5 + i as f64 * 0.25);
        let got = m.atlas.transition_jacobian(0, 1, &p).unwrap();
        let f = |q: &DVector<f64>| q / q.dot(q);
        for j in 0..n {
            let mut hi = p.clone();
            let mut lo = p.clone();
            hi[j] += 1e-6;
            lo[j] -= 1e-6;
            let col = (f(&hi) - f(&lo)) / 2e-6;
            assert!((got.column(j) - col).norm() < 1e-5, "n={n}");
        }
        assert!(m
            .atlas
            .transition_jacobian(0, 1, &DVector::zeros(n))
            .is_none());
    }
}

#[test]
fn winding_and_orientation_refuse_impossible_input() {
    let circle = |t: f64| v(&[t.cos(), t.sin()]);
    let tangent = |t: f64| v(&[-t.sin(), t.cos()]);
    assert!(winding_number(&circle, &tangent, &v(&[1.0, 0.0]), 100).is_nan());
    assert!(winding_number(&circle, &tangent, &v(&[0.0, 0.0]), 0).is_nan());
    let flat = DMatrix::from_row_slice(2, 2, &[1.0, 2.0, 2.0, 4.0]);
    assert_eq!(orientation_sign(&flat, &DMatrix::identity(2, 2)), 0);
}

#[test]
fn exterior_derivative_of_one_forms() {
    // w = (x*y) dx + (x + z*z) dy + y dz on R^3, derivative by hand.
    let w = |p: &DVector<f64>| {
        DifferentialForm::from_components(1, 3, vec![p[0] * p[1], p[0] + p[2] * p[2], p[1]])
    };
    let p = v(&[0.7, -1.2, 0.4]);
    let got = exterior_derivative(&w, &p, 1e-5).components;
    let want = [1.0 - p[0], 0.0, 1.0 - 2.0 * p[2]];
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 1e-8, "{got:?}");
    }
    assert!(exterior_derivative(&w, &p, 0.0).components[0].is_nan());
}

#[test]
fn a_well_conditioned_matrix_with_a_tiny_determinant_is_classified() {
    let mut j = DMatrix::identity(10, 10) * -0.01;
    j[(0, 0)] = -1.0;
    assert_eq!(classify_equilibrium(&j), EquilibriumType::Stable);
    assert_eq!(classify_equilibrium(&-j), EquilibriumType::Unstable);
}
