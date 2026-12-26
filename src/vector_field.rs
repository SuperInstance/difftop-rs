//! Vector fields and flows: integral curves, equilibrium points.

use crate::tangent::TangentVector;
use nalgebra::DVector;

/// A smooth vector field on a manifold of dimension n.
/// Represented as a function from R^n to R^n.
pub struct VectorField {
    pub dimension: usize,
    /// The vector field as a function V: R^n -> R^n.
    #[allow(clippy::type_complexity)]
    pub f: Box<dyn Fn(&DVector<f64>) -> DVector<f64>>,
    /// Name of the vector field.
    pub name: String,
}

impl VectorField {
    pub fn new(
        name: &str,
        dimension: usize,
        f: impl Fn(&DVector<f64>) -> DVector<f64> + 'static,
    ) -> Self {
        Self {
            dimension,
            f: Box::new(f),
            name: name.to_string(),
        }
    }

    /// Evaluate the vector field at a point.
    pub fn evaluate(&self, p: &DVector<f64>) -> TangentVector {
        TangentVector::new(p.clone(), (self.f)(p))
    }

    /// Search for zeros of the field inside `bounds`: Newton's method from every
    /// point of a grid. A point is reported only if the field there is at most
    /// 1e-8 of its largest size on the grid. Zeros may be missed, so an empty
    /// result does not show that there are none. The grid is made coarser if it
    /// would have more than 100 000 points. Non-finite or reversed bounds give
    /// an empty result.
    pub fn find_equilibria_grid(
        &self,
        bounds: &[(f64, f64)],
        resolution: usize,
    ) -> Vec<DVector<f64>> {
        assert_eq!(bounds.len(), self.dimension);
        const MAX_POINTS: usize = 100_000;
        let usable = |&(lo, hi): &(f64, f64)| lo <= hi && (hi - lo).is_finite();
        if self.dimension == 0 || resolution == 0 || !bounds.iter().all(usable) {
            return Vec::new();
        }
        let mut per_side = resolution.min(MAX_POINTS);
        while per_side > 1
            && per_side
                .checked_pow(self.dimension.min(64) as u32)
                .is_none_or(|n| n > MAX_POINTS)
        {
            per_side -= 1;
        }
        if per_side == 1 && self.dimension > 64 {
            return Vec::new();
        }

        let mut grid = vec![DVector::zeros(self.dimension)];
        for (dim, &(lo, hi)) in bounds.iter().enumerate() {
            let step = (hi - lo) / per_side as f64;
            grid = grid
                .iter()
                .flat_map(|pt| {
                    (0..per_side).map(move |i| {
                        let mut next = pt.clone();
                        next[dim] = lo + step * (i as f64 + 0.5);
                        next
                    })
                })
                .collect();
        }
        let inside = |p: &DVector<f64>| {
            p.iter()
                .zip(bounds)
                .all(|(&x, &(lo, hi))| x >= lo && x <= hi)
        };
        let origin = DVector::zeros(self.dimension);
        if inside(&origin) {
            grid.push(origin);
        }

        let largest = grid
            .iter()
            .map(|p| (self.f)(p).amax())
            .filter(|a| a.is_finite())
            .fold(0.0, f64::max);
        let tolerance = 1e-8 * largest;
        let width = bounds.iter().map(|b| b.1 - b.0).fold(0.0, f64::max);

        let mut found: Vec<DVector<f64>> = Vec::new();
        for start in grid {
            let Some(zero) = self.newton(start, width) else {
                continue;
            };
            let residual = (self.f)(&zero).amax();
            if residual <= tolerance
                && inside(&zero)
                && !found.iter().any(|f| (f - &zero).amax() <= 1e-6 * width)
            {
                found.push(zero);
            }
        }
        found
    }

    fn newton(&self, mut x: DVector<f64>, width: f64) -> Option<DVector<f64>> {
        let n = self.dimension;
        let h = 1e-6 * width;
        for _ in 0..60 {
            let value = (self.f)(&x);
            if value.iter().any(|v| !v.is_finite()) {
                return None;
            }
            if value.amax() == 0.0 {
                break;
            }
            let mut jacobian = nalgebra::DMatrix::zeros(n, n);
            for i in 0..n {
                let (mut hi, mut lo) = (x.clone(), x.clone());
                hi[i] += h;
                lo[i] -= h;
                jacobian.set_column(i, &(((self.f)(&hi) - (self.f)(&lo)) / (2.0 * h)));
            }
            let Some(step) = jacobian.lu().solve(&value) else {
                break;
            };
            if step.iter().any(|v| !v.is_finite()) || step.amax() > 10.0 * width {
                break;
            }
            x -= &step;
            if step.amax() <= 1e-15 * width {
                break;
            }
        }
        Some(x)
    }
}

/// Classification of equilibrium points.
#[derive(Debug, Clone, PartialEq)]
pub enum EquilibriumType {
    /// Stable node/spiral.
    Stable,
    /// Unstable node/spiral.
    Unstable,
    /// Saddle point.
    Saddle,
    /// Center (neutrally stable).
    Center,
    /// Degenerate (need higher-order analysis).
    Degenerate,
}

/// Classify an equilibrium from the eigenvalues of its Jacobian.
///
/// `Center` means a center of the linearized system only. A zero eigenvalue, a
/// mix of zero and non-zero real parts, a non-square, empty or non-finite
/// matrix, or eigenvalues that could not be computed give `Degenerate`.
pub fn classify_equilibrium(jacobian: &nalgebra::DMatrix<f64>) -> EquilibriumType {
    let n = jacobian.nrows();
    if n == 0 || n != jacobian.ncols() || jacobian.iter().any(|v| !v.is_finite()) {
        return EquilibriumType::Degenerate;
    }
    let size = jacobian.amax();
    if size == 0.0 {
        return EquilibriumType::Degenerate;
    }
    // Scaling by a positive number keeps the signs of the real parts.
    let unit = jacobian / size;
    // Singular means a tiny smallest singular value. The determinant will not
    // do: it shrinks with the dimension even for a well-conditioned matrix.
    let singular = unit
        .clone()
        .try_svd(false, false, f64::EPSILON, 10_000)
        .is_none_or(|s| s.singular_values.min() <= 1e-12);
    if singular {
        return EquilibriumType::Degenerate;
    }
    let Some(schur) = nalgebra::linalg::Schur::try_new(unit, f64::EPSILON, 10_000) else {
        return EquilibriumType::Degenerate;
    };
    let real: Vec<f64> = schur.complex_eigenvalues().iter().map(|e| e.re).collect();
    let negative = real.iter().filter(|&&r| r < -1e-10).count();
    let positive = real.iter().filter(|&&r| r > 1e-10).count();
    if negative == n {
        EquilibriumType::Stable
    } else if positive == n {
        EquilibriumType::Unstable
    } else if negative + positive == n {
        EquilibriumType::Saddle
    } else if negative + positive == 0 {
        EquilibriumType::Center
    } else {
        EquilibriumType::Degenerate
    }
}

/// Integrate an integral curve of a vector field using RK4.
pub fn integral_curve(
    vf: &VectorField,
    start: &DVector<f64>,
    dt: f64,
    steps: usize,
) -> Vec<DVector<f64>> {
    let mut curve = Vec::with_capacity(steps + 1);
    let mut current = start.clone();
    curve.push(current.clone());

    for _ in 0..steps {
        let k1 = (vf.f)(&current);
        let p2 = &current + &k1 * (dt / 2.0);
        let k2 = (vf.f)(&p2);
        let p3 = &current + &k2 * (dt / 2.0);
        let k3 = (vf.f)(&p3);
        let p4 = &current + &k3 * dt;
        let k4 = (vf.f)(&p4);
        current = &current + (&k1 + &k2 * 2.0 + &k3 * 2.0 + &k4) * (dt / 6.0);
        curve.push(current.clone());
    }
    curve
}

/// The divergence of a vector field (using finite differences).
pub fn divergence(vf: &VectorField, p: &DVector<f64>, h: f64) -> f64 {
    let mut div = 0.0;
    for i in 0..vf.dimension {
        let mut p_plus = p.clone();
        let mut p_minus = p.clone();
        p_plus[i] += h;
        p_minus[i] -= h;
        let f_plus = (vf.f)(&p_plus);
        let f_minus = (vf.f)(&p_minus);
        div += (f_plus[i] - f_minus[i]) / (2.0 * h);
    }
    div
}

/// The curl of a 2D vector field (scalar curl = ∂V₂/∂x - ∂V₁/∂y).
pub fn curl_2d(vf: &VectorField, p: &DVector<f64>, h: f64) -> f64 {
    assert_eq!(vf.dimension, 2);
    let mut px = p.clone();
    let mut py = p.clone();
    px[0] += h;
    py[1] += h;
    let mut mx = p.clone();
    let mut my = p.clone();
    mx[0] -= h;
    my[1] -= h;

    let dv2_dx = ((vf.f)(&px)[1] - (vf.f)(&mx)[1]) / (2.0 * h);
    let dv1_dy = ((vf.f)(&py)[0] - (vf.f)(&my)[0]) / (2.0 * h);
    dv2_dx - dv1_dy
}

/// Predefined: constant vector field on R^n.
pub fn constant_vector_field(n: usize, value: DVector<f64>) -> VectorField {
    VectorField::new(&format!("constant_{}d", n), n, move |_: &DVector<f64>| {
        value.clone()
    })
}

/// Predefined: radial vector field V(x) = x.
pub fn radial_vector_field(n: usize) -> VectorField {
    VectorField::new(&format!("radial_{}d", n), n, |p: &DVector<f64>| p.clone())
}

/// Predefined: rotational vector field on R^2: V(x,y) = (-y, x).
pub fn rotational_vector_field() -> VectorField {
    VectorField::new("rotational_2d", 2, |p: &DVector<f64>| {
        DVector::from_vec(vec![-p[1], p[0]])
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_constant_vector_field() {
        let vf = constant_vector_field(2, DVector::from_vec(vec![1.0, 0.0]));
        let p = DVector::from_vec(vec![5.0, 3.0]);
        let tv = vf.evaluate(&p);
        assert!((tv.components[0] - 1.0).abs() < 1e-10);
        assert!((tv.components[1] - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_radial_equilibrium() {
        let vf = radial_vector_field(2);
        let eqs = vf.find_equilibria_grid(&[(-1.0, 1.0), (-1.0, 1.0)], 20);
        assert!(
            !eqs.is_empty(),
            "Origin should be an equilibrium of radial field"
        );
        // The origin should be near (0,0)
        let closest = eqs
            .iter()
            .min_by(|a, b| a.norm().partial_cmp(&b.norm()).unwrap())
            .unwrap();
        assert!(
            closest.norm() < 0.2,
            "Equilibrium near origin: {:?}",
            closest
        );
    }

    #[test]
    fn test_classify_stable() {
        // Stable: all negative eigenvalues
        let jac = nalgebra::DMatrix::from_row_slice(2, 2, &[-1.0, 0.0, 0.0, -2.0]);
        assert_eq!(classify_equilibrium(&jac), EquilibriumType::Stable);
    }

    #[test]
    fn test_classify_unstable() {
        let jac = nalgebra::DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 2.0]);
        assert_eq!(classify_equilibrium(&jac), EquilibriumType::Unstable);
    }

    #[test]
    fn test_classify_saddle() {
        let jac = nalgebra::DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, -1.0]);
        assert_eq!(classify_equilibrium(&jac), EquilibriumType::Saddle);
    }

    #[test]
    fn test_integral_curve_constant() {
        let vf = constant_vector_field(2, DVector::from_vec(vec![1.0, 0.0]));
        let start = DVector::from_vec(vec![0.0, 0.0]);
        let curve = integral_curve(&vf, &start, 0.1, 10);
        assert!((curve[10][0] - 1.0).abs() < 1e-6);
        assert!((curve[10][1]).abs() < 1e-6);
    }

    #[test]
    fn test_divergence_radial() {
        let vf = radial_vector_field(2);
        let p = DVector::from_vec(vec![1.0, 1.0]);
        let div = divergence(&vf, &p, 1e-5);
        assert!((div - 2.0).abs() < 1e-3, "div(x,y) = 2, got {}", div);
    }

    #[test]
    fn test_curl_rotational() {
        let vf = rotational_vector_field();
        let p = DVector::from_vec(vec![1.0, 0.0]);
        let c = curl_2d(&vf, &p, 1e-5);
        assert!((c - 2.0).abs() < 1e-3, "curl(-y,x) = 2, got {}", c);
    }
}
