# Changelog

## 0.3.2

Hardening release: version 0.3.1->0.3.2; README install snippet version synced; README related-crates cross-links; CI: fmt + clippy --all-targets + timeout/concurrency caps. Includes the 0.3.1 metadata fixes, which were pushed but never published (dirty Cargo.lock).

## 0.3.0

Fixed
- `classify_equilibrium` used a symmetric eigensolver on any matrix, so a
  rotation was called a saddle.
- `hodge_star` had a wrong sign in some degrees, for example `*dx` in the plane.
- `find_equilibria_grid` reported points where the field was merely small.
- Sphere transition maps were the identity in dimensions 1 and above 3.
- A winding number around a point on the curve is NaN, not a partial sum.
- `orientation_sign` gives 0 for a singular or non-square basis.

Breaking
- `exterior_derivative` now takes a form field and a point. The old one always
  returned zero.
- `hopf_invariant` is removed: it returned 1 for every input.
- `TransitionMap` is no longer `Clone` (cloning panicked).
- `DynamicsType::Unknown` is new, for no or degenerate equilibria.
- A zero Jacobian is `Degenerate`, not `Center`.
- Licence is MIT only, as the LICENSE file says.
