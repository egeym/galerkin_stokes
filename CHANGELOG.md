# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Package layout
- One handle, clear subpackages: `import galerkin_stokes as gs`, then
  `gs.geometry` (shape parameterizations), `gs.solver`, `gs.optimizer`,
  `gs.optimizer.penalties`, `gs.optimizer.objectives`, `gs.viz`.
- `optimization/` is now `optimizer/`, split into `core` (StokesOptimizer,
  OptimizationResult), `penalties`, `objectives` (was `invariants`) and
  `gauge` (gauge_directions).
- The `Roughness` penalty is now `Sobolev`; `Roughness` still works.
- `dir(galerkin_stokes)` lists only the subpackages. Flat imports and the
  old module paths (`galerkin_stokes.optimization`, `galerkin_stokes.shapes`,
  ...) still work.
- Every `__init__` has static imports for type checkers, so VS Code
  (Pylance) completes the lazy names and shows their docstrings.

### Shapes and assemblies
- `HelicalRibbon`: a rectangular loft along a helix with flat-cut ends.
  Its parameters are `helix_radius`, `pitch`, `turns`, `width`, `thickness`,
  `angle` and `twist`, and `orientation="radial"` or `"flat"` sets which way
  the wide face looks. The section is a superellipse (edge sharpness `n`)
  and the ends use Rod's analytic profile (flatness `m`).
- `check()` no longer flags the two faces of a thin flat part as touching.

### Optimization
- `StokesOptimizer.run` no longer stops with a Cholesky `LinAlgError` when
  SLSQP tries a shape that breaks a validity condition (such as a negative
  radius) or cannot be solved. Such trial points get a value worse than any
  seen, so the line search backs off; the log counts them.
- `StokesOptimizer` keeps star-shaped parts (`RadialHarmonic`) at
  r(θ, φ) ≥ `radius_floor` × radius on a grid of directions (`radius_grid`).
  The constraint is linear in the radius and coefficients, so every SLSQP
  trial point satisfies it, and runs that used to reject most of their
  trial points as negative-radius shapes now reject none. The
  default floor is 0.05; `radius_floor=None` turns it off. The back-off
  stays as a safety net.

## [0.1.0] - 2026-11-27

First packaged release.

### Solver
- Single-layer Galerkin solver for the 11×11 grand resistance matrix in
  Kim–Karrila notation (A, B, C, G, H, M), with forward and adjoint
  gradients and a block solve for multi-part bodies.
- Optional Numba kernels and automatic cache sizing from available memory.

### Shapes and assemblies
- Sphere, Ellipsoid, Rod, Helix, RadialHarmonic and custom `Surface`s with
  named, differentiable parameters.
- CSG-like assemblies: `moved`, `rotated`, `at`, `mirrored`, `named`, `+`,
  shared `Param`s and the `ring`, `array`, `chain` and `mirror` patterns.
- Validity conditions for every shape: impossible shapes raise `ValueError`
  at construction and whenever values change, and become optimizer
  constraints.

### Optimization
- `StokesOptimizer` with covariant objectives (`contract`, `trace`, `norm`,
  `det`, `eigenvalues`), penalties, bounds, constraints and automatic gauge
  detection.

### Visualization
- `show`, `compare` and `sweep` body views with dimension lines and
  rotation arrows for the free parameters; `interact` notebook sliders.
- Traction, flow-field, resistance-structure, principal-axis and G/H
  irreducible-part plots.

### Packaging
- `src/` layout with the `core`, `geometry`, `solver`, `optimization`,
  `viz` and `legacy` subpackages. The earlier module paths
  (`galerkin_stokes.shapes`, `galerkin_stokes.optimizer`, ...) still import.
- `pyproject.toml` with the `numba`, `viz`, `notebook`, `pyvista`, `memory`,
  `all` and `dev` extras; BSD-3-Clause license; `CITATION.cff`; `py.typed`.
