# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Near-singular quadrature for `Composite` cross interactions. Nodes within
  `near_distance` node spacings of another part (default 4) get a graded polar
  rule about the closest point. Two unit spheres 0.01 apart now match
  Stimson–Jeffery to 2e-6. Before, the matrix was not positive definite at
  that gap. The shape Jacobian and adjoint gradient include the correction.
- Adjoint gradients by geometry covectors on the JAX backend.
  `adjoint_gradient` contracts the densities and objective weights into one
  3-vector per node pair. It then pulls the vectors back through the target
  tangents and, at the source nodes, through one vector-Jacobian product of
  the surface map per objective, so no pair array carries the parameter axis.
  The result agrees with the per-parameter contraction (still available as
  `StokesObject.covector_gradients = False`) to 1e-15.
- A matrix-free multipart solve for composites of many parts, chosen
  automatically once the dense matrices would not fit in memory (the
  `multipart` option of `StokesObject`).
  Conjugate gradients, preconditioned by each part's self block, solve the
  system. The cross interactions are applied by a CUDA kernel through CuPy, a
  JAX direct sum, or FMM3D's fast multipole method. The Jacobian and adjoint
  use velocity gradients from the same engine. Optional extras: `[cuda]` and
  `[fmm]`. The CUDA engine can also run in float32 with compensated sums
  (`multipart={"cuda_real": "compensated"}`): 22–26× faster, about 1e-7
  relative.

### Removed
- The backward-compatibility layer, since the package has no earlier users to
  support:
  - the `galerkin_stokes.legacy` subpackage: `optimize_shape` and
    `ShapeOptimizationResult` (use `StokesOptimizer`), `JaxGeometry` and
    `SurfaceMapGeometry` (use `Surface`, or subclass `Geometry`), and the
    `harmonic_helix` module;
  - the module paths from before the subpackages (`galerkin_stokes.shapes`,
    `galerkin_stokes.optimization`, ...) and the flat top-level names
    (`from galerkin_stokes import Rod`). The top level now holds only the
    subpackages and `__version__`;
  - the `StokesObject` keywords `shape_L`, `radius`, `surface` and `mesh`.
    `geometry` is now the first, required argument;
  - the aliases `StokesObject.harmonic_jacobian` (use `jacobian`), `Roughness`
    (use `Sobolev`) and `Shape.plot()` (use `show()`).
- `geometry.gauge.relabeling_directions` now takes a `Surface`.

### Changed
- The near-contact warning now appears only when the near quadrature is off
  (`multipart={"near_distance": 0}`).

### Fixed
- `Composite` parts' minimum gap is found with a k-d tree. The all-pairs
  distance array needed about 30 GB for two parts of 36k nodes.

### Shapes
- `Surface.symmetry(params)` detects the rotation axes (order 2 to 12, or
  continuous), mirrors and inversion under which the surface map is
  equivariant, about any center, and returns a `SymmetryReport`.
  `galerkin_stokes.geometry.symmetry.SymmetryGroup` is the interface for the
  groups the solver will exploit later; no group is implemented yet.
- `StokesOptimizer.run()` reports a symmetric starting shape when the
  objective is invariant, since the run then cannot leave its symmetry class.

### Solver
- `solve(jacobian=True)` on a shape with no free parameters raises a clear
  `ValueError` instead of failing inside a reshape.
- JAX backend, on by default (`StokesObject(backend="auto")`): for every
  `Surface` (Sphere, Rod, RadialHarmonic, ..., and the parts of a Composite)
  the Stokeslet assembly and the adjoint contraction of the shape derivative
  run in JAX as batched matrix products, on a GPU when JAX sees one. It
  agrees with the Numba path to rounding (about 1e-15). A solve plus the
  full shape gradient of a `RadialHarmonic(shape_L=5)` shape (35
  parameters) is 4–6× faster than Numba on a 16-core CPU and 12–27× faster
  on a laptop RTX 5070 (response_L 7, 12, 18: 1.8 s, 10 s, 101 s with Numba;
  0.36 s, 2.4 s, 16 s on the CPU; 0.14 s, 0.89 s, 3.8 s on the GPU). Other geometries (`RadialHarmonicGeometry` and
  custom `Geometry` subclasses) fall back to Numba, then NumPy;
  `backend="numba"` or `"numpy"` selects the earlier kernels and `"jax"`
  requires JAX. `solver.backend` reports the choice.
- The JAX backend computes each target's inner integrals with azimuthal FFTs
  on rings of sources plus one Wigner rotation per target, instead of a dense
  harmonic table per target: on a GPU at response_L 18 the assembly is 2.5×
  (RadialHarmonic) to 5.7× (Rod) faster and a solve with its full Jacobian
  1.2× to 1.9× faster than with dense tables, and the cache is about 5×
  smaller.
- The JAX backend is memory aware: the geometry-independent rotation
  blocks are cached on the device within
  `source_cache_bytes` (`"auto"`: half the free device memory, shared by the
  solvers on it), the rest is recomputed per solve, and work arrays are
  processed in target batches sized to the free memory. If the device still
  runs out of memory, the backend drops its cache, halves its batches and
  retries.
- Less recompiling: solvers with the same shape and sizes share compiled
  programs within a process; batch sizes are rounded so the same problem
  compiles to the same program whatever memory is free; tables are passed to
  the programs instead of being baked in; the rotation tables have one
  program per response_L for all shapes; loops that do not run are not
  compiled; and every program goes to the disk cache. A cold first solve with
  its Jacobian at response_L 12 compiles in about 26 s on a GPU instead of 33 s.
- `StokesObject.precompile()` compiles a solver's JAX programs in a
  background thread.
- Compiled JAX programs are cached on disk (`~/.cache/galerkin_stokes/jax`,
  or `$GALERKIN_STOKES_COMPILATION_CACHE`; `off` disables it), so new
  processes skip recompiling. A cache directory configured through JAX is
  respected.

### Package layout
- One handle, clear subpackages: `import galerkin_stokes as gs`, then
  `gs.geometry` (shape parameterizations), `gs.solver`, `gs.optimizer`,
  `gs.optimizer.penalties`, `gs.optimizer.objectives`, `gs.viz`.
- `optimization/` is now `optimizer/`, split into `core` (StokesOptimizer,
  OptimizationResult), `penalties`, `objectives` (was `invariants`) and
  `gauge` (gauge_directions).
- The `Roughness` penalty is now `Sobolev`.
- `dir(galerkin_stokes)` lists only the subpackages.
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
- `StokesOptimizer` preconditions harmonic coefficients with a Sobolev
  metric by default (`metric="sobolev"`, `metric_s=0.5`): SciPy works on
  y with c_ℓm = (1 + ℓ(ℓ+1))^(−s/2) y_ℓm, which damps steps on high-ℓ
  modes. Only the path changes, not the objective. Parameters other than
  harmonic coefficients keep scale 1, so shapes such as rods and their
  composites are optimized as before. `metric=None` restores the previous
  behavior for `RadialHarmonic` shapes; `StokesOptimizer.metric_scale()`
  returns the scales.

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
