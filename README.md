# galerkin_stokes

A Galerkin single-layer solver for the Stokes resistance of smooth particles,
with exact shape derivatives and a shape optimizer for any function of the
resistance tensor.

There are three layers, each usable on its own:

| Layer | What it is | Module |
|---|---|---|
| **Shapes** | Smooth surfaces with named parameters: `Sphere`, `Ellipsoid`, `Rod`, `Helix`, `HelicalRibbon`, `RadialHarmonic`, your own `Surface`, and rigid `Composite` aggregates. Each one can plot, mesh and export STL. | `geometry/` |
| **StokesObject** | Solves for the 11×11 grand resistance matrix R, and optionally dR/dp exactly. | `solver/` |
| **StokesOptimizer** | Minimizes or maximizes any objective written in Kim–Karrila notation, handles gauge directions automatically, and adds penalties, constraints and checks. | `optimizer/` |

**New here? Open [examples/getting_started.ipynb](examples/getting_started.ipynb)** for a one-minute
walkthrough with outputs, then the **[user's guide](USER_GUIDE.md)**, which walks through
setup, shapes, solving, objectives, optimization and troubleshooting.

Import the package once and reach each part through its subpackage, or
import names from the subpackage that owns them:

```python
import galerkin_stokes as gs

gs.geometry.Rod, gs.geometry.Composite, gs.geometry.ring      # shape parameterizations
gs.solver.StokesObject, gs.solver.ResistanceProblem           # solving
gs.optimizer.StokesOptimizer                                  # optimizing
gs.optimizer.penalties.Sobolev, gs.optimizer.penalties.MinGap # penalties
gs.optimizer.objectives.trace, gs.optimizer.objectives.contract   # covariant objectives
gs.viz.show, gs.viz.StokesFlow                                # pictures
```

The NumPy core loads at once. Names that need JAX or matplotlib load the
first time you use them. Editors such as VS Code (Pylance) see every name and
its docstring through these paths. The older flat imports
(`from galerkin_stokes import Rod, StokesOptimizer, ...`) still work but are
no longer listed by tab completion.

---

## Install

```sh
cd galerkin_stokes                       # the cloned repository
python -m pip install -e .              # numpy, scipy, jax
python -m pip install -e ".[all]"       # plus numba, matplotlib, ipywidgets, ipympl, pyvista, psutil
python -m pip install -e ".[dev]"       # plus pytest and the notebook runners
pytest -q                               # 141 tests, about 3 minutes, from any folder
```

The extras are `numba` (faster assembly), `viz` (matplotlib plots),
`notebook` (`interact()` and rotatable views), `pyvista`, `memory` (psutil)
and `all`. The NumPy core imports without JAX; the shapes, optimizer,
invariants and multi-part modules import JAX and turn on 64-bit floats.
`galerkin_stokes.__version__` gives the version.

---

## Quickstart

### Shapes and solving

```python
from galerkin_stokes.geometry import Rod
from galerkin_stokes.solver import StokesObject

rod = Rod(length=4.0, radius=0.3)
print(rod.describe())                       # parameters, marking the fixed ones
rod.check()                                 # self-intersection and overlap check

solver = StokesObject(geometry=rod, response_L=6)
R = solver.solve({"length": 5.0})           # partial dict, Params, flat vector or None
R, dR = solver.solve(jacobian=True)         # dR has shape (11, 11, P), exact

t = solver.tensors()                        # exactly what objectives see:
t["A"], t["B"], t["M"]                      # Kim–Karrila blocks / viscosity, about the
t["shape_metric"], t["origin_point"]        # center of reaction, plus force-free tensors
```

Write your own shape as a JAX map from unit directions to points:

```python
from galerkin_stokes.geometry import Surface

peanut = Surface(lambda d, p: d * (1 + p.bulge * d[:, 2:3] ** 2),
                 {"bulge": 0.4}, degree=4)
peanut.show()
```

`shape.fix("radius")` or `shape.fix(radius=0.2)` holds a parameter constant.
`shape.free_names` lists the entries of the flat parameter vector.

### Building bodies

Assemble shapes with `+`, place them with `moved`, `rotated`, `at` and
`mirrored`, and use `Param` for anything the optimizer should move. A named
Param used in several places is one shared parameter.

```python
from galerkin_stokes.geometry import Composite, Param, Rod, Sphere, ring, chain

two_rods = Composite({
    "rod1": Rod(3.0, 0.3),
    "rod2": Rod(2.0, 0.3).rotated("x", Param("angle", 0.6))
                         .moved(Param("separation", [0.8, 0.0, 2.5])),
}).fix("rod1.radius", "rod2.radius")

two_rods.free_names   # ['angle', 'rod1.length', 'rod2.length', 'separation[0]', ...]
print(two_rods)       # tree of parts, placement steps and parameters
two_rods.show()       # parts, placements, gaps and check results, no solve
two_rods.show(angle=1.2, views="ortho")   # preview other values in projections
two_rods.interact()   # notebook sliders; impossible values are refused

wheel = ring(Rod(1.0, 0.2), 6, radius=Param("r", 1.5))     # also array, chain, mirror
wheel.sweep("r", [1.0, 1.5, 2.0])                          # thumbnails, no solve
R = StokesObject(geometry=two_rods, response_L=5).solve()
```

Parts stay separate surfaces, rigidly joined. This is an assembly, not a
boolean merge, so parts must not overlap. The older
`Composite(parts, params, place=lambda p: ...)` form still works, for
placements the methods can't express. See the
[user's guide](USER_GUIDE.md#building-bodies-assemblies).

### Optimizing

```python
from galerkin_stokes.optimizer import StokesOptimizer
from galerkin_stokes.optimizer.objectives import covariant, contract, trace
from galerkin_stokes.optimizer.penalties import MinGap

@covariant
def chirality(A, B, C):
    return contract("ii", B) ** 2 / (trace(A) * trace(C))

opt = StokesOptimizer(two_rods, chirality, maximize=True, response_L=5,
                      penalties=[MinGap(0.4, weight=100)],
                      bounds={"rod1.length": (1, 4), "rod2.length": (1, 4)})
result = opt.run(maxiter=50)  # prints its decisions and one line per iteration
print(result)          # objective, iterations, resolution check, symmetry, gauge, parameters
result.plot(); result.plot_history()   # plot() overlays the result on the start
result.params.angle    # optimized named parameters
result.quantities      # every block at the optimum, as NumPy arrays
result.save("run.npz") # reload with OptimizationResult.load("run.npz", two_rods)
```

At the start, a run prints:
- what it optimizes, and how long the first solve took, including JAX compilation
- whether the objective is invariant under rigid motions, and so whether
  orientation is optimized
- the origin and volume convention
- every gauge direction it freezes

Then it prints one line per iteration. Pass `verbose=False` for silence.
Before the first solve, `run()` calls `shape.check()`. If the objective raises
an error, the message names the function and the shapes of its arguments.

Objectives can also be plain JAX functions, such as `lambda A: A[0, 0]`. Their
symmetry is then checked numerically instead of being guaranteed (see
[Invariant objectives](#invariant-objectives)).

### Plotting the physics

```python
solver = StokesObject(geometry=two_rods, response_L=4)
solver.plot_traction("Uz")                     # traction on the surface, color or arrows
solver.plot_flow("Ox", plane="yz")             # velocity slice with streamlines
solver.plot_resistance()                       # 11x11 heatmap with labeled blocks
solver.plot_principal_axes()                   # A and C axes, B screw axes
solver.plot_third_rank("G")                    # vector, deviator and septor parts of G
```

Every plot reuses one cached solve, `solver.flow()`. That also gives the
numbers behind the plots: `traction`, `force`, `velocity`, `pressure` and
`inside`. See the [user's guide](USER_GUIDE.md#7-plotting-the-physics).

---

## How it works

### 1. The integral equation

A surface X : S² → ℝ³ moves with one of eleven affine boundary velocities
b_j(x) = U_j + G_j x. These are three translations, three rotations
(G = [e_k]×) and five symmetric trace-free strains, which are
Frobenius-orthonormal. The flow is a single layer of Stokeslets,

  ∫_{S²} 𝒢(X(ω) − X(η)) q_j(η) dη = b_j(X(ω)),  𝒢(z) = (I + ẑẑᵀ) / (8πμ|z|),

where q_j = J_X f_j is the force density per unit solid angle. The area factor
is absorbed into q, so every integral uses sphere weights.

### 2. Galerkin discretization

Expand q_j = Σ_b C_bj φ_b, where φ_b is a real spherical harmonic (degree ≤
`response_L`) times a Cartesian unit vector. Testing against the same basis gives

  K_ab = ∬ φ_a(ω)·𝒢(X(ω) − X(η)) φ_b(η) dη dω,  D_aj = ∫ φ_a · b_j dω,  K C = D.

- **Outer integral:** a Lebedev rule, or a Gauss–Legendre × trapezoid product rule.
- **Inner (singular) integral:** a polar rule centred on each target, with
  t = sin(γ/2). Its Jacobian 4t cancels the 1/|z| singularity.
- **Pressure gauge:** the density J_X n gives zero velocity everywhere. One
  linear gauge condition removes it before the Cholesky factorization of K.
  It never reaches R, because the affine modes are divergence free.

The resistance is the pairing of velocity with force,
**R = Dᵀ C**, which is symmetric positive definite. `kim_karrila_tensors`
unpacks R into A, B, B̃, C, G, G̃, H, H̃ and M, lifting the strain indices to
Cartesian symmetric trace-free pairs.

### 3. Composites

Each part has its own density expansion on its own copy of the sphere, so K is
block structured:

- **Diagonal blocks** are each part's singular self-interaction. A part solver
  assembles them exactly as for a single body.
- **Off-diagonal blocks** couple distinct surfaces. Their kernel is smooth, so
  the outer product rule integrates it directly.
- **Gauge:** each part keeps its own pressure null density, so the gauge is
  block diagonal.

All parts move as one rigid body, so R is still 11×11. Validation: two unit
spheres translating along their line of centres match the exact
Stimson–Jeffery drag to 1e-5 at centre distances 4 and 6.

### 4. Exact shape derivatives

Differentiate K C = D. Because K is symmetric, dC drops out:

  dR = Cᵀ dD + dDᵀ C − Cᵀ dK C  (plus a gauge term when the gauge depends on shape).

- **dD** comes from the tangents dx/dp at the targets.
- **Cᵀ dK C** is contracted directly in the pair loop, without forming dK. Its
  integrand is linear in the relative motion of each pair.
- **Composite cross blocks** are differentiated by JAX.
- **Shape tangents** dx/dp come from JAX (`jacfwd`) for shapes. The radial
  geometry has them analytically.

### 5. Adjoint gradients (what the optimizer uses)

An objective f(R) only needs df/dp = Σ_ij W_ij dR_ij/dp with W = ∂f/∂R.
`StokesObject.forward()` solves once. `adjoint_gradient(state, W)` then
contracts dK only on the span of W:

- Write W = Q (QᵀWQ) Qᵀ, with Q orthonormal of rank r.
- The kernel contraction then uses the r columns C Q instead of all 11.

The cost falls roughly as (r/11)². For a single entry such as A₁₁ (r = 1), a
two-rod gradient drops from 12.5 s to 4.6 s. The result matches the full
Jacobian to 1e-15. JAX supplies W for any objective, so you never write a
derivative.

### 6. What the objective sees

`problem.ResistanceProblem` turns R and the volume moments into named
quantities. It takes three steps, in order:

1. **Origin: the center of reaction by default.** This is the unique point
   about which B is symmetric. It depends only on A and B, so the tensors are
   independent of where the body sits. The alternatives are `"centroid"`,
   `"solver"` or a fixed point. The shift is R → TᵀRT, where mode j picks up the
   translation −G_j c.
2. **Fixed volume, by rescaling.** Each trial shape is scaled by
   s = (V₀/V)^{1/3}, and R follows the Stokes scaling law
   R_ij → s^{k_i+k_j−1} R_ij, with k = 1 for translations and k = 2 for
   rotations and strains. This needs no extra solve and no constraint.
3. **Exact moments.** Volume and second moments come from the divergence
   theorem as surface integrals of x(x·n), with JAX surface tangents.

| Name | Meaning |
|---|---|
| `A B B_tilde C G G_tilde H H_tilde M` | Kim–Karrila blocks / μ |
| `shape_metric` | R_ss − R_sr R_rr⁻¹ R_rs, the dissipation of force- and torque-free strain (rank 4) |
| `connection_U`, `connection_Omega` | R_rr⁻¹ R_rs, lifted to Cartesian strain indices (rank 3) |
| `R` | the raw 11×11 matrix / μ |
| `volume`, `centroid`, `second_moment` | geometry of the normalized shape |
| `params` | raw parameters, for regularizers (not allowed in covariant objectives) |

**Sign convention for the connection.** The solver prescribes the material
velocity of the surface. A body that deforms with velocity gradient Ė is force-
and torque-free when it also moves rigidly with U = −connection_U : Ė and
Ω = −connection_Omega : Ė. A rigid particle in an ambient strain E∞ has the
opposite slip, so it moves with U = +connection_U : E∞.

### 7. Gauge symmetry

The physical symmetry is relabelling of the sphere, times rigid motions, times
scale (once volume is fixed). R transforms by congruence
R → Λ R Λᵀ under rotations and mirrors, where rotations are pseudovectors. It
transforms by TᵀRT under translations, and it is invariant under relabelling in
the continuum. Relabelling invariance only holds after discretization at the
convergence rate, which makes a useful resolution test.

Parameters see only part of this group:

- **Radial shapes:** rotations act exactly (Wigner-D) and there is no
  relabelling. Translation is not exact, because it moves the ray origin.
- **JAX maps:** these may contain pure relabelling directions, which the
  optimizer could exploit through discretization error.

`StokesOptimizer` finds gauge directions automatically at the starting point:

1. Each parameter direction v moves the surface with velocity (dx/dp) v. Only
   its normal component changes the shape.
2. Remove from that normal velocity its projection onto the normal velocities of
   the six rigid motions, if the objective is rotation and translation
   invariant, and of dilation, if volume is fixed.
3. Directions whose remaining normal energy is below `gauge_tolerance` of their
   total energy are gauge. They either only relabel, or only move the body
   rigidly or rescale it.
4. Gauge directions are frozen by linear equality constraints through the
   start. The optimizer then cannot drift along them or exploit quadrature
   error.

For example, uniform scaling of an ellipsoid's axes is found as a dilation, and
the shift parameters of a relabelled sphere are found as relabelling. See
`opt.gauge_report()`.

### 8. Invariant objectives

Mark an objective `@covariant`, and it receives each tensor as a `Covariant`
wrapper. A wrapper can't be indexed or converted to an array. You can add and
subtract wrappers, transpose them, and scale them by scalars. A number comes out
only through:

| Function | Result |
|---|---|
| `contract("ij,ij", A, A)` | full δ contraction. `EPS` is the Levi-Civita tensor. Every index must appear exactly twice. |
| `norm(T)` | Frobenius norm of any block |
| `trace(T, n)`, `det(T)`, `eigenvalues(T)` | conjugation invariants of rank-2 blocks |

Any function of these scalars stays invariant, including ratios, logs, sqrt
and max. So the objective is SO(3)-invariant by construction. By the first
fundamental theorem of invariant theory, δ/ε contractions span every polynomial
invariant.

Mirror parity is (−1) raised to the number of pseudotensor operands
(B, B̃, H, H̃, connection_Omega, EPS). `ResistanceProblem.symmetry()` checks
every functional, covariant or not, under random rotations, inversion and
origin shifts. It reports rotation and translation invariance and mirror
parity (`even`, `odd` or `neither`). Plain functions like `A[0, 0]` or
`max(diag C)` are reported as not invariant. For them, rigid motions are not
treated as gauge, because orientation is a real design variable.

### 9. Penalties and constraints

Penalties are added to the objective, and subtracted when maximizing. JAX
differentiates all of them. They live in `galerkin_stokes.optimizer.penalties`.

| Penalty | Formula | Acts on |
|---|---|---|
| `MaxExtension(r_max, w)` | Σ max(0, \|x − x̄\| − r_max)² | surface nodes (convex in x) |
| `MinGap(gap, w)` | Σ max(0, gap − \|x_i − x_j\|)² between parts | composite surfaces |
| `Sobolev(w, s)` | Σ [ℓ(ℓ+1)]ˢ c_ℓm² | harmonic coefficients (s=1 area, s=2 bending proxy); `Roughness` is the old name |
| `Proximal(w, ref)` | \|p − p_ref\|² | flat parameters |
| `ParameterPenalty(fn, w)` | fn(Params) | anything you write |

The other controls are:

- **Constraints** are pairs `(functional, "eq" | "ineq")` on the same named
  quantities as objectives.
- **Bounds** are given by name, for example `{"rod2.length": (1, 4)}`.
- **Fixed volume** is on by default, through rescaling.
- **Method:** SLSQP is the default.

### 10. Checks on every result

- **Resolution:** the objective is re-evaluated at `response_L + 2`, and the
  relative change is reported. If it isn't small, raise `response_L`.
- **Symmetry** of every functional (see above).
- **Gauge:** the directions that were frozen, named by their largest parameter
  loadings.
- **Near contact:** composites warn when parts come within two node spacings of
  each other.

### 11. Tractions and flow fields

The solved density q(ω) is force per unit solid angle of the reference
sphere, so the jump in traction is q / J, with J the area element. The
single layer of J n vanishes outside, so q carries a free multiple of J n.
That multiple only changes the constant pressure p_in inside the body.
`StokesFlow` evaluates p_in at a point deep inside each part, using the
single-layer pressure p = (1/4π) ∫ r·q / r³. The traction on the body is
then t = −q/J − p_in n. This matches the exterior flow with the pressure
vanishing at infinity. On a sphere it reproduces −(3μ/2a) U and −3μ Ω × n
to 1e-9, and on any shape it integrates to −R[:6] exactly.

Velocities are u(x) = (1/8πμ) ∫ G(x − y) q dΩ on a product rule about four
times the density degree. Inside the body, u is the affine motion. Near the
surface the rule is refined, and in the last layer u is interpolated to the
wall velocity. Points are classified as inside or outside by their winding
number, or by the side of the nearest node's tangent plane when they are
close to the surface.

---

## Performance tips

- **Resolution.** `response_L` sets the density degree, and the quadrature
  order defaults to `max(12, 2·max(degree, response_L) + 4)`. Long, thin shapes
  such as helices and high aspect-ratio rods need a higher `response_L` and
  `quadrature_order`. Confirm with the resolution check.
- **Numba** compiles assembly and the separable radial Jacobian. JAX shapes
  use the general contraction, whose cost is dominated by evaluating dx/dp at
  every source node.
- **Source cache.** `source_cache_bytes="auto"` draws from one pool shared by
  every live solver: half the free memory, minus what other live automatic
  solvers already hold. Composites, resolution checks and repeated runs cannot
  overcommit memory. Pass an integer to fix a budget, or `0` to stream.
- **Caching.** The optimizer solves once per parameter vector, and the
  objective, constraints and gradient share that solve.
- **Rough costs at response_L = 3, without Numba, on 4 cores:**
  - a rod solve takes under 1 s
  - a helix gradient takes about 3 s
  - a two-rod gradient takes about 5 s

## Known limits

- Composites don't yet support `AffineConfiguration` (time-stepping), and cross
  blocks lose accuracy near contact. There is no near-singular quadrature yet.
- The gauge slice is linear and computed once at the starting point. For long
  runs that move far, restart from the result to re-slice.
- `RadialHarmonicGeometry` with `shape_L=0` (no shape parameters) fails in
  `solve()`. This bug predates this work and was left unfixed.
- Helix and rod defaults cap the quadrature hint (`shapes.MAX_DEGREE_HINT`), so
  very slender shapes need explicit resolution settings.
- The connection's curvature, the SE(3) holonomy of shape cycles, is not
  computed yet.
- Earlier interfaces still work. These are `optimize_shape`, `JaxGeometry`,
  `SurfaceMapGeometry`, `galerkin_stokes.optimize` (now `solver.problem`), and
  `harmonic_jacobian` (now `jacobian`). They live in `galerkin_stokes.legacy`.
  The keywords `StokesObject(shape_L=..., radius=..., surface=...)` warn and
  point to `geometry=`.

## Layout

```
pyproject.toml, LICENSE (BSD-3-Clause), CITATION.cff, CHANGELOG.md
README.md, USER_GUIDE.md
examples/getting_started.ipynb
tests/                     pytest suite
src/galerkin_stokes/
  __init__.py              import galerkin_stokes as gs; gs.geometry, gs.optimizer, ...
  core/
    harmonics.py           real spherical harmonics and sphere rules
    affine.py              affine modes, AffineConfiguration, kim_karrila_tensors
    kernels.py             optional Numba kernels
    memory.py              free-memory probing for cache sizing
  geometry/
    base.py                Geometry interface, RadialHarmonicGeometry, SurfaceMapGeometry
    shapes.py              named-parameter JAX shapes, Composite, validity, check/mesh/STL
    assembly.py            Param, placement steps, ring/array/chain/mirror patterns
    gauge.py               radial rotation generators, parity, relabelling detection
    jax_geometry.py        JaxGeometry: any JAX map with a flat parameter vector
  solver/
    stokes.py              StokesObject: assembly, solve, Jacobian, forward/adjoint_gradient
    multipart.py           block system for Composite shapes
    problem.py             ResistanceProblem (quantities, symmetry), volume moments,
                           center of reaction, force-free tensors, resistance_tensors
  optimizer/
    core.py                StokesOptimizer, OptimizationResult
    penalties.py           Penalty, MaxExtension, MinGap, Sobolev, Proximal, ParameterPenalty
    objectives.py          Covariant wrappers, contract/norm/trace/det/eigenvalues
    gauge.py               automatic gauge detection (gauge_directions)
  viz/
    bodyview.py            show(), compare(), sweep(): annotated, solve-free views
    interactive.py         interact() sliders, rotate/pan/zoom hints
    physics.py             StokesFlow (traction, velocity, pressure), physics plots,
                           irreducible parts of G and H
  legacy/                  optimize_shape, JaxGeometry, SurfaceMapGeometry, harmonic_helix
```

The module paths from before the subpackages still import, as aliases of
the same modules: `galerkin_stokes.shapes` is `galerkin_stokes.geometry.shapes`,
`galerkin_stokes.optimization` is `galerkin_stokes.optimizer`,
`galerkin_stokes.invariants` is `galerkin_stokes.optimizer.objectives`,
`galerkin_stokes.visualize` is `galerkin_stokes.viz.physics`, and
`galerkin_stokes.optimize` is `galerkin_stokes.solver.problem`.
