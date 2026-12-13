# galerkin_stokes user's guide

This guide shows how to use the package. For a quick tour with saved
outputs, open [examples/getting_started.ipynb](examples/getting_started.ipynb) first. The [README](README.md) explains how
it works and the math behind it.

Every code block runs as written. They build on each other, so run them in
order in one Python session or paste them into one script. The resolutions
and iteration counts are kept small so the whole guide runs in a few
minutes. Raise them for real work (see [Troubleshooting](#8-troubleshooting)).

Contents

1. [Setup](#1-setup)
2. [Core concepts](#2-core-concepts)
3. [Shapes](#3-shapes)
4. [Solving and reading tensors](#4-solving-and-reading-tensors)
5. [Writing objectives](#5-writing-objectives)
6. [Optimizing](#6-optimizing)
7. [Plotting the physics](#7-plotting-the-physics)
8. [Troubleshooting](#8-troubleshooting)
9. [API reference](#9-api-reference)

---

## 1. Setup

You need Python 3.10 or newer.

```sh
cd galerkin_stokes                       # the cloned repository
python -m pip install -e .              # numpy, scipy, jax
python -m pip install -e ".[all]"       # plus numba, matplotlib, ipywidgets, ipympl, pyvista, psutil
python -m pip install -e ".[dev]"       # plus pytest and the notebook runners
pytest -q                               # 141 tests, about 3 minutes, from any folder
```

Then import it from any folder. The extras are `numba` (faster assembly), `viz` (matplotlib plots),
`notebook` (`interact()` and rotatable views), `pyvista`, `memory` (psutil)
and `all`. The NumPy core imports without JAX; the shapes, optimizer,
invariants and multi-part modules import JAX and turn on 64-bit floats.
`galerkin_stokes.__version__` gives the version.

The package is split into subpackages, one per job:

| Subpackage | Holds |
|---|---|
| `galerkin_stokes.geometry` | the shape parameterizations (`Sphere`, `Ellipsoid`, `Rod`, `Helix`, `HelicalRibbon`, `RadialHarmonic`, `Surface`, `Composite`, `rotation`), `Param` and the `ring`, `array`, `chain`, `mirror` patterns |
| `galerkin_stokes.solver` | `StokesObject`, `ResistanceProblem` and the multipart block solve |
| `galerkin_stokes.optimizer` | `StokesOptimizer`, `OptimizationResult` |
| `galerkin_stokes.optimizer.penalties` | `MinGap`, `MaxExtension`, `Sobolev`, `Proximal`, `ParameterPenalty`, `Penalty` |
| `galerkin_stokes.optimizer.objectives` | `covariant`, `contract`, `trace`, `norm`, `det`, `eigenvalues`, `DELTA`, `EPS` |
| `galerkin_stokes.viz` | `show`, `compare`, `sweep`, `interact`, `StokesFlow`, `irreducible_parts`, `plot_glyph` |
| `galerkin_stokes.core` | spherical harmonics, quadrature, affine modes |
| `galerkin_stokes.legacy` | earlier interfaces |

Use them through one handle, or import from the subpackage that owns a name:

```python
import numpy as np
import matplotlib.pyplot as plt
import galerkin_stokes as gs
from galerkin_stokes.geometry import (
    Sphere, Ellipsoid, Rod, Helix, HelicalRibbon, RadialHarmonic, Surface, Composite,
    rotation, Param, ring, array, chain, mirror,
)
from galerkin_stokes.solver import StokesObject
from galerkin_stokes.optimizer import StokesOptimizer, OptimizationResult
from galerkin_stokes.optimizer.penalties import (MinGap, MaxExtension, Sobolev, Proximal,
                                                 ParameterPenalty)
from galerkin_stokes.optimizer.objectives import (covariant, contract, trace, norm, det,
                                                  eigenvalues, DELTA, EPS)
from galerkin_stokes.viz import irreducible_parts, plot_glyph
```

`gs.optimizer.penalties.Sobolev` and `Sobolev` above are the same class.
VS Code (Pylance) and Jupyter show each name's signature and docstring on
hover and in completions through either form. The older flat imports
(`from galerkin_stokes import Rod, StokesOptimizer, ...`) and module paths
(`galerkin_stokes.optimization`, `galerkin_stokes.shapes`) still work, so
existing scripts run unchanged; they are just not listed by tab completion.

Importing the shapes or the optimizer turns on JAX 64-bit floats. The rest of
your program then uses 64-bit floats too.

---

## 2. Core concepts

There are three objects, and each is useful on its own.

| Object | What it holds | What you do with it |
|---|---|---|
| A **shape** (`Rod`, `Surface`, `Composite`, ...) | A smooth closed surface, or several rigidly joined ones, with named parameters | Look at it, check it, mesh it, export STL |
| **`StokesObject`** | A solver for one shape at a fixed resolution | Get the 11×11 resistance matrix, its exact shape derivative, or the named Kim–Karrila tensors |
| **`StokesOptimizer`** | A shape, an objective and optional penalties, constraints and bounds | Minimize or maximize the objective over the shape's free parameters |

**Parameters.** Every shape has named parameters, such as `length` and
`radius` for a rod. You can fix some of them. The free ones, in a fixed order,
are what the solver differentiates and the optimizer moves.

**The resistance matrix.** R is 11×11 and maps the body's rigid velocity and an
imposed strain rate to force, torque and stresslet. Rows and columns 0–2 are
translation, 3–5 are rotation and 6–10 are five orthonormal trace-free strains.
In Kim–Karrila notation:

| Block | Shape | Couples |
|---|---|---|
| `A` | 3×3 | force to translation |
| `B`, `B_tilde` | 3×3 | torque to translation, force to rotation |
| `C` | 3×3 | torque to rotation |
| `G`, `G_tilde` | 3×3×3 | stresslet to translation, force to strain |
| `H`, `H_tilde` | 3×3×3 | stresslet to rotation, torque to strain |
| `M` | 3×3×3×3 | stresslet to strain |

For G and H the symmetric trace-free pair of indices comes first. For
G_tilde and H_tilde it comes last.

**Conventions the optimizer uses.** These are the defaults, and `run()` prints
each one when it starts.

- **Volume** is fixed at the starting volume. The shape is rescaled before the
  tensors are formed, so the optimizer can't win by growing the body.
- **Origin** is the center of reaction, the point where B is symmetric. This
  makes B, C, G and H independent of where you put the body.
- **Viscosity** is divided out, so the tensors are geometric.

**Gauge and invariance.** Some parameter changes don't change the physics.
Moving or rotating the whole body changes nothing for an invariant objective.
Scaling changes nothing once the volume is fixed. Some parameterizations can
also slide points along the surface without changing its shape. These
directions are called the gauge. They make the optimum non-unique and can
stall the optimizer. `StokesOptimizer` finds them automatically and freezes
them with linear constraints. It prints the frozen directions and stores them
on the result.

---

## 3. Shapes

### Built-in shapes

```python
sphere = Sphere(radius=1.0)
ellipsoid = Ellipsoid(axes=(1.5, 1.0, 0.7))
rod = Rod(length=4.0, radius=0.4)              # along z, smooth analytic end caps
helix = Helix(helix_radius=1.0, pitch=2.5, turns=1.5, tube_radius=0.2, handedness=1)
ribbon = HelicalRibbon(helix_radius=1.0, pitch=2.0, turns=2, width=0.6, thickness=0.12)
blob = RadialHarmonic(shape_L=3, radius=1.0)   # radius + sum c_lm Y_lm, 15 coefficients

print(rod.describe())   # every parameter, with fixed ones marked
print(rod.free_names)   # ['length', 'radius']
```

### Helical ribbon

`HelicalRibbon` is a loft: a `width` × `thickness` rectangle swept along the
same centerline as `Helix`, carried smoothly by the helix frame, with ends cut
flat across the width. `orientation` says which way the wide face looks:

| `orientation` | Width points | Looks like |
|---|---|---|
| `"radial"` (default) | straight out from the helix axis | a flat-wire spring, wide faces looking along the axis |
| `"flat"` | along the cylinder, roughly along the axis | a coiled paper strip lying on a cylinder |

```python
band = HelicalRibbon(helix_radius=1.0, pitch=2.0, turns=2, width=0.6, thickness=0.12)
strip = HelicalRibbon(1.0, 2.0, 2, 0.6, 0.12, orientation="flat")
twisted = HelicalRibbon(1.0, 2.0, 1, 0.6, 0.12, twist=np.pi)   # half a turn end to end
print(band.free_names)
# ['angle', 'helix_radius', 'pitch', 'thickness', 'turns', 'twist', 'width']
```

Every parameter is named and differentiable. `angle` rotates the rectangle
about the centerline on top of `orientation` (`angle=pi/2` turns one into the
other), and `twist` turns it by that many radians from one end to the other,
so the optimizer can rotate the section. `band.fix("angle", "twist")` keeps
the section where you put it.

The solver needs a smooth surface, so the corners are rounded. The section is
the superellipse `|2x/thickness|^(2n) + |2y/width|^(2n) = 1`. The default
`n=3` gives a rectangle with slightly rounded edges, and a larger `n` gives
sharper edges. The ends use Rod's analytic profile, so the flat cut has a rim
rounded over about `arc length / (2m)`. `m="auto"` makes that about one
thickness, and a larger `m` gives flatter ends. With `n=1` and
`width == thickness`, the ribbon is exactly `Helix(tube_radius=width/2)`.
Sharp edges, flat ends and thin strips all need a higher `quadrature_order`
and `response_L`, so check convergence by raising both.

### Fixing and setting parameters

`fix` returns the shape, so you can chain it. Pass names to hold them at their
current values, or keywords to set and hold them.

```python
rod.fix("radius")                 # hold radius at 0.4
print(rod.free_names)             # ['length']
rod.free_all()                    # free everything again

thin = Rod(4.0, 0.4).fix(radius=0.3)  # set radius to 0.3 and hold it

p = rod.full({"length": 5.0})     # Params with defaults filled in
print(p.length, p.radius)         # attribute access works
flat = rod.flatten(p)             # flat vector in free_names order
print(rod.unflatten(flat))
```

Vector parameters, such as an ellipsoid's `axes`, appear in `free_names` as
`axes[0]`, `axes[1]` and `axes[2]`.

### Impossible shapes

Every shape knows when its parameters describe something that cannot
exist, and raises a `ValueError` that names the broken condition instead of
failing silently later:

| Shape | Conditions |
|---|---|
| `Sphere` | `radius > 0` |
| `Ellipsoid` | every semi-axis `> 0` |
| `Rod` | `length > 0`, `radius > 0` |
| `Helix` | all sizes `> 0`; `tube_radius` below the centerline's radius of curvature `(r² + b²)/r`; with more than one turn, the tube clears the next turn |
| `HelicalRibbon` | all sizes `> 0`; the rectangle's reach toward the axis stays below the centerline's radius of curvature; with more than one turn, the rectangles of neighbouring turns clear each other (checked for every section angle that `angle` and `twist` produce) |
| `RadialHarmonic` | the radius stays positive in every direction |
| `Composite` | every part's conditions, prefixed with the part name |

```python
try:
    Helix(helix_radius=0.5, pitch=0.5, turns=2, tube_radius=0.4)
except ValueError as error:
    print(error)   # Helix is impossible with these parameters: tube clears the next turn ...
```

The conditions are checked again whenever values change: in `fix(...)`,
`solve()`, `flow()`, `check()` (as problems) and `show()`. The optimizer
keeps them as inequality constraints, so it never steps into an impossible
shape. `shape.validity(params)` lists each condition with its margin
(positive means satisfied) and `shape.validate(params)` raises if any fails.

### Your own surface

A `Surface` is a JAX function `fn(d, p)`. It takes unit directions `d` of
shape (n, 3) and named parameters `p`, and returns points of shape (n, 3).

```python
peanut = Surface(
    lambda d, p: d * (1 + p.bulge * d[:, 2:3] ** 2) * p.size,
    {"bulge": 0.4, "size": 1.0},
    degree=4,
    name="peanut",
)
print(peanut.check())
```

A custom surface without conditions is checked once with `check()` when you
build it, so a surface that crosses itself raises right away. Pass
`conditions=lambda p: [("text", margin), ...]` with JAX margins that are
positive when the shape is possible; they are then checked like the
built-in ones and become optimizer constraints. `dimensions=lambda p:
[(name, start, end), ...]` adds dimension lines to `show()` (`end=None`
places a label at `start`).

The rules for `fn`:

- Use `jax.numpy` operations only, so the solver can differentiate it.
- Make it smooth in the Cartesian components of `d`. Avoid `abs`, `arccos`
  and sharp corners, because they ruin spectral convergence.
- Map the sphere one-to-one onto a closed surface that doesn't touch itself.
- Set `degree` to roughly the polynomial degree in `d`. It is a hint for the
  default quadrature.

### Building bodies: assemblies

A body made of several shapes is an assembly, a `Composite`. Its parts are
rigidly joined but stay separate surfaces: they are not merged into one,
and they must not overlap. `check()` and `show()` report overlaps. The
solver couples the parts hydrodynamically.

Every shape has placement methods. Each returns a new placed copy and leaves
the original unchanged, so you can chain them:

| Method | Does |
|---|---|
| `shape.moved(offset)` | Moves by a 3-vector |
| `shape.rotated(axis, angle)` | Rotates about `"x"`, `"y"`, `"z"` or a vector through the origin |
| `shape.at(position, axis=None, angle=0)` | Rotates, then moves to `position` |
| `shape.mirrored(plane)` | Mirror image across `"xy"`, `"xz"`, `"yz"` or a plane with this normal |
| `shape.named(name)` | Names the part |

`a + b` assembles shapes. So do `Composite([a, b, ...])`, which works with
list comprehensions, and `Composite({"name": a, ...})`. Nested assemblies
flatten into one list of parts. Parts are named `part0`, `part1`, ... unless
you name them, and each part's own parameters sit under its name, as in
`part1.length`.

Placement arguments can be numbers, which are constants, or `Param`s, which
are optimized:

```python
from galerkin_stokes.geometry import Param, ring, array, chain, mirror

two_rods = Composite({
    "rod1": Rod(3.0, 0.3),
    "rod2": Rod(2.0, 0.3).rotated("x", Param("angle", 0.6))
                         .moved(Param("separation", [0.8, 0.0, 2.5])),
}).fix("rod1.radius", "rod2.radius")

print(two_rods.free_names)
# ['angle', 'rod1.length', 'rod2.length', 'separation[0]', 'separation[1]', 'separation[2]']
print(two_rods)           # a tree of parts, placement steps and parameters
print(two_rods.check())   # also reports the gap between each pair of parts
```

**Shared parameters.** A named `Param` is one parameter wherever you use it.
`fix`, `bounds` and `show(name=...)` all take its name.

- `Param(0.6)`, with no name, is named after its first use, such as
  `part1.angle`.
- Shape constructors accept Params too. `Rod(L, 0.3)` used twice gives two
  rods with one shared length.
- Arithmetic works, as in `L / 2` or `[0, 0, L + gap]`.

```python
tilt = Param("tilt", 0.6)
arm = Rod(2.0, 0.3)
three_rods = (Rod(3.0, 0.3)
              + arm.rotated("x", tilt).moved([0.8, 0, 2.5])
              + arm.rotated("x", -tilt).moved([-0.8, 0, -2.5]))   # tilt is shared
print(three_rods.free_names)   # [..., 'tilt']: one parameter for both arms

L = Param("L", 2.0)
dumbbell = Rod(L, 0.3) + Sphere(0.5).moved([0, 0, L / 2 + 0.6]) + Sphere(0.5).moved([0, 0, -L / 2 - 0.6])
print(dumbbell)                # both spheres follow the rod's length
```

**Patterns** build common arrangements:

```python
wheel = ring(Rod(1.0, 0.2).rotated("y", np.pi / 2), 6, radius=Param("r", 1.5))
row = array(Sphere(0.3), 4, spacing=Param("s", 1.0), axis="x")
links = chain([Rod(L, 0.3), Sphere(0.5), Rod(L, 0.3)], gap=Param("gap", 0.3))
pair = mirror(Helix(0.6, 1.5, 1.0, 0.15).moved([1.5, 0, 0]), "yz")
print(links.free_names)        # ['L', 'gap', 'part0.radius', 'part1.radius', 'part2.radius']
```

- `ring(shape, n, radius, axis="z")` places n copies around a circle, each
  turned to face outward.
- `array(shape, n, spacing, axis="x")` places n copies in a row centered on
  the origin.
- `chain(shapes, gap, axis="z")` lays shapes end to end, with their edges
  following their own parameters. Lengthening a link keeps the gaps.
- `mirror(shape, plane)` gives the shape plus its mirror image.

A mirror image has the opposite chirality. `mirrored()` prints a note, and
`print(body)` marks mirrored parts. The helix pair above has tr B = 0.

**Sweeps.** `sweep(name, values)` draws a strip of thumbnails on one scale,
without solving. A title turns red when that value fails `check()`, for
example when the ring's parts overlap at a small radius:

```python
wheel.sweep("r", [0.6, 1.0, 1.5, 2.0])
plt.close("all")
```

**The escape hatch.** For placements the methods can't express, pass extra
parameters and a `place(p)` function. It returns `{part: (rotation matrix,
translation)}` and is applied after each part's own placement steps. Inside
`place`, part parameters are under the part's name, as in `p.rod1.length`.
`rotation(axis, angle)` is differentiable in both arguments:

```python
hinged = Composite(
    {"rod1": Rod(3.0, 0.3), "rod2": Rod(2.0, 0.3)},
    params={"separation": [0.8, 0.0, 2.5], "angle": 0.6},
    place=lambda p: {"rod2": (rotation([1, 0, 0], p.angle), p.separation)},
)
print(hinged.moved([0, 0, 1.0]).free_names)   # it can still be moved and shown
```

An assembly with a `place` function can't join another one with `+`.

### Looking at a shape

`show()` draws a shape so you can see what you built before solving
anything. It takes well under a second plus one `check()`, which is about
half a second for two rods. It draws the following:

- each part in its own color, with its name
- the coordinate origin (+) and the volume centroid (dot)
- the center of reaction (star), if you pass a solver that has already
  solved these parameters
- each free size as a |—| dimension line with end ticks, labeled
  `name = value` (a rod's length and radius, a helix's radius, pitch and
  tube radius, ...)
- each free translation (a `moved(...)` with a `Param`) as a |—| line from
  where the part was to where it is
- each free rotation (a `rotated(...)` with a `Param`) as a gimbal-like
  round arrow about its axis, labeled with the angle in degrees
- the free parameters on the left, with previewed values marked

Fixed parameters are left out to reduce clutter; the list says how many are
hidden. `show(all_params=True)` draws and lists them all. For assemblies
with more than three parts, identical parts are dimensioned once.
- the `check()` result in place:
  - problems as red crosses at their location
  - the closest points of each pair of parts joined by a dashed line with
    the gap, red when the parts are within two of the solver's node spacings
    (where its contact warning starts)

```python
import matplotlib
matplotlib.use("Agg")            # only needed without a display

two_rods.show()                              # 3D view with annotations
two_rods.show(views="ortho")                 # front, side and top views plus 3D
two_rods.show(angle=1.2)                     # preview other values; two_rods is unchanged
two_rods.show({"rod2.length": 2.5})          # nested names use a dict with dots
two_rods.show(nodes=True, mesh=True)         # quadrature nodes and mesh edges
two_rods.show({"separation": [0.3, 0.0, 1.2]})   # overlapping parts are marked in red

pair_solver = StokesObject(geometry=two_rods, response_L=3)
pair_solver.solve()
two_rods.show(solver=pair_solver)            # adds the center of reaction

two_rods.compare(None, {"angle": 1.2})                    # second over the first (gray)
two_rods.compare(None, {"angle": 1.2}, mode="side")       # side by side, same scale
two_rods.compare(None, {"angle": 1.2}, views="ortho", labels=("before", "after"))

points, faces = two_rods.mesh()  # triangle mesh as arrays
two_rods.save_stl("two_rods.stl")
plt.close("all")
```

`show()` returns the 3D axes, so you can add to them. With `views="ortho"`
it returns the figure. `compare()` returns the figure and lists every
parameter that changed. In a notebook the figure displays as the cell's
result. `plot()` is another name for `show()`.

### Rotating, panning and zooming

Every 3D view from `show()`, `compare()` and `interact()` is a matplotlib 3D
axes, and you can drag it whenever the matplotlib backend is interactive:

| Where | How |
|---|---|
| A Python script or IPython terminal | Works as is: a window opens. Drag to rotate, right-drag to zoom, middle-drag (or shift-drag) to pan. |
| Jupyter / VS Code notebooks | `pip install ipympl`, restart the kernel, and run `%matplotlib widget` once. Drag to rotate, scroll to zoom, use the toolbar's pan button. |
| Jupyter, static inline figures | The default inline backend draws pictures. `show()` prints a one-line hint about the above, once per session. |

`backend="pyvista"` in `show()` or `compare()` gives a VTK view with proper
depth sorting. It returns a pyvista plotter, so call `.show()` on it. In a
script it opens a window; in Jupyter it is interactive when trame is
installed (`pip install "pyvista[jupyter]"`).

The default stays matplotlib because it renders everywhere, including in a
saved notebook on GitHub; `%matplotlib widget` makes it interactive without
changing your code.

### Sliders: interact()

In a notebook, `interact()` puts a slider next to the view for every free
parameter and redraws `show()` as you move them (needs `ipywidgets`):

```python
%matplotlib widget                    # optional: rotate the view between moves
two_rods.interact()                    # one slider per free_names entry
two_rods.interact(bounds={"angle": (0, 3.14)}, check=False)   # faster redraws
```

- Without `bounds`, a size runs from a tenth of its value to twice it, and a
  parameter whose name contains angle, tilt, phase, ... runs over ±π. The
  `bounds` dict has the same form as `StokesOptimizer`'s.
- A move that would make the body impossible is refused: the slider snaps
  back to the last valid value, and the broken condition is shown under the
  sliders.
- Other keywords go to `show()`, for example `all_params=True` or
  `check=False`.
- The returned object has `sliders`, `values` (the current flat vector) and
  `set(name, value)`, which returns False when it refuses.

Dragging handles on the body itself is not implemented; the sliders do
that job.

### Checking a shape

`check()` returns a `ShapeCheck`. Its `ok` field is True when the shape passes,
`problems` lists what failed, and `gaps` gives the minimum distance between
each pair of parts. `locations` and `closest` hold the points that `show()`
marks. It looks for:

- non-finite points
- a surface that touches or crosses itself, such as a helix tube that is too
  thick
- composite parts that overlap

It also reports any broken validity condition (see "Impossible shapes")
as a problem. `StokesOptimizer.run()` calls it with `raise_error=True`
before the first solve.

```python
helix = Helix(helix_radius=1.0, pitch=2.0, turns=2, tube_radius=0.2)
result = helix.check({"helix_radius": 0.5, "pitch": 0.5, "tube_radius": 0.4})
print(result.ok, result.problems)   # impossible values are diagnosed, not raised
```

### Symmetry of a shape

`symmetry()` reports the rotation axes, mirror planes and inversion that a
single surface respects. It tests the surface map itself, `x(g d) = g x(d) + b`,
which is what the solver needs, about any center:

```python
star = RadialHarmonic(shape_L=6)         # set only coefficients with m divisible by 5
report = star.symmetry(params)
print(report)                            # C5 about axis (+0.000, +0.000, +1.000)
report.principal.order, report.principal.center, report.chiral
```

It searches the principal axes of the surface's second moment, for rotations
of order 2 to `max_order=12` and for continuous rotation (`order` is
`math.inf`). Two limits:
- **Shapes whose second moment is the same in every direction** (cubic or
  icosahedral bodies, spheres) have no preferred axes, so only the coordinate
  axes are tested.
- **The extra axes of a body with N ≥ 3** (for example the two-fold axes of a
  dihedral body) lie in a plane where every direction looks the same to the
  second moment, so they can be missed.

`report.group()` will return a symmetry group the solver can exploit; that part
isn't implemented yet (`SymmetryGroup` in `galerkin_stokes.geometry.symmetry`
is the interface).

`StokesOptimizer.run()` checks the starting shape. If it is symmetric and the
objective is invariant under rigid motions, the gradient keeps that symmetry,
so the run never leaves that class of shapes. The log says so. Perturb the
start to search all shapes.

---

## 4. Solving and reading tensors

### The solver

```python
solver = StokesObject(geometry=rod, response_L=4)

R = solver.solve()                   # 11x11, at the shape's defaults
R = solver.solve({"length": 5.0})    # partial dict, Params or flat vector
R, dR = solver.solve(jacobian=True)  # dR has shape (11, 11, number of free params)
print(R.shape, dR.shape)
```

`R` here is dimensional, with viscosity 1 by default, and taken about the
solver's origin (the coordinate origin). `dR` is the exact derivative, not a
finite difference.

Useful `StokesObject` options:

| Option | Default | Meaning |
|---|---|---|
| `response_L` | 5 | Harmonic degree of the traction density. This is the main accuracy knob. |
| `quadrature_order` | `max(12, 2·max(degree, response_L) + 4)` | Quadrature order |
| `viscosity` | 1 | Fluid viscosity |
| `source_cache_bytes` | `"auto"` | Memory for cached kernel data, `0` to stream. With the JAX backend on a GPU, `"auto"` means half the free GPU memory |
| `backend` | `"auto"` | Who runs assembly and the shape-gradient contraction: JAX for every `Surface` (and Composite parts) on the default JAX device, a GPU if JAX sees one; Numba, then NumPy, otherwise. `"jax"`, `"numba"` or `"numpy"` force one. `solver.backend` reports the choice |
| `use_numba` | auto | Compiled assembly when Numba is installed, for the Numba/NumPy path |

### Named tensors

`tensors()` gives the blocks exactly as an objective sees them: divided by
viscosity and about the center of reaction.

```python
t = solver.tensors()
print(t["A"])                    # 3x3 translational resistance
print(np.allclose(t["B"], t["B"].T))   # True: B is symmetric about the center of reaction
print(t["origin_point"])         # where that origin is, in solver coordinates
print(t["volume"], t["G"].shape, t["M"].shape)

t_centroid = solver.tensors(origin="centroid")
t_unit = solver.tensors(volume=4 * np.pi / 3)   # rescaled to a unit sphere's volume first
```

The keys are `A`, `B`, `B_tilde`, `C`, `G`, `G_tilde`, `H`, `H_tilde`, `M`,
`shape_metric`, `connection_U`, `connection_Omega`, `R`, `volume`,
`centroid`, `second_moment`, `origin_point` and `scale`.

The force-free quantities describe a body that is free to move while it
deforms:

- `connection_U[k, i, j]` and `connection_Omega[k, i, j]`: a material strain
  rate Ė makes the body translate with `U_k = -connection_U[k, i, j] Ė_ij`.
  An imposed ambient strain E∞ drives it with the opposite sign.
- `shape_metric`: the dissipation of a deformation with the rigid motion
  removed (the Schur complement).

### Composites

A composite solves the same way. All parts are coupled, including the
hydrodynamic interaction between them.

```python
pair = StokesObject(geometry=two_rods, response_L=3)
t2 = pair.tensors()
print(t2["B"])   # coupling of rotation and translation from the chiral arrangement
```

---

## 5. Writing objectives

An objective is a Python function that returns a scalar. Its argument names
choose which quantities it receives:

| Names | What they are |
|---|---|
| `A`, `B`, `B_tilde`, `C`, `G`, `G_tilde`, `H`, `H_tilde`, `M` | Kim–Karrila blocks |
| `shape_metric`, `connection_U`, `connection_Omega` | Force-free quantities |
| `R` | The full 11×11 matrix, same conventions |
| `volume`, `centroid`, `second_moment` | Volume quantities |
| `params` | The named shape parameters |

An unknown name gives an error that lists the valid ones.

### Covariant objectives (recommended)

Mark the function with `@covariant`. It then receives each tensor as a wrapper
that can't be indexed, and you build scalars only from index contractions.
The result is then invariant under rotation by construction. The optimizer
knows that and treats orientation as gauge.

```python
@covariant
def translational_drag(A):
    return trace(A)                      # tr A = A_ii

@covariant
def chirality(A, B, C):
    return contract("ii", B) ** 2 / (trace(A) * trace(C))

@covariant
def frobenius_G(G):
    return norm(G)                       # sqrt(G_ijk G_ijk)

@covariant
def skew_B(B):
    return contract("ij,ij", B, B) - contract("ij,ji", B, B)

@covariant
def triple(B):
    return contract("ijk,ia,jb,kc,abc", EPS, B, B, B, EPS)   # 6 det B, written with epsilon
```

What you can use inside a covariant objective:

- `contract(signature, *tensors)` takes an einsum signature in which every
  index appears exactly twice. `DELTA` (δ_ij) and `EPS` (ε_ijk) can be
  operands.
- `trace(T, power=1)`, `det(T)`, `norm(T)` and `eigenvalues(T)`. The first
  two and the last need a rank-2 tensor. `eigenvalues` returns sorted
  eigenvalues of the symmetric part. It isn't smooth where two eigenvalues
  meet, as they do for a sphere, so prefer contractions.
- Wrappers of the same rank can be added, subtracted, scaled and transposed
  (`B.T`), and the result is still a wrapper.
- Any function of the resulting scalars, such as `jnp.sqrt`, `jnp.log`,
  ratios or `max`, is still invariant.
- `volume` comes through as a plain number.

`R`, `params`, `centroid` and plain indexing aren't allowed, because they
would break invariance.

**Mirror parity.** B, B_tilde, H, H_tilde and connection_Omega are
pseudotensors, and so is `EPS`. A contraction with an odd number of them
changes sign in a mirror. `contract("ii", B)` is chiral: it flips sign for
the mirror-image body. `run()` and `print(result)` report the parity.

### Plain objectives

Without `@covariant`, an objective receives JAX arrays and can do anything
JAX can differentiate:

```python
import jax.numpy as jnp

def drag_along_z(A):
    return A[2, 2]

def sedimentation_tilt(A, B, C):
    # translation-rotation coupling seen by a force along z
    mobility = jnp.linalg.inv(jnp.block([[A, B.T], [B, C]]))
    return mobility[5, 2] ** 2
```

A plain objective is checked numerically for invariance under rotations,
mirrors and translations. When it isn't rotation invariant, as with
`drag_along_z`, the optimizer also optimizes the body's orientation and
position, and says so when it starts.

### Using the objective outside the optimizer

`opt.evaluate()` and `opt.quantities()` (in [Optimizing](#6-optimizing)) work
on any parameters. For a quick look you can also call the function on
`tensors()` yourself, for plain functions only:

```python
print(drag_along_z(t["A"]))
```

---

## 6. Optimizing

### A first run

Make an ellipsoid as round as possible by minimizing its translational drag
at fixed volume. The answer is a sphere.

```python
egg = Ellipsoid(axes=(1.4, 1.0, 0.8))
opt = StokesOptimizer(egg, translational_drag, response_L=3)
result = opt.run(maxiter=15)
print(result.params.axes)   # all three nearly equal (the overall size is a gauge direction)
```

`run()` prints the following before it starts:

- the objective, the parameters and how long the first solve took, including
  JAX compilation
- whether the objective is rotation and translation invariant, and its mirror
  parity
- the origin and volume convention
- each frozen gauge direction, such as the overall scale of `axes` here

It then prints one line per iteration with the objective, the step size and
the elapsed time. Pass `verbose=False` to silence it.

### Penalties, constraints and bounds

**Bounds** are given by parameter name, using `free_names`. Parameters you
leave out are unbounded.

**Penalties** (`galerkin_stokes.optimizer.penalties`) are added to the objective,
or subtracted when maximizing. Each one has a `weight`.

| Penalty | Penalizes |
|---|---|
| `MinGap(gap, weight)` | Composite parts closer than `gap` (needs two or more parts) |
| `MaxExtension(r_max, weight)` | Surface points farther than `r_max` from the shape's mean point |
| `Sobolev(weight, s=2)` | High harmonic coefficients (the Hˢ seminorm), for `RadialHarmonic` shapes. `Roughness` is the old name. |
| `Proximal(weight, reference=None)` | Distance from the start, or from `reference` |
| `ParameterPenalty(fn, weight)` | Any JAX function of the named parameters |

**Constraints** are pairs `(function, "eq")` or `(function, "ineq")`. Each
function takes the same quantity names as an objective. `"eq"` means it
equals zero, and `"ineq"` means it is at least zero.

The shape's own validity conditions are added as inequality constraints
automatically, so the optimizer cannot step into an impossible shape; the
log says how many it kept.

```python
@covariant
def chirality(A, B, C):
    return contract("ii", B) ** 2 / (trace(A) * trace(C))

@covariant
def drag_limit(A):
    return 70.0 - trace(A)   # keep tr A at or below 70 (it starts near 58)

def max_separation(p):       # zero while |separation| <= 3
    return jnp.maximum(jnp.sum(p.separation ** 2) - 9.0, 0.0) ** 2

opt = StokesOptimizer(
    two_rods, chirality, maximize=True, response_L=3,
    penalties=[MinGap(0.4, weight=100), ParameterPenalty(max_separation, weight=10)],
    constraints=[(drag_limit, "ineq")],
    bounds={"rod1.length": (1.0, 4.0), "rod2.length": (1.0, 4.0), "angle": (0.0, 1.5)},
)
result = opt.run(maxiter=6)   # chirality rises about tenfold in 6 iterations
```

Penalties are in the same units as the objective, because the optimizer
works on objective ± weight × penalty. Choose weights relative to the
objective's size: the chirality here is about 1e-7. Write penalties that
are zero on acceptable shapes, as above, and raise the weight until the
constraint holds. Start from a point that satisfies the constraints. SLSQP
can wander badly from an infeasible start.

Choose the volume and origin with `volume="initial"` (the default), a number,
or `None` to let size change freely, and with `origin="reaction"`,
`"centroid"`, `"solver"` or a point.

**Sobolev preconditioning.** For shapes with harmonic coefficients, such as
`RadialHarmonic`, the optimizer works in the Hˢ Sobolev metric by default:
it moves y with c_ℓm = (1 + ℓ(ℓ+1))^(−s/2) y_ℓm, so high-ℓ modes take
smaller steps. This changes how the optimizer gets to the optimum, not
which optimum it is; to make shapes smoother, use the `Sobolev` penalty.
Set the order with `metric_s` (default 0.5) or turn it off with
`metric=None`. Other parameters, and shapes without harmonic coefficients,
are not rescaled. `run()` prints a line when the metric is active.

### Reading the result

```python
print(result)                  # status, objective, resolution check, symmetry, gauge, parameters
print(result.objective, result.history[0])   # final and starting objective
print(result.params.angle, result.params.rod2.length)
print(result.quantities["B"])  # every quantity at the optimum, as NumPy arrays
print(result.success, result.message, result.iterations, result.solves)
print(result.resolution_change)  # relative change of the objective at response_L + 2
print(result.gauge.shape)      # frozen gauge directions, one per row
```

Fields of `OptimizationResult`:

| Field | Meaning |
|---|---|
| `params`, `flat`, `names` | The optimum as named Params, as a flat vector, and the names |
| `objective`, `penalty`, `constraints` | Final values |
| `history` | Objective at each iteration, the start included |
| `success`, `message`, `iterations`, `solves` | Status from SciPy, and the solve count |
| `quantities` | Every named tensor at the optimum |
| `scale` | Factor that brings the shape to the fixed volume |
| `resolution_change`, `response_L` | The resolution check |
| `symmetry`, `gauge` | Invariance report and frozen directions |
| `scipy_result` | The raw `scipy.optimize` result (None after `load`) |

### Continuing, saving and plotting

```python
again = opt.run(result.params, maxiter=3)   # restart from the result

result.save("two_rods_run.npz")
loaded = OptimizationResult.load("two_rods_run.npz", two_rods)
print(loaded.objective == result.objective)

result.plot()            # optimized shape over the start (gray), listing what changed
result.show()            # the optimized shape alone, with annotations
result.plot_history()    # objective against iteration
two_rods.save_stl("optimized.stl", result.params)   # without params it exports the defaults
```

`load` needs the same shape with the same free parameters, so the values come
back named. Restarting with `opt.run(result.params)` also re-detects the
gauge at the new point, which helps after a long run.

### Inspecting without running

```python
value, gradient, penalty, penalty_gradient = opt.evaluate(result.params)
analytic, finite_difference = opt.check_gradient(result.params)
print(np.max(np.abs(analytic - finite_difference) / np.abs(finite_difference)))
fractions, directions, gauge = opt.gauge_report()
q = opt.quantities()     # the same dictionary as result.quantities, at any parameters
```

`run()` takes `method=` (any `scipy.optimize.minimize` method that accepts
gradients; SLSQP is needed for constraints and the gauge), `tol=`,
`options=` and `callback=`, which receives the named Params after each
iteration.

---

## 7. Plotting the physics

Every plot comes from one solve. `solver.flow(params)` solves once and returns
a `StokesFlow`. The solver's `plot_*` methods make one for you and cache it,
so several plots of the same shape cost one solve.

All plots use matplotlib and return the axes or figure, so you can add to
them or call `savefig`. The 3D surface plots (traction and glyphs) also take
`backend="pyvista"`, which gives an interactive view with proper depth
sorting. Use it for shapes like helices, where matplotlib's 3D drawing hides
arrows behind the surface.

### Motions

A motion is the body's velocity in fluid at rest. Name it with `"Ux"`,
`"Uy"`, `"Uz"` (translation), `"Ox"`, `"Oy"`, `"Oz"` (rotation about the
coordinate origin), or `"E1"` to `"E5"` (the five orthonormal strain modes).
You can also give a dict with any of `"U"`, `"Omega"` and `"E"` (a symmetric
trace-free 3×3 rate of strain), an index from 0 to 10, or an 11-vector of
mode weights.

For a body held still in an ambient flow, the disturbance is minus the flow
of the matching motion.

### Surface traction

```python
rod_solver = StokesObject(geometry=Rod(4.0, 0.4), response_L=4)

rod_solver.plot_traction("Uz")                          # color map of |t|
rod_solver.plot_traction("Ox", style="arrows")          # traction vectors
rod_solver.plot_traction("Ux", style="both", component="normal")
```

`component` is `"magnitude"`, `"normal"` (t·n), `"tangential"`, `"x"`, `"y"`
or `"z"`. Signed components use a diverging color map centered on zero.

The traction is σ·n, the force per area the fluid exerts on the body, with n
pointing out and the pressure vanishing at infinity. It integrates to the
hydrodynamic force, `F = -A·U` in Kim–Karrila's convention. To get the
numbers instead of a plot:

```python
flow = rod_solver.flow()
data = flow.traction("Uz", resolution=24)   # points, faces, traction, normals, ...
force, torque = flow.force("Uz")            # equals -R[:6, 2]
print(force, -rod_solver.solve()[:3, 2])
```

### Flow fields

```python
rod_solver.plot_flow("Ux", plane="xz")                      # speed and streamlines
rod_solver.plot_flow("Ox", plane="yz", color="pressure")    # pressure instead of speed
rod_solver.plot_flow("Uz", plane="xz", frame="body")        # as seen riding on the body
rod_solver.plot_flow("E1", plane="xy", offset=0.5, extent=(-3, 3), n=60)
```

`plane` is `"xy"`, `"xz"` or `"yz"`, at `offset` along the third axis. The
body's cross-section is outlined and its interior is masked. To get values
instead of a plot:

```python
points = np.array([[0.0, 0.0, 3.0], [1.0, 0.0, 0.0]])
print(flow.velocity(points, "Uz"))   # inside the body this is the body's own motion
print(flow.pressure(points, "Uz"))
print(flow.inside(points))
```

The velocity is the single-layer integral of the traction, evaluated with a
quadrature finer than the solver's. That rule is exact to rounding error
away from the body. Within a couple of node spacings of the surface it would
lose accuracy, so the following happens there:

- An even finer rule is used.
- In the last third of a spacing, the velocity is interpolated to the exact
  wall velocity.

On a sphere the error is about 1e-14 one spacing away and about 1e-3 at the
wall. Pressure is masked in that last layer.

### Resistance structure

```python
rod_solver.plot_resistance()                  # heatmap of the 11x11 matrix
rod_solver.plot_resistance(rigid_only=True)   # just A, B, B~ and C, with values
rod_solver.plot_principal_axes()              # A, B and C axes drawn on the shape
pair = StokesObject(geometry=two_rods, response_L=3)
pair.plot_principal_axes(tensors=("B",))      # screw axes of a chiral pair
```

The heatmap labels each Kim–Karrila block. By default it is made
dimensionless by the equal-volume radius a, so blocks with different units
share one color scale.

The principal-axes plot draws each tensor's eigenvectors through the center
of reaction, with lengths proportional to the eigenvalues:

- **A and C:** the directions of least and most translational and rotational
  drag.
- **B:** symmetric about the center of reaction. Its eigenvectors are screw
  axes, where rotating about the axis pushes the body along it. Red marks a
  positive eigenvalue and blue a negative one. An achiral body has B = 0, and
  the panel says so.

### Third-rank couplings G and H

G (stresslet from translation) and H (stresslet from rotation) are
third-rank, symmetric and trace-free in their first two indices. That
15-dimensional space splits under rotation into three parts:

| Part | Dimension | Definition |
|---|---|---|
| vector | 3 | `v_i = T_ijj` |
| deviator | 5 | symmetric part of `ε_ljk T_ijk` |
| septor | 7 | the fully symmetric trace-free part |

The three parts are orthogonal, so their squared norms add up to `|T|²`.
Their norms are rotation invariant and can go straight into an objective.

```python
pair.plot_third_rank("G")        # glyph, vector and deviator axes, share of each part
pair.plot_third_rank("H_tilde")  # tilde blocks are reordered to put the pair first

parts = irreducible_parts(pair.tensors()["G"])
print(parts["norms"])            # vector, deviator, septor and total Frobenius norms
print(parts["vector"], parts["deviator"])
```

The glyph is the surface r(n) = |f(n)| n with f(n) = T_ijk n_i n_j n_k. For G
this is the normal stresslet along n caused by translating along n. Only the
vector and septor parts show in the glyph, so the middle panel draws the
deviator's principal axes separately. A deviator is a pseudotensor when T is
a true tensor (G), and a true tensor when T is a pseudotensor (H).

`plot_glyph(tensor)` draws the same kind of glyph for any tensor of rank 1 to 4:

```python
plot_glyph(rod_solver.tensors()["A"], title="A: n . A . n")
plt.close("all")
```

### Plotting an optimized shape

Pass the result's parameters. The optimizer's own solver is `opt.solver`:

```python
opt.solver.plot_flow("Uz", result.params, plane="yz")
opt.solver.plot_principal_axes(result.params, tensors=("B",))
plt.close("all")
```

---

## 8. Troubleshooting

### Is the result accurate?

Trust a result when all of these hold:

1. **The resolution check is small.** `result.resolution_change` compares the
   objective with `response_L + 2`. Below about 1e-3 is good. If it is larger,
   raise `response_L` and run again from the result.
2. **The gradient check agrees.** `opt.check_gradient()` should match finite
   differences to about 1e-4 relative or better.
3. **`shape.check(result.params)` is ok.** The optimizer checks only the start,
   so check the end too.
4. **Composite parts aren't close to touching.** The solver warns when parts
   come within two node spacings. The cross-part blocks lose accuracy there
   because there is no near-singular quadrature yet. Use `MinGap`.
5. **The optimizer converged.** `result.success` is True. With `False`, see
   `result.message`.

### Resolution

- `response_L` sets the accuracy. Start at 3 or 4 to explore, and confirm at
  6 or more.
- Long or thin shapes, such as rods with a large aspect ratio and helices,
  need more. Pass `solver_options={"quadrature_order": ...}` to
  `StokesOptimizer` (or `quadrature_order=` to `StokesObject`) when the
  default is too low. Rods and helices cap their quadrature hint, so very
  slender ones need this.
- Custom surfaces with corners or non-smooth functions converge slowly at any
  resolution. Make `fn` smooth.

### Speed and memory

- **The first solve is slow** because JAX compiles. Later solves are fast.
  `run()` reports the first-solve time separately.
- **The JAX backend is the default** for shapes from `galerkin_stokes.geometry`.
  It runs the assembly and the shape-gradient contraction as batched matrix
  products, on a GPU when JAX sees one. A solve plus its full gradient is
  several times faster than Numba on the CPU, and much faster on a GPU.
  Install a CUDA build of JAX (`pip install "jax[cuda12]"`) to use an NVIDIA
  GPU; `JAX_PLATFORMS=cpu` keeps everything on the CPU.
- **Compiled kernels are cached on disk** in `~/.cache/galerkin_stokes/jax`,
  so only the first run of a given shape and resolution pays for compiling
  (about 25 s on a GPU at response_L 12, against under 2 s from the cache).
  Set `GALERKIN_STOKES_COMPILATION_CACHE` to another folder, or to `off`.
  Within a process, solvers with the same shape and resolution share their
  compiled programs.
- **Compile ahead:** `solver.precompile()` compiles a solver's programs in a
  background thread, so they can be ready by the time you solve, for
  example the next `response_L` of a convergence study.
- **Install Numba.** It speeds up assembly for geometries the JAX backend
  can't run, and flow fields.
- **Cost grows quickly with `response_L`.** Explore low and confirm high.
- **Memory.** `source_cache_bytes="auto"` uses at most half the free memory,
  shared across every live solver, so several solvers can't overcommit. Pass a
  smaller integer, or `0` to stream, when memory is tight.
- **Each iteration needs one or two solves.** The objective, constraints and
  gradient share each solve.

### Common errors

| Message | Cause and fix |
|---|---|
| `Unknown quantities [...]` | An objective argument name isn't a quantity. Use a name from the list it prints. |
| `... is not covariant` | A `@covariant` objective asked for `R`, `params` or `centroid`. Remove `@covariant` or use only tensors. |
| `Indices [...] do not appear exactly twice` | A `contract` signature leaves an index free. Every letter must appear twice. |
| `... raised TypeError ... as Covariant wrappers` | A covariant objective indexed a tensor or called NumPy on it. Use `contract`, `trace`, `norm`, `det` or `eigenvalues`. |
| `... must return a scalar` | The objective returned an array. |
| `... is impossible with these parameters: ...` | The values break a shape's validity condition (see "Impossible shapes"). The message names the condition. |
| `rotated(axis, angle) takes the axis first` | Write `rotated("x", angle)`. |
| `Unknown bounds [...]` | A bounds key isn't in `free_names` (for example a fixed parameter). |
| `ShapeCheck: problems found` from `run()` | The starting shape touches itself or its parts overlap. Change the start. |
| `MinGap needs a Composite with at least two parts` | Use `MaxExtension` for single shapes. |
| `Sobolev needs a shape with harmonic coefficients` | Use it with `RadialHarmonic` shapes or composites of them. |
| A warning about parts close to contact | Parts are within two node spacings. Raise `MinGap`, or the result isn't reliable. |

### When the optimizer stalls

- **The objective barely moves.** Check the printed gauge. If nothing is
  frozen but you expect symmetry, pass a covariant objective so invariance
  is guaranteed.
- **The run ends with "Positive directional derivative" or "Iteration limit
  reached".** Restart from `result.params`. That also re-detects the gauge.
- **A plain objective that isn't invariant spins the body.** That's expected:
  orientation is part of the problem then. Write it covariantly if you didn't
  mean that.
- **Steps are too large.** Add `Proximal(weight)` or tighten the bounds.
- **The shape never loses a symmetry it started with.** A symmetric start and
  an invariant objective give a gradient with the same symmetry (the log
  prints "starting shape has symmetry"). Perturb the start.

---

## 9. API reference

### Shapes (`galerkin_stokes.geometry`)

| Name | Signature | Notes |
|---|---|---|
| `Sphere` | `Sphere(radius=1.0)` | |
| `Ellipsoid` | `Ellipsoid(axes=(1, 1, 1))` | Semi-axes along x, y and z |
| `Rod` | `Rod(length=4.0, radius=0.5, m="auto")` | Along z. `m` sets how flat the sides are. |
| `Helix` | `Helix(helix_radius=1.0, pitch=2.0, turns=2.0, tube_radius=0.2, handedness=1, m="auto")` | Axis along z |
| `HelicalRibbon` | `HelicalRibbon(helix_radius=1.0, pitch=2.0, turns=2.0, width=0.6, thickness=0.2, angle=0.0, twist=0.0, orientation="radial", handedness=1, n=3, m="auto")` | Rectangular loft along a helix, flat ends. `n`: edge sharpness, `m`: end flatness |
| `RadialHarmonic` | `RadialHarmonic(shape_L=4, radius=1.0, coefficients=None)` | `shape_modes` lists the (ℓ, m) order |
| `Surface` | `Surface(fn, params, degree=4, name=None)` | `fn(d, p)` maps unit directions to points |
| `Composite` | `Composite(parts, params=None, place=None, name=None)` | Rigid aggregate of Surfaces |
| `rotation` | `rotation(axis, angle)` | Differentiable rotation matrix |

Methods on every shape:

| Method | Does |
|---|---|
| `describe(params=None)` | Text table of parameters, with fixed ones marked |
| `free_names` | Names of the free parameters, in flat-vector order |
| `fix(*names, **values)`, `free_all()` | Hold parameters, or release them all |
| `full(params)`, `flatten(params)`, `unflatten(vector)` | Convert between partial dicts, Params and flat vectors |
| `check(params=None, raise_error=False)` | Returns a `ShapeCheck` with `ok`, `problems` and `gaps` |
| `symmetry(params=None, max_order=12, tolerance=1e-8)` | Returns a `SymmetryReport`: rotation `axes` (with `order`, `center`), `mirrors`, `inversion`, `principal`, `chiral` (single surfaces) |
| `mesh(params=None, resolution=32)` | `(points, faces)` arrays |
| `show(params=None, views="3d", annotate=True, all_params=False, check=True, nodes=False, mesh=False, solver=None, backend="matplotlib", **previews)` | Annotated view of the free parameters, solve-free. `plot` is an alias. |
| `interact(params=None, bounds=None, **show_options)` | Notebook sliders that redraw `show()`, refusing impossible values |
| `validity(params=None)`, `validate(params=None)` | Each condition with its margin; raise `ValueError` if any fails |
| `compare(first, second, mode="overlay", labels=("first", "second"), views="3d")` | Overlay or side by side, with the parameter changes |
| `save_stl(path, params=None)` | STL export |

Placement and assembly, on every shape:

| Method | Does |
|---|---|
| `moved(offset)`, `rotated(axis, angle)`, `at(position, axis, angle)`, `mirrored(plane)` | Placed copies. Arguments can be numbers or `Param`s. |
| `named(name)`, `a + b`, `Composite([...])`, `Composite({...})` | Assemble parts, flattening nested assemblies |
| `sweep(name, values)` | Thumbnail strip, no solve |
| `Param(name, value)`, `Param(value)` | An optimizable value, shared by every use |
| `ring`, `array`, `chain`, `mirror` | Patterns |

Composites also have `parts`, `placements(params)`, `part_geometry(name)`,
and `print(body)` for the part tree.

### Solver (`galerkin_stokes.solver`)

| Name | Does |
|---|---|
| `StokesObject(geometry=..., response_L=5, quadrature_order=None, viscosity=1, source_cache_bytes="auto", use_numba=None, backend="auto")` | The solver |
| `solver.precompile(jacobian=True, wait=False)` | Compile the JAX programs in a background thread |
| `.solve(params=None, jacobian=False)` | `R`, or `(R, dR)` |
| `.tensors(params=None, origin="reaction", volume=None)` | Named tensors, as objectives see them |
| `.forward(params)`, `.adjoint_gradient(state, weights)` | Low-level adjoint, for Σ W_ij dR_ij/dp without the full Jacobian |

### Plots (`galerkin_stokes.viz`)

| Name | Does |
|---|---|
| `solver.flow(params=None)` | Solve once and return a `StokesFlow`, cached per parameters |
| `solver.plot_traction(motion, params, style="color", component="magnitude", backend="matplotlib")` | Traction on the surface |
| `solver.plot_flow(motion, params, plane="xz", offset=0, extent=None, n=80, color="speed", frame="lab")` | Velocity slice with streamlines |
| `solver.plot_resistance(params, dimensionless=True, rigid_only=False)` | Block heatmap |
| `solver.plot_principal_axes(params, tensors=("A", "B", "C"))` | Principal and screw axes on the shape |
| `solver.plot_third_rank(name="G", params)` | Glyph, irreducible parts and their shares |
| `StokesFlow.traction(motion)`, `.force(motion)`, `.velocity(points, motion)`, `.pressure(points, motion)`, `.inside(points)` | The numbers behind the plots |
| `irreducible_parts(T)` | Vector, deviator and septor parts of G or H, with norms |
| `plot_glyph(tensor, backend="matplotlib")` | Directional glyph of a tensor of rank 1 to 4 |

### Objectives (`galerkin_stokes.optimizer.objectives`)

| Name | Does |
|---|---|
| `@covariant` | Marks an objective to receive covariant wrappers |
| `contract(signature, *tensors)` | Full contraction. Every index appears twice. |
| `trace(T, power=1)`, `det(T)`, `eigenvalues(T)` | Rank-2 invariants |
| `norm(T)` | Frobenius norm of any rank |
| `DELTA`, `EPS` | Kronecker delta and Levi-Civita symbol, as operands |

### Optimizer (`galerkin_stokes.optimizer`)

| Name | Does |
|---|---|
| `StokesOptimizer(geometry, objective, maximize=False, penalties=(), constraints=(), bounds=None, volume="initial", origin="reaction", gauge="auto", response_L=5, solver_options=None, gauge_tolerance=1e-3, verbose=True)` | The optimizer. `gauge=None` freezes nothing. |
| `.run(params=None, maxiter=100, method="SLSQP", tol=None, options=None, callback=None)` | Returns an `OptimizationResult` |
| `.evaluate(params)` | `(value, gradient, penalty, penalty_gradient)` |
| `.quantities(params)` | All named quantities |
| `.check_gradient(params, step=1e-6)` | `(analytic, finite_difference)` along random directions |
| `.gauge_report(params)` | `(fractions, directions, gauge)` |
| `OptimizationResult` | `.plot()` (compare with the start), `.show()`, `.plot_history()`, `.save(path)`, `OptimizationResult.load(path, geometry)` |
| `penalties.MinGap`, `.MaxExtension`, `.Sobolev`, `.Proximal`, `.ParameterPenalty` | Penalties. Subclass `penalties.Penalty` and define `build(optimizer)` for your own. |
| `gauge.gauge_directions(geometry, solver, params)` | The gauge detection behind `gauge_report` |

### Lower level (`galerkin_stokes.solver.problem`, `galerkin_stokes.geometry.gauge`)

`ResistanceProblem` and `ResistanceFunctional` are what `StokesOptimizer`
builds on. `center_of_reaction`, `shift_origin`, `scale_resistance`,
`force_free_tensors` and `kim_karrila_tensors` transform a raw `R` yourself.
`galerkin_stokes.geometry.gauge` has the exact rotation and relabeling tools for
radial shapes. The README's [How it works](README.md#how-it-works) section
explains all of these.

Earlier interfaces (`optimize_shape`, `JaxGeometry`, `SurfaceMapGeometry`)
still work and live in `galerkin_stokes.legacy`.
