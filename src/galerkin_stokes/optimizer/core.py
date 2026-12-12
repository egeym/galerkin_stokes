"""StokesOptimizer: shape optimization of resistance functionals for any shape.

    from galerkin_stokes.geometry import Composite, Rod, rotation
    from galerkin_stokes.optimizer import StokesOptimizer
    from galerkin_stokes.optimizer.objectives import covariant, contract, norm, trace
    from galerkin_stokes.optimizer.penalties import MinGap

    @covariant
    def chirality(B, A, C):
        return contract("ii", B) ** 2 / (trace(A) * trace(C))

    opt = StokesOptimizer(two_rods, chirality, maximize=True, response_L=5,
                          penalties=[MinGap(0.3)],
                          bounds={"angle": (0, 3.14), "rod2.length": (1, 4)})
    result = opt.run()
    print(result)            # objective, checks, gauge directions, parameters
    result.plot()

What it does for you:

* Objectives and constraints are functions of the Kim-Karrila blocks,
  the force-free connection and shape metric, volume and second moment
  (see solver.problem.ResistanceFunctional). Gradients are exact: JAX
  differentiates the functional and the chain rule runs through the
  solver's dR/dp.
* By default tensors are taken about the center of reaction, so they do
  not depend on where the body sits, and the shape is rescaled to the
  initial volume, so size cannot be traded for drag.
* Gauge directions are found automatically. Each parameter direction
  moves the surface; its normal velocity is compared with the normal
  velocities of rigid motions (and of dilation when volume is fixed).
  Directions that only relabel the surface, or that only move it
  rigidly while the objective is invariant, are gauge. They are frozen
  with linear equality constraints through the starting point, so the
  optimizer cannot drift along them or exploit discretization error.
* Penalties (optimizer.penalties) act on the embedded surface
  (MaxExtension, MinGap) or on the parameters (Sobolev, Proximal,
  ParameterPenalty).
* After the run, the result reports a resolution check (the objective at
  response_L + 2) and the symmetry of every functional.

Importing this module imports JAX and enables 64-bit floats.
"""


import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from galerkin_stokes.geometry.shapes import _fibonacci
from galerkin_stokes.optimizer.gauge import gauge_directions
from galerkin_stokes.solver.problem import ResistanceProblem
from galerkin_stokes.solver.stokes import StokesObject

jax.config.update("jax_enable_x64", True)


class OptimizationResult:
    """Everything about one StokesOptimizer run. print() it for a summary."""

    def __init__(self, **fields):
        self.__dict__.update(fields)

    def plot(self, **options):
        """Overlay the optimized shape on the start (gray), listing what changed.

        Shapes are drawn at their own (unscaled) size. Pass mode="side" for
        side by side or views="ortho" for projections; see Shape.compare.
        Without a recorded start, this is show(). Returns the figure.
        """
        if getattr(self, "start", None) is None:
            return self.show(**options)
        options.setdefault("labels", ("start", "optimized"))
        return self.geometry.compare(self.start, self.params, **options)

    def show(self, **options):
        """Show the optimized shape with annotations; see Shape.show."""
        return self.geometry.show(self.params, **options)

    def plot_history(self, ax=None):
        """Plot the objective against iteration and return the axes."""
        import matplotlib.pyplot as plt

        if ax is None:
            ax = plt.figure().add_subplot()
        ax.plot(range(len(self.history)), self.history, marker="o")
        ax.set_xlabel("iteration")
        ax.set_ylabel("objective")
        ax.set_title(f"{self.geometry.name}: {'converged' if self.success else self.message}")
        return ax

    def save(self, path):
        """Save parameters, history and the final quantities to a .npz file.

        Reload with OptimizationResult.load(path, geometry), passing the same
        shape so the parameters come back named.
        """
        arrays = {f"quantity_{name}": np.asarray(value)
                  for name, value in self.quantities.items()}
        start = getattr(self, "start", None)
        extra = {} if start is None else {
            "start_flat": np.asarray(self.geometry.flatten(start))}
        np.savez(path, flat=self.flat, **extra, history=np.asarray(self.history),
                 names=np.asarray(self.names), objective=self.objective,
                 penalty=self.penalty, success=self.success, message=self.message,
                 iterations=self.iterations, solves=self.solves, scale=self.scale,
                 response_L=self.response_L, resolution_change=self.resolution_change,
                 gauge=self.gauge, constraints=np.asarray(self.constraints), **arrays)

    @classmethod
    def load(cls, path, geometry):
        """Load a result saved by save(); geometry must have the same free parameters."""
        data = np.load(path, allow_pickle=False)
        names = [str(name) for name in data["names"]]
        if names != geometry.free_names:
            raise ValueError(f"The saved result has parameters {names}, but the geometry "
                             f"has {geometry.free_names}.")
        flat = data["flat"]
        quantities = {key[len("quantity_"):]: data[key] for key in data.files
                      if key.startswith("quantity_")}
        start = (geometry.unflatten(jnp.asarray(data["start_flat"]))
                 if "start_flat" in data.files else None)
        return cls(geometry=geometry, params=geometry.unflatten(jnp.asarray(flat)), flat=flat,
                   start=start,
                   objective=float(data["objective"]), penalty=float(data["penalty"]),
                   history=list(data["history"]), success=bool(data["success"]),
                   message=str(data["message"]), iterations=int(data["iterations"]),
                   solves=int(data["solves"]), scipy_result=None, gauge=data["gauge"],
                   names=names, symmetry=[{"rotation": None, "translation": None,
                                           "mirror": "not saved", "covariant": None}],
                   response_L=int(data["response_L"]),
                   resolution_change=float(data["resolution_change"]),
                   quantities=quantities, scale=float(data["scale"]),
                   constraints=list(data["constraints"]))

    def __repr__(self):
        lines = [f"StokesOptimizer result: {'converged' if self.success else 'not converged'}"
                 f" ({self.message})",
                 f"  objective {self.objective:.6g} (start {self.history[0]:.6g}), "
                 f"{self.iterations} iterations, {self.solves} solves",
                 f"  penalties {self.penalty:.3g}",
                 f"  resolution: objective changes by {self.resolution_change:.2e} "
                 f"(relative) from response_L {self.response_L} to {self.response_L + 2}",
                 f"  symmetry of objective: {self.symmetry[0]}"]
        if len(self.gauge):
            lines.append(f"  {len(self.gauge)} gauge direction(s) frozen:")
            for row in self.gauge:
                top = np.argsort(-np.abs(row))[:3]
                lines.append("    " + ", ".join(f"{row[k]:+.2f} {self.names[k]}" for k in top))
        lines.append(self.geometry.describe(self.params))
        return "\n".join(lines)


class StokesOptimizer:
    """Optimize a resistance functional over a shape's free parameters.

    geometry      a shape from galerkin_stokes.geometry.shapes (Surface or Composite),
                  or any geometry with a shape Jacobian and volume moments.
    objective     function of named quantities; see ResistanceFunctional.
                  Mark it with objectives.covariant for rotation invariance
                  by construction.
    maximize      maximize instead of minimize.
    penalties     Penalty objects added to the objective (subtracted when
                  maximizing).
    constraints   pairs (functional, "eq" or "ineq") on the same quantities.
    bounds        {parameter name: (low, high)}; use free_names, for example
                  "rod2.length" or "separation[2]".
    volume        "initial" (default) rescales every shape to the starting
                  volume, a number fixes that volume, None disables it.
    origin        "reaction" (default), "centroid", "solver" or a 3-vector.
    gauge         "auto" freezes detected gauge directions, None keeps all.
    response_L    density resolution; solver_options go to StokesObject.
    radius_floor  star-shaped parts (RadialHarmonic) keep
                  r(theta, phi) >= radius_floor * radius on radius_grid, as a
                  linear inequality constraint. It is linear in the
                  parameters, so every SLSQP trial point satisfies it and
                  the line search no longer lands on shapes with r <= 0.
                  None turns it off. Default 0.05.
    radius_grid   unit directions where the floor is imposed: None (default)
                  uses the solver's quadrature nodes and the 600 directions
                  of the shape's own validity check, an integer n uses n
                  Fibonacci directions plus the six axis directions, "quadrature" only the solver's
                  nodes, or pass an (n, 3) array.
    metric        "sobolev" (default) preconditions harmonic coefficients
                  with the H^metric_s Sobolev metric: SciPy works on y with
                  c_lm = (1 + l(l+1))**(-metric_s / 2) y_lm, so steps on
                  high-l modes are damped. Coefficients are those of parts
                  with shape_modes, such as RadialHarmonic; other parameters
                  keep scale 1, so shapes without harmonic coefficients are
                  unaffected. None optimizes every parameter as it is, in
                  the Euclidean metric (the behavior before). Only the path to the
                  optimum changes, not the objective (unlike the Sobolev
                  penalty). Results are mapped back to the parameters,
                  except scipy_result.jac, which stays in y.
    metric_s      Sobolev order for metric="sobolev". Default 0.5.
    precision     "mixed" (default) searches with the solver's expensive steps
                  in float32 and then confirms in float64: SciPy restarts from
                  the float32 optimum in float64, and if it is still moving
                  after verify_iterations iterations, the run goes back to
                  float32 from there (at most max_rounds times). The result is
                  always converged, or reported, in float64. "float64" runs in
                  double precision throughout; "float32" searches only and
                  reports the final point in float64. Mixed precision needs
                  the JAX backend; without it the run uses float64.
    search_tol    tolerance of the float32 searches. Float32 tensors are good
                  to about 1e-4 relative, so finer tolerances only stall the
                  line search. Default 1e-4.
    verify_iterations   iterations of each float64 check. Default 10.
    max_rounds    float32 searches at most in a mixed run. Default 4.
    verbose       print what the run decides and one line per iteration.
    """

    def __init__(self, geometry, objective, *, maximize=False, penalties=(), constraints=(),
                 bounds=None, volume="initial", origin="reaction", gauge="auto",
                 response_L=5, solver_options=None, gauge_tolerance=1e-3,
                 radius_floor=0.05, radius_grid=None, metric="sobolev", metric_s=0.5,
                 precision="mixed", search_tol=1e-4, verify_iterations=10, max_rounds=4,
                 verbose=True):
        self.geometry = geometry
        self.objective = objective
        self.maximize = maximize
        self.penalties = list(penalties)
        self.constraints = list(constraints)
        for item in self.constraints:
            if not (isinstance(item, tuple) and len(item) == 2 and item[1] in ("eq", "ineq")):
                raise ValueError('Constraints are pairs (function, "eq" or "ineq").')
        self.bounds = dict(bounds or {})
        self.volume = None if volume == "initial" else (False if volume is None else volume)
        self.origin = origin
        self.gauge = gauge
        self.gauge_tolerance = gauge_tolerance
        self.response_L = response_L
        self.solver_options = dict(solver_options or {})
        self.solver = StokesObject(geometry=geometry, response_L=response_L,
                                   **self.solver_options)
        self.problem = ResistanceProblem(self.solver, objective,
                                         constraints=[c for c, _ in self.constraints],
                                         volume=self.volume, origin=origin)
        if radius_floor is not None and not 0 <= radius_floor < 1:
            raise ValueError("radius_floor is a fraction of the mean radius in [0, 1), "
                             "or None to turn the radius constraint off.")
        self.radius_floor = radius_floor
        self.radius_grid = radius_grid
        if metric not in (None, "sobolev"):
            raise ValueError(f'metric is None or "sobolev", got {metric!r}.')
        self.metric = metric
        self.metric_s = float(metric_s)
        if precision not in ("mixed", "float64", "float32"):
            raise ValueError(f'precision is "mixed", "float64" or "float32", got {precision!r}.')
        self.precision = precision
        self.search_tol = float(search_tol)
        self.verify_iterations = int(verify_iterations)
        self.max_rounds = int(max_rounds)
        self.params0 = None
        self._penalty = None
        self.verbose = verbose

    def _use_precision(self, precision):
        """Switch the solver's expensive steps and drop cached evaluations."""
        if self.solver.precision != precision:
            self.solver.set_precision(precision)
            self.problem._cache = None

    def _log(self, message):
        if self.verbose:
            print(message, flush=True)

    # Evaluation.

    def _penalty_function(self):
        if self._penalty is None:
            terms = [(p.weight, p.build(self)) for p in self.penalties]
            total = lambda v: sum((w * f(v) for w, f in terms), jnp.zeros(()))
            self._penalty = jax.jit(jax.value_and_grad(total))
        return self._penalty

    def evaluate(self, params=None):
        """Objective, its gradient over the flat free parameters, and penalties."""
        flat = self.geometry.parameters(params)
        value, gradient = self.problem.value(flat), self.problem.gradient(flat)
        penalty, penalty_gradient = self._penalty_function()(jnp.asarray(flat))
        return value, gradient, float(penalty), np.asarray(penalty_gradient)

    def quantities(self, params=None):
        """All named quantities (Kim-Karrila blocks, connection, ...) at params."""
        return self.problem.quantities(self.geometry.parameters(params))

    def gauge_report(self, params=None):
        """(fractions, directions, gauge) from gauge_directions at params."""
        flat = self.geometry.parameters(params)
        rigid = all(item["rotation"] and item["translation"]
                    for item in self.problem.symmetry(flat))
        return gauge_directions(self.geometry, self.solver, flat, rigid=rigid,
                                dilation=self.volume is not False,
                                tolerance=self.gauge_tolerance)

    def check_gradient(self, params=None, step=1e-6, seed=0):
        """(analytic, finite-difference) directional derivatives of the objective."""
        return self.problem.check_gradient(self.geometry.parameters(params), step=step,
                                           seed=seed)

    def radius_directions(self):
        """The unit directions where radius_floor is imposed, shape (n, 3)."""
        grid = self.radius_grid
        if grid is None:
            grid = np.concatenate([np.asarray(self.solver.targets, dtype=float),
                                   _fibonacci(600)])
        elif isinstance(grid, str):
            if grid != "quadrature":
                raise ValueError('radius_grid is None, an integer, "quadrature" or an '
                                 '(n, 3) array of directions.')
            grid = np.asarray(self.solver.targets, dtype=float)
        elif np.ndim(grid) == 0:
            grid = _fibonacci(int(grid))
        grid = np.asarray(grid, dtype=float).reshape(-1, 3)
        return grid / np.linalg.norm(grid, axis=1)[:, None]

    def radius_constraint(self, params=None):
        """The radius floor as (matrix, offset, linear), or None without star-shaped parts.

        The constraint is matrix @ p + offset >= 0 on the flat free
        parameters: one row per part and direction, each r(direction) -
        radius_floor * radius. linear is False when the parts' parameters
        depend nonlinearly on the free ones (through links); the
        constraint is then still imposed, but trial points are no longer
        guaranteed to satisfy it.
        """
        geometry = self.geometry
        if self.radius_floor is None:
            return None
        directions = self.radius_directions()
        floor = float(self.radius_floor)

        def margins(v):
            parts = geometry.radial_margins(geometry.unflatten(v), directions, floor)
            return jnp.concatenate([jnp.ravel(m) for _, m in parts]) if parts else None

        p0 = jnp.asarray(geometry.parameters(params), dtype=float)
        if margins(p0) is None:
            return None
        values = np.asarray(margins(p0))
        matrix = np.asarray(jax.jacfwd(margins)(p0)).reshape(len(values), -1)
        offset = values - matrix @ np.asarray(p0)
        probe = np.asarray(p0) + 0.1 * np.random.default_rng(0).standard_normal(len(p0))
        linear = np.allclose(np.asarray(margins(jnp.asarray(probe))), matrix @ probe + offset,
                             rtol=1e-9, atol=1e-9 * max(np.abs(values).max(), 1.0))
        return matrix, offset, linear, margins

    # Optimization.

    def metric_scale(self):
        """Per-parameter scale D in free_names order: parameters = D * optimizer variables.

        All ones with metric=None. With metric="sobolev" (the default), the
        entry of harmonic coefficient (l, m) is (1 + l(l+1))**(-metric_s / 2)
        and every other parameter keeps 1, so shapes without harmonic
        coefficients are optimized exactly as with metric=None.
        """
        geometry = self.geometry
        names = geometry.free_names
        scale = np.ones(len(names))
        if self.metric is None:
            return scale
        parts = geometry.parts if getattr(geometry, "is_composite", False) else {None: geometry}
        for k, name in enumerate(names):
            # "coefficients[i]" on a single shape, "<part>.coefficients[i]" in a composite.
            head, sep, tail = name.rpartition("coefficients[")
            if not sep or (head and not head.endswith(".")):
                continue
            part = parts.get(head[:-1] if head else None)
            modes = getattr(part, "shape_modes", None)
            if modes is None:
                continue
            ell = modes[int(tail.rstrip("]"))][0]
            scale[k] = (1.0 + ell * (ell + 1)) ** (-self.metric_s / 2)
        return scale   # all ones when there are no free harmonic coefficients

    def run(self, params=None, *, maxiter=100, method="SLSQP", tol=None, options=None,
            callback=None):
        """Optimize from params (default: the geometry's defaults)."""
        geometry = self.geometry
        p0 = np.asarray(geometry.parameters(params), dtype=float)
        if hasattr(geometry, "check"):
            # Catch self-intersecting or overlapping shapes before any solve.
            geometry.check(geometry.unflatten(jnp.asarray(p0)), raise_error=True)
        self.params0 = p0
        self._penalty = None
        # Set-up (scale, gauge, symmetry) and the final report are in float64.
        self._use_precision("float64")
        precision = self.precision
        if precision != "float64" and not self.solver.supports_float32:
            self._log(f"  precision={precision!r} needs the JAX backend; running in float64")
            precision = "float64"
        names = geometry.free_names
        log = self._log
        log(f"StokesOptimizer: {'maximize' if self.maximize else 'minimize'} "
            f"{getattr(self.objective, '__name__', 'objective')} over {len(names)} parameters "
            f"of {geometry.name} at response_L {self.response_L} ({method})")
        started = time.perf_counter()
        initial = self.problem.value(p0)
        first = time.perf_counter() - started
        log(f"  first solve and gradient took {first:.1f} s, including JAX compilation; "
            f"each iteration needs one or two solves")
        penalty = self._penalty_function()
        # SLSQP and L-BFGS-B use absolute tolerances, so scale to order one.
        scale = max(abs(initial), float(penalty(jnp.asarray(p0))[0]), 1e-300)
        sign = (-1.0 if self.maximize else 1.0) / scale
        penalty_sign = 1.0 / scale

        conditions = geometry.conditions(geometry.unflatten(jnp.asarray(p0))) \
            if hasattr(geometry, "conditions") else []
        margins = jax.jit(lambda v: jnp.stack(
            [jnp.asarray(m, dtype=float) for _, m in
             geometry.conditions(geometry.unflatten(v))])) if conditions else None
        # SLSQP may try points that break the validity constraints (its line
        # search is not feasible) or whose surface touches itself, where the
        # Galerkin matrix is not positive definite. Such points get a value
        # worse than any seen, so the line search backs off instead of the
        # run stopping in the Cholesky factorization.
        rejected = {"count": 0, "worst": None, "last": None, "x": None}

        def solvable(p):
            if margins is not None and not np.all(np.asarray(margins(jnp.asarray(p))) > 0):
                return False
            try:
                self.problem.value(p)
            except np.linalg.LinAlgError:
                return False
            return True

        def fun(p):
            if not solvable(p):
                rejected["count"] += 1
                worst, gradient = rejected["worst"], rejected["last"][1]
                return worst + 1.0 + abs(worst), gradient
            value, gradient = self.problem.value(p), self.problem.gradient(p)
            extra, extra_gradient = penalty(jnp.asarray(p))
            out = (sign * value + penalty_sign * float(extra),
                   sign * gradient + penalty_sign * np.asarray(extra_gradient))
            rejected["worst"] = out[0] if rejected["worst"] is None \
                else max(rejected["worst"], out[0])
            rejected["last"], rejected["x"] = out, np.array(p, dtype=float)
            return out

        def constraint(i, gradient=False):
            # At a rejected point, repeat the last solvable value; fun's
            # value already makes the line search back off.
            last = {}

            def evaluate(p):
                if solvable(p):
                    last["value"] = self.problem.value(p, i)
                    last["gradient"] = self.problem.gradient(p, i)
                return last["gradient"] if gradient else last["value"]

            return evaluate

        scipy_constraints = []
        for i, (_, kind) in enumerate(self.constraints, start=1):
            scipy_constraints.append({"type": kind, "fun": constraint(i),
                                      "jac": constraint(i, gradient=True)})
        fun(p0)
        for item in scipy_constraints:
            item["fun"](p0), item["jac"](p0)
        symmetry = self.problem.symmetry(p0)[0]
        invariant = bool(symmetry["rotation"] and symmetry["translation"])
        log(f"  objective is {'' if invariant else 'not '}invariant under rigid motions"
            + (" (mirror " + symmetry["mirror"] + ")" if invariant else
               ", so the body's orientation and position are optimized too"))
        if invariant and hasattr(geometry, "symmetry") \
                and not getattr(geometry, "is_composite", False):
            # Symmetric criticality: at a shape fixed by a group the gradient of
            # an invariant objective is fixed too, so the run cannot leave
            # the group's shapes.
            found = geometry.symmetry(p0)
            if found.symmetric:
                log(f"  starting shape has symmetry: {found}")
                log("    the gradient of an invariant objective keeps it, so the run "
                    "stays in this symmetry class; perturb the start to search beyond it")
        origin = {"reaction": "center of reaction", "centroid": "volume centroid",
                  "solver": "solver origin"}.get(self.origin, "given origin") \
            if isinstance(self.origin, str) else "given origin"
        log(f"  tensors about the {origin}; " + ("volume free" if self.problem.volume is False else
                            f"volume fixed at {self.problem.volume:.6g} by rescaling"))
        gauge = np.zeros((0, len(p0)))
        if self.gauge == "auto":
            gauge = self.gauge_report(p0)[2]
            if len(gauge):
                rows = np.linalg.qr(gauge.T)[0].T
                scipy_constraints.append({"type": "eq", "fun": lambda p: rows @ (p - p0),
                                          "jac": lambda p: rows})
            kinds = "rigid motion, dilation or relabeling" if invariant else \
                "dilation or relabeling"
            log(f"  {len(gauge)} gauge direction(s) frozen ({kinds} only)" if len(gauge)
                else "  no gauge directions found")
            for row in gauge:
                top = np.argsort(-np.abs(row))[:3]
                log("    " + ", ".join(f"{row[k]:+.2f} {names[k]}" for k in top))
        if conditions:
            # Keep every shape possible: each validity margin stays positive.
            margin_jacobian = jax.jit(jax.jacfwd(lambda v: jnp.stack(
                [jnp.asarray(m, dtype=float) for _, m in
                 geometry.conditions(geometry.unflatten(v))])))
            scipy_constraints.append({
                "type": "ineq", "fun": lambda p: np.asarray(margins(jnp.asarray(p))) - 1e-4,
                "jac": lambda p: np.asarray(margin_jacobian(jnp.asarray(p)))})
            log(f"  {len(conditions)} shape validity condition(s) kept as constraints")
        radius = self.radius_constraint(p0)
        if radius is not None:
            matrix, offset, linear, radial = radius
            if linear:
                scipy_constraints.append({"type": "ineq", "fun": lambda p: matrix @ p + offset,
                                          "jac": lambda p: matrix})
            else:
                radial_jacobian = jax.jit(jax.jacfwd(radial))
                radial = jax.jit(radial)
                scipy_constraints.append({
                    "type": "ineq", "fun": lambda p: np.asarray(radial(jnp.asarray(p))),
                    "jac": lambda p: np.asarray(radial_jacobian(jnp.asarray(p)))})
            log(f"  r(theta, phi) >= {self.radius_floor:g} * radius kept on "
                f"{len(self.radius_directions())} directions as a "
                + ("linear constraint, so trial shapes stay star-shaped" if linear else
                   "constraint (nonlinear in the free parameters through links)"))
            start = float(np.min(matrix @ p0 + offset))
            if start < 0:
                log(f"  warning: the start is below the radius floor (margin {start:.3g}); "
                    f"trial shapes stay valid only once the floor is met")
        bounds = None
        if self.bounds:
            unknown = set(self.bounds) - set(names)
            if unknown:
                raise KeyError(f"Unknown bounds {sorted(unknown)}. Free parameters: {names}.")
            bounds = [self.bounds.get(name, (None, None)) for name in names]
        history = [initial]
        log(f"  iter {0:4d}  objective {initial:+.6e}")
        last = [p0.copy()]

        def record(p, *args):
            # SLSQP calls back with each new trial point, before its line
            # search has accepted it; skip the ones that cannot be solved.
            p = np.asarray(getattr(p, "x", p))
            if not solvable(p):
                log(f"  trial point {np.linalg.norm(p - last[0]):.2e} away is impossible "
                    f"or unsolvable; backing off")
                return
            history.append(self.problem.value(p))
            log(f"  iter {len(history) - 1:4d}  objective {history[-1]:+.6e}  "
                f"[{self.solver.precision[-2:]}]  "
                f"step {np.linalg.norm(p - last[0]):.2e}  "
                f"{time.perf_counter() - started:7.1f} s")
            last[0] = p.copy()
            if callback is not None:
                callback(geometry.unflatten(jnp.asarray(p)))

        steps = self.metric_scale()
        if np.any(steps != 1):
            log(f"  {self.metric} metric of order {self.metric_s:g} on "
                f"{int(np.sum(steps != 1))} harmonic coefficient(s): steps on high-l modes "
                f"are scaled by down to {steps.min():.3g} (metric=None turns it off)")
        def stage(kind, start, budget, stage_tol):
            # One SciPy run in one precision; returns (result, final solvable point).
            self._use_precision(kind)
            outcome = minimize(**_scaled(fun, start, bounds, scipy_constraints, record, steps),
                               jac=True, method=method, tol=stage_tol,
                               options={**(options or {}), "maxiter": budget})
            outcome.x = steps * np.asarray(outcome.x)
            point = np.asarray(outcome.x)
            if not solvable(point):
                # Stopped (for example at maxiter) on a rejected trial point.
                point = rejected["x"]
            stages.append({"precision": kind, "iterations": int(getattr(outcome, "nit", 0)),
                           "message": str(outcome.message), "success": bool(outcome.success)})
            return outcome, np.array(point, dtype=float)

        stages = []
        flat, used = p0, 0
        if precision == "float64":
            result, flat = stage("float64", p0, maxiter, tol)
        else:
            search_tol = self.search_tol if tol is None else max(tol, self.search_tol)
            for round_ in range(1, self.max_rounds + 1):
                log(f"  search {round_} in float32 (tol {search_tol:g})")
                result, flat = stage("float32", flat, max(1, maxiter - used), search_tol)
                used += stages[-1]["iterations"]
                if precision == "float32" or used >= maxiter:
                    break
                budget = max(1, min(self.verify_iterations, maxiter - used))
                log(f"  check in float64 from the float32 point ({result.message})")
                searched = flat
                result, flat = stage("float64", flat, budget, tol)
                used += stages[-1]["iterations"]
                moved = np.linalg.norm(flat - searched)
                if stages[-1]["iterations"] < budget:
                    log(f"  float64 check ended after {stages[-1]['iterations']} iteration(s), "
                        f"{moved:.2e} from the float32 point: {result.message}")
                    break
                log(f"  float64 still moving after {budget} iterations "
                    f"({moved:.2e} from the float32 point)"
                    + ("; back to float32" if round_ < self.max_rounds and used < maxiter
                       else ""))
                if used >= maxiter:
                    break
        self._use_precision("float64")
        value, _, extra, _ = self.evaluate(flat)
        finer = StokesOptimizer(geometry, self.objective, constraints=self.constraints,
                                volume=self.problem.volume, origin=self.origin, gauge=None,
                                response_L=self.response_L + 2,
                                solver_options=self.solver_options)
        finer.verbose = False
        finer_value = finer.problem.value(flat)
        if rejected["count"]:
            log(f"  {rejected['count']} trial point(s) rejected as impossible or unsolvable "
                f"shapes; the line search backed off from them")
        log(f"  done in {time.perf_counter() - started:.1f} s: {result.message}. Objective "
            f"{value:.6g}; changes by {abs(finer_value - value) / max(abs(value), 1e-300):.1e} "
            f"at response_L {self.response_L + 2}")
        return OptimizationResult(
            geometry=geometry, params=geometry.unflatten(jnp.asarray(flat)), flat=flat,
            start=geometry.unflatten(jnp.asarray(p0)), objective=value, penalty=extra, history=history, success=bool(result.success),
            message=str(result.message),
            iterations=sum(item["iterations"] for item in stages),
            precision=precision, stages=stages,
            solves=self.problem.solves, scipy_result=result, gauge=gauge, names=names,
            symmetry=self.problem.symmetry(flat), response_L=self.response_L,
            resolution_change=abs(finer_value - value) / max(abs(value), 1e-300),
            quantities=self.problem.quantities(flat), scale=self.problem.scale(flat),
            constraints=[self.problem.value(flat, i)
                         for i in range(1, len(self.constraints) + 1)])


def _scaled(fun, x0, bounds, constraints, callback, scale):
    """minimize() arguments in the variables y = x / scale.

    fun returns (value, gradient) at x; values are unchanged and every
    gradient or Jacobian picks up the chain-rule factor scale. With all
    scales 1 the arguments are passed through untouched.
    """
    if np.all(scale == 1):
        return {"fun": fun, "x0": x0, "bounds": bounds, "constraints": constraints or (),
                "callback": callback}

    def scaled_fun(y):
        value, gradient = fun(scale * y)
        return value, scale * np.asarray(gradient)

    def scaled_constraint(item):
        out = {"type": item["type"], "fun": lambda y: item["fun"](scale * y)}
        if "jac" in item:
            out["jac"] = lambda y: np.asarray(item["jac"](scale * y)) * scale
        return out

    if bounds is not None:
        # scale > 0, so the order of each pair is kept.
        bounds = [(None if lo is None else lo / s, None if hi is None else hi / s)
                  for (lo, hi), s in zip(bounds, scale)]
    return {"fun": scaled_fun, "x0": np.asarray(x0) / scale, "bounds": bounds,
            "constraints": [scaled_constraint(c) for c in constraints] or (),
            "callback": lambda y, *rest: callback(scale * np.asarray(getattr(y, "x", y)))}


__all__ = ["StokesOptimizer", "OptimizationResult"]
