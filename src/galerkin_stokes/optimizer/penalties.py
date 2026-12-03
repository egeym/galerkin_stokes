"""Penalties added to a StokesOptimizer objective.

    from galerkin_stokes.optimizer import StokesOptimizer, penalties

    opt = StokesOptimizer(shape, f, penalties=[penalties.MinGap(0.3),
                                               penalties.Sobolev(1e-3, s=2)])

On the embedded surface:
    MaxExtension      squared hinge on points farther than r_max from the mean point
    MinGap            squared hinge on node distances between different parts
On the parameters:
    Sobolev           [ell (ell + 1)]**s weighted harmonic coefficients (was Roughness)
    Proximal          |p - reference|**2
    ParameterPenalty  any JAX function of the named Params

Write your own by subclassing Penalty: set weight and return a JAX
function of the flat parameter vector from build(optimizer).

Importing this module imports JAX and enables 64-bit floats.
"""

import jax
import jax.numpy as jnp
import numpy as np

from galerkin_stokes.solver.problem import _surface_maps

jax.config.update("jax_enable_x64", True)


class Penalty:
    """weight * value(p), with value a JAX function of the flat parameters."""

    weight = 1.0

    def build(self, optimizer):
        """Return a JAX function of the flat parameter vector."""
        raise NotImplementedError

    def __repr__(self):
        return f"{type(self).__name__}(weight={self.weight:g})"


class MaxExtension(Penalty):
    """Squared hinge on surface points farther than r_max from their mean point.

    Example: StokesOptimizer(shape, f, penalties=[MaxExtension(2.0, weight=10)])
    """

    def __init__(self, r_max, weight=10.0):
        self.r_max, self.weight = float(r_max), float(weight)

    def build(self, optimizer):
        maps, nodes, weights = _nodes(optimizer)

        def value(p):
            points = jnp.concatenate([fn(nodes, p) for fn in maps])
            center = jnp.mean(points, axis=0)
            excess = jnp.maximum(jnp.linalg.norm(points - center, axis=1) - self.r_max, 0)
            return jnp.sum(jnp.tile(weights, len(maps)) * excess**2)

        return value


class MinGap(Penalty):
    """Squared hinge on node distances between different parts below gap.

    Example: StokesOptimizer(two_rods, f, penalties=[MinGap(0.4, weight=100)])
    """

    def __init__(self, gap, weight=10.0):
        self.gap, self.weight = float(gap), float(weight)

    def build(self, optimizer):
        maps, nodes, weights = _nodes(optimizer)
        if len(maps) < 2:
            raise ValueError("MinGap needs a Composite with at least two parts.")

        def value(p):
            parts = [fn(nodes, p) for fn in maps]
            total = 0.0
            for i in range(len(parts)):
                for j in range(i + 1, len(parts)):
                    distance = jnp.linalg.norm(parts[i][:, None] - parts[j][None], axis=-1)
                    total = total + jnp.sum(jnp.maximum(self.gap - distance, 0) ** 2)
            return total

        return value


class Sobolev(Penalty):
    """Sum over harmonic coefficients of [ell (ell + 1)]**s c_lm**2.

    The squared H^s Sobolev seminorm of the radial perturbation. Works for
    any shape (or composite part) with a coefficients parameter and
    shape_modes, such as RadialHarmonic. s = 1 is a Dirichlet (area
    excess) proxy and s = 2 a bending proxy. Roughness is the old name.
    """

    def __init__(self, weight=1e-3, s=2):
        self.weight, self.s = float(weight), float(s)

    def build(self, optimizer):
        geometry = optimizer.geometry
        owners = ([(name, part) for name, part in geometry.parts.items()]
                  if getattr(geometry, "is_composite", False) else [(None, geometry)])
        terms = [(name, np.array([(l * (l + 1)) ** self.s for l, _ in part.shape_modes]))
                 for name, part in owners if hasattr(part, "shape_modes")]
        if not terms:
            raise ValueError("Sobolev needs a shape with harmonic coefficients.")

        def value(p):
            full = geometry.unflatten(p)
            return sum(jnp.sum(scale * (full[name] if name else full).coefficients ** 2)
                       for name, scale in terms)

        return value


Roughness = Sobolev   # the name before the optimizer subpackage


class Proximal(Penalty):
    """|p - reference|**2 on the flat free parameters; reference defaults to the start."""

    def __init__(self, weight=1.0, reference=None):
        self.weight, self.reference = float(weight), reference

    def build(self, optimizer):
        reference = jnp.asarray(optimizer.geometry.parameters(
            self.reference if self.reference is not None else optimizer.params0))
        return lambda p: jnp.sum((p - reference) ** 2)


class ParameterPenalty(Penalty):
    """weight * fn(params), with fn a JAX function of the named Params."""

    def __init__(self, fn, weight=1.0):
        self.fn, self.weight = fn, float(weight)

    def build(self, optimizer):
        return lambda p: self.fn(optimizer.geometry.unflatten(p))


def _nodes(optimizer):
    solver = optimizer.solver
    return _surface_maps(optimizer.geometry), jnp.asarray(solver.targets), \
        jnp.asarray(solver.weights)


__all__ = ["Penalty", "MaxExtension", "MinGap", "Sobolev", "Roughness", "Proximal",
           "ParameterPenalty"]
