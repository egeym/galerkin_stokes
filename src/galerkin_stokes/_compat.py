"""Old module paths, from before the subpackages, kept importable.

    import galerkin_stokes.shapes          # is galerkin_stokes.geometry.shapes
    import galerkin_stokes.optimization    # is galerkin_stokes.optimizer
    from galerkin_stokes.solver import StokesObject   # still works

Each old name is an alias: the same module object, so patches and
isinstance checks behave as before.
"""

import importlib
import importlib.abc
import importlib.util
import sys

MOVED = {
    "affine": "core.affine", "harmonics": "core.harmonics", "kernels": "core.kernels",
    "memory": "core.memory", "jax_geometry": "geometry.jax_geometry",
    "shapes": "geometry.shapes", "assembly": "geometry.assembly", "gauge": "geometry.gauge",
    "multipart": "solver.multipart", "problem": "solver.problem", "optimize": "solver.problem",
    "invariants": "optimizer.objectives",
    # the optimization subpackage, renamed optimizer and split up
    "optimization": "optimizer", "optimization.optimizer": "optimizer",
    "optimization.invariants": "optimizer.objectives",
    "visualize": "viz.physics", "bodyview": "viz.bodyview", "interactive": "viz.interactive",
}
PACKAGE = "galerkin_stokes"


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target):
        self.target = target

    def create_module(self, spec):
        return importlib.import_module(self.target)

    def exec_module(self, module):
        pass


class _AliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        prefix, _, name = fullname.partition(".")
        if prefix != PACKAGE or name not in MOVED:
            return None
        return importlib.util.spec_from_loader(
            fullname, _AliasLoader(f"{PACKAGE}.{MOVED[name]}"))


def install():
    if not any(isinstance(finder, _AliasFinder) for finder in sys.meta_path):
        sys.meta_path.append(_AliasFinder())


def old_module(name):
    """The module an old top-level name refers to, or None."""
    if name not in MOVED or "." in name:
        return None
    return importlib.import_module(f"{PACKAGE}.{name}")
