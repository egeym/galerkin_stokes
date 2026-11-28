"""The installed package: version, public API, subpackages and old module paths."""
import importlib
import subprocess
import sys

import pytest

import galerkin_stokes

OLD = {"shapes": "geometry.shapes", "assembly": "geometry.assembly",
       "optimizer": "optimization.optimizer", "invariants": "optimization.invariants",
       "visualize": "viz.physics", "bodyview": "viz.bodyview", "problem": "solver.problem",
       "optimize": "solver.problem", "memory": "core.memory", "harmonics": "core.harmonics"}


def test_version():
    assert galerkin_stokes.__version__.count(".") == 2


def test_public_names_resolve():
    for name in galerkin_stokes.__all__:
        assert getattr(galerkin_stokes, name) is not None, name


@pytest.mark.parametrize("old, new", sorted(OLD.items()))
def test_old_module_paths_are_aliases(old, new):
    assert importlib.import_module(f"galerkin_stokes.{old}") is \
        importlib.import_module(f"galerkin_stokes.{new}")


def test_old_imports_keep_working():
    from galerkin_stokes.optimize import optimize_shape  # noqa: F401
    from galerkin_stokes.shapes import Rod
    from galerkin_stokes.solver import StokesObject

    assert Rod is galerkin_stokes.Rod and StokesObject is galerkin_stokes.StokesObject


def test_core_imports_without_jax():
    code = ("import sys, galerkin_stokes; "
            "assert 'jax' not in sys.modules and 'matplotlib' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_typed_marker_ships():
    from importlib.resources import files

    assert files("galerkin_stokes").joinpath("py.typed").is_file()
