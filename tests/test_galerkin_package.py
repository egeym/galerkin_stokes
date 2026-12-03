"""The installed package: version, public API, subpackages and old module paths."""
import importlib
import subprocess
import sys

import pytest

import galerkin_stokes

OLD = {"shapes": "geometry.shapes", "assembly": "geometry.assembly",
       "optimization": "optimizer", "optimization.optimizer": "optimizer",
       "invariants": "optimizer.objectives", "optimization.invariants": "optimizer.objectives",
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
    from galerkin_stokes import MinGap, Roughness, StokesOptimizer, trace
    from galerkin_stokes.optimization.optimizer import MinGap as old_gap, gauge_directions  # noqa: F401

    gs = galerkin_stokes
    assert StokesOptimizer is gs.optimizer.StokesOptimizer and MinGap is old_gap
    assert Roughness is gs.optimizer.penalties.Sobolev and trace is gs.optimizer.objectives.trace


def test_subpackage_layout():
    gs = galerkin_stokes
    assert sorted(gs.__all__) == ["__version__", "core", "geometry", "legacy", "optimizer",
                                  "solver", "viz"]
    assert "Rod" not in dir(gs) and "optimizer" in dir(gs)
    assert gs.geometry.Rod is gs.geometry.shapes.Rod
    assert gs.geometry.ring is gs.geometry.assembly.ring
    assert gs.solver.StokesObject is gs.solver.stokes.StokesObject
    assert gs.solver.ResistanceProblem is gs.solver.problem.ResistanceProblem
    assert gs.optimizer.StokesOptimizer is gs.optimizer.core.StokesOptimizer
    assert gs.optimizer.penalties.Sobolev.__name__ == "Sobolev"
    assert gs.optimizer.MinGap is gs.optimizer.penalties.MinGap
    assert gs.optimizer.objectives.trace is gs.optimizer.trace
    assert gs.optimizer.gauge.gauge_directions is gs.optimizer.gauge_directions
    assert gs.viz.show is gs.viz.bodyview.show


def test_subpackages_import_without_jax():
    code = ("import sys, galerkin_stokes as gs; gs.optimizer, gs.viz, gs.geometry.Geometry; "
            "assert 'jax' not in sys.modules and 'matplotlib' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_core_imports_without_jax():
    code = ("import sys, galerkin_stokes; "
            "assert 'jax' not in sys.modules and 'matplotlib' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_typed_marker_ships():
    from importlib.resources import files

    assert files("galerkin_stokes").joinpath("py.typed").is_file()
