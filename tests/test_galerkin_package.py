"""The installed package: version, public API and subpackages."""
import importlib
import subprocess
import sys

import pytest

import galerkin_stokes

def test_version():
    assert galerkin_stokes.__version__.count(".") == 2


def test_public_names_resolve():
    for name in galerkin_stokes.__all__:
        assert getattr(galerkin_stokes, name) is not None, name


@pytest.mark.parametrize("name", ["legacy", "shapes", "optimization", "StokesObject",
                                  "Rod"])
def test_only_subpackages_at_top_level(name):
    with pytest.raises((AttributeError, ImportError)):
        getattr(galerkin_stokes, name)
    with pytest.raises(ImportError):
        importlib.import_module(f"galerkin_stokes.{name}")


def test_subpackage_layout():
    gs = galerkin_stokes
    assert sorted(gs.__all__) == ["__version__", "core", "geometry", "optimizer", "solver",
                                  "viz"]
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
