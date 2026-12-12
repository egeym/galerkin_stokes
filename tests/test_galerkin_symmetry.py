"""Automatic symmetry detection and the SymmetryGroup interface."""

import math

import jax.numpy as jnp
import numpy as np
import pytest

from galerkin_stokes.geometry import RadialHarmonic, Rod, Surface
from galerkin_stokes.geometry.symmetry import SymmetryGroup, detect_symmetry


def _radial(select, seed=0):
    shape = RadialHarmonic(shape_L=6)
    params = np.array(shape.parameters(None), dtype=float)
    rng = np.random.default_rng(seed)
    for i, name in enumerate(shape.free_names):
        if name.startswith("coefficients["):
            ell, m = shape.shape_modes[int(name[13:-1])]
            if ell > 0 and select(ell, m):
                params[i] += 0.08 * rng.standard_normal()
    return shape, params


def test_cyclic_and_axisymmetric_radial_shapes():
    shape, params = _radial(lambda ell, m: m % 5 == 0)
    report = shape.symmetry(params)
    assert report.principal.order == 5 and report.chiral
    assert abs(abs(report.principal.axis[2]) - 1) < 1e-9

    shape, params = _radial(lambda ell, m: m == 0)
    assert shape.symmetry(params).principal.order == math.inf

    shape, params = _radial(lambda ell, m: m % 5 == 0 and ell % 2 == 0)
    report = shape.symmetry(params)
    assert report.principal.order == 5 and report.inversion and not report.chiral


def test_generic_shape_has_no_symmetry():
    shape, params = _radial(lambda ell, m: True)
    report = detect_symmetry(shape, params)
    assert not report.symmetric and str(report) == "no symmetry found"


def test_rod_and_off_center_axis():
    report = Rod(length=6.0, radius=0.5).symmetry()
    assert report.principal.order == math.inf and report.inversion

    # A C5 body translated off the origin: the axis keeps its direction and
    # the reported center lies on the shifted axis.
    shift = jnp.array([0.3, -0.2, 0.1])

    def fn(d, p):
        x, y = d[:, 0], d[:, 1]
        star = (x + 1j * y) ** 5
        return d * (1 + p.a * jnp.real(star))[:, None] + shift

    report = Surface(fn, {"a": 0.1}, degree=6).symmetry()
    assert report.principal.order == 5
    assert np.allclose(report.principal.center[:2], [0.3, -0.2], atol=1e-8)


def test_group_interface_is_not_implemented_yet():
    with pytest.raises(TypeError):
        SymmetryGroup()
    shape, params = _radial(lambda ell, m: m % 3 == 0)
    with pytest.raises(NotImplementedError):
        shape.symmetry(params).group()
