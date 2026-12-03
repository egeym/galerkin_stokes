"""Pictures (matplotlib; pyvista and ipywidgets optional).

    bodyview     show, compare, sweep: annotated, solve-free views of a body
    interactive  interact: notebook sliders; rotate/pan/zoom hints
    physics      StokesFlow, tractions, flow fields, resistance and G/H plots
"""

from typing import TYPE_CHECKING

from galerkin_stokes._lazy import lazy

if TYPE_CHECKING:   # static imports so editors see the names and their docstrings
    from galerkin_stokes.viz import bodyview, interactive, physics
    from galerkin_stokes.viz.bodyview import compare, show, sweep
    from galerkin_stokes.viz.interactive import interact
    from galerkin_stokes.viz.physics import (StokesFlow, irreducible_parts, plot_glyph,
                                             plot_principal_axes, plot_resistance,
                                             plot_third_rank)

__getattr__, __dir__, __all__ = lazy(__name__, {
    "bodyview": ("compare", "show", "sweep"),
    "interactive": ("interact",),
    "physics": ("StokesFlow", "irreducible_parts", "plot_glyph", "plot_principal_axes",
                "plot_resistance", "plot_third_rank"),
}, submodules=("bodyview", "interactive", "physics"))
