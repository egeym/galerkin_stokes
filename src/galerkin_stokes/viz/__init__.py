"""Pictures (matplotlib; pyvista and ipywidgets optional).

    bodyview     show, compare, sweep: annotated, solve-free views of a body
    interactive  interact: notebook sliders; rotate/pan/zoom hints
    physics      StokesFlow, tractions, flow fields, resistance and G/H plots
"""

from galerkin_stokes._lazy import lazy

__getattr__, __dir__, __all__ = lazy(__name__, {
    "bodyview": ("compare", "show", "sweep"),
    "interactive": ("interact",),
    "physics": ("StokesFlow", "irreducible_parts", "plot_glyph", "plot_principal_axes",
                "plot_resistance", "plot_third_rank"),
})
