"""Notebook controls: rotate, pan and zoom the views, and drag parameters with sliders.

    %matplotlib widget                 # once per notebook (pip install ipympl)
    body.interact()                    # one slider per free parameter
    body.interact(bounds={"gap": (0.6, 3.0)}, check=False)

Every 3D view from show(), compare() and interact() is a matplotlib 3D axes.
With an interactive backend (%matplotlib widget in Jupyter, or a window from
a plain script) you rotate it by dragging, pan with the right button or
shift-drag, and zoom with the scroll wheel. The inline backend draws a static
picture; show() then prints a one-line hint, once per session. For a VTK view
use show(backend="pyvista"); in Jupyter it is interactive when trame is
installed (pip install "pyvista[jupyter]").

interact() keeps the body possible: a slider move that would make an
impossible shape (a helix tube passing through the next turn, a negative
radius) snaps back to the last valid value and names the violated condition.
"""

import re

import numpy as np

_ANGLE = re.compile(r"(angle|tilt|phase|twist|theta|phi|psi|yaw|pitch_angle|roll)", re.I)
_hinted = False


def _in_notebook():
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    return shell is not None and type(shell).__name__ == "ZMQInteractiveShell"


def interactive_backend():
    """True when matplotlib figures can be rotated, panned and zoomed here."""
    import matplotlib

    backend = matplotlib.get_backend().lower()
    if "inline" in backend or backend in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        return False
    return True


def interaction_hint():
    """Print, once per session, how to make static notebook figures interactive."""
    global _hinted
    if _hinted or not _in_notebook() or interactive_backend():
        return
    _hinted = True
    from importlib.util import find_spec

    # Look ipympl up without importing it: importing it switches the backend.
    if find_spec("ipympl") is not None:
        how = "run %matplotlib widget"
    else:
        how = "pip install ipympl, restart the kernel, then run %matplotlib widget"
    print(f"Static figure. To rotate, pan and zoom, {how}; "
          'or use show(backend="pyvista").')


def default_range(name, value):
    """A slider range for one parameter when no bounds are given."""
    if _ANGLE.search(name.split(".")[-1]):
        return -np.pi, np.pi
    span = max(abs(value), 0.5)
    low = value - span
    if value > 0:
        low = max(low, 0.1 * value)      # a positive size stays positive
    return low, value + span


class Interactive:
    """Sliders for the free parameters of a shape, redrawing show() on each change.

    widget      the ipywidgets box; a notebook displays it as the cell result.
    sliders     {free name: FloatSlider}.
    values      the current valid flat parameter vector.
    set(name, value)  move one parameter as a slider would; returns True if
                the new body is possible, False if it was refused and kept.
    """

    def __init__(self, shape, params=None, *, bounds=None, steps=100, **show_options):
        try:
            import ipywidgets as widgets
        except ImportError:
            raise ImportError("interact() needs ipywidgets: pip install ipywidgets "
                              "(and ipympl for rotating the view).") from None
        self.shape = shape
        self.show_options = show_options
        self.names = list(shape.free_names)
        self.values = np.asarray(shape.parameters(shape.validate(params)), dtype=float)
        bounds = dict(bounds or {})
        unknown = set(bounds) - set(self.names)
        if unknown:
            raise KeyError(f"Unknown bounds {sorted(unknown)}. Free parameters: {self.names}.")
        self.sliders = {}
        for name, value in zip(self.names, self.values):
            low, high = bounds.get(name, default_range(name, value))
            low, high = float(min(low, value)), float(max(high, value))
            slider = widgets.FloatSlider(
                value=float(value), min=low, max=high, step=(high - low) / steps,
                description=name, continuous_update=False, readout_format=".3g",
                style={"description_width": "initial"},
                layout=widgets.Layout(width="420px"))
            slider.observe(self._on_change, names="value")
            self.sliders[name] = slider
        self.status = widgets.HTML()
        self.output = widgets.Output()
        self._figure = None
        self._view = None
        self._busy = False
        self.widget = widgets.HBox([
            widgets.VBox(list(self.sliders.values()) + [self.status]), self.output])
        self._draw()

    # -- parameter changes
    def set(self, name, value):
        """Move one free parameter; refuse (and keep the body) if it is impossible."""
        index = self.names.index(name)
        trial = self.values.copy()
        trial[index] = float(value)
        try:
            self.shape.validate(trial)
        except ValueError as error:
            self.status.value = f'<span style="color:#C44E52">refused: {error}</span>'
            self._snap(name, self.values[index])
            return False
        self.values = trial
        self.status.value = ""
        self._snap(name, value)
        self._draw()
        return True

    def _snap(self, name, value):
        slider = self.sliders[name]
        if slider.value != value:
            self._busy = True
            try:
                slider.value = float(value)
            finally:
                self._busy = False

    def _on_change(self, change):
        if self._busy:
            return
        name = change["owner"].description
        self.set(name, change["new"])

    # -- drawing
    def _draw(self):
        import matplotlib.pyplot as plt

        from galerkin_stokes.viz.bodyview import show

        options = dict(self.show_options)
        if interactive_backend():
            # Redraw in the same figure and keep the user's view angle.
            if self._figure is None:
                with self.output:
                    self._figure = plt.figure(figsize=(8.5, 6.5))
                    plt.show()
            else:
                old = self._figure.axes[-1] if self._figure.axes else None
                if old is not None and hasattr(old, "elev"):
                    self._view = (old.elev, old.azim)
                self._figure.clear()
            ax = self._figure.add_axes([0.25, 0.05, 0.72, 0.88], projection="3d")
            show(self.shape, self.values, ax=ax, side_text=True, **options)
            if self._view:
                ax.view_init(*self._view)
            self._figure.canvas.draw_idle()
            return
        from IPython.display import display

        with self.output:
            self.output.clear_output(wait=True)
            figure = plt.figure(figsize=(8.5, 6.5))
            ax = figure.add_axes([0.25, 0.05, 0.72, 0.88], projection="3d")
            show(self.shape, self.values, ax=ax, side_text=True, **options)
            display(figure)
            plt.close(figure)

    def _ipython_display_(self):
        from IPython.display import display

        display(self.widget)


def interact(shape, params=None, *, bounds=None, steps=100, **show_options):
    """Sliders for each free parameter of shape that redraw show() as they move.

    bounds        {free name: (low, high)}, the same form StokesOptimizer
                  takes. Without bounds a positive size runs from a tenth of
                  its value to twice it (at least ±0.5 around it), and an
                  angle (a name with angle, tilt, phase, ...) over ±π.
    steps         slider steps across each range.
    show_options  passed to show(), for example check=False for speed.

    A move that makes the body impossible is refused: the slider snaps back
    and the violated condition is shown under the sliders. Use %matplotlib
    widget for a view you can rotate between moves.
    """
    return Interactive(shape, params, bounds=bounds, steps=steps, **show_options)
