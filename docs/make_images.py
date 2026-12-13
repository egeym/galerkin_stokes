"""Regenerate the README images in docs/images/.

    python docs/make_images.py

Every image comes from the README's own examples.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from galerkin_stokes.geometry import Composite, Param, Rod, Surface, ring  # noqa: E402
from galerkin_stokes.solver import StokesObject  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images")


def save(drawing, name, size=None):
    figure = getattr(drawing, "figure", drawing)
    if size:
        figure.set_size_inches(*size)
    figure.savefig(os.path.join(OUT, name), dpi=110, bbox_inches="tight")
    plt.close(figure)
    print("wrote", name)


def main():
    os.makedirs(OUT, exist_ok=True)

    peanut = Surface(lambda d, p: d * (1 + p.bulge * d[:, 2:3] ** 2),
                     {"bulge": 0.8}, degree=4)
    save(peanut.sweep("bulge", [0.2, 0.5, 0.8, 1.2]), "peanut_sweep.png")

    two_rods = Composite({
        "rod1": Rod(3.0, 0.3),
        "rod2": Rod(2.0, 0.3).rotated("x", Param("angle", 0.6))
                             .moved(Param("separation", [0.8, 0.0, 2.5])),
    }).fix("rod1.radius", "rod2.radius")
    save(two_rods.show(), "two_rods.png", size=(7, 5.5))

    wheel = ring(Rod(1.0, 0.2), 6, radius=Param("r", 1.5))
    save(wheel.sweep("r", [1.0, 1.5, 2.0]), "wheel_sweep.png")

    solver = StokesObject(geometry=two_rods, response_L=4)
    save(solver.plot_traction("Uz"), "traction.png", size=(6, 5))
    save(solver.plot_flow("Ox", plane="yz"), "flow.png", size=(6, 5))
    save(solver.plot_resistance(), "resistance.png", size=(6, 5.5))


if __name__ == "__main__":
    main()
