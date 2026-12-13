"""Real spherical harmonics and sphere quadrature."""

import numpy as np
from numpy.polynomial.legendre import leggauss


def harmonics(points, modes, *, xp=np):
    """Real orthonormal spherical harmonics at unit directions, one column per mode.

    Column (ell, m) is Y_ell0 for m = 0, sqrt(2) Re Y_ellm for m > 0, and
    sqrt(2) Im Y_ell|m| for m < 0, with SciPy's sph_harm_y conventions
    (Condon-Shortley phase included). Pass xp=jax.numpy to evaluate the
    same recurrence on JAX arrays, for example inside a Surface map.
    """
    if xp is np:
        points = np.asarray(points, dtype=float)
    if not modes:
        return xp.zeros((points.shape[0], 0))
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    degree = max(ell for ell, _ in modes)
    columns = {}
    for index, (ell, m) in enumerate(modes):
        columns.setdefault(abs(m), []).append((index, ell, m))
    values = [None] * len(modes)

    # (x + iy)^m = sin^m(polar) e^{i m azimuth} in Cartesian form avoids
    # trigonometric calls and is regular at the poles.
    cosine, sine = xp.ones_like(x), xp.zeros_like(x)
    # Normalized associated Legendre function of order m divided by
    # sin^m(polar), starting from the sectoral value at degree m.
    sectoral = xp.full_like(x, np.sqrt(1 / (4 * np.pi)))
    for m in range(max(columns) + 1):
        if m > 0:
            cosine, sine = x * cosine - y * sine, x * sine + y * cosine
            sectoral = -np.sqrt((2 * m + 1) / (2 * m)) * sectoral
        if m not in columns:
            continue
        # Three-term recurrence in degree at fixed order.
        legendre = {m: sectoral}
        if m < degree:
            legendre[m + 1] = np.sqrt(2 * m + 3) * z * sectoral
        for ell in range(m + 2, degree + 1):
            a = np.sqrt((4 * ell * ell - 1) / (ell * ell - m * m))
            b = np.sqrt(((ell - 1) ** 2 - m * m) / (4 * (ell - 1) ** 2 - 1))
            legendre[ell] = a * (z * legendre[ell - 1] - b * legendre[ell - 2])
        for index, ell, order in columns[m]:
            if order == 0:
                values[index] = legendre[ell]
            else:
                trig = cosine if order > 0 else sine
                values[index] = np.sqrt(2) * legendre[ell] * trig
    return xp.stack(values, axis=1)


def product_sphere_rule(order):
    """Integrate in z = cos(polar angle) and periodic azimuth."""
    z, weights = leggauss(order)
    azimuth = np.pi * np.arange(2 * order) / order
    radial = np.sqrt(1 - z**2)[:, None]
    directions = np.stack(
        (radial * np.cos(azimuth), radial * np.sin(azimuth),
         np.broadcast_to(z[:, None], (order, 2 * order))),
        axis=-1,
    ).reshape(-1, 3)
    return directions, np.repeat(weights * np.pi / order, 2 * order)


def coordinate_products(test_modes, input_modes):
    """Return integrals of Y_test * omega_component * Y_input."""
    products = np.zeros((len(test_modes), 3, len(input_modes)))
    for column, (ell, m) in enumerate(input_modes):
        # Expand the real input mode into the normalized complex modes.
        order = abs(m)
        if m == 0:
            terms = [(0, 1)]
        else:
            scale = (1 if m > 0 else -1j) / np.sqrt(2)
            terms = [(order, scale), (-order, (-1)**order * scale.conjugate())]

        coefficients = {}
        upper = (2 * ell + 1) * (2 * ell + 3)
        lower = (2 * ell - 1) * (2 * ell + 1)
        for k, amplitude in terms:
            # The complex recurrences multiply by x+iy, x-iy, and z.
            # Store their Cartesian equivalents only at allowed output orders.
            recurrences = [
                (ell + 1, k + 1, (1, -1j, 0), -(ell+k+1)*(ell+k+2), upper),
                (ell + 1, k - 1, (1, 1j, 0), (ell-k+1)*(ell-k+2), upper),
                (ell + 1, k, (0, 0, 2), (ell+1)**2-k*k, upper),
                (ell - 1, k + 1, (1, -1j, 0), (ell-k)*(ell-k-1), lower),
                (ell - 1, k - 1, (1, 1j, 0), -(ell+k)*(ell+k-1), lower),
                (ell - 1, k, (0, 0, 2), ell*ell-k*k, lower),
            ]
            for degree, output_order, direction, numerator, denominator in recurrences:
                if degree < abs(output_order):
                    continue
                key = (degree, output_order)
                factor = np.sign(numerator) * np.sqrt(abs(numerator) / denominator)
                value = amplitude * factor * np.asarray(direction) / 2
                coefficients[key] = coefficients.get(key, 0) + value

        for row, (degree, test_order) in enumerate(test_modes):
            value = coefficients.get((degree, abs(test_order)))
            if value is None:
                continue
            if test_order == 0:
                products[row, :, column] = value.real
            elif test_order > 0:
                products[row, :, column] = np.sqrt(2) * value.real
            else:
                products[row, :, column] = -np.sqrt(2) * value.imag
    return products
