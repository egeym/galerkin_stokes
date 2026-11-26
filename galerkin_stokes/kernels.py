"""Numba kernels for the Stokeslet assembly and separable shape derivative.

njit is None when Numba is not installed; the solver then uses NumPy.
"""

import numpy as np

try:
    from numba import njit, prange
except ImportError:
    njit = None


if njit is not None:
    @njit(parallel=True, cache=True)
    def _inner_stokeslet(displacements, basis, weights):
        targets, sources, modes = basis.shape
        inner = np.zeros((targets, 3, modes, 3))
        coincident = np.zeros(targets, dtype=np.bool_)
        for target in prange(targets):
            for source in range(sources):
                x, y, z = displacements[target, source]
                distance = np.sqrt(x*x + y*y + z*z)
                if distance == 0:
                    coincident[target] = True
                    continue
                x, y, z = x / distance, y / distance, z / distance
                weight = weights[source] / distance
                xx, yy, zz = weight*(1+x*x), weight*(1+y*y), weight*(1+z*z)
                xy, xz, yz = weight*x*y, weight*x*z, weight*y*z
                for mode in range(modes):
                    value = basis[target, source, mode]
                    inner[target, 0, mode, 0] += xx * value
                    inner[target, 0, mode, 1] += xy * value
                    inner[target, 0, mode, 2] += xz * value
                    inner[target, 1, mode, 1] += yy * value
                    inner[target, 1, mode, 2] += yz * value
                    inner[target, 2, mode, 2] += zz * value
            for mode in range(modes):
                inner[target, 1, mode, 0] = inner[target, 0, mode, 1]
                inner[target, 2, mode, 0] = inner[target, 0, mode, 2]
                inner[target, 2, mode, 1] = inner[target, 1, mode, 2]
        return inner, coincident

    @njit(cache=True)
    def _contract_pair_motions(unit, target, source, target_direction,
                               source_directions, weights):
        # Evaluate the same derivative for the two motions, sharing the
        # contractions independent of displacement direction.
        count = target.shape[1]
        target_sum = np.zeros((count, count))
        source_terms = np.empty((len(unit), count, count))
        target_motion = target_direction @ target
        target_pair = np.empty(count)
        source_pair = np.empty(count)
        source_target_motion = np.empty(count)
        target_source_motion = np.empty(count)
        source_motion = np.empty(count)
        for s in range(len(unit)):
            u = unit[s]
            direction = source_directions[s]
            target_length = 0.0
            source_length = 0.0
            for k in range(3):
                target_length += u[k] * target_direction[k]
                source_length += u[k] * direction[k]
            for j in range(count):
                target_pair[j] = 0
                source_pair[j] = 0
                source_target_motion[j] = 0
                target_source_motion[j] = 0
                source_motion[j] = 0
                for k in range(3):
                    target_pair[j] += u[k] * target[k, j]
                    source_pair[j] += u[k] * source[s, k, j]
                    source_target_motion[j] += target_direction[k] * source[s, k, j]
                    target_source_motion[j] += direction[k] * target[k, j]
                    source_motion[j] += direction[k] * source[s, k, j]
            for i in range(count):
                for j in range(count):
                    common = (target[0, i]*source[s, 0, j]
                              + target[1, i]*source[s, 1, j]
                              + target[2, i]*source[s, 2, j]
                              + 3*target_pair[i]*source_pair[j])
                    target_sum[i, j] += weights[s] * (
                        target_motion[i]*source_pair[j]
                        + target_pair[i]*source_target_motion[j]
                        - target_length*common
                    )
                    source_terms[s, i, j] = weights[s] * (
                        target_source_motion[i]*source_pair[j]
                        + target_pair[i]*source_motion[j]
                        - source_length*common
                    )
        return target_sum, source_terms


    @njit(parallel=True, cache=True)
    def _contract_motion_batch(unit, target, source, target_directions,
                               source_directions, weights):
        n_targets, n_sources, _ = unit.shape
        count = target.shape[2]
        target_sums = np.empty((n_targets, count, count))
        source_terms = np.empty((n_targets, n_sources, count, count))
        for i in prange(n_targets):
            target_sum, source_term = _contract_pair_motions(
                unit[i], target[i], source[i], target_directions[i],
                source_directions[i], weights[i]
            )
            target_sums[i] = target_sum
            source_terms[i] = source_term
        return target_sums, source_terms

else:
    _inner_stokeslet = _contract_motion_batch = None
