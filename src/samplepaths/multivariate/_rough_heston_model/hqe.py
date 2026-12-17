"""Hybrid quadratic-exponential scheme of Gatheral for the rough Heston model."""

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from numpy.lib.stride_tricks import sliding_window_view
from numpy.random import Generator
from scipy.special import log_ndtr

from .kernel import KernelOnGrid

#: Number of realizations from which all of them advance together at each
#: step, instead of one after the other.
_VECTORIZE_FROM_PATHS = 16

#: Number of steps whose effect on all later ones is added at once, which
#: reads the past from memory once per block instead of once per step.
_BLOCK_STEPS = 32

#: Ratio of the variance to the squared mean above which a value is drawn
#: from an exponential distribution with a mass at zero.
_EXPONENTIAL_FROM = 1.5

#: Smallest expected variance, relative to its mean at that time. The
#: approximation of the past could otherwise make it negative.
_SMALLEST_EXPECTED = 1e-6


def _draw_number(mean: float, variance: float, normal: float) -> float:
    """Draw a nonnegative number with a given mean and variance."""
    ratio = variance / (mean * mean)
    if ratio < _EXPONENTIAL_FROM:
        if ratio < 1e-12:
            return mean
        inverse = 2.0 / ratio
        shift = inverse - 1.0 + math.sqrt(inverse * (inverse - 1.0))
        return mean / (1.0 + shift) * (math.sqrt(shift) + normal) ** 2
    mass = (ratio - 1.0) / (ratio + 1.0)
    exponential = -float(log_ndtr(-normal))
    return max(exponential + math.log1p(-mass), 0.0) * mean / (1.0 - mass)


def _draw_array(
    mean: npt.NDArray[np.float64],
    variance: npt.NDArray[np.float64],
    normal: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Draw nonnegative numbers with given means and variances."""
    ratio = variance / (mean * mean)
    inverse = 2.0 / np.clip(ratio, 1e-12, _EXPONENTIAL_FROM)
    shift = inverse - 1.0 + np.sqrt(inverse * (inverse - 1.0))
    values = mean / (1.0 + shift) * (np.sqrt(shift) + normal) ** 2

    certain = ratio < 1e-12
    values[certain] = mean[certain]

    spread = np.flatnonzero(ratio >= _EXPONENTIAL_FROM)
    mass = (ratio[spread] - 1.0) / (ratio[spread] + 1.0)
    exponential = -log_ndtr(-normal[spread])
    values[spread] = np.maximum(exponential + np.log1p(-mass), 0.0) * mean[spread] / (1.0 - mass)
    return values


def _advance(
    grid: KernelOnGrid,
    delta_t: float,
    hurst: float,
    normals: npt.NDArray[np.float64],
    draw: Callable[[Any, Any, Any], Any],
    maximum: Callable[[Any, Any], Any],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Advance one realization, or an array of them, over all steps.

    :param normals: standard normal numbers, two for each step
    :param draw: the function which draws nonnegative numbers
    :param maximum: the function which returns the larger of two numbers
    :returns: the variances and the integrals of the volatility
    """
    n = normals.shape[1]
    integrals = np.empty(normals.shape[1:])
    variances = np.empty((n + 1, *normals.shape[2:]))
    variances[0] = grid.means[0]

    # What the past adds to the mean of each new variance: from the finished
    # blocks of steps in this array, and from the current one at each step.
    pasts = np.zeros_like(integrals)
    # Newest step last, as the integrals are stored.
    weights = grid.later[::-1].copy()
    slope = grid.first / delta_t
    residual = max(grid.first_squared - grid.first * slope, 0.0)
    towards_last = 2.0 * hurst / (1.0 + 2.0 * hurst)

    current = variances[0]
    for step in range(n):
        block = step % _BLOCK_STEPS
        if step > 0 and block == 0:
            # One row of weights per later step, for the block just finished.
            rows = sliding_window_view(weights, _BLOCK_STEPS)[::-1][: n - step]
            pasts[step:] += np.ascontiguousarray(rows) @ integrals[step - _BLOCK_STEPS : step]

        # The mean of the new variance given the past.
        past = pasts[step] + weights[n - 1 - block :] @ integrals[step - block : step]
        expected = maximum(grid.means[step + 1] + past, _SMALLEST_EXPECTED * grid.means[step + 1])
        # The mean of the variance over the step, as the kernel weights it.
        typical = (1.0 - towards_last) * expected + towards_last * current

        # The change of the new variance has a part which follows the
        # integral of the volatility over the step and an independent one.
        half = 0.5 * expected
        following = draw(half, slope * slope * delta_t * typical, normals[0, step])
        current = following + draw(half, residual * typical, normals[1, step])

        integrals[step] = (following - half) / slope
        variances[step + 1] = current
    return variances, integrals


def hqe_scheme(
    rng: Generator, n: int, paths: int, *, grid: KernelOnGrid, hurst: float, delta_t: float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""Generate the variance, and what moves the price with it.

    :param rng: a random number generator
    :param n: the number of steps
    :param paths: the number of realizations
    :param grid: the integrals of the kernel over the steps
    :param hurst: the Hurst parameter in (0, 1/2]
    :param delta_t: the length of the steps
    :returns: the variances, of shape ``(n + 1, paths)``, and the integrals
        of :math:`\sqrt{V_s} dW_s` over each step, of shape ``(n, paths)``
    """
    normals = rng.normal(size=(2, n, paths))
    if paths >= _VECTORIZE_FROM_PATHS:
        return _advance(grid, delta_t, hurst, normals, _draw_array, np.maximum)

    # Few realizations: numbers are faster than short arrays.
    variances = np.empty((n + 1, paths))
    integrals = np.empty((n, paths))
    for path in range(paths):
        variances[:, path], integrals[:, path] = _advance(
            grid, delta_t, hurst, normals[:, :, path], _draw_number, max
        )
    return variances, integrals
