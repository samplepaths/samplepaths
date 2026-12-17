r"""Kernel of the rough Heston model.

The variance is :math:`V_t = \xi(t) + \int_0^t k(t - s) \sqrt{V_s} dW_s`,
where :math:`\xi(t)` is its mean. With the fractional kernel of the model and
its reversion, :math:`k(t)` and :math:`\xi(t)` are Mittag-Leffler functions.
Their Laplace transforms are elementary, so the functions are computed by
inverting these on a contour, which is accurate for every Hurst parameter up
to 1/2.
"""

import math
from collections.abc import Callable
from functools import lru_cache
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

_Complex = npt.NDArray[np.complexfloating[Any, Any]]

#: Number of points on the half of the contour; gives about 14 digits.
_CONTOUR_POINTS = 16

#: Number of points of the quadrature of the squared kernel over a step.
_STEP_POINTS = 16


class KernelOnGrid(NamedTuple):
    """Integrals of the kernel over the steps of a grid, and the mean variance."""

    #: Integral of the kernel over the first step.
    first: float
    #: Integral of the squared kernel over the first step.
    first_squared: float
    #: Root mean square of the kernel over each of the next steps.
    later: npt.NDArray[np.float64]
    #: Mean of the variance at each time of the grid.
    means: npt.NDArray[np.float64]


def invert_laplace(
    transform: Callable[[_Complex], Any], times: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Invert a Laplace transform whose singularities are negative numbers.

    The contour is the parabola of Weideman and Trefethen (2007).

    :param transform: the Laplace transform
    :param times: the positive times at which to compute the function
    :returns: the values of the function
    """
    spacing = 3.0 / _CONTOUR_POINTS
    scale = math.pi * _CONTOUR_POINTS / 12.0
    root: _Complex = 1.0 + 1j * spacing * (np.arange(_CONTOUR_POINTS) + 0.5)
    points = scale * root**2
    weights = 2.0 * scale * spacing / math.pi * np.exp(points) * root
    values = np.sum(weights * transform(points / times[..., np.newaxis]), axis=-1)
    return np.asarray(values.real / times, dtype=np.float64)


@lru_cache(maxsize=8)
def kernel_on_grid(
    n: int,
    delta_t: float,
    *,
    hurst: float,
    speed: float,
    mean: float,
    vol: float,
    initial: float,
) -> KernelOnGrid:
    """Compute what the simulation needs of the kernel.

    The result depends on the parameters only and is kept for the next
    realizations, so its arrays cannot be written to.

    :param n: the number of steps
    :param delta_t: the length of the steps
    :param hurst: the Hurst parameter in (0, 1/2]
    :param speed: the speed of reversion of the variance
    :param mean: the long-run variance
    :param vol: the volatility of the variance
    :param initial: the variance at time zero
    :returns: the integrals of the kernel and the means of the variance
    """
    power = hurst + 0.5

    def kernel(times: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return vol * invert_laplace(lambda z: 1.0 / (z**power + speed), times)

    nodes, weights = np.polynomial.legendre.leggauss(_STEP_POINTS)
    points = np.asarray((nodes + 1.0) / 2.0, dtype=np.float64)
    weights = weights / 2.0

    # The kernel is singular at zero, as a power of time. Equal parts of the
    # integral of the squared power, instead of time, make it smooth.
    inner = np.asarray(delta_t * points ** (1.0 / (2.0 * hurst)), dtype=np.float64)
    smooth = kernel(inner) * inner ** (0.5 - hurst)
    first_squared = delta_t ** (2.0 * hurst) / (2.0 * hurst) * np.sum(weights * smooth**2)
    first = vol * invert_laplace(lambda z: 1.0 / (z * (z**power + speed)), np.array([delta_t]))[0]

    starts = np.arange(1, n)[:, np.newaxis]
    later = np.sqrt(np.sum(weights * kernel(delta_t * (starts + points)) ** 2, axis=1))

    ends = np.asarray(delta_t * np.arange(1, n + 1), dtype=np.float64)
    decay = np.ones(n + 1)
    decay[1:] = invert_laplace(lambda z: z ** (power - 1.0) / (z**power + speed), ends)
    means = mean + (initial - mean) * decay

    later.setflags(write=False)
    means.setflags(write=False)
    return KernelOnGrid(float(first), float(first_squared), later, means)
