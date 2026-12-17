r"""Volterra process of the rough Bergomi model.

The process is

.. math::

    Y_t = \sqrt{2H} \int_0^t (t - s)^{H - 1/2} dW_s

with a Wiener process :math:`W`. It is normal with mean zero and variance
:math:`t^{2H}`.
"""

import math

import numpy as np
import numpy.typing as npt
from numpy.random import Generator
from scipy.fft import irfft, next_fast_len, rfft
from scipy.special import hyp2f1


def hybrid_scheme(
    rng: Generator, n: int, paths: int, *, hurst: float, delta_t: float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Generate the process and its Wiener process on equal steps.

    This is the hybrid scheme of Bennedsen, Lunde and Pakkanen: the integral
    over the last step, where the kernel is singular, is drawn jointly with
    the increment of the Wiener process, and the kernel is constant over each
    of the other steps. The constant is the root mean square of the kernel,
    which gives every value its exact distribution.

    :param rng: a random number generator
    :param n: the number of steps
    :param paths: the number of realizations
    :param hurst: the Hurst parameter in (0, 1/2]
    :param delta_t: the length of the steps
    :returns: the values of the process after each step and the increments of
        the Wiener process, two arrays of shape ``(paths, n)``
    """
    increments = rng.normal(scale=math.sqrt(delta_t), size=(paths, n))

    # The integral over the last step given the increment is normal.
    slope = math.sqrt(2 * hurst) * delta_t ** (hurst - 0.5) / (hurst + 0.5)
    residual = max(delta_t ** (2 * hurst) - slope**2 * delta_t, 0.0)
    values = rng.normal(scale=math.sqrt(residual), size=(paths, n))
    values += slope * increments

    if n > 1:
        powers = (delta_t * np.arange(1, n + 1)) ** (2 * hurst)
        kernel = np.sqrt(np.diff(powers) / delta_t)
        size = next_fast_len(2 * n - 3, real=True)
        products = rfft(increments[:, :-1], size, axis=1) * rfft(kernel, size)
        values[:, 1:] += irfft(products, size, axis=1)[:, : n - 1]

    return values, increments


def exact_values(
    rng: Generator, steps: npt.NDArray[np.float64], *, hurst: float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Generate one realization of both processes from their joint distribution.

    The time and the memory grow with the cube and the square of the number
    of steps.

    :param rng: a random number generator
    :param steps: the lengths of the steps
    :param hurst: the Hurst parameter in (0, 1/2]
    :returns: the values of the process after each step and the increments of
        the Wiener process
    """
    n = len(steps)
    ends = np.cumsum(steps)
    starts = ends - steps
    power = hurst + 0.5

    earlier = np.minimum.outer(ends, ends)
    later = np.maximum.outer(ends, ends)
    of_values = (2 * hurst / power * earlier**power * later ** (hurst - 0.5)) * hyp2f1(
        0.5 - hurst, 1.0, power + 1.0, earlier / later
    )
    np.fill_diagonal(of_values, ends ** (2 * hurst))

    since_start = np.maximum(np.subtract.outer(ends, starts), 0.0)
    since_end = np.maximum(np.subtract.outer(ends, ends), 0.0)
    of_both = math.sqrt(2 * hurst) / power * (since_start**power - since_end**power)

    covariance = np.block([[of_values, of_both], [of_both.T, np.diag(steps)]])
    # The two processes are the same for a Hurst parameter of 1/2, so the
    # matrix can be singular, which a Cholesky factorization does not allow.
    eigenvalues, vectors = np.linalg.eigh(covariance)
    drawn = vectors @ (np.sqrt(np.maximum(eigenvalues, 0.0)) * rng.normal(size=2 * n))
    return drawn[:n], drawn[n:]
