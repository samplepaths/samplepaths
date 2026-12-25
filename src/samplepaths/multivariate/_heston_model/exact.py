"""Exact sampling of the variance, its integral and the price of a Heston model.

Broadie and Kaya (2006) draw the variance after a step, then the integral of
the variance over the step given its two ends, and then the price, which is
lognormal given both. The integral is drawn with the gamma expansion of
Glasserman and Kim (2011).
"""

import math
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from numpy.random import Generator

if TYPE_CHECKING:
    from .heston_parameters import HestonParameters

#: Number of terms of the gamma expansion which are drawn. The others are
#: replaced by one gamma variate with the mean and the variance of their sum.
#: Over a step longer than 2 pi divided by the speed of reversion the terms
#: decrease later, and their number grows with the step.
_TERMS = 20


def _variances(
    rng: Generator, n: int, paths: int, *, speed: float, mean: float, vol: float, initial: float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Generate the variances over steps of length one, and their mixing counts.

    The noncentral chi-square distribution is a mixture: given a Poisson
    number ``N``, the variance is a gamma variate whose shape grows with
    ``N``. Given the two ends of a step, ``N`` has the Bessel distribution
    which the integral of the variance needs, so it is kept.

    :returns: the variances, in an array of shape ``(n + 1, paths)``, and the
        counts, in an array of shape ``(n, paths)``
    """
    scale = -(vol**2) * math.expm1(-speed) / (2.0 * speed)
    factor = math.exp(-speed) / scale
    shape = 2.0 * speed * mean / vol**2

    variances = np.empty((n + 1, paths))
    counts = np.empty((n, paths))
    variances[0] = initial
    for step in range(n):
        counts[step] = rng.poisson(factor * variances[step])
        variances[step + 1] = scale * rng.standard_gamma(shape + counts[step])
    return variances, counts


def _sums_of_remainder(terms: int, ratio: float) -> tuple[float, float, float]:
    r"""Return the sums of :math:`(k^2 + a^2)^{-p}` over the terms not drawn.

    :param terms: the number of terms which are drawn
    :param ratio: the number :math:`a`
    :returns: the sums for the powers 1, 2 and 3
    """
    last = 10_000 + 10 * terms
    inverse = 1.0 / (np.arange(terms + 1.0, last + 1.0) ** 2 + ratio**2)
    # The integral stands for the terms after the last one. They are
    # negligible for the higher powers.
    first = float(inverse.sum()) + math.atan(ratio / (last + 0.5)) / ratio
    return first, float((inverse**2).sum()), float((inverse**3).sum())


def _integrals(
    rng: Generator,
    ends: npt.NDArray[np.float64],
    counts: npt.NDArray[np.float64],
    *,
    speed: float,
    mean: float,
    vol: float,
) -> npt.NDArray[np.float64]:
    r"""Generate the integrals of the variance over steps of length one.

    Given the variances :math:`v_0` and :math:`v_1` at the ends of a step, the
    integral is a sum of independent variates (Glasserman and Kim, 2011,
    theorem 2.2), here with the variates of the same scale put together:

    .. math::

        \sum_{k \ge 1} \frac{1}{\gamma_k}
        \Gamma\left( \frac{2 \kappa \theta}{\xi^2} + 2 N + P_k \right),
        \quad P_k \sim \mathrm{Poisson}((v_0 + v_1) \lambda_k)

    where :math:`N` is the count of the step and :math:`\Gamma(a)` a standard
    gamma variate of shape :math:`a`.

    :param ends: the sums of the variances at the two ends of each step
    :param counts: the counts of the steps
    :returns: an array of the shape of ``ends``
    """
    # The scale 1 / gamma_k is unit / (k^2 + ratio^2), and
    # lambda_k = intensity k^2 / (k^2 + ratio^2).
    ratio = speed / (2.0 * math.pi)
    unit = vol**2 / (2.0 * math.pi**2)
    intensity = 4.0 / vol**2
    shapes = 2.0 * speed * mean / vol**2 + 2.0 * counts

    terms = math.ceil(_TERMS * max(1.0, ratio))
    total = np.zeros_like(ends)
    for k in range(1, terms + 1):
        denominator = k**2 + ratio**2
        poisson = rng.poisson(intensity * k**2 / denominator * ends)
        total += unit / denominator * rng.standard_gamma(shapes + poisson)

    # A gamma variate of shape a + P has the mean a + m and the variance
    # a + 2 m when P is Poisson with the mean m.
    first, second, third = _sums_of_remainder(terms, ratio)
    in_mean = intensity * (first - ratio**2 * second)
    in_variance = 2.0 * intensity * (second - ratio**2 * third)
    means = shapes * first + in_mean * ends
    variances = shapes * second + in_variance * ends
    total += unit * variances / means * rng.standard_gamma(means**2 / variances)
    return total


def exact_steps(
    model: "HestonParameters", n: int, paths: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Generate the variances and the changes of the logarithm of the price.

    :param model: the model, which gives the parameters and the generator
    :param n: the number of steps
    :param paths: the number of realizations
    :returns: the variances, in an array of shape ``(n + 1, paths)``, and the
        changes, in an array of shape ``(n, paths)``
    """
    # With the length of a step as the unit of time, the variance times that
    # length is again a square-root process.
    delta_t = model.t / n
    speed, mean, vol = model.speed * delta_t, model.mean * delta_t, model.vol * delta_t
    initial = model.initial_variance * delta_t
    variances, counts = _variances(
        model.rng, n, paths, speed=speed, mean=mean, vol=vol, initial=initial
    )
    integrals = _integrals(
        model.rng, variances[:-1] + variances[1:], counts, speed=speed, mean=mean, vol=vol
    )

    # The equation of the variance gives the integral of its square root
    # with respect to its Wiener process.
    noise = np.diff(variances, axis=0)
    noise += speed * (integrals - mean)
    changes = model.rng.standard_normal((n, paths))
    changes *= np.sqrt((1.0 - model.correlation**2) * integrals)
    changes += model.correlation / vol * noise
    changes += model.drift * delta_t - integrals / 2.0
    variances /= delta_t
    variances[0] = model.initial_variance
    return variances, changes
