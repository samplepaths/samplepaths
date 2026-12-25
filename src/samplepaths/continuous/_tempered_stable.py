"""Exact variates of tempered stable distributions with positive jumps."""

import math

import numpy as np
import numpy.typing as npt
from numpy.random import Generator
from scipy.special import gamma

#: A bound on the logarithm of the probability which the rejection method for
#: a stability above one leaves out: exp(-32) is about 1e-14.
_LEFT_OUT = 32.0


def _positive_stable(rng: Generator, stability: float, size: int) -> npt.NDArray[np.float64]:
    """Draw positive stable variates with the method of Kanter.

    Their Laplace transform is exp(-s^stability), for a stability below one.
    """
    angle = rng.uniform(0.0, math.pi, size)
    exponential = rng.standard_exponential(size)
    ratio = np.sin((1.0 - stability) * angle) / exponential
    result: npt.NDArray[np.float64] = (
        np.sin(stability * angle)
        / np.sin(angle) ** (1.0 / stability)
        * ratio ** ((1.0 - stability) / stability)
    )
    return result


def _centered_stable(rng: Generator, stability: float, size: int) -> npt.NDArray[np.float64]:
    """Draw stable variates with positive jumps and a mean of zero.

    This is the method of Chambers, Mallows and Stuck. The Laplace transform
    is exp(s^stability), for a stability between one and two.
    """
    # The angle at which the variate is zero. It is arctan(tan(pi a / 2)) / a.
    start = math.pi * (stability - 2.0) / (2.0 * stability)
    angle = rng.uniform(-math.pi / 2.0, math.pi / 2.0, size)
    exponential = rng.standard_exponential(size)
    turned = stability * (angle + start)
    result: npt.NDArray[np.float64] = (
        np.sin(turned)
        / np.cos(angle) ** (1.0 / stability)
        * (np.cos(angle - turned) / exponential) ** ((1.0 - stability) / stability)
    )
    return result


def tempered_stable(
    rng: Generator,
    lengths: npt.NDArray[np.float64],
    *,
    intensity: float,
    tempering: float,
    stability: float,
) -> npt.NDArray[np.float64]:
    r"""Draw increments of a process with tempered stable positive jumps.

    The jumps have the Lévy density
    :math:`c e^{-\lambda x} x^{-1-\alpha}`, and an increment over the time
    :math:`t` the Laplace transform
    :math:`\exp(t c \Gamma(-\alpha) ((s + \lambda)^\alpha - \lambda^\alpha))`.

    A stable variate :math:`S` is accepted with the probability
    :math:`e^{-\lambda S}`. Above a stability of one it can be negative, so
    it is shifted by a bound which it passes with a probability below 1e-13.
    Long intervals are cut into parts, which keeps the acceptance high.

    :param rng: the random number generator
    :param lengths: the length of each interval
    :param intensity: the intensity of the jumps, or :math:`c`
    :param tempering: the rate at which large jumps get rare, or
        :math:`\lambda`
    :param stability: the activity of small jumps, or :math:`\alpha`,
        between 0 and 2 but not 1
    :returns: independent increments, in an array of the shape of ``lengths``
    """
    scales = np.abs(intensity * gamma(-stability)) * lengths.ravel()

    # The shift of a variate with the scale 1, from the bound of Chernoff on
    # its lower tail; it grows with the scale to the power 1 / stability.
    shift = 0.0
    loads = scales * tempering**stability
    if stability > 1.0:
        point = (_LEFT_OUT / (stability - 1.0)) ** (1.0 / stability)
        shift = stability * point ** (stability - 1.0)
        loads = np.maximum(loads, loads * shift**stability)

    parts = np.maximum(np.ceil(loads), 1.0).astype(np.int64)
    factors = np.repeat((scales / parts) ** (1.0 / stability), parts)
    values = np.empty(len(factors))
    draw = _centered_stable if stability > 1.0 else _positive_stable

    waiting = np.arange(len(factors))
    while len(waiting):
        shifted = draw(rng, stability, len(waiting)) + shift
        thresholds = rng.standard_exponential(len(waiting))
        accepted = (shifted >= 0.0) & (tempering * factors[waiting] * shifted <= thresholds)
        done = waiting[accepted]
        values[done] = factors[done] * (shifted[accepted] - shift)
        waiting = waiting[~accepted]

    starts = np.concatenate(([0], np.cumsum(parts)[:-1]))
    return np.asarray(np.add.reduceat(values, starts)).reshape(lengths.shape)
