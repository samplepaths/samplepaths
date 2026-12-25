"""Transforms of the Heston and Bates models, to compare realizations with."""

import cmath
import math

import numpy as np
import numpy.typing as npt

from samplepaths.multivariate import BatesModel, HestonModel


def transform(model: HestonModel, u: float, w: float = 0.0) -> complex:
    """Return the mean of ``exp(i u log(S_t / S_0) + w V_t)``.

    Heston (1993), in the form which has no jump of the complex logarithm.
    """
    beta = model.speed - 1j * model.correlation * model.vol * u
    root = cmath.sqrt(beta**2 + model.vol**2 * (u * u + 1j * u))
    low, high = (beta - root) / model.vol**2, (beta + root) / model.vol**2
    ratio = (w - low) / (w - high)
    decay = ratio * cmath.exp(-root * model.t)

    slope = (low - high * decay) / (1 - decay)
    level = low * model.t - 2 / model.vol**2 * cmath.log((1 - decay) / (1 - ratio))
    exponent = model.speed * model.mean * level + slope * model.initial_variance
    exponent += 1j * u * model.drift * model.t
    if isinstance(model, BatesModel):
        jump = cmath.exp(1j * u * model.jump_mean - (u * model.jump_volatility) ** 2 / 2)
        exponent += model.rate * model.t * (jump - 1 - 1j * u * model.mean_relative_jump)
    return cmath.exp(exponent)


def distribution_function(
    model: HestonModel, x: npt.NDArray[np.float64], *, largest: float, terms: int = 4000
) -> npt.NDArray[np.float64]:
    """Return the distribution function of the logarithm of the final price.

    :param x: the values at which to compute it
    :param largest: the argument from which the transform is negligible
    :param terms: the number of points of the quadrature
    """
    arguments = (np.arange(terms) + 0.5) * largest / terms
    values = np.array([transform(model, u) for u in arguments.tolist()])
    waves = np.exp(-1j * np.outer(x, arguments))
    integral = (waves * values / arguments).imag.sum(axis=1) * largest / terms
    return np.asarray(0.5 - integral / math.pi)
