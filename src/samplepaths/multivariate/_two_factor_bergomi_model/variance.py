"""Variance of the two-factor Bergomi model relative to its mean."""

import math
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from .factors import accumulate, draw_steps, variance_of_sum

if TYPE_CHECKING:
    from ..two_factor_bergomi_model import TwoFactorBergomiModel


def draw_relative_variances(
    model: "TwoFactorBergomiModel",
    lengths: npt.NDArray[np.float64],
    times: npt.NDArray[np.float64],
    paths: int,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Draw the variance after each step, divided by its mean.

    :param model: the model, which gives the parameters and the generator
    :param lengths: the lengths of the steps, or one length for all of them
    :param times: the times at the ends of the steps
    :param paths: the number of realizations
    :returns: the variances divided by their means and the increments of the
        Wiener process of the price, two arrays with one row per realization
        and one column per step
    """
    first, second, increments = draw_steps(
        model.rng,
        lengths,
        (paths, len(times)),
        speed=model.speed,
        factor_correlation=model.factor_correlation,
        correlation=model.correlation,
    )
    theta, between = model.weight, model.factor_correlation
    size = math.sqrt((1.0 - theta) ** 2 + theta**2 + 2.0 * theta * (1.0 - theta) * between)
    weights = model.volvol * (1.0 - theta) / size, model.volvol * theta / size

    logarithms = weights[0] * accumulate(first, model.speed[0], lengths)
    logarithms += weights[1] * accumulate(second, model.speed[1], lengths)
    logarithms -= 0.5 * variance_of_sum(
        times, speed=model.speed, factor_correlation=between, weights=weights
    )
    return np.exp(logarithms), increments
