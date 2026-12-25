"""Exact distribution of the rate and the factor after a time step."""

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from ..hull_white_two_factor_model import HullWhiteTwoFactorModel

#: Nodes and weights of the Gauss-Legendre quadrature on [-1, 1]. Over a step
#: which is short for both speeds it is exact to the precision of floats.
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(12)


def factor_response(
    speed: float, factor_speed: float, steps: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    r"""Return what a unit of the factor adds to the rate after a step.

    This is :math:`(e^{-bs} - e^{-as}) / (a - b)`, written so that it does
    not lose precision when the two speeds are close, or equal.
    """
    slow = min(speed, factor_speed)
    gap = abs(speed - factor_speed)
    weights = -np.expm1(-gap * steps) / gap if gap > 0 else steps
    return np.asarray(np.exp(-slow * steps) * weights)


def step_covariances(
    model: "HullWhiteTwoFactorModel", steps: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the covariances of the noise which the steps add.

    They are integrals of products of exponentials, whose closed form
    divides by the difference of the speeds. Instead the integral over a
    fraction of each step is computed by quadrature, and then doubled in
    length until it covers the step, which only adds products of numbers
    which are not negative.

    :param model: the model, which gives the parameters
    :param steps: the lengths of the steps
    :returns: the variances of the rate, the covariances of the rate and the
        factor, and the variances of the factor
    """
    speed, factor_speed = model.speed, model.factor_speed
    longest = float(steps.max()) * max(speed, factor_speed)
    doublings = max(0, int(np.ceil(np.log2(longest))))
    lengths = steps / 2.0**doublings

    times = lengths[:, np.newaxis] * (_NODES + 1.0) / 2.0
    weights = lengths[:, np.newaxis] * _WEIGHTS / 2.0
    # What a unit of each Wiener process adds, at a time before the end.
    own = model.vol * np.exp(-speed * times)
    through = model.factor_vol * factor_response(speed, factor_speed, times)
    factor = model.factor_vol * np.exp(-factor_speed * times)

    correlation = model.correlation
    rates = np.sum(weights * (own**2 + 2 * correlation * own * through + through**2), axis=1)
    shared = np.sum(weights * (correlation * own + through) * factor, axis=1)
    factors = np.sum(weights * factor**2, axis=1)

    for _ in range(doublings):
        decay = np.exp(-speed * lengths)
        factor_decay = np.exp(-factor_speed * lengths)
        response = factor_response(speed, factor_speed, lengths)
        rates = rates + decay**2 * rates + 2 * decay * response * shared + response**2 * factors
        shared = shared + factor_decay * (decay * shared + response * factors)
        factors = factors + factor_decay**2 * factors
        lengths = 2.0 * lengths
    return rates, shared, factors


def sample_exact_values(
    model: "HullWhiteTwoFactorModel",
    steps: npt.NDArray[np.float64],
    drift: float,
    initial: float,
) -> npt.NDArray[np.float64]:
    """Generate the rate and the factor after each of several steps.

    :param model: the model, which gives the parameters and the generator
    :param steps: the lengths of the steps
    :param drift: the drift, a constant
    :param initial: the rate before the first step
    :returns: an array of shape ``(2, steps + 1)``, which starts with the
        initial rate and a factor of zero
    """
    if len(steps) == 0:
        return np.array([[initial], [0.0]])

    rates, shared, factors = step_covariances(model, steps)
    factor_scales = np.sqrt(factors)
    # The part of the noise of the rate which follows that of the factor.
    slopes = np.divide(shared, factor_scales, out=np.zeros_like(shared), where=factor_scales > 0)
    rest = np.sqrt(np.maximum(rates - slopes**2, 0.0))

    normals = model.rng.standard_normal((2, len(steps)))
    factor_noises = factor_scales * normals[0]
    rate_noises = slopes * normals[0] + rest * normals[1]

    decays = np.exp(-model.speed * steps)
    factor_decays = np.exp(-model.factor_speed * steps)
    responses = factor_response(model.speed, model.factor_speed, steps)
    inputs = -drift * np.expm1(-model.speed * steps) / model.speed + rate_noises

    rate, factor = initial, 0.0
    values = [(rate, factor)]
    columns = (decays, responses, inputs, factor_decays, factor_noises)
    for decay, response, change, factor_decay, noise in zip(
        *(column.tolist() for column in columns), strict=True
    ):
        rate = decay * rate + response * factor + change
        factor = factor_decay * factor + noise
        values.append((rate, factor))
    return np.array(values).T
