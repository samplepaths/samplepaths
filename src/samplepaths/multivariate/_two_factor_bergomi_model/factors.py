r"""Factors of the two-factor Bergomi model.

The factors are

.. math::

    X^i_t = \int_0^t e^{-\kappa_i (t - s)} dW^i_s

with correlated Wiener processes :math:`W^1` and :math:`W^2`, which are also
correlated with the Wiener process :math:`W^S` of the price. Over a step the
two integrals and the increment of :math:`W^S` are jointly normal.
"""

import math

import numpy as np
import numpy.typing as npt
from numpy.random import Generator

from ..._recurrence import solve_linear_recurrence

#: Share of a variance below which what is left of it is rounding error.
_ROUNDING = 1e-14


def _integral(speed: float, lengths: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Integrate an exponential which decays with a speed over each length."""
    return np.asarray(-np.expm1(-speed * lengths) / speed)


def _rest(
    variance: npt.NDArray[np.float64], explained: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return the standard deviation left when a part of a variance is explained."""
    rest = variance - explained
    return np.sqrt(np.where(rest > _ROUNDING * variance, rest, 0.0))


def check_joint_correlations(between: float, with_price: tuple[float, float]) -> None:
    """Check that three Wiener processes can have the given correlations.

    :param between: the correlation of the two factors
    :param with_price: the correlations of the factors with the price
    :raises ValueError: if the correlation matrix is not positive semidefinite
    """
    first, second = with_price
    determinant = 1 + 2 * between * first * second - between**2 - first**2 - second**2
    if determinant < -1e-12:
        raise ValueError(
            "No three Wiener processes have these correlations: the factors have "
            f"{between} with each other and {with_price} with the price."
        )


def draw_steps(
    rng: Generator,
    lengths: npt.NDArray[np.float64],
    shape: tuple[int, int],
    *,
    speed: tuple[float, float],
    factor_correlation: float,
    correlation: tuple[float, float],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Draw what each step adds to the factors and to the process of the price.

    :param rng: a random number generator
    :param lengths: the lengths of the steps, or one length for all of them
    :param shape: the number of realizations and the number of steps
    :param speed: the speeds of reversion of the factors
    :param factor_correlation: the correlation of the two factors
    :param correlation: the correlations of the factors with the price
    :returns: the integrals of the two factors over each step and the
        increments of the Wiener process of the price, three arrays of the
        given shape
    """
    variance_1 = _integral(2.0 * speed[0], lengths)
    variance_2 = _integral(2.0 * speed[1], lengths)
    of_factors = factor_correlation * _integral(speed[0] + speed[1], lengths)
    of_price_1 = correlation[0] * _integral(speed[0], lengths)
    of_price_2 = correlation[1] * _integral(speed[1], lengths)

    # The Cholesky factorization, written out because the matrix is singular
    # when a correlation is 1 or -1: what cannot be told from rounding error
    # is zero.
    scale_1 = np.sqrt(variance_1)
    second_on_1 = of_factors / scale_1
    scale_2 = _rest(variance_2, second_on_1**2)
    price_on_1 = of_price_1 / scale_1
    left = of_price_2 - second_on_1 * price_on_1
    price_on_2 = np.divide(left, scale_2, out=np.zeros_like(left), where=scale_2 > 0)
    scale_price = _rest(lengths, price_on_1**2 + price_on_2**2)

    first, second, price = rng.standard_normal((3, *shape))
    price *= scale_price
    price += price_on_1 * first
    price += price_on_2 * second
    second *= scale_2
    second += second_on_1 * first
    first *= scale_1
    return first, second, price


def accumulate(
    integrals: npt.NDArray[np.float64], speed: float, lengths: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Compute a factor after each step from its integrals over the steps.

    :param integrals: the integrals, one row per realization
    :param speed: the speed of reversion of the factor
    :param lengths: the lengths of the steps, or one length for all of them
    :returns: an array of the shape of the integrals
    """
    if len(lengths) == 1:
        decay = math.exp(-speed * float(lengths[0]))
        return solve_linear_recurrence(integrals, decay, 0.0)[:, 1:]

    values = np.empty_like(integrals)
    value = np.zeros(len(integrals))
    for step, decay in enumerate(np.exp(-speed * lengths).tolist()):
        value = decay * value + integrals[:, step]
        values[:, step] = value
    return values


def variance_of_sum(
    times: npt.NDArray[np.float64],
    *,
    speed: tuple[float, float],
    factor_correlation: float,
    weights: tuple[float, float],
) -> npt.NDArray[np.float64]:
    """Return the variance of the weighted sum of the factors at each time.

    :param times: the times
    :param speed: the speeds of reversion of the factors
    :param factor_correlation: the correlation of the two factors
    :param weights: the weights of the factors in the sum
    :returns: one variance per time
    """
    variances = weights[0] ** 2 * _integral(2.0 * speed[0], times)
    variances += weights[1] ** 2 * _integral(2.0 * speed[1], times)
    both = 2.0 * weights[0] * weights[1] * factor_correlation
    variances += both * _integral(speed[0] + speed[1], times)
    return variances
