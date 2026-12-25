"""Two-factor Bergomi model."""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from numpy.random import Generator

from .._compat import override
from .._times import steps_from_zero
from ..utils.validation import (
    check_nonnegative_number,
    check_numeric,
    check_numeric_or_single_arg_callable,
    check_positive_number,
)
from ._pairs import Pair, check_pair, two_values
from ._two_factor_bergomi_model.factors import check_joint_correlations
from ._two_factor_bergomi_model.variance import draw_relative_variances
from .vector_process import VectorProcess


class TwoFactorBergomiModel(VectorProcess):
    r"""Two-factor Bergomi model.

    .. image:: /_static/two_factor_bergomi_model.png
        :scale: 50%

    A price :math:`S_t` whose variance :math:`V_t` is lognormal and driven by
    a fast and a slow factor (Bergomi, 2005):

    .. math::

        dS_t &= \mu S_t dt + \sqrt{V_t} S_t dW^S_t \\
        V_t &= \xi(t) \exp\left( \omega Y_t
            - \frac{\omega^2}{2} \operatorname{Var}(Y_t) \right) \\
        Y_t &= \alpha \left( (1 - \theta) X^1_t + \theta X^2_t \right),
            \qquad dX^i_t = -\kappa_i X^i_t dt + dW^i_t

    with correlated Wiener processes :math:`W^S_t`, :math:`W^1_t` and
    :math:`W^2_t`. The factors start from zero, and :math:`\alpha` makes the
    volatility of :math:`V_t` equal to :math:`\omega`. The forward variance
    :math:`\xi(t)` is the mean of the variance at time :math:`t`.

    A realization has two components, the price and the variance. The variance
    is drawn from its exact distribution, so it does not depend on the size
    of the steps. The logarithm of the price uses the Euler method.

    :param drift: the drift of the price, or :math:`\mu` above
    :param volvol: the volatility of the variance, or :math:`\omega`
    :param weight: the weight of the second factor, or :math:`\theta`, in
        :math:`[0,1]`
    :param speed: the speeds of reversion of the two factors, or
        :math:`\kappa_i`, a pair or a number for both
    :param factor_correlation: the correlation of the two factors, above -1
    :param correlation: the correlations of the two factors with the price, a
        pair or a number for both
    :param forward_variance: the mean of the variance, or :math:`\xi`, a
        positive number or a callable with one argument, the time
    :param t: the right hand endpoint of the time interval :math:`[0,t]`
        for the process
    :param rng: a custom random number generator
    """

    components = ("price", "variance")

    def __init__(
        self,
        *,
        drift: float = 0.0,
        volvol: float = 2.0,
        weight: float = 0.3,
        speed: Pair = (6.0, 0.3),
        factor_correlation: float = 0.0,
        correlation: Pair = (-0.7, -0.4),
        forward_variance: Callable[[float], float] | float = 0.04,
        t: float = 1.0,
        rng: Generator | None = None,
    ) -> None:
        super().__init__(t=t, rng=rng)

        self.drift = drift
        self.volvol = volvol
        self.weight = weight
        self.speed = speed
        # The three correlations are checked together, and factors without a
        # correlation with the price can have any between them.
        self.__correlation = (0.0, 0.0)
        self.factor_correlation = factor_correlation
        self.correlation = correlation
        self.forward_variance = forward_variance

    def __str__(self) -> str:
        return (
            f"Two-factor Bergomi model with drift={self.drift}, volvol={self.volvol}, "
            f"weight={self.weight}, speed={self.speed}, "
            f"factor_correlation={self.factor_correlation}, correlation={self.correlation} "
            f"on [0, {self.t}]"
        )

    def __repr__(self) -> str:
        return (
            f"TwoFactorBergomiModel(drift={self.drift}, volvol={self.volvol}, "
            f"weight={self.weight}, speed={self.speed}, "
            f"factor_correlation={self.factor_correlation}, correlation={self.correlation}, "
            f"forward_variance={self.forward_variance}, t={self.t})"
        )

    @property
    def drift(self) -> float:
        r"""Drift of the price, or :math:`\mu`."""
        return self.__drift

    @drift.setter
    def drift(self, value: float) -> None:
        check_numeric(value=value, name="Drift")

        self.__drift = float(value)

    @property
    def volvol(self) -> float:
        r"""Volatility of the variance, or :math:`\omega`."""
        return self.__volvol

    @volvol.setter
    def volvol(self, value: float) -> None:
        check_nonnegative_number(value=value, name="Volatility of the variance")

        self.__volvol = float(value)

    @property
    def weight(self) -> float:
        r"""Weight of the second factor, or :math:`\theta`."""
        return self.__weight

    @weight.setter
    def weight(self, value: float) -> None:
        check_numeric(value=value, name="Weight")
        if not 0 <= value <= 1:
            raise ValueError(f"Weight must be between 0 and 1; got {value}.")

        self.__weight = float(value)

    @property
    def speed(self) -> tuple[float, float]:
        r"""Speeds of reversion of the factors, or :math:`\kappa_i`."""
        return self.__speed

    @speed.setter
    def speed(self, value: Pair) -> None:
        self.__speed = check_pair(value, "Speed", positive=True)

    @property
    def factor_correlation(self) -> float:
        """Correlation of the two factors."""
        return self.__factor_correlation

    @factor_correlation.setter
    def factor_correlation(self, value: float) -> None:
        value = self._check_correlation(value)
        if value == -1:
            raise ValueError("Factor correlation must be greater than -1.")
        check_joint_correlations(value, self.correlation)

        self.__factor_correlation = value

    @property
    def correlation(self) -> tuple[float, float]:
        """Correlations of the two factors with the price."""
        return self.__correlation

    @correlation.setter
    def correlation(self, value: Pair) -> None:
        first, second = two_values(value, "Correlation")
        pair = self._check_correlation(first), self._check_correlation(second)
        check_joint_correlations(self.factor_correlation, pair)

        self.__correlation = pair

    @property
    def forward_variance(self) -> Callable[[float], float] | float:
        r"""Mean of the variance, or :math:`\xi`, a number or a callable."""
        return self.__forward_variance

    @forward_variance.setter
    def forward_variance(self, value: Callable[[float], float] | float) -> None:
        check_numeric_or_single_arg_callable(value=value, name="Forward variance")
        if not callable(value):
            check_positive_number(value=value, name="Forward variance")
            value = float(value)

        self.__forward_variance = value

    def _forward_variances(self, times: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Return the mean of the variance at each time."""
        if not callable(self.forward_variance):
            return np.full(len(times), self.forward_variance)

        means = np.array([self.forward_variance(time) for time in times.tolist()], dtype=float)
        if not np.all(means > 0):
            raise ValueError("Forward variance must be positive at every time.")
        return means

    def _values(
        self, lengths: npt.NDArray[np.float64], n: int, paths: int, initial: float
    ) -> npt.NDArray[np.float64]:
        """Generate realizations over steps of the given lengths, or of one length."""
        times = np.concatenate(([0.0], np.cumsum(np.broadcast_to(lengths, n))))
        means = self._forward_variances(times)
        relative, increments = draw_relative_variances(self, lengths, times[1:], paths)

        realizations = np.empty((paths, 2, n + 1))
        prices, variances = realizations[:, 0], realizations[:, 1]
        variances[:, 0] = means[0]
        np.multiply(means[1:], relative, out=variances[:, 1:])

        before = variances[:, :-1]
        increments *= np.sqrt(before)
        increments += (self.drift - before / 2.0) * lengths
        prices[:, 0] = initial
        prices[:, 1:] = initial * np.exp(np.cumsum(increments, axis=1))
        return realizations

    def _sample_paths_from(self, n: int, paths: int, initial: float) -> npt.NDArray[np.float64]:
        """Generate several realizations from an initial price."""
        check_positive_number(value=initial, name="Initial")
        self._check_paths(n, paths)

        return self._values(np.array([self.t / n]), n, paths, initial)

    @override
    def _sample_paths(self, n: int, paths: int) -> npt.NDArray[np.float64]:
        return self._sample_paths_from(n, paths, 1.0)

    def sample_with_initial(self, n: int, initial: float = 1.0) -> npt.NDArray[np.float64]:
        """Generate a realization starting from an initial price.

        :param n: the number of increments to generate
        :param initial: the price at time zero
        :returns: the realization, with the price in the first row and the
            variance in the second
        """
        realization: npt.NDArray[np.float64] = self._sample_paths_from(n, 1, initial)[0]
        return realization

    def sample_paths_with_initial(
        self, n: int, paths: int, initial: float = 1.0, workers: int = 1
    ) -> npt.NDArray[np.float64]:
        """Generate several realizations starting from an initial price.

        :param n: the number of increments of each realization
        :param paths: the number of realizations
        :param initial: the price at time zero
        :param workers: the number of threads to use
        :returns: a three-dimensional array of shape ``(paths, 2, n + 1)``
        """
        return np.asarray(
            self._run_paths(
                lambda process, count: process._sample_paths_from(n, count, initial),
                n,
                paths,
                workers,
            ),
            dtype=np.float64,
        )

    @override
    def sample_at(self, times: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Generate a realization at specified times, from a price of 1.

        :param times: a vector of increasing time values at which to generate
            the realization
        :returns: the realization, with the price in the first row and the
            variance in the second, and one value per time
        """
        return self.sample_at_with_initial(times, 1.0)

    def sample_at_with_initial(
        self, times: npt.ArrayLike, initial: float = 1.0
    ) -> npt.NDArray[np.float64]:
        """Generate a realization at specified times from an initial price.

        The variance is exact at every time. The price is as accurate as the
        longest step between two times is short.

        :param times: a vector of increasing time values at which to generate
            the realization
        :param initial: the price at time zero
        :returns: the realization, with the price in the first row and the
            variance in the second, and one value per time
        """
        check_positive_number(value=initial, name="Initial")
        steps, starts_at_zero = steps_from_zero(times)

        realization: npt.NDArray[np.float64] = self._values(steps, len(steps), 1, initial)[0]
        return realization if starts_at_zero else realization[:, 1:]
