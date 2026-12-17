"""Rough Bergomi model."""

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
from ._rough_bergomi_model.volterra import exact_values, hybrid_scheme
from .vector_process import VectorProcess


class RoughBergomiModel(VectorProcess):
    r"""Rough Bergomi model.

    .. image:: /_static/rough_bergomi_model.png
        :scale: 50%

    A price :math:`S_t` whose variance :math:`V_t` is lognormal and rough, as
    the volatility of prices is measured to be (Bayer, Friz and Gatheral,
    2016):

    .. math::

        dS_t &= \mu S_t dt + \sqrt{V_t} S_t dW^S_t \\
        V_t &= \xi(t) \exp\left( \eta Y_t - \frac{\eta^2}{2} t^{2H} \right) \\
        Y_t &= \sqrt{2H} \int_0^t (t - s)^{H - 1/2} dW^V_s

    with Wiener processes :math:`W^S_t` and :math:`W^V_t` of correlation
    :math:`\rho`. The Hurst parameter :math:`H` sets how rough the variance
    is: the smaller, the rougher. The forward variance :math:`\xi(t)` is the
    mean of the variance at time :math:`t`.

    A realization has two components, the price and the variance. ``sample``
    uses the hybrid scheme of Bennedsen, Lunde and Pakkanen (2017), in which
    the variance at each time has its exact distribution and the correlation
    in time is a close approximation. ``sample_at`` draws the variance
    exactly. The logarithm of the price uses the Euler method.

    :param drift: the drift of the price, or :math:`\mu` above
    :param hurst: the Hurst parameter, or :math:`H`, in :math:`(0,1/2]`
    :param volvol: the volatility of the variance, or :math:`\eta`
    :param correlation: the correlation of the two Wiener processes, or
        :math:`\rho`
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
        hurst: float = 0.1,
        volvol: float = 1.5,
        correlation: float = -0.7,
        forward_variance: Callable[[float], float] | float = 0.04,
        t: float = 1.0,
        rng: Generator | None = None,
    ) -> None:
        super().__init__(t=t, rng=rng)

        self.drift = drift
        self.hurst = hurst
        self.volvol = volvol
        self.correlation = correlation
        self.forward_variance = forward_variance

    def __str__(self) -> str:
        return (
            f"Rough Bergomi model with drift={self.drift}, hurst={self.hurst}, "
            f"volvol={self.volvol}, correlation={self.correlation} on [0, {self.t}]"
        )

    def __repr__(self) -> str:
        return (
            f"RoughBergomiModel(drift={self.drift}, hurst={self.hurst}, volvol={self.volvol}, "
            f"correlation={self.correlation}, forward_variance={self.forward_variance}, "
            f"t={self.t})"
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
    def hurst(self) -> float:
        """Hurst parameter of the variance."""
        return self.__hurst

    @hurst.setter
    def hurst(self, value: float) -> None:
        self.__hurst = self._check_rough_hurst(value)

    @property
    def volvol(self) -> float:
        r"""Volatility of the variance, or :math:`\eta`."""
        return self.__volvol

    @volvol.setter
    def volvol(self, value: float) -> None:
        check_nonnegative_number(value=value, name="Volatility of the variance")

        self.__volvol = float(value)

    @property
    def correlation(self) -> float:
        r"""Correlation of the two Wiener processes, or :math:`\rho`."""
        return self.__correlation

    @correlation.setter
    def correlation(self, value: float) -> None:
        self.__correlation = self._check_correlation(value)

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
        self,
        volterra: npt.NDArray[np.float64],
        increments: npt.NDArray[np.float64],
        steps: npt.NDArray[np.float64],
        initial: float,
    ) -> npt.NDArray[np.float64]:
        """Compute realizations from the processes which drive the variance.

        :param volterra: the Volterra process after each step, one row per
            realization
        :param increments: the increments of its Wiener process
        :param steps: the lengths of the steps
        :param initial: the price at time zero
        :returns: an array of shape ``(paths, 2, n + 1)``
        """
        paths, n = increments.shape
        times = np.concatenate(([0.0], np.cumsum(steps)))

        realizations = np.empty((paths, 2, n + 1))
        prices, variances = realizations[:, 0], realizations[:, 1]
        means = self._forward_variances(times)
        variances[:, 0] = means[0]
        compensator = self.volvol**2 / 2.0 * times[1:] ** (2.0 * self.hurst)
        variances[:, 1:] = means[1:] * np.exp(self.volvol * volterra - compensator)

        before = variances[:, :-1]
        changes = self.rng.normal(
            scale=np.sqrt((1.0 - self.correlation**2) * steps), size=(paths, n)
        )
        changes += self.correlation * increments
        changes *= np.sqrt(before)
        changes += (self.drift - before / 2.0) * steps
        prices[:, 0] = initial
        prices[:, 1:] = initial * np.exp(np.cumsum(changes, axis=1))
        return realizations

    def _sample_paths_from(self, n: int, paths: int, initial: float) -> npt.NDArray[np.float64]:
        """Generate several realizations from an initial price."""
        check_positive_number(value=initial, name="Initial")
        self._check_paths(n, paths)

        delta_t = self.t / n
        drivers = hybrid_scheme(self.rng, n, paths, hurst=self.hurst, delta_t=delta_t)
        return self._values(*drivers, np.full(n, delta_t), initial)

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
        longest step between two times is short. The time taken grows with
        the cube of the number of times.

        :param times: a vector of increasing time values at which to generate
            the realization
        :param initial: the price at time zero
        :returns: the realization, with the price in the first row and the
            variance in the second, and one value per time
        """
        check_positive_number(value=initial, name="Initial")
        steps, starts_at_zero = steps_from_zero(times)

        volterra, increments = exact_values(self.rng, steps, hurst=self.hurst)
        realization: npt.NDArray[np.float64] = self._values(
            volterra[np.newaxis], increments[np.newaxis], steps, initial
        )[0]
        return realization if starts_at_zero else realization[:, 1:]
