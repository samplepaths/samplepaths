"""Double Heston model."""

import numpy as np
import numpy.typing as npt
from numpy.random import Generator

from .._compat import override
from ..utils.validation import check_numeric, check_positive_number
from ._pairs import Pair, check_pair, two_values
from .heston_model import HestonModel
from .vector_process import VectorProcess


class DoubleHestonModel(VectorProcess):
    r"""Double Heston model.

    .. image:: /_static/double_heston_model.png
        :scale: 50%

    A price :math:`S_t` whose variance is the sum of two independent
    variances, usually a fast one and a slow one (Christoffersen, Heston and
    Jacobs, 2009):

    .. math::

        dS_t &= \mu S_t dt + \sqrt{V^1_t} S_t dW^1_t + \sqrt{V^2_t} S_t dW^2_t \\
        dV^i_t &= \kappa_i (\theta_i - V^i_t) dt + \xi_i \sqrt{V^i_t} dZ^i_t

    with Wiener processes :math:`W^i_t` and :math:`Z^i_t` of correlation
    :math:`\rho_i`, the pairs being independent of each other. The
    correlation of the price with its variance is random, as it depends on
    which of the two variances is the larger one. This lets the skew of the
    returns change independently of the level of the volatility, which the
    model of Heston does not allow.

    A realization has three components, the price and the two variances. The
    price is the product of the prices of two independent Heston models,
    which is how it is generated: the variances are drawn from their exact
    distributions at each step, and the logarithm of the price uses the
    discretization of Andersen (2008).

    Each parameter but the drift is a pair with one value per variance, or a
    number for both.

    :param drift: the drift of the price, or :math:`\mu` above
    :param speed: the speeds of reversion, or :math:`\kappa_i`
    :param mean: the long-run variances, or :math:`\theta_i`
    :param vol: the volatilities of the variances, or :math:`\xi_i`
    :param correlation: the correlations of each variance with its part of
        the price, or :math:`\rho_i`
    :param initial_variance: the variances at time zero; the long-run
        variances if not given
    :param t: the right hand endpoint of the time interval :math:`[0,t]`
        for the process
    :param rng: a custom random number generator
    """

    components = ("price", "first variance", "second variance")

    _paths_per_worker = 5000

    def __init__(
        self,
        *,
        drift: float = 0.0,
        speed: Pair = (5.0, 0.5),
        mean: Pair = (0.02, 0.02),
        vol: Pair = (0.4, 0.1),
        correlation: Pair = (-0.8, -0.4),
        initial_variance: Pair | None = None,
        t: float = 1.0,
        rng: Generator | None = None,
    ) -> None:
        super().__init__(t=t, rng=rng)

        self.drift = drift
        self.speed = speed
        self.mean = mean
        self.vol = vol
        self.correlation = correlation
        self.initial_variance = initial_variance

    def __str__(self) -> str:
        return (
            f"Double Heston model with drift={self.drift}, speed={self.speed}, mean={self.mean}, "
            f"vol={self.vol}, correlation={self.correlation} on [0, {self.t}]"
        )

    def __repr__(self) -> str:
        return (
            f"DoubleHestonModel(drift={self.drift}, speed={self.speed}, mean={self.mean}, "
            f"vol={self.vol}, correlation={self.correlation}, "
            f"initial_variance={self.initial_variance}, t={self.t})"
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
    def speed(self) -> tuple[float, float]:
        r"""Speeds of reversion of the variances, or :math:`\kappa_i`."""
        return self.__speed

    @speed.setter
    def speed(self, value: Pair) -> None:
        self.__speed = check_pair(value, "Speed", positive=True)

    @property
    def mean(self) -> tuple[float, float]:
        r"""Long-run variances, or :math:`\theta_i`."""
        return self.__mean

    @mean.setter
    def mean(self, value: Pair) -> None:
        self.__mean = check_pair(value, "Mean", positive=True)

    @property
    def vol(self) -> tuple[float, float]:
        r"""Volatilities of the variances, or :math:`\xi_i`."""
        return self.__vol

    @vol.setter
    def vol(self, value: Pair) -> None:
        self.__vol = check_pair(value, "Volatility", positive=True)

    @property
    def correlation(self) -> tuple[float, float]:
        r"""Correlations of the variances with their parts of the price, or :math:`\rho_i`."""
        return self.__correlation

    @correlation.setter
    def correlation(self, value: Pair) -> None:
        first, second = two_values(value, "Correlation")

        self.__correlation = self._check_correlation(first), self._check_correlation(second)

    @property
    def initial_variance(self) -> tuple[float, float]:
        """Variances at time zero."""
        return self.mean if self.__initial_variance is None else self.__initial_variance

    @initial_variance.setter
    def initial_variance(self, value: Pair | None) -> None:
        if value is not None:
            value = check_pair(value, "Initial variance", positive=False)

        self.__initial_variance = value

    def _factors(self) -> tuple[HestonModel, HestonModel]:
        """Return the two Heston models whose prices multiply to the price."""
        first, second = (
            HestonModel(
                drift=self.drift if index == 0 else 0.0,
                speed=self.speed[index],
                mean=self.mean[index],
                vol=self.vol[index],
                correlation=self.correlation[index],
                initial_variance=self.initial_variance[index],
                t=self.t,
                rng=self.rng,
            )
            for index in range(2)
        )
        return first, second

    def _sample_paths_from(self, n: int, paths: int, initial: float) -> npt.NDArray[np.float64]:
        """Generate several realizations from an initial price."""
        check_positive_number(value=initial, name="Initial")
        self._check_paths(n, paths)

        first, second = self._factors()
        realizations = np.empty((paths, 3, n + 1))
        realizations[:, :2] = first._sample_paths_from(n, paths, initial)
        factor = second._sample_paths_from(n, paths, 1.0)
        realizations[:, 0] *= factor[:, 0]
        realizations[:, 2] = factor[:, 1]
        return realizations

    @override
    def _sample_paths(self, n: int, paths: int) -> npt.NDArray[np.float64]:
        return self._sample_paths_from(n, paths, 1.0)

    def sample_with_initial(self, n: int, initial: float = 1.0) -> npt.NDArray[np.float64]:
        """Generate a realization starting from an initial price.

        :param n: the number of increments to generate
        :param initial: the price at time zero
        :returns: the realization, with the price in the first row and the
            two variances in the others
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
        :returns: a three-dimensional array of shape ``(paths, 3, n + 1)``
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
            two variances in the others, and one value per time
        """
        return self.sample_at_with_initial(times, 1.0)

    def sample_at_with_initial(
        self, times: npt.ArrayLike, initial: float = 1.0
    ) -> npt.NDArray[np.float64]:
        """Generate a realization at specified times from an initial price.

        The variances are exact at every time. The price is as accurate as
        the longest step between two times is short.

        :param times: a vector of increasing time values at which to generate
            the realization
        :param initial: the price at time zero
        :returns: the realization, with the price in the first row and the
            two variances in the others, and one value per time
        """
        first, second = self._factors()
        price, first_variance = first.sample_at_with_initial(times, initial)
        factor, second_variance = second.sample_at_with_initial(times, 1.0)
        return np.stack((price * factor, first_variance, second_variance))
