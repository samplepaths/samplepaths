"""Rough Heston model."""

from typing import NoReturn

import numpy as np
import numpy.typing as npt
from numpy.random import Generator

from .._compat import override
from ..utils.validation import check_positive_number
from ._rough_heston_model.hqe import hqe_scheme
from ._rough_heston_model.kernel import kernel_on_grid
from .heston_model import HestonModel


class RoughHestonModel(HestonModel):
    r"""Rough Heston model.

    .. image:: /_static/rough_heston_model.png
        :scale: 50%

    A :py:class:`~samplepaths.multivariate.HestonModel` whose variance
    :math:`V_t` is rough, as the volatility of prices is measured to be (El
    Euch and Rosenbaum, 2019):

    .. math::

        dS_t &= \mu S_t dt + \sqrt{V_t} S_t dW^S_t \\
        V_t &= V_0 + \frac{1}{\Gamma(H + 1/2)} \int_0^t (t - s)^{H - 1/2}
        \left( \kappa (\theta - V_s) ds + \xi \sqrt{V_s} dW^V_s \right)

    with Wiener processes :math:`W^S_t` and :math:`W^V_t` of correlation
    :math:`\rho`. The Hurst parameter :math:`H` sets how rough the variance
    is: the smaller, the rougher. With 1/2 the model is the Heston model.

    A realization has two components, the price and the variance. They are
    generated with the hybrid quadratic-exponential scheme of Gatheral
    (2022), which keeps the variance nonnegative and its mean exact up to the
    simulation error. The variance depends on its whole past, so the time of
    a realization grows with the square of the number of increments.

    :param drift: the drift of the price, or :math:`\mu` above
    :param hurst: the Hurst parameter, or :math:`H`, in :math:`(0,1/2]`
    :param speed: the speed of reversion of the variance, or :math:`\kappa`
    :param mean: the long-run variance, or :math:`\theta`
    :param vol: the volatility of the variance, or :math:`\xi`
    :param correlation: the correlation of the two Wiener processes, or
        :math:`\rho`
    :param initial_variance: the variance at time zero, or :math:`V_0`; the
        long-run variance if ``None``
    :param t: the right hand endpoint of the time interval :math:`[0,t]`
        for the process
    :param rng: a custom random number generator
    """

    def __init__(
        self,
        *,
        drift: float = 0.0,
        hurst: float = 0.1,
        speed: float = 1.0,
        mean: float = 0.04,
        vol: float = 0.2,
        correlation: float = -0.5,
        initial_variance: float | None = None,
        t: float = 1.0,
        rng: Generator | None = None,
    ) -> None:
        super().__init__(
            drift=drift,
            speed=speed,
            mean=mean,
            vol=vol,
            correlation=correlation,
            initial_variance=initial_variance,
            t=t,
            rng=rng,
        )
        self.hurst = hurst

    def __str__(self) -> str:
        return (
            f"Rough Heston model with drift={self.drift}, hurst={self.hurst}, "
            f"speed={self.speed}, mean={self.mean}, vol={self.vol}, "
            f"correlation={self.correlation} on [0, {self.t}]"
        )

    def __repr__(self) -> str:
        return (
            f"RoughHestonModel(drift={self.drift}, hurst={self.hurst}, speed={self.speed}, "
            f"mean={self.mean}, vol={self.vol}, correlation={self.correlation}, "
            f"initial_variance={self.initial_variance}, t={self.t})"
        )

    @property
    def hurst(self) -> float:
        """Hurst parameter of the variance."""
        return self.__hurst

    @hurst.setter
    def hurst(self, value: float) -> None:
        self.__hurst = self._check_rough_hurst(value)

    @override
    def _sample_paths_from(self, n: int, paths: int, initial: float) -> npt.NDArray[np.float64]:
        check_positive_number(value=initial, name="Initial")
        self._check_paths(n, paths)

        delta_t = self.t / n
        grid = kernel_on_grid(
            n,
            delta_t,
            hurst=self.hurst,
            speed=self.speed,
            mean=self.mean,
            vol=self.vol,
            initial=self.initial_variance,
        )
        variances, integrals = hqe_scheme(
            self.rng, n, paths, grid=grid, hurst=self.hurst, delta_t=delta_t
        )

        # The variance over a step is the mean of its two ends.
        over_steps = delta_t / 2.0 * (variances[:-1] + variances[1:])
        changes = self.rng.normal(size=(n, paths))
        changes *= np.sqrt((1.0 - self.correlation**2) * over_steps)
        changes += self.correlation * integrals
        changes += self.drift * delta_t - over_steps / 2.0

        realizations = np.empty((paths, 2, n + 1))
        realizations[:, 0, 0] = initial
        realizations[:, 0, 1:] = initial * np.exp(np.cumsum(changes, axis=0)).T
        realizations[:, 1, :] = variances.T
        return realizations

    @override
    def sample_exact(self, n: int, initial: float = 1.0) -> NoReturn:
        """Raise an error: there is no exact method for a rough variance.

        :param n: the number of increments
        :param initial: the price at time zero
        :raises NotImplementedError: always
        """
        raise NotImplementedError(
            "RoughHestonModel has no exact method. Use the sample or sample_paths method."
        )

    @override
    def sample_paths_exact(
        self, n: int, paths: int, initial: float = 1.0, workers: int = 1
    ) -> NoReturn:
        """Raise an error: there is no exact method for a rough variance.

        :param n: the number of increments
        :param paths: the number of realizations
        :param initial: the price at time zero
        :param workers: the number of threads
        :raises NotImplementedError: always
        """
        self.sample_exact(n, initial)

    @override
    def sample_at(self, times: npt.ArrayLike) -> NoReturn:
        """Raise an error: the scheme needs equal steps.

        :param times: a vector of increasing time values
        :raises NotImplementedError: always
        """
        raise NotImplementedError(
            "RoughHestonModel cannot be sampled at specified times. "
            "Use the sample method with a number of increments."
        )

    @override
    def sample_at_with_initial(self, times: npt.ArrayLike, initial: float = 1.0) -> NoReturn:
        """Raise an error: the scheme needs equal steps.

        :param times: a vector of increasing time values
        :param initial: the price at time zero
        :raises NotImplementedError: always
        """
        self.sample_at(times)
